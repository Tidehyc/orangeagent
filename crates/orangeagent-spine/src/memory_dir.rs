use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use orangeagent_ai::{ContentBlock, Message, Role};
use orangeagent_core::{ConstraintStatus, StickyConstraint};
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;

/// Maximum lines retained in `MEMORY.md` index injection.
pub const MAX_MEMORY_INDEX_LINES: usize = 200;
/// Maximum bytes retained in `MEMORY.md` index injection (25 KiB).
pub const MAX_MEMORY_INDEX_BYTES: usize = 25 * 1024;
/// Minimum elapsed seconds between `autoDream` consolidations (24 hours).
pub const AUTODREAM_MIN_INTERVAL_SECS: u64 = 24 * 3600;
/// Minimum throttle interval between `autoDream` gate checks (10 minutes).
pub const AUTODREAM_THROTTLE_SECS: u64 = 600;
/// Minimum accumulated sessions before `autoDream` consolidation triggers.
pub const AUTODREAM_MIN_SESSIONS: usize = 5;
/// Stale lock expiry threshold for `.autodream.lock` (1 hour).
pub const AUTODREAM_STALE_LOCK_SECS: u64 = 3600;
/// Fixed memory slug for cross-session durable constraints synced from `StickyConstraintLedger`.
pub const STICKY_CONSTRAINTS_MEMORY_SLUG: &str = "sticky-constraints";
/// Maximum active cross-session constraints retained in `sticky-constraints.md`.
pub const MAX_PERSISTED_ACTIVE_CONSTRAINTS: usize = 50;
/// Maximum retired (`Superseded`) audit records retained in `sticky-constraints.md`.
pub const MAX_PERSISTED_RETIRED_CONSTRAINTS: usize = 20;

const INDEX_FILENAME: &str = "MEMORY.md";
const LOCK_FILENAME: &str = ".autodream.lock";
const STATE_FILENAME: &str = ".autodream_state.json";
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Four structured memory categories complementing FTS5 session search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryCategory {
    User,
    Feedback,
    Project,
    Reference,
}

impl MemoryCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Feedback => "feedback",
            Self::Project => "project",
            Self::Reference => "reference",
        }
    }
}

impl FromStr for MemoryCategory {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "user" => Ok(Self::User),
            "feedback" => Ok(Self::Feedback),
            "project" => Ok(Self::Project),
            "reference" => Ok(Self::Reference),
            other => Err(format!(
                "invalid memory category `{other}`; expected one of user, feedback, project, reference"
            )),
        }
    }
}

/// A single structured memory note stored at `.orangeagent/memory/<slug>.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub slug: String,
    pub category: MemoryCategory,
    pub title: String,
    pub description: String,
    pub body: String,
    pub updated_at_secs: u64,
}

/// Sanitize a memory slug into `[a-z0-9_-]+`.
pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower == '_' {
            out.push(lower);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "note".to_owned()
    } else {
        trimmed
    }
}

/// Render a [`MemoryEntry`] with YAML-style frontmatter.
pub fn render_memory_file(entry: &MemoryEntry) -> String {
    format!(
        "---\nname: {}\ndescription: {}\ntype: {}\nupdated_at: {}\n---\n\n{}\n",
        entry.title.trim(),
        entry.description.trim(),
        entry.category.as_str(),
        entry.updated_at_secs,
        entry.body.trim()
    )
}

/// Parse a `.orangeagent/memory/<slug>.md` file with frontmatter (`name`, `description`, `type`).
pub fn parse_memory_file(slug: &str, raw: &str) -> Result<MemoryEntry, String> {
    let normalized = raw.replace("\r\n", "\n");
    let rest = normalized
        .strip_prefix("---\n")
        .ok_or_else(|| format!("memory file `{slug}.md` missing opening frontmatter `---`"))?;
    let (frontmatter, body) = rest
        .split_once("\n---\n")
        .ok_or_else(|| format!("memory file `{slug}.md` missing closing frontmatter `---`"))?;

    let mut title: Option<String> = None;
    let mut description: Option<String> = None;
    let mut category: Option<MemoryCategory> = None;
    let mut updated_at_secs: u64 = 0;

    for line in frontmatter.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "name" => title = Some(val.to_owned()),
            "description" => description = Some(val.to_owned()),
            "type" | "category" => category = Some(MemoryCategory::from_str(val)?),
            "updated_at" => updated_at_secs = val.parse::<u64>().unwrap_or(0),
            _ => {}
        }
    }

    let category = category.ok_or_else(|| format!("memory file `{slug}.md` missing `type`"))?;
    let title = title
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| slug.to_owned());
    let description = description.unwrap_or_else(|| title.clone());

    Ok(MemoryEntry {
        slug: sanitize_slug(slug),
        category,
        title,
        description,
        body: body.trim().to_owned(),
        updated_at_secs,
    })
}

/// Truncate `MEMORY.md` content to at most `max_lines` lines and `max_bytes` UTF-8 bytes.
pub fn truncate_memory_index(content: &str, max_lines: usize, max_bytes: usize) -> String {
    if content.is_empty() || max_lines == 0 || max_bytes == 0 {
        return String::new();
    }

    let lines: Vec<&str> = content.lines().collect();
    if lines.len() <= max_lines && content.len() <= max_bytes {
        return content.to_owned();
    }

    let suffix = "\n... [MEMORY.md truncated]";
    let byte_budget = max_bytes.saturating_sub(suffix.len());
    let line_budget = max_lines.saturating_sub(1);
    let mut out = String::new();

    for (idx, line) in lines.iter().enumerate() {
        if idx >= line_budget {
            break;
        }
        let needed = if out.is_empty() {
            line.len()
        } else {
            line.len() + 1
        };
        if out.len() + needed > byte_budget {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }

    if out.len() + suffix.len() <= max_bytes {
        out.push_str(suffix);
    }
    out
}

/// Persistent manager for `.orangeagent/memory/*.md` and `MEMORY.md`.
#[derive(Debug, Clone)]
pub struct MemoryDirStore {
    dir: PathBuf,
}

impl MemoryDirStore {
    /// Anchor the store at `<workspace_root>/.orangeagent/memory`.
    pub fn for_workspace(workspace_root: impl AsRef<Path>) -> Self {
        Self {
            dir: workspace_root.as_ref().join(".orangeagent").join("memory"),
        }
    }

    /// Anchor the store at an explicit directory path.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Create or update `<slug>.md` and rebuild `MEMORY.md`.
    pub fn upsert_entry(&self, entry: &MemoryEntry) -> Result<PathBuf, String> {
        fs::create_dir_all(&self.dir).map_err(|err| {
            format!(
                "failed to create memory dir `{}`: {err}",
                self.dir.display()
            )
        })?;
        let slug = sanitize_slug(&entry.slug);
        let mut normalized = entry.clone();
        normalized.slug.clone_from(&slug);

        let path = self.dir.join(format!("{slug}.md"));
        atomic_write(&path, render_memory_file(&normalized).as_bytes())?;
        self.rebuild_index()?;
        Ok(path)
    }

    /// Batch-write multiple memory entries and rebuild `MEMORY.md` once at the end.
    pub fn upsert_entries(&self, entries: &[MemoryEntry]) -> Result<usize, String> {
        if entries.is_empty() {
            return Ok(0);
        }
        fs::create_dir_all(&self.dir).map_err(|err| {
            format!(
                "failed to create memory dir `{}`: {err}",
                self.dir.display()
            )
        })?;
        // Per-entry fault tolerance (matching the old per-entry upsert_entry loop):
        // one failed write skips that entry instead of aborting the batch,
        // and the index is rebuilt whenever anything was written so files
        // already on disk never end up missing from MEMORY.md.
        let mut written = 0usize;
        let mut first_err: Option<String> = None;
        for entry in entries {
            let slug = sanitize_slug(&entry.slug);
            let mut normalized = entry.clone();
            normalized.slug = slug;
            let path = self.dir.join(format!("{}.md", normalized.slug));
            match atomic_write(&path, render_memory_file(&normalized).as_bytes()) {
                Ok(()) => written += 1,
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if written > 0 {
            self.rebuild_index()?;
            Ok(written)
        } else {
            Err(first_err.unwrap_or_else(|| "no memory entries written".to_string()))
        }
    }

    /// Load and parse all structured memory notes (excluding `MEMORY.md` and hidden files).
    pub fn load_entries(&self) -> Result<Vec<MemoryEntry>, String> {
        if !self.dir.exists() {
            return Ok(Vec::new());
        }
        let read_dir = fs::read_dir(&self.dir)
            .map_err(|err| format!("failed to read memory dir `{}`: {err}", self.dir.display()))?;

        let mut entries = Vec::new();
        for item in read_dir {
            let item = item.map_err(|err| format!("failed to read memory entry: {err}"))?;
            let path = item.path();
            if !path.is_file() {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name == INDEX_FILENAME
                || file_name.starts_with('.')
                || !path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                continue;
            }
            let slug = file_name.strip_suffix(".md").unwrap_or(file_name);
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            if let Ok(entry) = parse_memory_file(slug, &raw) {
                entries.push(entry);
            }
        }

        entries.sort_by(|a, b| {
            a.category
                .cmp(&b.category)
                .then_with(|| a.slug.cmp(&b.slug))
        });
        Ok(entries)
    }

    /// Rebuild `MEMORY.md` from all valid memory files, enforcing the 200-line / 25KB cap.
    pub fn rebuild_index(&self) -> Result<String, String> {
        fs::create_dir_all(&self.dir).map_err(|err| {
            format!(
                "failed to create memory dir `{}`: {err}",
                self.dir.display()
            )
        })?;
        let entries = self.load_entries()?;
        let mut raw = String::from("# Memory Index\n");
        for entry in &entries {
            let _ = writeln!(
                raw,
                "- [{}]({}.md) [{}]: {}",
                entry.title.trim(),
                entry.slug,
                entry.category.as_str(),
                entry.description.trim()
            );
        }
        let capped = truncate_memory_index(&raw, MAX_MEMORY_INDEX_LINES, MAX_MEMORY_INDEX_BYTES);
        let index_path = self.dir.join(INDEX_FILENAME);
        atomic_write(&index_path, capped.as_bytes())?;
        Ok(capped)
    }

    /// Read `MEMORY.md` if present, enforcing the 200-line / 25KB cap on read as well.
    pub fn load_index(&self) -> Option<String> {
        let index_path = self.dir.join(INDEX_FILENAME);
        let raw = fs::read_to_string(index_path).ok()?;
        let capped = truncate_memory_index(&raw, MAX_MEMORY_INDEX_LINES, MAX_MEMORY_INDEX_BYTES);
        if capped.trim().is_empty() {
            None
        } else {
            Some(capped)
        }
    }

    /// Synchronize durable cross-session constraints from a session's [`StickyConstraint`] list
    /// into `.orangeagent/memory/sticky-constraints.md` (and rebuild `MEMORY.md` when changed).
    pub fn sync_sticky_constraints(
        &self,
        constraints: &[StickyConstraint],
        now_secs: u64,
    ) -> Result<StickySyncReport, String> {
        if constraints.is_empty() {
            return Ok(StickySyncReport::default());
        }

        let path = self
            .dir
            .join(format!("{STICKY_CONSTRAINTS_MEMORY_SLUG}.md"));
        let (mut active, mut retired) = match fs::read_to_string(&path) {
            Ok(raw) => match parse_memory_file(STICKY_CONSTRAINTS_MEMORY_SLUG, &raw) {
                Ok(entry) => parse_sticky_constraints_body(&entry.body),
                Err(_) => (Vec::new(), Vec::new()),
            },
            Err(_) => (Vec::new(), Vec::new()),
        };

        let mut report = StickySyncReport::default();

        for item in constraints {
            if !matches!(item.status, ConstraintStatus::Active) {
                continue;
            }
            if !is_durable_cross_session_constraint(&item.text) {
                report.filtered_out += 1;
                continue;
            }
            let clean = collapse_inline(&item.text);
            let fp = constraint_fingerprint(&clean);
            if active.iter().any(|existing| existing.fingerprint == fp) {
                report.deduplicated += 1;
            } else {
                active.push(PersistedActiveConstraint {
                    fingerprint: fp.clone(),
                    text: clean,
                });
                retired.retain(|old| old.fingerprint != fp);
                report.added += 1;
            }
        }

        for item in constraints {
            let ConstraintStatus::Superseded { by_id, reason } = &item.status else {
                continue;
            };
            let clean_text = collapse_inline(&item.text);
            let fp = constraint_fingerprint(&clean_text);
            let Some(pos) = active
                .iter()
                .position(|existing| existing.fingerprint == fp)
            else {
                continue;
            };
            let removed = active.remove(pos);
            let persisted_text = if removed.text.is_empty() {
                clean_text
            } else {
                removed.text
            };
            let replaced_by = resolve_replacement_preview(constraints, by_id);
            let clean_reason = collapse_inline(reason);
            let reason_text = if clean_reason.is_empty() {
                "superseded".to_owned()
            } else {
                clean_reason
            };
            retired.retain(|old| old.fingerprint != fp);
            retired.push(PersistedRetiredConstraint {
                fingerprint: fp,
                text: persisted_text,
                reason: reason_text,
                replaced_by,
            });
            report.retired += 1;
        }

        if active.len() > MAX_PERSISTED_ACTIVE_CONSTRAINTS {
            active.drain(0..active.len() - MAX_PERSISTED_ACTIVE_CONSTRAINTS);
        }
        if retired.len() > MAX_PERSISTED_RETIRED_CONSTRAINTS {
            retired.drain(0..retired.len() - MAX_PERSISTED_RETIRED_CONSTRAINTS);
        }

        report.total_active = active.len();
        report.total_retired = retired.len();
        report.changed = report.added > 0 || report.retired > 0;
        if !report.changed {
            return Ok(report);
        }

        let entry = MemoryEntry {
            slug: STICKY_CONSTRAINTS_MEMORY_SLUG.to_owned(),
            category: MemoryCategory::Project,
            title: "Durable Project Constraints".to_owned(),
            description: build_sticky_constraints_description(&active, retired.len()),
            body: render_sticky_constraints_body(&active, &retired),
            updated_at_secs: now_secs,
        };
        self.upsert_entry(&entry)?;
        Ok(report)
    }
}

/// Summary of syncing [`StickyConstraint`] entries into `.orangeagent/memory/sticky-constraints.md`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StickySyncReport {
    pub added: usize,
    pub retired: usize,
    pub filtered_out: usize,
    pub deduplicated: usize,
    pub total_active: usize,
    pub total_retired: usize,
    pub changed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PersistedActiveConstraint {
    fingerprint: String,
    text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PersistedRetiredConstraint {
    fingerprint: String,
    text: String,
    reason: String,
    replaced_by: Option<String>,
}

/// Compute a stable 16-hex FNV-1a fingerprint over normalized constraint text for cross-session
/// deduplication and retirement matching.
pub fn constraint_fingerprint(text: &str) -> String {
    let normalized = normalize_constraint_for_fingerprint(text);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in normalized.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

const EPHEMERAL_EN_CUES: &[&str] = &[
    "/tmp/",
    "temp/",
    ".tmp",
    "this turn",
    "for this turn",
    "this step",
    "only for now",
    "temporarily",
    "in this pr only",
    "this commit only",
    "just for now",
    "for this run",
];

const EPHEMERAL_ZH_CUES: &[&str] = &[
    "仅本次",
    "本轮",
    "这次先",
    "临时",
    "先别管",
    "待会儿",
    "马上删除",
    "仅这一次",
];

const DURABLE_EN_CUES: &[&str] = &[
    "must",
    "never",
    "always",
    "forbid",
    "forbidden",
    "prohibited",
    "do not",
    "don't",
    "disallow",
    "require",
    "mandatory",
    "enforce",
    "invariant",
    "strictly",
    "backward-compat",
    "backward compat",
    "zero dependency",
    "zero-dependency",
    "unsafe_code",
    "clippy",
    "cargo fmt",
    "convention",
    "policy",
    "protocol",
    "schema",
    "default",
    "architecture",
    "dag",
    "redline",
    "port ",
    "timeout",
    "tls",
    "https",
];

const DURABLE_ZH_CUES: &[&str] = &[
    "必须",
    "禁止",
    "严禁",
    "不得",
    "不要",
    "永远",
    "始终",
    "默认",
    "规范",
    "协议",
    "架构",
    "兼容",
    "红线",
    "零依赖",
    "单向依赖",
    "门禁",
    "不要改",
    "统一使用",
    "一律",
    "约束",
];

const FILE_EXT_COLONS: &[&str] = &[
    ".rs:", ".py:", ".ts:", ".tsx:", ".js:", ".jsx:", ".go:", ".java:", ".c:", ".cpp:", ".h:",
    ".hpp:", ".md:", ".toml:", ".yaml:", ".yml:", ".json:",
];

/// Deterministically decide whether a sticky constraint expresses a durable cross-session
/// project/user invariant rather than a single-turn or single-line task instruction.
pub fn is_durable_cross_session_constraint(text: &str) -> bool {
    let trimmed = collapse_inline(text);
    let char_count = trimmed.chars().count();
    if trimmed.is_empty() || !(10..=300).contains(&char_count) {
        return false;
    }
    if trimmed.ends_with('?') || trimmed.ends_with('？') {
        return false;
    }
    if trimmed.starts_with("```") || trimmed.starts_with('{') {
        return false;
    }
    if contains_line_number_ref(&trimmed) {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();
    if EPHEMERAL_EN_CUES.iter().any(|cue| lower.contains(cue))
        || EPHEMERAL_ZH_CUES.iter().any(|cue| trimmed.contains(cue))
    {
        return false;
    }

    DURABLE_EN_CUES.iter().any(|cue| lower.contains(cue))
        || DURABLE_ZH_CUES.iter().any(|cue| trimmed.contains(cue))
}

fn collapse_inline(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_constraint_for_fingerprint(text: &str) -> String {
    let mut s = collapse_inline(text);
    for prefix in ["- ", "* ", "> "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start().to_owned();
            break;
        }
    }
    if let Some(rest) = s.strip_prefix("[c")
        && let Some((digits, tail)) = rest.split_once("] ")
        && !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit())
    {
        s = tail.trim_start().to_owned();
    }
    let lowered = s.to_lowercase();
    lowered
        .trim_end_matches(['.', ';', '!', ',', '。', '；', '！', '，'])
        .trim()
        .to_owned()
}

fn contains_line_number_ref(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for needle in [b"lines ".as_slice(), b"line ".as_slice()] {
        let mut offset = 0usize;
        while let Some(pos) = lower[offset..].find(std::str::from_utf8(needle).unwrap_or("")) {
            let start = offset + pos;
            let boundary_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
            let after = start + needle.len();
            if boundary_ok && bytes.get(after).is_some_and(u8::is_ascii_digit) {
                return true;
            }
            offset = start + 1;
        }
    }

    let mut search_from = 0usize;
    while let Some(pos) = text[search_from..].find('第') {
        let after_idx = search_from + pos + '第'.len_utf8();
        let rest = text[after_idx..].trim_start();
        let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digit_len > 0 && rest[digit_len..].trim_start().starts_with('行') {
            return true;
        }
        search_from = after_idx;
    }

    for ext in FILE_EXT_COLONS {
        let mut pos_start = 0usize;
        while let Some(pos) = lower[pos_start..].find(ext) {
            let after = pos_start + pos + ext.len();
            if lower.as_bytes().get(after).is_some_and(u8::is_ascii_digit) {
                return true;
            }
            pos_start = pos_start + pos + 1;
        }
    }

    false
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn resolve_replacement_preview(constraints: &[StickyConstraint], by_id: &str) -> Option<String> {
    let trimmed_id = by_id.trim();
    if trimmed_id.is_empty() {
        return None;
    }
    let matched = constraints
        .iter()
        .find(|c| c.id == trimmed_id && matches!(c.status, ConstraintStatus::Active))
        .or_else(|| constraints.iter().find(|c| c.id == trimmed_id));
    match matched {
        Some(c) => Some(truncate_chars(&collapse_inline(&c.text), 80)),
        None => Some(collapse_inline(trimmed_id)),
    }
}

fn build_sticky_constraints_description(
    active: &[PersistedActiveConstraint],
    retired_count: usize,
) -> String {
    if active.is_empty() {
        return format!("0 active cross-session constraints ({retired_count} retired)");
    }
    let preview = active
        .iter()
        .take(3)
        .map(|a| truncate_chars(&a.text, 45))
        .collect::<Vec<_>>()
        .join("; ");
    let plural = if active.len() == 1 { "" } else { "s" };
    truncate_chars(
        &format!(
            "{} active cross-session constraint{plural}: {preview}",
            active.len()
        ),
        160,
    )
}

fn render_sticky_constraints_body(
    active: &[PersistedActiveConstraint],
    retired: &[PersistedRetiredConstraint],
) -> String {
    let mut out = String::from("## Active\n");
    if active.is_empty() {
        out.push_str("_None._\n");
    } else {
        for item in active {
            let _ = writeln!(out, "- `[fp:{}]` {}", item.fingerprint, item.text);
        }
    }
    if !retired.is_empty() {
        out.push_str("\n## Retired (Superseded)\n");
        for item in retired {
            let safe_text = item.text.replace("~~", "--");
            match &item.replaced_by {
                Some(by) => {
                    let _ = writeln!(
                        out,
                        "- `[fp:{}]` ~~{}~~ (reason: {}; replaced_by: {})",
                        item.fingerprint, safe_text, item.reason, by
                    );
                }
                None => {
                    let _ = writeln!(
                        out,
                        "- `[fp:{}]` ~~{}~~ (reason: {})",
                        item.fingerprint, safe_text, item.reason
                    );
                }
            }
        }
    }
    out.trim_end().to_owned()
}

fn parse_sticky_constraints_body(
    body: &str,
) -> (
    Vec<PersistedActiveConstraint>,
    Vec<PersistedRetiredConstraint>,
) {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Section {
        None,
        Active,
        Retired,
    }
    let mut section = Section::None;
    let mut active = Vec::new();
    let mut retired = Vec::new();

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed == "## Active" {
            section = Section::Active;
            continue;
        }
        if trimmed == "## Retired (Superseded)" {
            section = Section::Retired;
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("- `[fp:") else {
            continue;
        };
        let Some((fp, after_fp)) = rest.split_once("]` ") else {
            continue;
        };
        let fingerprint = fp.trim().to_owned();
        if fingerprint.is_empty() {
            continue;
        }
        match section {
            Section::Active => {
                let text = collapse_inline(after_fp);
                if !text.is_empty() {
                    active.push(PersistedActiveConstraint { fingerprint, text });
                }
            }
            Section::Retired => {
                if let Some(after_open) = after_fp.strip_prefix("~~")
                    && let Some((text_part, meta_part)) = after_open.split_once("~~")
                {
                    let text = collapse_inline(text_part);
                    let meta = meta_part
                        .trim()
                        .strip_prefix('(')
                        .and_then(|m| m.strip_suffix(')'))
                        .unwrap_or("");
                    let (reason, replaced_by) =
                        if let Some((r, by)) = meta.split_once("; replaced_by: ") {
                            (
                                r.strip_prefix("reason: ").unwrap_or(r).trim().to_owned(),
                                Some(by.trim().to_owned()).filter(|s| !s.is_empty()),
                            )
                        } else {
                            (
                                meta.strip_prefix("reason: ")
                                    .unwrap_or(meta)
                                    .trim()
                                    .to_owned(),
                                None,
                            )
                        };
                    retired.push(PersistedRetiredConstraint {
                        fingerprint,
                        text,
                        reason,
                        replaced_by,
                    });
                }
            }
            Section::None => {}
        }
    }
    (active, retired)
}

/// Persisted state for `autoDream` 4-layer gating.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoDreamState {
    pub last_consolidated_at_secs: u64,
    pub last_attempt_at_secs: u64,
    pub sessions_since_last_dream: usize,
}

/// Configuration for the 4-layer `autoDream` consolidation gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoDreamConfig {
    pub min_interval_secs: u64,
    pub throttle_secs: u64,
    pub min_sessions: usize,
    pub stale_lock_secs: u64,
}

impl Default for AutoDreamConfig {
    fn default() -> Self {
        Self {
            min_interval_secs: AUTODREAM_MIN_INTERVAL_SECS,
            throttle_secs: AUTODREAM_THROTTLE_SECS,
            min_sessions: AUTODREAM_MIN_SESSIONS,
            stale_lock_secs: AUTODREAM_STALE_LOCK_SECS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AutoDreamLockPayload {
    pid: u32,
    acquired_at_secs: u64,
}

/// Outcome of running the 4-layer gated `autoDream` consolidation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoDreamOutcome {
    SkippedTooRecent {
        elapsed_secs: u64,
    },
    SkippedThrottled {
        elapsed_secs: u64,
    },
    SkippedInsufficientSessions {
        sessions: usize,
        required: usize,
    },
    SkippedLocked {
        lock_age_secs: u64,
    },
    Consolidated {
        entries_count: usize,
        recovered_stale_lock: bool,
    },
}

/// 4-layer gated memory consolidation (`>=24h` / throttle / `>=5` sessions / `1h` stale lock).
#[derive(Debug, Clone)]
pub struct AutoDreamConsolidator {
    store: MemoryDirStore,
    config: AutoDreamConfig,
}

impl AutoDreamConsolidator {
    pub fn new(store: MemoryDirStore, config: AutoDreamConfig) -> Self {
        Self { store, config }
    }

    pub fn record_session_completed(&self, now_secs: u64) -> Result<AutoDreamState, String> {
        fs::create_dir_all(self.store.dir()).map_err(|err| {
            format!(
                "failed to create memory dir `{}`: {err}",
                self.store.dir().display()
            )
        })?;
        let mut state = self.load_state();
        state.sessions_since_last_dream = state.sessions_since_last_dream.saturating_add(1);
        if state.last_consolidated_at_secs == 0 {
            state.last_consolidated_at_secs = now_secs;
        }
        self.save_state(&state)?;
        Ok(state)
    }

    pub fn load_state(&self) -> AutoDreamState {
        let path = self.store.dir().join(STATE_FILENAME);
        fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<AutoDreamState>(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save_state(&self, state: &AutoDreamState) -> Result<(), String> {
        fs::create_dir_all(self.store.dir()).map_err(|err| {
            format!(
                "failed to create memory dir `{}`: {err}",
                self.store.dir().display()
            )
        })?;
        let path = self.store.dir().join(STATE_FILENAME);
        let json = serde_json::to_string_pretty(state)
            .map_err(|err| format!("failed to serialize autoDream state: {err}"))?;
        atomic_write(&path, json.as_bytes())
    }

    /// Evaluate all 4 gates in order and consolidate `.orangeagent/memory/*.md` when allowed.
    pub fn try_consolidate(&self, now_secs: u64) -> Result<AutoDreamOutcome, String> {
        fs::create_dir_all(self.store.dir()).map_err(|err| {
            format!(
                "failed to create memory dir `{}`: {err}",
                self.store.dir().display()
            )
        })?;

        let mut state = self.load_state();

        // Gate 1: >= 24h since last consolidation.
        let since_dream = now_secs.saturating_sub(state.last_consolidated_at_secs);
        if state.last_consolidated_at_secs > 0 && since_dream < self.config.min_interval_secs {
            return Ok(AutoDreamOutcome::SkippedTooRecent {
                elapsed_secs: since_dream,
            });
        }

        // Gate 2: Throttle rapid attempts.
        let since_attempt = now_secs.saturating_sub(state.last_attempt_at_secs);
        if state.last_attempt_at_secs > 0 && since_attempt < self.config.throttle_secs {
            return Ok(AutoDreamOutcome::SkippedThrottled {
                elapsed_secs: since_attempt,
            });
        }

        // Gate 3: >= 5 sessions since last consolidation.
        if state.sessions_since_last_dream < self.config.min_sessions {
            return Ok(AutoDreamOutcome::SkippedInsufficientSessions {
                sessions: state.sessions_since_last_dream,
                required: self.config.min_sessions,
            });
        }

        state.last_attempt_at_secs = now_secs;
        self.save_state(&state)?;

        // Gate 4: Atomic lockfile with 1h stale-lock recovery.
        let lock_path = self.store.dir().join(LOCK_FILENAME);
        let recovered_stale_lock = match self.acquire_lock(&lock_path, now_secs)? {
            LockAcquire::Acquired { recovered_stale } => recovered_stale,
            LockAcquire::Busy { lock_age_secs } => {
                return Ok(AutoDreamOutcome::SkippedLocked { lock_age_secs });
            }
        };

        let result = self.run_consolidation(now_secs, &mut state);
        let _ = fs::remove_file(&lock_path);
        let entries_count = result?;

        Ok(AutoDreamOutcome::Consolidated {
            entries_count,
            recovered_stale_lock,
        })
    }

    fn run_consolidation(
        &self,
        now_secs: u64,
        state: &mut AutoDreamState,
    ) -> Result<usize, String> {
        let entries = self.store.load_entries()?;
        self.store.rebuild_index()?;
        state.last_consolidated_at_secs = now_secs;
        state.last_attempt_at_secs = now_secs;
        state.sessions_since_last_dream = 0;
        self.save_state(state)?;
        Ok(entries.len())
    }

    fn acquire_lock(&self, lock_path: &Path, now_secs: u64) -> Result<LockAcquire, String> {
        let mut recovered_stale = false;
        for attempt in 0..2 {
            match OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(lock_path)
            {
                Ok(mut file) => {
                    let payload = AutoDreamLockPayload {
                        pid: std::process::id(),
                        acquired_at_secs: now_secs,
                    };
                    let raw = serde_json::to_string(&payload)
                        .map_err(|err| format!("failed to serialize lock payload: {err}"))?;
                    file.write_all(raw.as_bytes())
                        .map_err(|err| format!("failed to write lockfile: {err}"))?;
                    return Ok(LockAcquire::Acquired { recovered_stale });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    let age = fs::read_to_string(lock_path)
                        .ok()
                        .and_then(|raw| serde_json::from_str::<AutoDreamLockPayload>(&raw).ok())
                        .map_or(self.config.stale_lock_secs, |p| {
                            now_secs.saturating_sub(p.acquired_at_secs)
                        });
                    if age >= self.config.stale_lock_secs && attempt == 0 {
                        let _ = fs::remove_file(lock_path);
                        recovered_stale = true;
                        continue;
                    }
                    return Ok(LockAcquire::Busy { lock_age_secs: age });
                }
                Err(err) => {
                    return Err(format!(
                        "failed to acquire autoDream lock `{}`: {err}",
                        lock_path.display()
                    ));
                }
            }
        }
        Ok(LockAcquire::Busy { lock_age_secs: 0 })
    }
}

enum LockAcquire {
    Acquired { recovered_stale: bool },
    Busy { lock_age_secs: u64 },
}

/// Async post-turn memory extractor with overlap protection (`AtomicBool` guard).
#[derive(Debug, Clone)]
pub struct PostTurnMemoryExtractor {
    store: MemoryDirStore,
    in_flight: Arc<AtomicBool>,
}

impl PostTurnMemoryExtractor {
    pub fn new(store: MemoryDirStore) -> Self {
        Self {
            store,
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_in_flight(&self) -> bool {
        self.in_flight.load(Ordering::SeqCst)
    }

    /// Spawn post-turn extraction asynchronously if no extraction is currently in flight.
    /// Returns `None` when skipped due to overlap protection.
    pub fn try_spawn(&self, messages: Vec<Message>, now_secs: u64) -> Option<JoinHandle<usize>> {
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return None;
        }
        let store = self.store.clone();
        let flag = Arc::clone(&self.in_flight);
        Some(tokio::spawn(async move {
            let _guard = InFlightResetGuard(flag);
            let candidates = extract_candidates_from_messages(&messages, now_secs);
            store.upsert_entries(&candidates).unwrap_or(0)
        }))
    }
}

struct InFlightResetGuard(Arc<AtomicBool>);

impl Drop for InFlightResetGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Deterministically extract structured memory candidates from user messages when explicit
/// preference/feedback/project/reference cues appear.
pub fn extract_candidates_from_messages(messages: &[Message], now_secs: u64) -> Vec<MemoryEntry> {
    let mut out = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role != Role::User {
            continue;
        }
        for block in &msg.content {
            let ContentBlock::Text { text } = block else {
                continue;
            };
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.len() > 500 {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let category = if lower.contains("always ")
                || lower.contains("never ")
                || lower.contains("don't ")
                || trimmed.contains("不要")
                || trimmed.contains("以后")
            {
                Some(MemoryCategory::Feedback)
            } else if lower.contains("prefer ")
                || lower.contains("remember:")
                || trimmed.contains("记住")
                || trimmed.contains("偏好")
            {
                Some(MemoryCategory::User)
            } else {
                None
            };
            if let Some(category) = category {
                let first_line = trimmed.lines().next().unwrap_or(trimmed);
                let title: String = first_line.chars().take(60).collect();
                let slug = sanitize_slug(&format!("{}-{idx}-{}", category.as_str(), title));
                out.push(MemoryEntry {
                    slug,
                    category,
                    title: title.clone(),
                    description: title,
                    body: trimmed.to_owned(),
                    updated_at_secs: now_secs,
                });
            }
        }
    }
    out
}

/// Current Unix epoch timestamp in seconds.
pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("path `{}` has no parent directory", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|err| format!("failed to create dir `{}`: {err}", parent.display()))?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("memory"),
        std::process::id(),
        ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&tmp, bytes)
        .map_err(|err| format!("failed to write temp file `{}`: {err}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|err| {
        format!(
            "failed to rename `{}` -> `{}`: {err}",
            tmp.display(),
            path.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_category_parsing_and_frontmatter_roundtrip() {
        assert_eq!("user".parse::<MemoryCategory>(), Ok(MemoryCategory::User));
        assert_eq!(
            "FEEDBACK".parse::<MemoryCategory>(),
            Ok(MemoryCategory::Feedback)
        );
        assert_eq!(
            "project".parse::<MemoryCategory>(),
            Ok(MemoryCategory::Project)
        );
        assert_eq!(
            "reference".parse::<MemoryCategory>(),
            Ok(MemoryCategory::Reference)
        );
        assert!("unknown".parse::<MemoryCategory>().is_err());

        let entry = MemoryEntry {
            slug: "prefer-terse".into(),
            category: MemoryCategory::Feedback,
            title: "Terse responses".into(),
            description: "User prefers concise verification summaries".into(),
            body: "Keep final replies concise and cite file paths.".into(),
            updated_at_secs: 1_700_000_000,
        };
        let rendered = render_memory_file(&entry);
        let parsed = parse_memory_file("prefer-terse", &rendered).expect("parse roundtrip");
        assert_eq!(parsed, entry);
    }

    #[test]
    fn memory_index_truncates_at_200_lines_and_25kb() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());

        // Exceed 200 lines
        let entries: Vec<MemoryEntry> = (0..220)
            .map(|i| MemoryEntry {
                slug: format!("note-{i:03}"),
                category: MemoryCategory::Project,
                title: format!("Note {i}"),
                description: format!("Short desc {i}"),
                body: "body".into(),
                updated_at_secs: 100,
            })
            .collect();
        store.upsert_entries(&entries).expect("batch upsert");
        let idx = store.load_index().expect("index");
        assert!(idx.lines().count() <= MAX_MEMORY_INDEX_LINES);
        assert!(idx.contains("[MEMORY.md truncated]"));

        // Exceed 25KB within fewer than 200 lines
        let big_line = "x".repeat(600);
        let big_doc = (0..60)
            .map(|i| format!("- [Item {i}](item-{i}.md) [user]: {big_line}"))
            .collect::<Vec<_>>()
            .join("\n");
        let capped =
            truncate_memory_index(&big_doc, MAX_MEMORY_INDEX_LINES, MAX_MEMORY_INDEX_BYTES);
        assert!(capped.len() <= MAX_MEMORY_INDEX_BYTES);
        assert!(capped.contains("[MEMORY.md truncated]"));
    }

    #[test]
    fn upsert_entries_skips_failed_entry_and_still_rebuilds_index() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());
        // Block one slug with a directory so its atomic_write fails.
        std::fs::create_dir_all(store.dir().join("blocked.md")).expect("block slug");
        let mk = |slug: &str| MemoryEntry {
            slug: slug.into(),
            category: MemoryCategory::Project,
            title: format!("Title {slug}"),
            description: "desc".into(),
            body: "body".into(),
            updated_at_secs: 100,
        };
        let written = store
            .upsert_entries(&[mk("first"), mk("blocked"), mk("third")])
            .expect("partial batch still succeeds");
        assert_eq!(written, 2);
        let idx = store.load_index().expect("index rebuilt");
        assert!(idx.contains("first.md"), "index missing first: {idx}");
        assert!(idx.contains("third.md"), "index missing third: {idx}");
    }

    #[test]
    fn autodream_four_layer_gates_and_stale_lock_recovery() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());
        store
            .upsert_entry(&MemoryEntry {
                slug: "rule-1".into(),
                category: MemoryCategory::User,
                title: "Rule 1".into(),
                description: "Desc 1".into(),
                body: "Body 1".into(),
                updated_at_secs: 1000,
            })
            .expect("upsert");

        let cfg = AutoDreamConfig::default();
        let dream = AutoDreamConsolidator::new(store.clone(), cfg);
        let t0 = 1_700_000_000;

        // Seed state at t0
        dream
            .save_state(&AutoDreamState {
                last_consolidated_at_secs: t0,
                last_attempt_at_secs: t0,
                sessions_since_last_dream: 5,
            })
            .expect("save state");

        // Gate 1: < 24h blocked
        assert!(matches!(
            dream.try_consolidate(t0 + 3600).expect("gate 1"),
            AutoDreamOutcome::SkippedTooRecent { .. }
        ));

        // Gate 2: throttle blocked
        dream
            .save_state(&AutoDreamState {
                last_consolidated_at_secs: t0,
                last_attempt_at_secs: t0 + AUTODREAM_MIN_INTERVAL_SECS,
                sessions_since_last_dream: 5,
            })
            .expect("save state");
        assert!(matches!(
            dream
                .try_consolidate(t0 + AUTODREAM_MIN_INTERVAL_SECS + 60)
                .expect("gate 2"),
            AutoDreamOutcome::SkippedThrottled { .. }
        ));

        // Gate 3: < 5 sessions blocked
        let t_ready = t0 + AUTODREAM_MIN_INTERVAL_SECS + AUTODREAM_THROTTLE_SECS + 10;
        dream
            .save_state(&AutoDreamState {
                last_consolidated_at_secs: t0,
                last_attempt_at_secs: t0,
                sessions_since_last_dream: 4,
            })
            .expect("save state");
        assert!(matches!(
            dream.try_consolidate(t_ready).expect("gate 3"),
            AutoDreamOutcome::SkippedInsufficientSessions {
                sessions: 4,
                required: 5
            }
        ));

        // Gate 4a: active lock (< 1h) blocks reentry
        dream
            .save_state(&AutoDreamState {
                last_consolidated_at_secs: t0,
                last_attempt_at_secs: t0,
                sessions_since_last_dream: 5,
            })
            .expect("save state");
        let lock_path = store.dir().join(LOCK_FILENAME);
        let active_lock = serde_json::to_string(&AutoDreamLockPayload {
            pid: 99999,
            acquired_at_secs: t_ready - 100,
        })
        .expect("json");
        fs::write(&lock_path, active_lock).expect("write active lock");
        assert!(matches!(
            dream.try_consolidate(t_ready).expect("gate 4a"),
            AutoDreamOutcome::SkippedLocked { .. }
        ));

        // Gate 4b: stale lock (>= 1h) is recovered and consolidation succeeds
        let stale_lock = serde_json::to_string(&AutoDreamLockPayload {
            pid: 99999,
            acquired_at_secs: t_ready - AUTODREAM_STALE_LOCK_SECS - 5,
        })
        .expect("json");
        fs::write(&lock_path, stale_lock).expect("write stale lock");
        // Reset attempt timestamp past throttle after Gate 4a
        dream
            .save_state(&AutoDreamState {
                last_consolidated_at_secs: t0,
                last_attempt_at_secs: t0,
                sessions_since_last_dream: 5,
            })
            .expect("save state");

        let outcome = dream.try_consolidate(t_ready).expect("gate 4b");
        assert_eq!(
            outcome,
            AutoDreamOutcome::Consolidated {
                entries_count: 1,
                recovered_stale_lock: true
            }
        );
        assert!(!lock_path.exists());
        assert_eq!(dream.load_state().sessions_since_last_dream, 0);
    }

    #[tokio::test]
    async fn post_turn_extractor_prevents_overlapping_runs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());
        let extractor = PostTurnMemoryExtractor::new(store.clone());

        // Simulate an already-running extraction
        extractor.in_flight.store(true, Ordering::SeqCst);
        let skipped = extractor.try_spawn(
            vec![Message::user("Remember: always run cargo test")],
            1_700_000_000,
        );
        assert!(
            skipped.is_none(),
            "overlap protection must skip concurrent extraction"
        );

        // Release and run normally
        extractor.in_flight.store(false, Ordering::SeqCst);
        let handle = extractor
            .try_spawn(
                vec![Message::user("Remember: always run cargo test")],
                1_700_000_000,
            )
            .expect("should spawn when idle");
        let written = handle.await.expect("join");
        assert_eq!(written, 1);
        assert!(!extractor.is_in_flight());
        assert!(
            store
                .load_index()
                .expect("index")
                .contains("Remember: always run cargo test")
        );
    }

    #[test]
    fn load_entries_skips_malformed_md_files_without_aborting() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());
        store
            .upsert_entry(&MemoryEntry {
                slug: "build".to_owned(),
                title: "Use cargo test".to_owned(),
                description: "Run cargo test before commit".to_owned(),
                category: MemoryCategory::Project,
                updated_at_secs: 1_700_000_000,
                body: "Always run cargo test before commit.".to_owned(),
            })
            .expect("upsert valid");
        std::fs::write(
            store.dir().join("corrupt.md"),
            "not valid frontmatter at all",
        )
        .expect("write corrupt");

        let entries = store.load_entries().expect("load should skip malformed");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].slug, "build");
        let index = store.rebuild_index().expect("rebuild index");
        assert!(index.contains("build.md"));
    }

    #[test]
    fn durability_filter_keeps_project_invariants_and_rejects_ephemeral_noise() {
        let keep = [
            "Forbid unsafe_code across all crates",
            "Keep JSONL session schema backward-compatible",
            "Always listen on port 8080 with 30s timeout",
            "禁止修改已有公开 API 签名，保持向后兼容",
            "orangeagent-harness must never depend on orangeagent-spine",
        ];
        for item in keep {
            assert!(
                is_durable_cross_session_constraint(item),
                "expected durable constraint to be kept: `{item}`"
            );
        }

        let reject = [
            "Do not touch line 42 of src/foo.rs",
            "Must fix crates/foo/src/bar.rs:128",
            "不要修改 /tmp/debug.log",
            "本轮先跳过 clippy 检查",
            "Updated README.md",
            "Should we use port 8080?",
            "第 15 行不要改",
        ];
        for item in reject {
            assert!(
                !is_durable_cross_session_constraint(item),
                "expected ephemeral/noisy item to be rejected: `{item}`"
            );
        }
    }

    #[test]
    fn sync_sticky_constraints_deduplicates_across_sessions_and_is_idempotent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());

        let turn1 = vec![
            StickyConstraint {
                id: "c1".into(),
                text: "Forbid unsafe_code across all crates.".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
            StickyConstraint {
                id: "c2".into(),
                text: "Keep JSONL session schema backward-compatible".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
            StickyConstraint {
                id: "c3".into(),
                text: "Do not touch line 42 of src/foo.rs".into(),
                source_turn: 1,
                status: ConstraintStatus::Active,
            },
        ];
        let r1 = store
            .sync_sticky_constraints(&turn1, 1_700_000_100)
            .expect("sync 1");
        assert_eq!(r1.added, 2);
        assert_eq!(r1.filtered_out, 1);
        assert_eq!(r1.total_active, 2);
        assert!(r1.changed);

        let index = store.load_index().expect("MEMORY.md");
        let sticky_lines: Vec<_> = index
            .lines()
            .filter(|l| l.contains("sticky-constraints.md"))
            .collect();
        assert_eq!(sticky_lines.len(), 1);
        assert!(sticky_lines[0].contains("Forbid unsafe_code"));
        assert!(!index.contains("line 42"));

        let turn2 = vec![
            StickyConstraint {
                id: "c1".into(),
                text: "  forbid unsafe_code   across all crates ".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
            StickyConstraint {
                id: "c2".into(),
                text: "keep jsonl session schema backward-compatible!".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
        ];
        let r2 = store
            .sync_sticky_constraints(&turn2, 1_700_000_999)
            .expect("sync 2");
        assert_eq!(r2.added, 0);
        assert_eq!(r2.deduplicated, 2);
        assert!(!r2.changed);

        let raw = std::fs::read_to_string(store.dir().join("sticky-constraints.md")).expect("read");
        let parsed = parse_memory_file(STICKY_CONSTRAINTS_MEMORY_SLUG, &raw).expect("parse");
        assert_eq!(parsed.updated_at_secs, 1_700_000_100);
    }

    #[test]
    fn sync_sticky_constraints_retires_superseded_and_resolves_replacement_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());

        let turn1 = vec![
            StickyConstraint {
                id: "c1".into(),
                text: "Always listen on port 8080".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
            StickyConstraint {
                id: "c2".into(),
                text: "Forbid unsafe_code across all crates".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
        ];
        store
            .sync_sticky_constraints(&turn1, 1_700_000_100)
            .expect("turn 1");

        let turn2 = vec![
            StickyConstraint {
                id: "c1".into(),
                text: "Always listen on port 8080".into(),
                source_turn: 0,
                status: ConstraintStatus::Superseded {
                    by_id: "c3".into(),
                    reason: "switched to 9090".into(),
                },
            },
            StickyConstraint {
                id: "c2".into(),
                text: "Forbid unsafe_code across all crates".into(),
                source_turn: 0,
                status: ConstraintStatus::Active,
            },
            StickyConstraint {
                id: "c3".into(),
                text: "Always listen on port 9090".into(),
                source_turn: 1,
                status: ConstraintStatus::Active,
            },
            StickyConstraint {
                id: "c4".into(),
                text: "Must fix src/a.rs:10".into(),
                source_turn: 1,
                status: ConstraintStatus::Superseded {
                    by_id: "c3".into(),
                    reason: "never persisted".into(),
                },
            },
        ];
        let r2 = store
            .sync_sticky_constraints(&turn2, 1_700_000_200)
            .expect("turn 2");
        assert_eq!(r2.added, 1);
        assert_eq!(r2.retired, 1);
        assert_eq!(r2.total_active, 2);
        assert_eq!(r2.total_retired, 1);
        assert!(r2.changed);

        let raw = std::fs::read_to_string(store.dir().join("sticky-constraints.md")).expect("read");
        let (active, retired) = parse_sticky_constraints_body(
            &parse_memory_file(STICKY_CONSTRAINTS_MEMORY_SLUG, &raw)
                .expect("parse")
                .body,
        );
        assert_eq!(active.len(), 2);
        assert!(active.iter().any(|a| a.text.contains("9090")));
        assert!(!active.iter().any(|a| a.text.contains("8080")));
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].reason, "switched to 9090");
        assert_eq!(
            retired[0].replaced_by.as_deref(),
            Some("Always listen on port 9090")
        );

        let index = store.load_index().expect("MEMORY.md");
        assert!(index.contains("9090"));
        assert!(!index.contains("8080"));
    }

    #[test]
    fn sync_sticky_constraints_all_retired_and_reactivation_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());

        let c1_active = vec![StickyConstraint {
            id: "c1".into(),
            text: "Always enforce strict clippy lints".into(),
            source_turn: 0,
            status: ConstraintStatus::Active,
        }];
        store
            .sync_sticky_constraints(&c1_active, 1_700_000_100)
            .expect("add");

        let c1_retired = vec![StickyConstraint {
            id: "c1".into(),
            text: "Always enforce strict clippy lints".into(),
            source_turn: 0,
            status: ConstraintStatus::Superseded {
                by_id: String::new(),
                reason: "temporarily relaxed".into(),
            },
        }];
        let r_retire = store
            .sync_sticky_constraints(&c1_retired, 1_700_000_200)
            .expect("retire");
        assert_eq!(r_retire.total_active, 0);
        assert_eq!(r_retire.total_retired, 1);

        let index = store.load_index().expect("MEMORY.md");
        assert!(index.contains("0 active cross-session constraints (1 retired)"));
        let raw = std::fs::read_to_string(store.dir().join("sticky-constraints.md")).expect("read");
        assert!(raw.contains("_None._"));

        let c1_reactivated = vec![StickyConstraint {
            id: "c2".into(),
            text: "always enforce strict clippy lints.".into(),
            source_turn: 2,
            status: ConstraintStatus::Active,
        }];
        let r_reactivate = store
            .sync_sticky_constraints(&c1_reactivated, 1_700_000_300)
            .expect("reactivate");
        assert_eq!(r_reactivate.added, 1);
        assert_eq!(r_reactivate.total_active, 1);
        assert_eq!(r_reactivate.total_retired, 0);

        let raw_after =
            std::fs::read_to_string(store.dir().join("sticky-constraints.md")).expect("read");
        assert!(!raw_after.contains("## Retired (Superseded)"));
    }

    #[test]
    fn sync_sticky_constraints_noop_does_not_create_memory_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = MemoryDirStore::for_workspace(dir.path());

        let r_empty = store
            .sync_sticky_constraints(&[], 1_700_000_100)
            .expect("empty");
        assert!(!r_empty.changed);
        assert!(!store.dir().exists());

        let ephemeral = vec![StickyConstraint {
            id: "c1".into(),
            text: "Do not touch line 42 of src/foo.rs".into(),
            source_turn: 0,
            status: ConstraintStatus::Active,
        }];
        let r_eph = store
            .sync_sticky_constraints(&ephemeral, 1_700_000_100)
            .expect("ephemeral");
        assert!(!r_eph.changed);
        assert_eq!(r_eph.filtered_out, 1);
        assert!(!store.dir().exists());
    }
}
