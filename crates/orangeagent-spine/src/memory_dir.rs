use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use orangeagent_ai::{ContentBlock, Message, Role};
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

const INDEX_FILENAME: &str = "MEMORY.md";
const LOCK_FILENAME: &str = ".autodream.lock";
const STATE_FILENAME: &str = ".autodream_state.json";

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
            let mut written = 0usize;
            for entry in candidates {
                if store.upsert_entry(&entry).is_ok() {
                    written += 1;
                }
            }
            written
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
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("memory"),
        std::process::id()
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
        for i in 0..220 {
            store
                .upsert_entry(&MemoryEntry {
                    slug: format!("note-{i:03}"),
                    category: MemoryCategory::Project,
                    title: format!("Note {i}"),
                    description: format!("Short desc {i}"),
                    body: "body".into(),
                    updated_at_secs: 100,
                })
                .expect("upsert");
        }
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
}
