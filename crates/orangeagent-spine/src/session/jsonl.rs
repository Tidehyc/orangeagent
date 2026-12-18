use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use orangeagent_ai::{Message, TokenUsage};
use orangeagent_core::{
    ConstraintStatus, RecalledSpan, RecalledSpanEntry, STICKY_LEDGER_HEADING, SpanRecallSink,
    StickyConstraint, parse_compaction_prefix,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current JSONL session schema version.
pub const SESSION_SCHEMA_VERSION: u32 = 1;

/// Errors returned by [`JsonlSessionStore`].
#[derive(Debug, Error)]
pub enum SessionStoreError {
    #[error("session I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("session serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("corrupted JSONL entry at line {line}: {message}")]
    CorruptedEntry { line: usize, message: String },

    #[error("unknown session entry id `{0}`")]
    UnknownEntry(String),

    #[error("parent cycle detected at entry id `{0}`")]
    CycleDetected(String),

    #[error("invalid session operation: {0}")]
    InvalidOperation(String),
}

/// Payload variant stored in a single append-only JSONL [`SessionEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EntryKind {
    /// Root metadata entry written once when a session is created.
    SessionHeader {
        schema_version: u32,
        session_id: String,
        workspace_root: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },

    /// A conversation turn message (`User`, `Assistant`, `Tool`, or `System`).
    Message {
        message: Message,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<TokenUsage>,
        /// Optional Shadow-Git checkpoint commit SHA captured at this point (Phase M2).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_sha: Option<String>,
    },

    /// Context compaction boundary (Phase M2/M5.5): replaces older history with a structured
    /// summary while preserving the protected tail starting at `first_kept_entry_id`.
    Compaction {
        summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_kept_entry_id: Option<String>,
        tokens_before: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        span_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tier: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        covered_from_entry_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        covered_to_entry_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sticky_constraints: Option<Vec<StickyConstraint>>,
    },

    /// Non-destructive branch switch marker (`/branch` or `/tree`).
    ///
    /// Moves `active_leaf_id` back to `target_leaf_id` so subsequent appends fork from that
    /// ancestor without deleting the previous branch.
    BranchSwitch {
        target_leaf_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },

    /// Session metadata update (such as updating the human-readable title).
    Metadata {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
}

/// One line in an append-only tree-structured session JSONL file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionEntry {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub timestamp_ms: u64,
    pub kind: EntryKind,
}

/// Optional `v5` span and sticky-constraints metadata attached to [`EntryKind::Compaction`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionSpanMeta {
    pub span_id: Option<String>,
    pub tier: Option<u8>,
    pub covered_from_entry_id: Option<String>,
    pub covered_to_entry_id: Option<String>,
    pub sticky_constraints: Option<Vec<StickyConstraint>>,
}

/// Summary of opening a JSONL session file, including crash-recovery repair telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadReport {
    pub entries_loaded: usize,
    pub truncated_tail_bytes: u64,
    pub repaired: bool,
}

/// Tree-structured, append-only JSONL session store (Source of Truth).
///
/// Every entry carries `(id, parent_id)` so conversations form a DAG/tree supporting
/// non-destructive `/branch` forks and `/tree` time travel. Opening a file automatically
/// detects and truncates a half-written trailing line left behind by a crash or `SIGKILL`,
/// while failing loudly on mid-file corruption.
#[derive(Debug)]
pub struct JsonlSessionStore {
    path: PathBuf,
    entries: HashMap<String, SessionEntry>,
    order: Vec<String>,
    session_id: Option<String>,
    workspace_root: Option<String>,
    title: Option<String>,
    active_leaf_id: Option<String>,
    next_seq: u64,
    load_report: LoadReport,
}

impl JsonlSessionStore {
    /// Create a brand-new JSONL session file and write its root [`EntryKind::SessionHeader`].
    pub fn create(
        path: impl AsRef<Path>,
        session_id: impl Into<String>,
        workspace_root: impl Into<String>,
        title: Option<String>,
    ) -> Result<Self, SessionStoreError> {
        let path = path.as_ref().to_path_buf();
        if path.exists() {
            return Err(SessionStoreError::InvalidOperation(format!(
                "session file `{}` already exists",
                path.display()
            )));
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        // Create the empty file first.
        File::create(&path)?;

        let mut store = Self {
            path,
            entries: HashMap::new(),
            order: Vec::new(),
            session_id: None,
            workspace_root: None,
            title: None,
            active_leaf_id: None,
            next_seq: 1,
            load_report: LoadReport::default(),
        };

        let header = EntryKind::SessionHeader {
            schema_version: SESSION_SCHEMA_VERSION,
            session_id: session_id.into(),
            workspace_root: workspace_root.into(),
            title,
        };
        store.append_entry(None, header)?;
        Ok(store)
    }

    /// Open an existing JSONL session file, automatically repairing a crash-truncated last line.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SessionStoreError> {
        Self::open_with_repair(path, true)
    }

    /// Open an existing JSONL session file strictly read-only without truncating or modifying
    /// the underlying file on disk.
    pub fn open_readonly(path: impl AsRef<Path>) -> Result<Self, SessionStoreError> {
        Self::open_with_repair(path, false)
    }

    fn open_with_repair(
        path: impl AsRef<Path>,
        repair_tail: bool,
    ) -> Result<Self, SessionStoreError> {
        let path = path.as_ref().to_path_buf();
        let mut raw = Vec::new();
        File::open(&path)?.read_to_end(&mut raw)?;

        let mut store = Self {
            path: path.clone(),
            entries: HashMap::new(),
            order: Vec::new(),
            session_id: None,
            workspace_root: None,
            title: None,
            active_leaf_id: None,
            next_seq: 1,
            load_report: LoadReport::default(),
        };

        let parsed = parse_jsonl_with_tail_recovery(&raw)?;
        if parsed.repaired && repair_tail {
            truncate_file(&path, parsed.valid_prefix_bytes)?;
        }

        for entry in parsed.entries {
            store.apply_in_memory(entry);
        }

        store.load_report = LoadReport {
            entries_loaded: store.order.len(),
            truncated_tail_bytes: parsed.truncated_tail_bytes,
            repaired: parsed.repaired,
        };

        Ok(store)
    }

    /// Open `path` if it exists, otherwise create a new session file with the given metadata.
    pub fn open_or_create(
        path: impl AsRef<Path>,
        session_id: impl Into<String>,
        workspace_root: impl Into<String>,
        title: Option<String>,
    ) -> Result<Self, SessionStoreError> {
        if path.as_ref().exists() {
            Self::open(path)
        } else {
            Self::create(path, session_id, workspace_root, title)
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    pub fn workspace_root(&self) -> Option<&str> {
        self.workspace_root.as_deref()
    }

    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    pub fn active_leaf_id(&self) -> Option<&str> {
        self.active_leaf_id.as_deref()
    }

    pub fn load_report(&self) -> &LoadReport {
        &self.load_report
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&SessionEntry> {
        self.entries.get(id)
    }

    /// Iterate all entries in exact append order (used for SQLite index rebuilds).
    pub fn entries(&self) -> impl Iterator<Item = &SessionEntry> {
        self.order.iter().filter_map(|id| self.entries.get(id))
    }

    /// Append a conversation [`Message`] as a child of the current `active_leaf_id`.
    pub fn append_message(
        &mut self,
        message: Message,
        model: Option<String>,
        usage: Option<TokenUsage>,
        checkpoint_sha: Option<String>,
    ) -> Result<&SessionEntry, SessionStoreError> {
        let parent_id = self.active_leaf_id.clone();
        self.append_entry(
            parent_id,
            EntryKind::Message {
                message,
                model,
                usage,
                checkpoint_sha,
            },
        )
    }

    /// Append a compaction boundary node as a child of the current `active_leaf_id`.
    pub fn append_compaction(
        &mut self,
        summary: impl Into<String>,
        first_kept_entry_id: Option<String>,
        tokens_before: u64,
    ) -> Result<&SessionEntry, SessionStoreError> {
        self.append_compaction_with_span(
            summary,
            first_kept_entry_id,
            tokens_before,
            CompactionSpanMeta::default(),
        )
    }

    /// Append a `v5` compaction boundary node with optional span and sticky-constraint metadata.
    pub fn append_compaction_with_span(
        &mut self,
        summary: impl Into<String>,
        first_kept_entry_id: Option<String>,
        tokens_before: u64,
        span_meta: CompactionSpanMeta,
    ) -> Result<&SessionEntry, SessionStoreError> {
        if let Some(ref kept_id) = first_kept_entry_id
            && !self.entries.contains_key(kept_id)
        {
            return Err(SessionStoreError::UnknownEntry(kept_id.clone()));
        }
        if let Some(ref from_id) = span_meta.covered_from_entry_id
            && !self.entries.contains_key(from_id)
        {
            return Err(SessionStoreError::UnknownEntry(from_id.clone()));
        }
        if let Some(ref to_id) = span_meta.covered_to_entry_id
            && !self.entries.contains_key(to_id)
        {
            return Err(SessionStoreError::UnknownEntry(to_id.clone()));
        }

        let parent_id = self.active_leaf_id.clone();
        self.append_entry(
            parent_id,
            EntryKind::Compaction {
                summary: summary.into(),
                first_kept_entry_id,
                tokens_before,
                span_id: span_meta.span_id,
                tier: span_meta.tier,
                covered_from_entry_id: span_meta.covered_from_entry_id,
                covered_to_entry_id: span_meta.covered_to_entry_id,
                sticky_constraints: span_meta.sticky_constraints,
            },
        )
    }

    /// Non-destructively switch `active_leaf_id` to `target_leaf_id` so subsequent messages fork
    /// from that node while preserving all existing branches.
    pub fn switch_branch(
        &mut self,
        target_leaf_id: impl Into<String>,
        label: Option<String>,
    ) -> Result<&SessionEntry, SessionStoreError> {
        let target = target_leaf_id.into();
        let Some(target_entry) = self.entries.get(&target) else {
            return Err(SessionStoreError::UnknownEntry(target));
        };
        if matches!(
            target_entry.kind,
            EntryKind::BranchSwitch { .. } | EntryKind::Metadata { .. }
        ) {
            return Err(SessionStoreError::InvalidOperation(format!(
                "entry `{target}` is a control entry and cannot be a branch target"
            )));
        }

        let parent_id = Some(target.clone());
        self.append_entry(
            parent_id,
            EntryKind::BranchSwitch {
                target_leaf_id: target,
                label,
            },
        )
    }

    /// Append a metadata entry updating the session title.
    pub fn update_title(
        &mut self,
        title: impl Into<String>,
    ) -> Result<&SessionEntry, SessionStoreError> {
        let parent_id = self.active_leaf_id.clone();
        self.append_entry(
            parent_id,
            EntryKind::Metadata {
                title: Some(title.into()),
            },
        )
    }

    /// Reconstruct the root-to-leaf chain of entries ending at `leaf_id` (or `active_leaf_id`).
    pub fn branch_entries(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<&SessionEntry>, SessionStoreError> {
        let Some(start_id) = leaf_id.or(self.active_leaf_id.as_deref()) else {
            return Ok(Vec::new());
        };

        let mut chain = Vec::new();
        let mut visited = HashSet::new();
        let mut cursor = Some(start_id);

        while let Some(id) = cursor {
            if !visited.insert(id) {
                return Err(SessionStoreError::CycleDetected(id.to_owned()));
            }
            let entry = self
                .entries
                .get(id)
                .ok_or_else(|| SessionStoreError::UnknownEntry(id.to_owned()))?;
            chain.push(entry);
            cursor = entry.parent_id.as_deref();
        }

        chain.reverse();
        Ok(chain)
    }

    /// Reconstruct the ordered [`Message`] list for LLM context along `leaf_id` (or `active_leaf_id`).
    ///
    /// If the branch contains [`EntryKind::Compaction`] entries, reconstruction starts at the
    /// most recent compaction summary, followed by any protected tail starting from
    /// `first_kept_entry_id` and all messages appended after the compaction node.
    pub fn branch_messages(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<Message>, SessionStoreError> {
        let chain = self.branch_entries(leaf_id)?;

        let latest_compaction =
            chain
                .iter()
                .enumerate()
                .rev()
                .find_map(|(idx, entry)| match &entry.kind {
                    EntryKind::Compaction {
                        summary,
                        first_kept_entry_id,
                        sticky_constraints,
                        ..
                    } => Some((
                        idx,
                        summary.as_str(),
                        first_kept_entry_id.as_deref(),
                        sticky_constraints.as_deref(),
                    )),
                    _ => None,
                });

        let mut messages = Vec::new();

        if let Some((compaction_idx, summary, first_kept, sticky_constraints)) = latest_compaction {
            let rendered_summary =
                render_compaction_with_sticky_ledger(summary, sticky_constraints);
            messages.push(Message::user(format!(
                "<compaction_summary>\n{rendered_summary}\n</compaction_summary>"
            )));

            if let Some(kept_id) = first_kept
                && let Some(kept_idx) = chain[..compaction_idx]
                    .iter()
                    .position(|entry| entry.id == kept_id)
            {
                for entry in &chain[kept_idx..compaction_idx] {
                    if let EntryKind::Message { message, .. } = &entry.kind {
                        messages.push(message.clone());
                    }
                }
            }

            for entry in &chain[compaction_idx + 1..] {
                if let EntryKind::Message { message, .. } = &entry.kind {
                    messages.push(message.clone());
                }
            }
            return Ok(messages);
        }

        for entry in chain {
            if let EntryKind::Message { message, .. } = &entry.kind {
                messages.push(message.clone());
            }
        }
        Ok(messages)
    }

    /// Return `(had_prior_compaction, entry_ids)` for all active `EntryKind::Message` nodes
    /// since the latest [`EntryKind::Compaction`] on `leaf_id` (or `active_leaf_id`).
    pub fn active_message_entry_ids_since_last_compaction(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<(bool, Vec<String>), SessionStoreError> {
        let chain = self.branch_entries(leaf_id)?;
        let latest_compaction =
            chain
                .iter()
                .enumerate()
                .rev()
                .find_map(|(idx, entry)| match &entry.kind {
                    EntryKind::Compaction {
                        first_kept_entry_id,
                        ..
                    } => Some((idx, first_kept_entry_id.as_deref())),
                    _ => None,
                });

        let mut ids = Vec::new();
        if let Some((compaction_idx, first_kept)) = latest_compaction {
            if let Some(kept_id) = first_kept
                && let Some(kept_idx) = chain[..compaction_idx]
                    .iter()
                    .position(|entry| entry.id == kept_id)
            {
                for entry in &chain[kept_idx..compaction_idx] {
                    if matches!(entry.kind, EntryKind::Message { .. }) {
                        ids.push(entry.id.clone());
                    }
                }
            }
            for entry in &chain[compaction_idx + 1..] {
                if matches!(entry.kind, EntryKind::Message { .. }) {
                    ids.push(entry.id.clone());
                }
            }
            return Ok((true, ids));
        }

        for entry in chain {
            if matches!(entry.kind, EntryKind::Message { .. }) {
                ids.push(entry.id.clone());
            }
        }
        Ok((false, ids))
    }

    /// Return the latest persisted `sticky_constraints` from [`EntryKind::Compaction`] along
    /// `leaf_id` (or `active_leaf_id`).
    pub fn latest_sticky_constraints(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<StickyConstraint>, SessionStoreError> {
        let chain = self.branch_entries(leaf_id)?;
        Ok(chain
            .iter()
            .rev()
            .find_map(|entry| match &entry.kind {
                EntryKind::Compaction {
                    sticky_constraints: Some(items),
                    ..
                } => Some(items.clone()),
                _ => None,
            })
            .unwrap_or_default())
    }

    /// Recall the raw persisted messages covered by `span_id` along the active branch.
    #[allow(clippy::too_many_lines)]
    pub fn recall_span(
        &self,
        span_id: &str,
        max_entries: usize,
    ) -> Result<Option<RecalledSpan>, SessionStoreError> {
        let chain = self.branch_entries(None)?;

        let mut resolved: Option<(u8, Option<String>, Option<String>)> =
            chain.iter().rev().find_map(|entry| match &entry.kind {
                EntryKind::Compaction {
                    span_id: Some(sid),
                    tier,
                    covered_from_entry_id,
                    covered_to_entry_id,
                    ..
                } if sid == span_id => Some((
                    tier.unwrap_or(1),
                    covered_from_entry_id.clone(),
                    covered_to_entry_id.clone(),
                )),
                _ => None,
            });

        if resolved.is_none() {
            resolved = chain.iter().rev().find_map(|entry| match &entry.kind {
                EntryKind::Compaction { summary, .. } => {
                    let (_, spans) = parse_compaction_prefix(summary)?;
                    spans
                        .into_iter()
                        .find(|s| s.span_id == span_id)
                        .map(|s| (s.tier, s.covered_from_entry_id, s.covered_to_entry_id))
                }
                _ => None,
            });
        }

        if let Some((lo, hi)) = parse_rollup_span_bounds(span_id) {
            let needs_backfill = resolved
                .as_ref()
                .is_none_or(|(_, from, to)| from.is_none() || to.is_none());
            if needs_backfill {
                let (bf_from, bf_to) = resolve_rollup_bounds_from_chain(&chain, lo, hi);
                match &mut resolved {
                    Some((tier, from, to)) => {
                        *tier = 2;
                        if from.is_none() {
                            *from = bf_from;
                        }
                        if to.is_none() {
                            *to = bf_to;
                        }
                    }
                    None if bf_from.is_some() || bf_to.is_some() => {
                        resolved = Some((2, bf_from, bf_to));
                    }
                    None => {}
                }
            }
        }

        let Some((tier, covered_from, covered_to)) = resolved else {
            return Ok(None);
        };

        if covered_from.is_none() && covered_to.is_none() {
            return Ok(Some(RecalledSpan {
                span_id: span_id.to_owned(),
                tier,
                covered_from_entry_id: None,
                covered_to_entry_id: None,
                entries: Vec::new(),
                total_entries: 0,
                truncated: false,
            }));
        }

        let from_idx = match &covered_from {
            Some(id) => chain
                .iter()
                .position(|e| e.id == *id)
                .ok_or_else(|| SessionStoreError::UnknownEntry(id.clone()))?,
            None => 0,
        };
        let to_idx = match &covered_to {
            Some(id) => chain
                .iter()
                .position(|e| e.id == *id)
                .ok_or_else(|| SessionStoreError::UnknownEntry(id.clone()))?,
            None => chain.len().saturating_sub(1),
        };
        if from_idx > to_idx {
            return Err(SessionStoreError::InvalidOperation(format!(
                "span `{span_id}` has inverted entry bounds ({from_idx} > {to_idx})"
            )));
        }

        let mut entries: Vec<RecalledSpanEntry> = chain[from_idx..=to_idx]
            .iter()
            .filter_map(|entry| match &entry.kind {
                EntryKind::Message { message, .. } => Some(RecalledSpanEntry {
                    entry_id: entry.id.clone(),
                    timestamp_ms: entry.timestamp_ms,
                    message: message.clone(),
                }),
                _ => None,
            })
            .collect();
        let total_entries = entries.len();
        let truncated = total_entries > max_entries;
        entries.truncate(max_entries);

        Ok(Some(RecalledSpan {
            span_id: span_id.to_owned(),
            tier,
            covered_from_entry_id: covered_from,
            covered_to_entry_id: covered_to,
            entries,
            total_entries,
            truncated,
        }))
    }

    /// Return all direct content children (`Message` / `Compaction`) of `parent_id`.
    pub fn children_of(&self, parent_id: &str) -> Vec<&SessionEntry> {
        self.entries()
            .filter(|entry| {
                is_tree_node(&entry.kind) && entry.parent_id.as_deref() == Some(parent_id)
            })
            .collect()
    }

    /// Return all conversation tree leaf IDs (tree nodes that have no content children).
    pub fn leaf_ids(&self) -> Vec<String> {
        let mut parents_with_children: HashSet<&str> = HashSet::new();
        for entry in self.entries() {
            if is_tree_node(&entry.kind)
                && let Some(ref pid) = entry.parent_id
            {
                parents_with_children.insert(pid.as_str());
            }
        }

        self.entries()
            .filter(|entry| {
                is_tree_node(&entry.kind) && !parents_with_children.contains(entry.id.as_str())
            })
            .map(|entry| entry.id.clone())
            .collect()
    }

    fn append_entry(
        &mut self,
        parent_id: Option<String>,
        kind: EntryKind,
    ) -> Result<&SessionEntry, SessionStoreError> {
        let id = self.allocate_id();
        let entry = SessionEntry {
            id: id.clone(),
            parent_id,
            timestamp_ms: now_ms(),
            kind,
        };

        append_line_durable(&self.path, &entry)?;
        self.apply_in_memory(entry);

        self.entries
            .get(&id)
            .ok_or(SessionStoreError::UnknownEntry(id))
    }

    fn allocate_id(&mut self) -> String {
        loop {
            let candidate = format!("e{:06}", self.next_seq);
            self.next_seq = self.next_seq.saturating_add(1);
            if !self.entries.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    fn apply_in_memory(&mut self, entry: SessionEntry) {
        if let Some(num) = parse_seq_id(&entry.id) {
            self.next_seq = self.next_seq.max(num.saturating_add(1));
        }

        match &entry.kind {
            EntryKind::SessionHeader {
                session_id,
                workspace_root,
                title,
                ..
            } => {
                self.session_id = Some(session_id.clone());
                self.workspace_root = Some(workspace_root.clone());
                if title.is_some() {
                    self.title.clone_from(title);
                }
                self.active_leaf_id = Some(entry.id.clone());
            }
            EntryKind::Message { .. } | EntryKind::Compaction { .. } => {
                self.active_leaf_id = Some(entry.id.clone());
            }
            EntryKind::BranchSwitch { target_leaf_id, .. } => {
                if self.entries.contains_key(target_leaf_id) {
                    self.active_leaf_id = Some(target_leaf_id.clone());
                }
            }
            EntryKind::Metadata { title } => {
                if title.is_some() {
                    self.title.clone_from(title);
                }
            }
        }

        let id = entry.id.clone();
        if !self.entries.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.entries.insert(id, entry);
    }
}

fn render_compaction_with_sticky_ledger(
    summary: &str,
    sticky_constraints: Option<&[StickyConstraint]>,
) -> String {
    let Some(items) = sticky_constraints else {
        return summary.to_owned();
    };
    if summary.contains(STICKY_LEDGER_HEADING) {
        return summary.to_owned();
    }
    let active: Vec<&StickyConstraint> = items
        .iter()
        .filter(|it| matches!(it.status, ConstraintStatus::Active) && !it.text.trim().is_empty())
        .collect();
    if active.is_empty() {
        return summary.to_owned();
    }
    let mut header = String::from(STICKY_LEDGER_HEADING);
    for item in active {
        header.push_str("\n- [");
        header.push_str(&item.id);
        header.push_str("] ");
        header.push_str(item.text.trim());
    }
    if summary.trim().is_empty() {
        header
    } else {
        format!("{header}\n\n{summary}")
    }
}

fn parse_rollup_span_bounds(span_id: &str) -> Option<(usize, usize)> {
    let rest = span_id.strip_prefix("rollup-span-")?;
    let (lo_str, hi_str) = rest.split_once("..span-")?;
    let lo = lo_str.parse::<usize>().ok()?;
    let hi = hi_str.parse::<usize>().ok()?;
    Some((lo, hi))
}

fn parse_raw_span_num(span_id: &str) -> Option<usize> {
    span_id.strip_prefix("span-")?.parse::<usize>().ok()
}

fn resolve_rollup_bounds_from_chain(
    chain: &[&SessionEntry],
    lo: usize,
    hi: usize,
) -> (Option<String>, Option<String>) {
    let mut min_k: Option<(usize, String)> = None;
    let mut max_k: Option<(usize, String)> = None;

    let mut consider = |k: usize, from: Option<&str>, to: Option<&str>| {
        if k < lo || k > hi {
            return;
        }
        if let Some(f) = from
            && min_k.as_ref().is_none_or(|(mk, _)| k < *mk)
        {
            min_k = Some((k, f.to_owned()));
        }
        if let Some(t) = to
            && max_k.as_ref().is_none_or(|(mk, _)| k >= *mk)
        {
            max_k = Some((k, t.to_owned()));
        }
    };

    for entry in chain {
        if let EntryKind::Compaction {
            summary,
            span_id,
            covered_from_entry_id,
            covered_to_entry_id,
            ..
        } = &entry.kind
        {
            if let Some(sid) = span_id
                && let Some(k) = parse_raw_span_num(sid)
            {
                consider(
                    k,
                    covered_from_entry_id.as_deref(),
                    covered_to_entry_id.as_deref(),
                );
            }
            if let Some((_, spans)) = parse_compaction_prefix(summary) {
                for span in spans {
                    if let Some(k) = parse_raw_span_num(&span.span_id) {
                        consider(
                            k,
                            span.covered_from_entry_id.as_deref(),
                            span.covered_to_entry_id.as_deref(),
                        );
                    }
                }
            }
        }
    }

    (min_k.map(|(_, id)| id), max_k.map(|(_, id)| id))
}

/// Read-only [`SpanRecallSink`] backed by [`JsonlSessionStore::open_readonly`].
#[derive(Debug, Clone)]
pub struct JsonlSpanRecallSink {
    path: PathBuf,
}

impl JsonlSpanRecallSink {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

#[async_trait]
impl SpanRecallSink for JsonlSpanRecallSink {
    async fn recall_span(
        &self,
        span_id: &str,
        max_entries: usize,
    ) -> Result<Option<RecalledSpan>, String> {
        let path = self.path.clone();
        let span_id = span_id.to_owned();
        tokio::task::spawn_blocking(move || {
            let store = JsonlSessionStore::open_readonly(&path).map_err(|err| {
                format!("failed to open session store `{}`: {err}", path.display())
            })?;
            store
                .recall_span(&span_id, max_entries)
                .map_err(|err| format!("failed to recall span `{span_id}`: {err}"))
        })
        .await
        .map_err(|err| format!("span recall task panicked: {err}"))?
    }
}

fn is_tree_node(kind: &EntryKind) -> bool {
    matches!(
        kind,
        EntryKind::SessionHeader { .. } | EntryKind::Message { .. } | EntryKind::Compaction { .. }
    )
}

struct ParsedLog {
    entries: Vec<SessionEntry>,
    valid_prefix_bytes: u64,
    truncated_tail_bytes: u64,
    repaired: bool,
}

fn parse_jsonl_with_tail_recovery(raw: &[u8]) -> Result<ParsedLog, SessionStoreError> {
    let mut entries = Vec::new();
    let mut valid_prefix_bytes = 0usize;
    let mut offset = 0usize;
    let mut line_no = 0usize;

    while offset < raw.len() {
        line_no += 1;
        let line_start = offset;
        let rel_nl = raw[offset..].iter().position(|&b| b == b'\n');
        let line_end = match rel_nl {
            Some(pos) => offset + pos + 1,
            None => raw.len(),
        };
        offset = line_end;

        let line_bytes = &raw[line_start..line_end];
        let trimmed_bytes = trim_ascii_whitespace(line_bytes);
        if trimmed_bytes.is_empty() {
            valid_prefix_bytes = line_end;
            continue;
        }

        let parse_result = std::str::from_utf8(trimmed_bytes)
            .map_err(|err| err.to_string())
            .and_then(|s| serde_json::from_str::<SessionEntry>(s).map_err(|err| err.to_string()));

        match parse_result {
            Ok(entry) => {
                entries.push(entry);
                valid_prefix_bytes = line_end;
            }
            Err(message) => {
                let remaining_non_empty = !trim_ascii_whitespace(&raw[line_end..]).is_empty();
                if remaining_non_empty {
                    return Err(SessionStoreError::CorruptedEntry {
                        line: line_no,
                        message,
                    });
                }

                // Trailing corrupted/partial line (crash or SIGKILL mid-write) -> truncate cleanly.
                let truncated = raw.len().saturating_sub(valid_prefix_bytes);
                return Ok(ParsedLog {
                    entries,
                    valid_prefix_bytes: u64::try_from(valid_prefix_bytes).unwrap_or(u64::MAX),
                    truncated_tail_bytes: u64::try_from(truncated).unwrap_or(u64::MAX),
                    repaired: true,
                });
            }
        }
    }

    Ok(ParsedLog {
        entries,
        valid_prefix_bytes: u64::try_from(valid_prefix_bytes).unwrap_or(u64::MAX),
        truncated_tail_bytes: 0,
        repaired: false,
    })
}

fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if last.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

fn truncate_file(path: &Path, len: u64) -> std::io::Result<()> {
    let file = OpenOptions::new().write(true).open(path)?;
    file.set_len(len)?;
    file.sync_data()?;
    Ok(())
}

fn append_line_durable(path: &Path, entry: &SessionEntry) -> Result<(), SessionStoreError> {
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;

    let len = file.metadata()?.len();
    let needs_leading_newline = if len > 0 {
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0u8; 1];
        file.read_exact(&mut last)?;
        last[0] != b'\n'
    } else {
        false
    };

    let mut payload = String::new();
    if needs_leading_newline {
        payload.push('\n');
    }
    payload.push_str(&serde_json::to_string(entry)?);
    payload.push('\n');

    file.write_all(payload.as_bytes())?;
    file.flush()?;
    file.sync_data()?;
    Ok(())
}

fn parse_seq_id(id: &str) -> Option<u64> {
    id.strip_prefix('e')?.parse::<u64>().ok()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_append_and_reopen_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sessions/s1.jsonl");

        let mut store =
            JsonlSessionStore::create(&path, "sess-1", "/repo", Some("Initial task".into()))
                .expect("create");
        assert_eq!(store.session_id(), Some("sess-1"));
        assert_eq!(store.title(), Some("Initial task"));

        let usage = TokenUsage {
            input_tokens: 120,
            output_tokens: 45,
            cache_read_tokens: 80,
            cache_write_tokens: 0,
            reasoning_tokens: 15,
        };
        store
            .append_message(Message::user("hello"), None, None, None)
            .expect("append user");
        let last_id = store
            .append_message(
                Message::assistant_text("hi there"),
                Some("gpt-4o".into()),
                Some(usage),
                Some("abc1234".into()),
            )
            .expect("append assistant")
            .id
            .clone();
        store.update_title("Renamed task").expect("title");

        let reopened = JsonlSessionStore::open(&path).expect("reopen");
        assert_eq!(reopened.session_id(), Some("sess-1"));
        assert_eq!(reopened.workspace_root(), Some("/repo"));
        assert_eq!(reopened.title(), Some("Renamed task"));
        assert_eq!(reopened.active_leaf_id(), Some(last_id.as_str()));
        assert!(!reopened.load_report().repaired);

        let msgs = reopened.branch_messages(None).expect("messages");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].text_content(), "hello");
        assert_eq!(msgs[1].text_content(), "hi there");
    }

    #[test]
    fn branch_switch_forks_non_destructively_and_reconstructs_both_branches() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("branch.jsonl");

        let mut store =
            JsonlSessionStore::create(&path, "sess-branch", "/repo", None).expect("new");
        let m1 = store
            .append_message(Message::user("root question"), None, None, None)
            .expect("m1")
            .id
            .clone();
        store
            .append_message(Message::assistant_text("approach A"), None, None, None)
            .expect("m2");
        let first_branch_leaf = store
            .append_message(Message::user("A failed"), None, None, None)
            .expect("m3")
            .id
            .clone();

        // Time-travel back to m1 and fork branch B.
        store
            .switch_branch(&m1, Some("try-b".into()))
            .expect("switch");
        assert_eq!(store.active_leaf_id(), Some(m1.as_str()));

        let second_branch_leaf = store
            .append_message(Message::assistant_text("approach B"), None, None, None)
            .expect("m4")
            .id
            .clone();

        // Active branch is B: [root question, approach B].
        let active_msgs = store.branch_messages(None).expect("branch B");
        let active_texts: Vec<String> = active_msgs.iter().map(Message::text_content).collect();
        assert_eq!(active_texts, vec!["root question", "approach B"]);

        // Branch A is still 100% intact on disk and in memory.
        let branch_a_msgs = store
            .branch_messages(Some(&first_branch_leaf))
            .expect("branch A");
        let a_texts: Vec<String> = branch_a_msgs.iter().map(Message::text_content).collect();
        assert_eq!(a_texts, vec!["root question", "approach A", "A failed"]);

        let leaves = store.leaf_ids();
        assert!(leaves.contains(&first_branch_leaf));
        assert!(leaves.contains(&second_branch_leaf));
        assert_eq!(store.children_of(&m1).len(), 2);

        // Reopen verifies BranchSwitch marker persists active leaf across restarts.
        let reopened = JsonlSessionStore::open(&path).expect("reopen");
        assert_eq!(reopened.active_leaf_id(), Some(second_branch_leaf.as_str()));
        let reopened_texts: Vec<String> = reopened
            .branch_messages(None)
            .expect("reopened msgs")
            .iter()
            .map(Message::text_content)
            .collect();
        assert_eq!(reopened_texts, vec!["root question", "approach B"]);
    }

    #[test]
    fn open_repairs_truncated_trailing_line_and_allows_continued_appends() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("crash.jsonl");

        let mut store = JsonlSessionStore::create(&path, "sess-crash", "/repo", None).expect("new");
        store
            .append_message(Message::user("first"), None, None, None)
            .expect("first");
        store
            .append_message(Message::assistant_text("second"), None, None, None)
            .expect("second");

        // Simulate a SIGKILL / power-loss leaving a half-written JSON tail line.
        let mut raw_file = OpenOptions::new().append(true).open(&path).expect("open");
        raw_file
            .write_all(b"{\"id\":\"e000099\",\"parent_id\":\"e000003\",\"kind\":{\"type\":\"mes")
            .expect("corrupt tail");
        drop(raw_file);

        let mut recovered = JsonlSessionStore::open(&path).expect("recover");
        assert!(recovered.load_report().repaired);
        assert!(recovered.load_report().truncated_tail_bytes > 0);
        assert_eq!(recovered.branch_messages(None).expect("msgs").len(), 2);

        // Continued append after self-healing must succeed cleanly.
        recovered
            .append_message(Message::user("third after recovery"), None, None, None)
            .expect("third");

        let clean = JsonlSessionStore::open(&path).expect("reopen clean");
        assert!(!clean.load_report().repaired);
        let texts: Vec<String> = clean
            .branch_messages(None)
            .expect("clean msgs")
            .iter()
            .map(Message::text_content)
            .collect();
        assert_eq!(texts, vec!["first", "second", "third after recovery"]);
    }

    #[test]
    fn open_rejects_corrupted_middle_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bad_mid.jsonl");

        let valid_header = SessionEntry {
            id: "e000001".into(),
            parent_id: None,
            timestamp_ms: 1,
            kind: EntryKind::SessionHeader {
                schema_version: SESSION_SCHEMA_VERSION,
                session_id: "s".into(),
                workspace_root: "/repo".into(),
                title: None,
            },
        };
        let valid_msg = SessionEntry {
            id: "e000002".into(),
            parent_id: Some("e000001".into()),
            timestamp_ms: 2,
            kind: EntryKind::Message {
                message: Message::user("ok"),
                model: None,
                usage: None,
                checkpoint_sha: None,
            },
        };

        let content = format!(
            "{}\n{{not valid json\n{}\n",
            serde_json::to_string(&valid_header).expect("ser1"),
            serde_json::to_string(&valid_msg).expect("ser2"),
        );
        std::fs::write(&path, content).expect("write");

        let err = JsonlSessionStore::open(&path).expect_err("must fail on mid-file corruption");
        assert!(matches!(
            err,
            SessionStoreError::CorruptedEntry { line: 2, .. }
        ));
    }

    #[test]
    fn branch_messages_respects_compaction_boundary_and_protected_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("compact.jsonl");

        let mut store = JsonlSessionStore::create(&path, "sess-c", "/repo", None).expect("new");
        store
            .append_message(Message::user("old 1"), None, None, None)
            .expect("m1");
        store
            .append_message(Message::assistant_text("old 2"), None, None, None)
            .expect("m2");
        let kept_id = store
            .append_message(Message::user("protected tail"), None, None, None)
            .expect("m3")
            .id
            .clone();

        store
            .append_compaction("Earlier we explored the codebase.", Some(kept_id), 12_000)
            .expect("compact");
        store
            .append_message(
                Message::assistant_text("continuing after compact"),
                None,
                None,
                None,
            )
            .expect("m4");

        let msgs = store.branch_messages(None).expect("msgs");
        let texts: Vec<String> = msgs.iter().map(Message::text_content).collect();
        assert_eq!(texts.len(), 3);
        assert!(texts[0].contains("Earlier we explored the codebase."));
        assert_eq!(texts[1], "protected tail");
        assert_eq!(texts[2], "continuing after compact");
    }

    #[test]
    fn branch_entries_detects_parent_cycle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cycle.jsonl");

        let a = SessionEntry {
            id: "a".into(),
            parent_id: Some("b".into()),
            timestamp_ms: 1,
            kind: EntryKind::Message {
                message: Message::user("a"),
                model: None,
                usage: None,
                checkpoint_sha: None,
            },
        };
        let b = SessionEntry {
            id: "b".into(),
            parent_id: Some("a".into()),
            timestamp_ms: 2,
            kind: EntryKind::Message {
                message: Message::user("b"),
                model: None,
                usage: None,
                checkpoint_sha: None,
            },
        };
        let body = format!(
            "{}\n{}\n",
            serde_json::to_string(&a).expect("a"),
            serde_json::to_string(&b).expect("b")
        );
        std::fs::write(&path, body).expect("write");

        let store = JsonlSessionStore::open(&path).expect("open");
        let err = store
            .branch_entries(Some("b"))
            .expect_err("must detect cycle");
        assert!(matches!(err, SessionStoreError::CycleDetected(_)));
    }

    #[test]
    fn step44_legacy_jsonl_compaction_entry_without_v5_fields_loads_losslessly() {
        use orangeagent_core::ConstraintStatus;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("legacy_v4.jsonl");
        let header = r#"{"id":"e1","parent_id":null,"timestamp_ms":1,"kind":{"type":"session_header","schema_version":1,"session_id":"s_legacy","workspace_root":"/tmp"}}"#;
        let legacy_compaction = r#"{"id":"e2","parent_id":"e1","timestamp_ms":2,"kind":{"type":"compaction","summary":"Legacy M2 summary","tokens_before":1200}}"#;
        std::fs::write(&path, format!("{header}\n{legacy_compaction}\n")).expect("write");

        let mut store = JsonlSessionStore::open(&path).expect("open legacy jsonl");
        let entries = store.branch_entries(None).expect("branch entries");
        assert_eq!(entries.len(), 2);
        match &entries[1].kind {
            EntryKind::Compaction {
                summary,
                tokens_before,
                span_id,
                tier,
                sticky_constraints,
                ..
            } => {
                assert_eq!(summary, "Legacy M2 summary");
                assert_eq!(*tokens_before, 1200);
                assert!(span_id.is_none());
                assert!(tier.is_none());
                assert!(sticky_constraints.is_none());
            }
            other => panic!("expected Compaction, got {other:?}"),
        }

        let constraint = StickyConstraint {
            id: "c1".into(),
            text: "NEVER drop auth_token_ttl=300".into(),
            source_turn: 0,
            status: ConstraintStatus::Active,
        };
        store
            .append_compaction_with_span(
                "v5 summary",
                None,
                2400,
                CompactionSpanMeta {
                    span_id: Some("span-2".into()),
                    tier: Some(1),
                    covered_from_entry_id: Some("e1".into()),
                    covered_to_entry_id: Some("e2".into()),
                    sticky_constraints: Some(vec![constraint.clone()]),
                },
            )
            .expect("append v5 compaction");

        let reopened = JsonlSessionStore::open(&path).expect("reopen");
        let entries2 = reopened.branch_entries(None).expect("branch entries 2");
        assert_eq!(entries2.len(), 3);
        match &entries2[2].kind {
            EntryKind::Compaction {
                span_id,
                tier,
                covered_from_entry_id,
                covered_to_entry_id,
                sticky_constraints,
                ..
            } => {
                assert_eq!(span_id.as_deref(), Some("span-2"));
                assert_eq!(*tier, Some(1));
                assert_eq!(covered_from_entry_id.as_deref(), Some("e1"));
                assert_eq!(covered_to_entry_id.as_deref(), Some("e2"));
                assert_eq!(sticky_constraints.as_deref(), Some(&[constraint][..]));
            }
            other => panic!("expected v5 Compaction, got {other:?}"),
        }

        store
            .append_compaction("plain v4", None, 500)
            .expect("append plain v4 compaction");
        let raw_lines = std::fs::read_to_string(&path).expect("read raw jsonl");
        let last_line = raw_lines.lines().last().expect("last line");
        assert!(last_line.contains("\"plain v4\""));
        assert!(!last_line.contains("span_id"));
        assert!(!last_line.contains("\"tier\""));
        assert!(!last_line.contains("sticky_constraints"));
    }

    #[test]
    fn step45_open_readonly_does_not_truncate_corrupted_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("readonly_crash.jsonl");

        let mut store = JsonlSessionStore::create(&path, "sess-ro", "/repo", None).expect("create");
        store
            .append_message(Message::user("valid line"), None, None, None)
            .expect("append");
        drop(store);

        let mut file = OpenOptions::new().append(true).open(&path).expect("open");
        file.write_all(b"{\"id\":\"e000099\",\"broken\":")
            .expect("write partial");
        drop(file);
        let size_before = std::fs::metadata(&path).expect("meta").len();

        let ro = JsonlSessionStore::open_readonly(&path).expect("open_readonly");
        assert!(ro.load_report().repaired);
        assert_eq!(ro.branch_messages(None).expect("msgs").len(), 1);
        let size_after = std::fs::metadata(&path).expect("meta after").len();
        assert_eq!(
            size_before, size_after,
            "open_readonly must not mutate disk"
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step45_recall_span_respects_bounds_truncation_rollup_and_branch_isolation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("recall.jsonl");

        let mut store =
            JsonlSessionStore::create(&path, "sess-recall", "/repo", None).expect("create");
        let m1 = store
            .append_message(Message::user("turn 1 user"), None, None, None)
            .expect("m1")
            .id
            .clone();
        let m2 = store
            .append_message(
                Message::assistant_text("turn 1 assistant"),
                None,
                None,
                None,
            )
            .expect("m2")
            .id
            .clone();
        let m3 = store
            .append_message(Message::user("turn 2 user"), None, None, None)
            .expect("m3")
            .id
            .clone();

        let c1_id = store
            .append_compaction_with_span(
                "<!-- orangeagent:span id=span-1 tier=1 entries=e000002..e000004 tokens_before=100 created_at_ms=1 -->\n### Goal\nPhase 1",
                None,
                100,
                CompactionSpanMeta {
                    span_id: Some("span-1".into()),
                    tier: Some(1),
                    covered_from_entry_id: Some(m1.clone()),
                    covered_to_entry_id: Some(m3.clone()),
                    sticky_constraints: None,
                },
            )
            .expect("c1")
            .id
            .clone();

        let m4 = store
            .append_message(Message::user("turn 3 user"), None, None, None)
            .expect("m4")
            .id
            .clone();
        store
            .append_compaction_with_span(
                "<!-- orangeagent:span id=span-1 tier=1 entries=e000002..e000004 tokens_before=100 created_at_ms=1 -->\n### Goal\nPhase 1\n\n<!-- orangeagent:span id=span-2 tier=1 entries=e000006..e000006 tokens_before=50 created_at_ms=2 -->\n### Goal\nPhase 2",
                None,
                150,
                CompactionSpanMeta {
                    span_id: Some("span-2".into()),
                    tier: Some(1),
                    covered_from_entry_id: Some(m4.clone()),
                    covered_to_entry_id: Some(m4.clone()),
                    sticky_constraints: None,
                },
            )
            .expect("c2");

        // Rollup entry referencing span-1..span-2 without explicit covered_from/to on top-level
        store
            .append_compaction_with_span(
                "<!-- orangeagent:span id=rollup-span-1..span-2 tier=2 entries=-..- tokens_before=150 created_at_ms=3 -->\n### Goal\nRolled up",
                None,
                200,
                CompactionSpanMeta {
                    span_id: Some("rollup-span-1..span-2".into()),
                    tier: Some(2),
                    covered_from_entry_id: None,
                    covered_to_entry_id: None,
                    sticky_constraints: None,
                },
            )
            .expect("c_rollup");

        let recalled = store
            .recall_span("span-1", 10)
            .expect("recall")
            .expect("some");
        assert_eq!(recalled.total_entries, 3);
        assert!(!recalled.truncated);
        assert_eq!(recalled.entries[0].entry_id, m1);
        assert_eq!(recalled.entries[1].entry_id, m2);
        assert_eq!(recalled.entries[2].entry_id, m3);

        let truncated = store
            .recall_span("span-1", 2)
            .expect("trunc")
            .expect("some");
        assert_eq!(truncated.total_entries, 3);
        assert!(truncated.truncated);
        assert_eq!(truncated.entries.len(), 2);

        let rollup = store
            .recall_span("rollup-span-1..span-2", 20)
            .expect("rollup")
            .expect("some");
        assert_eq!(rollup.tier, 2);
        assert_eq!(rollup.covered_from_entry_id.as_deref(), Some(m1.as_str()));
        assert_eq!(rollup.covered_to_entry_id.as_deref(), Some(m4.as_str()));
        assert_eq!(rollup.total_entries, 4);

        assert!(
            store
                .recall_span("span-999", 10)
                .expect("unknown")
                .is_none()
        );

        // Fork back to c1 and verify span-2 is not leaked on the new branch while span-1 remains
        store
            .switch_branch(&c1_id, Some("fork".into()))
            .expect("switch");
        assert!(store.recall_span("span-2", 10).expect("forked").is_none());

        // Verify JsonlSpanRecallSink async wrapper works read-only
        let sink = JsonlSpanRecallSink::new(&path);
        let via_sink = sink
            .recall_span("span-1", 10)
            .await
            .expect("sink ok")
            .expect("span-1");
        assert_eq!(via_sink.total_entries, 3);
    }

    #[test]
    fn step45_branch_messages_restores_sticky_constraints_without_duplication() {
        use orangeagent_core::ConstraintStatus;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sticky.jsonl");
        let mut store =
            JsonlSessionStore::create(&path, "sess-sticky", "/repo", None).expect("create");
        store
            .append_message(Message::user("hi"), None, None, None)
            .expect("m1");

        let c1 = StickyConstraint {
            id: "c1".into(),
            text: "NEVER drop auth_token_ttl=300".into(),
            source_turn: 1,
            status: ConstraintStatus::Active,
        };
        let c2 = StickyConstraint {
            id: "c2".into(),
            text: "Obsolete rule".into(),
            source_turn: 1,
            status: ConstraintStatus::Superseded {
                by_id: "c1".into(),
                reason: "replaced".into(),
            },
        };

        // Summary without STICKY_LEDGER_HEADING -> branch_messages should prepend active items
        store
            .append_compaction_with_span(
                "### Goal\nKeep auth working",
                None,
                500,
                CompactionSpanMeta {
                    span_id: Some("span-1".into()),
                    tier: Some(1),
                    covered_from_entry_id: None,
                    covered_to_entry_id: None,
                    sticky_constraints: Some(vec![c1.clone(), c2.clone()]),
                },
            )
            .expect("compaction 1");
        let msgs = store.branch_messages(None).expect("msgs 1");
        let text = msgs[0].text_content();
        assert!(text.contains(STICKY_LEDGER_HEADING));
        assert!(text.contains("- [c1] NEVER drop auth_token_ttl=300"));
        assert!(!text.contains("Obsolete rule"));

        // Summary already containing STICKY_LEDGER_HEADING -> must not duplicate
        let already = format!(
            "{STICKY_LEDGER_HEADING}\n- [c1] NEVER drop auth_token_ttl=300\n\n### Goal\nKeep auth working"
        );
        store
            .append_compaction_with_span(
                already,
                None,
                600,
                CompactionSpanMeta {
                    span_id: Some("span-1".into()),
                    tier: Some(1),
                    covered_from_entry_id: None,
                    covered_to_entry_id: None,
                    sticky_constraints: Some(vec![c1]),
                },
            )
            .expect("compaction 2");
        let msgs2 = store.branch_messages(None).expect("msgs 2");
        let text2 = msgs2[0].text_content();
        assert_eq!(text2.matches(STICKY_LEDGER_HEADING).count(), 1);
    }
}
