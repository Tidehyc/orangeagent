use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use orangeagent_ai::{ContentBlock, Message, Role, TokenUsage};
use orangeagent_context::CompactionRecord;
use orangeagent_harness::{ShadowCheckpoint, ShadowGit, ShadowGitConfig, SnapshotOutcome};
use orangeagent_spine::{EntryKind, JsonlSessionStore, SessionEntry};
use serde::{Deserialize, Serialize};

use crate::runner::{open_session_store, persist_turn_messages, persist_turn_with_compaction};

const MAX_SAFETY_SNAPSHOTS: usize = 20;

/// Projection granularity for `/tree`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TreeViewMode {
    /// Collapse intermediate tool-call chains, keeping key turn milestones and branch points.
    #[default]
    CompactTurns,
    /// Show every `SessionHeader`, `Message`, and `Compaction` node in the session DAG.
    FullNodes,
}

/// Discriminator distinguishing normal session DAG entries from out-of-band safety backups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeNodeKind {
    SessionEntry,
    SafetyBackup {
        commit_sha: String,
        from_leaf_id: Option<String>,
    },
}

/// Out-of-band workspace safety snapshot captured before a `/tree` rollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetySnapshot {
    pub id: String,
    pub commit_sha: String,
    pub tree_sha: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_leaf_id: Option<String>,
    pub target_entry_id: String,
    pub label: String,
    pub created_at_ms: u64,
}

/// Result of restoring a [`SafetySnapshot`] back to disk without mutating conversation history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetyRestoreOutcome {
    pub snapshot_id: String,
    pub restored_sha: String,
    pub from_leaf_id: Option<String>,
    pub backup_snapshot_id: Option<String>,
}

/// Projection of one node inside the `/tree` selector (either a session entry or safety backup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTreeNode {
    pub entry_id: String,
    pub parent_id: Option<String>,
    pub depth: usize,
    pub prefix: String,
    pub role_label: String,
    pub preview: String,
    pub checkpoint_sha: Option<String>,
    pub resolved_checkpoint_sha: Option<String>,
    pub branch_labels: Vec<String>,
    pub is_active_leaf: bool,
    pub is_on_active_branch: bool,
    pub is_leaf: bool,
    pub kind: TreeNodeKind,
    pub elided_above: usize,
}

/// Request emitted by the TUI to switch the active conversation branch (and optionally
/// synchronously roll back the workspace via [`ShadowGit`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchRequest {
    pub target_entry_id: String,
    pub label: Option<String>,
    pub restore_workspace: bool,
}

/// Result of applying a [`BranchRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchOutcome {
    pub target_entry_id: String,
    pub label: Option<String>,
    pub messages: Vec<Message>,
    pub restored_sha: Option<String>,
    pub safety_snapshot_id: Option<String>,
    pub restore_warning: Option<String>,
}

/// Session-tree + Shadow-Git coordinator powering `/tree` & `/branch` time travel.
pub struct TimeMachine {
    store: JsonlSessionStore,
    shadow_git: Option<ShadowGit>,
    safety_snapshots: Vec<SafetySnapshot>,
    safety_store_path: Option<PathBuf>,
}

impl TimeMachine {
    pub fn new(store: JsonlSessionStore, shadow_git: Option<ShadowGit>) -> Self {
        Self {
            store,
            shadow_git,
            safety_snapshots: Vec::new(),
            safety_store_path: None,
        }
    }

    /// Open or create the JSONL session store + best-effort [`ShadowGit`] sidecar for `TUI`.
    pub fn open_for_tui(
        workspace_root: &Path,
        session_path: Option<&Path>,
        data_dir: &Path,
    ) -> Result<Self, String> {
        let shadow_cfg = ShadowGitConfig::default_for_workspace(data_dir, workspace_root);
        let project_dir = shadow_cfg
            .shadow_git_dir
            .parent()
            .map_or_else(|| data_dir.to_path_buf(), Path::to_path_buf);
        let shadow_git = ShadowGit::new(workspace_root, shadow_cfg).ok();

        let resolved_session = if let Some(path) = session_path {
            path.to_path_buf()
        } else {
            let millis = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis());
            project_dir
                .join("sessions")
                .join(format!("session-{millis}.jsonl"))
        };

        let store = open_session_store(&resolved_session, workspace_root)?;
        let safety_store_path = project_dir.join("safety-snapshots.json");
        let safety_snapshots = load_safety_snapshots(&safety_store_path);
        Ok(Self {
            store,
            shadow_git,
            safety_snapshots,
            safety_store_path: Some(safety_store_path),
        })
    }

    pub fn session_id(&self) -> String {
        self.store
            .session_id()
            .map_or_else(|| "tui-session".to_owned(), ToOwned::to_owned)
    }

    pub fn session_path(&self) -> &Path {
        self.store.path()
    }

    pub fn active_leaf_id(&self) -> Option<&str> {
        self.store.active_leaf_id()
    }

    pub fn has_shadow_git(&self) -> bool {
        self.shadow_git.is_some()
    }

    pub fn safety_snapshots(&self) -> &[SafetySnapshot] {
        &self.safety_snapshots
    }

    pub fn load_active_messages(&self) -> Result<Vec<Message>, String> {
        self.store
            .branch_messages(None)
            .map_err(|err| format!("failed to load active branch messages: {err}"))
    }

    /// Return `true` if the active branch already has at least one bound Shadow-Git checkpoint.
    pub fn branch_has_checkpoint(&self) -> bool {
        self.store.branch_entries(None).is_ok_and(|entries| {
            entries.iter().any(|entry| {
                matches!(
                    entry.kind,
                    EntryKind::Message {
                        checkpoint_sha: Some(_),
                        ..
                    }
                )
            })
        })
    }

    /// Best-effort capture of a Shadow-Git sidecar snapshot returning the full checkpoint record.
    pub async fn capture_checkpoint_record(
        &self,
        label: &str,
        tracked_files: Vec<String>,
    ) -> Option<ShadowCheckpoint> {
        let shadow = self.shadow_git.as_ref()?;
        match shadow.checkpoint(label, tracked_files).await {
            SnapshotOutcome::Created(cp) => Some(cp),
            SnapshotOutcome::BestEffortFailed { .. } => None,
        }
    }

    /// Best-effort capture of a Shadow-Git sidecar snapshot returning its commit SHA.
    pub async fn capture_checkpoint(
        &self,
        label: &str,
        tracked_files: Vec<String>,
    ) -> Option<String> {
        self.capture_checkpoint_record(label, tracked_files)
            .await
            .map(|cp| cp.commit_sha)
    }

    pub fn store(&self) -> &JsonlSessionStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut JsonlSessionStore {
        &mut self.store
    }

    /// Persist messages produced in a completed turn, attaching optional pre-turn and post-turn
    /// Shadow-Git checkpoint SHAs.
    pub fn persist_turn(
        &mut self,
        messages: &[Message],
        initial_len: usize,
        model_name: &str,
        final_usage: TokenUsage,
        user_checkpoint_sha: Option<&str>,
        assistant_checkpoint_sha: Option<&str>,
    ) -> Result<usize, String> {
        persist_turn_messages(
            &mut self.store,
            messages,
            initial_len,
            model_name,
            final_usage,
            user_checkpoint_sha,
            assistant_checkpoint_sha,
        )
    }

    /// Persist messages and an optional compaction record produced in a completed turn.
    #[allow(clippy::too_many_arguments)]
    pub fn persist_turn_with_compaction(
        &mut self,
        messages: &[Message],
        initial_len: usize,
        compaction: Option<&CompactionRecord>,
        model_name: &str,
        final_usage: TokenUsage,
        user_checkpoint_sha: Option<&str>,
        assistant_checkpoint_sha: Option<&str>,
    ) -> Result<usize, String> {
        persist_turn_with_compaction(
            &mut self.store,
            messages,
            initial_len,
            compaction,
            model_name,
            final_usage,
            user_checkpoint_sha,
            assistant_checkpoint_sha,
        )
    }

    /// Resolve the Shadow-Git checkpoint SHA for `entry_id`, falling back to its nearest
    /// ancestor on the same branch.
    pub fn resolve_checkpoint_for(&self, entry_id: &str) -> Option<String> {
        let chain = self.store.branch_entries(Some(entry_id)).ok()?;
        chain.into_iter().rev().find_map(|entry| match &entry.kind {
            EntryKind::Message {
                checkpoint_sha: Some(sha),
                ..
            } => Some(sha.clone()),
            _ => None,
        })
    }

    /// Project the append-only session DAG into an ordered DFS list using [`TreeViewMode::CompactTurns`].
    pub fn build_tree(&self) -> Vec<SessionTreeNode> {
        self.build_tree_with_mode(TreeViewMode::CompactTurns)
    }

    /// Project the append-only session DAG into an ordered DFS list using `mode`,
    /// appending any recorded out-of-band [`SafetySnapshot`] entries at the end.
    pub fn build_tree_with_mode(&self, mode: TreeViewMode) -> Vec<SessionTreeNode> {
        let active_leaf = self.store.active_leaf_id().map(ToOwned::to_owned);
        let active_branch_ids: HashSet<String> = self
            .store
            .branch_entries(None)
            .map_or_default(|chain| chain.into_iter().map(|e| e.id.clone()).collect());
        let leaf_set: HashSet<String> = self.store.leaf_ids().into_iter().collect();

        let mut branch_labels: HashMap<String, Vec<String>> = HashMap::new();
        for entry in self.store.entries() {
            if let EntryKind::BranchSwitch {
                target_leaf_id,
                label: Some(label),
            } = &entry.kind
            {
                let labels = branch_labels.entry(target_leaf_id.clone()).or_default();
                if !labels.contains(label) {
                    labels.push(label.clone());
                }
            }
        }

        let roots: Vec<&SessionEntry> = self
            .store
            .entries()
            .filter(|entry| is_visible_tree_node(&entry.kind) && entry.parent_id.is_none())
            .collect();

        let mut out = Vec::new();
        let ctx = TreeWalkCtx {
            mode,
            active_leaf: active_leaf.as_deref(),
            active_branch_ids: &active_branch_ids,
            leaf_set: &leaf_set,
            branch_labels: &branch_labels,
        };
        for (idx, root) in roots.iter().enumerate() {
            let is_last = idx + 1 == roots.len();
            self.walk_dfs(root, 0, "", is_last, None, 0, &ctx, &mut out);
        }

        for snap in self.safety_snapshots.iter().rev() {
            out.push(SessionTreeNode {
                entry_id: snap.id.clone(),
                parent_id: snap.from_leaf_id.clone(),
                depth: 0,
                prefix: "⚑ ".to_owned(),
                role_label: "safe".to_owned(),
                preview: snap.label.clone(),
                checkpoint_sha: Some(snap.commit_sha.clone()),
                resolved_checkpoint_sha: Some(snap.commit_sha.clone()),
                branch_labels: Vec::new(),
                is_active_leaf: false,
                is_on_active_branch: false,
                is_leaf: false,
                kind: TreeNodeKind::SafetyBackup {
                    commit_sha: snap.commit_sha.clone(),
                    from_leaf_id: snap.from_leaf_id.clone(),
                },
                elided_above: 0,
            });
        }
        out
    }

    /// Non-destructively switch the active conversation branch to `req.target_entry_id`
    /// and optionally synchronously roll back the workspace via [`ShadowGit`].
    pub async fn switch_and_restore(
        &mut self,
        req: &BranchRequest,
    ) -> Result<SwitchOutcome, String> {
        let target_entry = self
            .store
            .get(&req.target_entry_id)
            .ok_or_else(|| format!("unknown session entry `{}`", req.target_entry_id))?;
        if !is_visible_tree_node(&target_entry.kind) {
            return Err(format!(
                "entry `{}` is a control entry and cannot be selected as a branch target",
                req.target_entry_id
            ));
        }

        let target_sha = self.resolve_checkpoint_for(&req.target_entry_id);

        // Protect any live uncommitted edits before rolling back workspace files, and expose
        // the resulting safety backup in the TUI without polluting `messages`.
        let safety_snapshot_id = if req.restore_workspace && target_sha.is_some() {
            let from_leaf = self.store.active_leaf_id().map(ToOwned::to_owned);
            self.record_safety_snapshot(from_leaf, &req.target_entry_id)
                .await
        } else {
            None
        };

        let already_active = self.store.active_leaf_id() == Some(req.target_entry_id.as_str());
        if !already_active || req.label.is_some() {
            self.store
                .switch_branch(&req.target_entry_id, req.label.clone())
                .map_err(|err| format!("failed to switch branch: {err}"))?;
        }

        let messages = self.load_active_messages()?;

        let mut restored_sha = None;
        let mut restore_warning = None;
        if req.restore_workspace {
            match (&self.shadow_git, target_sha.as_deref()) {
                (Some(shadow), Some(sha)) => match shadow.restore_checkpoint(sha).await {
                    Ok(()) => restored_sha = Some(sha.to_owned()),
                    Err(err) => {
                        restore_warning = Some(format!("workspace rollback failed: {err}"));
                    }
                },
                (None, _) => {
                    restore_warning = Some("Shadow-Git is unavailable for this workspace".into());
                }
                (Some(_), None) => {
                    restore_warning = Some(format!(
                        "no Shadow-Git checkpoint bound to `{}` or its ancestors",
                        req.target_entry_id
                    ));
                }
            }
        }

        Ok(SwitchOutcome {
            target_entry_id: req.target_entry_id.clone(),
            label: req.label.clone(),
            messages,
            restored_sha,
            safety_snapshot_id,
            restore_warning,
        })
    }

    /// Restore the workspace from an out-of-band [`SafetySnapshot`] (latest if `snapshot_id`
    /// is `None`), leaving conversation history (`JsonlSessionStore`) completely untouched.
    pub async fn restore_safety_snapshot(
        &mut self,
        snapshot_id: Option<&str>,
    ) -> Result<SafetyRestoreOutcome, String> {
        let snap = match snapshot_id {
            Some(id) => self
                .safety_snapshots
                .iter()
                .find(|s| s.id == id)
                .cloned()
                .ok_or_else(|| format!("unknown safety snapshot `{id}`"))?,
            None => self
                .safety_snapshots
                .last()
                .cloned()
                .ok_or_else(|| "no safety snapshots available".to_owned())?,
        };

        if self.shadow_git.is_none() {
            return Err("Shadow-Git is unavailable for this workspace".to_owned());
        }

        // Capture current state before restoring so even safety-restores remain reversible,
        // unless the live workspace tree already matches the target safety snapshot.
        let mut backup_snapshot_id = None;
        if let Some(current_cp) = self
            .capture_checkpoint_record("pre-safety-restore", Vec::new())
            .await
            && current_cp.tree_sha != snap.tree_sha
        {
            let from_leaf = self.store.active_leaf_id().map(ToOwned::to_owned);
            backup_snapshot_id = Some(self.push_safety_snapshot(&current_cp, from_leaf, &snap.id));
        }

        let shadow = self
            .shadow_git
            .as_ref()
            .ok_or_else(|| "Shadow-Git is unavailable for this workspace".to_owned())?;
        shadow.restore_checkpoint(&snap.commit_sha).await?;

        Ok(SafetyRestoreOutcome {
            snapshot_id: snap.id,
            restored_sha: snap.commit_sha,
            from_leaf_id: snap.from_leaf_id,
            backup_snapshot_id,
        })
    }

    async fn record_safety_snapshot(
        &mut self,
        from_leaf_id: Option<String>,
        target_entry_id: &str,
    ) -> Option<String> {
        let cp = self
            .capture_checkpoint_record("pre-tree-rollback-safety", Vec::new())
            .await?;
        Some(self.push_safety_snapshot(&cp, from_leaf_id, target_entry_id))
    }

    fn push_safety_snapshot(
        &mut self,
        cp: &ShadowCheckpoint,
        from_leaf_id: Option<String>,
        target_entry_id: &str,
    ) -> String {
        if let Some(latest) = self.safety_snapshots.last()
            && latest.tree_sha == cp.tree_sha
        {
            return latest.id.clone();
        }

        let next_num = self
            .safety_snapshots
            .iter()
            .filter_map(|s| s.id.strip_prefix("safety-")?.parse::<u64>().ok())
            .max()
            .unwrap_or(0)
            + 1;
        let id = format!("safety-{next_num}");
        let label = match from_leaf_id.as_deref() {
            Some(leaf) => format!("pre-rollback backup (from {leaf} -> {target_entry_id})"),
            None => format!("pre-rollback backup (-> {target_entry_id})"),
        };

        self.safety_snapshots.push(SafetySnapshot {
            id: id.clone(),
            commit_sha: cp.commit_sha.clone(),
            tree_sha: cp.tree_sha.clone(),
            from_leaf_id,
            target_entry_id: target_entry_id.to_owned(),
            label,
            created_at_ms: cp.created_at_ms,
        });

        if self.safety_snapshots.len() > MAX_SAFETY_SNAPSHOTS {
            let overflow = self.safety_snapshots.len() - MAX_SAFETY_SNAPSHOTS;
            self.safety_snapshots.drain(..overflow);
        }

        if let Some(path) = &self.safety_store_path {
            save_safety_snapshots(path, &self.safety_snapshots);
        }
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_dfs(
        &self,
        entry: &SessionEntry,
        depth: usize,
        indent: &str,
        is_last: bool,
        inherited_sha: Option<String>,
        elided_above: usize,
        ctx: &TreeWalkCtx<'_>,
        out: &mut Vec<SessionTreeNode>,
    ) {
        let exact_sha = match &entry.kind {
            EntryKind::Message { checkpoint_sha, .. } => checkpoint_sha.clone(),
            _ => None,
        };
        let resolved_sha = exact_sha.clone().or(inherited_sha);

        let prefix = if depth == 0 {
            String::new()
        } else if is_last {
            format!("{indent}└─ ")
        } else {
            format!("{indent}├─ ")
        };

        let (role_label, preview) = summarize_entry(&entry.kind);
        let branch_labels = ctx
            .branch_labels
            .get(&entry.id)
            .cloned()
            .unwrap_or_default();

        out.push(SessionTreeNode {
            entry_id: entry.id.clone(),
            parent_id: entry.parent_id.clone(),
            depth,
            prefix,
            role_label,
            preview,
            checkpoint_sha: exact_sha,
            resolved_checkpoint_sha: resolved_sha.clone(),
            branch_labels,
            is_active_leaf: ctx.active_leaf == Some(entry.id.as_str()),
            is_on_active_branch: ctx.active_branch_ids.contains(&entry.id),
            is_leaf: ctx.leaf_set.contains(&entry.id),
            kind: TreeNodeKind::SessionEntry,
            elided_above,
        });

        let kept_children = self.collect_kept_children(&entry.id, resolved_sha.as_deref(), ctx);
        let child_indent = if depth == 0 {
            String::new()
        } else if is_last {
            format!("{indent}   ")
        } else {
            format!("{indent}│  ")
        };

        for (idx, kept) in kept_children.iter().enumerate() {
            let child_is_last = idx + 1 == kept_children.len();
            self.walk_dfs(
                kept.entry,
                depth + 1,
                &child_indent,
                child_is_last,
                kept.inherited_sha.clone(),
                kept.elided_above,
                ctx,
                out,
            );
        }
    }

    fn collect_kept_children<'a>(
        &'a self,
        parent_id: &str,
        inherited_sha: Option<&str>,
        ctx: &TreeWalkCtx<'_>,
    ) -> Vec<KeptChild<'a>> {
        let mut kept = Vec::new();
        for child in self.store.children_of(parent_id) {
            self.collect_kept_from(child, inherited_sha, 0, ctx, &mut kept);
        }
        kept
    }

    fn collect_kept_from<'a>(
        &'a self,
        entry: &'a SessionEntry,
        inherited_sha: Option<&str>,
        elided_so_far: usize,
        ctx: &TreeWalkCtx<'_>,
        out: &mut Vec<KeptChild<'a>>,
    ) {
        let grandchildren = self.store.children_of(&entry.id);
        if ctx.mode == TreeViewMode::FullNodes
            || is_compact_milestone(entry, grandchildren.len(), ctx)
        {
            out.push(KeptChild {
                entry,
                inherited_sha: inherited_sha.map(ToOwned::to_owned),
                elided_above: elided_so_far,
            });
            return;
        }

        let exact_sha = match &entry.kind {
            EntryKind::Message { checkpoint_sha, .. } => checkpoint_sha.as_deref(),
            _ => None,
        };
        let next_sha = exact_sha.or(inherited_sha);
        for grandchild in grandchildren {
            self.collect_kept_from(grandchild, next_sha, elided_so_far + 1, ctx, out);
        }
    }
}

struct KeptChild<'a> {
    entry: &'a SessionEntry,
    inherited_sha: Option<String>,
    elided_above: usize,
}

struct TreeWalkCtx<'a> {
    mode: TreeViewMode,
    active_leaf: Option<&'a str>,
    active_branch_ids: &'a HashSet<String>,
    leaf_set: &'a HashSet<String>,
    branch_labels: &'a HashMap<String, Vec<String>>,
}

fn is_compact_milestone(entry: &SessionEntry, child_count: usize, ctx: &TreeWalkCtx<'_>) -> bool {
    if ctx.active_leaf == Some(entry.id.as_str())
        || ctx.leaf_set.contains(&entry.id)
        || ctx.branch_labels.contains_key(&entry.id)
        || child_count > 1
    {
        return true;
    }

    match &entry.kind {
        EntryKind::SessionHeader { .. } | EntryKind::Compaction { .. } => true,
        EntryKind::Message {
            message,
            checkpoint_sha,
            ..
        } => {
            checkpoint_sha.is_some()
                || message.role == Role::User
                || (message.role == Role::Assistant && !has_tool_calls(message))
        }
        EntryKind::BranchSwitch { .. } | EntryKind::Metadata { .. } => false,
    }
}

fn has_tool_calls(message: &Message) -> bool {
    message
        .content
        .iter()
        .any(|block| matches!(block, ContentBlock::ToolCall { .. }))
}

fn load_safety_snapshots(path: &Path) -> Vec<SafetySnapshot> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

fn save_safety_snapshots(path: &Path, snapshots: &[SafetySnapshot]) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(snapshots) {
        let _ = std::fs::write(path, json);
    }
}

/// Resolve the default OrangeAgent state directory (`~/.orangeagent`).
pub fn default_data_dir() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).map_or_else(
        || PathBuf::from(".orangeagent"),
        |home| home.join(".orangeagent"),
    )
}

/// Extract relative paths edited or written in `messages` for Shadow-Git tracking.
pub fn extract_tracked_files(messages: &[Message]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut files = Vec::new();
    for msg in messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall {
                name, arguments, ..
            } = block
                && matches!(name.as_str(), "write" | "edit")
                && let Some(path) = arguments.get("path").and_then(serde_json::Value::as_str)
                && seen.insert(path.to_owned())
            {
                files.push(path.to_owned());
            }
        }
    }
    files
}

fn is_visible_tree_node(kind: &EntryKind) -> bool {
    matches!(
        kind,
        EntryKind::SessionHeader { .. } | EntryKind::Message { .. } | EntryKind::Compaction { .. }
    )
}

fn summarize_entry(kind: &EntryKind) -> (String, String) {
    match kind {
        EntryKind::SessionHeader {
            session_id, title, ..
        } => {
            let summary = title
                .as_deref()
                .filter(|t| !t.is_empty())
                .unwrap_or(session_id.as_str());
            ("root".to_owned(), truncate_preview(summary, 44))
        }
        EntryKind::Message { message, .. } => {
            let role = match message.role {
                Role::System => "sys",
                Role::User => "user",
                Role::Assistant => "asst",
                Role::Tool => "tool",
            };
            let text = summarize_message_content(message);
            (role.to_owned(), truncate_preview(&text, 44))
        }
        EntryKind::Compaction { summary, .. } => ("comp".to_owned(), truncate_preview(summary, 44)),
        EntryKind::BranchSwitch { target_leaf_id, .. } => {
            ("fork".to_owned(), format!("branch -> {target_leaf_id}"))
        }
        EntryKind::Metadata { title } => (
            "meta".to_owned(),
            title.clone().unwrap_or_else(|| "metadata".to_owned()),
        ),
    }
}

fn summarize_message_content(message: &Message) -> String {
    let text = message.text_content();
    if !text.trim().is_empty() {
        return text;
    }
    for block in &message.content {
        match block {
            ContentBlock::ToolCall { name, .. } => return format!("[tool_call: {name}]"),
            ContentBlock::ToolResult {
                content, is_error, ..
            } => {
                let prefix = if *is_error { "[err] " } else { "" };
                return format!("{prefix}{content}");
            }
            ContentBlock::Thinking { text, .. } if !text.trim().is_empty() => {
                return format!("[thinking] {text}");
            }
            ContentBlock::Text { .. } | ContentBlock::Thinking { .. } => {}
        }
    }
    "(empty)".to_owned()
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let single = text.lines().next().unwrap_or("").trim();
    if single.chars().count() <= max_chars {
        return single.to_owned();
    }
    let head: String = single.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{head}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_projection_renders_forked_branches_with_checkpoints_and_labels() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session_path = dir.path().join("tree.jsonl");
        let mut store =
            JsonlSessionStore::create(&session_path, "s-tree", "/ws", Some("Demo".into()))
                .expect("create");

        let user_1_id = store
            .append_message(
                Message::user("initial prompt"),
                None,
                None,
                Some("sha_001".into()),
            )
            .expect("u1")
            .id
            .clone();
        let asst_1_id = store
            .append_message(
                Message::assistant_text("branch A step 1"),
                Some("gpt-4o".into()),
                None,
                Some("sha_a1".into()),
            )
            .expect("a1")
            .id
            .clone();
        let _u2_a = store
            .append_message(Message::user("continue branch A"), None, None, None)
            .expect("u2a")
            .id
            .clone();

        // Fork back to `asst_1_id` with label `exp` and append branch B without checkpoint.
        store
            .switch_branch(&asst_1_id, Some("exp".into()))
            .expect("switch");
        let fork_leaf_id = store
            .append_message(Message::user("try branch B"), None, None, None)
            .expect("u2b")
            .id
            .clone();

        let tm = TimeMachine::new(store, None);
        let nodes = tm.build_tree();

        assert_eq!(nodes.len(), 5);
        assert_eq!(nodes[0].role_label, "root");
        assert_eq!(nodes[1].entry_id, user_1_id);
        assert_eq!(nodes[2].entry_id, asst_1_id);
        assert_eq!(nodes[2].branch_labels, vec!["exp".to_owned()]);

        // `fork_leaf_id` is active leaf and inherits ancestor checkpoint `sha_a1`.
        let b_node = nodes
            .iter()
            .find(|n| n.entry_id == fork_leaf_id)
            .expect("b node");
        assert!(b_node.is_active_leaf);
        assert!(b_node.is_on_active_branch);
        assert!(b_node.prefix.contains("└─ "));
        assert_eq!(b_node.checkpoint_sha, None);
        assert_eq!(b_node.resolved_checkpoint_sha.as_deref(), Some("sha_a1"));
    }

    #[tokio::test]
    async fn time_machine_forks_conversation_and_restores_shadow_git_workspace_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");

        // Seed a simulated user `.git/HEAD` to verify Shadow-Git leaves user git untouched.
        std::fs::create_dir_all(ws.join(".git")).expect("mkdir .git");
        std::fs::write(ws.join(".git/HEAD"), "ref: refs/heads/user-main\n").expect("seed HEAD");

        let calc_path = ws.join("calc.rs");
        std::fs::write(&calc_path, "pub fn v() -> i32 { 1 }\n").expect("seed v1");

        let mut tm = TimeMachine::open_for_tui(&ws, None, &data_dir).expect("open time machine");
        let cp_v1 = tm
            .capture_checkpoint("turn-1", vec!["calc.rs".into()])
            .await
            .expect("checkpoint v1");

        let t1_msgs = vec![
            Message::user("write v1"),
            Message::assistant_text("wrote v1"),
        ];
        tm.persist_turn(
            &t1_msgs,
            0,
            "test-model",
            TokenUsage::default(),
            None,
            Some(cp_v1.as_str()),
        )
        .expect("persist t1");
        let turn1_leaf = tm.active_leaf_id().expect("leaf 1").to_owned();

        // Turn 2 mutates `calc.rs` and adds `extra.txt`.
        std::fs::write(&calc_path, "pub fn v() -> i32 { 2 }\n").expect("write v2");
        std::fs::write(ws.join("extra.txt"), "added in turn 2\n").expect("seed extra");
        let cp_v2 = tm
            .capture_checkpoint("turn-2", vec!["calc.rs".into(), "extra.txt".into()])
            .await
            .expect("checkpoint v2");

        let mut all_msgs = t1_msgs.clone();
        all_msgs.push(Message::user("write v2"));
        all_msgs.push(Message::assistant_text("wrote v2"));
        tm.persist_turn(
            &all_msgs,
            2,
            "test-model",
            TokenUsage::default(),
            None,
            Some(cp_v2.as_str()),
        )
        .expect("persist t2");
        let turn2_leaf = tm.active_leaf_id().expect("leaf 2").to_owned();

        // Time travel back to Turn 1 with workspace rollback enabled.
        let back_outcome = tm
            .switch_and_restore(&BranchRequest {
                target_entry_id: turn1_leaf.clone(),
                label: Some("retry-from-v1".into()),
                restore_workspace: true,
            })
            .await
            .expect("restore v1");

        assert_eq!(back_outcome.restored_sha.as_deref(), Some(cp_v1.as_str()));
        assert_eq!(back_outcome.restore_warning, None);
        assert_eq!(back_outcome.messages.len(), 2);
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("read calc"),
            "pub fn v() -> i32 { 1 }\n"
        );
        assert!(
            !ws.join("extra.txt").exists(),
            "extra.txt should be cleaned up"
        );

        // Switch forward to Turn 2 with `restore_workspace = false` -> conversation switches,
        // disk remains at v1!
        let conv_only = tm
            .switch_and_restore(&BranchRequest {
                target_entry_id: turn2_leaf.clone(),
                label: None,
                restore_workspace: false,
            })
            .await
            .expect("switch conv only");
        assert_eq!(conv_only.restored_sha, None);
        assert_eq!(conv_only.messages.len(), 4);
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("still v1"),
            "pub fn v() -> i32 { 1 }\n"
        );

        // Now restore Turn 2 workspace too -> v2 and `extra.txt` return, user `.git/HEAD` untouched.
        let forward = tm
            .switch_and_restore(&BranchRequest {
                target_entry_id: turn2_leaf,
                label: None,
                restore_workspace: true,
            })
            .await
            .expect("restore v2");
        assert_eq!(forward.restored_sha.as_deref(), Some(cp_v2.as_str()));
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("read v2"),
            "pub fn v() -> i32 { 2 }\n"
        );
        assert!(ws.join("extra.txt").exists());
        assert_eq!(
            std::fs::read_to_string(ws.join(".git/HEAD")).expect("read user HEAD"),
            "ref: refs/heads/user-main\n"
        );
    }

    #[test]
    fn compact_tree_hides_intermediate_tool_chain_while_full_view_exposes_all_nodes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session_path = dir.path().join("compact.jsonl");
        let mut store =
            JsonlSessionStore::create(&session_path, "s-compact", "/ws", Some("Compact".into()))
                .expect("create");

        let user_id = store
            .append_message(
                Message::user("fix bug"),
                None,
                None,
                Some("sha_base".into()),
            )
            .expect("user")
            .id
            .clone();

        // Intermediate tool-calling chain without checkpoints: Asst(tool_call) -> Tool -> Asst(tool_call) -> Tool
        for idx in 1..=2 {
            store
                .append_message(
                    Message {
                        role: Role::Assistant,
                        content: vec![ContentBlock::ToolCall {
                            id: format!("c{idx}"),
                            name: "read".into(),
                            arguments: serde_json::json!({ "path": "a.rs" }),
                        }],
                    },
                    Some("test-model".into()),
                    None,
                    None,
                )
                .expect("tool call");
            store
                .append_message(
                    Message::tool_result(format!("c{idx}"), "ok", false),
                    None,
                    None,
                    None,
                )
                .expect("tool res");
        }

        let final_id = store
            .append_message(
                Message::assistant_text("fixed a.rs"),
                Some("test-model".into()),
                None,
                Some("sha_done".into()),
            )
            .expect("final")
            .id
            .clone();

        let tm = TimeMachine::new(store, None);
        let compact = tm.build_tree_with_mode(TreeViewMode::CompactTurns);
        assert_eq!(compact.len(), 3);
        assert_eq!(compact[0].role_label, "root");
        assert_eq!(compact[1].entry_id, user_id);
        assert_eq!(compact[2].entry_id, final_id);
        assert_eq!(compact[2].elided_above, 4);

        let full = tm.build_tree_with_mode(TreeViewMode::FullNodes);
        assert_eq!(full.len(), 7);
        assert!(full.iter().all(|n| n.elided_above == 0));
    }

    #[tokio::test]
    async fn safety_snapshot_is_visible_in_tree_and_restores_manual_edits_without_polluting_messages()
     {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");

        let calc_path = ws.join("calc.rs");
        std::fs::write(&calc_path, "pub fn v() -> i32 { 1 }\n").expect("seed v1");

        let mut tm = TimeMachine::open_for_tui(&ws, None, &data_dir).expect("open tm");
        let session_path = tm.session_path().to_path_buf();
        let cp_v1 = tm
            .capture_checkpoint("turn-1", vec!["calc.rs".into()])
            .await
            .expect("cp1");
        let t1 = vec![Message::user("turn 1"), Message::assistant_text("done 1")];
        tm.persist_turn(&t1, 0, "m", TokenUsage::default(), None, Some(&cp_v1))
            .expect("persist 1");
        let turn1_leaf = tm.active_leaf_id().expect("leaf 1").to_owned();

        std::fs::write(&calc_path, "pub fn v() -> i32 { 2 }\n").expect("seed v2");
        let cp_v2 = tm
            .capture_checkpoint("turn-2", vec!["calc.rs".into()])
            .await
            .expect("cp2");
        let mut t2 = t1.clone();
        t2.push(Message::user("turn 2"));
        t2.push(Message::assistant_text("done 2"));
        tm.persist_turn(&t2, 2, "m", TokenUsage::default(), None, Some(&cp_v2))
            .expect("persist 2");

        // User makes manual uncommitted edits before rolling back to Turn 1.
        std::fs::write(&calc_path, "pub fn v() -> i32 { 999 }\n").expect("manual edit");
        std::fs::write(ws.join("wip.txt"), "uncommitted wip\n").expect("wip file");

        let switch_out = tm
            .switch_and_restore(&BranchRequest {
                target_entry_id: turn1_leaf,
                label: None,
                restore_workspace: true,
            })
            .await
            .expect("switch to turn 1");

        let safety_id = switch_out
            .safety_snapshot_id
            .expect("must capture and expose safety snapshot id");
        assert_eq!(safety_id, "safety-1");
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("rolled back"),
            "pub fn v() -> i32 { 1 }\n"
        );
        assert!(!ws.join("wip.txt").exists());

        // Safety snapshot appears in both Compact & Full trees with SafetyBackup kind.
        for mode in [TreeViewMode::CompactTurns, TreeViewMode::FullNodes] {
            let tree = tm.build_tree_with_mode(mode);
            let safe_node = tree
                .iter()
                .find(|n| n.entry_id == safety_id)
                .expect("safety node in tree");
            assert!(matches!(safe_node.kind, TreeNodeKind::SafetyBackup { .. }));
            assert_eq!(safe_node.role_label, "safe");
        }

        // Reopen TimeMachine from disk to verify safety snapshots persist across restarts.
        drop(tm);
        let mut reopened =
            TimeMachine::open_for_tui(&ws, Some(&session_path), &data_dir).expect("reopen tm");
        let msgs_before = reopened.load_active_messages().expect("msgs before");

        let restored = reopened
            .restore_safety_snapshot(Some(&safety_id))
            .await
            .expect("restore safety snapshot");
        assert_eq!(restored.snapshot_id, safety_id);
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("restored manual edit"),
            "pub fn v() -> i32 { 999 }\n"
        );
        assert_eq!(
            std::fs::read_to_string(ws.join("wip.txt")).expect("restored wip"),
            "uncommitted wip\n"
        );

        // Conversation history has zero dirty messages injected.
        let msgs_after = reopened.load_active_messages().expect("msgs after");
        assert_eq!(msgs_before, msgs_after);
    }
}
