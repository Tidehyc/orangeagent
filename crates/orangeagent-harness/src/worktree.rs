use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::process::Command;
use tokio::sync::Mutex as AsyncMutex;

use crate::workspace::fnv1a_64;

const DEFAULT_WORKTREE_TIMEOUT_SECS: u64 = 15;
const DEFAULT_MAX_DIFF_PREVIEW_BYTES: usize = 8 * 1024;

/// Automatic cleanup policy after a worktree-isolated subagent finishes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorktreeCleanupPolicy {
    /// Remove the temporary worktree automatically if no files were modified/added;
    /// preserve dirty worktrees so the parent agent or user can inspect/apply changes.
    #[default]
    RemoveIfClean,
    /// Always remove the temporary worktree after capturing `diff_stat` and `diff_preview`.
    AlwaysRemove,
    /// Always retain the worktree directory after inspection.
    Keep,
}

/// Configuration for [`WorktreeManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeConfig {
    pub worktree_base_dir: PathBuf,
    pub timeout: Duration,
    pub cleanup_policy: WorktreeCleanupPolicy,
    pub max_diff_preview_bytes: usize,
}

impl WorktreeConfig {
    /// Place temporary worktrees under `<temp>/orangeagent-worktrees/<workspace-hash>`
    /// so `glob`/`grep`/`ShadowGit` inside the main workspace never scan them.
    pub fn default_for_workspace(workspace_root: &Path) -> Self {
        let canonical =
            std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
        let hash = fnv1a_64(canonical.to_string_lossy().as_bytes());
        Self {
            worktree_base_dir: std::env::temp_dir()
                .join("orangeagent-worktrees")
                .join(format!("{hash:016x}")),
            timeout: Duration::from_secs(DEFAULT_WORKTREE_TIMEOUT_SECS),
            cleanup_policy: WorktreeCleanupPolicy::default(),
            max_diff_preview_bytes: DEFAULT_MAX_DIFF_PREVIEW_BYTES,
        }
    }

    #[must_use]
    pub fn with_base_dir(mut self, base_dir: impl Into<PathBuf>) -> Self {
        self.worktree_base_dir = base_dir.into();
        self
    }

    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(100));
        self
    }

    #[must_use]
    pub fn with_cleanup_policy(mut self, policy: WorktreeCleanupPolicy) -> Self {
        self.cleanup_policy = policy;
        self
    }

    #[must_use]
    pub fn with_max_diff_preview_bytes(mut self, max_bytes: usize) -> Self {
        self.max_diff_preview_bytes = max_bytes.max(256);
        self
    }
}

/// Errors returned by [`WorktreeManager`] operations.
#[derive(Debug, Error)]
pub enum WorktreeError {
    #[error(
        "workspace `{workspace}` is not inside a git repository (worktree isolation requires git)"
    )]
    NotAGitRepository { workspace: PathBuf },

    #[error(
        "git repository `{workspace}` has no commits yet (HEAD cannot be checked out into a worktree)"
    )]
    NoCommitsYet { workspace: PathBuf },

    #[error("git {action} failed: {message}")]
    GitFailed {
        action: &'static str,
        message: String,
    },

    #[error("git {action} timed out after {timeout_ms}ms")]
    GitTimedOut {
        action: &'static str,
        timeout_ms: u64,
    },

    #[error("worktree I/O error during {action}: {source}")]
    Io {
        action: &'static str,
        #[source]
        source: std::io::Error,
    },

    #[error("already inside active session worktree `{id}` at `{path}`")]
    AlreadyInWorktree { id: String, path: PathBuf },

    #[error("not currently inside an active session worktree")]
    NotInWorktree,

    #[error(
        "refusing to exit worktree `{path}` with uncommitted changes ({files}); commit/stash or pass keep_if_dirty=true"
    )]
    UncommittedChanges { path: PathBuf, files: String },
}

/// Active lease representing an isolated detached `git worktree`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeLease {
    pub id: String,
    pub path: PathBuf,
    pub base_head: String,
}

/// Post-run inspection and cleanup summary for a [`WorktreeLease`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeSummary {
    pub id: String,
    pub path: PathBuf,
    pub base_head: String,
    pub changed_files: Vec<String>,
    pub diff_stat: String,
    pub diff_preview: String,
    pub is_dirty: bool,
    pub removed: bool,
}

/// Manager creating and cleaning up isolated detached `git worktree` sandboxes
/// for concurrent write subagents.
///
/// Only brief git metadata calls (`git worktree add` / `remove`) acquire `git_meta_lock`
/// to prevent `.git/index.lock` contention; subagent execution itself runs completely lock-free.
#[derive(Clone)]
pub struct WorktreeManager {
    repo_root: PathBuf,
    config: WorktreeConfig,
    git_meta_lock: Arc<AsyncMutex<()>>,
    next_seq: Arc<AtomicU64>,
    active: Arc<StdMutex<BTreeMap<String, PathBuf>>>,
    lease_locks: Arc<StdMutex<BTreeMap<String, std::fs::File>>>,
    session_lease: Arc<StdMutex<Option<WorktreeLease>>>,
}

impl WorktreeManager {
    pub fn new(workspace_root: impl Into<PathBuf>, config: WorktreeConfig) -> Self {
        let raw = workspace_root.into();
        let repo_root = std::fs::canonicalize(&raw).unwrap_or(raw);
        Self {
            repo_root,
            config,
            git_meta_lock: Arc::new(AsyncMutex::new(())),
            next_seq: Arc::new(AtomicU64::new(1)),
            active: Arc::new(StdMutex::new(BTreeMap::new())),
            lease_locks: Arc::new(StdMutex::new(BTreeMap::new())),
            session_lease: Arc::new(StdMutex::new(None)),
        }
    }

    pub fn with_defaults(workspace_root: impl AsRef<Path>) -> Self {
        let cfg = WorktreeConfig::default_for_workspace(workspace_root.as_ref());
        Self::new(workspace_root.as_ref(), cfg)
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn config(&self) -> &WorktreeConfig {
        &self.config
    }

    /// Return currently tracked `(worktree_id, path)` pairs.
    pub fn tracked_worktrees(&self) -> Vec<(String, PathBuf)> {
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Return the active main-session worktree lease, if any.
    pub fn current_session_worktree(&self) -> Option<WorktreeLease> {
        self.session_lease
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Enter a decoupled main-session isolated worktree.
    pub async fn enter_worktree(
        &self,
        label: Option<&str>,
    ) -> Result<WorktreeLease, WorktreeError> {
        if let Some(existing) = self.current_session_worktree() {
            return Err(WorktreeError::AlreadyInWorktree {
                id: existing.id,
                path: existing.path,
            });
        }
        let lease = self.create(label).await?;
        let conflict = {
            let mut guard = self
                .session_lease
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = guard.as_ref() {
                Some(WorktreeError::AlreadyInWorktree {
                    id: existing.id.clone(),
                    path: existing.path.clone(),
                })
            } else {
                *guard = Some(lease.clone());
                None
            }
        };
        if let Some(err) = conflict {
            let _ = self.remove_worktree(&lease.id).await;
            return Err(err);
        }
        Ok(lease)
    }

    /// Exit the active main-session worktree.
    ///
    /// Uncommitted changes are blocked by default (`keep_if_dirty = false`) to prevent
    /// accidental loss of work. When `keep_if_dirty = true`, the lease is cleared while
    /// preserving the dirty directory on disk.
    pub async fn exit_worktree(
        &self,
        keep_if_dirty: bool,
    ) -> Result<WorktreeSummary, WorktreeError> {
        let lease = self
            .current_session_worktree()
            .ok_or(WorktreeError::NotInWorktree)?;
        let status_out = self
            .run_git(&lease.path, "status porcelain", &["status", "--porcelain"])
            .await?;
        let changed_files = parse_porcelain_paths(&status_out);
        let is_dirty = !changed_files.is_empty();
        if is_dirty && !keep_if_dirty {
            return Err(WorktreeError::UncommittedChanges {
                path: lease.path,
                files: changed_files.join(", "),
            });
        }

        let summary = if is_dirty {
            WorktreeSummary {
                id: lease.id.clone(),
                path: lease.path.clone(),
                base_head: lease.base_head.clone(),
                changed_files,
                diff_stat: String::new(),
                diff_preview: String::new(),
                is_dirty: true,
                removed: false,
            }
        } else {
            self.remove_worktree_path(&lease.id, &lease.path).await?;
            WorktreeSummary {
                id: lease.id.clone(),
                path: lease.path.clone(),
                base_head: lease.base_head.clone(),
                changed_files: Vec::new(),
                diff_stat: String::new(),
                diff_preview: String::new(),
                is_dirty: false,
                removed: true,
            }
        };

        let mut guard = self
            .session_lease
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
        Ok(summary)
    }

    /// Create an isolated detached `git worktree` pointing at current `HEAD`.
    pub async fn create(&self, label: Option<&str>) -> Result<WorktreeLease, WorktreeError> {
        let _guard = self.git_meta_lock.lock().await;

        let toplevel_raw = self
            .run_git(
                &self.repo_root,
                "rev-parse toplevel",
                &["rev-parse", "--show-toplevel"],
            )
            .await
            .map_err(|err| match err {
                WorktreeError::GitFailed { .. } => WorktreeError::NotAGitRepository {
                    workspace: self.repo_root.clone(),
                },
                other => other,
            })?;
        let toplevel = PathBuf::from(toplevel_raw.trim());

        let base_head = self
            .run_git(
                &toplevel,
                "rev-parse HEAD",
                &["rev-parse", "--verify", "HEAD"],
            )
            .await
            .map_err(|err| match err {
                WorktreeError::GitFailed { .. } => WorktreeError::NoCommitsYet {
                    workspace: self.repo_root.clone(),
                },
                other => other,
            })?
            .trim()
            .to_owned();

        std::fs::create_dir_all(&self.config.worktree_base_dir).map_err(|source| {
            WorktreeError::Io {
                action: "create worktree base dir",
                source,
            }
        })?;

        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let id = format_worktree_id(seq, label);
        let wt_path = self.config.worktree_base_dir.join(&id);
        let wt_path_str = wt_path.to_string_lossy().into_owned();
        let lock_path = self.config.worktree_base_dir.join(format!(".{id}.lock"));
        if let Ok(lock_file) = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            && lock_file.try_lock().is_ok()
        {
            self.lease_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(id.clone(), lock_file);
        }

        if let Err(err) = self
            .run_git(
                &toplevel,
                "worktree add",
                &["worktree", "add", "--detach", &wt_path_str, &base_head],
            )
            .await
        {
            self.lease_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
            let _ = std::fs::remove_file(&lock_path);
            return Err(err);
        }

        let canonical_wt = std::fs::canonicalize(&wt_path).unwrap_or(wt_path);
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.clone(), canonical_wt.clone());

        Ok(WorktreeLease {
            id,
            path: canonical_wt,
            base_head,
        })
    }

    /// Inspect changes made inside `lease` and apply [`WorktreeCleanupPolicy`].
    pub async fn inspect_and_finalize(
        &self,
        lease: &WorktreeLease,
    ) -> Result<WorktreeSummary, WorktreeError> {
        let status_raw = self
            .run_git(
                &lease.path,
                "status --porcelain",
                &[
                    "-c",
                    "core.quotepath=false",
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                ],
            )
            .await?;

        let changed_files = parse_porcelain_paths(&status_raw);
        let is_dirty = !changed_files.is_empty();

        let (diff_stat, diff_preview) = if is_dirty {
            let stat = self
                .run_git(
                    &lease.path,
                    "diff --stat",
                    &["diff", "--stat", &lease.base_head],
                )
                .await
                .unwrap_or_default();
            let raw_diff = self
                .run_git(
                    &lease.path,
                    "diff",
                    &["-c", "core.quotepath=false", "diff", &lease.base_head],
                )
                .await
                .unwrap_or_default();
            let preview = truncate_utf8_bytes(&raw_diff, self.config.max_diff_preview_bytes);
            (stat, preview)
        } else {
            (String::new(), String::new())
        };

        let should_remove = match self.config.cleanup_policy {
            WorktreeCleanupPolicy::RemoveIfClean => !is_dirty,
            WorktreeCleanupPolicy::AlwaysRemove => true,
            WorktreeCleanupPolicy::Keep => false,
        };

        let removed = if should_remove {
            self.remove_worktree_path(&lease.id, &lease.path).await?;
            true
        } else {
            false
        };

        Ok(WorktreeSummary {
            id: lease.id.clone(),
            path: lease.path.clone(),
            base_head: lease.base_head.clone(),
            changed_files,
            diff_stat,
            diff_preview,
            is_dirty,
            removed,
        })
    }

    /// Explicitly remove a tracked worktree by `id`. Returns `Ok(false)` if unknown.
    pub async fn remove_worktree(&self, id: &str) -> Result<bool, WorktreeError> {
        let maybe_path = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(id)
            .cloned();
        let Some(path) = maybe_path else {
            return Ok(false);
        };
        self.remove_worktree_path(id, &path).await?;
        Ok(true)
    }

    /// Best-effort cleanup of all remaining tracked worktrees. Returns the count removed.
    pub async fn cleanup_all(&self) -> usize {
        let snapshot = self.tracked_worktrees();
        let mut removed_count = 0usize;
        for (id, path) in snapshot {
            if self.remove_worktree_path(&id, &path).await.is_ok() {
                removed_count += 1;
            }
        }
        removed_count
    }

    /// Best-effort startup sweep pruning stale git worktree registrations and removing
    /// clean orphaned directories left under `worktree_base_dir` from crashed sessions.
    /// Never removes directories that contain uncommitted changes.
    pub async fn prune_stale_on_startup(&self) -> usize {
        let _ = self
            .run_git(&self.repo_root, "worktree prune", &["worktree", "prune"])
            .await;

        let Ok(entries) = std::fs::read_dir(&self.config.worktree_base_dir) else {
            return 0;
        };
        let active_paths: std::collections::HashSet<PathBuf> = self
            .tracked_worktrees()
            .into_iter()
            .map(|(_, path)| path)
            .collect();
        let mut cleaned = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() || active_paths.contains(&path) {
                continue;
            }
            if let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) {
                let lock_path = self
                    .config
                    .worktree_base_dir
                    .join(format!(".{dir_name}.lock"));
                if lock_path.exists()
                    && let Ok(lock_file) = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(&lock_path)
                    && lock_file.try_lock().is_err()
                {
                    continue;
                }
            }
            let status = self
                .run_git(&path, "status porcelain", &["status", "--porcelain"])
                .await;
            let is_clean_git_dir = matches!(status, Ok(ref out) if out.trim().is_empty());
            if is_clean_git_dir
                && self
                    .remove_worktree_path(&path.to_string_lossy(), &path)
                    .await
                    .is_ok()
            {
                cleaned += 1;
            }
        }
        cleaned
    }

    async fn remove_worktree_path(&self, id: &str, path: &Path) -> Result<(), WorktreeError> {
        let _guard = self.git_meta_lock.lock().await;
        let path_str = path.to_string_lossy().into_owned();
        let remove_res = self
            .run_git(
                &self.repo_root,
                "worktree remove",
                &["worktree", "remove", "--force", &path_str],
            )
            .await;

        if let Err(err) = remove_res {
            if path.exists() {
                std::fs::remove_dir_all(path).map_err(|io_err| WorktreeError::Io {
                    action: "remove worktree dir",
                    source: io_err,
                })?;
            }
            let _ = self
                .run_git(&self.repo_root, "worktree prune", &["worktree", "prune"])
                .await;
            if path.exists() {
                return Err(err);
            }
        }

        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(id);
        self.lease_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(id);
        if let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) {
            let _ = std::fs::remove_file(
                self.config
                    .worktree_base_dir
                    .join(format!(".{dir_name}.lock")),
            );
        }
        Ok(())
    }

    async fn run_git(
        &self,
        cwd: &Path,
        action: &'static str,
        args: &[&str],
    ) -> Result<String, WorktreeError> {
        let mut cmd = Command::new("git");
        cmd.current_dir(cwd)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .env("GIT_TERMINAL_PROMPT", "0");

        let child = cmd
            .spawn()
            .map_err(|source| WorktreeError::Io { action, source })?;

        let timeout = self.config.timeout;
        let output = tokio::time::timeout(timeout, child.wait_with_output())
            .await
            .map_err(|_| WorktreeError::GitTimedOut {
                action,
                timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            })?
            .map_err(|source| WorktreeError::Io { action, source })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            return Err(WorktreeError::GitFailed {
                action,
                message: if stderr.is_empty() {
                    format!("exit status {}", output.status)
                } else {
                    stderr
                },
            });
        }

        Ok(String::from_utf8_lossy(&output.stdout)
            .trim_end_matches(['\r', '\n'])
            .to_owned())
    }
}

fn format_worktree_id(seq: u64, label: Option<&str>) -> String {
    let pid = std::process::id();
    let sanitized: String = label
        .unwrap_or("")
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = sanitized.trim_matches('-');
    if trimmed.is_empty() {
        format!("wt-p{pid}-{seq}")
    } else {
        let short: String = trimmed.chars().take(24).collect();
        format!("wt-p{pid}-{seq}-{short}")
    }
}

fn parse_porcelain_paths(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        if line.len() < 4 {
            continue;
        }
        // Preserve leading status column spaces (e.g. " M path") by slicing after "XY ".
        let raw_path = line[3..].trim();
        let normalized = raw_path
            .rsplit_once(" -> ")
            .map_or(raw_path, |(_, to)| to)
            .to_owned();
        if !normalized.is_empty() {
            out.push(normalized);
        }
    }
    out
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n... [truncated]", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn git_exec(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@orangeagent.local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@orangeagent.local")
            .env("GIT_TERMINAL_PROMPT", "0")
            .output()
            .await
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    async fn init_committed_repo(dir: &Path) {
        std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
        std::fs::write(dir.join("src/lib.rs"), "pub fn value() -> i32 { 1 }\n").expect("write");
        git_exec(dir, &["init"]).await;
        git_exec(dir, &["add", "."]).await;
        git_exec(dir, &["commit", "-m", "initial commit"]).await;
    }

    #[tokio::test]
    async fn non_git_workspace_and_unborn_head_return_clear_errors() {
        let plain = tempfile::tempdir().expect("plain tempdir");
        let mgr_plain = WorktreeManager::new(
            plain.path(),
            WorktreeConfig::default_for_workspace(plain.path()),
        );
        let err_plain = mgr_plain
            .create(None)
            .await
            .expect_err("must reject non-git");
        assert!(matches!(err_plain, WorktreeError::NotAGitRepository { .. }));

        let unborn = tempfile::tempdir().expect("unborn tempdir");
        git_exec(unborn.path(), &["init"]).await;
        let mgr_unborn = WorktreeManager::new(
            unborn.path(),
            WorktreeConfig::default_for_workspace(unborn.path()),
        );
        let err_unborn = mgr_unborn
            .create(None)
            .await
            .expect_err("must reject unborn HEAD");
        assert!(matches!(err_unborn, WorktreeError::NoCommitsYet { .. }));
    }

    #[tokio::test]
    async fn concurrent_worktrees_edit_same_relative_path_without_conflict_and_preserve_main() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt-base");
        init_committed_repo(&repo).await;

        let cfg = WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base);
        let mgr = WorktreeManager::new(&repo, cfg);

        let (res_a, res_b) = tokio::join!(mgr.create(Some("Agent A")), mgr.create(Some("Agent B")));
        let lease_a = res_a.expect("lease A");
        let lease_b = res_b.expect("lease B");
        assert_ne!(lease_a.path, lease_b.path);
        assert!(lease_a.path.starts_with(&wt_base));
        assert!(lease_b.path.starts_with(&wt_base));

        // Edit the exact same relative file in both worktrees concurrently.
        std::fs::write(
            lease_a.path.join("src/lib.rs"),
            "pub fn value() -> i32 { 101 }\n",
        )
        .expect("write A");
        std::fs::write(
            lease_b.path.join("src/lib.rs"),
            "pub fn value() -> i32 { 202 }\n",
        )
        .expect("write B");
        std::fs::write(lease_b.path.join("notes.txt"), "new untracked file\n")
            .expect("write untracked B");

        let (sum_a, sum_b) = tokio::join!(
            mgr.inspect_and_finalize(&lease_a),
            mgr.inspect_and_finalize(&lease_b)
        );
        let sum_a = sum_a.expect("summary A");
        let sum_b = sum_b.expect("summary B");

        assert!(sum_a.is_dirty);
        assert!(
            !sum_a.removed,
            "dirty worktree must be kept under RemoveIfClean"
        );
        assert_eq!(sum_a.changed_files, vec!["src/lib.rs".to_owned()]);
        assert!(sum_a.diff_preview.contains("101"));

        assert!(sum_b.is_dirty);
        assert!(!sum_b.removed);
        assert!(sum_b.changed_files.contains(&"src/lib.rs".to_owned()));
        assert!(sum_b.changed_files.contains(&"notes.txt".to_owned()));
        assert!(sum_b.diff_preview.contains("202"));

        // Main workspace must remain untouched.
        let main_content = std::fs::read_to_string(repo.join("src/lib.rs")).expect("read main");
        assert_eq!(main_content, "pub fn value() -> i32 { 1 }\n");

        let cleaned = mgr.cleanup_all().await;
        assert_eq!(cleaned, 2);
        assert_eq!(mgr.tracked_worktrees().len(), 0);
        assert!(!lease_a.path.exists());
        assert!(!lease_b.path.exists());
    }

    #[tokio::test]
    async fn clean_worktree_auto_removed_under_remove_if_clean() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt-base");
        init_committed_repo(&repo).await;

        let cfg = WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base);
        let mgr = WorktreeManager::new(&repo, cfg);
        let lease = mgr.create(Some("clean-check")).await.expect("create");
        assert!(lease.path.exists());

        let summary = mgr
            .inspect_and_finalize(&lease)
            .await
            .expect("finalize clean");
        assert!(!summary.is_dirty);
        assert_eq!(summary.changed_files.len(), 0);
        assert!(summary.removed);
        assert!(!lease.path.exists());
        assert_eq!(mgr.tracked_worktrees().len(), 0);
    }

    #[tokio::test]
    async fn enter_and_exit_worktree_blocks_uncommitted_changes_by_default() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt-base");
        init_committed_repo(&repo).await;

        let cfg = WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base);
        let mgr = WorktreeManager::new(&repo, cfg);

        let lease = mgr
            .enter_worktree(Some("session-feat"))
            .await
            .expect("enter");
        assert!(mgr.current_session_worktree().is_some());

        // Re-entering while active is rejected
        assert!(matches!(
            mgr.enter_worktree(Some("nested")).await,
            Err(WorktreeError::AlreadyInWorktree { .. })
        ));

        // Dirty file blocks exit_worktree(false)
        std::fs::write(lease.path.join("uncommitted.txt"), "wip").expect("write dirty");
        assert!(matches!(
            mgr.exit_worktree(false).await,
            Err(WorktreeError::UncommittedChanges { .. })
        ));
        assert!(mgr.current_session_worktree().is_some());

        // keep_if_dirty = true detaches while preserving dirty worktree
        let dirty_summary = mgr.exit_worktree(true).await.expect("exit keep_if_dirty");
        assert!(dirty_summary.is_dirty);
        assert!(!dirty_summary.removed);
        assert!(lease.path.exists());
        assert!(mgr.current_session_worktree().is_none());

        // Clean enter + exit removes worktree automatically
        let clean_lease = mgr
            .enter_worktree(Some("clean-sess"))
            .await
            .expect("enter clean");
        let clean_summary = mgr.exit_worktree(false).await.expect("exit clean");
        assert!(!clean_summary.is_dirty);
        assert!(clean_summary.removed);
        assert!(!clean_lease.path.exists());
    }

    #[tokio::test]
    async fn prune_stale_on_startup_removes_clean_leftovers_and_keeps_dirty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt-base");
        init_committed_repo(&repo).await;

        let cfg = WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base);
        let clean_path = {
            let crashed_mgr = WorktreeManager::new(&repo, cfg.clone());
            let clean_lease = crashed_mgr
                .create(Some("stale-clean"))
                .await
                .expect("create clean");
            clean_lease.path
        };
        let dirty_path = {
            let crashed_mgr = WorktreeManager::new(&repo, cfg.clone());
            let dirty_lease = crashed_mgr
                .create(Some("stale-dirty"))
                .await
                .expect("create dirty");
            std::fs::write(dirty_lease.path.join("wip.txt"), "unsaved").expect("write dirty");
            dirty_lease.path
        };

        assert!(clean_path.exists());
        assert!(dirty_path.exists());

        let startup_mgr = WorktreeManager::new(&repo, cfg);
        let removed = startup_mgr.prune_stale_on_startup().await;
        assert!(
            removed >= 1,
            "expected clean stale worktree directory removed"
        );
        assert!(
            !clean_path.exists(),
            "clean stale directory should be pruned"
        );
        assert!(
            dirty_path.exists(),
            "dirty stale directory must be preserved"
        );
    }

    #[tokio::test]
    async fn prune_stale_on_startup_skips_actively_locked_concurrent_worktree() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt-base");
        init_committed_repo(&repo).await;

        let cfg = WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base);
        let live_mgr = WorktreeManager::new(&repo, cfg.clone());
        let live_lease = live_mgr.create(Some("live-sibling")).await.expect("create");
        assert!(live_lease.path.exists());

        let other_mgr = WorktreeManager::new(&repo, cfg);
        let removed = other_mgr.prune_stale_on_startup().await;
        assert_eq!(removed, 0);
        assert!(
            live_lease.path.exists(),
            "live concurrent worktree must not be pruned while lease lock is held"
        );
        let _ = live_mgr.cleanup_all().await;
    }
}
