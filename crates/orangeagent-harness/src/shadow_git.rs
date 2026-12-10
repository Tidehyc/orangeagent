use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::workspace::fnv1a_64;

const DEFAULT_GIT_TIMEOUT_SECS: u64 = 5;

const DEFENSE_IN_DEPTH_EXCLUDES: &str = "\
# OrangeAgent Shadow-Git defense-in-depth exclusions (keep sidecar fast and secret-free)
.git/
.orangeagent/memory/
target/
node_modules/
.venv/
venv/
__pycache__/
dist/
build/
.env
.env.*
*.key
*.pem
*.p12
*.pfx
id_rsa
id_ed25519
";

/// Configuration for [`ShadowGit`] sidecar snapshots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowGitConfig {
    pub shadow_git_dir: PathBuf,
    pub timeout: Duration,
}

impl ShadowGitConfig {
    /// Place the sidecar bare repository at `<base_data_dir>/projects/<workspace-hash>/shadow-git`.
    pub fn default_for_workspace(base_data_dir: &Path, workspace_root: &Path) -> Self {
        let canonical =
            std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
        let hash = fnv1a_64(canonical.to_string_lossy().as_bytes());
        Self {
            shadow_git_dir: base_data_dir
                .join("projects")
                .join(format!("{hash:016x}"))
                .join("shadow-git"),
            timeout: Duration::from_secs(DEFAULT_GIT_TIMEOUT_SECS),
        }
    }

    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(100));
        self
    }
}

/// Snapshot fingerprint stored alongside a Checkpoint/Resume boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowCheckpoint {
    pub commit_sha: String,
    pub tree_sha: String,
    pub tracked_files: Vec<String>,
    pub created_at_ms: u64,
}

/// Best-effort result of taking a sidecar snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotOutcome {
    Created(ShadowCheckpoint),
    BestEffortFailed { reason: String },
}

/// Kind of filesystem change observed between a checkpoint and the live workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DriftKind {
    Modified,
    Added,
    Deleted,
    Renamed { from: String },
}

/// A single workspace path that drifted while the agent was paused or interrupted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriftedFile {
    pub path: String,
    pub kind: DriftKind,
    pub previously_tracked: bool,
}

/// Workspace drift summary computed before resuming an interrupted turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceDriftReport {
    pub checkpoint_sha: String,
    pub drifted_files: Vec<DriftedFile>,
}

impl WorkspaceDriftReport {
    pub fn has_drift(&self) -> bool {
        !self.drifted_files.is_empty()
    }

    /// Render a structured `<recovery_drift>` block designed to be appended to the latest
    /// User message (preserving static System Prompt KV cache prefix).
    pub fn render_recovery_drift_block(&self) -> Option<String> {
        if self.drifted_files.is_empty() {
            return None;
        }
        let mut out = format!(
            "<recovery_drift checkpoint=\"{}\">\n\
             WARNING: The workspace changed externally since the last checkpoint.\n\
             You MUST re-read the drifted files below before editing them; do NOT rely on stale context from earlier turns:\n",
            self.checkpoint_sha
        );
        for item in &self.drifted_files {
            let tag = if item.previously_tracked {
                " [edited earlier]"
            } else {
                ""
            };
            match &item.kind {
                DriftKind::Modified => {
                    let _ = writeln!(out, "- MODIFIED{tag}: {}", item.path);
                }
                DriftKind::Added => {
                    let _ = writeln!(out, "- ADDED{tag}: {}", item.path);
                }
                DriftKind::Deleted => {
                    let _ = writeln!(out, "- DELETED{tag}: {}", item.path);
                }
                DriftKind::Renamed { from } => {
                    let _ = writeln!(out, "- RENAMED{tag}: {from} -> {}", item.path);
                }
            }
        }
        out.push_str("</recovery_drift>");
        Some(out)
    }
}

/// Sidecar Shadow-Git snapshot manager that never touches the user's `.git` repository.
#[derive(Debug, Clone)]
pub struct ShadowGit {
    workspace_root: PathBuf,
    config: ShadowGitConfig,
}

impl ShadowGit {
    pub fn new(
        workspace_root: impl Into<PathBuf>,
        config: ShadowGitConfig,
    ) -> std::io::Result<Self> {
        let workspace_root = std::fs::canonicalize(workspace_root.into())?;
        Ok(Self {
            workspace_root,
            config,
        })
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn shadow_git_dir(&self) -> &Path {
        &self.config.shadow_git_dir
    }

    /// Best-effort sidecar snapshot (`git add -A` + `write-tree` + `commit-tree` + `update-ref`).
    /// Never fails a main turn when snapshots are unavailable or slow.
    pub async fn checkpoint(&self, label: &str, tracked_files: Vec<String>) -> SnapshotOutcome {
        match self.checkpoint_inner(label, tracked_files).await {
            Ok(cp) => SnapshotOutcome::Created(cp),
            Err(reason) => SnapshotOutcome::BestEffortFailed { reason },
        }
    }

    /// Compare live workspace state against `checkpoint.commit_sha` using an ephemeral index
    /// (excluding build artifacts and secret patterns configured in `info/exclude`).
    pub async fn detect_drift(
        &self,
        checkpoint: &ShadowCheckpoint,
    ) -> Result<WorkspaceDriftReport, String> {
        self.init_if_needed().await?;

        let temp_dir = tempfile::Builder::new()
            .prefix("orangeagent-shadow-idx-")
            .tempdir()
            .map_err(|err| format!("failed to allocate temp shadow index dir: {err}"))?;
        let index_path = temp_dir.path().join("shadow.index");
        let index_str = index_path.to_string_lossy().into_owned();
        let env = [("GIT_INDEX_FILE", index_str.as_str())];

        self.run_worktree_git(&["read-tree", &checkpoint.commit_sha], &env)
            .await?;
        self.run_worktree_git(&["add", "-A"], &env).await?;
        let diff_raw = self
            .run_worktree_git(
                &[
                    "diff",
                    "--cached",
                    "--name-status",
                    "-M",
                    &checkpoint.commit_sha,
                ],
                &env,
            )
            .await?;

        let drifted_files = parse_name_status(&diff_raw, &checkpoint.tracked_files);
        Ok(WorkspaceDriftReport {
            checkpoint_sha: checkpoint.commit_sha.clone(),
            drifted_files,
        })
    }

    /// Restore the workspace contents back to `checkpoint_sha` while leaving excluded secrets
    /// and the user's own `.git` untouched.
    pub async fn restore_checkpoint(&self, checkpoint_sha: &str) -> Result<(), String> {
        let probe = ShadowCheckpoint {
            commit_sha: checkpoint_sha.to_owned(),
            tree_sha: String::new(),
            tracked_files: Vec::new(),
            created_at_ms: 0,
        };
        let drift = self.detect_drift(&probe).await?;

        for item in &drift.drifted_files {
            if matches!(item.kind, DriftKind::Added | DriftKind::Renamed { .. }) {
                let target = self.workspace_root.join(&item.path);
                if target.exists() {
                    let _ = std::fs::remove_file(&target);
                }
            }
        }

        let temp_dir = tempfile::Builder::new()
            .prefix("orangeagent-shadow-restore-")
            .tempdir()
            .map_err(|err| format!("failed to allocate restore index dir: {err}"))?;
        let index_path = temp_dir.path().join("restore.index");
        let index_str = index_path.to_string_lossy().into_owned();
        let env = [("GIT_INDEX_FILE", index_str.as_str())];

        self.run_worktree_git(&["read-tree", checkpoint_sha], &env)
            .await?;
        let ls_files = self
            .run_worktree_git(&["ls-tree", "-r", "--name-only", checkpoint_sha], &env)
            .await?;
        if !ls_files.trim().is_empty() {
            self.run_worktree_git(&["checkout-index", "-a", "-f"], &env)
                .await?;
        }
        Ok(())
    }

    async fn checkpoint_inner(
        &self,
        label: &str,
        tracked_files: Vec<String>,
    ) -> Result<ShadowCheckpoint, String> {
        self.init_if_needed().await?;
        self.run_worktree_git(&["add", "-A"], &[]).await?;
        let tree_sha = self.run_worktree_git(&["write-tree"], &[]).await?;

        let parent = self
            .run_worktree_git(&["rev-parse", "--verify", "refs/heads/shadow"], &[])
            .await
            .ok();

        let msg = if label.trim().is_empty() {
            "orangeagent shadow checkpoint"
        } else {
            label
        };

        let commit_sha = if let Some(parent_sha) = parent.as_deref() {
            self.run_worktree_git(
                &["commit-tree", &tree_sha, "-p", parent_sha, "-m", msg],
                &[],
            )
            .await?
        } else {
            self.run_worktree_git(&["commit-tree", &tree_sha, "-m", msg], &[])
                .await?
        };

        self.run_worktree_git(&["update-ref", "refs/heads/shadow", &commit_sha], &[])
            .await?;

        Ok(ShadowCheckpoint {
            commit_sha,
            tree_sha,
            tracked_files,
            created_at_ms: now_epoch_ms(),
        })
    }

    async fn init_if_needed(&self) -> Result<(), String> {
        if !self.config.shadow_git_dir.join("HEAD").is_file() {
            std::fs::create_dir_all(&self.config.shadow_git_dir).map_err(|err| {
                format!(
                    "failed to create shadow-git dir `{}`: {err}",
                    self.config.shadow_git_dir.display()
                )
            })?;
            let dir_arg = self.config.shadow_git_dir.to_string_lossy().into_owned();
            run_git_process(&["init", "--bare", &dir_arg], self.config.timeout, &[]).await?;
            self.run_worktree_git(&["symbolic-ref", "HEAD", "refs/heads/shadow"], &[])
                .await?;
        }

        let info_dir = self.config.shadow_git_dir.join("info");
        std::fs::create_dir_all(&info_dir)
            .map_err(|err| format!("failed to create shadow-git info dir: {err}"))?;
        let exclude_path = info_dir.join("exclude");
        let needs_write = match std::fs::read_to_string(&exclude_path) {
            Ok(existing) => existing != DEFENSE_IN_DEPTH_EXCLUDES,
            Err(_) => true,
        };
        if needs_write {
            std::fs::write(&exclude_path, DEFENSE_IN_DEPTH_EXCLUDES)
                .map_err(|err| format!("failed to write shadow-git exclude: {err}"))?;
        }

        Ok(())
    }

    async fn run_worktree_git(
        &self,
        args: &[&str],
        extra_env: &[(&str, &str)],
    ) -> Result<String, String> {
        let git_dir = self.config.shadow_git_dir.to_string_lossy().into_owned();
        let work_tree = self.workspace_root.to_string_lossy().into_owned();

        let mut full_args = Vec::with_capacity(args.len() + 8);
        full_args.extend([
            "--git-dir",
            git_dir.as_str(),
            "--work-tree",
            work_tree.as_str(),
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.quotepath=false",
        ]);
        full_args.extend_from_slice(args);

        run_git_process(&full_args, self.config.timeout, extra_env).await
    }
}

async fn run_git_process(
    args: &[&str],
    timeout: Duration,
    extra_env: &[(&str, &str)],
) -> Result<String, String> {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_AUTHOR_NAME", "OrangeAgent")
        .env("GIT_AUTHOR_EMAIL", "shadow@orangeagent.local")
        .env("GIT_COMMITTER_NAME", "OrangeAgent")
        .env("GIT_COMMITTER_EMAIL", "shadow@orangeagent.local");

    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    let child = cmd
        .spawn()
        .map_err(|err| format!("failed to spawn git: {err}"))?;

    let output = tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .map_err(|_| format!("shadow-git timed out after {}ms", timeout.as_millis()))?
        .map_err(|err| format!("shadow-git wait failed: {err}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "git {:?} failed ({}): {}",
            args.last().unwrap_or(&""),
            output.status,
            stderr.trim()
        ));
    }

    Ok(String::from_utf8_lossy(&output.stdout)
        .trim_end()
        .to_owned())
}

fn parse_name_status(raw: &str, tracked_files: &[String]) -> Vec<DriftedFile> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() < 2 {
            continue;
        }
        let status = parts[0];
        if status.starts_with('R') && parts.len() >= 3 {
            let from = parts[1].to_owned();
            let path = parts[2].to_owned();
            let previously_tracked = tracked_files.iter().any(|t| t == &from || t == &path);
            out.push(DriftedFile {
                path,
                kind: DriftKind::Renamed { from },
                previously_tracked,
            });
            continue;
        }

        let path = parts[1].to_owned();
        let kind = match status {
            "A" => DriftKind::Added,
            "D" => DriftKind::Deleted,
            _ => DriftKind::Modified,
        };
        let previously_tracked = tracked_files.iter().any(|t| t == &path);
        out.push(DriftedFile {
            path,
            kind,
            previously_tracked,
        });
    }
    out
}

fn now_epoch_ms() -> u64 {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn shadow_git_never_touches_user_git_and_excludes_secrets_and_build_artifacts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(ws.join(".git")).expect("mkdir user .git");
        std::fs::create_dir_all(ws.join("target")).expect("mkdir target");
        std::fs::write(ws.join(".git/HEAD"), "ref: refs/heads/user-custom\n").expect("user HEAD");
        std::fs::write(ws.join("main.rs"), "fn main() {}\n").expect("main.rs");
        std::fs::write(ws.join(".env"), "API_KEY=supersecret\n").expect(".env");
        std::fs::write(ws.join("priv.key"), "PRIVATE").expect("key");
        std::fs::write(ws.join("target/bin.out"), "artifact").expect("target artifact");

        let cfg = ShadowGitConfig::default_for_workspace(&data_dir, &ws);
        let shadow = ShadowGit::new(&ws, cfg).expect("shadow");
        let SnapshotOutcome::Created(cp) = shadow
            .checkpoint("turn-1", vec!["main.rs".to_owned()])
            .await
        else {
            panic!("checkpoint failed");
        };

        // User's own .git must be untouched.
        assert_eq!(
            std::fs::read_to_string(ws.join(".git/HEAD")).expect("read user HEAD"),
            "ref: refs/heads/user-custom\n"
        );
        assert!(shadow.shadow_git_dir().starts_with(&data_dir));

        let files = shadow
            .run_worktree_git(&["ls-tree", "-r", "--name-only", &cp.commit_sha], &[])
            .await
            .expect("ls-tree");
        assert_eq!(files.lines().collect::<Vec<_>>(), vec!["main.rs"]);
    }

    #[tokio::test]
    async fn detect_drift_identifies_modified_deleted_added_and_renamed_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(ws.join("src")).expect("mkdir src");
        std::fs::write(ws.join("src/a.rs"), "pub fn a() -> i32 { 1 }\n").expect("a.rs");
        std::fs::write(ws.join("src/b.rs"), "pub fn b() -> i32 { 2 }\n").expect("b.rs");
        std::fs::write(
            ws.join("src/old_name.rs"),
            "pub fn long_enough_for_git_rename_detection_1() {}\n\
             pub fn long_enough_for_git_rename_detection_2() {}\n\
             pub fn long_enough_for_git_rename_detection_3() {}\n",
        )
        .expect("old_name.rs");

        let shadow = ShadowGit::new(&ws, ShadowGitConfig::default_for_workspace(&data_dir, &ws))
            .expect("shadow");
        let SnapshotOutcome::Created(cp) = shadow
            .checkpoint("before-pause", vec!["src/a.rs".to_owned()])
            .await
        else {
            panic!("checkpoint");
        };

        // Simulate human edits while agent paused.
        std::fs::write(ws.join("src/a.rs"), "pub fn a() -> i32 { 999 }\n").expect("modify a");
        std::fs::remove_file(ws.join("src/b.rs")).expect("delete b");
        std::fs::write(ws.join("src/c.rs"), "pub fn c() {}\n").expect("add c");
        std::fs::rename(ws.join("src/old_name.rs"), ws.join("src/new_name.rs")).expect("rename");

        let drift = shadow.detect_drift(&cp).await.expect("detect drift");
        assert!(drift.has_drift());

        let block = drift
            .render_recovery_drift_block()
            .expect("recovery_drift block");
        assert!(block.contains("<recovery_drift"));
        assert!(block.contains("MODIFIED [edited earlier]: src/a.rs"));
        assert!(block.contains("DELETED: src/b.rs"));
        assert!(block.contains("ADDED: src/c.rs"));
        assert!(block.contains("RENAMED: src/old_name.rs -> src/new_name.rs"));
    }

    #[tokio::test]
    async fn clean_resume_has_no_drift_and_restore_reverts_workspace_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");
        std::fs::write(ws.join("keep.txt"), "v1\n").expect("keep");

        let shadow = ShadowGit::new(&ws, ShadowGitConfig::default_for_workspace(&data_dir, &ws))
            .expect("shadow");
        let SnapshotOutcome::Created(cp) = shadow.checkpoint("clean", Vec::new()).await else {
            panic!("checkpoint");
        };

        let clean = shadow.detect_drift(&cp).await.expect("clean detect");
        assert!(!clean.has_drift());
        assert!(clean.render_recovery_drift_block().is_none());

        std::fs::write(ws.join("keep.txt"), "v2_dirty\n").expect("dirty");
        std::fs::write(ws.join("extra.txt"), "untracked\n").expect("extra");
        shadow
            .restore_checkpoint(&cp.commit_sha)
            .await
            .expect("restore");

        assert_eq!(
            std::fs::read_to_string(ws.join("keep.txt")).unwrap(),
            "v1\n"
        );
        assert!(!ws.join("extra.txt").exists());
    }
}
