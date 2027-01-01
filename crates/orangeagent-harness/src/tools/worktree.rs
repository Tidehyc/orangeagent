use std::sync::Arc;

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, Tool, ToolContext, ToolOutput};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::WorktreeManager;

/// Session-level tool to enter an isolated git worktree without spawning a subagent.
pub struct EnterWorktreeTool {
    manager: Arc<WorktreeManager>,
}

impl EnterWorktreeTool {
    pub fn new(manager: Arc<WorktreeManager>) -> Self {
        Self { manager }
    }
}

#[derive(Debug, Deserialize)]
struct EnterWorktreeArgs {
    #[serde(default)]
    label: Option<String>,
}

#[async_trait]
impl Tool for EnterWorktreeTool {
    fn name(&self) -> &str {
        "enter_worktree"
    }

    fn description(&self) -> &str {
        "Create and enter an isolated git worktree for the current session so edits do not touch the main working tree."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "Optional short label for the worktree directory/branch name."
                }
            }
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("enter_worktree cancelled");
        }
        let parsed: EnterWorktreeArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::error(format!("invalid arguments: {err}")),
        };
        match self.manager.enter_worktree(parsed.label.as_deref()).await {
            Ok(lease) => ToolOutput::ok(
                json!({
                    "id": lease.id,
                    "worktree_path": lease.path,
                    "base_head": lease.base_head,
                })
                .to_string(),
            ),
            Err(err) => ToolOutput::error(err.to_string()),
        }
    }
}

/// Session-level tool to exit the active git worktree.
///
/// Clean worktrees are removed automatically. Uncommitted changes are blocked by default
/// (`keep_if_dirty = false`); when `keep_if_dirty = true` (legacy alias: `force = true`),
/// the session lease is cleared while preserving the dirty worktree directory on disk.
pub struct ExitWorktreeTool {
    manager: Arc<WorktreeManager>,
}

impl ExitWorktreeTool {
    pub fn new(manager: Arc<WorktreeManager>) -> Self {
        Self { manager }
    }
}

#[derive(Debug, Deserialize)]
struct ExitWorktreeArgs {
    #[serde(default, alias = "force")]
    keep_if_dirty: bool,
}

#[async_trait]
impl Tool for ExitWorktreeTool {
    fn name(&self) -> &str {
        "exit_worktree"
    }

    fn description(&self) -> &str {
        "Exit the active session git worktree (removes it if clean). Refuses if uncommitted changes exist unless `keep_if_dirty: true`, which detaches while preserving the dirty directory on disk."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "keep_if_dirty": {
                    "type": "boolean",
                    "description": "When true, detach the session from a dirty worktree while preserving its directory and uncommitted changes on disk (removed: false). Clean worktrees are always removed."
                }
            }
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("exit_worktree cancelled");
        }
        let parsed: ExitWorktreeArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::error(format!("invalid arguments: {err}")),
        };
        match self.manager.exit_worktree(parsed.keep_if_dirty).await {
            Ok(summary) => ToolOutput::ok(
                json!({
                    "id": summary.id,
                    "path": summary.path,
                    "is_dirty": summary.is_dirty,
                    "removed": summary.removed,
                    "changed_files": summary.changed_files,
                    "diff_stat": summary.diff_stat,
                })
                .to_string(),
            ),
            Err(err) => ToolOutput::error(err.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use tokio::process::Command;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::WorktreeConfig;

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
        std::fs::write(dir.join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").expect("write");
        git_exec(dir, &["init"]).await;
        git_exec(dir, &["add", "."]).await;
        git_exec(dir, &["commit", "-m", "initial"]).await;
    }

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        }
    }

    #[test]
    fn exit_worktree_schema_matches_keep_if_dirty_semantics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mgr = Arc::new(WorktreeManager::with_defaults(dir.path()));
        let tool = ExitWorktreeTool::new(mgr);
        let schema = tool.parameters_schema();
        let props = schema["properties"].as_object().expect("properties");
        assert!(props.contains_key("keep_if_dirty"));
        assert!(!props.contains_key("force"));
        let desc = tool.description().to_ascii_lowercase();
        assert!(!desc.contains("discard"));
        assert!(desc.contains("preserving"));
        let prop_desc = props["keep_if_dirty"]["description"]
            .as_str()
            .expect("prop desc")
            .to_ascii_lowercase();
        assert!(!prop_desc.contains("discard"));
        assert!(prop_desc.contains("preserving"));
    }

    #[tokio::test]
    async fn exit_worktree_keep_if_dirty_and_legacy_force_alias_preserve_dirty_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt-base");
        init_committed_repo(&repo).await;

        let mgr = Arc::new(WorktreeManager::new(
            &repo,
            WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base),
        ));
        let enter_tool = EnterWorktreeTool::new(Arc::clone(&mgr));
        let exit_tool = ExitWorktreeTool::new(Arc::clone(&mgr));

        // 1. Dirty worktree + default {} refuses and keeps lease & directory
        let enter1 = enter_tool
            .execute(json!({ "label": "opt-b" }), &dummy_ctx())
            .await;
        assert!(!enter1.is_error, "enter1 failed: {}", enter1.content);
        let wt1 = PathBuf::from(
            serde_json::from_str::<Value>(&enter1.content).expect("json")["worktree_path"]
                .as_str()
                .expect("worktree_path"),
        );
        std::fs::write(wt1.join("wip.txt"), "keep me").expect("write dirty");

        let refuse_out = exit_tool.execute(json!({}), &dummy_ctx()).await;
        assert!(refuse_out.is_error);
        assert!(
            refuse_out.content.contains("keep_if_dirty"),
            "error should mention keep_if_dirty, got: {}",
            refuse_out.content
        );
        assert!(wt1.exists());
        assert!(mgr.current_session_worktree().is_some());

        // 2. keep_if_dirty = true detaches and preserves dirty directory & file
        let keep_out = exit_tool
            .execute(json!({ "keep_if_dirty": true }), &dummy_ctx())
            .await;
        assert!(
            !keep_out.is_error,
            "keep_if_dirty exit failed: {}",
            keep_out.content
        );
        let keep_json: Value = serde_json::from_str(&keep_out.content).expect("keep json");
        assert_eq!(keep_json["is_dirty"], json!(true));
        assert_eq!(keep_json["removed"], json!(false));
        assert_eq!(keep_json["changed_files"], json!(["wip.txt"]));
        assert!(wt1.exists());
        assert_eq!(
            std::fs::read_to_string(wt1.join("wip.txt")).expect("read wip"),
            "keep me"
        );
        assert!(mgr.current_session_worktree().is_none());

        // 3. Legacy alias force = true behaves identically (non-destructive preservation)
        let enter2 = enter_tool
            .execute(json!({ "label": "opt-b-alias" }), &dummy_ctx())
            .await;
        assert!(!enter2.is_error, "enter2 failed: {}", enter2.content);
        let wt2 = PathBuf::from(
            serde_json::from_str::<Value>(&enter2.content).expect("json")["worktree_path"]
                .as_str()
                .expect("worktree_path"),
        );
        std::fs::write(wt2.join("legacy.txt"), "still here").expect("write legacy");

        let alias_out = exit_tool
            .execute(json!({ "force": true }), &dummy_ctx())
            .await;
        assert!(
            !alias_out.is_error,
            "legacy force alias exit failed: {}",
            alias_out.content
        );
        let alias_json: Value = serde_json::from_str(&alias_out.content).expect("alias json");
        assert_eq!(alias_json["is_dirty"], json!(true));
        assert_eq!(alias_json["removed"], json!(false));
        assert_eq!(alias_json["changed_files"], json!(["legacy.txt"]));
        assert!(wt2.exists());
        assert_eq!(
            std::fs::read_to_string(wt2.join("legacy.txt")).expect("read legacy"),
            "still here"
        );
        assert!(mgr.current_session_worktree().is_none());

        // 4. Clean enter + exit removes automatically
        let enter3 = enter_tool
            .execute(json!({ "label": "opt-b-clean" }), &dummy_ctx())
            .await;
        assert!(!enter3.is_error);
        let wt3 = PathBuf::from(
            serde_json::from_str::<Value>(&enter3.content).expect("json")["worktree_path"]
                .as_str()
                .expect("worktree_path"),
        );
        let clean_exit = exit_tool.execute(json!({}), &dummy_ctx()).await;
        assert!(
            !clean_exit.is_error,
            "clean exit failed: {}",
            clean_exit.content
        );
        let clean_json: Value = serde_json::from_str(&clean_exit.content).expect("clean json");
        assert_eq!(clean_json["is_dirty"], json!(false));
        assert_eq!(clean_json["removed"], json!(true));
        assert!(!wt3.exists());
    }
}
