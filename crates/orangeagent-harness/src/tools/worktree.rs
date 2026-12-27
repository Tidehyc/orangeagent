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
/// Blocks on uncommitted changes by default (`force = false`). Note: currently `force = true`
/// forwards to [`WorktreeManager::exit_worktree`] (`keep_if_dirty = true`), which clears the
/// session lease while preserving the dirty worktree directory on disk rather than deleting it.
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
    #[serde(default)]
    force: bool,
}

#[async_trait]
impl Tool for ExitWorktreeTool {
    fn name(&self) -> &str {
        "exit_worktree"
    }

    fn description(&self) -> &str {
        "Exit and remove the active session git worktree. Refuses if uncommitted changes exist unless `force: true`."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "force": {
                    "type": "boolean",
                    "description": "Set true to discard uncommitted changes and remove the worktree."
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
        match self.manager.exit_worktree(parsed.force).await {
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
