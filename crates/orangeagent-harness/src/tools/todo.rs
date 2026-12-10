use std::sync::{Arc, Mutex as StdMutex};

use async_trait::async_trait;
use orangeagent_core::{
    AgentHook, ConcurrencyMode, HookDecision, HookEvent, HookPhase, SteerQueue, Tool, ToolContext,
    ToolOutput,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const DEFAULT_NAG_ROUNDS: usize = 3;

/// Status of an item managed by [`TodoWriteTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
}

impl TodoStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
        }
    }
}

/// Single checklist item in `todo_write`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub content: String,
    pub status: TodoStatus,
    #[serde(default, alias = "activeForm", skip_serializing_if = "Option::is_none")]
    pub active_form: Option<String>,
}

#[derive(Debug, Default)]
struct TodoState {
    items: Vec<TodoItem>,
    rounds_since_update: usize,
}

/// Thread-safe state tracker for `todo_write` items and multi-turn nag reminders.
#[derive(Debug, Default, Clone)]
pub struct TodoTracker {
    state: Arc<StdMutex<TodoState>>,
}

impl TodoTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&self, items: Vec<TodoItem>) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.items = items;
        guard.rounds_since_update = 0;
    }

    pub fn items(&self) -> Vec<TodoItem> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .items
            .clone()
    }

    /// Increment the stale-round counter when unfinished todos exist and emit a reminder
    /// once `threshold` consecutive rounds pass without a `todo_write` update.
    pub fn tick_round_and_check_nag(&self, threshold: usize) -> Option<String> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let unfinished = guard
            .items
            .iter()
            .filter(|i| i.status != TodoStatus::Completed)
            .count();
        if unfinished == 0 {
            guard.rounds_since_update = 0;
            return None;
        }
        guard.rounds_since_update += 1;
        if guard.rounds_since_update >= threshold.max(1) {
            let rounds = guard.rounds_since_update;
            guard.rounds_since_update = 0;
            return Some(format!(
                "<system-reminder>You have {unfinished} unfinished todo item(s) and have not updated `todo_write` for {rounds} consecutive rounds. Please update `todo_write` to reflect current progress.</system-reminder>"
            ));
        }
        None
    }

    /// Format unfinished items (`pending` / `in_progress`) for compaction preservation.
    pub fn unfinished_lines(&self) -> Vec<String> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .items
            .iter()
            .filter(|i| i.status != TodoStatus::Completed)
            .map(|i| {
                let active = i
                    .active_form
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map_or_else(String::new, |s| format!(" ({s})"));
                format!("[{}] {}{active}", i.status.as_str(), i.content)
            })
            .collect()
    }
}

/// Lightweight in-session checklist tool (`todo_write`).
pub struct TodoWriteTool {
    tracker: TodoTracker,
}

impl Default for TodoWriteTool {
    fn default() -> Self {
        Self::new()
    }
}

impl TodoWriteTool {
    pub fn new() -> Self {
        Self {
            tracker: TodoTracker::new(),
        }
    }

    pub fn with_tracker(tracker: TodoTracker) -> Self {
        Self { tracker }
    }

    pub fn tracker(&self) -> &TodoTracker {
        &self.tracker
    }
}

#[derive(Debug, Deserialize)]
struct TodoWriteArgs {
    todos: Vec<TodoItem>,
}

#[async_trait]
impl Tool for TodoWriteTool {
    fn name(&self) -> &str {
        "todo_write"
    }

    fn description(&self) -> &str {
        "Update the structured task checklist (`pending`, `in_progress`, `completed`, and optional `active_form`)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": { "type": "string" },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"]
                            },
                            "active_form": { "type": "string" }
                        },
                        "required": ["content", "status"]
                    }
                }
            },
            "required": ["todos"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("todo_write cancelled");
        }
        let parsed: TodoWriteArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => {
                return ToolOutput::error(format!("invalid arguments for `todo_write`: {err}"));
            }
        };
        if parsed.todos.iter().any(|t| t.content.trim().is_empty()) {
            return ToolOutput::error("each todo item must have non-empty `content`");
        }

        let total = parsed.todos.len();
        let completed = parsed
            .todos
            .iter()
            .filter(|t| t.status == TodoStatus::Completed)
            .count();
        let in_progress = parsed
            .todos
            .iter()
            .filter(|t| t.status == TodoStatus::InProgress)
            .count();
        let pending = total.saturating_sub(completed + in_progress);

        self.tracker.update(parsed.todos);
        ToolOutput::ok(
            json!({
                "updated": true,
                "total": total,
                "pending": pending,
                "in_progress": in_progress,
                "completed": completed
            })
            .to_string(),
        )
    }
}

/// Hook that nudges the model via [`SteerQueue`] when unfinished todos go un-updated
/// for `threshold` consecutive model calls.
pub struct TodoNagHook {
    tracker: TodoTracker,
    steer: SteerQueue,
    threshold: usize,
}

impl TodoNagHook {
    pub fn new(tracker: TodoTracker, steer: SteerQueue) -> Self {
        Self {
            tracker,
            steer,
            threshold: DEFAULT_NAG_ROUNDS,
        }
    }

    #[must_use]
    pub fn with_threshold(mut self, threshold: usize) -> Self {
        self.threshold = threshold.max(1);
        self
    }
}

#[async_trait]
impl AgentHook for TodoNagHook {
    fn name(&self) -> &str {
        "todo_nag"
    }

    async fn on_event(&self, event: &HookEvent) -> HookDecision {
        if event.phase == HookPhase::AfterModelCall
            && let Some(nag) = self.tracker.tick_round_and_check_nag(self.threshold)
        {
            self.steer.push(nag);
        }
        HookDecision::PassThrough
    }
}

#[cfg(test)]
mod tests {
    use tokio_util::sync::CancellationToken;

    use super::*;

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn step37_todo_write_updates_items_and_nag_triggers_after_stale_rounds() {
        let steer = SteerQueue::new();
        let tool = TodoWriteTool::new();
        let hook = TodoNagHook::new(tool.tracker().clone(), steer.clone()).with_threshold(3);

        let out = tool
            .execute(
                json!({
                    "todos": [
                        {
                            "content": "Write tests",
                            "status": "completed"
                        },
                        {
                            "content": "Implement TaskStore",
                            "status": "in_progress",
                            "active_form": "Implementing TaskStore"
                        },
                        {
                            "content": "Run clippy",
                            "status": "pending"
                        }
                    ]
                }),
                &dummy_ctx(),
            )
            .await;
        assert!(!out.is_error, "todo_write failed: {}", out.content);
        assert_eq!(tool.tracker().items().len(), 3);
        assert_eq!(tool.tracker().unfinished_lines().len(), 2);

        let event = HookEvent {
            phase: HookPhase::AfterModelCall,
            turn_id: "t1".into(),
            tool_name: None,
            payload: json!({}),
        };
        hook.on_event(&event).await;
        hook.on_event(&event).await;
        assert!(steer.is_empty(), "should not nag before threshold");

        hook.on_event(&event).await;
        let nags = steer.drain_all();
        assert_eq!(nags.len(), 1, "expected nag after 3 stale rounds");
        assert!(nags[0].contains("todo_write"));
    }
}
