use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::{
    AgentEvent, CompositeHook, EventSink, HookDecision, HookEvent, HookPhase, PreExecCommit,
    ToolContext, ToolOutput, ToolRegistry, parse_tool_arguments,
};

const COOPERATIVE_ABORT_GRACE_MS: u64 = 600;

#[derive(Clone)]
pub(crate) struct ToolExecEnv {
    pub(crate) registry: ToolRegistry,
    pub(crate) hooks: CompositeHook,
    pub(crate) output_preview_chars: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedToolCall {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: Value,
    pub(crate) malformed_error: Option<String>,
}

pub(crate) enum SingleToolOutcome {
    Completed {
        call_id: String,
        name: String,
        output: ToolOutput,
        pre_exec_commit: Option<PreExecCommit>,
    },
    ShortCircuit(String),
}

pub(crate) fn truncate_tool_preview(content: &str, max_chars: usize) -> String {
    if content.chars().count() <= max_chars {
        return content.to_string();
    }
    let prefix: String = content.chars().take(max_chars).collect();
    format!("{prefix}...")
}

pub(crate) fn emit_loop_event(events: Option<&EventSink>, event: AgentEvent) {
    if let Some(sink) = events {
        let _ = sink.send(event);
    }
}

pub(crate) fn complete_tool_call(
    output_preview_chars: usize,
    call_id: String,
    name: String,
    output: ToolOutput,
    pre_exec_commit: Option<PreExecCommit>,
    events: Option<&EventSink>,
) -> SingleToolOutcome {
    emit_loop_event(
        events,
        AgentEvent::ToolCallFinished {
            call_id: call_id.clone(),
            name: name.clone(),
            is_error: output.is_error,
            output_preview: truncate_tool_preview(&output.content, output_preview_chars),
        },
    );
    SingleToolOutcome::Completed {
        call_id,
        name,
        output,
        pre_exec_commit,
    }
}

/// Shared execution pipeline for both pre-streamed and batch-executed tool calls:
/// `BeforeToolUse` hook -> `ToolCallStarted` -> `Tool::execute` / `execute_speculative` -> `AfterToolUse` hook -> `ToolCallFinished`.
#[allow(clippy::too_many_lines)]
pub(crate) async fn execute_single_tool(
    env: &ToolExecEnv,
    turn_id: &str,
    call: PreparedToolCall,
    events: Option<&EventSink>,
    cancel: &CancellationToken,
    speculative: bool,
) -> SingleToolOutcome {
    if let Some(pre_error) = call.malformed_error {
        let output = ToolOutput::error(pre_error);
        return complete_tool_call(
            env.output_preview_chars,
            call.id,
            call.name,
            output,
            None,
            events,
        );
    }

    let mut args = call.arguments;
    let before = env
        .hooks
        .dispatch(&HookEvent {
            phase: HookPhase::BeforeToolUse,
            turn_id: turn_id.to_string(),
            tool_name: Some(call.name.clone()),
            payload: args.clone(),
        })
        .await;

    match before {
        HookDecision::PassThrough | HookDecision::Allow => {}
        HookDecision::Modify(updated_args) => args = updated_args,
        HookDecision::Deny(reason) => {
            let output = ToolOutput::error(format!("Tool call denied: {reason}"));
            return complete_tool_call(
                env.output_preview_chars,
                call.id,
                call.name,
                output,
                None,
                events,
            );
        }
        HookDecision::ShortCircuit(text) => return SingleToolOutcome::ShortCircuit(text),
    }

    emit_loop_event(
        events,
        AgentEvent::ToolCallStarted {
            call_id: call.id.clone(),
            name: call.name.clone(),
            arguments: args.clone(),
        },
    );

    let args_snapshot = args.clone();
    let tool = env.registry.get(&call.name);
    let (mut output, mut pre_exec_commit) = match tool {
        Some(tool) => {
            let ctx = ToolContext {
                turn_id: turn_id.to_string(),
                call_id: call.id.clone(),
                cancel: cancel.clone(),
            };
            if speculative {
                tool.execute_speculative(args, &ctx).await
            } else {
                (tool.execute(args, &ctx).await, None)
            }
        }
        None => (ToolOutput::error(format!("Unknown tool `{}`", call.name)), None),
    };
    if output.is_error {
        pre_exec_commit = None;
    }

    let after = env
        .hooks
        .dispatch(&HookEvent {
            phase: HookPhase::AfterToolUse,
            turn_id: turn_id.to_string(),
            tool_name: Some(call.name.clone()),
            payload: json!({
                "call_id": call.id,
                "arguments": args_snapshot,
                "content": output.content,
                "is_error": output.is_error,
            }),
        })
        .await;

    match after {
        HookDecision::PassThrough | HookDecision::Allow => {}
        HookDecision::Modify(updated) => {
            if updated.get("preventContinuation").and_then(Value::as_bool) == Some(true) {
                let reason = updated
                    .get("stopReason")
                    .or_else(|| updated.get("reason"))
                    .and_then(Value::as_str)
                    .unwrap_or("stopped by post-tool hook")
                    .to_string();
                return SingleToolOutcome::ShortCircuit(reason);
            }
            if let Some(content) = updated.get("content").and_then(Value::as_str) {
                output.content = content.to_string();
            }
            if let Some(is_error) = updated.get("is_error").and_then(Value::as_bool) {
                output.is_error = is_error;
                if output.is_error {
                    pre_exec_commit = None;
                }
            }
        }
        HookDecision::Deny(reason) => {
            pre_exec_commit = None;
            output = ToolOutput::error(format!("Tool output rejected by hook: {reason}"));
        }
        HookDecision::ShortCircuit(text) => return SingleToolOutcome::ShortCircuit(text),
    }

    complete_tool_call(
        env.output_preview_chars,
        call.id,
        call.name,
        output,
        pre_exec_commit,
        events,
    )
}

/// Raw buffered tool call accumulated from SSE events before argument finalization.
pub(crate) struct StreamedCallBuffer {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) raw_args: String,
}

struct SpawnedToolTask {
    call_id: String,
    name: String,
    handle: JoinHandle<SingleToolOutcome>,
}

/// Dispatches concurrency-safe tool calls while the LLM SSE stream is still generating
/// subsequent content blocks, overlapping I/O latency with model generation and cancelling
/// all in-flight tasks cleanly if the stream fails, retries, or is aborted.
pub struct StreamingToolExecutor {
    env: ToolExecEnv,
    turn_id: String,
    events: Option<EventSink>,
    cancel: CancellationToken,
    abort_grace: Duration,
    completed_indices: BTreeSet<usize>,
    dispatched_indices: BTreeSet<usize>,
    sealed: bool,
    spawned: BTreeMap<usize, SpawnedToolTask>,
}

impl StreamingToolExecutor {
    pub(crate) fn new(
        env: ToolExecEnv,
        turn_id: impl Into<String>,
        events: Option<EventSink>,
        parent_cancel: &CancellationToken,
    ) -> Self {
        Self {
            env,
            turn_id: turn_id.into(),
            events,
            cancel: parent_cancel.child_token(),
            abort_grace: Duration::from_millis(COOPERATIVE_ABORT_GRACE_MS),
            completed_indices: BTreeSet::new(),
            dispatched_indices: BTreeSet::new(),
            sealed: false,
            spawned: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_abort_grace(mut self, grace: Duration) -> Self {
        self.abort_grace = grace;
        self
    }

    /// Returns `true` when `raw_args` holds a complete JSON object whose braces are balanced.
    ///
    /// Because valid JSON object prefixes cannot parse as `Ok(Value::Object(_))` before the
    /// final closing `}`, any balanced `Ok(Value::Object(_))` guarantees the tool call's
    /// arguments have finished streaming.
    pub(crate) fn is_complete_json_object(raw_args: &str) -> bool {
        raw_args.trim_end().ends_with('}')
            && serde_json::from_str::<Value>(raw_args).is_ok_and(|v| v.is_object())
    }

    /// Mark `stream_index` as finished receiving argument deltas and immediately spawn any
    /// contiguous opening prefix of concurrency-safe calls in ascending stream index order.
    pub(crate) fn mark_completed_and_advance(
        &mut self,
        stream_index: usize,
        calls: &BTreeMap<usize, StreamedCallBuffer>,
    ) {
        self.completed_indices.insert(stream_index);
        self.advance_prefix(calls);
    }

    fn advance_prefix(&mut self, calls: &BTreeMap<usize, StreamedCallBuffer>) {
        if self.sealed || self.cancel.is_cancelled() {
            return;
        }

        for (&idx, raw) in calls {
            if self.dispatched_indices.contains(&idx) {
                continue;
            }
            if !self.completed_indices.contains(&idx) {
                // Wait for earlier stream block to complete so a sequential barrier cannot be
                // bypassed by out-of-order block completion.
                break;
            }

            let Ok(arguments) = parse_tool_arguments(&raw.raw_args) else {
                self.sealed = true;
                break;
            };
            let is_safe = self
                .env
                .registry
                .get(&raw.name)
                .is_some_and(|t| t.is_concurrency_safe(&arguments));
            if !is_safe {
                self.sealed = true;
                break;
            }

            let prepared = PreparedToolCall {
                id: raw.id.clone(),
                name: raw.name.clone(),
                arguments,
                malformed_error: None,
            };
            self.spawn_call(idx, prepared);
            self.dispatched_indices.insert(idx);
        }
    }

    fn spawn_call(&mut self, stream_index: usize, call: PreparedToolCall) {
        let env = self.env.clone();
        let turn_id = self.turn_id.clone();
        let events = self.events.clone();
        let cancel = self.cancel.clone();
        let call_id = call.id.clone();
        let name = call.name.clone();

        let handle = tokio::spawn(async move {
            execute_single_tool(&env, &turn_id, call, events.as_ref(), &cancel, true).await
        });

        self.spawned.insert(
            stream_index,
            SpawnedToolTask {
                call_id,
                name,
                handle,
            },
        );
    }

    /// Take the pre-spawned future for `call_id` (if pre-dispatched) preserving original order.
    pub(crate) async fn take_and_await(&mut self, call_id: &str) -> Option<SingleToolOutcome> {
        let key = self
            .spawned
            .iter()
            .find(|(_, t)| t.call_id == call_id)
            .map(|(k, _)| *k)?;
        let task = self.spawned.remove(&key)?;
        match task.handle.await {
            Ok(outcome) => Some(outcome),
            Err(join_err) => Some(SingleToolOutcome::Completed {
                call_id: task.call_id,
                name: task.name,
                output: ToolOutput::error(format!("streaming tool task failed: {join_err}")),
                pre_exec_commit: None,
            }),
        }
    }

    pub(crate) fn has_pre_spawned(&self, call_id: &str) -> bool {
        self.spawned.values().any(|t| t.call_id == call_id)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.spawned.is_empty()
    }

    /// Cooperatively cancel every remaining pre-spawned task and await full teardown
    /// (falling back to hard abort after [`COOPERATIVE_ABORT_GRACE_MS`]).
    pub async fn abort_all(&mut self) {
        self.cancel.cancel();
        let tasks = std::mem::take(&mut self.spawned);
        for (_, task) in tasks {
            let mut handle = task.handle;
            if tokio::time::timeout(self.abort_grace, &mut handle)
            .await
            .is_err()
            {
                handle.abort();
                let _ = handle.await;
            }
        }
    }
}

impl Drop for StreamingToolExecutor {
    fn drop(&mut self) {
        self.cancel.cancel();
        for (_, task) in std::mem::take(&mut self.spawned) {
            task.handle.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use async_trait::async_trait;

    use crate::{ConcurrencyMode, Tool};

    use super::*;

    #[test]
    fn complete_json_object_detects_balanced_objects_only() {
        assert!(!StreamingToolExecutor::is_complete_json_object(""));
        assert!(!StreamingToolExecutor::is_complete_json_object("{"));
        assert!(!StreamingToolExecutor::is_complete_json_object(
            r#"{"a": {"b": 1}"#
        ));
        assert!(!StreamingToolExecutor::is_complete_json_object("123"));
        assert!(StreamingToolExecutor::is_complete_json_object("{}"));
        assert!(StreamingToolExecutor::is_complete_json_object(
            r#"{"a": {"b": 1}}  "#
        ));
    }

    #[tokio::test]
    async fn abort_all_forces_teardown_even_when_tool_ignores_cancel_token() {
        struct UncooperativeTool {
            in_flight: Arc<AtomicUsize>,
        }
        struct DropDec(Arc<AtomicUsize>);
        impl Drop for DropDec {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        #[async_trait]
        impl Tool for UncooperativeTool {
            fn name(&self) -> &str {
                "uncooperative"
            }
            fn description(&self) -> &str {
                "ignores cancel"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }
            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                self.in_flight.fetch_add(1, Ordering::SeqCst);
                let _guard = DropDec(Arc::clone(&self.in_flight));
                tokio::time::sleep(Duration::from_secs(10)).await;
                ToolOutput::ok("late")
            }
        }

        let in_flight = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(UncooperativeTool {
            in_flight: Arc::clone(&in_flight),
        }));

        let env = ToolExecEnv {
            registry,
            hooks: CompositeHook::new(),
            output_preview_chars: 120,
        };
        let parent_cancel = CancellationToken::new();
        let mut exec = StreamingToolExecutor::new(env, "turn-unit", None, &parent_cancel)
            .with_abort_grace(Duration::from_millis(100));
        let mut calls = BTreeMap::new();
        calls.insert(
            0,
            StreamedCallBuffer {
                id: "call_0".into(),
                name: "uncooperative".into(),
                raw_args: "{}".into(),
            },
        );
        exec.mark_completed_and_advance(0, &calls);

        for _ in 0..50 {
            if in_flight.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(in_flight.load(Ordering::SeqCst), 1);

        let start = Instant::now();
        exec.abort_all().await;
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(in_flight.load(Ordering::SeqCst), 0);
        assert!(exec.is_empty());
    }
}
