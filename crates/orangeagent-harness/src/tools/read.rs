use std::fmt::Write as _;

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, PreExecCommit, Tool, ToolContext, ToolOutput};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::WorkspaceContext;
use crate::workspace::PendingReadRange;

const DEFAULT_LIMIT: usize = 200;
const MAX_LIMIT: usize = 2000;
const BINARY_SNIFF_BYTES: usize = 8192;

/// Read-only file inspection tool (`ConcurrencyMode::ReadOnlyParallel`).
///
/// Supports 1-based line `offset`/`limit`, emits line-numbered output with explicit
/// truncation hints, rejects binary files, and records a content hash in
/// [`WorkspaceContext::read_tracker`] so subsequent edits cannot be performed blindly.
pub struct ReadTool {
    workspace: WorkspaceContext,
}

impl ReadTool {
    pub fn new(workspace: WorkspaceContext) -> Self {
        Self { workspace }
    }
}

#[derive(Debug, Deserialize)]
struct ReadArgs {
    path: String,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    limit: Option<usize>,
}

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &str {
        "read"
    }

    fn description(&self) -> &str {
        "Read a UTF-8 text file inside the workspace with 1-based line numbers and pagination."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative or absolute path within the workspace."
                },
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based starting line number (default: 1)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "description": "Maximum number of lines to return (default: 200)."
                }
            },
            "required": ["path"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ReadOnlyParallel
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("read cancelled");
        }

        let parsed: ReadArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::error(format!("invalid arguments for `read`: {err}")),
        };

        let offset = parsed.offset.unwrap_or(1).max(1);
        let limit = parsed.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
        let workspace = self.workspace.clone();

        match tokio::task::spawn_blocking(move || {
            read_file_sync_staged(&workspace, &parsed.path, offset, limit)
        })
        .await
        {
            Ok(Ok((text, pending))) => {
                if let Some(pending) = pending {
                    self.workspace.read_tracker().commit_read_range(pending);
                }
                ToolOutput::ok(text)
            }
            Ok(Err(err)) => ToolOutput::error(err),
            Err(join_err) => ToolOutput::error(format!("read task failed: {join_err}")),
        }
    }

    async fn execute_speculative(
        &self,
        args: Value,
        ctx: &ToolContext,
    ) -> (ToolOutput, Option<PreExecCommit>) {
        if ctx.cancel.is_cancelled() {
            return (ToolOutput::error("read cancelled"), None);
        }

        let parsed: ReadArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => {
                return (
                    ToolOutput::error(format!("invalid arguments for `read`: {err}")),
                    None,
                );
            }
        };

        let offset = parsed.offset.unwrap_or(1).max(1);
        let limit = parsed.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
        let workspace = self.workspace.clone();

        match tokio::task::spawn_blocking(move || {
            read_file_sync_staged(&workspace, &parsed.path, offset, limit)
        })
        .await
        {
            Ok(Ok((text, pending))) => {
                let commit = pending.map(|pending| {
                    let ws = self.workspace.clone();
                    Box::new(move || ws.read_tracker().commit_read_range(pending)) as PreExecCommit
                });
                (ToolOutput::ok(text), commit)
            }
            Ok(Err(err)) => (ToolOutput::error(err), None),
            Err(join_err) => (
                ToolOutput::error(format!("read task failed: {join_err}")),
                None,
            ),
        }
    }
}

fn read_file_sync_staged(
    workspace: &WorkspaceContext,
    raw_path: &str,
    offset: usize,
    limit: usize,
) -> Result<(String, Option<PendingReadRange>), String> {
    let canonical = workspace.resolve_existing_path(raw_path)?;
    if canonical.is_dir() {
        return Err(format!(
            "`{raw_path}` is a directory; use `glob` to list files"
        ));
    }

    let bytes =
        std::fs::read(&canonical).map_err(|err| format!("failed to read `{raw_path}`: {err}"))?;

    let sniff_len = bytes.len().min(BINARY_SNIFF_BYTES);
    if bytes[..sniff_len].contains(&0) {
        return Err(format!(
            "`{raw_path}` appears to be a binary file ({} bytes)",
            bytes.len()
        ));
    }

    let text = String::from_utf8(bytes.clone())
        .map_err(|_| format!("`{raw_path}` is not valid UTF-8 text"))?;

    // Deduplicate identical repeat reads of unchanged files/ranges.
    if workspace
        .read_tracker()
        .is_unchanged_range(&canonical, offset, limit, &bytes)
    {
        let rel = workspace.display_relative(&canonical);
        return Ok((
            format!(
                "FILE_UNCHANGED_STUB: `{rel}` (offset={offset}, limit={limit}) has not changed since it was last read; refer to the earlier `read` output in this conversation."
            ),
            None,
        ));
    }

    // Stage full-file and range digest so speculative pre-executions can commit only once
    // the result is actually accepted into the transcript.
    let pending = workspace
        .read_tracker()
        .stage_read_range(canonical, offset, limit, &bytes);

    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();
    if total_lines == 0 {
        return Ok((String::from("(empty file)"), Some(pending)));
    }

    let start_idx = offset.saturating_sub(1);
    if start_idx >= total_lines {
        return Ok((
            format!("(offset {offset} is past end of file; total lines: {total_lines})"),
            Some(pending),
        ));
    }

    let end_idx = (start_idx + limit).min(total_lines);
    let mut out = String::new();
    for (idx, line) in lines[start_idx..end_idx].iter().enumerate() {
        let line_no = start_idx + idx + 1;
        let _ = writeln!(out, "{line_no:>4} | {line}");
    }

    if end_idx < total_lines {
        let next_offset = end_idx + 1;
        let _ = write!(
            out,
            "... [truncated: showing lines {offset}..={end_idx} of {total_lines}; pass offset={next_offset} to continue]"
        );
    }

    Ok((out, Some(pending)))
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
    async fn read_supports_pagination_truncation_and_records_hash() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("sample.rs");
        std::fs::write(&file, "line1\nline2\nline3\nline4\nline5\n").expect("write");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = ReadTool::new(ws.clone());

        let out = tool
            .execute(
                json!({ "path": "sample.rs", "offset": 2, "limit": 2 }),
                &dummy_ctx(),
            )
            .await;
        assert!(!out.is_error, "unexpected error: {}", out.content);
        assert!(out.content.contains("   2 | line2"));
        assert!(out.content.contains("   3 | line3"));
        assert!(out.content.contains("pass offset=4 to continue"));

        let canonical = ws.resolve_existing_path("sample.rs").expect("canonical");
        assert!(ws.read_tracker().has_read(&canonical));
    }

    #[tokio::test]
    async fn read_rejects_binary_files_and_workspace_escapes() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("bin.dat"), b"\x00\x01\x02hello").expect("write");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = ReadTool::new(ws);

        let bin_out = tool
            .execute(json!({ "path": "bin.dat" }), &dummy_ctx())
            .await;
        assert!(bin_out.is_error);
        assert!(bin_out.content.contains("binary"));

        let esc_out = tool
            .execute(json!({ "path": "../../etc/passwd" }), &dummy_ctx())
            .await;
        assert!(esc_out.is_error);
    }

    #[tokio::test]
    async fn read_returns_unchanged_stub_for_repeat_range_and_recovers_on_change() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("notes.txt");
        std::fs::write(&file, "alpha\nbeta\ngamma\ndelta\n").expect("write");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = ReadTool::new(ws);

        // First read of lines 1..=2 returns full content.
        let first = tool
            .execute(
                json!({ "path": "notes.txt", "offset": 1, "limit": 2 }),
                &dummy_ctx(),
            )
            .await;
        assert!(!first.is_error);
        assert!(first.content.contains("   1 | alpha"));
        assert!(first.content.contains("   2 | beta"));

        // Second read of the same file & range returns FILE_UNCHANGED_STUB.
        let repeat = tool
            .execute(
                json!({ "path": "notes.txt", "offset": 1, "limit": 2 }),
                &dummy_ctx(),
            )
            .await;
        assert!(!repeat.is_error);
        assert!(repeat.content.starts_with("FILE_UNCHANGED_STUB:"));
        assert!(!repeat.content.contains("   1 | alpha"));

        // Different range on the same unchanged file still returns full lines.
        let other_range = tool
            .execute(
                json!({ "path": "notes.txt", "offset": 3, "limit": 2 }),
                &dummy_ctx(),
            )
            .await;
        assert!(!other_range.is_error);
        assert!(other_range.content.contains("   3 | gamma"));
        assert!(other_range.content.contains("   4 | delta"));

        // After modifying the file, reading lines 1..=2 returns updated content.
        std::fs::write(&file, "ALPHA_V2\nbeta\ngamma\ndelta\n").expect("rewrite");
        let after_edit = tool
            .execute(
                json!({ "path": "notes.txt", "offset": 1, "limit": 2 }),
                &dummy_ctx(),
            )
            .await;
        assert!(!after_edit.is_error);
        assert!(after_edit.content.contains("   1 | ALPHA_V2"));
        assert!(!after_edit.content.starts_with("FILE_UNCHANGED_STUB:"));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit3_streaming_pre_exec_read_retry_503_does_not_return_unchanged_stub() {
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        use orangeagent_ai::{
            AiError, ContentBlock, EventStream, FinishReason, LlmProvider, Message, ProviderFamily,
            ProviderRequest, Role, StreamEvent,
        };
        use orangeagent_core::{
            AgentLoop, CompositeHook, LoopConfig, RecoveryConfig, SteerQueue, ToolRegistry,
            TurnOutcome,
        };

        struct Retry503Provider {
            attempts: Arc<Mutex<usize>>,
            captured_requests: Arc<Mutex<Vec<ProviderRequest>>>,
            target_ws: WorkspaceContext,
            target_canon: std::path::PathBuf,
        }

        #[async_trait]
        impl LlmProvider for Retry503Provider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::OpenAiChat
            }

            async fn stream(
                &self,
                req: ProviderRequest,
                _cancel: CancellationToken,
            ) -> Result<EventStream, AiError> {
                let attempt = {
                    let mut guard = self
                        .attempts
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *guard += 1;
                    *guard
                };
                self.captured_requests
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(req);

                let items: Vec<Result<StreamEvent, AiError>> = match attempt {
                    1 => {
                        let ws = self.target_ws.clone();
                        let canon = self.target_canon.clone();
                        let stream = futures::stream::unfold(0u8, move |step| {
                            let ws = ws.clone();
                            let canon = canon.clone();
                            async move {
                                match step {
                                    0 => Some((
                                        Ok(StreamEvent::ToolCallStart {
                                            index: 0,
                                            id: "c_read_1".into(),
                                            name: "read".into(),
                                        }),
                                        1,
                                    )),
                                    1 => Some((
                                        Ok(StreamEvent::ToolCallArgsDelta {
                                            index: 0,
                                            json_fragment: r#"{"path":"target.txt"}"#.into(),
                                        }),
                                        2,
                                    )),
                                    2 => {
                                        // Give StreamingToolExecutor time to run the speculative read.
                                        for _ in 0..40 {
                                            if ws.read_tracker().has_read(&canon) {
                                                break;
                                            }
                                            tokio::time::sleep(Duration::from_millis(5)).await;
                                        }
                                        tokio::time::sleep(Duration::from_millis(25)).await;
                                        Some((
                                            Err(AiError::Http {
                                                status: 503,
                                                message: "upstream 503".into(),
                                                retry_after_ms: None,
                                            }),
                                            3,
                                        ))
                                    }
                                    _ => None,
                                }
                            }
                        });
                        return Ok(Box::pin(stream));
                    }
                    2 => vec![
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "c_read_2".into(),
                            name: "read".into(),
                        }),
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: r#"{"path":"target.txt"}"#.into(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::ToolCalls,
                        }),
                    ],
                    _ => vec![
                        Ok(StreamEvent::TextDelta {
                            text: "done".into(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ],
                };
                Ok(Box::pin(futures::stream::iter(items)))
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("prior.txt"), "prior line\n").expect("write prior");
        std::fs::write(dir.path().join("target.txt"), "target secret line\n").expect("write target");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let target_canon = ws.resolve_existing_path("target.txt").expect("canon target");
        let read_tool = ReadTool::new(ws.clone());

        // Pre-read prior.txt before the turn; 503 retry must NOT wipe its range.
        let prior_first = read_tool
            .execute(json!({ "path": "prior.txt" }), &dummy_ctx())
            .await;
        assert!(!prior_first.is_error);
        assert!(prior_first.content.contains("prior line"));

        let mut registry = ToolRegistry::new();
        registry.register(std::sync::Arc::new(ReadTool::new(ws.clone())));

        let captured_requests = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(Retry503Provider {
            attempts: Arc::new(Mutex::new(0)),
            captured_requests: Arc::clone(&captured_requests),
            target_ws: ws.clone(),
            target_canon: target_canon.clone(),
        });

        let mut cfg = LoopConfig::new("gpt-4o");
        cfg.streaming_tool_execution = true;
        cfg.recovery = RecoveryConfig {
            initial_backoff_ms: 1,
            max_backoff_ms: 5,
            ..Default::default()
        };
        let agent = AgentLoop::new(provider, registry, CompositeHook::new(), cfg);
        let mut messages = vec![Message::user("read target.txt")];
        let outcome = agent
            .run_turn(
                "t_audit3_503",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(
            matches!(outcome, TurnOutcome::Completed { .. }),
            "unexpected outcome: {outcome:?}"
        );

        let tool_result = {
            let reqs = captured_requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(reqs.len(), 3, "expected 503 attempt + retry + follow-up");
            reqs[2]
                .messages
                .iter()
                .filter(|m| m.role == Role::Tool)
                .flat_map(|m| m.content.iter())
                .find_map(|b| match b {
                    ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        ..
                    } if tool_call_id == "c_read_2" => Some(content.clone()),
                    _ => None,
                })
                .expect("missing tool result for c_read_2")
        };
        assert!(
            tool_result.contains("target secret line")
                && !tool_result.contains("FILE_UNCHANGED_STUB"),
            "retry read must return full file content, got: {tool_result}"
        );

        // Prior committed range must survive the retry.
        let prior_after = read_tool
            .execute(json!({ "path": "prior.txt" }), &dummy_ctx())
            .await;
        assert!(
            prior_after.content.starts_with("FILE_UNCHANGED_STUB:"),
            "503 retry must preserve previously committed read ranges, got: {}",
            prior_after.content
        );

        // Completed read of target.txt must now be committed.
        assert!(ws.read_tracker().has_read(&target_canon));
        let target_after = read_tool
            .execute(json!({ "path": "target.txt" }), &dummy_ctx())
            .await;
        assert!(
            target_after.content.starts_with("FILE_UNCHANGED_STUB:"),
            "normal completed read must still deduplicate repeats, got: {}",
            target_after.content
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit3_streaming_pre_exec_read_escalation_and_same_turn_edit() {
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        use orangeagent_ai::{
            AiError, ContentBlock, EventStream, FinishReason, LlmProvider, Message, ProviderFamily,
            ProviderRequest, Role, StreamEvent,
        };
        use orangeagent_core::{
            AgentLoop, CompositeHook, LoopConfig, RecoveryConfig, SteerQueue, ToolRegistry,
            TurnOutcome,
        };

        struct EscalationProvider {
            attempts: Arc<Mutex<usize>>,
            captured_requests: Arc<Mutex<Vec<ProviderRequest>>>,
            ws: WorkspaceContext,
            esc_canon: std::path::PathBuf,
        }

        struct ReadThenEditProvider {
            attempt: Arc<Mutex<usize>>,
        }

        #[async_trait]
        impl LlmProvider for ReadThenEditProvider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::OpenAiChat
            }
            async fn stream(
                &self,
                _req: ProviderRequest,
                _cancel: CancellationToken,
            ) -> Result<EventStream, AiError> {
                let n = {
                    let mut g = self
                        .attempt
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *g += 1;
                    *g
                };
                let items: Vec<Result<StreamEvent, AiError>> = if n == 1 {
                    vec![
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "c_r".into(),
                            name: "read".into(),
                        }),
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: r#"{"path":"editable.txt"}"#.into(),
                        }),
                        Ok(StreamEvent::ToolCallStart {
                            index: 1,
                            id: "c_e".into(),
                            name: "edit".into(),
                        }),
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 1,
                            json_fragment: r#"{"path":"editable.txt","old_text":"old value","new_text":"new value"}"#.into(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::ToolCalls,
                        }),
                    ]
                } else {
                    vec![
                        Ok(StreamEvent::TextDelta {
                            text: "edited".into(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ]
                };
                Ok(Box::pin(futures::stream::iter(items)))
            }
        }

        #[async_trait]
        impl LlmProvider for EscalationProvider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::OpenAiChat
            }

            async fn stream(
                &self,
                req: ProviderRequest,
                _cancel: CancellationToken,
            ) -> Result<EventStream, AiError> {
                let attempt = {
                    let mut guard = self
                        .attempts
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *guard += 1;
                    *guard
                };
                self.captured_requests
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(req);

                let items: Vec<Result<StreamEvent, AiError>> = match attempt {
                    1 => {
                        let ws = self.ws.clone();
                        let canon = self.esc_canon.clone();
                        let stream = futures::stream::unfold(0u8, move |step| {
                            let ws = ws.clone();
                            let canon = canon.clone();
                            async move {
                                match step {
                                    0 => Some((
                                        Ok(StreamEvent::ToolCallStart {
                                            index: 0,
                                            id: "c_esc_1".into(),
                                            name: "read".into(),
                                        }),
                                        1,
                                    )),
                                    1 => Some((
                                        Ok(StreamEvent::ToolCallArgsDelta {
                                            index: 0,
                                            json_fragment: r#"{"path":"esc.txt"}"#.into(),
                                        }),
                                        2,
                                    )),
                                    2 => {
                                        for _ in 0..40 {
                                            if ws.read_tracker().has_read(&canon) {
                                                break;
                                            }
                                            tokio::time::sleep(Duration::from_millis(5)).await;
                                        }
                                        tokio::time::sleep(Duration::from_millis(25)).await;
                                        Some((
                                            Ok(StreamEvent::Done {
                                                reason: FinishReason::Length,
                                            }),
                                            3,
                                        ))
                                    }
                                    _ => None,
                                }
                            }
                        });
                        return Ok(Box::pin(stream));
                    }
                    2 => vec![
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "c_esc_2".into(),
                            name: "read".into(),
                        }),
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: r#"{"path":"esc.txt"}"#.into(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::ToolCalls,
                        }),
                    ],
                    _ => vec![
                        Ok(StreamEvent::TextDelta {
                            text: "done".into(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ],
                };
                Ok(Box::pin(futures::stream::iter(items)))
            }
        }

        // Part A: max_tokens escalation retry must not return FILE_UNCHANGED_STUB.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("esc.txt"), "escalated content\n").expect("write esc");
        std::fs::write(dir.path().join("editable.txt"), "old value\n").expect("write editable");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let esc_canon = ws.resolve_existing_path("esc.txt").expect("canon esc");
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ReadTool::new(ws.clone())));

        let captured = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(EscalationProvider {
            attempts: Arc::new(Mutex::new(0)),
            captured_requests: Arc::clone(&captured),
            ws: ws.clone(),
            esc_canon,
        });
        let mut cfg = LoopConfig::new("gpt-4o");
        cfg.streaming_tool_execution = true;
        cfg.max_tokens = Some(128);
        cfg.recovery = RecoveryConfig {
            initial_backoff_ms: 1,
            max_backoff_ms: 5,
            ..Default::default()
        };
        let agent = AgentLoop::new(provider, registry, CompositeHook::new(), cfg);
        let mut messages = vec![Message::user("read esc.txt")];
        let outcome = agent
            .run_turn(
                "t_audit3_esc",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        let esc_result = {
            let reqs = captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(reqs.len(), 3);
            reqs[2]
                .messages
                .iter()
                .filter(|m| m.role == Role::Tool)
                .flat_map(|m| m.content.iter())
                .find_map(|b| match b {
                    ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        ..
                    } if tool_call_id == "c_esc_2" => Some(content.clone()),
                    _ => None,
                })
                .expect("missing tool result for c_esc_2")
        };
        assert!(
            esc_result.contains("escalated content")
                && !esc_result.contains("FILE_UNCHANGED_STUB"),
            "max_tokens escalation retry must return full file, got: {esc_result}"
        );

        // Part B: Same-turn pre-exec read followed by edit must commit read before edit runs.
        let mut edit_reg = ToolRegistry::new();
        edit_reg.register(Arc::new(ReadTool::new(ws.clone())));
        edit_reg.register(Arc::new(crate::EditTool::new(ws)));
        let mut edit_cfg = LoopConfig::new("gpt-4o");
        edit_cfg.streaming_tool_execution = true;
        let edit_agent = AgentLoop::new(
            Arc::new(ReadThenEditProvider {
                attempt: Arc::new(Mutex::new(0)),
            }),
            edit_reg,
            CompositeHook::new(),
            edit_cfg,
        );
        let mut edit_messages = vec![Message::user("read and edit")];
        let edit_outcome = edit_agent
            .run_turn(
                "t_audit3_read_edit",
                &mut edit_messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(edit_outcome, TurnOutcome::Completed { .. }));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("editable.txt")).expect("read editable"),
            "new value\n"
        );
    }
}
