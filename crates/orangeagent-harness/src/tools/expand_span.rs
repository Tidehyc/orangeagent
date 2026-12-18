use std::fmt::Write as _;
use std::sync::Arc;

use async_trait::async_trait;
use orangeagent_ai::{ContentBlock, Message, Role};
use orangeagent_core::{ConcurrencyMode, SpanRecallSink, Tool, ToolContext, ToolOutput};
use serde_json::{Value, json};

const DEFAULT_MAX_ENTRIES: usize = 40;
const MIN_ENTRIES: usize = 1;
const MAX_ENTRIES: usize = 200;
const DEFAULT_MAX_CHARS: usize = 16_000;
const MIN_CHARS: usize = 500;
const MAX_CHARS: usize = 30_000;

/// Read-only tool allowing the model to recall original JSONL messages covered by a frozen
/// compaction `span_id` on demand without altering Prompt Cache prefixes.
#[derive(Clone)]
pub struct ExpandSpanTool {
    sink: Arc<dyn SpanRecallSink>,
}

impl ExpandSpanTool {
    pub fn new(sink: Arc<dyn SpanRecallSink>) -> Self {
        Self { sink }
    }
}

#[async_trait]
impl Tool for ExpandSpanTool {
    fn name(&self) -> &'static str {
        "expand_span"
    }

    fn description(&self) -> &'static str {
        "Read-only recall of original conversation messages covered by a frozen compaction span_id from the durable JSONL session log."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "span_id": {
                    "type": "string",
                    "description": "The frozen compaction span_id to expand (e.g. 'span-1' or 'rollup-span-1..span-2')."
                },
                "max_entries": {
                    "type": "integer",
                    "minimum": MIN_ENTRIES,
                    "maximum": MAX_ENTRIES,
                    "default": DEFAULT_MAX_ENTRIES,
                    "description": "Maximum number of raw JSONL message entries to return (1-200, default 40)."
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": MIN_CHARS,
                    "maximum": MAX_CHARS,
                    "default": DEFAULT_MAX_CHARS,
                    "description": "Maximum character length of the formatted output (500-30000, default 16000)."
                }
            },
            "required": ["span_id"],
            "additionalProperties": false
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ReadOnlyParallel
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
        let Some(obj) = args.as_object() else {
            return ToolOutput::error("`expand_span` arguments must be a JSON object");
        };

        let span_id = match obj.get("span_id") {
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return ToolOutput::error("`span_id` must be a non-empty string");
                }
                trimmed
            }
            Some(other) => {
                return ToolOutput::error(format!(
                    "invalid `span_id` for `expand_span`: expected string, got {other}"
                ));
            }
            None => {
                return ToolOutput::error("missing required `span_id` argument");
            }
        };

        let max_entries = match parse_positive_bound(obj.get("max_entries"), "max_entries") {
            Ok(Some(v)) => v.clamp(MIN_ENTRIES, MAX_ENTRIES),
            Ok(None) => DEFAULT_MAX_ENTRIES,
            Err(err) => return ToolOutput::error(err),
        };

        let max_chars = match parse_positive_bound(obj.get("max_chars"), "max_chars") {
            Ok(Some(v)) => v.clamp(MIN_CHARS, MAX_CHARS),
            Ok(None) => DEFAULT_MAX_CHARS,
            Err(err) => return ToolOutput::error(err),
        };

        let recalled = match self.sink.recall_span(span_id, max_entries).await {
            Ok(Some(span)) => span,
            Ok(None) => {
                return ToolOutput::error(format!("span `{span_id}` not found in session history"));
            }
            Err(err) => {
                return ToolOutput::error(format!("failed to recall span `{span_id}`: {err}"));
            }
        };

        let from = recalled.covered_from_entry_id.as_deref().unwrap_or("-");
        let to = recalled.covered_to_entry_id.as_deref().unwrap_or("-");
        let trunc_note = if recalled.truncated {
            " (truncated)"
        } else {
            ""
        };
        let mut out = format!(
            "[Expanded Span: {} | tier={} | entries={}..{} | showing {}/{} messages{}]",
            recalled.span_id,
            recalled.tier,
            from,
            to,
            recalled.entries.len(),
            recalled.total_entries,
            trunc_note
        );

        if recalled.entries.is_empty()
            && recalled.covered_from_entry_id.is_none()
            && recalled.covered_to_entry_id.is_none()
        {
            out.push_str("\nNo recorded raw JSONL entry bounds for this span.");
            return ToolOutput::ok(out);
        }

        for entry in &recalled.entries {
            let role_label = match entry.message.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };
            let _ = write!(out, "\n\n[{}] ({role_label})", entry.entry_id);
            render_message_blocks(&mut out, &entry.message);
        }

        ToolOutput::ok(truncate_utf8_chars(out, max_chars))
    }
}

fn parse_positive_bound(val: Option<&Value>, field: &str) -> Result<Option<usize>, String> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => {
            let Some(n) = num.as_u64() else {
                return Err(format!(
                    "invalid `{field}` for `expand_span`: expected positive integer"
                ));
            };
            if n == 0 {
                return Err(format!("invalid `{field}` for `expand_span`: must be >= 1"));
            }
            Ok(Some(usize::try_from(n).unwrap_or(usize::MAX)))
        }
        Some(other) => Err(format!(
            "invalid `{field}` for `expand_span`: expected integer, got {other}"
        )),
    }
}

fn render_message_blocks(out: &mut String, message: &Message) {
    for block in &message.content {
        match block {
            ContentBlock::Text { text } => {
                if !text.is_empty() {
                    out.push('\n');
                    out.push_str(text);
                }
            }
            ContentBlock::Thinking { text, .. } => {
                if !text.is_empty() {
                    let preview = truncate_utf8_chars(text.clone(), 400);
                    let _ = write!(out, "\n[thinking] {preview}");
                }
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } => {
                let args_str = truncate_utf8_chars(arguments.to_string(), 500);
                let _ = write!(out, "\n[tool_call {id}] {name} {args_str}");
            }
            ContentBlock::ToolResult {
                tool_call_id,
                content,
                is_error,
            } => {
                let status = if *is_error { "ERROR" } else { "ok" };
                let body = truncate_utf8_chars(content.clone(), 2000);
                let _ = write!(out, "\n[tool_result {tool_call_id} ({status})] {body}");
            }
        }
    }
}

fn truncate_utf8_chars(mut text: String, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text;
    }
    let cutoff = text
        .char_indices()
        .nth(max_chars)
        .map_or(text.len(), |(idx, _)| idx);
    text.truncate(cutoff);
    let _ = write!(text, "\n... [truncated to {max_chars} chars]");
    text
}

#[cfg(test)]
mod tests {
    use orangeagent_core::{RecalledSpan, RecalledSpanEntry};
    use tokio_util::sync::CancellationToken;

    use super::*;

    struct MockSpanRecallSink {
        result: Result<Option<RecalledSpan>, String>,
    }

    #[async_trait]
    impl SpanRecallSink for MockSpanRecallSink {
        async fn recall_span(
            &self,
            _span_id: &str,
            _max_entries: usize,
        ) -> Result<Option<RecalledSpan>, String> {
            self.result.clone()
        }
    }

    fn test_ctx() -> ToolContext {
        ToolContext {
            turn_id: "t_expand".into(),
            call_id: "c_expand".into(),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn expand_span_validates_inputs_and_declares_read_only_parallel() {
        let sink = Arc::new(MockSpanRecallSink { result: Ok(None) });
        let tool = ExpandSpanTool::new(sink);
        assert_eq!(tool.name(), "expand_span");
        assert_eq!(tool.concurrency_mode(), ConcurrencyMode::ReadOnlyParallel);

        assert!(
            tool.execute(json!("not-an-object"), &test_ctx())
                .await
                .is_error
        );
        assert!(tool.execute(json!({}), &test_ctx()).await.is_error);
        assert!(
            tool.execute(json!({ "span_id": "   " }), &test_ctx())
                .await
                .is_error
        );
        assert!(
            tool.execute(
                json!({ "span_id": "span-1", "max_entries": 0 }),
                &test_ctx()
            )
            .await
            .is_error
        );
        assert!(
            tool.execute(json!({ "span_id": "span-1", "max_chars": -5 }), &test_ctx())
                .await
                .is_error
        );

        let missing = tool
            .execute(json!({ "span_id": "span-404" }), &test_ctx())
            .await;
        assert!(missing.is_error);
        assert!(missing.content.contains("not found"));
    }

    #[tokio::test]
    async fn expand_span_renders_tool_blocks_and_truncates_utf8_safely() {
        let entries = vec![
            RecalledSpanEntry {
                entry_id: "e000002".into(),
                timestamp_ms: 1,
                message: Message::user("Check auth.rs"),
            },
            RecalledSpanEntry {
                entry_id: "e000003".into(),
                timestamp_ms: 2,
                message: Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: json!({ "path": "src/auth.rs" }),
                    }],
                },
            },
            RecalledSpanEntry {
                entry_id: "e000004".into(),
                timestamp_ms: 3,
                message: Message::tool_result("c1", "中文约束：".repeat(300), false),
            },
        ];
        let sink = Arc::new(MockSpanRecallSink {
            result: Ok(Some(RecalledSpan {
                span_id: "span-1".into(),
                tier: 1,
                covered_from_entry_id: Some("e000002".into()),
                covered_to_entry_id: Some("e000004".into()),
                entries,
                total_entries: 3,
                truncated: false,
            })),
        });
        let tool = ExpandSpanTool::new(sink);
        let out = tool
            .execute(
                json!({ "span_id": "span-1", "max_chars": 500 }),
                &test_ctx(),
            )
            .await;
        assert!(!out.is_error);
        assert!(out.content.contains("[Expanded Span: span-1 | tier=1"));
        assert!(out.content.contains("[tool_call c1] read"));
        assert!(out.content.contains("[tool_result c1 (ok)]"));
        assert!(out.content.contains("truncated to 500 chars"));
    }

    #[tokio::test]
    async fn expand_span_handles_empty_bounds_and_sink_errors() {
        let empty_sink = Arc::new(MockSpanRecallSink {
            result: Ok(Some(RecalledSpan {
                span_id: "span-1".into(),
                tier: 1,
                covered_from_entry_id: None,
                covered_to_entry_id: None,
                entries: Vec::new(),
                total_entries: 0,
                truncated: false,
            })),
        });
        let tool_empty = ExpandSpanTool::new(empty_sink);
        let out = tool_empty
            .execute(json!({ "span_id": "span-1" }), &test_ctx())
            .await;
        assert!(!out.is_error);
        assert!(out.content.contains("No recorded raw JSONL entry bounds"));

        let err_sink = Arc::new(MockSpanRecallSink {
            result: Err("disk error".into()),
        });
        let tool_err = ExpandSpanTool::new(err_sink);
        let out_err = tool_err
            .execute(json!({ "span_id": "span-1" }), &test_ctx())
            .await;
        assert!(out_err.is_error);
        assert!(out_err.content.contains("disk error"));
    }
}
