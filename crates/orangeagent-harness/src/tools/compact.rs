use async_trait::async_trait;
use orangeagent_core::{
    CompactionRequest, CompactionRequestMode, CompactionTrigger, ConcurrencyMode, Tool,
    ToolContext, ToolOutput,
};
use serde_json::{Value, json};

/// Model-callable tool allowing the agent to proactively trigger context compaction
/// before the next LLM request once a subtask or exploration phase finishes.
#[derive(Clone, Default)]
pub struct CompactTool {
    trigger: CompactionTrigger,
}

impl CompactTool {
    pub fn new(trigger: CompactionTrigger) -> Self {
        Self { trigger }
    }
}

#[async_trait]
impl Tool for CompactTool {
    fn name(&self) -> &'static str {
        "compact"
    }

    fn description(&self) -> &'static str {
        "Proactively compress earlier conversation history before the next model turn to free context budget while preserving recent tool calls and key decisions."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["full", "micro"],
                    "description": "Compaction mode: 'full' (default) summarizes older history; 'micro' performs zero-LLM masking of stale tool outputs."
                },
                "reason": {
                    "type": "string",
                    "description": "Optional brief focus or reason describing what decisions, constraints, or file paths should be emphasized."
                }
            },
            "additionalProperties": false
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
        let obj = match &args {
            Value::Null => None,
            Value::Object(map) => Some(map),
            _ => {
                return ToolOutput::error("`compact` arguments must be a JSON object");
            }
        };

        let mode = match obj.and_then(|m| m.get("mode")) {
            None | Some(Value::Null) => CompactionRequestMode::Full,
            Some(Value::String(s)) if s == "full" => CompactionRequestMode::Full,
            Some(Value::String(s)) if s == "micro" => CompactionRequestMode::Micro,
            Some(other) => {
                return ToolOutput::error(format!(
                    "invalid `mode` for `compact`: expected \"full\" or \"micro\", got {other}"
                ));
            }
        };

        let reason = match obj.and_then(|m| m.get("reason")) {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
            Some(other) => {
                return ToolOutput::error(format!(
                    "invalid `reason` for `compact`: expected string, got {other}"
                ));
            }
        };

        let mode_label = match mode {
            CompactionRequestMode::Full => "full",
            CompactionRequestMode::Micro => "micro",
        };
        self.trigger.request(CompactionRequest {
            mode,
            reason: reason.clone(),
        });

        match reason {
            Some(r) => ToolOutput::ok(format!(
                "Context compaction ({mode_label}) scheduled before the next model turn (focus: {r})."
            )),
            None => ToolOutput::ok(format!(
                "Context compaction ({mode_label}) scheduled before the next model turn."
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio_util::sync::CancellationToken;

    use super::*;

    fn test_ctx() -> ToolContext {
        ToolContext {
            turn_id: "t_compact".into(),
            call_id: "c_compact".into(),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn compact_tool_schedules_full_and_micro_modes_and_validates_inputs() {
        let trigger = CompactionTrigger::new();
        let tool = CompactTool::new(trigger.clone());
        assert_eq!(tool.name(), "compact");
        assert_eq!(
            tool.concurrency_mode(),
            ConcurrencyMode::ExclusiveSequential
        );

        let invalid = tool.execute(json!({ "mode": "bogus" }), &test_ctx()).await;
        assert!(invalid.is_error);
        assert!(!trigger.is_pending());

        let invalid_type = tool.execute(json!("not-an-object"), &test_ctx()).await;
        assert!(invalid_type.is_error);
        assert!(!trigger.is_pending());

        let full_out = tool
            .execute(
                json!({ "reason": "phase 1 done, retain auth.rs constraints" }),
                &test_ctx(),
            )
            .await;
        assert!(!full_out.is_error);
        assert!(full_out.content.contains("full"));
        assert_eq!(
            trigger.take(),
            Some(CompactionRequest {
                mode: CompactionRequestMode::Full,
                reason: Some("phase 1 done, retain auth.rs constraints".into()),
            })
        );

        let micro_out = tool.execute(json!({ "mode": "micro" }), &test_ctx()).await;
        assert!(!micro_out.is_error);
        assert!(micro_out.content.contains("micro"));
        assert_eq!(
            trigger.take(),
            Some(CompactionRequest {
                mode: CompactionRequestMode::Micro,
                reason: None,
            })
        );
    }
}
