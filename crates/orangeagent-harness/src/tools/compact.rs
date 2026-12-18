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
                    "enum": ["full", "micro", "prune"],
                    "description": "Compaction mode: 'full' (default) summarizes older history; 'micro' performs zero-LLM masking of stale tool outputs; 'prune' folds specific tool_call_id results in place."
                },
                "reason": {
                    "type": "string",
                    "description": "Optional brief focus or reason describing what decisions, constraints, or file paths should be emphasized (or why pruned results are superseded)."
                },
                "prune_call_ids": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Required when mode is 'prune': tool_call_id values whose ToolResult bodies should be folded in place."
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
            Some(Value::String(s)) if s == "prune" => CompactionRequestMode::Prune,
            Some(other) => {
                return ToolOutput::error(format!(
                    "invalid `mode` for `compact`: expected \"full\", \"micro\", or \"prune\", got {other}"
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

        let has_prune_field = obj
            .and_then(|m| m.get("prune_call_ids"))
            .is_some_and(|v| !v.is_null());
        let prune_call_ids = match obj.and_then(|m| m.get("prune_call_ids")) {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut ids = Vec::with_capacity(items.len());
                let mut seen = std::collections::HashSet::with_capacity(items.len());
                for item in items {
                    let Some(s) = item.as_str() else {
                        return ToolOutput::error(
                            "invalid `prune_call_ids` for `compact`: expected array of strings",
                        );
                    };
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        return ToolOutput::error(
                            "invalid `prune_call_ids` for `compact`: entries must be non-empty strings",
                        );
                    }
                    if seen.insert(trimmed.to_owned()) {
                        ids.push(trimmed.to_owned());
                    }
                }
                ids
            }
            Some(other) => {
                return ToolOutput::error(format!(
                    "invalid `prune_call_ids` for `compact`: expected array of strings, got {other}"
                ));
            }
        };

        if mode == CompactionRequestMode::Prune && prune_call_ids.is_empty() {
            return ToolOutput::error(
                "`prune_call_ids` must be a non-empty array when `mode` is \"prune\"",
            );
        }
        if mode != CompactionRequestMode::Prune && has_prune_field {
            return ToolOutput::error("`prune_call_ids` is only valid when `mode` is \"prune\"");
        }

        let mode_label = match mode {
            CompactionRequestMode::Full => "full",
            CompactionRequestMode::Micro => "micro",
            CompactionRequestMode::Prune => "prune",
        };
        let prune_count = prune_call_ids.len();
        self.trigger.request(CompactionRequest {
            mode,
            reason: reason.clone(),
            prune_call_ids,
        });

        match (mode, reason) {
            (CompactionRequestMode::Prune, Some(r)) => ToolOutput::ok(format!(
                "Context compaction ({mode_label}, {prune_count} call_id(s)) scheduled before the next model turn (reason: {r})."
            )),
            (CompactionRequestMode::Prune, None) => ToolOutput::ok(format!(
                "Context compaction ({mode_label}, {prune_count} call_id(s)) scheduled before the next model turn."
            )),
            (_, Some(r)) => ToolOutput::ok(format!(
                "Context compaction ({mode_label}) scheduled before the next model turn (focus: {r})."
            )),
            (_, None) => ToolOutput::ok(format!(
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
                prune_call_ids: Vec::new(),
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
                prune_call_ids: Vec::new(),
            })
        );

        let prune_missing_ids = tool.execute(json!({ "mode": "prune" }), &test_ctx()).await;
        assert!(prune_missing_ids.is_error);
        assert!(!trigger.is_pending());

        let prune_on_full = tool
            .execute(
                json!({ "mode": "full", "prune_call_ids": ["call_1"] }),
                &test_ctx(),
            )
            .await;
        assert!(prune_on_full.is_error);
        assert!(!trigger.is_pending());

        let prune_ok = tool
            .execute(
                json!({
                    "mode": "prune",
                    "prune_call_ids": ["call_1", "call_2"],
                    "reason": "superseded search"
                }),
                &test_ctx(),
            )
            .await;
        assert!(!prune_ok.is_error);
        assert!(prune_ok.content.contains("prune"));
        assert_eq!(
            trigger.take(),
            Some(CompactionRequest {
                mode: CompactionRequestMode::Prune,
                reason: Some("superseded search".into()),
                prune_call_ids: vec!["call_1".into(), "call_2".into()],
            })
        );
    }
}
