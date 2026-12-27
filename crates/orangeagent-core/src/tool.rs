use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use orangeagent_ai::ToolDefinition;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

/// Scheduling contract declared by each [`Tool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConcurrencyMode {
    /// Pure read-only tool (`read`, `grep`, `glob`) safe to execute concurrently via `join_all`.
    ReadOnlyParallel,
    /// State-mutating or interactive tool (`write`, `edit`, `bash`, `ask_user`) that must run
    /// strictly sequentially in the order emitted by the model.
    ExclusiveSequential,
}

/// Per-invocation execution context passed into [`Tool::execute`].
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub turn_id: String,
    pub call_id: String,
    pub cancel: CancellationToken,
}

/// Normalized result returned by a [`Tool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutput {
    pub content: String,
    #[serde(default)]
    pub is_error: bool,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
        }
    }
}

/// Deferred state-commit callback returned by [`Tool::execute_speculative`].
///
/// Invoked by the loop only if a pre-executed tool result is actually accepted into
/// the turn transcript; dropped without side effects if the stream fails, retries, or aborts.
pub type PreExecCommit = Box<dyn FnOnce() + Send + 'static>;

/// Executable tool contract consumed by the ReAct loop.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Unique tool name exposed to the LLM (e.g. `"read"`, `"bash"`).
    fn name(&self) -> &str;

    /// Concise description included in the static tool prefix.
    fn description(&self) -> &str;

    /// JSON Schema describing accepted arguments.
    fn parameters_schema(&self) -> Value;

    /// Concurrency classification. Defaults to [`ConcurrencyMode::ExclusiveSequential`]
    /// so newly added tools are write-safe unless explicitly opted into parallel execution.
    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    /// Parameter-level concurrency classification. Defaults to falling back on
    /// [`Tool::concurrency_mode`], allowing stateful tools such as `bash` to opt specific
    /// read-only invocations into parallel execution while keeping mutations sequential.
    fn is_concurrency_safe(&self, _args: &Value) -> bool {
        matches!(self.concurrency_mode(), ConcurrencyMode::ReadOnlyParallel)
    }

    /// Export this tool's LLM wire definition.
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name().to_string(),
            description: self.description().to_string(),
            parameters: self.parameters_schema(),
        }
    }

    /// Execute the tool with parsed JSON arguments.
    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput;

    /// Speculatively execute a concurrency-safe tool while the LLM stream is still active.
    ///
    /// Tools with side effects on session tracking state (such as `read` updating
    /// `ReadFileTracker`) can return a deferred [`PreExecCommit`] closure instead of mutating
    /// shared state immediately. The loop invokes the callback only once the call is committed
    /// to the transcript, and drops it on stream error, retry, escalation, or cancellation.
    async fn execute_speculative(
        &self,
        args: Value,
        ctx: &ToolContext,
    ) -> (ToolOutput, Option<PreExecCommit>) {
        (self.execute(args, ctx).await, None)
    }
}

/// Deterministic registry of available [`Tool`] implementations.
///
/// Uses [`BTreeMap`] rather than `HashMap` so [`ToolRegistry::definitions`] always
/// emits tools in identical sorted order across runs — preventing Prompt Cache invalidation.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register (or replace) a tool by its [`Tool::name`].
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).map(Arc::clone)
    }

    /// Return tool definitions in deterministic alphabetical order for Prompt Cache stability.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|t| t.definition()).collect()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Iterate over `(name, tool)` pairs in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arc<dyn Tool>)> {
        self.tools.iter().map(|(k, v)| (k.as_str(), v))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    struct DummyTool {
        name: &'static str,
        mode: ConcurrencyMode,
    }

    #[async_trait]
    impl Tool for DummyTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "dummy tool"
        }

        fn parameters_schema(&self) -> Value {
            json!({ "type": "object" })
        }

        fn concurrency_mode(&self) -> ConcurrencyMode {
            self.mode
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
            ToolOutput::ok(self.name)
        }
    }

    #[test]
    fn registry_emits_definitions_in_deterministic_sorted_order() {
        let mut reg = ToolRegistry::new();
        reg.register(Arc::new(DummyTool {
            name: "write",
            mode: ConcurrencyMode::ExclusiveSequential,
        }));
        reg.register(Arc::new(DummyTool {
            name: "bash",
            mode: ConcurrencyMode::ExclusiveSequential,
        }));
        reg.register(Arc::new(DummyTool {
            name: "read",
            mode: ConcurrencyMode::ReadOnlyParallel,
        }));

        let names: Vec<String> = reg.definitions().into_iter().map(|d| d.name).collect();
        assert_eq!(names, vec!["bash", "read", "write"]);
        assert_eq!(
            reg.get("read").expect("read tool").concurrency_mode(),
            ConcurrencyMode::ReadOnlyParallel
        );
    }

    #[test]
    fn step34_is_concurrency_safe_falls_back_to_concurrency_mode_and_allows_override() {
        struct ArgAwareTool;

        #[async_trait]
        impl Tool for ArgAwareTool {
            fn name(&self) -> &str {
                "arg_aware"
            }

            fn description(&self) -> &str {
                "arg-level concurrency test tool"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            fn is_concurrency_safe(&self, args: &Value) -> bool {
                args.get("readonly")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
            }

            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                ToolOutput::ok("ok")
            }
        }

        let ro = DummyTool {
            name: "read",
            mode: ConcurrencyMode::ReadOnlyParallel,
        };
        let rw = DummyTool {
            name: "write",
            mode: ConcurrencyMode::ExclusiveSequential,
        };
        assert!(ro.is_concurrency_safe(&json!({})));
        assert!(!rw.is_concurrency_safe(&json!({})));

        let aware = ArgAwareTool;
        assert_eq!(
            aware.concurrency_mode(),
            ConcurrencyMode::ExclusiveSequential
        );
        assert!(aware.is_concurrency_safe(&json!({ "readonly": true })));
        assert!(!aware.is_concurrency_safe(&json!({ "readonly": false })));
    }
}
