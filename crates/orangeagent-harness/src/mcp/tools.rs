use std::sync::Arc;

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, Tool, ToolContext, ToolOutput, ToolRegistry};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::mcp::McpClientManager;
use crate::mcp::bm25::McpToolEntry;

const DEFAULT_SEARCH_LIMIT: usize = 6;
const MAX_SEARCH_LIMIT: usize = 20;

/// Threshold above which external MCP tools switch from direct registration to
/// fixed `tool_search` + `tool_call` lazy disclosure to protect Prompt Cache stability.
pub const DEFAULT_MCP_LAZY_THRESHOLD: usize = 8;

/// Registration strategy chosen by [`register_mcp_tools`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpRegistrationMode {
    None,
    Direct,
    LazySearch,
}

/// Summary returned by [`register_mcp_tools`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpRegistrationReport {
    pub mode: McpRegistrationMode,
    pub server_count: usize,
    pub total_tools: usize,
    pub registered_tool_names: Vec<String>,
}

/// Direct `Tool` adapter used when total external MCP tools `<= lazy_threshold`.
pub struct DirectMcpTool {
    entry: McpToolEntry,
    manager: Arc<McpClientManager>,
}

impl DirectMcpTool {
    pub fn new(entry: McpToolEntry, manager: Arc<McpClientManager>) -> Self {
        Self { entry, manager }
    }
}

#[async_trait]
impl Tool for DirectMcpTool {
    #[allow(clippy::misnamed_getters)]
    fn name(&self) -> &str {
        &self.entry.qualified_name
    }

    fn description(&self) -> &str {
        if self.entry.description.is_empty() {
            "External MCP tool."
        } else {
            &self.entry.description
        }
    }

    fn parameters_schema(&self) -> Value {
        if self.entry.input_schema.is_object() {
            self.entry.input_schema.clone()
        } else {
            json!({ "type": "object" })
        }
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        if self.entry.read_only_hint {
            ConcurrencyMode::ReadOnlyParallel
        } else {
            ConcurrencyMode::ExclusiveSequential
        }
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("MCP tool call cancelled");
        }
        match self
            .manager
            .call_tool(&self.entry.qualified_name, args)
            .await
        {
            Ok(outcome) => {
                if outcome.is_error {
                    ToolOutput::error(outcome.content)
                } else {
                    ToolOutput::ok(outcome.content)
                }
            }
            Err(err) => ToolOutput::error(err),
        }
    }
}

/// Fixed meta-tool (`ConcurrencyMode::ReadOnlyParallel`) searching external MCP tools via
/// in-process Okapi BM25 without touching `ToolRegistry`.
pub struct ToolSearchTool {
    manager: Arc<McpClientManager>,
}

impl ToolSearchTool {
    pub fn new(manager: Arc<McpClientManager>) -> Self {
        Self { manager }
    }
}

#[derive(Debug, Deserialize)]
struct ToolSearchArgs {
    query: String,
    #[serde(default)]
    server: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    refresh: bool,
}

#[async_trait]
impl Tool for ToolSearchTool {
    fn name(&self) -> &str {
        "tool_search"
    }

    fn description(&self) -> &str {
        "Search available external MCP tools by keyword/capability (BM25) and return matching tool schemas for `tool_call`."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language or identifier keywords describing the needed MCP tool."
                },
                "server": {
                    "type": "string",
                    "description": "Optional MCP server name filter."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_LIMIT,
                    "description": "Maximum matching tools to return (default: 6)."
                },
                "refresh": {
                    "type": "boolean",
                    "description": "When true, re-query connected MCP servers (`tools/list`) before searching."
                }
            },
            "required": ["query"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ReadOnlyParallel
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("tool_search cancelled");
        }
        let parsed: ToolSearchArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => {
                return ToolOutput::error(format!("invalid arguments for `tool_search`: {err}"));
            }
        };
        let query = parsed.query.trim();
        if query.is_empty() {
            return ToolOutput::error("`tool_search` requires a non-empty `query`.");
        }

        let refreshed = if parsed.refresh {
            let _ = self.manager.refresh_catalog().await;
            true
        } else {
            false
        };

        let limit = parsed
            .limit
            .unwrap_or(DEFAULT_SEARCH_LIMIT)
            .clamp(1, MAX_SEARCH_LIMIT);
        let hits = self
            .manager
            .search_tools(query, parsed.server.as_deref(), limit);

        let formatted: Vec<Value> = hits
            .into_iter()
            .map(|hit| {
                json!({
                    "qualified_name": hit.tool.qualified_name,
                    "server": hit.tool.server,
                    "name": hit.tool.name,
                    "description": hit.tool.description,
                    "read_only_hint": hit.tool.read_only_hint,
                    "input_schema": hit.tool.input_schema,
                    "score": (hit.score * 1000.0).round() / 1000.0,
                })
            })
            .collect();

        let payload = json!({
            "query": query,
            "refreshed": refreshed,
            "total_catalog_tools": self.manager.total_tools(),
            "matches": formatted,
        });
        ToolOutput::ok(
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string()),
        )
    }
}

/// Fixed meta-tool (`ConcurrencyMode::ExclusiveSequential`) invoking any discovered MCP tool
/// by its `qualified_name` (`mcp__<server>__<tool>`) or unambiguous short name.
pub struct ToolCallTool {
    manager: Arc<McpClientManager>,
}

impl ToolCallTool {
    pub fn new(manager: Arc<McpClientManager>) -> Self {
        Self { manager }
    }
}

#[derive(Debug, Deserialize)]
struct ToolCallArgs {
    tool: String,
    #[serde(default)]
    arguments: Value,
}

#[async_trait]
impl Tool for ToolCallTool {
    fn name(&self) -> &str {
        "tool_call"
    }

    fn description(&self) -> &str {
        "Invoke an external MCP tool discovered via `tool_search` using its `qualified_name` and JSON `arguments`."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "tool": {
                    "type": "string",
                    "description": "Qualified MCP tool name (e.g. `mcp__github__createPullRequest`) or unambiguous tool name."
                },
                "arguments": {
                    "type": "object",
                    "description": "JSON arguments matching the tool's `input_schema`."
                }
            },
            "required": ["tool"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("tool_call cancelled");
        }
        let parsed: ToolCallArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => {
                return ToolOutput::error(format!("invalid arguments for `tool_call`: {err}"));
            }
        };
        let tool_ref = parsed.tool.trim();
        if tool_ref.is_empty() {
            return ToolOutput::error("`tool_call` requires a non-empty `tool` name.");
        }

        match self.manager.call_tool(tool_ref, parsed.arguments).await {
            Ok(outcome) => {
                if outcome.is_error {
                    ToolOutput::error(outcome.content)
                } else {
                    ToolOutput::ok(outcome.content)
                }
            }
            Err(err) => ToolOutput::error(err),
        }
    }
}

/// Register external MCP tools into `registry`, automatically switching between direct tool
/// exposure (`<= lazy_threshold`) and fixed `tool_search` + `tool_call` lazy disclosure (`> lazy_threshold`).
pub fn register_mcp_tools(
    registry: &mut ToolRegistry,
    manager: Arc<McpClientManager>,
    lazy_threshold: usize,
) -> McpRegistrationReport {
    let tools = manager.tools_snapshot();
    let total_tools = tools.len();
    let server_count = manager.server_count();

    if total_tools == 0 {
        return McpRegistrationReport {
            mode: McpRegistrationMode::None,
            server_count,
            total_tools: 0,
            registered_tool_names: Vec::new(),
        };
    }

    if total_tools > lazy_threshold {
        registry.register(Arc::new(ToolSearchTool::new(Arc::clone(&manager))));
        registry.register(Arc::new(ToolCallTool::new(manager)));
        return McpRegistrationReport {
            mode: McpRegistrationMode::LazySearch,
            server_count,
            total_tools,
            registered_tool_names: vec!["tool_call".to_owned(), "tool_search".to_owned()],
        };
    }

    let mut names = Vec::with_capacity(total_tools);
    for entry in tools {
        names.push(entry.qualified_name.clone());
        registry.register(Arc::new(DirectMcpTool::new(entry, Arc::clone(&manager))));
    }
    names.sort();

    McpRegistrationReport {
        mode: McpRegistrationMode::Direct,
        server_count,
        total_tools,
        registered_tool_names: names,
    }
}
