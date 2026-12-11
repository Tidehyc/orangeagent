pub mod bm25;
pub mod tools;
pub mod transport;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use bm25::{Bm25SearchHit, Bm25ToolIndex, McpToolEntry};
pub use tools::{
    DEFAULT_MCP_LAZY_THRESHOLD, DirectMcpTool, McpRegistrationMode, McpRegistrationReport,
    ToolCallTool, ToolSearchTool, register_mcp_tools,
};
pub use transport::{McpCallOutcome, McpClientSession, RmcpSession};

const DEFAULT_MCP_TIMEOUT_MS: u64 = 15_000;
const MIN_MCP_TIMEOUT_MS: u64 = 200;
const MAX_MCP_TIMEOUT_MS: u64 = 120_000;

/// Transport configuration for one external MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpServerTransportConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
    },
    StreamableHttp {
        url: String,
        #[serde(default)]
        headers: BTreeMap<String, String>,
    },
}

/// Configuration for a named MCP server entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub transport: McpServerTransportConfig,
    pub timeout_ms: u64,
    pub enabled: bool,
}

/// Discovered MCP server definitions across user & workspace config files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpConfig {
    pub servers: Vec<McpServerConfig>,
    pub warnings: Vec<String>,
}

impl McpConfig {
    /// Discover MCP servers from:
    /// 1. `<user_config_dir>/mcp.json`
    /// 2. `<workspace_root>/.orangeagent/mcp.json`
    /// 3. `<workspace_root>/.mcp.json` (Claude Code compatible)
    ///
    /// Later entries with the same server name override earlier ones.
    pub fn discover(workspace_root: &Path, user_config_dir: Option<&Path>) -> Self {
        let mut sources: Vec<PathBuf> = Vec::new();
        if let Some(user_dir) = user_config_dir {
            sources.push(user_dir.join("mcp.json"));
        }
        sources.push(workspace_root.join(".orangeagent").join("mcp.json"));
        sources.push(workspace_root.join(".mcp.json"));

        let mut merged: BTreeMap<String, McpServerConfig> = BTreeMap::new();
        let mut warnings = Vec::new();

        for path in sources {
            if !path.is_file() {
                continue;
            }
            let raw = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(err) => {
                    warnings.push(format!(
                        "{}: failed to read MCP config: {err}",
                        path.display()
                    ));
                    continue;
                }
            };
            let label = path.display().to_string();
            match Self::from_json_str(&raw, &label) {
                Ok(parsed) => {
                    warnings.extend(parsed.warnings);
                    for srv in parsed.servers {
                        merged.insert(srv.name.clone(), srv);
                    }
                }
                Err(err) => warnings.push(format!("{label}: {err}")),
            }
        }

        Self {
            servers: merged.into_values().filter(|s| s.enabled).collect(),
            warnings,
        }
    }

    /// Parse `{ "mcpServers": { "name": { ... } } }` JSON config.
    pub fn from_json_str(raw: &str, source_label: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(raw)
            .map_err(|err| format!("invalid MCP JSON in `{source_label}`: {err}"))?;
        let Some(root_obj) = root.as_object() else {
            return Err("MCP config root must be a JSON object".to_owned());
        };
        let Some(servers_obj) = root_obj.get("mcpServers").and_then(Value::as_object) else {
            return Ok(Self::default());
        };

        let mut out = Self::default();
        for (name, def_val) in servers_obj {
            match parse_server_entry(name, def_val) {
                Ok(srv) => out.servers.push(srv),
                Err(reason) => out
                    .warnings
                    .push(format!("{source_label}: server `{name}`: {reason}")),
            }
        }
        Ok(out)
    }

    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }
}

fn parse_server_entry(name: &str, val: &Value) -> Result<McpServerConfig, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "server entry must be a JSON object".to_owned())?;
    let enabled = !obj
        .get("disabled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let timeout_ms = obj
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .or_else(|| {
            obj.get("timeout")
                .and_then(Value::as_u64)
                .map(|s| s.saturating_mul(1_000))
        })
        .unwrap_or(DEFAULT_MCP_TIMEOUT_MS)
        .clamp(MIN_MCP_TIMEOUT_MS, MAX_MCP_TIMEOUT_MS);

    let kind = obj.get("type").and_then(Value::as_str).map_or_else(
        || {
            if obj.contains_key("url") {
                "http"
            } else {
                "stdio"
            }
        },
        str::trim,
    );

    let transport = match kind {
        "stdio" => {
            let command = obj
                .get("command")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "stdio server missing non-empty `command`".to_owned())?
                .to_owned();
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                });
            let env = parse_str_map(obj.get("env"));
            McpServerTransportConfig::Stdio { command, args, env }
        }
        "http" | "streamable_http" | "streamable-http" => {
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "http server missing non-empty `url`".to_owned())?
                .to_owned();
            let headers = parse_str_map(obj.get("headers"));
            McpServerTransportConfig::StreamableHttp { url, headers }
        }
        other => return Err(format!("unsupported MCP transport `{other}`")),
    };

    Ok(McpServerConfig {
        name: name.to_owned(),
        transport,
        timeout_ms,
        enabled,
    })
}

fn parse_str_map(val: Option<&Value>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(obj) = val.and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_owned());
            }
        }
    }
    map
}

#[derive(Default)]
struct CatalogState {
    tools: Vec<McpToolEntry>,
    by_qualified: BTreeMap<String, McpToolEntry>,
    by_short: BTreeMap<String, Vec<String>>,
    bm25: Bm25ToolIndex,
}

impl CatalogState {
    fn from_tools(mut tools: Vec<McpToolEntry>) -> Self {
        tools.sort_by(|a, b| a.qualified_name.cmp(&b.qualified_name));
        let mut by_qualified = BTreeMap::new();
        let mut by_short: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for tool in &tools {
            by_qualified.insert(tool.qualified_name.clone(), tool.clone());
            by_short
                .entry(tool.name.clone())
                .or_default()
                .push(tool.qualified_name.clone());
        }
        let bm25 = Bm25ToolIndex::build(tools.clone());
        Self {
            tools,
            by_qualified,
            by_short,
            bm25,
        }
    }
}

/// Runtime manager owning active MCP sessions, the in-process BM25 index, and tool dispatch.
pub struct McpClientManager {
    sessions: BTreeMap<String, Arc<dyn McpClientSession>>,
    catalog: RwLock<CatalogState>,
    warnings: Vec<String>,
}

impl McpClientManager {
    /// Connect best-effort to all enabled servers in `config`.
    /// Individual server handshake or `tools/list` failures are recorded in `warnings`
    /// without blocking healthy servers.
    pub async fn connect_from_config(config: &McpConfig, cwd: &Path) -> Self {
        let mut sessions: Vec<Arc<dyn McpClientSession>> = Vec::new();
        let mut warnings = config.warnings.clone();

        for srv in &config.servers {
            let timeout = Duration::from_millis(srv.timeout_ms);
            let res = match &srv.transport {
                McpServerTransportConfig::Stdio { command, args, env } => {
                    RmcpSession::connect_stdio(&srv.name, command, args, env, cwd, timeout).await
                }
                McpServerTransportConfig::StreamableHttp { url, headers } => {
                    RmcpSession::connect_streamable_http(&srv.name, url, headers, timeout).await
                }
            };
            match res {
                Ok(session) => sessions.push(Arc::new(session)),
                Err(err) => warnings.push(err),
            }
        }

        Self::from_sessions_with_warnings(sessions, warnings).await
    }

    /// Build a manager from pre-connected [`McpClientSession`] instances (handy for tests).
    pub async fn from_sessions(sessions: Vec<Arc<dyn McpClientSession>>) -> Self {
        Self::from_sessions_with_warnings(sessions, Vec::new()).await
    }

    async fn from_sessions_with_warnings(
        sessions: Vec<Arc<dyn McpClientSession>>,
        mut warnings: Vec<String>,
    ) -> Self {
        let mut map = BTreeMap::new();
        let mut all_tools = Vec::new();

        for session in sessions {
            let name = session.server_name().to_owned();
            match session.list_tools().await {
                Ok(tools) => {
                    all_tools.extend(tools);
                    map.insert(
                        name,
                        Arc::new(transport::ReconnectableSession::new(session))
                            as Arc<dyn McpClientSession>,
                    );
                }
                Err(err) => {
                    warnings.push(err);
                    session.close().await;
                }
            }
        }

        Self {
            sessions: map,
            catalog: RwLock::new(CatalogState::from_tools(all_tools)),
            warnings,
        }
    }

    /// Re-query `tools/list` across active sessions and atomically swap the BM25 catalog.
    ///
    /// Preserves prior catalog entries for any server whose `tools/list` call transiently fails.
    pub async fn refresh_catalog(&self) -> usize {
        let prev_tools = self.tools_snapshot();
        let mut all_tools = Vec::new();
        for (server_name, session) in &self.sessions {
            match session.list_tools().await {
                Ok(tools) => all_tools.extend(tools),
                Err(_) => {
                    all_tools.extend(
                        prev_tools
                            .iter()
                            .filter(|tool| tool.server == *server_name)
                            .cloned(),
                    );
                }
            }
        }
        let count = all_tools.len();
        let next = CatalogState::from_tools(all_tools);
        *self
            .catalog
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = next;
        count
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn server_count(&self) -> usize {
        self.sessions.len()
    }

    pub fn total_tools(&self) -> usize {
        self.catalog
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tools
            .len()
    }

    pub fn tools_snapshot(&self) -> Vec<McpToolEntry> {
        self.catalog
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tools
            .clone()
    }

    pub fn search_tools(
        &self,
        query: &str,
        server_filter: Option<&str>,
        limit: usize,
    ) -> Vec<Bm25SearchHit> {
        self.catalog
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bm25
            .search(query, server_filter, limit)
    }

    /// Execute an MCP tool identified by `qualified_name` or unambiguous short `name`.
    pub async fn call_tool(
        &self,
        tool_ref: &str,
        arguments: Value,
    ) -> Result<McpCallOutcome, String> {
        let entry = self.resolve_tool_entry(tool_ref)?;
        let session = self
            .sessions
            .get(&entry.server)
            .ok_or_else(|| format!("MCP server `{}` is not connected", entry.server))?;
        session.call_tool(&entry.name, arguments).await
    }

    fn resolve_tool_entry(&self, tool_ref: &str) -> Result<McpToolEntry, String> {
        let guard = self
            .catalog
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(entry) = guard.by_qualified.get(tool_ref) {
            return Ok(entry.clone());
        }

        if let Some(candidates) = guard.by_short.get(tool_ref) {
            match candidates.as_slice() {
                [single] => {
                    if let Some(entry) = guard.by_qualified.get(single) {
                        return Ok(entry.clone());
                    }
                }
                many => {
                    return Err(format!(
                        "ambiguous MCP tool `{tool_ref}`; specify qualified_name one of: {}",
                        many.join(", ")
                    ));
                }
            }
        }

        Err(format!(
            "unknown MCP tool `{tool_ref}`; call `tool_search` first to discover exact `qualified_name`"
        ))
    }

    pub async fn close_all(&self) {
        for session in self.sessions.values() {
            session.close().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use orangeagent_ai::{
        AiError, EventStream, FinishReason, LlmProvider, Message, ProviderFamily, ProviderRequest,
        StreamEvent, ToolDefinition, stream_from_events,
    };
    use orangeagent_context::{PrefixCheck, PrefixGuard};
    use orangeagent_core::{
        AgentLoop, CompositeHook, LoopConfig, SteerQueue, ToolRegistry, TurnOutcome,
    };
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    use super::*;

    struct MockMcpServer {
        name: String,
        tools: Mutex<Vec<McpToolEntry>>,
        fail_list: bool,
    }

    impl MockMcpServer {
        fn with_tools(name: &str, count: usize) -> Self {
            let tools = (0..count)
                .map(|i| {
                    McpToolEntry::new(
                        name,
                        format!("op_{i}"),
                        format!("Execute operation {i} on {name}"),
                        json!({
                            "type": "object",
                            "properties": { "target": { "type": "string" } }
                        }),
                        i % 2 == 0,
                    )
                })
                .collect();
            Self {
                name: name.to_owned(),
                tools: Mutex::new(tools),
                fail_list: false,
            }
        }
    }

    #[async_trait]
    impl McpClientSession for MockMcpServer {
        fn server_name(&self) -> &str {
            &self.name
        }

        async fn list_tools(&self) -> Result<Vec<McpToolEntry>, String> {
            if self.fail_list {
                return Err(format!("mock `{}` failed tools/list", self.name));
            }
            Ok(self
                .tools
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone())
        }

        async fn call_tool(
            &self,
            tool_name: &str,
            arguments: Value,
        ) -> Result<McpCallOutcome, String> {
            Ok(McpCallOutcome {
                content: format!("{}:{tool_name}({arguments})", self.name),
                is_error: false,
            })
        }

        async fn close(&self) {}
    }

    #[test]
    fn parses_claude_code_dot_mcp_json_and_orangeagent_mcp_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join(".orangeagent")).expect("mkdir");
        std::fs::write(
            dir.path().join(".orangeagent/mcp.json"),
            json!({
                "mcpServers": {
                    "github": { "command": "npx", "args": ["-y", "gh-mcp"] },
                    "disabled_srv": { "command": "echo", "disabled": true }
                }
            })
            .to_string(),
        )
        .expect("write .orangeagent/mcp.json");
        std::fs::write(
            dir.path().join(".mcp.json"),
            json!({
                "mcpServers": {
                    "remote": {
                        "type": "http",
                        "url": "https://mcp.example.com/mcp",
                        "headers": { "Authorization": "Bearer ${TOKEN}" }
                    }
                }
            })
            .to_string(),
        )
        .expect("write .mcp.json");

        let cfg = McpConfig::discover(dir.path(), None);
        assert_eq!(cfg.warnings.len(), 0);
        assert_eq!(cfg.servers.len(), 2);
        assert_eq!(cfg.servers[0].name, "github");
        assert_eq!(cfg.servers[1].name, "remote");
    }

    #[tokio::test]
    async fn threshold_switches_from_direct_at_8_to_lazy_search_at_9() {
        let mgr_8 = Arc::new(
            McpClientManager::from_sessions(vec![Arc::new(MockMcpServer::with_tools("srv", 8))])
                .await,
        );
        let mut reg_8 = ToolRegistry::new();
        let report_8 = register_mcp_tools(&mut reg_8, mgr_8, DEFAULT_MCP_LAZY_THRESHOLD);
        assert_eq!(report_8.mode, McpRegistrationMode::Direct);
        assert_eq!(report_8.registered_tool_names.len(), 8);
        assert!(reg_8.get("mcp__srv__op_0").is_some());
        assert!(reg_8.get("tool_search").is_none());

        let mgr_9 = Arc::new(
            McpClientManager::from_sessions(vec![Arc::new(MockMcpServer::with_tools("srv", 9))])
                .await,
        );
        let mut reg_9 = ToolRegistry::new();
        let report_9 = register_mcp_tools(&mut reg_9, mgr_9, DEFAULT_MCP_LAZY_THRESHOLD);
        assert_eq!(report_9.mode, McpRegistrationMode::LazySearch);
        assert_eq!(
            report_9.registered_tool_names,
            vec!["tool_call".to_owned(), "tool_search".to_owned()]
        );
        assert!(reg_9.get("tool_search").is_some());
        assert!(reg_9.get("tool_call").is_some());
        assert!(reg_9.get("mcp__srv__op_0").is_none());
    }

    struct RecordingLazyMcpProvider {
        turn_idx: AtomicUsize,
        recorded_prefixes: Mutex<Vec<(Option<String>, Vec<ToolDefinition>)>>,
    }

    #[async_trait]
    impl LlmProvider for RecordingLazyMcpProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<EventStream, AiError> {
            self.recorded_prefixes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((req.system.clone(), req.tools.clone()));

            let step = self.turn_idx.fetch_add(1, Ordering::SeqCst);
            let events = match step {
                0 => vec![
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "c_search".into(),
                        name: "tool_search".into(),
                    }),
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "query": "alpha op_12" }).to_string(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ],
                1 => vec![
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "c_call".into(),
                        name: "tool_call".into(),
                    }),
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({
                            "tool": "mcp__alpha__op_12",
                            "arguments": { "target": "v1" }
                        })
                        .to_string(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ],
                2 => vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Turn 1 done.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ],
                3 => vec![
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "c_search_2".into(),
                        name: "tool_search".into(),
                    }),
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "query": "gamma_fresh_39" }).to_string(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ],
                _ => vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Turn 2 done with refreshed catalog.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ],
            };
            Ok(stream_from_events(events, cancel))
        }
    }

    #[tokio::test]
    async fn thirty_five_mcp_tools_zero_prompt_cache_bust_verified_with_prefix_guard() {
        let alpha = Arc::new(MockMcpServer::with_tools("alpha", 15));
        let beta = Arc::new(MockMcpServer::with_tools("beta", 10));
        let gamma = Arc::new(MockMcpServer::with_tools("gamma", 10));

        let manager = Arc::new(
            McpClientManager::from_sessions(vec![
                alpha,
                beta,
                Arc::clone(&gamma) as Arc<dyn McpClientSession>,
            ])
            .await,
        );
        assert_eq!(manager.total_tools(), 35);

        let mut registry = ToolRegistry::new();
        let report = register_mcp_tools(
            &mut registry,
            Arc::clone(&manager),
            DEFAULT_MCP_LAZY_THRESHOLD,
        );
        assert_eq!(report.mode, McpRegistrationMode::LazySearch);
        assert_eq!(registry.len(), 2);

        let provider = Arc::new(RecordingLazyMcpProvider {
            turn_idx: AtomicUsize::new(0),
            recorded_prefixes: Mutex::new(Vec::new()),
        });
        let mut cfg = LoopConfig::new("claude-sonnet-4-6");
        cfg.system = Some("Static system prompt.".into());
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            registry,
            CompositeHook::new(),
            cfg,
        );

        let mut messages = vec![Message::user("Find and run alpha op_12")];
        let out1 = agent
            .run_turn(
                "t1",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(out1, TurnOutcome::Completed { .. }));

        // Dynamically add 5 more tools to gamma (now 40 total) and refresh catalog mid-session.
        {
            let mut g = gamma
                .tools
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for i in 35..40 {
                g.push(McpToolEntry::new(
                    "gamma",
                    format!("gamma_fresh_{i}"),
                    "Newly discovered capability",
                    json!({ "type": "object" }),
                    true,
                ));
            }
        }
        assert_eq!(manager.refresh_catalog().await, 40);

        messages.push(Message::user("Search newly added gamma_fresh_39"));
        let out2 = agent
            .run_turn(
                "t2",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(out2, TurnOutcome::Completed { .. }));

        let recorded = provider
            .recorded_prefixes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(recorded.len(), 5);

        let mut guard = PrefixGuard::new();
        for (idx, (sys, tools)) in recorded.iter().enumerate() {
            let check = guard.verify(sys.as_deref(), tools);
            if idx == 0 {
                assert!(matches!(check, PrefixCheck::Pinned(_)));
            } else {
                assert!(
                    matches!(check, PrefixCheck::Stable(_)),
                    "call #{idx} busted prompt cache: {check:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn broken_mcp_server_isolated_while_healthy_server_works() {
        let bad = Arc::new(MockMcpServer {
            name: "broken".into(),
            tools: Mutex::new(Vec::new()),
            fail_list: true,
        });
        let good = Arc::new(MockMcpServer::with_tools("healthy", 2));
        let mgr = McpClientManager::from_sessions(vec![bad, good]).await;
        assert_eq!(mgr.server_count(), 1);
        assert_eq!(mgr.total_tools(), 2);
        assert_eq!(mgr.warnings().len(), 1);
        let out = mgr
            .call_tool("mcp__healthy__op_0", json!({ "target": "ok" }))
            .await
            .expect("healthy call");
        assert!(out.content.contains("healthy:op_0"));
    }

    #[tokio::test]
    async fn tool_search_with_refresh_true_discovers_dynamic_tools() {
        use orangeagent_core::{Tool as _, ToolContext};

        let server = Arc::new(MockMcpServer::with_tools("dyn", 2));
        let mgr = Arc::new(McpClientManager::from_sessions(vec![server.clone()]).await);
        let search_tool = crate::mcp::tools::ToolSearchTool::new(Arc::clone(&mgr));
        let ctx = ToolContext {
            turn_id: "turn-1".into(),
            call_id: "call-1".into(),
            cancel: CancellationToken::new(),
        };

        let stale = search_tool
            .execute(json!({ "query": "late_added_capability" }), &ctx)
            .await;
        assert!(!stale.is_error);
        let stale_json: serde_json::Value =
            serde_json::from_str(&stale.content).expect("parse stale search response");
        assert_eq!(stale_json["refreshed"], false);
        assert!(
            stale_json["matches"]
                .as_array()
                .expect("matches array")
                .is_empty(),
            "dynamic tool must not appear before refresh: {stale_json}"
        );

        {
            let mut guard = server
                .tools
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(McpToolEntry::new(
                "dyn",
                "late_added_capability",
                "Dynamically registered MCP capability",
                json!({ "type": "object" }),
                true,
            ));
        }

        let refreshed = search_tool
            .execute(
                json!({ "query": "late_added_capability", "refresh": true }),
                &ctx,
            )
            .await;
        assert!(!refreshed.is_error);
        assert!(refreshed.content.contains("\"refreshed\": true"));
        assert!(
            refreshed
                .content
                .contains("mcp__dyn__late_added_capability")
        );
    }
}
