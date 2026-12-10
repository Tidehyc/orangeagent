use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::{HeaderName, HeaderValue};
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ResourceContents};
use rmcp::service::{Peer, RoleClient, RunningService, ServiceExt as _};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use serde_json::Value;
use tokio::process::Command;
use tokio::sync::{Mutex, RwLock};

use crate::hooks::expand_env_vars_with;
use crate::mcp::bm25::McpToolEntry;

/// Consecutive terminal transport errors before an MCP session triggers automatic reconnect.
pub const MCP_RECONNECT_ERROR_THRESHOLD: usize = 3;

/// Normalized tool execution result returned by an [`McpClientSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpCallOutcome {
    pub content: String,
    pub is_error: bool,
}

/// Abstract MCP client session implemented by [`RmcpSession`] and test mocks.
#[async_trait]
pub trait McpClientSession: Send + Sync {
    fn server_name(&self) -> &str;

    async fn list_tools(&self) -> Result<Vec<McpToolEntry>, String>;

    async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<McpCallOutcome, String>;

    async fn reconnect(&self) -> Result<(), String> {
        Ok(())
    }

    async fn close(&self);
}

#[derive(Clone)]
enum RmcpEndpoint {
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
        cwd: PathBuf,
    },
    StreamableHttp {
        url: String,
        headers: BTreeMap<String, String>,
    },
}

/// Production MCP client session backed by the official `rmcp` SDK.
pub struct RmcpSession {
    server_name: String,
    timeout: Duration,
    endpoint: RmcpEndpoint,
    peer: RwLock<Peer<RoleClient>>,
    running: Mutex<Option<RunningService<RoleClient, ()>>>,
    child_pid: Mutex<Option<u32>>,
}

impl RmcpSession {
    /// Spawn a child MCP server over stdio (`TokioChildProcess`) and complete `initialize`.
    pub async fn connect_stdio(
        server_name: impl Into<String>,
        command: &str,
        args: &[String],
        env: &BTreeMap<String, String>,
        cwd: &Path,
        timeout: Duration,
    ) -> Result<Self, String> {
        let server_name = server_name.into();
        let endpoint = RmcpEndpoint::Stdio {
            command: command.to_owned(),
            args: args.to_vec(),
            env: env.clone(),
            cwd: cwd.to_path_buf(),
        };
        let (service, pid) = Self::establish(&server_name, &endpoint, timeout).await?;
        let peer = service.peer().clone();
        Ok(Self {
            server_name,
            timeout,
            endpoint,
            peer: RwLock::new(peer),
            running: Mutex::new(Some(service)),
            child_pid: Mutex::new(pid),
        })
    }

    /// Connect to a remote Streamable HTTP MCP server using `rmcp`.
    pub async fn connect_streamable_http(
        server_name: impl Into<String>,
        url: &str,
        headers: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let server_name = server_name.into();
        let endpoint = RmcpEndpoint::StreamableHttp {
            url: url.to_owned(),
            headers: headers.clone(),
        };
        let (service, _) = Self::establish(&server_name, &endpoint, timeout).await?;
        let peer = service.peer().clone();
        Ok(Self {
            server_name,
            timeout,
            endpoint,
            peer: RwLock::new(peer),
            running: Mutex::new(Some(service)),
            child_pid: Mutex::new(None),
        })
    }

    async fn establish(
        server_name: &str,
        endpoint: &RmcpEndpoint,
        timeout: Duration,
    ) -> Result<(RunningService<RoleClient, ()>, Option<u32>), String> {
        match endpoint {
            RmcpEndpoint::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let mut cmd = Command::new(command);
                cmd.args(args).current_dir(cwd).kill_on_drop(true);
                for (k, raw_v) in env {
                    let expanded = expand_env_vars_with(raw_v, |key| std::env::var(key).ok());
                    cmd.env(k, expanded);
                }

                let transport = TokioChildProcess::new(cmd).map_err(|err| {
                    format!("failed to spawn stdio MCP server `{server_name}` (`{command}`): {err}")
                })?;
                let pid = transport.id();
                let service = tokio::time::timeout(timeout, ().serve(transport))
                    .await
                    .map_err(|_| {
                        format!(
                            "MCP stdio server `{server_name}` handshake timed out after {}ms",
                            timeout.as_millis()
                        )
                    })?
                    .map_err(|err| {
                        format!("MCP stdio server `{server_name}` handshake failed: {err}")
                    })?;
                Ok((service, pid))
            }
            RmcpEndpoint::StreamableHttp { url, headers } => {
                let mut config = StreamableHttpClientTransportConfig::with_uri(url.as_str());
                if !headers.is_empty() {
                    let mut parsed_headers = HashMap::with_capacity(headers.len());
                    for (k, raw_v) in headers {
                        let expanded = expand_env_vars_with(raw_v, |key| std::env::var(key).ok());
                        let name = HeaderName::from_bytes(k.as_bytes()).map_err(|err| {
                            format!("invalid MCP HTTP header name `{k}` for `{server_name}`: {err}")
                        })?;
                        let value = HeaderValue::from_str(&expanded).map_err(|err| {
                            format!(
                                "invalid MCP HTTP header value `{k}` for `{server_name}`: {err}"
                            )
                        })?;
                        parsed_headers.insert(name, value);
                    }
                    config.custom_headers = parsed_headers;
                }

                let transport = StreamableHttpClientTransport::from_config(config);
                let service = tokio::time::timeout(timeout, ().serve(transport))
                    .await
                    .map_err(|_| {
                        format!(
                            "MCP HTTP server `{server_name}` handshake timed out after {}ms",
                            timeout.as_millis()
                        )
                    })?
                    .map_err(|err| {
                        format!("MCP HTTP server `{server_name}` handshake failed: {err}")
                    })?;
                Ok((service, None))
            }
        }
    }
}

#[async_trait]
impl McpClientSession for RmcpSession {
    fn server_name(&self) -> &str {
        &self.server_name
    }

    async fn list_tools(&self) -> Result<Vec<McpToolEntry>, String> {
        let peer = self.peer.read().await.clone();
        let tools = tokio::time::timeout(self.timeout, peer.list_all_tools())
            .await
            .map_err(|_| {
                format!(
                    "MCP `tools/list` on `{}` timed out after {}ms",
                    self.server_name,
                    self.timeout.as_millis()
                )
            })?
            .map_err(|err| format!("MCP `tools/list` on `{}` failed: {err}", self.server_name))?;

        Ok(tools
            .into_iter()
            .map(|tool| {
                let schema = tool.schema_as_json_value();
                let read_only = tool
                    .annotations
                    .as_ref()
                    .and_then(|a| a.read_only_hint)
                    .unwrap_or(false);
                McpToolEntry::new(
                    self.server_name.clone(),
                    tool.name.into_owned(),
                    tool.description
                        .map_or_else(String::new, std::borrow::Cow::into_owned),
                    schema,
                    read_only,
                )
            })
            .collect())
    }

    async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<McpCallOutcome, String> {
        let mut params = CallToolRequestParams::new(tool_name.to_owned());
        match arguments {
            Value::Null => {}
            Value::Object(map) => {
                params = params.with_arguments(map);
            }
            other => {
                return Err(format!(
                    "MCP tool `{tool_name}` arguments must be a JSON object, got {other}"
                ));
            }
        }

        let peer = self.peer.read().await.clone();
        let res = tokio::time::timeout(self.timeout, peer.call_tool(params))
            .await
            .map_err(|_| {
                format!(
                    "MCP `tools/call` `{}` on `{}` timed out after {}ms",
                    tool_name,
                    self.server_name,
                    self.timeout.as_millis()
                )
            })?
            .map_err(|err| {
                format!(
                    "MCP `tools/call` `{}` on `{}` failed: {err}",
                    tool_name, self.server_name
                )
            })?;

        Ok(format_call_tool_result(res))
    }

    async fn reconnect(&self) -> Result<(), String> {
        self.close().await;
        let (service, pid) =
            Self::establish(&self.server_name, &self.endpoint, self.timeout).await?;
        let new_peer = service.peer().clone();
        *self.peer.write().await = new_peer;
        *self.running.lock().await = Some(service);
        *self.child_pid.lock().await = pid;
        Ok(())
    }

    async fn close(&self) {
        let service = self.running.lock().await.take();
        if let Some(svc) = service {
            let _ = tokio::time::timeout(Duration::from_secs(2), svc.cancel()).await;
        }
        let pid = self.child_pid.lock().await.take();
        if let Some(pid) = pid {
            graceful_terminate_pid(pid, Duration::from_millis(250), Duration::from_millis(250))
                .await;
        }
    }
}

/// Wrapper around any [`McpClientSession`] that triggers `reconnect()` after
/// [`MCP_RECONNECT_ERROR_THRESHOLD`] (3) consecutive terminal transport errors.
pub struct ReconnectableSession {
    inner: std::sync::Arc<dyn McpClientSession>,
    consecutive_errors: AtomicUsize,
}

impl ReconnectableSession {
    pub fn new(inner: std::sync::Arc<dyn McpClientSession>) -> Self {
        Self {
            inner,
            consecutive_errors: AtomicUsize::new(0),
        }
    }

    pub fn consecutive_errors(&self) -> usize {
        self.consecutive_errors.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl McpClientSession for ReconnectableSession {
    fn server_name(&self) -> &str {
        self.inner.server_name()
    }

    async fn list_tools(&self) -> Result<Vec<McpToolEntry>, String> {
        self.inner.list_tools().await
    }

    async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<McpCallOutcome, String> {
        match self.inner.call_tool(tool_name, arguments.clone()).await {
            Ok(outcome) => {
                self.consecutive_errors.store(0, Ordering::SeqCst);
                Ok(outcome)
            }
            Err(err) => {
                // Only count transport/session errors toward reconnect; ignore local validation errors.
                let is_validation_err = err.contains("must be a JSON object");
                if !is_validation_err {
                    let count = self.consecutive_errors.fetch_add(1, Ordering::SeqCst) + 1;
                    if count >= MCP_RECONNECT_ERROR_THRESHOLD {
                        self.consecutive_errors.store(0, Ordering::SeqCst);
                        if self.inner.reconnect().await.is_ok()
                            && let Ok(outcome) = self.inner.call_tool(tool_name, arguments).await
                        {
                            return Ok(outcome);
                        }
                    }
                }
                Err(err)
            }
        }
    }

    async fn reconnect(&self) -> Result<(), String> {
        self.consecutive_errors.store(0, Ordering::SeqCst);
        self.inner.reconnect().await
    }

    async fn close(&self) {
        self.inner.close().await;
    }
}

/// Gracefully terminate a Unix child process using `SIGINT -> SIGTERM -> SIGKILL` escalation.
#[cfg(unix)]
pub async fn graceful_terminate_pid(pid: u32, sigint_grace: Duration, sigterm_grace: Duration) {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    let Ok(raw_pid) = i32::try_from(pid) else {
        return;
    };
    let nix_pid = Pid::from_raw(raw_pid);

    if !is_pid_alive(pid) {
        return;
    }
    let _ = kill(nix_pid, Signal::SIGINT);
    if wait_pid_exit(pid, sigint_grace).await {
        return;
    }

    let _ = kill(nix_pid, Signal::SIGTERM);
    if wait_pid_exit(pid, sigterm_grace).await {
        return;
    }

    let _ = kill(nix_pid, Signal::SIGKILL);
}

#[cfg(not(unix))]
pub async fn graceful_terminate_pid(_pid: u32, _sigint_grace: Duration, _sigterm_grace: Duration) {}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    use nix::sys::signal::kill;
    use nix::unistd::Pid;

    let Ok(raw_pid) = i32::try_from(pid) else {
        return false;
    };
    if kill(Pid::from_raw(raw_pid), None).is_err() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let stat_path = format!("/proc/{pid}/stat");
        if let Ok(stat) = std::fs::read_to_string(&stat_path)
            && let Some(rparen) = stat.rfind(')')
        {
            let after = stat[rparen + 1..].trim_start();
            if after.starts_with('Z') {
                return false;
            }
        }
    }
    true
}

#[cfg(unix)]
async fn wait_pid_exit(pid: u32, timeout: Duration) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if !is_pid_alive(pid) {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

fn format_call_tool_result(result: CallToolResult) -> McpCallOutcome {
    let is_error = result.is_error.unwrap_or(false);
    let mut parts: Vec<String> = Vec::new();

    for item in result.content {
        match item {
            ContentBlock::Text(t) => parts.push(t.text),
            ContentBlock::Image(img) => parts.push(format!(
                "[image content: mime={}, {} bytes base64]",
                img.mime_type,
                img.data.len()
            )),
            ContentBlock::Audio(audio) => parts.push(format!(
                "[audio content: mime={}, {} bytes base64]",
                audio.mime_type,
                audio.data.len()
            )),
            ContentBlock::Resource(res) => match res.resource {
                ResourceContents::TextResourceContents { uri, text, .. } => {
                    parts.push(format!("[resource {uri}]\n{text}"));
                }
                ResourceContents::BlobResourceContents { uri, blob, .. } => {
                    parts.push(format!(
                        "[binary resource {uri}: {} bytes base64]",
                        blob.len()
                    ));
                }
                _ => {}
            },
            ContentBlock::ResourceLink(link) => {
                parts.push(format!("[resource_link {}: {}]", link.name, link.uri));
            }
            _ => {}
        }
    }

    let mut content = parts.join("\n");
    if content.is_empty()
        && let Some(structured) = result.structured_content
    {
        let _ = write!(
            content,
            "{}",
            serde_json::to_string_pretty(&structured).unwrap_or_else(|_| structured.to_string())
        );
    }

    McpCallOutcome { content, is_error }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn rmcp_stdio_client_connects_lists_tools_and_calls_tool_via_real_child_process() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = r#"
while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"mock-stdio","version":"1.0"}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo_ro","description":"Readonly echo tool","inputSchema":{"type":"object","properties":{"msg":{"type":"string"}}},"annotations":{"readOnlyHint":true}},{"name":"fail_tool","description":"Returns error","inputSchema":{"type":"object"}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      case "$line" in
        *'"name":"fail_tool"'*)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"boom from mcp"}],"isError":true}}\n' "$id"
          ;;
        *)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"stdio ok"}]}}\n' "$id"
          ;;
      esac
      ;;
  esac
done
"#;

        let session = RmcpSession::connect_stdio(
            "mock_stdio",
            "sh",
            &["-c".to_owned(), script.to_owned()],
            &BTreeMap::new(),
            dir.path(),
            Duration::from_secs(5),
        )
        .await
        .expect("connect_stdio");

        let tools = session.list_tools().await.expect("list_tools");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].qualified_name, "mcp__mock_stdio__echo_ro");
        assert!(tools[0].read_only_hint);
        assert!(!tools[1].read_only_hint);

        let ok = session
            .call_tool("echo_ro", json!({ "msg": "hi" }))
            .await
            .expect("call echo_ro");
        assert!(!ok.is_error);
        assert_eq!(ok.content, "stdio ok");

        let err = session
            .call_tool("fail_tool", json!({}))
            .await
            .expect("call fail_tool");
        assert!(err.is_error);
        assert_eq!(err.content, "boom from mcp");

        session.close().await;
    }

    #[tokio::test]
    async fn rmcp_streamable_http_client_connects_lists_and_calls_tool_via_local_loopback() {
        let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
            return;
        };
        let addr = listener.local_addr().expect("local addr");

        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let raw = String::from_utf8_lossy(&buf[..n]);
                let body = raw.split("\r\n\r\n").nth(1).unwrap_or("");
                let resp_body = if body.contains("\"initialize\"") {
                    let id = serde_json::from_str::<Value>(body)
                        .ok()
                        .and_then(|v| v.get("id").cloned())
                        .unwrap_or(json!(0));
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "mock-http", "version": "1.0" }
                        }
                    })
                    .to_string()
                } else if body.contains("\"tools/list\"") {
                    let id = serde_json::from_str::<Value>(body)
                        .ok()
                        .and_then(|v| v.get("id").cloned())
                        .unwrap_or(json!(1));
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{
                                "name": "http_ping",
                                "description": "Ping over HTTP MCP",
                                "inputSchema": { "type": "object" },
                                "annotations": { "readOnlyHint": true }
                            }]
                        }
                    })
                    .to_string()
                } else if body.contains("\"tools/call\"") {
                    let id = serde_json::from_str::<Value>(body)
                        .ok()
                        .and_then(|v| v.get("id").cloned())
                        .unwrap_or(json!(2));
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": "http pong" }]
                        }
                    })
                    .to_string()
                } else {
                    let resp = "HTTP/1.1 202 Accepted\r\nMcp-Session-Id: sess-1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(resp.as_bytes()).await;
                    continue;
                };

                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let session = RmcpSession::connect_streamable_http(
            "mock_http",
            &format!("http://{addr}/mcp"),
            &BTreeMap::new(),
            Duration::from_secs(5),
        )
        .await
        .expect("connect_streamable_http");

        let tools = session.list_tools().await.expect("list_tools");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].qualified_name, "mcp__mock_http__http_ping");

        let out = session
            .call_tool("http_ping", json!({}))
            .await
            .expect("call_tool");
        assert!(!out.is_error);
        assert_eq!(out.content, "http pong");

        session.close().await;
        server.abort();
    }

    struct FlakyReconnectSession {
        fail_until: AtomicUsize,
        calls: AtomicUsize,
        reconnects: AtomicUsize,
    }

    #[async_trait]
    impl McpClientSession for FlakyReconnectSession {
        fn server_name(&self) -> &str {
            "flaky"
        }

        async fn list_tools(&self) -> Result<Vec<McpToolEntry>, String> {
            Ok(Vec::new())
        }

        async fn call_tool(
            &self,
            _tool_name: &str,
            _arguments: Value,
        ) -> Result<McpCallOutcome, String> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n < self.fail_until.load(Ordering::SeqCst) {
                Err("transport closed".to_owned())
            } else {
                Ok(McpCallOutcome {
                    content: "recovered".to_owned(),
                    is_error: false,
                })
            }
        }

        async fn reconnect(&self) -> Result<(), String> {
            self.reconnects.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn close(&self) {}
    }

    #[tokio::test]
    async fn mcp_reconnects_after_three_consecutive_terminal_errors() {
        let raw = std::sync::Arc::new(FlakyReconnectSession {
            fail_until: AtomicUsize::new(3),
            calls: AtomicUsize::new(0),
            reconnects: AtomicUsize::new(0),
        });
        let wrapped = ReconnectableSession::new(raw.clone());

        assert!(wrapped.call_tool("ping", json!({})).await.is_err());
        assert_eq!(raw.reconnects.load(Ordering::SeqCst), 0);
        assert!(wrapped.call_tool("ping", json!({})).await.is_err());
        assert_eq!(raw.reconnects.load(Ordering::SeqCst), 0);
        // 3rd consecutive error triggers reconnect and retries immediately
        let ok = wrapped
            .call_tool("ping", json!({}))
            .await
            .expect("reconnected and recovered on 3rd call");
        assert_eq!(raw.reconnects.load(Ordering::SeqCst), 1);
        assert_eq!(ok.content, "recovered");
        assert_eq!(wrapped.consecutive_errors(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn graceful_terminate_escalates_sigint_sigterm_sigkill() {
        // Spawn a process that traps SIGINT and SIGTERM so it requires SIGKILL escalation.
        let mut child = Command::new("sh")
            .args(["-c", "trap '' INT TERM; sleep 30"])
            .spawn()
            .expect("spawn trap child");
        let pid = child.id().expect("pid");

        graceful_terminate_pid(pid, Duration::from_millis(40), Duration::from_millis(40)).await;

        let status = tokio::time::timeout(Duration::from_secs(2), child.wait())
            .await
            .expect("wait timeout")
            .expect("wait status");
        assert!(!status.success(), "SIGKILL must terminate trapped child");
    }
}
