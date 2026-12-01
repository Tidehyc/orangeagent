use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::{HeaderName, HeaderValue};
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ResourceContents};
use rmcp::service::{Peer, RoleClient, RunningService, ServiceExt as _};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use serde_json::Value;
use tokio::process::Command;
use tokio::sync::Mutex;

use crate::hooks::expand_env_vars_with;
use crate::mcp::bm25::McpToolEntry;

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

    async fn close(&self);
}

/// Production MCP client session backed by the official `rmcp` SDK.
pub struct RmcpSession {
    server_name: String,
    timeout: Duration,
    peer: Peer<RoleClient>,
    running: Mutex<Option<RunningService<RoleClient, ()>>>,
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
        let mut cmd = Command::new(command);
        cmd.args(args).current_dir(cwd).kill_on_drop(true);
        for (k, raw_v) in env {
            let expanded = expand_env_vars_with(raw_v, |key| std::env::var(key).ok());
            cmd.env(k, expanded);
        }

        let transport = TokioChildProcess::new(cmd).map_err(|err| {
            format!("failed to spawn stdio MCP server `{server_name}` (`{command}`): {err}")
        })?;
        let service = tokio::time::timeout(timeout, ().serve(transport))
            .await
            .map_err(|_| {
                format!(
                    "MCP stdio server `{server_name}` handshake timed out after {}ms",
                    timeout.as_millis()
                )
            })?
            .map_err(|err| format!("MCP stdio server `{server_name}` handshake failed: {err}"))?;

        let peer = service.peer().clone();
        Ok(Self {
            server_name,
            timeout,
            peer,
            running: Mutex::new(Some(service)),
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
        let mut config = StreamableHttpClientTransportConfig::with_uri(url);

        if !headers.is_empty() {
            let mut parsed_headers = HashMap::with_capacity(headers.len());
            for (k, raw_v) in headers {
                let expanded = expand_env_vars_with(raw_v, |key| std::env::var(key).ok());
                let name = HeaderName::from_bytes(k.as_bytes()).map_err(|err| {
                    format!("invalid MCP HTTP header name `{k}` for `{server_name}`: {err}")
                })?;
                let value = HeaderValue::from_str(&expanded).map_err(|err| {
                    format!("invalid MCP HTTP header value `{k}` for `{server_name}`: {err}")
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
            .map_err(|err| format!("MCP HTTP server `{server_name}` handshake failed: {err}"))?;

        let peer = service.peer().clone();
        Ok(Self {
            server_name,
            timeout,
            peer,
            running: Mutex::new(Some(service)),
        })
    }
}

#[async_trait]
impl McpClientSession for RmcpSession {
    fn server_name(&self) -> &str {
        &self.server_name
    }

    async fn list_tools(&self) -> Result<Vec<McpToolEntry>, String> {
        let tools = tokio::time::timeout(self.timeout, self.peer.list_all_tools())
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

        let res = tokio::time::timeout(self.timeout, self.peer.call_tool(params))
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

    async fn close(&self) {
        let service = self.running.lock().await.take();
        if let Some(svc) = service {
            let _ = tokio::time::timeout(Duration::from_secs(2), svc.cancel()).await;
        }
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
}
