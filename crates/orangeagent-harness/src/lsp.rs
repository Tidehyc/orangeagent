use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use orangeagent_core::{AgentHook, HookDecision, HookEvent, HookPhase};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, Notify, oneshot};

const DEFAULT_LSP_TIMEOUT_MS: u64 = 300;
const DEFAULT_LSP_INIT_TIMEOUT_MS: u64 = 5_000;
const MAX_REPORTED_DIAGNOSTICS: usize = 20;

/// Single diagnostic reported by an LSP server via `textDocument/publishDiagnostics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    pub line: u32,
    pub character: u32,
    pub severity: String,
    pub message: String,
}

/// Configuration for one language server binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspServerSpec {
    pub language_id: String,
    pub command: String,
    pub args: Vec<String>,
    pub extensions: Vec<String>,
}

/// Configuration for [`LspManager`].
#[derive(Debug, Clone)]
pub struct LspConfig {
    pub workspace_root: PathBuf,
    pub timeout: Duration,
    pub init_timeout: Duration,
    pub servers: Vec<LspServerSpec>,
}

impl LspConfig {
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            timeout: Duration::from_millis(DEFAULT_LSP_TIMEOUT_MS),
            init_timeout: Duration::from_millis(DEFAULT_LSP_INIT_TIMEOUT_MS),
            servers: Vec::new(),
        }
    }

    /// Build a default config with common language servers (`rust-analyzer`, `typescript-language-server`, `pyright-langserver`, `gopls`).
    pub fn default_for_workspace(workspace_root: impl Into<PathBuf>) -> Self {
        Self::new(workspace_root)
            .with_server(LspServerSpec {
                language_id: "rust".to_string(),
                command: "rust-analyzer".to_string(),
                args: Vec::new(),
                extensions: vec!["rs".to_string()],
            })
            .with_server(LspServerSpec {
                language_id: "typescript".to_string(),
                command: "typescript-language-server".to_string(),
                args: vec!["--stdio".to_string()],
                extensions: vec![
                    "ts".to_string(),
                    "tsx".to_string(),
                    "js".to_string(),
                    "jsx".to_string(),
                ],
            })
            .with_server(LspServerSpec {
                language_id: "python".to_string(),
                command: "pyright-langserver".to_string(),
                args: vec!["--stdio".to_string()],
                extensions: vec!["py".to_string()],
            })
            .with_server(LspServerSpec {
                language_id: "go".to_string(),
                command: "gopls".to_string(),
                args: Vec::new(),
                extensions: vec!["go".to_string()],
            })
    }

    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    #[must_use]
    pub fn with_init_timeout(mut self, init_timeout: Duration) -> Self {
        self.init_timeout = init_timeout;
        self
    }

    #[must_use]
    pub fn with_server(mut self, spec: LspServerSpec) -> Self {
        self.servers.push(spec);
        self
    }
}

/// Abstract LSP client session so tests can inject deterministic mocks or real stdio servers.
#[async_trait]
pub trait LspClientSession: Send + Sync {
    async fn notify_file_changed(
        &self,
        path: &Path,
        language_id: &str,
        content: &str,
        timeout: Duration,
    ) -> Result<Vec<LspDiagnostic>, String>;
}

type PendingMap = HashMap<u64, oneshot::Sender<Value>>;
type DiagnosticsMap = HashMap<String, Vec<LspDiagnostic>>;
type NotifierMap = HashMap<String, Arc<Notify>>;

/// Stdio JSON-RPC 2.0 LSP client using `Content-Length` framing.
pub struct StdioLspClient {
    stdin: Arc<Mutex<ChildStdin>>,
    pending: Arc<Mutex<PendingMap>>,
    diagnostics: Arc<Mutex<DiagnosticsMap>>,
    diag_notifiers: Arc<Mutex<NotifierMap>>,
    next_id: AtomicU64,
    opened_uris: Mutex<HashSet<String>>,
    doc_version: AtomicU64,
    _child: Mutex<Child>,
}

impl StdioLspClient {
    /// Spawn a stdio language server and complete the `initialize` / `initialized` handshake.
    pub async fn spawn(
        command: &str,
        args: &[String],
        workspace_root: &Path,
        init_timeout: Duration,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .current_dir(workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn LSP `{command}`: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "LSP child stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "LSP child stdout unavailable".to_string())?;

        let pending = Arc::new(Mutex::new(HashMap::new()));
        let diagnostics = Arc::new(Mutex::new(HashMap::new()));
        let diag_notifiers = Arc::new(Mutex::new(HashMap::new()));

        spawn_reader_task(
            stdout,
            Arc::clone(&pending),
            Arc::clone(&diagnostics),
            Arc::clone(&diag_notifiers),
        );

        let client = Self {
            stdin: Arc::new(Mutex::new(stdin)),
            pending,
            diagnostics,
            diag_notifiers,
            next_id: AtomicU64::new(1),
            opened_uris: Mutex::new(HashSet::new()),
            doc_version: AtomicU64::new(1),
            _child: Mutex::new(child),
        };

        let root_uri = path_to_file_uri(workspace_root);
        let init_params = json!({
            "processId": std::process::id(),
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "publishDiagnostics": {}
                }
            }
        });
        let _ = client
            .send_request("initialize", init_params, init_timeout)
            .await?;
        client.send_notification("initialized", json!({})).await?;

        Ok(client)
    }

    async fn send_request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(err) = self.write_message(&payload).await {
            self.pending.lock().await.remove(&id);
            return Err(err);
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(_)) => Err(format!("LSP response channel closed for `{method}`")),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                Err(format!("LSP request `{method}` timed out"))
            }
        }
    }

    async fn send_notification(&self, method: &str, params: Value) -> Result<(), String> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.write_message(&payload).await
    }

    async fn write_message(&self, msg: &Value) -> Result<(), String> {
        let body = serde_json::to_vec(msg).map_err(|e| format!("JSON encode error: {e}"))?;
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        let mut stdin = self.stdin.lock().await;
        stdin
            .write_all(header.as_bytes())
            .await
            .map_err(|e| format!("LSP stdin header write error: {e}"))?;
        stdin
            .write_all(&body)
            .await
            .map_err(|e| format!("LSP stdin body write error: {e}"))?;
        stdin
            .flush()
            .await
            .map_err(|e| format!("LSP stdin flush error: {e}"))
    }
}

#[async_trait]
impl LspClientSession for StdioLspClient {
    async fn notify_file_changed(
        &self,
        path: &Path,
        language_id: &str,
        content: &str,
        timeout: Duration,
    ) -> Result<Vec<LspDiagnostic>, String> {
        let uri = path_to_file_uri(path);
        let version = self.doc_version.fetch_add(1, Ordering::Relaxed);
        // Clear stale diagnostics from prior edits so a timeout never returns outdated errors.
        self.diagnostics.lock().await.remove(&uri);
        let notify = {
            let mut map = self.diag_notifiers.lock().await;
            Arc::clone(
                map.entry(uri.clone())
                    .or_insert_with(|| Arc::new(Notify::new())),
            )
        };
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let is_open = {
            let mut opened = self.opened_uris.lock().await;
            !opened.insert(uri.clone())
        };

        if is_open {
            self.send_notification(
                "textDocument/didChange",
                json!({
                    "textDocument": {
                        "uri": uri,
                        "version": version,
                    },
                    "contentChanges": [{ "text": content }]
                }),
            )
            .await?;
        } else {
            self.send_notification(
                "textDocument/didOpen",
                json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": language_id,
                        "version": version,
                        "text": content,
                    }
                }),
            )
            .await?;
        }

        let _ = tokio::time::timeout(timeout, notified).await;
        let map = self.diagnostics.lock().await;
        Ok(map.get(&uri).cloned().unwrap_or_default())
    }
}

fn spawn_reader_task(
    stdout: tokio::process::ChildStdout,
    pending: Arc<Mutex<PendingMap>>,
    diagnostics: Arc<Mutex<DiagnosticsMap>>,
    diag_notifiers: Arc<Mutex<NotifierMap>>,
) {
    tokio::spawn(async move {
        let mut reader = BufReader::new(stdout);
        while let Some(msg) = read_lsp_message(&mut reader).await {
            if let Some(id) = msg.get("id").and_then(Value::as_u64) {
                if let Some(tx) = pending.lock().await.remove(&id) {
                    let _ = tx.send(msg);
                }
                continue;
            }
            if msg.get("method").and_then(Value::as_str) == Some("textDocument/publishDiagnostics")
                && let Some(params) = msg.get("params")
                && let Some(uri) = params.get("uri").and_then(Value::as_str)
            {
                let parsed = parse_publish_diagnostics(params);
                diagnostics.lock().await.insert(uri.to_string(), parsed);
                if let Some(notify) = diag_notifiers.lock().await.get(uri).cloned() {
                    notify.notify_waiters();
                }
            }
        }
    });
}

async fn read_lsp_message(reader: &mut BufReader<tokio::process::ChildStdout>) -> Option<Value> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line).await.ok()?;
        if bytes == 0 {
            return None;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':')
            && name.eq_ignore_ascii_case("Content-Length")
            && let Ok(len) = val.trim().parse::<usize>()
        {
            content_length = Some(len);
        }
    }

    let len = content_length?;
    let mut buf = vec![0_u8; len];
    reader.read_exact(&mut buf).await.ok()?;
    serde_json::from_slice(&buf).ok()
}

fn parse_publish_diagnostics(params: &Value) -> Vec<LspDiagnostic> {
    let Some(items) = params.get("diagnostics").and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .take(MAX_REPORTED_DIAGNOSTICS)
        .filter_map(|item| {
            let message = item.get("message").and_then(Value::as_str)?.to_string();
            let start = item.get("range").and_then(|r| r.get("start"));
            let line = start
                .and_then(|s| s.get("line"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let character = start
                .and_then(|s| s.get("character"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let severity = match item.get("severity").and_then(Value::as_u64) {
                Some(1) => "error",
                Some(2) => "warning",
                Some(3) => "info",
                Some(4) => "hint",
                _ => "diagnostic",
            }
            .to_string();
            Some(LspDiagnostic {
                line,
                character,
                severity,
                message,
            })
        })
        .collect()
}

fn path_to_file_uri(path: &Path) -> String {
    use std::fmt::Write as _;

    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let raw = abs.to_string_lossy();
    let mut encoded = String::with_capacity(7 + raw.len());
    encoded.push_str("file://");
    for byte in raw.as_bytes() {
        let is_unreserved =
            byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
        if is_unreserved {
            encoded.push(*byte as char);
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// Lazily spawns and caches LSP sessions per language, enforcing a strict timeout per check.
pub struct LspManager {
    config: LspConfig,
    sessions: Mutex<HashMap<String, Arc<dyn LspClientSession>>>,
}

impl LspManager {
    pub fn new(config: LspConfig) -> Self {
        Self {
            config,
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Pre-register an [`LspClientSession`] for a `language_id` (useful for testing or custom servers).
    pub async fn register_session(&self, language_id: &str, session: Arc<dyn LspClientSession>) {
        self.sessions
            .lock()
            .await
            .insert(language_id.to_string(), session);
    }

    /// Notify the matching language server (if any) of a modified file and collect diagnostics within `config.timeout`.
    pub async fn check_file(&self, path: &Path) -> Vec<LspDiagnostic> {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return Vec::new();
        };
        let Some(spec) = self
            .config
            .servers
            .iter()
            .find(|s| s.extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)))
            .cloned()
        else {
            return Vec::new();
        };

        let abs_path = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.config.workspace_root.join(path)
        };
        let Ok(content) = tokio::fs::read_to_string(&abs_path).await else {
            return Vec::new();
        };

        let Some(session) = self.get_or_spawn_session(&spec).await else {
            return Vec::new();
        };

        if let Ok(diags) = session
            .notify_file_changed(&abs_path, &spec.language_id, &content, self.config.timeout)
            .await
        {
            diags
        } else {
            // Evict broken session so the next file write can respawn a fresh server.
            self.sessions.lock().await.remove(&spec.language_id);
            Vec::new()
        }
    }

    async fn get_or_spawn_session(
        &self,
        spec: &LspServerSpec,
    ) -> Option<Arc<dyn LspClientSession>> {
        {
            let guard = self.sessions.lock().await;
            if let Some(existing) = guard.get(&spec.language_id) {
                return Some(Arc::clone(existing));
            }
        }

        let client = StdioLspClient::spawn(
            &spec.command,
            &spec.args,
            &self.config.workspace_root,
            self.config.init_timeout,
        )
        .await
        .ok()?;
        let session: Arc<dyn LspClientSession> = Arc::new(client);
        let mut guard = self.sessions.lock().await;
        let entry = guard
            .entry(spec.language_id.clone())
            .or_insert_with(|| Arc::clone(&session));
        Some(Arc::clone(entry))
    }
}

/// [`AgentHook`] that runs post-write LSP diagnostics on `AfterToolUse` for write/edit tools.
pub struct LspDiagnosticsHook {
    manager: Arc<LspManager>,
    write_tools: Vec<String>,
}

impl LspDiagnosticsHook {
    pub fn new(manager: Arc<LspManager>) -> Self {
        Self {
            manager,
            write_tools: vec![
                "write".to_string(),
                "edit".to_string(),
                "write_file".to_string(),
                "edit_file".to_string(),
                "patch_file".to_string(),
            ],
        }
    }

    fn is_write_tool(&self, name: &str) -> bool {
        self.write_tools.iter().any(|t| t == name)
    }

    fn extract_path(payload: &Value) -> Option<&str> {
        let args = payload.get("arguments")?;
        args.get("path")
            .or_else(|| args.get("file_path"))
            .or_else(|| args.get("target_file"))
            .and_then(Value::as_str)
    }
}

#[async_trait]
impl AgentHook for LspDiagnosticsHook {
    fn name(&self) -> &'static str {
        "lsp_diagnostics"
    }

    async fn on_event(&self, event: &HookEvent) -> HookDecision {
        if event.phase != HookPhase::AfterToolUse {
            return HookDecision::PassThrough;
        }
        let Some(tool_name) = event.tool_name.as_deref() else {
            return HookDecision::PassThrough;
        };
        if !self.is_write_tool(tool_name) {
            return HookDecision::PassThrough;
        }
        if event
            .payload
            .get("is_error")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return HookDecision::PassThrough;
        }
        let Some(path_str) = Self::extract_path(&event.payload) else {
            return HookDecision::PassThrough;
        };

        let diags = self.manager.check_file(Path::new(path_str)).await;
        if diags.is_empty() {
            return HookDecision::PassThrough;
        }

        let base_content = event
            .payload
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let formatted: Vec<String> = diags
            .iter()
            .map(|d| {
                format!(
                    "- {}:{}: [{}] {}",
                    d.line + 1,
                    d.character + 1,
                    d.severity,
                    d.message
                )
            })
            .collect();
        let updated = format!(
            "{base_content}\n\n<lsp_diagnostics path=\"{path_str}\">\n{}\n</lsp_diagnostics>",
            formatted.join("\n")
        );

        HookDecision::Modify(json!({ "content": updated }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct MockLsp;
    #[async_trait]
    impl LspClientSession for MockLsp {
        async fn notify_file_changed(
            &self,
            _path: &Path,
            _language_id: &str,
            _content: &str,
            _timeout: Duration,
        ) -> Result<Vec<LspDiagnostic>, String> {
            Ok(vec![LspDiagnostic {
                line: 0,
                character: 19,
                severity: "error".to_string(),
                message: "expected expression".to_string(),
            }])
        }
    }

    #[tokio::test]
    async fn lsp_diagnostics_hook_appends_diagnostics_on_write_after_tool_use() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file_path = dir.path().join("main.rs");
        tokio::fs::write(&file_path, "fn main() { let x = ; }\n")
            .await
            .expect("write file");

        let cfg = LspConfig::new(dir.path()).with_server(LspServerSpec {
            language_id: "rust".to_string(),
            command: "unused".to_string(),
            args: Vec::new(),
            extensions: vec!["rs".to_string()],
        });
        let manager = Arc::new(LspManager::new(cfg));
        manager.register_session("rust", Arc::new(MockLsp)).await;

        let hook = LspDiagnosticsHook::new(manager);
        let decision = hook
            .on_event(&HookEvent {
                phase: HookPhase::AfterToolUse,
                turn_id: "t1".to_string(),
                tool_name: Some("write".to_string()),
                payload: json!({
                    "call_id": "c1",
                    "arguments": { "path": "main.rs" },
                    "content": "wrote main.rs",
                    "is_error": false,
                }),
            })
            .await;

        match decision {
            HookDecision::Modify(val) => {
                let text = val["content"].as_str().expect("modified content");
                assert!(text.contains("wrote main.rs"));
                assert!(text.contains("<lsp_diagnostics path=\"main.rs\">"));
                assert!(text.contains("1:20: [error] expected expression"));
            }
            other => panic!("expected Modify, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn stdio_lsp_client_roundtrip_over_real_pipe_within_300ms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file_path = dir.path().join("demo.rs");
        tokio::fs::write(&file_path, "fn broken() {}\n")
            .await
            .expect("write demo.rs");

        // Minimal Python stdio LSP responder supporting initialize + didOpen -> publishDiagnostics.
        let script = r#"
import json, sys

def read_msg():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode('utf-8').rstrip('\r\n')
        if s == '':
            break
        if ':' in s:
            k, v = s.split(':', 1)
            headers[k.strip().lower()] = v.strip()
    n = int(headers.get('content-length', '0'))
    body = sys.stdin.buffer.read(n)
    return json.loads(body.decode('utf-8'))

def write_msg(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode('utf-8') + data)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get('method')
    if method == 'initialize':
        write_msg({'jsonrpc': '2.0', 'id': msg['id'], 'result': {'capabilities': {}}})
    elif method == 'textDocument/didOpen':
        uri = msg['params']['textDocument']['uri']
        write_msg({
            'jsonrpc': '2.0',
            'method': 'textDocument/publishDiagnostics',
            'params': {
                'uri': uri,
                'diagnostics': [{
                    'range': {'start': {'line': 0, 'character': 3}},
                    'severity': 2,
                    'message': 'unused fn'
                }]
            }
        })
"#;

        let args = vec!["-u".to_string(), "-c".to_string(), script.to_string()];
        // Warm up the child process with a generous init timeout so parallel test CPU load
        // does not flake cold-spawn, while still enforcing <=300ms on check_file itself.
        let client = StdioLspClient::spawn("python3", &args, dir.path(), Duration::from_secs(2))
            .await
            .expect("spawn stdio lsp");
        let cfg = LspConfig::new(dir.path())
            .with_timeout(Duration::from_millis(300))
            .with_server(LspServerSpec {
                language_id: "rust".to_string(),
                command: "python3".to_string(),
                args,
                extensions: vec!["rs".to_string()],
            });
        let manager = LspManager::new(cfg);
        manager.register_session("rust", Arc::new(client)).await;

        let diags = manager.check_file(Path::new("demo.rs")).await;
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].severity, "warning");
        assert_eq!(diags[0].message, "unused fn");
    }

    #[tokio::test]
    async fn slow_lsp_server_respects_timeout_and_returns_empty() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file_path = dir.path().join("slow.rs");
        tokio::fs::write(&file_path, "fn main() {}\n")
            .await
            .expect("write slow.rs");

        // Sleeps 2 seconds before replying to initialize, which must be cut off by 150ms timeout.
        let script = "import time; time.sleep(2)";
        let cfg = LspConfig::new(dir.path())
            .with_timeout(Duration::from_millis(150))
            .with_init_timeout(Duration::from_millis(150))
            .with_server(LspServerSpec {
                language_id: "rust".to_string(),
                command: "python3".to_string(),
                args: vec!["-c".to_string(), script.to_string()],
                extensions: vec!["rs".to_string()],
            });
        let manager = LspManager::new(cfg);

        let started = Instant::now();
        let diags = manager.check_file(Path::new("slow.rs")).await;
        assert_eq!(diags.len(), 0);
        assert!(started.elapsed() < Duration::from_millis(600));
    }
}
