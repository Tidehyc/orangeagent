use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use orangeagent_core::{AgentEvent, TurnOutcome};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex as AsyncMutex, broadcast, oneshot};
use tokio_util::sync::CancellationToken;

use crate::BusyPolicy;
use crate::transport::{
    ApprovalChoiceDto, ApprovalReply, CreateSessionRequest, DaemonBackend, DaemonEvent,
    PendingApprovalInfo, QuestionReply, SequencedEvent, SubmitTurnRequest,
};

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const JSONRPC_INTERNAL_ERROR: i64 = -32603;

/// Errors returned by [`serve_acp_stdio`].
#[derive(Debug, Error)]
pub enum AcpError {
    #[error("ACP stdio I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct JsonRpcError {
    code: i64,
    message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

impl JsonRpcError {
    fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

type PendingRequestsMap = HashMap<String, oneshot::Sender<Result<Value, JsonRpcError>>>;

struct AcpTransport<W> {
    writer: AsyncMutex<W>,
    pending_client_requests: Mutex<PendingRequestsMap>,
    active_prompts: Mutex<HashSet<String>>,
    next_outbound_id: AtomicI64,
}

impl<W> AcpTransport<W>
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    fn new(writer: W) -> Self {
        Self {
            writer: AsyncMutex::new(writer),
            pending_client_requests: Mutex::new(HashMap::new()),
            active_prompts: Mutex::new(HashSet::new()),
            next_outbound_id: AtomicI64::new(1),
        }
    }

    fn try_acquire_prompt(&self, session_id: &str) -> bool {
        self.active_prompts
            .lock()
            .expect("active prompts mutex poisoned")
            .insert(session_id.to_owned())
    }

    fn release_prompt(&self, session_id: &str) {
        self.active_prompts
            .lock()
            .expect("active prompts mutex poisoned")
            .remove(session_id);
    }

    fn close_pending_requests(&self) {
        self.pending_client_requests
            .lock()
            .expect("pending client requests mutex poisoned")
            .clear();
    }

    async fn send_line(&self, payload: &Value) -> std::io::Result<()> {
        let mut line = serde_json::to_string(payload)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        line.push('\n');
        let mut writer = self.writer.lock().await;
        writer.write_all(line.as_bytes()).await?;
        writer.flush().await
    }

    async fn send_result(&self, id: Value, result: Value) -> std::io::Result<()> {
        let resp = JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        };
        let value = serde_json::to_value(resp)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        self.send_line(&value).await
    }

    async fn send_error(&self, id: Value, error: JsonRpcError) -> std::io::Result<()> {
        let resp = JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(error),
        };
        let value = serde_json::to_value(resp)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        self.send_line(&value).await
    }

    async fn send_notification(&self, method: &str, params: Value) -> std::io::Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.send_line(&payload).await
    }

    async fn request_client(&self, method: &str, params: Value) -> Result<Value, JsonRpcError> {
        let id_num = self.next_outbound_id.fetch_add(1, Ordering::SeqCst);
        let id = Value::from(id_num);
        let key = id_key(&id);
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self
                .pending_client_requests
                .lock()
                .expect("pending client requests mutex poisoned");
            guard.insert(key.clone(), tx);
        }

        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if let Err(err) = self.send_line(&payload).await {
            let mut guard = self
                .pending_client_requests
                .lock()
                .expect("pending client requests mutex poisoned");
            guard.remove(&key);
            return Err(JsonRpcError::new(
                JSONRPC_INTERNAL_ERROR,
                format!("failed to send `{method}` request: {err}"),
            ));
        }

        rx.await.unwrap_or_else(|_| {
            Err(JsonRpcError::new(
                JSONRPC_INTERNAL_ERROR,
                format!("client disconnected before answering `{method}`"),
            ))
        })
    }

    fn resolve_client_response(&self, msg: &Value) {
        let Some(id) = msg.get("id") else {
            return;
        };
        let key = id_key(id);
        let sender = {
            let mut guard = self
                .pending_client_requests
                .lock()
                .expect("pending client requests mutex poisoned");
            guard.remove(&key)
        };
        let Some(sender) = sender else {
            return;
        };

        if let Some(err_val) = msg.get("error").filter(|v| !v.is_null()) {
            let parsed = serde_json::from_value::<JsonRpcError>(err_val.clone())
                .unwrap_or_else(|_| JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err_val.to_string()));
            let _ = sender.send(Err(parsed));
        } else {
            let result = msg.get("result").cloned().unwrap_or(Value::Null);
            let _ = sender.send(Ok(result));
        }
    }
}

fn id_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_else(|_| id.to_string())
}

/// Serve the Agent Client Protocol (ACP) newline-delimited JSON-RPC 2.0 loop
/// over arbitrary async `reader` and `writer` streams (e.g., stdio or `duplex`).
pub async fn serve_acp_stdio<R, W>(
    reader: R,
    writer: W,
    backend: Arc<dyn DaemonBackend>,
    cancel: CancellationToken,
) -> Result<(), AcpError>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let transport = Arc::new(AcpTransport::new(writer));
    let mut lines = BufReader::new(reader).lines();

    loop {
        let next_line = tokio::select! {
            () = cancel.cancelled() => break,
            res = lines.next_line() => res?,
        };

        let Some(line) = next_line else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(err) => {
                let _ = transport
                    .send_error(
                        Value::Null,
                        JsonRpcError::new(JSONRPC_PARSE_ERROR, format!("invalid JSON: {err}")),
                    )
                    .await;
                continue;
            }
        };

        if let Some(method) = msg.get("method").and_then(Value::as_str) {
            let id = msg.get("id").cloned().filter(|v| !v.is_null());
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            handle_inbound_method(
                method,
                id,
                params,
                Arc::clone(&backend),
                Arc::clone(&transport),
                cancel.clone(),
            )
            .await;
        } else if msg.get("id").is_some() {
            transport.resolve_client_response(&msg);
        } else {
            let _ = transport
                .send_error(
                    Value::Null,
                    JsonRpcError::new(
                        JSONRPC_INVALID_REQUEST,
                        "JSON-RPC message must contain `method` or `id`",
                    ),
                )
                .await;
        }
    }

    transport.close_pending_requests();
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn handle_inbound_method<W>(
    method: &str,
    id: Option<Value>,
    params: Value,
    backend: Arc<dyn DaemonBackend>,
    transport: Arc<AcpTransport<W>>,
    cancel: CancellationToken,
) where
    W: AsyncWrite + Unpin + Send + 'static,
{
    match method {
        "initialize" => {
            let result = json!({
                "protocolVersion": 1,
                "agentCapabilities": {
                    "loadSession": true,
                    "promptCapabilities": {
                        "embeddedContext": false,
                        "image": false,
                        "audio": false
                    }
                },
                "agentInfo": {
                    "name": "orangeagent",
                    "version": env!("CARGO_PKG_VERSION")
                }
            });
            if let Some(req_id) = id {
                let _ = transport.send_result(req_id, result).await;
            }
        }
        "session/new" => {
            let session_id = params
                .get("sessionId")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            match backend
                .create_session(CreateSessionRequest { session_id })
                .await
            {
                Ok(snapshot) => {
                    if let Some(req_id) = id {
                        let _ = transport
                            .send_result(req_id, json!({ "sessionId": snapshot.session_id }))
                            .await;
                    }
                }
                Err(err) => {
                    if let Some(req_id) = id {
                        let _ = transport
                            .send_error(
                                req_id,
                                JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.message),
                            )
                            .await;
                    }
                }
            }
        }
        "session/load" => {
            let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
                if let Some(req_id) = id {
                    let _ = transport
                        .send_error(
                            req_id,
                            JsonRpcError::new(JSONRPC_INVALID_PARAMS, "missing `sessionId`"),
                        )
                        .await;
                }
                return;
            };
            match backend.get_session(session_id).await {
                Ok(snapshot) => {
                    if let Some(req_id) = id {
                        let _ = transport
                            .send_result(req_id, json!({ "sessionId": snapshot.session_id }))
                            .await;
                    }
                }
                Err(err) => {
                    if let Some(req_id) = id {
                        let _ = transport
                            .send_error(
                                req_id,
                                JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.message),
                            )
                            .await;
                    }
                }
            }
        }
        "session/cancel" => {
            if let Some(session_id) = params.get("sessionId").and_then(Value::as_str) {
                let _ = backend.interrupt_turn(session_id).await;
            }
            if let Some(req_id) = id {
                let _ = transport.send_result(req_id, json!({ "ok": true })).await;
            }
        }
        "session/prompt" => {
            let Some(req_id) = id else {
                return;
            };
            let Some(session_id) = params
                .get("sessionId")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
            else {
                let _ = transport
                    .send_error(
                        req_id,
                        JsonRpcError::new(JSONRPC_INVALID_PARAMS, "missing `sessionId`"),
                    )
                    .await;
                return;
            };
            let Some(prompt_text) = extract_prompt_text(&params) else {
                let _ = transport
                    .send_error(
                        req_id,
                        JsonRpcError::new(JSONRPC_INVALID_PARAMS, "missing or empty `prompt`"),
                    )
                    .await;
                return;
            };

            if !transport.try_acquire_prompt(&session_id) {
                let _ = transport
                    .send_error(
                        req_id,
                        JsonRpcError::new(
                            JSONRPC_INVALID_REQUEST,
                            format!("session `{session_id}` already has an active prompt"),
                        ),
                    )
                    .await;
                return;
            }

            // Spawn prompt execution so the reader loop remains free to process
            // `session/cancel` and `session/request_permission` responses concurrently.
            tokio::spawn(async move {
                run_acp_prompt(req_id, session_id, prompt_text, backend, transport, cancel).await;
            });
        }
        other => {
            if let Some(req_id) = id {
                let _ = transport
                    .send_error(
                        req_id,
                        JsonRpcError::new(
                            JSONRPC_METHOD_NOT_FOUND,
                            format!("method not found: `{other}`"),
                        ),
                    )
                    .await;
            }
        }
    }
}

fn extract_prompt_text(params: &Value) -> Option<String> {
    let prompt = params.get("prompt")?;
    if let Some(raw) = prompt.as_str() {
        let trimmed = raw.trim();
        return (!trimmed.is_empty()).then(|| raw.to_owned());
    }
    if let Some(blocks) = prompt.as_array() {
        let parts: Vec<&str> = blocks
            .iter()
            .filter_map(|block| {
                let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
                if kind == "text" {
                    block.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect();
        let joined = parts.join("\n");
        return (!joined.trim().is_empty()).then_some(joined);
    }
    None
}

struct ActivePromptGuard<W: AsyncWrite + Unpin + Send + 'static> {
    transport: Arc<AcpTransport<W>>,
    session_id: String,
}

impl<W: AsyncWrite + Unpin + Send + 'static> Drop for ActivePromptGuard<W> {
    fn drop(&mut self) {
        self.transport.release_prompt(&self.session_id);
    }
}

async fn start_acp_prompt_turn(
    backend: &Arc<dyn DaemonBackend>,
    session_id: &str,
    prompt_text: String,
) -> Result<
    (
        u64,
        Vec<SequencedEvent>,
        broadcast::Receiver<SequencedEvent>,
    ),
    crate::transport::DaemonHttpError,
> {
    let snapshot = backend.get_session(session_id).await?;
    let (backlog, rx) = backend
        .subscribe_events(session_id, snapshot.last_seq)
        .await?;
    backend
        .submit_turn(
            session_id,
            SubmitTurnRequest {
                text: prompt_text,
                busy_policy: BusyPolicy::Append,
            },
        )
        .await?;
    Ok((snapshot.last_seq, backlog, rx))
}

async fn run_acp_prompt<W>(
    req_id: Value,
    session_id: String,
    prompt_text: String,
    backend: Arc<dyn DaemonBackend>,
    transport: Arc<AcpTransport<W>>,
    cancel: CancellationToken,
) where
    W: AsyncWrite + Unpin + Send + 'static,
{
    let _prompt_guard = ActivePromptGuard {
        transport: Arc::clone(&transport),
        session_id: session_id.clone(),
    };
    let (mut last_seen_seq, backlog, mut rx) =
        match start_acp_prompt_turn(&backend, &session_id, prompt_text).await {
            Ok(started) => started,
            Err(err) => {
                let _ = transport
                    .send_error(
                        req_id,
                        JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.message),
                    )
                    .await;
                return;
            }
        };
    if let Some(outcome) = drain_acp_events(
        &session_id,
        backlog,
        &mut last_seen_seq,
        &backend,
        &transport,
    )
    .await
    {
        finish_prompt(req_id, outcome, &transport).await;
        return;
    }

    loop {
        tokio::select! {
            () = cancel.cancelled() => {
                let _ = backend.interrupt_turn(&session_id).await;
                let _ = transport
                    .send_result(req_id, json!({ "stopReason": "cancelled" }))
                    .await;
                return;
            }
            recv = rx.recv() => {
                match recv {
                    Ok(ev) => {
                        if let Some(outcome) = drain_acp_events(
                            &session_id,
                            std::iter::once(ev),
                            &mut last_seen_seq,
                            &backend,
                            &transport,
                        )
                        .await
                        {
                            finish_prompt(req_id, outcome, &transport).await;
                            return;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        match backend.subscribe_events(&session_id, last_seen_seq).await {
                            Ok((missed, new_rx)) => {
                                rx = new_rx;
                                if let Some(outcome) = drain_acp_events(
                                    &session_id,
                                    missed,
                                    &mut last_seen_seq,
                                    &backend,
                                    &transport,
                                )
                                .await
                                {
                                    finish_prompt(req_id, outcome, &transport).await;
                                    return;
                                }
                            }
                            Err(err) => {
                                let _ = transport
                                    .send_error(
                                        req_id,
                                        JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.message),
                                    )
                                    .await;
                                return;
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        let _ = transport
                            .send_error(
                                req_id,
                                JsonRpcError::new(
                                    JSONRPC_INTERNAL_ERROR,
                                    "session event stream closed unexpectedly",
                                ),
                            )
                            .await;
                        return;
                    }
                }
            }
        }
    }
}

async fn drain_acp_events<W, I>(
    session_id: &str,
    events: I,
    last_seen_seq: &mut u64,
    backend: &Arc<dyn DaemonBackend>,
    transport: &Arc<AcpTransport<W>>,
) -> Option<PromptTerminal>
where
    W: AsyncWrite + Unpin + Send + 'static,
    I: IntoIterator<Item = SequencedEvent>,
{
    for ev in events {
        if ev.seq > *last_seen_seq {
            *last_seen_seq = ev.seq;
            if let Some(outcome) = forward_event_to_acp(session_id, ev, backend, transport).await {
                return Some(outcome);
            }
        }
    }
    None
}

enum PromptTerminal {
    Completed(TurnOutcome),
    Error(String),
}

async fn finish_prompt<W>(req_id: Value, terminal: PromptTerminal, transport: &AcpTransport<W>)
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    match terminal {
        PromptTerminal::Completed(outcome) => {
            let stop_reason = match outcome {
                TurnOutcome::Completed { .. } => "end_turn",
                TurnOutcome::Interrupted { .. } => "cancelled",
                TurnOutcome::Failed { .. } => "refusal",
            };
            let _ = transport
                .send_result(req_id, json!({ "stopReason": stop_reason }))
                .await;
        }
        PromptTerminal::Error(message) => {
            let _ = transport
                .send_error(req_id, JsonRpcError::new(JSONRPC_INTERNAL_ERROR, message))
                .await;
        }
    }
}

#[allow(clippy::too_many_lines)]
async fn forward_event_to_acp<W>(
    session_id: &str,
    seq_ev: SequencedEvent,
    backend: &Arc<dyn DaemonBackend>,
    transport: &Arc<AcpTransport<W>>,
) -> Option<PromptTerminal>
where
    W: AsyncWrite + Unpin + Send + 'static,
{
    match seq_ev.event {
        DaemonEvent::Agent { event } => match event {
            AgentEvent::TextDelta { text } => {
                let _ = transport
                    .send_notification(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {
                                    "type": "text",
                                    "text": text,
                                }
                            }
                        }),
                    )
                    .await;
            }
            AgentEvent::ThinkingDelta { text } => {
                let _ = transport
                    .send_notification(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": {
                                    "type": "text",
                                    "text": text,
                                }
                            }
                        }),
                    )
                    .await;
            }
            AgentEvent::ToolCallStarted {
                call_id,
                name,
                arguments,
            } => {
                let _ = transport
                    .send_notification(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "tool_call",
                                "toolCallId": call_id,
                                "title": name,
                                "status": "in_progress",
                                "rawInput": arguments,
                            }
                        }),
                    )
                    .await;
            }
            AgentEvent::ToolCallFinished {
                call_id,
                is_error,
                output_preview,
                ..
            } => {
                let status = if is_error { "failed" } else { "completed" };
                let _ = transport
                    .send_notification(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "tool_call_update",
                                "toolCallId": call_id,
                                "status": status,
                                "content": [{
                                    "type": "content",
                                    "content": {
                                        "type": "text",
                                        "text": output_preview,
                                    }
                                }]
                            }
                        }),
                    )
                    .await;
            }
            _ => {}
        },
        DaemonEvent::ApprovalRequested { approval } => {
            let backend = Arc::clone(backend);
            let transport = Arc::clone(transport);
            let session_id = session_id.to_owned();
            // Spawn permission negotiation so the event loop is not blocked if
            // another event or cancellation arrives concurrently.
            tokio::spawn(async move {
                negotiate_acp_permission(&session_id, approval, &backend, &transport).await;
            });
        }
        DaemonEvent::QuestionRequested { question } => {
            let _ = transport
                .send_notification(
                    "session/update",
                    json!({
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {
                                "type": "text",
                                "text": format!("\n[ask_user cancelled in non-interactive ACP mode: {}]\n", question.question),
                            }
                        }
                    }),
                )
                .await;
            let _ = backend
                .reply_question(
                    session_id,
                    question.id,
                    QuestionReply {
                        selected: Vec::new(),
                        custom_text: None,
                        cancelled: true,
                    },
                )
                .await;
        }
        DaemonEvent::TurnCompleted { outcome, .. } => {
            return Some(PromptTerminal::Completed(outcome));
        }
        DaemonEvent::SessionError { message } => {
            return Some(PromptTerminal::Error(message));
        }
        DaemonEvent::UserMessage { .. }
        | DaemonEvent::ApprovalResolved { .. }
        | DaemonEvent::QuestionResolved { .. } => {}
    }
    None
}

async fn negotiate_acp_permission<W>(
    session_id: &str,
    approval: PendingApprovalInfo,
    backend: &Arc<dyn DaemonBackend>,
    transport: &Arc<AcpTransport<W>>,
) where
    W: AsyncWrite + Unpin + Send + 'static,
{
    let params = json!({
        "sessionId": session_id,
        "toolCall": {
            "toolCallId": format!("approval-{}", approval.id),
            "title": approval.summary,
            "rawInput": {
                "category": approval.category,
                "rule_key": approval.rule_key,
                "detail": approval.detail,
            }
        },
        "options": [
            {
                "optionId": "allow_once",
                "name": "Allow once",
                "kind": "allow_once"
            },
            {
                "optionId": "allow_always",
                "name": "Allow for session",
                "kind": "allow_always"
            },
            {
                "optionId": "reject_once",
                "name": "Deny",
                "kind": "reject_once"
            }
        ]
    });

    let decision = match transport
        .request_client("session/request_permission", params)
        .await
    {
        Ok(result) => parse_permission_decision(&result, &approval.rule_key),
        Err(err) => ApprovalChoiceDto::Deny {
            reason: format!("ACP permission request failed: {}", err.message),
        },
    };

    let _ = backend
        .reply_approval(session_id, approval.id, ApprovalReply { decision })
        .await;
}

fn parse_permission_decision(result: &Value, rule_key: &str) -> ApprovalChoiceDto {
    let outcome = result.get("outcome").unwrap_or(result);
    let outcome_kind = outcome
        .get("outcome")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if outcome_kind == "cancelled" {
        return ApprovalChoiceDto::Deny {
            reason: "cancelled by ACP client".to_owned(),
        };
    }

    let option_id = outcome
        .get("optionId")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match option_id {
        "allow_once" => ApprovalChoiceDto::ApproveOnce,
        "allow_always" => ApprovalChoiceDto::ApproveForSession {
            rule_key: rule_key.to_owned(),
        },
        _ => ApprovalChoiceDto::Deny {
            reason: "denied by ACP client".to_owned(),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use orangeagent_ai::{Message, TokenUsage};
    use orangeagent_core::{AgentEvent, TurnOutcome};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::sync::broadcast;

    use super::*;
    use crate::transport::{
        DaemonHttpError, HealthResponse, PendingApprovalInfo, SessionEventHub, SessionSnapshot,
        SessionSummary, SubmitTurnResponse,
    };

    enum MockBehavior {
        StreamAndTool,
        RequireApproval,
        WaitForCancel,
    }

    struct MockSession {
        hub: Arc<SessionEventHub>,
        messages: Mutex<Vec<Message>>,
        cancel: Mutex<Option<CancellationToken>>,
    }

    struct AcpMockBackend {
        behavior: MockBehavior,
        sessions: Mutex<HashMap<String, Arc<MockSession>>>,
        approval_decisions: Mutex<Vec<ApprovalChoiceDto>>,
    }

    impl AcpMockBackend {
        fn new(behavior: MockBehavior) -> Self {
            Self {
                behavior,
                sessions: Mutex::new(HashMap::new()),
                approval_decisions: Mutex::new(Vec::new()),
            }
        }

        fn session(&self, id: &str) -> Result<Arc<MockSession>, DaemonHttpError> {
            self.sessions
                .lock()
                .expect("sessions lock")
                .get(id)
                .cloned()
                .ok_or_else(|| DaemonHttpError::not_found(format!("unknown session `{id}`")))
        }
    }

    #[async_trait]
    impl DaemonBackend for AcpMockBackend {
        async fn health(&self) -> HealthResponse {
            HealthResponse {
                status: "ok".to_owned(),
                pid: std::process::id(),
                active_sessions: self.sessions.lock().expect("lock").len(),
                user_in_flight: 0,
                system_in_flight: 0,
            }
        }

        async fn list_sessions(&self) -> Result<Vec<SessionSummary>, DaemonHttpError> {
            Ok(Vec::new())
        }

        async fn create_session(
            &self,
            req: CreateSessionRequest,
        ) -> Result<SessionSnapshot, DaemonHttpError> {
            let id = req.session_id.unwrap_or_else(|| "acp-sess-1".to_owned());
            {
                let mut guard = self.sessions.lock().expect("lock");
                guard.entry(id.clone()).or_insert_with(|| {
                    Arc::new(MockSession {
                        hub: Arc::new(SessionEventHub::new()),
                        messages: Mutex::new(Vec::new()),
                        cancel: Mutex::new(None),
                    })
                });
            }
            self.get_session(&id).await
        }

        async fn get_session(&self, session_id: &str) -> Result<SessionSnapshot, DaemonHttpError> {
            let sess = self.session(session_id)?;
            let (status, last_seq, pending_approvals, pending_questions) =
                sess.hub.state_snapshot();
            let messages = sess.messages.lock().expect("msg lock").clone();
            Ok(SessionSnapshot {
                session_id: session_id.to_owned(),
                workspace_root: "/tmp/ws".to_owned(),
                model: "mock-model".to_owned(),
                active_leaf_id: None,
                status,
                last_seq,
                messages,
                usage: TokenUsage::default(),
                pending_approvals,
                pending_questions,
            })
        }

        async fn subscribe_events(
            &self,
            session_id: &str,
            after_seq: u64,
        ) -> Result<(Vec<SequencedEvent>, broadcast::Receiver<SequencedEvent>), DaemonHttpError>
        {
            let sess = self.session(session_id)?;
            Ok(sess.hub.subscribe_from(after_seq))
        }

        async fn submit_turn(
            &self,
            session_id: &str,
            _req: SubmitTurnRequest,
        ) -> Result<SubmitTurnResponse, DaemonHttpError> {
            let sess = self.session(session_id)?;
            let token = CancellationToken::new();
            *sess.cancel.lock().expect("cancel lock") = Some(token.clone());

            match self.behavior {
                MockBehavior::StreamAndTool => {
                    tokio::spawn(async move {
                        sess.hub.publish(DaemonEvent::Agent {
                            event: AgentEvent::ThinkingDelta {
                                text: "checking...".to_owned(),
                            },
                        });
                        sess.hub.publish(DaemonEvent::Agent {
                            event: AgentEvent::ToolCallStarted {
                                call_id: "c1".to_owned(),
                                name: "read".to_owned(),
                                arguments: json!({ "path": "README.md" }),
                            },
                        });
                        sess.hub.publish(DaemonEvent::Agent {
                            event: AgentEvent::ToolCallFinished {
                                call_id: "c1".to_owned(),
                                name: "read".to_owned(),
                                is_error: false,
                                output_preview: "ok".to_owned(),
                            },
                        });
                        sess.hub.publish(DaemonEvent::Agent {
                            event: AgentEvent::TextDelta {
                                text: "Done!".to_owned(),
                            },
                        });
                        sess.hub.publish(DaemonEvent::TurnCompleted {
                            turn_id: "t1".to_owned(),
                            outcome: TurnOutcome::Completed {
                                final_text: "Done!".to_owned(),
                                iterations: 1,
                                total_usage: TokenUsage::default(),
                            },
                            active_leaf_id: None,
                        });
                    });
                }
                MockBehavior::RequireApproval => {
                    tokio::spawn(async move {
                        let rx = sess.hub.register_approval(PendingApprovalInfo {
                            id: 7,
                            session_id: "acp-sess-1".to_owned(),
                            category: "DestructiveCommand".to_owned(),
                            rule_key: "bash:rm".to_owned(),
                            summary: "bash: rm -rf tmp".to_owned(),
                            detail: "rm -rf tmp".to_owned(),
                        });
                        let _ = rx.await;
                        sess.hub.publish(DaemonEvent::TurnCompleted {
                            turn_id: "t1".to_owned(),
                            outcome: TurnOutcome::Completed {
                                final_text: "finished".to_owned(),
                                iterations: 1,
                                total_usage: TokenUsage::default(),
                            },
                            active_leaf_id: None,
                        });
                    });
                }
                MockBehavior::WaitForCancel => {
                    tokio::spawn(async move {
                        token.cancelled().await;
                        sess.hub.publish(DaemonEvent::TurnCompleted {
                            turn_id: "t1".to_owned(),
                            outcome: TurnOutcome::Interrupted {
                                reason: "cancelled".to_owned(),
                                iterations: 1,
                                total_usage: TokenUsage::default(),
                            },
                            active_leaf_id: None,
                        });
                    });
                }
            }

            Ok(SubmitTurnResponse {
                session_id: session_id.to_owned(),
                accepted: true,
            })
        }

        async fn interrupt_turn(&self, session_id: &str) -> Result<(), DaemonHttpError> {
            let sess = self.session(session_id)?;
            if let Some(token) = sess.cancel.lock().expect("cancel lock").clone() {
                token.cancel();
            }
            Ok(())
        }

        async fn reply_approval(
            &self,
            session_id: &str,
            approval_id: u64,
            reply: ApprovalReply,
        ) -> Result<(), DaemonHttpError> {
            self.approval_decisions
                .lock()
                .expect("decisions lock")
                .push(reply.decision.clone());
            let sess = self.session(session_id)?;
            sess.hub.resolve_approval(approval_id, reply)
        }

        async fn reply_question(
            &self,
            session_id: &str,
            question_id: u64,
            reply: QuestionReply,
        ) -> Result<(), DaemonHttpError> {
            let sess = self.session(session_id)?;
            sess.hub.resolve_question(question_id, reply)
        }
    }

    async fn send_rpc(writer: &mut tokio::io::DuplexStream, payload: Value) {
        let line = format!("{payload}\n");
        writer.write_all(line.as_bytes()).await.expect("write rpc");
        writer.flush().await.expect("flush rpc");
    }

    async fn read_rpc(lines: &mut tokio::io::Lines<BufReader<tokio::io::DuplexStream>>) -> Value {
        let line = lines
            .next_line()
            .await
            .expect("read rpc")
            .expect("expected rpc line");
        serde_json::from_str(&line).expect("parse rpc json")
    }

    #[tokio::test]
    async fn acp_initialize_new_prompt_streaming_and_tool_updates() {
        let (client_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let (server_tx, client_rx) = tokio::io::duplex(64 * 1024);
        let backend = Arc::new(AcpMockBackend::new(MockBehavior::StreamAndTool));
        let cancel = CancellationToken::new();

        let server_task = tokio::spawn(serve_acp_stdio(
            server_rx,
            server_tx,
            backend,
            cancel.clone(),
        ));

        let mut writer = client_tx;
        let mut lines = BufReader::new(client_rx).lines();

        send_rpc(&mut writer, json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": 1 } })).await;
        let init_resp = read_rpc(&mut lines).await;
        assert_eq!(init_resp["id"], 1);
        assert_eq!(init_resp["result"]["protocolVersion"], 1);

        send_rpc(
            &mut writer,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }),
        )
        .await;
        let new_resp = read_rpc(&mut lines).await;
        assert_eq!(new_resp["result"]["sessionId"], "acp-sess-1");

        send_rpc(
            &mut writer,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": "acp-sess-1",
                    "prompt": [{ "type": "text", "text": "read README" }]
                }
            }),
        )
        .await;

        let u1 = read_rpc(&mut lines).await;
        assert_eq!(
            u1["params"]["update"]["sessionUpdate"],
            "agent_thought_chunk"
        );
        let u2 = read_rpc(&mut lines).await;
        assert_eq!(u2["params"]["update"]["sessionUpdate"], "tool_call");
        let u3 = read_rpc(&mut lines).await;
        assert_eq!(u3["params"]["update"]["sessionUpdate"], "tool_call_update");
        assert_eq!(u3["params"]["update"]["status"], "completed");
        let u4 = read_rpc(&mut lines).await;
        assert_eq!(
            u4["params"]["update"]["sessionUpdate"],
            "agent_message_chunk"
        );
        let prompt_resp = read_rpc(&mut lines).await;
        assert_eq!(prompt_resp["id"], 3);
        assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");

        cancel.cancel();
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn acp_bidirectional_permission_request_allow_and_deny() {
        let (client_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let (server_tx, client_rx) = tokio::io::duplex(64 * 1024);
        let backend = Arc::new(AcpMockBackend::new(MockBehavior::RequireApproval));
        let cancel = CancellationToken::new();

        let server_task = tokio::spawn(serve_acp_stdio(
            server_rx,
            server_tx,
            backend.clone(),
            cancel.clone(),
        ));

        let mut writer = client_tx;
        let mut lines = BufReader::new(client_rx).lines();

        send_rpc(
            &mut writer,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {} }),
        )
        .await;
        let _ = read_rpc(&mut lines).await;

        send_rpc(
            &mut writer,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/prompt",
                "params": {
                    "sessionId": "acp-sess-1",
                    "prompt": [{ "type": "text", "text": "run rm" }]
                }
            }),
        )
        .await;

        let perm_req = read_rpc(&mut lines).await;
        assert_eq!(perm_req["method"], "session/request_permission");
        let perm_id = perm_req["id"].clone();

        send_rpc(
            &mut writer,
            json!({
                "jsonrpc": "2.0",
                "id": perm_id,
                "result": {
                    "outcome": {
                        "outcome": "selected",
                        "optionId": "allow_always"
                    }
                }
            }),
        )
        .await;

        let prompt_resp = read_rpc(&mut lines).await;
        assert_eq!(prompt_resp["id"], 2);
        assert_eq!(prompt_resp["result"]["stopReason"], "end_turn");

        {
            let decisions = backend.approval_decisions.lock().expect("decisions lock");
            assert_eq!(
                decisions.as_slice(),
                &[ApprovalChoiceDto::ApproveForSession {
                    rule_key: "bash:rm".to_owned(),
                }]
            );
        }

        cancel.cancel();
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn acp_session_cancel_interrupts_active_turn() {
        let (client_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let (server_tx, client_rx) = tokio::io::duplex(64 * 1024);
        let backend = Arc::new(AcpMockBackend::new(MockBehavior::WaitForCancel));
        let cancel = CancellationToken::new();

        let server_task = tokio::spawn(serve_acp_stdio(
            server_rx,
            server_tx,
            backend,
            cancel.clone(),
        ));

        let mut writer = client_tx;
        let mut lines = BufReader::new(client_rx).lines();

        send_rpc(
            &mut writer,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {} }),
        )
        .await;
        let _ = read_rpc(&mut lines).await;

        send_rpc(
            &mut writer,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/prompt",
                "params": {
                    "sessionId": "acp-sess-1",
                    "prompt": "hang"
                }
            }),
        )
        .await;

        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        send_rpc(
            &mut writer,
            json!({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": { "sessionId": "acp-sess-1" }
            }),
        )
        .await;

        let prompt_resp = read_rpc(&mut lines).await;
        assert_eq!(prompt_resp["id"], 2);
        assert_eq!(prompt_resp["result"]["stopReason"], "cancelled");

        cancel.cancel();
        let _ = server_task.await;
    }
}
