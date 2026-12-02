use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use orangeagent_ai::{Message, TokenUsage};
use orangeagent_core::{AgentEvent, TurnOutcome};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream, UnixListener, UnixStream};
use tokio::sync::{broadcast, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::{BusyPolicy, ProcessFileLock, SpineError};

const MAX_EVENT_HISTORY: usize = 512;
const BROADCAST_CAPACITY: usize = 256;
const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Health status payload returned by `GET /v1/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub pid: u32,
    pub active_sessions: usize,
    pub user_in_flight: usize,
    pub system_in_flight: usize,
}

/// High-level execution state of a daemon-managed session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SessionStatus {
    #[default]
    Idle,
    Running {
        turn_id: String,
    },
    WaitingApproval {
        approval_id: u64,
    },
    WaitingQuestion {
        question_id: u64,
    },
}

/// Serializable summary of an interactive approval request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingApprovalInfo {
    pub id: u64,
    pub session_id: String,
    pub category: String,
    pub rule_key: String,
    pub summary: String,
    pub detail: String,
}

/// Three-state approval decision sent by an attached client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "choice", rename_all = "snake_case")]
pub enum ApprovalChoiceDto {
    ApproveOnce,
    ApproveForSession { rule_key: String },
    Deny { reason: String },
}

/// Request body for `POST /v1/sessions/{id}/approvals/{approval_id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalReply {
    #[serde(flatten)]
    pub decision: ApprovalChoiceDto,
}

/// Option displayed inside an interactive `ask_user` prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionOptionDto {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Serializable summary of a pending `ask_user` prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingQuestionInfo {
    pub id: u64,
    pub turn_id: String,
    pub call_id: String,
    pub question: String,
    #[serde(default)]
    pub options: Vec<QuestionOptionDto>,
    #[serde(default)]
    pub multi_select: bool,
    #[serde(default)]
    pub allow_custom_input: bool,
}

/// Request body for `POST /v1/sessions/{id}/questions/{question_id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionReply {
    #[serde(default)]
    pub selected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_text: Option<String>,
    #[serde(default)]
    pub cancelled: bool,
}

/// Compact session listing entry returned by `GET /v1/sessions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub workspace_root: String,
    pub model: String,
    pub status: SessionStatus,
    pub last_seq: u64,
    pub message_count: usize,
}

/// Full point-in-time session snapshot returned by `GET /v1/sessions/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub session_id: String,
    pub workspace_root: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_leaf_id: Option<String>,
    pub status: SessionStatus,
    pub last_seq: u64,
    pub messages: Vec<Message>,
    pub usage: TokenUsage,
    #[serde(default)]
    pub pending_approvals: Vec<PendingApprovalInfo>,
    #[serde(default)]
    pub pending_questions: Vec<PendingQuestionInfo>,
}

/// Monotonically ordered event envelope streamed over SSE.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequencedEvent {
    pub seq: u64,
    pub event: DaemonEvent,
}

/// Session lifecycle and runtime events broadcast to all attached observers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DaemonEvent {
    UserMessage {
        turn_id: String,
        text: String,
    },
    Agent {
        event: AgentEvent,
    },
    ApprovalRequested {
        approval: PendingApprovalInfo,
    },
    ApprovalResolved {
        approval_id: u64,
        choice: String,
    },
    QuestionRequested {
        question: PendingQuestionInfo,
    },
    QuestionResolved {
        question_id: u64,
        cancelled: bool,
    },
    TurnCompleted {
        turn_id: String,
        outcome: TurnOutcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_leaf_id: Option<String>,
    },
    SessionError {
        message: String,
    },
}

/// Request body for `POST /v1/sessions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CreateSessionRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
}

/// Request body for `POST /v1/sessions/{id}/turns`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitTurnRequest {
    pub text: String,
    #[serde(default)]
    pub busy_policy: BusyPolicy,
}

/// Response body for `POST /v1/sessions/{id}/turns`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitTurnResponse {
    pub session_id: String,
    pub accepted: bool,
}

/// Structured HTTP error returned by [`DaemonBackend`] implementations.
#[derive(Debug, Clone, Error)]
#[error("HTTP {status}: {message}")]
pub struct DaemonHttpError {
    pub status: u16,
    pub message: String,
}

impl DaemonHttpError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: message.into(),
        }
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: 409,
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }
}

struct PendingApprovalEntry {
    info: PendingApprovalInfo,
    responder: oneshot::Sender<ApprovalReply>,
}

struct PendingQuestionEntry {
    info: PendingQuestionInfo,
    responder: oneshot::Sender<QuestionReply>,
}

struct HubInner {
    next_seq: u64,
    history: VecDeque<SequencedEvent>,
    status: SessionStatus,
    active_turn_id: Option<String>,
    pending_approvals: HashMap<u64, PendingApprovalEntry>,
    pending_questions: HashMap<u64, PendingQuestionEntry>,
}

/// Per-session thread-safe event hub guaranteeing ordered SSE delivery and
/// atomic single-winner resolution of approvals and questions.
pub struct SessionEventHub {
    inner: Mutex<HubInner>,
    broadcast: broadcast::Sender<SequencedEvent>,
}

impl SessionEventHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            inner: Mutex::new(HubInner {
                next_seq: 1,
                history: VecDeque::with_capacity(MAX_EVENT_HISTORY),
                status: SessionStatus::Idle,
                active_turn_id: None,
                pending_approvals: HashMap::new(),
                pending_questions: HashMap::new(),
            }),
            broadcast: tx,
        }
    }

    /// Publish an event with a monotonic `seq`, updating session status and
    /// notifying all live SSE subscribers.
    pub fn publish(&self, event: DaemonEvent) -> SequencedEvent {
        let mut guard = self.inner.lock().expect("session hub mutex poisoned");
        let seq = guard.next_seq;
        guard.next_seq = guard.next_seq.saturating_add(1);

        match &event {
            DaemonEvent::UserMessage { turn_id, .. }
            | DaemonEvent::Agent {
                event: AgentEvent::TurnStarted { turn_id },
            } => {
                guard.active_turn_id = Some(turn_id.clone());
                guard.status = SessionStatus::Running {
                    turn_id: turn_id.clone(),
                };
            }
            DaemonEvent::TurnCompleted { .. } | DaemonEvent::SessionError { .. } => {
                guard.active_turn_id = None;
                guard.status = SessionStatus::Idle;
            }
            _ => {}
        }

        let item = SequencedEvent { seq, event };
        if guard.history.len() >= MAX_EVENT_HISTORY {
            guard.history.pop_front();
        }
        guard.history.push_back(item.clone());
        // Send while holding the lock so `subscribe_from` cannot observe
        // a state between history push and broadcast send.
        let _ = self.broadcast.send(item.clone());
        item
    }

    /// Atomically collect missed history (`seq > after_seq`) and subscribe to
    /// future live events without gaps or duplicates.
    pub fn subscribe_from(
        &self,
        after_seq: u64,
    ) -> (Vec<SequencedEvent>, broadcast::Receiver<SequencedEvent>) {
        let guard = self.inner.lock().expect("session hub mutex poisoned");
        let backlog = guard
            .history
            .iter()
            .filter(|ev| ev.seq > after_seq)
            .cloned()
            .collect();
        let rx = self.broadcast.subscribe();
        (backlog, rx)
    }

    /// Snapshot current status, `last_seq`, and any unresolved interactive prompts.
    pub fn state_snapshot(
        &self,
    ) -> (
        SessionStatus,
        u64,
        Vec<PendingApprovalInfo>,
        Vec<PendingQuestionInfo>,
    ) {
        let guard = self.inner.lock().expect("session hub mutex poisoned");
        let last_seq = guard.next_seq.saturating_sub(1);
        let mut approvals: Vec<PendingApprovalInfo> = guard
            .pending_approvals
            .values()
            .map(|entry| entry.info.clone())
            .collect();
        approvals.sort_by_key(|item| item.id);
        let mut questions: Vec<PendingQuestionInfo> = guard
            .pending_questions
            .values()
            .map(|entry| entry.info.clone())
            .collect();
        questions.sort_by_key(|item| item.id);
        (guard.status.clone(), last_seq, approvals, questions)
    }

    /// Register a pending approval and broadcast `ApprovalRequested` to all observers.
    pub fn register_approval(&self, info: PendingApprovalInfo) -> oneshot::Receiver<ApprovalReply> {
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.inner.lock().expect("session hub mutex poisoned");
            guard.status = SessionStatus::WaitingApproval {
                approval_id: info.id,
            };
            guard.pending_approvals.insert(
                info.id,
                PendingApprovalEntry {
                    info: info.clone(),
                    responder: tx,
                },
            );
        }
        self.publish(DaemonEvent::ApprovalRequested { approval: info });
        rx
    }

    /// Atomically resolve a pending approval; only the first caller succeeds.
    pub fn resolve_approval(
        &self,
        approval_id: u64,
        reply: ApprovalReply,
    ) -> Result<(), DaemonHttpError> {
        let entry = {
            let mut guard = self.inner.lock().expect("session hub mutex poisoned");
            let entry = guard
                .pending_approvals
                .remove(&approval_id)
                .ok_or_else(|| {
                    DaemonHttpError::conflict(format!(
                        "approval `{approval_id}` is already resolved or does not exist"
                    ))
                })?;
            if matches!(
                guard.status,
                SessionStatus::WaitingApproval { approval_id: id } if id == approval_id
            ) {
                guard.status = match &guard.active_turn_id {
                    Some(turn_id) => SessionStatus::Running {
                        turn_id: turn_id.clone(),
                    },
                    None => SessionStatus::Idle,
                };
            }
            entry
        };

        let choice_label = match &reply.decision {
            ApprovalChoiceDto::ApproveOnce => "approve_once".to_owned(),
            ApprovalChoiceDto::ApproveForSession { .. } => "approve_for_session".to_owned(),
            ApprovalChoiceDto::Deny { .. } => "deny".to_owned(),
        };

        if entry.responder.send(reply).is_err() {
            return Err(DaemonHttpError::conflict(format!(
                "approval `{approval_id}` waiter was already cancelled"
            )));
        }
        self.publish(DaemonEvent::ApprovalResolved {
            approval_id,
            choice: choice_label,
        });
        Ok(())
    }

    /// Register a pending `ask_user` question and broadcast `QuestionRequested`.
    pub fn register_question(&self, info: PendingQuestionInfo) -> oneshot::Receiver<QuestionReply> {
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.inner.lock().expect("session hub mutex poisoned");
            guard.status = SessionStatus::WaitingQuestion {
                question_id: info.id,
            };
            guard.pending_questions.insert(
                info.id,
                PendingQuestionEntry {
                    info: info.clone(),
                    responder: tx,
                },
            );
        }
        self.publish(DaemonEvent::QuestionRequested { question: info });
        rx
    }

    /// Atomically resolve a pending `ask_user` question; only the first caller succeeds.
    pub fn resolve_question(
        &self,
        question_id: u64,
        reply: QuestionReply,
    ) -> Result<(), DaemonHttpError> {
        let entry = {
            let mut guard = self.inner.lock().expect("session hub mutex poisoned");
            let entry = guard
                .pending_questions
                .remove(&question_id)
                .ok_or_else(|| {
                    DaemonHttpError::conflict(format!(
                        "question `{question_id}` is already resolved or does not exist"
                    ))
                })?;
            if matches!(
                guard.status,
                SessionStatus::WaitingQuestion { question_id: id } if id == question_id
            ) {
                guard.status = match &guard.active_turn_id {
                    Some(turn_id) => SessionStatus::Running {
                        turn_id: turn_id.clone(),
                    },
                    None => SessionStatus::Idle,
                };
            }
            entry
        };

        let cancelled = reply.cancelled;
        if entry.responder.send(reply).is_err() {
            return Err(DaemonHttpError::conflict(format!(
                "question `{question_id}` waiter was already cancelled"
            )));
        }
        self.publish(DaemonEvent::QuestionResolved {
            question_id,
            cancelled,
        });
        Ok(())
    }
}

impl Default for SessionEventHub {
    fn default() -> Self {
        Self::new()
    }
}

/// Backend contract served by [`DaemonServer`].
#[async_trait]
pub trait DaemonBackend: Send + Sync + 'static {
    async fn health(&self) -> HealthResponse;
    async fn list_sessions(&self) -> Result<Vec<SessionSummary>, DaemonHttpError>;
    async fn create_session(
        &self,
        req: CreateSessionRequest,
    ) -> Result<SessionSnapshot, DaemonHttpError>;
    async fn get_session(&self, session_id: &str) -> Result<SessionSnapshot, DaemonHttpError>;
    async fn subscribe_events(
        &self,
        session_id: &str,
        after_seq: u64,
    ) -> Result<(Vec<SequencedEvent>, broadcast::Receiver<SequencedEvent>), DaemonHttpError>;
    async fn submit_turn(
        &self,
        session_id: &str,
        req: SubmitTurnRequest,
    ) -> Result<SubmitTurnResponse, DaemonHttpError>;
    async fn interrupt_turn(&self, session_id: &str) -> Result<(), DaemonHttpError>;
    async fn reply_approval(
        &self,
        session_id: &str,
        approval_id: u64,
        reply: ApprovalReply,
    ) -> Result<(), DaemonHttpError>;
    async fn reply_question(
        &self,
        session_id: &str,
        question_id: u64,
        reply: QuestionReply,
    ) -> Result<(), DaemonHttpError>;
}

/// Listener configuration for [`DaemonServer`].
#[derive(Debug, Clone, Default)]
pub struct DaemonConfig {
    pub socket_path: Option<PathBuf>,
    pub tcp_addr: Option<SocketAddr>,
    pub lock_path: Option<PathBuf>,
}

/// Errors emitted while starting or running [`DaemonServer`].
#[derive(Debug, Error)]
pub enum DaemonServerError {
    #[error("daemon requires at least one listener (`socket_path` or `tcp_addr`)")]
    NoListenerConfigured,
    #[error("another daemon instance already holds lock `{0}`")]
    AlreadyRunning(PathBuf),
    #[error("failed to acquire daemon lock `{path}`: {message}")]
    Lock { path: PathBuf, message: String },
    #[error("daemon I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Running handle returned by [`DaemonServer::start`].
pub struct DaemonServerHandle {
    socket_path: Option<PathBuf>,
    tcp_addr: Option<SocketAddr>,
    shutdown: CancellationToken,
    tasks: Vec<JoinHandle<()>>,
    _lock_lease: Option<ProcessFileLock>,
}

impl DaemonServerHandle {
    pub fn socket_path(&self) -> Option<&Path> {
        self.socket_path.as_deref()
    }

    pub fn tcp_addr(&self) -> Option<SocketAddr> {
        self.tcp_addr
    }

    pub fn shutdown_token(&self) -> CancellationToken {
        self.shutdown.clone()
    }

    /// Trigger graceful listener shutdown and clean up any bound UDS socket file.
    pub async fn shutdown(self) {
        self.shutdown.cancel();
        for task in self.tasks {
            let _ = task.await;
        }
        if let Some(path) = self.socket_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// HTTP/1.1 + SSE daemon server supporting Unix Domain Sockets and optional TCP.
pub struct DaemonServer;

impl DaemonServer {
    pub async fn start(
        backend: Arc<dyn DaemonBackend>,
        config: DaemonConfig,
    ) -> Result<DaemonServerHandle, DaemonServerError> {
        if config.socket_path.is_none() && config.tcp_addr.is_none() {
            return Err(DaemonServerError::NoListenerConfigured);
        }

        let lock_lease = if let Some(lock_path) = &config.lock_path {
            match ProcessFileLock::try_acquire(lock_path, "orangeagent-serve") {
                Ok(lease) => Some(lease),
                Err(SpineError::LockContended { .. }) => {
                    return Err(DaemonServerError::AlreadyRunning(lock_path.clone()));
                }
                Err(err) => {
                    return Err(DaemonServerError::Lock {
                        path: lock_path.clone(),
                        message: err.to_string(),
                    });
                }
            }
        } else {
            None
        };

        let shutdown = CancellationToken::new();
        let mut tasks = Vec::new();

        let bound_socket = if let Some(socket_path) = &config.socket_path {
            if let Some(parent) = socket_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if socket_path.exists() {
                std::fs::remove_file(socket_path)?;
            }
            let listener = UnixListener::bind(socket_path)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let perms = std::fs::Permissions::from_mode(0o600);
                std::fs::set_permissions(socket_path, perms)?;
            }
            let backend_clone = Arc::clone(&backend);
            let token_clone = shutdown.clone();
            tasks.push(tokio::spawn(async move {
                accept_unix_loop(listener, backend_clone, token_clone).await;
            }));
            Some(socket_path.clone())
        } else {
            None
        };

        let bound_tcp = if let Some(addr) = config.tcp_addr {
            let listener = TcpListener::bind(addr).await?;
            let local_addr = listener.local_addr()?;
            let backend_clone = Arc::clone(&backend);
            let token_clone = shutdown.clone();
            tasks.push(tokio::spawn(async move {
                accept_tcp_loop(listener, backend_clone, token_clone).await;
            }));
            Some(local_addr)
        } else {
            None
        };

        Ok(DaemonServerHandle {
            socket_path: bound_socket,
            tcp_addr: bound_tcp,
            shutdown,
            tasks,
            _lock_lease: lock_lease,
        })
    }
}

async fn accept_unix_loop(
    listener: UnixListener,
    backend: Arc<dyn DaemonBackend>,
    shutdown: CancellationToken,
) {
    loop {
        tokio::select! {
            () = shutdown.cancelled() => break,
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        let backend = Arc::clone(&backend);
                        let shutdown = shutdown.clone();
                        tokio::spawn(async move {
                            let _ = handle_connection(stream, backend, shutdown).await;
                        });
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

async fn accept_tcp_loop(
    listener: TcpListener,
    backend: Arc<dyn DaemonBackend>,
    shutdown: CancellationToken,
) {
    loop {
        tokio::select! {
            () = shutdown.cancelled() => break,
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        let backend = Arc::clone(&backend);
                        let shutdown = shutdown.clone();
                        tokio::spawn(async move {
                            let _ = handle_connection(stream, backend, shutdown).await;
                        });
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

struct ParsedRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request<S>(reader: &mut BufReader<S>) -> std::io::Result<Option<ParsedRequest>>
where
    S: AsyncRead + Unpin,
{
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line).await?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts.next().unwrap_or_default().to_owned();
    let raw_target = parts.next().unwrap_or_default();

    let (path, query_str) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_owned(), Some(q)),
        None => (raw_target.to_owned(), None),
    };
    let mut query = HashMap::new();
    if let Some(q) = query_str {
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                query.insert(k.to_owned(), v.to_owned());
            }
        }
    }

    let mut content_length = 0usize;
    let mut header_count = 0usize;
    loop {
        let mut header_line = String::new();
        let read = reader.read_line(&mut header_line).await?;
        if read == 0 {
            break;
        }
        let line = header_line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > 128 || line.len() > 16 * 1024 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "request headers exceed limit",
            ));
        }
        if let Some((name, value)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = value.trim().parse::<usize>().map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid content-length")
            })?;
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "request body exceeds limit",
        ));
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).await?;
    }

    Ok(Some(ParsedRequest {
        method,
        path,
        query,
        body,
    }))
}

#[allow(clippy::too_many_lines)]
async fn handle_connection<S>(
    stream: S,
    backend: Arc<dyn DaemonBackend>,
    shutdown: CancellationToken,
) -> std::io::Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let (read_half, mut write_half) = tokio::io::split(stream);
    let mut reader = BufReader::new(read_half);

    let Some(req) = read_http_request(&mut reader).await? else {
        return Ok(());
    };

    let segments: Vec<&str> = req
        .path
        .trim_start_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();

    if req.method == "GET" && segments == ["v1", "health"] {
        let health = backend.health().await;
        return write_json_response(&mut write_half, 200, &health).await;
    }

    if req.method == "GET" && segments == ["v1", "sessions"] {
        return match backend.list_sessions().await {
            Ok(sessions) => write_json_response(&mut write_half, 200, &sessions).await,
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    if req.method == "POST" && segments == ["v1", "sessions"] {
        let payload: CreateSessionRequest = if req.body.is_empty() {
            CreateSessionRequest::default()
        } else {
            match serde_json::from_slice(&req.body) {
                Ok(parsed) => parsed,
                Err(err) => {
                    return write_error_response(
                        &mut write_half,
                        &DaemonHttpError::bad_request(format!("invalid JSON: {err}")),
                    )
                    .await;
                }
            }
        };
        return match backend.create_session(payload).await {
            Ok(snapshot) => write_json_response(&mut write_half, 201, &snapshot).await,
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    if req.method == "GET"
        && segments.len() == 3
        && segments[0] == "v1"
        && segments[1] == "sessions"
    {
        let session_id = segments[2];
        return match backend.get_session(session_id).await {
            Ok(snapshot) => write_json_response(&mut write_half, 200, &snapshot).await,
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    if req.method == "GET"
        && segments.len() == 4
        && segments[0] == "v1"
        && segments[1] == "sessions"
        && segments[3] == "events"
    {
        let session_id = segments[2];
        let after_seq = req
            .query
            .get("after_seq")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        match backend.subscribe_events(session_id, after_seq).await {
            Ok((backlog, rx)) => {
                return stream_sse_events(&mut write_half, backlog, rx, shutdown).await;
            }
            Err(err) => return write_error_response(&mut write_half, &err).await,
        }
    }

    if req.method == "POST"
        && segments.len() == 4
        && segments[0] == "v1"
        && segments[1] == "sessions"
        && segments[3] == "turns"
    {
        let session_id = segments[2];
        let payload: SubmitTurnRequest = match serde_json::from_slice(&req.body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return write_error_response(
                    &mut write_half,
                    &DaemonHttpError::bad_request(format!("invalid JSON: {err}")),
                )
                .await;
            }
        };
        return match backend.submit_turn(session_id, payload).await {
            Ok(resp) => write_json_response(&mut write_half, 202, &resp).await,
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    if req.method == "POST"
        && segments.len() == 4
        && segments[0] == "v1"
        && segments[1] == "sessions"
        && segments[3] == "interrupt"
    {
        let session_id = segments[2];
        return match backend.interrupt_turn(session_id).await {
            Ok(()) => {
                write_json_response(&mut write_half, 200, &serde_json::json!({ "ok": true })).await
            }
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    if req.method == "POST"
        && segments.len() == 5
        && segments[0] == "v1"
        && segments[1] == "sessions"
        && segments[3] == "approvals"
    {
        let session_id = segments[2];
        let Ok(approval_id) = segments[4].parse::<u64>() else {
            return write_error_response(
                &mut write_half,
                &DaemonHttpError::bad_request("invalid approval_id"),
            )
            .await;
        };
        let payload: ApprovalReply = match serde_json::from_slice(&req.body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return write_error_response(
                    &mut write_half,
                    &DaemonHttpError::bad_request(format!("invalid JSON: {err}")),
                )
                .await;
            }
        };
        return match backend
            .reply_approval(session_id, approval_id, payload)
            .await
        {
            Ok(()) => {
                write_json_response(&mut write_half, 200, &serde_json::json!({ "ok": true })).await
            }
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    if req.method == "POST"
        && segments.len() == 5
        && segments[0] == "v1"
        && segments[1] == "sessions"
        && segments[3] == "questions"
    {
        let session_id = segments[2];
        let Ok(question_id) = segments[4].parse::<u64>() else {
            return write_error_response(
                &mut write_half,
                &DaemonHttpError::bad_request("invalid question_id"),
            )
            .await;
        };
        let payload: QuestionReply = match serde_json::from_slice(&req.body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return write_error_response(
                    &mut write_half,
                    &DaemonHttpError::bad_request(format!("invalid JSON: {err}")),
                )
                .await;
            }
        };
        return match backend
            .reply_question(session_id, question_id, payload)
            .await
        {
            Ok(()) => {
                write_json_response(&mut write_half, 200, &serde_json::json!({ "ok": true })).await
            }
            Err(err) => write_error_response(&mut write_half, &err).await,
        };
    }

    write_error_response(
        &mut write_half,
        &DaemonHttpError::not_found(format!("route not found: {} {}", req.method, req.path)),
    )
    .await
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        400 => "Bad Request",
        404 => "Not Found",
        409 => "Conflict",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

async fn write_json_response<W, T>(writer: &mut W, status: u16, payload: &T) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let body = serde_json::to_vec(payload)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason_phrase(status),
        body.len()
    );
    writer.write_all(header.as_bytes()).await?;
    writer.write_all(&body).await?;
    writer.flush().await
}

async fn write_error_response<W>(writer: &mut W, err: &DaemonHttpError) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin,
{
    let body = serde_json::json!({
        "error": err.message,
        "status": err.status,
    });
    write_json_response(writer, err.status, &body).await
}

async fn write_sse_frame<W>(writer: &mut W, event: &SequencedEvent) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin,
{
    let json = serde_json::to_string(event)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let mut frame = String::with_capacity(json.len() + 32);
    let _ = writeln!(frame, "id: {}", event.seq);
    let _ = writeln!(frame, "event: message");
    let _ = writeln!(frame, "data: {json}");
    frame.push('\n');
    writer.write_all(frame.as_bytes()).await?;
    writer.flush().await
}

async fn stream_sse_events<W>(
    writer: &mut W,
    backlog: Vec<SequencedEvent>,
    mut rx: broadcast::Receiver<SequencedEvent>,
    shutdown: CancellationToken,
) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin,
{
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    writer.write_all(headers.as_bytes()).await?;
    writer.flush().await?;

    let mut last_sent_seq = 0u64;
    for ev in backlog {
        if ev.seq > last_sent_seq {
            write_sse_frame(writer, &ev).await?;
            last_sent_seq = ev.seq;
        }
    }

    let mut keepalive = tokio::time::interval(SSE_KEEPALIVE_INTERVAL);
    keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    keepalive.tick().await;

    loop {
        tokio::select! {
            () = shutdown.cancelled() => break,
            _ = keepalive.tick() => {
                writer.write_all(b": keepalive\n\n").await?;
                writer.flush().await?;
            }
            recv = rx.recv() => {
                match recv {
                    Ok(ev) => {
                        if ev.seq > last_sent_seq {
                            write_sse_frame(writer, &ev).await?;
                            last_sent_seq = ev.seq;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        // Close stream so the client reconnects with `after_seq` and replays missed events.
                        break;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }

    Ok(())
}

/// Target endpoint for [`DaemonClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonEndpoint {
    Unix(PathBuf),
    Tcp(String),
}

impl DaemonEndpoint {
    /// Parse a socket path, `unix:///...`, or `http://host:port` / `host:port` target.
    pub fn parse(raw: &str) -> Self {
        if let Some(rest) = raw.strip_prefix("http://") {
            let host_port = rest.trim_end_matches('/').to_owned();
            Self::Tcp(host_port)
        } else if let Some(rest) = raw.strip_prefix("unix://") {
            Self::Unix(PathBuf::from(rest))
        } else {
            Self::Unix(PathBuf::from(raw))
        }
    }
}

/// Errors returned by [`DaemonClient`].
#[derive(Debug, Error)]
pub enum DaemonClientError {
    #[error("daemon transport I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid daemon HTTP response: {0}")]
    Protocol(String),
    #[error("daemon returned HTTP {status}: {message}")]
    Http { status: u16, message: String },
    #[error("JSON decode error: {0}")]
    Json(#[from] serde_json::Error),
}

trait AsyncReadWrite: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> AsyncReadWrite for T {}

/// Streaming SSE reader yielded by [`DaemonClient::subscribe_events`].
pub struct EventStream {
    reader: BufReader<Box<dyn AsyncReadWrite>>,
    last_seq: u64,
}

impl EventStream {
    /// Receive the next monotonically ordered [`SequencedEvent`], or `None` on EOF.
    pub async fn next_event(&mut self) -> Result<Option<SequencedEvent>, DaemonClientError> {
        let mut data_lines: Vec<String> = Vec::new();
        loop {
            let mut line = String::new();
            let n = self.reader.read_line(&mut line).await?;
            if n == 0 {
                if data_lines.is_empty() {
                    return Ok(None);
                }
                let joined = data_lines.join("\n");
                let ev: SequencedEvent = serde_json::from_str(&joined)?;
                if ev.seq > self.last_seq {
                    self.last_seq = ev.seq;
                    return Ok(Some(ev));
                }
                return Ok(None);
            }

            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                if data_lines.is_empty() {
                    continue;
                }
                let joined = data_lines.join("\n");
                data_lines.clear();
                let ev: SequencedEvent = serde_json::from_str(&joined)?;
                if ev.seq > self.last_seq {
                    self.last_seq = ev.seq;
                    return Ok(Some(ev));
                }
                continue;
            }

            if trimmed.starts_with(':') {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("data:") {
                data_lines.push(rest.trim_start().to_owned());
            }
        }
    }

    pub fn last_seq(&self) -> u64 {
        self.last_seq
    }
}

/// Lightweight HTTP/1.1 + SSE client over UDS or TCP for `orangeagent attach`.
#[derive(Debug, Clone)]
pub struct DaemonClient {
    endpoint: DaemonEndpoint,
}

impl DaemonClient {
    pub fn new(endpoint: DaemonEndpoint) -> Self {
        Self { endpoint }
    }

    pub fn unix(path: impl Into<PathBuf>) -> Self {
        Self {
            endpoint: DaemonEndpoint::Unix(path.into()),
        }
    }

    pub fn tcp(addr: impl Into<String>) -> Self {
        Self {
            endpoint: DaemonEndpoint::Tcp(addr.into()),
        }
    }

    async fn connect(&self) -> Result<Box<dyn AsyncReadWrite>, DaemonClientError> {
        match &self.endpoint {
            DaemonEndpoint::Unix(path) => {
                let stream = UnixStream::connect(path).await?;
                Ok(Box::new(stream))
            }
            DaemonEndpoint::Tcp(addr) => {
                let stream = TcpStream::connect(addr).await?;
                Ok(Box::new(stream))
            }
        }
    }

    async fn request_json<Req, Resp>(
        &self,
        method: &str,
        path: &str,
        body: Option<&Req>,
    ) -> Result<Resp, DaemonClientError>
    where
        Req: Serialize + ?Sized,
        Resp: for<'de> Deserialize<'de>,
    {
        let mut stream = self.connect().await?;
        let body_bytes = match body {
            Some(b) => serde_json::to_vec(b)?,
            None => Vec::new(),
        };
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );
        stream.write_all(req.as_bytes()).await?;
        if !body_bytes.is_empty() {
            stream.write_all(&body_bytes).await?;
        }
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let (status, content_length) = read_response_head(&mut reader).await?;
        let mut resp_body = Vec::new();
        if let Some(len) = content_length {
            resp_body.resize(len, 0);
            if len > 0 {
                reader.read_exact(&mut resp_body).await?;
            }
        } else {
            reader.read_to_end(&mut resp_body).await?;
        }

        if status >= 400 {
            let msg = serde_json::from_slice::<serde_json::Value>(&resp_body)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| e.as_str())
                        .map(ToOwned::to_owned)
                })
                .unwrap_or_else(|| String::from_utf8_lossy(&resp_body).into_owned());
            return Err(DaemonClientError::Http {
                status,
                message: msg,
            });
        }

        Ok(serde_json::from_slice(&resp_body)?)
    }

    pub async fn health(&self) -> Result<HealthResponse, DaemonClientError> {
        self.request_json::<(), HealthResponse>("GET", "/v1/health", None)
            .await
    }

    pub async fn list_sessions(&self) -> Result<Vec<SessionSummary>, DaemonClientError> {
        self.request_json::<(), Vec<SessionSummary>>("GET", "/v1/sessions", None)
            .await
    }

    pub async fn create_session(
        &self,
        session_id: Option<String>,
    ) -> Result<SessionSnapshot, DaemonClientError> {
        self.request_json(
            "POST",
            "/v1/sessions",
            Some(&CreateSessionRequest { session_id }),
        )
        .await
    }

    pub async fn get_session(
        &self,
        session_id: &str,
    ) -> Result<SessionSnapshot, DaemonClientError> {
        self.request_json::<(), SessionSnapshot>("GET", &format!("/v1/sessions/{session_id}"), None)
            .await
    }

    pub async fn submit_turn(
        &self,
        session_id: &str,
        text: impl Into<String>,
        busy_policy: BusyPolicy,
    ) -> Result<SubmitTurnResponse, DaemonClientError> {
        self.request_json(
            "POST",
            &format!("/v1/sessions/{session_id}/turns"),
            Some(&SubmitTurnRequest {
                text: text.into(),
                busy_policy,
            }),
        )
        .await
    }

    pub async fn interrupt_turn(&self, session_id: &str) -> Result<(), DaemonClientError> {
        let _: serde_json::Value = self
            .request_json::<(), serde_json::Value>(
                "POST",
                &format!("/v1/sessions/{session_id}/interrupt"),
                None,
            )
            .await?;
        Ok(())
    }

    pub async fn reply_approval(
        &self,
        session_id: &str,
        approval_id: u64,
        decision: ApprovalChoiceDto,
    ) -> Result<(), DaemonClientError> {
        let _: serde_json::Value = self
            .request_json(
                "POST",
                &format!("/v1/sessions/{session_id}/approvals/{approval_id}"),
                Some(&ApprovalReply { decision }),
            )
            .await?;
        Ok(())
    }

    pub async fn reply_question(
        &self,
        session_id: &str,
        question_id: u64,
        reply: QuestionReply,
    ) -> Result<(), DaemonClientError> {
        let _: serde_json::Value = self
            .request_json(
                "POST",
                &format!("/v1/sessions/{session_id}/questions/{question_id}"),
                Some(&reply),
            )
            .await?;
        Ok(())
    }

    pub async fn subscribe_events(
        &self,
        session_id: &str,
        after_seq: u64,
    ) -> Result<EventStream, DaemonClientError> {
        let mut stream = self.connect().await?;
        let req = format!(
            "GET /v1/sessions/{session_id}/events?after_seq={after_seq} HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await?;
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let (status, content_length) = read_response_head(&mut reader).await?;
        if status >= 400 {
            let mut body = Vec::new();
            if let Some(len) = content_length {
                body.resize(len, 0);
                if len > 0 {
                    reader.read_exact(&mut body).await?;
                }
            }
            let message = String::from_utf8_lossy(&body).into_owned();
            return Err(DaemonClientError::Http { status, message });
        }

        Ok(EventStream {
            reader,
            last_seq: after_seq,
        })
    }
}

async fn read_response_head<R>(
    reader: &mut BufReader<R>,
) -> Result<(u16, Option<usize>), DaemonClientError>
where
    R: AsyncRead + Unpin,
{
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line).await?;
    if n == 0 {
        return Err(DaemonClientError::Protocol("unexpected EOF".to_owned()));
    }
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| DaemonClientError::Protocol(format!("malformed status: {status_line}")))?;

    let mut content_length = None;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).await?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = val.trim().parse::<usize>().ok();
        }
    }

    Ok((status, content_length))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use orangeagent_ai::{Message, TokenUsage};
    use orangeagent_core::{AgentEvent, TurnOutcome};
    use tokio::sync::broadcast;

    use super::*;

    struct MockSession {
        hub: Arc<SessionEventHub>,
        messages: Mutex<Vec<Message>>,
    }

    struct MockBackend {
        sessions: Mutex<HashMap<String, Arc<MockSession>>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                sessions: Mutex::new(HashMap::new()),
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
    impl DaemonBackend for MockBackend {
        async fn health(&self) -> HealthResponse {
            let count = self.sessions.lock().expect("sessions lock").len();
            HealthResponse {
                status: "ok".to_owned(),
                pid: std::process::id(),
                active_sessions: count,
                user_in_flight: 0,
                system_in_flight: 0,
            }
        }

        async fn list_sessions(&self) -> Result<Vec<SessionSummary>, DaemonHttpError> {
            let guard = self.sessions.lock().expect("sessions lock");
            Ok(guard
                .iter()
                .map(|(id, sess)| {
                    let (status, last_seq, _, _) = sess.hub.state_snapshot();
                    SessionSummary {
                        session_id: id.clone(),
                        workspace_root: "/tmp/ws".to_owned(),
                        model: "mock-model".to_owned(),
                        status,
                        last_seq,
                        message_count: sess.messages.lock().expect("msg lock").len(),
                    }
                })
                .collect())
        }

        async fn create_session(
            &self,
            req: CreateSessionRequest,
        ) -> Result<SessionSnapshot, DaemonHttpError> {
            let id = req.session_id.unwrap_or_else(|| "sess-1".to_owned());
            {
                let mut guard = self.sessions.lock().expect("sessions lock");
                guard.entry(id.clone()).or_insert_with(|| {
                    Arc::new(MockSession {
                        hub: Arc::new(SessionEventHub::new()),
                        messages: Mutex::new(Vec::new()),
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
            req: SubmitTurnRequest,
        ) -> Result<SubmitTurnResponse, DaemonHttpError> {
            let sess = self.session(session_id)?;
            sess.messages
                .lock()
                .expect("msg lock")
                .push(Message::user(&req.text));
            sess.hub.publish(DaemonEvent::UserMessage {
                turn_id: "turn-1".to_owned(),
                text: req.text,
            });
            sess.hub.publish(DaemonEvent::Agent {
                event: AgentEvent::TurnStarted {
                    turn_id: "turn-1".to_owned(),
                },
            });
            Ok(SubmitTurnResponse {
                session_id: session_id.to_owned(),
                accepted: true,
            })
        }

        async fn interrupt_turn(&self, session_id: &str) -> Result<(), DaemonHttpError> {
            let _ = self.session(session_id)?;
            Ok(())
        }

        async fn reply_approval(
            &self,
            session_id: &str,
            approval_id: u64,
            reply: ApprovalReply,
        ) -> Result<(), DaemonHttpError> {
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

    #[tokio::test]
    async fn daemon_uds_multi_client_observation_and_consistent_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sock_path = dir.path().join("daemon.sock");
        let lock_path = dir.path().join("daemon.lock");

        let backend = Arc::new(MockBackend::new());
        let handle = DaemonServer::start(
            backend.clone(),
            DaemonConfig {
                socket_path: Some(sock_path.clone()),
                tcp_addr: None,
                lock_path: Some(lock_path),
            },
        )
        .await
        .expect("start daemon");

        let client_a = DaemonClient::unix(&sock_path);
        let client_b = DaemonClient::unix(&sock_path);

        let created = client_a
            .create_session(Some("shared".to_owned()))
            .await
            .expect("create session");
        assert_eq!(created.session_id, "shared");

        let mut stream_a = client_a.subscribe_events("shared", 0).await.expect("sse a");
        let mut stream_b = client_b.subscribe_events("shared", 0).await.expect("sse b");

        client_a
            .submit_turn("shared", "hello daemon", BusyPolicy::Append)
            .await
            .expect("submit turn");

        let sess = backend.session("shared").expect("session");
        let approval_rx = sess.hub.register_approval(PendingApprovalInfo {
            id: 42,
            session_id: "shared".to_owned(),
            category: "shell".to_owned(),
            rule_key: "bash:echo".to_owned(),
            summary: "bash: echo hi".to_owned(),
            detail: "echo hi".to_owned(),
        });

        // Client B resolves first; Client A's duplicate reply must fail with 409 Conflict.
        client_b
            .reply_approval("shared", 42, ApprovalChoiceDto::ApproveOnce)
            .await
            .expect("first approval succeeds");
        let dup_err = client_a
            .reply_approval(
                "shared",
                42,
                ApprovalChoiceDto::Deny {
                    reason: "too late".to_owned(),
                },
            )
            .await
            .expect_err("second approval must conflict");
        assert!(matches!(
            dup_err,
            DaemonClientError::Http { status: 409, .. }
        ));
        let decision = approval_rx.await.expect("approval reply");
        assert_eq!(decision.decision, ApprovalChoiceDto::ApproveOnce);
        let mid_snap = client_b.get_session("shared").await.expect("mid snap");
        assert_eq!(
            mid_snap.status,
            SessionStatus::Running {
                turn_id: "turn-1".to_owned()
            }
        );

        sess.hub.publish(DaemonEvent::TurnCompleted {
            turn_id: "turn-1".to_owned(),
            outcome: TurnOutcome::Completed {
                final_text: "done".to_owned(),
                iterations: 1,
                total_usage: TokenUsage::default(),
            },
            active_leaf_id: None,
        });

        let mut events_a = Vec::new();
        let mut events_b = Vec::new();
        for _ in 0..5 {
            events_a.push(
                stream_a
                    .next_event()
                    .await
                    .expect("read a")
                    .expect("event a"),
            );
            events_b.push(
                stream_b
                    .next_event()
                    .await
                    .expect("read b")
                    .expect("event b"),
            );
        }
        assert_eq!(events_a, events_b);
        assert_eq!(
            events_a.iter().map(|e| e.seq).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5]
        );

        handle.shutdown().await;
        assert!(!sock_path.exists());
    }

    #[tokio::test]
    async fn daemon_sse_reconnect_replays_missed_events_without_duplication() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sock_path = dir.path().join("daemon.sock");

        let backend = Arc::new(MockBackend::new());
        let handle = DaemonServer::start(
            backend.clone(),
            DaemonConfig {
                socket_path: Some(sock_path.clone()),
                tcp_addr: None,
                lock_path: None,
            },
        )
        .await
        .expect("start daemon");

        let client = DaemonClient::unix(&sock_path);
        client
            .create_session(Some("s1".to_owned()))
            .await
            .expect("create");
        let sess = backend.session("s1").expect("session");
        sess.hub.publish(DaemonEvent::UserMessage {
            turn_id: "t1".to_owned(),
            text: "one".to_owned(),
        });
        sess.hub.publish(DaemonEvent::Agent {
            event: AgentEvent::TextDelta {
                text: "two".to_owned(),
            },
        });
        sess.hub.publish(DaemonEvent::Agent {
            event: AgentEvent::TextDelta {
                text: "three".to_owned(),
            },
        });

        let mut stream = client
            .subscribe_events("s1", 1)
            .await
            .expect("subscribe after 1");
        let e2 = stream.next_event().await.expect("e2").expect("some");
        let e3 = stream.next_event().await.expect("e3").expect("some");
        assert_eq!(e2.seq, 2);
        assert_eq!(e3.seq, 3);

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn daemon_lock_prevents_duplicate_serve_on_same_socket() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sock_path = dir.path().join("daemon.sock");
        let lock_path = dir.path().join("daemon.lock");

        let backend = Arc::new(MockBackend::new());
        let handle = DaemonServer::start(
            backend.clone(),
            DaemonConfig {
                socket_path: Some(sock_path.clone()),
                tcp_addr: None,
                lock_path: Some(lock_path.clone()),
            },
        )
        .await
        .expect("first daemon");

        let err = DaemonServer::start(
            backend,
            DaemonConfig {
                socket_path: Some(sock_path),
                tcp_addr: None,
                lock_path: Some(lock_path),
            },
        )
        .await
        .err()
        .expect("second daemon must fail");
        assert!(matches!(err, DaemonServerError::AlreadyRunning(_)));

        handle.shutdown().await;
    }
}
