pub mod acp;
pub mod daemon;
pub mod in_process;

pub use acp::{AcpError, serve_acp_stdio};

pub use daemon::{
    ApprovalChoiceDto, ApprovalReply, CreateSessionRequest, DaemonBackend, DaemonClient,
    DaemonClientError, DaemonConfig, DaemonEndpoint, DaemonEvent, DaemonHttpError, DaemonServer,
    DaemonServerHandle, EventStream, HealthResponse, PendingApprovalInfo, PendingQuestionInfo,
    QuestionOptionDto, QuestionReply, SequencedEvent, SessionEventHub, SessionSnapshot,
    SessionStatus, SessionSummary, SubmitTurnRequest, SubmitTurnResponse,
};
pub use in_process::InProcessTransport;
