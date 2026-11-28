use thiserror::Error;

/// Errors returned while validating sandbox policies, running startup probes,
/// or supervising sandboxed child processes.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("invalid sandbox policy: {0}")]
    InvalidPolicy(String),

    #[error("sandbox helper binary not found: {0}")]
    HelperNotFound(String),

    #[error("sandbox backend is not supported on this platform: {0}")]
    UnsupportedPlatform(String),

    #[error("fail-closed sandbox probe failed: {0}")]
    SandboxInitError(String),

    #[error("failed to spawn sandboxed process `{program}`: {source}")]
    SpawnFailed {
        program: String,
        #[source]
        source: std::io::Error,
    },

    #[error("failed waiting for sandboxed process: {0}")]
    WaitFailed(#[source] std::io::Error),

    #[error("sandbox I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("sandbox serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
