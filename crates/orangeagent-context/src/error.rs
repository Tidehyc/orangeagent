use orangeagent_ai::AiError;
use thiserror::Error;

/// Structured errors returned by `orangeagent-context`.
#[derive(Debug, Error)]
pub enum ContextError {
    #[error("context I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("provider error during compaction: {0}")]
    Ai(#[from] AiError),

    #[error("summarizer error: {0}")]
    Summarizer(String),

    #[error("tool_call closure invariant violated: {0}")]
    ClosureViolation(String),

    #[error("context operation cancelled")]
    Cancelled,

    #[error(
        "context window unrecoverable ({active_window} tokens, output_reserve={output_reserve}): \
         minimum payload {required_tokens} exceeds available input {available_input_tokens} \
         (system={system_tokens}, tools={tools_tokens}, messages={messages_tokens})"
    )]
    UnrecoverableBudget {
        active_window: u64,
        output_reserve: u64,
        available_input_tokens: u64,
        required_tokens: u64,
        system_tokens: u64,
        tools_tokens: u64,
        messages_tokens: u64,
    },
}
