use orangeagent_ai::TokenUsage;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use crate::TurnOutcome;

/// Strongly-typed runtime event stream consumed by TUI, CLI `--json`, logs, or IPC clients.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        turn_id: String,
    },
    IterationStarted {
        iteration: usize,
    },
    ThinkingDelta {
        text: String,
    },
    TextDelta {
        text: String,
    },
    ToolCallStarted {
        call_id: String,
        name: String,
        arguments: Value,
    },
    ToolCallFinished {
        call_id: String,
        name: String,
        is_error: bool,
        output_preview: String,
    },
    UsageUpdated {
        usage: TokenUsage,
    },
    RecoveryTriggered {
        attempt: usize,
        reason: String,
    },
    /// Static prefix (system prompt / tool definitions) changed mid-session;
    /// provider prompt cache will miss from the changed boundary.
    PrefixDrifted {
        expected_hash: String,
        actual_hash: String,
        system_changed: bool,
        tools_changed: bool,
    },
    /// Structured telemetry emitted whenever context compaction rewrites or trims history.
    ContextCompacted {
        mode: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        span_id: Option<String>,
        tokens_before: u64,
        tokens_after: u64,
        compacted_messages: usize,
        kept_messages: usize,
        active_sticky_constraints: usize,
        frozen_span_count: usize,
    },
    TurnFinished {
        outcome: TurnOutcome,
    },
}

/// Non-blocking channel handle for emitting [`AgentEvent`]s from the ReAct loop.
pub type EventSink = UnboundedSender<AgentEvent>;
