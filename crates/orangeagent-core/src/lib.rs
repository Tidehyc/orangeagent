//! `orangeagent-core` — Minimal event-driven ReAct loop, tool execution contracts,
//! lifecycle hooks, and structured turn outcomes.
//!
//! Strictly depends only on `orangeagent-ai` (never on filesystem, git, or UI).

pub mod events;
pub mod hook;
pub mod loop_runner;
pub mod outcome;
pub mod recovery;
pub mod span_recall;
pub mod streaming_executor;
pub mod tool;

pub use events::{AgentEvent, EventSink};
pub use hook::{AgentHook, CompositeHook, HookDecision, HookEvent, HookPhase};
pub use loop_runner::{
    AgentLoop, CompactionRequest, CompactionRequestMode, CompactionTrigger, ContextGovernance,
    ForkParentSnapshot, ForkSnapshotHandle, LoopConfig, SteerQueue,
};
pub use orangeagent_context::{
    ConstraintStatus, FrozenSpanSummary, STICKY_LEDGER_HEADING, StickyConstraint,
    StickyConstraintLedger, parse_compaction_prefix,
};
pub use outcome::TurnOutcome;
pub use recovery::{RecoveryConfig, RecoveryState, TransientDecision, parse_tool_arguments};
pub use span_recall::{RecalledSpan, RecalledSpanEntry, SpanRecallSink};
pub use streaming_executor::StreamingToolExecutor;
pub use tool::{ConcurrencyMode, PreExecCommit, Tool, ToolContext, ToolOutput, ToolRegistry};
