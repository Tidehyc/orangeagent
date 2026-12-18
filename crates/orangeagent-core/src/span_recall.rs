use async_trait::async_trait;
use orangeagent_ai::Message;
use serde::{Deserialize, Serialize};

/// One raw persisted message entry recalled from a frozen compaction span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecalledSpanEntry {
    pub entry_id: String,
    pub timestamp_ms: u64,
    pub message: Message,
}

/// Decoupled read-only recall payload returned by [`SpanRecallSink::recall_span`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecalledSpan {
    pub span_id: String,
    pub tier: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered_from_entry_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered_to_entry_id: Option<String>,
    pub entries: Vec<RecalledSpanEntry>,
    pub total_entries: usize,
    pub truncated: bool,
}

/// Trait sink decoupling `orangeagent-harness` (`expand_span`) from `orangeagent-spine`
/// (`JsonlSessionStore`) to preserve the strict 7-crate unidirectional DAG.
#[async_trait]
pub trait SpanRecallSink: Send + Sync {
    async fn recall_span(
        &self,
        span_id: &str,
        max_entries: usize,
    ) -> Result<Option<RecalledSpan>, String>;
}
