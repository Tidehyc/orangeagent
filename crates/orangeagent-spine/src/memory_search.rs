use std::collections::HashSet;
use std::fmt::{self, Write as _};
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use orangeagent_ai::{LlmProvider, Message, ProviderRequest, StreamEvent};
use orangeagent_core::{ConcurrencyMode, Tool, ToolContext, ToolOutput};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::session::sqlite::{MemorySearchHit, SqliteSessionIndex};

const DEFAULT_SEARCH_LIMIT: usize = 8;
const HYBRID_SPARSE_HIT_THRESHOLD: usize = 3;
const MEMORY_REWRITE_SYSTEM: &str = "\
You rewrite user memory-lookup questions into 5 to 10 concise search keywords and synonyms for SQLite FTS5 BM25 search.\n\
Output ONLY the keywords separated by ` OR ` (no quotes, no explanation, no punctuation).";

/// On-demand BM25 cross-session memory search tool backed by [`SqliteSessionIndex`].
///
/// Keeps historical conversations out of the static system prompt (preserving Prompt Cache)
/// while letting the model query past decisions, errors, and file paths when needed.
/// When configured with an [`LlmProvider`] via [`MemorySearchTool::with_hybrid_rewrite`],
/// it applies conditional Hybrid Query Rewrite: literal/BM25 queries with `>= 3` hits and
/// no preference intent skip the LLM call completely, while sparse (`< 3` hits) or
/// preference/recommendation queries expand into synonym OR terms.
#[derive(Clone)]
pub struct MemorySearchTool {
    index: Arc<SqliteSessionIndex>,
    default_limit: usize,
    rewrite_provider: Option<(Arc<dyn LlmProvider>, String)>,
}

impl fmt::Debug for MemorySearchTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemorySearchTool")
            .field("default_limit", &self.default_limit)
            .field(
                "rewrite_model",
                &self.rewrite_provider.as_ref().map(|(_, m)| m.as_str()),
            )
            .finish_non_exhaustive()
    }
}

impl MemorySearchTool {
    pub fn new(index: Arc<SqliteSessionIndex>) -> Self {
        Self {
            index,
            default_limit: DEFAULT_SEARCH_LIMIT,
            rewrite_provider: None,
        }
    }

    #[must_use]
    pub fn with_default_limit(mut self, limit: usize) -> Self {
        self.default_limit = limit.clamp(1, 20);
        self
    }

    /// Enable conditional Hybrid LLM Query Rewrite for sparse (`< 3` hits) or
    /// preference/recommendation queries.
    #[must_use]
    pub fn with_hybrid_rewrite(
        mut self,
        provider: Arc<dyn LlmProvider>,
        model: impl Into<String>,
    ) -> Self {
        self.rewrite_provider = Some((provider, model.into()));
        self
    }
}

/// Decide whether `query` should trigger Hybrid LLM Query Rewrite given `base_hit_count`.
pub fn should_trigger_hybrid_rewrite(query: &str, base_hit_count: usize) -> bool {
    if base_hit_count > 0 && is_exact_identifier_query(query) {
        return false;
    }
    base_hit_count < HYBRID_SPARSE_HIT_THRESHOLD || query_has_preference_intent(query)
}

fn is_exact_identifier_query(query: &str) -> bool {
    let trimmed = query.trim();
    !trimmed.is_empty()
        && !trimmed.contains(char::is_whitespace)
        && (trimmed.contains('_')
            || trimmed.contains("::")
            || trimmed.contains('/')
            || trimmed.contains('.'))
}

/// Detect recommendation / preference-seeking intent where literal BM25 keywords often miss.
pub fn query_has_preference_intent(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    [
        "recommend",
        "prefer",
        "suggest",
        "advice",
        "tips",
        "ideas",
        "favorite",
        "best way",
        "what should i",
        "any good",
        "help me choose",
        "like to",
        "推荐",
        "偏好",
        "喜欢",
        "建议",
        "最好",
        "怎么选",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn normalize_rewritten_or_query(raw: &str, fallback: &str) -> String {
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    for tok in raw
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|s| !s.is_empty())
    {
        let lower = tok.to_ascii_lowercase();
        if lower == "or" || lower == "and" || lower == "not" {
            continue;
        }
        if lower.chars().count() >= 2 && seen.insert(lower.clone()) {
            terms.push(lower);
        }
    }
    if terms.is_empty() {
        fallback.to_owned()
    } else {
        terms.join(" OR ")
    }
}

async fn rewrite_query_with_llm(
    provider: &Arc<dyn LlmProvider>,
    model: &str,
    question: &str,
    cancel: CancellationToken,
) -> Result<String, String> {
    let req = ProviderRequest {
        model: model.to_owned(),
        system: Some(MEMORY_REWRITE_SYSTEM.to_owned()),
        messages: vec![Message::user(format!("Question: {question}"))],
        tools: Vec::new(),
        max_tokens: Some(256),
        temperature: Some(0.0),
    };
    let mut stream = provider
        .stream(req, cancel)
        .await
        .map_err(|err| format!("rewrite provider stream failed: {err}"))?;
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(StreamEvent::TextDelta { text: chunk }) => text.push_str(&chunk),
            Ok(_) => {}
            Err(err) => return Err(format!("rewrite stream error: {err}")),
        }
    }
    Ok(text)
}

async fn run_search(
    index: &Arc<SqliteSessionIndex>,
    query: String,
    session_filter: Option<String>,
    limit: usize,
) -> Result<Vec<MemorySearchHit>, String> {
    let idx = Arc::clone(index);
    tokio::task::spawn_blocking(move || idx.search_memory(&query, session_filter.as_deref(), limit))
        .await
        .map_err(|join_err| format!("memory_search task panicked: {join_err}"))?
        .map_err(|err| format!("memory_search failed: {err}"))
}

#[async_trait]
impl Tool for MemorySearchTool {
    fn name(&self) -> &str {
        "memory_search"
    }

    fn description(&self) -> &str {
        "Search past conversation sessions by keyword using SQLite FTS5 BM25 ranking."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or phrase to search across historical sessions (supports OR)."
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID filter to restrict search to one conversation."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum number of ranked hits to return (default 8)."
                }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ReadOnlyParallel
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("memory_search cancelled");
        }

        let Some(query) = args.get("query").and_then(Value::as_str) else {
            return ToolOutput::error("missing required string argument `query`");
        };
        let query = query.trim().to_string();
        if query.is_empty() {
            return ToolOutput::error("argument `query` must not be empty");
        }

        let session_filter = args
            .get("session_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(self.default_limit)
            .clamp(1, 20);

        let mut hits =
            match run_search(&self.index, query.clone(), session_filter.clone(), limit).await {
                Ok(hits) => hits,
                Err(err) => return ToolOutput::error(err),
            };

        if let Some((provider, model)) = &self.rewrite_provider
            && should_trigger_hybrid_rewrite(&query, hits.len())
            && let Ok(raw_rewrite) =
                rewrite_query_with_llm(provider, model, &query, ctx.cancel.clone()).await
        {
            if ctx.cancel.is_cancelled() {
                return ToolOutput::error("memory_search cancelled");
            }
            let rewritten = normalize_rewritten_or_query(&raw_rewrite, &query);
            if rewritten != query
                && let Ok(rw_hits) = run_search(&self.index, rewritten, session_filter, limit).await
                && !rw_hits.is_empty()
            {
                hits = rw_hits;
            }
        }

        if hits.is_empty() {
            return ToolOutput::ok("No matching historical session entries found.");
        }

        let mut out = String::new();
        let _ = writeln!(out, "Found {} historical hit(s):", hits.len());
        for (idx, hit) in hits.iter().enumerate() {
            let title = hit.session_title.as_deref().unwrap_or("<untitled>");
            let _ = writeln!(
                out,
                "{}. [session={} title={:?} entry={} role={} bm25={:.4}] {}",
                idx + 1,
                hit.session_id,
                title,
                hit.entry_id,
                hit.role,
                hit.bm25_score,
                hit.snippet.replace('\n', " ")
            );
        }
        ToolOutput::ok(out.trim_end())
    }
}

#[cfg(test)]
mod tests {
    use orangeagent_ai::{Message, PricingCatalog};
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::JsonlSessionStore;

    #[tokio::test]
    async fn memory_search_tool_executes_bm25_search_and_validates_arguments() {
        let dir = TempDir::new().expect("tempdir");
        let index = Arc::new(
            SqliteSessionIndex::open(dir.path().join("index.sqlite")).expect("open sqlite"),
        );

        let mut store = JsonlSessionStore::create(
            dir.path().join("s1.jsonl"),
            "sess-tool-1",
            "/tmp/ws",
            Some("Shadow-Git Drift".into()),
        )
        .expect("create store");
        store
            .append_message(
                Message::assistant_text("Implemented shadow-git recovery_drift detection."),
                None,
                None,
                None,
            )
            .expect("append msg");
        index
            .index_session(&store, &PricingCatalog::builtin())
            .expect("index session");

        let tool = MemorySearchTool::new(Arc::clone(&index)).with_default_limit(5);
        assert_eq!(tool.name(), "memory_search");
        assert_eq!(tool.concurrency_mode(), ConcurrencyMode::ReadOnlyParallel);

        let ctx = ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        };

        let missing = tool.execute(json!({}), &ctx).await;
        assert!(missing.is_error);

        let empty = tool.execute(json!({ "query": "   " }), &ctx).await;
        assert!(empty.is_error);

        let ok = tool
            .execute(json!({ "query": "recovery_drift", "limit": 3 }), &ctx)
            .await;
        assert!(!ok.is_error);
        assert!(ok.content.contains("sess-tool-1"));
        assert!(ok.content.contains("Shadow-Git Drift"));
        assert!(ok.content.contains("[recovery_drift]"));

        let none = tool
            .execute(json!({ "query": "nonexistent_symbol_xyz" }), &ctx)
            .await;
        assert!(!none.is_error);
        assert!(none.content.contains("No matching"));
    }

    struct CountingRewriteProvider {
        calls: std::sync::atomic::AtomicUsize,
        response: String,
    }

    #[async_trait]
    impl LlmProvider for CountingRewriteProvider {
        fn family(&self) -> orangeagent_ai::ProviderFamily {
            orangeagent_ai::ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            _req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<orangeagent_ai::EventStream, orangeagent_ai::AiError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(orangeagent_ai::stream_from_events(
                vec![
                    Ok(StreamEvent::TextDelta {
                        text: self.response.clone(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: orangeagent_ai::FinishReason::Stop,
                    }),
                ],
                cancel,
            ))
        }
    }

    #[tokio::test]
    async fn hybrid_rewrite_skips_dense_literal_queries_and_triggers_on_sparse_or_preference() {
        let dir = TempDir::new().expect("tempdir");
        let index = Arc::new(
            SqliteSessionIndex::open(dir.path().join("index.sqlite")).expect("open sqlite"),
        );

        for idx in 1..=3 {
            let mut store = JsonlSessionStore::create(
                dir.path().join(format!("s{idx}.jsonl")),
                format!("sess-{idx}"),
                "/tmp/ws",
                Some(format!("Coffee Session {idx}")),
            )
            .expect("create store");
            store
                .append_message(
                    Message::assistant_text(format!(
                        "User brews dark roast pour-over espresso batch #{idx}."
                    )),
                    None,
                    None,
                    None,
                )
                .expect("append");
            index
                .index_session(&store, &PricingCatalog::builtin())
                .expect("index");
        }

        let provider = Arc::new(CountingRewriteProvider {
            calls: std::sync::atomic::AtomicUsize::new(0),
            response: "espresso OR roast OR pour-over".to_owned(),
        });
        let tool = MemorySearchTool::new(Arc::clone(&index))
            .with_hybrid_rewrite(Arc::clone(&provider) as Arc<dyn LlmProvider>, "fast-model");
        let ctx = ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        };

        // 1. Dense literal hit (>= 3 hits, no preference intent) -> 0 LLM calls.
        let dense = tool.execute(json!({ "query": "espresso" }), &ctx).await;
        assert!(!dense.is_error);
        assert!(dense.content.contains("Found 3 historical hit(s):"));
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

        // 2. Sparse hit (< 3 hits) -> triggers rewrite and recovers hits.
        let sparse = tool
            .execute(json!({ "query": "caffeine beverage" }), &ctx)
            .await;
        assert!(!sparse.is_error);
        assert!(sparse.content.contains("espresso") || sparse.content.contains("roast"));
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // 3. Preference intent even when >= 3 hits -> triggers rewrite.
        let pref = tool
            .execute(json!({ "query": "What espresso do I prefer?" }), &ctx)
            .await;
        assert!(!pref.is_error);
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }
}
