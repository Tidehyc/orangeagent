use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use orangeagent_ai::{ContentBlock, Message, PricingCatalog, Role};
use orangeagent_context::{
    ClosureViolation, CompactionConfig, CompactionOutcome, CompactionSummarizer,
    DeterministicFallbackSummarizer, SpillConfig, compact_if_needed, spill_tool_output,
    validate_tool_call_closure,
};
use orangeagent_core::{Tool, ToolContext};
use orangeagent_spine::session::jsonl::SESSION_SCHEMA_VERSION;
use orangeagent_spine::{EntryKind, MemorySearchTool, SessionEntry, SqliteSessionIndex};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio_util::sync::CancellationToken;

/// Default location of the stratified LongMemEval-S sample produced by
/// `benchmarks/scripts/prepare_datasets.py`.
pub fn default_longmemeval_sample_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("ORANGEAGENT_LONGMEMEVAL_PATH")
        && !override_path.trim().is_empty()
    {
        return PathBuf::from(override_path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/longmemeval_s_sample.json")
}

/// Per-`question_type` retrieval metrics on LongMemEval-S.
#[derive(Debug, Clone, Serialize)]
pub struct QuestionTypeRetrievalMetrics {
    pub question_type: String,
    pub questions: usize,
    pub recall_at_1_pct: f64,
    pub recall_at_5_pct: f64,
    pub hit_at_1_pct: f64,
    pub hit_at_5_pct: f64,
    pub mrr: f64,
    pub zero_hit_count: usize,
}

/// Real SQLite FTS5 (`MemorySearchTool`) session-level retrieval metrics on LongMemEval-S
/// (full ~48-session distractor haystacks, strictly NOT `oracle`).
#[derive(Debug, Clone, Serialize)]
pub struct LongMemEvalRetrievalReport {
    pub dataset_name: String,
    pub questions_evaluated: usize,
    pub total_sessions_indexed: usize,
    pub total_fts_entries_indexed: usize,
    pub avg_haystack_sessions: f64,
    pub avg_query_latency_ms: f64,
    /// Primary metrics using `MemorySearchTool` with deterministic stopword-filtered `OR` keywords.
    pub recall_at_1_pct: f64,
    pub recall_at_5_pct: f64,
    pub hit_at_1_pct: f64,
    pub hit_at_5_pct: f64,
    pub mrr: f64,
    pub zero_hit_rate_pct: f64,
    /// Diagnostic baseline: passing raw question text directly to `MemorySearchTool`
    /// (exposes implicit-AND sensitivity in `SqliteSessionIndex::build_fts5_query`).
    pub raw_implicit_and_recall_at_5_pct: f64,
    pub raw_implicit_and_zero_hit_rate_pct: f64,
    pub per_type: Vec<QuestionTypeRetrievalMetrics>,
}

/// Phase M2 compaction closure stress + spill fallback + real LongMemEval-S FTS5 retrieval metrics.
///
/// Synthetic self-answering metrics (hardcoded VCR 100% file recall, hardcoded `.take(7)` 70%/100%
/// A/B continuation, and hardcoded 85% cache-hit billing) have been removed in favor of real
/// open-source retrieval measurement (live API billing & E2E Pass@1 are deferred to Step 27).
#[derive(Debug, Clone, Serialize)]
pub struct CompactionEvalReport {
    pub stress_rounds: usize,
    pub stress_compactions_triggered: usize,
    pub orphaned_tool_call_ids: usize,
    pub tracked_modified_files: usize,
    pub fallback_key_file_recall_pct: f64,
    pub naive_truncation_protocol_errors: usize,
    pub longmemeval: LongMemEvalRetrievalReport,
}

/// Run the full compaction & LongMemEval-S retrieval evaluation from the default dataset path.
///
/// Panics with reproduction instructions if `benchmarks/data/longmemeval_s_sample.json`
/// has not been prepared yet.
pub async fn run_compaction_eval() -> CompactionEvalReport {
    let path = default_longmemeval_sample_path();
    run_compaction_eval_from_path(&path).await.unwrap_or_else(|err| {
        panic!(
            "Failed to load LongMemEval-S sample at {}: {err}\n\
             Run `python3 benchmarks/scripts/prepare_datasets.py` first to download & sample datasets.",
            path.display()
        )
    })
}

/// Run compaction closure stress + spill fallback + LongMemEval-S retrieval against `sample_path`.
pub async fn run_compaction_eval_from_path(
    sample_path: &Path,
) -> Result<CompactionEvalReport, String> {
    let (stress_rounds, stress_compactions_triggered, orphaned_tool_call_ids) =
        run_50_round_stress().await;

    let (tracked_modified_files, fallback_key_file_recall_pct, naive_truncation_protocol_errors) =
        run_fallback_spill_and_truncation_checks().await;

    let longmemeval = run_longmemeval_retrieval(sample_path).await?;

    Ok(CompactionEvalReport {
        stress_rounds,
        stress_compactions_triggered,
        orphaned_tool_call_ids,
        tracked_modified_files,
        fallback_key_file_recall_pct,
        naive_truncation_protocol_errors,
        longmemeval,
    })
}

/// Pure code-mechanism compaction checks (50-round closure + fallback spill + naive truncation)
/// that do not require downloaded datasets.
pub async fn run_compaction_mechanism_checks() -> (usize, usize, usize, usize, f64, usize) {
    let (stress_rounds, stress_compactions_triggered, orphaned_tool_call_ids) =
        run_50_round_stress().await;
    let (tracked_modified_files, fallback_key_file_recall_pct, naive_truncation_protocol_errors) =
        run_fallback_spill_and_truncation_checks().await;
    (
        stress_rounds,
        stress_compactions_triggered,
        orphaned_tool_call_ids,
        tracked_modified_files,
        fallback_key_file_recall_pct,
        naive_truncation_protocol_errors,
    )
}

async fn run_50_round_stress() -> (usize, usize, usize) {
    let rounds = 50usize;
    let cfg = CompactionConfig {
        context_window: 8_000,
        watermark_ratio: 0.75,
        protected_tail_ratio: 0.25,
        min_protected_groups: 2,
    };
    let summarizer = DeterministicFallbackSummarizer;
    let mut history: Vec<Message> = Vec::new();
    let mut compactions = 0usize;
    let mut violations = 0usize;

    for r in 0..rounds {
        let id_a = format!("s_call_{r}_a");
        let id_b = format!("s_call_{r}_b");
        history.push(Message::user(format!("inspect and patch round {r}")));
        history.push(Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::ToolCall {
                    id: id_a.clone(),
                    name: "read".to_owned(),
                    arguments: json!({ "path": format!("src/mod_{r}.rs") }),
                },
                ContentBlock::ToolCall {
                    id: id_b.clone(),
                    name: "edit".to_owned(),
                    arguments: json!({ "path": format!("src/mod_{r}.rs") }),
                },
            ],
        });
        history.push(Message::tool_result(
            id_a,
            format!("read body {}: {}", r, "x".repeat(450)),
            false,
        ));
        history.push(Message::tool_result(
            id_b,
            format!("updated src/mod_{r}.rs"),
            false,
        ));
        history.push(Message::assistant_text(format!("round {r} complete")));

        match compact_if_needed(
            &history,
            0,
            None,
            false,
            &cfg,
            &summarizer,
            CancellationToken::new(),
        )
        .await
        .expect("compaction stress")
        {
            CompactionOutcome::Compacted {
                messages: compacted_messages,
                ..
            } => {
                compactions += 1;
                if validate_tool_call_closure(&compacted_messages).is_err() {
                    violations += 1;
                }
                history = compacted_messages;
            }
            CompactionOutcome::PassThrough { .. } => {
                if validate_tool_call_closure(&history).is_err() {
                    violations += 1;
                }
            }
        }
    }

    (rounds, compactions, violations)
}

#[allow(clippy::cast_precision_loss)]
async fn run_fallback_spill_and_truncation_checks() -> (usize, f64, usize) {
    let spill_dir = tempfile::tempdir().expect("tempdir");
    let spill_cfg = SpillConfig::default();
    let modified_files: Vec<String> = (0..12).map(|i| format!("src/service_{i}.rs")).collect();

    let mut slice = Vec::new();
    for (idx, file) in modified_files.iter().enumerate() {
        let call_id = format!("edit_{idx}");
        slice.push(Message::user(format!("update {file}")));
        slice.push(assistant_edit_call(&call_id, file));
        let raw_output = if idx % 5 == 0 {
            (0..620)
                .map(|line| format!("test log line {line} for {file}"))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            format!("applied patch to {file}")
        };
        let spilled = spill_tool_output(
            spill_dir.path(),
            "t_eval",
            &call_id,
            &raw_output,
            &spill_cfg,
        )
        .expect("spill tool output");
        slice.push(Message::tool_result(call_id, spilled.inline_content, false));
    }

    // Verify DeterministicFallbackSummarizer extracts all modified files without an LLM.
    let fallback_summary = DeterministicFallbackSummarizer
        .summarize(&slice, CancellationToken::new())
        .await
        .expect("fallback summarize");
    let fallback_set: BTreeSet<&str> = fallback_summary
        .modified_files
        .iter()
        .map(String::as_str)
        .collect();
    let fallback_hits = modified_files
        .iter()
        .filter(|p| fallback_set.contains(p.as_str()))
        .count();
    let fallback_recall_pct = (fallback_hits as f64 / modified_files.len() as f64) * 100.0;

    // Verify naive tail cuts inside tool_call groups trigger protocol closure errors.
    let mut naive_protocol_errors = 0usize;
    for cut in [slice.len() - 4, slice.len() - 1] {
        if matches!(
            validate_tool_call_closure(&slice[cut..]),
            Err(ClosureViolation::LeadingToolMessage { .. }
                | ClosureViolation::OrphanedToolResult { .. })
        ) {
            naive_protocol_errors += 1;
        }
    }

    (
        modified_files.len(),
        fallback_recall_pct,
        naive_protocol_errors,
    )
}

#[derive(Debug, Deserialize)]
struct LongMemEvalItem {
    question_id: String,
    question_type: String,
    question: String,
    answer_session_ids: Vec<String>,
    haystack_session_ids: Vec<String>,
    #[serde(default)]
    haystack_dates: Vec<String>,
    haystack_sessions: Vec<Vec<LongMemTurn>>,
}

#[derive(Debug, Deserialize)]
struct LongMemTurn {
    role: String,
    content: String,
}

#[derive(Default)]
struct TypeAccumulator {
    questions: usize,
    recall_at_1_sum: f64,
    recall_at_5_sum: f64,
    hit_at_1_sum: f64,
    hit_at_5_sum: f64,
    mrr_sum: f64,
    zero_hit_count: usize,
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
async fn run_longmemeval_retrieval(
    sample_path: &Path,
) -> Result<LongMemEvalRetrievalReport, String> {
    let raw = std::fs::read_to_string(sample_path)
        .map_err(|err| format!("unable to read {}: {err}", sample_path.display()))?;
    let items: Vec<LongMemEvalItem> = serde_json::from_str(&raw).map_err(|err| {
        format!(
            "invalid LongMemEval JSON in {}: {err}",
            sample_path.display()
        )
    })?;
    if items.is_empty() {
        return Err("LongMemEval sample JSON contains zero questions".to_owned());
    }

    let pricing = PricingCatalog::builtin();
    let ctx = ToolContext {
        turn_id: "eval-longmemeval".to_owned(),
        call_id: "mem-search".to_owned(),
        cancel: CancellationToken::new(),
    };

    let mut total_sessions_indexed = 0usize;
    let mut total_fts_entries_indexed = 0usize;
    let mut total_query_ms = 0.0_f64;

    let mut recall_at_1_sum = 0.0_f64;
    let mut recall_at_5_sum = 0.0_f64;
    let mut hit_at_1_sum = 0.0_f64;
    let mut hit_at_5_sum = 0.0_f64;
    let mut mrr_sum = 0.0_f64;
    let mut zero_hit_count = 0usize;

    let mut raw_and_recall_at_5_sum = 0.0_f64;
    let mut raw_and_zero_hit_count = 0usize;

    let mut by_type: BTreeMap<String, TypeAccumulator> = BTreeMap::new();

    for item in &items {
        let dir = tempfile::tempdir().map_err(|e| format!("tempdir failed: {e}"))?;
        let sessions_dir = dir.path().join("sessions");
        std::fs::create_dir_all(&sessions_dir)
            .map_err(|e| format!("create sessions dir failed: {e}"))?;

        let workspace_str = dir.path().to_string_lossy().to_string();
        for (idx, (sid, turns)) in item
            .haystack_session_ids
            .iter()
            .zip(item.haystack_sessions.iter())
            .enumerate()
        {
            let title = item.haystack_dates.get(idx).cloned();
            let session_file = sessions_dir.join(format!("s_{idx:04}.jsonl"));
            write_jsonl_session(&session_file, sid, &workspace_str, title, turns)?;
        }

        // Rebuild via the exact production path: `JsonlSessionStore::open` -> `SqliteSessionIndex`.
        let index = Arc::new(
            SqliteSessionIndex::open(dir.path().join("index.sqlite"))
                .map_err(|e| format!("open sqlite index failed: {e}"))?,
        );
        let rebuild = index
            .rebuild_from_jsonl_dir(&sessions_dir, &pricing)
            .map_err(|e| format!("rebuild sqlite index for {} failed: {e}", item.question_id))?;
        if rebuild.skipped_files > 0 || rebuild.sessions_indexed != item.haystack_session_ids.len()
        {
            return Err(format!(
                "incomplete JSONL ingest for {}: indexed {}/{} (skipped {})",
                item.question_id,
                rebuild.sessions_indexed,
                item.haystack_session_ids.len(),
                rebuild.skipped_files
            ));
        }

        total_sessions_indexed += rebuild.sessions_indexed;
        total_fts_entries_indexed += rebuild.fts_entries_indexed;

        let tool = MemorySearchTool::new(Arc::clone(&index)).with_default_limit(20);
        let gold: HashSet<&str> = item.answer_session_ids.iter().map(String::as_str).collect();

        // 1. Primary query: deterministic stopword-filtered keyword `OR` query (Tool contract).
        let or_query = build_keyword_or_query(&item.question);
        let t0 = Instant::now();
        let out = tool
            .execute(json!({ "query": or_query, "limit": 20 }), &ctx)
            .await;
        total_query_ms += t0.elapsed().as_secs_f64() * 1000.0;
        if out.is_error {
            return Err(format!(
                "memory_search error on {} (query=`{or_query}`): {}",
                item.question_id, out.content
            ));
        }

        let ranked = parse_ranked_sessions(&out.content);
        let (r1, r5, h1, h5, rr) = score_retrieval(&ranked, &gold);

        recall_at_1_sum += r1;
        recall_at_5_sum += r5;
        hit_at_1_sum += h1;
        hit_at_5_sum += h5;
        mrr_sum += rr;
        if ranked.is_empty() {
            zero_hit_count += 1;
        }

        let acc = by_type.entry(item.question_type.clone()).or_default();
        acc.questions += 1;
        acc.recall_at_1_sum += r1;
        acc.recall_at_5_sum += r5;
        acc.hit_at_1_sum += h1;
        acc.hit_at_5_sum += h5;
        acc.mrr_sum += rr;
        if ranked.is_empty() {
            acc.zero_hit_count += 1;
        }

        // 2. Diagnostic query: raw question text directly into `MemorySearchTool` (implicit AND).
        let raw_out = tool
            .execute(json!({ "query": item.question, "limit": 20 }), &ctx)
            .await;
        if raw_out.is_error {
            raw_and_zero_hit_count += 1;
        } else {
            let raw_ranked = parse_ranked_sessions(&raw_out.content);
            let (_, raw_r5, _, _, _) = score_retrieval(&raw_ranked, &gold);
            raw_and_recall_at_5_sum += raw_r5;
            if raw_ranked.is_empty() {
                raw_and_zero_hit_count += 1;
            }
        }
    }

    let n = items.len() as f64;
    let per_type = by_type
        .into_iter()
        .map(|(question_type, acc)| {
            let cnt = acc.questions as f64;
            QuestionTypeRetrievalMetrics {
                question_type,
                questions: acc.questions,
                recall_at_1_pct: (acc.recall_at_1_sum / cnt) * 100.0,
                recall_at_5_pct: (acc.recall_at_5_sum / cnt) * 100.0,
                hit_at_1_pct: (acc.hit_at_1_sum / cnt) * 100.0,
                hit_at_5_pct: (acc.hit_at_5_sum / cnt) * 100.0,
                mrr: acc.mrr_sum / cnt,
                zero_hit_count: acc.zero_hit_count,
            }
        })
        .collect();

    Ok(LongMemEvalRetrievalReport {
        dataset_name: "xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json, 6x8=48 stratified, excl. _abs)"
            .to_owned(),
        questions_evaluated: items.len(),
        total_sessions_indexed,
        total_fts_entries_indexed,
        avg_haystack_sessions: total_sessions_indexed as f64 / n,
        avg_query_latency_ms: total_query_ms / n,
        recall_at_1_pct: (recall_at_1_sum / n) * 100.0,
        recall_at_5_pct: (recall_at_5_sum / n) * 100.0,
        hit_at_1_pct: (hit_at_1_sum / n) * 100.0,
        hit_at_5_pct: (hit_at_5_sum / n) * 100.0,
        mrr: mrr_sum / n,
        zero_hit_rate_pct: (zero_hit_count as f64 / n) * 100.0,
        raw_implicit_and_recall_at_5_pct: (raw_and_recall_at_5_sum / n) * 100.0,
        raw_implicit_and_zero_hit_rate_pct: (raw_and_zero_hit_count as f64 / n) * 100.0,
        per_type,
    })
}

/// Serialize one LongMemEval conversation into a valid `JsonlSessionStore` JSONL file
/// (root `SessionHeader` + parent-linked `Message` entries) for `JsonlSessionStore::open`
/// -> `SqliteSessionIndex::rebuild_from_jsonl_dir` ingestion.
fn write_jsonl_session(
    path: &Path,
    session_id: &str,
    workspace_root: &str,
    title: Option<String>,
    turns: &[LongMemTurn],
) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);

    let mut seq = 1_u64;
    let header_id = format!("e{seq:06}");
    let header = SessionEntry {
        id: header_id.clone(),
        parent_id: None,
        timestamp_ms: 1_700_000_000_000,
        kind: EntryKind::SessionHeader {
            schema_version: SESSION_SCHEMA_VERSION,
            session_id: session_id.to_owned(),
            workspace_root: workspace_root.to_owned(),
            title,
        },
    };
    serde_json::to_writer(&mut writer, &header)
        .map_err(|e| format!("serialize header failed: {e}"))?;
    writer
        .write_all(b"\n")
        .map_err(|e| format!("write newline failed: {e}"))?;

    let mut parent_id = Some(header_id);
    for (turn_idx, turn) in turns.iter().enumerate() {
        seq += 1;
        let entry_id = format!("e{seq:06}");
        let msg = match turn.role.as_str() {
            "assistant" => Message::assistant_text(turn.content.clone()),
            "system" => Message::system(turn.content.clone()),
            _ => Message::user(turn.content.clone()),
        };
        let entry = SessionEntry {
            id: entry_id.clone(),
            parent_id,
            timestamp_ms: 1_700_000_000_000 + u64::try_from(turn_idx + 1).unwrap_or(0) * 1_000,
            kind: EntryKind::Message {
                message: msg,
                model: None,
                usage: None,
                checkpoint_sha: None,
            },
        };
        serde_json::to_writer(&mut writer, &entry)
            .map_err(|e| format!("serialize message failed: {e}"))?;
        writer
            .write_all(b"\n")
            .map_err(|e| format!("write newline failed: {e}"))?;
        parent_id = Some(entry_id);
    }

    writer
        .flush()
        .map_err(|e| format!("flush {} failed: {e}", path.display()))?;
    Ok(())
}

/// Extract ordered, deduplicated `session_id`s from `MemorySearchTool`'s formatted output:
/// `1. [session=<sid> title=... entry=... role=... bm25=...] <snippet>`
fn parse_ranked_sessions(tool_output: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut ranked = Vec::new();
    for line in tool_output.lines() {
        let Some(after_prefix) = line.split_once("[session=").map(|(_, rest)| rest) else {
            continue;
        };
        let sid = after_prefix.split_whitespace().next().unwrap_or("").trim();
        if !sid.is_empty() && seen.insert(sid.to_owned()) {
            ranked.push(sid.to_owned());
        }
    }
    ranked
}

/// Compute `(Recall@1, Recall@5, Hit@1, Hit@5, RR)` for one query against gold `answer_session_ids`.
#[allow(clippy::cast_precision_loss)]
fn score_retrieval(ranked: &[String], gold: &HashSet<&str>) -> (f64, f64, f64, f64, f64) {
    if gold.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let gold_len = gold.len() as f64;
    let top1_hits = ranked
        .iter()
        .take(1)
        .filter(|sid| gold.contains(sid.as_str()))
        .count();
    let top5_hits = ranked
        .iter()
        .take(5)
        .filter(|sid| gold.contains(sid.as_str()))
        .count();
    let rr = ranked
        .iter()
        .enumerate()
        .find_map(|(idx, sid)| {
            if gold.contains(sid.as_str()) {
                Some(1.0 / (idx + 1) as f64)
            } else {
                None
            }
        })
        .unwrap_or(0.0);

    (
        top1_hits as f64 / gold_len,
        top5_hits as f64 / gold_len,
        if top1_hits > 0 { 1.0 } else { 0.0 },
        if top5_hits > 0 { 1.0 } else { 0.0 },
        rr,
    )
}

/// Deterministically convert a natural-language question into a stopword-filtered FTS5 `OR` query
/// conforming to `MemorySearchTool`'s documented keyword-OR contract (zero LLM, zero answer leakage).
fn build_keyword_or_query(question: &str) -> String {
    let mut raw_tokens = Vec::new();
    let mut filtered = Vec::new();
    let mut seen = HashSet::new();

    for token in question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
    {
        let lower = token.to_lowercase();
        raw_tokens.push(lower.clone());
        let is_digit = lower.chars().all(|c| c.is_ascii_digit());
        if (lower.len() >= 2 || is_digit) && !is_stopword(&lower) && seen.insert(lower.clone()) {
            filtered.push(lower);
        }
    }

    if filtered.is_empty() {
        let mut fallback_seen = HashSet::new();
        for tok in raw_tokens {
            if fallback_seen.insert(tok.clone()) {
                filtered.push(tok);
            }
        }
    }

    filtered.join(" OR ")
}

const ENGLISH_STOPWORDS: &[&str] = &[
    "a",
    "about",
    "after",
    "again",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "ask",
    "asked",
    "at",
    "be",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "during",
    "each",
    "few",
    "for",
    "from",
    "get",
    "got",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "him",
    "his",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "last",
    "ll",
    "many",
    "me",
    "mention",
    "mentioned",
    "might",
    "mine",
    "more",
    "most",
    "much",
    "my",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "out",
    "over",
    "own",
    "re",
    "remember",
    "said",
    "same",
    "say",
    "she",
    "should",
    "so",
    "some",
    "such",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "ve",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
];

fn is_stopword(word: &str) -> bool {
    ENGLISH_STOPWORDS.binary_search(&word).is_ok()
}

fn assistant_edit_call(call_id: &str, path: &str) -> Message {
    Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall {
            id: call_id.to_owned(),
            name: "edit".to_owned(),
            arguments: json!({ "path": path }),
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyword_or_query_strips_stopwords_and_punctuation_deterministically() {
        assert_eq!(
            build_keyword_or_query("What degree did I graduate with?"),
            "degree OR graduate"
        );
        assert_eq!(
            build_keyword_or_query("Where do I initially keep my old sneakers?"),
            "initially OR keep OR old OR sneakers"
        );
    }

    #[test]
    fn parse_ranked_sessions_deduplicates_preserving_bm25_order() {
        let out = "\
Found 4 historical hit(s):
1. [session=sess-b title=\"2023/05/20\" entry=e000002 role=user bm25=-4.2100] snippet 1
2. [session=sess-b title=\"2023/05/20\" entry=e000004 role=assistant bm25=-3.9000] snippet 2
3. [session=sess-a title=\"2023/05/21\" entry=e000002 role=user bm25=-2.1000] snippet 3
4. [session=sess-c title=\"2023/05/22\" entry=e000006 role=user bm25=-1.5000] snippet 4";
        assert_eq!(
            parse_ranked_sessions(out),
            vec!["sess-b", "sess-a", "sess-c"]
        );
    }

    #[test]
    fn score_retrieval_computes_standard_recall_hit_and_mrr() {
        let ranked = vec![
            "distractor-1".to_owned(),
            "gold-a".to_owned(),
            "distractor-2".to_owned(),
            "gold-b".to_owned(),
        ];
        let gold: HashSet<&str> = ["gold-a", "gold-b"].into_iter().collect();
        let (r1, r5, h1, h5, rr) = score_retrieval(&ranked, &gold);
        assert!((r1 - 0.0).abs() < 1e-9);
        assert!((r5 - 1.0).abs() < 1e-9);
        assert!((h1 - 0.0).abs() < 1e-9);
        assert!((h5 - 1.0).abs() < 1e-9);
        assert!((rr - 0.5).abs() < 1e-9);
    }
}
