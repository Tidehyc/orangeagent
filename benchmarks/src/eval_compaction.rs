use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use async_trait::async_trait;
use orangeagent_ai::{ContentBlock, Message, PricingCatalog, Role};
use orangeagent_context::{
    ClosureViolation, CompactionConfig, CompactionOutcome, CompactionSummarizer, CompactionSummary,
    ContextError, DeterministicFallbackSummarizer, SpillConfig, SummarizeOptions,
    compact_if_needed, compact_if_needed_with_options, dehydrate_tail_group_for_ptl,
    estimate_messages_tokens, estimate_text_tokens, find_atomic_split_index,
    is_compaction_summary_message, spill_tool_output, truncate_head_for_ptl_retry,
    validate_tool_call_closure,
};
use orangeagent_core::{Tool, ToolContext};
use orangeagent_spine::session::jsonl::SESSION_SCHEMA_VERSION;
use orangeagent_spine::{EntryKind, MemorySearchTool, SessionEntry, SqliteSessionIndex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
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

/// Default location of the real OpenHands coding trajectories JSONL produced by
/// `benchmarks/scripts/prepare_datasets.py`.
pub fn default_openhands_trajectories_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("ORANGEAGENT_OPENHANDS_PATH")
        && !override_path.trim().is_empty()
    {
        return PathBuf::from(override_path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/openhands_trajectories.jsonl")
}

/// Real coding-agent trajectory compaction, spill-to-disk, and atomic closure metrics
/// measured on `SWE-Gym/OpenHands-Sampled-Trajectories`.
#[derive(Debug, Clone, Serialize)]
pub struct OpenHandsCompactionReport {
    pub dataset_name: String,
    pub trajectories_evaluated: usize,
    pub total_messages_replayed: usize,
    pub total_tool_calls: usize,
    pub spilled_tool_outputs: usize,
    pub raw_tool_bytes: usize,
    pub inlined_tool_bytes_after_spill: usize,
    pub spill_byte_reduction_pct: f64,
    pub compactions_triggered: usize,
    pub orphaned_tool_call_ids: usize,
    pub tokens_before_compactions: u64,
    pub tokens_after_compactions: u64,
    pub avg_compaction_reduction_pct: f64,
    pub unique_edited_files_total: usize,
    pub fallback_edited_files_recalled: usize,
    pub fallback_key_file_recall_pct: f64,
    pub naive_truncation_protocol_errors: usize,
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
    /// Natural-language raw question passed directly to `MemorySearchTool` (`AND->OR` fallback).
    pub raw_implicit_and_recall_at_5_pct: f64,
    pub raw_implicit_and_zero_hit_rate_pct: f64,
    pub per_type: Vec<QuestionTypeRetrievalMetrics>,
}

/// Phase M2 real-dataset compaction & memory retrieval evaluation report:
/// 1. Real OpenHands multi-turn coding trajectories (`spill_tool_output` + `compact_if_needed`)
/// 2. Real LongMemEval-S full-haystack SQLite FTS5 (`MemorySearchTool`) retrieval
#[derive(Debug, Clone, Serialize)]
pub struct CompactionEvalReport {
    pub openhands: OpenHandsCompactionReport,
    pub longmemeval: LongMemEvalRetrievalReport,
}

/// Run the full OpenHands compaction + LongMemEval-S retrieval evaluation from default paths.
pub async fn run_compaction_eval() -> CompactionEvalReport {
    let oh_path = default_openhands_trajectories_path();
    let lm_path = default_longmemeval_sample_path();
    run_compaction_eval_from_paths(&oh_path, &lm_path)
        .await
        .unwrap_or_else(|err| {
            panic!(
                "Failed to load compaction/retrieval datasets ({}, {}): {err}\n\
                 Run `python3 benchmarks/scripts/prepare_datasets.py` first to download & slice datasets.",
                oh_path.display(),
                lm_path.display()
            )
        })
}

/// Run OpenHands compaction stress + LongMemEval-S retrieval against explicit dataset paths.
pub async fn run_compaction_eval_from_paths(
    openhands_path: &Path,
    longmemeval_path: &Path,
) -> Result<CompactionEvalReport, String> {
    let openhands = run_openhands_compaction_eval(openhands_path).await?;
    let longmemeval = run_longmemeval_retrieval(longmemeval_path).await?;
    Ok(CompactionEvalReport {
        openhands,
        longmemeval,
    })
}

/// Offline pure-mechanism compaction checks used only when open-source datasets
/// have not been downloaded on a bare cold clone.
#[allow(clippy::cast_precision_loss)]
pub async fn run_compaction_mechanism_checks() -> (usize, usize, usize, usize, f64, usize) {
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
        let id = format!("mech_call_{r}");
        history.push(Message::user(format!("patch round {r}")));
        history.push(Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolCall {
                id: id.clone(),
                name: "edit".to_owned(),
                arguments: json!({ "path": format!("src/mod_{r}.rs") }),
            }],
        });
        history.push(Message::tool_result(
            id,
            format!("updated src/mod_{r}.rs: {}", "x".repeat(500)),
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
                messages: compacted,
                ..
            } => {
                compactions += 1;
                if validate_tool_call_closure(&compacted).is_err() {
                    violations += 1;
                }
                history = compacted;
            }
            CompactionOutcome::PassThrough { .. } => {
                if validate_tool_call_closure(&history).is_err() {
                    violations += 1;
                }
            }
        }
    }

    let summary = summarizer
        .summarize(&history, CancellationToken::new())
        .await
        .expect("summarize");
    let recall = if summary.modified_files.is_empty() {
        0.0
    } else {
        100.0
    };
    let naive_errs = usize::from(matches!(
        validate_tool_call_closure(&history[history.len().saturating_sub(2)..]),
        Err(ClosureViolation::LeadingToolMessage { .. }
            | ClosureViolation::OrphanedToolResult { .. })
    ));

    (rounds, compactions, violations, 1, recall, naive_errs)
}

#[derive(Debug, Deserialize)]
struct OpenHandsTrajectoryRecord {
    instance_id: String,
    messages: Vec<OpenHandsRawMessage>,
}

#[derive(Debug, Deserialize)]
struct OpenHandsRawMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<OpenHandsRawToolCall>>,
}

#[derive(Debug, Deserialize)]
struct OpenHandsRawToolCall {
    id: String,
    function: OpenHandsRawFunction,
}

#[derive(Debug, Deserialize)]
struct OpenHandsRawFunction {
    name: String,
    #[serde(default)]
    arguments: Option<String>,
}

pub(crate) struct PreparedOpenHandsTrajectory {
    pub instance_id: String,
    pub system_tokens: u64,
    pub messages: Vec<Message>,
    pub edited_files_truth: BTreeSet<String>,
}

pub(crate) struct PreparedOpenHandsDataset {
    pub trajectories: Vec<PreparedOpenHandsTrajectory>,
    pub total_messages: usize,
    pub total_tool_calls: usize,
    pub spilled_tool_outputs: usize,
    pub raw_tool_bytes: usize,
    pub inlined_tool_bytes_after_spill: usize,
    pub _spill_dir: tempfile::TempDir,
}

pub(crate) fn load_prepared_openhands_trajectories(
    jsonl_path: &Path,
) -> Result<PreparedOpenHandsDataset, String> {
    let raw = std::fs::read_to_string(jsonl_path)
        .map_err(|err| format!("unable to read {}: {err}", jsonl_path.display()))?;

    let mut records = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: OpenHandsTrajectoryRecord = serde_json::from_str(trimmed).map_err(|err| {
            format!(
                "invalid OpenHands JSONL at line {} of {}: {err}",
                idx + 1,
                jsonl_path.display()
            )
        })?;
        records.push(rec);
    }
    if records.is_empty() {
        return Err("OpenHands trajectories JSONL contains zero records".to_owned());
    }

    let spill_dir = tempfile::tempdir().map_err(|e| format!("tempdir failed: {e}"))?;
    let spill_cfg = SpillConfig::default();

    let mut trajectories = Vec::with_capacity(records.len());
    let mut total_messages = 0usize;
    let mut total_tool_calls = 0usize;
    let mut spilled_tool_outputs = 0usize;
    let mut raw_tool_bytes = 0usize;
    let mut inlined_tool_bytes_after_spill = 0usize;

    for (traj_idx, rec) in records.into_iter().enumerate() {
        let mut system_tokens = 0_u64;
        let mut full_spilled_messages: Vec<Message> = Vec::new();
        let mut edited_files_truth: BTreeSet<String> = BTreeSet::new();

        for (msg_idx, raw_msg) in rec.messages.iter().enumerate() {
            if raw_msg.role == "system" {
                if let Some(text) = raw_msg.content.as_deref() {
                    system_tokens = system_tokens.saturating_add(estimate_text_tokens(text));
                }
                continue;
            }

            let converted = convert_openhands_message(
                raw_msg,
                spill_dir.path(),
                &format!("oh_{traj_idx}"),
                msg_idx,
                &spill_cfg,
                &mut total_tool_calls,
                &mut spilled_tool_outputs,
                &mut raw_tool_bytes,
                &mut inlined_tool_bytes_after_spill,
                &mut edited_files_truth,
            )?;
            if let Some(msg) = converted {
                full_spilled_messages.push(msg);
            }
        }

        total_messages += full_spilled_messages.len();
        trajectories.push(PreparedOpenHandsTrajectory {
            instance_id: rec.instance_id,
            system_tokens,
            messages: full_spilled_messages,
            edited_files_truth,
        });
    }

    Ok(PreparedOpenHandsDataset {
        trajectories,
        total_messages,
        total_tool_calls,
        spilled_tool_outputs,
        raw_tool_bytes,
        inlined_tool_bytes_after_spill,
        _spill_dir: spill_dir,
    })
}

/// Replay real OpenHands coding trajectories turn-by-turn through `spill_tool_output`,
/// `compact_if_needed`, `validate_tool_call_closure`, and `DeterministicFallbackSummarizer`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
async fn run_openhands_compaction_eval(
    jsonl_path: &Path,
) -> Result<OpenHandsCompactionReport, String> {
    let dataset = load_prepared_openhands_trajectories(jsonl_path)?;
    let compaction_cfg = CompactionConfig {
        context_window: 16_000,
        watermark_ratio: 0.75,
        protected_tail_ratio: 0.25,
        min_protected_groups: 2,
    };
    let summarizer = DeterministicFallbackSummarizer;

    let total_messages_replayed = dataset.total_messages;
    let total_tool_calls = dataset.total_tool_calls;
    let spilled_tool_outputs = dataset.spilled_tool_outputs;
    let raw_tool_bytes = dataset.raw_tool_bytes;
    let inlined_tool_bytes_after_spill = dataset.inlined_tool_bytes_after_spill;
    let mut compactions_triggered = 0usize;
    let mut orphaned_tool_call_ids = 0usize;
    let mut tokens_before_compactions = 0_u64;
    let mut tokens_after_compactions = 0_u64;
    let mut unique_edited_files_total = 0usize;
    let mut fallback_edited_files_recalled = 0usize;
    let mut naive_truncation_protocol_errors = 0usize;
    let trajectories_evaluated = dataset.trajectories.len();

    for traj in dataset.trajectories {
        let system_tokens = traj.system_tokens;
        let full_spilled_messages = traj.messages;
        let edited_files_truth = traj.edited_files_truth;

        // 1. Evaluate DeterministicFallbackSummarizer on the complete real trajectory.
        if !edited_files_truth.is_empty() {
            let summary = summarizer
                .summarize(&full_spilled_messages, CancellationToken::new())
                .await
                .map_err(|e| format!("fallback summarize {} failed: {e}", traj.instance_id))?;
            let extracted: HashSet<&str> =
                summary.modified_files.iter().map(String::as_str).collect();
            unique_edited_files_total += edited_files_truth.len();
            fallback_edited_files_recalled += edited_files_truth
                .iter()
                .filter(|p| extracted.contains(p.as_str()))
                .count();
        }

        // 2. Verify naive fixed-tail slicing breaks real OpenHands tool_call/tool_result closure.
        if full_spilled_messages.len() >= 10 {
            let mut broke = false;
            for tail_len in [3usize, 5, 7] {
                let cut = full_spilled_messages.len().saturating_sub(tail_len);
                if matches!(
                    validate_tool_call_closure(&full_spilled_messages[cut..]),
                    Err(ClosureViolation::LeadingToolMessage { .. }
                        | ClosureViolation::OrphanedToolResult { .. })
                ) {
                    broke = true;
                    break;
                }
            }
            if broke {
                naive_truncation_protocol_errors += 1;
            }
        }

        // 3. Replay turn-by-turn with live atomic-closure `compact_if_needed`.
        let mut live_history: Vec<Message> = Vec::new();
        let mut pending_calls: HashSet<String> = HashSet::new();

        for msg in full_spilled_messages {
            for block in &msg.content {
                match block {
                    ContentBlock::ToolCall { id, .. } => {
                        pending_calls.insert(id.clone());
                    }
                    ContentBlock::ToolResult { tool_call_id, .. } => {
                        pending_calls.remove(tool_call_id);
                    }
                    _ => {}
                }
            }
            live_history.push(msg);

            // Trigger compaction check only at closed turn boundaries (matching AgentLoop).
            if pending_calls.is_empty() {
                match compact_if_needed(
                    &live_history,
                    system_tokens,
                    None,
                    false,
                    &compaction_cfg,
                    &summarizer,
                    CancellationToken::new(),
                )
                .await
                .map_err(|e| format!("compact_if_needed {} failed: {e}", traj.instance_id))?
                {
                    CompactionOutcome::Compacted {
                        messages: compacted,
                        record,
                    } => {
                        compactions_triggered += 1;
                        tokens_before_compactions =
                            tokens_before_compactions.saturating_add(record.tokens_before);
                        tokens_after_compactions =
                            tokens_after_compactions.saturating_add(record.tokens_after);
                        if validate_tool_call_closure(&compacted).is_err() {
                            orphaned_tool_call_ids += 1;
                        }
                        live_history = compacted;
                    }
                    CompactionOutcome::PassThrough { .. } => {
                        if validate_tool_call_closure(&live_history).is_err() {
                            orphaned_tool_call_ids += 1;
                        }
                    }
                }
            }
        }
    }

    let spill_byte_reduction_pct = if raw_tool_bytes > 0 {
        ((raw_tool_bytes.saturating_sub(inlined_tool_bytes_after_spill)) as f64
            / raw_tool_bytes as f64)
            * 100.0
    } else {
        0.0
    };
    let avg_compaction_reduction_pct = if tokens_before_compactions > 0 {
        ((tokens_before_compactions.saturating_sub(tokens_after_compactions)) as f64
            / tokens_before_compactions as f64)
            * 100.0
    } else {
        0.0
    };
    let fallback_key_file_recall_pct = if unique_edited_files_total > 0 {
        (fallback_edited_files_recalled as f64 / unique_edited_files_total as f64) * 100.0
    } else {
        0.0
    };

    Ok(OpenHandsCompactionReport {
        dataset_name: "SWE-Gym/OpenHands-Sampled-Trajectories (15 long real coding trajectories)"
            .to_owned(),
        trajectories_evaluated,
        total_messages_replayed,
        total_tool_calls,
        spilled_tool_outputs,
        raw_tool_bytes,
        inlined_tool_bytes_after_spill,
        spill_byte_reduction_pct,
        compactions_triggered,
        orphaned_tool_call_ids,
        tokens_before_compactions,
        tokens_after_compactions,
        avg_compaction_reduction_pct,
        unique_edited_files_total,
        fallback_edited_files_recalled,
        fallback_key_file_recall_pct,
        naive_truncation_protocol_errors,
    })
}

/// Map one OpenHands message (`user`, `assistant` + stringified `tool_calls`, `tool`)
/// onto native `orangeagent_ai::Message` and apply real `spill_tool_output`.
#[allow(clippy::too_many_arguments)]
fn convert_openhands_message(
    raw: &OpenHandsRawMessage,
    spill_root: &Path,
    turn_tag: &str,
    msg_idx: usize,
    spill_cfg: &SpillConfig,
    total_tool_calls: &mut usize,
    spilled_tool_outputs: &mut usize,
    raw_tool_bytes: &mut usize,
    inlined_tool_bytes_after_spill: &mut usize,
    edited_files_truth: &mut BTreeSet<String>,
) -> Result<Option<Message>, String> {
    match raw.role.as_str() {
        "user" => {
            let text = raw.content.clone().unwrap_or_default();
            if text.trim().is_empty() {
                return Ok(None);
            }
            Ok(Some(Message::user(text)))
        }
        "assistant" => {
            let mut blocks = Vec::new();
            if let Some(text) = raw.content.as_deref()
                && !text.trim().is_empty()
            {
                blocks.push(ContentBlock::Text {
                    text: text.to_owned(),
                });
            }
            if let Some(calls) = &raw.tool_calls {
                for tc in calls {
                    *total_tool_calls += 1;
                    let (mapped_name, parsed_args) =
                        map_openhands_tool_call(&tc.function, edited_files_truth);
                    blocks.push(ContentBlock::ToolCall {
                        id: tc.id.clone(),
                        name: mapped_name,
                        arguments: parsed_args,
                    });
                }
            }
            if blocks.is_empty() {
                return Ok(None);
            }
            Ok(Some(Message {
                role: Role::Assistant,
                content: blocks,
            }))
        }
        "tool" => {
            let call_id = raw
                .tool_call_id
                .clone()
                .unwrap_or_else(|| format!("orphan_{msg_idx}"));
            let content = raw.content.as_deref().unwrap_or("");
            *raw_tool_bytes += content.len();

            let spilled = spill_tool_output(
                spill_root,
                turn_tag,
                &format!("c{msg_idx}_{call_id}"),
                content,
                spill_cfg,
            )
            .map_err(|e| format!("spill_tool_output failed: {e}"))?;
            if spilled.spilled_path.is_some() {
                *spilled_tool_outputs += 1;
            }
            *inlined_tool_bytes_after_spill += spilled.inline_content.len();

            let is_error = content.contains("Traceback (most recent call last)")
                || content.contains("ERROR:")
                || content.starts_with("Error:");
            Ok(Some(Message::tool_result(
                call_id,
                spilled.inline_content,
                is_error,
            )))
        }
        _ => Ok(None),
    }
}

/// Normalize OpenHands tool names (`str_replace_editor`, `execute_bash`) onto OrangeAgent's
/// native tool names (`read`, `write`, `edit`, `bash`) and collect ground-truth edited paths.
fn map_openhands_tool_call(
    func: &OpenHandsRawFunction,
    edited_files_truth: &mut BTreeSet<String>,
) -> (String, Value) {
    let parsed_args: Value = func
        .arguments
        .as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .unwrap_or_else(|| json!({}));

    let mapped_name = match func.name.as_str() {
        "str_replace_editor" => match parsed_args.get("command").and_then(Value::as_str) {
            Some("create") => {
                if let Some(p) = parsed_args.get("path").and_then(Value::as_str)
                    && !p.trim().is_empty()
                {
                    edited_files_truth.insert(p.trim().to_owned());
                }
                "write".to_owned()
            }
            Some("str_replace" | "insert" | "undo_edit") => {
                if let Some(p) = parsed_args.get("path").and_then(Value::as_str)
                    && !p.trim().is_empty()
                {
                    edited_files_truth.insert(p.trim().to_owned());
                }
                "edit".to_owned()
            }
            _ => "read".to_owned(),
        },
        "execute_bash" => "bash".to_owned(),
        other => other.to_owned(),
    };

    (mapped_name, parsed_args)
}

#[derive(Debug, Deserialize)]
pub(crate) struct LongMemEvalItem {
    pub(crate) question_id: String,
    pub(crate) question_type: String,
    pub(crate) question: String,
    pub(crate) answer_session_ids: Vec<String>,
    pub(crate) haystack_session_ids: Vec<String>,
    #[serde(default)]
    pub(crate) haystack_dates: Vec<String>,
    pub(crate) haystack_sessions: Vec<Vec<LongMemTurn>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct LongMemTurn {
    pub(crate) role: String,
    pub(crate) content: String,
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

        // 2. Natural-language raw question directly into `MemorySearchTool` (`AND->OR` fallback).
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
pub(crate) fn write_jsonl_session(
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
pub(crate) fn parse_ranked_sessions(tool_output: &str) -> Vec<String> {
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
pub(crate) fn score_retrieval(
    ranked: &[String],
    gold: &HashSet<&str>,
) -> (f64, f64, f64, f64, f64) {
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
pub(crate) fn build_keyword_or_query(question: &str) -> String {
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

/// Per-round constraint survival metrics for the 3-round compaction decay benchmark.
#[derive(Debug, Clone, Serialize)]
pub struct RoundSurvivalMetrics {
    pub round: usize,
    pub constraints_retained: usize,
    pub constraints_total: usize,
    pub survival_pct: f64,
}

/// Aggregated metrics for one strategy arm across all cases and 3 compaction rounds.
#[derive(Debug, Clone, Serialize)]
pub struct MultiRoundDecayStrategyReport {
    pub strategy: String,
    pub rounds: Vec<RoundSurvivalMetrics>,
    pub round_1_to_3_delta_pp: f64,
    pub summarizer_calls: usize,
    pub summarizer_input_tokens: u64,
    pub frozen_spans_rewritten: usize,
    pub closure_violations: usize,
}

/// 3-round consecutive compaction decay benchmark comparing `v4` flat recompaction vs `v5`
/// Span-frozen + Sticky Ledger across `compaction_constraints_probe.jsonl`.
#[derive(Debug, Clone, Serialize)]
pub struct MultiRoundDecayReport {
    pub dataset_path: String,
    pub cases_evaluated: usize,
    pub total_constraints: usize,
    pub v4_flat_lossy: MultiRoundDecayStrategyReport,
    pub v5_span_sticky_lossy: MultiRoundDecayStrategyReport,
    pub v4_flat_fallback: MultiRoundDecayStrategyReport,
    pub v5_span_sticky_fallback: MultiRoundDecayStrategyReport,
}

struct LossyRecompactionSummarizer {
    case_constraints: Vec<String>,
    calls: AtomicUsize,
    input_tokens: AtomicU64,
    frozen_spans_rewritten: AtomicUsize,
}

impl LossyRecompactionSummarizer {
    fn new(case_constraints: Vec<String>) -> Self {
        Self {
            case_constraints,
            calls: AtomicUsize::new(0),
            input_tokens: AtomicU64::new(0),
            frozen_spans_rewritten: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl CompactionSummarizer for LossyRecompactionSummarizer {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.input_tokens
            .fetch_add(estimate_messages_tokens(prefix_messages), Ordering::Relaxed);

        let contains_prior_summary = prefix_messages.iter().any(|m| {
            let text = m.text_content();
            text.contains("[Compaction Summary]") || text.contains("<!-- orangeagent:span ")
        });
        if contains_prior_summary {
            self.frozen_spans_rewritten.fetch_add(1, Ordering::Relaxed);
        }

        let mut summary = DeterministicFallbackSummarizer
            .summarize(prefix_messages, cancel)
            .await?;

        // Realistic LLM simulation: Round 1 captures all Turn #0 constraints accurately,
        // while subsequent flat re-summarizations or later-turn batches forget earlier rules.
        let has_turn0_raw = !contains_prior_summary
            && prefix_messages
                .iter()
                .any(|m| !m.text_content().starts_with("Exploration round "));
        if has_turn0_raw {
            summary.hard_constraints.clone_from(&self.case_constraints);
        } else {
            summary.hard_constraints.clear();
        }
        Ok(summary)
    }
}

struct CountingFallbackSummarizer {
    calls: AtomicUsize,
    input_tokens: AtomicU64,
    frozen_spans_rewritten: AtomicUsize,
}

impl CountingFallbackSummarizer {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            input_tokens: AtomicU64::new(0),
            frozen_spans_rewritten: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl CompactionSummarizer for CountingFallbackSummarizer {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.input_tokens
            .fetch_add(estimate_messages_tokens(prefix_messages), Ordering::Relaxed);
        if prefix_messages.iter().any(|m| {
            let text = m.text_content();
            text.contains("[Compaction Summary]") || text.contains("<!-- orangeagent:span ")
        }) {
            self.frozen_spans_rewritten.fetch_add(1, Ordering::Relaxed);
        }
        DeterministicFallbackSummarizer
            .summarize(prefix_messages, cancel)
            .await
    }
}

fn build_probe_initial_messages(turns: &[crate::eval_compaction_judge::ProbeTurn]) -> Vec<Message> {
    turns
        .iter()
        .map(|t| match t.role.as_str() {
            "assistant" => Message::assistant_text(&t.content),
            "system" => Message::system(&t.content),
            _ => Message::user(&t.content),
        })
        .collect()
}

fn append_filler_exploration_turn(history: &mut Vec<Message>, round: usize) {
    let call_id = format!("decay_read_r{round}");
    history.push(Message::user(format!(
        "Exploration round {round}: inspect src/module_{round}.rs and verify build."
    )));
    history.push(Message {
        role: Role::Assistant,
        content: vec![ContentBlock::ToolCall {
            id: call_id.clone(),
            name: "read".to_owned(),
            arguments: json!({ "path": format!("src/module_{round}.rs") }),
        }],
    });
    history.push(Message::tool_result(
        call_id,
        format!(
            "fn module_{round}_helper() {{ /* {} */ }}",
            "log_line ".repeat(24)
        ),
        false,
    ));
    history.push(Message::assistant_text(format!(
        "Inspected src/module_{round}.rs; continuing to next step."
    )));
}

#[allow(clippy::cast_precision_loss)]
fn finalize_decay_strategy(
    strategy: &str,
    retained_per_round: [usize; 3],
    total_constraints: usize,
    calls: usize,
    input_tokens: u64,
    frozen_spans_rewritten: usize,
    closure_violations: usize,
) -> MultiRoundDecayStrategyReport {
    let rounds: Vec<RoundSurvivalMetrics> = (0..3)
        .map(|idx| {
            let retained = retained_per_round[idx];
            let pct = if total_constraints == 0 {
                0.0
            } else {
                (retained as f64) * 100.0 / (total_constraints as f64)
            };
            RoundSurvivalMetrics {
                round: idx + 1,
                constraints_retained: retained,
                constraints_total: total_constraints,
                survival_pct: pct,
            }
        })
        .collect();
    let delta = rounds[2].survival_pct - rounds[0].survival_pct;
    MultiRoundDecayStrategyReport {
        strategy: strategy.to_owned(),
        rounds,
        round_1_to_3_delta_pp: delta,
        summarizer_calls: calls,
        summarizer_input_tokens: input_tokens,
        frozen_spans_rewritten,
        closure_violations,
    }
}

/// Run the 3-round consecutive compaction decay benchmark against
/// `benchmarks/data/compaction_constraints_probe.jsonl`.
pub async fn run_multi_round_decay_bench_default() -> Result<MultiRoundDecayReport, String> {
    let path = crate::eval_compaction_judge::default_constraints_probe_path();
    run_multi_round_decay_bench(&path).await
}

/// Run the 3-round consecutive compaction decay benchmark from an explicit probe path.
#[allow(clippy::too_many_lines)]
pub async fn run_multi_round_decay_bench(
    probe_path: &Path,
) -> Result<MultiRoundDecayReport, String> {
    let cases = crate::eval_compaction_judge::load_constraint_probe_cases(probe_path)?;
    let total_constraints: usize = cases.iter().map(|c| c.constraints.len()).sum();

    let mut v4_lossy_retained = [0usize; 3];
    let mut v4_lossy_calls = 0usize;
    let mut v4_lossy_tokens = 0u64;
    let mut v4_lossy_rewrites = 0usize;
    let mut v4_lossy_violations = 0usize;

    let mut v5_lossy_retained = [0usize; 3];
    let mut v5_lossy_calls = 0usize;
    let mut v5_lossy_tokens = 0u64;
    let mut v5_lossy_rewrites = 0usize;
    let mut v5_lossy_violations = 0usize;

    let mut v4_fb_retained = [0usize; 3];
    let mut v4_fb_calls = 0usize;
    let mut v4_fb_tokens = 0u64;
    let mut v4_fb_rewrites = 0usize;
    let mut v4_fb_violations = 0usize;

    let mut v5_fb_retained = [0usize; 3];
    let mut v5_fb_calls = 0usize;
    let mut v5_fb_tokens = 0u64;
    let mut v5_fb_rewrites = 0usize;
    let mut v5_fb_violations = 0usize;

    let cfg = CompactionConfig {
        context_window: 100_000,
        watermark_ratio: 0.75,
        protected_tail_ratio: 0.10,
        min_protected_groups: 1,
    };

    for case in &cases {
        let initial = build_probe_initial_messages(&case.turns);
        let gt_texts: Vec<String> = case.constraints.iter().map(|c| c.text.clone()).collect();

        // 1. v4 flat recompaction (lossy LLM simulation)
        {
            let mut history = initial.clone();
            let summarizer = LossyRecompactionSummarizer::new(gt_texts.clone());
            for (round, slot) in v4_lossy_retained.iter_mut().enumerate() {
                append_filler_exploration_turn(&mut history, round + 1);
                let split_idx = find_atomic_split_index(
                    &history,
                    cfg.protected_tail_tokens(),
                    cfg.min_protected_groups,
                )
                .or_else(|| find_atomic_split_index(&history, 0, 1))
                .ok_or_else(|| format!("v4_lossy split failed on {}", case.instance_id))?;
                let summary = summarizer
                    .summarize(&history[..split_idx], CancellationToken::new())
                    .await
                    .map_err(|e| format!("v4_lossy summarize failed: {e}"))?;
                let mut next = vec![Message::user(summary.render_markdown())];
                next.extend(history[split_idx..].iter().cloned());
                if validate_tool_call_closure(&next).is_err() {
                    v4_lossy_violations += 1;
                }
                history = next;
                let summary_text = history[0].text_content();
                *slot += case
                    .constraints
                    .iter()
                    .filter(|c| crate::eval_compaction_judge::check_rule_retained(&summary_text, c))
                    .count();
            }
            v4_lossy_calls += summarizer.calls.load(Ordering::Relaxed);
            v4_lossy_tokens += summarizer.input_tokens.load(Ordering::Relaxed);
            v4_lossy_rewrites += summarizer.frozen_spans_rewritten.load(Ordering::Relaxed);
        }

        // 2. v5 span-frozen + sticky ledger (lossy LLM simulation)
        {
            let mut history = initial.clone();
            let summarizer = LossyRecompactionSummarizer::new(gt_texts);
            for (round, slot) in v5_lossy_retained.iter_mut().enumerate() {
                append_filler_exploration_turn(&mut history, round + 1);
                let outcome = compact_if_needed_with_options(
                    &history,
                    0,
                    None,
                    true,
                    &cfg,
                    &summarizer,
                    CancellationToken::new(),
                    0,
                    &SummarizeOptions::default(),
                )
                .await
                .map_err(|e| format!("v5_lossy compact failed: {e}"))?;
                if let CompactionOutcome::Compacted { messages, .. } = outcome {
                    history = messages;
                }
                if validate_tool_call_closure(&history).is_err() {
                    v5_lossy_violations += 1;
                }
                let summary_text = history[0].text_content();
                *slot += case
                    .constraints
                    .iter()
                    .filter(|c| crate::eval_compaction_judge::check_rule_retained(&summary_text, c))
                    .count();
            }
            v5_lossy_calls += summarizer.calls.load(Ordering::Relaxed);
            v5_lossy_tokens += summarizer.input_tokens.load(Ordering::Relaxed);
            v5_lossy_rewrites += summarizer.frozen_spans_rewritten.load(Ordering::Relaxed);
        }

        // 3. v4 flat recompaction (deterministic fallback)
        {
            let mut history = initial.clone();
            let summarizer = CountingFallbackSummarizer::new();
            for (round, slot) in v4_fb_retained.iter_mut().enumerate() {
                append_filler_exploration_turn(&mut history, round + 1);
                let split_idx = find_atomic_split_index(
                    &history,
                    cfg.protected_tail_tokens(),
                    cfg.min_protected_groups,
                )
                .or_else(|| find_atomic_split_index(&history, 0, 1))
                .ok_or_else(|| format!("v4_fb split failed on {}", case.instance_id))?;
                let summary = summarizer
                    .summarize(&history[..split_idx], CancellationToken::new())
                    .await
                    .map_err(|e| format!("v4_fb summarize failed: {e}"))?;
                let mut next = vec![Message::user(summary.render_markdown())];
                next.extend(history[split_idx..].iter().cloned());
                if validate_tool_call_closure(&next).is_err() {
                    v4_fb_violations += 1;
                }
                history = next;
                let summary_text = history[0].text_content();
                *slot += case
                    .constraints
                    .iter()
                    .filter(|c| crate::eval_compaction_judge::check_rule_retained(&summary_text, c))
                    .count();
            }
            v4_fb_calls += summarizer.calls.load(Ordering::Relaxed);
            v4_fb_tokens += summarizer.input_tokens.load(Ordering::Relaxed);
            v4_fb_rewrites += summarizer.frozen_spans_rewritten.load(Ordering::Relaxed);
        }

        // 4. v5 span-frozen + sticky ledger (deterministic fallback)
        {
            let mut history = initial;
            let summarizer = CountingFallbackSummarizer::new();
            for (round, slot) in v5_fb_retained.iter_mut().enumerate() {
                append_filler_exploration_turn(&mut history, round + 1);
                let outcome = compact_if_needed_with_options(
                    &history,
                    0,
                    None,
                    true,
                    &cfg,
                    &summarizer,
                    CancellationToken::new(),
                    0,
                    &SummarizeOptions::default(),
                )
                .await
                .map_err(|e| format!("v5_fb compact failed: {e}"))?;
                if let CompactionOutcome::Compacted { messages, .. } = outcome {
                    history = messages;
                }
                if validate_tool_call_closure(&history).is_err() {
                    v5_fb_violations += 1;
                }
                let summary_text = history[0].text_content();
                *slot += case
                    .constraints
                    .iter()
                    .filter(|c| crate::eval_compaction_judge::check_rule_retained(&summary_text, c))
                    .count();
            }
            v5_fb_calls += summarizer.calls.load(Ordering::Relaxed);
            v5_fb_tokens += summarizer.input_tokens.load(Ordering::Relaxed);
            v5_fb_rewrites += summarizer.frozen_spans_rewritten.load(Ordering::Relaxed);
        }
    }

    Ok(MultiRoundDecayReport {
        dataset_path: probe_path.display().to_string(),
        cases_evaluated: cases.len(),
        total_constraints,
        v4_flat_lossy: finalize_decay_strategy(
            "v4_flat_lossy",
            v4_lossy_retained,
            total_constraints,
            v4_lossy_calls,
            v4_lossy_tokens,
            v4_lossy_rewrites,
            v4_lossy_violations,
        ),
        v5_span_sticky_lossy: finalize_decay_strategy(
            "v5_span_sticky_lossy",
            v5_lossy_retained,
            total_constraints,
            v5_lossy_calls,
            v5_lossy_tokens,
            v5_lossy_rewrites,
            v5_lossy_violations,
        ),
        v4_flat_fallback: finalize_decay_strategy(
            "v4_flat_fallback",
            v4_fb_retained,
            total_constraints,
            v4_fb_calls,
            v4_fb_tokens,
            v4_fb_rewrites,
            v4_fb_violations,
        ),
        v5_span_sticky_fallback: finalize_decay_strategy(
            "v5_span_sticky_fallback",
            v5_fb_retained,
            total_constraints,
            v5_fb_calls,
            v5_fb_tokens,
            v5_fb_rewrites,
            v5_fb_violations,
        ),
    })
}

/// Per-case result for the PTL single-group oversized `read` L3 dehydration stress test.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct PtlOversizedReadCaseReport {
    pub label: String,
    pub payload_bytes: usize,
    pub has_leading_summary: bool,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub target_budget_tokens: u64,
    pub dehydrated_results: usize,
    pub l2_truncation_returned_none: bool,
    pub closure_ok: bool,
    pub summary_and_sticky_preserved: bool,
    pub spill_file_created: bool,
    pub elapsed_ms: f64,
    pub passed: bool,
}

/// Aggregated report for PTL single-group oversized `read` stress testing.
#[derive(Debug, Clone, Serialize)]
pub struct PtlOversizedReadStressReport {
    pub cases: Vec<PtlOversizedReadCaseReport>,
    pub all_passed: bool,
}

/// Stress-test L2/L3 PTL recovery on single atomic groups containing 100KB–1MB `read` outputs.
#[allow(clippy::cast_precision_loss)]
pub fn run_ptl_oversized_read_stress() -> PtlOversizedReadStressReport {
    let specs = [
        ("pinned_summary_100kb_read", 100 * 1024, true),
        ("pinned_summary_300kb_read", 300 * 1024, true),
        ("pinned_summary_1mb_read", 1024 * 1024, true),
        ("sole_group_300kb_read", 300 * 1024, false),
    ];
    let target_budget_tokens = 2_000u64;
    let mut cases = Vec::with_capacity(specs.len());

    for (label, payload_bytes, has_leading_summary) in specs {
        let dir = tempfile::tempdir().expect("tempdir for ptl stress");
        let mut messages = Vec::new();
        if has_leading_summary {
            messages.push(Message::user(
                "<compaction_summary>\n## Active Hard Constraints (Immutable Ledger)\n- [c1] NEVER drop auth_token_ttl=300\n\n<!-- orangeagent:span id=span-1 tier=1 entries=e000001..e000004 tokens_before=1200 created_at_ms=1 -->\n### Goal\nAudit auth token lifecycle.\n</compaction_summary>",
            ));
        }
        messages.push(Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolCall {
                id: "call_big_read".to_owned(),
                name: "read".to_owned(),
                arguments: json!({ "path": "logs/huge_trace.log" }),
            }],
        });
        let line = "2026-12-18T00:00:00Z INFO auth_worker: heartbeat ok\n";
        let repeats = (payload_bytes / line.len()).max(1);
        let mut payload = line.repeat(repeats);
        payload.truncate(payload_bytes);
        messages.push(Message::tool_result("call_big_read", payload, false));

        let tokens_before = estimate_messages_tokens(&messages);
        let start = Instant::now();
        let l2_truncation_returned_none =
            truncate_head_for_ptl_retry(&messages, 1, Some(target_budget_tokens), true).is_none();
        let dehydrated_res =
            dehydrate_tail_group_for_ptl(&messages, target_budget_tokens, Some(dir.path()), label);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        let (tokens_after, dehydrated_results, closure_ok, summary_ok, spill_ok) =
            if let Some((dehydrated, count)) = dehydrated_res {
                let t_after = estimate_messages_tokens(&dehydrated);
                let c_ok = validate_tool_call_closure(&dehydrated).is_ok();
                let s_ok = !has_leading_summary
                    || (dehydrated
                        .first()
                        .is_some_and(is_compaction_summary_message)
                        && dehydrated[0]
                            .text_content()
                            .contains("NEVER drop auth_token_ttl=300"));
                let spill_files_exist =
                    std::fs::read_dir(dir.path()).is_ok_and(|entries| entries.count() > 0);
                let spill_ref_present = dehydrated.iter().any(|m| {
                    m.content.iter().any(|b| match b {
                        ContentBlock::ToolResult { content, .. } => {
                            content.contains(&dir.path().display().to_string())
                        }
                        _ => false,
                    })
                });
                (
                    t_after,
                    count,
                    c_ok,
                    s_ok,
                    spill_files_exist && spill_ref_present,
                )
            } else {
                (tokens_before, 0, false, false, false)
            };

        let passed = l2_truncation_returned_none
            && dehydrated_results >= 1
            && tokens_after <= target_budget_tokens
            && closure_ok
            && summary_ok
            && spill_ok;

        cases.push(PtlOversizedReadCaseReport {
            label: label.to_owned(),
            payload_bytes,
            has_leading_summary,
            tokens_before,
            tokens_after,
            target_budget_tokens,
            dehydrated_results,
            l2_truncation_returned_none,
            closure_ok,
            summary_and_sticky_preserved: summary_ok,
            spill_file_created: spill_ok,
            elapsed_ms,
            passed,
        });
    }

    let all_passed = cases.iter().all(|c| c.passed);
    PtlOversizedReadStressReport { cases, all_passed }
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

    #[test]
    fn maps_openhands_str_replace_editor_commands_and_collects_edited_paths() {
        let mut edited = BTreeSet::new();
        let (name_view, _) = map_openhands_tool_call(
            &OpenHandsRawFunction {
                name: "str_replace_editor".to_owned(),
                arguments: Some(r#"{"command":"view","path":"/ws/a.py"}"#.to_owned()),
            },
            &mut edited,
        );
        assert_eq!(name_view, "read");
        assert!(edited.is_empty());

        let (name_edit, _) = map_openhands_tool_call(
            &OpenHandsRawFunction {
                name: "str_replace_editor".to_owned(),
                arguments: Some(r#"{"command":"str_replace","path":"/ws/b.py"}"#.to_owned()),
            },
            &mut edited,
        );
        assert_eq!(name_edit, "edit");
        assert!(edited.contains("/ws/b.py"));
    }
}
