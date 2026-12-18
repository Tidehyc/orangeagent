use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::future::Future;
use std::ops::Range;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use orangeagent_ai::{
    ContentBlock, LlmProvider, Message, ProviderRequest, Role, StreamEvent, TokenUsage,
    sanitize_for_provider,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::ContextError;
use crate::spill::{SpillConfig, spill_tool_output, utf8_prefix, utf8_suffix};
use crate::tokens::{
    DEFAULT_OUTPUT_RESERVE_TOKENS, available_message_budget, estimate_message_tokens,
    estimate_messages_tokens, estimate_text_tokens,
};

/// Default high-watermark ratio (`75%`) of the context window before triggering compaction.
pub const DEFAULT_WATERMARK_RATIO: f64 = 0.75;
/// Default protected tail budget (`20%`) of the context window preserved verbatim.
pub const DEFAULT_PROTECTED_TAIL_RATIO: f64 = 0.20;
/// Prompt cache TTL expiry (`60` minutes) after which zero-LLM time-based micro-compaction is safe.
pub const DEFAULT_CACHE_EXPIRY_SECS: u64 = 60 * 60;
/// Maximum consecutive compaction failures before opening the auto-compaction circuit breaker.
pub const MAX_CONSECUTIVE_COMPACTION_FAILURES: usize = 3;

const COMPACTOR_SYSTEM_PROMPT: &str =
    "You compress coding agent transcripts accurately without inventing file paths.";
const MAX_MAP_REDUCE_DEPTH: usize = 4;

type SummaryTelemetryFuture<'a> = Pin<
    Box<
        dyn Future<Output = Result<(CompactionSummary, TokenUsage, bool), ContextError>>
            + Send
            + 'a,
    >,
>;

/// Policy governing when and how much history to compact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompactionConfig {
    pub context_window: u64,
    pub watermark_ratio: f64,
    pub protected_tail_ratio: f64,
    pub min_protected_groups: usize,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            context_window: 200_000,
            watermark_ratio: DEFAULT_WATERMARK_RATIO,
            protected_tail_ratio: DEFAULT_PROTECTED_TAIL_RATIO,
            min_protected_groups: 1,
        }
    }
}

impl CompactionConfig {
    /// Token threshold at or above which compaction triggers.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn high_watermark_tokens(&self) -> u64 {
        let ratio = self.watermark_ratio.clamp(0.1, 0.98);
        ((self.context_window as f64) * ratio).round() as u64
    }

    /// Target token budget for the verbatim protected tail.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn protected_tail_tokens(&self) -> u64 {
        let ratio = self.protected_tail_ratio.clamp(0.05, 0.60);
        ((self.context_window as f64) * ratio).round() as u64
    }
}

/// Structured summary produced by a [`CompactionSummarizer`] replacing compacted history.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionSummary {
    pub goal: String,
    #[serde(default)]
    pub modified_files: Vec<String>,
    #[serde(default)]
    pub key_decisions: Vec<String>,
    #[serde(default)]
    pub hard_constraints: Vec<String>,
    #[serde(default)]
    pub pending_and_errors: Vec<String>,
    #[serde(default)]
    pub pending_tasks: Vec<String>,
    #[serde(default)]
    pub inspected_anchors: Vec<String>,
    #[serde(default)]
    pub recovered_snippets: Vec<String>,
}

impl CompactionSummary {
    /// Render into a deterministic user-message summary block that anchors the
    /// newly compacted prefix.
    pub fn render_markdown(&self) -> String {
        let mut out = String::from("[Compaction Summary]\n");
        let _ = writeln!(out, "## Current Goal\n{}\n", self.goal.trim());
        write_bullet_section(&mut out, "Modified Files", &self.modified_files);
        write_bullet_section(&mut out, "Key Decisions", &self.key_decisions);
        write_bullet_section(&mut out, "Hard Constraints", &self.hard_constraints);
        write_bullet_section(
            &mut out,
            "Pending & Unresolved Errors",
            &self.pending_and_errors,
        );
        write_bullet_section(&mut out, "Pending Tasks", &self.pending_tasks);
        if !self.inspected_anchors.is_empty() {
            write_bullet_section(
                &mut out,
                "Inspected Files & Line Anchors (Read-Tracker Valid)",
                &self.inspected_anchors,
            );
            let _ = writeln!(
                out,
                "Note: In-memory `read_tracker` hashes remain valid across compaction; \
                 prefer targeted reads or direct edits over redundant full-repo searches.\n"
            );
        }
        if !self.recovered_snippets.is_empty() {
            out.push_str("## Recovered Recent Read Snippets\n");
            for snippet in &self.recovered_snippets {
                if let Some((header, body)) = snippet.split_once('\n') {
                    out.push_str("- ");
                    out.push_str(header);
                    out.push_str("\n```text\n");
                    out.push_str(body.trim_end());
                    out.push_str("\n```\n");
                } else {
                    out.push_str("- ");
                    out.push_str(snippet);
                    out.push('\n');
                }
            }
            out.push('\n');
        }
        out.trim_end().to_string()
    }
}

fn write_bullet_section(out: &mut String, heading: &str, items: &[String]) {
    let _ = writeln!(out, "## {heading}");
    if items.is_empty() {
        let _ = writeln!(out, "- (none)\n");
        return;
    }
    for item in items {
        let _ = writeln!(out, "- {}", item.trim());
    }
    out.push('\n');
}

/// Violation detected when checking `tool_call` / `tool_result` pairing closure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClosureViolation {
    LeadingToolMessage { index: usize },
    OrphanedToolResult { index: usize, tool_call_id: String },
    UnansweredToolCall { index: usize, tool_call_id: String },
}

/// Verify that every [`ContentBlock::ToolResult`] matches an earlier [`ContentBlock::ToolCall`]
/// and every `ToolCall` is answered by a subsequent `ToolResult`.
pub fn validate_tool_call_closure(messages: &[Message]) -> Result<(), ClosureViolation> {
    let mut open_calls: HashSet<String> = HashSet::new();

    for (idx, msg) in messages.iter().enumerate() {
        if idx == 0 && msg.role == Role::Tool {
            return Err(ClosureViolation::LeadingToolMessage { index: idx });
        }
        for block in &msg.content {
            match block {
                ContentBlock::ToolCall { id, .. } => {
                    open_calls.insert(id.clone());
                }
                ContentBlock::ToolResult { tool_call_id, .. } => {
                    if !open_calls.remove(tool_call_id) {
                        return Err(ClosureViolation::OrphanedToolResult {
                            index: idx,
                            tool_call_id: tool_call_id.clone(),
                        });
                    }
                }
                ContentBlock::Text { .. } | ContentBlock::Thinking { .. } => {}
            }
        }
    }

    if let Some(dangling) = open_calls.into_iter().min() {
        return Err(ClosureViolation::UnansweredToolCall {
            index: messages.len().saturating_sub(1),
            tool_call_id: dangling,
        });
    }
    Ok(())
}

/// Partition `messages` into indivisible atomic ranges `[start..end)` such that
/// `Assistant(ToolCall...)` and all of its matching `Tool(ToolResult...)` messages
/// always belong to the exact same range.
///
/// Any range boundary `group.start` is mathematically safe as a compaction split point.
pub fn partition_atomic_groups(messages: &[Message]) -> Vec<Range<usize>> {
    let mut groups: Vec<Range<usize>> = Vec::new();
    let mut open_calls: HashSet<String> = HashSet::new();
    let mut group_start = 0usize;

    for (idx, msg) in messages.iter().enumerate() {
        if open_calls.is_empty()
            && msg.role == Role::Tool
            && let Some(prev) = groups.last_mut()
        {
            prev.end = idx + 1;
            group_start = idx + 1;
            continue;
        }

        for block in &msg.content {
            match block {
                ContentBlock::ToolCall { id, .. } => {
                    open_calls.insert(id.clone());
                }
                ContentBlock::ToolResult { tool_call_id, .. } => {
                    open_calls.remove(tool_call_id);
                }
                ContentBlock::Text { .. } | ContentBlock::Thinking { .. } => {}
            }
        }

        if open_calls.is_empty() {
            groups.push(group_start..idx + 1);
            group_start = idx + 1;
        }
    }

    if group_start < messages.len() {
        groups.push(group_start..messages.len());
    }
    groups
}

/// Find the safe message split index `split_idx` (retaining `messages[split_idx..]`
/// as the verbatim protected tail) by scanning atomic groups backward from the end.
///
/// Returns `None` when fewer than 2 atomic groups exist or when the entire history
/// fits inside `protected_tail_budget`.
pub fn find_atomic_split_index(
    messages: &[Message],
    protected_tail_budget: u64,
    min_protected_groups: usize,
) -> Option<usize> {
    let groups = partition_atomic_groups(messages);
    if groups.len() <= 1 {
        return None;
    }

    let min_groups = min_protected_groups.max(1);
    let mut tail_tokens = 0u64;
    let mut split_idx = messages.len();

    for (protected_count, group) in groups.iter().rev().enumerate() {
        let group_tokens = estimate_messages_tokens(&messages[group.clone()]);
        if protected_count >= min_groups
            && tail_tokens.saturating_add(group_tokens) > protected_tail_budget
        {
            break;
        }
        tail_tokens = tail_tokens.saturating_add(group_tokens);
        split_idx = group.start;
    }

    if split_idx == 0 || split_idx >= messages.len() {
        None
    } else {
        Some(split_idx)
    }
}

/// Pluggable summarizer used to condense compacted history prefix into [`CompactionSummary`].
#[async_trait]
pub trait CompactionSummarizer: Send + Sync {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError>;
}

/// Zero-cost deterministic offline summarizer (useful in tests and fallback paths).
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicFallbackSummarizer;

#[async_trait]
impl CompactionSummarizer for DeterministicFallbackSummarizer {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        if cancel.is_cancelled() {
            return Err(ContextError::Cancelled);
        }

        let goal = prefix_messages
            .iter()
            .find(|m| m.role == Role::User && !m.text_content().trim().is_empty())
            .map_or_else(
                || "Continue prior coding session".to_string(),
                |m| truncate_inline(&m.text_content(), 200),
            );

        let files = extract_modified_files(prefix_messages);
        let mut decisions = Vec::new();
        let mut errors = Vec::new();

        for msg in prefix_messages {
            for block in &msg.content {
                match block {
                    ContentBlock::ToolResult {
                        content,
                        is_error: true,
                        ..
                    } => {
                        errors.push(truncate_inline(content, 160));
                    }
                    ContentBlock::Text { text }
                        if msg.role == Role::Assistant && !text.trim().is_empty() =>
                    {
                        decisions.push(truncate_inline(text, 180));
                    }
                    _ => {}
                }
            }
        }

        if decisions.len() > 5 {
            decisions = decisions.split_off(decisions.len() - 5);
        }
        if errors.len() > 5 {
            errors = errors.split_off(errors.len() - 5);
        }

        let hard_constraints = extract_hard_constraints(prefix_messages);
        let inspected_anchors = extract_inspected_anchors(prefix_messages);
        let recovered_snippets = extract_recent_read_snippets(prefix_messages);

        Ok(CompactionSummary {
            goal,
            modified_files: files,
            key_decisions: decisions,
            hard_constraints,
            pending_and_errors: errors,
            pending_tasks: extract_pending_tasks(prefix_messages),
            inspected_anchors,
            recovered_snippets,
        })
    }
}

/// LLM-backed compaction summarizer routed via [`LlmProvider`] (typically `RoleModelProfile.compactor`).
#[derive(Clone)]
pub struct LlmCompactionSummarizer {
    provider: Arc<dyn LlmProvider>,
    model: String,
    context_window: Option<u64>,
}

impl LlmCompactionSummarizer {
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            context_window: None,
        }
    }

    /// Configure the compactor model's context window so oversized prefixes trigger
    /// L0 Map-Reduce chunking instead of overflowing the summarizer itself.
    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = (context_window > 0).then_some(context_window);
        self
    }

    /// Summarize `prefix_messages` and return `(summary, usage, strict_json_parsed)`.
    pub async fn summarize_with_telemetry(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<(CompactionSummary, TokenUsage, bool), ContextError> {
        self.summarize_recursive(prefix_messages, 0, cancel).await
    }

    fn summarize_recursive<'a>(
        &'a self,
        prefix_messages: &'a [Message],
        depth: usize,
        cancel: CancellationToken,
    ) -> SummaryTelemetryFuture<'a> {
        Box::pin(async move {
            if cancel.is_cancelled() {
                return Err(ContextError::Cancelled);
            }
            let transcript = render_prefix_for_summary(prefix_messages);
            let Some(window) = self.context_window else {
                return self
                    .invoke_summary_prompt(build_summary_prompt(&transcript), 4_096, cancel)
                    .await;
            };

            let reserve = DEFAULT_OUTPUT_RESERVE_TOKENS.min(window / 4).max(1);
            let max_input = window.saturating_sub(reserve);
            let sys_tokens = estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
            let prompt = build_summary_prompt(&transcript);

            if sys_tokens.saturating_add(estimate_text_tokens(&prompt)) <= max_input {
                let max_out = u32::try_from(reserve).unwrap_or(4_096);
                return self.invoke_summary_prompt(prompt, max_out, cancel).await;
            }

            let groups = partition_atomic_groups(prefix_messages);
            if groups.len() >= 2 && depth < MAX_MAP_REDUCE_DEPTH {
                return self
                    .map_reduce_groups(prefix_messages, &groups, depth, max_input, reserve, cancel)
                    .await;
            }

            let boilerplate_tokens =
                sys_tokens.saturating_add(estimate_text_tokens(&build_summary_prompt("")));
            let allowed_transcript_tokens = max_input.saturating_sub(boilerplate_tokens).max(64);
            let truncated = truncate_transcript_to_fit(&transcript, allowed_transcript_tokens);
            let max_out = u32::try_from(reserve).unwrap_or(4_096);
            self.invoke_summary_prompt(build_summary_prompt(&truncated), max_out, cancel)
                .await
        })
    }

    async fn map_reduce_groups(
        &self,
        prefix_messages: &[Message],
        groups: &[Range<usize>],
        depth: usize,
        max_input: u64,
        reserve: u64,
        cancel: CancellationToken,
    ) -> Result<(CompactionSummary, TokenUsage, bool), ContextError> {
        let mid = find_balanced_group_midpoint(prefix_messages, groups);
        let split_msg_idx = groups[mid].start;
        let (left_sum, left_usage, left_strict) = self
            .summarize_recursive(&prefix_messages[..split_msg_idx], depth + 1, cancel.clone())
            .await?;
        let (right_sum, right_usage, right_strict) = self
            .summarize_recursive(&prefix_messages[split_msg_idx..], depth + 1, cancel.clone())
            .await?;

        let mut total_usage = left_usage;
        total_usage.accumulate(&right_usage);

        let sys_tokens = estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let reduce_prompt = build_reduce_summary_prompt(&left_sum, &right_sum);
        if sys_tokens.saturating_add(estimate_text_tokens(&reduce_prompt)) <= max_input {
            let max_out = u32::try_from(reserve).unwrap_or(4_096);
            let (reduced, reduce_usage, reduce_strict) = self
                .invoke_summary_prompt(reduce_prompt, max_out, cancel)
                .await?;
            total_usage.accumulate(&reduce_usage);
            return Ok((
                reduced,
                total_usage,
                left_strict && right_strict && reduce_strict,
            ));
        }

        Ok((
            merge_compaction_summaries(left_sum, right_sum),
            total_usage,
            left_strict && right_strict,
        ))
    }

    async fn invoke_summary_prompt(
        &self,
        prompt: String,
        max_tokens: u32,
        cancel: CancellationToken,
    ) -> Result<(CompactionSummary, TokenUsage, bool), ContextError> {
        let sanitized = sanitize_for_provider(&[Message::user(prompt)], self.provider.family());
        let req = ProviderRequest {
            model: self.model.clone(),
            system: Some(COMPACTOR_SYSTEM_PROMPT.to_string()),
            messages: sanitized,
            tools: Vec::new(),
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
        };

        let mut stream = self.provider.stream(req, cancel).await?;
        let mut raw_text = String::new();
        let mut usage = TokenUsage::default();
        while let Some(item) = stream.next().await {
            match item? {
                StreamEvent::TextDelta { text } => raw_text.push_str(&text),
                StreamEvent::Usage(u) => usage.accumulate(&u),
                _ => {}
            }
        }
        if raw_text.trim().is_empty() {
            return Err(ContextError::Summarizer("empty model response".to_owned()));
        }
        let (summary, strict_json) = parse_summary_with_flag(&raw_text);
        Ok((summary, usage, strict_json))
    }
}

fn build_summary_prompt(transcript: &str) -> String {
    format!(
        "Summarize the following completed conversation prefix into strict JSON with keys \
         `goal` (string), `modified_files` (string[]), `key_decisions` (string[]), \
         `hard_constraints` (string[]), and `pending_and_errors` (string[]). \
         Preserve exact verbatim full file paths in `modified_files` (do not strip leading \
         directory prefixes like `/workspace/...`), and include every created or edited file. \
         In `hard_constraints`, preserve verbatim exact line numbers, version numbers, \
         timeouts, port numbers, CLI flags, and negative/prohibition rules \
         (e.g. MUST NOT / NEVER / forbidden) without paraphrasing or dropping numbers.\n\n{transcript}"
    )
}

fn build_reduce_summary_prompt(left: &CompactionSummary, right: &CompactionSummary) -> String {
    format!(
        "Merge these two consecutive chronological conversation summaries (earlier first, later second) \
         into one strict JSON object with keys `goal`, `modified_files`, `key_decisions`, \
         `hard_constraints`, and `pending_and_errors`. Preserve all verbatim file paths and \
         hard constraints without dropping numbers or prohibitions.\n\n\
         ### Earlier Segment\n{}\n\n### Later Segment\n{}",
        left.render_markdown(),
        right.render_markdown()
    )
}

fn find_balanced_group_midpoint(messages: &[Message], groups: &[Range<usize>]) -> usize {
    let total_tokens: u64 = groups
        .iter()
        .map(|g| estimate_messages_tokens(&messages[g.clone()]))
        .sum();
    let mut left_tokens = 0u64;
    let mut best_mid = 1usize;
    let mut best_diff = u64::MAX;
    for (idx, group) in groups.iter().enumerate() {
        if idx > 0 {
            let right_tokens = total_tokens.saturating_sub(left_tokens);
            let diff = left_tokens.abs_diff(right_tokens);
            if diff < best_diff {
                best_diff = diff;
                best_mid = idx;
            }
        }
        left_tokens =
            left_tokens.saturating_add(estimate_messages_tokens(&messages[group.clone()]));
    }
    best_mid.min(groups.len() - 1)
}

fn truncate_transcript_to_fit(transcript: &str, allowed_tokens: u64) -> String {
    let marker = "\n... [transcript truncated to fit compactor window] ...\n";
    let byte_cap = usize::try_from(allowed_tokens.saturating_mul(3)).unwrap_or(usize::MAX);
    if transcript.len() <= byte_cap {
        return transcript.to_string();
    }
    let side = byte_cap.saturating_sub(marker.len()) / 2;
    let head = utf8_prefix(transcript, side);
    let tail = utf8_suffix(transcript, side);
    format!("{head}{marker}{tail}")
}

fn merge_vec_dedup(target: &mut Vec<String>, extra: Vec<String>) {
    let mut seen: HashSet<String> = target.iter().cloned().collect();
    for item in extra {
        if seen.insert(item.clone()) {
            target.push(item);
        }
    }
}

fn merge_compaction_summaries(
    mut left: CompactionSummary,
    right: CompactionSummary,
) -> CompactionSummary {
    if !right.goal.trim().is_empty() && left.goal.trim() != right.goal.trim() {
        if left.goal.trim().is_empty() {
            left.goal = right.goal;
        } else {
            left.goal = format!("{} -> {}", left.goal.trim(), right.goal.trim());
        }
    }
    merge_vec_dedup(&mut left.modified_files, right.modified_files);
    merge_vec_dedup(&mut left.key_decisions, right.key_decisions);
    merge_vec_dedup(&mut left.hard_constraints, right.hard_constraints);
    merge_vec_dedup(&mut left.pending_and_errors, right.pending_and_errors);
    merge_vec_dedup(&mut left.pending_tasks, right.pending_tasks);
    merge_vec_dedup(&mut left.inspected_anchors, right.inspected_anchors);
    merge_vec_dedup(&mut left.recovered_snippets, right.recovered_snippets);
    left
}

#[async_trait]
impl CompactionSummarizer for LlmCompactionSummarizer {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        let (summary, _, _) = self
            .summarize_with_telemetry(prefix_messages, cancel)
            .await?;
        Ok(summary)
    }
}

/// Resilient compaction summarizer that tries [`LlmCompactionSummarizer`] first and
/// automatically falls back to [`DeterministicFallbackSummarizer`] if the LLM call fails
/// or returns an empty/unusable goal.
#[derive(Clone)]
pub struct ResilientCompactionSummarizer {
    primary: LlmCompactionSummarizer,
    fallback: DeterministicFallbackSummarizer,
}

impl ResilientCompactionSummarizer {
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        Self {
            primary: LlmCompactionSummarizer::new(provider, model),
            fallback: DeterministicFallbackSummarizer,
        }
    }

    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.primary = self.primary.with_context_window(context_window);
        self
    }
}

#[async_trait]
impl CompactionSummarizer for ResilientCompactionSummarizer {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        if cancel.is_cancelled() {
            return Err(ContextError::Cancelled);
        }
        match self
            .primary
            .summarize(prefix_messages, cancel.clone())
            .await
        {
            Ok(mut summary) if !summary.goal.trim().is_empty() => {
                merge_deterministic_compaction_artifacts(&mut summary, prefix_messages);
                Ok(summary)
            }
            Ok(_) | Err(_) => self.fallback.summarize(prefix_messages, cancel).await,
        }
    }
}

/// Telemetry emitted when compaction rewrites the prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionRecord {
    pub summary: CompactionSummary,
    pub compacted_message_count: usize,
    pub kept_message_count: usize,
    pub tokens_before: u64,
    pub tokens_after: u64,
}

/// Result of evaluating [`compact_if_needed`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum CompactionOutcome {
    /// Below high watermark — zero mutation pass-through preserving 100% of Prompt Cache.
    PassThrough { estimated_tokens: u64 },
    /// Above watermark (or forced) — prefix replaced with summary + atomic protected tail.
    Compacted {
        messages: Vec<Message>,
        record: CompactionRecord,
    },
}

/// Compact `messages` only when token usage hits the `75%` high watermark (or `force == true`).
pub async fn compact_if_needed(
    messages: &[Message],
    system_and_tools_tokens: u64,
    last_known_input_tokens: Option<u64>,
    force: bool,
    config: &CompactionConfig,
    summarizer: &dyn CompactionSummarizer,
    cancel: CancellationToken,
) -> Result<CompactionOutcome, ContextError> {
    compact_if_needed_with_reserve(
        messages,
        system_and_tools_tokens,
        last_known_input_tokens,
        force,
        config,
        summarizer,
        cancel,
        0,
    )
    .await
}

/// Compact `messages` when token usage hits `high_watermark_tokens()` or exceeds
/// `config.context_window - output_reserve` (or when `force == true`), applying L1
/// post-compaction shedding if the compacted output still exceeds the message budget.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub async fn compact_if_needed_with_reserve(
    messages: &[Message],
    system_and_tools_tokens: u64,
    last_known_input_tokens: Option<u64>,
    force: bool,
    config: &CompactionConfig,
    summarizer: &dyn CompactionSummarizer,
    cancel: CancellationToken,
    output_reserve: u64,
) -> Result<CompactionOutcome, ContextError> {
    let heuristic_total =
        system_and_tools_tokens.saturating_add(estimate_messages_tokens(messages));
    let effective_tokens =
        last_known_input_tokens.map_or(heuristic_total, |known| known.max(heuristic_total));

    let max_total_tokens = config.context_window.saturating_sub(output_reserve);
    let trigger_watermark = config.high_watermark_tokens().min(max_total_tokens);
    let message_budget = available_message_budget(
        config.context_window,
        system_and_tools_tokens,
        0,
        output_reserve,
    );

    if !force && effective_tokens < trigger_watermark {
        return Ok(CompactionOutcome::PassThrough {
            estimated_tokens: effective_tokens,
        });
    }

    if !force
        && let Some((micro, compacted_count, kept_count)) = micro_compact_messages(messages, 3)
        && validate_tool_call_closure(&micro).is_ok()
    {
        let tokens_after = system_and_tools_tokens.saturating_add(estimate_messages_tokens(&micro));
        if tokens_after < config.high_watermark_tokens() && tokens_after <= max_total_tokens {
            return Ok(CompactionOutcome::Compacted {
                messages: micro,
                record: CompactionRecord {
                    summary: CompactionSummary {
                        goal:
                            "Micro-compacted stale tool outputs while preserving ToolCall history"
                                .to_owned(),
                        ..Default::default()
                    },
                    compacted_message_count: compacted_count,
                    kept_message_count: kept_count,
                    tokens_before: effective_tokens,
                    tokens_after,
                },
            });
        }
    }

    let split_idx = find_atomic_split_index(
        messages,
        config.protected_tail_tokens(),
        config.min_protected_groups,
    )
    .or_else(|| {
        if force {
            find_atomic_split_index(messages, 0, config.min_protected_groups).or_else(|| {
                (config.min_protected_groups > 1)
                    .then(|| find_atomic_split_index(messages, 0, 1))
                    .flatten()
            })
        } else {
            None
        }
    });
    let Some(split_idx) = split_idx else {
        return Ok(CompactionOutcome::PassThrough {
            estimated_tokens: effective_tokens,
        });
    };

    let mut prefix = &messages[..split_idx];
    let mut kept_tail = &messages[split_idx..];

    if let Err(err) = validate_tool_call_closure(kept_tail) {
        return Err(ContextError::ClosureViolation(format!("{err:?}")));
    }

    let mut summary = summarizer.summarize(prefix, cancel.clone()).await?;
    let mut compacted = Vec::with_capacity(1 + kept_tail.len());
    compacted.push(Message::user(summary.render_markdown()));
    compacted.extend(kept_tail.iter().cloned());

    shed_summary_to_fit(&mut summary, &mut compacted, message_budget);

    if estimate_messages_tokens(&compacted) > message_budget {
        let tail_budget = message_budget
            .saturating_sub(estimate_message_tokens(&compacted[0]))
            .min(config.protected_tail_tokens());
        let new_split = find_atomic_split_index(messages, tail_budget, 1)
            .or_else(|| find_atomic_split_index(messages, 0, 1));
        if let Some(new_split) = new_split
            && new_split > split_idx
        {
            let new_prefix = &messages[..new_split];
            let new_tail = &messages[new_split..];
            if validate_tool_call_closure(new_tail).is_ok() {
                prefix = new_prefix;
                kept_tail = new_tail;
                summary = summarizer.summarize(prefix, cancel).await?;
                compacted = Vec::with_capacity(1 + kept_tail.len());
                compacted.push(Message::user(summary.render_markdown()));
                compacted.extend(kept_tail.iter().cloned());
                shed_summary_to_fit(&mut summary, &mut compacted, message_budget);
            }
        }
    }

    if let Err(err) = validate_tool_call_closure(&compacted) {
        return Err(ContextError::ClosureViolation(format!("{err:?}")));
    }

    let tokens_after = system_and_tools_tokens.saturating_add(estimate_messages_tokens(&compacted));
    Ok(CompactionOutcome::Compacted {
        messages: compacted,
        record: CompactionRecord {
            summary,
            compacted_message_count: prefix.len(),
            kept_message_count: kept_tail.len(),
            tokens_before: effective_tokens,
            tokens_after,
        },
    })
}

fn shed_summary_to_fit(
    summary: &mut CompactionSummary,
    compacted: &mut [Message],
    message_budget: u64,
) {
    if estimate_messages_tokens(compacted) > message_budget
        && !summary.recovered_snippets.is_empty()
    {
        summary.recovered_snippets.clear();
        compacted[0] = Message::user(summary.render_markdown());
    }
    if estimate_messages_tokens(compacted) > message_budget && !summary.inspected_anchors.is_empty()
    {
        summary.inspected_anchors.clear();
        compacted[0] = Message::user(summary.render_markdown());
    }
}

fn extract_modified_files(prefix_messages: &[Message]) -> Vec<String> {
    let failed_call_ids: HashSet<&str> = prefix_messages
        .iter()
        .flat_map(|msg| msg.content.iter())
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                tool_call_id,
                is_error: true,
                ..
            } => Some(tool_call_id.as_str()),
            _ => None,
        })
        .collect();

    let mut files = Vec::new();
    let mut seen = HashSet::new();
    for msg in prefix_messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } = block
                && !failed_call_ids.contains(id.as_str())
                && matches!(name.as_str(), "write" | "edit" | "str_replace_editor")
                && let Some(path) = arguments
                    .get("path")
                    .or_else(|| arguments.get("file_path"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                && seen.insert(path.to_string())
            {
                files.push(path.to_string());
            }
        }
    }
    files
}

/// Zero-API Level-1 observation masking: keep the latest `keep_recent_groups` atomic
/// turns verbatim and fold oversized (`>240` bytes) `ToolResult` payloads in older groups
/// into compact metadata placeholders while preserving every `ToolCall` skeleton.
pub fn micro_compact_messages(
    messages: &[Message],
    keep_recent_groups: usize,
) -> Option<(Vec<Message>, usize, usize)> {
    let groups = partition_atomic_groups(messages);
    let keep = keep_recent_groups.max(1);
    if groups.len() <= keep {
        return None;
    }

    let split_group = groups.len() - keep;
    let prefix_end = groups[split_group].start;
    let prefix = &messages[..prefix_end];
    let kept_tail = &messages[prefix_end..];

    let mut call_meta: HashMap<&str, (&str, String)> = HashMap::new();
    for msg in prefix {
        for block in &msg.content {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } = block
            {
                let hint = arguments
                    .get("path")
                    .or_else(|| arguments.get("file_path"))
                    .or_else(|| arguments.get("pattern"))
                    .or_else(|| arguments.get("command"))
                    .and_then(|v| v.as_str())
                    .map_or_default(|s| format!("({})", truncate_inline(s, 80)));
                call_meta.insert(id.as_str(), (name.as_str(), hint));
            }
        }
    }

    let mut changed = false;
    let mut compacted = Vec::with_capacity(messages.len());
    for msg in prefix {
        let mut cloned = msg.clone();
        for block in &mut cloned.content {
            if let ContentBlock::ToolResult {
                tool_call_id,
                content,
                is_error,
            } = block
                && content.len() > 240
            {
                let (tool_name, hint) = call_meta
                    .get(tool_call_id.as_str())
                    .map_or(("tool", ""), |(n, h)| (*n, h.as_str()));
                let bytes = content.len();
                *content = format!(
                    "[micro-compacted {tool_name}{hint}: {bytes} bytes omitted, err={is_error}]"
                );
                changed = true;
            }
        }
        compacted.push(cloned);
    }
    compacted.extend(kept_tail.iter().cloned());

    changed.then_some((compacted, prefix.len(), kept_tail.len()))
}

/// Time-triggered zero-LLM micro-compaction: runs [`micro_compact_messages`] ONLY once
/// `elapsed_since_last_llm_call >= cache_expiry` (default 60 minutes), avoiding prefix
/// cache busting while the provider cache is still warm.
pub fn micro_compact_if_cache_expired(
    messages: &[Message],
    elapsed_since_last_llm_call: Duration,
    cache_expiry: Duration,
    keep_recent_groups: usize,
) -> Option<CompactionOutcome> {
    if elapsed_since_last_llm_call < cache_expiry {
        return None;
    }
    let (micro, compacted_count, kept_count) =
        micro_compact_messages(messages, keep_recent_groups)?;
    validate_tool_call_closure(&micro).ok()?;

    let tokens_before = estimate_messages_tokens(messages);
    let tokens_after = estimate_messages_tokens(&micro);
    Some(CompactionOutcome::Compacted {
        messages: micro,
        record: CompactionRecord {
            summary: CompactionSummary {
                goal: "Time-based micro-compaction after prompt cache expiry (0 LLM calls)"
                    .to_owned(),
                ..Default::default()
            },
            compacted_message_count: compacted_count,
            kept_message_count: kept_count,
            tokens_before,
            tokens_after,
        },
    })
}

/// Returns `true` when `msg` is a leading compaction summary / sticky-constraints
/// anchor message that L2 PTL truncation must preserve when `pin_leading_summary` is enabled.
pub fn is_compaction_summary_message(msg: &Message) -> bool {
    if msg.role != Role::User {
        return false;
    }
    let text = msg.text_content();
    let trimmed = text.trim_start();
    trimmed.starts_with("[Compaction Summary]")
        || trimmed.starts_with("## Active Hard Constraints")
        || trimmed.starts_with("<!-- orangeagent:span ")
}

/// Prompt-Too-Long (PTL) safety-net fallback: drop oldest indivisible atomic groups from
/// the head of `messages` while preserving at least 1 trailing atomic group and ensuring
/// [`validate_tool_call_closure`] remains `Ok(())`.
///
/// When `pin_leading_summary` is `true` and `groups[0]` starts with a compaction summary
/// ([`is_compaction_summary_message`]), `groups[0]` is pinned and truncation drops from
/// `groups[1]` onward, preserving the leading summary and sticky constraints.
pub fn truncate_head_for_ptl_retry(
    messages: &[Message],
    min_drop_groups: usize,
    target_tokens: Option<u64>,
    pin_leading_summary: bool,
) -> Option<Vec<Message>> {
    let groups = partition_atomic_groups(messages);
    if groups.len() <= 1 {
        return None;
    }

    let pin_first = pin_leading_summary
        && groups.first().is_some_and(|g| {
            messages[g.start..g.end]
                .first()
                .is_some_and(is_compaction_summary_message)
        });

    if pin_first {
        if groups.len() <= 2 {
            return None;
        }
        let pinned = &messages[groups[0].clone()];
        let pinned_tokens = estimate_messages_tokens(pinned);
        let droppable = groups.len() - 2;
        let mut drop_count = min_drop_groups.max(1).min(droppable);
        if let Some(budget) = target_tokens {
            while drop_count < droppable {
                let candidate_tail = &messages[groups[1 + drop_count].start..];
                if pinned_tokens.saturating_add(estimate_messages_tokens(candidate_tail)) <= budget
                {
                    break;
                }
                drop_count += 1;
            }
        }
        let tail = &messages[groups[1 + drop_count].start..];
        let mut out = Vec::with_capacity(pinned.len() + tail.len());
        out.extend_from_slice(pinned);
        out.extend_from_slice(tail);
        validate_tool_call_closure(&out).ok()?;
        return Some(out);
    }

    let mut drop_groups = min_drop_groups.max(1).min(groups.len() - 1);
    if drop_groups < groups.len() - 1
        && messages[groups[0].start].role == Role::User
        && messages[groups[drop_groups].start].role != Role::User
    {
        if let Some(next_user_group) = ((drop_groups + 1)..groups.len())
            .find(|&g| messages[groups[g].start].role == Role::User)
        {
            drop_groups = next_user_group;
        } else {
            drop_groups += 1;
        }
    }
    if let Some(budget) = target_tokens {
        while drop_groups < groups.len() - 1 {
            let candidate = &messages[groups[drop_groups].start..];
            if estimate_messages_tokens(candidate) <= budget {
                break;
            }
            drop_groups += 1;
        }
    }

    let tail = &messages[groups[drop_groups].start..];
    let mut out = Vec::with_capacity(tail.len() + 1);
    if tail.first().is_some_and(|m| m.role != Role::User) {
        out.push(Message::user(
            "[Earlier turns omitted due to prompt length limit]",
        ));
    }
    out.extend_from_slice(tail);
    validate_tool_call_closure(&out).ok()?;
    Some(out)
}

fn extract_spill_pointer(content: &str) -> Option<&str> {
    let start = content.rfind("[Full output saved to ")?;
    let rest = &content[start..];
    let end = rest.find(']')?;
    Some(&rest[..=end])
}

/// L3 PTL emergency fallback: dehydrate oversized [`ContentBlock::ToolResult`] payloads
/// inside the final atomic group in place (largest first, including `read` outputs) to
/// fit within `target_tokens` while preserving `tool_call` closure.
pub fn dehydrate_tail_group_for_ptl(
    messages: &[Message],
    target_tokens: u64,
    spill_artifacts_dir: Option<&Path>,
    turn_id: &str,
) -> Option<(Vec<Message>, usize)> {
    let last_group = partition_atomic_groups(messages).pop()?;
    let mut out = messages.to_vec();
    let mut current_tokens = estimate_messages_tokens(&out);
    if current_tokens <= target_tokens {
        return None;
    }

    let mut candidates: Vec<(usize, usize, usize)> = Vec::new();
    for msg_idx in last_group {
        for (block_idx, block) in out[msg_idx].content.iter().enumerate() {
            if let ContentBlock::ToolResult { content, .. } = block
                && !content.is_empty()
            {
                candidates.push((msg_idx, block_idx, content.len()));
            }
        }
    }
    candidates.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));

    let zero_spill_cfg = SpillConfig {
        max_inline_bytes: 0,
        max_inline_lines: 0,
        head_lines: 0,
        tail_lines: 0,
    };
    let mut dehydrated_count = 0usize;

    for (msg_idx, block_idx, old_len) in candidates {
        if current_tokens <= target_tokens {
            break;
        }
        let ContentBlock::ToolResult {
            tool_call_id,
            content,
            ..
        } = &out[msg_idx].content[block_idx]
        else {
            continue;
        };

        if old_len <= 256 {
            continue;
        }
        let existing_tokens = estimate_text_tokens(content);
        let desired_tokens =
            existing_tokens.saturating_sub(current_tokens.saturating_sub(target_tokens));
        let max_preview_bytes = usize::try_from(desired_tokens.saturating_mul(3))
            .unwrap_or(usize::MAX)
            .clamp(160, 2_048);

        let pointer = if let Some(existing_ptr) = extract_spill_pointer(content) {
            existing_ptr.to_string()
        } else if let Some(dir) = spill_artifacts_dir {
            match spill_tool_output(dir, turn_id, tool_call_id, content, &zero_spill_cfg) {
                Ok(outcome) => outcome.spilled_path.map_or_else(
                    || "[Truncated in-place due to prompt length limit]".to_string(),
                    |p| {
                        format!(
                            "[Full output saved to {}, use read/grep with offset/limit to inspect]",
                            p.display()
                        )
                    },
                ),
                Err(_) => "[Truncated in-place due to prompt length limit]".to_string(),
            }
        } else {
            "[Truncated in-place due to prompt length limit; no spill directory configured]"
                .to_string()
        };

        let overhead = pointer.len() + 96;
        let replacement = if max_preview_bytes > overhead + 64 {
            let slice_budget = (max_preview_bytes - overhead) / 2;
            let head = utf8_prefix(content, slice_budget);
            let tail = utf8_suffix(content, slice_budget);
            let omitted = old_len.saturating_sub(head.len() + tail.len());
            format!(
                "{head}\n... [PTL dehydrated: omitted {omitted} / {old_len} bytes] ...\n{tail}\n\n{pointer}"
            )
        } else {
            format!("[PTL dehydrated tool_result: {old_len} bytes omitted]\n{pointer}")
        };

        if replacement.len() < old_len && estimate_text_tokens(&replacement) < existing_tokens {
            if let ContentBlock::ToolResult { content: slot, .. } =
                &mut out[msg_idx].content[block_idx]
            {
                *slot = replacement;
            }
            current_tokens = estimate_messages_tokens(&out);
            dehydrated_count += 1;
        }
    }

    if dehydrated_count == 0 {
        return None;
    }
    validate_tool_call_closure(&out).ok()?;
    Some((out, dehydrated_count))
}

fn extract_inspected_anchors(prefix_messages: &[Message]) -> Vec<String> {
    let failed_call_ids: HashSet<&str> = prefix_messages
        .iter()
        .flat_map(|msg| msg.content.iter())
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                tool_call_id,
                is_error: true,
                ..
            } => Some(tool_call_id.as_str()),
            _ => None,
        })
        .collect();

    let mut anchors = Vec::new();
    let mut seen = HashSet::new();
    for msg in prefix_messages {
        for block in &msg.content {
            let ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } = block
            else {
                continue;
            };
            if failed_call_ids.contains(id.as_str()) {
                continue;
            }
            let entry = match name.as_str() {
                "read" => {
                    let Some(path) = arguments
                        .get("path")
                        .or_else(|| arguments.get("file_path"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                    else {
                        continue;
                    };
                    let offset = arguments.get("offset").and_then(serde_json::Value::as_u64);
                    let limit = arguments.get("limit").and_then(serde_json::Value::as_u64);
                    match (offset, limit) {
                        (Some(off), Some(lim)) if lim > 0 => {
                            format!(
                                "read:{path}:{off}-{}",
                                off.saturating_add(lim).saturating_sub(1)
                            )
                        }
                        (Some(off), _) => format!("read:{path}:{off}+"),
                        _ => format!("read:{path}"),
                    }
                }
                "grep" => {
                    let Some(pattern) = arguments
                        .get("pattern")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                    else {
                        continue;
                    };
                    let scope = arguments
                        .get("path")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|p| !p.is_empty());
                    match scope {
                        Some(p) => format!("grep:`{}` in {p}", truncate_inline(pattern, 48)),
                        None => format!("grep:`{}`", truncate_inline(pattern, 48)),
                    }
                }
                "glob" => {
                    let Some(pattern) = arguments
                        .get("pattern")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                    else {
                        continue;
                    };
                    format!("glob:`{}`", truncate_inline(pattern, 48))
                }
                _ => continue,
            };
            if seen.insert(entry.clone()) {
                anchors.push(entry);
            }
        }
    }
    if anchors.len() > 12 {
        anchors = anchors.split_off(anchors.len() - 12);
    }
    anchors
}

fn extract_recent_read_snippets(prefix_messages: &[Message]) -> Vec<String> {
    let mut ok_results: HashMap<&str, &str> = HashMap::new();
    for msg in prefix_messages {
        for block in &msg.content {
            if let ContentBlock::ToolResult {
                tool_call_id,
                content,
                is_error: false,
            } = block
                && !content.trim().is_empty()
            {
                ok_results.insert(tool_call_id.as_str(), content.as_str());
            }
        }
    }

    let mut snippets = Vec::new();
    let mut seen_paths = HashSet::new();
    for msg in prefix_messages.iter().rev() {
        for block in msg.content.iter().rev() {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } = block
                && name == "read"
                && let Some(path) = arguments
                    .get("path")
                    .or_else(|| arguments.get("file_path"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                && let Some(content) = ok_results.get(id.as_str())
                && seen_paths.insert(path.to_string())
            {
                let off = arguments
                    .get("offset")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(1);
                snippets.push(format!(
                    "[{path}:{off}]\n{}",
                    truncate_multiline_code(content, 24, 900)
                ));
                if snippets.len() >= 2 {
                    snippets.reverse();
                    return snippets;
                }
            }
        }
    }
    snippets.reverse();
    snippets
}

fn truncate_multiline_code(text: &str, max_lines: usize, max_chars: usize) -> String {
    let mut out = String::new();
    let mut truncated = false;

    for (lines_taken, line) in text.lines().enumerate() {
        if lines_taken >= max_lines {
            truncated = true;
            break;
        }
        let sep_chars = usize::from(!out.is_empty());
        if out.chars().count() + line.chars().count() + sep_chars > max_chars {
            if out.is_empty() {
                out.extend(line.chars().take(max_chars));
            }
            truncated = true;
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }

    if truncated {
        out.push_str("\n... (truncated)");
    }
    out
}

/// Merge all deterministic compaction artifacts (`modified_files`, `inspected_anchors`,
/// and `recovered_snippets`) from `prefix_messages` into `summary`.
pub fn merge_deterministic_compaction_artifacts(
    summary: &mut CompactionSummary,
    prefix_messages: &[Message],
) {
    merge_deterministic_modified_files(summary, prefix_messages);

    let mut seen_anchors: HashSet<String> = summary.inspected_anchors.iter().cloned().collect();
    for anchor in extract_inspected_anchors(prefix_messages) {
        if seen_anchors.insert(anchor.clone()) {
            summary.inspected_anchors.push(anchor);
        }
    }

    if summary.recovered_snippets.is_empty() {
        summary.recovered_snippets = extract_recent_read_snippets(prefix_messages);
    }

    let det_tasks = extract_pending_tasks(prefix_messages);
    let mut seen_tasks: HashSet<String> = summary.pending_tasks.iter().cloned().collect();
    for task in det_tasks {
        if seen_tasks.insert(task.clone()) {
            summary.pending_tasks.push(task);
        }
    }
}

fn extract_pending_tasks(prefix_messages: &[Message]) -> Vec<String> {
    let failed_call_ids: HashSet<&str> = prefix_messages
        .iter()
        .flat_map(|msg| msg.content.iter())
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                tool_call_id,
                is_error: true,
                ..
            } => Some(tool_call_id.as_str()),
            _ => None,
        })
        .collect();

    let mut latest_todos: Option<Vec<String>> = None;
    for msg in prefix_messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } = block
                && !failed_call_ids.contains(id.as_str())
                && name == "todo_write"
                && let Some(todos) = arguments.get("todos").and_then(|v| v.as_array())
            {
                let mut pending = Vec::new();
                for item in todos {
                    let status = item
                        .get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or("pending");
                    if status == "completed" {
                        continue;
                    }
                    let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let active = item
                        .get("active_form")
                        .or_else(|| item.get("activeForm"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map_or_else(String::new, |s| format!(" ({s})"));
                    pending.push(format!("[{status}] {content}{active}"));
                }
                latest_todos = Some(pending);
            }
        }
    }
    latest_todos.unwrap_or_default()
}

/// Merge deterministically extracted edited/created file paths from `prefix_messages` into
/// `summary.modified_files`, upgrading shortened relative/basename entries in-place when they
/// uniquely match a canonical path suffix and appending any missing paths without duplicates.
pub fn merge_deterministic_modified_files(
    summary: &mut CompactionSummary,
    prefix_messages: &[Message],
) {
    let deterministic = extract_modified_files(prefix_messages);
    for det_path in deterministic {
        if summary.modified_files.iter().any(|p| p == &det_path) {
            continue;
        }
        let mut upgraded = false;
        for existing in &mut summary.modified_files {
            let trimmed = existing.trim().trim_start_matches("./");
            if !trimmed.is_empty()
                && (det_path == trimmed || det_path.ends_with(&format!("/{trimmed}")))
            {
                existing.clone_from(&det_path);
                upgraded = true;
                break;
            }
        }
        if !upgraded {
            summary.modified_files.push(det_path);
        }
    }

    let mut seen = HashSet::new();
    summary.modified_files.retain(|p| seen.insert(p.clone()));
}

fn render_prefix_for_summary(prefix: &[Message]) -> String {
    let mut out = String::new();
    for msg in prefix {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let _ = writeln!(out, "[{role}]");
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    let _ = writeln!(out, "{}", truncate_inline(text, 600));
                }
                ContentBlock::ToolCall {
                    name, arguments, ..
                } => {
                    let path_hint = arguments
                        .get("path")
                        .or_else(|| arguments.get("file_path"))
                        .and_then(|v| v.as_str());
                    let truncated = truncate_inline(&arguments.to_string(), 600);
                    if let Some(path) = path_hint {
                        let _ = writeln!(out, "tool_call {name}[path={path}]({truncated})");
                    } else {
                        let _ = writeln!(out, "tool_call {name}({truncated})");
                    }
                }
                ContentBlock::ToolResult {
                    content, is_error, ..
                } => {
                    let _ = writeln!(
                        out,
                        "tool_result(err={is_error}): {}",
                        truncate_inline(content, 400)
                    );
                }
                ContentBlock::Thinking { .. } => {}
            }
        }
    }
    out
}

fn parse_summary_with_flag(raw: &str) -> (CompactionSummary, bool) {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map_or(trimmed, str::trim);

    if let Ok(parsed) = serde_json::from_str::<CompactionSummary>(stripped)
        && !parsed.goal.trim().is_empty()
    {
        return (parsed, true);
    }

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(parsed) = serde_json::from_str::<CompactionSummary>(&trimmed[start..=end])
        && !parsed.goal.trim().is_empty()
    {
        return (parsed, true);
    }

    let summary = CompactionSummary {
        goal: if trimmed.is_empty() {
            "Compacted prior conversation".to_string()
        } else {
            trimmed.to_string()
        },
        modified_files: Vec::new(),
        key_decisions: Vec::new(),
        hard_constraints: Vec::new(),
        pending_and_errors: Vec::new(),
        pending_tasks: Vec::new(),
        inspected_anchors: Vec::new(),
        recovered_snippets: Vec::new(),
    };
    (summary, false)
}

fn extract_hard_constraints(messages: &[Message]) -> Vec<String> {
    let mut constraints = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for msg in messages {
        if !matches!(msg.role, Role::User | Role::Assistant | Role::System) {
            continue;
        }
        for line in msg.text_content().lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let is_constraint = trimmed.contains("MUST")
                || trimmed.contains("NEVER")
                || trimmed.contains("DO NOT")
                || lower.contains("must not")
                || lower.contains("forbidden")
                || lower.contains("prohibited")
                || trimmed.contains("禁止")
                || trimmed.contains("必须")
                || trimmed.contains("不得");
            if is_constraint {
                let compact = truncate_inline(trimmed, 180);
                if seen.insert(compact.clone()) {
                    constraints.push(compact);
                }
            }
        }
    }
    if constraints.len() > 8 {
        constraints.split_off(constraints.len() - 8)
    } else {
        constraints
    }
}

fn truncate_inline(text: &str, max_chars: usize) -> String {
    let flat = text.replace('\n', " ");
    let mut chars = flat.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use orangeagent_ai::{
        FinishReason, ProviderFamily, TokenUsage, VcrInteraction, VcrItem, VcrProvider,
        fingerprint_request,
    };
    use serde_json::json;

    use super::*;

    fn build_tool_round(round: usize, payload_repeat: usize) -> Vec<Message> {
        let call_a = format!("call_{round}_a");
        let call_b = format!("call_{round}_b");
        let filler = "x".repeat(payload_repeat);
        vec![
            Message::user(format!("round {round}: inspect file_{round}.rs")),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::ToolCall {
                        id: call_a.clone(),
                        name: "read".into(),
                        arguments: json!({ "path": format!("src/mod_{round}.rs") }),
                    },
                    ContentBlock::ToolCall {
                        id: call_b.clone(),
                        name: "edit".into(),
                        arguments: json!({ "path": format!("src/mod_{round}.rs") }),
                    },
                ],
            },
            Message::tool_result(call_a, format!("contents-{round}: {filler}"), false),
            Message::tool_result(call_b, format!("edited src/mod_{round}.rs"), false),
            Message::assistant_text(format!("Completed round {round} edits.")),
        ]
    }

    #[test]
    fn atomic_closure_never_splits_parallel_tool_calls_or_orphans_tool_results() {
        let mut history = Vec::new();
        history.extend(build_tool_round(1, 200));
        history.extend(build_tool_round(2, 200));
        history.extend(build_tool_round(3, 200));

        assert_eq!(validate_tool_call_closure(&history), Ok(()));
        let groups = partition_atomic_groups(&history);
        // Each round produces 3 atomic groups: User, Assistant(2x ToolCall)+2x ToolResult, Assistant(final)
        assert_eq!(groups.len(), 9);
        assert_eq!(groups[1], 1..4);

        // Scan across a wide range of protected-tail budgets: EVERY split index keeps closure valid
        for budget in [1_u64, 50, 120, 250, 400, 800, 5_000] {
            if let Some(split_idx) = find_atomic_split_index(&history, budget, 1) {
                assert_ne!(
                    history[split_idx].role,
                    Role::Tool,
                    "split_idx={split_idx} must never start on Role::Tool"
                );
                assert_eq!(
                    validate_tool_call_closure(&history[split_idx..]),
                    Ok(()),
                    "split_idx={split_idx} at budget={budget} broke closure"
                );
            }
        }
    }

    #[tokio::test]
    async fn fifty_round_stress_compaction_produces_zero_orphaned_tool_call_ids() {
        let cfg = CompactionConfig {
            context_window: 8_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.25,
            min_protected_groups: 2,
        };
        let summarizer = DeterministicFallbackSummarizer;
        let mut messages: Vec<Message> = Vec::new();
        let mut compaction_count = 0usize;

        for round in 1..=50 {
            messages.extend(build_tool_round(round, 600));
            let outcome = compact_if_needed(
                &messages,
                200,
                None,
                false,
                &cfg,
                &summarizer,
                CancellationToken::new(),
            )
            .await
            .expect("compaction succeeds");

            if let CompactionOutcome::Compacted {
                messages: next_msgs,
                record,
            } = outcome
            {
                compaction_count += 1;
                assert!(record.tokens_after < record.tokens_before);
                assert_eq!(
                    validate_tool_call_closure(&next_msgs),
                    Ok(()),
                    "compaction #{compaction_count} at round {round} produced closure violation"
                );
                messages = next_msgs;
            } else {
                assert_eq!(validate_tool_call_closure(&messages), Ok(()));
            }
        }

        assert!(
            compaction_count >= 3,
            "50-round stress test should exercise compaction multiple times (got {compaction_count})"
        );
        assert_eq!(validate_tool_call_closure(&messages), Ok(()));
    }

    #[tokio::test]
    async fn llm_compaction_summarizer_works_with_vcr_provider() {
        let summary_json = r#"```json
{
  "goal": "Implement orangeagent-context compaction",
  "modified_files": ["crates/orangeagent-context/src/compaction.rs"],
  "key_decisions": ["Use atomic tool_call closure alignment"],
  "pending_and_errors": []
}
```"#;
        let interaction = VcrInteraction {
            request_hash: fingerprint_request(&ProviderRequest {
                model: "claude-haiku-4-5".into(),
                system: None,
                messages: vec![Message::user("ignored when strict_hash=false")],
                tools: Vec::new(),
                max_tokens: None,
                temperature: None,
            }),
            model: "claude-haiku-4-5".into(),
            initial_error: None,
            items: vec![
                VcrItem::Event {
                    event: StreamEvent::TextDelta {
                        text: summary_json.into(),
                    },
                },
                VcrItem::Event {
                    event: StreamEvent::Usage(TokenUsage {
                        input_tokens: 500,
                        output_tokens: 60,
                        ..TokenUsage::default()
                    }),
                },
                VcrItem::Event {
                    event: StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                },
            ],
        };
        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            vec![interaction],
            false,
        ));

        let summarizer = LlmCompactionSummarizer::new(vcr, "claude-haiku-4-5");
        let prefix = build_tool_round(1, 20);
        let summary = summarizer
            .summarize(&prefix, CancellationToken::new())
            .await
            .expect("vcr summarize");

        assert_eq!(summary.goal, "Implement orangeagent-context compaction");
        assert_eq!(
            summary.modified_files,
            vec!["crates/orangeagent-context/src/compaction.rs"]
        );
        assert!(summary.render_markdown().contains("[Compaction Summary]"));
    }

    #[test]
    fn parse_summary_extracts_prose_wrapped_json_preserving_fields() {
        let prose = "Here is the summary:\n{\n  \"goal\": \"Fix parser bug\",\n  \"modified_files\": [\"src/lib.rs\"],\n  \"key_decisions\": [\"Use streaming state machine\"],\n  \"pending_and_errors\": [\"Run integration tests\"]\n}\nLet me know if you need more.";
        let (parsed, strict) = parse_summary_with_flag(prose);
        assert!(strict);
        assert_eq!(parsed.goal, "Fix parser bug");
        assert_eq!(parsed.modified_files, vec!["src/lib.rs"]);
        assert_eq!(parsed.key_decisions, vec!["Use streaming state machine"]);
        assert_eq!(parsed.pending_and_errors, vec!["Run integration tests"]);
    }

    #[tokio::test]
    async fn resilient_summarizer_falls_back_when_llm_returns_empty_response() {
        let interaction = VcrInteraction {
            request_hash: fingerprint_request(&ProviderRequest {
                model: "mock-model".into(),
                system: None,
                messages: vec![Message::user("ignored")],
                tools: Vec::new(),
                max_tokens: None,
                temperature: None,
            }),
            model: "mock-model".into(),
            initial_error: None,
            items: vec![VcrItem::Event {
                event: StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            }],
        };
        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![interaction],
            false,
        ));
        let resilient = ResilientCompactionSummarizer::new(vcr, "mock-model");
        let prefix = build_tool_round(1, 3);
        let summary = resilient
            .summarize(&prefix, CancellationToken::new())
            .await
            .expect("resilient fallback");
        assert_ne!(summary.goal.trim(), "");
        assert!(summary.modified_files.iter().any(|p| p == "src/mod_1.rs"));
    }

    #[tokio::test]
    async fn llm_summarize_with_telemetry_accumulates_trailing_usage() {
        let summary_json = r#"{"goal":"Keep cache warm","modified_files":["a.rs"],"key_decisions":["d1"],"pending_and_errors":[]}"#;
        let interaction = VcrInteraction {
            request_hash: fingerprint_request(&ProviderRequest {
                model: "mock-model".into(),
                system: None,
                messages: vec![Message::user("ignored")],
                tools: Vec::new(),
                max_tokens: None,
                temperature: None,
            }),
            model: "mock-model".into(),
            initial_error: None,
            items: vec![
                VcrItem::Event {
                    event: StreamEvent::TextDelta {
                        text: summary_json.into(),
                    },
                },
                VcrItem::Event {
                    event: StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                },
                VcrItem::Event {
                    event: StreamEvent::Usage(TokenUsage {
                        input_tokens: 420,
                        output_tokens: 55,
                        cache_read_tokens: 100,
                        ..TokenUsage::default()
                    }),
                },
            ],
        };
        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![interaction],
            false,
        ));
        let summarizer = LlmCompactionSummarizer::new(vcr, "mock-model");
        let prefix = build_tool_round(1, 2);
        let (summary, usage, strict) = summarizer
            .summarize_with_telemetry(&prefix, CancellationToken::new())
            .await
            .expect("telemetry summarize");
        assert!(strict);
        assert_eq!(summary.goal, "Keep cache warm");
        assert_eq!(usage.input_tokens, 420);
        assert_eq!(usage.output_tokens, 55);
        assert_eq!(usage.cache_read_tokens, 100);
    }

    #[test]
    fn merge_deterministic_modified_files_upgrades_shortened_paths_and_adds_missing() {
        let prefix = vec![Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::ToolCall {
                    id: "c1".into(),
                    name: "str_replace_editor".into(),
                    arguments: json!({
                        "command": "str_replace",
                        "path": "/workspace/dask__dask/dask/array/overlap.py"
                    }),
                },
                ContentBlock::ToolCall {
                    id: "c2".into(),
                    name: "str_replace_editor".into(),
                    arguments: json!({
                        "command": "create",
                        "path": "/workspace/dask__dask/reproduce_error.py"
                    }),
                },
            ],
        }];
        let mut summary = CompactionSummary {
            goal: "Fix overlap".into(),
            modified_files: vec!["dask/array/overlap.py".into()],
            key_decisions: vec!["Adjust boundary slice".into()],
            hard_constraints: Vec::new(),
            pending_and_errors: vec![],
            pending_tasks: Vec::new(),
            inspected_anchors: Vec::new(),
            recovered_snippets: Vec::new(),
        };

        merge_deterministic_modified_files(&mut summary, &prefix);
        assert_eq!(
            summary.modified_files,
            vec![
                "/workspace/dask__dask/dask/array/overlap.py",
                "/workspace/dask__dask/reproduce_error.py",
            ]
        );
    }

    #[tokio::test]
    async fn resilient_summarizer_merges_deterministic_paths_with_llm_summary() {
        let summary_json = r#"{"goal":"Fix overlap bug","modified_files":["overlap.py"],"key_decisions":["Keep semantic decision"],"pending_and_errors":["Re-run pytest"]}"#;
        let interaction = VcrInteraction {
            request_hash: "any".to_owned(),
            model: "mock-model".into(),
            initial_error: None,
            items: vec![
                VcrItem::Event {
                    event: StreamEvent::TextDelta {
                        text: summary_json.into(),
                    },
                },
                VcrItem::Event {
                    event: StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                },
            ],
        };
        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![interaction],
            false,
        ));
        let resilient = ResilientCompactionSummarizer::new(vcr, "mock-model");
        let prefix = vec![Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolCall {
                id: "c1".into(),
                name: "edit".into(),
                arguments: json!({
                    "path": "/workspace/dask/array/overlap.py",
                    "old_text": "a",
                    "new_text": "b"
                }),
            }],
        }];

        let summary = resilient
            .summarize(&prefix, CancellationToken::new())
            .await
            .expect("resilient merge");
        assert_eq!(summary.goal, "Fix overlap bug");
        assert_eq!(summary.key_decisions, vec!["Keep semantic decision"]);
        assert_eq!(summary.pending_and_errors, vec!["Re-run pytest"]);
        assert_eq!(
            summary.modified_files,
            vec!["/workspace/dask/array/overlap.py"]
        );
    }

    #[test]
    fn extract_modified_files_skips_failed_tool_calls_but_keeps_retried_success() {
        let prefix = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "call_fail_only".to_owned(),
                    name: "str_replace_editor".to_owned(),
                    arguments: serde_json::json!({
                        "command": "str_replace",
                        "path": "/workspace/hydra/defaults_list.py"
                    }),
                }],
            },
            Message::tool_result("call_fail_only", "No replacement was performed", true),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "call_fail_then_retry".to_owned(),
                    name: "edit".to_owned(),
                    arguments: serde_json::json!({
                        "path": "/workspace/hydra/config.py"
                    }),
                }],
            },
            Message::tool_result("call_fail_then_retry", "old_text not found", true),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "call_retry_ok".to_owned(),
                    name: "edit".to_owned(),
                    arguments: serde_json::json!({
                        "path": "/workspace/hydra/config.py"
                    }),
                }],
            },
            Message::tool_result("call_retry_ok", "applied 1 hunk", false),
        ];

        let files = extract_modified_files(&prefix);
        assert_eq!(files, vec!["/workspace/hydra/config.py"]);
    }

    #[test]
    fn compaction_summary_supports_hard_constraints_and_legacy_json_compat() {
        let legacy_json = r#"{"goal":"g","modified_files":["a.rs"],"key_decisions":["d"],"pending_and_errors":[]}"#;
        let legacy: CompactionSummary =
            serde_json::from_str(legacy_json).expect("legacy json without hard_constraints");
        assert_eq!(legacy.hard_constraints, Vec::<String>::new());

        let with_constraints_json = r#"{
            "goal": "Upgrade runtime",
            "modified_files": ["/ws/Cargo.toml"],
            "key_decisions": ["Pin tokio 1.40.0"],
            "hard_constraints": ["MUST NOT modify lines 42-58 of src/auth.rs", "timeout_secs = 30"],
            "pending_and_errors": []
        }"#;
        let parsed: CompactionSummary =
            serde_json::from_str(with_constraints_json).expect("parse with hard_constraints");
        assert_eq!(parsed.hard_constraints.len(), 2);
        let md = parsed.render_markdown();
        assert!(md.contains("## Hard Constraints"));
        assert!(md.contains("MUST NOT modify lines 42-58 of src/auth.rs"));
        assert!(md.contains("timeout_secs = 30"));
    }

    #[tokio::test]
    async fn micro_compact_folds_stale_tool_results_below_watermark_without_llm_call() {
        let mut history = Vec::new();
        for i in 1..=5 {
            let call_id = format!("c_{i}");
            let big_body = format!("line_{i}: {}", "x".repeat(480));
            history.push(Message::user(format!("inspect file {i}")));
            history.push(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: call_id.clone(),
                    name: "read".to_owned(),
                    arguments: json!({"path": format!("src/mod_{i}.rs"), "offset": 10, "limit": 40}),
                }],
            });
            history.push(Message::tool_result(call_id, big_body, false));
        }

        let full_tokens = estimate_messages_tokens(&history);
        let cfg = CompactionConfig {
            context_window: full_tokens,
            watermark_ratio: 0.90,
            protected_tail_ratio: 0.25,
            min_protected_groups: 1,
        };
        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![],
            false,
        ));
        let llm = LlmCompactionSummarizer::new(vcr, "mock-model");
        let outcome = compact_if_needed(
            &history,
            0,
            None,
            false,
            &cfg,
            &llm,
            CancellationToken::new(),
        )
        .await
        .expect("micro_compact succeeds with 0 LLM calls");

        let CompactionOutcome::Compacted { messages, record } = outcome else {
            panic!("expected micro-compaction");
        };
        assert!(record.tokens_after < record.tokens_before);
        assert!(validate_tool_call_closure(&messages).is_ok());
        let folded = match &messages[2].content[0] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            other => panic!("expected ToolResult, got {other:?}"),
        };
        assert!(folded.contains("[micro-compacted read(src/mod_1.rs)"));
        let kept_last = match &messages.last().expect("last").content[0] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            other => panic!("expected ToolResult, got {other:?}"),
        };
        assert!(kept_last.contains("line_5:"));
    }

    #[test]
    fn merge_deterministic_compaction_artifacts_extracts_inspected_anchors_and_snippets() {
        let prefix = vec![
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::ToolCall {
                        id: "r1".into(),
                        name: "read".into(),
                        arguments: json!({"path": "lib/axes.py", "offset": 6660, "limit": 60}),
                    },
                    ContentBlock::ToolCall {
                        id: "g1".into(),
                        name: "grep".into(),
                        arguments: json!({"pattern": "hist_kwargs", "path": "lib/"}),
                    },
                ],
            },
            Message::tool_result(
                "r1",
                "6686: if density and not stacked:\n6687: hist_kwargs = dict(density=density)",
                false,
            ),
            Message::tool_result("g1", "lib/axes.py:6686", false),
        ];
        let mut summary = CompactionSummary {
            goal: "Fix hist density".into(),
            ..Default::default()
        };
        merge_deterministic_compaction_artifacts(&mut summary, &prefix);
        assert_eq!(
            summary.inspected_anchors,
            vec!["read:lib/axes.py:6660-6719", "grep:`hist_kwargs` in lib/"]
        );
        assert_eq!(summary.recovered_snippets.len(), 1);
        assert!(summary.recovered_snippets[0].contains("[lib/axes.py:6660]\n"));
        assert!(summary.recovered_snippets[0].contains(
            "6686: if density and not stacked:\n6687: hist_kwargs = dict(density=density)"
        ));
        let md = summary.render_markdown();
        assert!(md.contains("## Inspected Files & Line Anchors (Read-Tracker Valid)"));
        assert!(md.contains("## Recovered Recent Read Snippets"));
        assert!(md.contains("```text\n"));
    }

    #[test]
    fn time_based_micro_compact_respects_60m_cache_ttl_and_triggers_after_expiry() {
        let mut history = Vec::new();
        for i in 1..=5 {
            let call_id = format!("tc_{i}");
            history.push(Message::user(format!("step {i}")));
            history.push(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: call_id.clone(),
                    name: "read".to_owned(),
                    arguments: json!({ "path": format!("src/f{i}.rs") }),
                }],
            });
            history.push(Message::tool_result(
                call_id,
                format!("payload_{i}: {}", "z".repeat(480)),
                false,
            ));
        }

        let before_expiry = micro_compact_if_cache_expired(
            &history,
            std::time::Duration::from_mins(59),
            std::time::Duration::from_secs(DEFAULT_CACHE_EXPIRY_SECS),
            3,
        );
        assert!(
            before_expiry.is_none(),
            "must not mutate history before 60m expiry"
        );

        let after_expiry = micro_compact_if_cache_expired(
            &history,
            std::time::Duration::from_hours(1),
            std::time::Duration::from_secs(DEFAULT_CACHE_EXPIRY_SECS),
            3,
        )
        .expect("expected time-based micro-compaction at 60m");

        let CompactionOutcome::Compacted { messages, record } = after_expiry else {
            panic!("expected Compacted outcome");
        };
        assert!(record.tokens_after < record.tokens_before);
        assert_eq!(validate_tool_call_closure(&messages), Ok(()));
        let folded = match &messages[2].content[0] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            other => panic!("expected ToolResult, got {other:?}"),
        };
        assert!(folded.contains("[micro-compacted read(src/f1.rs)"));
        let kept_last = match &messages.last().expect("last").content[0] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            other => panic!("expected ToolResult, got {other:?}"),
        };
        assert!(kept_last.contains("payload_5:"));
    }

    #[test]
    fn ptl_head_truncation_drops_oldest_atomic_groups_and_preserves_closure() {
        let mut history = Vec::new();
        for i in 1..=4 {
            history.extend(build_tool_round(i, 400));
        }
        let truncated_one = truncate_head_for_ptl_retry(&history, 1, None, false)
            .expect("should drop oldest atomic group");
        assert!(truncated_one.len() < history.len());
        assert_eq!(validate_tool_call_closure(&truncated_one), Ok(()));

        let last_group_tokens = estimate_messages_tokens(&history[history.len() - 5..]);
        let truncated_budget =
            truncate_head_for_ptl_retry(&history, 1, Some(last_group_tokens + 20), false)
                .expect("should drop down to budget");
        assert_eq!(validate_tool_call_closure(&truncated_budget), Ok(()));
        assert!(estimate_messages_tokens(&truncated_budget) <= last_group_tokens + 40);

        let single_group = vec![Message::user("only one group")];
        assert!(truncate_head_for_ptl_retry(&single_group, 1, None, false).is_none());
    }

    #[test]
    fn step37_compaction_preserves_unfinished_todo_tasks() {
        let messages = vec![
            Message::user("plan work"),
            Message {
                role: orangeagent_ai::Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "tc1".into(),
                    name: "todo_write".into(),
                    arguments: serde_json::json!({
                        "todos": [
                            { "content": "Done step", "status": "completed" },
                            { "content": "Active step", "status": "in_progress", "active_form": "Running active step" },
                            { "content": "Next step", "status": "pending" }
                        ]
                    }),
                }],
            },
            Message::tool_result("tc1", "{\"updated\":true}", false),
        ];

        let mut summary = CompactionSummary {
            goal: "Ship Step 37".into(),
            ..CompactionSummary::default()
        };
        merge_deterministic_compaction_artifacts(&mut summary, &messages);

        assert_eq!(
            summary.pending_tasks,
            vec![
                "[in_progress] Active step (Running active step)".to_string(),
                "[pending] Next step".to_string(),
            ]
        );
        let md = summary.render_markdown();
        assert!(md.contains("## Pending Tasks"));
        assert!(md.contains("Active step (Running active step)"));
        assert!(md.contains("Next step"));
        assert!(!md.contains("Done step"));
    }

    #[tokio::test]
    async fn llm_summarizer_map_reduces_when_prefix_exceeds_compactor_window() {
        let make_interaction = |goal: &str, file: &str, tokens: u64| {
            let json = serde_json::json!({
                "goal": goal,
                "modified_files": [file],
                "key_decisions": [format!("decision for {goal}")],
                "hard_constraints": [format!("NEVER skip {file}")],
                "pending_and_errors": []
            })
            .to_string();
            VcrInteraction {
                request_hash: "ignored".into(),
                model: "small-compactor".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta { text: json },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Usage(TokenUsage {
                            input_tokens: tokens,
                            output_tokens: 40,
                            ..TokenUsage::default()
                        }),
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            }
        };

        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            vec![
                make_interaction("Left segment", "src/left.rs", 200),
                make_interaction("Right segment", "src/right.rs", 210),
                make_interaction("Merged left + right", "src/left.rs", 150),
            ],
            false,
        ));

        let mut prefix = Vec::new();
        for i in 1..=4 {
            prefix.extend(build_tool_round(i, 500));
        }
        let full_tokens = estimate_text_tokens(&render_prefix_for_summary(&prefix))
            + estimate_text_tokens(&build_summary_prompt(""))
            + estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let half_tokens =
            estimate_text_tokens(&render_prefix_for_summary(&prefix[..prefix.len() / 2]))
                + estimate_text_tokens(&build_summary_prompt(""))
                + estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let target_max_input = u64::midpoint(half_tokens, full_tokens);
        let window = (target_max_input * 4) / 3 + 32;

        let summarizer =
            LlmCompactionSummarizer::new(vcr, "small-compactor").with_context_window(window);

        let (summary, usage, strict) = summarizer
            .summarize_with_telemetry(&prefix, CancellationToken::new())
            .await
            .expect("map-reduce summarize");
        assert!(strict);
        assert_eq!(summary.goal, "Merged left + right");
        assert_eq!(usage.input_tokens, 560);
        assert_eq!(usage.output_tokens, 120);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn compact_if_needed_l1_sheds_snippets_anchors_and_min_groups_to_fit_budget() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RichSummarizer {
            calls: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl CompactionSummarizer for RichSummarizer {
            async fn summarize(
                &self,
                _prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(CompactionSummary {
                    goal: "Test L1 shedding".into(),
                    modified_files: vec!["src/main.rs".into()],
                    inspected_anchors: (1..=12).map(|i| format!("src/f{i}.rs:1-40")).collect(),
                    recovered_snippets: (1..=6)
                        .map(|i| format!("src/f{i}.rs:1-20\n{}", "x".repeat(250)))
                        .collect(),
                    ..CompactionSummary::default()
                })
            }
        }

        let mut messages = Vec::new();
        for i in 1..=5 {
            messages.extend(build_tool_round(i, 200));
        }

        let probe = RichSummarizer {
            calls: Arc::new(AtomicUsize::new(0)),
        };
        let mut s = probe
            .summarize(&messages, CancellationToken::new())
            .await
            .expect("probe");
        let full_summary_tokens = estimate_message_tokens(&Message::user(s.render_markdown()));
        s.recovered_snippets.clear();
        let no_snippets_tokens = estimate_message_tokens(&Message::user(s.render_markdown()));
        s.inspected_anchors.clear();
        let bare_summary_tokens = estimate_message_tokens(&Message::user(s.render_markdown()));

        let groups = partition_atomic_groups(&messages);
        let one_group_tail = estimate_messages_tokens(&messages[groups[groups.len() - 1].clone()]);
        let two_group_tail = estimate_messages_tokens(&messages[groups[groups.len() - 2].start..]);

        // Stage 1: snippets cleared, anchors & 2-group tail preserved, 1 summarizer call.
        let calls1 = Arc::new(AtomicUsize::new(0));
        let cfg1 = CompactionConfig {
            context_window: (no_snippets_tokens
                + two_group_tail
                + full_summary_tokens
                + two_group_tail)
                / 2,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 2,
        };
        let CompactionOutcome::Compacted {
            messages: m1,
            record: r1,
        } = compact_if_needed_with_reserve(
            &messages,
            0,
            None,
            true,
            &cfg1,
            &RichSummarizer {
                calls: Arc::clone(&calls1),
            },
            CancellationToken::new(),
            0,
        )
        .await
        .expect("stage 1")
        else {
            panic!("expected Compacted stage 1");
        };
        assert_eq!(r1.summary.recovered_snippets, Vec::<String>::new());
        assert_ne!(r1.summary.inspected_anchors, Vec::<String>::new());
        assert_eq!(calls1.load(Ordering::SeqCst), 1);
        assert!(estimate_messages_tokens(&m1) <= cfg1.context_window);
        assert_eq!(validate_tool_call_closure(&m1), Ok(()));

        // Stage 2: snippets + anchors cleared, 2-group tail preserved, 1 summarizer call.
        let calls2 = Arc::new(AtomicUsize::new(0));
        let cfg2 = CompactionConfig {
            context_window: (bare_summary_tokens
                + two_group_tail
                + no_snippets_tokens
                + two_group_tail)
                / 2,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 2,
        };
        let CompactionOutcome::Compacted {
            messages: m2,
            record: r2,
        } = compact_if_needed_with_reserve(
            &messages,
            0,
            None,
            true,
            &cfg2,
            &RichSummarizer {
                calls: Arc::clone(&calls2),
            },
            CancellationToken::new(),
            0,
        )
        .await
        .expect("stage 2")
        else {
            panic!("expected Compacted stage 2");
        };
        assert_eq!(r2.summary.recovered_snippets, Vec::<String>::new());
        assert_eq!(r2.summary.inspected_anchors, Vec::<String>::new());
        assert_eq!(calls2.load(Ordering::SeqCst), 1);
        assert_eq!(r2.kept_message_count, r1.kept_message_count);
        assert!(estimate_messages_tokens(&m2) <= cfg2.context_window);
        assert_eq!(validate_tool_call_closure(&m2), Ok(()));

        // Stage 3: min_protected_groups 2 -> 1 re-split triggers a 2nd summarizer call.
        let calls3 = Arc::new(AtomicUsize::new(0));
        let cfg3 = CompactionConfig {
            context_window: (bare_summary_tokens
                + one_group_tail
                + bare_summary_tokens
                + two_group_tail)
                / 2,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 2,
        };
        let CompactionOutcome::Compacted {
            messages: m3,
            record: r3,
        } = compact_if_needed_with_reserve(
            &messages,
            0,
            None,
            true,
            &cfg3,
            &RichSummarizer {
                calls: Arc::clone(&calls3),
            },
            CancellationToken::new(),
            0,
        )
        .await
        .expect("stage 3")
        else {
            panic!("expected Compacted stage 3");
        };
        assert_eq!(r3.summary.recovered_snippets, Vec::<String>::new());
        assert_eq!(r3.summary.inspected_anchors, Vec::<String>::new());
        assert_eq!(calls3.load(Ordering::SeqCst), 2);
        assert!(r3.kept_message_count < r2.kept_message_count);
        assert!(estimate_messages_tokens(&m3) <= cfg3.context_window);
        assert_eq!(validate_tool_call_closure(&m3), Ok(()));
    }

    #[test]
    fn balanced_group_midpoint_splits_four_equal_groups_evenly() {
        let filler = "a".repeat(290);
        let msgs = vec![
            Message::user(filler.clone()),
            Message::user(filler.clone()),
            Message::user(filler.clone()),
            Message::user(filler),
        ];
        let groups = partition_atomic_groups(&msgs);
        assert_eq!(groups.len(), 4);
        assert_eq!(find_balanced_group_midpoint(&msgs, &groups), 2);
    }

    #[test]
    fn ptl_head_truncation_pins_leading_summary_and_drops_middle_groups() {
        let mut history = vec![Message::user(
            "[Compaction Summary]\n## Current Goal\nKeep me alive\n\n## Hard Constraints\n- NEVER drop this",
        )];
        for i in 1..=4 {
            history.extend(build_tool_round(i, 400));
        }

        let truncated = truncate_head_for_ptl_retry(&history, 1, None, true)
            .expect("should drop groups[1] while pinning summary");
        assert!(is_compaction_summary_message(&truncated[0]));
        assert!(truncated[0].text_content().contains("NEVER drop this"));
        assert!(
            !truncated
                .iter()
                .any(|m| m.text_content().contains("inspect file_1.rs"))
        );
        assert_eq!(truncated.len(), history.len() - 1);
        assert_eq!(validate_tool_call_closure(&truncated), Ok(()));

        let last_group_tokens = estimate_messages_tokens(&history[history.len() - 5..]);
        let summary_tokens = estimate_message_tokens(&history[0]);
        let tight = truncate_head_for_ptl_retry(
            &history,
            1,
            Some(summary_tokens + last_group_tokens + 20),
            true,
        )
        .expect("tight pinned truncation");
        assert!(is_compaction_summary_message(&tight[0]));
        assert_eq!(validate_tool_call_closure(&tight), Ok(()));

        let minimal = vec![history[0].clone(), Message::user("only one trailing group")];
        assert!(truncate_head_for_ptl_retry(&minimal, 1, None, true).is_none());
    }

    #[test]
    fn dehydrate_tail_group_shrinks_300kb_read_output_into_budget_and_spills() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let huge_read = "line_payload_".repeat(25_000);
        assert!(huge_read.len() > 300_000);

        let messages = vec![
            Message::user("[Compaction Summary]\n## Current Goal\nInspect huge file"),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "call_huge_read".into(),
                    name: "read".into(),
                    arguments: serde_json::json!({ "path": "src/huge.rs" }),
                }],
            },
            Message::tool_result("call_huge_read", huge_read.clone(), false),
        ];

        let (dehydrated, count) =
            dehydrate_tail_group_for_ptl(&messages, 2_000, Some(dir.path()), "turn_l3")
                .expect("L3 should dehydrate 300KB read");
        assert_eq!(count, 1);
        assert!(estimate_messages_tokens(&dehydrated) <= 2_000);
        assert_eq!(validate_tool_call_closure(&dehydrated), Ok(()));
        let ContentBlock::ToolResult { content, .. } = &dehydrated[2].content[0] else {
            panic!("expected ToolResult");
        };
        assert!(content.contains("[Full output saved to "));
        assert!(content.contains("call_huge_read.txt"));

        // Without spill dir
        let (dehydrated_no_dir, count_no_dir) =
            dehydrate_tail_group_for_ptl(&messages, 2_000, None, "turn_l3")
                .expect("L3 without spill dir");
        assert_eq!(count_no_dir, 1);
        assert!(estimate_messages_tokens(&dehydrated_no_dir) <= 2_000);
        assert_eq!(validate_tool_call_closure(&dehydrated_no_dir), Ok(()));

        // Preserves existing pointer without overwriting file on disk
        let existing_file = dir.path().join("existing.txt");
        std::fs::write(&existing_file, "original full content").expect("write existing");
        let already_spilled = vec![
            messages[0].clone(),
            messages[1].clone(),
            Message::tool_result(
                "call_huge_read",
                format!(
                    "{}\n\n[Full output saved to {}, use read/grep to inspect]",
                    "z".repeat(40_000),
                    existing_file.display()
                ),
                false,
            ),
        ];
        let (re_dehydrated, _) =
            dehydrate_tail_group_for_ptl(&already_spilled, 2_000, Some(dir.path()), "turn_l3")
                .expect("L3 with existing pointer");
        assert_eq!(
            std::fs::read_to_string(&existing_file).expect("read existing"),
            "original full content"
        );
        let ContentBlock::ToolResult {
            content: ptr_content,
            ..
        } = &re_dehydrated[2].content[0]
        else {
            panic!("expected ToolResult");
        };
        assert!(ptr_content.contains(&existing_file.display().to_string()));
    }
}
