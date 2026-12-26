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
/// Maximum number of frozen Tier-1/Tier-2 spans retained before rolling up the oldest 2.
pub const MAX_FROZEN_SPANS: usize = 4;
/// Markdown heading anchoring the immutable sticky hard-constraints ledger.
pub const STICKY_LEDGER_HEADING: &str = "## Active Hard Constraints (Immutable Ledger)";
const LEDGER_META_PREFIX: &str = "<!-- orangeagent:ledger ";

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

/// Structured reference to a previously active constraint superseded by new context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupersededConstraintRef {
    pub target_id: String,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaced_by: Option<String>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded_constraints: Vec<SupersededConstraintRef>,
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
                    let body_trimmed = body.trim_end();
                    let fence = fence_for_body(body_trimmed);
                    out.push_str("- ");
                    out.push_str(header);
                    out.push('\n');
                    out.push_str(&fence);
                    out.push_str("text\n");
                    out.push_str(body_trimmed);
                    out.push('\n');
                    out.push_str(&fence);
                    out.push('\n');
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

/// Optional guidance passed to [`CompactionSummarizer::summarize_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SummarizeOptions {
    pub focus_reason: Option<String>,
    pub active_constraints: Vec<StickyConstraint>,
}

/// Lifecycle state of an item in [`StickyConstraintLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ConstraintStatus {
    Active,
    Superseded { by_id: String, reason: String },
}

/// Single immutable hard constraint tracked across multi-round compactions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StickyConstraint {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub source_turn: usize,
    pub status: ConstraintStatus,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Append-and-supersede ledger preventing multi-round summarization decay of hard constraints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StickyConstraintLedger {
    #[serde(default)]
    pub items: Vec<StickyConstraint>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub min_next_id: usize,
}

impl StickyConstraintLedger {
    pub fn next_id_num(&self) -> usize {
        let max_num = self
            .items
            .iter()
            .filter_map(|it| it.id.strip_prefix('c')?.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        (max_num + 1).max(self.min_next_id.max(1))
    }

    fn next_id(&self) -> String {
        format!("c{}", self.next_id_num())
    }

    /// Append new non-empty constraints as [`ConstraintStatus::Active`], deduplicating
    /// case-insensitively against currently active items without altering existing entries.
    pub fn merge_active(&mut self, texts: &[String], source_turn: usize) -> usize {
        let mut active_norm: HashSet<String> = self
            .items
            .iter()
            .filter(|it| matches!(it.status, ConstraintStatus::Active))
            .map(|it| it.text.trim().to_ascii_lowercase())
            .collect();
        let mut added = 0usize;
        for raw in texts {
            let trimmed = raw
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if trimmed.is_empty() {
                continue;
            }
            let norm = trimmed.to_ascii_lowercase();
            if active_norm.insert(norm) {
                let id = self.next_id();
                self.items.push(StickyConstraint {
                    id,
                    text: trimmed,
                    source_turn,
                    status: ConstraintStatus::Active,
                });
                added += 1;
            }
        }
        added
    }

    /// Explicitly mark an existing [`ConstraintStatus::Active`] constraint as superseded.
    pub fn supersede(
        &mut self,
        target_id: &str,
        by_id: impl Into<String>,
        reason: impl Into<String>,
    ) -> bool {
        if let Some(item) = self
            .items
            .iter_mut()
            .find(|it| it.id == target_id && matches!(it.status, ConstraintStatus::Active))
        {
            item.status = ConstraintStatus::Superseded {
                by_id: by_id.into(),
                reason: reason.into(),
            };
            true
        } else {
            false
        }
    }

    pub fn active_items(&self) -> Vec<&StickyConstraint> {
        self.items
            .iter()
            .filter(|it| matches!(it.status, ConstraintStatus::Active))
            .collect()
    }

    pub fn active_texts(&self) -> Vec<String> {
        self.active_items()
            .into_iter()
            .map(|it| it.text.clone())
            .collect()
    }

    /// Merge prior persisted constraints with the latest ledger state, preserving prior
    /// `source_turn` and `Superseded` audit records while propagating newly superseded items.
    pub fn merge_for_persistence(
        prior: &[StickyConstraint],
        latest: &StickyConstraintLedger,
    ) -> StickyConstraintLedger {
        let mut merged_items = prior.to_vec();
        let mut index_by_id: HashMap<String, usize> = merged_items
            .iter()
            .enumerate()
            .map(|(idx, item)| (item.id.clone(), idx))
            .collect();

        for item in &latest.items {
            if let Some(&idx) = index_by_id.get(&item.id) {
                let existing = &mut merged_items[idx];
                if existing.source_turn == 0 && item.source_turn > 0 {
                    existing.source_turn = item.source_turn;
                }
                if existing.text.trim().is_empty() && !item.text.trim().is_empty() {
                    existing.text.clone_from(&item.text);
                }
                if matches!(existing.status, ConstraintStatus::Active)
                    && matches!(item.status, ConstraintStatus::Superseded { .. })
                {
                    existing.status = item.status.clone();
                }
            } else {
                index_by_id.insert(item.id.clone(), merged_items.len());
                merged_items.push(item.clone());
            }
        }

        let prior_max_num = prior
            .iter()
            .filter_map(|it| it.id.strip_prefix('c')?.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        let min_next_id = latest.next_id_num().max(prior_max_num + 1);
        StickyConstraintLedger {
            items: merged_items,
            min_next_id,
        }
    }

    pub fn render_markdown(&self) -> String {
        let active = self.active_items();
        let active_max_num = active
            .iter()
            .filter_map(|it| it.id.strip_prefix('c')?.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        let next_num = self.next_id_num();
        let needs_watermark = next_num > active_max_num + 1;

        if active.is_empty() && !needs_watermark {
            return String::new();
        }

        let mut out = String::new();
        if needs_watermark {
            let _ = writeln!(out, "{LEDGER_META_PREFIX}next_id={next_num} -->");
        }
        if !active.is_empty() {
            let _ = writeln!(out, "{STICKY_LEDGER_HEADING}");
            for item in active {
                let _ = writeln!(out, "- [{}] {}", item.id, item.text.trim());
            }
        }
        out.trim_end().to_string()
    }
}

/// Frozen summary segment covering a contiguous prefix span (`tier = 1` raw, `tier = 2` rollup).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenSpanSummary {
    pub span_id: String,
    pub tier: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered_from_entry_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covered_to_entry_id: Option<String>,
    pub label: String,
    pub summary: CompactionSummary,
    pub tokens_before: u64,
    pub created_at_ms: u64,
}

/// Render a single frozen span with its deterministic boundary marker.
pub fn render_frozen_span(span: &FrozenSpanSummary) -> String {
    let from = span.covered_from_entry_id.as_deref().unwrap_or("-");
    let to = span.covered_to_entry_id.as_deref().unwrap_or("-");
    format!(
        "<!-- orangeagent:span id={} tier={} entries={}..{} tokens_before={} created_at_ms={} -->\n{}",
        span.span_id,
        span.tier,
        from,
        to,
        span.tokens_before,
        span.created_at_ms,
        span.summary.render_markdown()
    )
}

/// Render the sticky hard-constraints ledger and all frozen spans into a single leading
/// compaction prefix block.
pub fn render_compaction_prefix(
    ledger: &StickyConstraintLedger,
    spans: &[FrozenSpanSummary],
) -> String {
    let mut parts = Vec::new();
    let ledger_md = ledger.render_markdown();
    if !ledger_md.is_empty() {
        parts.push(ledger_md);
    }
    for span in spans {
        parts.push(render_frozen_span(span));
    }
    parts.join("\n\n")
}

fn strip_compaction_summary_wrapper(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(inner) = trimmed
        .strip_prefix("<compaction_summary>")
        .and_then(|s| s.strip_suffix("</compaction_summary>"))
    {
        inner.trim()
    } else {
        trimmed
    }
}

fn backtick_run_len(trimmed: &str) -> usize {
    trimmed.bytes().take_while(|&b| b == b'`').count()
}

fn fence_for_body(body: &str) -> String {
    let mut max_run = 2usize;
    for line in body.lines() {
        let run = backtick_run_len(line.trim_start());
        if run > max_run {
            max_run = run;
        }
    }
    "`".repeat(max_run + 1)
}

fn update_fence_state(line: &str, fence_len: &mut Option<usize>) {
    let trimmed = line.trim();
    let run = backtick_run_len(trimmed);
    if let Some(open_len) = *fence_len {
        if run >= open_len && trimmed.bytes().all(|b| b == b'`') {
            *fence_len = None;
        }
    } else if run >= 3 {
        *fence_len = Some(run);
    }
}

/// Parse a rendered compaction prefix back into `(StickyConstraintLedger, Vec<FrozenSpanSummary>)`,
/// also accepting legacy `v4` `[Compaction Summary]` blocks as a single `span-1` entry.
pub fn parse_compaction_prefix(
    text: &str,
) -> Option<(StickyConstraintLedger, Vec<FrozenSpanSummary>)> {
    let mut ledger = StickyConstraintLedger::default();
    let trimmed = strip_compaction_summary_wrapper(text);
    if trimmed.is_empty() {
        return None;
    }

    let mut span_markers: Vec<(usize, String, usize)> = Vec::new();
    let mut fence_len: Option<usize> = None;
    let mut offset = 0usize;
    for raw_line in trimmed.split_inclusive('\n') {
        let line_trimmed = raw_line.trim();
        if fence_len.is_none()
            && let Some(after_open) = line_trimmed.strip_prefix("<!-- orangeagent:span ")
            && let Some(header) = after_open.strip_suffix("-->")
        {
            span_markers.push((offset, header.trim().to_string(), offset + raw_line.len()));
        } else {
            update_fence_state(line_trimmed, &mut fence_len);
        }
        offset += raw_line.len();
    }

    let ledger_slice = match span_markers.first() {
        Some((start, _, _)) => &trimmed[..*start],
        None if trimmed.contains(STICKY_LEDGER_HEADING) || trimmed.contains(LEDGER_META_PREFIX) => {
            trimmed
        }
        None => "",
    };
    let mut scan_fence_len: Option<usize> = None;
    for raw_line in ledger_slice.lines() {
        let line_trimmed = raw_line.trim();
        if scan_fence_len.is_none()
            && let Some(after_open) = line_trimmed.strip_prefix(LEDGER_META_PREFIX)
            && let Some(meta) = after_open.strip_suffix("-->")
        {
            for token in meta.split_whitespace() {
                if let Some(val) = token.strip_prefix("next_id=")
                    && let Ok(n) = val.parse::<usize>()
                {
                    ledger.min_next_id = ledger.min_next_id.max(n);
                }
            }
        } else {
            update_fence_state(line_trimmed, &mut scan_fence_len);
        }
    }
    if let Some(heading_idx) = ledger_slice.find(STICKY_LEDGER_HEADING) {
        let body = &ledger_slice[heading_idx + STICKY_LEDGER_HEADING.len()..];
        for line in body.lines() {
            let l = line.trim();
            if l.starts_with("## ") || l.starts_with("<!-- ") {
                break;
            }
            if let Some(item_text) = l.strip_prefix("- ") {
                let (id_opt, text_body) = parse_ledger_line(item_text);
                let text_clean = text_body.trim();
                if !text_clean.is_empty() {
                    let id = id_opt.unwrap_or_else(|| ledger.next_id());
                    ledger.items.push(StickyConstraint {
                        id,
                        text: text_clean.to_string(),
                        source_turn: 0,
                        status: ConstraintStatus::Active,
                    });
                }
            }
        }
    }

    let mut spans = Vec::new();
    if !span_markers.is_empty() {
        for (idx, (_, header, body_start)) in span_markers.iter().enumerate() {
            let body_end = span_markers
                .get(idx + 1)
                .map_or(trimmed.len(), |(next_start, _, _)| *next_start);
            let body = trimmed[*body_start..body_end].trim();
            spans.push(parse_span_header(header, body));
        }
    } else if trimmed.starts_with("[Compaction Summary]") {
        let summary = parse_compaction_summary_markdown(trimmed);
        spans.push(FrozenSpanSummary {
            span_id: "span-1".to_string(),
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: truncate_inline(&summary.goal, 80),
            summary,
            tokens_before: 0,
            created_at_ms: 0,
        });
    }

    if ledger.items.is_empty() && ledger.min_next_id <= 1 && spans.is_empty() {
        return None;
    }
    Some((ledger, spans))
}

fn parse_ledger_line(raw: &str) -> (Option<String>, &str) {
    if let Some(after_open) = raw.strip_prefix('[')
        && let Some((id, rest)) = after_open.split_once(']')
        && !id.trim().is_empty()
    {
        return (Some(id.trim().to_string()), rest.trim_start());
    }
    (None, raw)
}

fn parse_span_header(header: &str, body: &str) -> FrozenSpanSummary {
    let mut span_id = "span-1".to_string();
    let mut tier = 1u8;
    let mut covered_from_entry_id = None;
    let mut covered_to_entry_id = None;
    let mut tokens_before = 0u64;
    let mut created_at_ms = 0u64;

    for token in header.split_whitespace() {
        if let Some(val) = token.strip_prefix("id=") {
            span_id = val.to_string();
        } else if let Some(val) = token.strip_prefix("tier=") {
            tier = val.parse().unwrap_or(1);
        } else if let Some(val) = token.strip_prefix("entries=")
            && let Some((from, to)) = val.split_once("..")
        {
            covered_from_entry_id = (from != "-").then(|| from.to_string());
            covered_to_entry_id = (to != "-").then(|| to.to_string());
        } else if let Some(val) = token.strip_prefix("tokens_before=") {
            tokens_before = val.parse().unwrap_or(0);
        } else if let Some(val) = token.strip_prefix("created_at_ms=") {
            created_at_ms = val.parse().unwrap_or(0);
        }
    }

    let summary = parse_compaction_summary_markdown(body);
    FrozenSpanSummary {
        span_id,
        tier,
        covered_from_entry_id,
        covered_to_entry_id,
        label: truncate_inline(&summary.goal, 80),
        summary,
        tokens_before,
        created_at_ms,
    }
}

#[allow(clippy::too_many_lines)]
fn parse_compaction_summary_markdown(body: &str) -> CompactionSummary {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Section {
        None,
        Goal,
        ModifiedFiles,
        KeyDecisions,
        HardConstraints,
        PendingAndErrors,
        PendingTasks,
        InspectedAnchors,
        RecoveredSnippets,
    }

    let mut summary = CompactionSummary::default();
    let mut section = Section::None;
    let mut snippet_fence_len: Option<usize> = None;
    let mut current_snippet: Option<(String, String)> = None;

    for line in body.lines() {
        let trimmed_start = line.trim_start();
        let run = backtick_run_len(trimmed_start);
        if let Some(open_len) = snippet_fence_len {
            if run >= open_len && trimmed_start.trim_end().bytes().all(|b| b == b'`') {
                snippet_fence_len = None;
                if let Some((hdr, code)) = current_snippet.take() {
                    summary
                        .recovered_snippets
                        .push(format!("{hdr}\n{}", code.trim_end()));
                }
            } else if let Some((_, ref mut code)) = current_snippet {
                code.push_str(line);
                code.push('\n');
            }
            continue;
        }
        if section == Section::RecoveredSnippets && current_snippet.is_some() && run >= 3 {
            snippet_fence_len = Some(run);
            continue;
        }

        let trimmed = line.trim();
        if let Some(heading) = trimmed.strip_prefix("## ") {
            if let Some((hdr, code)) = current_snippet.take() {
                summary.recovered_snippets.push(if code.is_empty() {
                    hdr
                } else {
                    format!("{hdr}\n{code}")
                });
            }
            section = match heading.trim() {
                "Current Goal" => Section::Goal,
                "Modified Files" => Section::ModifiedFiles,
                "Key Decisions" => Section::KeyDecisions,
                "Hard Constraints" => Section::HardConstraints,
                "Pending & Unresolved Errors" => Section::PendingAndErrors,
                "Pending Tasks" => Section::PendingTasks,
                "Inspected Files & Line Anchors (Read-Tracker Valid)" => Section::InspectedAnchors,
                "Recovered Recent Read Snippets" => Section::RecoveredSnippets,
                _ => Section::None,
            };
            continue;
        }

        if section == Section::Goal
            && !trimmed.is_empty()
            && !trimmed.starts_with("[Compaction Summary]")
        {
            if !summary.goal.is_empty() {
                summary.goal.push('\n');
            }
            summary.goal.push_str(trimmed);
            continue;
        }

        if let Some(item) = trimmed.strip_prefix("- ") {
            let item = item.trim();
            if item == "(none)" || item.is_empty() {
                continue;
            }
            match section {
                Section::ModifiedFiles => summary.modified_files.push(item.to_string()),
                Section::KeyDecisions => summary.key_decisions.push(item.to_string()),
                Section::HardConstraints => summary.hard_constraints.push(item.to_string()),
                Section::PendingAndErrors => summary.pending_and_errors.push(item.to_string()),
                Section::PendingTasks => summary.pending_tasks.push(item.to_string()),
                Section::InspectedAnchors => summary.inspected_anchors.push(item.to_string()),
                Section::RecoveredSnippets => {
                    if let Some((hdr, code)) = current_snippet.take() {
                        summary.recovered_snippets.push(if code.is_empty() {
                            hdr
                        } else {
                            format!("{hdr}\n{code}")
                        });
                    }
                    current_snippet = Some((item.to_string(), String::new()));
                }
                Section::None | Section::Goal => {}
            }
        }
    }

    if let Some((hdr, code)) = current_snippet.take() {
        summary.recovered_snippets.push(if code.is_empty() {
            hdr
        } else {
            format!("{hdr}\n{code}")
        });
    }
    summary
}

/// Pluggable summarizer used to condense compacted history prefix into [`CompactionSummary`].
#[async_trait]
pub trait CompactionSummarizer: Send + Sync {
    async fn summarize(
        &self,
        prefix_messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError>;

    async fn summarize_with_options(
        &self,
        prefix_messages: &[Message],
        _options: &SummarizeOptions,
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        self.summarize(prefix_messages, cancel).await
    }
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
            superseded_constraints: Vec::new(),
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
        self.summarize_with_telemetry_and_options(
            prefix_messages,
            &SummarizeOptions::default(),
            cancel,
        )
        .await
    }

    /// Summarize `prefix_messages` with optional [`SummarizeOptions`] focus guidance.
    pub async fn summarize_with_telemetry_and_options(
        &self,
        prefix_messages: &[Message],
        options: &SummarizeOptions,
        cancel: CancellationToken,
    ) -> Result<(CompactionSummary, TokenUsage, bool), ContextError> {
        let focus = options
            .focus_reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        self.summarize_recursive(
            prefix_messages,
            0,
            focus,
            &options.active_constraints,
            cancel,
        )
        .await
    }

    fn summarize_recursive<'a>(
        &'a self,
        prefix_messages: &'a [Message],
        depth: usize,
        focus_reason: Option<&'a str>,
        active_constraints: &'a [StickyConstraint],
        cancel: CancellationToken,
    ) -> SummaryTelemetryFuture<'a> {
        Box::pin(async move {
            if cancel.is_cancelled() {
                return Err(ContextError::Cancelled);
            }
            let transcript = render_prefix_for_summary(prefix_messages);
            let Some(window) = self.context_window else {
                return self
                    .invoke_summary_prompt(
                        build_summary_prompt(&transcript, focus_reason, active_constraints),
                        4_096,
                        cancel,
                    )
                    .await;
            };

            let reserve = DEFAULT_OUTPUT_RESERVE_TOKENS.min(window / 4).max(1);
            let max_input = window.saturating_sub(reserve);
            let sys_tokens = estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
            let prompt = build_summary_prompt(&transcript, focus_reason, active_constraints);

            if sys_tokens.saturating_add(estimate_text_tokens(&prompt)) <= max_input {
                let max_out = u32::try_from(reserve).unwrap_or(4_096);
                return self.invoke_summary_prompt(prompt, max_out, cancel).await;
            }

            let groups = partition_atomic_groups(prefix_messages);
            if groups.len() >= 2 && depth < MAX_MAP_REDUCE_DEPTH {
                return self
                    .map_reduce_groups(
                        prefix_messages,
                        &groups,
                        depth,
                        max_input,
                        reserve,
                        focus_reason,
                        active_constraints,
                        cancel,
                    )
                    .await;
            }

            let boilerplate_tokens = sys_tokens.saturating_add(estimate_text_tokens(
                &build_summary_prompt("", focus_reason, active_constraints),
            ));
            let allowed_transcript_tokens = max_input.saturating_sub(boilerplate_tokens).max(64);
            let truncated = truncate_transcript_to_fit(&transcript, allowed_transcript_tokens);
            let max_out = u32::try_from(reserve).unwrap_or(4_096);
            self.invoke_summary_prompt(
                build_summary_prompt(&truncated, focus_reason, active_constraints),
                max_out,
                cancel,
            )
            .await
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn map_reduce_groups(
        &self,
        prefix_messages: &[Message],
        groups: &[Range<usize>],
        depth: usize,
        max_input: u64,
        reserve: u64,
        focus_reason: Option<&str>,
        active_constraints: &[StickyConstraint],
        cancel: CancellationToken,
    ) -> Result<(CompactionSummary, TokenUsage, bool), ContextError> {
        let mid = find_balanced_group_midpoint(prefix_messages, groups);
        let split_msg_idx = groups[mid].start;
        let (left_sum, left_usage, left_strict) = self
            .summarize_recursive(
                &prefix_messages[..split_msg_idx],
                depth + 1,
                focus_reason,
                active_constraints,
                cancel.clone(),
            )
            .await?;
        let (right_sum, right_usage, right_strict) = self
            .summarize_recursive(
                &prefix_messages[split_msg_idx..],
                depth + 1,
                focus_reason,
                active_constraints,
                cancel.clone(),
            )
            .await?;

        let mut total_usage = left_usage;
        total_usage.accumulate(&right_usage);

        let sys_tokens = estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let reduce_prompt =
            build_reduce_summary_prompt(&left_sum, &right_sum, focus_reason, active_constraints);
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

fn format_focus_clause(focus_reason: Option<&str>) -> String {
    match focus_reason.map(str::trim).filter(|s| !s.is_empty()) {
        Some(reason) => format!(
            "\n\nPriority focus requested by the agent (preserve these decisions, file paths, and constraints verbatim): {reason}"
        ),
        None => String::new(),
    }
}

fn format_active_constraints_clause(active: &[StickyConstraint]) -> String {
    let items: Vec<&StickyConstraint> = active
        .iter()
        .filter(|c| matches!(c.status, ConstraintStatus::Active) && !c.text.trim().is_empty())
        .collect();
    if items.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "\n\nExisting Active Hard Constraints (ONLY mark one in `superseded_constraints` if this new transcript EXPLICITLY overrides, modifies, or revokes it; NEVER supersede merely because a constraint is not mentioned again. Output format: `superseded_constraints`: [{\"target_id\": \"c1\", \"reason\": \"...\", \"replaced_by\": \"optional new constraint text\"}]):",
    );
    for item in items {
        let _ = write!(out, "\n- [{}] {}", item.id, item.text.trim());
    }
    out
}

fn format_superseded_refs_section(
    left: &[SupersededConstraintRef],
    right: &[SupersededConstraintRef],
) -> String {
    let mut merged = Vec::new();
    merge_superseded_dedup(&mut merged, left.to_vec());
    merge_superseded_dedup(&mut merged, right.to_vec());
    if merged.is_empty() {
        return String::new();
    }
    let json = serde_json::to_string(&merged).unwrap_or_else(|_| "[]".to_owned());
    format!(
        "\n\nCandidate `superseded_constraints` identified across segments (preserve in merged JSON output): {json}"
    )
}

fn build_summary_prompt(
    transcript: &str,
    focus_reason: Option<&str>,
    active_constraints: &[StickyConstraint],
) -> String {
    let focus_clause = format_focus_clause(focus_reason);
    let active_clause = format_active_constraints_clause(active_constraints);
    let supersede_key = if active_clause.is_empty() {
        ""
    } else {
        ", and optional `superseded_constraints` (array of `{target_id, reason, replaced_by?}`)"
    };
    format!(
        "Summarize the following completed conversation prefix into strict JSON with keys \
         `goal` (string), `modified_files` (string[]), `key_decisions` (string[]), \
         `hard_constraints` (string[]), `pending_and_errors` (string[]){supersede_key}. \
         Preserve exact verbatim full file paths in `modified_files` (do not strip leading \
         directory prefixes like `/workspace/...`), and include every created or edited file. \
         In `hard_constraints`, preserve verbatim exact line numbers, version numbers, \
         timeouts, port numbers, CLI flags, and negative/prohibition rules \
         (e.g. MUST NOT / NEVER / forbidden) without paraphrasing or dropping numbers.{focus_clause}{active_clause}\n\n{transcript}"
    )
}

fn build_reduce_summary_prompt(
    left: &CompactionSummary,
    right: &CompactionSummary,
    focus_reason: Option<&str>,
    active_constraints: &[StickyConstraint],
) -> String {
    let focus_clause = format_focus_clause(focus_reason);
    let active_clause = format_active_constraints_clause(active_constraints);
    let superseded_clause =
        format_superseded_refs_section(&left.superseded_constraints, &right.superseded_constraints);
    let supersede_key = if active_clause.is_empty() && superseded_clause.is_empty() {
        ""
    } else {
        ", and optional `superseded_constraints` (array of `{target_id, reason, replaced_by?}`)"
    };
    format!(
        "Merge these two consecutive chronological conversation summaries (earlier first, later second) \
         into one strict JSON object with keys `goal`, `modified_files`, `key_decisions`, \
         `hard_constraints`, `pending_and_errors`{supersede_key}. Preserve all verbatim file paths and \
         hard constraints without dropping numbers or prohibitions.{focus_clause}{active_clause}{superseded_clause}\n\n\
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

fn merge_superseded_dedup(
    target: &mut Vec<SupersededConstraintRef>,
    extra: Vec<SupersededConstraintRef>,
) {
    for item in extra {
        let tid = item.target_id.trim();
        if tid.is_empty() {
            continue;
        }
        if let Some(pos) = target
            .iter()
            .position(|existing| existing.target_id.trim() == tid)
        {
            target[pos] = item;
        } else {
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
    merge_superseded_dedup(
        &mut left.superseded_constraints,
        right.superseded_constraints,
    );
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

    async fn summarize_with_options(
        &self,
        prefix_messages: &[Message],
        options: &SummarizeOptions,
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        let (summary, _, _) = self
            .summarize_with_telemetry_and_options(prefix_messages, options, cancel)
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
        self.summarize_with_options(prefix_messages, &SummarizeOptions::default(), cancel)
            .await
    }

    async fn summarize_with_options(
        &self,
        prefix_messages: &[Message],
        options: &SummarizeOptions,
        cancel: CancellationToken,
    ) -> Result<CompactionSummary, ContextError> {
        if cancel.is_cancelled() {
            return Err(ContextError::Cancelled);
        }
        match self
            .primary
            .summarize_with_options(prefix_messages, options, cancel.clone())
            .await
        {
            Ok(mut summary) if !summary.goal.trim().is_empty() => {
                merge_deterministic_compaction_artifacts(&mut summary, prefix_messages);
                Ok(summary)
            }
            Ok(_) | Err(_) => {
                self.fallback
                    .summarize_with_options(prefix_messages, options, cancel)
                    .await
            }
        }
    }
}

/// Kind of compaction event that produced a [`CompactionRecord`].
///
/// Used by JSONL persistence to distinguish full summary rewrites (which append
/// `EntryKind::Compaction`) from in-memory micro-compaction / DCP pruning (which
/// must NOT duplicate compaction entries or pollute JSONL raw history) and L2
/// PTL head truncations (which must record how many pre-turn messages were
/// dropped so new turn messages are still persisted without loss or duplication).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionKind {
    #[default]
    Full,
    Micro,
    PtlTruncate,
}

/// Persistence boundary metadata produced by L2 PTL head truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PtlTruncationBoundary {
    /// Total number of non-pinned messages dropped from the head of the transcript.
    pub dropped_messages: usize,
    /// Number of leading pinned summary messages preserved at index 0.
    pub pinned_head: usize,
    /// Number of synthetic omission placeholder user messages inserted at the head.
    pub synthetic_head: usize,
}

impl PtlTruncationBoundary {
    /// Merge a subsequent L2 PTL truncation boundary into `self`.
    pub fn accumulate(&mut self, next: Self) {
        if next.pinned_head > 0 {
            self.pinned_head = next.pinned_head;
            self.dropped_messages = self.dropped_messages.saturating_add(next.dropped_messages);
            self.synthetic_head = 0;
        } else {
            let consumed_synthetic = self.synthetic_head.min(next.dropped_messages);
            self.dropped_messages = self
                .dropped_messages
                .saturating_add(next.dropped_messages - consumed_synthetic);
            self.synthetic_head = (self.synthetic_head - consumed_synthetic)
                .saturating_add(next.synthetic_head);
        }
    }

    /// Compute the starting index inside the post-truncation `messages` slice for
    /// persisting only newly added turn messages.
    #[must_use]
    pub fn persist_start_index(&self, initial_len: usize, messages_len: usize) -> usize {
        let pre_turn_droppable = initial_len.saturating_sub(self.pinned_head);
        let surviving_pre_turn = pre_turn_droppable.saturating_sub(self.dropped_messages);
        self.pinned_head
            .saturating_add(self.synthetic_head)
            .saturating_add(surviving_pre_turn)
            .min(messages_len)
    }
}

/// Result of [`truncate_head_for_ptl_retry_with_boundary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtlTruncationResult {
    pub messages: Vec<Message>,
    pub boundary: PtlTruncationBoundary,
}

/// Telemetry emitted when compaction rewrites the prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionRecord {
    #[serde(default)]
    pub kind: CompactionKind,
    pub summary: CompactionSummary,
    pub compacted_message_count: usize,
    pub kept_message_count: usize,
    pub tokens_before: u64,
    pub tokens_after: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sticky_ledger: Option<StickyConstraintLedger>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ptl_boundary: Option<PtlTruncationBoundary>,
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
#[allow(clippy::too_many_arguments)]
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
    compact_if_needed_with_options(
        messages,
        system_and_tools_tokens,
        last_known_input_tokens,
        force,
        config,
        summarizer,
        cancel,
        output_reserve,
        &SummarizeOptions::default(),
    )
    .await
}

/// Compact `messages` with Span-based frozen prefix preservation, Tier-2 rollup,
/// sticky hard-constraints ledger, [`SummarizeOptions`] focus guidance, and L1 shedding.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub async fn compact_if_needed_with_options(
    messages: &[Message],
    system_and_tools_tokens: u64,
    last_known_input_tokens: Option<u64>,
    force: bool,
    config: &CompactionConfig,
    summarizer: &dyn CompactionSummarizer,
    cancel: CancellationToken,
    output_reserve: u64,
    options: &SummarizeOptions,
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
        let heuristic_after =
            system_and_tools_tokens.saturating_add(estimate_messages_tokens(&micro));
        let saved = heuristic_total.saturating_sub(heuristic_after);
        let tokens_after = effective_tokens.saturating_sub(saved).max(heuristic_after);
        if tokens_after < trigger_watermark && tokens_after <= max_total_tokens {
            return Ok(CompactionOutcome::Compacted {
                messages: micro,
                record: CompactionRecord {
                    kind: CompactionKind::Micro,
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
                    sticky_ledger: None,
                    ptl_boundary: None,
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

    let (mut ledger, mut frozen_spans, mut record_summary) =
        summarize_prefix_with_frozen_spans(prefix, summarizer, options, cancel.clone()).await?;
    let mut compacted = Vec::with_capacity(1 + kept_tail.len());
    compacted.push(Message::user(render_compaction_prefix(
        &ledger,
        &frozen_spans,
    )));
    compacted.extend(kept_tail.iter().cloned());

    shed_prefix_to_fit(&ledger, &mut frozen_spans, &mut compacted, message_budget);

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
                (ledger, frozen_spans, record_summary) =
                    summarize_prefix_with_frozen_spans(prefix, summarizer, options, cancel).await?;
                compacted = Vec::with_capacity(1 + kept_tail.len());
                compacted.push(Message::user(render_compaction_prefix(
                    &ledger,
                    &frozen_spans,
                )));
                compacted.extend(kept_tail.iter().cloned());
                shed_prefix_to_fit(&ledger, &mut frozen_spans, &mut compacted, message_budget);
            }
        }
    }

    if let Err(err) = validate_tool_call_closure(&compacted) {
        return Err(ContextError::ClosureViolation(format!("{err:?}")));
    }

    if let Some(latest) = frozen_spans.last() {
        record_summary = latest.summary.clone();
    }
    record_summary.hard_constraints = ledger.active_texts();

    let tokens_after = system_and_tools_tokens.saturating_add(estimate_messages_tokens(&compacted));
    let sticky_ledger = (!ledger.items.is_empty() || ledger.min_next_id > 1).then_some(ledger);
    Ok(CompactionOutcome::Compacted {
        messages: compacted,
        record: CompactionRecord {
            kind: CompactionKind::Full,
            summary: record_summary,
            compacted_message_count: prefix.len(),
            kept_message_count: kept_tail.len(),
            tokens_before: effective_tokens,
            tokens_after,
            sticky_ledger,
            ptl_boundary: None,
        },
    })
}

fn span_id_number_bounds(span_id: &str) -> Option<(usize, usize)> {
    let mut min_n: Option<usize> = None;
    let mut max_n: Option<usize> = None;
    let mut rest = span_id;
    while let Some(pos) = rest.find("span-") {
        let after = &rest[pos + 5..];
        let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits_len > 0
            && let Ok(num) = after[..digits_len].parse::<usize>()
        {
            min_n = Some(min_n.map_or(num, |m| m.min(num)));
            max_n = Some(max_n.map_or(num, |m| m.max(num)));
        }
        rest = after;
    }
    min_n.zip(max_n)
}

async fn summarize_prefix_with_frozen_spans(
    prefix: &[Message],
    summarizer: &dyn CompactionSummarizer,
    options: &SummarizeOptions,
    cancel: CancellationToken,
) -> Result<
    (
        StickyConstraintLedger,
        Vec<FrozenSpanSummary>,
        CompactionSummary,
    ),
    ContextError,
> {
    let (mut ledger, mut frozen_spans, active_prefix) = match prefix.first() {
        Some(first) if is_compaction_summary_message(first) => {
            let first_text = first.text_content();
            if let Some((mut parsed_ledger, parsed_spans)) = parse_compaction_prefix(&first_text) {
                if !first_text.contains(STICKY_LEDGER_HEADING)
                    && !first_text.contains(LEDGER_META_PREFIX)
                {
                    for span in &parsed_spans {
                        parsed_ledger.merge_active(&span.summary.hard_constraints, 0);
                    }
                }
                (parsed_ledger, parsed_spans, &prefix[1..])
            } else {
                (StickyConstraintLedger::default(), Vec::new(), prefix)
            }
        }
        _ => (StickyConstraintLedger::default(), Vec::new(), prefix),
    };

    let next_span_num = frozen_spans
        .iter()
        .filter_map(|s| span_id_number_bounds(&s.span_id).map(|(_, hi)| hi))
        .max()
        .unwrap_or(0)
        + 1;

    let latest_summary = if !active_prefix.is_empty() {
        let mut enriched_options = options.clone();
        if enriched_options.active_constraints.is_empty() {
            enriched_options.active_constraints =
                ledger.active_items().into_iter().cloned().collect();
        }

        let new_summary = summarizer
            .summarize_with_options(active_prefix, &enriched_options, cancel)
            .await?;
        let span_id = format!("span-{next_span_num}");
        apply_constraints_and_supersedes(
            &mut ledger,
            active_prefix,
            &new_summary,
            next_span_num,
            &span_id,
        );

        frozen_spans.push(FrozenSpanSummary {
            span_id,
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: truncate_inline(&new_summary.goal, 80),
            summary: new_summary.clone(),
            tokens_before: estimate_messages_tokens(active_prefix),
            created_at_ms: current_unix_ms(),
        });
        new_summary
    } else if let Some(last) = frozen_spans.last() {
        last.summary.clone()
    } else {
        CompactionSummary::default()
    };

    while frozen_spans.len() > MAX_FROZEN_SPANS {
        let oldest = frozen_spans.remove(0);
        let second = frozen_spans.remove(0);
        let tokens_before = oldest.tokens_before.saturating_add(second.tokens_before);
        let covered_from = oldest
            .covered_from_entry_id
            .or(second.covered_from_entry_id);
        let covered_to = second.covered_to_entry_id.or(oldest.covered_to_entry_id);
        let span_id = match (
            span_id_number_bounds(&oldest.span_id),
            span_id_number_bounds(&second.span_id),
        ) {
            (Some((lo, _)), Some((_, hi))) => format!("rollup-span-{lo}..span-{hi}"),
            _ => format!("rollup-{}", oldest.span_id),
        };
        let merged = merge_compaction_summaries(oldest.summary, second.summary);
        let label = truncate_inline(&merged.goal, 80);
        frozen_spans.insert(
            0,
            FrozenSpanSummary {
                span_id,
                tier: 2,
                covered_from_entry_id: covered_from,
                covered_to_entry_id: covered_to,
                label,
                summary: merged,
                tokens_before,
                created_at_ms: current_unix_ms(),
            },
        );
    }

    Ok((ledger, frozen_spans, latest_summary))
}

fn normalize_constraint_text(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn apply_constraints_and_supersedes(
    ledger: &mut StickyConstraintLedger,
    active_prefix: &[Message],
    new_summary: &CompactionSummary,
    next_span_num: usize,
    span_id: &str,
) {
    let prior_active_ids: HashSet<String> = ledger
        .active_items()
        .into_iter()
        .map(|c| c.id.clone())
        .collect();
    let prior_active_text_by_id: HashMap<String, String> = ledger
        .active_items()
        .into_iter()
        .map(|c| (c.id.clone(), c.text.clone()))
        .collect();

    let mut valid_supersedes: Vec<SupersededConstraintRef> = Vec::new();
    for item in &new_summary.superseded_constraints {
        let tid = item.target_id.trim();
        let reason = item.reason.trim();
        if !prior_active_ids.contains(tid) || reason.is_empty() {
            continue;
        }
        let normalized_ref = SupersededConstraintRef {
            target_id: tid.to_owned(),
            reason: reason.to_owned(),
            replaced_by: item
                .replaced_by
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        };
        if let Some(pos) = valid_supersedes
            .iter()
            .position(|existing| existing.target_id == tid)
        {
            valid_supersedes[pos] = normalized_ref;
        } else {
            valid_supersedes.push(normalized_ref);
        }
    }

    let superseded_norm_texts: HashSet<String> = valid_supersedes
        .iter()
        .filter_map(|sup| prior_active_text_by_id.get(&sup.target_id))
        .map(|txt| normalize_constraint_text(txt))
        .collect();

    let deterministic_constraints: Vec<String> = extract_hard_constraints(active_prefix)
        .into_iter()
        .filter(|c| {
            let norm = normalize_constraint_text(c);
            !superseded_norm_texts
                .iter()
                .any(|old| norm == *old || (old.len() >= 8 && norm.contains(old.as_str())))
        })
        .collect();
    let summary_constraints: Vec<String> = new_summary
        .hard_constraints
        .iter()
        .filter(|c| !superseded_norm_texts.contains(&normalize_constraint_text(c)))
        .cloned()
        .collect();
    let replacement_constraints: Vec<String> = valid_supersedes
        .iter()
        .filter_map(|sup| sup.replaced_by.as_ref())
        .filter(|rep| !rep.starts_with('c') || !rep[1..].chars().all(|ch| ch.is_ascii_digit()))
        .filter(|rep| !superseded_norm_texts.contains(&normalize_constraint_text(rep)))
        .cloned()
        .collect();

    ledger.merge_active(&deterministic_constraints, next_span_num);
    ledger.merge_active(&summary_constraints, next_span_num);
    ledger.merge_active(&replacement_constraints, next_span_num);

    for sup in &valid_supersedes {
        let by_id = sup
            .replaced_by
            .as_deref()
            .and_then(|rep| {
                let rep_norm = normalize_constraint_text(rep);
                ledger
                    .active_items()
                    .into_iter()
                    .find(|item| {
                        item.id != sup.target_id
                            && (item.id == rep || normalize_constraint_text(&item.text) == rep_norm)
                    })
                    .map(|item| item.id.clone())
            })
            .unwrap_or_else(|| span_id.to_owned());
        ledger.supersede(&sup.target_id, by_id, &sup.reason);
    }
}

fn current_unix_ms() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis()),
    )
    .unwrap_or(u64::MAX)
}

fn shed_prefix_to_fit(
    ledger: &StickyConstraintLedger,
    frozen_spans: &mut [FrozenSpanSummary],
    compacted: &mut [Message],
    message_budget: u64,
) {
    for i in 0..frozen_spans.len() {
        if estimate_messages_tokens(compacted) <= message_budget {
            return;
        }
        if !frozen_spans[i].summary.recovered_snippets.is_empty() {
            frozen_spans[i].summary.recovered_snippets.clear();
            compacted[0] = Message::user(render_compaction_prefix(ledger, frozen_spans));
        }
    }
    for i in 0..frozen_spans.len() {
        if estimate_messages_tokens(compacted) <= message_budget {
            return;
        }
        if !frozen_spans[i].summary.inspected_anchors.is_empty() {
            frozen_spans[i].summary.inspected_anchors.clear();
            compacted[0] = Message::user(render_compaction_prefix(ledger, frozen_spans));
        }
    }
}

/// DCP selective pruning: fold only `ToolResult` bodies matching `call_ids` in place
/// without deleting messages or breaking `tool_call` closure.
pub fn prune_tool_results_by_call_ids(
    messages: &[Message],
    call_ids: &[String],
    reason: Option<&str>,
) -> Option<(Vec<Message>, usize)> {
    let target_ids: HashSet<&str> = call_ids
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if target_ids.is_empty() {
        return None;
    }
    let detail = reason
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("superseded exploration branch");

    let mut out = messages.to_vec();
    let mut pruned_count = 0usize;
    for msg in &mut out {
        for block in &mut msg.content {
            if let ContentBlock::ToolResult {
                tool_call_id,
                content,
                is_error,
            } = block
                && target_ids.contains(tool_call_id.as_str())
                && !content.starts_with("[Pruned by compact(prune):")
            {
                let orig_bytes = content.len();
                *content = format!(
                    "[Pruned by compact(prune): {detail} ({orig_bytes} bytes omitted, err={is_error})]"
                );
                pruned_count += 1;
            }
        }
    }

    if pruned_count == 0 {
        return None;
    }
    validate_tool_call_closure(&out).ok()?;
    Some((out, pruned_count))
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
            kind: CompactionKind::Micro,
            summary: CompactionSummary {
                goal: "Time-based micro-compaction after prompt cache expiry (0 LLM calls)"
                    .to_owned(),
                ..Default::default()
            },
            compacted_message_count: compacted_count,
            kept_message_count: kept_count,
            tokens_before,
            tokens_after,
            sticky_ledger: None,
            ptl_boundary: None,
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
    let trimmed = strip_compaction_summary_wrapper(&text);
    trimmed.starts_with("[Compaction Summary]")
        || trimmed.starts_with("## Active Hard Constraints")
        || trimmed.starts_with("<!-- orangeagent:span ")
        || trimmed.starts_with(LEDGER_META_PREFIX)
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
    truncate_head_for_ptl_retry_with_boundary(
        messages,
        min_drop_groups,
        target_tokens,
        pin_leading_summary,
    )
    .map(|res| res.messages)
}

/// Same as [`truncate_head_for_ptl_retry`], additionally returning the
/// [`PtlTruncationBoundary`] needed to persist post-turn messages without loss or duplication.
pub fn truncate_head_for_ptl_retry_with_boundary(
    messages: &[Message],
    min_drop_groups: usize,
    target_tokens: Option<u64>,
    pin_leading_summary: bool,
) -> Option<PtlTruncationResult> {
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
        let tail_start = groups[1 + drop_count].start;
        let tail = &messages[tail_start..];
        let mut out = Vec::with_capacity(pinned.len() + tail.len());
        out.extend_from_slice(pinned);
        out.extend_from_slice(tail);
        validate_tool_call_closure(&out).ok()?;
        return Some(PtlTruncationResult {
            messages: out,
            boundary: PtlTruncationBoundary {
                dropped_messages: tail_start.saturating_sub(pinned.len()),
                pinned_head: pinned.len(),
                synthetic_head: 0,
            },
        });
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

    let tail_start = groups[drop_groups].start;
    let tail = &messages[tail_start..];
    let needs_synthetic = tail.first().is_some_and(|m| m.role != Role::User);
    let mut out = Vec::with_capacity(tail.len() + usize::from(needs_synthetic));
    if needs_synthetic {
        out.push(Message::user(
            "[Earlier turns omitted due to prompt length limit]",
        ));
    }
    out.extend_from_slice(tail);
    validate_tool_call_closure(&out).ok()?;
    Some(PtlTruncationResult {
        messages: out,
        boundary: PtlTruncationBoundary {
            dropped_messages: tail_start,
            pinned_head: 0,
            synthetic_head: usize::from(needs_synthetic),
        },
    })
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
        superseded_constraints: Vec::new(),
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
            superseded_constraints: Vec::new(),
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
            + estimate_text_tokens(&build_summary_prompt("", None, &[]))
            + estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let half_tokens =
            estimate_text_tokens(&render_prefix_for_summary(&prefix[..prefix.len() / 2]))
                + estimate_text_tokens(&build_summary_prompt("", None, &[]))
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
        let wrap_probe = |sum: &CompactionSummary| {
            let span = FrozenSpanSummary {
                span_id: "span-1".into(),
                tier: 1,
                covered_from_entry_id: None,
                covered_to_entry_id: None,
                label: truncate_inline(&sum.goal, 80),
                summary: sum.clone(),
                tokens_before: 100_000,
                created_at_ms: 1_700_000_000_000,
            };
            estimate_message_tokens(&Message::user(render_frozen_span(&span)))
        };
        let full_summary_tokens = wrap_probe(&s);
        s.recovered_snippets.clear();
        let no_snippets_tokens = wrap_probe(&s);
        s.inspected_anchors.clear();
        let bare_summary_tokens = wrap_probe(&s);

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

    #[tokio::test]
    async fn llm_summarizer_injects_focus_reason_into_prompt() {
        use std::sync::Mutex;

        use orangeagent_ai::AiError;

        struct RecordingProvider {
            prompts: Mutex<Vec<String>>,
        }

        #[async_trait]
        impl LlmProvider for RecordingProvider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::Anthropic
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                cancel: CancellationToken,
            ) -> Result<orangeagent_ai::EventStream, AiError> {
                let text = request
                    .messages
                    .first()
                    .map_or_default(Message::text_content);
                self.prompts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(text);
                let json = r#"{"goal":"Focused summary","modified_files":[],"key_decisions":[],"hard_constraints":[],"pending_and_errors":[]}"#;
                Ok(orangeagent_ai::stream_from_events(
                    vec![
                        Ok(StreamEvent::TextDelta {
                            text: json.to_string(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ],
                    cancel,
                ))
            }
        }

        let provider = Arc::new(RecordingProvider {
            prompts: Mutex::new(Vec::new()),
        });
        let summarizer =
            LlmCompactionSummarizer::new(Arc::clone(&provider) as Arc<dyn LlmProvider>, "haiku");
        let prefix = build_tool_round(1, 20);
        let options = SummarizeOptions {
            focus_reason: Some("retain auth.rs JWT expiry".into()),
            active_constraints: Vec::new(),
        };

        let summary = summarizer
            .summarize_with_options(&prefix, &options, CancellationToken::new())
            .await
            .expect("summarize with focus");
        assert_eq!(summary.goal, "Focused summary");
        let prompts = provider
            .prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(prompts.len(), 1);
        assert!(prompts[0].contains("retain auth.rs JWT expiry"));
    }

    #[test]
    fn prune_tool_results_by_call_ids_folds_only_targets_and_preserves_closure() {
        let mut messages = build_tool_round(1, 300);
        messages.extend(build_tool_round(2, 300));

        let (pruned, count) = prune_tool_results_by_call_ids(
            &messages,
            &["call_1_a".into()],
            Some("superseded read"),
        )
        .expect("should prune call_1_a");
        assert_eq!(count, 1);
        assert_eq!(validate_tool_call_closure(&pruned), Ok(()));

        let folded = match &pruned[2].content[0] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            other => panic!("expected ToolResult, got {other:?}"),
        };
        assert!(folded.starts_with("[Pruned by compact(prune): superseded read"));

        let untouched = match &pruned[7].content[0] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            other => panic!("expected ToolResult, got {other:?}"),
        };
        assert!(untouched.contains("contents-2:"));

        assert!(
            prune_tool_results_by_call_ids(&pruned, &["call_1_a".into()], None).is_none(),
            "re-pruning already pruned call_id should be a no-op"
        );
        assert!(prune_tool_results_by_call_ids(&messages, &["nonexistent".into()], None).is_none());
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn span_freezing_skips_frozen_spans_preserves_sticky_constraints_and_rolls_up_past_four()
    {
        use std::sync::Mutex;

        struct RecordingNoConstraintsSummarizer {
            seen_prefixes: Mutex<Vec<Vec<String>>>,
        }

        #[async_trait]
        impl CompactionSummarizer for RecordingNoConstraintsSummarizer {
            async fn summarize(
                &self,
                prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                let texts: Vec<String> =
                    prefix_messages.iter().map(Message::text_content).collect();
                self.seen_prefixes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(texts);
                Ok(CompactionSummary {
                    goal: format!("Span goal ({} msgs)", prefix_messages.len()),
                    hard_constraints: Vec::new(),
                    ..CompactionSummary::default()
                })
            }
        }

        let summarizer = RecordingNoConstraintsSummarizer {
            seen_prefixes: Mutex::new(Vec::new()),
        };
        let cfg = CompactionConfig {
            context_window: 100_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 1,
        };

        let mut messages = vec![
            Message::user("MUST NEVER drop auth_token_ttl=300"),
            Message::assistant_text("Noted auth_token_ttl=300."),
        ];

        for round in 1..=6 {
            messages.extend(build_tool_round(round, 40));
            messages.extend(build_tool_round(round + 100, 40));
            let CompactionOutcome::Compacted {
                messages: compacted,
                ..
            } = compact_if_needed(
                &messages,
                0,
                None,
                true,
                &cfg,
                &summarizer,
                CancellationToken::new(),
            )
            .await
            .expect("compact round")
            else {
                panic!("expected Compacted at round {round}");
            };
            messages = compacted;

            if round == 3 {
                let (ledger, spans) =
                    parse_compaction_prefix(&messages[0].text_content()).expect("parse v5 prefix");
                assert_eq!(spans.len(), 3);
                assert!(spans.iter().all(|s| s.tier == 1));
                assert!(
                    ledger
                        .active_texts()
                        .iter()
                        .any(|t| t.contains("auth_token_ttl=300"))
                );
                assert!(
                    messages[0]
                        .text_content()
                        .contains("MUST NEVER drop auth_token_ttl=300")
                );
            }
        }

        let seen = summarizer
            .seen_prefixes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(seen.len(), 6);
        assert!(seen[0].iter().any(|t| t.contains("auth_token_ttl=300")));
        for later_prefix in &seen[1..] {
            assert!(
                !later_prefix
                    .iter()
                    .any(|t| t.contains("<!-- orangeagent:span ")
                        || t.contains("auth_token_ttl=300")),
                "frozen spans and Turn #0 must not be re-summarized"
            );
        }

        let (final_ledger, final_spans) =
            parse_compaction_prefix(&messages[0].text_content()).expect("parse final prefix");
        assert_eq!(final_spans.len(), 4);
        assert_eq!(final_spans[0].tier, 2);
        assert_eq!(final_spans[0].span_id, "rollup-span-1..span-3");
        assert!(final_spans[1..].iter().all(|s| s.tier == 1));
        assert!(
            final_ledger
                .active_texts()
                .iter()
                .any(|t| t.contains("auth_token_ttl=300"))
        );
    }

    #[test]
    fn sticky_constraint_ledger_deduplicates_and_supersedes_explicitly() {
        let mut ledger = StickyConstraintLedger::default();
        let added = ledger.merge_active(
            &[
                "NEVER force-push main".into(),
                "  never force-push main  ".into(),
                "Keep port 8080".into(),
                "   ".into(),
            ],
            1,
        );
        assert_eq!(added, 2);
        assert_eq!(ledger.active_items().len(), 2);

        assert!(ledger.supersede("c2", "c3", "Port changed to 9090"));
        assert!(!ledger.supersede("nonexistent", "c3", "n/a"));
        assert_eq!(ledger.active_items().len(), 1);
        assert_eq!(ledger.items.len(), 2);
        let md = ledger.render_markdown();
        assert!(md.contains("NEVER force-push main"));
        assert!(!md.contains("Keep port 8080"));
    }

    #[tokio::test]
    async fn sticky_ledger_roundtrip_avoids_id_collision_and_resurrection() {
        let mut ledger = StickyConstraintLedger::default();
        ledger.merge_active(&["C1 old rule".into(), "C2 active rule".into()], 1);
        assert!(ledger.supersede("c1", "c3", "obsolete"));

        let span = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "Phase 1".into(),
            summary: CompactionSummary {
                goal: "Phase 1".into(),
                hard_constraints: vec!["C1 old rule".into(), "C2 active rule".into()],
                ..CompactionSummary::default()
            },
            tokens_before: 500,
            created_at_ms: 1,
        };
        let rendered = render_compaction_prefix(&ledger, &[span]);
        let mut messages = vec![Message::user(rendered)];
        messages.extend(build_tool_round(1, 20));
        messages.push(Message::user("MUST NEVER break C3 new rule"));
        messages.extend(build_tool_round(2, 20));

        let cfg = CompactionConfig {
            context_window: 100_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 1,
        };
        let CompactionOutcome::Compacted {
            messages: compacted,
            ..
        } = compact_if_needed(
            &messages,
            0,
            None,
            true,
            &cfg,
            &DeterministicFallbackSummarizer,
            CancellationToken::new(),
        )
        .await
        .expect("compact")
        else {
            panic!("expected Compacted");
        };

        let (parsed_ledger, _) =
            parse_compaction_prefix(&compacted[0].text_content()).expect("parse");
        let texts = parsed_ledger.active_texts();
        assert!(!texts.iter().any(|t| t == "C1 old rule"));
        assert!(texts.iter().any(|t| t == "C2 active rule"));
        assert!(
            texts
                .iter()
                .any(|t| t.contains("MUST NEVER break C3 new rule"))
        );
        let ids: Vec<&str> = parsed_ledger.items.iter().map(|i| i.id.as_str()).collect();
        let unique: HashSet<&str> = ids.iter().copied().collect();
        assert_eq!(ids.len(), unique.len(), "constraint IDs must be unique");
        assert!(ids.contains(&"c3"));
    }

    #[test]
    fn parse_compaction_prefix_ignores_span_markers_inside_fenced_snippets_and_unwraps_xml() {
        let mut ledger = StickyConstraintLedger::default();
        ledger.merge_active(&["NEVER drop fence test".into()], 1);
        let span = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 1,
            covered_from_entry_id: Some("e1".into()),
            covered_to_entry_id: Some("e4".into()),
            label: "Inspect compaction.rs".into(),
            summary: CompactionSummary {
                goal: "Inspect compaction.rs".into(),
                recovered_snippets: vec![
                    "compaction.rs:1-5\n```rust\n<!-- orangeagent:span id=fake tier=9 -->\n```"
                        .into(),
                ],
                ..CompactionSummary::default()
            },
            tokens_before: 1_200,
            created_at_ms: 42,
        };
        let rendered = render_compaction_prefix(&ledger, &[span]);
        let xml_wrapped = format!("<compaction_summary>\n{rendered}\n</compaction_summary>");
        let msg = Message::user(xml_wrapped.clone());
        assert!(is_compaction_summary_message(&msg));

        let (parsed_ledger, parsed_spans) =
            parse_compaction_prefix(&xml_wrapped).expect("parse xml-wrapped prefix");
        assert_eq!(parsed_ledger.active_texts(), vec!["NEVER drop fence test"]);
        assert_eq!(parsed_spans.len(), 1);
        assert_eq!(parsed_spans[0].span_id, "span-1");
        assert_eq!(parsed_spans[0].covered_from_entry_id.as_deref(), Some("e1"));
        assert_eq!(parsed_spans[0].covered_to_entry_id.as_deref(), Some("e4"));
        assert_eq!(parsed_spans[0].summary.recovered_snippets.len(), 1);
        assert!(
            parsed_spans[0].summary.recovered_snippets[0]
                .contains("<!-- orangeagent:span id=fake tier=9 -->")
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn llm_summarizer_supersedes_conflicting_constraint_with_replacement_id() {
        use std::sync::Mutex;

        struct ScriptedSupersedeProvider {
            prompts: Mutex<Vec<String>>,
            responses: Mutex<Vec<String>>,
        }

        #[async_trait]
        impl LlmProvider for ScriptedSupersedeProvider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::Anthropic
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                cancel: CancellationToken,
            ) -> Result<orangeagent_ai::EventStream, orangeagent_ai::AiError> {
                let prompt_text = request
                    .messages
                    .iter()
                    .map(Message::text_content)
                    .collect::<Vec<_>>()
                    .join("\n");
                self.prompts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(prompt_text);
                let reply = {
                    let mut q = self
                        .responses
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if q.is_empty() {
                        "{}".to_owned()
                    } else {
                        q.remove(0)
                    }
                };
                Ok(orangeagent_ai::stream_from_events(
                    vec![
                        Ok(StreamEvent::TextDelta { text: reply }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ],
                    cancel,
                ))
            }
        }

        let r1_json = serde_json::json!({
            "goal": "Initial timeout rule",
            "modified_files": [],
            "key_decisions": [],
            "hard_constraints": ["MUST use timeout 30s"],
            "pending_and_errors": []
        })
        .to_string();
        let r2_json = serde_json::json!({
            "goal": "Update timeout to 60s",
            "modified_files": [],
            "key_decisions": [],
            "hard_constraints": ["MUST use timeout 60s"],
            "pending_and_errors": [],
            "superseded_constraints": [
                {
                    "target_id": "c1",
                    "reason": "user raised timeout from 30s to 60s",
                    "replaced_by": "MUST use timeout 60s"
                }
            ]
        })
        .to_string();

        let provider = Arc::new(ScriptedSupersedeProvider {
            prompts: Mutex::new(Vec::new()),
            responses: Mutex::new(vec![r1_json, r2_json]),
        });
        let summarizer =
            LlmCompactionSummarizer::new(Arc::clone(&provider) as Arc<dyn LlmProvider>, "haiku");
        let cfg = CompactionConfig {
            context_window: 100_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 1,
        };

        let mut msgs1 = vec![Message::user("MUST use timeout 30s")];
        msgs1.extend(build_tool_round(1, 20));
        msgs1.extend(build_tool_round(2, 20));
        let CompactionOutcome::Compacted {
            messages: compacted1,
            ..
        } = compact_if_needed(
            &msgs1,
            0,
            None,
            true,
            &cfg,
            &summarizer,
            CancellationToken::new(),
        )
        .await
        .expect("round 1")
        else {
            panic!("expected compacted round 1");
        };

        let mut msgs2 = compacted1;
        msgs2.push(Message::user("Actually change timeout to 60s now."));
        msgs2.extend(build_tool_round(3, 20));
        let CompactionOutcome::Compacted {
            messages: compacted2,
            record: record2,
        } = compact_if_needed(
            &msgs2,
            0,
            None,
            true,
            &cfg,
            &summarizer,
            CancellationToken::new(),
        )
        .await
        .expect("round 2")
        else {
            panic!("expected compacted round 2");
        };

        let prompts = provider
            .prompts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(prompts.len(), 2);
        assert!(!prompts[0].contains("Existing Active Hard Constraints"));
        assert!(prompts[1].contains("Existing Active Hard Constraints"));
        assert!(prompts[1].contains("[c1] MUST use timeout 30s"));

        let ledger = record2.sticky_ledger.expect("sticky_ledger");
        assert_eq!(ledger.items.len(), 2);
        assert_eq!(
            ledger.items[0].status,
            ConstraintStatus::Superseded {
                by_id: "c2".to_owned(),
                reason: "user raised timeout from 30s to 60s".to_owned(),
            }
        );
        assert_eq!(ledger.items[1].id, "c2");
        assert_eq!(ledger.items[1].status, ConstraintStatus::Active);

        let (parsed_ledger, _) =
            parse_compaction_prefix(&compacted2[0].text_content()).expect("parse prefix");
        assert_eq!(parsed_ledger.active_texts(), vec!["MUST use timeout 60s"]);
        assert!(
            !compacted2[0]
                .text_content()
                .contains("<!-- orangeagent:ledger ")
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn pure_revocation_of_highest_id_emits_watermark_and_prevents_id_collision() {
        struct RevokeSummarizer {
            round: std::sync::atomic::AtomicUsize,
        }

        #[async_trait]
        impl CompactionSummarizer for RevokeSummarizer {
            async fn summarize(
                &self,
                _prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                let n = self.round.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    Ok(CompactionSummary {
                        goal: "Revoke c1".into(),
                        superseded_constraints: vec![SupersededConstraintRef {
                            target_id: "c1".into(),
                            reason: "user cancelled the rule".into(),
                            replaced_by: None,
                        }],
                        ..CompactionSummary::default()
                    })
                } else {
                    Ok(CompactionSummary {
                        goal: "Add new rule".into(),
                        hard_constraints: vec!["MUST use TLS 1.3".into()],
                        ..CompactionSummary::default()
                    })
                }
            }
        }

        let mut initial_ledger = StickyConstraintLedger::default();
        initial_ledger.merge_active(&["NEVER touch legacy.rs".into()], 1);
        let span1 = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "Init".into(),
            summary: CompactionSummary {
                goal: "Init".into(),
                hard_constraints: vec!["NEVER touch legacy.rs".into()],
                ..CompactionSummary::default()
            },
            tokens_before: 100,
            created_at_ms: 1,
        };
        let mut msgs = vec![Message::user(render_compaction_prefix(
            &initial_ledger,
            &[span1],
        ))];
        msgs.push(Message::user("Cancel the rule about legacy.rs."));
        msgs.extend(build_tool_round(1, 20));

        let cfg = CompactionConfig {
            context_window: 100_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 1,
        };
        let summarizer = RevokeSummarizer {
            round: std::sync::atomic::AtomicUsize::new(0),
        };

        let CompactionOutcome::Compacted {
            messages: compacted1,
            record: record1,
        } = compact_if_needed(
            &msgs,
            0,
            None,
            true,
            &cfg,
            &summarizer,
            CancellationToken::new(),
        )
        .await
        .expect("revoke round")
        else {
            panic!("expected compacted");
        };

        assert!(is_compaction_summary_message(&compacted1[0]));
        assert!(
            compacted1[0]
                .text_content()
                .contains("<!-- orangeagent:ledger next_id=2 -->")
        );
        let ledger1 = record1.sticky_ledger.expect("ledger1");
        assert_eq!(
            ledger1.items[0].status,
            ConstraintStatus::Superseded {
                by_id: "span-2".to_owned(),
                reason: "user cancelled the rule".to_owned(),
            }
        );

        let mut msgs2 = compacted1;
        msgs2.push(Message::user("MUST use TLS 1.3"));
        msgs2.extend(build_tool_round(2, 20));
        let CompactionOutcome::Compacted {
            record: record2, ..
        } = compact_if_needed(
            &msgs2,
            0,
            None,
            true,
            &cfg,
            &summarizer,
            CancellationToken::new(),
        )
        .await
        .expect("round 2")
        else {
            panic!("expected compacted round 2");
        };
        let ledger2 = record2.sticky_ledger.expect("ledger2");
        assert_eq!(ledger2.items.len(), 1);
        assert_eq!(ledger2.items[0].id, "c2");
        assert_eq!(ledger2.items[0].text, "MUST use TLS 1.3");
        assert!(
            !ledger2
                .active_texts()
                .iter()
                .any(|t| t == "NEVER touch legacy.rs")
        );
    }

    #[tokio::test]
    async fn supersede_guardrails_reject_unknown_blank_same_round_and_prevent_resurrection() {
        struct AdversarialSummarizer;

        #[async_trait]
        impl CompactionSummarizer for AdversarialSummarizer {
            async fn summarize(
                &self,
                _prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                Ok(CompactionSummary {
                    goal: "Adversarial supersede test".into(),
                    hard_constraints: vec![
                        "MUST keep port 8080".into(),
                        "MUST use port 9090".into(),
                    ],
                    superseded_constraints: vec![
                        SupersededConstraintRef {
                            target_id: "c1".into(),
                            reason: "port changed to 9090".into(),
                            replaced_by: Some("MUST use port 9090".into()),
                        },
                        SupersededConstraintRef {
                            target_id: "c99".into(),
                            reason: "hallucinated id".into(),
                            replaced_by: None,
                        },
                        SupersededConstraintRef {
                            target_id: "c2".into(),
                            reason: "   ".into(),
                            replaced_by: None,
                        },
                        SupersededConstraintRef {
                            target_id: "c3".into(),
                            reason: "cannot supersede same-round addition".into(),
                            replaced_by: None,
                        },
                    ],
                    ..CompactionSummary::default()
                })
            }
        }

        let mut ledger = StickyConstraintLedger::default();
        ledger.merge_active(
            &["MUST keep port 8080".into(), "NEVER force push".into()],
            1,
        );
        let span1 = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "Init".into(),
            summary: CompactionSummary {
                goal: "Init".into(),
                ..CompactionSummary::default()
            },
            tokens_before: 100,
            created_at_ms: 1,
        };
        let mut msgs = vec![Message::user(render_compaction_prefix(&ledger, &[span1]))];
        msgs.push(Message::user(
            "Revoke 'MUST keep port 8080' and instead MUST use port 9090.",
        ));
        msgs.extend(build_tool_round(1, 20));

        let cfg = CompactionConfig {
            context_window: 100_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 1,
        };
        let CompactionOutcome::Compacted { record, .. } = compact_if_needed(
            &msgs,
            0,
            None,
            true,
            &cfg,
            &AdversarialSummarizer,
            CancellationToken::new(),
        )
        .await
        .expect("compact") else {
            panic!("expected compacted");
        };

        let out_ledger = record.sticky_ledger.expect("ledger");
        assert!(matches!(
            out_ledger.items[0].status,
            ConstraintStatus::Superseded { ref by_id, .. } if by_id == "c3"
        ));
        assert_eq!(out_ledger.items[1].status, ConstraintStatus::Active);
        assert_eq!(out_ledger.items[2].id, "c3");
        assert_eq!(out_ledger.items[2].status, ConstraintStatus::Active);
        assert_eq!(
            out_ledger.active_texts(),
            vec!["NEVER force push", "MUST use port 9090"]
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn l0_map_reduce_propagates_and_deduplicates_superseded_constraints() {
        let left_json = serde_json::json!({
            "goal": "Left half",
            "modified_files": [],
            "key_decisions": [],
            "hard_constraints": [],
            "pending_and_errors": [],
            "superseded_constraints": [
                { "target_id": "c1", "reason": "early draft override" }
            ]
        })
        .to_string();
        let right_json = serde_json::json!({
            "goal": "Right half",
            "modified_files": [],
            "key_decisions": [],
            "hard_constraints": ["MUST use v2 API"],
            "pending_and_errors": [],
            "superseded_constraints": [
                { "target_id": "c1", "reason": "final override to v2 API", "replaced_by": "MUST use v2 API" }
            ]
        })
        .to_string();
        let reduce_json = serde_json::json!({
            "goal": "Merged",
            "modified_files": [],
            "key_decisions": [],
            "hard_constraints": ["MUST use v2 API"],
            "pending_and_errors": [],
            "superseded_constraints": [
                { "target_id": "c1", "reason": "final override to v2 API", "replaced_by": "MUST use v2 API" }
            ]
        })
        .to_string();

        let vcr = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            vec![
                VcrInteraction {
                    request_hash: "left".into(),
                    model: "small-compactor".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta { text: left_json },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::Stop,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "right".into(),
                    model: "small-compactor".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta { text: right_json },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::Stop,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "reduce".into(),
                    model: "small-compactor".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta { text: reduce_json },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::Stop,
                            },
                        },
                    ],
                },
            ],
            false,
        ));

        let mut prefix = Vec::new();
        for i in 1..=4 {
            prefix.extend(build_tool_round(i, 500));
        }
        let active = vec![StickyConstraint {
            id: "c1".into(),
            text: "MUST use v1 API".into(),
            source_turn: 1,
            status: ConstraintStatus::Active,
        }];
        let full_tokens = estimate_text_tokens(&render_prefix_for_summary(&prefix))
            + estimate_text_tokens(&build_summary_prompt("", None, &active))
            + estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let half_tokens =
            estimate_text_tokens(&render_prefix_for_summary(&prefix[..prefix.len() / 2]))
                + estimate_text_tokens(&build_summary_prompt("", None, &active))
                + estimate_text_tokens(COMPACTOR_SYSTEM_PROMPT);
        let window = (u64::midpoint(half_tokens, full_tokens) * 4) / 3 + 32;

        let summarizer =
            LlmCompactionSummarizer::new(vcr, "small-compactor").with_context_window(window);
        let options = SummarizeOptions {
            focus_reason: None,
            active_constraints: active,
        };
        let (summary, _, strict) = summarizer
            .summarize_with_telemetry_and_options(&prefix, &options, CancellationToken::new())
            .await
            .expect("map-reduce supersede");
        assert!(strict);
        assert_eq!(summary.superseded_constraints.len(), 1);
        assert_eq!(summary.superseded_constraints[0].target_id, "c1");
        assert_eq!(
            summary.superseded_constraints[0].reason,
            "final override to v2 API"
        );
    }

    #[test]
    fn legacy_compaction_summary_json_without_superseded_field_still_parses() {
        let legacy = r#"{"goal":"Legacy","modified_files":["a.rs"],"key_decisions":[],"hard_constraints":["c"],"pending_and_errors":[]}"#;
        let (parsed, strict) = parse_summary_with_flag(legacy);
        assert!(strict);
        assert_eq!(parsed.goal, "Legacy");
        assert_eq!(parsed.superseded_constraints, Vec::new());
    }

    #[test]
    fn parse_compaction_prefix_closes_code_fences_with_newlines_before_next_span() {
        let mut ledger = StickyConstraintLedger::default();
        ledger.merge_active(&["Keep API stable".to_owned()], 0);

        let spans = vec![
            FrozenSpanSummary {
                span_id: "span-1".to_owned(),
                tier: 1,
                covered_from_entry_id: None,
                covered_to_entry_id: None,
                label: "Phase 1".to_owned(),
                summary: CompactionSummary {
                    goal: "Phase 1".to_owned(),
                    recovered_snippets: vec!["[src/foo.rs:1]\nfn foo() {}\n".to_owned()],
                    ..Default::default()
                },
                tokens_before: 100,
                created_at_ms: 1,
            },
            FrozenSpanSummary {
                span_id: "span-2".to_owned(),
                tier: 1,
                covered_from_entry_id: None,
                covered_to_entry_id: None,
                label: "Phase 2".to_owned(),
                summary: CompactionSummary {
                    goal: "Phase 2".to_owned(),
                    ..Default::default()
                },
                tokens_before: 120,
                created_at_ms: 2,
            },
        ];

        let rendered = render_compaction_prefix(&ledger, &spans);
        let (_, parsed_spans) =
            parse_compaction_prefix(&rendered).expect("rendered prefix must parse");
        assert_eq!(parsed_spans.len(), 2);
        assert_eq!(parsed_spans[0].span_id, "span-1");
        assert_eq!(parsed_spans[1].span_id, "span-2");
    }

    #[test]
    fn audit_parse_compaction_prefix_closes_code_fences_with_trailing_newline_across_spans() {
        let ledger = StickyConstraintLedger::default();
        let span1 = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 1,
            covered_from_entry_id: Some("e000001".into()),
            covered_to_entry_id: Some("e000005".into()),
            label: "span 1".into(),
            summary: CompactionSummary {
                goal: "Phase 1".into(),
                recovered_snippets: vec!["src/lib.rs:1\nfn a() {}".into()],
                ..Default::default()
            },
            tokens_before: 1_000,
            created_at_ms: 1,
        };
        let span2 = FrozenSpanSummary {
            span_id: "span-2".into(),
            tier: 1,
            covered_from_entry_id: Some("e000006".into()),
            covered_to_entry_id: Some("e000010".into()),
            label: "span 2".into(),
            summary: CompactionSummary {
                goal: "Phase 2".into(),
                ..Default::default()
            },
            tokens_before: 1_000,
            created_at_ms: 2,
        };
        let rendered = render_compaction_prefix(&ledger, &[span1, span2]);
        let (_, parsed_spans) = parse_compaction_prefix(&rendered).expect("parse rendered");
        assert_eq!(parsed_spans.len(), 2, "rendered:\n{rendered}");
        assert_eq!(parsed_spans[0].span_id, "span-1");
        assert_eq!(parsed_spans[0].summary.goal, "Phase 1");
        assert_eq!(parsed_spans[1].span_id, "span-2");
        assert_eq!(parsed_spans[1].summary.goal, "Phase 2");
    }

    #[tokio::test]
    async fn audit_micro_compact_does_not_short_circuit_when_known_tokens_remain_above_watermark() {
        let cfg = CompactionConfig {
            context_window: 1_000,
            watermark_ratio: 0.75,
            protected_tail_ratio: 0.05,
            min_protected_groups: 1,
        };
        let messages = vec![
            Message::user("中文测试".repeat(50)),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "c1".into(),
                    name: "bash".into(),
                    arguments: json!({"command": "cat big"}),
                }],
            },
            Message::tool_result("c1", "x".repeat(300), false),
            Message::user("turn 2"),
            Message::assistant_text("ok 2"),
            Message::user("turn 3"),
            Message::assistant_text("ok 3"),
            Message::user("turn 4"),
            Message::assistant_text("ok 4"),
        ];
        let outcome = compact_if_needed_with_options(
            &messages,
            0,
            Some(900),
            false,
            &cfg,
            &DeterministicFallbackSummarizer,
            CancellationToken::new(),
            0,
            &SummarizeOptions::default(),
        )
        .await
        .expect("compact outcome");
        match outcome {
            CompactionOutcome::Compacted { record, .. } => {
                assert_ne!(
                    record.summary.goal,
                    "Micro-compacted stale tool outputs while preserving ToolCall history",
                    "should not short-circuit to micro-compaction while known tokens stay above watermark"
                );
            }
            CompactionOutcome::PassThrough { .. } => panic!("expected compaction"),
        }
    }
}
