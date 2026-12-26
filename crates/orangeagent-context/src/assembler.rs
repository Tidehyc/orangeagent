use std::path::Path;
use std::time::{Duration, Instant};

use orangeagent_ai::{Message, ToolDefinition};
use tokio_util::sync::CancellationToken;

use crate::ContextError;
use crate::compaction::{
    CompactionConfig, CompactionKind, CompactionOutcome, CompactionRecord, CompactionSummarizer,
    CompactionSummary, DEFAULT_CACHE_EXPIRY_SECS, MAX_CONSECUTIVE_COMPACTION_FAILURES,
    SummarizeOptions, compact_if_needed_with_options, micro_compact_if_cache_expired,
    micro_compact_messages, prune_tool_results_by_call_ids, validate_tool_call_closure,
};
use crate::prefix::{PrefixCheck, PrefixGuard};
use crate::spill::{
    DEFAULT_TURN_TOOL_BUDGET_BYTES, SpillConfig, SpillOutcome, TurnToolOutputItem,
    enforce_turn_tool_result_budget, spill_tool_output,
};
use crate::tokens::{
    available_message_budget as compute_available_message_budget, estimate_messages_tokens,
    estimate_request_tokens, estimate_system_tokens, estimate_tools_tokens,
};

/// Result of assembling a prompt request through all 3 cache-safe defense layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledContext {
    pub messages: Vec<Message>,
    pub prefix_check: PrefixCheck,
    pub compaction_record: Option<CompactionRecord>,
    pub estimated_tokens: u64,
}

/// Unified facade coordinating Spill-to-Disk, Static Prefix Guard, and
/// High-Watermark Atomic Closure Compaction.
#[derive(Debug, Clone)]
pub struct ContextAssembler {
    prefix_guard: PrefixGuard,
    compaction: CompactionConfig,
    spill: SpillConfig,
    turn_tool_budget_bytes: usize,
    cache_expiry: Duration,
    last_activity_at: Option<Instant>,
    consecutive_compaction_failures: usize,
    output_reserve: u64,
}

impl ContextAssembler {
    pub fn new(compaction: CompactionConfig, spill: SpillConfig) -> Self {
        Self {
            prefix_guard: PrefixGuard::new(),
            compaction,
            spill,
            turn_tool_budget_bytes: DEFAULT_TURN_TOOL_BUDGET_BYTES,
            cache_expiry: Duration::from_secs(DEFAULT_CACHE_EXPIRY_SECS),
            last_activity_at: None,
            consecutive_compaction_failures: 0,
            output_reserve: 0,
        }
    }

    #[must_use]
    pub fn with_turn_tool_budget_bytes(mut self, bytes: usize) -> Self {
        self.turn_tool_budget_bytes = bytes;
        self
    }

    #[must_use]
    pub fn with_cache_expiry(mut self, expiry: Duration) -> Self {
        self.cache_expiry = expiry;
        self
    }

    #[must_use]
    pub fn with_output_reserve(mut self, reserve: u64) -> Self {
        self.output_reserve = reserve;
        self
    }

    pub fn set_output_reserve(&mut self, reserve: u64) {
        self.output_reserve = reserve;
    }

    pub fn output_reserve(&self) -> u64 {
        self.output_reserve
    }

    pub fn set_context_window(&mut self, context_window: u64) {
        if context_window > 0 {
            self.compaction.context_window = context_window;
        }
    }

    pub fn available_message_budget(&self, system: Option<&str>, tools: &[ToolDefinition]) -> u64 {
        compute_available_message_budget(
            self.compaction.context_window,
            estimate_system_tokens(system),
            estimate_tools_tokens(tools),
            self.output_reserve,
        )
    }

    pub fn compaction_config(&self) -> CompactionConfig {
        self.compaction
    }

    pub fn consecutive_compaction_failures(&self) -> usize {
        self.consecutive_compaction_failures
    }

    pub fn is_compaction_circuit_open(&self) -> bool {
        self.consecutive_compaction_failures >= MAX_CONSECUTIVE_COMPACTION_FAILURES
    }

    pub fn prefix_guard_mut(&mut self) -> &mut PrefixGuard {
        &mut self.prefix_guard
    }

    /// Defense Layer 1: spill oversized tool outputs to disk before entering history.
    pub fn spill_output(
        &self,
        artifacts_root: &Path,
        turn_id: &str,
        call_id: &str,
        raw_output: &str,
    ) -> Result<SpillOutcome, ContextError> {
        spill_tool_output(artifacts_root, turn_id, call_id, raw_output, &self.spill)
    }

    /// Defense Layer 1b: enforce aggregate per-turn tool output byte budget (`200 KB` default),
    /// spilling largest eligible outputs to disk first.
    pub fn enforce_turn_tool_budget(
        &self,
        artifacts_root: &Path,
        turn_id: &str,
        items: &mut [TurnToolOutputItem],
    ) -> Result<usize, ContextError> {
        enforce_turn_tool_result_budget(
            artifacts_root,
            turn_id,
            items,
            self.turn_tool_budget_bytes,
            &self.spill,
        )
    }

    /// Execute zero-LLM observation masking immediately (used by the model's `compact` tool
    /// when `mode == "micro"`).
    pub fn micro_compact_now(
        &mut self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
    ) -> Result<AssembledContext, ContextError> {
        let prefix_check = self.prefix_guard.verify(system, tools);
        let prefix_tokens = estimate_request_tokens(system, tools, &[]);
        if let Some((micro, compacted_count, kept_count)) = micro_compact_messages(messages, 3)
            && validate_tool_call_closure(&micro).is_ok()
        {
            let tokens_before = prefix_tokens.saturating_add(estimate_messages_tokens(messages));
            let tokens_after = prefix_tokens.saturating_add(estimate_messages_tokens(&micro));
            return Ok(AssembledContext {
                messages: micro,
                prefix_check,
                compaction_record: Some(CompactionRecord {
                    kind: CompactionKind::Micro,
                    summary: CompactionSummary {
                        goal: "Explicit micro-compaction requested via compact tool".to_owned(),
                        ..Default::default()
                    },
                    compacted_message_count: compacted_count,
                    kept_message_count: kept_count,
                    tokens_before,
                    tokens_after,
                    sticky_ledger: None,
                    ptl_boundary: None,
                }),
                estimated_tokens: tokens_after,
            });
        }
        let estimated_tokens = prefix_tokens.saturating_add(estimate_messages_tokens(messages));
        Ok(AssembledContext {
            messages: messages.to_vec(),
            prefix_check,
            compaction_record: None,
            estimated_tokens,
        })
    }

    /// Execute selective DCP pruning immediately (used by `compact(mode="prune")`).
    pub fn prune_call_ids_now(
        &mut self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
        call_ids: &[String],
        reason: Option<&str>,
    ) -> Result<AssembledContext, ContextError> {
        let prefix_check = self.prefix_guard.verify(system, tools);
        let prefix_tokens = estimate_request_tokens(system, tools, &[]);
        if let Some((pruned, pruned_count)) =
            prune_tool_results_by_call_ids(messages, call_ids, reason)
        {
            let tokens_before = prefix_tokens.saturating_add(estimate_messages_tokens(messages));
            let tokens_after = prefix_tokens.saturating_add(estimate_messages_tokens(&pruned));
            return Ok(AssembledContext {
                messages: pruned,
                prefix_check,
                compaction_record: Some(CompactionRecord {
                    kind: CompactionKind::Micro,
                    summary: CompactionSummary {
                        goal: "Selective DCP prune via compact(mode=prune)".to_owned(),
                        ..Default::default()
                    },
                    compacted_message_count: pruned_count,
                    kept_message_count: messages.len(),
                    tokens_before,
                    tokens_after,
                    sticky_ledger: None,
                    ptl_boundary: None,
                }),
                estimated_tokens: tokens_after,
            });
        }
        let estimated_tokens = prefix_tokens.saturating_add(estimate_messages_tokens(messages));
        Ok(AssembledContext {
            messages: messages.to_vec(),
            prefix_check,
            compaction_record: None,
            estimated_tokens,
        })
    }

    /// Defense Layers 2 & 3: verify static prefix stability and run atomic compaction
    /// only when history reaches the high watermark (or `force_compact == true`).
    #[allow(clippy::too_many_arguments)]
    pub async fn assemble(
        &mut self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
        last_known_input_tokens: Option<u64>,
        force_compact: bool,
        summarizer: &dyn CompactionSummarizer,
        cancel: CancellationToken,
    ) -> Result<AssembledContext, ContextError> {
        self.assemble_with_options(
            system,
            tools,
            messages,
            last_known_input_tokens,
            force_compact,
            summarizer,
            &SummarizeOptions::default(),
            cancel,
        )
        .await
    }

    /// Same as [`ContextAssembler::assemble`] with explicit [`SummarizeOptions`].
    #[allow(clippy::too_many_arguments)]
    pub async fn assemble_with_options(
        &mut self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
        last_known_input_tokens: Option<u64>,
        force_compact: bool,
        summarizer: &dyn CompactionSummarizer,
        options: &SummarizeOptions,
        cancel: CancellationToken,
    ) -> Result<AssembledContext, ContextError> {
        self.assemble_with_now_and_options(
            system,
            tools,
            messages,
            last_known_input_tokens,
            force_compact,
            summarizer,
            options,
            cancel,
            Instant::now(),
        )
        .await
    }

    fn try_time_based_micro_compact(
        &self,
        messages: &[Message],
        prefix_tokens: u64,
        last_known_input_tokens: Option<u64>,
        now: Instant,
    ) -> Option<(Vec<Message>, CompactionRecord, bool)> {
        let prev = self.last_activity_at?;
        let elapsed = now.saturating_duration_since(prev);
        let CompactionOutcome::Compacted {
            messages: micro,
            record,
        } = micro_compact_if_cache_expired(messages, elapsed, self.cache_expiry, 3)?
        else {
            return None;
        };

        let msg_tokens_before = estimate_messages_tokens(messages);
        let msg_tokens_after = estimate_messages_tokens(&micro);
        let saved = msg_tokens_before.saturating_sub(msg_tokens_after);
        let total_before = prefix_tokens.saturating_add(msg_tokens_before);
        let effective_before =
            last_known_input_tokens.map_or(total_before, |k| k.max(total_before));
        let total_after = prefix_tokens.saturating_add(msg_tokens_after);
        let effective_after = effective_before.saturating_sub(saved).max(total_after);
        let updated_record = CompactionRecord {
            tokens_before: effective_before,
            tokens_after: effective_after,
            ..record
        };
        let trigger_watermark = self.compaction.high_watermark_tokens().min(
            self.compaction
                .context_window
                .saturating_sub(self.output_reserve),
        );
        let below_watermark = effective_after < trigger_watermark;
        Some((micro, updated_record, below_watermark))
    }

    /// Same as [`ContextAssembler::assemble`] with an explicit clock `now` for deterministic
    /// 60-minute cache-expiry micro-compaction testing.
    #[allow(clippy::too_many_arguments)]
    pub async fn assemble_with_now(
        &mut self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
        last_known_input_tokens: Option<u64>,
        force_compact: bool,
        summarizer: &dyn CompactionSummarizer,
        cancel: CancellationToken,
        now: Instant,
    ) -> Result<AssembledContext, ContextError> {
        self.assemble_with_now_and_options(
            system,
            tools,
            messages,
            last_known_input_tokens,
            force_compact,
            summarizer,
            &SummarizeOptions::default(),
            cancel,
            now,
        )
        .await
    }

    /// Same as [`ContextAssembler::assemble_with_now`] with explicit [`SummarizeOptions`].
    #[allow(clippy::too_many_arguments)]
    pub async fn assemble_with_now_and_options(
        &mut self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
        last_known_input_tokens: Option<u64>,
        force_compact: bool,
        summarizer: &dyn CompactionSummarizer,
        options: &SummarizeOptions,
        cancel: CancellationToken,
        now: Instant,
    ) -> Result<AssembledContext, ContextError> {
        let prefix_check = self.prefix_guard.verify(system, tools);
        let prefix_tokens = estimate_request_tokens(system, tools, &[]);

        // Time-triggered zero-LLM micro-compaction once provider prompt cache has expired (>= 60m).
        let mut working_messages: Option<Vec<Message>> = None;
        let mut time_micro_record: Option<CompactionRecord> = None;
        if !force_compact
            && let Some((micro, updated_record, below_watermark)) = self
                .try_time_based_micro_compact(messages, prefix_tokens, last_known_input_tokens, now)
        {
            if below_watermark {
                let estimated_tokens = updated_record.tokens_after;
                self.last_activity_at = Some(now);
                return Ok(AssembledContext {
                    messages: micro,
                    prefix_check,
                    compaction_record: Some(updated_record),
                    estimated_tokens,
                });
            }
            working_messages = Some(micro);
            time_micro_record = Some(updated_record);
        }

        let input_slice = working_messages.as_deref().unwrap_or(messages);
        if !force_compact && self.is_compaction_circuit_open() {
            self.last_activity_at = Some(now);
            let est = time_micro_record.as_ref().map_or_else(
                || prefix_tokens.saturating_add(estimate_messages_tokens(input_slice)),
                |r| r.tokens_after,
            );
            return Ok(AssembledContext {
                messages: input_slice.to_vec(),
                prefix_check,
                compaction_record: time_micro_record,
                estimated_tokens: est,
            });
        }

        match compact_if_needed_with_options(
            input_slice,
            prefix_tokens,
            last_known_input_tokens,
            force_compact,
            &self.compaction,
            summarizer,
            cancel,
            self.output_reserve,
            options,
        )
        .await
        {
            Ok(CompactionOutcome::PassThrough { estimated_tokens }) => {
                self.last_activity_at = Some(now);
                let final_tokens = time_micro_record
                    .as_ref()
                    .map_or(estimated_tokens, |r| r.tokens_after);
                Ok(AssembledContext {
                    messages: input_slice.to_vec(),
                    prefix_check,
                    compaction_record: time_micro_record,
                    estimated_tokens: final_tokens,
                })
            }
            Ok(CompactionOutcome::Compacted {
                messages: compacted,
                record,
            }) => {
                if let Err(err) = validate_tool_call_closure(&compacted) {
                    return Err(ContextError::ClosureViolation(format!("{err:?}")));
                }
                self.consecutive_compaction_failures = 0;
                self.last_activity_at = Some(now);
                let estimated_tokens = record.tokens_after;
                Ok(AssembledContext {
                    messages: compacted,
                    prefix_check,
                    compaction_record: Some(record),
                    estimated_tokens,
                })
            }
            Err(err) => {
                if !matches!(err, ContextError::Cancelled) {
                    self.consecutive_compaction_failures =
                        self.consecutive_compaction_failures.saturating_add(1);
                }
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use orangeagent_ai::{ContentBlock, Role};
    use serde_json::json;

    use super::*;
    use crate::compaction::DeterministicFallbackSummarizer;

    #[tokio::test]
    async fn assembler_passes_through_below_watermark_and_compacts_above_watermark() {
        let mut assembler = ContextAssembler::new(
            CompactionConfig {
                context_window: 2_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
        );
        let summarizer = DeterministicFallbackSummarizer;
        let system = Some("You are OrangeAgent.");
        let tools = vec![ToolDefinition {
            name: "read".into(),
            description: "Read file".into(),
            parameters: json!({ "type": "object" }),
        }];

        // Turn 1: small history -> PassThrough (0 mutation) & Pinned
        let small = vec![Message::user("hello"), Message::assistant_text("hi")];
        let res1 = assembler
            .assemble(
                system,
                &tools,
                &small,
                None,
                false,
                &summarizer,
                CancellationToken::new(),
            )
            .await
            .expect("assemble small");
        assert!(matches!(res1.prefix_check, PrefixCheck::Pinned(_)));
        assert!(res1.compaction_record.is_none());
        assert_eq!(res1.messages, small);

        // Turn 2: large history above 75% of 2000 (1500 tokens) -> Compacted + Stable prefix
        let mut big = Vec::new();
        for i in 1..=10 {
            let cid = format!("c_{i}");
            big.push(Message::user(format!("step {i}: check file_{i}.rs")));
            big.push(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: cid.clone(),
                    name: "read".into(),
                    arguments: json!({ "path": format!("file_{i}.rs") }),
                }],
            });
            big.push(Message::tool_result(cid, "a".repeat(600), false));
            big.push(Message::assistant_text(format!("done {i}")));
        }

        let res2 = assembler
            .assemble(
                system,
                &tools,
                &big,
                None,
                false,
                &summarizer,
                CancellationToken::new(),
            )
            .await
            .expect("assemble big");
        assert!(matches!(res2.prefix_check, PrefixCheck::Stable(_)));
        let record = res2.compaction_record.expect("compaction triggered");
        assert!(record.compacted_message_count > 0);
        assert!(record.tokens_after < record.tokens_before);
        assert_eq!(validate_tool_call_closure(&res2.messages), Ok(()));
    }

    struct FailingSummarizer {
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl CompactionSummarizer for FailingSummarizer {
        async fn summarize(
            &self,
            _prefix_messages: &[Message],
            _cancel: CancellationToken,
        ) -> Result<crate::compaction::CompactionSummary, ContextError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(ContextError::Summarizer(
                "simulated summarizer failure".into(),
            ))
        }
    }

    #[tokio::test]
    async fn assembler_circuit_breaker_opens_after_three_consecutive_compaction_failures() {
        let mut assembler = ContextAssembler::new(
            CompactionConfig {
                context_window: 1_000,
                watermark_ratio: 0.50,
                protected_tail_ratio: 0.20,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
        );
        let failing = FailingSummarizer {
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let mut big = Vec::new();
        for i in 1..=6 {
            let cid = format!("cb_{i}");
            big.push(Message::user(format!("step {i}")));
            big.push(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: cid.clone(),
                    name: "read".into(),
                    arguments: json!({ "path": format!("f_{i}.rs") }),
                }],
            });
            big.push(Message::tool_result(cid, "x".repeat(400), false));
        }

        for _ in 0..MAX_CONSECUTIVE_COMPACTION_FAILURES {
            let err = assembler
                .assemble(
                    None,
                    &[],
                    &big,
                    None,
                    false,
                    &failing,
                    CancellationToken::new(),
                )
                .await
                .expect_err("expected failure");
            assert!(matches!(err, ContextError::Summarizer(_)));
        }
        assert!(assembler.is_compaction_circuit_open());
        assert_eq!(
            failing.calls.load(std::sync::atomic::Ordering::SeqCst),
            MAX_CONSECUTIVE_COMPACTION_FAILURES
        );

        let fourth = assembler
            .assemble(
                None,
                &[],
                &big,
                None,
                false,
                &failing,
                CancellationToken::new(),
            )
            .await
            .expect("circuit breaker must short-circuit without failing");
        assert!(fourth.compaction_record.is_none());
        assert_eq!(
            failing.calls.load(std::sync::atomic::Ordering::SeqCst),
            MAX_CONSECUTIVE_COMPACTION_FAILURES
        );

        let recovered = assembler
            .assemble(
                None,
                &[],
                &big,
                None,
                true,
                &DeterministicFallbackSummarizer,
                CancellationToken::new(),
            )
            .await
            .expect("forced recovery resets circuit breaker");
        assert!(recovered.compaction_record.is_some());
        assert!(!assembler.is_compaction_circuit_open());
    }

    #[tokio::test]
    async fn assembler_triggers_time_based_micro_compact_after_60m_without_llm_call() {
        let mut assembler = ContextAssembler::new(
            CompactionConfig {
                context_window: 200_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.20,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
        );
        let failing = FailingSummarizer {
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let mut msgs = Vec::new();
        for i in 1..=5 {
            let cid = format!("tm_{i}");
            msgs.push(Message::user(format!("step {i}")));
            msgs.push(Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: cid.clone(),
                    name: "read".into(),
                    arguments: json!({ "path": format!("src/{i}.rs") }),
                }],
            });
            msgs.push(Message::tool_result(cid, "y".repeat(480), false));
        }

        let t0 = std::time::Instant::now();
        let r1 = assembler
            .assemble_with_now(
                None,
                &[],
                &msgs,
                None,
                false,
                &failing,
                CancellationToken::new(),
                t0,
            )
            .await
            .expect("turn 1");
        assert!(r1.compaction_record.is_none());

        let t_30m = t0 + std::time::Duration::from_mins(30);
        let r2 = assembler
            .assemble_with_now(
                None,
                &[],
                &msgs,
                None,
                false,
                &failing,
                CancellationToken::new(),
                t_30m,
            )
            .await
            .expect("turn 2 within 60m");
        assert!(r2.compaction_record.is_none());

        let t_95m = t_30m + std::time::Duration::from_mins(65);
        let r3 = assembler
            .assemble_with_now(
                None,
                &[],
                &msgs,
                None,
                false,
                &failing,
                CancellationToken::new(),
                t_95m,
            )
            .await
            .expect("turn 3 after 60m triggers zero-LLM micro_compact");
        assert!(r3.compaction_record.is_some());
        assert_eq!(failing.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(validate_tool_call_closure(&r3.messages), Ok(()));
    }

    #[tokio::test]
    async fn assembler_updates_context_window_and_output_reserve_dynamically() {
        let mut assembler = ContextAssembler::new(
            CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.20,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
        )
        .with_output_reserve(4_096);

        let system = Some("You are OrangeAgent.");
        let initial_budget = assembler.available_message_budget(system, &[]);
        assert!(initial_budget < 100_000 - 4_096);

        assembler.set_context_window(8_000);
        assembler.set_output_reserve(2_000);
        assert_eq!(assembler.compaction_config().context_window, 8_000);
        assert_eq!(assembler.output_reserve(), 2_000);
        let tightened = assembler.available_message_budget(system, &[]);
        assert!(tightened < 6_000);
    }
}
