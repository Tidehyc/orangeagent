use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use std::time::Duration;

use futures::StreamExt;
use futures::future::join_all;
use orangeagent_ai::{
    AiError, ContentBlock, FinishReason, LlmProvider, Message, ModelTarget, PricingCatalog,
    ProviderFamily, ProviderRequest, RoleModelProfile, StreamEvent, TokenUsage, ToolDefinition,
    sanitize_for_provider,
};
use orangeagent_context::{
    CompactionConfig, CompactionKind, CompactionRecord, CompactionSummarizer, CompactionSummary,
    ContextAssembler, ContextError, DEFAULT_OUTPUT_RESERVE_TOKENS, PrefixCheck,
    PtlTruncationBoundary, SpillConfig, StickyConstraintLedger, SummarizeOptions, TurnToolOutputItem, dehydrate_tail_group_for_ptl,
    estimate_messages_tokens, estimate_system_tokens, estimate_tools_tokens,
    is_compaction_summary_message, parse_compaction_prefix,
    truncate_head_for_ptl_retry_with_boundary,
};
use serde_json::{Value, json};
use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

use crate::streaming_executor::{
    PreparedToolCall, SingleToolOutcome, StreamedCallBuffer, StreamingToolExecutor, ToolExecEnv,
    emit_loop_event as emit, execute_single_tool,
};
use crate::{
    AgentEvent, CompositeHook, EventSink, HookDecision, HookEvent, HookPhase, RecoveryConfig,
    RecoveryState, ToolRegistry, TransientDecision, TurnOutcome, parse_tool_arguments,
};

/// Thread-safe FIFO mailbox for injecting mid-turn user steering messages.
///
/// Uses a short-lived `std::sync::Mutex` (never held across `.await`) so external
/// schedulers (e.g. `orangeagent-spine` `BusyPolicy::Inject`) can push messages
/// synchronously from any thread without async lock overhead.
#[derive(Debug, Default, Clone)]
pub struct SteerQueue {
    inner: Arc<Mutex<VecDeque<String>>>,
}

impl SteerQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueue a steering message to be injected before the next LLM call.
    pub fn push(&self, message: impl Into<String>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push_back(message.into());
    }

    /// Drain all pending steering messages in FIFO order.
    pub fn drain_all(&self) -> Vec<String> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.drain(..).collect()
    }

    pub fn is_empty(&self) -> bool {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.is_empty()
    }
}

/// Runtime parameters governing a single [`AgentLoop::run_turn`] execution.
#[derive(Debug, Clone)]
pub struct LoopConfig {
    pub model: String,
    /// Optional fallback model identifier switched to automatically after consecutive
    /// HTTP 529 overloaded failures (used when `model_profile` has no custom fallbacks).
    pub fallback_model: Option<String>,
    /// Optional role-based model routing profile providing ordered multi-model fallbacks.
    pub model_profile: Option<RoleModelProfile>,
    pub system: Option<String>,
    pub max_iterations: usize,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    /// Maximum Unicode scalar values included in [`AgentEvent::ToolCallFinished::output_preview`].
    pub output_preview_chars: usize,
    pub recovery: RecoveryConfig,
    /// Optional 1-based ReAct iteration at which [`ContextGovernance`] forces a single
    /// mid-turn compaction (used for continuation Pass@1 A/B benchmarks).
    pub force_compaction_at_iter: Option<usize>,
    /// Enable `StreamingToolExecutor` to pre-dispatch contiguous opening concurrency-safe
    /// tool calls while the SSE stream is still generating (defaults to `true`; can be set
    /// to `false` for post-stream vs streaming A/B benchmarks).
    pub streaming_tool_execution: bool,
}

impl LoopConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            fallback_model: None,
            model_profile: None,
            system: None,
            max_iterations: 25,
            max_tokens: None,
            temperature: None,
            output_preview_chars: 200,
            recovery: RecoveryConfig::default(),
            force_compaction_at_iter: None,
            streaming_tool_execution: true,
        }
    }

    #[must_use]
    pub fn with_fallback_model(mut self, fallback_model: impl Into<String>) -> Self {
        self.fallback_model = Some(fallback_model.into());
        self
    }

    #[must_use]
    pub fn with_model_profile(mut self, model_profile: RoleModelProfile) -> Self {
        self.model_profile = Some(model_profile);
        self
    }

    #[must_use]
    pub fn with_recovery(mut self, recovery: RecoveryConfig) -> Self {
        self.recovery = recovery;
        self
    }

    #[must_use]
    pub fn with_streaming_tool_execution(mut self, enabled: bool) -> Self {
        self.streaming_tool_execution = enabled;
        self
    }
}

/// Requested compaction strategy triggered by the model's `compact` tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CompactionRequestMode {
    /// Summarize older prefix history into a structured `[Compaction Summary]`.
    #[default]
    Full,
    /// Zero-LLM observation masking of stale `ToolResult` payloads.
    Micro,
    /// Selective DCP pruning of specific `tool_call_id` results in place.
    Prune,
}

/// Pending compaction request scheduled by a tool call and consumed before the next model turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionRequest {
    pub mode: CompactionRequestMode,
    pub reason: Option<String>,
    pub prune_call_ids: Vec<String>,
}

/// Snapshot of the parent [`AgentLoop`] state captured at each LLM request for Fork-mode
/// subagents so they can byte-align all 5 Prompt Cache prefix items
/// (`system`, `tools`, `model`, `messages`, `thinking`).
#[derive(Clone)]
pub struct ForkParentSnapshot {
    pub model: String,
    pub system: Option<String>,
    pub tools: Vec<ToolDefinition>,
    pub messages: Vec<Message>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub registry: ToolRegistry,
}

/// Thread-safe handle updated by [`AgentLoop`] before each model call and read by
/// `SubagentMode::Fork`.
#[derive(Default, Clone)]
pub struct ForkSnapshotHandle {
    inner: Arc<Mutex<Option<ForkParentSnapshot>>>,
}

impl ForkSnapshotHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&self, snapshot: ForkParentSnapshot) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(snapshot);
    }

    pub fn get(&self) -> Option<ForkParentSnapshot> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// Thread-safe handle allowing `compact` tool calls to schedule context compaction
/// on [`ContextGovernance`] before the next LLM invocation.
#[derive(Debug, Clone, Default)]
pub struct CompactionTrigger {
    pending: Arc<Mutex<Option<CompactionRequest>>>,
}

impl CompactionTrigger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn request(&self, req: CompactionRequest) {
        let mut guard = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(req);
    }

    pub fn take(&self) -> Option<CompactionRequest> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    pub fn is_pending(&self) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }
}

/// Cache-first context governance attached to [`AgentLoop`] via
/// [`AgentLoop::with_context_governance`].
#[derive(Clone)]
pub struct ContextGovernance {
    assembler: Arc<AsyncMutex<ContextAssembler>>,
    summarizer: Arc<dyn CompactionSummarizer>,
    spill_artifacts_dir: Option<PathBuf>,
    pricing_catalog: Option<Arc<PricingCatalog>>,
    initial_context_window: u64,
    last_compaction: Arc<Mutex<Option<CompactionRecord>>>,
    /// Combined hash of the last reported prefix drift (dedupe per drift).
    last_drift_hash: Arc<Mutex<Option<String>>>,
    trigger: CompactionTrigger,
    on_compaction: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl ContextGovernance {
    pub fn new(
        compaction: CompactionConfig,
        spill: SpillConfig,
        summarizer: Arc<dyn CompactionSummarizer>,
        spill_artifacts_dir: Option<PathBuf>,
    ) -> Self {
        let initial_context_window = compaction.context_window;
        Self {
            assembler: Arc::new(AsyncMutex::new(ContextAssembler::new(compaction, spill))),
            summarizer,
            spill_artifacts_dir,
            pricing_catalog: None,
            initial_context_window,
            last_compaction: Arc::new(Mutex::new(None)),
            last_drift_hash: Arc::new(Mutex::new(None)),
            trigger: CompactionTrigger::new(),
            on_compaction: None,
        }
    }

    /// Attach a [`PricingCatalog`] so [`ContextGovernance::sync_route_budget`] can
    /// dynamically tighten `context_window` when switching to a fallback model.
    #[must_use]
    pub fn with_pricing_catalog(mut self, catalog: Arc<PricingCatalog>) -> Self {
        self.pricing_catalog = Some(catalog);
        self
    }

    /// Return the currently configured active context window in tokens.
    pub async fn context_window(&self) -> u64 {
        self.assembler
            .lock()
            .await
            .compaction_config()
            .context_window
    }

    /// Synchronize the active model's context window (if known in `pricing_catalog`) and
    /// output token reserve (`max_tokens` or `DEFAULT_OUTPUT_RESERVE_TOKENS.min(window / 4)`).
    pub async fn sync_route_budget(&self, model: &str, max_tokens: Option<u32>) -> u64 {
        let mut guard = self.assembler.lock().await;
        if let Some(catalog) = &self.pricing_catalog {
            let next_window = catalog
                .context_window(model)
                .filter(|&w| w > 0)
                .unwrap_or(self.initial_context_window);
            guard.set_context_window(next_window);
        }
        let window = guard.compaction_config().context_window;
        let reserve =
            max_tokens.map_or_else(|| DEFAULT_OUTPUT_RESERVE_TOKENS.min(window / 4), u64::from);
        guard.set_output_reserve(reserve);
        window
    }

    async fn clamp_route_max_tokens(&self, model: &str, max_tokens: Option<u32>) -> Option<u32> {
        let mt = max_tokens?;
        let guard = self.assembler.lock().await;
        let fallback_window = guard.compaction_config().context_window;
        drop(guard);
        let pricing = self.pricing_catalog.as_ref().and_then(|c| c.lookup(model));
        let window = pricing
            .map(|p| p.context_window)
            .filter(|&w| w > 0)
            .unwrap_or(fallback_window);
        let mut clamped = mt;
        if let Some(p) = pricing
            && p.max_output_tokens > 0
        {
            clamped = clamped.min(p.max_output_tokens);
        }
        if window > 0 && u64::from(clamped) >= window {
            let safe_reserve = DEFAULT_OUTPUT_RESERVE_TOKENS.min(window / 4).max(1);
            clamped = u32::try_from(safe_reserve).unwrap_or(clamped);
        }
        Some(clamped)
    }

    fn emit_prefix_drift_if_needed(&self, check: &PrefixCheck, events: Option<&EventSink>) {
        match check {
            PrefixCheck::Stable(_) | PrefixCheck::Pinned(_) => {
                let mut last = self
                    .last_drift_hash
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *last = None;
            }
            PrefixCheck::Drifted {
                expected,
                actual,
                system_changed,
                tools_changed,
            } => {
                if events.is_none() {
                    return;
                }
                let mut last = self
                    .last_drift_hash
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if last.as_deref() != Some(actual.combined_hash.as_str()) {
                    *last = Some(actual.combined_hash.clone());
                    emit(
                        events,
                        AgentEvent::PrefixDrifted {
                            expected_hash: expected.combined_hash.clone(),
                            actual_hash: actual.combined_hash.clone(),
                            system_changed: *system_changed,
                            tools_changed: *tools_changed,
                        },
                    );
                }
            }
        }
    }

    /// Register a callback invoked whenever compaction or PTL head truncation evicts
    /// older messages (e.g., to invalidate `ReadFileTracker` dedup ranges).
    #[must_use]
    pub fn with_on_compaction(mut self, hook: Arc<dyn Fn() + Send + Sync>) -> Self {
        self.on_compaction = Some(hook);
        self
    }

    fn notify_compaction(&self) {
        if let Some(cb) = &self.on_compaction {
            cb();
        }
    }

    async fn ptl_target_tokens(&self, system: Option<&str>, tools: &[ToolDefinition]) -> u64 {
        let guard = self.assembler.lock().await;
        guard.available_message_budget(system, tools)
    }

    fn spill_artifacts_dir(&self) -> Option<&Path> {
        self.spill_artifacts_dir.as_deref()
    }

    async fn check_unrecoverable_budget(
        &self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &[Message],
    ) -> Option<ContextError> {
        let guard = self.assembler.lock().await;
        let active_window = guard.compaction_config().context_window;
        let output_reserve = guard.output_reserve();
        drop(guard);

        let system_tokens = estimate_system_tokens(system);
        let tools_tokens = estimate_tools_tokens(tools);
        let messages_tokens = estimate_messages_tokens(messages);
        let available_input_tokens = active_window.saturating_sub(output_reserve);
        let required_tokens = system_tokens
            .saturating_add(tools_tokens)
            .saturating_add(messages_tokens);
        if required_tokens > available_input_tokens {
            Some(ContextError::UnrecoverableBudget {
                active_window,
                output_reserve,
                available_input_tokens,
                required_tokens,
                system_tokens,
                tools_tokens,
                messages_tokens,
            })
        } else {
            None
        }
    }

    /// Handle passed to [`CompactTool`] so the model can trigger compaction before the next turn.
    pub fn compaction_trigger(&self) -> CompactionTrigger {
        self.trigger.clone()
    }

    /// Consume any pending model-requested compaction trigger.
    pub fn take_requested_compaction(&self) -> Option<CompactionRequest> {
        self.trigger.take()
    }

    /// Take the most recent [`CompactionRecord`] emitted during a turn (if any).
    pub fn take_last_compaction(&self) -> Option<CompactionRecord> {
        self.last_compaction
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    fn record_last_compaction(&self, mut record: CompactionRecord) {
        let mut slot = self
            .last_compaction
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(mut prev) = slot.take() else {
            *slot = Some(record);
            return;
        };

        let merged_ledger = match (prev.sticky_ledger.take(), record.sticky_ledger.take()) {
            (Some(prev_ledger), Some(new_ledger)) => Some(
                StickyConstraintLedger::merge_for_persistence(&prev_ledger.items, &new_ledger),
            ),
            (Some(prev_ledger), None) => Some(prev_ledger),
            (None, Some(new_ledger)) => Some(new_ledger),
            (None, None) => None,
        };

        let chosen = match (prev.kind, record.kind) {
            // Preserve Full compaction record while accumulating L2 PTL truncation boundary
            // so persistence can backfill the full evicted pre-turn range for `expand_span`.
            (CompactionKind::Full, CompactionKind::PtlTruncate) => {
                let mut combined_boundary = prev.ptl_boundary.unwrap_or_default();
                if let Some(next_boundary) = record.ptl_boundary {
                    combined_boundary.accumulate(next_boundary);
                } else {
                    combined_boundary.dropped_messages = combined_boundary
                        .dropped_messages
                        .saturating_add(record.compacted_message_count);
                }
                prev.ptl_boundary = Some(combined_boundary);
                prev.kept_message_count = record
                    .kept_message_count
                    .saturating_sub(record.ptl_boundary.map_or(0, |b| b.pinned_head));
                prev.tokens_after = record.tokens_after;
                prev.sticky_ledger = merged_ledger;
                prev
            }
            // Never downgrade a Full compaction record to Micro, or lose an L2 PTL boundary
            // due to a later Micro-compact.
            (CompactionKind::Full | CompactionKind::PtlTruncate, CompactionKind::Micro) => {
                prev.tokens_after = record.tokens_after;
                prev.sticky_ledger = merged_ledger;
                prev
            }
            // Carry forward net extra messages dropped by an earlier L2 PTL truncation into Full.
            (CompactionKind::PtlTruncate, CompactionKind::Full) => {
                let prev_boundary = prev.ptl_boundary.unwrap_or(PtlTruncationBoundary {
                    dropped_messages: prev.compacted_message_count,
                    pinned_head: 0,
                    synthetic_head: 0,
                });
                let net_extra = prev_boundary
                    .dropped_messages
                    .saturating_sub(prev_boundary.synthetic_head);
                if net_extra > 0 {
                    record.ptl_boundary = Some(PtlTruncationBoundary {
                        dropped_messages: net_extra,
                        pinned_head: prev_boundary.pinned_head,
                        synthetic_head: 0,
                    });
                }
                record.sticky_ledger = merged_ledger;
                record
            }
            // Accumulate consecutive L2 PTL head truncations so persistence start_idx stays exact.
            (CompactionKind::PtlTruncate, CompactionKind::PtlTruncate) => {
                let mut combined_boundary = prev.ptl_boundary.unwrap_or_default();
                if let Some(next_boundary) = record.ptl_boundary {
                    combined_boundary.accumulate(next_boundary);
                }
                record.compacted_message_count = prev
                    .compacted_message_count
                    .saturating_add(record.compacted_message_count);
                record.ptl_boundary = Some(combined_boundary);
                record.sticky_ledger = merged_ledger;
                record
            }
            (_, CompactionKind::Full)
            | (CompactionKind::Micro, CompactionKind::Micro | CompactionKind::PtlTruncate) => {
                record.sticky_ledger = merged_ledger;
                record
            }
        };
        *slot = Some(chosen);
    }

    async fn maybe_spill(
        &self,
        turn_id: &str,
        call_id: &str,
        tool_name: &str,
        content: String,
    ) -> String {
        // Exempt `read` so paging through a previously spilled file never re-spills in a loop.
        if tool_name == "read" {
            return content;
        }
        let Some(dir) = &self.spill_artifacts_dir else {
            return content;
        };
        let guard = self.assembler.lock().await;
        match guard.spill_output(dir, turn_id, call_id, &content) {
            Ok(outcome) if outcome.spilled_path.is_some() => outcome.inline_content,
            Ok(_) | Err(_) => content,
        }
    }

    async fn enforce_turn_tool_budget(
        &self,
        turn_id: &str,
        items: &mut [TurnToolOutputItem],
    ) -> usize {
        let Some(dir) = &self.spill_artifacts_dir else {
            return 0;
        };
        let guard = self.assembler.lock().await;
        guard
            .enforce_turn_tool_budget(dir, turn_id, items)
            .unwrap_or(0)
    }

    async fn micro_compact_now(
        &self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &mut Vec<Message>,
        events: Option<&EventSink>,
    ) -> Option<CompactionRecord> {
        let mut guard = self.assembler.lock().await;
        let assembled = guard.micro_compact_now(system, tools, messages).ok()?;
        drop(guard);
        self.emit_prefix_drift_if_needed(&assembled.prefix_check, events);
        let record = assembled.compaction_record?;
        *messages = assembled.messages;
        self.notify_compaction();
        self.record_last_compaction(record.clone());
        Some(record)
    }

    async fn prune_call_ids_now(
        &self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &mut Vec<Message>,
        call_ids: &[String],
        reason: Option<&str>,
        events: Option<&EventSink>,
    ) -> Option<CompactionRecord> {
        let mut guard = self.assembler.lock().await;
        let assembled = guard
            .prune_call_ids_now(system, tools, messages, call_ids, reason)
            .ok()?;
        drop(guard);
        self.emit_prefix_drift_if_needed(&assembled.prefix_check, events);
        let record = assembled.compaction_record?;
        *messages = assembled.messages;
        self.notify_compaction();
        Some(record)
    }

    #[allow(clippy::too_many_arguments)]
    async fn maybe_compact(
        &self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &mut Vec<Message>,
        last_input_tokens: Option<u64>,
        force_compact: bool,
        cancel: CancellationToken,
        events: Option<&EventSink>,
    ) -> Option<CompactionRecord> {
        self.maybe_compact_with_options(
            system,
            tools,
            messages,
            last_input_tokens,
            force_compact,
            None,
            cancel,
            events,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn maybe_compact_with_options(
        &self,
        system: Option<&str>,
        tools: &[ToolDefinition],
        messages: &mut Vec<Message>,
        last_input_tokens: Option<u64>,
        force_compact: bool,
        focus_reason: Option<&str>,
        cancel: CancellationToken,
        events: Option<&EventSink>,
    ) -> Option<CompactionRecord> {
        let options = SummarizeOptions {
            focus_reason: focus_reason.map(str::to_owned),
            active_constraints: Vec::new(),
        };
        let mut guard = self.assembler.lock().await;
        let assembled = guard
            .assemble_with_options(
                system,
                tools,
                messages,
                last_input_tokens,
                force_compact,
                self.summarizer.as_ref(),
                &options,
                cancel,
            )
            .await
            .ok()?;
        drop(guard);

        self.emit_prefix_drift_if_needed(&assembled.prefix_check, events);

        let record = assembled.compaction_record?;
        *messages = assembled.messages;
        self.notify_compaction();
        self.record_last_compaction(record.clone());
        Some(record)
    }
}

/// Minimal event-driven ReAct loop.
///
/// Responsibilities:
/// - Stream LLM deltas into structured assistant messages + [`AgentEvent`]s.
/// - Dispatch all 6 [`HookPhase`] checkpoints via [`CompositeHook`].
/// - Batch contiguous concurrency-safe tool calls ([`Tool::is_concurrency_safe`]) via `join_all`
///   while executing sequential calls strictly in order.
/// - Self-heal empty responses and malformed tool JSON within bounded budgets.
/// - Drain [`SteerQueue`] after tool execution and honor [`CancellationToken`] promptly.
/// - Optionally enforce [`ContextGovernance`] (30KB spill-to-disk + 75% watermark compaction).
pub struct AgentLoop {
    provider: Arc<dyn LlmProvider>,
    fallback_providers: HashMap<ProviderFamily, Arc<dyn LlmProvider>>,
    fallback_target_providers: HashMap<(ProviderFamily, String), Arc<dyn LlmProvider>>,
    registry: ToolRegistry,
    hooks: CompositeHook,
    config: LoopConfig,
    context_governance: Option<ContextGovernance>,
    fork_snapshot: Option<ForkSnapshotHandle>,
}

impl AgentLoop {
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        registry: ToolRegistry,
        hooks: CompositeHook,
        config: LoopConfig,
    ) -> Self {
        Self {
            provider,
            fallback_providers: HashMap::new(),
            fallback_target_providers: HashMap::new(),
            registry,
            hooks,
            config,
            context_governance: None,
            fork_snapshot: None,
        }
    }

    /// Register an additional protocol-family provider used when switching to a
    /// cross-provider fallback target from [`LoopConfig::model_profile`].
    #[must_use]
    pub fn with_fallback_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.fallback_providers.insert(provider.family(), provider);
        self
    }

    /// Register an explicit fallback provider bound to a `(provider.family(), model)` target.
    ///
    /// Preferred over the primary provider so same-family fallback targets with custom
    /// endpoints or credentials route cleanly instead of reusing the primary provider.
    #[must_use]
    pub fn with_fallback_target_provider(
        mut self,
        model: impl Into<String>,
        provider: Arc<dyn LlmProvider>,
    ) -> Self {
        let family = provider.family();
        self.fallback_providers
            .entry(family)
            .or_insert_with(|| Arc::clone(&provider));
        self.fallback_target_providers
            .insert((family, model.into()), provider);
        self
    }

    /// Attach cache-first [`ContextGovernance`] (spill-to-disk + atomic closure compaction).
    #[must_use]
    pub fn with_context_governance(mut self, governance: ContextGovernance) -> Self {
        self.context_governance = Some(governance);
        self
    }

    /// Attach a [`ForkSnapshotHandle`] updated at each model request so Fork-mode
    /// subagents can inherit the exact parent Prompt Cache prefix.
    #[must_use]
    pub fn with_fork_snapshot(mut self, handle: ForkSnapshotHandle) -> Self {
        self.fork_snapshot = Some(handle);
        self
    }

    /// Execute one complete user turn, mutating `messages` in place with assistant
    /// responses, tool results, and any drained mid-turn steering inputs.
    pub async fn run_turn(
        &self,
        turn_id: impl Into<String>,
        messages: &mut Vec<Message>,
        steer: &SteerQueue,
        events: Option<&EventSink>,
        cancel: CancellationToken,
    ) -> TurnOutcome {
        let turn_id = turn_id.into();
        let mut total_usage = TokenUsage::default();
        let mut last_call_input_tokens: Option<u64> = None;
        let mut iterations = 0usize;
        let mut recovery = RecoveryState::new(self.config.recovery);
        let mut active_route = ActiveModelRoute::new(self.provider.family(), &self.config);
        let mut consecutive_tool_failures: HashMap<String, usize> = HashMap::new();

        emit(
            events,
            AgentEvent::TurnStarted {
                turn_id: turn_id.clone(),
            },
        );

        let before_turn = self
            .hooks
            .dispatch(&HookEvent {
                phase: HookPhase::BeforeTurn,
                turn_id: turn_id.clone(),
                tool_name: None,
                payload: json!({ "message_count": messages.len() }),
            })
            .await;

        if let Some(early) = handle_turn_level_decision(before_turn, iterations, total_usage) {
            return self.finish_turn(&turn_id, early, events, true).await;
        }

        let mut stop_hook_active = false;
        while iterations < self.config.max_iterations {
            if cancel.is_cancelled() {
                return self
                    .finish_turn(
                        &turn_id,
                        TurnOutcome::Interrupted {
                            reason: "cancelled before model call".into(),
                            iterations,
                            total_usage,
                        },
                        events,
                        !stop_hook_active,
                    )
                    .await;
            }

            iterations += 1;
            emit(
                events,
                AgentEvent::IterationStarted {
                    iteration: iterations,
                },
            );

            if let Some(outcome) = self
                .run_iteration(
                    &turn_id,
                    iterations,
                    messages,
                    steer,
                    &mut active_route,
                    &mut recovery,
                    &mut consecutive_tool_failures,
                    &mut total_usage,
                    &mut last_call_input_tokens,
                    events,
                    &cancel,
                )
                .await
            {
                let dispatch_after_turn = if matches!(outcome, TurnOutcome::Completed { .. }) {
                    if !stop_hook_active
                        && self
                            .check_stop_hook(&turn_id, &outcome, &mut stop_hook_active, messages)
                            .await
                    {
                        continue;
                    }
                    false
                } else {
                    !stop_hook_active
                };
                return self
                    .finish_turn(&turn_id, outcome, events, dispatch_after_turn)
                    .await;
            }
        }

        self.finish_turn(
            &turn_id,
            TurnOutcome::Failed {
                error: format!(
                    "exceeded maximum iteration budget ({})",
                    self.config.max_iterations
                ),
                iterations,
                total_usage,
            },
            events,
            !stop_hook_active,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_iteration(
        &self,
        turn_id: &str,
        iterations: usize,
        messages: &mut Vec<Message>,
        steer: &SteerQueue,
        active_route: &mut ActiveModelRoute,
        recovery: &mut RecoveryState,
        consecutive_tool_failures: &mut HashMap<String, usize>,
        total_usage: &mut TokenUsage,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Option<TurnOutcome> {
        let mut model_turn = match self
            .invoke_model(
                turn_id,
                iterations,
                messages,
                active_route,
                recovery,
                total_usage,
                last_call_input_tokens,
                events,
                cancel,
            )
            .await
        {
            Ok(turn) => turn,
            Err(outcome) => return Some(outcome),
        };

        let active_family = self
            .provider_for(active_route.family, &active_route.model)
            .map_or_else(|| self.provider.family(), |provider| provider.family());

        if model_turn.tool_calls.is_empty()
            || (is_max_tokens_finish(model_turn.finish_reason.as_ref())
                && model_turn
                    .tool_calls
                    .iter()
                    .any(|call| parse_tool_arguments(&call.raw_args).is_err()))
        {
            model_turn.abort_pre_executed().await;
            return self.handle_no_tool_turn(
                model_turn,
                active_family,
                messages,
                recovery,
                events,
                iterations,
                *total_usage,
            );
        }

        let mut pre_executor = model_turn.streaming_executor.take();
        let raw_calls = std::mem::take(&mut model_turn.tool_calls);
        let prepared = match prepare_tool_calls(raw_calls, recovery, events) {
            Ok(calls) => calls,
            Err(error) => {
                if let Some(exec) = pre_executor.as_mut() {
                    exec.abort_all().await;
                }
                return Some(TurnOutcome::Failed {
                    error,
                    iterations,
                    total_usage: *total_usage,
                });
            }
        };

        messages.push(build_tool_call_assistant_message(
            model_turn.thinking,
            model_turn.thinking_signature,
            active_family,
            model_turn.text,
            &prepared,
        ));

        if let Some(early) = self
            .execute_prepared_calls(
                turn_id,
                prepared,
                pre_executor,
                messages,
                consecutive_tool_failures,
                events,
                cancel,
                iterations,
                *total_usage,
            )
            .await
        {
            return Some(early);
        }

        for steered in steer.drain_all() {
            messages.push(Message::user(steered));
        }

        None
    }

    fn provider_for(&self, family: ProviderFamily, model: &str) -> Option<&Arc<dyn LlmProvider>> {
        if let Some(target_prov) = self
            .fallback_target_providers
            .get(&(family, model.to_owned()))
        {
            return Some(target_prov);
        }
        if family == self.provider.family() {
            Some(&self.provider)
        } else {
            self.fallback_providers.get(&family)
        }
    }

    fn build_provider_request(
        &self,
        route: &ActiveModelRoute,
        provider_family: ProviderFamily,
        messages: &[Message],
        tools: Vec<orangeagent_ai::ToolDefinition>,
    ) -> ProviderRequest {
        ProviderRequest {
            model: route.model.clone(),
            system: self.config.system.clone(),
            messages: sanitize_for_provider(messages, provider_family),
            tools,
            max_tokens: route.max_tokens,
            temperature: self.config.temperature,
        }
    }

    fn tool_exec_env(&self) -> ToolExecEnv {
        ToolExecEnv {
            registry: self.registry.clone(),
            hooks: self.hooks.clone(),
            output_preview_chars: self.config.output_preview_chars,
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn run_model_with_recovery(
        &self,
        turn_id: &str,
        iterations: usize,
        messages: &mut Vec<Message>,
        tools: Vec<orangeagent_ai::ToolDefinition>,
        active_route: &mut ActiveModelRoute,
        recovery: &mut RecoveryState,
        total_usage: &mut TokenUsage,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<ModelTurn, TurnOutcome> {
        recovery.begin_model_call();
        let mut overflow_compactions = 0usize;
        let mut ptl_truncations = 0usize;
        let mut ptl_dehydrations = 0usize;

        loop {
            if cancel.is_cancelled() {
                return Err(TurnOutcome::Interrupted {
                    reason: "cancelled before model call".into(),
                    iterations,
                    total_usage: *total_usage,
                });
            }

            let Some(provider) = self.provider_for(active_route.family, &active_route.model) else {
                return Err(TurnOutcome::Failed {
                    error: format!(
                        "no provider registered for model family {:?}",
                        active_route.family
                    ),
                    iterations,
                    total_usage: *total_usage,
                });
            };
            let req = self.build_provider_request(
                active_route,
                provider.family(),
                messages,
                tools.clone(),
            );
            if let Some(handle) = &self.fork_snapshot {
                handle.update(ForkParentSnapshot {
                    model: req.model.clone(),
                    system: req.system.clone(),
                    tools: req.tools.clone(),
                    messages: req.messages.clone(),
                    max_tokens: req.max_tokens,
                    temperature: req.temperature,
                    registry: self.registry.clone(),
                });
            }

            let buffer_deltas = !recovery.is_max_tokens_escalated()
                && active_route
                    .max_tokens
                    .is_none_or(|cur| cur < self.config.recovery.max_tokens_escalation_target);
            match self
                .collect_model_stream(
                    turn_id,
                    provider.as_ref(),
                    req,
                    total_usage,
                    events,
                    buffer_deltas,
                    cancel.clone(),
                )
                .await
            {
                Ok(mut model_turn) => {
                    recovery.on_model_success();
                    if is_max_tokens_finish(model_turn.finish_reason.as_ref())
                        && let Some(escalated) =
                            recovery.try_escalate_max_tokens(active_route.max_tokens)
                    {
                        let clamped = if let Some(gov) = &self.context_governance {
                            gov.clamp_route_max_tokens(&active_route.model, Some(escalated))
                                .await
                                .unwrap_or(escalated)
                        } else {
                            escalated
                        };
                        if active_route.max_tokens.is_none_or(|cur| clamped > cur) {
                            model_turn.abort_pre_executed().await;
                            active_route.max_tokens = Some(clamped);
                            if let Some(gov) = &self.context_governance {
                                gov.sync_route_budget(&active_route.model, active_route.max_tokens)
                                    .await;
                            }
                            continue;
                        }
                    }
                    if buffer_deltas {
                        if !model_turn.thinking.is_empty() {
                            emit(
                                events,
                                AgentEvent::ThinkingDelta {
                                    text: model_turn.thinking.clone(),
                                },
                            );
                        }
                        if !model_turn.text.is_empty() {
                            emit(
                                events,
                                AgentEvent::TextDelta {
                                    text: model_turn.text.clone(),
                                },
                            );
                        }
                    }
                    if !is_max_tokens_finish(model_turn.finish_reason.as_ref())
                        && model_turn.usage.input_tokens > 0
                    {
                        *last_call_input_tokens = Some(model_turn.usage.input_tokens);
                    }
                    return Ok(model_turn);
                }
                Err(AiError::Cancelled) => {
                    return Err(TurnOutcome::Interrupted {
                        reason: "cancelled during model stream".into(),
                        iterations,
                        total_usage: *total_usage,
                    });
                }
                Err(err) => {
                    self.recover_from_stream_error(
                        turn_id,
                        err,
                        iterations,
                        messages,
                        &tools,
                        &mut overflow_compactions,
                        &mut ptl_truncations,
                        &mut ptl_dehydrations,
                        active_route,
                        recovery,
                        total_usage,
                        last_call_input_tokens,
                        events,
                        cancel,
                    )
                    .await?;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn recover_from_overflow(
        &self,
        turn_id: &str,
        active_route: &ActiveModelRoute,
        messages: &mut Vec<Message>,
        tools: &[orangeagent_ai::ToolDefinition],
        overflow_compactions: &mut usize,
        ptl_truncations: &mut usize,
        ptl_dehydrations: &mut usize,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> OverflowRecovery {
        if let Some(gov) = &self.context_governance {
            gov.sync_route_budget(&active_route.model, active_route.max_tokens)
                .await;
        }
        let ptl_target = match &self.context_governance {
            Some(gov) => Some(
                gov.ptl_target_tokens(self.config.system.as_deref(), tools)
                    .await,
            ),
            None => None,
        };
        if ptl_target == Some(0)
            && !messages.is_empty()
            && let Some(gov) = &self.context_governance
            && let Some(err) = gov
                .check_unrecoverable_budget(self.config.system.as_deref(), tools, messages)
                .await
        {
            return OverflowRecovery::Unrecoverable(err);
        }

        // L0/L1: forced compaction (Map-Reduce + post-compact shedding)
        if *overflow_compactions == 0
            && let Some(gov) = &self.context_governance
            && let Some(record) = gov
                .maybe_compact(
                    self.config.system.as_deref(),
                    tools,
                    messages,
                    None,
                    true,
                    cancel.clone(),
                    events,
                )
                .await
        {
            *last_call_input_tokens = None;
            *overflow_compactions += 1;
            emit(
                events,
                AgentEvent::RecoveryTriggered {
                    attempt: *overflow_compactions,
                    reason: format!(
                        "overflow forced compaction ({} -> {} est. tokens)",
                        record.tokens_before, record.tokens_after
                    ),
                },
            );
            emit_context_compacted(events, "overflow", messages, &record);
            if ptl_target.is_none_or(|b| estimate_messages_tokens(messages) <= b) {
                return OverflowRecovery::Recovered;
            }
        }
        if cancel.is_cancelled() {
            return OverflowRecovery::Exhausted;
        }

        // L2: summary-pinned head/middle truncation
        if *ptl_truncations < 3
            && let Some(truncated) =
                truncate_head_for_ptl_retry_with_boundary(messages, 1, ptl_target, true)
        {
            let tokens_before = estimate_messages_tokens(messages);
            let tokens_after = estimate_messages_tokens(&truncated.messages);
            let kept_count = truncated.messages.len();
            *messages = truncated.messages;
            *last_call_input_tokens = None;
            if let Some(gov) = &self.context_governance {
                gov.notify_compaction();
                gov.record_last_compaction(CompactionRecord {
                    kind: CompactionKind::PtlTruncate,
                    summary: CompactionSummary {
                        goal: "PTL head truncation dropped oldest non-summary atomic group(s)"
                            .to_owned(),
                        ..Default::default()
                    },
                    compacted_message_count: truncated.boundary.dropped_messages,
                    kept_message_count: kept_count,
                    tokens_before,
                    tokens_after,
                    sticky_ledger: None,
                    ptl_boundary: Some(truncated.boundary),
                });
            }
            *ptl_truncations += 1;
            emit(
                events,
                AgentEvent::RecoveryTriggered {
                    attempt: *overflow_compactions + *ptl_truncations,
                    reason: "PTL head truncation dropped oldest non-summary atomic group(s)".into(),
                },
            );
            if ptl_target.is_none_or(|b| tokens_after <= b) {
                return OverflowRecovery::Recovered;
            }
        }

        // L3: in-place tail atomic-group dehydration (largest ToolResult first, incl. read)
        if *ptl_dehydrations < 2 {
            let current = estimate_messages_tokens(messages);
            let dehydrate_target = match ptl_target {
                Some(b) if current > b => b,
                _ => current / 2,
            };
            let spill_dir = self
                .context_governance
                .as_ref()
                .and_then(ContextGovernance::spill_artifacts_dir);
            if let Some((dehydrated, count)) =
                dehydrate_tail_group_for_ptl(messages, dehydrate_target, spill_dir, turn_id)
            {
                *messages = dehydrated;
                *last_call_input_tokens = None;
                if let Some(gov) = &self.context_governance {
                    gov.notify_compaction();
                }
                *ptl_dehydrations += 1;
                emit(
                    events,
                    AgentEvent::RecoveryTriggered {
                        attempt: *overflow_compactions + *ptl_truncations + *ptl_dehydrations,
                        reason: format!(
                            "PTL L3 dehydrated {count} oversized tool result(s) in tail group"
                        ),
                    },
                );
                if ptl_target.is_none_or(|b| estimate_messages_tokens(messages) <= b) {
                    return OverflowRecovery::Recovered;
                }
            }
        }

        // L4: unrecoverable budget diagnostic fail-fast
        if let Some(gov) = &self.context_governance
            && let Some(err) = gov
                .check_unrecoverable_budget(self.config.system.as_deref(), tools, messages)
                .await
        {
            return OverflowRecovery::Unrecoverable(err);
        }
        OverflowRecovery::Exhausted
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn recover_from_stream_error(
        &self,
        turn_id: &str,
        err: AiError,
        iterations: usize,
        messages: &mut Vec<Message>,
        tools: &[orangeagent_ai::ToolDefinition],
        overflow_compactions: &mut usize,
        ptl_truncations: &mut usize,
        ptl_dehydrations: &mut usize,
        active_route: &mut ActiveModelRoute,
        recovery: &mut RecoveryState,
        total_usage: &TokenUsage,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<(), TurnOutcome> {
        let verdict = err.verdict();

        if verdict.should_compress {
            let fail_msg = match self
                .recover_from_overflow(
                    turn_id,
                    active_route,
                    messages,
                    tools,
                    overflow_compactions,
                    ptl_truncations,
                    ptl_dehydrations,
                    last_call_input_tokens,
                    events,
                    cancel,
                )
                .await
            {
                OverflowRecovery::Recovered => return Ok(()),
                OverflowRecovery::Unrecoverable(budget_err) => budget_err.to_string(),
                OverflowRecovery::Exhausted => err.to_string(),
            };
            return Err(TurnOutcome::Failed {
                error: fail_msg,
                iterations,
                total_usage: *total_usage,
            });
        }

        if verdict.retryable {
            let next_fallback =
                active_route.next_fallback(&self.config, verdict, |family, model| {
                    self.provider_for(family, model).is_some()
                });
            match recovery.on_transient_error(
                err.is_overloaded(),
                verdict.retry_after_ms,
                next_fallback.is_some(),
            ) {
                TransientDecision::SwitchToFallback => {
                    if let Some(target) = next_fallback {
                        let prev_model = active_route.model.clone();
                        let reason = if err.is_overloaded() {
                            format!(
                                "switched model from `{prev_model}` to `{}` after {} consecutive 529 overloaded errors",
                                target.model, self.config.recovery.overloaded_fallback_threshold
                            )
                        } else {
                            format!(
                                "switched model from `{prev_model}` to `{}` after exhausting transient retries: {err}",
                                target.model
                            )
                        };
                        let had_explicit_max = target.max_tokens.is_some();
                        active_route.switch_to(target, recovery.is_max_tokens_escalated());
                        emit(
                            events,
                            AgentEvent::RecoveryTriggered {
                                attempt: active_route.attempted_targets.len(),
                                reason,
                            },
                        );
                        self.sync_governance_for_fallback(
                            turn_id,
                            iterations,
                            messages,
                            tools,
                            overflow_compactions,
                            ptl_truncations,
                            ptl_dehydrations,
                            active_route,
                            had_explicit_max,
                            total_usage,
                            last_call_input_tokens,
                            events,
                            cancel,
                        )
                        .await?;
                        return Ok(());
                    }
                }
                TransientDecision::RetryAfterDelay { attempt, delay_ms } => {
                    emit(
                        events,
                        AgentEvent::RecoveryTriggered {
                            attempt,
                            reason: format!("transient retry backoff {delay_ms}ms: {err}"),
                        },
                    );
                    tokio::select! {
                        () = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                        () = cancel.cancelled() => {
                            return Err(TurnOutcome::Interrupted {
                                reason: "cancelled during retry backoff".into(),
                                iterations,
                                total_usage: *total_usage,
                            });
                        }
                    }
                    return Ok(());
                }
                TransientDecision::Exhausted => {}
            }
        } else if RoleModelProfile::supports_fallback(verdict) {
            let next_fallback =
                active_route.next_fallback(&self.config, verdict, |family, model| {
                    self.provider_for(family, model).is_some()
                });
            if recovery.on_non_retryable_fallback(next_fallback.is_some())
                == TransientDecision::SwitchToFallback
                && let Some(target) = next_fallback
            {
                let prev_model = active_route.model.clone();
                let had_explicit_max = target.max_tokens.is_some();
                active_route.switch_to(target, recovery.is_max_tokens_escalated());
                emit(
                    events,
                    AgentEvent::RecoveryTriggered {
                        attempt: active_route.attempted_targets.len(),
                        reason: format!(
                            "switched model from `{prev_model}` to `{}` after {:?} error: {err}",
                            active_route.model, verdict.category
                        ),
                    },
                );
                self.sync_governance_for_fallback(
                    turn_id,
                    iterations,
                    messages,
                    tools,
                    overflow_compactions,
                    ptl_truncations,
                    ptl_dehydrations,
                    active_route,
                    had_explicit_max,
                    total_usage,
                    last_call_input_tokens,
                    events,
                    cancel,
                )
                .await?;
                return Ok(());
            }
        }

        Err(TurnOutcome::Failed {
            error: err.to_string(),
            iterations,
            total_usage: *total_usage,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn sync_governance_for_fallback(
        &self,
        turn_id: &str,
        iterations: usize,
        messages: &mut Vec<Message>,
        tools: &[orangeagent_ai::ToolDefinition],
        overflow_compactions: &mut usize,
        ptl_truncations: &mut usize,
        ptl_dehydrations: &mut usize,
        active_route: &mut ActiveModelRoute,
        had_explicit_max: bool,
        total_usage: &TokenUsage,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<(), TurnOutcome> {
        let Some(gov) = &self.context_governance else {
            return Ok(());
        };
        let prev_window = gov.context_window().await;
        if !had_explicit_max {
            active_route.max_tokens = gov
                .clamp_route_max_tokens(&active_route.model, active_route.max_tokens)
                .await;
        }
        let new_window = gov
            .sync_route_budget(&active_route.model, active_route.max_tokens)
            .await;
        let target_budget = gov
            .ptl_target_tokens(self.config.system.as_deref(), tools)
            .await;
        if target_budget == 0
            && !messages.is_empty()
            && let Some(err) = gov
                .check_unrecoverable_budget(self.config.system.as_deref(), tools, messages)
                .await
        {
            return Err(TurnOutcome::Failed {
                error: err.to_string(),
                iterations,
                total_usage: *total_usage,
            });
        }
        if estimate_messages_tokens(messages) > target_budget {
            if new_window < prev_window {
                *overflow_compactions = 0;
            }
            if let OverflowRecovery::Unrecoverable(err) = self
                .recover_from_overflow(
                    turn_id,
                    active_route,
                    messages,
                    tools,
                    overflow_compactions,
                    ptl_truncations,
                    ptl_dehydrations,
                    last_call_input_tokens,
                    events,
                    cancel,
                )
                .await
            {
                return Err(TurnOutcome::Failed {
                    error: err.to_string(),
                    iterations,
                    total_usage: *total_usage,
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn prepare_governance_before_model(
        &self,
        iterations: usize,
        messages: &mut Vec<Message>,
        tools: &[orangeagent_ai::ToolDefinition],
        active_route: &ActiveModelRoute,
        total_usage: &TokenUsage,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<(), TurnOutcome> {
        let Some(gov) = &self.context_governance else {
            return Ok(());
        };
        gov.sync_route_budget(&active_route.model, active_route.max_tokens)
            .await;
        if gov
            .ptl_target_tokens(self.config.system.as_deref(), tools)
            .await
            == 0
            && !messages.is_empty()
            && let Some(err) = gov
                .check_unrecoverable_budget(self.config.system.as_deref(), tools, messages)
                .await
        {
            return Err(TurnOutcome::Failed {
                error: err.to_string(),
                iterations,
                total_usage: *total_usage,
            });
        }
        let last_input = *last_call_input_tokens;
        let requested = gov.take_requested_compaction();
        let mode_label = match &requested {
            Some(CompactionRequest {
                mode: CompactionRequestMode::Micro,
                ..
            }) => "micro",
            Some(CompactionRequest {
                mode: CompactionRequestMode::Prune,
                ..
            }) => "prune",
            Some(CompactionRequest {
                mode: CompactionRequestMode::Full,
                ..
            }) => "full",
            None => "auto",
        };
        let compacted = match requested {
            Some(CompactionRequest {
                mode: CompactionRequestMode::Micro,
                ..
            }) => {
                gov.micro_compact_now(self.config.system.as_deref(), tools, messages, events)
                    .await
            }
            Some(CompactionRequest {
                mode: CompactionRequestMode::Prune,
                reason,
                prune_call_ids,
            }) => {
                gov.prune_call_ids_now(
                    self.config.system.as_deref(),
                    tools,
                    messages,
                    &prune_call_ids,
                    reason.as_deref(),
                    events,
                )
                .await
            }
            Some(CompactionRequest {
                mode: CompactionRequestMode::Full,
                reason,
                ..
            }) => {
                gov.maybe_compact_with_options(
                    self.config.system.as_deref(),
                    tools,
                    messages,
                    last_input,
                    true,
                    reason.as_deref(),
                    cancel.clone(),
                    events,
                )
                .await
            }
            None => {
                let force_compaction = self.config.force_compaction_at_iter == Some(iterations);
                gov.maybe_compact_with_options(
                    self.config.system.as_deref(),
                    tools,
                    messages,
                    last_input,
                    force_compaction,
                    None,
                    cancel.clone(),
                    events,
                )
                .await
            }
        };
        if let Some(record) = compacted {
            *last_call_input_tokens = None;
            emit(
                events,
                AgentEvent::RecoveryTriggered {
                    attempt: 1,
                    reason: format!(
                        "context compacted ({} -> {} est. tokens)",
                        record.tokens_before, record.tokens_after
                    ),
                },
            );
            emit_context_compacted(events, mode_label, messages, &record);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn invoke_model(
        &self,
        turn_id: &str,
        iterations: usize,
        messages: &mut Vec<Message>,
        active_route: &mut ActiveModelRoute,
        recovery: &mut RecoveryState,
        total_usage: &mut TokenUsage,
        last_call_input_tokens: &mut Option<u64>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<ModelTurn, TurnOutcome> {
        let before_model = self
            .hooks
            .dispatch(&HookEvent {
                phase: HookPhase::BeforeModelCall,
                turn_id: turn_id.to_string(),
                tool_name: None,
                payload: json!({ "iteration": iterations, "model": active_route.model }),
            })
            .await;

        if let Some(early) = handle_turn_level_decision(before_model, iterations, *total_usage) {
            return Err(early);
        }

        let tools = self.registry.definitions();
        self.prepare_governance_before_model(
            iterations,
            messages,
            &tools,
            active_route,
            total_usage,
            last_call_input_tokens,
            events,
            cancel,
        )
        .await?;

        let mut model_turn = self
            .run_model_with_recovery(
                turn_id,
                iterations,
                messages,
                tools,
                active_route,
                recovery,
                total_usage,
                last_call_input_tokens,
                events,
                cancel,
            )
            .await?;

        let after_model = self
            .hooks
            .dispatch(&HookEvent {
                phase: HookPhase::AfterModelCall,
                turn_id: turn_id.to_string(),
                tool_name: None,
                payload: json!({
                    "iteration": iterations,
                    "text_len": model_turn.text.len(),
                    "tool_call_count": model_turn.tool_calls.len(),
                    "finish_reason": model_turn.finish_reason,
                }),
            })
            .await;

        if let Some(early) = handle_turn_level_decision(after_model, iterations, *total_usage) {
            model_turn.abort_pre_executed().await;
            return Err(early);
        }

        Ok(model_turn)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_no_tool_turn(
        &self,
        model_turn: ModelTurn,
        family: ProviderFamily,
        messages: &mut Vec<Message>,
        recovery: &mut RecoveryState,
        events: Option<&EventSink>,
        iterations: usize,
        total_usage: TokenUsage,
    ) -> Option<TurnOutcome> {
        if is_max_tokens_finish(model_turn.finish_reason.as_ref()) {
            if let Some((_attempt, prompt)) = recovery.on_max_tokens_continuation() {
                if !model_turn.is_empty() {
                    messages.push(model_turn.into_text_assistant_message(family));
                }
                messages.push(Message::user(prompt));
                return None;
            }
            return Some(TurnOutcome::Failed {
                error: format!(
                    "exceeded max_tokens continuation budget ({})",
                    self.config.recovery.max_tokens_continuation_retries
                ),
                iterations,
                total_usage,
            });
        }

        if model_turn.text.trim().is_empty() {
            if let Some((attempt, prompt)) = recovery.on_empty_response() {
                emit(
                    events,
                    AgentEvent::RecoveryTriggered {
                        attempt,
                        reason: "empty assistant response".into(),
                    },
                );
                messages.push(Message::user(prompt));
                return None;
            }
            return Some(TurnOutcome::Failed {
                error: "model produced consecutive empty responses".into(),
                iterations,
                total_usage,
            });
        }

        recovery.reset();
        messages.push(model_turn.into_text_assistant_message(family));
        let final_text = messages.last().map_or_default(Message::text_content);
        Some(TurnOutcome::Completed {
            final_text,
            iterations,
            total_usage,
        })
    }

    #[allow(clippy::too_many_lines)]
    #[allow(clippy::too_many_arguments)]
    async fn collect_model_stream(
        &self,
        turn_id: &str,
        provider: &dyn LlmProvider,
        req: ProviderRequest,
        total_usage: &mut TokenUsage,
        events: Option<&EventSink>,
        buffer_deltas: bool,
        cancel: CancellationToken,
    ) -> Result<ModelTurn, AiError> {
        let mut stream = provider.stream(req, cancel.clone()).await?;
        let mut thinking = String::new();
        let mut thinking_signature: Option<String> = None;
        let mut text = String::new();
        let mut pending_calls: BTreeMap<usize, StreamedCallBuffer> = BTreeMap::new();
        let mut active_call_index: Option<usize> = None;
        let mut finish_reason: Option<FinishReason> = None;
        let mut call_usage = TokenUsage::default();
        let mut executor = self.config.streaming_tool_execution.then(|| {
            StreamingToolExecutor::new(self.tool_exec_env(), turn_id, events.cloned(), &cancel)
        });

        loop {
            let next_item = tokio::select! {
                () = cancel.cancelled() => {
                    if let Some(exec) = executor.as_mut() {
                        exec.abort_all().await;
                    }
                    return Err(AiError::Cancelled);
                }
                item = stream.next() => item,
            };
            let Some(item) = next_item else {
                break;
            };
            let event = match item {
                Ok(ev) => ev,
                Err(err) => {
                    if let Some(exec) = executor.as_mut() {
                        exec.abort_all().await;
                    }
                    return Err(err);
                }
            };
            match event {
                StreamEvent::ThinkingDelta { text: delta } => {
                    thinking.push_str(&delta);
                    if !buffer_deltas {
                        emit(events, AgentEvent::ThinkingDelta { text: delta });
                    }
                }
                StreamEvent::ThinkingSignature { signature } => {
                    thinking_signature = Some(signature);
                }
                StreamEvent::TextDelta { text: delta } => {
                    text.push_str(&delta);
                    if !buffer_deltas {
                        emit(events, AgentEvent::TextDelta { text: delta });
                    }
                }
                StreamEvent::ToolCallStart { index, id, name } => {
                    if let Some(prev_idx) = active_call_index
                        && prev_idx != index
                        && pending_calls
                            .get(&prev_idx)
                            .is_some_and(|c| !c.raw_args.trim().is_empty())
                        && let Some(exec) = executor.as_mut()
                    {
                        exec.mark_completed_and_advance(prev_idx, &pending_calls);
                    }
                    pending_calls.insert(
                        index,
                        StreamedCallBuffer {
                            id,
                            name,
                            raw_args: String::new(),
                        },
                    );
                    active_call_index = Some(index);
                }
                StreamEvent::ToolCallArgsDelta {
                    index,
                    json_fragment,
                } => {
                    if let Some(call) = pending_calls.get_mut(&index) {
                        call.raw_args.push_str(&json_fragment);
                        if StreamingToolExecutor::is_complete_json_object(&call.raw_args)
                            && let Some(exec) = executor.as_mut()
                        {
                            exec.mark_completed_and_advance(index, &pending_calls);
                        }
                    }
                }
                StreamEvent::Usage(usage) => {
                    call_usage.accumulate(&usage);
                    total_usage.accumulate(&usage);
                    emit(events, AgentEvent::UsageUpdated { usage });
                }
                StreamEvent::Done { reason } => {
                    finish_reason = Some(reason);
                    if !is_max_tokens_finish(finish_reason.as_ref())
                        && let Some(idx) = active_call_index
                        && let Some(exec) = executor.as_mut()
                    {
                        exec.mark_completed_and_advance(idx, &pending_calls);
                    }
                }
            }
        }

        if !is_max_tokens_finish(finish_reason.as_ref())
            && let Some(idx) = active_call_index
            && let Some(exec) = executor.as_mut()
        {
            exec.mark_completed_and_advance(idx, &pending_calls);
        }

        let tool_calls = pending_calls
            .into_values()
            .map(|buf| RawToolCall {
                id: buf.id,
                name: buf.name,
                raw_args: buf.raw_args,
            })
            .collect();

        Ok(ModelTurn {
            thinking,
            thinking_signature,
            text,
            tool_calls,
            finish_reason,
            usage: call_usage,
            streaming_executor: executor.filter(|exec| !exec.is_empty()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_prepared_calls(
        &self,
        turn_id: &str,
        calls: Vec<PreparedToolCall>,
        mut pre_executor: Option<StreamingToolExecutor>,
        messages: &mut Vec<Message>,
        consecutive_tool_failures: &mut HashMap<String, usize>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
        iterations: usize,
        total_usage: TokenUsage,
    ) -> Option<TurnOutcome> {
        let expected_ids: Vec<String> = calls.iter().map(|c| c.id.clone()).collect();
        let mut tool_outcomes: Vec<(String, bool)> = Vec::new();
        let mut pending_results: Vec<(String, String, String, bool)> = Vec::new();

        let remaining = if let Some(exec) = pre_executor.as_mut() {
            match self
                .drain_pre_spawned_calls(
                    turn_id,
                    calls,
                    exec,
                    &mut tool_outcomes,
                    &mut pending_results,
                    cancel,
                )
                .await
            {
                Ok(rest) => rest,
                Err(reason) => {
                    exec.abort_all().await;
                    flush_interrupted_tool_closure(&expected_ids, pending_results, messages);
                    return Some(TurnOutcome::Interrupted {
                        reason,
                        iterations,
                        total_usage,
                    });
                }
            }
        } else {
            calls
        };

        if let Some(exec) = pre_executor.as_mut() {
            exec.abort_all().await;
        }

        if let Some(reason) = self
            .execute_remaining_batches(
                turn_id,
                remaining,
                &mut tool_outcomes,
                &mut pending_results,
                events,
                cancel,
            )
            .await
        {
            flush_interrupted_tool_closure(&expected_ids, pending_results, messages);
            return Some(TurnOutcome::Interrupted {
                reason,
                iterations,
                total_usage,
            });
        }

        if let Some(gov) = &self.context_governance
            && !pending_results.is_empty()
        {
            let mut budget_items: Vec<TurnToolOutputItem> = pending_results
                .iter()
                .map(|(call_id, name, content, _)| TurnToolOutputItem {
                    call_id: call_id.clone(),
                    tool_name: name.clone(),
                    content: content.clone(),
                })
                .collect();
            let spilled = gov
                .enforce_turn_tool_budget(turn_id, &mut budget_items)
                .await;
            if spilled > 0 {
                for (entry, budgeted) in pending_results.iter_mut().zip(budget_items) {
                    entry.2 = budgeted.content;
                }
            }
        }

        for (call_id, _name, content, is_error) in pending_results {
            messages.push(Message::tool_result(call_id, content, is_error));
        }

        record_tool_circuit_breaker(&tool_outcomes, consecutive_tool_failures, messages, events);

        None
    }

    async fn drain_pre_spawned_calls(
        &self,
        turn_id: &str,
        calls: Vec<PreparedToolCall>,
        exec: &mut StreamingToolExecutor,
        tool_outcomes: &mut Vec<(String, bool)>,
        pending_results: &mut Vec<(String, String, String, bool)>,
        cancel: &CancellationToken,
    ) -> Result<Vec<PreparedToolCall>, String> {
        let mut remaining = Vec::new();
        let mut iter = calls.into_iter();
        while let Some(call) = iter.next() {
            if !exec.has_pre_spawned(&call.id) {
                remaining.push(call);
                remaining.extend(iter);
                break;
            }
            if call.malformed_error.is_some() {
                let _ = exec.take_and_await(&call.id).await;
                remaining.push(call);
                remaining.extend(iter);
                break;
            }
            if cancel.is_cancelled() {
                return Err("cancelled before streamed tool completion".into());
            }
            let Some(outcome) = exec.take_and_await(&call.id).await else {
                remaining.push(call);
                remaining.extend(iter);
                break;
            };
            self.record_single_outcome(turn_id, outcome, tool_outcomes, pending_results)
                .await?;
        }
        Ok(remaining)
    }

    async fn execute_remaining_batches(
        &self,
        turn_id: &str,
        calls: Vec<PreparedToolCall>,
        tool_outcomes: &mut Vec<(String, bool)>,
        pending_results: &mut Vec<(String, String, String, bool)>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Option<String> {
        for batch in partition_tool_batches(calls, &self.registry) {
            if cancel.is_cancelled() {
                return Some("cancelled before tool batch".into());
            }
            match batch {
                ToolBatch::Parallel(group) => {
                    let futures = group
                        .into_iter()
                        .map(|call| self.run_single_tool(turn_id, call, events, cancel));
                    for outcome in join_all(futures).await {
                        if let Err(reason) = self
                            .record_single_outcome(turn_id, outcome, tool_outcomes, pending_results)
                            .await
                        {
                            return Some(reason);
                        }
                    }
                }
                ToolBatch::Sequential(call) => {
                    let outcome = self.run_single_tool(turn_id, call, events, cancel).await;
                    if let Err(reason) = self
                        .record_single_outcome(turn_id, outcome, tool_outcomes, pending_results)
                        .await
                    {
                        return Some(reason);
                    }
                }
            }
        }
        None
    }

    async fn record_single_outcome(
        &self,
        turn_id: &str,
        outcome: SingleToolOutcome,
        tool_outcomes: &mut Vec<(String, bool)>,
        pending_results: &mut Vec<(String, String, String, bool)>,
    ) -> Result<(), String> {
        match outcome {
            SingleToolOutcome::Completed {
                call_id,
                name,
                output,
                pre_exec_commit,
            } => {
                if let Some(commit) = pre_exec_commit {
                    commit();
                }
                tool_outcomes.push((name.clone(), output.is_error));
                let content = match &self.context_governance {
                    Some(gov) => {
                        gov.maybe_spill(turn_id, &call_id, &name, output.content)
                            .await
                    }
                    None => output.content,
                };
                pending_results.push((call_id, name, content, output.is_error));
                Ok(())
            }
            SingleToolOutcome::ShortCircuit(reason) => Err(reason),
        }
    }

    async fn run_single_tool(
        &self,
        turn_id: &str,
        call: PreparedToolCall,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> SingleToolOutcome {
        execute_single_tool(&self.tool_exec_env(), turn_id, call, events, cancel, false).await
    }

    /// Dispatch `AfterTurn` (`Stop`) hook on completion; returns `true` if the hook
    /// blocked completion and injected a self-correction prompt (setting `stop_hook_active`).
    async fn check_stop_hook(
        &self,
        turn_id: &str,
        outcome: &TurnOutcome,
        stop_hook_active: &mut bool,
        messages: &mut Vec<Message>,
    ) -> bool {
        let mut payload = serde_json::to_value(outcome).unwrap_or_else(|_| json!({}));
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("stop_hook_active".to_string(), Value::Bool(false));
        }
        let decision = self
            .hooks
            .dispatch(&HookEvent {
                phase: HookPhase::AfterTurn,
                turn_id: turn_id.to_string(),
                tool_name: None,
                payload,
            })
            .await;
        if let HookDecision::Deny(reason) = decision {
            *stop_hook_active = true;
            messages.push(Message::user(format!(
                "Stop hook blocked completion: {reason}"
            )));
            return true;
        }
        false
    }

    async fn finish_turn(
        &self,
        turn_id: &str,
        outcome: TurnOutcome,
        events: Option<&EventSink>,
        dispatch_after_turn: bool,
    ) -> TurnOutcome {
        if dispatch_after_turn {
            let _ = self
                .hooks
                .dispatch(&HookEvent {
                    phase: HookPhase::AfterTurn,
                    turn_id: turn_id.to_string(),
                    tool_name: None,
                    payload: serde_json::to_value(&outcome).unwrap_or(Value::Null),
                })
                .await;
        }

        emit(
            events,
            AgentEvent::TurnFinished {
                outcome: outcome.clone(),
            },
        );
        outcome
    }
}

fn emit_context_compacted(
    events: Option<&EventSink>,
    mode: &str,
    messages: &[Message],
    record: &CompactionRecord,
) {
    let (span_id, active_sticky_constraints, frozen_span_count) = messages
        .first()
        .filter(|msg| is_compaction_summary_message(msg))
        .and_then(|msg| parse_compaction_prefix(&msg.text_content()))
        .map_or(
            (None, record.summary.hard_constraints.len(), 0),
            |(ledger, spans)| {
                let latest_span = spans.last().map(|s| s.span_id.clone());
                let active = ledger.active_items().len();
                let count = spans.len();
                (latest_span, active, count)
            },
        );
    emit(
        events,
        AgentEvent::ContextCompacted {
            mode: mode.to_owned(),
            span_id,
            tokens_before: record.tokens_before,
            tokens_after: record.tokens_after,
            compacted_messages: record.compacted_message_count,
            kept_messages: record.kept_message_count,
            active_sticky_constraints,
            frozen_span_count,
        },
    );
}

enum OverflowRecovery {
    Recovered,
    Exhausted,
    Unrecoverable(ContextError),
}

struct ActiveModelRoute {
    family: ProviderFamily,
    model: String,
    max_tokens: Option<u32>,
    attempted_targets: Vec<(ProviderFamily, String)>,
}

impl ActiveModelRoute {
    fn new(default_family: ProviderFamily, config: &LoopConfig) -> Self {
        Self {
            family: config
                .model_profile
                .as_ref()
                .map_or(default_family, |profile| profile.main.family),
            model: config.model.clone(),
            max_tokens: config.max_tokens,
            attempted_targets: Vec::new(),
        }
    }

    fn next_fallback(
        &self,
        config: &LoopConfig,
        verdict: orangeagent_ai::ErrorVerdict,
        has_provider: impl Fn(ProviderFamily, &str) -> bool,
    ) -> Option<ModelTarget> {
        if !RoleModelProfile::supports_fallback(verdict) {
            return None;
        }
        let mut seen = self.attempted_targets.clone();
        seen.push((self.family, self.model.clone()));
        if let Some(profile) = &config.model_profile {
            while let Some(target) = profile.next_fallback_excluding_targets(&seen, verdict) {
                if has_provider(target.family, &target.model) {
                    return Some(target.clone());
                }
                seen.push((target.family, target.model.clone()));
            }
            if !profile.fallbacks.is_empty() {
                return None;
            }
        }
        if let Some(fallback) = &config.fallback_model
            && !seen
                .iter()
                .any(|(fam, model)| *fam == self.family && model == fallback)
            && has_provider(self.family, fallback)
        {
            return Some(ModelTarget::new(self.family, fallback.clone()));
        }
        None
    }

    fn switch_to(&mut self, target: ModelTarget, max_tokens_escalated: bool) {
        self.attempted_targets
            .push((self.family, self.model.clone()));
        self.family = target.family;
        self.model = target.model;
        if let Some(target_max) = target.max_tokens {
            self.max_tokens = if max_tokens_escalated {
                Some(
                    self.max_tokens
                        .map_or(target_max, |cur| cur.min(target_max)),
                )
            } else {
                Some(target_max)
            };
        }
    }
}

fn is_max_tokens_finish(reason: Option<&FinishReason>) -> bool {
    match reason {
        Some(FinishReason::Length) => true,
        Some(FinishReason::Other(raw)) => raw == "max_tokens" || raw == "length",
        _ => false,
    }
}

struct RawToolCall {
    id: String,
    name: String,
    raw_args: String,
}

struct ModelTurn {
    thinking: String,
    thinking_signature: Option<String>,
    text: String,
    tool_calls: Vec<RawToolCall>,
    finish_reason: Option<FinishReason>,
    usage: TokenUsage,
    streaming_executor: Option<StreamingToolExecutor>,
}

impl ModelTurn {
    fn is_empty(&self) -> bool {
        self.text.is_empty() && self.thinking.is_empty() && self.thinking_signature.is_none()
    }

    async fn abort_pre_executed(&mut self) {
        if let Some(exec) = self.streaming_executor.as_mut() {
            exec.abort_all().await;
        }
    }

    fn into_text_assistant_message(self, family: ProviderFamily) -> Message {
        let mut content = Vec::new();
        if !self.thinking.is_empty() || self.thinking_signature.is_some() {
            content.push(ContentBlock::Thinking {
                text: self.thinking,
                signature: self.thinking_signature,
                provider: Some(family),
            });
        }
        if !self.text.is_empty() {
            content.push(ContentBlock::Text { text: self.text });
        }
        Message {
            role: orangeagent_ai::Role::Assistant,
            content,
        }
    }
}

enum ToolBatch {
    Parallel(Vec<PreparedToolCall>),
    Sequential(PreparedToolCall),
}

fn flush_interrupted_tool_closure(
    expected_ids: &[String],
    pending_results: Vec<(String, String, String, bool)>,
    messages: &mut Vec<Message>,
) {
    let mut by_id: HashMap<String, (String, bool)> = pending_results
        .into_iter()
        .map(|(id, _name, content, is_error)| (id, (content, is_error)))
        .collect();
    for id in expected_ids {
        if let Some((content, is_error)) = by_id.remove(id) {
            messages.push(Message::tool_result(id.clone(), content, is_error));
        } else {
            messages.push(Message::tool_result(
                id.clone(),
                "Tool execution interrupted before completion.",
                true,
            ));
        }
    }
}

fn record_tool_circuit_breaker(
    tool_outcomes: &[(String, bool)],
    consecutive_tool_failures: &mut HashMap<String, usize>,
    messages: &mut Vec<Message>,
    events: Option<&EventSink>,
) {
    const TOOL_CIRCUIT_BREAKER_THRESHOLD: usize = 3;
    for (tool_name, is_error) in tool_outcomes {
        if !is_error {
            consecutive_tool_failures.remove(tool_name);
            continue;
        }
        let count = consecutive_tool_failures
            .entry(tool_name.clone())
            .or_insert(0);
        *count += 1;
        if *count >= TOOL_CIRCUIT_BREAKER_THRESHOLD {
            let attempt = *count;
            *count = 0;
            emit(
                events,
                AgentEvent::RecoveryTriggered {
                    attempt,
                    reason: format!("tool `{tool_name}` failed {attempt} consecutive times"),
                },
            );
            let guidance = if tool_name == "edit" {
                "Tool circuit breaker: `edit` failed 3 consecutive times. Stop retrying `edit` with the same assumptions — first call `read` to inspect the exact current file content, or use `write` to rewrite the file cleanly."
                    .to_owned()
            } else {
                format!(
                    "Tool circuit breaker: `{tool_name}` failed 3 consecutive times. Stop repeating the failing call; inspect the error, verify inputs with read-only tools (`read`/`glob`/`grep`), or switch approach."
                )
            };
            messages.push(Message::user(guidance));
        }
    }
}

fn prepare_tool_calls(
    raw_calls: Vec<RawToolCall>,
    recovery: &mut RecoveryState,
    events: Option<&EventSink>,
) -> Result<Vec<PreparedToolCall>, String> {
    let mut prepared = Vec::with_capacity(raw_calls.len());
    let mut had_valid_call = false;

    for raw in raw_calls {
        match parse_tool_arguments(&raw.raw_args) {
            Ok(arguments) => {
                had_valid_call = true;
                prepared.push(PreparedToolCall {
                    id: raw.id,
                    name: raw.name,
                    arguments,
                    malformed_error: None,
                });
            }
            Err(parse_err) => {
                if let Some((attempt, feedback)) =
                    recovery.on_malformed_tool_args(&raw.name, &parse_err)
                {
                    emit(
                        events,
                        AgentEvent::RecoveryTriggered {
                            attempt,
                            reason: format!("malformed JSON for tool `{}`", raw.name),
                        },
                    );
                    prepared.push(PreparedToolCall {
                        id: raw.id,
                        name: raw.name,
                        arguments: json!({ "_raw": raw.raw_args }),
                        malformed_error: Some(feedback),
                    });
                } else {
                    return Err(format!(
                        "exceeded malformed JSON recovery budget for tool `{}`: {parse_err}",
                        raw.name
                    ));
                }
            }
        }
    }

    if had_valid_call {
        recovery.reset();
    }
    Ok(prepared)
}

fn build_tool_call_assistant_message(
    thinking: String,
    thinking_signature: Option<String>,
    family: orangeagent_ai::ProviderFamily,
    text: String,
    calls: &[PreparedToolCall],
) -> Message {
    let mut content = Vec::new();
    if !thinking.is_empty() || thinking_signature.is_some() {
        content.push(ContentBlock::Thinking {
            text: thinking,
            signature: thinking_signature,
            provider: Some(family),
        });
    }
    if !text.is_empty() {
        content.push(ContentBlock::Text { text });
    }
    for call in calls {
        content.push(ContentBlock::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        });
    }
    Message {
        role: orangeagent_ai::Role::Assistant,
        content,
    }
}

/// Group contiguous concurrency-safe calls (via [`Tool::is_concurrency_safe`]) into parallel
/// batches while isolating sequential and unknown/malformed calls.
fn partition_tool_batches(calls: Vec<PreparedToolCall>, registry: &ToolRegistry) -> Vec<ToolBatch> {
    let mut batches = Vec::new();
    let mut current_parallel = Vec::new();

    for call in calls {
        let is_parallel = call.malformed_error.is_none()
            && registry
                .get(&call.name)
                .is_some_and(|t| t.is_concurrency_safe(&call.arguments));

        if is_parallel {
            current_parallel.push(call);
        } else {
            if !current_parallel.is_empty() {
                batches.push(ToolBatch::Parallel(std::mem::take(&mut current_parallel)));
            }
            batches.push(ToolBatch::Sequential(call));
        }
    }

    if !current_parallel.is_empty() {
        batches.push(ToolBatch::Parallel(current_parallel));
    }
    batches
}

fn handle_turn_level_decision(
    decision: HookDecision,
    iterations: usize,
    total_usage: TokenUsage,
) -> Option<TurnOutcome> {
    match decision {
        HookDecision::PassThrough | HookDecision::Allow | HookDecision::Modify(_) => None,
        HookDecision::Deny(reason) => Some(TurnOutcome::Failed {
            error: format!("blocked by hook: {reason}"),
            iterations,
            total_usage,
        }),
        HookDecision::ShortCircuit(reason) => Some(TurnOutcome::Interrupted {
            reason,
            iterations,
            total_usage,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use async_trait::async_trait;
    use orangeagent_ai::{ProviderFamily, VcrInteraction, VcrItem, VcrProvider};
    use tokio::sync::mpsc;

    use crate::{AgentHook, ConcurrencyMode, Tool, ToolContext, ToolOutput};

    use super::*;

    fn replay_provider(turns: Vec<Vec<StreamEvent>>) -> Arc<dyn LlmProvider> {
        let interactions = turns
            .into_iter()
            .enumerate()
            .map(|(idx, events)| VcrInteraction {
                request_hash: format!("turn-{idx}"),
                model: "deepseek-chat".into(),
                initial_error: None,
                items: events
                    .into_iter()
                    .map(|event| VcrItem::Event { event })
                    .collect(),
            })
            .collect();
        Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            interactions,
            false,
        ))
    }

    struct EchoReadTool {
        delay: Duration,
        in_flight: Arc<AtomicUsize>,
        max_concurrency: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Tool for EchoReadTool {
        fn name(&self) -> &str {
            "read"
        }

        fn description(&self) -> &str {
            "read a file"
        }

        fn parameters_schema(&self) -> Value {
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            })
        }

        fn concurrency_mode(&self) -> ConcurrencyMode {
            ConcurrencyMode::ReadOnlyParallel
        }

        async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
            let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_concurrency.fetch_max(active, Ordering::SeqCst);
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            let path = args
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("<missing>");
            ToolOutput::ok(format!("contents of {path}"))
        }
    }

    struct WriteTool {
        log: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl Tool for WriteTool {
        fn name(&self) -> &str {
            "write"
        }

        fn description(&self) -> &str {
            "write a file"
        }

        fn parameters_schema(&self) -> Value {
            json!({ "type": "object" })
        }

        async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
            let label = args
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("w")
                .to_string();
            self.log.lock().expect("lock").push(label.clone());
            ToolOutput::ok(format!("wrote {label}"))
        }
    }

    #[tokio::test]
    async fn multi_turn_tool_loop_completes_with_vcr_replay() {
        let provider = replay_provider(vec![
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_1".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: r#"{"path":"Cargo.toml"}"#.into(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 100,
                    output_tokens: 20,
                    ..TokenUsage::default()
                }),
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ],
            vec![
                StreamEvent::TextDelta {
                    text: "Read Cargo.toml successfully.".into(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 150,
                    output_tokens: 10,
                    cache_read_tokens: 100,
                    ..TokenUsage::default()
                }),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoReadTool {
            delay: Duration::ZERO,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_concurrency: Arc::new(AtomicUsize::new(0)),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("Inspect Cargo.toml")];
        let outcome = agent
            .run_turn(
                "turn_1",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;

        assert_eq!(
            outcome,
            TurnOutcome::Completed {
                final_text: "Read Cargo.toml successfully.".into(),
                iterations: 2,
                total_usage: TokenUsage {
                    input_tokens: 250,
                    output_tokens: 30,
                    cache_read_tokens: 100,
                    cache_write_tokens: 0,
                    reasoning_tokens: 0,
                },
            }
        );
        // user + assistant(tool_call) + tool(result) + assistant(final)
        assert_eq!(messages.len(), 4);

        drop(tx);
        let mut collected = Vec::new();
        while let Some(ev) = rx.recv().await {
            collected.push(ev);
        }
        assert!(matches!(
            collected.first(),
            Some(AgentEvent::TurnStarted { .. })
        ));
        assert!(matches!(
            collected.last(),
            Some(AgentEvent::TurnFinished { .. })
        ));
    }

    #[tokio::test]
    async fn readonly_tools_run_in_parallel_and_writes_stay_sequential() {
        let provider = replay_provider(vec![
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "c1".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: r#"{"path":"a.rs"}"#.into(),
                },
                StreamEvent::ToolCallStart {
                    index: 1,
                    id: "c2".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 1,
                    json_fragment: r#"{"path":"b.rs"}"#.into(),
                },
                StreamEvent::ToolCallStart {
                    index: 2,
                    id: "c3".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 2,
                    json_fragment: r#"{"path":"c.rs"}"#.into(),
                },
                StreamEvent::ToolCallStart {
                    index: 3,
                    id: "c4".into(),
                    name: "write".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 3,
                    json_fragment: r#"{"label":"first"}"#.into(),
                },
                StreamEvent::ToolCallStart {
                    index: 4,
                    id: "c5".into(),
                    name: "write".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 4,
                    json_fragment: r#"{"label":"second"}"#.into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ],
            vec![
                StreamEvent::TextDelta {
                    text: "done".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let max_concurrency = Arc::new(AtomicUsize::new(0));
        let write_log = Arc::new(Mutex::new(Vec::new()));

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoReadTool {
            delay: Duration::from_millis(50),
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_concurrency: Arc::clone(&max_concurrency),
        }));
        registry.register(Arc::new(WriteTool {
            log: Arc::clone(&write_log),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        );

        let started = Instant::now();
        let mut messages = vec![Message::user("batch ops")];
        let outcome = agent
            .run_turn(
                "turn_par",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        let elapsed = started.elapsed();

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { iterations: 2, .. }
        ));
        assert_eq!(max_concurrency.load(Ordering::SeqCst), 3);
        // 3 parallel 50ms reads should finish well under 140ms (sequential would be >= 150ms).
        assert!(elapsed < Duration::from_millis(140), "elapsed={elapsed:?}");
        assert_eq!(*write_log.lock().expect("lock"), vec!["first", "second"]);
    }

    #[tokio::test]
    async fn recovers_from_malformed_json_and_empty_response() {
        let provider = replay_provider(vec![
            // Iteration 1: empty response -> triggers empty recovery
            vec![StreamEvent::Done {
                reason: FinishReason::Stop,
            }],
            // Iteration 2: malformed JSON tool args -> feeds error ToolResult back
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "bad_1".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: r#"{"path": "#.into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ],
            // Iteration 3: model fixes arguments and succeeds
            vec![
                StreamEvent::TextDelta {
                    text: "Recovered!".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoReadTool {
            delay: Duration::ZERO,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_concurrency: Arc::new(AtomicUsize::new(0)),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("recover please")];
        let outcome = agent
            .run_turn(
                "turn_rec",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed {
                ref final_text,
                iterations: 3,
                ..
            } if final_text == "Recovered!"
        ));

        drop(tx);
        let mut recovery_events = 0usize;
        while let Some(ev) = rx.recv().await {
            if matches!(ev, AgentEvent::RecoveryTriggered { .. }) {
                recovery_events += 1;
            }
        }
        assert_eq!(recovery_events, 2);
    }

    #[tokio::test]
    async fn hook_deny_and_steer_injection_work_end_to_end() {
        struct DenyWriteHook;

        #[async_trait]
        impl AgentHook for DenyWriteHook {
            fn name(&self) -> &str {
                "deny-write"
            }

            async fn on_event(&self, event: &HookEvent) -> HookDecision {
                if event.phase == HookPhase::BeforeToolUse
                    && event.tool_name.as_deref() == Some("write")
                {
                    HookDecision::Deny("read-only mode".into())
                } else {
                    HookDecision::PassThrough
                }
            }
        }

        let provider = replay_provider(vec![
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "w1".into(),
                    name: "write".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: r#"{"label":"blocked"}"#.into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ],
            vec![
                StreamEvent::TextDelta {
                    text: "Acknowledged denial and steer.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let write_log = Arc::new(Mutex::new(Vec::new()));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(WriteTool {
            log: Arc::clone(&write_log),
        }));

        let mut hooks = CompositeHook::new();
        hooks.push(Arc::new(DenyWriteHook));

        let steer = SteerQueue::new();
        steer.push("Also check tests please.");

        let agent = AgentLoop::new(provider, registry, hooks, LoopConfig::new("deepseek-chat"));
        let mut messages = vec![Message::user("try writing")];
        let outcome = agent
            .run_turn(
                "turn_hook",
                &mut messages,
                &steer,
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { iterations: 2, .. }
        ));
        assert!(write_log.lock().expect("lock").is_empty());
        assert!(steer.is_empty());
        // Verify tool denial feedback and steer message were both appended to history.
        assert!(messages.iter().any(|m| {
            m.content.iter().any(|b| {
                matches!(b, ContentBlock::ToolResult { is_error: true, content, .. } if content.contains("read-only mode"))
            })
        }));
        assert!(
            messages
                .iter()
                .any(|m| m.text_content() == "Also check tests please.")
        );
    }

    #[tokio::test]
    async fn cancellation_token_interrupts_turn_cleanly() {
        let provider = replay_provider(vec![vec![StreamEvent::TextDelta {
            text: "never reached".into(),
        }]]);

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        );

        let cancel = CancellationToken::new();
        cancel.cancel();

        let mut messages = vec![Message::user("cancel me")];
        let outcome = agent
            .run_turn(
                "turn_cancel",
                &mut messages,
                &SteerQueue::new(),
                None,
                cancel,
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Interrupted { iterations: 0, .. }
        ));
    }

    #[tokio::test]
    async fn context_governance_spills_oversized_tool_output_and_compacts_at_watermark_with_vcr() {
        use orangeagent_context::DeterministicFallbackSummarizer;

        struct HugeOutputTool;
        #[async_trait]
        impl Tool for HugeOutputTool {
            fn name(&self) -> &str {
                "huge_read"
            }

            fn description(&self) -> &str {
                "Emit oversized output"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                ToolOutput::ok("line\n".repeat(700))
            }
        }

        let provider = replay_provider(vec![
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_huge_1".into(),
                    name: "huge_read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: "{}".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ],
            vec![
                StreamEvent::TextDelta {
                    text: "Summarized and finished.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(HugeOutputTool));

        let spill_dir = std::env::temp_dir().join(format!("oa-core-spill-{}", std::process::id()));
        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 600,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig {
                max_inline_bytes: 512,
                max_inline_lines: 40,
                head_lines: 5,
                tail_lines: 5,
            },
            Arc::new(DeterministicFallbackSummarizer),
            Some(spill_dir.clone()),
        );

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov.clone());

        let mut messages = vec![
            Message::user("Step 1: inspect alpha.rs"),
            Message::assistant_text("Checked alpha.rs earlier. ".repeat(60)),
            Message::user("Step 2: inspect beta.rs"),
            Message::assistant_text("Checked beta.rs earlier. ".repeat(60)),
            Message::user("Step 3: inspect gamma.rs"),
            Message::assistant_text("Checked gamma.rs earlier. ".repeat(60)),
            Message::user("Step 4: run huge_read"),
        ];

        let outcome = agent
            .run_turn(
                "turn_gov",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert!(gov.take_last_compaction().is_some());
        let spilled = messages.iter().any(|m| {
            m.content.iter().any(|b| {
                matches!(b, ContentBlock::ToolResult { content, .. } if content.contains("Full output saved to"))
            })
        });
        assert!(spilled, "expected oversized tool output to spill to disk");
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[tokio::test]
    async fn read_tool_output_is_exempt_from_spill_to_prevent_loop() {
        use orangeagent_context::DeterministicFallbackSummarizer;

        struct ReadToolStub;
        #[async_trait]
        impl Tool for ReadToolStub {
            fn name(&self) -> &str {
                "read"
            }

            fn description(&self) -> &str {
                "Read oversized file content"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                ToolOutput::ok("line\n".repeat(7_000))
            }
        }

        let provider = replay_provider(vec![
            vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_read_1".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: "{}".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ],
            vec![
                StreamEvent::TextDelta {
                    text: "Read finished without re-spilling.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ReadToolStub));

        let spill_dir =
            std::env::temp_dir().join(format!("oa-core-read-exempt-{}", std::process::id()));
        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig {
                max_inline_bytes: 512,
                max_inline_lines: 40,
                head_lines: 5,
                tail_lines: 5,
            },
            Arc::new(DeterministicFallbackSummarizer),
            Some(spill_dir.clone()),
        );

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov);

        let mut messages = vec![Message::user("Read the spilled file")];
        let outcome = agent
            .run_turn(
                "turn_read_exempt",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        let read_result = messages
            .iter()
            .flat_map(|m| m.content.iter())
            .find_map(|b| match b {
                ContentBlock::ToolResult { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .expect("read tool result");
        assert!(
            !read_result.contains("Full output saved to"),
            "read output must not be spilled"
        );
        assert!(
            read_result.len() > 30_000,
            "expected full >30KB read output inline"
        );
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[tokio::test]
    async fn context_governance_force_compacts_and_retries_on_context_overflow() {
        use orangeagent_ai::VcrErrorKind;
        use orangeagent_context::DeterministicFallbackSummarizer;

        let interactions = vec![
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: Some(VcrErrorKind::ContextOverflow {
                    message: "maximum context length exceeded".into(),
                }),
                items: Vec::new(),
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: None,
                items: vec![
                    StreamEvent::TextDelta {
                        text: "Recovered after forced compaction.".into(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                ]
                .into_iter()
                .map(|event| VcrItem::Event { event })
                .collect(),
            },
        ];
        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            interactions,
            false,
        ));

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 1_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov.clone());

        let mut messages = Vec::new();
        for i in 1..=8 {
            messages.push(Message::user(format!("Turn {i}: inspect mod_{i}.rs")));
            messages.push(Message::assistant_text(format!("Reply {i} ").repeat(20)));
        }
        messages.push(Message::user("Final turn"));

        let outcome = agent
            .run_turn(
                "turn_overflow",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text.contains("Recovered")
        ));
        assert!(gov.take_last_compaction().is_some());
    }

    struct AlwaysFailEditTool;

    #[async_trait::async_trait]
    impl Tool for AlwaysFailEditTool {
        fn name(&self) -> &str {
            "edit"
        }

        fn description(&self) -> &str {
            "failing edit mock"
        }

        fn parameters_schema(&self) -> Value {
            json!({ "type": "object" })
        }

        fn concurrency_mode(&self) -> ConcurrencyMode {
            ConcurrencyMode::ExclusiveSequential
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
            ToolOutput::error("missing old_text")
        }
    }

    #[tokio::test]
    async fn consecutive_tool_failures_inject_circuit_breaker_guidance() {
        let mut turns = Vec::new();
        for idx in 1..=3 {
            turns.push(vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: format!("e{idx}"),
                    name: "edit".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: "{}".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ]);
        }
        turns.push(vec![
            StreamEvent::TextDelta {
                text: "Switched to read.".into(),
            },
            StreamEvent::Done {
                reason: FinishReason::Stop,
            },
        ]);

        let provider = replay_provider(turns);
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(AlwaysFailEditTool));
        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("mock-model"),
        );

        let mut messages = vec![Message::user("fix file")];
        let outcome = agent
            .run_turn(
                "turn_cb",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert!(messages.iter().any(|m| {
            m.role == orangeagent_ai::Role::User
                && m.text_content()
                    .contains("Tool circuit breaker: `edit` failed 3 consecutive times")
        }));
    }

    #[tokio::test]
    async fn stop_hook_active_prevents_infinite_self_correction_loop() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct AlwaysDenyStopHook {
            calls: AtomicUsize,
        }

        #[async_trait]
        impl AgentHook for AlwaysDenyStopHook {
            fn name(&self) -> &str {
                "always-deny-stop"
            }

            async fn on_event(&self, event: &HookEvent) -> HookDecision {
                if event.phase == HookPhase::AfterTurn {
                    self.calls.fetch_add(1, Ordering::SeqCst);
                    HookDecision::Deny("checks still failing".into())
                } else {
                    HookDecision::PassThrough
                }
            }
        }

        let stop_hook = Arc::new(AlwaysDenyStopHook {
            calls: AtomicUsize::new(0),
        });
        let mut hooks = CompositeHook::new();
        hooks.push(stop_hook.clone());

        let provider = replay_provider(vec![
            vec![
                StreamEvent::TextDelta {
                    text: "First attempt.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
            vec![
                StreamEvent::TextDelta {
                    text: "Second attempt after stop hook.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ],
        ]);

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            hooks,
            LoopConfig::new("mock-model"),
        );

        let mut messages = vec![Message::user("finish task")];
        let outcome = agent
            .run_turn(
                "turn_stop_lock",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed {
                ref final_text,
                iterations: 2,
                ..
            } if final_text == "Second attempt after stop hook."
        ));
        assert_eq!(
            stop_hook.calls.load(Ordering::SeqCst),
            1,
            "Stop hook must fire at most once per turn when stopHookActive is set"
        );
    }

    #[tokio::test]
    async fn post_tool_use_prevent_continuation_gracefully_stops_turn() {
        struct EchoTool;
        #[async_trait]
        impl Tool for EchoTool {
            fn name(&self) -> &str {
                "echo"
            }

            fn description(&self) -> &str {
                "Echo"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                ToolOutput::ok("done")
            }
        }

        struct PreventContinuationHook;
        #[async_trait]
        impl AgentHook for PreventContinuationHook {
            fn name(&self) -> &str {
                "prevent-continuation"
            }

            async fn on_event(&self, event: &HookEvent) -> HookDecision {
                if event.phase == HookPhase::AfterToolUse {
                    HookDecision::ShortCircuit("post-tool hook requested stop".into())
                } else {
                    HookDecision::PassThrough
                }
            }
        }

        let mut hooks = CompositeHook::new();
        hooks.push(Arc::new(PreventContinuationHook));

        let provider = replay_provider(vec![vec![
            StreamEvent::ToolCallStart {
                index: 0,
                id: "call_echo_1".into(),
                name: "echo".into(),
            },
            StreamEvent::ToolCallArgsDelta {
                index: 0,
                json_fragment: "{}".into(),
            },
            StreamEvent::Done {
                reason: FinishReason::ToolCalls,
            },
        ]]);

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoTool));
        let agent = AgentLoop::new(provider, registry, hooks, LoopConfig::new("mock-model"));

        let mut messages = vec![Message::user("run echo")];
        let outcome = agent
            .run_turn(
                "turn_prevent",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Interrupted { ref reason, .. } if reason == "post-tool hook requested stop"
        ));
    }

    type ScriptedStream = Result<Vec<Result<StreamEvent, AiError>>, AiError>;

    struct RecordingScriptedProvider {
        family: ProviderFamily,
        requests: Mutex<Vec<ProviderRequest>>,
        responses: Mutex<VecDeque<ScriptedStream>>,
    }

    impl RecordingScriptedProvider {
        fn new(family: ProviderFamily, responses: Vec<ScriptedStream>) -> Self {
            Self {
                family,
                requests: Mutex::new(Vec::new()),
                responses: Mutex::new(responses.into()),
            }
        }

        fn recorded_requests(&self) -> Vec<ProviderRequest> {
            self.requests.lock().expect("requests lock").clone()
        }
    }

    #[async_trait]
    impl LlmProvider for RecordingScriptedProvider {
        fn family(&self) -> ProviderFamily {
            self.family
        }

        async fn stream(
            &self,
            req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<orangeagent_ai::EventStream, AiError> {
            self.requests.lock().expect("requests lock").push(req);
            let next = self
                .responses
                .lock()
                .expect("responses lock")
                .pop_front()
                .expect("scripted provider exhausted");
            match next {
                Ok(items) => Ok(orangeagent_ai::stream_from_events(items, cancel)),
                Err(err) => Err(err),
            }
        }
    }

    fn fast_recovery_config() -> RecoveryConfig {
        RecoveryConfig {
            initial_backoff_ms: 5,
            max_backoff_ms: 20,
            jitter_ratio_pct: 0,
            ..RecoveryConfig::default()
        }
    }

    #[tokio::test]
    async fn step30_retries_429_and_network_with_backoff() {
        use orangeagent_ai::VcrErrorKind;

        let interactions = vec![
            VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: Some(VcrErrorKind::RateLimited {
                    retry_after_ms: Some(15),
                    message: "429 slow down".into(),
                }),
                items: Vec::new(),
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: Some(VcrErrorKind::Network {
                    message: "connection reset".into(),
                }),
                items: Vec::new(),
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "Recovered after transient faults.".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            },
        ];

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            interactions,
            false,
        ));
        let cfg = LoopConfig::new("claude-sonnet-4-6").with_recovery(fast_recovery_config());
        let agent = AgentLoop::new(provider, ToolRegistry::new(), CompositeHook::new(), cfg);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("hi")];
        let outcome = agent
            .run_turn(
                "turn_retry_ok",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        drop(tx);

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Recovered after transient faults."
        ));

        let mut recoveries = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::RecoveryTriggered { attempt, reason } = ev {
                recoveries.push((attempt, reason));
            }
        }
        assert_eq!(recoveries.len(), 2);
        assert_eq!(recoveries[0].0, 1);
        assert!(recoveries[0].1.contains("15ms"));
        assert_eq!(recoveries[1].0, 2);
    }

    #[tokio::test]
    async fn step30_aborts_retry_backoff_immediately_on_cancellation() {
        use orangeagent_ai::VcrErrorKind;

        let slow_cancel_provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            vec![VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: Some(VcrErrorKind::RateLimited {
                    retry_after_ms: Some(10_000),
                    message: "long rate limit".into(),
                }),
                items: Vec::new(),
            }],
            false,
        ));
        let cancel_agent = AgentLoop::new(
            slow_cancel_provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("claude-sonnet-4-6"),
        );
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            cancel_trigger.cancel();
        });

        let start = std::time::Instant::now();
        let mut msgs_cancel = vec![Message::user("cancel during sleep")];
        let interrupted = cancel_agent
            .run_turn(
                "turn_retry_cancel",
                &mut msgs_cancel,
                &SteerQueue::new(),
                None,
                cancel,
            )
            .await;
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(matches!(interrupted, TurnOutcome::Interrupted { .. }));
    }

    fn overloaded_529_error() -> ScriptedStream {
        Err(AiError::Http {
            status: 529,
            message: "overloaded_error".into(),
            retry_after_ms: None,
        })
    }

    #[tokio::test]
    async fn step30_switches_to_fallback_after_three_529s() {
        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Handled by fallback.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let cfg = LoopConfig::new("claude-sonnet-4-6")
            .with_fallback_model("deepseek-chat")
            .with_recovery(fast_recovery_config());
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("hello")];
        let outcome = agent
            .run_turn(
                "turn_529_fallback",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        drop(tx);

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Handled by fallback."
        ));

        let models: Vec<String> = provider
            .recorded_requests()
            .into_iter()
            .map(|r| r.model)
            .collect();
        assert_eq!(
            models,
            vec![
                "claude-sonnet-4-6",
                "claude-sonnet-4-6",
                "claude-sonnet-4-6",
                "deepseek-chat",
            ]
        );

        let mut switched_notice = false;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::RecoveryTriggered { reason, .. } = ev
                && reason.contains("switched model from `claude-sonnet-4-6` to `deepseek-chat`")
            {
                switched_notice = true;
            }
        }
        assert!(
            switched_notice,
            "expected user notification on 529 fallback switch"
        );
    }

    #[tokio::test]
    async fn step30_caps_fallback_529_without_infinite_loop() {
        let profile = orangeagent_ai::RoleModelProfile {
            main: orangeagent_ai::ModelTarget::new(ProviderFamily::Anthropic, "claude-sonnet-4-6"),
            explore_subagent: None,
            compactor: None,
            fallbacks: vec![orangeagent_ai::ModelTarget::new(
                ProviderFamily::OpenAiChat,
                "deepseek-chat",
            )],
        };
        let failing_primary = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
            ],
        ));
        let failing_fallback = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
            ],
        ));
        let mut bounded_recovery = fast_recovery_config();
        bounded_recovery.max_transient_retries = 3;
        let bounded_agent = AgentLoop::new(
            Arc::clone(&failing_primary) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("claude-sonnet-4-6")
                .with_model_profile(profile)
                .with_recovery(bounded_recovery),
        )
        .with_fallback_provider(Arc::clone(&failing_fallback) as Arc<dyn LlmProvider>);

        let mut msgs_fail = vec![Message::user("both 529")];
        let failed = bounded_agent
            .run_turn(
                "turn_529_exhausted",
                &mut msgs_fail,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(failed, TurnOutcome::Failed { .. }));
        assert_eq!(failing_primary.recorded_requests().len(), 3);
        assert_eq!(failing_fallback.recorded_requests().len(), 4);
    }

    #[tokio::test]
    async fn step31_max_tokens_silent_escalation_recovers_without_polluting_history() {
        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Partial 8K output".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Length,
                    }),
                ]),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Complete 64K answer.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let mut cfg = LoopConfig::new("claude-sonnet-4-6");
        cfg.max_tokens = Some(8_192);
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("write detailed plan")];
        let outcome = agent
            .run_turn(
                "turn_max_tokens_stage1",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        drop(tx);

        assert!(matches!(
            outcome,
            TurnOutcome::Completed {
                ref final_text,
                iterations: 1,
                ..
            } if final_text == "Complete 64K answer."
        ));

        let reqs = provider.recorded_requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].max_tokens, Some(8_192));
        assert_eq!(reqs[1].max_tokens, Some(65_536));
        assert_eq!(
            reqs[1].messages.len(),
            1,
            "must not pollute history on Stage-1 retry"
        );
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].text_content(), "Complete 64K answer.");

        while let Some(ev) = rx.recv().await {
            assert!(
                !matches!(ev, AgentEvent::RecoveryTriggered { .. }),
                "silent Stage-1 escalation must not emit warning event: {ev:?}"
            );
            assert!(!matches!(
                ev,
                AgentEvent::TurnFinished {
                    outcome: TurnOutcome::Failed { .. }
                }
            ));
        }
    }

    #[tokio::test]
    async fn step31_max_tokens_bounded_continuation_caps_at_3() {
        // 1 initial 64K call + 3 bounded continuations, all truncated => exits cleanly on attempt 4.
        let truncated_interactions: Vec<VcrInteraction> = (0..4)
            .map(|idx| VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: format!("chunk-{idx} "),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Length,
                        },
                    },
                ],
            })
            .collect();

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            truncated_interactions,
            false,
        ));
        let mut cfg = LoopConfig::new("claude-sonnet-4-6");
        cfg.max_tokens = Some(65_536);
        let agent = AgentLoop::new(provider, ToolRegistry::new(), CompositeHook::new(), cfg);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("endless output")];
        let outcome = agent
            .run_turn(
                "turn_max_tokens_cap",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        drop(tx);

        assert!(matches!(
            outcome,
            TurnOutcome::Failed {
                ref error,
                iterations: 4,
                ..
            } if error.contains("exceeded max_tokens continuation budget (3)")
        ));

        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        assert!(
            !events
                .iter()
                .any(|ev| matches!(ev, AgentEvent::RecoveryTriggered { .. })),
            "recoverable MaxTokens continuations must not flash recovery warning events"
        );
        let failed_events = events
            .iter()
            .filter(|ev| {
                matches!(
                    ev,
                    AgentEvent::TurnFinished {
                        outcome: TurnOutcome::Failed { .. }
                    }
                )
            })
            .count();
        assert_eq!(
            failed_events, 1,
            "only terminal TurnFinished(Failed) may be emitted"
        );
    }

    #[tokio::test]
    async fn step31_holds_back_recoverable_stream_context_overflow() {
        use orangeagent_ai::VcrErrorKind;
        use orangeagent_context::DeterministicFallbackSummarizer;

        let overflow_stream_provider: Arc<dyn LlmProvider> =
            Arc::new(VcrProvider::from_interactions(
                ProviderFamily::OpenAiChat,
                vec![
                    VcrInteraction {
                        request_hash: "any".into(),
                        model: "deepseek-chat".into(),
                        initial_error: None,
                        items: vec![
                            VcrItem::Event {
                                event: StreamEvent::TextDelta {
                                    text: "partial".into(),
                                },
                            },
                            VcrItem::Error {
                                error: VcrErrorKind::ContextOverflow {
                                    message: "mid-stream prompt too long".into(),
                                },
                            },
                        ],
                    },
                    VcrInteraction {
                        request_hash: "any".into(),
                        model: "deepseek-chat".into(),
                        initial_error: None,
                        items: vec![
                            VcrItem::Event {
                                event: StreamEvent::TextDelta {
                                    text: "Recovered cleanly.".into(),
                                },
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

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 1_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );
        let overflow_agent = AgentLoop::new(
            overflow_stream_provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut msgs = Vec::new();
        for i in 1..=8 {
            msgs.push(Message::user(format!("Turn {i}: read module_{i}.rs")));
            msgs.push(Message::assistant_text(format!("Reply {i} ").repeat(20)));
        }
        msgs.push(Message::user("Continue"));
        let outcome = overflow_agent
            .run_turn(
                "turn_stream_overflow_holdback",
                &mut msgs,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        drop(tx);

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Recovered cleanly."
        ));
        while let Some(ev) = rx.recv().await {
            assert!(!matches!(
                ev,
                AgentEvent::TurnFinished {
                    outcome: TurnOutcome::Failed { .. }
                }
            ));
        }
    }

    fn cross_fallback_primary_responses() -> Vec<ScriptedStream> {
        let to_stream = |events: Vec<StreamEvent>| -> ScriptedStream {
            Ok(events.into_iter().map(Ok).collect())
        };
        vec![
            to_stream(vec![
                StreamEvent::TextDelta {
                    text: "Truncated".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Length,
                },
            ]),
            to_stream(vec![
                StreamEvent::ThinkingDelta {
                    text: "anthropic thought".into(),
                },
                StreamEvent::ThinkingSignature {
                    signature: "anthropic_sig_xyz".into(),
                },
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_1".into(),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: r#"{"path":"a.rs"}"#.into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ]),
            overloaded_529_error(),
            overloaded_529_error(),
            overloaded_529_error(),
        ]
    }

    #[tokio::test]
    async fn step30_cross_provider_fallback_sanitizes_thinking_and_clamps_max_tokens() {
        let profile = orangeagent_ai::RoleModelProfile {
            main: orangeagent_ai::ModelTarget::new(ProviderFamily::Anthropic, "claude-sonnet-4-6"),
            explore_subagent: None,
            compactor: None,
            fallbacks: vec![
                orangeagent_ai::ModelTarget::new(ProviderFamily::OpenAiChat, "deepseek-chat")
                    .with_max_tokens(16_384),
            ],
        };

        let primary = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            cross_fallback_primary_responses(),
        ));
        let fallback = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![Ok(vec![
                Ok(StreamEvent::TextDelta {
                    text: "Cross-provider ok.".into(),
                }),
                Ok(StreamEvent::Done {
                    reason: FinishReason::Stop,
                }),
            ])],
        ));

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoReadTool {
            delay: Duration::ZERO,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_concurrency: Arc::new(AtomicUsize::new(0)),
        }));
        let mut cfg = LoopConfig::new("claude-sonnet-4-6")
            .with_model_profile(profile)
            .with_recovery(fast_recovery_config());
        cfg.max_tokens = Some(8_192);
        let agent = AgentLoop::new(
            Arc::clone(&primary) as Arc<dyn LlmProvider>,
            registry,
            CompositeHook::new(),
            cfg,
        )
        .with_fallback_provider(Arc::clone(&fallback) as Arc<dyn LlmProvider>);

        let mut messages = vec![Message::user("inspect a.rs")];
        let outcome = agent
            .run_turn(
                "turn_cross_fallback",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Cross-provider ok."
        ));

        let fb_reqs = fallback.recorded_requests();
        assert_eq!(fb_reqs.len(), 1);
        assert_eq!(fb_reqs[0].model, "deepseek-chat");
        assert_eq!(fb_reqs[0].max_tokens, Some(16_384));
        let has_foreign_sig = fb_reqs[0].messages.iter().any(|msg| {
            msg.content.iter().any(|block| {
                matches!(
                    block,
                    ContentBlock::Thinking {
                        signature: Some(_),
                        ..
                    }
                )
            })
        });
        assert!(
            !has_foreign_sig,
            "cross-provider fallback must strip Anthropic thinking signature"
        );
    }

    #[tokio::test]
    async fn same_family_fallback_target_provider_overrides_primary_provider() {
        let mut profile =
            RoleModelProfile::single(ModelTarget::new(ProviderFamily::OpenAiChat, "gpt-4o"));
        profile.fallbacks = vec![ModelTarget::new(
            ProviderFamily::OpenAiChat,
            "deepseek-chat",
        )];

        let primary = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
            ],
        ));
        let custom_same_family_fb = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![Ok(vec![
                Ok(StreamEvent::TextDelta {
                    text: "Same-family custom endpoint ok.".into(),
                }),
                Ok(StreamEvent::Done {
                    reason: FinishReason::Stop,
                }),
            ])],
        ));

        let cfg = LoopConfig::new("gpt-4o")
            .with_model_profile(profile)
            .with_recovery(fast_recovery_config());
        let agent = AgentLoop::new(
            Arc::clone(&primary) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        )
        .with_fallback_target_provider(
            "deepseek-chat",
            Arc::clone(&custom_same_family_fb) as Arc<dyn LlmProvider>,
        );

        let mut messages = vec![Message::user("fallback test")];
        let outcome = agent
            .run_turn(
                "turn_same_family_fb",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Same-family custom endpoint ok."
        ));
        assert_eq!(primary.recorded_requests().len(), 3);
        let fb_reqs = custom_same_family_fb.recorded_requests();
        assert_eq!(fb_reqs.len(), 1);
        assert_eq!(fb_reqs[0].model, "deepseek-chat");
    }

    #[tokio::test]
    async fn step30_interleaved_429_resets_consecutive_529_counter() {
        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                Err(AiError::RateLimited {
                    retry_after_ms: Some(1),
                    message: "429".into(),
                }),
                overloaded_529_error(),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Stayed on primary.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let cfg = LoopConfig::new("claude-sonnet-4-6")
            .with_fallback_model("deepseek-chat")
            .with_recovery(fast_recovery_config());
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        );

        let mut messages = vec![Message::user("test counter reset")];
        let outcome = agent
            .run_turn(
                "turn_interleaved_529",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Stayed on primary."
        ));
        assert!(
            provider
                .recorded_requests()
                .iter()
                .all(|req| req.model == "claude-sonnet-4-6"),
            "non-consecutive 529s must not trigger fallback switch"
        );
    }

    #[tokio::test]
    async fn step31_max_tokens_truncated_tool_call_continues_without_malformed_warning() {
        let interactions = vec![
            VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::ToolCallStart {
                            index: 0,
                            id: "call_cut".into(),
                            name: "read".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: "{\"path\":\"trun".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Length,
                        },
                    },
                ],
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "claude-sonnet-4-6".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "Completed after truncated tool call.".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            },
        ];

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::Anthropic,
            interactions,
            false,
        ));
        let mut cfg = LoopConfig::new("claude-sonnet-4-6");
        cfg.max_tokens = Some(65_536);
        let agent = AgentLoop::new(provider, ToolRegistry::new(), CompositeHook::new(), cfg);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut messages = vec![Message::user("write big file")];
        let outcome = agent
            .run_turn(
                "turn_truncated_tool_call",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        drop(tx);

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. }
                if final_text == "Completed after truncated tool call."
        ));
        while let Some(ev) = rx.recv().await {
            assert!(
                !matches!(ev, AgentEvent::RecoveryTriggered { .. }),
                "truncated tool call on MaxTokens must not emit malformed JSON warning: {ev:?}"
            );
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step33_turn_tool_budget_spills_ten_parallel_25kb_outputs() {
        struct Parallel25KbTool;

        #[async_trait]
        impl Tool for Parallel25KbTool {
            fn name(&self) -> &'static str {
                "big_probe"
            }

            fn description(&self) -> &'static str {
                "Returns 25KB output"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }

            async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
                let idx = args.get("idx").and_then(Value::as_u64).unwrap_or(0);
                ToolOutput::ok(format!("probe-{idx}: {}", "k".repeat(25 * 1024)))
            }
        }

        let mut iter1_items = Vec::new();
        for i in 1..=10 {
            iter1_items.push(VcrItem::Event {
                event: StreamEvent::ToolCallStart {
                    index: i - 1,
                    id: format!("p_{i}"),
                    name: "big_probe".into(),
                },
            });
            iter1_items.push(VcrItem::Event {
                event: StreamEvent::ToolCallArgsDelta {
                    index: i - 1,
                    json_fragment: json!({ "idx": i }).to_string(),
                },
            });
        }
        iter1_items.push(VcrItem::Event {
            event: StreamEvent::Done {
                reason: FinishReason::ToolCalls,
            },
        });

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: iter1_items,
                },
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta {
                                text: "All 10 probes done.".into(),
                            },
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

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(Parallel25KbTool));

        let spill_dir =
            std::env::temp_dir().join(format!("oa-step33-budget-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&spill_dir);
        let gov = ContextGovernance::new(
            CompactionConfig::default(),
            SpillConfig::default(),
            Arc::new(orangeagent_context::DeterministicFallbackSummarizer),
            Some(spill_dir.clone()),
        );
        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("gpt-4o"),
        )
        .with_context_governance(gov);

        let mut messages = vec![Message::user("run 10 probes")];
        let outcome = agent
            .run_turn(
                "turn_budget_10x25",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));

        let tool_bytes: usize = messages
            .iter()
            .filter(|m| m.role == orangeagent_ai::Role::Tool)
            .flat_map(|m| m.content.iter())
            .map(|b| match b {
                ContentBlock::ToolResult { content, .. } => content.len(),
                _ => 0,
            })
            .sum();
        assert!(
            tool_bytes > 0 && tool_bytes <= orangeagent_context::DEFAULT_TURN_TOOL_BUDGET_BYTES,
            "total tool result bytes {tool_bytes} must be > 0 and <= 200KB turn budget"
        );
        let spilled_files = std::fs::read_dir(spill_dir.join("turn_budget_10x25"))
            .expect("spill dir created")
            .count();
        assert!(
            spilled_files >= 3,
            "expected >=3 largest outputs spilled to disk, got {spilled_files}"
        );
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[tokio::test]
    async fn step33_ptl_overflow_falls_back_to_head_truncation_when_compaction_unavailable() {
        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: Some(orangeagent_ai::VcrErrorKind::ContextOverflow {
                        message: "prompt is too long".into(),
                    }),
                    items: vec![],
                },
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta {
                                text: "Recovered via PTL head truncation.".into(),
                            },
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

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("gpt-4o"),
        );

        let mut messages = vec![
            Message::user("round 1"),
            Message {
                role: orangeagent_ai::Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "c1".into(),
                    name: "read".into(),
                    arguments: json!({ "path": "a.rs" }),
                }],
            },
            Message::tool_result("c1", "a".repeat(500), false),
            Message::user("round 2: final question"),
        ];

        let outcome = agent
            .run_turn(
                "turn_ptl_head_drop",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. }
                if final_text == "Recovered via PTL head truncation."
        ));
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step33_compaction_trigger_forces_compaction_before_next_model_turn() {
        struct TriggerCompactTool {
            trigger: CompactionTrigger,
        }

        #[async_trait]
        impl Tool for TriggerCompactTool {
            fn name(&self) -> &'static str {
                "compact"
            }

            fn description(&self) -> &'static str {
                "Compact history"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                self.trigger.request(CompactionRequest {
                    mode: CompactionRequestMode::Full,
                    reason: Some("phase 1 complete".into()),
                    prune_call_ids: Vec::new(),
                });
                ToolOutput::ok("Compaction scheduled.")
            }
        }

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "cmp_1".into(),
                                name: "compact".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: "{}".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta {
                                text: "Continued after compact.".into(),
                            },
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

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 200_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(orangeagent_context::DeterministicFallbackSummarizer),
            None,
        );
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(TriggerCompactTool {
            trigger: gov.compaction_trigger(),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("gpt-4o"),
        )
        .with_context_governance(gov.clone());

        let mut messages = vec![
            Message::user("old goal"),
            Message {
                role: orangeagent_ai::Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "old_1".into(),
                    name: "read".into(),
                    arguments: json!({ "path": "old.rs" }),
                }],
            },
            Message::tool_result("old_1", "old file content", false),
            Message::user("now compact"),
        ];

        let outcome = agent
            .run_turn(
                "turn_compact_tool",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert!(gov.take_last_compaction().is_some());
        assert!(
            messages
                .iter()
                .any(|m| m.text_content().contains("[Compaction Summary]")),
            "expected [Compaction Summary] after compact tool call"
        );
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step34_partition_uses_is_concurrency_safe_for_arg_level_parallelism() {
        struct ArgBashLikeTool {
            in_flight: Arc<AtomicUsize>,
            max_parallel: Arc<AtomicUsize>,
            log: Arc<Mutex<Vec<String>>>,
        }

        #[async_trait]
        impl Tool for ArgBashLikeTool {
            fn name(&self) -> &str {
                "bash"
            }

            fn description(&self) -> &str {
                "arg-level bash mock"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ExclusiveSequential
            }

            fn is_concurrency_safe(&self, args: &Value) -> bool {
                matches!(
                    args.get("command").and_then(Value::as_str),
                    Some("git status" | "ls")
                )
            }

            async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
                let cmd = args
                    .get("command")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_parallel.fetch_max(active, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(60)).await;
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                self.log.lock().expect("lock").push(cmd.clone());
                ToolOutput::ok(format!("ran {cmd}"))
            }
        }

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_parallel = Arc::new(AtomicUsize::new(0));
        let log = Arc::new(Mutex::new(Vec::new()));

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ArgBashLikeTool {
            in_flight: Arc::clone(&in_flight),
            max_parallel: Arc::clone(&max_parallel),
            log: Arc::clone(&log),
        }));

        let calls = vec![
            PreparedToolCall {
                id: "c1".into(),
                name: "bash".into(),
                arguments: json!({ "command": "git status" }),
                malformed_error: None,
            },
            PreparedToolCall {
                id: "c2".into(),
                name: "bash".into(),
                arguments: json!({ "command": "ls" }),
                malformed_error: None,
            },
            PreparedToolCall {
                id: "c3".into(),
                name: "bash".into(),
                arguments: json!({ "command": "cargo build" }),
                malformed_error: None,
            },
            PreparedToolCall {
                id: "c4".into(),
                name: "bash".into(),
                arguments: json!({ "command": "git status" }),
                malformed_error: None,
            },
        ];

        let batches = partition_tool_batches(calls, &registry);
        assert_eq!(
            batches.len(),
            3,
            "expected [Parallel(2), Sequential, Parallel(1)]"
        );
        assert!(matches!(&batches[0], ToolBatch::Parallel(g) if g.len() == 2));
        assert!(matches!(&batches[1], ToolBatch::Sequential(c) if c.id == "c3"));
        assert!(matches!(&batches[2], ToolBatch::Parallel(g) if g.len() == 1));

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "b1".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: json!({ "command": "git status" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 1,
                                id: "b2".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 1,
                                json_fragment: json!({ "command": "ls" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 2,
                                id: "b3".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 2,
                                json_fragment: json!({ "command": "cargo build" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta {
                                text: "done".into(),
                            },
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

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("gpt-4o"),
        );
        let mut messages = vec![Message::user("check status and build")];
        let outcome = agent
            .run_turn(
                "turn_step34",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert_eq!(
            max_parallel.load(Ordering::SeqCst),
            2,
            "git status + ls must execute concurrently"
        );
        let recorded = log.lock().expect("lock").clone();
        assert_eq!(recorded.len(), 3);
        assert_eq!(
            recorded[2], "cargo build",
            "sequential mutation must run only after parallel group completes"
        );
    }

    type TimedStreamBatch = Vec<(Duration, Result<StreamEvent, AiError>)>;

    struct TimedSlowStreamProvider {
        responses: Mutex<VecDeque<TimedStreamBatch>>,
        on_first_done: Option<Arc<std::sync::atomic::AtomicBool>>,
    }

    impl TimedSlowStreamProvider {
        fn new(responses: Vec<TimedStreamBatch>) -> Self {
            Self {
                responses: Mutex::new(responses.into()),
                on_first_done: None,
            }
        }

        fn with_done_flag(mut self, flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
            self.on_first_done = Some(flag);
            self
        }
    }

    #[async_trait]
    impl LlmProvider for TimedSlowStreamProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::Anthropic
        }

        async fn stream(
            &self,
            _req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<orangeagent_ai::EventStream, AiError> {
            let items = self
                .responses
                .lock()
                .expect("responses lock")
                .pop_front()
                .expect("timed stream provider exhausted");
            let done_flag = self.on_first_done.clone();
            let stream = futures::stream::unfold(
                (VecDeque::from(items), cancel, false, done_flag),
                |(mut queue, cancel, ended, done_flag)| async move {
                    if ended {
                        return None;
                    }
                    if cancel.is_cancelled() {
                        return Some((Err(AiError::Cancelled), (queue, cancel, true, done_flag)));
                    }
                    let (delay, item) = queue.pop_front()?;
                    if !delay.is_zero() {
                        tokio::select! {
                            biased;
                            () = cancel.cancelled() => {
                                return Some((Err(AiError::Cancelled), (queue, cancel, true, done_flag)));
                            }
                            () = tokio::time::sleep(delay) => {}
                        }
                    }
                    if matches!(item, Ok(StreamEvent::Done { .. }))
                        && let Some(flag) = &done_flag
                    {
                        flag.store(true, Ordering::SeqCst);
                    }
                    Some((item, (queue, cancel, false, done_flag)))
                },
            );
            Ok(Box::pin(stream))
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step35_streaming_executor_overlaps_slow_stream_with_slow_readonly_tools() {
        struct SlowReadTool {
            started_before_stream_done: Arc<AtomicUsize>,
            stream_done: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl Tool for SlowReadTool {
            fn name(&self) -> &str {
                "slow_read"
            }

            fn description(&self) -> &str {
                "slow read tool"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }

            async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
                if !self.stream_done.load(Ordering::SeqCst) {
                    self.started_before_stream_done
                        .fetch_add(1, Ordering::SeqCst);
                }
                let delay_ms = args.get("ms").and_then(Value::as_u64).unwrap_or(100);
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                let id = args.get("id").and_then(Value::as_u64).unwrap_or(0);
                ToolOutput::ok(format!("result-{id}"))
            }
        }

        let stream_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started_before_done = Arc::new(AtomicUsize::new(0));

        // Stream emits two slow read calls separated by 180ms SSE generation delays:
        // - call 0 (`180ms` execution) starts as soon as its args finish at t=0ms
        // - call 1 (`40ms` execution, finishes BEFORE call 0!) starts at t=180ms
        // - `Done` arrives after another 180ms (t=360ms).
        // Serial (stream 360ms + tool0 180ms + tool1 40ms) = 580ms;
        // Post-stream join_all (360ms + 180ms) = 540ms;
        // StreamingToolExecutor overlap completes in ~400ms (since call 0 finished at t=180ms
        // and call 1 finished at t=220ms before Done at t=360ms!).
        let provider: Arc<dyn LlmProvider> = Arc::new(
            TimedSlowStreamProvider::new(vec![
                vec![
                    (
                        Duration::ZERO,
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "c0".into(),
                            name: "slow_read".into(),
                        }),
                    ),
                    (
                        Duration::ZERO,
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: json!({ "id": 0, "ms": 180 }).to_string(),
                        }),
                    ),
                    (
                        Duration::from_millis(180),
                        Ok(StreamEvent::ToolCallStart {
                            index: 1,
                            id: "c1".into(),
                            name: "slow_read".into(),
                        }),
                    ),
                    (
                        Duration::ZERO,
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 1,
                            json_fragment: json!({ "id": 1, "ms": 40 }).to_string(),
                        }),
                    ),
                    (
                        Duration::from_millis(180),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::ToolCalls,
                        }),
                    ),
                ],
                vec![
                    (
                        Duration::ZERO,
                        Ok(StreamEvent::TextDelta {
                            text: "all done".into(),
                        }),
                    ),
                    (
                        Duration::ZERO,
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ),
                ],
            ])
            .with_done_flag(Arc::clone(&stream_done)),
        );

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(SlowReadTool {
            started_before_stream_done: Arc::clone(&started_before_done),
            stream_done: Arc::clone(&stream_done),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("claude-sonnet-4-6"),
        );

        let start = Instant::now();
        let mut messages = vec![Message::user("run two slow reads")];
        let outcome = agent
            .run_turn(
                "turn_step35_overlap",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        let elapsed = start.elapsed();

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert_eq!(
            started_before_done.load(Ordering::SeqCst),
            2,
            "both concurrency-safe tool calls must start mid-stream before Done"
        );
        assert!(
            elapsed < Duration::from_millis(450),
            "expected streaming overlap (<450ms vs 540ms post-stream / 580ms serial), got {elapsed:?}"
        );

        // Results must stay in exact original [c0, c1] order despite c1 finishing faster than c0.
        let tool_results: Vec<(String, String)> = messages
            .iter()
            .filter(|m| m.role == orangeagent_ai::Role::Tool)
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => Some((tool_call_id.clone(), content.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            tool_results,
            vec![
                ("c0".to_string(), "result-0".to_string()),
                ("c1".to_string(), "result-1".to_string()),
            ]
        );
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step35_streaming_executor_aborts_inflight_tasks_on_midstream_cancel_with_zero_orphans()
    {
        struct TrackedSlowTool {
            started: Arc<AtomicUsize>,
            in_flight: Arc<AtomicUsize>,
            cleaned_up: Arc<AtomicUsize>,
        }

        struct Guard {
            in_flight: Arc<AtomicUsize>,
            cleaned_up: Arc<AtomicUsize>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                self.cleaned_up.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[async_trait]
        impl Tool for TrackedSlowTool {
            fn name(&self) -> &str {
                "tracked_slow"
            }

            fn description(&self) -> &str {
                "tracked slow tool"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }

            async fn execute(&self, _args: Value, ctx: &ToolContext) -> ToolOutput {
                self.started.fetch_add(1, Ordering::SeqCst);
                self.in_flight.fetch_add(1, Ordering::SeqCst);
                let _guard = Guard {
                    in_flight: Arc::clone(&self.in_flight),
                    cleaned_up: Arc::clone(&self.cleaned_up),
                };
                tokio::select! {
                    () = ctx.cancel.cancelled() => ToolOutput::error("cancelled"),
                    () = tokio::time::sleep(Duration::from_secs(5)) => ToolOutput::ok("finished"),
                }
            }
        }

        let started = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let cleaned_up = Arc::new(AtomicUsize::new(0));

        let provider: Arc<dyn LlmProvider> = Arc::new(TimedSlowStreamProvider::new(vec![vec![
            (
                Duration::ZERO,
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: "c_cancel".into(),
                    name: "tracked_slow".into(),
                }),
            ),
            (
                Duration::ZERO,
                Ok(StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: json!({ "k": 1 }).to_string(),
                }),
            ),
            (
                Duration::from_secs(5),
                Ok(StreamEvent::Done {
                    reason: FinishReason::Stop,
                }),
            ),
        ]]));

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(TrackedSlowTool {
            started: Arc::clone(&started),
            in_flight: Arc::clone(&in_flight),
            cleaned_up: Arc::clone(&cleaned_up),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("claude-sonnet-4-6"),
        );

        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let started_probe = Arc::clone(&started);
        tokio::spawn(async move {
            for _ in 0..50 {
                if started_probe.load(Ordering::SeqCst) > 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            cancel_trigger.cancel();
        });

        let start = Instant::now();
        let mut messages = vec![Message::user("cancel mid stream")];
        let outcome = agent
            .run_turn(
                "turn_step35_cancel",
                &mut messages,
                &SteerQueue::new(),
                None,
                cancel,
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Interrupted { .. }));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(
            started.load(Ordering::SeqCst),
            1,
            "tool must have started mid-stream"
        );
        assert_eq!(
            in_flight.load(Ordering::SeqCst),
            0,
            "no leaked in-flight task"
        );
        assert_eq!(
            cleaned_up.load(Ordering::SeqCst),
            1,
            "aborted task must clean up"
        );
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(()),
            "must leave zero orphaned or unanswered tool_call_id"
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines, clippy::items_after_statements)]
    async fn step35_streaming_executor_respects_sequential_barrier_and_error_retry_cleanup() {
        // Part A: barrier `[read0, write1, read2]` — read2 must NOT start before write1 finishes.
        let order = Arc::new(Mutex::new(Vec::new()));

        struct BarrierRead {
            order: Arc<Mutex<Vec<String>>>,
        }
        #[async_trait]
        impl Tool for BarrierRead {
            fn name(&self) -> &str {
                "b_read"
            }
            fn description(&self) -> &str {
                "read"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }
            async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
                let tag = args.get("tag").and_then(Value::as_str).unwrap_or("r");
                self.order
                    .lock()
                    .expect("lock")
                    .push(format!("start:{tag}"));
                tokio::time::sleep(Duration::from_millis(30)).await;
                self.order.lock().expect("lock").push(format!("end:{tag}"));
                ToolOutput::ok(tag)
            }
        }

        struct BarrierWrite {
            order: Arc<Mutex<Vec<String>>>,
        }
        #[async_trait]
        impl Tool for BarrierWrite {
            fn name(&self) -> &str {
                "b_write"
            }
            fn description(&self) -> &str {
                "write"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                self.order.lock().expect("lock").push("start:w".into());
                tokio::time::sleep(Duration::from_millis(20)).await;
                self.order.lock().expect("lock").push("end:w".into());
                ToolOutput::ok("wrote")
            }
        }

        let provider: Arc<dyn LlmProvider> = Arc::new(TimedSlowStreamProvider::new(vec![
            vec![
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "b0".into(),
                        name: "b_read".into(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "tag": "r0" }).to_string(),
                    }),
                ),
                (
                    Duration::from_millis(20),
                    Ok(StreamEvent::ToolCallStart {
                        index: 1,
                        id: "b1".into(),
                        name: "b_write".into(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 1,
                        json_fragment: json!({}).to_string(),
                    }),
                ),
                (
                    Duration::from_millis(40),
                    Ok(StreamEvent::ToolCallStart {
                        index: 2,
                        id: "b2".into(),
                        name: "b_read".into(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 2,
                        json_fragment: json!({ "tag": "r2" }).to_string(),
                    }),
                ),
                (
                    Duration::from_millis(20),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ),
            ],
            vec![
                (
                    Duration::ZERO,
                    Ok(StreamEvent::TextDelta { text: "ok".into() }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ),
            ],
        ]));

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(BarrierRead {
            order: Arc::clone(&order),
        }));
        registry.register(Arc::new(BarrierWrite {
            order: Arc::clone(&order),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("claude-sonnet-4-6"),
        );
        let mut messages = vec![Message::user("barrier test")];
        let outcome = agent
            .run_turn(
                "turn_step35_barrier",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        let events = order.lock().expect("lock").clone();
        assert_eq!(
            events,
            vec![
                "start:r0", "end:r0", "start:w", "end:w", "start:r2", "end:r2"
            ]
        );
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step35_streaming_executor_cleans_up_prestarted_tasks_on_midstream_error_retry() {
        struct CountingTool {
            executions: Arc<AtomicUsize>,
            in_flight: Arc<AtomicUsize>,
        }
        struct DropTracker(Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        #[async_trait]
        impl Tool for CountingTool {
            fn name(&self) -> &str {
                "count_read"
            }
            fn description(&self) -> &str {
                "count read"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }
            async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
                self.executions.fetch_add(1, Ordering::SeqCst);
                self.in_flight.fetch_add(1, Ordering::SeqCst);
                let _guard = DropTracker(Arc::clone(&self.in_flight));
                let delay = args.get("ms").and_then(Value::as_u64).unwrap_or(5);
                tokio::select! {
                    () = ctx.cancel.cancelled() => ToolOutput::error("cancelled"),
                    () = tokio::time::sleep(Duration::from_millis(delay)) => {
                        ToolOutput::ok(format!("ok-{}", args.get("attempt").and_then(Value::as_u64).unwrap_or(0)))
                    }
                }
            }
        }

        let executions = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let provider: Arc<dyn LlmProvider> = Arc::new(TimedSlowStreamProvider::new(vec![
            vec![
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "r_fail".into(),
                        name: "count_read".into(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "attempt": 1, "ms": 2000 }).to_string(),
                    }),
                ),
                (
                    Duration::from_millis(30),
                    Err(AiError::Http {
                        status: 503,
                        message: "transient stream cut".into(),
                        retry_after_ms: None,
                    }),
                ),
            ],
            vec![
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "r_ok".into(),
                        name: "count_read".into(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "attempt": 2, "ms": 5 }).to_string(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ),
            ],
            vec![
                (
                    Duration::ZERO,
                    Ok(StreamEvent::TextDelta {
                        text: "recovered cleanly".into(),
                    }),
                ),
                (
                    Duration::ZERO,
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ),
            ],
        ]));

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(CountingTool {
            executions: Arc::clone(&executions),
            in_flight: Arc::clone(&in_flight),
        }));

        let cfg = LoopConfig::new("claude-sonnet-4-6").with_recovery(fast_recovery_config());
        let agent = AgentLoop::new(provider, registry, CompositeHook::new(), cfg);
        let mut messages = vec![Message::user("recover from midstream cut")];
        let outcome = agent
            .run_turn(
                "turn_step35_retry_cleanup",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert_eq!(executions.load(Ordering::SeqCst), 2);
        assert_eq!(in_flight.load(Ordering::SeqCst), 0);
        let tool_ids: Vec<String> = messages
            .iter()
            .filter(|m| m.role == orangeagent_ai::Role::Tool)
            .flat_map(|m| m.content.iter())
            .filter_map(|b| match b {
                ContentBlock::ToolResult { tool_call_id, .. } => Some(tool_call_id.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_ids, vec!["r_ok".to_string()]);
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
    }

    #[tokio::test]
    async fn prefix_drift_emits_event_once_per_drift() {
        use orangeagent_context::DeterministicFallbackSummarizer;

        let gov = ContextGovernance::new(
            CompactionConfig::default(),
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();

        let run_with_system = |system: &str, gov: ContextGovernance, tx: EventSink| {
            let provider = replay_provider(vec![vec![
                StreamEvent::TextDelta {
                    text: "done".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ]]);
            let mut config = LoopConfig::new("deepseek-chat");
            config.system = Some(system.to_owned());
            let agent = AgentLoop::new(provider, ToolRegistry::new(), CompositeHook::new(), config)
                .with_context_governance(gov);
            async move {
                let mut messages = vec![Message::user("hi")];
                agent
                    .run_turn(
                        "turn_drift",
                        &mut messages,
                        &SteerQueue::new(),
                        Some(&tx),
                        CancellationToken::new(),
                    )
                    .await
            }
        };

        // First turn pins the prefix; second turn changes the system prompt.
        run_with_system("system v1", gov.clone(), tx.clone()).await;
        run_with_system("system v2", gov.clone(), tx.clone()).await;
        // Same drifted prefix again: must not re-emit.
        run_with_system("system v2", gov.clone(), tx.clone()).await;
        drop(tx);

        let mut drifts = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::PrefixDrifted {
                system_changed,
                tools_changed,
                ..
            } = ev
            {
                drifts.push((system_changed, tools_changed));
            }
        }
        assert_eq!(drifts, vec![(true, false)]);
    }

    #[tokio::test]
    async fn step41_fallback_to_smaller_window_model_tightens_governance_budget() {
        use orangeagent_ai::ModelPricing;
        use orangeagent_context::DeterministicFallbackSummarizer;

        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Handled by small fallback.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let mut catalog = PricingCatalog::empty();
        catalog.register(ModelPricing {
            provider_id: "anthropic".into(),
            model: "big-model".into(),
            family: ProviderFamily::Anthropic,
            context_window: 200_000,
            max_output_tokens: 8_192,
            input_per_million_usd: 3.0,
            output_per_million_usd: 15.0,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            supports_tool_call: true,
            supports_reasoning: false,
        });
        catalog.register(ModelPricing {
            provider_id: "openai".into(),
            model: "small-fallback".into(),
            family: ProviderFamily::Anthropic,
            context_window: 2_000,
            max_output_tokens: 512,
            input_per_million_usd: 1.0,
            output_per_million_usd: 2.0,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            supports_tool_call: true,
            supports_reasoning: false,
        });

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 200_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        )
        .with_pricing_catalog(Arc::new(catalog));

        let cfg = LoopConfig::new("big-model")
            .with_fallback_model("small-fallback")
            .with_recovery(fast_recovery_config());
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        )
        .with_context_governance(gov.clone());

        let mut messages = Vec::new();
        for i in 1..=12 {
            messages.push(Message::user(format!("Turn {i}: inspect file_{i}.rs")));
            messages.push(Message::assistant_text(format!("Reply {i} ").repeat(120)));
        }
        messages.push(Message::user("Final turn"));

        let outcome = agent
            .run_turn(
                "turn_fallback_budget",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Handled by small fallback."
        ));
        assert_eq!(gov.context_window().await, 2_000);
        assert!(gov.take_last_compaction().is_some());
    }

    #[tokio::test]
    async fn step42_consecutive_overflow_preserves_leading_summary_and_constraints() {
        use orangeagent_ai::VcrErrorKind;
        use orangeagent_context::{DeterministicFallbackSummarizer, is_compaction_summary_message};

        let interactions = vec![
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: Some(VcrErrorKind::ContextOverflow {
                    message: "prompt is too long (1)".into(),
                }),
                items: vec![],
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: Some(VcrErrorKind::ContextOverflow {
                    message: "prompt is too long (2)".into(),
                }),
                items: vec![],
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "Recovered with summary pinned.".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            },
        ];
        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            interactions,
            false,
        ));

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 1_200,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov);

        let mut messages = vec![Message::user("NEVER delete the production database")];
        messages.push(Message::assistant_text("Understood. ".repeat(30)));
        for i in 1..=6 {
            messages.push(Message::user(format!("Step {i}: work on mod_{i}.rs")));
            messages.push(Message::assistant_text(format!("Done {i} ").repeat(25)));
        }

        let outcome = agent
            .run_turn(
                "turn_pin_summary",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Recovered with summary pinned."
        ));
        assert!(is_compaction_summary_message(&messages[0]));
        assert!(
            messages[0]
                .text_content()
                .contains("NEVER delete the production database")
        );
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
    }

    #[tokio::test]
    async fn step42_overflow_with_single_300kb_read_group_recovers_via_l3_dehydration() {
        use orangeagent_ai::VcrErrorKind;
        use orangeagent_context::DeterministicFallbackSummarizer;

        let spill_dir = std::env::temp_dir().join(format!("oa-step42-l3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&spill_dir);

        let interactions = vec![
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: Some(VcrErrorKind::ContextOverflow {
                    message: "prompt is too long".into(),
                }),
                items: vec![],
            },
            VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "Recovered via L3 dehydration.".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            },
        ];
        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            interactions,
            false,
        ));

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            Some(spill_dir.clone()),
        );

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov);

        let mut messages = vec![
            Message::user("Read huge file"),
            Message {
                role: orangeagent_ai::Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "call_big_read".into(),
                    name: "read".into(),
                    arguments: json!({ "path": "src/big.rs" }),
                }],
            },
            Message::tool_result("call_big_read", "big_data_".repeat(35_000), false),
        ];

        let outcome = agent
            .run_turn(
                "turn_l3_single_group",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Recovered via L3 dehydration."
        ));
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
        let ContentBlock::ToolResult { content, .. } = &messages[2].content[0] else {
            panic!("expected ToolResult");
        };
        assert!(content.len() < 10_000);
        assert!(content.contains("[Full output saved to "));
        let _ = std::fs::remove_dir_all(&spill_dir);
    }

    #[tokio::test]
    async fn step42_unrecoverable_budget_fails_fast_with_diagnostic_breakdown() {
        use orangeagent_ai::VcrErrorKind;
        use orangeagent_context::DeterministicFallbackSummarizer;

        // Case A: oversized system prompt fails fast before any API call.
        let provider_a: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![],
            false,
        ));
        let gov_a = ContextGovernance::new(
            CompactionConfig {
                context_window: 500,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );
        let mut cfg_a = LoopConfig::new("deepseek-chat");
        cfg_a.system = Some("system_word ".repeat(600));
        let agent_a = AgentLoop::new(provider_a, ToolRegistry::new(), CompositeHook::new(), cfg_a)
            .with_context_governance(gov_a);

        let mut msgs_a = vec![Message::user("hi")];
        let outcome_a = agent_a
            .run_turn(
                "turn_l4_sys",
                &mut msgs_a,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        let TurnOutcome::Failed { error: err_a, .. } = outcome_a else {
            panic!("expected Failed for oversized system");
        };
        assert!(err_a.contains("context window unrecoverable"));
        assert!(err_a.contains("system="));
        assert!(err_a.contains("tools="));
        assert!(err_a.contains("messages="));

        // Case B: single huge user message (no tool results) fails fast after 1 ContextOverflow without retrying.
        let provider_b: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![VcrInteraction {
                request_hash: "any".into(),
                model: "deepseek-chat".into(),
                initial_error: Some(VcrErrorKind::ContextOverflow {
                    message: "prompt is too long".into(),
                }),
                items: vec![],
            }],
            false,
        ));
        let gov_b = ContextGovernance::new(
            CompactionConfig {
                context_window: 1_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );
        let agent_b = AgentLoop::new(
            provider_b,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("deepseek-chat"),
        )
        .with_context_governance(gov_b);

        let mut msgs_b = vec![Message::user("huge_user_prompt ".repeat(400))];
        let outcome_b = agent_b
            .run_turn(
                "turn_l4_user",
                &mut msgs_b,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        let TurnOutcome::Failed { error: err_b, .. } = outcome_b else {
            panic!("expected Failed for unrecoverable user message");
        };
        assert!(err_b.contains("context window unrecoverable"));
        assert!(err_b.contains("system="));
        assert!(err_b.contains("tools="));
        assert!(err_b.contains("messages="));
    }

    #[tokio::test]
    async fn step41_fallback_clamps_unexplicit_large_max_tokens_and_avoids_false_l4() {
        use orangeagent_ai::ModelPricing;
        use orangeagent_context::DeterministicFallbackSummarizer;

        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                overloaded_529_error(),
                overloaded_529_error(),
                overloaded_529_error(),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Recovered with clamped max_tokens.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let mut catalog = PricingCatalog::empty();
        catalog.register(ModelPricing {
            provider_id: "anthropic".into(),
            model: "big-model".into(),
            family: ProviderFamily::Anthropic,
            context_window: 200_000,
            max_output_tokens: 16_384,
            input_per_million_usd: 3.0,
            output_per_million_usd: 15.0,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            supports_tool_call: true,
            supports_reasoning: false,
        });
        catalog.register(ModelPricing {
            provider_id: "anthropic".into(),
            model: "small-fallback".into(),
            family: ProviderFamily::Anthropic,
            context_window: 8_192,
            max_output_tokens: 2_048,
            input_per_million_usd: 1.0,
            output_per_million_usd: 2.0,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            supports_tool_call: true,
            supports_reasoning: false,
        });

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 200_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        )
        .with_pricing_catalog(Arc::new(catalog));

        let mut cfg = LoopConfig::new("big-model")
            .with_fallback_model("small-fallback")
            .with_recovery(fast_recovery_config());
        cfg.max_tokens = Some(16_384);
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        )
        .with_context_governance(gov);

        let mut messages = vec![Message::user("hello")];
        let outcome = agent
            .run_turn(
                "turn_clamp_fallback",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "Recovered with clamped max_tokens."
        ));
        let recorded = provider.recorded_requests();
        let last_req = recorded.last().expect("fallback request");
        assert_eq!(last_req.model, "small-fallback");
        assert!(last_req.max_tokens.is_some_and(|m| m <= 2_048));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step43_compact_prune_mode_and_focus_reason_wire_through_loop() {
        use orangeagent_context::{CompactionSummary, SummarizeOptions};

        struct RecordingSummarizer {
            reasons: Mutex<Vec<Option<String>>>,
            seen_prefixes: Mutex<Vec<Vec<Message>>>,
        }

        #[async_trait]
        impl CompactionSummarizer for RecordingSummarizer {
            async fn summarize(
                &self,
                _prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                Ok(CompactionSummary {
                    goal: "Default".into(),
                    ..CompactionSummary::default()
                })
            }

            async fn summarize_with_options(
                &self,
                prefix_messages: &[Message],
                options: &SummarizeOptions,
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                self.reasons
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(options.focus_reason.clone());
                self.seen_prefixes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(prefix_messages.to_vec());
                Ok(CompactionSummary {
                    goal: "Focused full summary".into(),
                    ..CompactionSummary::default()
                })
            }
        }

        struct TriggerPruneThenFullTool {
            trigger: CompactionTrigger,
            calls: Mutex<usize>,
        }

        #[async_trait]
        impl Tool for TriggerPruneThenFullTool {
            fn name(&self) -> &'static str {
                "compact"
            }

            fn description(&self) -> &'static str {
                "Compact"
            }

            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }

            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                let mut n = self
                    .calls
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *n += 1;
                if *n == 1 {
                    self.trigger.request(CompactionRequest {
                        mode: CompactionRequestMode::Prune,
                        reason: Some("old search".into()),
                        prune_call_ids: vec!["c_old".into()],
                    });
                } else {
                    self.trigger.request(CompactionRequest {
                        mode: CompactionRequestMode::Full,
                        reason: Some("keep JWT expiry".into()),
                        prune_call_ids: Vec::new(),
                    });
                }
                ToolOutput::ok("scheduled")
            }
        }

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "tc_p".into(),
                                name: "compact".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: "{}".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "tc_f".into(),
                                name: "compact".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: "{}".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta {
                                text: "All done.".into(),
                            },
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

        let summarizer = Arc::new(RecordingSummarizer {
            reasons: Mutex::new(Vec::new()),
            seen_prefixes: Mutex::new(Vec::new()),
        });
        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 200_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.05,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::clone(&summarizer) as Arc<dyn CompactionSummarizer>,
            None,
        );

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(TriggerPruneThenFullTool {
            trigger: gov.compaction_trigger(),
            calls: Mutex::new(0),
        }));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("gpt-4o"),
        )
        .with_context_governance(gov);

        let mut messages = vec![
            Message::user("start"),
            Message {
                role: orangeagent_ai::Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "c_old".into(),
                    name: "grep".into(),
                    arguments: json!({ "pattern": "foo" }),
                }],
            },
            Message::tool_result("c_old", "verbose ".repeat(60), false),
            Message::user("next"),
        ];

        let outcome = agent
            .run_turn(
                "turn_step43",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(
            outcome,
            TurnOutcome::Completed { ref final_text, .. } if final_text == "All done."
        ));
        assert_eq!(
            orangeagent_context::validate_tool_call_closure(&messages),
            Ok(())
        );
        let reasons = summarizer
            .reasons
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(reasons.as_slice(), &[Some("keep JWT expiry".to_string())]);
        let seen = summarizer
            .seen_prefixes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(seen.len(), 1);
        let pruned_c_old = seen[0]
            .iter()
            .flat_map(|m| m.content.iter())
            .find_map(|b| match b {
                ContentBlock::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } if tool_call_id == "c_old" => Some(content.as_str()),
                _ => None,
            })
            .expect("c_old ToolResult should be present in prefix");
        assert!(pruned_c_old.starts_with("[Pruned by compact(prune): old search"));
        assert!(!pruned_c_old.contains("verbose verbose"));
    }

    #[tokio::test]
    async fn step45_emits_context_compacted_event_with_span_and_sticky_counts() {
        let provider = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![VcrInteraction {
                request_hash: "ignored".into(),
                model: "gpt-4o".into(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "Compaction observed.".into(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            }],
            false,
        ));
        let summarizer = Arc::new(orangeagent_context::DeterministicFallbackSummarizer);
        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            summarizer,
            None,
        );
        let mut config = LoopConfig::new("gpt-4o");
        config.force_compaction_at_iter = Some(1);

        let agent = AgentLoop::new(provider, ToolRegistry::new(), CompositeHook::new(), config)
            .with_context_governance(gov);

        let mut messages = vec![
            Message::user("MUST keep JWT expiry at 300s and never touch Cargo.lock."),
            Message::assistant_text("Understood, checking config."),
            Message::user("Now inspect the next module."),
        ];
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let outcome = agent
            .run_turn(
                "turn_step45_event",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        drop(tx);

        let mut compacted_events = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::ContextCompacted {
                mode,
                span_id,
                tokens_before,
                tokens_after,
                compacted_messages,
                kept_messages,
                active_sticky_constraints,
                frozen_span_count,
            } = ev
            {
                compacted_events.push((
                    mode,
                    span_id,
                    tokens_before,
                    tokens_after,
                    compacted_messages,
                    kept_messages,
                    active_sticky_constraints,
                    frozen_span_count,
                ));
            }
        }
        assert_eq!(compacted_events.len(), 1);
        let (mode, span_id, before, after, compacted, kept, sticky, spans) = &compacted_events[0];
        assert_eq!(mode, "auto");
        assert_eq!(span_id.as_deref(), Some("span-1"));
        assert!(*before > 0);
        assert!(*after > 0);
        assert!(*compacted >= 1);
        assert!(*kept >= 1);
        assert!(*sticky >= 1);
        assert_eq!(*spans, 1);
    }

    #[tokio::test]
    async fn context_governance_accumulates_superseded_ledger_across_intra_turn_compactions() {
        use orangeagent_context::{
            CompactionSummary, ConstraintStatus, SpillConfig, StickyConstraint,
            StickyConstraintLedger,
        };

        let mut ledger1 = StickyConstraintLedger::default();
        ledger1.items.push(StickyConstraint {
            id: "c1".into(),
            text: "OLD".into(),
            source_turn: 1,
            status: ConstraintStatus::Superseded {
                by_id: "c2".into(),
                reason: "updated".into(),
            },
        });
        ledger1.items.push(StickyConstraint {
            id: "c2".into(),
            text: "NEW".into(),
            source_turn: 2,
            status: ConstraintStatus::Active,
        });

        let gov = ContextGovernance::new(
            orangeagent_context::CompactionConfig::default(),
            SpillConfig::default(),
            Arc::new(orangeagent_context::DeterministicFallbackSummarizer),
            None,
        );
        gov.record_last_compaction(CompactionRecord {
            kind: CompactionKind::Full,
            summary: CompactionSummary {
                goal: "Full".into(),
                ..CompactionSummary::default()
            },
            compacted_message_count: 2,
            kept_message_count: 1,
            tokens_before: 1000,
            tokens_after: 200,
            sticky_ledger: Some(ledger1),
            ptl_boundary: None,
        });

        // Subsequent micro-compaction with sticky_ledger: None must preserve the full ledger.
        gov.record_last_compaction(CompactionRecord {
            kind: CompactionKind::Micro,
            summary: CompactionSummary {
                goal: "Micro".into(),
                ..CompactionSummary::default()
            },
            compacted_message_count: 1,
            kept_message_count: 1,
            tokens_before: 200,
            tokens_after: 150,
            sticky_ledger: None,
            ptl_boundary: None,
        });

        let final_rec = gov.take_last_compaction().expect("last_compaction");
        assert_eq!(final_rec.kind, CompactionKind::Full);
        let final_ledger = final_rec.sticky_ledger.expect("preserved sticky_ledger");
        assert_eq!(final_ledger.items.len(), 2);
        assert!(matches!(
            final_ledger.items[0].status,
            ConstraintStatus::Superseded { .. }
        ));
        assert_eq!(final_ledger.items[1].status, ConstraintStatus::Active);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit_per_call_input_tokens_does_not_trigger_runaway_compaction() {
        use orangeagent_context::DeterministicFallbackSummarizer;

        struct EchoReadTool;
        #[async_trait]
        impl Tool for EchoReadTool {
            fn name(&self) -> &str {
                "read"
            }
            fn description(&self) -> &str {
                "echo"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }
            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                ToolOutput::ok("ok")
            }
        }

        let mut steps = Vec::new();
        for i in 1..=4 {
            steps.push(Ok(vec![
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: format!("c{i}"),
                    name: "read".into(),
                }),
                Ok(StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: "{}".into(),
                }),
                Ok(StreamEvent::Usage(TokenUsage {
                    input_tokens: 400,
                    output_tokens: 10,
                    ..Default::default()
                })),
                Ok(StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                }),
            ]));
        }
        steps.push(Ok(vec![
            Ok(StreamEvent::TextDelta {
                text: "done".into(),
            }),
            Ok(StreamEvent::Usage(TokenUsage {
                input_tokens: 400,
                output_tokens: 10,
                ..Default::default()
            })),
            Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
            }),
        ]));

        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            steps,
        ));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(EchoReadTool));

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 1_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.05,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        );
        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("claude-sonnet-4-6"),
        )
        .with_context_governance(gov);

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut messages = vec![Message::user("go")];
        let outcome = agent
            .run_turn(
                "audit_per_call_usage",
                &mut messages,
                &SteerQueue::new(),
                Some(&tx),
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));

        let mut compactions = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::ContextCompacted { .. }) {
                compactions += 1;
            }
        }
        assert_eq!(
            compactions, 0,
            "cumulative total_usage.input_tokens must not trigger runaway compaction"
        );
    }

    #[tokio::test]
    async fn audit_max_tokens_escalation_clamps_to_model_max_output_tokens() {
        use orangeagent_ai::ModelPricing;
        use orangeagent_context::DeterministicFallbackSummarizer;

        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "partial".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Length,
                    }),
                ]),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "complete".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let mut catalog = PricingCatalog::empty();
        catalog.register(ModelPricing {
            provider_id: "openai".into(),
            model: "small-out-model".into(),
            family: ProviderFamily::Anthropic,
            context_window: 32_768,
            max_output_tokens: 8_192,
            input_per_million_usd: 1.0,
            output_per_million_usd: 2.0,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            supports_tool_call: true,
            supports_reasoning: false,
        });

        let gov = ContextGovernance::new(
            CompactionConfig::default(),
            SpillConfig::default(),
            Arc::new(DeterministicFallbackSummarizer),
            None,
        )
        .with_pricing_catalog(Arc::new(catalog));

        let mut cfg = LoopConfig::new("small-out-model");
        cfg.max_tokens = Some(4_096);
        let agent = AgentLoop::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            cfg,
        )
        .with_context_governance(gov);

        let mut messages = vec![Message::user("hi")];
        let outcome = agent
            .run_turn(
                "audit_max_tokens_clamp",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        let reqs = provider.requests.lock().expect("reqs");
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[1].max_tokens, Some(8_192));
    }

    #[tokio::test]
    async fn audit_interleaved_tool_call_starts_do_not_dispatch_empty_args() {
        struct CaptureArgsTool {
            seen: Arc<std::sync::Mutex<Vec<Value>>>,
        }
        #[async_trait]
        impl Tool for CaptureArgsTool {
            fn name(&self) -> &str {
                "read"
            }
            fn description(&self) -> &str {
                "capture"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            fn concurrency_mode(&self) -> ConcurrencyMode {
                ConcurrencyMode::ReadOnlyParallel
            }
            async fn execute(&self, args: Value, _ctx: &ToolContext) -> ToolOutput {
                self.seen.lock().expect("seen").push(args.clone());
                ToolOutput::ok(args.to_string())
            }
        }

        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(CaptureArgsTool {
            seen: Arc::clone(&seen),
        }));

        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![
                Ok(vec![
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "c0".into(),
                        name: "read".into(),
                    }),
                    Ok(StreamEvent::ToolCallStart {
                        index: 1,
                        id: "c1".into(),
                        name: "read".into(),
                    }),
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: r#"{"path":"a.rs"}"#.into(),
                    }),
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 1,
                        json_fragment: r#"{"path":"b.rs"}"#.into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ]),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "ok".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let agent = AgentLoop::new(
            provider,
            registry,
            CompositeHook::new(),
            LoopConfig::new("gpt-4.1"),
        );
        let mut messages = vec![Message::user("read two")];
        let outcome = agent
            .run_turn(
                "audit_interleaved",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        let mut captured = seen.lock().expect("seen").clone();
        captured.sort_by_key(std::string::ToString::to_string);
        assert_eq!(
            captured,
            vec![json!({"path": "a.rs"}), json!({"path": "b.rs"})]
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit2_fallback_reachable_for_auth_rate_limit_server_error_and_network() {
        let make_ok = |msg: &str| -> ScriptedStream {
            Ok(vec![
                Ok(StreamEvent::TextDelta {
                    text: msg.to_owned(),
                }),
                Ok(StreamEvent::Done {
                    reason: FinishReason::Stop,
                }),
            ])
        };

        let mut cfg_rec = fast_recovery_config();
        cfg_rec.max_transient_retries = 2;

        // 1. Auth (401 / non-retryable): switches immediately without retrying primary.
        let auth_primary = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![Err(AiError::Authentication("invalid api key".into()))],
        ));
        let auth_fallback = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![make_ok("ok from auth fallback")],
        ));
        let profile = orangeagent_ai::RoleModelProfile {
            main: orangeagent_ai::ModelTarget::new(ProviderFamily::Anthropic, "claude-primary"),
            explore_subagent: None,
            compactor: None,
            fallbacks: vec![orangeagent_ai::ModelTarget::new(
                ProviderFamily::OpenAiChat,
                "gpt-fallback",
            )],
        };
        let agent = AgentLoop::new(
            Arc::clone(&auth_primary) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("claude-primary")
                .with_model_profile(profile.clone())
                .with_recovery(cfg_rec),
        )
        .with_fallback_provider(Arc::clone(&auth_fallback) as Arc<dyn LlmProvider>);
        let mut msgs = vec![Message::user("auth test")];
        let outcome = agent
            .run_turn(
                "audit2_auth",
                &mut msgs,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(
            matches!(outcome, TurnOutcome::Completed { ref final_text, .. } if final_text == "ok from auth fallback"),
            "expected auth fallback success, got {outcome:?}"
        );
        assert_eq!(auth_primary.recorded_requests().len(), 1);
        assert_eq!(auth_fallback.recorded_requests().len(), 1);

        // 2-4. RateLimit (429), non-529 ServerError (503), TransientNetwork:
        // retries primary max_transient_retries times then switches to fallback.
        let cases: Vec<(&str, AiError)> = vec![
            (
                "429",
                AiError::RateLimited {
                    retry_after_ms: Some(1),
                    message: "too many requests".into(),
                },
            ),
            (
                "503",
                AiError::Http {
                    status: 503,
                    message: "service unavailable".into(),
                    retry_after_ms: Some(1),
                },
            ),
            ("network", AiError::Network("connection reset".into())),
        ];

        for (label, err_template) in cases {
            let make_err = || -> ScriptedStream {
                Err(match &err_template {
                    AiError::RateLimited {
                        retry_after_ms,
                        message,
                    } => AiError::RateLimited {
                        retry_after_ms: *retry_after_ms,
                        message: message.clone(),
                    },
                    AiError::Http {
                        status,
                        message,
                        retry_after_ms,
                    } => AiError::Http {
                        status: *status,
                        message: message.clone(),
                        retry_after_ms: *retry_after_ms,
                    },
                    AiError::Network(msg) => AiError::Network(msg.clone()),
                    _ => unreachable!(),
                })
            };
            let primary = Arc::new(RecordingScriptedProvider::new(
                ProviderFamily::Anthropic,
                vec![make_err(), make_err(), make_err()],
            ));
            let fallback = Arc::new(RecordingScriptedProvider::new(
                ProviderFamily::OpenAiChat,
                vec![make_ok(&format!("ok from {label} fallback"))],
            ));
            let agent = AgentLoop::new(
                Arc::clone(&primary) as Arc<dyn LlmProvider>,
                ToolRegistry::new(),
                CompositeHook::new(),
                LoopConfig::new("claude-primary")
                    .with_model_profile(profile.clone())
                    .with_recovery(cfg_rec),
            )
            .with_fallback_provider(Arc::clone(&fallback) as Arc<dyn LlmProvider>);
            let mut msgs = vec![Message::user(label)];
            let outcome = agent
                .run_turn(
                    &format!("audit2_{label}"),
                    &mut msgs,
                    &SteerQueue::new(),
                    None,
                    CancellationToken::new(),
                )
                .await;
            assert!(
                matches!(outcome, TurnOutcome::Completed { ref final_text, .. } if final_text == &format!("ok from {label} fallback")),
                "case {label}: expected fallback success, got {outcome:?}"
            );
            assert_eq!(primary.recorded_requests().len(), 3, "case {label}");
            assert_eq!(fallback.recorded_requests().len(), 1, "case {label}");
        }
    }

    #[tokio::test]
    async fn audit2_non_fallback_categories_never_switch_and_exhausted_chain_stops() {
        let mut cfg_rec = fast_recovery_config();
        cfg_rec.max_transient_retries = 1;

        let profile = orangeagent_ai::RoleModelProfile {
            main: orangeagent_ai::ModelTarget::new(ProviderFamily::Anthropic, "claude-primary"),
            explore_subagent: None,
            compactor: None,
            fallbacks: vec![
                orangeagent_ai::ModelTarget::new(ProviderFamily::OpenAiChat, "fb-1"),
                orangeagent_ai::ModelTarget::new(ProviderFamily::Gemini, "fb-2"),
            ],
        };

        // InvalidRequest and Protocol must never switch to fallback.
        for (label, err) in [
            ("invalid", AiError::InvalidRequest("bad param".into())),
            ("protocol", AiError::Protocol("bad json".into())),
        ] {
            let primary = Arc::new(RecordingScriptedProvider::new(
                ProviderFamily::Anthropic,
                vec![Err(err)],
            ));
            let fb1 = Arc::new(RecordingScriptedProvider::new(
                ProviderFamily::OpenAiChat,
                vec![],
            ));
            let fb2 = Arc::new(RecordingScriptedProvider::new(
                ProviderFamily::Gemini,
                vec![],
            ));
            let agent = AgentLoop::new(
                Arc::clone(&primary) as Arc<dyn LlmProvider>,
                ToolRegistry::new(),
                CompositeHook::new(),
                LoopConfig::new("claude-primary")
                    .with_model_profile(profile.clone())
                    .with_recovery(cfg_rec),
            )
            .with_fallback_provider(Arc::clone(&fb1) as Arc<dyn LlmProvider>)
            .with_fallback_provider(Arc::clone(&fb2) as Arc<dyn LlmProvider>);
            let mut msgs = vec![Message::user(label)];
            let outcome = agent
                .run_turn(
                    &format!("audit2_no_fb_{label}"),
                    &mut msgs,
                    &SteerQueue::new(),
                    None,
                    CancellationToken::new(),
                )
                .await;
            assert!(matches!(outcome, TurnOutcome::Failed { .. }));
            assert_eq!(primary.recorded_requests().len(), 1);
            assert_eq!(fb1.recorded_requests().len(), 0);
            assert_eq!(fb2.recorded_requests().len(), 0);
        }

        // All targets failing with Auth must stop cleanly after trying each target once.
        let primary = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Anthropic,
            vec![Err(AiError::Authentication("401 main".into()))],
        ));
        let fb1 = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![Err(AiError::Authentication("401 fb1".into()))],
        ));
        let fb2 = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::Gemini,
            vec![Err(AiError::Authentication("401 fb2".into()))],
        ));
        let agent = AgentLoop::new(
            Arc::clone(&primary) as Arc<dyn LlmProvider>,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("claude-primary")
                .with_model_profile(profile)
                .with_recovery(cfg_rec),
        )
        .with_fallback_provider(Arc::clone(&fb1) as Arc<dyn LlmProvider>)
        .with_fallback_provider(Arc::clone(&fb2) as Arc<dyn LlmProvider>);
        let mut msgs = vec![Message::user("all auth fail")];
        let outcome = agent
            .run_turn(
                "audit2_auth_exhaust",
                &mut msgs,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Failed { .. }));
        assert_eq!(primary.recorded_requests().len(), 1);
        assert_eq!(fb1.recorded_requests().len(), 1);
        assert_eq!(fb2.recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn audit2_l2_ptl_truncation_records_persistence_boundary() {
        use orangeagent_context::CompactionSummary;
        struct FailingSummarizer;
        #[async_trait]
        impl CompactionSummarizer for FailingSummarizer {
            async fn summarize(
                &self,
                _prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                Err(ContextError::Summarizer("simulated L0 failure".into()))
            }
        }

        let provider = Arc::new(RecordingScriptedProvider::new(
            ProviderFamily::OpenAiChat,
            vec![
                Err(AiError::ContextOverflow {
                    message: "prompt is too long".into(),
                }),
                Ok(vec![
                    Ok(StreamEvent::TextDelta {
                        text: "Recovered via L2.".into(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]),
            ],
        ));

        let gov = ContextGovernance::new(
            CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            SpillConfig::default(),
            Arc::new(FailingSummarizer),
            None,
        );

        let agent = AgentLoop::new(
            provider,
            ToolRegistry::new(),
            CompositeHook::new(),
            LoopConfig::new("gpt-4.1"),
        )
        .with_context_governance(gov.clone());

        let mut messages = vec![
            Message::user("turn 1"),
            Message::assistant_text("reply 1"),
            Message::user("turn 2"),
            Message::assistant_text("reply 2"),
            Message::user("turn 3"),
        ];
        let outcome = agent
            .run_turn(
                "audit2_l2_boundary",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        let rec = gov
            .take_last_compaction()
            .expect("L2 PTL truncation must record persistence boundary in last_compaction");
        assert_eq!(rec.kind, CompactionKind::PtlTruncate);
        let boundary = rec.ptl_boundary.expect("ptl_boundary present");
        assert!(boundary.dropped_messages >= 1);

        // Precedence check: PtlTruncate followed by Micro preserves PtlTruncate boundary.
        gov.record_last_compaction(rec.clone());
        gov.record_last_compaction(CompactionRecord {
            kind: CompactionKind::Micro,
            summary: CompactionSummary::default(),
            compacted_message_count: 1,
            kept_message_count: 1,
            tokens_before: 100,
            tokens_after: 80,
            sticky_ledger: None,
            ptl_boundary: None,
        });
        let survived = gov.take_last_compaction().expect("survived");
        assert_eq!(survived.kind, CompactionKind::PtlTruncate);
        assert_eq!(survived.ptl_boundary, Some(boundary));

        // Consecutive PtlTruncate records accumulate dropped_messages.
        gov.record_last_compaction(rec.clone());
        gov.record_last_compaction(rec);
        let accumulated = gov.take_last_compaction().expect("accumulated");
        assert_eq!(
            accumulated.ptl_boundary.expect("boundary").dropped_messages,
            boundary.dropped_messages * 2
        );
    }

    #[test]
    fn audit3_record_last_compaction_full_then_ptl_accumulates_boundary() {
        use orangeagent_context::{CompactionSummary, PtlTruncationBoundary};
        struct DummySummarizer;
        #[async_trait]
        impl CompactionSummarizer for DummySummarizer {
            async fn summarize(
                &self,
                _prefix_messages: &[Message],
                _cancel: CancellationToken,
            ) -> Result<CompactionSummary, ContextError> {
                Err(ContextError::Summarizer("unused".into()))
            }
        }
        let gov = ContextGovernance::new(
            CompactionConfig::default(),
            SpillConfig::default(),
            Arc::new(DummySummarizer),
            None,
        );
        let make_full = |compacted_count: usize| CompactionRecord {
            kind: CompactionKind::Full,
            summary: CompactionSummary {
                goal: "full summary".into(),
                ..Default::default()
            },
            compacted_message_count: compacted_count,
            kept_message_count: 3,
            tokens_before: 10_000,
            tokens_after: 4_000,
            sticky_ledger: None,
            ptl_boundary: None,
        };
        let make_ptl = |dropped: usize, pinned: usize, synthetic: usize| CompactionRecord {
            kind: CompactionKind::PtlTruncate,
            summary: CompactionSummary::default(),
            compacted_message_count: dropped,
            kept_message_count: 1 + pinned,
            tokens_before: 4_000,
            tokens_after: 2_000,
            sticky_ledger: None,
            ptl_boundary: Some(PtlTruncationBoundary {
                dropped_messages: dropped,
                pinned_head: pinned,
                synthetic_head: synthetic,
            }),
        };
        let make_micro = || CompactionRecord {
            kind: CompactionKind::Micro,
            summary: CompactionSummary::default(),
            compacted_message_count: 1,
            kept_message_count: 2,
            tokens_before: 2_000,
            tokens_after: 1_500,
            sticky_ledger: None,
            ptl_boundary: None,
        };

        // Full -> PtlTruncate(2, pinned=1)
        gov.record_last_compaction(make_full(4));
        gov.record_last_compaction(make_ptl(2, 1, 0));
        let r1 = gov.take_last_compaction().expect("r1");
        assert_eq!(r1.kind, CompactionKind::Full);
        assert_eq!(r1.compacted_message_count, 4);
        assert_eq!(
            r1.ptl_boundary,
            Some(PtlTruncationBoundary {
                dropped_messages: 2,
                pinned_head: 1,
                synthetic_head: 0,
            })
        );

        // Full -> PtlTruncate(2) -> PtlTruncate(3)
        gov.record_last_compaction(make_full(4));
        gov.record_last_compaction(make_ptl(2, 1, 0));
        gov.record_last_compaction(make_ptl(3, 1, 0));
        let r2 = gov.take_last_compaction().expect("r2");
        assert_eq!(r2.kind, CompactionKind::Full);
        assert_eq!(r2.ptl_boundary.expect("b2").dropped_messages, 5);

        // Full -> PtlTruncate(2) -> Micro preserves ptl_boundary
        gov.record_last_compaction(make_full(4));
        gov.record_last_compaction(make_ptl(2, 1, 0));
        gov.record_last_compaction(make_micro());
        let r3 = gov.take_last_compaction().expect("r3");
        assert_eq!(r3.kind, CompactionKind::Full);
        assert_eq!(r3.ptl_boundary.expect("b3").dropped_messages, 2);

        // PtlTruncate(2, synthetic=0) -> Full(2)
        gov.record_last_compaction(make_ptl(2, 0, 0));
        gov.record_last_compaction(make_full(2));
        let r4 = gov.take_last_compaction().expect("r4");
        assert_eq!(r4.kind, CompactionKind::Full);
        assert_eq!(r4.ptl_boundary.expect("b4").dropped_messages, 2);

        // PtlTruncate(2, synthetic=1) -> Full(3) => net extra = 1
        gov.record_last_compaction(make_ptl(2, 0, 1));
        gov.record_last_compaction(make_full(3));
        let r5 = gov.take_last_compaction().expect("r5");
        assert_eq!(r5.kind, CompactionKind::Full);
        assert_eq!(r5.ptl_boundary.expect("b5").dropped_messages, 1);
    }
}
