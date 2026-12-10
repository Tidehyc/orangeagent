use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use std::time::Duration;

use futures::StreamExt;
use futures::future::join_all;
use orangeagent_ai::{
    AiError, ContentBlock, FinishReason, LlmProvider, Message, ModelTarget, ProviderFamily,
    ProviderRequest, RoleModelProfile, StreamEvent, TokenUsage, ToolDefinition,
    sanitize_for_provider,
};
use orangeagent_context::{
    CompactionConfig, CompactionRecord, CompactionSummarizer, ContextAssembler, SpillConfig,
    TurnToolOutputItem, truncate_head_for_ptl_retry,
};
use serde_json::{Value, json};
use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

use crate::{
    AgentEvent, CompositeHook, EventSink, HookDecision, HookEvent, HookPhase, RecoveryConfig,
    RecoveryState, Tool, ToolContext, ToolOutput, ToolRegistry, TransientDecision, TurnOutcome,
    parse_tool_arguments,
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
}

/// Requested compaction strategy triggered by the model's `compact` tool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CompactionRequestMode {
    /// Summarize older prefix history into a structured `[Compaction Summary]`.
    #[default]
    Full,
    /// Zero-LLM observation masking of stale `ToolResult` payloads.
    Micro,
}

/// Pending compaction request scheduled by a tool call and consumed before the next model turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionRequest {
    pub mode: CompactionRequestMode,
    pub reason: Option<String>,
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
    last_compaction: Arc<Mutex<Option<CompactionRecord>>>,
    trigger: CompactionTrigger,
}

impl ContextGovernance {
    pub fn new(
        compaction: CompactionConfig,
        spill: SpillConfig,
        summarizer: Arc<dyn CompactionSummarizer>,
        spill_artifacts_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            assembler: Arc::new(AsyncMutex::new(ContextAssembler::new(compaction, spill))),
            summarizer,
            spill_artifacts_dir,
            last_compaction: Arc::new(Mutex::new(None)),
            trigger: CompactionTrigger::new(),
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
    ) -> Option<CompactionRecord> {
        let mut guard = self.assembler.lock().await;
        let assembled = guard.micro_compact_now(system, tools, messages).ok()?;
        let record = assembled.compaction_record?;
        *messages = assembled.messages;
        *self
            .last_compaction
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(record.clone());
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
    ) -> Option<CompactionRecord> {
        let mut guard = self.assembler.lock().await;
        let assembled = guard
            .assemble(
                system,
                tools,
                messages,
                last_input_tokens,
                force_compact,
                self.summarizer.as_ref(),
                cancel,
            )
            .await
            .ok()?;

        let record = assembled.compaction_record?;
        *messages = assembled.messages;
        *self
            .last_compaction
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(record.clone());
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
    registry: ToolRegistry,
    hooks: CompositeHook,
    config: LoopConfig,
    context_governance: Option<ContextGovernance>,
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
            registry,
            hooks,
            config,
            context_governance: None,
        }
    }

    /// Register an additional protocol-family provider used when switching to a
    /// cross-provider fallback target from [`LoopConfig::model_profile`].
    #[must_use]
    pub fn with_fallback_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.fallback_providers.insert(provider.family(), provider);
        self
    }

    /// Attach cache-first [`ContextGovernance`] (spill-to-disk + atomic closure compaction).
    #[must_use]
    pub fn with_context_governance(mut self, governance: ContextGovernance) -> Self {
        self.context_governance = Some(governance);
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
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Option<TurnOutcome> {
        let model_turn = match self
            .invoke_model(
                turn_id,
                iterations,
                messages,
                active_route,
                recovery,
                total_usage,
                events,
                cancel,
            )
            .await
        {
            Ok(turn) => turn,
            Err(outcome) => return Some(outcome),
        };

        let active_family = self
            .provider_for(active_route.family)
            .map_or_else(|| self.provider.family(), |provider| provider.family());

        if model_turn.tool_calls.is_empty()
            || (is_max_tokens_finish(model_turn.finish_reason.as_ref())
                && model_turn
                    .tool_calls
                    .iter()
                    .any(|call| parse_tool_arguments(&call.raw_args).is_err()))
        {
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

        let prepared = match prepare_tool_calls(model_turn.tool_calls, recovery, events) {
            Ok(calls) => calls,
            Err(error) => {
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

    fn provider_for(&self, family: ProviderFamily) -> Option<&Arc<dyn LlmProvider>> {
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

    #[allow(clippy::too_many_arguments)]
    async fn run_model_with_recovery(
        &self,
        iterations: usize,
        messages: &mut Vec<Message>,
        tools: Vec<orangeagent_ai::ToolDefinition>,
        active_route: &mut ActiveModelRoute,
        recovery: &mut RecoveryState,
        total_usage: &mut TokenUsage,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<ModelTurn, TurnOutcome> {
        recovery.begin_model_call();
        let mut overflow_compactions = 0usize;
        let mut ptl_truncations = 0usize;

        loop {
            if cancel.is_cancelled() {
                return Err(TurnOutcome::Interrupted {
                    reason: "cancelled before model call".into(),
                    iterations,
                    total_usage: *total_usage,
                });
            }

            let Some(provider) = self.provider_for(active_route.family) else {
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

            match self
                .collect_model_stream(provider.as_ref(), req, total_usage, events, cancel.clone())
                .await
            {
                Ok(model_turn) => {
                    recovery.on_model_success();
                    if is_max_tokens_finish(model_turn.finish_reason.as_ref())
                        && let Some(escalated) =
                            recovery.try_escalate_max_tokens(active_route.max_tokens)
                    {
                        active_route.max_tokens = Some(escalated);
                        continue;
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
                        err,
                        iterations,
                        messages,
                        &tools,
                        &mut overflow_compactions,
                        &mut ptl_truncations,
                        active_route,
                        recovery,
                        total_usage,
                        events,
                        cancel,
                    )
                    .await?;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn recover_from_overflow(
        &self,
        messages: &mut Vec<Message>,
        tools: &[orangeagent_ai::ToolDefinition],
        overflow_compactions: &mut usize,
        ptl_truncations: &mut usize,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> bool {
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
                )
                .await
        {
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
            return true;
        }
        if *ptl_truncations < 3
            && let Some(truncated) = truncate_head_for_ptl_retry(messages, 1, None)
        {
            *messages = truncated;
            *ptl_truncations += 1;
            emit(
                events,
                AgentEvent::RecoveryTriggered {
                    attempt: *overflow_compactions + *ptl_truncations,
                    reason: "PTL head truncation dropped oldest atomic group(s)".into(),
                },
            );
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    async fn recover_from_stream_error(
        &self,
        err: AiError,
        iterations: usize,
        messages: &mut Vec<Message>,
        tools: &[orangeagent_ai::ToolDefinition],
        overflow_compactions: &mut usize,
        ptl_truncations: &mut usize,
        active_route: &mut ActiveModelRoute,
        recovery: &mut RecoveryState,
        total_usage: &TokenUsage,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> Result<(), TurnOutcome> {
        let verdict = err.verdict();

        if verdict.should_compress {
            if self
                .recover_from_overflow(
                    messages,
                    tools,
                    overflow_compactions,
                    ptl_truncations,
                    events,
                    cancel,
                )
                .await
            {
                return Ok(());
            }
            return Err(TurnOutcome::Failed {
                error: err.to_string(),
                iterations,
                total_usage: *total_usage,
            });
        }

        if verdict.retryable {
            let next_fallback = active_route.next_fallback(&self.config, verdict, |family| {
                self.provider_for(family).is_some()
            });
            match recovery.on_transient_error(
                err.is_overloaded(),
                verdict.retry_after_ms,
                next_fallback.is_some(),
            ) {
                TransientDecision::SwitchToFallback => {
                    if let Some(target) = next_fallback {
                        let prev_model = active_route.model.clone();
                        active_route.switch_to(target, recovery.is_max_tokens_escalated());
                        emit(
                            events,
                            AgentEvent::RecoveryTriggered {
                                attempt: active_route.attempted_models.len(),
                                reason: format!(
                                    "switched model from `{prev_model}` to `{}` after {} consecutive 529 overloaded errors",
                                    active_route.model,
                                    self.config.recovery.overloaded_fallback_threshold
                                ),
                            },
                        );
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
        }

        Err(TurnOutcome::Failed {
            error: err.to_string(),
            iterations,
            total_usage: *total_usage,
        })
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
        if let Some(gov) = &self.context_governance {
            let last_input = (total_usage.input_tokens > 0).then_some(total_usage.input_tokens);
            let requested = gov.take_requested_compaction();
            let compacted = if let Some(CompactionRequest {
                mode: CompactionRequestMode::Micro,
                ..
            }) = requested
            {
                gov.micro_compact_now(self.config.system.as_deref(), &tools, messages)
                    .await
            } else {
                let force_compaction =
                    requested.is_some() || self.config.force_compaction_at_iter == Some(iterations);
                gov.maybe_compact(
                    self.config.system.as_deref(),
                    &tools,
                    messages,
                    last_input,
                    force_compaction,
                    cancel.clone(),
                )
                .await
            };
            if let Some(record) = compacted {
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
            }
        }

        let model_turn = self
            .run_model_with_recovery(
                iterations,
                messages,
                tools,
                active_route,
                recovery,
                total_usage,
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

    async fn collect_model_stream(
        &self,
        provider: &dyn LlmProvider,
        req: ProviderRequest,
        total_usage: &mut TokenUsage,
        events: Option<&EventSink>,
        cancel: CancellationToken,
    ) -> Result<ModelTurn, AiError> {
        let mut stream = provider.stream(req, cancel).await?;
        let mut thinking = String::new();
        let mut thinking_signature: Option<String> = None;
        let mut text = String::new();
        let mut pending_calls: BTreeMap<usize, RawToolCall> = BTreeMap::new();
        let mut finish_reason: Option<FinishReason> = None;

        while let Some(item) = stream.next().await {
            match item? {
                StreamEvent::ThinkingDelta { text: delta } => {
                    thinking.push_str(&delta);
                    emit(events, AgentEvent::ThinkingDelta { text: delta });
                }
                StreamEvent::ThinkingSignature { signature } => {
                    thinking_signature = Some(signature);
                }
                StreamEvent::TextDelta { text: delta } => {
                    text.push_str(&delta);
                    emit(events, AgentEvent::TextDelta { text: delta });
                }
                StreamEvent::ToolCallStart { index, id, name } => {
                    pending_calls.insert(
                        index,
                        RawToolCall {
                            id,
                            name,
                            raw_args: String::new(),
                        },
                    );
                }
                StreamEvent::ToolCallArgsDelta {
                    index,
                    json_fragment,
                } => {
                    if let Some(call) = pending_calls.get_mut(&index) {
                        call.raw_args.push_str(&json_fragment);
                    }
                }
                StreamEvent::Usage(usage) => {
                    total_usage.accumulate(&usage);
                    emit(events, AgentEvent::UsageUpdated { usage });
                }
                StreamEvent::Done { reason } => {
                    finish_reason = Some(reason);
                }
            }
        }

        Ok(ModelTurn {
            thinking,
            thinking_signature,
            text,
            tool_calls: pending_calls.into_values().collect(),
            finish_reason,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_prepared_calls(
        &self,
        turn_id: &str,
        calls: Vec<PreparedToolCall>,
        messages: &mut Vec<Message>,
        consecutive_tool_failures: &mut HashMap<String, usize>,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
        iterations: usize,
        total_usage: TokenUsage,
    ) -> Option<TurnOutcome> {
        let mut tool_outcomes: Vec<(String, bool)> = Vec::new();
        let mut pending_results: Vec<(String, String, String, bool)> = Vec::new();
        for batch in partition_tool_batches(calls, &self.registry) {
            if cancel.is_cancelled() {
                return Some(TurnOutcome::Interrupted {
                    reason: "cancelled before tool batch".into(),
                    iterations,
                    total_usage,
                });
            }

            match batch {
                ToolBatch::Parallel(group) => {
                    let futures = group
                        .into_iter()
                        .map(|call| self.run_single_tool(turn_id, call, events, cancel));
                    let results = join_all(futures).await;
                    for result in results {
                        match result {
                            SingleToolOutcome::Completed {
                                call_id,
                                name,
                                output,
                            } => {
                                tool_outcomes.push((name.clone(), output.is_error));
                                let content = match &self.context_governance {
                                    Some(gov) => {
                                        gov.maybe_spill(turn_id, &call_id, &name, output.content)
                                            .await
                                    }
                                    None => output.content,
                                };
                                pending_results.push((call_id, name, content, output.is_error));
                            }
                            SingleToolOutcome::ShortCircuit(final_text) => {
                                return Some(TurnOutcome::Interrupted {
                                    reason: final_text,
                                    iterations,
                                    total_usage,
                                });
                            }
                        }
                    }
                }
                ToolBatch::Sequential(call) => {
                    match self.run_single_tool(turn_id, call, events, cancel).await {
                        SingleToolOutcome::Completed {
                            call_id,
                            name,
                            output,
                        } => {
                            tool_outcomes.push((name.clone(), output.is_error));
                            let content = match &self.context_governance {
                                Some(gov) => {
                                    gov.maybe_spill(turn_id, &call_id, &name, output.content)
                                        .await
                                }
                                None => output.content,
                            };
                            pending_results.push((call_id, name, content, output.is_error));
                        }
                        SingleToolOutcome::ShortCircuit(final_text) => {
                            return Some(TurnOutcome::Interrupted {
                                reason: final_text,
                                iterations,
                                total_usage,
                            });
                        }
                    }
                }
            }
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

    async fn run_single_tool(
        &self,
        turn_id: &str,
        call: PreparedToolCall,
        events: Option<&EventSink>,
        cancel: &CancellationToken,
    ) -> SingleToolOutcome {
        if let Some(pre_error) = call.malformed_error {
            let output = ToolOutput::error(pre_error);
            return self.complete_tool_call(call.id, call.name, output, events);
        }

        let mut args = call.arguments;
        let before = self
            .hooks
            .dispatch(&HookEvent {
                phase: HookPhase::BeforeToolUse,
                turn_id: turn_id.to_string(),
                tool_name: Some(call.name.clone()),
                payload: args.clone(),
            })
            .await;

        match before {
            HookDecision::PassThrough | HookDecision::Allow => {}
            HookDecision::Modify(updated_args) => args = updated_args,
            HookDecision::Deny(reason) => {
                let output = ToolOutput::error(format!("Tool call denied: {reason}"));
                return self.complete_tool_call(call.id, call.name, output, events);
            }
            HookDecision::ShortCircuit(text) => return SingleToolOutcome::ShortCircuit(text),
        }

        emit(
            events,
            AgentEvent::ToolCallStarted {
                call_id: call.id.clone(),
                name: call.name.clone(),
                arguments: args.clone(),
            },
        );

        let args_snapshot = args.clone();
        let tool: Option<Arc<dyn Tool>> = self.registry.get(&call.name);
        let mut output = match tool {
            Some(tool) => {
                let ctx = ToolContext {
                    turn_id: turn_id.to_string(),
                    call_id: call.id.clone(),
                    cancel: cancel.clone(),
                };
                tool.execute(args, &ctx).await
            }
            None => ToolOutput::error(format!("Unknown tool `{}`", call.name)),
        };

        let after = self
            .hooks
            .dispatch(&HookEvent {
                phase: HookPhase::AfterToolUse,
                turn_id: turn_id.to_string(),
                tool_name: Some(call.name.clone()),
                payload: json!({
                    "call_id": call.id,
                    "arguments": args_snapshot,
                    "content": output.content,
                    "is_error": output.is_error,
                }),
            })
            .await;

        match after {
            HookDecision::PassThrough | HookDecision::Allow => {}
            HookDecision::Modify(updated) => {
                if updated.get("preventContinuation").and_then(Value::as_bool) == Some(true) {
                    let reason = updated
                        .get("stopReason")
                        .or_else(|| updated.get("reason"))
                        .and_then(Value::as_str)
                        .unwrap_or("stopped by post-tool hook")
                        .to_string();
                    return SingleToolOutcome::ShortCircuit(reason);
                }
                if let Some(content) = updated.get("content").and_then(Value::as_str) {
                    output.content = content.to_string();
                }
                if let Some(is_error) = updated.get("is_error").and_then(Value::as_bool) {
                    output.is_error = is_error;
                }
            }
            HookDecision::Deny(reason) => {
                output = ToolOutput::error(format!("Tool output rejected by hook: {reason}"));
            }
            HookDecision::ShortCircuit(text) => return SingleToolOutcome::ShortCircuit(text),
        }

        self.complete_tool_call(call.id, call.name, output, events)
    }

    fn complete_tool_call(
        &self,
        call_id: String,
        name: String,
        output: ToolOutput,
        events: Option<&EventSink>,
    ) -> SingleToolOutcome {
        emit(
            events,
            AgentEvent::ToolCallFinished {
                call_id: call_id.clone(),
                name: name.clone(),
                is_error: output.is_error,
                output_preview: truncate_preview(&output.content, self.config.output_preview_chars),
            },
        );
        SingleToolOutcome::Completed {
            call_id,
            name,
            output,
        }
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

struct ActiveModelRoute {
    family: ProviderFamily,
    model: String,
    max_tokens: Option<u32>,
    attempted_models: Vec<String>,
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
            attempted_models: Vec::new(),
        }
    }

    fn next_fallback(
        &self,
        config: &LoopConfig,
        verdict: orangeagent_ai::ErrorVerdict,
        has_provider: impl Fn(ProviderFamily) -> bool,
    ) -> Option<ModelTarget> {
        if !RoleModelProfile::supports_fallback(verdict) {
            return None;
        }
        let mut seen = self.attempted_models.clone();
        seen.push(self.model.clone());
        if let Some(profile) = &config.model_profile {
            while let Some(target) = profile.next_fallback_excluding(&seen, verdict) {
                if has_provider(target.family) {
                    return Some(target.clone());
                }
                seen.push(target.model.clone());
            }
        }
        if let Some(fallback) = &config.fallback_model
            && !seen.iter().any(|model| model == fallback)
            && has_provider(self.family)
        {
            return Some(ModelTarget::new(self.family, fallback.clone()));
        }
        None
    }

    fn switch_to(&mut self, target: ModelTarget, max_tokens_escalated: bool) {
        self.attempted_models.push(self.model.clone());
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
}

impl ModelTurn {
    fn is_empty(&self) -> bool {
        self.text.is_empty() && self.thinking.is_empty() && self.thinking_signature.is_none()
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

struct PreparedToolCall {
    id: String,
    name: String,
    arguments: Value,
    malformed_error: Option<String>,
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

enum ToolBatch {
    Parallel(Vec<PreparedToolCall>),
    Sequential(PreparedToolCall),
}

enum SingleToolOutcome {
    Completed {
        call_id: String,
        name: String,
        output: ToolOutput,
    },
    ShortCircuit(String),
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

fn emit(events: Option<&EventSink>, event: AgentEvent) {
    if let Some(tx) = events {
        let _ = tx.send(event);
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use async_trait::async_trait;
    use orangeagent_ai::{ProviderFamily, VcrInteraction, VcrItem, VcrProvider};
    use tokio::sync::mpsc;

    use crate::{AgentHook, ConcurrencyMode};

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
}
