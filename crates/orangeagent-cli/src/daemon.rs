use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use orangeagent_ai::{LlmProvider, Message, PricingCatalog, TokenUsage};
use orangeagent_context::CompactionRecord;
use orangeagent_core::{
    AgentEvent, AgentLoop, CompositeHook, LoopConfig, ToolRegistry, TurnOutcome,
};
use orangeagent_harness::{
    AskUserAnswer, AskUserBroker, AskUserTool, ChannelSubagentSink, CompactTool,
    DEFAULT_MCP_LAZY_THRESHOLD, ExpandSpanTool, ExternalHooksRunner, LspDiagnosticsHook,
    LspManager, McpClientManager, PendingQuestion, SubagentRuntimeConfig, SubagentTool,
    WorkspaceContext, WorkspaceExtensions, WorktreeManager, register_agent_tools,
    register_mcp_tools,
};
use orangeagent_sandbox::{ApprovalBroker, ApprovalDecision, OsSandbox, PendingApproval};
use orangeagent_spine::transport::{
    ApprovalChoiceDto, ApprovalReply, CreateSessionRequest, DaemonBackend, DaemonConfig,
    DaemonEvent, DaemonHttpError, DaemonServer, HealthResponse, PendingApprovalInfo,
    PendingQuestionInfo, QuestionOptionDto, QuestionReply, SequencedEvent, SessionEventHub,
    SessionSnapshot, SessionSummary, SubmitTurnRequest, SubmitTurnResponse, serve_acp_stdio,
};
use orangeagent_spine::{
    JsonlSessionStore, JsonlSpanRecallSink, MemorySearchTool, PoolConfig, SchedulerConfig,
    SpineScheduler, SqliteSessionIndex, TaskGraphTool, TaskStore, TurnContext, TurnExecutor,
    TurnRequest,
};
use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;

use crate::approval_hook::ApprovalGuardHook;
use crate::cli::{
    AcpArgs, ProviderArg, ProviderTuningArgs, RoleRoutingArgs, SandboxProfileArg, ServeArgs,
};
use crate::runner::{
    DEFAULT_SYSTEM_PROMPT, DynamicSystemContext, ProviderBuildOptions,
    build_context_governance_with_compactor, build_optional_lsp_manager, build_role_routing_bundle,
    capture_post_turn_checkpoint, compose_runtime_system_prompt, connect_optional_mcp,
    detect_drift_for_sha, init_optional_os_sandbox, latest_checkpoint_sha,
    load_layered_pricing_catalog, open_optional_memory_index, open_session_store, outcome_usage,
    persist_turn_with_compaction, run_post_turn_memory_sync,
};
use crate::tui::time_machine::default_data_dir;

struct ManagedSession {
    session_id: String,
    workspace: WorkspaceContext,
    hub: Arc<SessionEventHub>,
    store: Arc<Mutex<JsonlSessionStore>>,
    usage: Arc<Mutex<TokenUsage>>,
    active_cancel: Arc<Mutex<Option<CancellationToken>>>,
    approval_broker: ApprovalBroker,
    ask_broker: AskUserBroker,
    context_governance: orangeagent_core::ContextGovernance,
    bg_bash_tracker: orangeagent_harness::BackgroundBashTracker,
    bg_bash_cancel: CancellationToken,
    todo_tracker: orangeagent_harness::TodoTracker,
}

impl ManagedSession {
    fn open(
        session_id: String,
        session_path: &std::path::Path,
        runtime: &DaemonRuntimeConfig,
    ) -> Result<Self, String> {
        let workspace = runtime.workspace.for_new_session();
        let store = open_session_store(session_path, workspace.root())?;
        let hub = Arc::new(SessionEventHub::new());
        let (approval_broker, approval_rx) = ApprovalBroker::channel();
        let (ask_broker, question_rx) = AskUserBroker::channel();

        spawn_approval_forwarder(Arc::clone(&hub), approval_rx);
        spawn_question_forwarder(Arc::clone(&hub), question_rx);

        let context_governance = build_context_governance_with_compactor(
            Arc::clone(&runtime.provider),
            &runtime.model,
            runtime.compactor_provider.clone(),
            runtime.compactor_model.as_deref(),
            &runtime.pricing,
            &runtime.data_dir,
        )
        .with_on_compaction(Arc::new({
            let ws = workspace.clone();
            move || ws.read_tracker().clear_ranges()
        }));

        Ok(Self {
            session_id,
            workspace,
            hub,
            store: Arc::new(Mutex::new(store)),
            usage: Arc::new(Mutex::new(TokenUsage::default())),
            active_cancel: Arc::new(Mutex::new(None)),
            approval_broker,
            ask_broker,
            context_governance,
            bg_bash_tracker: orangeagent_harness::BackgroundBashTracker::new(),
            bg_bash_cancel: CancellationToken::new(),
            todo_tracker: orangeagent_harness::TodoTracker::new(),
        })
    }
}

fn spawn_approval_forwarder(
    hub: Arc<SessionEventHub>,
    mut rx: mpsc::UnboundedReceiver<PendingApproval>,
) {
    tokio::spawn(async move {
        while let Some(pending) = rx.recv().await {
            let info = PendingApprovalInfo {
                id: pending.request.id.0,
                session_id: pending.request.session_id.clone(),
                category: format!("{:?}", pending.request.category),
                rule_key: pending.request.rule_key.clone(),
                summary: pending.request.summary.clone(),
                detail: pending.request.detail.clone(),
            };
            let reply_rx = hub.register_approval(info);
            tokio::spawn(async move {
                let decision = match reply_rx.await {
                    Ok(reply) => match reply.decision {
                        ApprovalChoiceDto::ApproveOnce => ApprovalDecision::ApproveOnce,
                        ApprovalChoiceDto::ApproveForSession { rule_key } => {
                            ApprovalDecision::ApproveForSession { rule_key }
                        }
                        ApprovalChoiceDto::Deny { reason } => ApprovalDecision::Deny { reason },
                    },
                    Err(_) => ApprovalDecision::Deny {
                        reason: "approval cancelled".to_owned(),
                    },
                };
                let _ = pending.respond(decision);
            });
        }
    });
}

fn spawn_question_forwarder(
    hub: Arc<SessionEventHub>,
    mut rx: mpsc::UnboundedReceiver<PendingQuestion>,
) {
    tokio::spawn(async move {
        while let Some(pending) = rx.recv().await {
            let info = PendingQuestionInfo {
                id: pending.request.id.0,
                turn_id: pending.request.turn_id.clone(),
                call_id: pending.request.call_id.clone(),
                question: pending.request.question.clone(),
                options: pending
                    .request
                    .options
                    .iter()
                    .map(|opt| QuestionOptionDto {
                        label: opt.label.clone(),
                        description: opt.description.clone(),
                    })
                    .collect(),
                multi_select: pending.request.multi_select,
                allow_custom_input: pending.request.allow_custom_input,
            };
            let reply_rx = hub.register_question(info);
            tokio::spawn(async move {
                let answer = match reply_rx.await {
                    Ok(reply) => AskUserAnswer {
                        selected: reply.selected,
                        custom_text: reply.custom_text,
                        cancelled: reply.cancelled,
                    },
                    Err(_) => AskUserAnswer::cancelled(),
                };
                let _ = pending.respond(answer);
            });
        }
    });
}

struct DaemonRuntimeConfig {
    workspace: WorkspaceContext,
    data_dir: PathBuf,
    model: String,
    explore_model: Option<String>,
    fallback_model: Option<String>,
    role_profile: orangeagent_ai::RoleModelProfile,
    explore_provider: Option<Arc<dyn LlmProvider>>,
    compactor_provider: Option<Arc<dyn LlmProvider>>,
    compactor_model: Option<String>,
    fallback_providers: Vec<(String, Arc<dyn LlmProvider>)>,
    provider: Arc<dyn LlmProvider>,
    system_prompt: String,
    max_iterations: usize,
    pricing: PricingCatalog,
    sandbox_profile: orangeagent_sandbox::SandboxProfile,
    os_sandbox: Option<Arc<OsSandbox>>,
    memory_index: Option<Arc<SqliteSessionIndex>>,
    external_hooks: Option<Arc<ExternalHooksRunner>>,
    mcp_manager: Option<Arc<McpClientManager>>,
    lsp_manager: Option<Arc<LspManager>>,
    worktree_manager: Arc<WorktreeManager>,
    cron_scheduler: crate::cron::CronScheduler,
    sessions: Arc<Mutex<HashMap<String, Arc<ManagedSession>>>>,
}

struct DaemonTurnExecutor {
    runtime: Arc<DaemonRuntimeConfig>,
}

#[async_trait]
impl TurnExecutor for DaemonTurnExecutor {
    #[allow(clippy::too_many_lines)]
    async fn execute(&self, ctx: TurnContext) -> TurnOutcome {
        let session = {
            let guard = self
                .runtime
                .sessions
                .lock()
                .expect("daemon sessions mutex poisoned");
            guard.get(&ctx.session_id).cloned()
        };
        let Some(session) = session else {
            return TurnOutcome::Failed {
                error: format!("unknown daemon session `{}`", ctx.session_id),
                iterations: 0,
                total_usage: TokenUsage::default(),
            };
        };

        {
            let mut active = session
                .active_cancel
                .lock()
                .expect("active_cancel mutex poisoned");
            *active = Some(ctx.cancel.clone());
        }

        session.hub.publish(DaemonEvent::UserMessage {
            turn_id: ctx.turn_id.clone(),
            text: ctx.text.clone(),
        });

        let (mut messages, resume_checkpoint_sha): (Vec<Message>, Option<String>) = {
            let store = session.store.lock().expect("session store mutex poisoned");
            match store.branch_messages(None) {
                Ok(msgs) => {
                    let sha = if msgs.is_empty() {
                        None
                    } else {
                        latest_checkpoint_sha(&store)
                    };
                    (msgs, sha)
                }
                Err(err) => {
                    let msg = format!("failed to load session history: {err}");
                    *session
                        .active_cancel
                        .lock()
                        .expect("active_cancel mutex poisoned") = None;
                    session.hub.publish(DaemonEvent::SessionError {
                        message: msg.clone(),
                    });
                    return TurnOutcome::Failed {
                        error: msg,
                        iterations: 0,
                        total_usage: TokenUsage::default(),
                    };
                }
            }
        };
        let initial_len = messages.len();
        if let Some(sha) = resume_checkpoint_sha
            && let Some(drift_block) =
                detect_drift_for_sha(sha, self.runtime.workspace.root(), &self.runtime.data_dir)
                    .await
        {
            messages.push(Message::user(drift_block));
        }
        messages.push(Message::user(&ctx.text));

        let context_governance = session.context_governance.clone();
        let mut registry = ToolRegistry::new();
        orangeagent_harness::register_core_tools_with_session_runtime(
            &mut registry,
            session.workspace.clone(),
            orangeagent_harness::CoreToolsSessionRuntime {
                sandbox: self.runtime.os_sandbox.clone(),
                steer: Some(ctx.steer.clone()),
                bash_tracker: Some(session.bg_bash_tracker.clone()),
                bash_background_cancel: Some(session.bg_bash_cancel.clone()),
                bash_notification_tx: None,
                todo_tracker: Some(session.todo_tracker.clone()),
            },
        );
        orangeagent_harness::register_worktree_tools(
            &mut registry,
            Arc::clone(&self.runtime.worktree_manager),
        );
        crate::cron::register_cron_tools(
            &mut registry,
            self.runtime.cron_scheduler.clone(),
            session.session_id.clone(),
        );
        registry.register(Arc::new(CompactTool::new(
            context_governance.compaction_trigger(),
        )));
        let session_path = {
            let store = session.store.lock().expect("session store mutex poisoned");
            store.path().to_path_buf()
        };
        registry.register(Arc::new(ExpandSpanTool::new(Arc::new(
            JsonlSpanRecallSink::new(session_path),
        ))));
        registry.register(Arc::new(TaskGraphTool::new(TaskStore::new(
            self.runtime.workspace.root().join(".tasks"),
        ))));
        if let Some(index) = &self.runtime.memory_index {
            let (rewrite_provider, rewrite_model) = match (
                self.runtime.explore_provider.as_ref(),
                self.runtime.explore_model.as_deref(),
            ) {
                (Some(ep), Some(em)) => (Arc::clone(ep), em),
                (_, Some(em)) => (Arc::clone(&self.runtime.provider), em),
                (_, None) => (
                    Arc::clone(&self.runtime.provider),
                    self.runtime.model.as_str(),
                ),
            };
            registry.register(Arc::new(
                MemorySearchTool::new(Arc::clone(index))
                    .with_hybrid_rewrite(rewrite_provider, rewrite_model),
            ));
        }
        if let Some(mcp) = &self.runtime.mcp_manager {
            let _ = register_mcp_tools(&mut registry, Arc::clone(mcp), DEFAULT_MCP_LAZY_THRESHOLD);
        }

        let subagent_sink = Arc::new(ChannelSubagentSink::new(2, Some(ctx.steer.clone()), None));
        let bg_cancel = ctx.cancel.child_token();
        let hooks_factory = crate::subagent_bridge::build_approval_hooks_factory_with_profile(
            session.session_id.clone(),
            session.approval_broker.clone(),
            self.runtime.external_hooks.clone(),
            self.runtime.sandbox_profile,
        );
        let fork_snapshot = orangeagent_core::ForkSnapshotHandle::new();
        let mut sub_cfg = SubagentRuntimeConfig::new(
            session.workspace.clone(),
            Arc::clone(&self.runtime.provider),
            self.runtime.role_profile.clone(),
        )
        .with_worktree_manager(Arc::clone(&self.runtime.worktree_manager))
        .with_background_sink(subagent_sink)
        .with_background_cancel(bg_cancel)
        .with_write_hooks_factory(hooks_factory)
        .with_fork_snapshot(fork_snapshot.clone());
        if let Some(explore_prov) = &self.runtime.explore_provider {
            sub_cfg = sub_cfg.with_explore_provider(Arc::clone(explore_prov));
        }
        if let Some(sb) = &self.runtime.os_sandbox {
            sub_cfg = sub_cfg.with_sandbox(Arc::clone(sb));
        }
        let subagent = SubagentTool::new(sub_cfg);
        let ask_user = AskUserTool::new(session.ask_broker.clone());
        register_agent_tools(&mut registry, subagent, ask_user);

        let mut hooks = CompositeHook::new();
        if let Some(ext) = &self.runtime.external_hooks {
            hooks.push(Arc::clone(ext) as Arc<dyn orangeagent_core::AgentHook>);
        }
        hooks.push(Arc::new(orangeagent_harness::TodoNagHook::new(
            session.todo_tracker.clone(),
            ctx.steer.clone(),
        )));
        hooks.push(Arc::new(
            ApprovalGuardHook::new(
                session.session_id.clone(),
                self.runtime.workspace.root(),
                session.approval_broker.clone(),
                ctx.cancel.clone(),
            )
            .with_sandbox_profile(self.runtime.sandbox_profile),
        ));
        if let Some(lsp) = &self.runtime.lsp_manager {
            hooks.push(Arc::new(LspDiagnosticsHook::new(Arc::clone(lsp))));
        }

        let mut config = LoopConfig::new(&self.runtime.model);
        config.system = Some(self.runtime.system_prompt.clone());
        config.max_iterations = self.runtime.max_iterations;
        config.fallback_model = self.runtime.fallback_model.clone();
        config.model_profile = Some(self.runtime.role_profile.clone());

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
        let hub_for_events = Arc::clone(&session.hub);
        let forward_handle = tokio::spawn(async move {
            while let Some(event) = ev_rx.recv().await {
                hub_for_events.publish(DaemonEvent::Agent { event });
            }
        });

        let mut agent_loop =
            AgentLoop::new(Arc::clone(&self.runtime.provider), registry, hooks, config)
                .with_context_governance(context_governance.clone())
                .with_fork_snapshot(fork_snapshot);
        for (fb_model, fallback_prov) in &self.runtime.fallback_providers {
            agent_loop = agent_loop
                .with_fallback_target_provider(fb_model.clone(), Arc::clone(fallback_prov));
        }
        let outcome = agent_loop
            .run_turn(
                &ctx.turn_id,
                &mut messages,
                &ctx.steer,
                Some(&ev_tx),
                ctx.cancel,
            )
            .await;
        drop(ev_tx);

        let _ = forward_handle.await;

        {
            let mut active = session
                .active_cancel
                .lock()
                .expect("active_cancel mutex poisoned");
            *active = None;
        }

        let turn_usage = outcome_usage(&outcome);
        {
            let mut total = session.usage.lock().expect("usage mutex poisoned");
            total.accumulate(&turn_usage);
        }

        let compaction: Option<CompactionRecord> = context_governance.take_last_compaction();
        let assistant_checkpoint_sha = capture_post_turn_checkpoint(
            self.runtime.workspace.root(),
            &self.runtime.data_dir,
            &ctx.turn_id,
        )
        .await;
        let (active_leaf_id, persisted_sticky) = {
            let mut store = session.store.lock().expect("session store mutex poisoned");
            if let Err(err) = persist_turn_with_compaction(
                &mut store,
                &messages,
                initial_len,
                compaction.as_ref(),
                &self.runtime.model,
                turn_usage,
                None,
                assistant_checkpoint_sha.as_deref(),
            ) {
                session.hub.publish(DaemonEvent::SessionError {
                    message: format!("failed to persist turn messages: {err}"),
                });
            }
            if let Some(index) = &self.runtime.memory_index {
                let _ = index.index_session(&store, &self.runtime.pricing);
            }
            let sticky = store.latest_sticky_constraints(None).unwrap_or_default();
            (store.active_leaf_id().map(ToOwned::to_owned), sticky)
        };
        let sticky_constraints = if persisted_sticky.is_empty() {
            compaction
                .as_ref()
                .and_then(|c| c.sticky_ledger.as_ref())
                .map_or_default(|l| l.items.clone())
        } else {
            persisted_sticky
        };

        run_post_turn_memory_sync(
            self.runtime.workspace.root(),
            messages,
            &sticky_constraints,
            None,
        )
        .await;

        session.hub.publish(DaemonEvent::TurnCompleted {
            turn_id: ctx.turn_id,
            outcome: outcome.clone(),
            active_leaf_id,
        });

        outcome
    }
}

/// Production [`DaemonBackend`] backed by [`SpineScheduler`], `AgentLoop`, and
/// `JsonlSessionStore`.
pub struct CliDaemonBackend {
    runtime: Arc<DaemonRuntimeConfig>,
    data_dir: PathBuf,
    scheduler: SpineScheduler,
    reaper_cancel: CancellationToken,
    reaper_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

struct BackendInitParams<'a> {
    workspace: &'a std::path::Path,
    model: &'a str,
    explore_model: Option<&'a str>,
    fallback_model: Option<&'a str>,
    routing: &'a RoleRoutingArgs,
    cron_config: Option<&'a std::path::Path>,
    provider: ProviderArg,
    base_url: Option<&'a str>,
    api_key: Option<&'a str>,
    lsp: bool,
    sandbox: SandboxProfileArg,
    system: Option<&'a str>,
    max_iterations: usize,
    data_dir: Option<&'a std::path::Path>,
    vcr_replay: Option<&'a std::path::Path>,
    vcr_record: Option<&'a std::path::Path>,
    vcr_strict_hash: bool,
    tuning: ProviderTuningArgs,
    pools: PoolConfig,
}

impl CliDaemonBackend {
    pub async fn from_serve_args(args: &ServeArgs) -> Result<Arc<Self>, String> {
        let mut pools = PoolConfig::server_default();
        if let Some(user) = args.user_concurrency {
            pools.user_concurrency = user.max(1);
        }
        if let Some(system) = args.system_concurrency {
            pools.system_concurrency = system.max(1);
        }
        if let Some(shared) = args.shared_concurrency {
            pools.shared_concurrency = shared;
        }
        Self::from_init_params(BackendInitParams {
            workspace: &args.workspace,
            model: &args.model,
            explore_model: args.explore_model.as_deref(),
            fallback_model: args.fallback_model.as_deref(),
            routing: &args.routing,
            cron_config: args.cron_config.as_deref(),
            provider: args.provider,
            base_url: args.base_url.as_deref(),
            api_key: args.api_key.as_deref(),
            lsp: args.lsp,
            sandbox: args.sandbox,
            system: args.system.as_deref(),
            max_iterations: args.max_iterations,
            data_dir: args.data_dir.as_deref(),
            vcr_replay: args.vcr_replay.as_deref(),
            vcr_record: args.vcr_record.as_deref(),
            vcr_strict_hash: args.vcr_strict_hash,
            tuning: args.tuning.clone(),
            pools,
        })
        .await
    }

    pub async fn from_acp_args(args: &AcpArgs) -> Result<Arc<Self>, String> {
        Self::from_init_params(BackendInitParams {
            workspace: &args.workspace,
            model: &args.model,
            explore_model: args.explore_model.as_deref(),
            fallback_model: args.fallback_model.as_deref(),
            routing: &args.routing,
            cron_config: None,
            provider: args.provider,
            base_url: args.base_url.as_deref(),
            api_key: args.api_key.as_deref(),
            lsp: args.lsp,
            sandbox: args.sandbox,
            system: args.system.as_deref(),
            max_iterations: args.max_iterations,
            data_dir: args.data_dir.as_deref(),
            vcr_replay: args.vcr_replay.as_deref(),
            vcr_record: args.vcr_record.as_deref(),
            vcr_strict_hash: args.vcr_strict_hash,
            tuning: args.tuning.clone(),
            pools: PoolConfig::default(),
        })
        .await
    }

    async fn from_init_params(params: BackendInitParams<'_>) -> Result<Arc<Self>, String> {
        let workspace = WorkspaceContext::new(params.workspace)
            .map_err(|err| format!("invalid workspace `{}`: {err}", params.workspace.display()))?;
        let data_dir = params
            .data_dir
            .map_or_else(default_data_dir, std::path::Path::to_path_buf);
        let extensions = WorkspaceExtensions::discover(workspace.root(), Some(&data_dir));
        let workspace = extensions.apply_read_roots(workspace);
        let external_hooks = extensions.hook_runner().map(Arc::new);
        let provider_options = ProviderBuildOptions::from_tuning(&params.tuning, None);
        let provider = crate::runner::build_provider_with_options(
            params.provider,
            params.base_url,
            params.api_key,
            params.vcr_replay,
            params.vcr_record,
            params.vcr_strict_hash,
            &provider_options,
        )?;
        let routing_bundle = build_role_routing_bundle(
            params.provider,
            params.model,
            params.explore_model,
            params.fallback_model,
            params.routing,
            params.base_url,
            params.api_key,
            params.vcr_replay,
            params.vcr_strict_hash,
            &provider_options,
        )?;
        let lsp_manager = build_optional_lsp_manager(params.lsp, workspace.root());
        let mcp_manager = connect_optional_mcp(workspace.root(), &data_dir).await;
        let pricing = load_layered_pricing_catalog(&data_dir);
        let os_sandbox = init_optional_os_sandbox(workspace.root(), &data_dir, params.sandbox);
        let memory_index = open_optional_memory_index(&data_dir);
        let dynamic_ctx = DynamicSystemContext::from_runtime(
            workspace.root(),
            memory_index.as_deref(),
            mcp_manager.as_deref(),
        );
        let system_prompt = params.system.map_or_else(
            || compose_runtime_system_prompt(DEFAULT_SYSTEM_PROMPT, &extensions, &dynamic_ctx),
            ToOwned::to_owned,
        );
        let worktree_manager = Arc::new(WorktreeManager::with_defaults(workspace.root()));
        worktree_manager.prune_stale_on_startup().await;
        let cron_path = params
            .cron_config
            .map_or_else(|| data_dir.join("cron.json"), std::path::Path::to_path_buf);
        let cron_scheduler =
            crate::cron::CronScheduler::load_or_empty(&cron_path, data_dir.join("locks"))?;

        let runtime = Arc::new(DaemonRuntimeConfig {
            workspace,
            data_dir: data_dir.clone(),
            model: params.model.to_owned(),
            explore_model: params.explore_model.map(ToOwned::to_owned),
            fallback_model: params.fallback_model.map(ToOwned::to_owned),
            role_profile: routing_bundle.profile,
            explore_provider: routing_bundle.explore_provider,
            compactor_provider: routing_bundle.compactor_provider,
            compactor_model: routing_bundle.compactor_model,
            fallback_providers: routing_bundle.fallback_providers,
            provider,
            system_prompt,
            max_iterations: params.max_iterations.max(1),
            pricing,
            sandbox_profile: params.sandbox.guard_profile(),
            os_sandbox,
            memory_index,
            external_hooks,
            mcp_manager,
            lsp_manager,
            worktree_manager,
            cron_scheduler,
            sessions: Arc::new(Mutex::new(HashMap::new())),
        });

        let executor = Arc::new(DaemonTurnExecutor {
            runtime: Arc::clone(&runtime),
        });
        let scheduler = SpineScheduler::new(
            executor,
            SchedulerConfig {
                pools: params.pools,
                ..SchedulerConfig::server_default()
            },
        );
        let reaper_cancel = CancellationToken::new();
        let reaper_handle = scheduler.spawn_lane_reaper(reaper_cancel.clone());

        Ok(Arc::new(Self {
            runtime,
            data_dir,
            scheduler,
            reaper_cancel,
            reaper_handle: Mutex::new(Some(reaper_handle)),
        }))
    }

    pub fn cron_scheduler(&self) -> &crate::cron::CronScheduler {
        &self.runtime.cron_scheduler
    }

    pub async fn shutdown(&self) {
        self.reaper_cancel.cancel();
        let reaper = self
            .reaper_handle
            .lock()
            .expect("reaper_handle mutex poisoned")
            .take();
        if let Some(handle) = reaper {
            let _ = handle.await;
        }
        {
            let guard = self
                .runtime
                .sessions
                .lock()
                .expect("daemon sessions mutex poisoned");
            for session in guard.values() {
                session.bg_bash_cancel.cancel();
            }
        }
        self.scheduler.shutdown(Some(Duration::from_secs(5))).await;
        if let Some(mcp) = &self.runtime.mcp_manager {
            mcp.close_all().await;
        }
        self.runtime.worktree_manager.cleanup_all().await;
    }

    /// Submit a scheduled `Origin::Cron` turn and await its completion.
    pub async fn submit_cron_turn(&self, session_id: &str, text: &str) -> Result<(), String> {
        validate_session_id(session_id).map_err(|err| err.message)?;
        let _ = self
            .get_or_load_session(session_id)
            .map_err(|err| err.message)?;
        let handle = self
            .scheduler
            .submit(TurnRequest::cron(session_id, text))
            .map_err(|err| err.to_string())?;
        handle.wait().await.map_err(|err| err.to_string())?;
        Ok(())
    }

    fn session_path(&self, session_id: &str) -> PathBuf {
        self.data_dir
            .join("sessions")
            .join(format!("{session_id}.jsonl"))
    }

    fn get_or_load_session(
        &self,
        session_id: &str,
    ) -> Result<Arc<ManagedSession>, DaemonHttpError> {
        validate_session_id(session_id)?;
        {
            let guard = self
                .runtime
                .sessions
                .lock()
                .expect("daemon sessions mutex poisoned");
            if let Some(existing) = guard.get(session_id) {
                return Ok(Arc::clone(existing));
            }
        }

        let path = self.session_path(session_id);
        let session = Arc::new(
            ManagedSession::open(session_id.to_owned(), &path, &self.runtime)
                .map_err(DaemonHttpError::internal)?,
        );
        let mut guard = self
            .runtime
            .sessions
            .lock()
            .expect("daemon sessions mutex poisoned");
        let entry = guard
            .entry(session_id.to_owned())
            .or_insert_with(|| Arc::clone(&session));
        Ok(Arc::clone(entry))
    }

    fn get_existing_session(
        &self,
        session_id: &str,
    ) -> Result<Arc<ManagedSession>, DaemonHttpError> {
        validate_session_id(session_id)?;
        let guard = self
            .runtime
            .sessions
            .lock()
            .expect("daemon sessions mutex poisoned");
        guard
            .get(session_id)
            .cloned()
            .ok_or_else(|| DaemonHttpError::not_found(format!("session `{session_id}` not found")))
    }

    fn build_snapshot(&self, sess: &ManagedSession) -> Result<SessionSnapshot, DaemonHttpError> {
        let (status, last_seq, pending_approvals, pending_questions) = sess.hub.state_snapshot();
        let (active_leaf_id, messages) = {
            let store = sess.store.lock().expect("session store mutex poisoned");
            let leaf = store.active_leaf_id().map(ToOwned::to_owned);
            let msgs = store
                .branch_messages(None)
                .map_err(|err| DaemonHttpError::internal(format!("load messages: {err}")))?;
            (leaf, msgs)
        };
        let usage = *sess.usage.lock().expect("usage mutex poisoned");
        Ok(SessionSnapshot {
            session_id: sess.session_id.clone(),
            workspace_root: self.runtime.workspace.root().display().to_string(),
            model: self.runtime.model.clone(),
            active_leaf_id,
            status,
            last_seq,
            messages,
            usage,
            pending_approvals,
            pending_questions,
        })
    }
}

#[async_trait]
impl DaemonBackend for CliDaemonBackend {
    async fn health(&self) -> HealthResponse {
        let active_sessions = self
            .runtime
            .sessions
            .lock()
            .expect("daemon sessions mutex poisoned")
            .len();
        let stats = self.scheduler.pool_stats();
        HealthResponse {
            status: "ok".to_owned(),
            pid: std::process::id(),
            active_sessions,
            user_in_flight: stats.user_in_flight,
            system_in_flight: stats.system_in_flight,
        }
    }

    async fn list_sessions(&self) -> Result<Vec<SessionSummary>, DaemonHttpError> {
        let sessions: Vec<Arc<ManagedSession>> = {
            let guard = self
                .runtime
                .sessions
                .lock()
                .expect("daemon sessions mutex poisoned");
            guard.values().cloned().collect()
        };
        let mut summaries = Vec::with_capacity(sessions.len());
        for sess in sessions {
            let (status, last_seq, _, _) = sess.hub.state_snapshot();
            let message_count = {
                let store = sess.store.lock().expect("session store mutex poisoned");
                store.branch_messages(None).map_or(0, |m| m.len())
            };
            summaries.push(SessionSummary {
                session_id: sess.session_id.clone(),
                workspace_root: self.runtime.workspace.root().display().to_string(),
                model: self.runtime.model.clone(),
                status,
                last_seq,
                message_count,
            });
        }
        summaries.sort_by(|a, b| a.session_id.cmp(&b.session_id));
        Ok(summaries)
    }

    async fn create_session(
        &self,
        req: CreateSessionRequest,
    ) -> Result<SessionSnapshot, DaemonHttpError> {
        let session_id = req.session_id.unwrap_or_else(generate_session_id);
        let sess = self.get_or_load_session(&session_id)?;
        self.build_snapshot(&sess)
    }

    async fn get_session(&self, session_id: &str) -> Result<SessionSnapshot, DaemonHttpError> {
        let sess = self.get_or_load_session(session_id)?;
        self.build_snapshot(&sess)
    }

    async fn subscribe_events(
        &self,
        session_id: &str,
        after_seq: u64,
    ) -> Result<(Vec<SequencedEvent>, broadcast::Receiver<SequencedEvent>), DaemonHttpError> {
        let sess = self.get_existing_session(session_id)?;
        Ok(sess.hub.subscribe_from(after_seq))
    }

    async fn submit_turn(
        &self,
        session_id: &str,
        req: SubmitTurnRequest,
    ) -> Result<SubmitTurnResponse, DaemonHttpError> {
        if req.text.trim().is_empty() {
            return Err(DaemonHttpError::bad_request("turn text must not be empty"));
        }
        let _ = self.get_or_load_session(session_id)?;
        let turn_req = TurnRequest::user(session_id, req.text).with_busy_policy(req.busy_policy);
        let handle = self
            .scheduler
            .submit(turn_req)
            .map_err(|err| DaemonHttpError::conflict(err.to_string()))?;
        tokio::spawn(async move {
            let _ = handle.wait().await;
        });
        Ok(SubmitTurnResponse {
            session_id: session_id.to_owned(),
            accepted: true,
        })
    }

    async fn interrupt_turn(&self, session_id: &str) -> Result<(), DaemonHttpError> {
        let sess = self.get_existing_session(session_id)?;
        let cancel = sess
            .active_cancel
            .lock()
            .expect("active_cancel mutex poisoned")
            .clone();
        if let Some(token) = cancel {
            token.cancel();
        }
        Ok(())
    }

    async fn reply_approval(
        &self,
        session_id: &str,
        approval_id: u64,
        reply: ApprovalReply,
    ) -> Result<(), DaemonHttpError> {
        let sess = self.get_existing_session(session_id)?;
        sess.hub.resolve_approval(approval_id, reply)
    }

    async fn reply_question(
        &self,
        session_id: &str,
        question_id: u64,
        reply: QuestionReply,
    ) -> Result<(), DaemonHttpError> {
        let sess = self.get_existing_session(session_id)?;
        sess.hub.resolve_question(question_id, reply)
    }
}

fn validate_session_id(session_id: &str) -> Result<(), DaemonHttpError> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(DaemonHttpError::bad_request(
            "invalid session_id: must be 1..=128 ASCII alphanumeric, '-' or '_' characters",
        ));
    }
    Ok(())
}

fn generate_session_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    format!("sess-{millis}")
}

/// Resolve the default Unix Domain Socket path for `serve` and `attach`.
pub fn default_socket_path(data_dir: Option<&std::path::Path>) -> PathBuf {
    let base = data_dir.map_or_else(default_data_dir, std::path::Path::to_path_buf);
    base.join("orangeagent.sock")
}

/// Run `orangeagent serve` until `cancel` is triggered.
pub async fn run_serve(args: &ServeArgs, cancel: CancellationToken) -> Result<(), String> {
    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
    let socket_path = args
        .socket
        .clone()
        .unwrap_or_else(|| default_socket_path(Some(&data_dir)));
    let lock_path = data_dir.join("daemon.lock");

    let backend = CliDaemonBackend::from_serve_args(args).await?;
    let handle = DaemonServer::start(
        backend.clone(),
        DaemonConfig {
            socket_path: Some(socket_path.clone()),
            tcp_addr: args.listen,
            lock_path: Some(lock_path),
        },
    )
    .await
    .map_err(|err| format!("failed to start daemon: {err}"))?;

    eprintln!(
        "orangeagent daemon listening on unix://{}",
        socket_path.display()
    );
    if let Some(addr) = handle.tcp_addr() {
        eprintln!("orangeagent daemon also listening on http://{addr}");
    }

    eprintln!("orangeagent cron scheduler active (runtime + file)");
    let cron_handle = Some(
        backend
            .cron_scheduler()
            .clone()
            .spawn(backend.clone(), cancel.clone()),
    );

    cancel.cancelled().await;
    eprintln!("orangeagent daemon shutting down...");
    if let Some(cron) = cron_handle {
        let _ = cron.await;
    }
    backend.shutdown().await;
    handle.shutdown().await;
    Ok(())
}

/// Run `orangeagent acp` over stdio JSON-RPC 2.0 until EOF or `cancel`.
pub async fn run_acp(args: &AcpArgs, cancel: CancellationToken) -> Result<(), String> {
    let backend = CliDaemonBackend::from_acp_args(args).await?;
    let res = serve_acp_stdio(
        tokio::io::stdin(),
        tokio::io::stdout(),
        backend.clone(),
        cancel,
    )
    .await
    .map_err(|err| format!("ACP server error: {err}"));
    backend.shutdown().await;
    res
}

#[cfg(test)]
mod tests {
    use orangeagent_spine::BusyPolicy;
    use orangeagent_spine::transport::DaemonClient;

    use super::*;
    use crate::cli::ProviderArg;

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn daemon_serve_and_attach_vcr_roundtrip() {
        let ws = tempfile::tempdir().expect("ws");
        let data = tempfile::tempdir().expect("data");
        let cassette_path = data.path().join("cassette.jsonl");
        let cassette = orangeagent_ai::VcrCassette {
            interactions: vec![orangeagent_ai::VcrInteraction {
                request_hash: "any".to_owned(),
                model: "gpt-4o-mini".to_owned(),
                initial_error: None,
                items: vec![
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::TextDelta {
                            text: "Hello from daemon!".to_owned(),
                        },
                    },
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::Done {
                            reason: orangeagent_ai::FinishReason::Stop,
                        },
                    },
                ],
            }],
        };
        cassette.save_jsonl(&cassette_path).expect("write cassette");

        let sock_path = data.path().join("test.sock");
        let lock_path = data.path().join("daemon.lock");
        let args = ServeArgs {
            workspace: ws.path().to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            explore_model: None,
            fallback_model: None,
            provider: ProviderArg::OpenaiChat,
            base_url: None,
            api_key: None,
            tuning: ProviderTuningArgs::default(),
            routing: RoleRoutingArgs::default(),
            lsp: false,
            sandbox: SandboxProfileArg::default(),
            system: None,
            max_iterations: 4,
            data_dir: Some(data.path().to_path_buf()),
            socket: Some(sock_path.clone()),
            listen: None,
            cron_config: None,
            vcr_replay: Some(cassette_path),
            vcr_record: None,
            vcr_strict_hash: false,
            user_concurrency: None,
            system_concurrency: None,
            shared_concurrency: None,
        };

        let backend = CliDaemonBackend::from_serve_args(&args)
            .await
            .expect("build backend");
        let pool_stats = backend.scheduler.pool_stats();
        assert_eq!(pool_stats.user_capacity, 6);
        assert_eq!(pool_stats.system_capacity, 2);
        assert_eq!(pool_stats.shared_capacity, 2);
        let handle = DaemonServer::start(
            backend.clone(),
            DaemonConfig {
                socket_path: Some(sock_path.clone()),
                tcp_addr: None,
                lock_path: Some(lock_path),
            },
        )
        .await
        .expect("start server");

        let client_a = DaemonClient::unix(&sock_path);
        let client_b = DaemonClient::unix(&sock_path);

        let bad_err = client_a
            .create_session(Some("../evil".to_owned()))
            .await
            .expect_err("path traversal session_id must fail");
        assert!(matches!(
            bad_err,
            orangeagent_spine::transport::DaemonClientError::Http { status: 400, .. }
        ));

        let snap = client_a
            .create_session(Some("demo".to_owned()))
            .await
            .expect("create session");
        assert_eq!(snap.session_id, "demo");

        let mut stream_a = client_a.subscribe_events("demo", 0).await.expect("sse a");
        let mut stream_b = client_b.subscribe_events("demo", 0).await.expect("sse b");

        client_a
            .submit_turn("demo", "say hi", BusyPolicy::Append)
            .await
            .expect("submit turn");

        let mut completed_a = false;
        let mut completed_b = false;
        for _ in 0..20 {
            if !completed_a
                && let Some(ev) = stream_a.next_event().await.expect("next a")
                && matches!(ev.event, DaemonEvent::TurnCompleted { .. })
            {
                completed_a = true;
            }
            if !completed_b
                && let Some(ev) = stream_b.next_event().await.expect("next b")
                && matches!(ev.event, DaemonEvent::TurnCompleted { .. })
            {
                completed_b = true;
            }
            if completed_a && completed_b {
                break;
            }
        }
        assert!(completed_a && completed_b);

        let final_snap = client_b.get_session("demo").await.expect("get session");
        assert!(final_snap.messages.len() >= 2);

        backend.shutdown().await;
        handle.shutdown().await;
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn acp_vcr_roundtrip() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let ws = tempfile::tempdir().expect("ws");
        let data = tempfile::tempdir().expect("data");
        let cassette_path = data.path().join("acp_cassette.jsonl");
        let cassette = orangeagent_ai::VcrCassette {
            interactions: vec![orangeagent_ai::VcrInteraction {
                request_hash: "any".to_owned(),
                model: "gpt-4o-mini".to_owned(),
                initial_error: None,
                items: vec![
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::TextDelta {
                            text: "Hello from ACP!".to_owned(),
                        },
                    },
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::Done {
                            reason: orangeagent_ai::FinishReason::Stop,
                        },
                    },
                ],
            }],
        };
        cassette.save_jsonl(&cassette_path).expect("write cassette");

        let args = AcpArgs {
            workspace: ws.path().to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            explore_model: None,
            fallback_model: None,
            provider: ProviderArg::OpenaiChat,
            base_url: None,
            api_key: None,
            tuning: ProviderTuningArgs::default(),
            routing: RoleRoutingArgs::default(),
            lsp: false,
            sandbox: SandboxProfileArg::default(),
            system: None,
            max_iterations: 4,
            data_dir: Some(data.path().to_path_buf()),
            vcr_replay: Some(cassette_path),
            vcr_record: None,
            vcr_strict_hash: false,
        };
        let backend = CliDaemonBackend::from_acp_args(&args)
            .await
            .expect("build acp backend");

        let (mut client_tx, server_rx) = tokio::io::duplex(64 * 1024);
        let (server_tx, client_rx) = tokio::io::duplex(64 * 1024);
        let cancel = CancellationToken::new();
        let server_task = tokio::spawn(serve_acp_stdio(
            server_rx,
            server_tx,
            backend.clone(),
            cancel.clone(),
        ));

        let mut lines = BufReader::new(client_rx).lines();
        for msg in [
            serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": 1 } }),
            serde_json::json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": { "sessionId": "acp-demo" } }),
        ] {
            client_tx
                .write_all(format!("{msg}\n").as_bytes())
                .await
                .expect("write rpc");
            client_tx.flush().await.expect("flush rpc");
            let _ = lines.next_line().await.expect("read resp");
        }

        let prompt_msg = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": "acp-demo",
                "prompt": [{ "type": "text", "text": "say hi" }]
            }
        });
        client_tx
            .write_all(format!("{prompt_msg}\n").as_bytes())
            .await
            .expect("write prompt");
        client_tx.flush().await.expect("flush prompt");

        let mut saw_chunk = false;
        let mut saw_end_turn = false;
        for _ in 0..10 {
            let line = lines
                .next_line()
                .await
                .expect("read line")
                .expect("some line");
            let val: serde_json::Value = serde_json::from_str(&line).expect("json");
            if val.get("method").and_then(|m| m.as_str()) == Some("session/update")
                && val["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && val["params"]["update"]["content"]["text"] == "Hello from ACP!"
            {
                saw_chunk = true;
            }
            if val.get("id") == Some(&serde_json::json!(3)) {
                assert_eq!(val["result"]["stopReason"], "end_turn");
                saw_end_turn = true;
                break;
            }
        }
        assert!(saw_chunk && saw_end_turn);

        cancel.cancel();
        let _ = server_task.await;
        backend.shutdown().await;
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    async fn audit2_daemon_sessions_isolate_read_file_tracker_and_blind_edit() {
        let ws = tempfile::tempdir().expect("ws");
        let data = tempfile::tempdir().expect("data");
        std::fs::write(ws.path().join("lib.rs"), "pub fn answer() -> i32 { 42 }\n")
            .expect("write lib.rs");

        let tool_call_interaction = |id: &str, name: &str, args: &str| {
            orangeagent_ai::VcrInteraction {
                request_hash: "any".to_owned(),
                model: "gpt-4o-mini".to_owned(),
                initial_error: None,
                items: vec![
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::ToolCallStart {
                            index: 0,
                            id: id.to_owned(),
                            name: name.to_owned(),
                        },
                    },
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: args.to_owned(),
                        },
                    },
                    orangeagent_ai::VcrItem::Event {
                        event: orangeagent_ai::StreamEvent::Done {
                            reason: orangeagent_ai::FinishReason::ToolCalls,
                        },
                    },
                ],
            }
        };
        let text_interaction = |msg: &str| orangeagent_ai::VcrInteraction {
            request_hash: "any".to_owned(),
            model: "gpt-4o-mini".to_owned(),
            initial_error: None,
            items: vec![
                orangeagent_ai::VcrItem::Event {
                    event: orangeagent_ai::StreamEvent::TextDelta {
                        text: msg.to_owned(),
                    },
                },
                orangeagent_ai::VcrItem::Event {
                    event: orangeagent_ai::StreamEvent::Done {
                        reason: orangeagent_ai::FinishReason::Stop,
                    },
                },
            ],
        };

        let cassette_path = data.path().join("audit2_h11.jsonl");
        let cassette = orangeagent_ai::VcrCassette {
            interactions: vec![
                // sess-a turn 1: reads lib.rs
                tool_call_interaction("ca1", "read", r#"{"path":"lib.rs"}"#),
                text_interaction("done a1"),
                // sess-b turn 1: reads lib.rs for the FIRST time in sess-b
                tool_call_interaction("cb1", "read", r#"{"path":"lib.rs"}"#),
                text_interaction("done b1"),
                // sess-a turn 2: re-reads lib.rs in SAME session (must still stub)
                tool_call_interaction("ca2", "read", r#"{"path":"lib.rs"}"#),
                text_interaction("done a2"),
                // sess-c turn 1: blind edit without reading lib.rs (must be rejected)
                tool_call_interaction(
                    "cc1",
                    "edit",
                    r#"{"path":"lib.rs","old_text":"42","new_text":"99"}"#,
                ),
                text_interaction("done c1"),
            ],
        };
        cassette.save_jsonl(&cassette_path).expect("write cassette");

        let sock_path = data.path().join("h11.sock");
        let lock_path = data.path().join("h11.lock");
        let args = ServeArgs {
            workspace: ws.path().to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            explore_model: None,
            fallback_model: None,
            provider: ProviderArg::OpenaiChat,
            base_url: None,
            api_key: None,
            tuning: ProviderTuningArgs::default(),
            routing: RoleRoutingArgs::default(),
            lsp: false,
            sandbox: SandboxProfileArg::default(),
            system: None,
            max_iterations: 4,
            data_dir: Some(data.path().to_path_buf()),
            socket: Some(sock_path.clone()),
            listen: None,
            cron_config: None,
            vcr_replay: Some(cassette_path),
            vcr_record: None,
            vcr_strict_hash: false,
            user_concurrency: None,
            system_concurrency: None,
            shared_concurrency: None,
        };

        let backend = CliDaemonBackend::from_serve_args(&args)
            .await
            .expect("build backend");
        let handle = DaemonServer::start(
            backend.clone(),
            DaemonConfig {
                socket_path: Some(sock_path.clone()),
                tcp_addr: None,
                lock_path: Some(lock_path),
            },
        )
        .await
        .expect("start server");

        let client = DaemonClient::unix(&sock_path);
        for sid in ["sess-a", "sess-b", "sess-c"] {
            client
                .create_session(Some(sid.to_owned()))
                .await
                .expect("create session");
        }

        let run_and_wait = |sid: &str, text: &str| {
            let client = DaemonClient::unix(&sock_path);
            let sid = sid.to_owned();
            let text = text.to_owned();
            async move {
                let mut stream = client.subscribe_events(&sid, 0).await.expect("sse");
                // Drain prior TurnCompleted events before submitting the new turn.
                let prev_snap = client.get_session(&sid).await.expect("snap");
                let prev_len = prev_snap.messages.len();
                client
                    .submit_turn(&sid, &text, BusyPolicy::Append)
                    .await
                    .expect("submit");
                for _ in 0..40 {
                    if let Some(ev) = stream.next_event().await.expect("next")
                        && matches!(ev.event, DaemonEvent::TurnCompleted { .. })
                    {
                        let snap = client.get_session(&sid).await.expect("final snap");
                        if snap.messages.len() > prev_len {
                            return snap;
                        }
                    }
                }
                panic!("session {sid} did not complete turn");
            }
        };

        let find_tool_result = |snap: &SessionSnapshot, call_id: &str| -> (String, bool) {
            for msg in &snap.messages {
                for block in &msg.content {
                    if let orangeagent_ai::ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                    } = block
                        && tool_call_id == call_id
                    {
                        return (content.clone(), *is_error);
                    }
                }
            }
            panic!("missing tool result for {call_id}");
        };

        let snap_a1 = run_and_wait("sess-a", "read lib.rs").await;
        let (res_a1, err_a1) = find_tool_result(&snap_a1, "ca1");
        assert!(!err_a1 && res_a1.contains("answer()"));

        let snap_b1 = run_and_wait("sess-b", "read lib.rs").await;
        let (res_b1, err_b1) = find_tool_result(&snap_b1, "cb1");
        assert!(
            !err_b1 && !res_b1.contains("FILE_UNCHANGED_STUB") && res_b1.contains("answer()"),
            "session B first read must return full content, got: {res_b1}"
        );

        let snap_a2 = run_and_wait("sess-a", "read lib.rs again").await;
        let (res_a2, err_a2) = find_tool_result(&snap_a2, "ca2");
        assert!(
            !err_a2 && res_a2.contains("FILE_UNCHANGED_STUB"),
            "session A repeat read must still return FILE_UNCHANGED_STUB, got: {res_a2}"
        );

        let snap_c1 = run_and_wait("sess-c", "blind edit lib.rs").await;
        let (res_c1, err_c1) = find_tool_result(&snap_c1, "cc1");
        assert!(
            err_c1 && res_c1.contains("before reading it"),
            "session C blind edit must be rejected, got err={err_c1}: {res_c1}"
        );

        backend.shutdown().await;
        handle.shutdown().await;
    }
}
