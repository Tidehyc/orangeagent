use std::collections::VecDeque;
use std::io::{self, Stdout};
use std::sync::Arc;
use std::time::Duration;

use crossterm::cursor::Show;
use crossterm::event::{Event, EventStream, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use futures::StreamExt as _;
use orangeagent_ai::{LlmProvider, Message, PricingCatalog};
use orangeagent_context::CompactionRecord;
use orangeagent_core::{
    AgentEvent, AgentLoop, CompositeHook, LoopConfig, SpanRecallSink, SteerQueue, ToolRegistry,
    TurnOutcome,
};
use orangeagent_harness::{
    AskUserBroker, AskUserId, AskUserRequest, AskUserTool, BackgroundSubagentReport,
    BackgroundSubagentSink, CompactTool, DEFAULT_MCP_LAZY_THRESHOLD, ExpandSpanTool,
    ExternalHooksRunner, LspDiagnosticsHook, LspManager, McpClientManager, PendingQuestion,
    QuestionOption, SubagentRuntimeConfig, SubagentTool, WorkspaceContext, WorkspaceExtensions,
    WorktreeManager, register_agent_tools, register_mcp_tools,
};
use orangeagent_sandbox::{
    ApprovalBroker, ApprovalDecision, ApprovalId, ApprovalRequest, OsSandbox, PendingApproval,
    RiskCategory,
};
use orangeagent_spine::transport::{
    ApprovalChoiceDto, DaemonClient, DaemonEndpoint, DaemonEvent, PendingApprovalInfo,
    PendingQuestionInfo, QuestionReply,
};
use orangeagent_spine::{
    BusyPolicy, JsonlSpanRecallSink, MemorySearchTool, OriginPools, PoolConfig, SqliteSessionIndex,
    TaskGraphTool, TaskStore,
};
use ratatui::backend::CrosstermBackend;
use ratatui::text::{Line, Span};
use ratatui::{Terminal, TerminalOptions, Viewport};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::approval_hook::ApprovalGuardHook;
use crate::cli::{AttachArgs, TuiArgs};
use crate::daemon::default_socket_path;
use crate::runner::{
    DEFAULT_SYSTEM_PROMPT, DynamicSystemContext, ProviderBuildOptions,
    build_context_governance_with_compactor, build_optional_lsp_manager,
    build_provider_with_options, build_role_routing_bundle, compose_runtime_system_prompt,
    connect_optional_mcp, detect_session_resume_drift, init_optional_os_sandbox,
    load_layered_pricing_catalog, make_turn_id, open_optional_memory_index, outcome_usage,
};
use crate::subagent_bridge::TuiSubagentSink;
use crate::tui::state::{TuiAction, TuiState};
use crate::tui::time_machine::{
    BranchRequest, TimeMachine, TreeViewMode, default_data_dir, extract_tracked_files,
};
use crate::tui::view::{build_welcome_card, flush_scrollback, render_frame};

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), Show);
        let _ = disable_raw_mode();
    }
}

struct TurnCompletion {
    messages: Vec<Message>,
    initial_len: usize,
    turn_id: String,
    user_checkpoint_sha: Option<String>,
    compaction: Option<CompactionRecord>,
    outcome: TurnOutcome,
}

/// Launch the interactive `ratatui` Inline Viewport TUI.
///
/// Strictly avoids Alternate Screen and mouse capture so native terminal
/// scrollback, search, and text selection continue to work normally.
#[allow(clippy::too_many_lines)]
pub async fn run_tui(args: &TuiArgs) -> Result<(), String> {
    let workspace = WorkspaceContext::new(&args.workspace)
        .map_err(|err| format!("invalid workspace `{}`: {err}", args.workspace.display()))?;

    let lsp_manager = build_optional_lsp_manager(args.lsp, workspace.root());

    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
    let extensions = WorkspaceExtensions::discover(workspace.root(), Some(&data_dir));
    let workspace = extensions.apply_read_roots(workspace);
    let external_hooks = extensions.hook_runner().map(Arc::new);
    let mcp_manager = connect_optional_mcp(workspace.root(), &data_dir).await;
    let mut time_machine =
        TimeMachine::open_for_tui(workspace.root(), args.session.as_deref(), &data_dir)?;
    let mut messages = time_machine.load_active_messages()?;

    let session_id = time_machine.session_id();
    let provider_options =
        ProviderBuildOptions::from_tuning(&args.tuning, Some(session_id.clone()));
    let provider = build_provider_with_options(
        args.provider,
        args.base_url.as_deref(),
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        args.vcr_record.as_deref(),
        args.vcr_strict_hash,
        &provider_options,
    )?;
    let routing_bundle = build_role_routing_bundle(
        args.provider,
        &args.model,
        args.explore_model.as_deref(),
        args.fallback_model.as_deref(),
        &args.routing,
        args.base_url.as_deref(),
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        args.vcr_strict_hash,
        &provider_options,
    )?;
    let session_label = Some(time_machine.session_path().display().to_string());

    let (broker, mut approval_rx) = ApprovalBroker::channel();
    let (ask_broker, mut question_rx) = AskUserBroker::channel();
    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let (subagent_tx, mut subagent_rx) = mpsc::unbounded_channel::<BackgroundSubagentReport>();
    let pools = OriginPools::new(PoolConfig::default());
    let subagent_sink: Arc<dyn BackgroundSubagentSink> =
        Arc::new(TuiSubagentSink::new(pools, subagent_tx));
    let worktree_manager = Arc::new(WorktreeManager::with_defaults(workspace.root()));
    worktree_manager.prune_stale_on_startup().await;
    let worktree_cleanup = Arc::clone(&worktree_manager);
    let bg_subagent_cancel = CancellationToken::new();
    let steer = Arc::new(SteerQueue::new());

    let pricing = load_layered_pricing_catalog(&data_dir);
    let os_sandbox = init_optional_os_sandbox(workspace.root(), &data_dir, args.sandbox);
    let memory_index = open_optional_memory_index(&data_dir);
    let dynamic_ctx = DynamicSystemContext::from_runtime(
        workspace.root(),
        memory_index.as_deref(),
        mcp_manager.as_deref(),
    );
    let system_prompt = args.system.clone().unwrap_or_else(|| {
        compose_runtime_system_prompt(DEFAULT_SYSTEM_PROMPT, &extensions, &dynamic_ctx)
    });
    let max_iterations = args.max_iterations.max(1);
    let viewport_height = args.viewport_height.clamp(8, 24);

    let _guard =
        TerminalGuard::enter().map_err(|err| format!("failed to enter raw mode: {err}"))?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Inline(viewport_height),
        },
    )
    .map_err(|err| format!("failed to initialize inline viewport terminal: {err}"))?;

    let mut state = TuiState::new(
        &args.model,
        workspace.root().display().to_string(),
        session_label.clone(),
    );
    state.set_pricing(pricing.clone());
    state.set_active_leaf(time_machine.active_leaf_id().map(ToOwned::to_owned));
    state.set_shadow_git_enabled(time_machine.has_shadow_git());

    let term_width = terminal.size().map_or(80, |size| size.width);
    push_startup_scrollback(
        &extensions,
        mcp_manager.as_deref(),
        &mut state,
        messages.len(),
        term_width,
    );
    let initial_lines = state.drain_scrollback();
    flush_scrollback(&mut terminal, &initial_lines)
        .map_err(|err| format!("failed to render startup banner: {err}"))?;
    terminal
        .draw(|frame| render_frame(&state, frame))
        .map_err(|err| format!("failed to draw initial frame: {err}"))?;

    let context_governance = build_context_governance_with_compactor(
        Arc::clone(&provider),
        &args.model,
        routing_bundle.compactor_provider,
        routing_bundle.compactor_model.as_deref(),
        &pricing,
        &data_dir,
    )
    .with_on_compaction(Arc::new({
        let ws = workspace.clone();
        move || ws.read_tracker().clear_ranges()
    }));
    let bg_bash_tracker = orangeagent_harness::BackgroundBashTracker::new();
    let bg_bash_cancel = CancellationToken::new();
    let (bg_bash_tx, mut bg_bash_rx) = mpsc::unbounded_channel::<String>();
    let todo_tracker = orangeagent_harness::TodoTracker::new();

    let loop_res = run_event_loop(
        &mut terminal,
        &mut state,
        EventLoopCtx {
            workspace,
            data_dir,
            provider,
            broker,
            ask_broker,
            worktree_manager,
            subagent_sink,
            bg_subagent_cancel,
            bg_bash_tracker,
            bg_bash_cancel,
            bg_bash_tx,
            todo_tracker,
            context_governance,
            span_recall: Some(Arc::new(JsonlSpanRecallSink::new(
                time_machine.session_path(),
            ))),
            pricing,
            sandbox_profile: args.sandbox.guard_profile(),
            os_sandbox,
            memory_index,
            external_hooks,
            lsp_manager,
            mcp_manager,
            steer,
            event_tx,
            role_profile: routing_bundle.profile,
            explore_provider: routing_bundle.explore_provider,
            fallback_providers: routing_bundle.fallback_providers,
            model: args.model.clone(),
            explore_model: args.explore_model.clone(),
            fallback_model: args.fallback_model.clone(),
            system_prompt,
            max_iterations,
            session_id,
        },
        &mut messages,
        &mut time_machine,
        &mut event_rx,
        &mut approval_rx,
        &mut question_rx,
        &mut subagent_rx,
        &mut bg_bash_rx,
    )
    .await;

    worktree_cleanup.cleanup_all().await;
    let _ = cleanup_inline_viewport(&mut terminal);
    loop_res
}

fn push_startup_scrollback(
    extensions: &WorkspaceExtensions,
    mcp_manager: Option<&McpClientManager>,
    state: &mut TuiState,
    message_count: usize,
    term_width: u16,
) {
    for line in build_welcome_card(state, message_count, term_width) {
        state.push_scrollback_line(line);
    }
    let mcp_tools = mcp_manager.map_or(0, McpClientManager::total_tools);
    if !extensions.instructions.is_empty()
        || !extensions.skills.is_empty()
        || !extensions.hooks.is_empty()
        || mcp_tools > 0
    {
        let mcp_mode = if mcp_tools > DEFAULT_MCP_LAZY_THRESHOLD {
            "lazy"
        } else {
            "direct"
        };
        state.push_scrollback_line(Line::from(Span::styled(
            format!(
                "[extensions] instructions: {} · skills: {} · hooks: {} · mcp: {mcp_tools} ({mcp_mode})",
                extensions.instructions.documents.len(),
                extensions.skills.skills.len(),
                extensions.hooks.rules.len(),
            ),
            state.theme.dim(),
        )));
    }
    if let Some(mgr) = mcp_manager {
        for warning in mgr.warnings() {
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[mcp warning] {warning}"),
                state.theme.warning_style(),
            )));
        }
    }
}

fn cleanup_inline_viewport<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
) -> io::Result<()> {
    terminal.clear()?;
    terminal.show_cursor()?;
    Ok(())
}

struct EventLoopCtx {
    workspace: WorkspaceContext,
    data_dir: std::path::PathBuf,
    provider: Arc<dyn LlmProvider>,
    broker: ApprovalBroker,
    ask_broker: AskUserBroker,
    worktree_manager: Arc<WorktreeManager>,
    subagent_sink: Arc<dyn BackgroundSubagentSink>,
    bg_subagent_cancel: CancellationToken,
    bg_bash_tracker: orangeagent_harness::BackgroundBashTracker,
    bg_bash_cancel: CancellationToken,
    bg_bash_tx: mpsc::UnboundedSender<String>,
    todo_tracker: orangeagent_harness::TodoTracker,
    context_governance: orangeagent_core::ContextGovernance,
    span_recall: Option<Arc<dyn SpanRecallSink>>,
    pricing: PricingCatalog,
    sandbox_profile: orangeagent_sandbox::SandboxProfile,
    os_sandbox: Option<Arc<OsSandbox>>,
    memory_index: Option<Arc<SqliteSessionIndex>>,
    external_hooks: Option<Arc<ExternalHooksRunner>>,
    lsp_manager: Option<Arc<LspManager>>,
    mcp_manager: Option<Arc<McpClientManager>>,
    steer: Arc<SteerQueue>,
    event_tx: mpsc::UnboundedSender<AgentEvent>,
    role_profile: orangeagent_ai::RoleModelProfile,
    explore_provider: Option<Arc<dyn LlmProvider>>,
    fallback_providers: Vec<(String, Arc<dyn LlmProvider>)>,
    model: String,
    explore_model: Option<String>,
    fallback_model: Option<String>,
    system_prompt: String,
    max_iterations: usize,
    session_id: String,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TuiState,
    ctx: EventLoopCtx,
    messages: &mut Vec<Message>,
    time_machine: &mut TimeMachine,
    event_rx: &mut mpsc::UnboundedReceiver<AgentEvent>,
    approval_rx: &mut mpsc::UnboundedReceiver<orangeagent_sandbox::PendingApproval>,
    question_rx: &mut mpsc::UnboundedReceiver<PendingQuestion>,
    subagent_rx: &mut mpsc::UnboundedReceiver<BackgroundSubagentReport>,
    bg_bash_rx: &mut mpsc::UnboundedReceiver<String>,
) -> Result<(), String> {
    let mut term_events = EventStream::new();
    let mut active_turn: Option<JoinHandle<TurnCompletion>> = None;
    let mut active_cancel: Option<CancellationToken> = None;
    let mut pending_bg_reports: VecDeque<BackgroundSubagentReport> = VecDeque::new();
    let mut pending_bg_bash: VecDeque<String> = VecDeque::new();
    let mut spinner_interval = tokio::time::interval(Duration::from_millis(100));
    spinner_interval.set_missed_tick_behavior(MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) if key.kind == KeyEventKind::Press => {
                        let action = state.on_key_event(key);
                        if handle_tui_action(
                            action,
                            terminal,
                            state,
                            &ctx,
                            messages,
                            time_machine,
                            &mut active_turn,
                            &mut active_cancel,
                        )
                        .await?
                        {
                            return Ok(());
                        }
                    }
                    Some(Err(err)) => {
                        return Err(format!("terminal event stream error: {err}"));
                    }
                    None => return Ok(()),
                    _ => {}
                }
            }
            Some(agent_ev) = event_rx.recv() => {
                state.on_agent_event(agent_ev);
            }
            Some(pending) = approval_rx.recv() => {
                state.push_approval(pending);
            }
            Some(question) = question_rx.recv() => {
                state.push_question(question);
            }
            Some(report) = subagent_rx.recv() => {
                on_background_subagent_report(state, &ctx, active_turn.is_some(), &mut pending_bg_reports, report);
            }
            Some(notification) = bg_bash_rx.recv() => {
                if active_turn.is_some() {
                    ctx.steer.push(notification);
                } else {
                    pending_bg_bash.push_back(notification);
                }
            }
            join_res = await_turn(&mut active_turn), if active_turn.is_some() => {
                active_cancel = None;
                while let Ok(ev) = event_rx.try_recv() {
                    state.on_agent_event(ev);
                }
                finalize_turn_completion(join_res, state, messages, time_machine, &ctx.model).await?;
                if let Some(index) = &ctx.memory_index {
                    let _ = index.index_session(time_machine.store(), &ctx.pricing);
                }
                let sticky_constraints = time_machine
                    .store()
                    .latest_sticky_constraints(None)
                    .unwrap_or_default();
                crate::runner::run_post_turn_memory_sync(
                    ctx.workspace.root(),
                    messages.clone(),
                    &sticky_constraints,
                    None,
                )
                .await;
            }
            _ = spinner_interval.tick(), if state.is_streaming() => {
                state.on_tick();
            }
        }

        if active_turn.is_none()
            && !state.has_active_modal()
            && let Some(report) = pending_bg_reports.pop_front()
        {
            launch_turn(
                &ctx,
                messages,
                time_machine,
                report.format_for_injection(),
                &mut active_turn,
                &mut active_cancel,
            )
            .await;
        } else if active_turn.is_none()
            && !state.has_active_modal()
            && let Some(notification) = pending_bg_bash.pop_front()
        {
            launch_turn(
                &ctx,
                messages,
                time_machine,
                notification,
                &mut active_turn,
                &mut active_cancel,
            )
            .await;
        }

        drain_and_render(terminal, state)?;
    }
}

fn on_background_subagent_report(
    state: &mut TuiState,
    ctx: &EventLoopCtx,
    turn_active: bool,
    pending_bg_reports: &mut VecDeque<BackgroundSubagentReport>,
    report: BackgroundSubagentReport,
) {
    let label = report.label.as_deref().unwrap_or(&report.task_id);
    state.push_scrollback_line(Line::from(Span::styled(
        format!(
            "[subagent] {label} {} ({}ms)",
            report.status, report.elapsed_ms
        ),
        if report.is_error {
            state.theme.warning_style()
        } else {
            state.theme.info_style()
        },
    )));
    if turn_active {
        ctx.steer.push(report.format_for_injection());
    } else {
        pending_bg_reports.push_back(report);
    }
}

async fn launch_turn(
    ctx: &EventLoopCtx,
    messages: &[Message],
    time_machine: &mut TimeMachine,
    prompt: String,
    active_turn: &mut Option<JoinHandle<TurnCompletion>>,
    active_cancel: &mut Option<CancellationToken>,
) {
    let baseline_sha = if time_machine.branch_has_checkpoint() {
        None
    } else {
        time_machine
            .capture_checkpoint("pre-turn-baseline", Vec::new())
            .await
    };
    let cancel = CancellationToken::new();
    *active_cancel = Some(cancel.clone());
    let mut turn_messages = messages.to_vec();
    if !turn_messages.is_empty()
        && let Some(drift_block) =
            detect_session_resume_drift(time_machine.store(), ctx.workspace.root(), &ctx.data_dir)
                .await
    {
        turn_messages.push(Message::user(drift_block));
    }
    *active_turn = Some(spawn_turn_task(
        ctx,
        turn_messages,
        prompt,
        baseline_sha,
        cancel,
    ));
}

#[allow(clippy::too_many_arguments)]
async fn handle_tui_action(
    action: TuiAction,
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TuiState,
    ctx: &EventLoopCtx,
    messages: &mut Vec<Message>,
    time_machine: &mut TimeMachine,
    active_turn: &mut Option<JoinHandle<TurnCompletion>>,
    active_cancel: &mut Option<CancellationToken>,
) -> Result<bool, String> {
    match action {
        TuiAction::None => {}
        TuiAction::SubmitTurn(prompt) => {
            if active_turn.is_none() {
                launch_turn(
                    ctx,
                    messages,
                    time_machine,
                    prompt,
                    active_turn,
                    active_cancel,
                )
                .await;
            }
        }
        TuiAction::SteerTurn(text) => {
            ctx.steer.push(text);
        }
        TuiAction::CancelTurn => {
            if let Some(cancel) = active_cancel.as_ref() {
                cancel.cancel();
            }
        }
        TuiAction::OpenTree { label } => {
            if active_turn.is_none() {
                let compact = time_machine.build_tree_with_mode(TreeViewMode::CompactTurns);
                let full = time_machine.build_tree_with_mode(TreeViewMode::FullNodes);
                state.open_tree_modal(compact, full, label);
            }
        }
        TuiAction::SwitchBranch(req) => {
            if active_turn.is_none() {
                apply_branch_switch(state, messages, time_machine, &ctx.workspace, &req).await;
            }
        }
        TuiAction::RestoreSafety { snapshot_id } => {
            if active_turn.is_none() {
                apply_safety_restore(state, time_machine, snapshot_id.as_deref()).await;
            }
        }
        TuiAction::RefreshMcp => apply_mcp_refresh(state, ctx).await,
        TuiAction::RenameSession { title } => {
            if active_turn.is_none() {
                apply_session_rename(state, ctx, time_machine, &title);
            }
        }
        TuiAction::Quit => {
            ctx.bg_subagent_cancel.cancel();
            ctx.bg_bash_cancel.cancel();
            if let Some(cancel) = active_cancel.as_ref() {
                cancel.cancel();
            }
            if let Some(handle) = active_turn.take() {
                let _ = handle.await;
            }
            if let Some(mgr) = ctx.mcp_manager.as_ref() {
                mgr.close_all().await;
            }
            let remaining = state.drain_scrollback();
            if !remaining.is_empty() {
                flush_scrollback(terminal, &remaining)
                    .map_err(|err| format!("failed to flush final scrollback: {err}"))?;
            }
            return Ok(true);
        }
    }
    Ok(false)
}

async fn finalize_turn_completion(
    join_res: Result<TurnCompletion, tokio::task::JoinError>,
    state: &mut TuiState,
    messages: &mut Vec<Message>,
    time_machine: &mut TimeMachine,
    model: &str,
) -> Result<(), String> {
    match join_res {
        Ok(completion) => {
            let safe_initial = completion.initial_len.min(completion.messages.len());
            let tracked = extract_tracked_files(&completion.messages[safe_initial..]);
            let assistant_sha = time_machine
                .capture_checkpoint(&completion.turn_id, tracked)
                .await;
            *messages = completion.messages;
            time_machine.persist_turn_with_compaction(
                messages,
                completion.initial_len,
                completion.compaction.as_ref(),
                model,
                outcome_usage(&completion.outcome),
                completion.user_checkpoint_sha.as_deref(),
                assistant_sha.as_deref(),
            )?;
            state.set_active_leaf(time_machine.active_leaf_id().map(ToOwned::to_owned));
        }
        Err(err) => {
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[error] turn task panicked: {err}"),
                state.theme.error_style(),
            )));
        }
    }
    Ok(())
}

async fn apply_branch_switch(
    state: &mut TuiState,
    messages: &mut Vec<Message>,
    time_machine: &mut TimeMachine,
    workspace: &WorkspaceContext,
    req: &BranchRequest,
) {
    let prev_leaf = time_machine.active_leaf_id().map(ToOwned::to_owned);
    match time_machine.switch_and_restore(req).await {
        Ok(outcome) => {
            *messages = outcome.messages;
            let branch_changed = prev_leaf.as_deref() != Some(outcome.target_entry_id.as_str());
            if branch_changed || outcome.restored_sha.is_some() {
                workspace.read_tracker().clear_ranges();
            }
            state.set_active_leaf(time_machine.active_leaf_id().map(ToOwned::to_owned));
            state.tool_cards.clear();
            state.thinking_preview.clear();

            let label_part = outcome
                .label
                .as_deref()
                .map_or_else(String::new, |l| format!(" ({l})"));
            let git_part = match outcome.restored_sha {
                Some(sha) => format!(" · restored workspace to {}", &sha[..sha.len().min(7)]),
                None => " · conversation only".to_owned(),
            };
            let safety_part = outcome
                .safety_snapshot_id
                .as_deref()
                .map_or_else(String::new, |sid| {
                    format!(" · safety backup: {sid} (/tree or /restore-safety)")
                });
            state.push_scrollback_line(Line::from(Span::styled(
                format!(
                    "[tree] switched to {}{label_part}{git_part}{safety_part}",
                    outcome.target_entry_id
                ),
                state.theme.info_style(),
            )));
            if let Some(warning) = outcome.restore_warning {
                state.push_scrollback_line(Line::from(Span::styled(
                    format!("[tree warning] {warning}"),
                    state.theme.warning_style(),
                )));
            }
        }
        Err(err) => {
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[tree error] {err}"),
                state.theme.error_style(),
            )));
        }
    }
}

async fn apply_mcp_refresh(state: &mut TuiState, ctx: &EventLoopCtx) {
    if let Some(mgr) = ctx.mcp_manager.as_ref() {
        let total = mgr.refresh_catalog().await;
        state.push_scrollback_line(Line::from(Span::styled(
            format!(
                "[mcp] refreshed catalog ({total} tools across {} server(s))",
                mgr.server_count()
            ),
            state.theme.success_style(),
        )));
    } else {
        state.push_scrollback_line(Line::from(Span::styled(
            "[mcp] no MCP servers connected",
            state.theme.warning_style(),
        )));
    }
}

fn apply_session_rename(
    state: &mut TuiState,
    ctx: &EventLoopCtx,
    time_machine: &mut TimeMachine,
    title: &str,
) {
    match time_machine.store_mut().update_title(title) {
        Ok(_) => {
            if let Some(index) = &ctx.memory_index {
                let _ = index.index_session(time_machine.store(), &ctx.pricing);
            }
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[session] renamed to \"{title}\""),
                state.theme.success_style(),
            )));
        }
        Err(err) => {
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[session error] failed to rename: {err}"),
                state.theme.error_style(),
            )));
        }
    }
}

async fn apply_safety_restore(
    state: &mut TuiState,
    time_machine: &mut TimeMachine,
    snapshot_id: Option<&str>,
) {
    match time_machine.restore_safety_snapshot(snapshot_id).await {
        Ok(outcome) => {
            let short = &outcome.restored_sha[..outcome.restored_sha.len().min(7)];
            state.push_scrollback_line(Line::from(Span::styled(
                format!(
                    "[safety] restored workspace from {} ({short}) · conversation history unchanged",
                    outcome.snapshot_id
                ),
                state.theme.success_style(),
            )));
        }
        Err(err) => {
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[safety error] {err}"),
                state.theme.error_style(),
            )));
        }
    }
}

async fn await_turn(
    active_turn: &mut Option<JoinHandle<TurnCompletion>>,
) -> Result<TurnCompletion, tokio::task::JoinError> {
    let handle = active_turn
        .take()
        .expect("await_turn guarded by active_turn.is_some()");
    handle.await
}

#[allow(clippy::too_many_lines)]
fn spawn_turn_task(
    ctx: &EventLoopCtx,
    mut messages: Vec<Message>,
    prompt: String,
    user_checkpoint_sha: Option<String>,
    cancel: CancellationToken,
) -> JoinHandle<TurnCompletion> {
    let workspace = ctx.workspace.clone();
    let provider = Arc::clone(&ctx.provider);
    let broker = ctx.broker.clone();
    let ask_broker = ctx.ask_broker.clone();
    let worktree_manager = Arc::clone(&ctx.worktree_manager);
    let subagent_sink = Arc::clone(&ctx.subagent_sink);
    let bg_subagent_cancel = ctx.bg_subagent_cancel.clone();
    let bg_bash_tracker = ctx.bg_bash_tracker.clone();
    let bg_bash_cancel = ctx.bg_bash_cancel.clone();
    let bg_bash_tx = ctx.bg_bash_tx.clone();
    let todo_tracker = ctx.todo_tracker.clone();
    let context_governance = ctx.context_governance.clone();
    let span_recall = ctx.span_recall.clone();
    let sandbox_profile = ctx.sandbox_profile;
    let os_sandbox = ctx.os_sandbox.clone();
    let memory_index = ctx.memory_index.clone();
    let external_hooks = ctx.external_hooks.clone();
    let lsp_manager = ctx.lsp_manager.clone();
    let mcp_manager = ctx.mcp_manager.clone();
    let steer = Arc::clone(&ctx.steer);
    let event_tx = ctx.event_tx.clone();
    let role_profile = ctx.role_profile.clone();
    let explore_provider = ctx.explore_provider.clone();
    let fallback_providers = ctx.fallback_providers.clone();
    let model = ctx.model.clone();
    let explore_model = ctx.explore_model.clone();
    let fallback_model = ctx.fallback_model.clone();
    let system_prompt = ctx.system_prompt.clone();
    let max_iterations = ctx.max_iterations;
    let session_id = ctx.session_id.clone();

    tokio::spawn(async move {
        let initial_len = messages.len();
        messages.push(Message::user(prompt));

        let mut registry = ToolRegistry::new();
        orangeagent_harness::register_core_tools_with_session_runtime(
            &mut registry,
            workspace.clone(),
            orangeagent_harness::CoreToolsSessionRuntime {
                sandbox: os_sandbox.clone(),
                steer: None,
                bash_tracker: Some(bg_bash_tracker),
                bash_background_cancel: Some(bg_bash_cancel),
                bash_notification_tx: Some(bg_bash_tx),
                todo_tracker: Some(todo_tracker.clone()),
            },
        );
        orangeagent_harness::register_worktree_tools(&mut registry, Arc::clone(&worktree_manager));
        registry.register(Arc::new(CompactTool::new(
            context_governance.compaction_trigger(),
        )));
        if let Some(sink) = span_recall {
            registry.register(Arc::new(ExpandSpanTool::new(sink)));
        }
        registry.register(Arc::new(TaskGraphTool::new(TaskStore::new(
            workspace.root().join(".tasks"),
        ))));
        if let Some(index) = &memory_index {
            let (rewrite_provider, rewrite_model) =
                match (explore_provider.as_ref(), explore_model.as_deref()) {
                    (Some(ep), Some(em)) => (Arc::clone(ep), em),
                    (_, Some(em)) => (Arc::clone(&provider), em),
                    (_, None) => (Arc::clone(&provider), model.as_str()),
                };
            registry.register(Arc::new(
                MemorySearchTool::new(Arc::clone(index))
                    .with_hybrid_rewrite(rewrite_provider, rewrite_model),
            ));
        }

        let hook_session = session_id.clone();
        let hook_broker = broker.clone();
        let hooks_factory = crate::subagent_bridge::build_approval_hooks_factory_with_profile(
            hook_session,
            hook_broker,
            external_hooks.clone(),
            sandbox_profile,
        );
        let fork_snapshot = orangeagent_core::ForkSnapshotHandle::new();

        let mut sub_cfg = SubagentRuntimeConfig::new(
            workspace.clone(),
            Arc::clone(&provider),
            role_profile.clone(),
        )
        .with_worktree_manager(worktree_manager)
        .with_background_sink(subagent_sink)
        .with_background_cancel(bg_subagent_cancel)
        .with_write_hooks_factory(hooks_factory)
        .with_fork_snapshot(fork_snapshot.clone());
        if let Some(explore_prov) = explore_provider {
            sub_cfg = sub_cfg.with_explore_provider(explore_prov);
        }
        if let Some(sb) = os_sandbox {
            sub_cfg = sub_cfg.with_sandbox(sb);
        }
        let subagent = SubagentTool::new(sub_cfg);
        let ask_user = AskUserTool::new(ask_broker);
        register_agent_tools(&mut registry, subagent, ask_user);
        if let Some(mgr) = mcp_manager {
            // Lazy mode (> threshold) registers fixed `tool_search` + `tool_call` to keep Prompt Cache stable.
            let _ = register_mcp_tools(&mut registry, mgr, DEFAULT_MCP_LAZY_THRESHOLD);
        }

        let mut hooks = CompositeHook::new();
        if let Some(ext) = external_hooks {
            hooks.push(ext);
        }
        hooks.push(Arc::new(orangeagent_harness::TodoNagHook::new(
            todo_tracker,
            (*steer).clone(),
        )));
        if let Some(lsp_mgr) = lsp_manager {
            hooks.push(Arc::new(LspDiagnosticsHook::new(lsp_mgr)));
        }
        hooks.push(Arc::new(
            ApprovalGuardHook::new(
                session_id,
                workspace.root().to_path_buf(),
                broker,
                cancel.clone(),
            )
            .with_sandbox_profile(sandbox_profile),
        ));

        let mut config = LoopConfig::new(model);
        config.system = Some(system_prompt);
        config.max_iterations = max_iterations;
        config.fallback_model = fallback_model;
        config.model_profile = Some(role_profile);

        let mut agent = AgentLoop::new(provider, registry, hooks, config)
            .with_context_governance(context_governance.clone())
            .with_fork_snapshot(fork_snapshot);
        for (fb_model, fallback_prov) in fallback_providers {
            agent = agent.with_fallback_target_provider(fb_model, fallback_prov);
        }
        let turn_id = make_turn_id();
        let outcome = agent
            .run_turn(
                turn_id.clone(),
                &mut messages,
                &steer,
                Some(&event_tx),
                cancel,
            )
            .await;

        let compaction = context_governance.take_last_compaction();
        TurnCompletion {
            messages,
            initial_len,
            turn_id,
            user_checkpoint_sha,
            compaction,
            outcome,
        }
    })
}

fn drain_and_render(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TuiState,
) -> Result<(), String> {
    let lines = state.drain_scrollback();
    if !lines.is_empty() {
        flush_scrollback(terminal, &lines)
            .map_err(|err| format!("failed to write scrollback: {err}"))?;
    }
    terminal
        .draw(|frame| render_frame(state, frame))
        .map_err(|err| format!("failed to draw inline frame: {err}"))?;
    Ok(())
}

/// Attach the `ratatui` Inline Viewport TUI to a running `orangeagent serve` daemon session.
#[allow(clippy::too_many_lines)]
pub async fn run_attached_tui(args: &AttachArgs) -> Result<(), String> {
    let client = if let Some(url) = &args.url {
        DaemonClient::new(DaemonEndpoint::parse(url))
    } else {
        let sock = args
            .socket
            .clone()
            .unwrap_or_else(|| default_socket_path(args.data_dir.as_deref()));
        DaemonClient::unix(sock)
    };

    let snapshot = if let Some(id) = &args.session_id {
        client
            .get_session(id)
            .await
            .map_err(|err| format!("failed to attach to session `{id}`: {err}"))?
    } else {
        let existing = client
            .list_sessions()
            .await
            .map_err(|err| format!("failed to list daemon sessions: {err}"))?;
        if let Some(first) = existing.first() {
            client
                .get_session(&first.session_id)
                .await
                .map_err(|err| format!("failed to load session `{}`: {err}", first.session_id))?
        } else {
            client
                .create_session(None)
                .await
                .map_err(|err| format!("failed to create daemon session: {err}"))?
        }
    };

    let session_id = snapshot.session_id.clone();
    let mut event_stream = client
        .subscribe_events(&session_id, snapshot.last_seq)
        .await
        .map_err(|err| format!("failed to subscribe to daemon events: {err}"))?;

    let viewport_height = args.viewport_height.clamp(8, 24);
    let _guard =
        TerminalGuard::enter().map_err(|err| format!("failed to enter raw mode: {err}"))?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Inline(viewport_height),
        },
    )
    .map_err(|err| format!("failed to initialize inline viewport terminal: {err}"))?;

    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
    let pricing = load_layered_pricing_catalog(&data_dir);
    let mut state = TuiState::new(
        &snapshot.model,
        &snapshot.workspace_root,
        Some(format!("daemon:{session_id}")),
    );
    state.set_pricing(pricing);
    state.set_active_leaf(snapshot.active_leaf_id.clone());

    let term_width = terminal.size().map_or(80, |size| size.width);
    for line in build_welcome_card(&state, snapshot.messages.len(), term_width) {
        state.push_scrollback_line(line);
    }
    state.push_scrollback_line(Line::from(Span::styled(
        format!(
            "Attached to daemon session `{session_id}` (seq={}, {} history messages)",
            snapshot.last_seq,
            snapshot.messages.len()
        ),
        state.theme.info_style(),
    )));
    for approval in &snapshot.pending_approvals {
        enqueue_remote_approval(&client, &session_id, &mut state, approval);
    }
    for question in &snapshot.pending_questions {
        enqueue_remote_question(&client, &session_id, &mut state, question);
    }
    drain_and_render(&mut terminal, &mut state)?;

    let mut term_events = EventStream::new();
    let mut spinner_interval = tokio::time::interval(Duration::from_millis(100));
    spinner_interval.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let loop_result: Result<(), String> = loop {
        tokio::select! {
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) if key.kind == KeyEventKind::Press => {
                        match state.on_key_event(key) {
                            TuiAction::None => {}
                            TuiAction::SubmitTurn(prompt) => {
                                if let Err(err) = client.submit_turn(&session_id, prompt, BusyPolicy::Append).await {
                                    state.push_scrollback_line(Line::from(Span::styled(
                                        format!("[daemon error] {err}"),
                                        state.theme.error_style(),
                                    )));
                                }
                            }
                            TuiAction::SteerTurn(text) => {
                                if let Err(err) = client.submit_turn(&session_id, text, BusyPolicy::Inject).await {
                                    state.push_scrollback_line(Line::from(Span::styled(
                                        format!("[daemon error] {err}"),
                                        state.theme.error_style(),
                                    )));
                                }
                            }
                            TuiAction::CancelTurn => {
                                if let Err(err) = client.interrupt_turn(&session_id).await {
                                    state.push_scrollback_line(Line::from(Span::styled(
                                        format!("[daemon error] {err}"),
                                        state.theme.error_style(),
                                    )));
                                }
                            }
                            TuiAction::OpenTree { .. }
                            | TuiAction::SwitchBranch(_)
                            | TuiAction::RestoreSafety { .. }
                            | TuiAction::RefreshMcp
                            | TuiAction::RenameSession { .. } => {
                                state.push_scrollback_line(Line::from(Span::styled(
                                    "[daemon] local TUI-only slash commands are unavailable in attach mode",
                                    state.theme.muted(),
                                )));
                            }
                            TuiAction::Quit => break Ok(()),
                        }
                    }
                    Some(Err(err)) => break Err(format!("terminal event stream error: {err}")),
                    None => break Ok(()),
                    _ => {}
                }
            }
            maybe_ev = event_stream.next_event() => {
                match maybe_ev {
                    Ok(Some(seq_ev)) => {
                        apply_daemon_event(&client, &session_id, &mut state, seq_ev.event);
                    }
                    Ok(None) => {
                        if let Ok(new_stream) = client
                            .subscribe_events(&session_id, event_stream.last_seq())
                            .await
                        {
                            event_stream = new_stream;
                        } else {
                            state.push_scrollback_line(Line::from(Span::styled(
                                "[daemon] event stream closed",
                                state.theme.warning_style(),
                            )));
                            drain_and_render(&mut terminal, &mut state)?;
                            break Ok(());
                        }
                    }
                    Err(err) => break Err(format!("daemon SSE error: {err}")),
                }
            }
            _ = spinner_interval.tick(), if state.is_streaming() => {
                state.on_tick();
            }
        }

        drain_and_render(&mut terminal, &mut state)?;
    };

    let _ = cleanup_inline_viewport(&mut terminal);
    loop_result
}

fn apply_daemon_event(
    client: &DaemonClient,
    session_id: &str,
    state: &mut TuiState,
    event: DaemonEvent,
) {
    match event {
        DaemonEvent::UserMessage { text, .. } => {
            state.push_scrollback_line(Line::from(vec![
                Span::styled("you> ", state.theme.brand_accent()),
                Span::raw(text),
            ]));
        }
        DaemonEvent::Agent { event } => {
            state.on_agent_event(event);
        }
        DaemonEvent::ApprovalRequested { approval } => {
            enqueue_remote_approval(client, session_id, state, &approval);
        }
        DaemonEvent::ApprovalResolved {
            approval_id,
            choice,
        } => {
            state.dismiss_approval_by_id(approval_id, &choice);
        }
        DaemonEvent::QuestionRequested { question } => {
            enqueue_remote_question(client, session_id, state, &question);
        }
        DaemonEvent::QuestionResolved {
            question_id,
            cancelled,
        } => {
            state.dismiss_question_by_id(question_id, cancelled);
        }
        DaemonEvent::TurnCompleted { active_leaf_id, .. } => {
            state.set_active_leaf(active_leaf_id);
        }
        DaemonEvent::SessionError { message } => {
            state.push_scrollback_line(Line::from(Span::styled(
                format!("[daemon error] {message}"),
                state.theme.error_style(),
            )));
        }
    }
}

fn enqueue_remote_approval(
    client: &DaemonClient,
    session_id: &str,
    state: &mut TuiState,
    info: &PendingApprovalInfo,
) {
    let category = match info.category.as_str() {
        "OutsideWorkspaceWrite" => RiskCategory::OutsideWorkspaceWrite,
        "CredentialPathAccess" => RiskCategory::CredentialPathAccess,
        "NetworkEscalation" => RiskCategory::NetworkEscalation,
        "GitForceOperation" => RiskCategory::GitForceOperation,
        "RemoteCodeExecution" => RiskCategory::RemoteCodeExecution,
        "PrivilegeEscalation" => RiskCategory::PrivilegeEscalation,
        _ => RiskCategory::DestructiveCommand,
    };
    let req = ApprovalRequest {
        id: ApprovalId(info.id),
        session_id: info.session_id.clone(),
        category,
        rule_key: info.rule_key.clone(),
        summary: info.summary.clone(),
        detail: info.detail.clone(),
    };
    let (pending, rx) = PendingApproval::channel(req);
    state.push_approval(pending);

    let client = client.clone();
    let session_id = session_id.to_owned();
    let approval_id = info.id;
    tokio::spawn(async move {
        if let Ok(decision) = rx.await {
            let dto = match decision {
                ApprovalDecision::ApproveOnce => ApprovalChoiceDto::ApproveOnce,
                ApprovalDecision::ApproveForSession { rule_key } => {
                    ApprovalChoiceDto::ApproveForSession { rule_key }
                }
                ApprovalDecision::Deny { reason } => ApprovalChoiceDto::Deny { reason },
            };
            let _ = client.reply_approval(&session_id, approval_id, dto).await;
        }
    });
}

fn enqueue_remote_question(
    client: &DaemonClient,
    session_id: &str,
    state: &mut TuiState,
    info: &PendingQuestionInfo,
) {
    let req = AskUserRequest {
        id: AskUserId(info.id),
        turn_id: info.turn_id.clone(),
        call_id: info.call_id.clone(),
        question: info.question.clone(),
        options: info
            .options
            .iter()
            .map(|opt| QuestionOption {
                label: opt.label.clone(),
                description: opt.description.clone(),
            })
            .collect(),
        multi_select: info.multi_select,
        allow_custom_input: info.allow_custom_input,
    };
    let (pending, rx) = PendingQuestion::channel(req);
    state.push_question(pending);

    let client = client.clone();
    let session_id = session_id.to_owned();
    let question_id = info.id;
    tokio::spawn(async move {
        if let Ok(answer) = rx.await {
            let reply = QuestionReply {
                selected: answer.selected,
                custom_text: answer.custom_text,
                cancelled: answer.cancelled,
            };
            let _ = client.reply_question(&session_id, question_id, reply).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent};
    use orangeagent_ai::{
        FinishReason, ProviderFamily, StreamEvent, TokenUsage, VcrCassette, VcrInteraction,
        VcrItem, VcrProvider,
    };
    use ratatui::backend::TestBackend;
    use serde_json::json;

    use super::*;

    fn buffer_text(backend: &TestBackend) -> String {
        let buf = backend.buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn build_approval_vcr_cassette(cassette_path: &std::path::Path) {
        let cassette = VcrCassette {
            interactions: vec![
                // Iteration 1: assistant triggers a risky `rm -rf` bash command requiring approval.
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "claude-sonnet-4-6".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "call_risky".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: json!({
                                    "command": "rm -rf /tmp/orangeagent-nonexistent-test-dir && echo APPROVED_OK"
                                })
                                .to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Usage(TokenUsage {
                                input_tokens: 1_000,
                                output_tokens: 30,
                                cache_read_tokens: 0,
                                cache_write_tokens: 1_000,
                                reasoning_tokens: 0,
                            }),
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                // Iteration 2: assistant streams markdown summary.
                VcrInteraction {
                    request_hash: "ignored".into(),
                    model: "claude-sonnet-4-6".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta {
                                text: "## Done\nCommand ran after approval.\n".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Usage(TokenUsage {
                                input_tokens: 1_200,
                                output_tokens: 20,
                                cache_read_tokens: 980,
                                cache_write_tokens: 0,
                                reasoning_tokens: 0,
                            }),
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::Stop,
                            },
                        },
                    ],
                },
            ],
        };
        cassette.save_jsonl(cassette_path).expect("save cassette");
    }

    fn build_test_event_loop_ctx(
        workspace: WorkspaceContext,
        provider: Arc<dyn LlmProvider>,
        session_id: String,
    ) -> (
        EventLoopCtx,
        mpsc::UnboundedReceiver<orangeagent_sandbox::PendingApproval>,
        mpsc::UnboundedReceiver<AgentEvent>,
    ) {
        let (broker, approval_rx) = ApprovalBroker::channel();
        let (ask_broker, _question_rx) = AskUserBroker::channel();
        let (subagent_tx, _subagent_rx) = mpsc::unbounded_channel();
        let subagent_sink: Arc<dyn BackgroundSubagentSink> = Arc::new(TuiSubagentSink::new(
            OriginPools::new(PoolConfig::default()),
            subagent_tx,
        ));
        let worktree_manager = Arc::new(WorktreeManager::with_defaults(workspace.root()));
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let (bg_bash_tx, _bg_bash_rx) = mpsc::unbounded_channel();
        let data_dir = std::env::temp_dir();
        let context_governance = build_context_governance_with_compactor(
            Arc::clone(&provider),
            "claude-sonnet-4-6",
            None,
            None,
            &PricingCatalog::builtin(),
            &data_dir,
        );
        let role_family = provider.family();
        let ctx = EventLoopCtx {
            workspace,
            data_dir,
            provider,
            broker,
            ask_broker,
            worktree_manager,
            subagent_sink,
            bg_subagent_cancel: CancellationToken::new(),
            bg_bash_tracker: orangeagent_harness::BackgroundBashTracker::new(),
            bg_bash_cancel: CancellationToken::new(),
            bg_bash_tx,
            todo_tracker: orangeagent_harness::TodoTracker::new(),
            context_governance,
            span_recall: None,
            pricing: PricingCatalog::builtin(),
            sandbox_profile: orangeagent_sandbox::SandboxProfile::WorkspaceOffline,
            os_sandbox: None,
            memory_index: None,
            external_hooks: None,
            lsp_manager: None,
            mcp_manager: None,
            steer: Arc::new(SteerQueue::new()),
            event_tx,
            role_profile: crate::runner::build_role_model_profile(
                role_family,
                "claude-sonnet-4-6",
                None,
            ),
            explore_provider: None,
            fallback_providers: Vec::new(),
            model: "claude-sonnet-4-6".into(),
            explore_model: None,
            fallback_model: None,
            system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            max_iterations: 10,
            session_id,
        };
        (ctx, approval_rx, event_rx)
    }

    #[tokio::test]
    async fn offline_vcr_turn_with_approval_hook_renders_into_inline_test_backend() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cassette_path = dir.path().join("tui_vcr.jsonl");
        build_approval_vcr_cassette(&cassette_path);

        let workspace = WorkspaceContext::new(dir.path()).expect("ws");
        let provider: Arc<dyn LlmProvider> = Arc::new(
            VcrProvider::replay_file(ProviderFamily::OpenAiChat, &cassette_path, false)
                .expect("replay"),
        );
        let (ctx, mut approval_rx, mut event_rx) =
            build_test_event_loop_ctx(workspace, provider, "tui-e2e".into());

        let mut state = TuiState::new("claude-sonnet-4-6", dir.path().display().to_string(), None);
        let mut terminal = Terminal::with_options(
            TestBackend::new(90, 20),
            TerminalOptions {
                viewport: Viewport::Inline(10),
            },
        )
        .expect("inline test terminal");

        let handle = spawn_turn_task(
            &ctx,
            Vec::new(),
            "clean temp".into(),
            None,
            CancellationToken::new(),
        );

        // Wait until the ApprovalGuardHook suspends and emits a PendingApproval.
        let pending = approval_rx.recv().await.expect("pending approval");
        while let Ok(ev) = event_rx.try_recv() {
            state.on_agent_event(ev);
        }
        state.push_approval(pending);
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw approval modal");
        assert!(buffer_text(terminal.backend()).contains("Sandbox Approval #1"));

        // User approves once via 'y'.
        state.on_key_event(KeyEvent::from(KeyCode::Char('y')));

        let completion = handle.await.expect("turn completion");
        while let Ok(ev) = event_rx.try_recv() {
            state.on_agent_event(ev);
        }
        assert!(matches!(
            completion.outcome,
            TurnOutcome::Completed { iterations: 2, .. }
        ));

        let committed = state.drain_scrollback();
        flush_scrollback(&mut terminal, &committed).expect("flush scrollback");
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw final frame");

        let screen = buffer_text(terminal.backend());
        assert!(screen.contains("## Done"));
        assert!(screen.contains("Command ran after approval."));
        assert!(screen.contains("[done] iters=2"));
    }

    fn vcr_tool_turn(id: &str, name: &str, args: &serde_json::Value) -> VcrInteraction {
        VcrInteraction {
            request_hash: "ignored".into(),
            model: "claude-sonnet-4-6".into(),
            initial_error: None,
            items: vec![
                VcrItem::Event {
                    event: StreamEvent::ToolCallStart {
                        index: 0,
                        id: id.into(),
                        name: name.into(),
                    },
                },
                VcrItem::Event {
                    event: StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: args.to_string(),
                    },
                },
                VcrItem::Event {
                    event: StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                },
            ],
        }
    }

    fn vcr_text_turn(text: &str) -> VcrInteraction {
        VcrInteraction {
            request_hash: "ignored".into(),
            model: "claude-sonnet-4-6".into(),
            initial_error: None,
            items: vec![
                VcrItem::Event {
                    event: StreamEvent::TextDelta { text: text.into() },
                },
                VcrItem::Event {
                    event: StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                },
            ],
        }
    }

    fn build_two_turn_edit_cassette(cassette_path: &std::path::Path) {
        let cassette = VcrCassette {
            interactions: vec![
                vcr_tool_turn("c_r1", "read", &json!({ "path": "calc.rs" })),
                vcr_tool_turn(
                    "c_e1",
                    "edit",
                    &json!({ "path": "calc.rs", "old_text": "1", "new_text": "10" }),
                ),
                vcr_text_turn("Updated calc.rs to 10.\n"),
                vcr_tool_turn(
                    "c_e2",
                    "edit",
                    &json!({ "path": "calc.rs", "old_text": "10", "new_text": "20" }),
                ),
                vcr_text_turn("Updated calc.rs to 20.\n"),
            ],
        };
        cassette.save_jsonl(cassette_path).expect("save cassette");
    }

    async fn run_vcr_turn_helper(
        ctx: &EventLoopCtx,
        state: &mut TuiState,
        messages: &mut Vec<Message>,
        tm: &mut TimeMachine,
        event_rx: &mut mpsc::UnboundedReceiver<AgentEvent>,
        prompt: &str,
        baseline_sha: Option<String>,
    ) {
        let completion = spawn_turn_task(
            ctx,
            messages.clone(),
            prompt.into(),
            baseline_sha,
            CancellationToken::new(),
        )
        .await
        .expect("turn task");
        while let Ok(ev) = event_rx.try_recv() {
            state.on_agent_event(ev);
        }
        finalize_turn_completion(Ok(completion), state, messages, tm, "claude-sonnet-4-6")
            .await
            .expect("finalize turn");
    }

    fn select_tree_entry(
        state: &mut TuiState,
        tm: &TimeMachine,
        label: Option<String>,
        target_id: &str,
    ) {
        let compact = tm.build_tree_with_mode(TreeViewMode::CompactTurns);
        let full = tm.build_tree_with_mode(TreeViewMode::FullNodes);
        assert!(compact.len() < full.len());
        state.open_tree_modal(compact, full, label);
        let target_idx = state
            .tree_modal()
            .expect("modal")
            .visible_nodes()
            .iter()
            .position(|n| n.entry_id == target_id)
            .expect("target in tree");
        let cur = state.tree_modal().expect("modal").selected;
        let key = if target_idx < cur {
            KeyCode::Up
        } else {
            KeyCode::Down
        };
        for _ in 0..cur.abs_diff(target_idx) {
            state.on_key_event(KeyEvent::from(key));
        }
    }

    #[tokio::test]
    async fn offline_vcr_edit_fork_and_shadow_git_time_travel_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");
        std::fs::create_dir_all(ws.join(".git")).expect("mkdir .git");
        std::fs::write(ws.join(".git/HEAD"), "ref: refs/heads/main\n").expect("seed HEAD");

        let calc_path = ws.join("calc.rs");
        std::fs::write(&calc_path, "pub fn num() -> i32 { 1 }\n").expect("seed calc.rs");

        let cassette_path = dir.path().join("time_travel.jsonl");
        build_two_turn_edit_cassette(&cassette_path);

        let workspace = WorkspaceContext::new(&ws).expect("ws");
        let provider: Arc<dyn LlmProvider> = Arc::new(
            VcrProvider::replay_file(ProviderFamily::OpenAiChat, &cassette_path, false)
                .expect("replay"),
        );
        let mut tm = TimeMachine::open_for_tui(&ws, None, &data_dir).expect("time machine");
        let mut messages = tm.load_active_messages().expect("msgs");
        let mut state = TuiState::new("claude-sonnet-4-6", ws.display().to_string(), None);
        state.set_shadow_git_enabled(tm.has_shadow_git());
        let (ctx, _approval_rx, mut event_rx) =
            build_test_event_loop_ctx(workspace, provider, tm.session_id());

        let base_sha = tm.capture_checkpoint("baseline", Vec::new()).await;
        run_vcr_turn_helper(
            &ctx,
            &mut state,
            &mut messages,
            &mut tm,
            &mut event_rx,
            "set 10",
            base_sha,
        )
        .await;
        let turn1_leaf = tm.active_leaf_id().expect("leaf 1").to_owned();
        run_vcr_turn_helper(
            &ctx,
            &mut state,
            &mut messages,
            &mut tm,
            &mut event_rx,
            "set 20",
            None,
        )
        .await;
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("20"),
            "pub fn num() -> i32 { 20 }\n"
        );

        std::fs::write(&calc_path, "pub fn num() -> i32 { 777 }\n").expect("manual wip");
        select_tree_entry(&mut state, &tm, Some("rollback-test".into()), &turn1_leaf);

        let mut terminal = Terminal::new(TestBackend::new(108, 14)).expect("test terminal");
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw tree modal");
        assert!(buffer_text(terminal.backend()).contains("Session Tree [Compact]"));

        let TuiAction::SwitchBranch(req) = state.on_key_event(KeyEvent::from(KeyCode::Enter))
        else {
            panic!("expected SwitchBranch");
        };
        apply_branch_switch(&mut state, &mut messages, &mut tm, &ctx.workspace, &req).await;
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("10"),
            "pub fn num() -> i32 { 10 }\n"
        );

        select_tree_entry(&mut state, &tm, None, "safety-1");
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw safety row");
        assert!(buffer_text(terminal.backend()).contains("safety-1"));

        let TuiAction::RestoreSafety { snapshot_id } =
            state.on_key_event(KeyEvent::from(KeyCode::Enter))
        else {
            panic!("expected RestoreSafety");
        };
        apply_safety_restore(&mut state, &mut tm, snapshot_id.as_deref()).await;
        assert_eq!(
            std::fs::read_to_string(&calc_path).expect("777"),
            "pub fn num() -> i32 { 777 }\n"
        );
        assert_eq!(
            messages.last().expect("msg unchanged").text_content(),
            "Updated calc.rs to 10.\n"
        );
        assert_eq!(
            std::fs::read_to_string(ws.join(".git/HEAD")).expect("git ok"),
            "ref: refs/heads/main\n"
        );
    }

    #[test]
    fn cleanup_inline_viewport_erases_chrome_and_parks_cursor_below_scrollback() {
        let mut terminal = Terminal::with_options(
            TestBackend::new(80, 18),
            TerminalOptions {
                viewport: Viewport::Inline(8),
            },
        )
        .expect("inline terminal");
        let state = TuiState::new("claude-sonnet-4-6", "/ws", None);

        flush_scrollback(&mut terminal, &[Line::from("hello scrollback")]).expect("scrollback");
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw inline frame");
        assert!(buffer_text(terminal.backend()).contains("Prompt"));
        let active_cursor = terminal.get_cursor_position().expect("active cursor");
        assert!(active_cursor.x >= 2);

        cleanup_inline_viewport(&mut terminal).expect("cleanup");
        let after = buffer_text(terminal.backend());
        assert!(after.contains("hello scrollback"));
        assert!(!after.contains("Prompt"));

        let parked = terminal.get_cursor_position().expect("parked cursor");
        assert_eq!(parked.x, 0);
        assert!(parked.y < 18);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit3_tree_branch_switch_clears_read_ranges_and_preserves_hashes_and_noop_stub() {
        use orangeagent_core::{Tool, ToolContext};
        use orangeagent_harness::ReadTool;

        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");
        let sample_path = ws.join("sample.rs");
        std::fs::write(&sample_path, "pub fn v() -> i32 { 1 }\n").expect("seed sample.rs");

        let workspace = WorkspaceContext::new(&ws).expect("ws");
        let canon = workspace.resolve_existing_path("sample.rs").expect("canon");
        let read_tool = ReadTool::new(workspace.clone());
        let mut tm = TimeMachine::open_for_tui(&ws, None, &data_dir).expect("time machine");
        let mut messages = tm.load_active_messages().expect("msgs");
        let mut state = TuiState::new("claude-sonnet-4-6", ws.display().to_string(), None);

        let tool_ctx = || ToolContext {
            turn_id: "t".into(),
            call_id: "c".into(),
            cancel: CancellationToken::new(),
        };

        // Persist Turn 1 and Turn 2.
        messages.push(Message::user("turn 1"));
        messages.push(Message::assistant_text("reply 1"));
        tm.persist_turn(&messages, 0, "claude-sonnet-4-6", TokenUsage::default(), None, None)
            .expect("persist turn 1");
        let turn1_leaf = tm.active_leaf_id().expect("turn1 leaf").to_owned();

        messages.push(Message::user("turn 2"));
        messages.push(Message::assistant_text("reply 2"));
        tm.persist_turn(&messages, 2, "claude-sonnet-4-6", TokenUsage::default(), None, None)
            .expect("persist turn 2");
        let turn2_leaf = tm.active_leaf_id().expect("turn2 leaf").to_owned();

        // First read populates hashes and ranges; second read returns FILE_UNCHANGED_STUB.
        let r1 = read_tool
            .execute(json!({ "path": "sample.rs" }), &tool_ctx())
            .await;
        assert!(!r1.is_error);
        assert!(!r1.content.starts_with("FILE_UNCHANGED_STUB:"));
        assert!(workspace.read_tracker().has_read(&canon));

        let r2 = read_tool
            .execute(json!({ "path": "sample.rs" }), &tool_ctx())
            .await;
        assert!(
            r2.content.starts_with("FILE_UNCHANGED_STUB:"),
            "expected stub before switch, got: {}",
            r2.content
        );

        // Failed branch switch must NOT clear ranges.
        apply_branch_switch(
            &mut state,
            &mut messages,
            &mut tm,
            &workspace,
            &BranchRequest {
                target_entry_id: "nonexistent-id".into(),
                label: None,
                restore_workspace: false,
            },
        )
        .await;
        let r_after_err = read_tool
            .execute(json!({ "path": "sample.rs" }), &tool_ctx())
            .await;
        assert!(
            r_after_err.content.starts_with("FILE_UNCHANGED_STUB:"),
            "failed switch must not clear read ranges, got: {}",
            r_after_err.content
        );

        // Same-branch no-op switch must NOT clear ranges.
        apply_branch_switch(
            &mut state,
            &mut messages,
            &mut tm,
            &workspace,
            &BranchRequest {
                target_entry_id: turn2_leaf,
                label: None,
                restore_workspace: false,
            },
        )
        .await;
        let r_after_noop = read_tool
            .execute(json!({ "path": "sample.rs" }), &tool_ctx())
            .await;
        assert!(
            r_after_noop.content.starts_with("FILE_UNCHANGED_STUB:"),
            "same-branch no-op switch must preserve stub dedup, got: {}",
            r_after_noop.content
        );

        // Real branch switch back to turn1 must clear ranges while preserving hashes.
        apply_branch_switch(
            &mut state,
            &mut messages,
            &mut tm,
            &workspace,
            &BranchRequest {
                target_entry_id: turn1_leaf,
                label: None,
                restore_workspace: false,
            },
        )
        .await;
        assert!(
            workspace.read_tracker().has_read(&canon),
            "branch switch must preserve read_tracker hashes for blind-edit safety"
        );
        let r_after_switch = read_tool
            .execute(json!({ "path": "sample.rs" }), &tool_ctx())
            .await;
        assert!(
            !r_after_switch.content.starts_with("FILE_UNCHANGED_STUB:")
                && r_after_switch.content.contains("pub fn v() -> i32 { 1 }"),
            "branch switch must clear read ranges so reread returns full file, got: {}",
            r_after_switch.content
        );

        // Subsequent repeat read on the new branch deduplicates again.
        let r_repeat_new_branch = read_tool
            .execute(json!({ "path": "sample.rs" }), &tool_ctx())
            .await;
        assert!(
            r_repeat_new_branch.content.starts_with("FILE_UNCHANGED_STUB:"),
            "repeat read on switched branch should return stub again, got: {}",
            r_repeat_new_branch.content
        );
    }
}
