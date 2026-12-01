use std::io::{self, Stdout};
use std::sync::Arc;
use std::time::Duration;

use crossterm::cursor::Show;
use crossterm::event::{Event, EventStream, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use futures::StreamExt as _;
use orangeagent_ai::{LlmProvider, Message};
use orangeagent_core::{
    AgentEvent, AgentLoop, CompositeHook, LoopConfig, SteerQueue, ToolRegistry, TurnOutcome,
};
use orangeagent_harness::{WorkspaceContext, register_core_tools};
use orangeagent_sandbox::ApprovalBroker;
use ratatui::backend::CrosstermBackend;
use ratatui::text::{Line, Span};
use ratatui::{Terminal, TerminalOptions, Viewport};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use crate::approval_hook::ApprovalGuardHook;
use crate::cli::TuiArgs;
use crate::runner::{
    DEFAULT_SYSTEM_PROMPT, build_provider_from_params, make_turn_id, outcome_usage,
};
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
    outcome: TurnOutcome,
}

/// Launch the interactive `ratatui` Inline Viewport TUI.
///
/// Strictly avoids Alternate Screen and mouse capture so native terminal
/// scrollback, search, and text selection continue to work normally.
pub async fn run_tui(args: &TuiArgs) -> Result<(), String> {
    let workspace = WorkspaceContext::new(&args.workspace)
        .map_err(|err| format!("invalid workspace `{}`: {err}", args.workspace.display()))?;

    let provider = build_provider_from_params(
        &args.base_url,
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        args.vcr_record.as_deref(),
        args.vcr_strict_hash,
    )?;

    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
    let mut time_machine =
        TimeMachine::open_for_tui(workspace.root(), args.session.as_deref(), &data_dir)?;
    let mut messages = time_machine.load_active_messages()?;

    let session_id = time_machine.session_id();
    let session_label = Some(time_machine.session_path().display().to_string());

    let (broker, mut approval_rx) = ApprovalBroker::channel();
    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let steer = Arc::new(SteerQueue::new());

    let system_prompt = args
        .system
        .clone()
        .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_owned());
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
    state.set_active_leaf(time_machine.active_leaf_id().map(ToOwned::to_owned));
    state.set_shadow_git_enabled(time_machine.has_shadow_git());

    let term_width = terminal.size().map_or(80, |size| size.width);
    for line in build_welcome_card(&state, messages.len(), term_width) {
        state.push_scrollback_line(line);
    }
    let initial_lines = state.drain_scrollback();
    flush_scrollback(&mut terminal, &initial_lines)
        .map_err(|err| format!("failed to render startup banner: {err}"))?;
    terminal
        .draw(|frame| render_frame(&state, frame))
        .map_err(|err| format!("failed to draw initial frame: {err}"))?;

    let loop_res = run_event_loop(
        &mut terminal,
        &mut state,
        EventLoopCtx {
            workspace,
            provider,
            broker,
            steer,
            event_tx,
            model: args.model.clone(),
            system_prompt,
            max_iterations,
            session_id,
        },
        &mut messages,
        &mut time_machine,
        &mut event_rx,
        &mut approval_rx,
    )
    .await;

    let _ = cleanup_inline_viewport(&mut terminal);
    loop_res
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
    provider: Arc<dyn LlmProvider>,
    broker: ApprovalBroker,
    steer: Arc<SteerQueue>,
    event_tx: mpsc::UnboundedSender<AgentEvent>,
    model: String,
    system_prompt: String,
    max_iterations: usize,
    session_id: String,
}

async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    state: &mut TuiState,
    ctx: EventLoopCtx,
    messages: &mut Vec<Message>,
    time_machine: &mut TimeMachine,
    event_rx: &mut mpsc::UnboundedReceiver<AgentEvent>,
    approval_rx: &mut mpsc::UnboundedReceiver<orangeagent_sandbox::PendingApproval>,
) -> Result<(), String> {
    let mut term_events = EventStream::new();
    let mut active_turn: Option<JoinHandle<TurnCompletion>> = None;
    let mut active_cancel: Option<CancellationToken> = None;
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
            join_res = await_turn(&mut active_turn), if active_turn.is_some() => {
                active_cancel = None;
                while let Ok(ev) = event_rx.try_recv() {
                    state.on_agent_event(ev);
                }
                finalize_turn_completion(join_res, state, messages, time_machine, &ctx.model).await?;
            }
            _ = spinner_interval.tick(), if state.is_streaming() => {
                state.on_tick();
            }
        }

        drain_and_render(terminal, state)?;
    }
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
                let baseline_sha = if time_machine.branch_has_checkpoint() {
                    None
                } else {
                    time_machine
                        .capture_checkpoint("pre-turn-baseline", Vec::new())
                        .await
                };
                let cancel = CancellationToken::new();
                *active_cancel = Some(cancel.clone());
                *active_turn = Some(spawn_turn_task(
                    ctx,
                    messages.clone(),
                    prompt,
                    baseline_sha,
                    cancel,
                ));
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
                apply_branch_switch(state, messages, time_machine, &req).await;
            }
        }
        TuiAction::RestoreSafety { snapshot_id } => {
            if active_turn.is_none() {
                apply_safety_restore(state, time_machine, snapshot_id.as_deref()).await;
            }
        }
        TuiAction::Quit => {
            if let Some(cancel) = active_cancel.as_ref() {
                cancel.cancel();
            }
            if let Some(handle) = active_turn.take() {
                let _ = handle.await;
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
            let tracked = extract_tracked_files(&completion.messages[completion.initial_len..]);
            let assistant_sha = time_machine
                .capture_checkpoint(&completion.turn_id, tracked)
                .await;
            *messages = completion.messages;
            time_machine.persist_turn(
                messages,
                completion.initial_len,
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
    req: &BranchRequest,
) {
    match time_machine.switch_and_restore(req).await {
        Ok(outcome) => {
            *messages = outcome.messages;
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
    let steer = Arc::clone(&ctx.steer);
    let event_tx = ctx.event_tx.clone();
    let model = ctx.model.clone();
    let system_prompt = ctx.system_prompt.clone();
    let max_iterations = ctx.max_iterations;
    let session_id = ctx.session_id.clone();

    tokio::spawn(async move {
        let initial_len = messages.len();
        messages.push(Message::user(prompt));

        let mut registry = ToolRegistry::new();
        register_core_tools(&mut registry, workspace.clone());

        let mut hooks = CompositeHook::new();
        hooks.push(Arc::new(ApprovalGuardHook::new(
            session_id,
            workspace.root().to_path_buf(),
            broker,
            cancel.clone(),
        )));

        let mut config = LoopConfig::new(model);
        config.system = Some(system_prompt);
        config.max_iterations = max_iterations;

        let agent = AgentLoop::new(provider, registry, hooks, config);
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

        TurnCompletion {
            messages,
            initial_len,
            turn_id,
            user_checkpoint_sha,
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
        let (broker, mut approval_rx) = ApprovalBroker::channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let steer = Arc::new(SteerQueue::new());

        let ctx = EventLoopCtx {
            workspace,
            provider,
            broker,
            steer,
            event_tx,
            model: "claude-sonnet-4-6".into(),
            system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            max_iterations: 10,
            session_id: "tui-e2e".into(),
        };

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
        let (broker, _approval_rx) = ApprovalBroker::channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let steer = Arc::new(SteerQueue::new());

        let mut tm = TimeMachine::open_for_tui(&ws, None, &data_dir).expect("time machine");
        let mut messages = tm.load_active_messages().expect("msgs");
        let mut state = TuiState::new("claude-sonnet-4-6", ws.display().to_string(), None);
        state.set_shadow_git_enabled(tm.has_shadow_git());

        let ctx = EventLoopCtx {
            workspace,
            provider,
            broker,
            steer,
            event_tx,
            model: "claude-sonnet-4-6".into(),
            system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            max_iterations: 10,
            session_id: tm.session_id(),
        };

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
        apply_branch_switch(&mut state, &mut messages, &mut tm, &req).await;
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
}
