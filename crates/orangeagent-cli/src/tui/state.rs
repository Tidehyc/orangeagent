use std::collections::{BTreeSet, VecDeque};
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use orangeagent_ai::{CostBreakdown, PricingCatalog, TokenUsage};
use orangeagent_core::{AgentEvent, TurnOutcome};
use orangeagent_harness::{AskUserAnswer, AskUserRequest, PendingQuestion};
use orangeagent_sandbox::{ApprovalDecision, ApprovalRequest, PendingApproval};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use crate::runner::outcome_usage;
use crate::tui::markdown::MarkdownStreamParser;
use crate::tui::theme::{Theme, spinner_frame, tool_icon};
use crate::tui::time_machine::{BranchRequest, SessionTreeNode, TreeNodeKind, TreeViewMode};

/// Current execution phase of the TUI state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnPhase {
    Idle,
    Streaming { turn_id: String, iteration: usize },
    AwaitingApproval,
    AwaitingQuestion,
    SelectingTree,
}

/// Interactive draft state for the active [`AskUserRequest`] modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestionModalDraft {
    pub cursor: usize,
    pub selected: BTreeSet<usize>,
    pub custom_mode: bool,
    pub custom_input: String,
    pub custom_cursor: usize,
}

impl QuestionModalDraft {
    fn for_request(req: &AskUserRequest) -> Self {
        Self {
            cursor: 0,
            selected: BTreeSet::new(),
            custom_mode: req.options.is_empty() && req.allow_custom_input,
            custom_input: String::new(),
            custom_cursor: 0,
        }
    }
}

/// Interactive state for the `/tree` & `/branch` session tree selector modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeModalState {
    pub view_mode: TreeViewMode,
    pub compact_nodes: Vec<SessionTreeNode>,
    pub full_nodes: Vec<SessionTreeNode>,
    pub selected: usize,
    pub restore_workspace: bool,
    pub branch_label: Option<String>,
}

impl TreeModalState {
    pub fn visible_nodes(&self) -> &[SessionTreeNode] {
        match self.view_mode {
            TreeViewMode::CompactTurns => &self.compact_nodes,
            TreeViewMode::FullNodes => &self.full_nodes,
        }
    }

    pub fn selected_node(&self) -> Option<&SessionTreeNode> {
        self.visible_nodes().get(self.selected)
    }

    /// Toggle between [`TreeViewMode::CompactTurns`] and [`TreeViewMode::FullNodes`] while
    /// keeping the cursor anchored to the same entry ID if visible.
    pub fn toggle_view_mode(&mut self) {
        let current_id = self.selected_node().map(|n| n.entry_id.clone());
        self.view_mode = match self.view_mode {
            TreeViewMode::CompactTurns => TreeViewMode::FullNodes,
            TreeViewMode::FullNodes => TreeViewMode::CompactTurns,
        };
        let nodes = self.visible_nodes();
        if let Some(id) = current_id
            && let Some(pos) = nodes.iter().position(|n| n.entry_id == id)
        {
            self.selected = pos;
            return;
        }
        self.selected = default_tree_selection(nodes);
    }
}

fn default_tree_selection(nodes: &[SessionTreeNode]) -> usize {
    nodes
        .iter()
        .position(|node| node.is_active_leaf)
        .or_else(|| {
            nodes
                .iter()
                .rposition(|node| matches!(node.kind, TreeNodeKind::SessionEntry))
        })
        .unwrap_or(0)
}

/// Execution state of a tool card inside the current turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Succeeded,
    Failed,
}

/// Visual card representing one tool call in the active turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCard {
    pub call_id: String,
    pub name: String,
    pub args_summary: String,
    pub args_pretty: String,
    pub status: ToolStatus,
    pub output_preview: String,
    pub collapsed: bool,
}

/// High-level side-effect command emitted by [`TuiState::on_key_event`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiAction {
    None,
    SubmitTurn(String),
    SteerTurn(String),
    CancelTurn,
    OpenTree { label: Option<String> },
    SwitchBranch(BranchRequest),
    RestoreSafety { snapshot_id: Option<String> },
    RefreshMcp,
    RenameSession { title: String },
    Quit,
}

/// Aggregated cost & context-window statistics for the status bar.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CostSummary {
    pub total_usage: TokenUsage,
    pub latest_input_tokens: u64,
    pub context_window: Option<u64>,
    pub context_pct: Option<f64>,
    pub cache_hit_pct: f64,
    pub cost: Option<CostBreakdown>,
}

/// Pure, TTY-free state machine driving the Inline Viewport TUI.
pub struct TuiState {
    pub model: String,
    pub workspace_display: String,
    pub session_label: Option<String>,
    pub theme: Theme,
    pub phase: TurnPhase,
    suspended_phase: Option<TurnPhase>,
    pricing: PricingCatalog,
    committed_usage: TokenUsage,
    current_turn_usage: TokenUsage,
    latest_usage: TokenUsage,
    pub md_parser: MarkdownStreamParser,
    pub thinking_preview: String,
    pub tool_cards: Vec<ToolCard>,
    pub tools_expanded: bool,
    pending_approvals: VecDeque<PendingApproval>,
    pending_questions: VecDeque<PendingQuestion>,
    question_draft: Option<QuestionModalDraft>,
    tree_modal: Option<TreeModalState>,
    pub active_leaf_id: Option<String>,
    pub shadow_git_enabled: bool,
    pub spinner_tick: u64,
    turn_started_at: Option<Instant>,
    turn_elapsed_override: Option<Duration>,
    pending_scrollback: Vec<Line<'static>>,
    pub input: String,
    /// Cursor position expressed as UTF-8 character index (not byte index).
    pub cursor: usize,
    pub status_notice: Option<String>,
}

impl TuiState {
    pub fn new(
        model: impl Into<String>,
        workspace_display: impl Into<String>,
        session_label: Option<String>,
    ) -> Self {
        Self::with_theme(model, workspace_display, session_label, Theme::detect())
    }

    pub fn with_theme(
        model: impl Into<String>,
        workspace_display: impl Into<String>,
        session_label: Option<String>,
        theme: Theme,
    ) -> Self {
        Self {
            model: model.into(),
            workspace_display: workspace_display.into(),
            session_label,
            theme,
            phase: TurnPhase::Idle,
            suspended_phase: None,
            pricing: PricingCatalog::builtin(),
            committed_usage: TokenUsage::default(),
            current_turn_usage: TokenUsage::default(),
            latest_usage: TokenUsage::default(),
            md_parser: MarkdownStreamParser::with_theme(theme),
            thinking_preview: String::new(),
            tool_cards: Vec::new(),
            tools_expanded: false,
            pending_approvals: VecDeque::new(),
            pending_questions: VecDeque::new(),
            question_draft: None,
            tree_modal: None,
            active_leaf_id: None,
            shadow_git_enabled: false,
            spinner_tick: 0,
            turn_started_at: None,
            turn_elapsed_override: None,
            pending_scrollback: Vec::new(),
            input: String::new(),
            cursor: 0,
            status_notice: None,
        }
    }

    /// Replace the pricing catalog used for session cost attribution.
    pub fn set_pricing(&mut self, pricing: PricingCatalog) {
        self.pricing = pricing;
    }

    /// Advance the Braille spinner frame while a turn is actively streaming.
    pub fn on_tick(&mut self) {
        if self.is_streaming() {
            self.spinner_tick = self.spinner_tick.wrapping_add(1);
        }
    }

    /// Active Braille spinner glyph for the current tick.
    #[must_use]
    pub fn spinner_glyph(&self) -> &'static str {
        spinner_frame(self.spinner_tick)
    }

    /// Elapsed duration of the active streaming turn, if any.
    #[must_use]
    pub fn turn_elapsed(&self) -> Option<Duration> {
        if !self.is_streaming() {
            return None;
        }
        self.turn_elapsed_override
            .or_else(|| self.turn_started_at.map(|started| started.elapsed()))
    }

    /// Override elapsed duration (intended for deterministic tests).
    pub fn set_elapsed_override(&mut self, duration: Option<Duration>) {
        self.turn_elapsed_override = duration;
    }

    pub fn is_streaming(&self) -> bool {
        matches!(self.phase, TurnPhase::Streaming { .. })
            || matches!(self.suspended_phase, Some(TurnPhase::Streaming { .. }))
    }

    pub fn current_approval(&self) -> Option<&ApprovalRequest> {
        self.pending_approvals.front().map(|p| &p.request)
    }

    pub fn pending_approval_count(&self) -> usize {
        self.pending_approvals.len()
    }

    pub fn current_question(&self) -> Option<&AskUserRequest> {
        self.pending_questions.front().map(|q| &q.request)
    }

    pub fn question_draft(&self) -> Option<&QuestionModalDraft> {
        self.question_draft.as_ref()
    }

    pub fn pending_question_count(&self) -> usize {
        self.pending_questions.len()
    }

    pub fn has_active_modal(&self) -> bool {
        !self.pending_approvals.is_empty()
            || !self.pending_questions.is_empty()
            || self.tree_modal.is_some()
    }

    pub fn set_active_leaf(&mut self, leaf_id: Option<String>) {
        self.active_leaf_id = leaf_id;
    }

    pub fn set_shadow_git_enabled(&mut self, enabled: bool) {
        self.shadow_git_enabled = enabled;
    }

    pub fn tree_modal(&self) -> Option<&TreeModalState> {
        self.tree_modal.as_ref()
    }

    /// Open the `/tree` interactive session branch selector modal.
    pub fn open_tree_modal(
        &mut self,
        compact_nodes: Vec<SessionTreeNode>,
        full_nodes: Vec<SessionTreeNode>,
        branch_label: Option<String>,
    ) {
        if compact_nodes.is_empty() && full_nodes.is_empty() {
            self.status_notice = Some("Session tree is empty.".to_owned());
            return;
        }
        let view_mode = if compact_nodes.is_empty() {
            TreeViewMode::FullNodes
        } else {
            TreeViewMode::CompactTurns
        };
        let initial_nodes = match view_mode {
            TreeViewMode::CompactTurns => &compact_nodes,
            TreeViewMode::FullNodes => &full_nodes,
        };
        let selected = default_tree_selection(initial_nodes);
        let restore_workspace = self.shadow_git_enabled
            && initial_nodes
                .get(selected)
                .is_some_and(|n| n.resolved_checkpoint_sha.is_some());

        self.capture_suspended_phase();
        self.phase = TurnPhase::SelectingTree;
        self.tree_modal = Some(TreeModalState {
            view_mode,
            compact_nodes,
            full_nodes,
            selected,
            restore_workspace,
            branch_label,
        });
    }

    /// Enqueue a [`PendingApproval`] from `ApprovalBroker` and display the modal.
    pub fn push_approval(&mut self, pending: PendingApproval) {
        self.capture_suspended_phase();
        self.phase = TurnPhase::AwaitingApproval;
        self.pending_approvals.push_back(pending);
    }

    /// Resolve the front pending approval with `decision`, returning `true` if one existed.
    pub fn resolve_current_approval(&mut self, decision: ApprovalDecision) -> bool {
        let Some(pending) = self.pending_approvals.pop_front() else {
            return false;
        };

        let label = match &decision {
            ApprovalDecision::ApproveOnce => format!(
                "[approval] approved once: {} ({})",
                pending.request.summary, pending.request.rule_key
            ),
            ApprovalDecision::ApproveForSession { rule_key } => format!(
                "[approval] approved for session ({rule_key}): {}",
                pending.request.summary
            ),
            ApprovalDecision::Deny { reason } => {
                format!("[approval] denied: {} ({reason})", pending.request.summary)
            }
        };
        let style = match &decision {
            ApprovalDecision::Deny { .. } => self.theme.error_style(),
            ApprovalDecision::ApproveOnce | ApprovalDecision::ApproveForSession { .. } => {
                self.theme.success_style()
            }
        };
        self.pending_scrollback
            .push(Line::from(Span::styled(label, style)));

        let _ = pending.respond(decision);
        self.restore_phase_after_modal();
        true
    }

    /// Enqueue a [`PendingQuestion`] from `AskUserBroker` and display the question modal.
    pub fn push_question(&mut self, pending: PendingQuestion) {
        self.capture_suspended_phase();
        if self.pending_questions.is_empty() {
            self.question_draft = Some(QuestionModalDraft::for_request(&pending.request));
        }
        self.pending_questions.push_back(pending);
        if self.pending_approvals.is_empty() {
            self.phase = TurnPhase::AwaitingQuestion;
        }
    }

    /// Resolve the front pending question with `answer`, returning `true` if one existed.
    pub fn resolve_current_question(&mut self, answer: AskUserAnswer) -> bool {
        let Some(pending) = self.pending_questions.pop_front() else {
            return false;
        };

        let summary = format_question_resolution(&pending.request.question, &answer);
        let style = if answer.cancelled {
            self.theme.warning_style()
        } else {
            self.theme.success_style()
        };
        self.pending_scrollback
            .push(Line::from(Span::styled(summary, style)));

        let _ = pending.respond(answer);
        self.question_draft = self
            .pending_questions
            .front()
            .map(|next| QuestionModalDraft::for_request(&next.request));
        self.restore_phase_after_modal();
        true
    }

    /// Dismiss a pending approval resolved by another attached client.
    pub fn dismiss_approval_by_id(&mut self, approval_id: u64, choice: &str) -> bool {
        let Some(pos) = self
            .pending_approvals
            .iter()
            .position(|p| p.request.id.0 == approval_id)
        else {
            return false;
        };
        let removed = self.pending_approvals.remove(pos);
        if let Some(pending) = removed {
            self.pending_scrollback.push(Line::from(Span::styled(
                format!(
                    "[approval] resolved remotely ({choice}): {}",
                    pending.request.summary
                ),
                self.theme.info_style(),
            )));
        }
        self.restore_phase_after_modal();
        true
    }

    /// Dismiss a pending question resolved by another attached client.
    pub fn dismiss_question_by_id(&mut self, question_id: u64, cancelled: bool) -> bool {
        let Some(pos) = self
            .pending_questions
            .iter()
            .position(|p| p.request.id.0 == question_id)
        else {
            return false;
        };
        let removed = self.pending_questions.remove(pos);
        if let Some(pending) = removed {
            let status = if cancelled { "cancelled" } else { "answered" };
            self.pending_scrollback.push(Line::from(Span::styled(
                format!("[ask_user] {status} remotely: {}", pending.request.question),
                self.theme.info_style(),
            )));
        }
        self.question_draft = self
            .pending_questions
            .front()
            .map(|next| QuestionModalDraft::for_request(&next.request));
        self.restore_phase_after_modal();
        true
    }

    fn capture_suspended_phase(&mut self) {
        if self.suspended_phase.is_none()
            && !matches!(
                self.phase,
                TurnPhase::AwaitingApproval
                    | TurnPhase::AwaitingQuestion
                    | TurnPhase::SelectingTree
            )
        {
            self.suspended_phase = Some(self.phase.clone());
        }
    }

    fn restore_phase_after_modal(&mut self) {
        if !self.pending_approvals.is_empty() {
            self.phase = TurnPhase::AwaitingApproval;
        } else if !self.pending_questions.is_empty() {
            self.phase = TurnPhase::AwaitingQuestion;
        } else if self.tree_modal.is_some() {
            self.phase = TurnPhase::SelectingTree;
        } else {
            self.phase = self.suspended_phase.take().unwrap_or(TurnPhase::Idle);
        }
    }

    /// Process an [`AgentEvent`] emitted by `AgentLoop`.
    #[allow(clippy::too_many_lines)]
    pub fn on_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TurnStarted { turn_id } => {
                self.current_turn_usage = TokenUsage::default();
                self.thinking_preview.clear();
                self.tool_cards.clear();
                self.md_parser.reset();
                self.status_notice = None;
                self.spinner_tick = 0;
                self.turn_started_at = Some(Instant::now());
                let next_phase = TurnPhase::Streaming {
                    turn_id,
                    iteration: 1,
                };
                if self.has_active_modal() {
                    self.suspended_phase = Some(next_phase);
                } else {
                    self.phase = next_phase;
                }
            }
            AgentEvent::IterationStarted { iteration } => {
                if let TurnPhase::Streaming {
                    iteration: ref mut it,
                    ..
                } = self.phase
                {
                    *it = iteration;
                } else if let Some(TurnPhase::Streaming {
                    iteration: ref mut it,
                    ..
                }) = self.suspended_phase
                {
                    *it = iteration;
                }
            }
            AgentEvent::ThinkingDelta { text } => {
                self.thinking_preview.push_str(&text);
                trim_tail_chars(&mut self.thinking_preview, 160);
            }
            AgentEvent::TextDelta { text } => {
                self.thinking_preview.clear();
                let committed = self.md_parser.push_chunk(&text);
                self.pending_scrollback.extend(committed);
            }
            AgentEvent::ToolCallStarted {
                call_id,
                name,
                arguments,
            } => self.handle_tool_started(call_id, name, &arguments),
            AgentEvent::ToolCallFinished {
                call_id,
                name,
                is_error,
                output_preview,
            } => self.handle_tool_finished(&call_id, &name, is_error, &output_preview),
            AgentEvent::UsageUpdated { usage } => {
                self.latest_usage = usage;
                self.current_turn_usage.accumulate(&usage);
            }
            AgentEvent::RecoveryTriggered { attempt, reason } => {
                self.flush_markdown_to_scrollback();
                self.pending_scrollback.push(Line::from(vec![
                    Span::styled("↻ ".to_owned(), self.theme.warning_style()),
                    Span::styled(
                        format!("[recovery #{attempt}] {reason}"),
                        self.theme.warning_style(),
                    ),
                ]));
            }
            AgentEvent::PrefixDrifted {
                system_changed,
                tools_changed,
                ..
            } => {
                self.flush_markdown_to_scrollback();
                self.pending_scrollback.push(Line::from(vec![
                    Span::styled("⚠ ".to_owned(), self.theme.warning_style()),
                    Span::styled(
                        format!(
                            "[prefix-drift] static prefix changed (system_changed={system_changed}, tools_changed={tools_changed}); prompt cache will miss"
                        ),
                        self.theme.warning_style(),
                    ),
                ]));
            }
            AgentEvent::ContextCompacted {
                mode,
                span_id,
                tokens_before,
                tokens_after,
                active_sticky_constraints,
                frozen_span_count,
                ..
            } => {
                self.flush_markdown_to_scrollback();
                let span_part = span_id
                    .as_deref()
                    .map_or_else(String::new, |sid| format!(" span={sid}"));
                self.pending_scrollback.push(Line::from(vec![
                    Span::styled("◈ ".to_owned(), self.theme.info_style()),
                    Span::styled(
                        format!(
                            "[compact] mode={mode}{span_part} tokens={tokens_before}->{tokens_after} spans={frozen_span_count} sticky={active_sticky_constraints}"
                        ),
                        self.theme.info_style(),
                    ),
                ]));
            }
            AgentEvent::TurnFinished { outcome } => self.handle_turn_finished(&outcome),
        }
    }

    fn handle_tool_started(
        &mut self,
        call_id: String,
        name: String,
        arguments: &serde_json::Value,
    ) {
        self.flush_markdown_to_scrollback();
        let args_summary = summarize_tool_args(&name, arguments);
        let args_pretty =
            serde_json::to_string_pretty(arguments).unwrap_or_else(|_| arguments.to_string());
        self.tool_cards.push(ToolCard {
            call_id,
            name,
            args_summary,
            args_pretty,
            status: ToolStatus::Running,
            output_preview: String::new(),
            collapsed: !self.tools_expanded,
        });
    }

    fn handle_tool_finished(
        &mut self,
        call_id: &str,
        name: &str,
        is_error: bool,
        output_preview: &str,
    ) {
        let status = if is_error {
            ToolStatus::Failed
        } else {
            ToolStatus::Succeeded
        };
        let mut summary_arg = String::new();
        if let Some(card) = self.tool_cards.iter_mut().find(|c| c.call_id == call_id) {
            card.status = status;
            output_preview.clone_into(&mut card.output_preview);
            summary_arg.clone_from(&card.args_summary);
        }
        let (status_glyph, status_style) = if is_error {
            ("✗", self.theme.error_style())
        } else {
            ("✓", self.theme.success_style())
        };
        let icon = tool_icon(name);
        let first_line = output_preview.lines().next().unwrap_or("").trim();
        let arg_part = if summary_arg.is_empty() {
            String::new()
        } else {
            format!(" {summary_arg}")
        };
        let preview_part = if first_line.is_empty() {
            String::new()
        } else {
            format!(": {}", truncate_chars(first_line, 72))
        };
        self.pending_scrollback.push(Line::from(vec![
            Span::styled(format!("  {status_glyph} "), status_style),
            Span::styled(format!("{icon} "), self.theme.info_style()),
            Span::styled(
                format!("{name}{arg_part}"),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::styled(preview_part, self.theme.dim()),
        ]));
    }

    fn handle_turn_finished(&mut self, outcome: &TurnOutcome) {
        self.flush_markdown_to_scrollback();
        self.thinking_preview.clear();
        self.turn_started_at = None;
        self.turn_elapsed_override = None;
        let turn_total = outcome_usage(outcome);
        self.committed_usage.accumulate(&turn_total);
        self.current_turn_usage = TokenUsage::default();
        if turn_total.input_tokens > 0 {
            self.latest_usage = turn_total;
        }

        let footer = format_turn_footer(outcome, &self.pricing, &self.model, self.theme);
        self.pending_scrollback.push(footer);
        self.pending_scrollback.push(Line::from(""));

        if self.has_active_modal() {
            self.suspended_phase = Some(TurnPhase::Idle);
        } else {
            self.phase = TurnPhase::Idle;
        }
    }

    /// Handle a terminal keyboard event and return the resulting [`TuiAction`].
    pub fn on_key_event(&mut self, key: KeyEvent) -> TuiAction {
        if let Some(req) = self.current_approval().cloned() {
            return self.handle_approval_key(key, &req);
        }
        if let Some(req) = self.current_question().cloned() {
            return self.handle_question_key(key, &req);
        }
        if self.tree_modal.is_some() {
            return self.handle_tree_key(key);
        }

        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c' | 'C') => {
                    if self.is_streaming() {
                        self.status_notice = Some("Cancelling current turn...".to_owned());
                        return TuiAction::CancelTurn;
                    }
                    return TuiAction::Quit;
                }
                KeyCode::Char('d' | 'D') => {
                    if self.input.is_empty() {
                        return TuiAction::Quit;
                    }
                    return TuiAction::None;
                }
                KeyCode::Char('o' | 'O') => {
                    self.tools_expanded = !self.tools_expanded;
                    for card in &mut self.tool_cards {
                        card.collapsed = !self.tools_expanded;
                    }
                    self.status_notice = Some(if self.tools_expanded {
                        "Tool cards expanded (Ctrl+O to collapse)".to_owned()
                    } else {
                        "Tool cards collapsed (Ctrl+O to expand)".to_owned()
                    });
                    return TuiAction::None;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Enter => self.submit_input(),
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    let remove_at = self.cursor - 1;
                    let start_byte = char_to_byte_idx(&self.input, remove_at);
                    let end_byte = char_to_byte_idx(&self.input, self.cursor);
                    self.input.replace_range(start_byte..end_byte, "");
                    self.cursor -= 1;
                }
                TuiAction::None
            }
            KeyCode::Delete => {
                let len = self.input.chars().count();
                if self.cursor < len {
                    let start_byte = char_to_byte_idx(&self.input, self.cursor);
                    let end_byte = char_to_byte_idx(&self.input, self.cursor + 1);
                    self.input.replace_range(start_byte..end_byte, "");
                }
                TuiAction::None
            }
            KeyCode::Left => {
                self.cursor = self.cursor.saturating_sub(1);
                TuiAction::None
            }
            KeyCode::Right => {
                let len = self.input.chars().count();
                if self.cursor < len {
                    self.cursor += 1;
                }
                TuiAction::None
            }
            KeyCode::Home => {
                self.cursor = 0;
                TuiAction::None
            }
            KeyCode::End => {
                self.cursor = self.input.chars().count();
                TuiAction::None
            }
            KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                let byte_idx = char_to_byte_idx(&self.input, self.cursor);
                self.input.insert(byte_idx, ch);
                self.cursor += 1;
                TuiAction::None
            }
            _ => TuiAction::None,
        }
    }

    /// Drain lines ready to be emitted via `terminal.insert_before`.
    pub fn drain_scrollback(&mut self) -> Vec<Line<'static>> {
        std::mem::take(&mut self.pending_scrollback)
    }

    /// Push a system/info line directly into the scrollback queue.
    pub fn push_scrollback_line(&mut self, line: Line<'static>) {
        self.pending_scrollback.push(line);
    }

    /// Compute live token, cache hit ratio, USD cost, and context-window occupancy.
    #[allow(clippy::cast_precision_loss)]
    pub fn cost_summary(&self) -> CostSummary {
        let mut total_usage = self.committed_usage;
        total_usage.accumulate(&self.current_turn_usage);

        let cache_hit_pct = total_usage.cache_hit_ratio() * 100.0;
        let cost = self.pricing.estimate_cost(&self.model, &total_usage);
        let context_window = self.pricing.context_window(&self.model);
        let latest_input_tokens = self.latest_usage.input_tokens;
        let context_pct = context_window
            .filter(|&w| w > 0)
            .map(|window| ((latest_input_tokens as f64 / window as f64) * 100.0).clamp(0.0, 100.0));

        CostSummary {
            total_usage,
            latest_input_tokens,
            context_window,
            context_pct,
            cache_hit_pct,
            cost,
        }
    }

    fn handle_approval_key(&mut self, key: KeyEvent, req: &ApprovalRequest) -> TuiAction {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C'))
        {
            self.resolve_current_approval(ApprovalDecision::Deny {
                reason: "cancelled by user (Ctrl+C)".to_owned(),
            });
            return TuiAction::CancelTurn;
        }

        match key.code {
            KeyCode::Char('1' | 'y' | 'Y') => {
                self.resolve_current_approval(ApprovalDecision::ApproveOnce);
            }
            KeyCode::Char('2' | 'a' | 'A') => {
                self.resolve_current_approval(ApprovalDecision::ApproveForSession {
                    rule_key: req.rule_key.clone(),
                });
            }
            KeyCode::Char('3' | 'n' | 'N') | KeyCode::Esc => {
                self.resolve_current_approval(ApprovalDecision::Deny {
                    reason: "denied by user in TUI".to_owned(),
                });
            }
            _ => {}
        }
        TuiAction::None
    }

    fn handle_question_key(&mut self, key: KeyEvent, req: &AskUserRequest) -> TuiAction {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C'))
        {
            self.resolve_current_question(AskUserAnswer::cancelled());
            return if self.is_streaming() {
                TuiAction::CancelTurn
            } else {
                TuiAction::None
            };
        }

        let in_custom = self.question_draft.as_ref().is_some_and(|d| d.custom_mode);
        if in_custom {
            self.handle_question_custom_key(key, req)
        } else {
            self.handle_question_option_key(key, req)
        }
    }

    fn handle_question_custom_key(&mut self, key: KeyEvent, req: &AskUserRequest) -> TuiAction {
        match key.code {
            KeyCode::Esc => {
                if !req.options.is_empty()
                    && let Some(draft) = self.question_draft.as_mut()
                {
                    draft.custom_mode = false;
                    return TuiAction::None;
                }
                self.resolve_current_question(AskUserAnswer::cancelled());
            }
            KeyCode::Enter => {
                let Some(draft) = self.question_draft.as_ref() else {
                    return TuiAction::None;
                };
                let custom_text = draft.custom_input.trim().to_owned();
                let selected: Vec<String> = if req.multi_select {
                    draft
                        .selected
                        .iter()
                        .filter_map(|&idx| req.options.get(idx).map(|o| o.label.clone()))
                        .collect()
                } else {
                    Vec::new()
                };
                if custom_text.is_empty() && selected.is_empty() {
                    self.status_notice = Some("Type an answer or press Esc to cancel.".to_owned());
                    return TuiAction::None;
                }
                let answer = AskUserAnswer {
                    selected,
                    custom_text: (!custom_text.is_empty()).then_some(custom_text),
                    cancelled: false,
                };
                self.resolve_current_question(answer);
            }
            KeyCode::Backspace => {
                if let Some(draft) = self.question_draft.as_mut()
                    && draft.custom_cursor > 0
                {
                    let idx = char_to_byte_idx(&draft.custom_input, draft.custom_cursor - 1);
                    let end = char_to_byte_idx(&draft.custom_input, draft.custom_cursor);
                    draft.custom_input.drain(idx..end);
                    draft.custom_cursor -= 1;
                }
            }
            KeyCode::Left => {
                if let Some(draft) = self.question_draft.as_mut() {
                    draft.custom_cursor = draft.custom_cursor.saturating_sub(1);
                }
            }
            KeyCode::Right => {
                if let Some(draft) = self.question_draft.as_mut() {
                    let max_chars = draft.custom_input.chars().count();
                    draft.custom_cursor = (draft.custom_cursor + 1).min(max_chars);
                }
            }
            KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                if let Some(draft) = self.question_draft.as_mut() {
                    let byte_idx = char_to_byte_idx(&draft.custom_input, draft.custom_cursor);
                    draft.custom_input.insert(byte_idx, ch);
                    draft.custom_cursor += 1;
                }
            }
            _ => {}
        }
        TuiAction::None
    }

    fn handle_question_option_key(&mut self, key: KeyEvent, req: &AskUserRequest) -> TuiAction {
        let row_count = req.options.len() + usize::from(req.allow_custom_input);
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                if let Some(draft) = self.question_draft.as_mut() {
                    draft.cursor = draft.cursor.saturating_sub(1);
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if let Some(draft) = self.question_draft.as_mut()
                    && row_count > 0
                {
                    draft.cursor = (draft.cursor + 1).min(row_count - 1);
                }
            }
            KeyCode::Char(' ') => {
                if let Some(draft) = self.question_draft.as_mut() {
                    if req.allow_custom_input && draft.cursor == req.options.len() {
                        draft.custom_mode = true;
                    } else if req.multi_select
                        && draft.cursor < req.options.len()
                        && !draft.selected.remove(&draft.cursor)
                    {
                        draft.selected.insert(draft.cursor);
                    }
                }
            }
            KeyCode::Char('c' | 'C') if req.allow_custom_input => {
                if let Some(draft) = self.question_draft.as_mut() {
                    draft.custom_mode = true;
                }
            }
            KeyCode::Char(digit @ '1'..='9') => {
                let idx = (digit as usize) - ('1' as usize);
                if let Some(opt) = req.options.get(idx) {
                    if req.multi_select {
                        if let Some(draft) = self.question_draft.as_mut() {
                            draft.cursor = idx;
                            if !draft.selected.remove(&idx) {
                                draft.selected.insert(idx);
                            }
                        }
                    } else {
                        self.resolve_current_question(AskUserAnswer::single(opt.label.clone()));
                    }
                }
            }
            KeyCode::Enter => {
                let Some(draft) = self.question_draft.as_mut() else {
                    return TuiAction::None;
                };
                if req.allow_custom_input && draft.cursor == req.options.len() {
                    draft.custom_mode = true;
                    return TuiAction::None;
                }
                if !req.multi_select {
                    if let Some(opt) = req.options.get(draft.cursor) {
                        self.resolve_current_question(AskUserAnswer::single(opt.label.clone()));
                    }
                    return TuiAction::None;
                }
                let mut chosen: Vec<String> = draft
                    .selected
                    .iter()
                    .filter_map(|&idx| req.options.get(idx).map(|o| o.label.clone()))
                    .collect();
                if chosen.is_empty()
                    && let Some(opt) = req.options.get(draft.cursor)
                {
                    chosen.push(opt.label.clone());
                }
                let custom = draft.custom_input.trim().to_owned();
                let answer = AskUserAnswer {
                    selected: chosen,
                    custom_text: (!custom.is_empty()).then_some(custom),
                    cancelled: false,
                };
                self.resolve_current_question(answer);
            }
            KeyCode::Esc => {
                self.resolve_current_question(AskUserAnswer::cancelled());
            }
            _ => {}
        }
        TuiAction::None
    }

    fn handle_tree_key(&mut self, key: KeyEvent) -> TuiAction {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C'))
        {
            self.tree_modal = None;
            self.restore_phase_after_modal();
            return TuiAction::None;
        }

        let Some(modal) = self.tree_modal.as_mut() else {
            return TuiAction::None;
        };

        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                modal.selected = modal.selected.saturating_sub(1);
                TuiAction::None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                let last = modal.visible_nodes().len().saturating_sub(1);
                modal.selected = (modal.selected + 1).min(last);
                TuiAction::None
            }
            KeyCode::Home | KeyCode::Char('g') => {
                modal.selected = 0;
                TuiAction::None
            }
            KeyCode::End | KeyCode::Char('G') => {
                modal.selected = modal.visible_nodes().len().saturating_sub(1);
                TuiAction::None
            }
            KeyCode::Char('v' | 'V') | KeyCode::Tab => {
                modal.toggle_view_mode();
                TuiAction::None
            }
            KeyCode::Char('r' | 'R' | ' ') => {
                modal.restore_workspace = !modal.restore_workspace;
                TuiAction::None
            }
            KeyCode::Enter => {
                let Some(modal) = self.tree_modal.take() else {
                    return TuiAction::None;
                };
                self.restore_phase_after_modal();
                let Some(node) = modal.selected_node().cloned() else {
                    return TuiAction::None;
                };
                match node.kind {
                    TreeNodeKind::SafetyBackup { .. } => TuiAction::RestoreSafety {
                        snapshot_id: Some(node.entry_id),
                    },
                    TreeNodeKind::SessionEntry => TuiAction::SwitchBranch(BranchRequest {
                        target_entry_id: node.entry_id,
                        label: modal.branch_label,
                        restore_workspace: modal.restore_workspace,
                    }),
                }
            }
            KeyCode::Esc | KeyCode::Char('q' | 'Q') => {
                self.tree_modal = None;
                self.restore_phase_after_modal();
                TuiAction::None
            }
            _ => TuiAction::None,
        }
    }

    fn submit_input(&mut self) -> TuiAction {
        let text = self.input.trim().to_owned();
        self.input.clear();
        self.cursor = 0;

        if text.is_empty() {
            return TuiAction::None;
        }

        if let Some(action) = self.try_handle_slash_command(&text) {
            return action;
        }

        if self.is_streaming() {
            self.pending_scrollback.push(Line::from(vec![
                Span::styled(
                    "[steer] ".to_owned(),
                    self.theme.branch_style().add_modifier(Modifier::BOLD),
                ),
                Span::raw(text.clone()),
            ]));
            TuiAction::SteerTurn(text)
        } else {
            self.pending_scrollback.push(Line::from(vec![
                Span::styled("› ".to_owned(), self.theme.brand_title()),
                Span::styled(text.clone(), Style::default().add_modifier(Modifier::BOLD)),
            ]));
            TuiAction::SubmitTurn(text)
        }
    }

    fn flush_markdown_to_scrollback(&mut self) {
        let remaining = self.md_parser.finish();
        self.pending_scrollback.extend(remaining);
    }

    fn try_handle_slash_command(&mut self, text: &str) -> Option<TuiAction> {
        match text {
            "/quit" | "/exit" => return Some(TuiAction::Quit),
            "/clear" => {
                self.tool_cards.clear();
                self.thinking_preview.clear();
                self.status_notice = Some("Cleared active tool cards.".to_owned());
                return Some(TuiAction::None);
            }
            "/tree" => {
                if self.is_streaming() {
                    self.status_notice = Some(
                        "Cannot open /tree while a turn is running (Ctrl+C to interrupt first)."
                            .to_owned(),
                    );
                    return Some(TuiAction::None);
                }
                return Some(TuiAction::OpenTree { label: None });
            }
            _ => {}
        }

        if let Some(rest) = text.strip_prefix("/tree ") {
            if self.is_streaming() {
                self.status_notice = Some(
                    "Cannot open /tree while a turn is running (Ctrl+C to interrupt first)."
                        .to_owned(),
                );
                return Some(TuiAction::None);
            }
            let label = (!rest.trim().is_empty()).then(|| rest.trim().to_owned());
            return Some(TuiAction::OpenTree { label });
        }

        if text == "/branch" {
            if self.is_streaming() {
                self.status_notice = Some(
                    "Cannot switch branch while a turn is running (Ctrl+C to interrupt first)."
                        .to_owned(),
                );
                return Some(TuiAction::None);
            }
            return Some(TuiAction::OpenTree { label: None });
        }

        if let Some(rest) = text.strip_prefix("/branch ") {
            if self.is_streaming() {
                self.status_notice = Some(
                    "Cannot switch branch while a turn is running (Ctrl+C to interrupt first)."
                        .to_owned(),
                );
                return Some(TuiAction::None);
            }
            return Some(self.parse_branch_command(rest));
        }

        if text == "/restore-safety" {
            if self.is_streaming() {
                self.status_notice = Some(
                    "Cannot restore safety backup while a turn is running (Ctrl+C to interrupt first)."
                        .to_owned(),
                );
                return Some(TuiAction::None);
            }
            return Some(TuiAction::RestoreSafety { snapshot_id: None });
        }

        if let Some(rest) = text.strip_prefix("/restore-safety ") {
            if self.is_streaming() {
                self.status_notice = Some(
                    "Cannot restore safety backup while a turn is running (Ctrl+C to interrupt first)."
                        .to_owned(),
                );
                return Some(TuiAction::None);
            }
            let trimmed = rest.trim();
            let snapshot_id = (!trimmed.is_empty()).then(|| trimmed.to_owned());
            return Some(TuiAction::RestoreSafety { snapshot_id });
        }

        if text == "/mcp-refresh" {
            return Some(TuiAction::RefreshMcp);
        }

        if text == "/rename" {
            self.status_notice = Some("Usage: /rename <new session title>".to_owned());
            return Some(TuiAction::None);
        }

        if let Some(rest) = text.strip_prefix("/rename ") {
            if self.is_streaming() {
                self.status_notice = Some(
                    "Cannot rename session while a turn is running (Ctrl+C to interrupt first)."
                        .to_owned(),
                );
                return Some(TuiAction::None);
            }
            let title = rest.trim();
            if title.is_empty() {
                self.status_notice = Some("Usage: /rename <new session title>".to_owned());
                return Some(TuiAction::None);
            }
            return Some(TuiAction::RenameSession {
                title: title.to_owned(),
            });
        }

        None
    }

    fn parse_branch_command(&mut self, rest: &str) -> TuiAction {
        let mut no_restore = false;
        let mut positional = Vec::new();
        for tok in rest.split_whitespace() {
            if tok == "--no-restore" {
                no_restore = true;
            } else {
                positional.push(tok);
            }
        }

        match positional.as_slice() {
            [] => TuiAction::OpenTree { label: None },
            [first, extra @ ..] if looks_like_entry_id(first) => {
                let label = if extra.is_empty() {
                    None
                } else {
                    Some(extra.join(" "))
                };
                TuiAction::SwitchBranch(BranchRequest {
                    target_entry_id: (*first).to_owned(),
                    label,
                    restore_workspace: !no_restore && self.shadow_git_enabled,
                })
            }
            many => {
                let label = Some(many.join(" "));
                if let Some(leaf) = self.active_leaf_id.clone() {
                    TuiAction::SwitchBranch(BranchRequest {
                        target_entry_id: leaf,
                        label,
                        restore_workspace: false,
                    })
                } else {
                    TuiAction::OpenTree { label }
                }
            }
        }
    }
}

fn looks_like_entry_id(token: &str) -> bool {
    let Some(digits) = token.strip_prefix('e') else {
        return false;
    };
    !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
}

fn format_question_resolution(question: &str, answer: &AskUserAnswer) -> String {
    let q_short = truncate_chars(question, 48);
    if answer.cancelled {
        return format!("[question] dismissed: {q_short}");
    }
    let mut parts = answer.selected.clone();
    if let Some(custom) = &answer.custom_text {
        parts.push(format!("custom:{custom}"));
    }
    format!("[question] {q_short} -> {}", parts.join(", "))
}

fn format_turn_footer(
    outcome: &TurnOutcome,
    pricing: &PricingCatalog,
    model: &str,
    theme: Theme,
) -> Line<'static> {
    match outcome {
        TurnOutcome::Completed {
            iterations,
            total_usage,
            ..
        } => {
            let cache_pct = total_usage.cache_hit_ratio() * 100.0;
            let cost_str = pricing
                .estimate_cost(model, total_usage)
                .map_or_else(String::new, |c| format!(" cost=${:.4}", c.total_usd));
            Line::from(vec![
                Span::styled("● ".to_owned(), theme.brand_accent()),
                Span::styled(
                    format!(
                        "[done] iters={iterations} in={} cached={} ({cache_pct:.1}%) out={}{cost_str}",
                        total_usage.input_tokens,
                        total_usage.cache_read_tokens,
                        total_usage.output_tokens,
                    ),
                    theme.dim(),
                ),
            ])
        }
        TurnOutcome::Interrupted {
            reason,
            iterations,
            total_usage,
        } => Line::from(Span::styled(
            format!(
                "[interrupted] reason={reason} iters={iterations} in={} out={}",
                total_usage.input_tokens, total_usage.output_tokens
            ),
            theme.warning_style(),
        )),
        TurnOutcome::Failed {
            error,
            iterations,
            total_usage,
        } => Line::from(Span::styled(
            format!(
                "[failed] error={error} iters={iterations} in={} out={}",
                total_usage.input_tokens, total_usage.output_tokens
            ),
            theme.error_style(),
        )),
    }
}

fn summarize_tool_args(name: &str, args: &serde_json::Value) -> String {
    match name {
        "read" | "write" | "edit" => args
            .get("path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned(),
        "bash" => args
            .get("command")
            .and_then(serde_json::Value::as_str)
            .map_or_else(String::new, |cmd| truncate_chars(cmd, 48)),
        "grep" | "glob" => args
            .get("pattern")
            .and_then(serde_json::Value::as_str)
            .map_or_else(String::new, |p| truncate_chars(p, 40)),
        "subagent" => {
            let mode = args
                .get("mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("read_only");
            let text = args
                .get("label")
                .and_then(serde_json::Value::as_str)
                .or_else(|| args.get("task").and_then(serde_json::Value::as_str))
                .unwrap_or("");
            format!("[{mode}] {}", truncate_chars(text, 34))
        }
        "ask_user" => args
            .get("question")
            .and_then(serde_json::Value::as_str)
            .map_or_else(String::new, |q| truncate_chars(q, 44)),
        "tool_search" => args
            .get("query")
            .and_then(serde_json::Value::as_str)
            .map_or_else(String::new, |q| truncate_chars(q, 44)),
        "expand_span" => args
            .get("span_id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(String::new, |s| truncate_chars(s, 44)),
        "tool_call" => args
            .get("tool")
            .and_then(serde_json::Value::as_str)
            .map_or_else(String::new, |t| truncate_chars(t, 44)),
        _ => truncate_chars(&args.to_string(), 40),
    }
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let single = text.lines().next().unwrap_or("").trim();
    if single.chars().count() <= max_chars {
        return single.to_owned();
    }
    let prefix: String = single.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{prefix}…")
}

fn trim_tail_chars(buf: &mut String, max_chars: usize) {
    let total = buf.chars().count();
    if total <= max_chars {
        return;
    }
    let drop_chars = total - max_chars;
    let byte_offset = char_to_byte_idx(buf, drop_chars);
    buf.drain(..byte_offset);
}

#[cfg(test)]
mod tests {
    use orangeagent_sandbox::{ApprovalBroker, CommandGuard, OperationRequest, SandboxProfile};
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    use super::*;

    #[test]
    fn ctrl_o_toggles_tool_cards_and_enter_submits_or_steers() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);

        for ch in "inspect".chars() {
            state.on_key_event(KeyEvent::from(KeyCode::Char(ch)));
        }
        assert_eq!(
            state.on_key_event(KeyEvent::from(KeyCode::Enter)),
            TuiAction::SubmitTurn("inspect".into())
        );
        assert_eq!(state.input, "");

        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t1".into(),
        });
        state.on_agent_event(AgentEvent::ToolCallStarted {
            call_id: "c1".into(),
            name: "edit".into(),
            arguments: json!({ "path": "src/lib.rs" }),
        });
        assert!(state.tool_cards[0].collapsed);

        state.on_key_event(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(!state.tool_cards[0].collapsed);

        for ch in "check tests".chars() {
            state.on_key_event(KeyEvent::from(KeyCode::Char(ch)));
        }
        assert_eq!(
            state.on_key_event(KeyEvent::from(KeyCode::Enter)),
            TuiAction::SteerTurn("check tests".into())
        );

        assert_eq!(
            state.on_key_event(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            TuiAction::CancelTurn
        );
    }

    #[tokio::test]
    async fn approval_modal_keys_drive_broker_three_states() {
        let dir = tempfile::tempdir().expect("tempdir");
        let guard = CommandGuard::new(dir.path());
        let assessment = guard.assess(&OperationRequest::ShellCommand {
            command: "rm -rf /tmp/demo".into(),
            workdir: dir.path().to_path_buf(),
            profile: SandboxProfile::WorkspaceOffline,
        });
        assert!(!assessment.is_allowed());

        let (broker, mut rx) = ApprovalBroker::channel();
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);

        let b1 = broker.clone();
        let a1 = assessment.clone();
        let h1 = tokio::spawn(async move {
            b1.check_and_request("s1", &a1, "rm", "rm -rf", CancellationToken::new())
                .await
        });

        let pending1 = rx.recv().await.expect("pending 1");
        state.push_approval(pending1);
        assert_eq!(state.phase, TurnPhase::AwaitingApproval);
        state.on_key_event(KeyEvent::from(KeyCode::Char('y')));
        assert_eq!(state.phase, TurnPhase::Idle);
        assert!(h1.await.expect("join").is_allowed());
    }

    #[test]
    fn cost_summary_uses_pricing_catalog_and_tracks_cache_savings() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t1".into(),
        });
        state.on_agent_event(AgentEvent::UsageUpdated {
            usage: TokenUsage {
                input_tokens: 100_000,
                output_tokens: 5_000,
                cache_read_tokens: 80_000,
                cache_write_tokens: 0,
                reasoning_tokens: 0,
            },
        });

        let summary = state.cost_summary();
        assert!((summary.cache_hit_pct - 80.0).abs() < 1e-6);
        assert_eq!(summary.context_window, Some(200_000));
        assert!((summary.context_pct.expect("ctx") - 50.0).abs() < 1e-6);
        let cost = summary.cost.expect("pricing lookup");
        assert!(cost.total_usd > 0.0);
        assert!(cost.cache_savings_usd > 0.0);
    }

    fn sample_entry_node(
        id: &str,
        role: &str,
        preview: &str,
        sha: Option<&str>,
        elided_above: usize,
        active: bool,
    ) -> SessionTreeNode {
        SessionTreeNode {
            entry_id: id.into(),
            parent_id: None,
            depth: 1,
            prefix: "└─ ".into(),
            role_label: role.into(),
            preview: preview.into(),
            checkpoint_sha: sha.map(ToOwned::to_owned),
            resolved_checkpoint_sha: sha.map(ToOwned::to_owned),
            branch_labels: vec![],
            is_active_leaf: active,
            is_on_active_branch: true,
            is_leaf: active,
            kind: TreeNodeKind::SessionEntry,
            elided_above,
        }
    }

    fn type_and_enter(state: &mut TuiState, cmd: &str) -> TuiAction {
        for ch in cmd.chars() {
            state.on_key_event(KeyEvent::from(KeyCode::Char(ch)));
        }
        state.on_key_event(KeyEvent::from(KeyCode::Enter))
    }

    #[test]
    fn tree_modal_navigation_view_toggle_and_safety_selection() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.set_shadow_git_enabled(true);
        state.set_active_leaf(Some("e000005".into()));

        let compact_nodes = vec![
            sample_entry_node("e000001", "root", "session", None, 0, false),
            sample_entry_node("e000002", "asst", "turn 1", Some("sha1111"), 0, false),
            sample_entry_node("e000005", "asst", "turn 2", Some("sha2222"), 2, true),
            SessionTreeNode {
                entry_id: "safety-1".into(),
                parent_id: Some("e000005".into()),
                depth: 0,
                prefix: "⚑ ".into(),
                role_label: "safe".into(),
                preview: "pre-rollback backup".into(),
                checkpoint_sha: Some("sha9999".into()),
                resolved_checkpoint_sha: Some("sha9999".into()),
                branch_labels: vec![],
                is_active_leaf: false,
                is_on_active_branch: false,
                is_leaf: false,
                kind: TreeNodeKind::SafetyBackup {
                    commit_sha: "sha9999".into(),
                    from_leaf_id: Some("e000005".into()),
                },
                elided_above: 0,
            },
        ];
        let mut full_nodes = compact_nodes.clone();
        full_nodes.insert(
            2,
            sample_entry_node("e000003", "tool", "read output", Some("sha1111"), 0, false),
        );

        state.open_tree_modal(compact_nodes, full_nodes, None);
        assert_eq!(state.phase, TurnPhase::SelectingTree);
        assert_eq!(
            state.tree_modal().expect("modal").view_mode,
            TreeViewMode::CompactTurns
        );
        assert_eq!(state.tree_modal().expect("modal").selected, 2);
        assert!(state.tree_modal().expect("modal").restore_workspace);

        state.on_key_event(KeyEvent::from(KeyCode::Char('v')));
        assert_eq!(
            state.tree_modal().expect("modal").view_mode,
            TreeViewMode::FullNodes
        );
        assert_eq!(
            state
                .tree_modal()
                .expect("modal")
                .selected_node()
                .expect("sel")
                .entry_id,
            "e000005"
        );
        state.on_key_event(KeyEvent::from(KeyCode::Tab));
        assert_eq!(
            state.tree_modal().expect("modal").view_mode,
            TreeViewMode::CompactTurns
        );

        state.on_key_event(KeyEvent::from(KeyCode::Down));
        assert_eq!(
            state.on_key_event(KeyEvent::from(KeyCode::Enter)),
            TuiAction::RestoreSafety {
                snapshot_id: Some("safety-1".into())
            }
        );

        let simple = vec![
            sample_entry_node("e000001", "root", "session", None, 0, false),
            sample_entry_node("e000002", "asst", "turn 1", Some("sha1111"), 0, true),
        ];
        state.open_tree_modal(simple.clone(), simple, None);
        state.on_key_event(KeyEvent::from(KeyCode::Char('r')));
        assert!(!state.tree_modal().expect("modal").restore_workspace);
        assert_eq!(
            state.on_key_event(KeyEvent::from(KeyCode::Enter)),
            TuiAction::SwitchBranch(BranchRequest {
                target_entry_id: "e000002".into(),
                label: None,
                restore_workspace: false,
            })
        );
        assert_eq!(state.phase, TurnPhase::Idle);
        assert!(state.tree_modal().is_none());
    }

    #[test]
    fn tree_and_branch_slash_commands_respect_streaming_guard() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.set_shadow_git_enabled(true);

        assert_eq!(
            type_and_enter(&mut state, "/tree"),
            TuiAction::OpenTree { label: None }
        );
        assert_eq!(
            type_and_enter(&mut state, "/restore-safety safety-1"),
            TuiAction::RestoreSafety {
                snapshot_id: Some("safety-1".into())
            }
        );
        assert_eq!(
            type_and_enter(&mut state, "/branch e000002 exp --no-restore"),
            TuiAction::SwitchBranch(BranchRequest {
                target_entry_id: "e000002".into(),
                label: Some("exp".into()),
                restore_workspace: false,
            })
        );

        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t-busy".into(),
        });
        assert_eq!(type_and_enter(&mut state, "/tree"), TuiAction::None);
        assert!(
            state
                .status_notice
                .as_deref()
                .is_some_and(|n| n.contains("Cannot open /tree"))
        );
    }

    fn spawn_test_question(
        broker: orangeagent_harness::AskUserBroker,
        question: &str,
        options: Vec<&str>,
        multi_select: bool,
        allow_custom_input: bool,
    ) -> tokio::task::JoinHandle<orangeagent_harness::AskUserOutcome> {
        use orangeagent_harness::{AskUserId, QuestionOption};

        let q = question.to_owned();
        let opts = options.into_iter().map(QuestionOption::new).collect();
        tokio::spawn(async move {
            broker
                .ask(
                    AskUserRequest {
                        id: AskUserId(0),
                        turn_id: "t1".into(),
                        call_id: "c1".into(),
                        question: q,
                        options: opts,
                        multi_select,
                        allow_custom_input,
                    },
                    CancellationToken::new(),
                )
                .await
        })
    }

    #[tokio::test]
    async fn ask_user_modal_single_select_multi_select_custom_and_escape() {
        use orangeagent_harness::{AskUserBroker, AskUserOutcome};

        let (broker, mut rx) = AskUserBroker::channel();
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);

        // 1. Single-select via number shortcut '2'
        let h1 = spawn_test_question(broker.clone(), "Target?", vec!["Rust", "Go"], false, true);
        state.push_question(rx.recv().await.expect("q1"));
        assert_eq!(state.phase, TurnPhase::AwaitingQuestion);
        state.on_key_event(KeyEvent::from(KeyCode::Char('2')));
        assert_eq!(state.phase, TurnPhase::Idle);
        assert_eq!(
            h1.await.expect("h1"),
            AskUserOutcome::Answered(AskUserAnswer::single("Go"))
        );

        // 2. Multi-select via Space + Enter
        let h2 = spawn_test_question(
            broker.clone(),
            "Checks?",
            vec!["fmt", "clippy", "test"],
            true,
            true,
        );
        state.push_question(rx.recv().await.expect("q2"));
        state.on_key_event(KeyEvent::from(KeyCode::Char(' ')));
        state.on_key_event(KeyEvent::from(KeyCode::Down));
        state.on_key_event(KeyEvent::from(KeyCode::Down));
        state.on_key_event(KeyEvent::from(KeyCode::Char(' ')));
        state.on_key_event(KeyEvent::from(KeyCode::Enter));
        assert_eq!(
            h2.await.expect("h2"),
            AskUserOutcome::Answered(AskUserAnswer::multi(vec!["fmt".into(), "test".into()]))
        );

        // 3. Custom text mode + Esc fallback
        let h3 = spawn_test_question(broker.clone(), "Name?", vec![], false, true);
        state.push_question(rx.recv().await.expect("q3"));
        for ch in "auth_v2".chars() {
            state.on_key_event(KeyEvent::from(KeyCode::Char(ch)));
        }
        state.on_key_event(KeyEvent::from(KeyCode::Enter));
        assert_eq!(
            h3.await.expect("h3"),
            AskUserOutcome::Answered(AskUserAnswer::custom("auth_v2"))
        );

        let h4 = spawn_test_question(broker, "Continue?", vec!["Yes"], false, false);
        state.push_question(rx.recv().await.expect("q4"));
        state.on_key_event(KeyEvent::from(KeyCode::Esc));
        assert_eq!(
            h4.await.expect("h4"),
            AskUserOutcome::Answered(AskUserAnswer::cancelled())
        );
    }

    #[test]
    fn mcp_refresh_and_rename_slash_commands_emit_expected_actions() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        assert_eq!(
            type_and_enter(&mut state, "/mcp-refresh"),
            TuiAction::RefreshMcp
        );
        assert_eq!(
            type_and_enter(&mut state, "/rename   Fix SQLite Index  "),
            TuiAction::RenameSession {
                title: "Fix SQLite Index".into(),
            }
        );
        assert_eq!(type_and_enter(&mut state, "/rename"), TuiAction::None);
        assert!(
            state
                .status_notice
                .as_deref()
                .is_some_and(|msg| msg.contains("Usage: /rename"))
        );
    }

    #[test]
    fn step45_tui_state_renders_context_compacted_event_to_scrollback() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.on_agent_event(AgentEvent::ContextCompacted {
            mode: "full".into(),
            span_id: Some("span-1".into()),
            tokens_before: 9_000,
            tokens_after: 2_100,
            compacted_messages: 6,
            kept_messages: 2,
            active_sticky_constraints: 3,
            frozen_span_count: 1,
        });
        let lines = state.drain_scrollback();
        let rendered: String = lines
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            rendered.contains("[compact] mode=full span=span-1 tokens=9000->2100 spans=1 sticky=3")
        );
    }
}
