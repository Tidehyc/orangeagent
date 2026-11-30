use std::collections::VecDeque;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use orangeagent_ai::{CostBreakdown, PricingCatalog, TokenUsage};
use orangeagent_core::{AgentEvent, TurnOutcome};
use orangeagent_sandbox::{ApprovalDecision, ApprovalRequest, PendingApproval};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::runner::outcome_usage;
use crate::tui::markdown::MarkdownStreamParser;

/// Current execution phase of the TUI state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnPhase {
    Idle,
    Streaming { turn_id: String, iteration: usize },
    AwaitingApproval,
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
        Self {
            model: model.into(),
            workspace_display: workspace_display.into(),
            session_label,
            phase: TurnPhase::Idle,
            suspended_phase: None,
            pricing: PricingCatalog::builtin(),
            committed_usage: TokenUsage::default(),
            current_turn_usage: TokenUsage::default(),
            latest_usage: TokenUsage::default(),
            md_parser: MarkdownStreamParser::new(),
            thinking_preview: String::new(),
            tool_cards: Vec::new(),
            tools_expanded: false,
            pending_approvals: VecDeque::new(),
            pending_scrollback: Vec::new(),
            input: String::new(),
            cursor: 0,
            status_notice: None,
        }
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

    /// Enqueue a [`PendingApproval`] from `ApprovalBroker` and display the modal.
    pub fn push_approval(&mut self, pending: PendingApproval) {
        if self.pending_approvals.is_empty() && !matches!(self.phase, TurnPhase::AwaitingApproval) {
            self.suspended_phase = Some(self.phase.clone());
            self.phase = TurnPhase::AwaitingApproval;
        }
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
        let color = match &decision {
            ApprovalDecision::Deny { .. } => Color::Red,
            ApprovalDecision::ApproveOnce | ApprovalDecision::ApproveForSession { .. } => {
                Color::Green
            }
        };
        self.pending_scrollback
            .push(Line::from(Span::styled(label, Style::default().fg(color))));

        let _ = pending.respond(decision);

        if self.pending_approvals.is_empty() {
            self.phase = self.suspended_phase.take().unwrap_or(TurnPhase::Idle);
        }
        true
    }

    /// Process an [`AgentEvent`] emitted by `AgentLoop`.
    pub fn on_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TurnStarted { turn_id } => {
                self.current_turn_usage = TokenUsage::default();
                self.thinking_preview.clear();
                self.tool_cards.clear();
                self.md_parser.reset();
                self.status_notice = None;
                let next_phase = TurnPhase::Streaming {
                    turn_id,
                    iteration: 1,
                };
                if self.pending_approvals.is_empty() {
                    self.phase = next_phase;
                } else {
                    self.suspended_phase = Some(next_phase);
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
                self.pending_scrollback.push(Line::from(Span::styled(
                    format!("[recovery #{attempt}] {reason}"),
                    Style::default().fg(Color::Yellow),
                )));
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
        let badge = if is_error { "ERR" } else { "ok" };
        let color = if is_error { Color::Red } else { Color::Green };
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
            Span::styled(format!("[{badge}] "), Style::default().fg(color)),
            Span::styled(
                format!("{name}{arg_part}"),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::styled(preview_part, Style::default().fg(Color::DarkGray)),
        ]));
    }

    fn handle_turn_finished(&mut self, outcome: &TurnOutcome) {
        self.flush_markdown_to_scrollback();
        self.thinking_preview.clear();
        let turn_total = outcome_usage(outcome);
        self.committed_usage.accumulate(&turn_total);
        self.current_turn_usage = TokenUsage::default();
        if turn_total.input_tokens > 0 {
            self.latest_usage = turn_total;
        }

        let footer = format_turn_footer(outcome, &self.pricing, &self.model);
        self.pending_scrollback.push(footer);
        self.pending_scrollback.push(Line::from(""));

        if self.pending_approvals.is_empty() {
            self.phase = TurnPhase::Idle;
        } else {
            self.suspended_phase = Some(TurnPhase::Idle);
        }
    }

    /// Handle a terminal keyboard event and return the resulting [`TuiAction`].
    pub fn on_key_event(&mut self, key: KeyEvent) -> TuiAction {
        if let Some(req) = self.current_approval().cloned() {
            return self.handle_approval_key(key, &req);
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

    fn submit_input(&mut self) -> TuiAction {
        let text = self.input.trim().to_owned();
        self.input.clear();
        self.cursor = 0;

        if text.is_empty() {
            return TuiAction::None;
        }

        match text.as_str() {
            "/quit" | "/exit" => return TuiAction::Quit,
            "/clear" => {
                self.tool_cards.clear();
                self.thinking_preview.clear();
                self.status_notice = Some("Cleared active tool cards.".to_owned());
                return TuiAction::None;
            }
            _ => {}
        }

        if self.is_streaming() {
            self.pending_scrollback.push(Line::from(vec![
                Span::styled("[steer] ".to_owned(), Style::default().fg(Color::Magenta)),
                Span::raw(text.clone()),
            ]));
            TuiAction::SteerTurn(text)
        } else {
            self.pending_scrollback.push(Line::from(vec![
                Span::styled(
                    "› ".to_owned(),
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(text.clone(), Style::default().add_modifier(Modifier::BOLD)),
            ]));
            TuiAction::SubmitTurn(text)
        }
    }

    fn flush_markdown_to_scrollback(&mut self) {
        let remaining = self.md_parser.finish();
        self.pending_scrollback.extend(remaining);
    }
}

fn format_turn_footer(
    outcome: &TurnOutcome,
    pricing: &PricingCatalog,
    model: &str,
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
            Line::from(Span::styled(
                format!(
                    "[done] iters={iterations} in={} cached={} ({cache_pct:.1}%) out={}{cost_str}",
                    total_usage.input_tokens,
                    total_usage.cache_read_tokens,
                    total_usage.output_tokens,
                ),
                Style::default().fg(Color::DarkGray),
            ))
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
            Style::default().fg(Color::Yellow),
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
            Style::default().fg(Color::Red),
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
}
