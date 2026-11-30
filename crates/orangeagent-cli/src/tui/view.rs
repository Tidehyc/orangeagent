use std::io;

use orangeagent_sandbox::ApprovalRequest;
use ratatui::backend::Backend;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Widget, Wrap};
use ratatui::{Frame, Terminal};

use crate::tui::markdown::{looks_like_diff, style_diff_lines};
use crate::tui::state::{ToolCard, ToolStatus, TreeModalState, TuiState, TurnPhase};

/// Render the Inline Viewport frame (activity cards or approval modal + composer + status bar).
pub fn render_frame(state: &TuiState, frame: &mut Frame<'_>) {
    let area = frame.area();
    if area.height == 0 || area.width == 0 {
        return;
    }

    let chunks = Layout::vertical([
        Constraint::Min(3),
        Constraint::Length(3),
        Constraint::Length(1),
    ])
    .split(area);

    if let Some(req) = state.current_approval() {
        let modal_area = Rect {
            x: area.x,
            y: area.y,
            width: area.width,
            height: area.height.saturating_sub(1),
        };
        render_approval_modal(req, state.pending_approval_count(), modal_area, frame);
        render_status_bar(state, chunks[2], frame);
        return;
    }

    if let Some(modal) = state.tree_modal() {
        let modal_area = Rect {
            x: area.x,
            y: area.y,
            width: area.width,
            height: area.height.saturating_sub(1),
        };
        render_tree_modal(modal, modal_area, frame);
        render_status_bar(state, chunks[2], frame);
        return;
    }

    render_activity_pane(state, chunks[0], frame);
    render_input_composer(state, chunks[1], frame);
    render_status_bar(state, chunks[2], frame);
}

/// Write committed history lines above the Inline Viewport into the terminal's native scrollback.
pub fn flush_scrollback<B: Backend>(
    terminal: &mut Terminal<B>,
    lines: &[Line<'static>],
) -> io::Result<()> {
    if lines.is_empty() {
        return Ok(());
    }
    let width = terminal.size()?.width.max(1);
    let height = measure_wrapped_height(lines, width).max(1);
    let text = Text::from(lines.to_vec());
    terminal.insert_before(height, |buf| {
        Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .render(buf.area, buf);
    })
}

fn measure_wrapped_height(lines: &[Line<'static>], width: u16) -> u16 {
    let w = usize::from(width.max(1));
    let rows: usize = lines
        .iter()
        .map(|line| {
            let line_width = line.width();
            if line_width == 0 {
                1
            } else {
                line_width.div_ceil(w)
            }
        })
        .sum();
    u16::try_from(rows).unwrap_or(u16::MAX)
}

fn render_activity_pane(state: &TuiState, area: Rect, frame: &mut Frame<'_>) {
    let mut lines: Vec<Line<'static>> = Vec::new();

    if !state.thinking_preview.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("thinking: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                state.thinking_preview.clone(),
                Style::default()
                    .fg(Color::Gray)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]));
    }

    for card in &state.tool_cards {
        render_tool_card(card, &mut lines);
    }

    if let Some(pending_md) = state.md_parser.preview_pending() {
        lines.push(pending_md);
    }

    if lines.is_empty() {
        if let Some(notice) = &state.status_notice {
            lines.push(Line::from(Span::styled(
                notice.clone(),
                Style::default().fg(Color::Yellow),
            )));
        } else {
            let hint = match &state.phase {
                TurnPhase::Idle => {
                    "Ready. Type a prompt and press Enter (/quit to exit, Ctrl+O toggle tools)."
                }
                TurnPhase::Streaming { .. } => {
                    "Streaming response... (Enter to steer, Ctrl+C to interrupt)"
                }
                TurnPhase::AwaitingApproval => "Awaiting approval decision...",
                TurnPhase::SelectingTree => "Selecting branch in session tree...",
            };
            lines.push(Line::from(Span::styled(
                hint.to_owned(),
                Style::default().fg(Color::DarkGray),
            )));
        }
    }

    let max_lines = usize::from(area.height.saturating_sub(2));
    if max_lines > 0 && lines.len() > max_lines {
        let start = lines.len() - max_lines;
        lines.drain(..start);
    }

    let title = match &state.phase {
        TurnPhase::Idle => " OrangeAgent (Inline) ".to_owned(),
        TurnPhase::Streaming { iteration, .. } => {
            format!(" OrangeAgent · iter #{iteration} ")
        }
        TurnPhase::AwaitingApproval => " OrangeAgent · Approval Required ".to_owned(),
        TurnPhase::SelectingTree => " OrangeAgent · Session Tree ".to_owned(),
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(title);

    let paragraph = Paragraph::new(Text::from(lines))
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(paragraph, area);
}

fn render_tool_card(card: &ToolCard, lines: &mut Vec<Line<'static>>) {
    let (icon, status_text, color) = match card.status {
        ToolStatus::Running => ("…", "running", Color::Yellow),
        ToolStatus::Succeeded => ("✓", "ok", Color::Green),
        ToolStatus::Failed => ("✗", "ERR", Color::Red),
    };
    let chevron = if card.collapsed { "▸" } else { "▾" };
    let arg_part = if card.args_summary.is_empty() {
        String::new()
    } else {
        format!(" {}", card.args_summary)
    };

    lines.push(Line::from(vec![
        Span::styled(format!("{chevron} "), Style::default().fg(Color::Cyan)),
        Span::styled(
            format!("[{icon} {status_text}] "),
            Style::default().fg(color),
        ),
        Span::styled(
            format!("{}{arg_part}", card.name),
            Style::default().add_modifier(Modifier::BOLD),
        ),
    ]));

    if card.collapsed {
        return;
    }

    for arg_line in card.args_pretty.lines().take(6) {
        lines.push(Line::from(Span::styled(
            format!("    {arg_line}"),
            Style::default().fg(Color::DarkGray),
        )));
    }

    if !card.output_preview.is_empty() {
        if card.name == "edit" || looks_like_diff(&card.output_preview) {
            for diff_line in style_diff_lines(&card.output_preview).into_iter().take(10) {
                let mut spans = vec![Span::raw("    ".to_owned())];
                spans.extend(diff_line.spans);
                lines.push(Line::from(spans));
            }
        } else {
            for out_line in card.output_preview.lines().take(6) {
                lines.push(Line::from(Span::styled(
                    format!("    {out_line}"),
                    Style::default().fg(Color::Gray),
                )));
            }
        }
    }
}

fn render_input_composer(state: &TuiState, area: Rect, frame: &mut Frame<'_>) {
    let prompt_label = if state.is_streaming() {
        " Steer (Enter to inject) "
    } else {
        " Prompt "
    };
    let border_color = if state.is_streaming() {
        Color::Magenta
    } else {
        Color::Cyan
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .title(prompt_label);

    let line = if state.input.is_empty() {
        Line::from(vec![
            Span::styled("› ", Style::default().fg(Color::Cyan)),
            Span::styled(
                "Ask OrangeAgent to inspect or edit...",
                Style::default().fg(Color::DarkGray),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("› ", Style::default().fg(Color::Cyan)),
            Span::raw(state.input.clone()),
        ])
    };

    let inner = block.inner(area);
    let paragraph = Paragraph::new(line).block(block);
    frame.render_widget(paragraph, area);

    if inner.width > 2 && inner.height > 0 {
        let cursor_chars = u16::try_from(state.cursor).unwrap_or(u16::MAX);
        let max_offset = inner.width.saturating_sub(3);
        let x = inner.x + 2 + cursor_chars.min(max_offset);
        let y = inner.y;
        frame.set_cursor_position(Position::new(x, y));
    }
}

fn render_approval_modal(
    req: &ApprovalRequest,
    queued_count: usize,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    frame.render_widget(Clear, area);

    let queue_suffix = if queued_count > 1 {
        format!(" (+{} queued)", queued_count - 1)
    } else {
        String::new()
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
        .title(format!(
            " Sandbox Approval #{} [{:?}]{queue_suffix} ",
            req.id.0, req.category
        ));

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Summary: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(req.summary.clone()),
        ]),
        Line::from(vec![
            Span::styled("Rule:    ", Style::default().add_modifier(Modifier::BOLD)),
            Span::styled(req.rule_key.clone(), Style::default().fg(Color::Cyan)),
        ]),
    ];

    for detail_line in req.detail.lines().take(5) {
        lines.push(Line::from(Span::styled(
            detail_line.to_owned(),
            Style::default().fg(Color::Gray),
        )));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled(
            "[1/y] Approve Once  ",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            "[2/a] Approve Session  ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            "[3/n/Esc] Deny",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
    ]));

    let modal = Paragraph::new(Text::from(lines))
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(modal, area);
}

fn render_tree_modal(modal: &TreeModalState, area: Rect, frame: &mut Frame<'_>) {
    frame.render_widget(Clear, area);

    let mode_tag = match modal.view_mode {
        crate::tui::time_machine::TreeViewMode::CompactTurns => "Compact",
        crate::tui::time_machine::TreeViewMode::FullNodes => "Full",
    };
    let title = match &modal.branch_label {
        Some(label) => format!(" Session Tree [{mode_tag}] (/branch {label}) "),
        None => format!(" Session Tree [{mode_tag}] (/tree) "),
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .title(title);

    let visible_rows = usize::from(area.height.saturating_sub(4)).max(1);
    let nodes = modal.visible_nodes();
    let total = nodes.len();
    let start = if modal.selected >= visible_rows {
        (modal.selected + 1 - visible_rows).min(total.saturating_sub(visible_rows))
    } else {
        0
    };
    let end = (start + visible_rows).min(total);

    let mut lines = Vec::with_capacity(visible_rows + 2);
    for (idx, node) in nodes[start..end].iter().enumerate() {
        lines.push(render_tree_node_line(node, start + idx == modal.selected));
    }

    let restore_box = if modal.restore_workspace {
        "[x]"
    } else {
        "[ ]"
    };
    let is_safety_selected = modal.selected_node().is_some_and(|n| {
        matches!(
            n.kind,
            crate::tui::time_machine::TreeNodeKind::SafetyBackup { .. }
        )
    });
    let enter_label = if is_safety_selected {
        "[Enter] Restore Safety  "
    } else {
        "[Enter] Switch  "
    };

    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled("[↑/↓ j/k] Select  ", Style::default().fg(Color::Cyan)),
        Span::styled("[v/Tab] View  ", Style::default().fg(Color::Magenta)),
        Span::styled(
            format!("[r/Space] Restore: {restore_box}  "),
            Style::default()
                .fg(if modal.restore_workspace {
                    Color::Green
                } else {
                    Color::Yellow
                })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(enter_label, Style::default().fg(Color::Green)),
        Span::styled("[Esc/q] Cancel", Style::default().fg(Color::DarkGray)),
    ]));

    let modal_widget = Paragraph::new(Text::from(lines))
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(modal_widget, area);
}

fn render_tree_node_line(
    node: &crate::tui::time_machine::SessionTreeNode,
    is_selected: bool,
) -> Line<'static> {
    let pointer = if is_selected { "▶ " } else { "  " };
    let active_mark = if node.is_active_leaf { "*" } else { " " };
    let is_safety = matches!(
        node.kind,
        crate::tui::time_machine::TreeNodeKind::SafetyBackup { .. }
    );

    let mut row_spans = vec![
        Span::styled(
            format!("{pointer}{active_mark}"),
            Style::default()
                .fg(if is_selected {
                    Color::Yellow
                } else {
                    Color::Green
                })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            node.prefix.clone(),
            Style::default().fg(if is_safety {
                Color::Yellow
            } else {
                Color::DarkGray
            }),
        ),
        Span::styled(
            format!("{} ", node.entry_id),
            Style::default().fg(if is_safety {
                Color::Yellow
            } else if node.is_on_active_branch {
                Color::Cyan
            } else {
                Color::DarkGray
            }),
        ),
        Span::styled(
            format!("[{}] ", node.role_label),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(if is_safety {
                    Modifier::BOLD
                } else {
                    Modifier::empty()
                }),
        ),
        Span::raw(node.preview.clone()),
    ];

    if node.elided_above > 0 {
        row_spans.push(Span::styled(
            format!(" (+{} steps)", node.elided_above),
            Style::default().fg(Color::DarkGray),
        ));
    }

    if let Some(sha) = &node.resolved_checkpoint_sha {
        let short = &sha[..sha.len().min(7)];
        let git_color = if node.checkpoint_sha.is_some() {
            Color::Green
        } else {
            Color::DarkGray
        };
        row_spans.push(Span::styled(
            format!(" [git:{short}]"),
            Style::default().fg(git_color),
        ));
    }

    if !node.branch_labels.is_empty() {
        row_spans.push(Span::styled(
            format!(" [branch:{}]", node.branch_labels.join(",")),
            Style::default().fg(Color::Magenta),
        ));
    }

    let mut line = Line::from(row_spans);
    if is_selected {
        line = line.style(Style::default().add_modifier(Modifier::REVERSED));
    }
    line
}

fn render_status_bar(state: &TuiState, area: Rect, frame: &mut Frame<'_>) {
    let summary = state.cost_summary();
    let phase_label = match &state.phase {
        TurnPhase::Idle => "idle".to_owned(),
        TurnPhase::Streaming { iteration, .. } => format!("run#{iteration}"),
        TurnPhase::AwaitingApproval => "approval".to_owned(),
        TurnPhase::SelectingTree => "tree".to_owned(),
    };

    let cost_part = summary.cost.map_or_else(
        || "cost n/a".to_owned(),
        |c| format!("${:.4} (saved ${:.4})", c.total_usd, c.cache_savings_usd),
    );
    let ctx_part = summary
        .context_pct
        .map_or_else(|| "ctx n/a".to_owned(), |pct| format!("ctx {pct:.0}%"));
    let leaf_part = state
        .active_leaf_id
        .as_deref()
        .map_or_else(String::new, |id| format!(" | {id}"));

    let text = format!(
        " {} | {}{} | in:{} out:{} cache:{:.1}% | {} | {} | /tree · Ctrl+O · Ctrl+C",
        state.model,
        phase_label,
        leaf_part,
        summary.total_usage.input_tokens,
        summary.total_usage.output_tokens,
        summary.cache_hit_pct,
        cost_part,
        ctx_part,
    );

    let bar = Paragraph::new(Line::from(Span::styled(
        text,
        Style::default().bg(Color::DarkGray).fg(Color::White),
    )));
    frame.render_widget(bar, area);
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent};
    use orangeagent_ai::TokenUsage;
    use orangeagent_core::{AgentEvent, TurnOutcome};
    use orangeagent_sandbox::{ApprovalBroker, CommandGuard, OperationRequest, SandboxProfile};
    use ratatui::backend::TestBackend;
    use ratatui::{Terminal, TerminalOptions, Viewport};
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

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

    #[test]
    fn test_backend_renders_collapsed_and_expanded_diff_tool_cards_and_status_bar() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t1".into(),
        });
        state.on_agent_event(AgentEvent::ToolCallStarted {
            call_id: "c_edit".into(),
            name: "edit".into(),
            arguments: json!({ "path": "calc.rs" }),
        });
        state.on_agent_event(AgentEvent::ToolCallFinished {
            call_id: "c_edit".into(),
            name: "edit".into(),
            is_error: false,
            output_preview: "--- a/calc.rs\n+++ b/calc.rs\n@@ -1,3 +1,3 @@\n-    a - b\n+    a + b"
                .into(),
        });
        state.on_agent_event(AgentEvent::UsageUpdated {
            usage: TokenUsage {
                input_tokens: 100_000,
                output_tokens: 10_000,
                cache_read_tokens: 85_000,
                cache_write_tokens: 0,
                reasoning_tokens: 0,
            },
        });

        let backend = TestBackend::new(96, 16);
        let mut terminal = Terminal::new(backend).expect("test terminal");

        // Collapsed card view + status bar
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw collapsed");
        let collapsed_text = buffer_text(terminal.backend());
        assert!(collapsed_text.contains("▸ [✓ ok] edit calc.rs"));
        assert!(!collapsed_text.contains("+    a + b"));
        assert!(collapsed_text.contains("claude-sonnet-4-6"));
        assert!(collapsed_text.contains("cache:85.0%"));
        assert!(collapsed_text.contains("ctx 50%"));
        assert!(collapsed_text.contains('$'));

        // Expand via Ctrl+O -> unified diff lines appear with green/red styling
        state.on_key_event(KeyEvent::new(
            KeyCode::Char('o'),
            crossterm::event::KeyModifiers::CONTROL,
        ));
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw expanded");
        let expanded_text = buffer_text(terminal.backend());
        assert!(expanded_text.contains("▾ [✓ ok] edit calc.rs"));
        assert!(expanded_text.contains("+    a + b"));
        assert!(expanded_text.contains("-    a - b"));

        // Verify green style on added diff cell
        let buf = terminal.backend().buffer();
        let has_green_plus = (0..buf.area.height).any(|y| {
            (0..buf.area.width)
                .any(|x| buf[(x, y)].symbol() == "+" && buf[(x, y)].fg == Color::Green)
        });
        let has_red_minus = (0..buf.area.height).any(|y| {
            (0..buf.area.width).any(|x| buf[(x, y)].symbol() == "-" && buf[(x, y)].fg == Color::Red)
        });
        assert!(has_green_plus, "expected green '+' diff cell");
        assert!(has_red_minus, "expected red '-' diff cell");
    }

    #[tokio::test]
    async fn test_backend_renders_approval_modal_and_handles_three_states() {
        let dir = tempfile::tempdir().expect("tempdir");
        let guard = CommandGuard::new(dir.path());
        let assessment = guard.assess(&OperationRequest::ShellCommand {
            command: "rm -rf /tmp/danger".into(),
            workdir: dir.path().to_path_buf(),
            profile: SandboxProfile::WorkspaceOffline,
        });

        let (broker, mut rx) = ApprovalBroker::channel();
        let mut state = TuiState::new("gpt-4o-mini", "/ws", None);

        let b1 = broker.clone();
        let a1 = assessment.clone();
        let h1 = tokio::spawn(async move {
            b1.check_and_request(
                "s1",
                &a1,
                "bash: rm -rf",
                "command: rm -rf",
                CancellationToken::new(),
            )
            .await
        });

        state.push_approval(rx.recv().await.expect("pending 1"));
        let mut terminal = Terminal::new(TestBackend::new(90, 14)).expect("terminal");
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw modal");
        let modal_text = buffer_text(terminal.backend());
        assert!(modal_text.contains("Sandbox Approval #1"));
        assert!(modal_text.contains("[1/y] Approve Once"));
        assert!(modal_text.contains("[2/a] Approve Session"));
        assert!(modal_text.contains("[3/n/Esc] Deny"));

        // Press 'a' -> ApproveForSession
        state.on_key_event(KeyEvent::from(KeyCode::Char('a')));
        assert!(h1.await.expect("join").is_allowed());

        // Same rule in same session should pass immediately without prompting
        let out_cached = broker
            .check_and_request(
                "s1",
                &assessment,
                "bash: rm -rf",
                "command: rm -rf",
                CancellationToken::new(),
            )
            .await;
        assert!(out_cached.is_allowed());

        // Different session 's2' still prompts -> press 'n' to Deny
        let b2 = broker.clone();
        let a2 = assessment.clone();
        let h2 = tokio::spawn(async move {
            b2.check_and_request(
                "s2",
                &a2,
                "bash: rm -rf",
                "command: rm -rf",
                CancellationToken::new(),
            )
            .await
        });
        state.push_approval(rx.recv().await.expect("pending 2"));
        state.on_key_event(KeyEvent::from(KeyCode::Char('n')));
        assert!(!h2.await.expect("join").is_allowed());
    }

    #[test]
    fn test_backend_inline_viewport_commits_scrollback_with_insert_before() {
        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t1".into(),
        });
        state.on_agent_event(AgentEvent::TextDelta {
            text: "# Heading\nFixed bug with `edit`.\n".into(),
        });
        state.on_agent_event(AgentEvent::TurnFinished {
            outcome: TurnOutcome::Completed {
                final_text: "Fixed bug with `edit`.".into(),
                iterations: 1,
                total_usage: TokenUsage {
                    input_tokens: 1_000,
                    output_tokens: 50,
                    cache_read_tokens: 800,
                    cache_write_tokens: 0,
                    reasoning_tokens: 0,
                },
            },
        });

        let backend = TestBackend::new(80, 18);
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Inline(8),
            },
        )
        .expect("inline terminal");

        let lines = state.drain_scrollback();
        flush_scrollback(&mut terminal, &lines).expect("insert_before");
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw inline frame");

        let full = buffer_text(terminal.backend());
        assert!(full.contains("# Heading"));
        assert!(full.contains("Fixed bug with edit."));
        assert!(full.contains("[done] iters=1"));
        assert!(full.contains("OrangeAgent (Inline)"));
    }

    fn sample_tree_node(
        id: &str,
        role: &str,
        preview: &str,
        sha: Option<&str>,
        elided_above: usize,
        active: bool,
    ) -> crate::tui::time_machine::SessionTreeNode {
        crate::tui::time_machine::SessionTreeNode {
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
            kind: crate::tui::time_machine::TreeNodeKind::SessionEntry,
            elided_above,
        }
    }

    #[test]
    fn test_backend_renders_session_tree_modal_with_checkpoints_and_restore_toggle() {
        use crate::tui::time_machine::{SessionTreeNode, TreeNodeKind};

        let mut state = TuiState::new("claude-sonnet-4-6", "/ws", None);
        state.set_shadow_git_enabled(true);
        state.set_active_leaf(Some("e000005".into()));

        let mut n2 = sample_tree_node(
            "e000002",
            "asst",
            "turn 1 response",
            Some("abc1234deadbeef"),
            0,
            false,
        );
        n2.branch_labels = vec!["baseline".into()];
        let compact = vec![
            sample_tree_node("e000001", "root", "session-demo", None, 0, false),
            n2,
            sample_tree_node(
                "e000005",
                "asst",
                "turn 2 prompt",
                Some("def5678cafebabe"),
                2,
                true,
            ),
            SessionTreeNode {
                entry_id: "safety-1".into(),
                parent_id: Some("e000005".into()),
                depth: 0,
                prefix: "⚑ ".into(),
                role_label: "safe".into(),
                preview: "pre-rollback backup".into(),
                checkpoint_sha: Some("feed12345".into()),
                resolved_checkpoint_sha: Some("feed12345".into()),
                branch_labels: vec![],
                is_active_leaf: false,
                is_on_active_branch: false,
                is_leaf: false,
                kind: TreeNodeKind::SafetyBackup {
                    commit_sha: "feed12345".into(),
                    from_leaf_id: Some("e000005".into()),
                },
                elided_above: 0,
            },
        ];
        let mut full = compact.clone();
        full.insert(
            2,
            sample_tree_node(
                "e000003",
                "tool",
                "intermediate tool",
                Some("abc1234deadbeef"),
                0,
                false,
            ),
        );

        state.open_tree_modal(compact, full, None);

        let mut terminal = Terminal::new(TestBackend::new(108, 14)).expect("terminal");
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw compact tree modal");
        let rendered = buffer_text(terminal.backend());
        assert!(rendered.contains("Session Tree [Compact] (/tree)"));
        assert!(rendered.contains("(+2 steps)"));
        assert!(rendered.contains("[git:abc1234]"));
        assert!(rendered.contains("[branch:baseline]"));
        assert!(rendered.contains("[safe] pre-rollback backup"));
        assert!(rendered.contains("[v/Tab] View"));
        assert!(rendered.contains("Restore: [x]"));

        state.on_key_event(KeyEvent::from(KeyCode::Char('v')));
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw full tree modal");
        let full_rendered = buffer_text(terminal.backend());
        assert!(full_rendered.contains("Session Tree [Full] (/tree)"));
        assert!(full_rendered.contains("[tool] intermediate tool"));

        state.on_key_event(KeyEvent::from(KeyCode::Down));
        state.on_key_event(KeyEvent::from(KeyCode::Char(' ')));
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw toggled");
        let toggled = buffer_text(terminal.backend());
        assert!(toggled.contains("Restore: [ ]"));
        assert!(toggled.contains("[Enter] Restore Safety"));
    }
}
