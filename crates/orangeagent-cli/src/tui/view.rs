use std::io;

use orangeagent_harness::AskUserRequest;
use orangeagent_sandbox::ApprovalRequest;
use ratatui::backend::Backend;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Widget, Wrap};
use ratatui::{Frame, Terminal};

use crate::tui::markdown::{looks_like_diff, style_diff_lines_with_theme};
use crate::tui::state::{
    QuestionModalDraft, ToolCard, ToolStatus, TreeModalState, TuiState, TurnPhase,
};
use crate::tui::theme::{ColorTier, Theme, format_elapsed, render_context_bar, tool_icon};

const ORANGE_MASCOT_PIXELS: [&str; 10] = [
    ".....SGGG...",
    "..AOOOOOOA..",
    ".OOHHOOOOOO.",
    "AOOHOOOOOOOA",
    "OOOOOOOOOOOO",
    "OOOEOOOOEOOO",
    "OOBEOOOOEBOO",
    "ADOOOOOOOODA",
    ".DDOOOOOODD.",
    "..ADDDDDDA..",
];

/// Render the Inline Viewport frame (activity cards or modal + composer + status bar).
pub fn render_frame(state: &TuiState, frame: &mut Frame<'_>) {
    let area = frame.area();
    if area.height == 0 || area.width == 0 {
        return;
    }

    let chunks = Layout::vertical([
        Constraint::Min(2),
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
        render_approval_modal(
            req,
            state.pending_approval_count(),
            state.theme,
            modal_area,
            frame,
        );
        render_status_bar(state, chunks[2], frame);
        return;
    }

    if let Some(req) = state.current_question()
        && let Some(draft) = state.question_draft()
    {
        let modal_area = Rect {
            x: area.x,
            y: area.y,
            width: area.width,
            height: area.height.saturating_sub(1),
        };
        render_question_modal(
            req,
            draft,
            state.pending_question_count(),
            state.theme,
            modal_area,
            frame,
        );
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
        render_tree_modal(modal, state.theme, modal_area, frame);
        render_status_bar(state, chunks[2], frame);
        return;
    }

    render_activity_pane(state, chunks[0], frame);
    render_input_composer(state, chunks[1], frame);
    render_status_bar(state, chunks[2], frame);
}

/// Build the spacious 9-line rounded welcome card with the 12x10 round pixel orange mascot.
#[must_use]
pub fn build_welcome_card(
    state: &TuiState,
    loaded_messages: usize,
    width: u16,
) -> Vec<Line<'static>> {
    let theme = state.theme;
    let card_width = usize::from(width.clamp(48, 96));
    let inner = card_width.saturating_sub(2);
    let border_style = theme.border_subtle();
    let show_mascot = card_width >= 68;

    let title_text = "OrangeAgent · Inline TUI";
    let top_prefix_width = 3 + Line::from(title_text).width() + 1;
    let top_fill = card_width.saturating_sub(top_prefix_width + 1);
    let top_line = Line::from(vec![
        Span::styled("╭─ ".to_owned(), border_style),
        Span::styled(title_text.to_owned(), theme.brand_title()),
        Span::styled(format!(" {}╮", "─".repeat(top_fill)), border_style),
    ]);
    let blank_row = Line::from(vec![
        Span::styled("│".to_owned(), border_style),
        Span::raw(" ".repeat(inner)),
        Span::styled("│".to_owned(), border_style),
    ]);

    let left_col = |pair_idx: usize| {
        if show_mascot {
            render_mascot_row(pair_idx, theme)
        } else {
            vec![Span::raw("  ".to_owned())]
        }
    };

    let shadow_label = if state.shadow_git_enabled {
        "on"
    } else {
        "off"
    };
    let shadow_style = if state.shadow_git_enabled {
        theme.success_style()
    } else {
        theme.muted()
    };
    let msg_word = if loaded_messages == 1 { "msg" } else { "msgs" };
    let row0 = format_card_row(
        left_col(0),
        Span::styled("OrangeAgent".to_owned(), theme.brand_title()),
        " · Rust Coding Agent",
        theme.muted(),
        inner,
        theme,
    );
    let row1 = format_card_row(
        left_col(1),
        Span::styled("Model:   ".to_owned(), theme.dim()),
        &state.model,
        theme.brand_accent().add_modifier(Modifier::BOLD),
        inner,
        theme,
    );
    let row2 = format_card_row(
        left_col(2),
        Span::styled("Session: ".to_owned(), theme.dim()),
        &format!("Shadow-Git: {shadow_label} ({loaded_messages} {msg_word})"),
        shadow_style,
        inner,
        theme,
    );
    let row3 = format_card_row(
        left_col(3),
        Span::styled("Dir:     ".to_owned(), theme.dim()),
        &state.workspace_display,
        theme.code_body(),
        inner,
        theme,
    );
    let row4 = format_card_row(
        left_col(4),
        Span::styled("Keys:    ".to_owned(), theme.dim()),
        "/tree branch · Ctrl+O tools · Ctrl+C stop",
        theme.muted(),
        inner,
        theme,
    );
    let bot_line = Line::from(Span::styled(
        format!("╰{}╯", "─".repeat(inner)),
        border_style,
    ));

    vec![
        top_line,
        blank_row.clone(),
        row0,
        row1,
        row2,
        row3,
        row4,
        blank_row,
        bot_line,
    ]
}

fn render_mascot_row(pair_idx: usize, theme: Theme) -> Vec<Span<'static>> {
    let top_row = ORANGE_MASCOT_PIXELS[pair_idx * 2];
    let bot_row = ORANGE_MASCOT_PIXELS[pair_idx * 2 + 1];
    let mut spans = Vec::with_capacity(14);
    spans.push(Span::raw("   ".to_owned()));

    for (top_px, bot_px) in top_row.chars().zip(bot_row.chars()) {
        if theme.tier() == ColorTier::None {
            let t_on = !matches!(top_px, '.' | 'E' | 'A');
            let b_on = !matches!(bot_px, '.' | 'E' | 'A');
            let ch = match (t_on, b_on) {
                (false, false) => " ",
                (true, false) => "▀",
                (false, true) => "▄",
                (true, true) => "█",
            };
            spans.push(Span::raw(ch.to_owned()));
            continue;
        }
        let span = match (
            theme.mascot_pixel_color(top_px),
            theme.mascot_pixel_color(bot_px),
        ) {
            (None, None) => Span::raw(" ".to_owned()),
            (Some(t), None) => Span::styled("▀".to_owned(), Style::default().fg(t)),
            (None, Some(b)) => Span::styled("▄".to_owned(), Style::default().fg(b)),
            (Some(t), Some(b)) if t == b => Span::styled("█".to_owned(), Style::default().fg(t)),
            (Some(t), Some(b)) => Span::styled("▀".to_owned(), Style::default().fg(t).bg(b)),
        };
        spans.push(span);
    }

    spans.push(Span::raw("    ".to_owned()));
    spans
}

fn format_card_row(
    left: Vec<Span<'static>>,
    prefix: Span<'static>,
    value: &str,
    value_style: Style,
    inner: usize,
    theme: Theme,
) -> Line<'static> {
    let left_width = Line::from(left.clone()).width();
    let prefix_width = prefix.width();
    let max_val_width = inner.saturating_sub(left_width + prefix_width + 1);
    let fitted = fit_to_display_width(value, max_val_width);
    let val_width = Line::from(fitted.as_str()).width();
    let pad = inner.saturating_sub(left_width + prefix_width + val_width);

    let mut spans = Vec::with_capacity(left.len() + 5);
    spans.push(Span::styled("│".to_owned(), theme.border_subtle()));
    spans.extend(left);
    spans.push(prefix);
    spans.push(Span::styled(fitted, value_style));
    spans.push(Span::raw(" ".repeat(pad)));
    spans.push(Span::styled("│".to_owned(), theme.border_subtle()));
    Line::from(spans)
}

fn fit_to_display_width(text: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    if Line::from(text).width() <= max_width {
        return text.to_owned();
    }
    let ellipsis = "…";
    let target = max_width.saturating_sub(1);
    let mut out = String::new();
    for ch in text.chars() {
        let mut next = out.clone();
        next.push(ch);
        if Line::from(next.as_str()).width() > target {
            break;
        }
        out = next;
    }
    out.push_str(ellipsis);
    out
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
    if area.height == 0 {
        return;
    }
    let header_area = Rect {
        x: area.x,
        y: area.y,
        width: area.width,
        height: 1,
    };
    let divider = build_activity_divider(state, area.width);
    frame.render_widget(Paragraph::new(divider), header_area);

    if area.height <= 1 {
        return;
    }
    let body_area = Rect {
        x: area.x,
        y: area.y + 1,
        width: area.width,
        height: area.height - 1,
    };

    let theme = state.theme;
    let mut lines: Vec<Line<'static>> = Vec::new();
    if !state.thinking_preview.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("◌ thinking: ".to_owned(), theme.dim()),
            Span::styled(state.thinking_preview.clone(), theme.italic_muted()),
        ]));
    }
    for card in &state.tool_cards {
        render_tool_card(card, state.spinner_glyph(), theme, &mut lines);
    }
    if let Some(pending_md) = state.md_parser.preview_pending() {
        lines.push(pending_md);
    }
    if lines.is_empty() {
        if let Some(notice) = &state.status_notice {
            lines.push(Line::from(Span::styled(
                notice.clone(),
                theme.warning_style(),
            )));
        } else {
            let hint = match &state.phase {
                TurnPhase::Idle => {
                    "Ready. Type a prompt and press Enter (/tree branches, Ctrl+O toggle tools)."
                }
                TurnPhase::Streaming { .. } => {
                    "Streaming response... (Enter to steer, Ctrl+C to interrupt)"
                }
                TurnPhase::AwaitingApproval => "Awaiting approval decision...",
                TurnPhase::AwaitingQuestion => "Awaiting user question response...",
                TurnPhase::SelectingTree => "Selecting branch in session tree...",
            };
            lines.push(Line::from(Span::styled(hint.to_owned(), theme.dim())));
        }
    }

    let max_lines = usize::from(body_area.height);
    if max_lines > 0 && lines.len() > max_lines {
        let start = lines.len() - max_lines;
        lines.drain(..start);
    }

    let paragraph = Paragraph::new(Text::from(lines)).wrap(Wrap { trim: false });
    frame.render_widget(paragraph, body_area);
}

fn build_activity_divider(state: &TuiState, width: u16) -> Line<'static> {
    let theme = state.theme;
    let total_w = usize::from(width);
    let mut spans = vec![Span::styled("── ".to_owned(), theme.border_subtle())];

    match &state.phase {
        TurnPhase::Idle => {
            spans.push(Span::styled("● ".to_owned(), theme.brand_accent()));
            spans.push(Span::styled(
                "OrangeAgent (Inline)".to_owned(),
                theme.brand_title(),
            ));
        }
        TurnPhase::Streaming { iteration, .. } => {
            let spinner = state.spinner_glyph();
            spans.push(Span::styled(format!("{spinner} "), theme.brand_title()));
            spans.push(Span::styled(
                format!("Streaming · iter #{iteration}"),
                theme.brand_accent().add_modifier(Modifier::BOLD),
            ));
            if let Some(elapsed) = state.turn_elapsed() {
                spans.push(Span::styled(
                    format!(" · {}", format_elapsed(elapsed)),
                    theme.muted(),
                ));
            }
        }
        TurnPhase::AwaitingApproval => {
            spans.push(Span::styled(
                "⚑ Approval Required".to_owned(),
                theme.warning_style().add_modifier(Modifier::BOLD),
            ));
        }
        TurnPhase::AwaitingQuestion => {
            spans.push(Span::styled(
                "? Question for User".to_owned(),
                theme.brand_title(),
            ));
        }
        TurnPhase::SelectingTree => {
            spans.push(Span::styled(
                "⎇ Session Tree".to_owned(),
                theme.info_style().add_modifier(Modifier::BOLD),
            ));
        }
    }

    let used = Line::from(spans.clone()).width();
    if used + 1 < total_w {
        let fill = total_w - used - 1;
        spans.push(Span::styled(
            format!(" {}", "─".repeat(fill)),
            theme.border_subtle(),
        ));
    }
    Line::from(spans)
}

fn render_tool_card(
    card: &ToolCard,
    spinner_glyph: &str,
    theme: Theme,
    lines: &mut Vec<Line<'static>>,
) {
    let (status_glyph, status_style) = match card.status {
        ToolStatus::Running => (spinner_glyph, theme.warning_style()),
        ToolStatus::Succeeded => ("✓", theme.success_style()),
        ToolStatus::Failed => ("✗", theme.error_style()),
    };
    let chevron = if card.collapsed { "▸" } else { "▾" };
    let icon = tool_icon(&card.name);
    let arg_part = if card.args_summary.is_empty() {
        String::new()
    } else {
        format!(" {}", card.args_summary)
    };

    lines.push(Line::from(vec![
        Span::styled(format!("{chevron} "), theme.brand_accent()),
        Span::styled(format!("{status_glyph} "), status_style),
        Span::styled(format!("{icon} "), theme.info_style()),
        Span::styled(
            format!("{}{arg_part}", card.name),
            Style::default().add_modifier(Modifier::BOLD),
        ),
    ]));

    if card.collapsed {
        return;
    }

    for arg_line in card.args_pretty.lines().take(6) {
        lines.push(Line::from(vec![
            Span::styled("  ▎ ".to_owned(), theme.dim()),
            Span::styled(arg_line.to_owned(), theme.muted()),
        ]));
    }

    if !card.output_preview.is_empty() {
        if card.name == "edit" || looks_like_diff(&card.output_preview) {
            for diff_line in style_diff_lines_with_theme(&card.output_preview, theme)
                .into_iter()
                .take(10)
            {
                let mut spans = vec![Span::raw("  ".to_owned())];
                spans.extend(diff_line.spans);
                lines.push(Line::from(spans));
            }
        } else {
            for out_line in card.output_preview.lines().take(6) {
                lines.push(Line::from(vec![
                    Span::styled("  ▎ ".to_owned(), theme.code_bar()),
                    Span::styled(out_line.to_owned(), theme.code_body()),
                ]));
            }
        }
    }
}

fn render_input_composer(state: &TuiState, area: Rect, frame: &mut Frame<'_>) {
    let theme = state.theme;
    let streaming = state.is_streaming();
    let title_span = if streaming {
        Span::styled(
            " Steer (Enter to inject) ".to_owned(),
            theme.branch_style().add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(" Prompt ".to_owned(), theme.brand_title())
    };
    let border_style = if streaming {
        theme.border_steer()
    } else {
        theme.border_focus()
    };
    let prompt_style = if streaming {
        theme.branch_style().add_modifier(Modifier::BOLD)
    } else {
        theme.brand_title()
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(border_style)
        .title(Line::from(title_span));

    let line = if state.input.is_empty() {
        Line::from(vec![
            Span::styled("› ".to_owned(), prompt_style),
            Span::styled(
                "Ask OrangeAgent to inspect or edit...".to_owned(),
                theme.dim(),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("› ".to_owned(), prompt_style),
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
    theme: Theme,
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
        .border_type(BorderType::Rounded)
        .border_style(theme.border_warning())
        .title(format!(
            " ⚑ Sandbox Approval #{} [{:?}]{queue_suffix} ",
            req.id.0, req.category
        ));

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Summary: ".to_owned(), theme.brand_title()),
            Span::raw(req.summary.clone()),
        ]),
        Line::from(vec![
            Span::styled("Rule:    ".to_owned(), theme.dim()),
            Span::styled(req.rule_key.clone(), theme.info_style()),
        ]),
    ];

    for detail_line in req.detail.lines().take(5) {
        lines.push(Line::from(vec![
            Span::styled("▎ ".to_owned(), theme.warning_style()),
            Span::styled(detail_line.to_owned(), theme.muted()),
        ]));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled("[1/y] Approve Once".to_owned(), theme.action_approve()),
        Span::styled("  ·  ".to_owned(), theme.dim()),
        Span::styled("[2/a] Approve Session".to_owned(), theme.action_session()),
        Span::styled("  ·  ".to_owned(), theme.dim()),
        Span::styled("[3/n/Esc] Deny".to_owned(), theme.action_deny()),
    ]));

    let modal = Paragraph::new(Text::from(lines))
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(modal, area);
}

fn render_question_modal(
    req: &AskUserRequest,
    draft: &QuestionModalDraft,
    queued_count: usize,
    theme: Theme,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    frame.render_widget(Clear, area);

    let mode_tag = if req.multi_select { "Multi" } else { "Single" };
    let queue_suffix = if queued_count > 1 {
        format!(" (+{} queued)", queued_count - 1)
    } else {
        String::new()
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(theme.border_focus())
        .title(format!(
            " ? Question #{} [{mode_tag}]{queue_suffix} ",
            req.id.0
        ));

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Prompt: ".to_owned(), theme.brand_title()),
            Span::raw(req.question.clone()),
        ]),
        Line::from(""),
    ];

    append_question_option_lines(req, draft, theme, &mut lines);
    lines.push(Line::from(""));
    lines.push(build_question_footer_hints(req, draft, theme));

    let modal = Paragraph::new(Text::from(lines))
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(modal, area);
}

fn append_question_option_lines(
    req: &AskUserRequest,
    draft: &QuestionModalDraft,
    theme: Theme,
    lines: &mut Vec<Line<'static>>,
) {
    for (idx, opt) in req.options.iter().enumerate() {
        let focused = !draft.custom_mode && draft.cursor == idx;
        let pointer = if focused { "▶ " } else { "  " };
        let marker = if req.multi_select {
            if draft.selected.contains(&idx) {
                "[✓] "
            } else {
                "[ ] "
            }
        } else if focused {
            "◉ "
        } else {
            "◯ "
        };
        let num_hint = if idx < 9 {
            format!("[{}] ", idx + 1)
        } else {
            String::new()
        };
        let mut spans = vec![
            Span::styled(pointer.to_owned(), theme.brand_title()),
            Span::styled(marker.to_owned(), theme.brand_accent()),
            Span::styled(num_hint, theme.dim()),
            Span::styled(
                opt.label.clone(),
                Style::default().add_modifier(Modifier::BOLD),
            ),
        ];
        if let Some(desc) = &opt.description {
            spans.push(Span::styled(format!(" — {desc}"), theme.muted()));
        }
        let mut line = Line::from(spans);
        if focused {
            line = line.style(theme.tree_selected_row());
        }
        lines.push(line);
    }

    if req.allow_custom_input {
        let custom_idx = req.options.len();
        let focused = draft.custom_mode || draft.cursor == custom_idx;
        let pointer = if focused { "▶ " } else { "  " };
        let body = if draft.custom_mode {
            format!("Custom answer: {}▏", draft.custom_input)
        } else if draft.custom_input.is_empty() {
            "[Type a custom response...]".to_owned()
        } else {
            format!("Custom answer: {}", draft.custom_input)
        };
        let mut line = Line::from(vec![
            Span::styled(pointer.to_owned(), theme.brand_title()),
            Span::styled("✎ ".to_owned(), theme.info_style()),
            Span::styled(body, theme.info_style()),
        ]);
        if focused {
            line = line.style(theme.tree_selected_row());
        }
        lines.push(line);
    }
}

fn build_question_footer_hints(
    req: &AskUserRequest,
    draft: &QuestionModalDraft,
    theme: Theme,
) -> Line<'static> {
    if draft.custom_mode {
        return Line::from(vec![
            Span::styled("[Type] Answer  ".to_owned(), theme.info_style()),
            Span::styled("[Enter] Submit  ".to_owned(), theme.action_approve()),
            Span::styled("[Esc] Back/Cancel".to_owned(), theme.action_deny()),
        ]);
    }
    let mut spans = vec![Span::styled(
        "[↑/↓ j/k] Move  ".to_owned(),
        theme.info_style(),
    )];
    if req.multi_select {
        spans.push(Span::styled(
            "[Space/1-9] Toggle  ".to_owned(),
            theme.branch_style(),
        ));
    } else if !req.options.is_empty() {
        spans.push(Span::styled(
            "[1-9] Pick  ".to_owned(),
            theme.branch_style(),
        ));
    }
    if req.allow_custom_input {
        spans.push(Span::styled("[c] Custom  ".to_owned(), theme.info_style()));
    }
    spans.push(Span::styled(
        "[Enter] Submit  ".to_owned(),
        theme.action_approve(),
    ));
    spans.push(Span::styled("[Esc] Cancel".to_owned(), theme.action_deny()));
    Line::from(spans)
}

fn render_tree_modal(modal: &TreeModalState, theme: Theme, area: Rect, frame: &mut Frame<'_>) {
    frame.render_widget(Clear, area);

    let mode_tag = match modal.view_mode {
        crate::tui::time_machine::TreeViewMode::CompactTurns => "Compact",
        crate::tui::time_machine::TreeViewMode::FullNodes => "Full",
    };
    let title = match &modal.branch_label {
        Some(label) => format!(" ⎇ Session Tree [{mode_tag}] (/branch {label}) "),
        None => format!(" ⎇ Session Tree [{mode_tag}] (/tree) "),
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(theme.border_tree())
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
        lines.push(render_tree_node_line(
            node,
            start + idx == modal.selected,
            theme,
        ));
    }

    lines.push(Line::from(""));
    lines.push(build_tree_footer_hints(modal, theme));

    let modal_widget = Paragraph::new(Text::from(lines))
        .block(block)
        .wrap(Wrap { trim: false });
    frame.render_widget(modal_widget, area);
}

fn build_tree_footer_hints(modal: &TreeModalState, theme: Theme) -> Line<'static> {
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
    let restore_style = if modal.restore_workspace {
        theme.success_style().add_modifier(Modifier::BOLD)
    } else {
        theme.warning_style().add_modifier(Modifier::BOLD)
    };

    Line::from(vec![
        Span::styled("[↑/↓ j/k] Select  ".to_owned(), theme.info_style()),
        Span::styled("[v/Tab] View  ".to_owned(), theme.branch_style()),
        Span::styled(format!("[r/Space] Restore: {restore_box}  "), restore_style),
        Span::styled(enter_label.to_owned(), theme.action_approve()),
        Span::styled("[Esc/q] Cancel".to_owned(), theme.dim()),
    ])
}

fn render_tree_node_line(
    node: &crate::tui::time_machine::SessionTreeNode,
    is_selected: bool,
    theme: Theme,
) -> Line<'static> {
    let pointer = if is_selected { "▶ " } else { "  " };
    let active_mark = if node.is_active_leaf { "*" } else { " " };
    let is_safety = matches!(
        node.kind,
        crate::tui::time_machine::TreeNodeKind::SafetyBackup { .. }
    );

    let pointer_style = if is_selected {
        theme.brand_title()
    } else {
        theme.success_style().add_modifier(Modifier::BOLD)
    };
    let prefix_style = if is_safety {
        theme.warning_style()
    } else {
        theme.dim()
    };
    let id_style = if is_safety {
        theme.warning_style()
    } else if node.is_on_active_branch {
        theme.info_style()
    } else {
        theme.dim()
    };
    let role_style = if is_safety {
        theme.warning_style().add_modifier(Modifier::BOLD)
    } else {
        theme.brand_soft()
    };

    let mut row_spans = vec![
        Span::styled(format!("{pointer}{active_mark}"), pointer_style),
        Span::styled(node.prefix.clone(), prefix_style),
        Span::styled(format!("{} ", node.entry_id), id_style),
        Span::styled(format!("[{}] ", node.role_label), role_style),
        Span::raw(node.preview.clone()),
    ];

    if node.elided_above > 0 {
        row_spans.push(Span::styled(
            format!(" (+{} steps)", node.elided_above),
            theme.dim(),
        ));
    }

    if let Some(sha) = &node.resolved_checkpoint_sha {
        let short = &sha[..sha.len().min(7)];
        let git_style = if node.checkpoint_sha.is_some() {
            theme.success_style()
        } else {
            theme.dim()
        };
        row_spans.push(Span::styled(format!(" [git:{short}]"), git_style));
    }

    if !node.branch_labels.is_empty() {
        row_spans.push(Span::styled(
            format!(" [branch:{}]", node.branch_labels.join(",")),
            theme.branch_style(),
        ));
    }

    let mut line = Line::from(row_spans);
    if is_selected {
        line = line.style(theme.tree_selected_row());
    }
    line
}

fn render_status_bar(state: &TuiState, area: Rect, frame: &mut Frame<'_>) {
    let max_width = usize::from(area.width);
    if max_width == 0 {
        return;
    }
    let segments = build_status_segments(state);
    let mut rendered: Vec<Span<'static>> = Vec::new();
    let mut used = 0usize;

    for (idx, seg) in segments.into_iter().enumerate() {
        let seg_width = Line::from(seg.clone()).width();
        let gap_width = usize::from(idx > 0);
        if idx == 0 && seg_width > max_width {
            rendered.extend(seg);
            break;
        }
        if used + gap_width + seg_width > max_width {
            continue;
        }
        if idx > 0 {
            rendered.push(Span::raw(" ".to_owned()));
            used += 1;
        }
        rendered.extend(seg);
        used += seg_width;
    }

    frame.render_widget(Paragraph::new(Line::from(rendered)), area);
}

fn build_status_segments(state: &TuiState) -> Vec<Vec<Span<'static>>> {
    let theme = state.theme;
    let summary = state.cost_summary();
    let phase_text = match &state.phase {
        TurnPhase::Idle => "idle".to_owned(),
        TurnPhase::Streaming { iteration, .. } => {
            format!("{} run#{iteration}", state.spinner_glyph())
        }
        TurnPhase::AwaitingApproval => "approval".to_owned(),
        TurnPhase::AwaitingQuestion => "question".to_owned(),
        TurnPhase::SelectingTree => "tree".to_owned(),
    };
    let phase_style = if state.is_streaming() {
        theme.status_brand_pill()
    } else {
        theme.status_pill()
    };

    let ctx_spans = summary.context_pct.map_or_else(
        || vec![Span::styled("ctx n/a".to_owned(), theme.dim())],
        |pct| {
            vec![
                Span::styled("ctx ".to_owned(), theme.dim()),
                Span::styled(render_context_bar(pct, 6), theme.context_level_style(pct)),
                Span::styled(format!(" {pct:.0}%"), theme.context_level_style(pct)),
            ]
        },
    );

    let mut segments = vec![
        vec![Span::styled(
            format!(" {} ", state.model),
            theme.status_brand_pill(),
        )],
        vec![Span::styled(format!(" {phase_text} "), phase_style)],
        ctx_spans,
        vec![Span::styled(
            format!("cache:{:.1}%", summary.cache_hit_pct),
            theme.info_style(),
        )],
    ];

    if let Some(cost) = summary.cost {
        segments.push(vec![Span::styled(
            format!("${:.4}", cost.total_usd),
            theme.code_body(),
        )]);
        segments.push(vec![Span::styled(
            format!("(saved ${:.4})", cost.cache_savings_usd),
            theme.success_style(),
        )]);
    }

    if let Some(leaf_id) = state.active_leaf_id.as_deref() {
        segments.push(vec![Span::styled(leaf_id.to_owned(), theme.dim())]);
    }

    segments.push(vec![Span::styled(
        "/tree · Ctrl+O · Ctrl+C".to_owned(),
        theme.dim(),
    )]);

    segments
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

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
        let theme = Theme::truecolor();
        let mut state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, theme);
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

        let backend = TestBackend::new(104, 16);
        let mut terminal = Terminal::new(backend).expect("test terminal");

        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw collapsed");
        let collapsed_text = buffer_text(terminal.backend());
        assert!(collapsed_text.contains("▸ ✓ ✎ edit calc.rs"));
        assert!(!collapsed_text.contains("+    a + b"));
        assert!(collapsed_text.contains("claude-sonnet-4-6"));
        assert!(collapsed_text.contains("███░░░ 50%"));
        assert!(collapsed_text.contains("cache:85.0%"));
        assert!(collapsed_text.contains('$'));

        // Expand via Ctrl+O -> unified diff lines appear with left accent bar and themed colors
        state.on_key_event(KeyEvent::new(
            KeyCode::Char('o'),
            crossterm::event::KeyModifiers::CONTROL,
        ));
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw expanded");
        let expanded_text = buffer_text(terminal.backend());
        assert!(expanded_text.contains("▾ ✓ ✎ edit calc.rs"));
        assert!(expanded_text.contains("▎ +    a + b"));
        assert!(expanded_text.contains("▎ -    a - b"));

        let buf = terminal.backend().buffer();
        let expected_add = theme.diff_add().fg;
        let expected_del = theme.diff_del().fg;
        let has_green_plus = (0..buf.area.height).any(|y| {
            (0..buf.area.width)
                .any(|x| buf[(x, y)].symbol() == "+" && buf[(x, y)].fg == expected_add.unwrap())
        });
        let has_red_minus = (0..buf.area.height).any(|y| {
            (0..buf.area.width)
                .any(|x| buf[(x, y)].symbol() == "-" && buf[(x, y)].fg == expected_del.unwrap())
        });
        assert!(has_green_plus, "expected themed '+' diff cell");
        assert!(has_red_minus, "expected themed '-' diff cell");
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
        let mut state = TuiState::with_theme("gpt-4o-mini", "/ws", None, Theme::truecolor());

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
        assert!(modal_text.contains("╭"));
        assert!(modal_text.contains("╰"));
        assert!(modal_text.contains("[1/y] Approve Once"));
        assert!(modal_text.contains("[2/a] Approve Session"));
        assert!(modal_text.contains("[3/n/Esc] Deny"));

        state.on_key_event(KeyEvent::from(KeyCode::Char('a')));
        assert!(h1.await.expect("join").is_allowed());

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
        let mut state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, Theme::truecolor());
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

    #[test]
    fn test_backend_renders_compact_rounded_welcome_card() {
        let theme = Theme::truecolor();
        let mut state = TuiState::with_theme(
            "claude-sonnet-4-6",
            "/home/tide/Projects/Agent/orangeagent",
            None,
            theme,
        );
        state.set_shadow_git_enabled(true);

        assert!(
            ORANGE_MASCOT_PIXELS
                .iter()
                .all(|row| row.chars().count() == 12)
        );
        let card = build_welcome_card(&state, 4, 110);
        assert_eq!(card.len(), 9);
        assert!(card.iter().all(|line| line.width() == 96));

        let mut terminal = Terminal::with_options(
            TestBackend::new(96, 20),
            TerminalOptions {
                viewport: Viewport::Inline(8),
            },
        )
        .expect("inline terminal");

        flush_scrollback(&mut terminal, &card).expect("flush welcome card");
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw inline");

        let rendered = buffer_text(terminal.backend());
        assert!(rendered.contains("╭─ OrangeAgent · Inline TUI"));
        assert!(rendered.contains("Rust Coding Agent"));
        assert!(rendered.contains("Shadow-Git: on (4 msgs)"));
        assert!(rendered.contains("/tree branch · Ctrl+O tools · Ctrl+C stop"));
        assert!(rendered.contains("╰─"));
        assert!(!rendered.contains('▘'));
        assert!(!rendered.contains('▝'));

        let buf = terminal.backend().buffer();
        let orange = theme.mascot_pixel_color('O').expect("orange");
        let leaf = theme.mascot_pixel_color('G').expect("leaf");
        let eye = theme.mascot_pixel_color('E').expect("eye");
        let aa = theme.mascot_pixel_color('A').expect("anti-alias edge");
        for (color, name) in [
            (orange, "orange"),
            (leaf, "leaf"),
            (eye, "eye"),
            (aa, "anti-alias"),
        ] {
            assert!(
                (0..buf.area.height).any(|y| {
                    (0..buf.area.width).any(|x| buf[(x, y)].fg == color || buf[(x, y)].bg == color)
                }),
                "expected {name} pixel color in welcome card"
            );
        }

        // Narrow terminal omits left mascot while keeping every border row aligned.
        let narrow_card = build_welcome_card(&state, 4, 52);
        assert_eq!(narrow_card.len(), 9);
        assert!(narrow_card.iter().all(|line| line.width() == 52));
        let narrow_text: String = narrow_card
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!narrow_text.contains('█'));
        assert!(narrow_text.contains("Rust Coding Agent"));

        // NO_COLOR plain theme keeps logo card free of any fg/bg colors while preserving alignment.
        let plain_state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, Theme::plain());
        let plain_card = build_welcome_card(&plain_state, 0, 80);
        assert_eq!(plain_card.len(), 9);
        assert!(plain_card.iter().all(|line| line.width() == 80));
        for line in plain_card {
            for span in line.spans {
                assert_eq!(span.style.fg, None);
                assert_eq!(span.style.bg, None);
            }
        }
    }

    #[test]
    fn test_backend_renders_streaming_spinner_elapsed_and_responsive_narrow_status_bar() {
        let mut state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, Theme::truecolor());
        state.set_active_leaf(Some("e000007".into()));
        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t1".into(),
        });
        state.set_elapsed_override(Some(Duration::from_millis(4300)));
        state.on_tick();
        state.on_agent_event(AgentEvent::ToolCallStarted {
            call_id: "c_bash".into(),
            name: "bash".into(),
            arguments: json!({ "command": "cargo test" }),
        });
        state.on_agent_event(AgentEvent::UsageUpdated {
            usage: TokenUsage {
                input_tokens: 100_000,
                output_tokens: 1_000,
                cache_read_tokens: 80_000,
                cache_write_tokens: 0,
                reasoning_tokens: 0,
            },
        });

        // 62 columns: narrow terminal should drop shortcut hints & active leaf while preserving key metrics.
        let mut narrow = Terminal::new(TestBackend::new(62, 12)).expect("narrow terminal");
        narrow
            .draw(|f| render_frame(&state, f))
            .expect("draw narrow");
        let text = buffer_text(narrow.backend());
        assert!(text.contains("⠙ Streaming · iter #1 · 4.3s"));
        assert!(text.contains("▸ ⠙ $ bash cargo test"));
        assert!(text.contains("███░░░ 50%"));
        assert!(text.contains("cache:80.0%"));
        assert!(!text.contains("e000007"));
        assert!(!text.contains("Ctrl+C"));
    }

    #[test]
    fn test_backend_respects_no_color_plain_theme_across_views() {
        let mut state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, Theme::plain());
        state.on_agent_event(AgentEvent::TurnStarted {
            turn_id: "t1".into(),
        });
        state.on_agent_event(AgentEvent::ToolCallFinished {
            call_id: "c_read".into(),
            name: "read".into(),
            is_error: false,
            output_preview: "fn main() {}".into(),
        });

        let mut terminal = Terminal::new(TestBackend::new(90, 12)).expect("plain terminal");
        terminal
            .draw(|f| render_frame(&state, f))
            .expect("draw plain");
        let buf = terminal.backend().buffer();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                assert_eq!(buf[(x, y)].fg, ratatui::style::Color::Reset);
                assert_eq!(buf[(x, y)].bg, ratatui::style::Color::Reset);
            }
        }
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

        let mut state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, Theme::truecolor());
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

    #[tokio::test]
    async fn ask_user_modal_renders_cleanly_in_inline_test_backend() {
        use orangeagent_harness::{AskUserBroker, AskUserId, AskUserRequest, QuestionOption};

        let (broker, mut rx) = AskUserBroker::channel();
        let req_fut = tokio::spawn(async move {
            broker
                .ask(
                    AskUserRequest {
                        id: AskUserId(0),
                        turn_id: "t1".into(),
                        call_id: "c1".into(),
                        question: "Select target database engine?".into(),
                        options: vec![
                            QuestionOption::new("SQLite").with_description("Local WAL file"),
                            QuestionOption::new("PostgreSQL").with_description("Shared server"),
                        ],
                        multi_select: true,
                        allow_custom_input: true,
                    },
                    tokio_util::sync::CancellationToken::new(),
                )
                .await
        });

        let pending = rx.recv().await.expect("pending question");
        let mut state = TuiState::with_theme("claude-sonnet-4-6", "/ws", None, Theme::truecolor());
        state.push_question(pending);
        state.on_key_event(KeyEvent::from(KeyCode::Char(' ')));

        let mut terminal = Terminal::with_options(
            TestBackend::new(96, 16),
            ratatui::TerminalOptions {
                viewport: ratatui::Viewport::Inline(12),
            },
        )
        .expect("inline terminal");
        terminal
            .draw(|frame| render_frame(&state, frame))
            .expect("draw question modal");
        let rendered = buffer_text(terminal.backend());
        assert!(rendered.contains("Question #1 [Multi]"));
        assert!(rendered.contains("Select target database engine?"));
        assert!(rendered.contains("[✓] [1] SQLite"));
        assert!(rendered.contains("question"));
        assert!(rendered.contains("[Space/1-9] Toggle"));

        state.on_key_event(KeyEvent::from(KeyCode::Esc));
        let _ = req_fut.await.expect("join");
    }
}
