use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

#[derive(Debug, Clone, PartialEq, Eq)]
enum FenceKind {
    Code { lang: String },
    Diff,
}

/// Streaming, line-incremental Markdown and Unified Diff styler.
///
/// Preserves fenced code/diff block state across arbitrary token/SSE delta splits
/// and emits styled `ratatui::text::Line<'static>` items suitable for `insert_before`
/// scrollback or live preview rendering.
#[derive(Debug, Default, Clone)]
pub struct MarkdownStreamParser {
    fence: Option<FenceKind>,
    pending: String,
}

impl MarkdownStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.fence = None;
        self.pending.clear();
    }

    /// Append a streamed `chunk` and return all newly completed lines.
    pub fn push_chunk(&mut self, chunk: &str) -> Vec<Line<'static>> {
        self.pending.push_str(chunk);
        let mut out = Vec::new();

        while let Some(pos) = self.pending.find('\n') {
            let raw_line = self.pending[..pos].trim_end_matches('\r').to_owned();
            self.pending.drain(..=pos);
            out.push(self.style_complete_line(&raw_line));
        }

        out
    }

    /// Preview the current unfinished trailing line without mutating parser state.
    pub fn preview_pending(&self) -> Option<Line<'static>> {
        if self.pending.is_empty() {
            return None;
        }
        let line = self.pending.trim_end_matches('\r');
        Some(match &self.fence {
            Some(FenceKind::Diff) => style_single_diff_line(line),
            Some(FenceKind::Code { .. }) => Line::from(Span::styled(
                line.to_owned(),
                Style::default().fg(Color::Gray),
            )),
            None => style_markdown_line(line),
        })
    }

    /// Flush any remaining unfinished line and close active fences at turn end.
    pub fn finish(&mut self) -> Vec<Line<'static>> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            let clean = tail.trim_end_matches('\r');
            out.push(self.style_complete_line(clean));
        }
        self.fence = None;
        out
    }

    fn style_complete_line(&mut self, line: &str) -> Line<'static> {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if self.fence.is_some() {
                self.fence = None;
                return Line::from(Span::styled(
                    "```".to_owned(),
                    Style::default().fg(Color::DarkGray),
                ));
            }
            let lang = rest.trim().to_ascii_lowercase();
            let header = if lang.is_empty() {
                "```".to_owned()
            } else {
                format!("```{lang}")
            };
            self.fence = Some(if lang == "diff" || lang == "patch" {
                FenceKind::Diff
            } else {
                FenceKind::Code { lang }
            });
            return Line::from(Span::styled(header, Style::default().fg(Color::DarkGray)));
        }

        match &self.fence {
            Some(FenceKind::Diff) => style_single_diff_line(line),
            Some(FenceKind::Code { .. }) => Line::from(Span::styled(
                line.to_owned(),
                Style::default().fg(Color::Gray),
            )),
            None => style_markdown_line(line),
        }
    }
}

/// Render a complete Markdown string into styled `Line<'static>` items.
pub fn render_markdown_block(text: &str) -> Vec<Line<'static>> {
    let mut parser = MarkdownStreamParser::new();
    let mut lines = parser.push_chunk(text);
    lines.extend(parser.finish());
    lines
}

/// Heuristic check for unified diff payloads (used by `edit` tool previews).
pub fn looks_like_diff(text: &str) -> bool {
    let mut saw_header = false;
    let mut saw_hunk = false;
    for line in text.lines() {
        if line.starts_with("--- ") || line.starts_with("+++ ") || line.starts_with("diff --git ") {
            saw_header = true;
        } else if line.starts_with("@@ ") {
            saw_hunk = true;
        }
        if saw_header && saw_hunk {
            return true;
        }
    }
    saw_hunk
}

/// Style a unified diff payload into colored `Line<'static>` rows.
pub fn style_diff_lines(text: &str) -> Vec<Line<'static>> {
    text.lines().map(style_single_diff_line).collect()
}

fn style_single_diff_line(line: &str) -> Line<'static> {
    if line.starts_with("+++ ") || line.starts_with("--- ") || line.starts_with("diff --git ") {
        Line::from(Span::styled(
            line.to_owned(),
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ))
    } else if line.starts_with("@@") {
        Line::from(Span::styled(
            line.to_owned(),
            Style::default().fg(Color::Cyan),
        ))
    } else if line.starts_with('+') {
        Line::from(Span::styled(
            line.to_owned(),
            Style::default().fg(Color::Green),
        ))
    } else if line.starts_with('-') {
        Line::from(Span::styled(
            line.to_owned(),
            Style::default().fg(Color::Red),
        ))
    } else {
        Line::from(Span::styled(
            line.to_owned(),
            Style::default().fg(Color::DarkGray),
        ))
    }
}

fn style_markdown_line(line: &str) -> Line<'static> {
    if let Some(title) = line.strip_prefix("### ") {
        return Line::from(Span::styled(
            format!("### {title}"),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(title) = line.strip_prefix("## ") {
        return Line::from(Span::styled(
            format!("## {title}"),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if let Some(title) = line.strip_prefix("# ") {
        return Line::from(Span::styled(
            format!("# {title}"),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    }

    if let Some(quote) = line.strip_prefix("> ") {
        let mut spans = vec![Span::styled(
            "│ ".to_owned(),
            Style::default().fg(Color::DarkGray),
        )];
        spans.extend(parse_inline_spans(
            quote,
            Style::default()
                .fg(Color::Gray)
                .add_modifier(Modifier::ITALIC),
        ));
        return Line::from(spans);
    }

    if let Some(rest) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
        let mut spans = vec![Span::styled(
            "• ".to_owned(),
            Style::default().fg(Color::Cyan),
        )];
        spans.extend(parse_inline_spans(rest, Style::default()));
        return Line::from(spans);
    }

    if let Some((prefix, rest)) = split_ordered_list(line) {
        let mut spans = vec![Span::styled(
            prefix.to_owned(),
            Style::default().fg(Color::Cyan),
        )];
        spans.extend(parse_inline_spans(rest, Style::default()));
        return Line::from(spans);
    }

    Line::from(parse_inline_spans(line, Style::default()))
}

fn split_ordered_list(line: &str) -> Option<(&str, &str)> {
    let dot_idx = line.find(". ")?;
    if dot_idx == 0 || dot_idx > 4 {
        return None;
    }
    if !line[..dot_idx].chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let split_at = dot_idx + 2;
    Some((&line[..split_at], &line[split_at..]))
}

fn parse_inline_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut idx = 0usize;
    let mut plain_start = 0usize;

    while idx < text.len() {
        let rest = &text[idx..];
        if rest.starts_with('`')
            && let Some(end_rel) = rest[1..].find('`')
        {
            if idx > plain_start {
                spans.push(Span::styled(text[plain_start..idx].to_owned(), base));
            }
            let code = &rest[1..=end_rel];
            spans.push(Span::styled(code.to_owned(), base.fg(Color::Yellow)));
            idx += end_rel + 2;
            plain_start = idx;
            continue;
        }

        if rest.starts_with("**")
            && let Some(end_rel) = rest[2..].find("**")
        {
            if idx > plain_start {
                spans.push(Span::styled(text[plain_start..idx].to_owned(), base));
            }
            let bold = &rest[2..2 + end_rel];
            spans.push(Span::styled(
                bold.to_owned(),
                base.add_modifier(Modifier::BOLD),
            ));
            idx += end_rel + 4;
            plain_start = idx;
            continue;
        }

        if rest.starts_with('*')
            && !rest.starts_with("**")
            && let Some(end_rel) = rest[1..].find('*')
            && end_rel > 0
        {
            if idx > plain_start {
                spans.push(Span::styled(text[plain_start..idx].to_owned(), base));
            }
            let italic = &rest[1..=end_rel];
            spans.push(Span::styled(
                italic.to_owned(),
                base.add_modifier(Modifier::ITALIC),
            ));
            idx += end_rel + 2;
            plain_start = idx;
            continue;
        }

        let ch_len = rest.chars().next().map_or(1, char::len_utf8);
        idx += ch_len;
    }

    if plain_start < text.len() {
        spans.push(Span::styled(text[plain_start..].to_owned(), base));
    }
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), base));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_parser_preserves_diff_fence_across_arbitrary_chunks() {
        let mut parser = MarkdownStreamParser::new();

        // Split right inside the ```diff fence header and across diff lines.
        assert_eq!(parser.push_chunk("```di"), Vec::<Line<'_>>::new());
        assert!(parser.preview_pending().is_some());

        let header_lines = parser.push_chunk("ff\n+added ");
        assert_eq!(header_lines.len(), 1);
        assert_eq!(header_lines[0].spans[0].content, "```diff");

        let body_lines = parser.push_chunk("line\n-removed line\n@@ -1,2 +1,2 @@\n```\n");
        assert_eq!(body_lines.len(), 4);
        assert_eq!(body_lines[0].spans[0].style.fg, Some(Color::Green));
        assert_eq!(body_lines[1].spans[0].style.fg, Some(Color::Red));
        assert_eq!(body_lines[2].spans[0].style.fg, Some(Color::Cyan));
        assert_eq!(body_lines[3].spans[0].content, "```");
        assert_eq!(parser.finish(), Vec::<Line<'_>>::new());
    }

    #[test]
    fn markdown_block_styles_headings_lists_and_inline_spans() {
        let lines = render_markdown_block("# Title\n- Use `edit` for **safe** updates");
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].spans[0].style.fg, Some(Color::Yellow));
        assert!(
            lines[0].spans[0]
                .style
                .add_modifier
                .contains(Modifier::BOLD)
        );

        let list_line = &lines[1];
        assert!(
            list_line
                .spans
                .iter()
                .any(|s| s.content == "edit" && s.style.fg == Some(Color::Yellow))
        );
        assert!(
            list_line
                .spans
                .iter()
                .any(|s| s.content == "safe" && s.style.add_modifier.contains(Modifier::BOLD))
        );
    }

    #[test]
    fn looks_like_diff_detects_unified_diffs() {
        let diff = "--- a/calc.rs\n+++ b/calc.rs\n@@ -1,3 +1,3 @@\n-    a - b\n+    a + b";
        assert!(looks_like_diff(diff));
        assert!(!looks_like_diff("plain output text"));

        let styled = style_diff_lines(diff);
        assert_eq!(styled[2].spans[0].style.fg, Some(Color::Cyan));
        assert_eq!(styled[3].spans[0].style.fg, Some(Color::Red));
        assert_eq!(styled[4].spans[0].style.fg, Some(Color::Green));
    }
}
