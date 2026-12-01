use std::ffi::OsStr;
use std::time::Duration;

use ratatui::style::{Color, Modifier, Style};

/// 10-frame Braille spinner used while streaming or executing tools.
pub const BRAILLE_SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Terminal color capability tier resolved once at startup (zero CLI flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorTier {
    TrueColor,
    Ansi256,
    None,
}

/// Semantic color and typography palette for OrangeAgent Inline TUI.
///
/// Main backgrounds stay transparent (`Color::Reset` / unset) so light and dark
/// terminals both render cleanly; only selective status pills and `/tree` active
/// selection rows use subtle background highlights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    tier: ColorTier,
}

impl Default for Theme {
    fn default() -> Self {
        Self::truecolor()
    }
}

impl Theme {
    /// Detect terminal color support from `NO_COLOR` and `COLORTERM`.
    #[must_use]
    pub fn detect() -> Self {
        let no_color = std::env::var_os("NO_COLOR");
        let colorterm = std::env::var_os("COLORTERM");
        Self::from_env_vars(no_color.as_deref(), colorterm.as_deref())
    }

    /// Resolve a [`Theme`] deterministically from raw environment values.
    #[must_use]
    pub fn from_env_vars(no_color: Option<&OsStr>, colorterm: Option<&OsStr>) -> Self {
        if no_color.is_some_and(|v| !v.is_empty()) {
            return Self::plain();
        }
        let is_truecolor = colorterm.and_then(OsStr::to_str).is_some_and(|val| {
            let lower = val.trim().to_ascii_lowercase();
            lower == "truecolor" || lower == "24bit"
        });
        if is_truecolor {
            Self::truecolor()
        } else {
            Self::ansi256()
        }
    }

    #[must_use]
    pub const fn truecolor() -> Self {
        Self {
            tier: ColorTier::TrueColor,
        }
    }

    #[must_use]
    pub const fn ansi256() -> Self {
        Self {
            tier: ColorTier::Ansi256,
        }
    }

    #[must_use]
    pub const fn plain() -> Self {
        Self {
            tier: ColorTier::None,
        }
    }

    #[must_use]
    pub const fn tier(self) -> ColorTier {
        self.tier
    }

    fn fg(self, truecolor: Color, ansi256: Color) -> Style {
        match self.tier {
            ColorTier::TrueColor => Style::default().fg(truecolor),
            ColorTier::Ansi256 => Style::default().fg(ansi256),
            ColorTier::None => Style::default(),
        }
    }

    fn fg_bg(self, fg_tc: Color, bg_tc: Color, fg_256: Color, bg_256: Color) -> Style {
        match self.tier {
            ColorTier::TrueColor => Style::default().fg(fg_tc).bg(bg_tc),
            ColorTier::Ansi256 => Style::default().fg(fg_256).bg(bg_256),
            ColorTier::None => Style::default(),
        }
    }

    #[must_use]
    pub fn brand_title(self) -> Style {
        self.brand_accent().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn brand_accent(self) -> Style {
        self.fg(Color::Rgb(249, 115, 22), Color::Indexed(208))
    }

    #[must_use]
    pub fn brand_soft(self) -> Style {
        self.fg(Color::Rgb(251, 146, 60), Color::Indexed(215))
    }

    /// Resolve an RGB / ANSI-256 palette color for a round `12x10` mascot pixel token
    /// (`G/S/H/O/D/A/B/E`), returning `None` for transparent pixels (`.`) or under `NO_COLOR`.
    #[must_use]
    pub fn mascot_pixel_color(self, pixel: char) -> Option<Color> {
        let (tc, a256) = match pixel {
            'G' => (Color::Rgb(74, 222, 128), Color::Indexed(78)),
            'S' => (Color::Rgb(34, 197, 94), Color::Indexed(34)),
            'H' => (Color::Rgb(253, 186, 116), Color::Indexed(222)),
            'O' => (Color::Rgb(249, 115, 22), Color::Indexed(208)),
            'D' => (Color::Rgb(234, 88, 12), Color::Indexed(166)),
            'A' => (Color::Rgb(176, 68, 16), Color::Indexed(130)),
            'B' => (Color::Rgb(251, 113, 133), Color::Indexed(210)),
            'E' => (Color::Rgb(28, 25, 23), Color::Indexed(234)),
            _ => return None,
        };
        match self.tier {
            ColorTier::TrueColor => Some(tc),
            ColorTier::Ansi256 => Some(a256),
            ColorTier::None => None,
        }
    }

    #[must_use]
    pub fn border_subtle(self) -> Style {
        self.fg(Color::Rgb(88, 96, 105), Color::Indexed(240))
    }

    #[must_use]
    pub fn border_focus(self) -> Style {
        self.brand_accent()
    }

    #[must_use]
    pub fn border_steer(self) -> Style {
        self.branch_style()
    }

    #[must_use]
    pub fn border_warning(self) -> Style {
        self.warning_style().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn border_tree(self) -> Style {
        self.info_style().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn muted(self) -> Style {
        self.fg(Color::Rgb(139, 148, 158), Color::Indexed(245))
    }

    #[must_use]
    pub fn dim(self) -> Style {
        self.fg(Color::Rgb(110, 118, 129), Color::Indexed(242))
    }

    #[must_use]
    pub fn italic_muted(self) -> Style {
        self.muted().add_modifier(Modifier::ITALIC)
    }

    #[must_use]
    pub fn success_style(self) -> Style {
        self.fg(Color::Rgb(74, 222, 128), Color::Indexed(78))
    }

    #[must_use]
    pub fn error_style(self) -> Style {
        self.fg(Color::Rgb(248, 113, 113), Color::Indexed(203))
    }

    #[must_use]
    pub fn warning_style(self) -> Style {
        self.fg(Color::Rgb(245, 158, 11), Color::Indexed(214))
    }

    #[must_use]
    pub fn info_style(self) -> Style {
        self.fg(Color::Rgb(56, 189, 248), Color::Indexed(75))
    }

    #[must_use]
    pub fn branch_style(self) -> Style {
        self.fg(Color::Rgb(192, 132, 252), Color::Indexed(177))
    }

    #[must_use]
    pub fn code_bar(self) -> Style {
        self.brand_soft()
    }

    #[must_use]
    pub fn code_fence(self) -> Style {
        self.dim()
    }

    #[must_use]
    pub fn code_body(self) -> Style {
        self.fg(Color::Rgb(201, 209, 217), Color::Indexed(252))
    }

    #[must_use]
    pub fn inline_code(self) -> Style {
        self.brand_soft()
    }

    #[must_use]
    pub fn diff_header(self) -> Style {
        self.code_body().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn diff_hunk(self) -> Style {
        self.info_style()
    }

    #[must_use]
    pub fn diff_add(self) -> Style {
        self.success_style()
    }

    #[must_use]
    pub fn diff_del(self) -> Style {
        self.error_style()
    }

    #[must_use]
    pub fn diff_context(self) -> Style {
        self.dim()
    }

    #[must_use]
    pub fn heading_h1(self) -> Style {
        self.brand_title()
    }

    #[must_use]
    pub fn heading_h2(self) -> Style {
        self.info_style().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn list_marker(self) -> Style {
        self.brand_accent()
    }

    #[must_use]
    pub fn action_approve(self) -> Style {
        self.success_style().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn action_session(self) -> Style {
        self.info_style().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn action_deny(self) -> Style {
        self.error_style().add_modifier(Modifier::BOLD)
    }

    #[must_use]
    pub fn status_brand_pill(self) -> Style {
        match self.tier {
            ColorTier::None => Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED),
            _ => self
                .fg_bg(
                    Color::Rgb(249, 115, 22),
                    Color::Rgb(68, 38, 18),
                    Color::Indexed(208),
                    Color::Indexed(52),
                )
                .add_modifier(Modifier::BOLD),
        }
    }

    #[must_use]
    pub fn status_pill(self) -> Style {
        match self.tier {
            ColorTier::None => Style::default(),
            _ => self.fg_bg(
                Color::Rgb(201, 209, 217),
                Color::Rgb(45, 49, 57),
                Color::Indexed(252),
                Color::Indexed(237),
            ),
        }
    }

    #[must_use]
    pub fn tree_selected_row(self) -> Style {
        match self.tier {
            ColorTier::TrueColor => Style::default().bg(Color::Rgb(58, 42, 28)),
            ColorTier::Ansi256 => Style::default().bg(Color::Indexed(236)),
            ColorTier::None => Style::default().add_modifier(Modifier::REVERSED),
        }
    }

    /// Color-tier-aware color for context occupancy (`<65%` green, `65..85%` amber, `>=85%` red).
    #[must_use]
    pub fn context_level_style(self, pct: f64) -> Style {
        if pct >= 85.0 {
            self.error_style()
        } else if pct >= 65.0 {
            self.warning_style()
        } else {
            self.success_style()
        }
    }
}

/// Return the active Braille spinner frame for `tick`.
#[must_use]
pub fn spinner_frame(tick: u64) -> &'static str {
    let idx =
        usize::try_from(tick % u64::try_from(BRAILLE_SPINNER.len()).unwrap_or(10)).unwrap_or(0);
    BRAILLE_SPINNER[idx]
}

/// Zero-dependency single-width Unicode tool icon (prevents Emoji/Nerd-Font width drift).
#[must_use]
pub fn tool_icon(name: &str) -> &'static str {
    match name {
        "bash" => "$",
        "read" => "≡",
        "edit" => "✎",
        "write" => "+",
        "glob" | "grep" | "tool_search" => "⌕",
        "subagent" => "◈",
        "ask_user" => "?",
        "tool_call" => "⊕",
        n if n.starts_with("mcp__") => "⊕",
        _ => "◆",
    }
}

/// Format an elapsed duration concisely (`4.3s` under a minute, `1m05s` thereafter).
#[must_use]
pub fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs();
    if secs >= 60 {
        format!("{}m{:02}s", secs / 60, secs % 60)
    } else {
        format!("{:.1}s", elapsed.as_secs_f64())
    }
}

/// Render a fixed-width single-line context window bar using `█` and `░`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn render_context_bar(pct: f64, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let clamped = pct.clamp(0.0, 100.0);
    let filled = ((clamped / 100.0) * width as f64).round() as usize;
    let filled = filled.min(width);
    let empty = width - filled;
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_detection_prefers_no_color_and_recognizes_truecolor() {
        assert_eq!(
            Theme::from_env_vars(Some(OsStr::new("1")), Some(OsStr::new("truecolor"))).tier(),
            ColorTier::None
        );
        assert_eq!(
            Theme::from_env_vars(Some(OsStr::new("")), Some(OsStr::new("24bit"))).tier(),
            ColorTier::TrueColor
        );
        assert_eq!(
            Theme::from_env_vars(None, Some(OsStr::new("TrueColor"))).tier(),
            ColorTier::TrueColor
        );
        assert_eq!(Theme::from_env_vars(None, None).tier(), ColorTier::Ansi256);
    }

    #[test]
    fn plain_theme_never_emits_fg_or_bg_colors() {
        let plain = Theme::plain();
        for style in [
            plain.brand_title(),
            plain.brand_accent(),
            plain.border_subtle(),
            plain.muted(),
            plain.success_style(),
            plain.error_style(),
            plain.warning_style(),
            plain.info_style(),
            plain.branch_style(),
            plain.status_brand_pill(),
            plain.status_pill(),
            plain.tree_selected_row(),
        ] {
            assert_eq!(style.fg, None);
            assert_eq!(style.bg, None);
        }
        for px in ['G', 'S', 'H', 'O', 'D', 'A', 'B', 'E', '.'] {
            assert_eq!(plain.mascot_pixel_color(px), None);
        }
        assert!(Theme::truecolor().mascot_pixel_color('O').is_some());
        assert_eq!(Theme::truecolor().mascot_pixel_color('.'), None);
        assert!(
            plain
                .tree_selected_row()
                .add_modifier
                .contains(Modifier::REVERSED)
        );
    }

    #[test]
    fn helpers_format_spinner_icons_elapsed_and_context_bar() {
        assert_eq!(spinner_frame(0), "⠋");
        assert_eq!(spinner_frame(10), "⠋");
        assert_eq!(spinner_frame(3), "⠸");
        assert_eq!(tool_icon("bash"), "$");
        assert_eq!(tool_icon("read"), "≡");
        assert_eq!(tool_icon("edit"), "✎");
        assert_eq!(tool_icon("write"), "+");
        assert_eq!(tool_icon("grep"), "⌕");
        assert_eq!(tool_icon("subagent"), "◈");
        assert_eq!(tool_icon("ask_user"), "?");
        assert_eq!(tool_icon("tool_search"), "⌕");
        assert_eq!(tool_icon("tool_call"), "⊕");
        assert_eq!(tool_icon("mcp__github__list_issues"), "⊕");
        assert_eq!(tool_icon("custom"), "◆");
        assert_eq!(format_elapsed(Duration::from_millis(4320)), "4.3s");
        assert_eq!(format_elapsed(Duration::from_secs(65)), "1m05s");
        assert_eq!(render_context_bar(50.0, 6), "███░░░");
        assert_eq!(render_context_bar(0.0, 6), "░░░░░░");
        assert_eq!(render_context_bar(100.0, 6), "██████");
    }
}
