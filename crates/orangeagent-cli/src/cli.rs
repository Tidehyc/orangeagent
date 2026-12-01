use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use orangeagent_ai::ProviderFamily;

/// Supported LLM wire protocol families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum ProviderArg {
    #[default]
    OpenaiChat,
    OpenaiResponses,
    Anthropic,
    Gemini,
}

impl ProviderArg {
    /// Convert to [`ProviderFamily`].
    #[must_use]
    pub fn family(self) -> ProviderFamily {
        match self {
            Self::OpenaiChat => ProviderFamily::OpenAiChat,
            Self::OpenaiResponses => ProviderFamily::OpenAiResponses,
            Self::Anthropic => ProviderFamily::Anthropic,
            Self::Gemini => ProviderFamily::Gemini,
        }
    }

    /// Default API base URL for this provider family.
    #[must_use]
    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenaiChat | Self::OpenaiResponses => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
        }
    }
}

/// Pure-Rust Coding Agent & Harness CLI.
#[derive(Debug, Parser)]
#[command(
    name = "orangeagent",
    version,
    about = "Pure-Rust Coding Agent & Harness"
)]
pub struct Cli {
    /// Arguments for the default interactive Inline TUI (`orangeagent`).
    #[command(flatten)]
    pub tui: TuiArgs,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Execute a single non-interactive coding turn with streaming or `--json` output.
    Run(RunArgs),
}

/// Arguments for the default interactive Inline TUI (`orangeagent`).
#[derive(Debug, Clone, Args)]
pub struct TuiArgs {
    /// Workspace root directory exposed to coding tools.
    #[arg(short, long, default_value = ".")]
    pub workspace: PathBuf,

    /// Model name passed to the provider.
    #[arg(short, long, env = "ORANGEAGENT_MODEL", default_value = "gpt-4o-mini")]
    pub model: String,

    /// Optional lighter/faster model used for read-only exploration subagents.
    #[arg(long, env = "ORANGEAGENT_EXPLORE_MODEL")]
    pub explore_model: Option<String>,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    /// Enable optional post-write LSP diagnostics (`<=300ms` timeout).
    #[arg(long, env = "ORANGEAGENT_LSP", default_value_t = false)]
    pub lsp: bool,

    /// Optional custom system prompt (overrides the static default prompt).
    #[arg(long)]
    pub system: Option<String>,

    /// Maximum ReAct iterations per turn before aborting.
    #[arg(long, default_value_t = 25)]
    pub max_iterations: usize,

    /// Optional JSONL session file path for loading prior history and persisting turns.
    #[arg(short, long)]
    pub session: Option<PathBuf>,

    /// Base directory for OrangeAgent state (`shadow-git` snapshots and auto sessions).
    #[arg(long, env = "ORANGEAGENT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Replay a recorded VCR JSONL cassette offline instead of making network requests.
    #[arg(long, conflicts_with = "vcr_record")]
    pub vcr_replay: Option<PathBuf>,

    /// Record live provider interactions into a VCR JSONL cassette file.
    #[arg(long, conflicts_with = "vcr_replay")]
    pub vcr_record: Option<PathBuf>,

    /// Enforce strict request-fingerprint matching when replaying a VCR cassette.
    #[arg(long, default_value_t = false)]
    pub vcr_strict_hash: bool,

    /// Height (rows) of the `ratatui` Inline Viewport (clamped to `8..=24`).
    #[arg(long, default_value_t = 12)]
    pub viewport_height: u16,
}

/// Arguments for `orangeagent run`.
#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    /// User instruction to execute.
    pub prompt: String,

    /// Workspace root directory exposed to coding tools.
    #[arg(short, long, default_value = ".")]
    pub workspace: PathBuf,

    /// Model name passed to the provider.
    #[arg(short, long, env = "ORANGEAGENT_MODEL", default_value = "gpt-4o-mini")]
    pub model: String,

    /// Optional lighter/faster model used for read-only exploration subagents.
    #[arg(long, env = "ORANGEAGENT_EXPLORE_MODEL")]
    pub explore_model: Option<String>,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    /// Enable optional post-write LSP diagnostics (`<=300ms` timeout).
    #[arg(long, env = "ORANGEAGENT_LSP", default_value_t = false)]
    pub lsp: bool,

    /// Optional custom system prompt (overrides the static default prompt).
    #[arg(long)]
    pub system: Option<String>,

    /// Maximum ReAct iterations before aborting.
    #[arg(long, default_value_t = 25)]
    pub max_iterations: usize,

    /// Optional JSONL session file path for loading prior history and persisting this turn.
    #[arg(short, long)]
    pub session: Option<PathBuf>,

    /// Base directory for OrangeAgent state (`AGENTS.md`, `skills`, `hooks.json`).
    #[arg(long, env = "ORANGEAGENT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Emit newline-delimited JSON (`AgentEvent` JSONL) to stdout for headless evaluation.
    #[arg(long)]
    pub json: bool,

    /// Replay a recorded VCR JSONL cassette offline instead of making network requests.
    #[arg(long, conflicts_with = "vcr_record")]
    pub vcr_replay: Option<PathBuf>,

    /// Record live provider interactions into a VCR JSONL cassette file.
    #[arg(long, conflicts_with = "vcr_replay")]
    pub vcr_record: Option<PathBuf>,

    /// Enforce strict request-fingerprint matching when replaying a VCR cassette.
    #[arg(long, default_value_t = false)]
    pub vcr_strict_hash: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_default_tui_without_subcommand() {
        let cli = Cli::try_parse_from(["orangeagent", "-m", "claude-sonnet-4-6", "-s", "s.jsonl"])
            .expect("parse default tui args");
        assert!(cli.command.is_none());
        assert_eq!(cli.tui.model, "claude-sonnet-4-6");
        assert_eq!(cli.tui.session, Some(PathBuf::from("s.jsonl")));
        assert_eq!(cli.tui.viewport_height, 12);
    }

    #[test]
    fn cli_preserves_run_subcommand_and_json_flag() {
        let cli = Cli::try_parse_from([
            "orangeagent",
            "run",
            "-m",
            "gpt-4o",
            "-w",
            "/tmp",
            "--json",
            "hello",
        ])
        .expect("parse run subcommand");

        match cli.command {
            Some(Commands::Run(run)) => {
                assert_eq!(run.prompt, "hello");
                assert_eq!(run.model, "gpt-4o");
                assert_eq!(run.workspace, PathBuf::from("/tmp"));
                assert_eq!(run.provider, ProviderArg::OpenaiChat);
                assert!(!run.lsp);
                assert!(run.json);
            }
            None => panic!("expected Run subcommand"),
        }
    }

    #[test]
    fn cli_parses_provider_and_lsp_flags() {
        let cli = Cli::try_parse_from([
            "orangeagent",
            "--provider",
            "gemini",
            "--lsp",
            "-m",
            "gemini-2.5-pro",
        ])
        .expect("parse gemini + lsp flags");
        assert_eq!(cli.tui.provider, ProviderArg::Gemini);
        assert_eq!(cli.tui.provider.family(), ProviderFamily::Gemini);
        assert!(cli.tui.lsp);

        let run_cli = Cli::try_parse_from([
            "orangeagent",
            "run",
            "--provider",
            "openai-responses",
            "check",
        ])
        .expect("parse run openai-responses");
        match run_cli.command {
            Some(Commands::Run(run)) => {
                assert_eq!(run.provider, ProviderArg::OpenaiResponses);
                assert_eq!(run.provider.family(), ProviderFamily::OpenAiResponses);
            }
            None => panic!("expected Run subcommand"),
        }
    }
}
