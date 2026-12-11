use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use orangeagent_ai::{MODELS_DEV_API_URL, ProviderFamily};
use orangeagent_sandbox::{SandboxPolicy, SandboxProfile};

/// OS sandbox & command-guard profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum SandboxProfileArg {
    #[default]
    WorkspaceOffline,
    DependencyInstall,
    ReadOnly,
    DangerFullAccess,
}

impl SandboxProfileArg {
    /// Convert to [`SandboxProfile`] for command-guard risk assessment.
    #[must_use]
    pub const fn guard_profile(self) -> SandboxProfile {
        match self {
            Self::WorkspaceOffline | Self::DangerFullAccess => SandboxProfile::WorkspaceOffline,
            Self::DependencyInstall => SandboxProfile::DependencyInstall,
            Self::ReadOnly => SandboxProfile::ReadOnly,
        }
    }

    /// Build the [`SandboxPolicy`] for this profile.
    #[must_use]
    pub fn into_policy(self, workspace_root: impl Into<PathBuf>) -> SandboxPolicy {
        match self {
            Self::WorkspaceOffline => SandboxPolicy::workspace_offline(workspace_root),
            Self::DependencyInstall => SandboxPolicy::dependency_install(workspace_root),
            Self::ReadOnly => SandboxPolicy::read_only(workspace_root),
            Self::DangerFullAccess => SandboxPolicy::danger_full_access(workspace_root),
        }
    }
}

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

/// Provider tuning knobs shared by TUI / run / serve / acp entry points.
///
/// All default to unset, preserving prior provider behavior; each knob only
/// affects the provider family that supports it.
#[derive(Debug, Clone, Default, Args)]
pub struct ProviderTuningArgs {
    /// Extended-thinking token budget (Anthropic / Gemini; unset = provider default).
    #[arg(long, env = "ORANGEAGENT_THINKING_BUDGET")]
    pub thinking_budget: Option<u32>,

    /// Reasoning effort for OpenAI Responses models (`low` / `medium` / `high`).
    #[arg(long, env = "ORANGEAGENT_REASONING_EFFORT")]
    pub reasoning_effort: Option<String>,

    /// Use the 1-hour Anthropic prompt-cache TTL instead of the 5-minute default.
    #[arg(long, env = "ORANGEAGENT_CACHE_TTL_1H", default_value_t = false)]
    pub cache_ttl_1h: bool,
}

/// Role routing overrides shared by TUI / run / serve / acp entry points.
#[derive(Debug, Clone, Default, Args)]
pub struct RoleRoutingArgs {
    /// Optional provider override for read-only exploration subagents.
    #[arg(long, value_enum, env = "ORANGEAGENT_EXPLORE_PROVIDER")]
    pub explore_provider: Option<ProviderArg>,

    /// Optional base URL override for read-only exploration subagents.
    #[arg(long, env = "ORANGEAGENT_EXPLORE_BASE_URL")]
    pub explore_base_url: Option<String>,

    /// Optional API key override for read-only exploration subagents.
    #[arg(long, env = "ORANGEAGENT_EXPLORE_API_KEY")]
    pub explore_api_key: Option<String>,

    /// Optional lighter/cheaper model used specifically for context compaction summaries.
    #[arg(long, env = "ORANGEAGENT_COMPACTOR_MODEL")]
    pub compactor_model: Option<String>,

    /// Optional provider override for context compaction summaries.
    #[arg(long, value_enum, env = "ORANGEAGENT_COMPACTOR_PROVIDER")]
    pub compactor_provider: Option<ProviderArg>,

    /// Optional base URL override for context compaction summaries.
    #[arg(long, env = "ORANGEAGENT_COMPACTOR_BASE_URL")]
    pub compactor_base_url: Option<String>,

    /// Optional API key override for context compaction summaries.
    #[arg(long, env = "ORANGEAGENT_COMPACTOR_API_KEY")]
    pub compactor_api_key: Option<String>,

    /// Optional provider override for fallback models (used after 3 consecutive 529 errors).
    #[arg(long, value_enum, env = "ORANGEAGENT_FALLBACK_PROVIDER")]
    pub fallback_provider: Option<ProviderArg>,

    /// Optional base URL override for fallback models.
    #[arg(long, env = "ORANGEAGENT_FALLBACK_BASE_URL")]
    pub fallback_base_url: Option<String>,

    /// Optional API key override for fallback models.
    #[arg(long, env = "ORANGEAGENT_FALLBACK_API_KEY")]
    pub fallback_api_key: Option<String>,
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
    /// Start the background UDS + HTTP/SSE daemon hosting multi-session runtimes.
    Serve(ServeArgs),
    /// Attach the Inline Viewport TUI to a running daemon session.
    Attach(AttachArgs),
    /// Start an Agent Client Protocol (ACP) stdio JSON-RPC 2.0 server for IDE integration.
    Acp(AcpArgs),
    /// Run health diagnostics (sandbox, SQLite, extensions, and optional `--probe` LLM check).
    Doctor(DoctorArgs),
    /// Query, inspect usage, rename, or rebuild the local SQLite session index.
    Sessions(SessionsArgs),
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

    /// Optional fallback model switched to automatically after consecutive 529 overloaded errors.
    #[arg(long, env = "ORANGEAGENT_FALLBACK_MODEL")]
    pub fallback_model: Option<String>,

    #[command(flatten)]
    pub routing: RoleRoutingArgs,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    #[command(flatten)]
    pub tuning: ProviderTuningArgs,

    /// Enable optional post-write LSP diagnostics (`<=300ms` timeout).
    #[arg(long, env = "ORANGEAGENT_LSP", default_value_t = false)]
    pub lsp: bool,

    /// OS sandbox policy profile (`workspace-offline`, `dependency-install`, `read-only`, `danger-full-access`).
    #[arg(long = "sandbox", value_enum, env = "ORANGEAGENT_SANDBOX", default_value_t = SandboxProfileArg::WorkspaceOffline)]
    pub sandbox: SandboxProfileArg,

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

    /// Optional fallback model switched to automatically after consecutive 529 overloaded errors.
    #[arg(long, env = "ORANGEAGENT_FALLBACK_MODEL")]
    pub fallback_model: Option<String>,

    #[command(flatten)]
    pub routing: RoleRoutingArgs,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    #[command(flatten)]
    pub tuning: ProviderTuningArgs,

    /// Enable optional post-write LSP diagnostics (`<=300ms` timeout).
    #[arg(long, env = "ORANGEAGENT_LSP", default_value_t = false)]
    pub lsp: bool,

    /// OS sandbox policy profile (`workspace-offline`, `dependency-install`, `read-only`, `danger-full-access`).
    #[arg(long = "sandbox", value_enum, env = "ORANGEAGENT_SANDBOX", default_value_t = SandboxProfileArg::WorkspaceOffline)]
    pub sandbox: SandboxProfileArg,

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

/// Arguments for `orangeagent serve`.
#[derive(Debug, Clone, Args)]
pub struct ServeArgs {
    /// Workspace root directory exposed to coding tools.
    #[arg(short, long, default_value = ".")]
    pub workspace: PathBuf,

    /// Model name passed to the provider.
    #[arg(short, long, env = "ORANGEAGENT_MODEL", default_value = "gpt-4o-mini")]
    pub model: String,

    /// Optional lighter/faster model used for read-only exploration subagents.
    #[arg(long, env = "ORANGEAGENT_EXPLORE_MODEL")]
    pub explore_model: Option<String>,

    /// Optional fallback model switched to automatically after consecutive 529 overloaded errors.
    #[arg(long, env = "ORANGEAGENT_FALLBACK_MODEL")]
    pub fallback_model: Option<String>,

    #[command(flatten)]
    pub routing: RoleRoutingArgs,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    #[command(flatten)]
    pub tuning: ProviderTuningArgs,

    /// Enable optional post-write LSP diagnostics (`<=300ms` timeout).
    #[arg(long, env = "ORANGEAGENT_LSP", default_value_t = false)]
    pub lsp: bool,

    /// OS sandbox policy profile (`workspace-offline`, `dependency-install`, `read-only`, `danger-full-access`).
    #[arg(long = "sandbox", value_enum, env = "ORANGEAGENT_SANDBOX", default_value_t = SandboxProfileArg::WorkspaceOffline)]
    pub sandbox: SandboxProfileArg,

    /// Optional custom system prompt (overrides the static default prompt).
    #[arg(long)]
    pub system: Option<String>,

    /// Maximum ReAct iterations per turn before aborting.
    #[arg(long, default_value_t = 25)]
    pub max_iterations: usize,

    /// Base directory for OrangeAgent state (socket, lock, sessions, snapshots).
    #[arg(long, env = "ORANGEAGENT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Unix Domain Socket path (defaults to `<data_dir>/orangeagent.sock`).
    #[arg(long, env = "ORANGEAGENT_SOCKET")]
    pub socket: Option<PathBuf>,

    /// Optional TCP HTTP/SSE bind address (e.g. `127.0.0.1:7878`).
    #[arg(long)]
    pub listen: Option<SocketAddr>,

    /// Optional JSON file defining periodic cron jobs (defaults to `<data_dir>/cron.json` if present).
    #[arg(long)]
    pub cron_config: Option<PathBuf>,

    /// Replay a recorded VCR JSONL cassette offline instead of making network requests.
    #[arg(long, conflicts_with = "vcr_record")]
    pub vcr_replay: Option<PathBuf>,

    /// Record live provider interactions into a VCR JSONL cassette file.
    #[arg(long, conflicts_with = "vcr_replay")]
    pub vcr_record: Option<PathBuf>,

    /// Enforce strict request-fingerprint matching when replaying a VCR cassette.
    #[arg(long, default_value_t = false)]
    pub vcr_strict_hash: bool,

    /// Reserved foreground user concurrency slots (defaults to `6` in server mode).
    #[arg(long, env = "ORANGEAGENT_USER_CONCURRENCY")]
    pub user_concurrency: Option<usize>,

    /// Reserved background system concurrency slots (defaults to `2` in server mode).
    #[arg(long, env = "ORANGEAGENT_SYSTEM_CONCURRENCY")]
    pub system_concurrency: Option<usize>,

    /// Elastic shared spillover concurrency slots (defaults to `2` in server mode; `0` = hard isolated).
    #[arg(long, env = "ORANGEAGENT_SHARED_CONCURRENCY")]
    pub shared_concurrency: Option<usize>,
}

/// Arguments for `orangeagent attach`.
#[derive(Debug, Clone, Args)]
pub struct AttachArgs {
    /// Optional daemon session ID to attach to (defaults to latest active or a new session).
    pub session_id: Option<String>,

    /// Unix Domain Socket path of the running daemon (defaults to `<data_dir>/orangeagent.sock`).
    #[arg(long, env = "ORANGEAGENT_SOCKET", conflicts_with = "url")]
    pub socket: Option<PathBuf>,

    /// Optional HTTP daemon URL (e.g. `http://127.0.0.1:7878`).
    #[arg(long, conflicts_with = "socket")]
    pub url: Option<String>,

    /// Base directory for OrangeAgent state (used to locate default `orangeagent.sock`).
    #[arg(long, env = "ORANGEAGENT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Height (rows) of the `ratatui` Inline Viewport (clamped to `8..=24`).
    #[arg(long, default_value_t = 12)]
    pub viewport_height: u16,
}

/// Arguments for `orangeagent acp`.
#[derive(Debug, Clone, Args)]
pub struct AcpArgs {
    /// Workspace root directory exposed to coding tools.
    #[arg(short, long, default_value = ".")]
    pub workspace: PathBuf,

    /// Model name passed to the provider.
    #[arg(short, long, env = "ORANGEAGENT_MODEL", default_value = "gpt-4o-mini")]
    pub model: String,

    /// Optional lighter/faster model used for read-only exploration subagents.
    #[arg(long, env = "ORANGEAGENT_EXPLORE_MODEL")]
    pub explore_model: Option<String>,

    /// Optional fallback model switched to automatically after consecutive 529 overloaded errors.
    #[arg(long, env = "ORANGEAGENT_FALLBACK_MODEL")]
    pub fallback_model: Option<String>,

    #[command(flatten)]
    pub routing: RoleRoutingArgs,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    #[command(flatten)]
    pub tuning: ProviderTuningArgs,

    /// Enable optional post-write LSP diagnostics (`<=300ms` timeout).
    #[arg(long, env = "ORANGEAGENT_LSP", default_value_t = false)]
    pub lsp: bool,

    /// OS sandbox policy profile (`workspace-offline`, `dependency-install`, `read-only`, `danger-full-access`).
    #[arg(long = "sandbox", value_enum, env = "ORANGEAGENT_SANDBOX", default_value_t = SandboxProfileArg::WorkspaceOffline)]
    pub sandbox: SandboxProfileArg,

    /// Optional custom system prompt (overrides the static default prompt).
    #[arg(long)]
    pub system: Option<String>,

    /// Maximum ReAct iterations per turn before aborting.
    #[arg(long, default_value_t = 25)]
    pub max_iterations: usize,

    /// Base directory for OrangeAgent state (sessions, snapshots).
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
}

/// Arguments for `orangeagent doctor`.
#[derive(Debug, Clone, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct DoctorArgs {
    /// Workspace root directory to inspect.
    #[arg(short, long, default_value = ".")]
    pub workspace: PathBuf,

    /// Model name used when `--probe` is enabled.
    #[arg(short, long, env = "ORANGEAGENT_MODEL", default_value = "gpt-4o-mini")]
    pub model: String,

    /// LLM wire protocol family (`openai-chat`, `openai-responses`, `anthropic`, `gemini`).
    #[arg(long, value_enum, env = "ORANGEAGENT_PROVIDER", default_value_t = ProviderArg::OpenaiChat)]
    pub provider: ProviderArg,

    /// Provider base URL (defaults to each provider's official endpoint).
    #[arg(long, env = "ORANGEAGENT_BASE_URL")]
    pub base_url: Option<String>,

    /// Bearer / provider API key (falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`).
    #[arg(long, env = "ORANGEAGENT_API_KEY")]
    pub api_key: Option<String>,

    /// Base directory for OrangeAgent state (`index.sqlite`, `sessions`, `snapshots`).
    #[arg(long, env = "ORANGEAGENT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    /// Send a minimal 1-token LLM streaming probe to verify provider connectivity.
    #[arg(long, default_value_t = false)]
    pub probe: bool,

    /// OS sandbox policy profile to probe (`workspace-offline`, `dependency-install`, `read-only`, `danger-full-access`).
    #[arg(long = "sandbox", value_enum, env = "ORANGEAGENT_SANDBOX", default_value_t = SandboxProfileArg::WorkspaceOffline)]
    pub sandbox: SandboxProfileArg,

    /// Explicitly fetch and cache the remote `models.dev` pricing catalog under `<data_dir>/models.dev.json`.
    #[arg(long, default_value_t = false)]
    pub refresh_pricing: bool,

    /// Remote `models.dev` API URL used by `--refresh-pricing`.
    #[arg(long, env = "ORANGEAGENT_PRICING_URL", default_value = MODELS_DEV_API_URL)]
    pub pricing_url: String,

    /// Emit machine-readable JSON diagnostics.
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Replay a recorded VCR JSONL cassette offline for `--probe`.
    #[arg(long)]
    pub vcr_replay: Option<PathBuf>,

    /// Enforce strict request-fingerprint matching when replaying a VCR cassette.
    #[arg(long, default_value_t = false)]
    pub vcr_strict_hash: bool,
}

/// Arguments for `orangeagent sessions`.
#[derive(Debug, Clone, Args)]
pub struct SessionsArgs {
    /// Base directory for OrangeAgent state (`index.sqlite`, `sessions`, `snapshots`).
    #[arg(long, env = "ORANGEAGENT_DATA_DIR")]
    pub data_dir: Option<PathBuf>,

    #[command(subcommand)]
    pub subcommand: SessionSubcommand,
}

#[derive(Debug, Clone, Subcommand)]
pub enum SessionSubcommand {
    /// List indexed sessions ordered by most recently updated.
    List {
        /// Maximum number of sessions to return (`1..=500`).
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show metadata and total cost for one indexed session.
    Show {
        /// Session ID to inspect.
        session_id: String,
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Summarize token, cache-hit, and USD cost ledger metrics.
    Usage {
        /// Optional session ID filter (defaults to all sessions).
        #[arg(long)]
        session: Option<String>,
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Rebuild `index.sqlite` cleanly from append-only `.jsonl` session files on disk.
    Rebuild {
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Set or update the display title for a session JSONL file and re-index it.
    Rename {
        /// Session ID (or explicit `.jsonl` file path).
        session_id: String,
        /// New display title for the session.
        title: String,
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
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
            None | Some(_) => panic!("expected Run subcommand"),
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
            None | Some(_) => panic!("expected Run subcommand"),
        }
    }

    #[test]
    fn cli_parses_serve_and_attach_subcommands() {
        let serve_cli = Cli::try_parse_from([
            "orangeagent",
            "serve",
            "--socket",
            "/tmp/oa.sock",
            "--listen",
            "127.0.0.1:7878",
            "-m",
            "claude-sonnet-4-6",
        ])
        .expect("parse serve subcommand");
        match serve_cli.command {
            Some(Commands::Serve(serve)) => {
                assert_eq!(serve.socket, Some(PathBuf::from("/tmp/oa.sock")));
                assert_eq!(
                    serve.listen,
                    Some("127.0.0.1:7878".parse::<SocketAddr>().expect("addr"))
                );
                assert_eq!(serve.model, "claude-sonnet-4-6");
            }
            _ => panic!("expected Serve subcommand"),
        }

        let attach_cli = Cli::try_parse_from([
            "orangeagent",
            "attach",
            "sess-42",
            "--socket",
            "/tmp/oa.sock",
            "--viewport-height",
            "16",
        ])
        .expect("parse attach subcommand");
        match attach_cli.command {
            Some(Commands::Attach(attach)) => {
                assert_eq!(attach.session_id.as_deref(), Some("sess-42"));
                assert_eq!(attach.socket, Some(PathBuf::from("/tmp/oa.sock")));
                assert_eq!(attach.viewport_height, 16);
            }
            _ => panic!("expected Attach subcommand"),
        }
    }

    #[test]
    fn cli_parses_acp_subcommand() {
        let acp_cli = Cli::try_parse_from([
            "orangeagent",
            "acp",
            "-w",
            "/tmp/repo",
            "--provider",
            "anthropic",
            "-m",
            "claude-sonnet-4-6",
            "--lsp",
        ])
        .expect("parse acp subcommand");
        match acp_cli.command {
            Some(Commands::Acp(acp)) => {
                assert_eq!(acp.workspace, PathBuf::from("/tmp/repo"));
                assert_eq!(acp.provider, ProviderArg::Anthropic);
                assert_eq!(acp.model, "claude-sonnet-4-6");
                assert!(acp.lsp);
            }
            _ => panic!("expected Acp subcommand"),
        }
    }

    #[test]
    fn cli_parses_doctor_subcommand() {
        let cli = Cli::try_parse_from([
            "orangeagent",
            "doctor",
            "--probe",
            "--json",
            "--provider",
            "gemini",
            "-m",
            "gemini-2.5-flash",
        ])
        .expect("parse doctor subcommand");
        match cli.command {
            Some(Commands::Doctor(doc)) => {
                assert!(doc.probe);
                assert!(doc.json);
                assert_eq!(doc.provider, ProviderArg::Gemini);
                assert_eq!(doc.model, "gemini-2.5-flash");
            }
            _ => panic!("expected Doctor subcommand"),
        }
    }

    #[test]
    fn cli_parses_provider_tuning_flags_with_unset_defaults() {
        let cli = Cli::try_parse_from([
            "orangeagent",
            "run",
            "--provider",
            "anthropic",
            "--thinking-budget",
            "4096",
            "--cache-ttl-1h",
            "hello",
        ])
        .expect("parse tuning flags");
        match cli.command {
            Some(Commands::Run(run)) => {
                assert_eq!(run.tuning.thinking_budget, Some(4096));
                assert!(run.tuning.cache_ttl_1h);
                assert!(run.tuning.reasoning_effort.is_none());
            }
            None | Some(_) => panic!("expected Run subcommand"),
        }
        let plain = Cli::try_parse_from(["orangeagent", "run", "hello"]).expect("parse plain");
        match plain.command {
            Some(Commands::Run(run)) => {
                assert!(run.tuning.thinking_budget.is_none());
                assert!(!run.tuning.cache_ttl_1h);
            }
            None | Some(_) => panic!("expected Run subcommand"),
        }
    }
}
