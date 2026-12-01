//! `orangeagent-cli` — Command-line frontend (`orangeagent run` and later TUI / Daemon / ACP).

pub mod approval_hook;
pub mod cli;
pub mod render;
pub mod runner;
pub mod subagent_bridge;
pub mod tui;

pub use approval_hook::ApprovalGuardHook;
pub use cli::{Cli, Commands, RunArgs, TuiArgs};
pub use render::OutputMode;
pub use runner::{DEFAULT_SYSTEM_PROMPT, RunReport, execute_run, exit_code_for_outcome};
pub use subagent_bridge::{SpineSubagentSink, TuiSubagentSink};
