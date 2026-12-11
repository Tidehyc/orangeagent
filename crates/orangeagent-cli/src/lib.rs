//! `orangeagent-cli` — Command-line frontend (`orangeagent run` and later TUI / Daemon / ACP).

pub mod approval_hook;
pub mod cli;
pub mod cron;
pub mod daemon;
pub mod doctor;
pub mod render;
pub mod runner;
pub mod sessions_cmd;
pub mod subagent_bridge;
pub mod tui;

pub use approval_hook::ApprovalGuardHook;
pub use cli::{
    AcpArgs, AttachArgs, Cli, Commands, DoctorArgs, RunArgs, ServeArgs, SessionSubcommand,
    SessionsArgs, TuiArgs,
};
pub use cron::{CronConfigFile, CronJobSpec, CronSchedule, CronScheduler, CronTriggerOutcome};
pub use daemon::{CliDaemonBackend, default_socket_path, run_acp, run_serve};
pub use doctor::{CheckStatus, DoctorCheck, DoctorReport, format_doctor_report, run_doctor};
pub use render::OutputMode;
pub use runner::{DEFAULT_SYSTEM_PROMPT, RunReport, execute_run, exit_code_for_outcome};
pub use sessions_cmd::run_sessions_command;
pub use subagent_bridge::{SpineSubagentSink, TuiSubagentSink};
