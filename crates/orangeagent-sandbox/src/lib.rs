//! Native zero-dependency OS sandbox and process-group supervisor for `orangeagent`.
//!
//! - Linux: Landlock LSM filesystem/network restriction + Seccomp BPF syscall filter +
//!   dedicated `PGID` with `PR_SET_PDEATHSIG(SIGKILL)` via single-threaded trampoline
//!   `orangeagent-sandbox-exec` (preserving workspace-wide `#![forbid(unsafe_code)]`).
//! - macOS: dynamic SBPL profile generator executed through `/usr/bin/sandbox-exec`.
//! - Fail-closed startup probing ensures sandboxing is genuinely enforced before any
//!   untrusted command runs.

pub mod approval;
mod backend;
mod error;
mod exec;
pub mod guard;
pub mod linux;
pub mod macos;
mod policy;
mod process;

pub use approval::{
    ApprovalBroker, ApprovalDecision, ApprovalId, ApprovalOutcome, ApprovalRequest, PendingApproval,
};
pub use backend::{OsSandbox, PreparedSandboxCommand};
pub use error::SandboxError;
pub use exec::{ProbeReport, SandboxBackendKind, SandboxCommand, SandboxOutput, TerminationReason};
pub use guard::{CommandGuard, GuardDecision, OperationRequest, RiskAssessment, RiskCategory};
pub use policy::{
    NetworkPolicy, ResolvedFilesystemPlan, SandboxMode, SandboxPolicy, SandboxProfile,
};
