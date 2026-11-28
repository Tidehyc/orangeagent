use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const DEFAULT_TIMEOUT_SECS: u64 = 120;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 30 * 1024;

/// A command request executed through [`crate::OsSandbox`].
#[derive(Debug, Clone)]
pub struct SandboxCommand {
    pub program: String,
    pub args: Vec<String>,
    pub workdir: PathBuf,
    pub env: BTreeMap<String, String>,
    pub timeout: Duration,
    pub max_output_bytes: usize,
}

impl SandboxCommand {
    pub fn new(program: impl Into<String>, args: Vec<String>, workdir: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args,
            workdir: workdir.into(),
            env: BTreeMap::new(),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
        }
    }

    pub fn shell(script: impl Into<String>, workdir: impl Into<PathBuf>) -> Self {
        Self::new("bash", vec!["-c".to_owned(), script.into()], workdir)
    }

    #[must_use]
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(10));
        self
    }

    #[must_use]
    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes.max(128);
        self
    }
}

/// How a sandboxed command terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminationReason {
    Exited,
    TimedOut,
    Cancelled,
}

/// Captured result of running a sandboxed command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub termination: TerminationReason,
    pub elapsed: Duration,
}

impl SandboxOutput {
    pub fn is_success(&self) -> bool {
        self.termination == TerminationReason::Exited && self.exit_code == 0
    }
}

/// Concrete kernel/OS isolation mechanism active for an [`crate::OsSandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxBackendKind {
    LinuxLandlockSeccomp,
    MacOsSeatbelt,
    DangerFullAccess,
}

/// Diagnostic evidence returned by [`crate::OsSandbox::probe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    pub backend: SandboxBackendKind,
    pub landlock_abi: Option<String>,
    pub write_outside_blocked: bool,
    pub network_blocked: bool,
    pub pdeathsig_armed: bool,
    pub elapsed: Duration,
}
