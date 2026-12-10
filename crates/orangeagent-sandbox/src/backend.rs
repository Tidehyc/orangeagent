use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::error::SandboxError;
use crate::exec::{ProbeReport, SandboxBackendKind, SandboxCommand, SandboxOutput};
use crate::policy::{NetworkPolicy, ResolvedFilesystemPlan, SandboxMode, SandboxPolicy};
use crate::process;

const PROBE_TIMEOUT_SECS: u64 = 5;

/// Prepared sandboxed child command plus any temporary policy file that must stay
/// alive until the child exits (e.g., macOS Seatbelt profile).
pub struct PreparedSandboxCommand {
    pub command: Command,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    _policy_guard: Option<tempfile::NamedTempFile>,
}

/// Fail-closed operating-system sandbox runner for shell & process execution.
pub struct OsSandbox {
    plan: ResolvedFilesystemPlan,
    helper_binary: Option<PathBuf>,
    _owned_scratch: Option<tempfile::TempDir>,
    probed: AtomicBool,
}

impl OsSandbox {
    /// Validate policy, prepare an isolated scratch directory, and resolve platform backends.
    ///
    /// Note: Under [`SandboxMode::Enforced`], execution calls [`Self::probe`] automatically
    /// on first run (or callers may run [`Self::new_probed`] upfront at daemon/turn startup).
    pub fn new(policy: &SandboxPolicy) -> Result<Self, SandboxError> {
        let (owned_scratch, scratch_path) = if let Some(explicit) = &policy.scratch_dir {
            (None, explicit.clone())
        } else {
            let temp = tempfile::Builder::new()
                .prefix("orangeagent-scratch-")
                .tempdir()
                .map_err(|err| {
                    SandboxError::SandboxInitError(format!(
                        "failed to allocate isolated scratch dir: {err}"
                    ))
                })?;
            let path = temp.path().to_path_buf();
            (Some(temp), path)
        };

        let plan = policy.resolve_with_scratch(&scratch_path)?;
        let helper_binary = match (plan.mode, cfg!(target_os = "linux")) {
            (SandboxMode::Enforced, true) => Some(crate::linux::resolve_helper_binary(
                policy.helper_binary.as_deref(),
            )?),
            _ => None,
        };

        Ok(Self {
            plan,
            helper_binary,
            _owned_scratch: owned_scratch,
            probed: AtomicBool::new(false),
        })
    }

    /// Construct [`OsSandbox`] and immediately run the fail-closed startup probe.
    pub async fn new_probed(policy: &SandboxPolicy) -> Result<(Self, ProbeReport), SandboxError> {
        let sandbox = Self::new(policy)?;
        let report = sandbox.probe().await?;
        Ok((sandbox, report))
    }

    pub fn plan(&self) -> &ResolvedFilesystemPlan {
        &self.plan
    }

    /// Verify kernel sandbox enforcement before running untrusted commands.
    ///
    /// Fails closed with [`SandboxError::SandboxInitError`] if out-of-workspace writes succeed,
    /// offline networking succeeds, or Landlock/Seccomp/Seatbelt fails to activate.
    pub async fn probe(&self) -> Result<ProbeReport, SandboxError> {
        let started = Instant::now();
        if self.plan.mode == SandboxMode::DangerFullAccess {
            self.probed.store(true, Ordering::Release);
            return Ok(ProbeReport {
                backend: SandboxBackendKind::DangerFullAccess,
                landlock_abi: None,
                write_outside_blocked: false,
                network_blocked: false,
                pdeathsig_armed: false,
                elapsed: started.elapsed(),
            });
        }

        #[cfg(target_os = "linux")]
        {
            let report = self.probe_linux(started).await?;
            self.probed.store(true, Ordering::Release);
            Ok(report)
        }

        #[cfg(target_os = "macos")]
        {
            let report = self.probe_macos(started).await?;
            self.probed.store(true, Ordering::Release);
            return Ok(report);
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = started;
            Err(SandboxError::UnsupportedPlatform(
                "OS sandbox is supported on Linux (Landlock+Seccomp) and macOS (Seatbelt)".into(),
            ))
        }
    }

    /// Run `cmd` inside the configured sandbox with timeout and `PGID` process-tree cleanup.
    pub async fn execute(
        &self,
        cmd: SandboxCommand,
        cancel: CancellationToken,
    ) -> Result<SandboxOutput, SandboxError> {
        let prepared = self.prepare_command(&cmd).await?;
        process::run_managed_command(prepared.command, cmd.timeout, cmd.max_output_bytes, cancel)
            .await
    }

    /// Ensure the sandbox has been probed and build a ready-to-spawn [`Command`] wrapped in
    /// the configured OS sandbox (preserving any temporary Seatbelt profile guard).
    pub async fn prepare_command(
        &self,
        cmd: &SandboxCommand,
    ) -> Result<PreparedSandboxCommand, SandboxError> {
        if self.plan.mode == SandboxMode::Enforced && !self.probed.load(Ordering::Acquire) {
            self.probe().await?;
        }

        if self.plan.mode == SandboxMode::DangerFullAccess {
            let mut process_cmd = Command::new(&cmd.program);
            process_cmd
                .args(&cmd.args)
                .current_dir(&cmd.workdir)
                .env("TMPDIR", &self.plan.scratch_dir)
                .env("TEMP", &self.plan.scratch_dir)
                .env("TMP", &self.plan.scratch_dir);
            for (k, v) in &cmd.env {
                process_cmd.env(k, v);
            }
            return Ok(PreparedSandboxCommand {
                command: process_cmd,
                _policy_guard: None,
            });
        }

        #[cfg(target_os = "linux")]
        {
            let helper = self.helper_binary.as_deref().ok_or_else(|| {
                SandboxError::HelperNotFound("linux trampoline helper is missing".to_owned())
            })?;
            let expected_ppid = i32::try_from(std::process::id())
                .map_err(|err| SandboxError::SandboxInitError(format!("invalid ppid: {err}")))?;
            let spec = crate::linux::TrampolineSpec::from_plan(
                &self.plan,
                expected_ppid,
                crate::linux::TrampolineMode::Exec {
                    program: cmd.program.clone(),
                    args: cmd.args.clone(),
                    workdir: cmd.workdir.clone(),
                },
            );
            let process_cmd =
                crate::linux::build_trampoline_command(helper, &self.plan, &spec, &cmd.env)?;
            Ok(PreparedSandboxCommand {
                command: process_cmd,
                _policy_guard: None,
            })
        }

        #[cfg(target_os = "macos")]
        {
            let sb_file = crate::macos::write_seatbelt_file(&self.plan)?;
            let process_cmd = crate::macos::build_seatbelt_command(sb_file.path(), &self.plan, cmd);
            Ok(PreparedSandboxCommand {
                command: process_cmd,
                _policy_guard: Some(sb_file),
            })
        }

        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = cmd;
            Err(SandboxError::UnsupportedPlatform(
                "OS sandbox is supported on Linux (Landlock+Seccomp) and macOS (Seatbelt)".into(),
            ))
        }
    }

    #[cfg(target_os = "linux")]
    async fn probe_linux(&self, started: Instant) -> Result<ProbeReport, SandboxError> {
        let helper = self.helper_binary.as_deref().ok_or_else(|| {
            SandboxError::HelperNotFound("linux trampoline helper is missing".to_owned())
        })?;
        let (_probe_dir, outside_write_path) = allocate_outside_probe_path(&self.plan)?;
        let expected_ppid = i32::try_from(std::process::id())
            .map_err(|err| SandboxError::SandboxInitError(format!("invalid ppid: {err}")))?;
        let check_network_blocked = self.plan.network == NetworkPolicy::Offline;

        let spec = crate::linux::TrampolineSpec::from_plan(
            &self.plan,
            expected_ppid,
            crate::linux::TrampolineMode::SelfProbe {
                outside_write_path: outside_write_path.clone(),
                check_network_blocked,
            },
        );
        let cmd = crate::linux::build_trampoline_command(
            helper,
            &self.plan,
            &spec,
            &std::collections::BTreeMap::new(),
        )?;
        let output = process::run_managed_command(
            cmd,
            Duration::from_secs(PROBE_TIMEOUT_SECS),
            16 * 1024,
            CancellationToken::new(),
        )
        .await?;

        if outside_write_path.exists() {
            let _ = std::fs::remove_file(&outside_write_path);
            return Err(SandboxError::SandboxInitError(format!(
                "probe wrote `{}` outside workspace despite Landlock policy",
                outside_write_path.display()
            )));
        }

        if !output.is_success() {
            return Err(SandboxError::SandboxInitError(format!(
                "probe exited with code {} ({:?}): stderr={} stdout={}",
                output.exit_code,
                output.termination,
                output.stderr.trim(),
                output.stdout.trim()
            )));
        }

        let landlock_abi = output
            .stdout
            .trim()
            .strip_prefix("probe_ok abi=")
            .map(ToOwned::to_owned);

        Ok(ProbeReport {
            backend: SandboxBackendKind::LinuxLandlockSeccomp,
            landlock_abi,
            write_outside_blocked: true,
            network_blocked: check_network_blocked,
            pdeathsig_armed: true,
            elapsed: started.elapsed(),
        })
    }

    #[cfg(target_os = "macos")]
    async fn probe_macos(&self, started: Instant) -> Result<ProbeReport, SandboxError> {
        let (_probe_dir, outside_write_path) = allocate_outside_probe_path(&self.plan)?;
        let sb_file = crate::macos::write_seatbelt_file(&self.plan)?;
        let script = format!("touch \"{}\"", outside_write_path.display());
        let probe_cmd = SandboxCommand::shell(script, &self.plan.workspace_root)
            .with_timeout(Duration::from_secs(PROBE_TIMEOUT_SECS));
        let process_cmd =
            crate::macos::build_seatbelt_command(sb_file.path(), &self.plan, &probe_cmd);
        let output = process::run_managed_command(
            process_cmd,
            probe_cmd.timeout,
            probe_cmd.max_output_bytes,
            CancellationToken::new(),
        )
        .await?;

        if outside_write_path.exists() || output.is_success() {
            let _ = std::fs::remove_file(&outside_write_path);
            return Err(SandboxError::SandboxInitError(
                "macOS Seatbelt probe allowed out-of-workspace write".to_owned(),
            ));
        }

        Ok(ProbeReport {
            backend: SandboxBackendKind::MacOsSeatbelt,
            landlock_abi: None,
            write_outside_blocked: true,
            network_blocked: self.plan.network == NetworkPolicy::Offline,
            pdeathsig_armed: false,
            elapsed: started.elapsed(),
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn allocate_outside_probe_path(
    plan: &ResolvedFilesystemPlan,
) -> Result<(tempfile::TempDir, PathBuf), SandboxError> {
    let mut candidates = vec![std::env::temp_dir()];
    let var_tmp = PathBuf::from("/var/tmp");
    if var_tmp.is_dir() && !candidates.contains(&var_tmp) {
        candidates.push(var_tmp);
    }

    for parent in candidates {
        if let Ok(dir) = tempfile::Builder::new()
            .prefix("orangeagent-probe-")
            .tempdir_in(&parent)
        {
            let canon_dir =
                std::fs::canonicalize(dir.path()).unwrap_or_else(|_| dir.path().to_path_buf());
            let probe_file = canon_dir.join("escape_probe.txt");
            if !is_within_any(&probe_file, &plan.read_write_paths) {
                return Ok((dir, probe_file));
            }
        }
    }

    Err(SandboxError::SandboxInitError(
        "cannot locate an unwritable host path for fail-closed sandbox probe".to_owned(),
    ))
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn is_within_any(target: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| target.starts_with(root))
}
