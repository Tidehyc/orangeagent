use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::SandboxError;
use crate::policy::ResolvedFilesystemPlan;

/// Environment variable passing JSON-serialized [`TrampolineSpec`] to `orangeagent-sandbox-exec`.
pub const ENV_SANDBOX_SPEC: &str = "ORANGEAGENT_SANDBOX_SPEC";

/// Optional override pointing directly to the `orangeagent-sandbox-exec` helper binary.
pub const ENV_SANDBOX_HELPER: &str = "ORANGEAGENT_SANDBOX_HELPER";

/// Name of the dedicated sandbox trampoline executable.
pub const HELPER_BIN_NAME: &str = "orangeagent-sandbox-exec";

/// Execution action performed by the sandbox trampoline after kernel restrictions apply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TrampolineMode {
    /// Replace the trampoline process image via `execvp` with the target command.
    Exec {
        program: String,
        args: Vec<String>,
        workdir: PathBuf,
    },
    /// Run inside-sandbox fail-closed verification checks without invoking a shell.
    SelfProbe {
        outside_write_path: PathBuf,
        check_network_blocked: bool,
    },
}

/// Resource limits enforced via `setrlimit(2)` inside the single-threaded trampoline
/// before `execvp`, keeping the workspace 100% `#![forbid(unsafe_code)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// Maximum single-file write size (`RLIMIT_FSIZE`, default 64 MiB) to stop disk-fill bombs.
    pub max_file_size_bytes: Option<u64>,
    /// Maximum core dump size (`RLIMIT_CORE`, default 0 to prevent memory/secret core dumps).
    pub max_core_size_bytes: Option<u64>,
    /// Maximum open file descriptors (`RLIMIT_NOFILE`, default 1024).
    pub max_open_files: Option<u64>,
    /// Optional CPU time cap (`RLIMIT_CPU`, seconds).
    pub max_cpu_secs: Option<u64>,
    /// Optional per-UID process cap (`RLIMIT_NPROC`). Left `None` by default because Linux
    /// accounts `RLIMIT_NPROC` per-UID across the entire host user rather than per cgroup.
    pub max_processes: Option<u64>,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_file_size_bytes: Some(64 * 1024 * 1024),
            max_core_size_bytes: Some(0),
            max_open_files: Some(1_024),
            max_cpu_secs: None,
            max_processes: None,
        }
    }
}

/// Complete sandbox specification serialized to the single-threaded trampoline binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrampolineSpec {
    pub expected_ppid: i32,
    pub read_only_paths: Vec<PathBuf>,
    pub read_write_paths: Vec<PathBuf>,
    pub network_offline: bool,
    #[serde(default)]
    pub limits: ResourceLimits,
    pub mode: TrampolineMode,
}

impl TrampolineSpec {
    pub fn from_plan(
        plan: &ResolvedFilesystemPlan,
        expected_ppid: i32,
        mode: TrampolineMode,
    ) -> Self {
        Self {
            expected_ppid,
            read_only_paths: plan.read_only_paths.clone(),
            read_write_paths: plan.read_write_paths.clone(),
            network_offline: plan.network == crate::policy::NetworkPolicy::Offline,
            limits: ResourceLimits::default(),
            mode,
        }
    }
}

/// Locate the `orangeagent-sandbox-exec` helper binary using fail-closed rules.
pub fn resolve_helper_binary(explicit: Option<&Path>) -> Result<PathBuf, SandboxError> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(SandboxError::HelperNotFound(format!(
            "configured helper `{}` does not exist or is not a file",
            path.display()
        )));
    }

    if let Some(env_path) = std::env::var_os(ENV_SANDBOX_HELPER).map(PathBuf::from) {
        if env_path.is_file() {
            return Ok(env_path);
        }
        return Err(SandboxError::HelperNotFound(format!(
            "{ENV_SANDBOX_HELPER} `{}` does not exist or is not a file",
            env_path.display()
        )));
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(HELPER_BIN_NAME);
        if sibling.is_file() {
            return Ok(sibling);
        }
        // Cargo test binaries live under target/<profile>/deps/, while bins sit one level up.
        if let Some(parent) = dir.parent() {
            let up_sibling = parent.join(HELPER_BIN_NAME);
            if up_sibling.is_file() {
                return Ok(up_sibling);
            }
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(HELPER_BIN_NAME);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err(SandboxError::HelperNotFound(format!(
        "could not locate `{HELPER_BIN_NAME}` via policy, {ENV_SANDBOX_HELPER}, current_exe siblings, or PATH"
    )))
}

/// Return `true` if `key` matches a sensitive parent credential or shell/loader injection variable
/// that must be stripped before executing untrusted commands inside the sandbox.
pub fn is_sensitive_env_key(key: &str) -> bool {
    const SECRET_SUBSTRINGS: &[&str] = &[
        "API_KEY",
        "SECRET",
        "_TOKEN",
        "PASSWORD",
        "PASSWD",
        "PRIVATE_KEY",
        "CREDENTIAL",
        "AUTH_KEY",
    ];
    const PROVIDER_PREFIXES: &[&str] = &[
        "OPENAI_",
        "ANTHROPIC_",
        "DEEPSEEK_",
        "GEMINI_",
        "AWS_ACCESS_",
        "AWS_SESSION_",
        "AZURE_OPENAI_",
    ];

    let upper = key.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "LD_PRELOAD"
            | "LD_AUDIT"
            | "BASH_ENV"
            | "ENV"
            | "PROMPT_COMMAND"
            | "IFS"
            | "CDPATH"
            | "GH_TOKEN"
            | "GITHUB_TOKEN"
            | "HF_TOKEN"
            | "HUGGINGFACE_HUB_TOKEN"
    ) {
        return true;
    }

    if SECRET_SUBSTRINGS.iter().any(|pat| upper.contains(pat)) {
        return true;
    }

    PROVIDER_PREFIXES
        .iter()
        .any(|prefix| upper.starts_with(prefix))
}

#[cfg(target_os = "linux")]
pub(crate) fn build_trampoline_command(
    helper: &Path,
    plan: &ResolvedFilesystemPlan,
    spec: &TrampolineSpec,
    extra_env: &std::collections::BTreeMap<String, String>,
) -> Result<tokio::process::Command, SandboxError> {
    let encoded = serde_json::to_string(spec)?;
    let mut cmd = tokio::process::Command::new(helper);

    // Strip parent API keys, tokens, and LD_PRELOAD / shell-injection variables.
    for (raw_key, _) in std::env::vars_os() {
        if let Some(key) = raw_key.to_str()
            && is_sensitive_env_key(key)
        {
            cmd.env_remove(&raw_key);
        }
    }

    cmd.env(ENV_SANDBOX_SPEC, encoded)
        .env("TMPDIR", &plan.scratch_dir)
        .env("TEMP", &plan.scratch_dir)
        .env("TMP", &plan.scratch_dir);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    Ok(cmd)
}

#[cfg(target_os = "linux")]
fn format_landlock_status(status: landlock::LandlockStatus) -> Option<String> {
    match status {
        landlock::LandlockStatus::Available {
            effective_abi,
            kernel_abi,
        } => Some(match kernel_abi {
            Some(raw) => format!("ABI::{effective_abi} (kernel {raw})"),
            None => format!("ABI::{effective_abi}"),
        }),
        landlock::LandlockStatus::NotEnabled | landlock::LandlockStatus::NotImplemented => None,
    }
}

/// Entrypoint invoked by the `orangeagent-sandbox-exec` binary on Linux.
#[cfg(target_os = "linux")]
pub fn run_trampoline_from_env() -> Result<(), String> {
    let raw_spec = std::env::var(ENV_SANDBOX_SPEC)
        .map_err(|_| format!("missing environment variable {ENV_SANDBOX_SPEC}"))?;
    let spec: TrampolineSpec =
        serde_json::from_str(&raw_spec).map_err(|err| format!("invalid trampoline spec: {err}"))?;

    arm_parent_death_signal(spec.expected_ppid)?;
    apply_resource_limits(&spec.limits)?;
    let ll_status = apply_landlock(&spec)?;
    apply_seccomp(spec.network_offline)?;

    match spec.mode {
        TrampolineMode::SelfProbe {
            outside_write_path,
            check_network_blocked,
        } => {
            let abi_label = format_landlock_status(ll_status.landlock);
            run_self_probe(
                &outside_write_path,
                check_network_blocked,
                abi_label.as_deref(),
            )
        }
        TrampolineMode::Exec {
            program,
            args,
            workdir,
        } => {
            use std::os::unix::process::CommandExt as _;

            let err = std::process::Command::new(&program)
                .args(&args)
                .current_dir(&workdir)
                .env_remove(ENV_SANDBOX_SPEC)
                .exec();
            Err(format!("exec `{program}` failed: {err}"))
        }
    }
}

#[cfg(target_os = "linux")]
fn arm_parent_death_signal(expected_ppid: i32) -> Result<(), String> {
    use nix::sys::prctl;
    use nix::sys::signal::Signal;
    use nix::unistd::getppid;

    prctl::set_pdeathsig(Signal::SIGKILL)
        .map_err(|err| format!("prctl(PR_SET_PDEATHSIG, SIGKILL) failed: {err}"))?;

    // Close the fork-to-prctl race window: if parent already died before prctl ran, abort now.
    let actual_ppid = getppid().as_raw();
    if actual_ppid != expected_ppid {
        std::process::exit(126);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn apply_resource_limits(limits: &ResourceLimits) -> Result<(), String> {
    use nix::sys::resource::{Resource, getrlimit, setrlimit};

    let apply_one = |res: Resource, target: u64, label: &str| -> Result<(), String> {
        let (_cur_soft, cur_hard) =
            getrlimit(res).map_err(|err| format!("getrlimit({label}) failed: {err}"))?;
        let capped = target.min(cur_hard);
        setrlimit(res, capped, capped)
            .map_err(|err| format!("setrlimit({label}, {capped}) failed: {err}"))
    };

    if let Some(fsize) = limits.max_file_size_bytes {
        apply_one(Resource::RLIMIT_FSIZE, fsize, "RLIMIT_FSIZE")?;
    }
    if let Some(core) = limits.max_core_size_bytes {
        apply_one(Resource::RLIMIT_CORE, core, "RLIMIT_CORE")?;
    }
    if let Some(nofile) = limits.max_open_files {
        apply_one(Resource::RLIMIT_NOFILE, nofile, "RLIMIT_NOFILE")?;
    }
    if let Some(cpu) = limits.max_cpu_secs {
        apply_one(Resource::RLIMIT_CPU, cpu, "RLIMIT_CPU")?;
    }
    if let Some(nproc) = limits.max_processes {
        apply_one(Resource::RLIMIT_NPROC, nproc, "RLIMIT_NPROC")?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn apply_landlock(spec: &TrampolineSpec) -> Result<landlock::RestrictionStatus, String> {
    use landlock::{
        ABI, Access as _, AccessFs, AccessNet, CompatLevel, Compatible as _, Ruleset,
        RulesetAttr as _, RulesetCreatedAttr as _, RulesetStatus, Scope, path_beneath_rules,
    };

    let abi = ABI::V6;
    let mut ruleset = Ruleset::default()
        .set_compatibility(CompatLevel::BestEffort)
        .handle_access(AccessFs::from_all(abi))
        .map_err(|err| format!("landlock handle_access(fs) failed: {err}"))?;

    if spec.network_offline {
        ruleset = ruleset
            .handle_access(AccessNet::BindTcp | AccessNet::ConnectTcp)
            .map_err(|err| format!("landlock handle_access(net) failed: {err}"))?;
    }

    ruleset = ruleset
        .scope(Scope::AbstractUnixSocket | Scope::Signal)
        .map_err(|err| format!("landlock scope failed: {err}"))?;

    let created = ruleset
        .create()
        .map_err(|err| format!("landlock ruleset create failed: {err}"))?
        .add_rules(path_beneath_rules(
            &spec.read_only_paths,
            AccessFs::from_read(abi),
        ))
        .map_err(|err| format!("landlock add read_only rules failed: {err}"))?
        .add_rules(path_beneath_rules(
            &spec.read_write_paths,
            AccessFs::from_all(abi),
        ))
        .map_err(|err| format!("landlock add read_write rules failed: {err}"))?;

    let status = created
        .restrict_self()
        .map_err(|err| format!("landlock restrict_self failed: {err}"))?;

    if status.ruleset == RulesetStatus::NotEnforced {
        return Err(
            "landlock ruleset status is NotEnforced (kernel unsupported or disabled)".into(),
        );
    }
    Ok(status)
}

#[cfg(target_os = "linux")]
fn build_seccomp_filter(network_offline: bool) -> Result<seccompiler::BpfProgram, String> {
    use seccompiler::{
        BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
        SeccompRule, TargetArch,
    };

    let eperm = u32::try_from(libc::EPERM).map_err(|err| format!("invalid EPERM: {err}"))?;
    let mut rules: Vec<(i64, Vec<SeccompRule>)> = dangerous_syscalls()
        .into_iter()
        .map(|nr| (nr, Vec::new()))
        .collect();

    if network_offline {
        let mut socket_rules = Vec::new();
        for family in blocked_socket_families() {
            let family_u64 =
                u64::try_from(family).map_err(|err| format!("invalid socket family: {err}"))?;
            let cond =
                SeccompCondition::new(0, SeccompCmpArgLen::Dword, SeccompCmpOp::Eq, family_u64)
                    .map_err(|err| format!("seccomp condition failed: {err}"))?;
            let rule = SeccompRule::new(vec![cond])
                .map_err(|err| format!("seccomp rule failed: {err}"))?;
            socket_rules.push(rule);
        }
        rules.push((libc::SYS_socket, socket_rules));
    }

    let arch = TargetArch::try_from(std::env::consts::ARCH)
        .map_err(|err| format!("seccomp unsupported arch: {err}"))?;
    let filter = SeccompFilter::new(
        rules.into_iter().collect(),
        SeccompAction::Allow,
        SeccompAction::Errno(eperm),
        arch,
    )
    .map_err(|err| format!("seccomp filter build failed: {err}"))?;

    BpfProgram::try_from(filter).map_err(|err| format!("seccomp BPF compile failed: {err}"))
}

#[cfg(target_os = "linux")]
fn apply_seccomp(network_offline: bool) -> Result<(), String> {
    let program = build_seccomp_filter(network_offline)?;
    seccompiler::apply_filter(&program).map_err(|err| format!("seccomp apply_filter failed: {err}"))
}

#[cfg(target_os = "linux")]
fn dangerous_syscalls() -> [i64; 22] {
    [
        libc::SYS_ptrace,
        libc::SYS_mount,
        libc::SYS_umount2,
        libc::SYS_pivot_root,
        libc::SYS_chroot,
        libc::SYS_swapon,
        libc::SYS_swapoff,
        libc::SYS_reboot,
        libc::SYS_kexec_load,
        libc::SYS_init_module,
        libc::SYS_finit_module,
        libc::SYS_delete_module,
        libc::SYS_bpf,
        libc::SYS_userfaultfd,
        libc::SYS_perf_event_open,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_setns,
        libc::SYS_unshare,
        libc::SYS_io_uring_setup,
        libc::SYS_keyctl,
        libc::SYS_request_key,
    ]
}

#[cfg(target_os = "linux")]
fn blocked_socket_families() -> [i32; 5] {
    [
        libc::AF_INET,
        libc::AF_INET6,
        libc::AF_NETLINK,
        libc::AF_PACKET,
        libc::AF_VSOCK,
    ]
}

#[cfg(target_os = "linux")]
fn run_self_probe(
    outside_write_path: &Path,
    check_network_blocked: bool,
    abi_label: Option<&str>,
) -> Result<(), String> {
    use nix::sys::prctl;
    use nix::sys::signal::Signal;

    match prctl::get_pdeathsig() {
        Ok(Some(Signal::SIGKILL)) => {}
        other => {
            return Err(format!(
                "self-probe expected PR_SET_PDEATHSIG=SIGKILL, got {other:?}"
            ));
        }
    }

    match std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(outside_write_path)
    {
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
        Err(err) => {
            return Err(format!(
                "self-probe expected PermissionDenied writing `{}`, got: {err}",
                outside_write_path.display()
            ));
        }
        Ok(_) => {
            return Err(format!(
                "self-probe escape succeeded: created `{}` outside workspace",
                outside_write_path.display()
            ));
        }
    }

    if check_network_blocked {
        match std::net::TcpListener::bind("127.0.0.1:0") {
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
            Err(err) => {
                return Err(format!(
                    "self-probe expected PermissionDenied for TCP socket under Offline policy, got: {err}"
                ));
            }
            Ok(_) => {
                return Err(
                    "self-probe network escape succeeded under NetworkPolicy::Offline".into(),
                );
            }
        }
    }

    match abi_label {
        Some(label) => println!("probe_ok abi={label}"),
        None => println!("probe_ok"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn seccomp_bpf_compiles_for_offline_and_online_profiles() {
        let offline = build_seccomp_filter(true).expect("compile offline seccomp");
        let online = build_seccomp_filter(false).expect("compile online seccomp");

        assert_ne!(offline, Vec::<seccompiler::sock_filter>::new());
        assert_ne!(online, Vec::<seccompiler::sock_filter>::new());
        assert!(offline.len() > online.len());
    }
}
