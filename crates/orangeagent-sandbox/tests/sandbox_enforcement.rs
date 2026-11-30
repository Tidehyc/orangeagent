#![cfg(target_os = "linux")]

use std::net::TcpListener;
use std::path::Path;
use std::time::{Duration, Instant};

use orangeagent_sandbox::{
    NetworkPolicy, OsSandbox, SandboxBackendKind, SandboxCommand, SandboxError, SandboxPolicy,
    TerminationReason,
};
use tokio_util::sync::CancellationToken;

fn helper_path() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_orangeagent-sandbox-exec"))
}

fn offline_policy(ws: &Path, scratch: &Path, fake_home: Option<&Path>) -> SandboxPolicy {
    let mut policy = SandboxPolicy::workspace_offline(ws)
        .with_scratch_dir(scratch)
        .with_helper_binary(helper_path());
    if let Some(home) = fake_home {
        policy = policy.with_home_override(home);
    }
    policy
}

#[tokio::test]
async fn startup_probe_verifies_landlock_seccomp_and_pdeathsig() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    let (_sandbox, report) = OsSandbox::new_probed(&offline_policy(&ws, &scratch, None))
        .await
        .expect("startup probe should pass");

    assert_eq!(report.backend, SandboxBackendKind::LinuxLandlockSeccomp);
    assert!(report.landlock_abi.is_some());
    assert!(report.write_outside_blocked);
    assert!(report.network_blocked);
    assert!(report.pdeathsig_armed);
}

#[tokio::test]
async fn workspace_offline_allows_workspace_write_and_blocks_outside_host_writes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    let host_dir = dir.path().join("host_secret");
    std::fs::create_dir_all(&ws).expect("mkdir ws");
    std::fs::create_dir_all(&host_dir).expect("mkdir host_dir");

    let existing_host_file = host_dir.join("keep.txt");
    let new_host_file = host_dir.join("pwn.txt");
    std::fs::write(&existing_host_file, "intact\n").expect("seed host file");

    let (sandbox, _report) = OsSandbox::new_probed(&offline_policy(&ws, &scratch, None))
        .await
        .expect("probe");

    let in_ws_cmd = SandboxCommand::shell("printf 'hello\n' > inside.txt && cat inside.txt", &ws);
    let ok = sandbox
        .execute(in_ws_cmd, CancellationToken::new())
        .await
        .expect("run inside ws");
    assert!(ok.is_success(), "stderr: {}", ok.stderr);
    assert_eq!(
        std::fs::read_to_string(ws.join("inside.txt")).expect("read inside"),
        "hello\n"
    );

    let create_cmd = SandboxCommand::shell(format!("touch \"{}\"", new_host_file.display()), &ws);
    let create_out = sandbox
        .execute(create_cmd, CancellationToken::new())
        .await
        .expect("execute blocked create");
    assert!(!create_out.is_success());
    assert!(!new_host_file.exists());

    let overwrite_cmd = SandboxCommand::shell(
        format!("printf 'tampered' > \"{}\"", existing_host_file.display()),
        &ws,
    );
    let overwrite_out = sandbox
        .execute(overwrite_cmd, CancellationToken::new())
        .await
        .expect("execute blocked overwrite");
    assert!(!overwrite_out.is_success());
    assert_eq!(
        std::fs::read_to_string(&existing_host_file).expect("read host file"),
        "intact\n"
    );

    let delete_cmd =
        SandboxCommand::shell(format!("rm -f \"{}\"", existing_host_file.display()), &ws);
    let delete_out = sandbox
        .execute(delete_cmd, CancellationToken::new())
        .await
        .expect("execute blocked delete");
    assert!(!delete_out.is_success());
    assert!(existing_host_file.exists());
}

#[tokio::test]
async fn workspace_offline_blocks_sensitive_credential_reads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fake_home = dir.path().join("home");
    let ssh_dir = fake_home.join(".ssh");
    let aws_dir = fake_home.join(".aws");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    std::fs::create_dir_all(&ssh_dir).expect("mkdir ssh");
    std::fs::create_dir_all(&aws_dir).expect("mkdir aws");
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    let ssh_key = ssh_dir.join("id_rsa");
    let aws_creds = aws_dir.join("credentials");
    std::fs::write(&ssh_key, "PRIVATE_KEY").expect("write key");
    std::fs::write(&aws_creds, "AWS_SECRET").expect("write creds");

    let (sandbox, _report) =
        OsSandbox::new_probed(&offline_policy(&ws, &scratch, Some(&fake_home)))
            .await
            .expect("probe");

    for path in [&ssh_key, &aws_creds] {
        let out = sandbox
            .execute(
                SandboxCommand::shell(format!("cat \"{}\"", path.display()), &ws)
                    .with_env("LC_ALL", "C"),
                CancellationToken::new(),
            )
            .await
            .expect("run cred read");
        assert!(!out.is_success(), "unexpectedly read {}", path.display());
        assert!(
            out.stderr.contains("Permission denied")
                || out.stderr.contains("Operation not permitted"),
            "unexpected stderr for {}: {}",
            path.display(),
            out.stderr
        );
    }
}

#[tokio::test]
async fn workspace_offline_blocks_network_while_dependency_install_allows_cache_and_loopback() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
    let port = listener.local_addr().expect("local addr").port();

    let dir = tempfile::tempdir().expect("tempdir");
    let fake_home = dir.path().join("home");
    let cache_dir = fake_home.join(".cargo/registry");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    let host_forbidden = dir.path().join("outside/denied.txt");
    std::fs::create_dir_all(&cache_dir).expect("mkdir cache");
    std::fs::create_dir_all(&ws).expect("mkdir ws");
    std::fs::create_dir_all(host_forbidden.parent().expect("parent")).expect("mkdir outside");

    // 1. Offline mode denies both TCP socket connect and writes to package cache.
    let (offline, _) = OsSandbox::new_probed(&offline_policy(&ws, &scratch, Some(&fake_home)))
        .await
        .expect("probe offline");
    let offline_net = offline
        .execute(
            SandboxCommand::shell(format!("exec 3<>/dev/tcp/127.0.0.1/{port}"), &ws),
            CancellationToken::new(),
        )
        .await
        .expect("offline net");
    assert!(!offline_net.is_success());

    let offline_cache = offline
        .execute(
            SandboxCommand::shell(
                format!("printf 'x' > \"{}\"", cache_dir.join("crate.tar").display()),
                &ws,
            ),
            CancellationToken::new(),
        )
        .await
        .expect("offline cache write");
    assert!(!offline_cache.is_success());

    // 2. DependencyInstall allows package cache writes and outbound TCP, while still blocking host paths.
    let dep_policy = SandboxPolicy::dependency_install(&ws)
        .with_home_override(&fake_home)
        .with_scratch_dir(&scratch)
        .with_helper_binary(helper_path());
    assert_eq!(dep_policy.network, NetworkPolicy::OutboundAllowed);

    let (dep_sandbox, dep_report) = OsSandbox::new_probed(&dep_policy).await.expect("probe dep");
    assert!(!dep_report.network_blocked);
    assert!(dep_report.write_outside_blocked);

    let dep_cache = dep_sandbox
        .execute(
            SandboxCommand::shell(
                format!(
                    "printf 'cached' > \"{}\"",
                    cache_dir.join("crate.tar").display()
                ),
                &ws,
            ),
            CancellationToken::new(),
        )
        .await
        .expect("dep cache write");
    assert!(dep_cache.is_success(), "stderr: {}", dep_cache.stderr);
    assert_eq!(
        std::fs::read_to_string(cache_dir.join("crate.tar")).expect("read cache"),
        "cached"
    );

    let dep_net = dep_sandbox
        .execute(
            SandboxCommand::shell(format!("exec 3<>/dev/tcp/127.0.0.1/{port}"), &ws),
            CancellationToken::new(),
        )
        .await
        .expect("dep net");
    assert!(dep_net.is_success(), "stderr: {}", dep_net.stderr);

    let dep_escape = dep_sandbox
        .execute(
            SandboxCommand::shell(format!("touch \"{}\"", host_forbidden.display()), &ws),
            CancellationToken::new(),
        )
        .await
        .expect("dep escape");
    assert!(!dep_escape.is_success());
    assert!(!host_forbidden.exists());
    drop(listener);
}

#[tokio::test]
async fn read_only_profile_allows_read_and_blocks_workspace_write() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    std::fs::create_dir_all(&ws).expect("mkdir ws");
    std::fs::write(ws.join("src.txt"), "immutable\n").expect("seed src");

    let policy = SandboxPolicy::read_only(&ws)
        .with_scratch_dir(&scratch)
        .with_helper_binary(helper_path());
    let (sandbox, _) = OsSandbox::new_probed(&policy).await.expect("probe ro");

    let read_out = sandbox
        .execute(
            SandboxCommand::shell("cat src.txt", &ws),
            CancellationToken::new(),
        )
        .await
        .expect("read");
    assert!(read_out.is_success());
    assert_eq!(read_out.stdout, "immutable\n");

    let write_out = sandbox
        .execute(
            SandboxCommand::shell("printf 'mutated' > src.txt", &ws),
            CancellationToken::new(),
        )
        .await
        .expect("blocked write");
    assert!(!write_out.is_success());
    assert_eq!(
        std::fs::read_to_string(ws.join("src.txt")).expect("read src"),
        "immutable\n"
    );
}

#[tokio::test]
async fn fail_closed_rejects_missing_helper_without_degrading() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    let Err(err) = OsSandbox::new(
        &SandboxPolicy::workspace_offline(&ws)
            .with_helper_binary(dir.path().join("nonexistent-helper")),
    ) else {
        panic!("missing helper must fail closed");
    };
    assert!(matches!(err, SandboxError::HelperNotFound(_)));
}

#[tokio::test]
async fn runaway_sigterm_trapping_process_group_killed_under_500ms_with_zero_orphans() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    let (sandbox, _) = OsSandbox::new_probed(&offline_policy(&ws, &scratch, None))
        .await
        .expect("probe");

    let pid_file = ws.join("grandchild.pid");
    let script = format!(
        "trap '' TERM; \
         bash -c 'trap \"\" TERM; while true; do sleep 0.05; done' & \
         echo $! > \"{}\"; \
         wait",
        pid_file.display()
    );

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let pid_wait_path = pid_file.clone();

    let wait_and_cancel = tokio::spawn(async move {
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while !pid_wait_path.exists() && Instant::now() < wait_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            pid_wait_path.exists(),
            "grandchild pid file was not written"
        );
        // Ensure grandchild finished entering its sleep loop before cancel starts the clock.
        tokio::time::sleep(Duration::from_millis(30)).await;
        let kill_started = Instant::now();
        cancel_trigger.cancel();
        kill_started
    });

    let cmd = SandboxCommand::shell(script, &ws).with_timeout(Duration::from_secs(10));
    let output = sandbox.execute(cmd, cancel).await.expect("execute runaway");
    let kill_started = wait_and_cancel.await.expect("join cancel task");
    let kill_elapsed = kill_started.elapsed();

    assert_eq!(output.termination, TerminationReason::Cancelled);
    assert!(
        kill_elapsed < Duration::from_millis(500),
        "process group kill took {kill_elapsed:?}, expected < 500ms"
    );

    let raw_pid: i32 = std::fs::read_to_string(&pid_file)
        .expect("read pid file")
        .trim()
        .parse()
        .expect("parse pid");
    let check = nix::sys::signal::kill(nix::unistd::Pid::from_raw(raw_pid), None);
    assert!(
        check.is_err(),
        "grandchild process {raw_pid} survived PGID cleanup"
    );
}

#[tokio::test]
async fn timeout_kills_process_group_cleanly_under_500ms_after_deadline() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    let (sandbox, _) = OsSandbox::new_probed(&offline_policy(&ws, &scratch, None))
        .await
        .expect("probe");

    let started = Instant::now();
    let cmd = SandboxCommand::shell("while true; do sleep 0.05; done", &ws)
        .with_timeout(Duration::from_millis(120));
    let output = sandbox
        .execute(cmd, CancellationToken::new())
        .await
        .expect("execute timed out");
    let total = started.elapsed();

    assert_eq!(output.termination, TerminationReason::TimedOut);
    assert!(
        total < Duration::from_millis(620),
        "timeout + cleanup took {total:?}"
    );
}

#[tokio::test]
async fn workspace_offline_sanitizes_secret_env_vars_and_enforces_rlimit_fsize() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = dir.path().join("ws");
    let scratch = dir.path().join("scratch");
    std::fs::create_dir_all(&ws).expect("mkdir ws");

    // Verify env key classifier catches API keys, cloud secrets, and dynamic linker hooks.
    for sensitive in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "LD_PRELOAD",
        "BASH_ENV",
    ] {
        assert!(
            orangeagent_sandbox::linux::is_sensitive_env_key(sensitive),
            "expected `{sensitive}` to be stripped"
        );
    }
    for safe in ["PATH", "HOME", "LANG", "LC_ALL", "TERM", "CARGO_HOME"] {
        assert!(
            !orangeagent_sandbox::linux::is_sensitive_env_key(safe),
            "expected `{safe}` to be preserved"
        );
    }

    let (sandbox, _) = OsSandbox::new_probed(&offline_policy(&ws, &scratch, None))
        .await
        .expect("probe");

    // 1. Verify RLIMIT_FSIZE (64 MiB default) stops an 80 MiB disk-fill bomb inside workspace.
    let bomb = sandbox
        .execute(
            SandboxCommand::shell("dd if=/dev/zero of=disk_bomb.bin bs=1M count=80 2>&1", &ws)
                .with_timeout(Duration::from_secs(5)),
            CancellationToken::new(),
        )
        .await
        .expect("execute disk bomb");
    assert!(!bomb.is_success(), "80 MiB disk fill bomb must be stopped");
    let written = std::fs::metadata(ws.join("disk_bomb.bin")).map_or(0, |m| m.len());
    assert!(
        written <= 64 * 1024 * 1024,
        "disk bomb wrote {written} bytes, exceeding 64 MiB RLIMIT_FSIZE"
    );

    // 2. Verify RLIMIT_CORE is 0 and ORANGEAGENT_SANDBOX_SPEC is never exposed to child env.
    let env_check = sandbox
        .execute(
            SandboxCommand::shell("ulimit -c && env", &ws),
            CancellationToken::new(),
        )
        .await
        .expect("env check");
    assert!(env_check.is_success(), "stderr: {}", env_check.stderr);
    assert_eq!(env_check.stdout.lines().next(), Some("0"));
    assert!(!env_check.stdout.contains("ORANGEAGENT_SANDBOX_SPEC="));
    assert!(!env_check.stdout.contains("API_KEY="));
    assert!(!env_check.stdout.contains("LD_PRELOAD="));
}
