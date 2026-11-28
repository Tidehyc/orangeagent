use std::fmt::Write as _;
use std::path::Path;

use crate::policy::{NetworkPolicy, ResolvedFilesystemPlan};

/// Render a macOS Seatbelt Profile Language (SBPL) policy for `/usr/bin/sandbox-exec -f`.
pub fn render_seatbelt_profile(plan: &ResolvedFilesystemPlan) -> String {
    let mut sbpl = String::from(
        "(version 1)\n\
         (deny default)\n\
         (allow process*)\n\
         (allow sysctl-read)\n\
         (allow mach-lookup)\n\
         (allow ipc-posix-shm*)\n",
    );

    for path in &plan.read_only_paths {
        let escaped = escape_sbpl_path(path);
        let _ = writeln!(sbpl, "(allow file-read* (subpath \"{escaped}\"))");
    }

    for path in &plan.read_write_paths {
        let escaped = escape_sbpl_path(path);
        let matcher = if path.starts_with("/dev/") {
            "literal"
        } else {
            "subpath"
        };
        let _ = writeln!(
            sbpl,
            "(allow file-read* file-write* ({matcher} \"{escaped}\"))"
        );
    }

    for denied in &plan.denied_read_paths {
        let escaped = escape_sbpl_path(denied);
        let _ = writeln!(sbpl, "(deny file-read* (subpath \"{escaped}\"))");
    }

    match plan.network {
        NetworkPolicy::Offline => sbpl.push_str("(deny network*)\n"),
        NetworkPolicy::OutboundAllowed => sbpl.push_str(
            "(allow network-outbound)\n\
             (allow network-inbound (local ip \"localhost:*\"))\n",
        ),
    }

    sbpl
}

fn escape_sbpl_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

#[cfg(target_os = "macos")]
pub(crate) fn write_seatbelt_file(
    plan: &ResolvedFilesystemPlan,
) -> std::io::Result<tempfile::NamedTempFile> {
    use std::io::Write as _;

    let mut file = tempfile::Builder::new()
        .prefix("orangeagent-seatbelt-")
        .suffix(".sb")
        .tempfile()?;
    file.write_all(render_seatbelt_profile(plan).as_bytes())?;
    file.flush()?;
    Ok(file)
}

#[cfg(target_os = "macos")]
pub(crate) fn build_seatbelt_command(
    profile_path: &Path,
    plan: &ResolvedFilesystemPlan,
    cmd: &crate::exec::SandboxCommand,
) -> tokio::process::Command {
    let mut command = tokio::process::Command::new("/usr/bin/sandbox-exec");
    command
        .arg("-f")
        .arg(profile_path)
        .arg(&cmd.program)
        .args(&cmd.args)
        .current_dir(&cmd.workdir)
        .env("TMPDIR", &plan.scratch_dir)
        .env("TEMP", &plan.scratch_dir)
        .env("TMP", &plan.scratch_dir);
    for (k, v) in &cmd.env {
        command.env(k, v);
    }
    command
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::SandboxPolicy;

    #[test]
    fn seatbelt_profile_isolates_offline_and_denies_credentials() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_home = dir.path().join("home");
        let ws = dir.path().join("ws");
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&fake_home).expect("mkdir home");
        std::fs::create_dir_all(&ws).expect("mkdir ws");

        let plan = SandboxPolicy::workspace_offline(&ws)
            .with_home_override(&fake_home)
            .with_scratch_dir(&scratch)
            .resolve()
            .expect("resolve plan");
        let sbpl = render_seatbelt_profile(&plan);

        assert!(sbpl.contains("(deny default)"));
        assert!(sbpl.contains("(deny network*)"));
        assert!(sbpl.contains(&format!(
            "(allow file-read* file-write* (subpath \"{}\"))",
            plan.workspace_root.display()
        )));
        assert!(sbpl.contains(&format!(
            "(deny file-read* (subpath \"{}\"))",
            fake_home.join(".ssh").display()
        )));
        assert!(sbpl.contains(&format!(
            "(deny file-read* (subpath \"{}\"))",
            plan.workspace_root.join(".env").display()
        )));
    }

    #[test]
    fn seatbelt_profile_allows_outbound_for_dependency_install_and_escapes_quotes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws \"quoted\"");
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&ws).expect("mkdir ws");

        let plan = SandboxPolicy::dependency_install(&ws)
            .with_scratch_dir(&scratch)
            .resolve()
            .expect("resolve plan");
        let sbpl = render_seatbelt_profile(&plan);

        assert!(sbpl.contains("(allow network-outbound)"));
        assert!(sbpl.contains("\\\"quoted\\\""));
    }
}
