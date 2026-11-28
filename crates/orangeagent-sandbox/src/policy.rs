use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::SandboxError;

/// Top-level sandbox enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    /// Enforce OS-level isolation with fail-closed startup probing.
    Enforced,
    /// Disable OS isolation (for trusted/explicit unsandboxed runs only).
    DangerFullAccess,
}

/// Least-privilege execution profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxProfile {
    /// Workspace and system libraries readable; only isolated scratch/device paths writable; offline.
    ReadOnly,
    /// Default coding/testing profile: workspace + isolated scratch writable, credentials denied, offline.
    WorkspaceOffline,
    /// Controlled dependency installation: adds package caches and optional outbound network.
    DependencyInstall,
}

/// Network access control applied to the sandboxed child tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    /// Deny IP/netlink/packet socket creation and TCP bind/connect inside the sandbox.
    Offline,
    /// Allow outbound network traffic (e.g. `cargo fetch`, `npm install`, `uv sync`).
    OutboundAllowed,
}

/// Declarative sandbox configuration before path canonicalization and invariant validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub mode: SandboxMode,
    pub profile: SandboxProfile,
    pub workspace_root: PathBuf,
    pub scratch_dir: Option<PathBuf>,
    pub network: NetworkPolicy,
    pub extra_read_paths: Vec<PathBuf>,
    pub extra_write_paths: Vec<PathBuf>,
    pub package_cache_paths: Vec<PathBuf>,
    pub denied_read_paths: Vec<PathBuf>,
    pub helper_binary: Option<PathBuf>,
    pub home_override: Option<PathBuf>,
}

/// Validated, canonicalized filesystem and network plan consumed by OS backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedFilesystemPlan {
    pub mode: SandboxMode,
    pub profile: SandboxProfile,
    pub workspace_root: PathBuf,
    pub scratch_dir: PathBuf,
    pub network: NetworkPolicy,
    pub read_only_paths: Vec<PathBuf>,
    pub read_write_paths: Vec<PathBuf>,
    pub denied_read_paths: Vec<PathBuf>,
}

impl SandboxPolicy {
    /// Default offline coding/test profile (`WorkspaceOffline`).
    pub fn workspace_offline(workspace_root: impl Into<PathBuf>) -> Self {
        Self::new_with_profile(
            workspace_root.into(),
            SandboxMode::Enforced,
            SandboxProfile::WorkspaceOffline,
            NetworkPolicy::Offline,
        )
    }

    /// Controlled dependency installation profile (`DependencyInstall`) with outbound network
    /// and user package caches writable, while host directories remain blocked.
    pub fn dependency_install(workspace_root: impl Into<PathBuf>) -> Self {
        Self::new_with_profile(
            workspace_root.into(),
            SandboxMode::Enforced,
            SandboxProfile::DependencyInstall,
            NetworkPolicy::OutboundAllowed,
        )
    }

    /// Read-only exploration profile (`ReadOnly`) — workspace is readable but not writable.
    pub fn read_only(workspace_root: impl Into<PathBuf>) -> Self {
        Self::new_with_profile(
            workspace_root.into(),
            SandboxMode::Enforced,
            SandboxProfile::ReadOnly,
            NetworkPolicy::Offline,
        )
    }

    /// Explicit unsandboxed execution mode. Never chosen automatically as a fallback.
    pub fn danger_full_access(workspace_root: impl Into<PathBuf>) -> Self {
        Self::new_with_profile(
            workspace_root.into(),
            SandboxMode::DangerFullAccess,
            SandboxProfile::WorkspaceOffline,
            NetworkPolicy::OutboundAllowed,
        )
    }

    fn new_with_profile(
        workspace_root: PathBuf,
        mode: SandboxMode,
        profile: SandboxProfile,
        network: NetworkPolicy,
    ) -> Self {
        Self {
            mode,
            profile,
            workspace_root,
            scratch_dir: None,
            network,
            extra_read_paths: Vec::new(),
            extra_write_paths: Vec::new(),
            package_cache_paths: Vec::new(),
            denied_read_paths: Vec::new(),
            helper_binary: None,
            home_override: None,
        }
    }

    #[must_use]
    pub fn with_scratch_dir(mut self, scratch_dir: impl Into<PathBuf>) -> Self {
        self.scratch_dir = Some(scratch_dir.into());
        self
    }

    #[must_use]
    pub fn with_network(mut self, network: NetworkPolicy) -> Self {
        self.network = network;
        self
    }

    #[must_use]
    pub fn with_extra_read_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_read_paths.push(path.into());
        self
    }

    #[must_use]
    pub fn with_extra_write_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_write_paths.push(path.into());
        self
    }

    #[must_use]
    pub fn with_package_cache_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.package_cache_paths.push(path.into());
        self
    }

    #[must_use]
    pub fn with_denied_read_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.denied_read_paths.push(path.into());
        self
    }

    #[must_use]
    pub fn with_helper_binary(mut self, path: impl Into<PathBuf>) -> Self {
        self.helper_binary = Some(path.into());
        self
    }

    #[must_use]
    pub fn with_home_override(mut self, home: impl Into<PathBuf>) -> Self {
        self.home_override = Some(home.into());
        self
    }

    /// Resolve and validate paths into a canonicalized [`ResolvedFilesystemPlan`].
    ///
    /// Note on Landlock vs Seatbelt credential boundaries:
    /// - Global sensitive directories (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`) are never granted
    ///   (neither directly nor via ancestor directories such as `/` or `$HOME`), so both Linux
    ///   Landlock and macOS Seatbelt reject access at the kernel boundary.
    /// - Workspace-local `<workspace>/.env` is also recorded in `denied_read_paths` for Seatbelt's
    ///   subpath-deny rules and higher-layer guards; Linux Landlock is purely allow-list based and
    ///   cannot subtract a child file from an allowed workspace directory.
    pub fn resolve(&self) -> Result<ResolvedFilesystemPlan, SandboxError> {
        let fallback_scratch = std::env::temp_dir().join("orangeagent-sandbox-scratch");
        self.resolve_with_scratch(self.scratch_dir.as_deref().unwrap_or(&fallback_scratch))
    }

    pub(crate) fn resolve_with_scratch(
        &self,
        scratch_path: &Path,
    ) -> Result<ResolvedFilesystemPlan, SandboxError> {
        let (workspace_root, scratch_dir) =
            prepare_workspace_and_scratch(&self.workspace_root, scratch_path)?;

        let home_dir = self
            .home_override
            .clone()
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .as_deref()
            .map(canonical_or_normalized);

        let global_credential_dirs =
            collect_global_credential_dirs(home_dir.as_deref(), &self.denied_read_paths);
        let mut denied_read_paths = global_credential_dirs.clone();
        denied_read_paths.push(workspace_root.join(".env"));
        let denied_read_paths = dedup_paths(denied_read_paths);

        let mut ro_set = BTreeSet::new();
        let mut rw_set = BTreeSet::new();

        for path in default_system_read_paths(home_dir.as_deref()) {
            if let Ok(canon) = std::fs::canonicalize(path) {
                ro_set.insert(canon);
            }
        }
        for raw in &self.extra_read_paths {
            let canon = canonicalize_policy_path(raw, "extra_read_paths")?;
            ro_set.insert(canon);
        }

        match self.profile {
            SandboxProfile::ReadOnly => {
                ro_set.insert(workspace_root.clone());
            }
            SandboxProfile::WorkspaceOffline => {
                rw_set.insert(workspace_root.clone());
            }
            SandboxProfile::DependencyInstall => {
                rw_set.insert(workspace_root.clone());
                let caches = if self.package_cache_paths.is_empty() {
                    default_package_cache_paths(home_dir.as_deref())
                } else {
                    self.package_cache_paths.clone()
                };
                for cache in caches {
                    if cache.exists() {
                        rw_set.insert(canonicalize_policy_path(&cache, "package_cache_paths")?);
                    }
                }
            }
        }

        rw_set.insert(scratch_dir.clone());
        for dev in [
            "/dev/null",
            "/dev/zero",
            "/dev/full",
            "/dev/urandom",
            "/dev/random",
        ] {
            let dev_path = Path::new(dev);
            if dev_path.exists()
                && let Ok(canon) = std::fs::canonicalize(dev_path)
            {
                rw_set.insert(canon);
            }
        }
        for raw in &self.extra_write_paths {
            let canon = canonicalize_policy_path(raw, "extra_write_paths")?;
            rw_set.insert(canon);
        }

        validate_grant_safety(
            &ro_set,
            &rw_set,
            home_dir.as_deref(),
            &global_credential_dirs,
        )?;

        Ok(ResolvedFilesystemPlan {
            mode: self.mode,
            profile: self.profile,
            workspace_root,
            scratch_dir,
            network: self.network,
            read_only_paths: ro_set.into_iter().collect(),
            read_write_paths: rw_set.into_iter().collect(),
            denied_read_paths,
        })
    }
}

fn prepare_workspace_and_scratch(
    raw_workspace: &Path,
    scratch_path: &Path,
) -> Result<(PathBuf, PathBuf), SandboxError> {
    if !raw_workspace.exists() {
        return Err(SandboxError::InvalidPolicy(format!(
            "workspace root `{}` does not exist",
            raw_workspace.display()
        )));
    }
    let workspace_root = std::fs::canonicalize(raw_workspace).map_err(|err| {
        SandboxError::InvalidPolicy(format!(
            "cannot canonicalize workspace root `{}`: {err}",
            raw_workspace.display()
        ))
    })?;
    if !workspace_root.is_dir() {
        return Err(SandboxError::InvalidPolicy(format!(
            "workspace root `{}` is not a directory",
            workspace_root.display()
        )));
    }

    std::fs::create_dir_all(scratch_path).map_err(|err| {
        SandboxError::InvalidPolicy(format!(
            "cannot create scratch dir `{}`: {err}",
            scratch_path.display()
        ))
    })?;
    let scratch_dir = std::fs::canonicalize(scratch_path).map_err(|err| {
        SandboxError::InvalidPolicy(format!(
            "cannot canonicalize scratch dir `{}`: {err}",
            scratch_path.display()
        ))
    })?;
    Ok((workspace_root, scratch_dir))
}

fn canonicalize_policy_path(path: &Path, label: &str) -> Result<PathBuf, SandboxError> {
    std::fs::canonicalize(path).map_err(|err| {
        SandboxError::InvalidPolicy(format!(
            "invalid path `{}` in {label}: {err}",
            path.display()
        ))
    })
}

fn canonical_or_normalized(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn collect_global_credential_dirs(
    home_dir: Option<&Path>,
    explicit_denied: &[PathBuf],
) -> Vec<PathBuf> {
    let mut denied = Vec::new();
    if let Some(home) = home_dir {
        for rel in [".ssh", ".aws", ".gnupg", ".kube"] {
            denied.push(canonical_or_normalized(&home.join(rel)));
        }
    }
    for path in explicit_denied {
        denied.push(canonical_or_normalized(path));
    }
    dedup_paths(denied)
}

fn default_package_cache_paths(home_dir: Option<&Path>) -> Vec<PathBuf> {
    let Some(home) = home_dir else {
        return Vec::new();
    };
    [
        ".cargo/registry",
        ".cargo/git",
        ".npm",
        ".cache/uv",
        ".cache/pip",
    ]
    .into_iter()
    .map(|rel| home.join(rel))
    .collect()
}

fn default_system_read_paths(home_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = [
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/etc",
        "/opt",
        "/proc",
        "/sys",
        "/dev",
        "/run/systemd",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect();

    if let Some(home) = home_dir {
        for rel in [".cargo/bin", ".rustup", ".local/bin"] {
            paths.push(home.join(rel));
        }
    }
    paths
}

fn validate_grant_safety(
    ro_set: &BTreeSet<PathBuf>,
    rw_set: &BTreeSet<PathBuf>,
    home_dir: Option<&Path>,
    credential_dirs: &[PathBuf],
) -> Result<(), SandboxError> {
    let fs_root = Path::new("/");
    for path in rw_set {
        if path == fs_root {
            return Err(SandboxError::InvalidPolicy(
                "refusing to grant write access to `/`".to_owned(),
            ));
        }
        if let Some(home) = home_dir
            && path == home
        {
            return Err(SandboxError::InvalidPolicy(format!(
                "refusing to grant write access to home directory `{}`",
                home.display()
            )));
        }
    }

    for granted in ro_set.iter().chain(rw_set.iter()) {
        for cred in credential_dirs {
            if granted == cred {
                return Err(SandboxError::InvalidPolicy(format!(
                    "refusing to grant access to denied credential path `{}`",
                    cred.display()
                )));
            }
            if granted.starts_with(cred) {
                return Err(SandboxError::InvalidPolicy(format!(
                    "refusing to grant path `{}` inside denied credential path `{}`",
                    granted.display(),
                    cred.display()
                )));
            }
            // Reject granting `/` or `$HOME`, whose subtrees would expose credential paths under Landlock.
            if cred.starts_with(granted)
                && (granted == fs_root || home_dir == Some(granted.as_path()))
            {
                return Err(SandboxError::InvalidPolicy(format!(
                    "refusing to grant ancestor `{}` covering credential path `{}`",
                    granted.display(),
                    cred.display()
                )));
            }
        }
    }

    Ok(())
}

fn dedup_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let set: BTreeSet<PathBuf> = paths.into_iter().collect();
    set.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_offline_defaults_isolate_network_and_caches() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_home = dir.path().join("home");
        let cargo_reg = fake_home.join(".cargo/registry");
        let workspace = dir.path().join("ws");
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&cargo_reg).expect("mkdir cargo reg");
        std::fs::create_dir_all(&workspace).expect("mkdir ws");

        let plan = SandboxPolicy::workspace_offline(&workspace)
            .with_home_override(&fake_home)
            .with_scratch_dir(&scratch)
            .resolve()
            .expect("resolve offline plan");

        assert_eq!(plan.mode, SandboxMode::Enforced);
        assert_eq!(plan.profile, SandboxProfile::WorkspaceOffline);
        assert_eq!(plan.network, NetworkPolicy::Offline);
        assert!(plan.read_write_paths.contains(&plan.workspace_root));
        assert!(plan.read_write_paths.contains(&plan.scratch_dir));
        assert!(
            !plan
                .read_write_paths
                .contains(&std::fs::canonicalize(&cargo_reg).unwrap())
        );
        assert!(plan.denied_read_paths.contains(&fake_home.join(".ssh")));
        assert!(
            plan.denied_read_paths
                .contains(&plan.workspace_root.join(".env"))
        );
    }

    #[test]
    fn dependency_install_grants_existing_package_caches_and_network() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_home = dir.path().join("home");
        let cargo_reg = fake_home.join(".cargo/registry");
        let workspace = dir.path().join("ws");
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&cargo_reg).expect("mkdir cargo reg");
        std::fs::create_dir_all(&workspace).expect("mkdir ws");

        let plan = SandboxPolicy::dependency_install(&workspace)
            .with_home_override(&fake_home)
            .with_scratch_dir(&scratch)
            .resolve()
            .expect("resolve dependency plan");

        assert_eq!(plan.profile, SandboxProfile::DependencyInstall);
        assert_eq!(plan.network, NetworkPolicy::OutboundAllowed);
        assert!(
            plan.read_write_paths
                .contains(&std::fs::canonicalize(&cargo_reg).unwrap())
        );
        assert!(plan.read_write_paths.contains(&plan.workspace_root));
    }

    #[test]
    fn read_only_profile_keeps_workspace_out_of_write_list() {
        let dir = tempfile::tempdir().expect("tempdir");
        let workspace = dir.path().join("ws");
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&workspace).expect("mkdir ws");

        let plan = SandboxPolicy::read_only(&workspace)
            .with_scratch_dir(&scratch)
            .resolve()
            .expect("resolve read-only plan");

        assert!(!plan.read_write_paths.contains(&plan.workspace_root));
        assert!(plan.read_only_paths.contains(&plan.workspace_root));
        assert!(plan.read_write_paths.contains(&plan.scratch_dir));
    }

    #[test]
    fn rejects_root_home_and_credential_directory_grants() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake_home = dir.path().join("home");
        let ssh_dir = fake_home.join(".ssh");
        let workspace = dir.path().join("ws");
        let scratch = dir.path().join("scratch");
        std::fs::create_dir_all(&ssh_dir).expect("mkdir ssh");
        std::fs::create_dir_all(&workspace).expect("mkdir ws");

        let root_err = SandboxPolicy::workspace_offline(&workspace)
            .with_home_override(&fake_home)
            .with_scratch_dir(&scratch)
            .with_extra_write_path("/")
            .resolve()
            .expect_err("root write must fail");
        assert!(matches!(root_err, SandboxError::InvalidPolicy(_)));

        let home_err = SandboxPolicy::workspace_offline(&workspace)
            .with_home_override(&fake_home)
            .with_scratch_dir(&scratch)
            .with_extra_read_path(&fake_home)
            .resolve()
            .expect_err("home ancestor read must fail");
        assert!(matches!(home_err, SandboxError::InvalidPolicy(_)));

        let ssh_err = SandboxPolicy::workspace_offline(&workspace)
            .with_home_override(&fake_home)
            .with_scratch_dir(&scratch)
            .with_extra_read_path(&ssh_dir)
            .resolve()
            .expect_err("ssh dir read must fail");
        assert!(matches!(ssh_err, SandboxError::InvalidPolicy(_)));
    }
}
