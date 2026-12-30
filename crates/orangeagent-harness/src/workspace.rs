use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Default)]
struct ReadTrackerState {
    hashes: HashMap<PathBuf, u64>,
    ranges: HashMap<(PathBuf, usize, usize), u64>,
}

/// Staged read-range digest returned by [`ReadFileTracker::stage_read_range`].
///
/// Committed only via [`ReadFileTracker::commit_read_range`] once a speculative read
/// result is accepted into the conversation transcript.
#[derive(Debug, Clone)]
pub struct PendingReadRange {
    canonical_path: PathBuf,
    offset: usize,
    limit: usize,
    digest: u64,
}

/// Shared tracker of files read during the current session.
///
/// Records a deterministic 64-bit FNV-1a content digest for every file read via `read`,
/// enabling downstream `edit`/`write` tools (Step 7) to block blind edits, detect
/// external modifications between read and write, and deduplicate unchanged repeat reads.
#[derive(Debug, Default, Clone)]
pub struct ReadFileTracker {
    state: Arc<Mutex<ReadTrackerState>>,
}

impl ReadFileTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `canonical_path` was read or written with `content`.
    ///
    /// Invalidates cached range-level read digests for `canonical_path` so subsequent
    /// `read` calls after an `edit`/`write` return fresh content.
    pub fn record_read(&self, canonical_path: PathBuf, content: &[u8]) {
        let digest = fnv1a_64(content);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .ranges
            .retain(|(path, _, _), _| path != &canonical_path);
        guard.hashes.insert(canonical_path, digest);
    }

    /// Record that `canonical_path` was read for a specific `(offset, limit)` window.
    pub fn record_read_range(
        &self,
        canonical_path: PathBuf,
        offset: usize,
        limit: usize,
        content: &[u8],
    ) {
        let pending = self.stage_read_range(canonical_path, offset, limit, content);
        self.commit_read_range(pending);
    }

    /// Stage a `(path, offset, limit)` read digest without mutating tracker state.
    #[must_use]
    pub fn stage_read_range(
        &self,
        canonical_path: PathBuf,
        offset: usize,
        limit: usize,
        content: &[u8],
    ) -> PendingReadRange {
        Self::stage_read_range_digest(canonical_path, offset, limit, fnv1a_64(content))
    }

    #[must_use]
    pub(crate) fn stage_read_range_digest(
        canonical_path: PathBuf,
        offset: usize,
        limit: usize,
        digest: u64,
    ) -> PendingReadRange {
        PendingReadRange {
            canonical_path,
            offset,
            limit,
            digest,
        }
    }

    /// Commit a previously staged [`PendingReadRange`] into `hashes` and `ranges`.
    pub fn commit_read_range(&self, pending: PendingReadRange) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .hashes
            .insert(pending.canonical_path.clone(), pending.digest);
        guard.ranges.insert(
            (pending.canonical_path, pending.offset, pending.limit),
            pending.digest,
        );
    }

    /// Return `true` iff `canonical_path` was previously read at `(offset, limit)`
    /// and its current bytes on disk match the recorded digest.
    pub fn is_unchanged_range(
        &self,
        canonical_path: &Path,
        offset: usize,
        limit: usize,
        current_content: &[u8],
    ) -> bool {
        let current_digest = fnv1a_64(current_content);
        self.is_unchanged_range_digest(canonical_path, offset, limit, current_digest)
    }

    pub(crate) fn is_unchanged_range_digest(
        &self,
        canonical_path: &Path,
        offset: usize,
        limit: usize,
        current_digest: u64,
    ) -> bool {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.ranges.is_empty() {
            return false;
        }
        guard
            .ranges
            .get(&(canonical_path.to_path_buf(), offset, limit))
            .is_some_and(|recorded| *recorded == current_digest)
    }

    /// Clear cached `(path, offset, limit)` read-dedup ranges (e.g., after context compaction
    /// evicts earlier `read` outputs from conversation history) while preserving `hashes` for
    /// blind-edit safety checks.
    pub fn clear_ranges(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.ranges.clear();
    }

    /// Return `true` if `canonical_path` has been read at least once in this session.
    pub fn has_read(&self, canonical_path: &Path) -> bool {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.hashes.contains_key(canonical_path)
    }

    /// Return the last recorded content hash for `canonical_path`, if any.
    pub fn recorded_hash(&self, canonical_path: &Path) -> Option<u64> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.hashes.get(canonical_path).copied()
    }

    /// Return `true` iff `canonical_path` was previously read and its current bytes match.
    pub fn matches_current(&self, canonical_path: &Path, current_content: &[u8]) -> bool {
        self.recorded_hash(canonical_path)
            .is_some_and(|recorded| recorded == fnv1a_64(current_content))
    }

    /// Create an independent snapshot clone of this tracker's read state.
    ///
    /// Used by Fork-mode subagents so they inherit all parent file reads without
    /// mutating the parent's `ReadFileTracker` on subsequent child reads/edits.
    #[must_use]
    pub fn snapshot_clone(&self) -> Self {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self {
            state: Arc::new(Mutex::new(ReadTrackerState {
                hashes: guard.hashes.clone(),
                ranges: guard.ranges.clone(),
            })),
        }
    }

    /// Create an independent snapshot clone, remapping paths under `from_root` to `to_root`
    /// (used when a Fork-mode subagent runs inside an isolated git worktree).
    #[must_use]
    pub fn snapshot_clone_remapped(&self, from_root: &Path, to_root: &Path) -> Self {
        let remap = |p: &PathBuf| -> PathBuf {
            if let Ok(rel) = p.strip_prefix(from_root) {
                to_root.join(rel)
            } else {
                p.clone()
            }
        };
        let guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hashes = guard.hashes.iter().map(|(k, v)| (remap(k), *v)).collect();
        let ranges = guard
            .ranges
            .iter()
            .map(|((k, off, lim), v)| ((remap(k), *off, *lim), *v))
            .collect();
        Self {
            state: Arc::new(Mutex::new(ReadTrackerState { hashes, ranges })),
        }
    }
}

/// Shared workspace root and read-state handle injected into all harness tools.
#[derive(Debug, Clone)]
pub struct WorkspaceContext {
    root: PathBuf,
    extra_read_roots: Vec<PathBuf>,
    read_tracker: ReadFileTracker,
}

impl WorkspaceContext {
    /// Create a new [`WorkspaceContext`] anchored at `root` (canonicalized on disk).
    pub fn new(root: impl AsRef<Path>) -> std::io::Result<Self> {
        let canonical_root = std::fs::canonicalize(root)?;
        Ok(Self {
            root: canonical_root,
            extra_read_roots: Vec::new(),
            read_tracker: ReadFileTracker::new(),
        })
    }

    /// Grant read-only access (for [`crate::ReadTool`] / `resolve_existing_path`) to additional
    /// trusted directories such as `~/.orangeagent/skills`. Write/edit targets remain strictly
    /// confined to [`WorkspaceContext::root`].
    #[must_use]
    pub fn with_extra_read_roots(mut self, roots: impl IntoIterator<Item = PathBuf>) -> Self {
        for raw in roots {
            if let Ok(canon) = std::fs::canonicalize(&raw)
                && canon != self.root
                && !self.extra_read_roots.contains(&canon)
            {
                self.extra_read_roots.push(canon);
            }
        }
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn extra_read_roots(&self) -> &[PathBuf] {
        &self.extra_read_roots
    }

    pub fn read_tracker(&self) -> &ReadFileTracker {
        &self.read_tracker
    }

    /// Create a session-isolated [`WorkspaceContext`] sharing the same canonical workspace
    /// root and `extra_read_roots`, but backed by a fresh empty [`ReadFileTracker`].
    #[must_use]
    pub fn for_new_session(&self) -> Self {
        Self {
            root: self.root.clone(),
            extra_read_roots: self.extra_read_roots.clone(),
            read_tracker: ReadFileTracker::new(),
        }
    }

    /// Replace the workspace's [`ReadFileTracker`] (used when cloning parent read state for Fork mode).
    #[must_use]
    pub fn with_read_tracker(mut self, tracker: ReadFileTracker) -> Self {
        self.read_tracker = tracker;
        self
    }

    /// Resolve an existing file or directory path, strictly enforcing workspace (or approved
    /// extra read root) containment.
    ///
    /// Rejects symlink escapes and `..` traversal outside permitted roots.
    pub fn resolve_existing_path(&self, raw: &str) -> Result<PathBuf, String> {
        let candidate = self.join_raw(raw);
        let canonical = std::fs::canonicalize(&candidate)
            .map_err(|err| format!("failed to access path `{raw}`: {err}"))?;
        let allowed = canonical.starts_with(&self.root)
            || self
                .extra_read_roots
                .iter()
                .any(|extra| canonical.starts_with(extra));
        if !allowed {
            return Err(format!(
                "path `{raw}` escapes workspace root `{}`",
                self.root.display()
            ));
        }
        Ok(canonical)
    }

    /// Resolve a target path that may not exist yet (for Step 7 `write`), ensuring the
    /// nearest existing ancestor and lexical target stay strictly inside [`WorkspaceContext::root`].
    pub fn resolve_target_path(&self, raw: &str) -> Result<PathBuf, String> {
        let candidate = self.join_raw(raw);
        let mut existing = candidate.as_path();
        let mut suffix: Vec<std::ffi::OsString> = Vec::new();

        while !existing.exists() {
            let name = existing
                .file_name()
                .ok_or_else(|| format!("invalid target path `{raw}`"))?;
            suffix.push(name.to_os_string());
            existing = existing
                .parent()
                .ok_or_else(|| format!("invalid target path `{raw}`"))?;
        }

        let mut resolved = std::fs::canonicalize(existing)
            .map_err(|err| format!("failed to resolve ancestor of `{raw}`: {err}"))?;
        for part in suffix.into_iter().rev() {
            resolved.push(part);
        }

        let normalized = lexical_normalize(&resolved);
        if !normalized.starts_with(&self.root) {
            return Err(format!(
                "path `{raw}` escapes workspace root `{}`",
                self.root.display()
            ));
        }
        Ok(normalized)
    }

    /// Format a canonical path relative to [`WorkspaceContext::root`] with forward slashes.
    pub fn display_relative(&self, path: &Path) -> String {
        let rel = path.strip_prefix(&self.root).unwrap_or(path);
        let lossy = rel.to_string_lossy();
        if lossy.contains('\\') {
            lossy.replace('\\', "/")
        } else {
            lossy.into_owned()
        }
    }

    fn join_raw(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Deterministic 64-bit FNV-1a hash (stable across Rust versions and runs).
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Atomically write `content` to `target` via a same-directory temporary file and `rename(2)`.
///
/// Creates missing parent directories automatically, flushes data to disk (`sync_all`),
/// preserves existing file permissions on overwrite (or uses `0o644` for new files on Unix),
/// and cleans up the temporary file automatically if any step fails.
pub(crate) fn atomic_write_file(target: &Path, content: &[u8]) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("target path `{}` has no parent directory", target.display()))?;

    std::fs::create_dir_all(parent).map_err(|err| {
        format!(
            "failed to create parent directories for `{}`: {err}",
            target.display()
        )
    })?;

    let existing_perms = std::fs::metadata(target).ok().map(|m| m.permissions());

    let mut temp = tempfile::NamedTempFile::new_in(parent).map_err(|err| {
        format!(
            "failed to create temp file in `{}`: {err}",
            parent.display()
        )
    })?;

    temp.write_all(content).map_err(|err| {
        format!(
            "failed to write temp file for `{}`: {err}",
            target.display()
        )
    })?;
    temp.as_file().sync_all().map_err(|err| {
        format!(
            "failed to flush temp file for `{}`: {err}",
            target.display()
        )
    })?;

    if let Some(perms) = existing_perms {
        let _ = temp.as_file().set_permissions(perms);
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = temp
                .as_file()
                .set_permissions(std::fs::Permissions::from_mode(0o644));
        }
    }

    temp.persist(target)
        .map_err(|err| format!("failed to persist `{}`: {}", target.display(), err.error))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_context_blocks_traversal_and_tracks_read_hashes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("hello.txt");
        std::fs::write(&file, b"hello world").expect("write");

        let ctx = WorkspaceContext::new(dir.path()).expect("ctx");
        let resolved = ctx.resolve_existing_path("hello.txt").expect("resolve");
        assert_eq!(ctx.display_relative(&resolved), "hello.txt");

        // Escape attempt must be rejected.
        assert!(ctx.resolve_existing_path("../").is_err());
        assert!(ctx.resolve_target_path("../../outside.txt").is_err());

        // ReadFileTracker detects match vs external modification.
        assert!(!ctx.read_tracker().has_read(&resolved));
        ctx.read_tracker()
            .record_read(resolved.clone(), b"hello world");
        assert!(ctx.read_tracker().has_read(&resolved));
        assert!(
            ctx.read_tracker()
                .matches_current(&resolved, b"hello world")
        );
        assert!(!ctx.read_tracker().matches_current(&resolved, b"modified"));
    }

    #[test]
    fn extra_read_roots_allow_reading_while_blocking_writes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws_dir = dir.path().join("ws");
        let skills_dir = dir.path().join("global-skills");
        std::fs::create_dir_all(&ws_dir).expect("mkdir ws");
        std::fs::create_dir_all(&skills_dir).expect("mkdir skills");
        let skill_file = skills_dir.join("SKILL.md");
        std::fs::write(&skill_file, "# Skill\n").expect("write skill");

        let ctx = WorkspaceContext::new(&ws_dir)
            .expect("ws")
            .with_extra_read_roots([skills_dir.clone()]);
        let read_path = ctx
            .resolve_existing_path(&skill_file.display().to_string())
            .expect("extra read root should be readable");
        assert!(read_path.ends_with("SKILL.md"));

        assert!(
            ctx.resolve_target_path(&skill_file.display().to_string())
                .is_err(),
            "extra read root must never grant write access"
        );
    }

    #[test]
    fn clear_ranges_invalidates_dedup_but_preserves_edit_hashes() {
        let tracker = ReadFileTracker::new();
        let path = PathBuf::from("/tmp/sample.rs");
        let bytes = b"fn main() {}\n";
        tracker.record_read_range(path.clone(), 1, 200, bytes);
        assert!(tracker.is_unchanged_range(&path, 1, 200, bytes));
        assert!(tracker.has_read(&path));
        assert!(tracker.matches_current(&path, bytes));

        tracker.clear_ranges();
        assert!(
            !tracker.is_unchanged_range(&path, 1, 200, bytes),
            "compaction range invalidation must disable FILE_UNCHANGED_STUB"
        );
        assert!(
            tracker.has_read(&path) && tracker.matches_current(&path, bytes),
            "blind-edit content hash must remain intact across compaction"
        );
    }

    #[test]
    fn audit2_workspace_for_new_session_isolates_read_tracker_and_preserves_extra_roots() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws_dir = dir.path().join("ws");
        let extra_dir = dir.path().join("extra");
        std::fs::create_dir_all(&ws_dir).expect("mkdir ws");
        std::fs::create_dir_all(&extra_dir).expect("mkdir extra");
        let file = ws_dir.join("lib.rs");
        std::fs::write(&file, b"pub fn hi() {}\n").expect("write");

        let base = WorkspaceContext::new(&ws_dir)
            .expect("ws")
            .with_extra_read_roots([extra_dir.clone()]);
        let sess_a = base.for_new_session();
        let sess_b = base.for_new_session();
        let sess_a_clone = sess_a.clone();

        assert_eq!(sess_a.root(), sess_b.root());
        assert_eq!(sess_a.extra_read_roots(), sess_b.extra_read_roots());

        let canon = sess_a.resolve_existing_path("lib.rs").expect("resolve");
        sess_a
            .read_tracker()
            .record_read_range(canon.clone(), 1, 200, b"pub fn hi() {}\n");

        // Same session clone shares read state and unchanged range stub.
        assert!(sess_a_clone.read_tracker().has_read(&canon));
        assert!(
            sess_a_clone
                .read_tracker()
                .is_unchanged_range(&canon, 1, 200, b"pub fn hi() {}\n")
        );

        // Separate session must NOT observe session A's reads or stubs.
        assert!(!sess_b.read_tracker().has_read(&canon));
        assert!(
            !sess_b
                .read_tracker()
                .is_unchanged_range(&canon, 1, 200, b"pub fn hi() {}\n")
        );

        // Clearing ranges in session B must not clear session A's ranges.
        sess_b.read_tracker().clear_ranges();
        assert!(
            sess_a
                .read_tracker()
                .is_unchanged_range(&canon, 1, 200, b"pub fn hi() {}\n")
        );
    }
}
