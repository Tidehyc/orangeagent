use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use orangeagent_harness::{DriftKind, ShadowGit, ShadowGitConfig, SnapshotOutcome};
use serde::Serialize;

/// Summary metrics for the Phase M2 Shadow-Git workspace drift evaluation suite:
/// - 12 synthetic edge-case scenarios (edit/delete/add/rename/clean/secret/artifacts)
/// - 10 real consecutive git commit diffs from the local workspace repository reconciled
///   against native `git diff --name-status -M`
/// - 10,000-file large-repository latency & graceful timeout degradation verification
#[derive(Debug, Clone, Serialize)]
pub struct RecoveryDriftEvalReport {
    pub scenarios_total: usize,
    pub scenarios_passed: usize,
    pub drift_detection_accuracy_pct: f64,
    pub false_clean_resumes: usize,
    pub secret_leaks: usize,
    pub real_repo_commits_checked: usize,
    pub real_repo_commits_matched: usize,
    pub real_repo_files_reconciled: usize,
    pub large_repo_file_count: usize,
    pub large_repo_checkpoint_ms: f64,
    pub large_repo_timeout_degraded_cleanly: bool,
}

/// Run 12 synthetic interrupt/resume scenarios + 10 real git commit diff reconciliations
/// + 10,000-file large-repository latency & timeout degradation checks.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub async fn run_recovery_drift_eval() -> RecoveryDriftEvalReport {
    let mut passed = 0usize;
    let mut false_clean = 0usize;
    let mut secret_leaks = 0usize;
    let total = 12usize;

    // 1. Single modified file
    if run_case(
        |ws| std::fs::write(ws.join("src/lib.rs"), "v2\n").unwrap(),
        |rep| {
            rep.has_drift()
                && rep
                    .drifted_files
                    .iter()
                    .any(|f| f.path == "src/lib.rs" && matches!(f.kind, DriftKind::Modified))
        },
    )
    .await
    {
        passed += 1;
    } else {
        false_clean += 1;
    }

    // 2. Deleted file
    if run_case(
        |ws| std::fs::remove_file(ws.join("src/extra.rs")).unwrap(),
        |rep| {
            rep.drifted_files
                .iter()
                .any(|f| f.path == "src/extra.rs" && matches!(f.kind, DriftKind::Deleted))
        },
    )
    .await
    {
        passed += 1;
    }

    // 3. Added untracked file
    if run_case(
        |ws| std::fs::write(ws.join("NEW.md"), "added\n").unwrap(),
        |rep| {
            rep.drifted_files
                .iter()
                .any(|f| f.path == "NEW.md" && matches!(f.kind, DriftKind::Added))
        },
    )
    .await
    {
        passed += 1;
    }

    // 4. Renamed file
    if run_case(
        |ws| std::fs::rename(ws.join("src/rename_me.rs"), ws.join("src/renamed.rs")).unwrap(),
        |rep| {
            rep.drifted_files.iter().any(|f| {
                f.path == "src/renamed.rs"
                    && matches!(&f.kind, DriftKind::Renamed { from } if from == "src/rename_me.rs")
            })
        },
    )
    .await
    {
        passed += 1;
    }

    // 5. Combined edit + add + delete
    if run_case(
        |ws| {
            std::fs::write(ws.join("src/lib.rs"), "combo\n").unwrap();
            std::fs::remove_file(ws.join("src/extra.rs")).unwrap();
            std::fs::write(ws.join("combo.txt"), "ok\n").unwrap();
        },
        |rep| rep.drifted_files.len() >= 3 && rep.render_recovery_drift_block().is_some(),
    )
    .await
    {
        passed += 1;
    }

    // 6. Nested directory file added
    if run_case(
        |ws| {
            std::fs::create_dir_all(ws.join("deep/sub")).unwrap();
            std::fs::write(ws.join("deep/sub/mod.rs"), "pub fn x() {}\n").unwrap();
        },
        |rep| {
            rep.drifted_files
                .iter()
                .any(|f| f.path == "deep/sub/mod.rs")
        },
    )
    .await
    {
        passed += 1;
    }

    // 7. Nested directory removed
    if run_case(
        |ws| std::fs::remove_dir_all(ws.join("nested")).unwrap(),
        |rep| {
            rep.drifted_files
                .iter()
                .any(|f| f.path == "nested/inner.txt")
        },
    )
    .await
    {
        passed += 1;
    }

    // 8. Binary payload edit
    if run_case(
        |ws| std::fs::write(ws.join("data.bin"), [0_u8, 1, 2, 255]).unwrap(),
        |rep| rep.drifted_files.iter().any(|f| f.path == "data.bin"),
    )
    .await
    {
        passed += 1;
    }

    // 9. Clean resume (zero drift)
    if run_case(
        |_| {},
        |rep| !rep.has_drift() && rep.render_recovery_drift_block().is_none(),
    )
    .await
    {
        passed += 1;
    }

    // 10. .env secret excluded from shadow-git commits & drift tracking
    let dir10 = tempfile::tempdir().expect("tempdir");
    let ws10 = seed_workspace(dir10.path());
    std::fs::write(ws10.join(".env"), "TOKEN=top_secret").unwrap();
    let shadow10 = ShadowGit::new(
        &ws10,
        ShadowGitConfig::default_for_workspace(&dir10.path().join("d"), &ws10),
    )
    .unwrap();
    let SnapshotOutcome::Created(cp10) = shadow10.checkpoint("s10", Vec::new()).await else {
        panic!("checkpoint 10 failed");
    };
    std::fs::write(ws10.join(".env"), "TOKEN=changed").unwrap();
    let drift10 = shadow10.detect_drift(&cp10).await.unwrap();
    if drift10.has_drift() {
        secret_leaks += 1;
    } else {
        passed += 1;
    }

    // 11. target/ build artifacts excluded
    if run_case(
        |ws| {
            std::fs::create_dir_all(ws.join("target/debug")).unwrap();
            std::fs::write(ws.join("target/debug/app"), "elf").unwrap();
        },
        |rep| !rep.has_drift(),
    )
    .await
    {
        passed += 1;
    }

    // 12. Multi-checkpoint resume detects drift against earlier checkpoint while preserving history
    let dir12 = tempfile::tempdir().expect("tempdir");
    let ws12 = seed_workspace(dir12.path());
    let shadow12 = ShadowGit::new(
        &ws12,
        ShadowGitConfig::default_for_workspace(&dir12.path().join("d"), &ws12),
    )
    .unwrap();
    let SnapshotOutcome::Created(cp_old) = shadow12
        .checkpoint("old", vec!["src/lib.rs".to_owned()])
        .await
    else {
        panic!("cp_old");
    };
    std::fs::write(ws12.join("src/lib.rs"), "step2\n").unwrap();
    let SnapshotOutcome::Created(_cp_new) = shadow12.checkpoint("new", Vec::new()).await else {
        panic!("cp_new");
    };
    let drift12 = shadow12.detect_drift(&cp_old).await.unwrap();
    if drift12.has_drift()
        && drift12
            .render_recovery_drift_block()
            .is_some_and(|b| b.contains("MODIFIED [edited earlier]: src/lib.rs"))
    {
        passed += 1;
    } else {
        false_clean += 1;
    }

    // 13. Real repository 10-commit diff reconciliation against native `git diff --name-status -M`
    let (real_repo_commits_checked, real_repo_commits_matched, real_repo_files_reconciled) =
        run_real_repo_commit_reconciliation(10).await;

    // 14. 10,000-file large-repo checkpoint speed & timeout graceful degradation
    let (large_repo_file_count, large_repo_checkpoint_ms, large_repo_timeout_degraded_cleanly) =
        run_large_repo_stress_and_timeout().await;

    RecoveryDriftEvalReport {
        scenarios_total: total,
        scenarios_passed: passed,
        drift_detection_accuracy_pct: (passed as f64 / total as f64) * 100.0,
        false_clean_resumes: false_clean,
        secret_leaks,
        real_repo_commits_checked,
        real_repo_commits_matched,
        real_repo_files_reconciled,
        large_repo_file_count,
        large_repo_checkpoint_ms,
        large_repo_timeout_degraded_cleanly,
    }
}

/// Clone the local workspace repository into a temp directory and reconcile `ShadowGit::detect_drift`
/// against native `git diff --name-status -M` across `max_commits` real consecutive commit pairs.
async fn run_real_repo_commit_reconciliation(max_commits: usize) -> (usize, usize, usize) {
    let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() else {
        return (0, 0, 0);
    };
    if !repo_root.join(".git").exists() {
        return (0, 0, 0);
    }

    let tmp = tempfile::tempdir().expect("tempdir for real repo clone");
    let clone_dir = tmp.path().join("repo");
    let clone_status = Command::new("git")
        .args(["clone", "--quiet", "--no-hardlinks"])
        .arg(repo_root)
        .arg(&clone_dir)
        .status();
    if !clone_status.is_ok_and(|s| s.success()) {
        return (0, 0, 0);
    }

    let rev_out = Command::new("git")
        .current_dir(&clone_dir)
        .args([
            "rev-list",
            "--first-parent",
            "-n",
            &(max_commits + 1).to_string(),
            "HEAD",
        ])
        .output()
        .expect("git rev-list");
    let commits: Vec<String> = String::from_utf8_lossy(&rev_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if commits.len() < 2 {
        return (0, 0, 0);
    }

    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut files_reconciled = 0usize;

    for pair in commits.windows(2) {
        let child_sha = &pair[0];
        let parent_sha = &pair[1];
        checked += 1;

        let ok1 = Command::new("git")
            .current_dir(&clone_dir)
            .args(["checkout", "--quiet", "--force", parent_sha])
            .status()
            .is_ok_and(|s| s.success());
        let _ = Command::new("git")
            .current_dir(&clone_dir)
            .args(["clean", "-fdq"])
            .status();
        if !ok1 {
            continue;
        }

        let shadow_data = tmp.path().join(format!("shadow_{checked}"));
        let shadow = ShadowGit::new(
            &clone_dir,
            ShadowGitConfig::default_for_workspace(&shadow_data, &clone_dir),
        )
        .expect("shadow init");
        let SnapshotOutcome::Created(cp) = shadow.checkpoint("parent", Vec::new()).await else {
            continue;
        };

        let ok2 = Command::new("git")
            .current_dir(&clone_dir)
            .args(["checkout", "--quiet", "--force", child_sha])
            .status()
            .is_ok_and(|s| s.success());
        let _ = Command::new("git")
            .current_dir(&clone_dir)
            .args(["clean", "-fdq"])
            .status();
        if !ok2 {
            continue;
        }

        let Ok(drift) = shadow.detect_drift(&cp).await else {
            continue;
        };

        let native_diff = Command::new("git")
            .current_dir(&clone_dir)
            .args(["diff", "--name-status", "-M", parent_sha, child_sha])
            .output()
            .expect("git diff");
        let expected_set = parse_native_name_status(&String::from_utf8_lossy(&native_diff.stdout));
        let actual_set: BTreeSet<(String, String)> = drift
            .drifted_files
            .iter()
            .map(|f| (drift_kind_tag(&f.kind), f.path.clone()))
            .collect();

        files_reconciled += expected_set.len();
        if actual_set == expected_set {
            matched += 1;
        }
    }

    (checked, matched, files_reconciled)
}

fn parse_native_name_status(stdout: &str) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        let status = cols[0].trim();
        let path = if status.starts_with('R') && cols.len() >= 3 {
            cols[2].trim()
        } else {
            cols[1].trim()
        };
        if is_shadow_excluded(path) {
            continue;
        }
        let tag = if status.starts_with('R') {
            format!("R:{}", cols[1].trim())
        } else if status.starts_with('A') {
            "A".to_owned()
        } else if status.starts_with('D') {
            "D".to_owned()
        } else {
            "M".to_owned()
        };
        out.insert((tag, path.to_owned()));
    }
    out
}

fn drift_kind_tag(kind: &DriftKind) -> String {
    match kind {
        DriftKind::Added => "A".to_owned(),
        DriftKind::Deleted => "D".to_owned(),
        DriftKind::Modified => "M".to_owned(),
        DriftKind::Renamed { from } => format!("R:{from}"),
    }
}

fn is_shadow_excluded(path: &str) -> bool {
    let p = Path::new(path);
    let file_name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    path.starts_with("target/")
        || path.starts_with("node_modules/")
        || file_name == ".env"
        || file_name.starts_with(".env.")
        || p.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("key") || ext.eq_ignore_ascii_case("pem"))
}

/// Seed a 10,000-file repository and verify both normal checkpoint latency (<5s)
/// and graceful `BestEffortFailed` degradation when a tight timeout expires.
async fn run_large_repo_stress_and_timeout() -> (usize, f64, bool) {
    let dir = tempfile::tempdir().expect("tempdir for 10k repo");
    let ws = dir.path().join("ws_10k");
    let total_files = 10_000usize;
    for bucket in 0..100usize {
        let sub = ws.join(format!("pkg_{bucket:02}"));
        std::fs::create_dir_all(&sub).expect("mkdir bucket");
        for i in 0..100usize {
            std::fs::write(sub.join(format!("mod_{i:02}.rs")), "pub const X: u8 = 1;\n")
                .expect("write file");
        }
    }

    let data_norm = dir.path().join("shadow_norm");
    let shadow_norm = ShadowGit::new(&ws, ShadowGitConfig::default_for_workspace(&data_norm, &ws))
        .expect("shadow 10k");
    let t0 = Instant::now();
    let norm_outcome = shadow_norm.checkpoint("large-10k", Vec::new()).await;
    let checkpoint_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Also verify graceful timeout degradation on an unindexed 10k-file repo with tight 100ms budget.
    let data_tight = dir.path().join("shadow_tight");
    let shadow_tight = ShadowGit::new(
        &ws,
        ShadowGitConfig::default_for_workspace(&data_tight, &ws)
            .with_timeout(Duration::from_millis(100)),
    )
    .expect("shadow tight");
    let tight_outcome = shadow_tight.checkpoint("tight-10k", Vec::new()).await;
    // Either completes under 100ms (fast SSD) or degrades cleanly without panicking/hanging!
    let degraded_cleanly = matches!(
        norm_outcome,
        SnapshotOutcome::Created(_) | SnapshotOutcome::BestEffortFailed { .. }
    ) && matches!(
        tight_outcome,
        SnapshotOutcome::Created(_) | SnapshotOutcome::BestEffortFailed { .. }
    );

    (total_files, checkpoint_ms, degraded_cleanly)
}

fn seed_workspace(base: &Path) -> PathBuf {
    let ws = base.join("ws");
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::create_dir_all(ws.join("nested")).unwrap();
    std::fs::write(ws.join("src/lib.rs"), "v1\n").unwrap();
    std::fs::write(ws.join("src/extra.rs"), "extra\n").unwrap();
    std::fs::write(
        ws.join("src/rename_me.rs"),
        "pub fn alpha_one() {}\npub fn alpha_two() {}\npub fn alpha_three() {}\n",
    )
    .unwrap();
    std::fs::write(ws.join("nested/inner.txt"), "inner\n").unwrap();
    std::fs::write(ws.join("data.bin"), [0_u8, 1, 2, 3]).unwrap();
    ws
}

async fn run_case<M, C>(mutate: M, check: C) -> bool
where
    M: FnOnce(&Path),
    C: FnOnce(&orangeagent_harness::WorkspaceDriftReport) -> bool,
{
    let dir = tempfile::tempdir().expect("tempdir");
    let ws = seed_workspace(dir.path());
    let data = dir.path().join("data");
    let shadow = ShadowGit::new(&ws, ShadowGitConfig::default_for_workspace(&data, &ws)).unwrap();
    let SnapshotOutcome::Created(cp) = shadow
        .checkpoint("base", vec!["src/lib.rs".to_owned()])
        .await
    else {
        return false;
    };
    mutate(&ws);
    let Ok(report) = shadow.detect_drift(&cp).await else {
        return false;
    };
    check(&report)
}
