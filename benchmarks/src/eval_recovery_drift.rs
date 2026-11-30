use orangeagent_harness::{DriftKind, ShadowGit, ShadowGitConfig, SnapshotOutcome};
use serde::Serialize;

/// Summary metrics for the Phase M2 Shadow-Git workspace drift evaluation suite.
#[derive(Debug, Clone, Serialize)]
pub struct RecoveryDriftEvalReport {
    pub scenarios_total: usize,
    pub scenarios_passed: usize,
    pub drift_detection_accuracy_pct: f64,
    pub false_clean_resumes: usize,
    pub secret_leaks: usize,
}

/// Run 12 distinct interrupt/resume scenarios across edit/delete/add/rename/clean/secret cases.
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

    RecoveryDriftEvalReport {
        scenarios_total: total,
        scenarios_passed: passed,
        drift_detection_accuracy_pct: (passed as f64 / total as f64) * 100.0,
        false_clean_resumes: false_clean,
        secret_leaks,
    }
}

fn seed_workspace(base: &std::path::Path) -> std::path::PathBuf {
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
    M: FnOnce(&std::path::Path),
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
