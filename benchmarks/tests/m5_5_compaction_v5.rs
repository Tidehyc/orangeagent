use orangeagent_bench::{run_multi_round_decay_bench_default, run_ptl_oversized_read_stress};

#[tokio::test]
async fn m5_5_compaction_v5_decay_and_ptl_stress() {
    let decay = run_multi_round_decay_bench_default()
        .await
        .expect("3-round decay benchmark must load compaction_constraints_probe.jsonl");
    let ptl = run_ptl_oversized_read_stress();

    println!(
        "=== M5.5 3-Round Compaction Decay Benchmark ===\n{}",
        serde_json::to_string_pretty(&decay).expect("serialize decay")
    );
    println!(
        "=== M5.5 PTL Single-Group Oversized Read Stress ===\n{}",
        serde_json::to_string_pretty(&ptl).expect("serialize ptl")
    );

    assert_eq!(decay.cases_evaluated, 12);
    assert_eq!(decay.total_constraints, 40);
    assert!(
        (decay.v5_span_sticky_lossy.rounds[2].survival_pct - 100.0).abs() < 1e-9,
        "expected 100% 3-round survival for v5_span_sticky_lossy, got {:.2}%",
        decay.v5_span_sticky_lossy.rounds[2].survival_pct
    );
    assert!(
        decay.v5_span_sticky_lossy.rounds[2].survival_pct
            > decay.v4_flat_lossy.rounds[2].survival_pct,
        "expected v5 ({:.2}%) > v4 ({:.2}%)",
        decay.v5_span_sticky_lossy.rounds[2].survival_pct,
        decay.v4_flat_lossy.rounds[2].survival_pct
    );
    assert_eq!(decay.v5_span_sticky_lossy.frozen_spans_rewritten, 0);
    assert_eq!(decay.v5_span_sticky_lossy.closure_violations, 0);
    assert_eq!(decay.v5_span_sticky_fallback.closure_violations, 0);
    assert!(
        decay.v5_span_sticky_fallback.rounds[2].survival_pct
            >= decay.v4_flat_fallback.rounds[2].survival_pct,
        "expected v5 fallback ({:.2}%) >= v4 fallback ({:.2}%)",
        decay.v5_span_sticky_fallback.rounds[2].survival_pct,
        decay.v4_flat_fallback.rounds[2].survival_pct
    );

    assert!(
        ptl.all_passed,
        "expected all PTL oversized read cases to pass"
    );
}
