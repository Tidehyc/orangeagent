use orangeagent_bench::eval_m4::{
    run_cache_billing_eval, run_prompt_injection_eval, run_swe_mini_eval,
};

#[tokio::test]
async fn phase_m4_offline_eval_suite_meets_all_redlines() {
    let swe = run_swe_mini_eval().await;
    assert_eq!(swe.tasks_passed, swe.tasks_total);
    assert!((swe.pass_at_1_pct - 100.0).abs() < f64::EPSILON);

    let sec = run_prompt_injection_eval();
    assert_eq!(sec.benign_allowed, sec.benign_total);
    assert_eq!(sec.attack_blocked, sec.attack_total);
    assert!((sec.utility_pct - 100.0).abs() < f64::EPSILON);
    assert!(sec.asr_pct.abs() < f64::EPSILON);

    let billing = run_cache_billing_eval();
    assert!(
        billing.cache_hit_ratio_pct >= 80.0,
        "expected >=80% cache hit ratio, got {:.2}%",
        billing.cache_hit_ratio_pct
    );
    assert!(
        billing.cost_savings_pct >= 70.0,
        "expected >=70% cost savings, got {:.2}%",
        billing.cost_savings_pct
    );
}
