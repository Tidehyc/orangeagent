use orangeagent_bench::{ensure_sandbox_helper, run_all_m2_evals};

#[tokio::main]
async fn main() {
    let helper = ensure_sandbox_helper();
    let report = run_all_m2_evals(helper.as_deref()).await;
    println!("{}", report.render_markdown());
    println!(
        "JSON_SUMMARY={}",
        serde_json::to_string(&report).expect("serialize M2EvalReport")
    );
}
