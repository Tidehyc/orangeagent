use std::path::PathBuf;

use orangeagent_bench::eval_m4::run_m4_eval;

#[tokio::main]
async fn main() {
    let mut binary: Option<PathBuf> = None;
    let mut runs: usize = 20;
    let mut json_out: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;
    let mut live_api = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--binary" => {
                let val = args.next().expect("--binary requires a path");
                binary = Some(PathBuf::from(val));
            }
            "--runs" => {
                let val = args.next().expect("--runs requires an integer");
                runs = val.parse().expect("valid --runs integer");
            }
            "--json" => {
                let val = args.next().expect("--json requires a path");
                json_out = Some(PathBuf::from(val));
            }
            "--markdown" => {
                let val = args.next().expect("--markdown requires a path");
                md_out = Some(PathBuf::from(val));
            }
            "--live-api" => {
                live_api = true;
            }
            other => {
                eprintln!("unknown argument `{other}`");
                std::process::exit(2);
            }
        }
    }

    if live_api {
        let has_key = std::env::var("ORANGEAGENT_API_KEY").is_ok()
            || std::env::var("OPENAI_API_KEY").is_ok()
            || std::env::var("ANTHROPIC_API_KEY").is_ok()
            || std::env::var("GEMINI_API_KEY").is_ok();
        if !has_key {
            eprintln!(
                "live-api mode requested, but no ORANGEAGENT_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY is set."
            );
            std::process::exit(1);
        }
        eprintln!(
            "live-api hook ready: run `orangeagent doctor --probe` or `orangeagent run` with your provider key to record live traces."
        );
    }

    let default_rel = PathBuf::from("target/release/orangeagent");
    let resolved_bin = binary.or_else(|| default_rel.exists().then_some(default_rel));
    let bin_arg = resolved_bin.as_deref().map(|p| (p, runs));

    let report = run_m4_eval(bin_arg).await.expect("m4 eval failed");
    let markdown = report.render_markdown();
    println!("{markdown}");

    if let Some(path) = json_out {
        let json = serde_json::to_string_pretty(&report).expect("serialize report");
        std::fs::write(&path, json).expect("write json report");
    }
    if let Some(path) = md_out {
        std::fs::write(&path, &markdown).expect("write markdown report");
    }
}
