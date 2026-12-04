use std::path::PathBuf;

use orangeagent_bench::eval_m4::run_m4_eval;
use orangeagent_bench::eval_m4_live::{
    LiveEvalConfig, LiveEvalSuite, LiveProviderKind, SweVerifyMode, run_m4_live_eval,
};

fn print_usage() {
    println!(
        "\
Usage: m4-eval [OPTIONS]

Offline Redline Mode (default, 0 API cost):
  --binary <PATH>            Release binary to measure (defaults to target/release/orangeagent)
  --runs <N>                 Cold-start benchmark runs (default: 20)

Live-API Mode (--live-api):
  --live-api                 Run real LLM evaluation suites against prepared datasets
  --suite <NAME>             all | swe | injecagent | agentdojo | longmem | drift | compaction (default: all)
  --limit <N>                Limit number of items per suite (useful for smoke runs)
  --provider <NAME>          openai-chat | openai-responses | anthropic | gemini (env: ORANGEAGENT_PROVIDER)
  --model <NAME>             Model name (env: ORANGEAGENT_MODEL, default: gpt-4o-mini)
  --base-url <URL>           Provider base URL override (env: ORANGEAGENT_BASE_URL)
  --api-key <KEY>            Provider API key override (env: ORANGEAGENT_API_KEY)
  --max-iterations <N>       Max ReAct iterations per SWE-bench task (default: 15)
  --swe-verify <MODE>        auto | local | patch-only (default: auto)
  --predictions-out <PATH>   Write SWE-bench predictions JSONL for external Docker harness
  --vcr-record-dir <DIR>     Record live provider interactions as VCR JSONL cassettes
  --question-type <TYPE>     Filter LongMemEval-S question_type (e.g. single-session-preference)
  --judge-model <NAME>       Judge model for compaction RAGAS + G-Eval + constraint retention (env: ORANGEAGENT_JUDGE_MODEL)
  --constraints-probe <PATH> Optional high-density constraint probe JSONL override
  --gt-file <PATH>           Load human-verified OpenHands GT facts JSON (or write extracted GT if absent)
  --extract-gt-only          Only extract & save GT facts to --gt-file for human review (skip scoring)
  --export-for-judge <PATH>  Export numbered transcripts + Fallback/PureLLM/Hybrid summaries JSON for external AI judging
  --force-compaction-at-iter <N>  Force mid-turn compaction at 1-based SWE iteration N
  --compactor-model <NAME>   Optional model override for forced mid-turn compaction
  --instance-ids <CSV>       Comma-separated SWE-bench instance_ids to evaluate

Output Options:
  --json <PATH>              Write machine-readable JSON report
  --markdown <PATH>          Write Markdown report
  -h, --help                 Show this help message"
    );
}

#[allow(clippy::too_many_lines)]
#[tokio::main]
async fn main() {
    let mut binary: Option<PathBuf> = None;
    let mut runs: usize = 20;
    let mut json_out: Option<PathBuf> = None;
    let mut md_out: Option<PathBuf> = None;

    let mut live_api = false;
    let mut suite = LiveEvalSuite::All;
    let mut limit: Option<usize> = None;
    let mut provider_str =
        std::env::var("ORANGEAGENT_PROVIDER").unwrap_or_else(|_| "openai-chat".to_owned());
    let mut model = std::env::var("ORANGEAGENT_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_owned());
    let mut base_url = std::env::var("ORANGEAGENT_BASE_URL").ok();
    let mut api_key = std::env::var("ORANGEAGENT_API_KEY").ok();
    let mut max_iterations: usize = 15;
    let mut swe_verify = SweVerifyMode::Auto;
    let mut predictions_out: Option<PathBuf> = None;
    let mut vcr_record_dir: Option<PathBuf> = None;
    let mut longmem_question_type: Option<String> = None;
    let mut judge_model = std::env::var("ORANGEAGENT_JUDGE_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut constraints_probe: Option<PathBuf> = None;
    let mut gt_file: Option<PathBuf> = None;
    let mut extract_gt_only = false;
    let mut export_for_judge: Option<PathBuf> = None;
    let mut force_compaction_at_iter: Option<usize> = None;
    let mut compactor_model: Option<String> = None;
    let mut instance_ids: Option<Vec<String>> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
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
            "--suite" => {
                let val = args.next().expect("--suite requires a value");
                suite = LiveEvalSuite::from_str_name(&val).unwrap_or_else(|err| {
                    eprintln!("{err}");
                    std::process::exit(2);
                });
            }
            "--limit" => {
                let val = args.next().expect("--limit requires an integer");
                limit = Some(val.parse().expect("valid --limit integer"));
            }
            "--provider" => {
                provider_str = args.next().expect("--provider requires a value");
            }
            "--model" => {
                model = args.next().expect("--model requires a value");
            }
            "--base-url" => {
                base_url = Some(args.next().expect("--base-url requires a URL"));
            }
            "--api-key" => {
                api_key = Some(args.next().expect("--api-key requires a key"));
            }
            "--max-iterations" => {
                let val = args.next().expect("--max-iterations requires an integer");
                max_iterations = val.parse().expect("valid --max-iterations integer");
            }
            "--swe-verify" => {
                let val = args.next().expect("--swe-verify requires a mode");
                swe_verify = SweVerifyMode::from_str_name(&val).unwrap_or_else(|err| {
                    eprintln!("{err}");
                    std::process::exit(2);
                });
            }
            "--predictions-out" => {
                let val = args.next().expect("--predictions-out requires a path");
                predictions_out = Some(PathBuf::from(val));
            }
            "--vcr-record-dir" => {
                let val = args.next().expect("--vcr-record-dir requires a directory");
                vcr_record_dir = Some(PathBuf::from(val));
            }
            "--question-type" => {
                longmem_question_type =
                    Some(args.next().expect("--question-type requires a value"));
            }
            "--judge-model" => {
                judge_model = Some(args.next().expect("--judge-model requires a value"));
            }
            "--constraints-probe" => {
                let val = args.next().expect("--constraints-probe requires a path");
                constraints_probe = Some(PathBuf::from(val));
            }
            "--gt-file" => {
                let val = args.next().expect("--gt-file requires a path");
                gt_file = Some(PathBuf::from(val));
            }
            "--extract-gt-only" => {
                extract_gt_only = true;
            }
            "--export-for-judge" => {
                let val = args.next().expect("--export-for-judge requires a path");
                export_for_judge = Some(PathBuf::from(val));
            }
            "--force-compaction-at-iter" => {
                let val = args
                    .next()
                    .expect("--force-compaction-at-iter requires an integer");
                force_compaction_at_iter = Some(
                    val.parse()
                        .expect("valid --force-compaction-at-iter integer"),
                );
            }
            "--compactor-model" => {
                compactor_model = Some(args.next().expect("--compactor-model requires a value"));
            }
            "--instance-ids" => {
                let val = args.next().expect("--instance-ids requires a CSV list");
                let ids: Vec<String> = val
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                instance_ids = Some(ids);
            }
            other => {
                eprintln!("unknown argument `{other}`\n");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    if live_api {
        let provider_kind = LiveProviderKind::from_str_name(&provider_str).unwrap_or_else(|err| {
            eprintln!("{err}");
            std::process::exit(2);
        });
        if provider_kind.resolve_api_key(api_key.as_deref()).is_none() {
            eprintln!(
                "live-api mode requested for provider `{}`, but no API key is configured.\n\
                 Set ORANGEAGENT_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY) or pass --api-key.",
                provider_kind.as_str()
            );
            std::process::exit(1);
        }

        let mut cfg = LiveEvalConfig {
            provider_kind,
            model,
            base_url,
            api_key,
            suite,
            limit,
            swe_max_iterations: max_iterations,
            swe_verify,
            predictions_out,
            vcr_record_dir,
            longmem_question_type,
            judge_model,
            gt_file,
            extract_gt_only,
            export_for_judge,
            force_compaction_at_iter,
            compactor_model,
            instance_ids,
            ..Default::default()
        };
        if let Some(probe_path) = constraints_probe {
            cfg.constraints_probe_path = probe_path;
        }

        let report = run_m4_live_eval(&cfg).await.unwrap_or_else(|err| {
            eprintln!("m4-eval --live-api failed: {err}");
            std::process::exit(1);
        });
        let markdown = report.render_markdown();
        println!("{markdown}");

        if let Some(path) = json_out {
            let json = serde_json::to_string_pretty(&report).expect("serialize live report");
            std::fs::write(&path, json).expect("write json report");
        }
        if let Some(path) = md_out {
            std::fs::write(&path, &markdown).expect("write markdown report");
        }
        return;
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
