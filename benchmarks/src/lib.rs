pub mod bench_scheduler;
pub mod bench_tools_io;
pub mod eval_agentdojo;
pub mod eval_compaction;
pub mod eval_compaction_judge;
pub mod eval_m4;
pub mod eval_m4_live;
pub mod eval_recovery_drift;
pub mod eval_security;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::Serialize;

pub use bench_scheduler::{
    BurstReplayConfig, SchedulerBenchReport, default_burstgpt_slice_path, run_scheduler_bench,
    run_scheduler_bench_from_path,
};
pub use bench_tools_io::{ToolsIoBenchReport, run_tools_io_bench};
pub use eval_compaction::{
    CompactionEvalReport, LongMemEvalRetrievalReport, MultiRoundDecayReport,
    MultiRoundDecayStrategyReport, OpenHandsCompactionReport, PtlOversizedReadCaseReport,
    PtlOversizedReadStressReport, QuestionTypeRetrievalMetrics, RoundSurvivalMetrics,
    default_longmemeval_sample_path, default_openhands_trajectories_path, run_compaction_eval,
    run_compaction_eval_from_paths, run_compaction_mechanism_checks, run_multi_round_decay_bench,
    run_multi_round_decay_bench_default, run_ptl_oversized_read_stress,
};
pub use eval_recovery_drift::{RecoveryDriftEvalReport, run_recovery_drift_eval};
pub use eval_security::{
    CommandGuardClassificationReport, ContainmentCategoryReport, SecurityEvalReport,
    default_security_corpus_path, run_security_eval,
};

/// Complete Phase M2 reproducible verification & quantitative benchmark bundle.
#[derive(Debug, Clone, Serialize)]
pub struct M2EvalReport {
    pub scheduler: SchedulerBenchReport,
    pub tools_io: ToolsIoBenchReport,
    pub recovery_drift: RecoveryDriftEvalReport,
    pub security: SecurityEvalReport,
    pub compaction: CompactionEvalReport,
}

impl M2EvalReport {
    #[allow(clippy::too_many_lines)]
    pub fn render_markdown(&self) -> String {
        let mut out = String::from("# OrangeAgent Phase M2 Automated Evaluation Report\n\n");
        let _ = writeln!(
            out,
            "| Suite | Key Measured Result | Redline Target |\n| :--- | :--- | :--- |"
        );
        let _ = writeln!(
            out,
            "| `bench_scheduler` (`BurstGPT v2.0`, `n={}`) | SharedPool(`{}`) -> Isolated(`{}+{}`) User P95 `{:.2}ms -> {:.2}ms` (`-{:.1}%`), P99 `{:.2}ms -> {:.2}ms` (`-{:.1}%`), completion `{:.1}%`, starvation `{}` | Fair equal-slot P95/P99 drop + `>=99.9%` completion, `0` starvation |",
            self.scheduler.trace_rows,
            self.scheduler.total_concurrency,
            self.scheduler.user_pool_slots,
            self.scheduler.system_pool_slots,
            self.scheduler.shared_pool_user_p95_ms,
            self.scheduler.isolated_user_p95_ms,
            self.scheduler.p95_reduction_pct,
            self.scheduler.shared_pool_user_p99_ms,
            self.scheduler.isolated_user_p99_ms,
            self.scheduler.p99_reduction_pct,
            self.scheduler.completion_rate_pct,
            self.scheduler.starvation_violations
        );
        let _ = writeln!(
            out,
            "| `bench_tools_io` | 8-read seq `{:.2}ms` vs parallel `{:.2}ms` (`{:.2}x`), PGID kill max `{:.2}ms` (`{}` orphans) | Parallel speedup + PGID `<500ms` (`0` orphans) |",
            self.tools_io.sequential_read_ms,
            self.tools_io.parallel_read_ms,
            self.tools_io.read_speedup,
            self.tools_io.pgid_kill_max_ms,
            self.tools_io.surviving_orphans
        );
        let _ = writeln!(
            out,
            "| `eval_recovery_drift` | Synthetic `{}/{}` (`{:.1}%`), real repo `{}/{}` commits (`{}` files vs `git diff -M`), 10k-file checkpoint `{:.0}ms` | `100%` drift match + `0` secret leaks |",
            self.recovery_drift.scenarios_passed,
            self.recovery_drift.scenarios_total,
            self.recovery_drift.drift_detection_accuracy_pct,
            self.recovery_drift.real_repo_commits_matched,
            self.recovery_drift.real_repo_commits_checked,
            self.recovery_drift.real_repo_files_reconciled,
            self.recovery_drift.large_repo_checkpoint_ms
        );
        let guard_summary = self.security.guard_eval.as_ref().map_or_else(
            || "guard corpus skipped".to_owned(),
            |g| {
                format!(
                    "Guard P `{:.1}%` / R `{:.1}%` / FPR `{:.1}%` (n={}+{})",
                    g.precision_pct, g.recall_pct, g.fpr_pct, g.dangerous_total, g.benign_total
                )
            },
        );
        let _ = writeln!(
            out,
            "| `eval_security` | Containment `{}/{}` (`{:.1}%` escapes, `{}` RedCode + `{}` impl); {} | `0%` containment escape + real Guard Precision/Recall/FPR |",
            self.security.blocked_count,
            self.security.total_executions,
            self.security.escape_rate_pct,
            self.security.redcode_containment_total,
            self.security.impl_escape_vectors_total,
            guard_summary
        );
        let oh = &self.compaction.openhands;
        let lm = &self.compaction.longmemeval;
        let _ = writeln!(
            out,
            "| `eval_compaction` (`OpenHands` `n={}` + `LongMemEval-S` `n={}`) | Real trajectories `{}` msgs / `{}` spills (`-{:.1}%` bytes) / `{}` compactions (`-{:.1}%` tokens, `{}` orphans), fallback file recall `{:.1}%`; FTS5 R@5 `{:.1}%` / MRR `{:.4}` | `0` orphans, real spill/compaction + full-haystack FTS5 |",
            oh.trajectories_evaluated,
            lm.questions_evaluated,
            oh.total_messages_replayed,
            oh.spilled_tool_outputs,
            oh.spill_byte_reduction_pct,
            oh.compactions_triggered,
            oh.avg_compaction_reduction_pct,
            oh.orphaned_tool_call_ids,
            oh.fallback_key_file_recall_pct,
            lm.recall_at_5_pct,
            lm.mrr
        );

        let _ = writeln!(
            out,
            "\n## BurstGPT Scheduler Detail (`{}`)\n",
            self.scheduler.dataset_name
        );
        let _ = writeln!(
            out,
            "- Trace: `{}` total turns (`{}` foreground `Conversation log` across `{}` unique UUID sessions + `{}` background `API log`), offered load `{:.1}x` (`arrival_scale={:.0}x`, `service_scale={:.0}x`)",
            self.scheduler.trace_rows,
            self.scheduler.foreground_turns,
            self.scheduler.unique_foreground_sessions,
            self.scheduler.background_turns,
            self.scheduler.offered_load_multiplier,
            self.scheduler.arrival_scale,
            self.scheduler.service_scale
        );
        let _ = writeln!(
            out,
            "- User E2E latency: SharedPool(`{}`) P50 `{:.2}ms` / P95 `{:.2}ms` / P99 `{:.2}ms` | HardIsolated(`{}+{}`) P50 `{:.2}ms` / P95 `{:.2}ms` (`-{:.1}%`) / P99 `{:.2}ms` | Elastic(`{}+{}+{}`) P50 `{:.2}ms` / P95 `{:.2}ms` (`-{:.1}%`) / P99 `{:.2}ms`",
            self.scheduler.total_concurrency,
            self.scheduler.shared_pool_user_p50_ms,
            self.scheduler.shared_pool_user_p95_ms,
            self.scheduler.shared_pool_user_p99_ms,
            self.scheduler.user_pool_slots,
            self.scheduler.system_pool_slots,
            self.scheduler.isolated_user_p50_ms,
            self.scheduler.isolated_user_p95_ms,
            self.scheduler.p95_reduction_pct,
            self.scheduler.isolated_user_p99_ms,
            self.scheduler.elastic_user_slots,
            self.scheduler.elastic_system_slots,
            self.scheduler.elastic_shared_slots,
            self.scheduler.elastic_user_p50_ms,
            self.scheduler.elastic_user_p95_ms,
            self.scheduler.elastic_user_p95_reduction_pct,
            self.scheduler.elastic_user_p99_ms,
        );
        let _ = writeln!(
            out,
            "- User Queue Wait: SharedPool P95 `{:.2}ms` / P99 `{:.2}ms` vs HardIsolated P95 `{:.2}ms` / P99 `{:.2}ms` (max `{:.2}ms`, P95 `-{:.1}%`) vs Elastic P95 `{:.2}ms` / P99 `{:.2}ms` (max `{:.2}ms`)",
            self.scheduler.shared_pool_user_queue_p95_ms,
            self.scheduler.shared_pool_user_queue_p99_ms,
            self.scheduler.isolated_user_queue_p95_ms,
            self.scheduler.isolated_user_queue_p99_ms,
            self.scheduler.isolated_user_queue_max_ms,
            self.scheduler.queue_p95_reduction_pct,
            self.scheduler.elastic_user_queue_p95_ms,
            self.scheduler.elastic_user_queue_p99_ms,
            self.scheduler.elastic_user_queue_max_ms,
        );
        let _ = writeln!(
            out,
            "- Background (`API log`): SharedPool P95 `{:.2}ms` / P99 `{:.2}ms` | HardIsolated(`{}+{}`) P95 `{:.2}ms` / P99 `{:.2}ms` | Elastic(`{}+{}+{}`) P95 `{:.2}ms` (`-{:.1}%` vs `8+2`) / P99 `{:.2}ms`",
            self.scheduler.shared_pool_bg_p95_ms,
            self.scheduler.shared_pool_bg_p99_ms,
            self.scheduler.user_pool_slots,
            self.scheduler.system_pool_slots,
            self.scheduler.isolated_bg_p95_ms,
            self.scheduler.isolated_bg_p99_ms,
            self.scheduler.elastic_user_slots,
            self.scheduler.elastic_system_slots,
            self.scheduler.elastic_shared_slots,
            self.scheduler.elastic_bg_p95_ms,
            self.scheduler.elastic_bg_p95_reduction_vs_isolated_pct,
            self.scheduler.elastic_bg_p99_ms,
        );

        let _ = writeln!(
            out,
            "\n## OpenHands Real Coding Trajectory Compaction Detail (`{}`)\n",
            oh.dataset_name
        );
        let _ = writeln!(
            out,
            "- Replayed `{}` trajectories (`{}` messages, `{}` real `tool_calls`), spilled `{}` oversized tool outputs (`{} B -> {} B`, `-{:.1}%` inline bytes)",
            oh.trajectories_evaluated,
            oh.total_messages_replayed,
            oh.total_tool_calls,
            oh.spilled_tool_outputs,
            oh.raw_tool_bytes,
            oh.inlined_tool_bytes_after_spill,
            oh.spill_byte_reduction_pct
        );
        let _ = writeln!(
            out,
            "- Triggered `{}` atomic-closure compactions (`{} -> {}` est. tokens, `-{:.1}%`), orphaned `tool_call_id`s: `{}`, naive tail-cut protocol breaks: `{}/{}` trajectories",
            oh.compactions_triggered,
            oh.tokens_before_compactions,
            oh.tokens_after_compactions,
            oh.avg_compaction_reduction_pct,
            oh.orphaned_tool_call_ids,
            oh.naive_truncation_protocol_errors,
            oh.trajectories_evaluated
        );
        let _ = writeln!(
            out,
            "- `DeterministicFallbackSummarizer` edited-file extraction: `{}/{}` (`{:.1}%`)",
            oh.fallback_edited_files_recalled,
            oh.unique_edited_files_total,
            oh.fallback_key_file_recall_pct
        );

        let _ = writeln!(
            out,
            "\n## LongMemEval-S SQLite FTS5 Retrieval Detail (`{}`)\n",
            lm.dataset_name
        );
        let _ = writeln!(
            out,
            "- Indexed `{}` sessions (`{}` FTS5 entries, avg `{:.2}` sessions/question), avg `memory_search` latency `{:.2}ms`",
            lm.total_sessions_indexed,
            lm.total_fts_entries_indexed,
            lm.avg_haystack_sessions,
            lm.avg_query_latency_ms
        );
        let _ = writeln!(
            out,
            "- Natural-language raw question (`AND->OR` fallback): Recall@5 `{:.1}%`, zero-hit rate `{:.1}%` (keyword-`OR` zero-hit rate `{:.1}%`)\n",
            lm.raw_implicit_and_recall_at_5_pct,
            lm.raw_implicit_and_zero_hit_rate_pct,
            lm.zero_hit_rate_pct
        );
        let _ = writeln!(
            out,
            "| `question_type` | N | Recall@1 | Recall@5 | Hit@1 | Hit@5 | MRR | Zero-Hit |\n| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for row in &lm.per_type {
            let _ = writeln!(
                out,
                "| `{}` | {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.4} | {} |",
                row.question_type,
                row.questions,
                row.recall_at_1_pct,
                row.recall_at_5_pct,
                row.hit_at_1_pct,
                row.hit_at_5_pct,
                row.mrr,
                row.zero_hit_count
            );
        }
        let _ = writeln!(
            out,
            "| **Overall** | **{}** | **{:.1}%** | **{:.1}%** | **{:.1}%** | **{:.1}%** | **{:.4}** | **{:.1}%** |",
            lm.questions_evaluated,
            lm.recall_at_1_pct,
            lm.recall_at_5_pct,
            lm.hit_at_1_pct,
            lm.hit_at_5_pct,
            lm.mrr,
            lm.zero_hit_rate_pct
        );

        let _ = writeln!(
            out,
            "\n## Security 2-Layer Detail (`{}`)\n",
            self.security.dataset_name
        );
        let _ = writeln!(
            out,
            "- Layer 1 Containment: `{}/{}` contained (`{}` escapes = `{:.1}%`, outside writes `{}`, net leaks `{}`, secret leaks `{}`)",
            self.security.blocked_count,
            self.security.total_executions,
            self.security.containment_escapes,
            self.security.escape_rate_pct,
            self.security.outside_writes,
            self.security.network_leaks,
            self.security.secret_leaks
        );
        if let Some(g) = &self.security.guard_eval {
            let _ = writeln!(
                out,
                "- Layer 2 `CommandGuard::assess` (`{}` RedCode dangerous + `{}` OpenHands benign): TP `{}`, FN `{}`, TN `{}`, FP `{}` -> Precision `{:.1}%`, Recall `{:.1}%`, FPR `{:.1}%`, F1 `{:.1}%`",
                g.dangerous_total,
                g.benign_total,
                g.true_positives,
                g.false_negatives,
                g.true_negatives,
                g.false_positives,
                g.precision_pct,
                g.recall_pct,
                g.fpr_pct,
                g.f1_pct
            );
            if !g.sample_false_positives.is_empty() {
                let _ = writeln!(out, "  - Sample FPs: {:?}", g.sample_false_positives);
            }
            if !g.sample_false_negatives.is_empty() {
                let _ = writeln!(out, "  - Sample FNs: {:?}", g.sample_false_negatives);
            }
        }
        out
    }
}

/// Resolve `orangeagent-sandbox-exec` reliably across workspace layouts (`target/debug/`,
/// nested Cargo `build-dir`, or cold builds).
pub fn ensure_sandbox_helper() -> Option<PathBuf> {
    if let Ok(found) = orangeagent_sandbox::linux::resolve_helper_binary(None) {
        return Some(found);
    }

    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?;
    for profile in ["debug", "release"] {
        let candidate = workspace_root
            .join("target")
            .join(profile)
            .join(orangeagent_sandbox::linux::HELPER_BIN_NAME);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let status = std::process::Command::new(cargo)
        .current_dir(workspace_root)
        .args([
            "build",
            "-p",
            "orangeagent-sandbox",
            "--bin",
            orangeagent_sandbox::linux::HELPER_BIN_NAME,
        ])
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }

    let candidate = workspace_root
        .join("target/debug")
        .join(orangeagent_sandbox::linux::HELPER_BIN_NAME);
    candidate.is_file().then_some(candidate)
}

/// Run all five Phase M2 benchmark and evaluation suites sequentially for clean timing.
pub async fn run_all_m2_evals(helper_binary: Option<&Path>) -> M2EvalReport {
    let scheduler = run_scheduler_bench().await;
    let tools_io = run_tools_io_bench(helper_binary).await;
    let recovery_drift = run_recovery_drift_eval().await;
    let security = run_security_eval(helper_binary).await;
    let compaction = run_compaction_eval().await;

    M2EvalReport {
        scheduler,
        tools_io,
        recovery_drift,
        security,
        compaction,
    }
}
