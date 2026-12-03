use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use orangeagent_ai::TokenUsage;
use orangeagent_core::TurnOutcome;
use orangeagent_spine::{
    Origin, PoolConfig, SchedulerConfig, SpineScheduler, TurnContext, TurnExecutor, TurnReceipt,
    TurnRequest,
};
use serde::Serialize;
use tokio::sync::{Mutex as AsyncMutex, Semaphore};

/// Default location of the sliced BurstGPT v2.0 trace produced by
/// `benchmarks/scripts/prepare_datasets.py`.
pub fn default_burstgpt_slice_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("ORANGEAGENT_BURSTGPT_PATH")
        && !override_path.trim().is_empty()
    {
        return PathBuf::from(override_path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/burstgpt_slice.csv")
}

/// Replay parameters for BurstGPT trace execution.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct BurstReplayConfig {
    pub total_concurrency: usize,
    pub user_pool_slots: usize,
    pub system_pool_slots: usize,
    pub elastic_user_slots: usize,
    pub elastic_system_slots: usize,
    pub elastic_shared_slots: usize,
    /// Compression factor applied to inter-arrival timestamps (`offset_sec / arrival_scale`).
    pub arrival_scale: f64,
    /// Compression factor applied to per-request `Elapsed time` (`elapsed_sec / service_scale`).
    pub service_scale: f64,
    /// Minimum simulated service duration per turn (ms) to avoid timer noise.
    pub min_service_ms: u64,
    /// Maximum simulated service duration per turn (ms) to bound CI wall-clock time.
    pub max_service_ms: u64,
}

impl Default for BurstReplayConfig {
    fn default() -> Self {
        Self {
            total_concurrency: 10,
            user_pool_slots: 8,
            system_pool_slots: 2,
            elastic_user_slots: 6,
            elastic_system_slots: 2,
            elastic_shared_slots: 2,
            // 1,933s slice replays arrivals in ~0.64s; offered load multiplier = 3000 / 500 = 6.0x.
            arrival_scale: 3_000.0,
            service_scale: 500.0,
            min_service_ms: 1,
            max_service_ms: 60,
        }
    }
}

/// Measured latency, queueing, and starvation metrics comparing an equal-capacity
/// shared pool (`SharedPool(N)`), physically isolated `OriginPools(8+2)`,
/// and reserved+elastic `OriginPools(6+2+2)` on real `HPMLL/BurstGPT` (`v2.0`) traffic.
#[derive(Debug, Clone, Serialize)]
pub struct SchedulerBenchReport {
    pub dataset_name: String,
    pub trace_rows: usize,
    pub foreground_turns: usize,
    pub background_turns: usize,
    pub unique_foreground_sessions: usize,
    pub total_concurrency: usize,
    pub user_pool_slots: usize,
    pub system_pool_slots: usize,
    pub elastic_user_slots: usize,
    pub elastic_system_slots: usize,
    pub elastic_shared_slots: usize,
    pub arrival_scale: f64,
    pub service_scale: f64,
    pub offered_load_multiplier: f64,
    // Fair equal-capacity SharedPool(N) baseline metrics (foreground User + background API)
    pub shared_pool_user_p50_ms: f64,
    pub shared_pool_user_p95_ms: f64,
    pub shared_pool_user_p99_ms: f64,
    pub shared_pool_user_queue_p95_ms: f64,
    pub shared_pool_user_queue_p99_ms: f64,
    pub shared_pool_bg_p95_ms: f64,
    pub shared_pool_bg_p99_ms: f64,
    // Hard-isolated OriginPools(8+2) + SessionLane metrics
    pub isolated_user_p50_ms: f64,
    pub isolated_user_p95_ms: f64,
    pub isolated_user_p99_ms: f64,
    pub isolated_user_queue_p95_ms: f64,
    pub isolated_user_queue_p99_ms: f64,
    pub isolated_user_queue_max_ms: f64,
    pub isolated_bg_p95_ms: f64,
    pub isolated_bg_p99_ms: f64,
    // Elastic OriginPools(6+2+2) + SessionLane metrics
    pub elastic_user_p50_ms: f64,
    pub elastic_user_p95_ms: f64,
    pub elastic_user_p99_ms: f64,
    pub elastic_user_queue_p95_ms: f64,
    pub elastic_user_queue_p99_ms: f64,
    pub elastic_user_queue_max_ms: f64,
    pub elastic_bg_p95_ms: f64,
    pub elastic_bg_p99_ms: f64,
    // Summary deltas & redlines
    pub p95_reduction_pct: f64,
    pub p99_reduction_pct: f64,
    pub queue_p95_reduction_pct: f64,
    pub elastic_user_p95_reduction_pct: f64,
    pub elastic_bg_p95_reduction_vs_isolated_pct: f64,
    pub completion_rate_pct: f64,
    pub starvation_violations: usize,
    pub elastic_completion_rate_pct: f64,
    pub elastic_starvation_violations: usize,
}

#[derive(Debug, Clone)]
struct TraceEvent {
    row_idx: usize,
    offset_sec: f64,
    session_id: String,
    origin: Origin,
    elapsed_sec: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct LatencySample {
    e2e_ms: f64,
    queue_wait_ms: f64,
}

struct DynamicSubmitExecutor {
    submit_times: Arc<Mutex<HashMap<usize, Instant>>>,
    start_waits_ms: Arc<Mutex<HashMap<usize, f64>>>,
    service_ms: Arc<Vec<u64>>,
}

#[async_trait]
impl TurnExecutor for DynamicSubmitExecutor {
    async fn execute(&self, ctx: TurnContext) -> TurnOutcome {
        let row_idx = ctx.text.parse::<usize>().unwrap_or(0);
        let submitted = self
            .submit_times
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&row_idx)
            .copied();
        if let Some(submitted_at) = submitted {
            let wait_ms = submitted_at.elapsed().as_secs_f64() * 1000.0;
            self.start_waits_ms
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(row_idx, wait_ms);
        }
        let delay = Duration::from_millis(self.service_ms.get(row_idx).copied().unwrap_or(1));
        tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => TurnOutcome::Interrupted {
                reason: "cancelled".to_owned(),
                iterations: 0,
                total_usage: TokenUsage::default(),
            },
            () = tokio::time::sleep(delay) => TurnOutcome::Completed {
                final_text: format!("ok:{row_idx}"),
                iterations: 1,
                total_usage: TokenUsage::default(),
            },
        }
    }
}

/// Run the BurstGPT scheduler benchmark from the default dataset path.
///
/// Panics with reproduction instructions if `benchmarks/data/burstgpt_slice.csv`
/// has not been prepared yet.
pub async fn run_scheduler_bench() -> SchedulerBenchReport {
    let path = default_burstgpt_slice_path();
    run_scheduler_bench_from_path(&path, BurstReplayConfig::default()).await.unwrap_or_else(|err| {
        panic!(
            "Failed to load BurstGPT slice at {}: {err}\n\
             Run `python3 benchmarks/scripts/prepare_datasets.py` first to download & slice datasets.",
            path.display()
        )
    })
}

/// Load a BurstGPT v2.0 CSV slice and compare `SharedPool(N)` vs `OriginPools(user + system = N)`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub async fn run_scheduler_bench_from_path(
    csv_path: &Path,
    cfg: BurstReplayConfig,
) -> Result<SchedulerBenchReport, String> {
    assert_eq!(
        cfg.user_pool_slots + cfg.system_pool_slots,
        cfg.total_concurrency,
        "fairness invariant: user_pool_slots + system_pool_slots must equal total_concurrency"
    );
    assert_eq!(
        cfg.elastic_user_slots + cfg.elastic_system_slots + cfg.elastic_shared_slots,
        cfg.total_concurrency,
        "fairness invariant: elastic_user_slots + elastic_system_slots + elastic_shared_slots must equal total_concurrency"
    );

    let raw = std::fs::read_to_string(csv_path)
        .map_err(|err| format!("unable to read {}: {err}", csv_path.display()))?;
    let events = parse_burstgpt_csv(&raw)?;
    if events.is_empty() {
        return Err("BurstGPT CSV slice contains zero valid rows".to_owned());
    }

    let trace_rows = events.len();
    let foreground_turns = events.iter().filter(|e| e.origin.is_user()).count();
    let background_turns = trace_rows - foreground_turns;
    let unique_foreground_sessions = events
        .iter()
        .filter(|e| e.origin.is_user())
        .map(|e| e.session_id.as_str())
        .collect::<HashSet<_>>()
        .len();

    let service_ms: Vec<u64> = events
        .iter()
        .map(|e| scale_service_ms(e.elapsed_sec, cfg))
        .collect();

    let (shared_user, shared_bg, _shared_done) =
        measure_shared_pool_baseline(&events, &service_ms, cfg).await;
    let (iso_user, iso_bg, iso_done) = measure_origin_pools(
        &events,
        &service_ms,
        cfg,
        PoolConfig::hard_isolated(cfg.user_pool_slots, cfg.system_pool_slots),
    )
    .await;
    let (el_user, el_bg, el_done) = measure_origin_pools(
        &events,
        &service_ms,
        cfg,
        PoolConfig::elastic(
            cfg.elastic_user_slots,
            cfg.elastic_system_slots,
            cfg.elastic_shared_slots,
        ),
    )
    .await;

    let mut shared_user_e2e: Vec<f64> = shared_user.iter().map(|s| s.e2e_ms).collect();
    let mut shared_user_q: Vec<f64> = shared_user.iter().map(|s| s.queue_wait_ms).collect();
    let mut shared_bg_e2e: Vec<f64> = shared_bg.iter().map(|s| s.e2e_ms).collect();

    let mut iso_user_e2e: Vec<f64> = iso_user.iter().map(|s| s.e2e_ms).collect();
    let mut iso_user_q: Vec<f64> = iso_user.iter().map(|s| s.queue_wait_ms).collect();
    let mut iso_bg_e2e: Vec<f64> = iso_bg.iter().map(|s| s.e2e_ms).collect();

    let mut el_user_e2e: Vec<f64> = el_user.iter().map(|s| s.e2e_ms).collect();
    let mut el_user_q: Vec<f64> = el_user.iter().map(|s| s.queue_wait_ms).collect();
    let mut el_bg_e2e: Vec<f64> = el_bg.iter().map(|s| s.e2e_ms).collect();

    let shared_pool_user_p50_ms = percentile(&mut shared_user_e2e, 0.50);
    let shared_pool_user_p95_ms = percentile(&mut shared_user_e2e, 0.95);
    let shared_pool_user_p99_ms = percentile(&mut shared_user_e2e, 0.99);
    let shared_pool_user_queue_p95_ms = percentile(&mut shared_user_q, 0.95);
    let shared_pool_user_queue_p99_ms = percentile(&mut shared_user_q, 0.99);
    let shared_pool_bg_p95_ms = percentile(&mut shared_bg_e2e, 0.95);
    let shared_pool_bg_p99_ms = percentile(&mut shared_bg_e2e, 0.99);

    let isolated_user_p50_ms = percentile(&mut iso_user_e2e, 0.50);
    let isolated_user_p95_ms = percentile(&mut iso_user_e2e, 0.95);
    let isolated_user_p99_ms = percentile(&mut iso_user_e2e, 0.99);
    let isolated_user_queue_p95_ms = percentile(&mut iso_user_q, 0.95);
    let isolated_user_queue_p99_ms = percentile(&mut iso_user_q, 0.99);
    let isolated_user_queue_max_ms = iso_user_q.iter().copied().fold(0.0_f64, f64::max);
    let isolated_bg_p95_ms = percentile(&mut iso_bg_e2e, 0.95);
    let isolated_bg_p99_ms = percentile(&mut iso_bg_e2e, 0.99);

    let elastic_user_p50_ms = percentile(&mut el_user_e2e, 0.50);
    let elastic_user_p95_ms = percentile(&mut el_user_e2e, 0.95);
    let elastic_user_p99_ms = percentile(&mut el_user_e2e, 0.99);
    let elastic_user_queue_p95_ms = percentile(&mut el_user_q, 0.95);
    let elastic_user_queue_p99_ms = percentile(&mut el_user_q, 0.99);
    let elastic_user_queue_max_ms = el_user_q.iter().copied().fold(0.0_f64, f64::max);
    let elastic_bg_p95_ms = percentile(&mut el_bg_e2e, 0.95);
    let elastic_bg_p99_ms = percentile(&mut el_bg_e2e, 0.99);

    // Non-circular starvation criterion: a foreground turn is starved if its queue wait
    // exceeds 4x the maximum single-turn service cap (indicating prolonged blocking behind
    // background backlog rather than normal same-session serialization).
    let starvation_threshold_ms = (cfg.max_service_ms * 4) as f64;
    let starvation_violations = iso_user
        .iter()
        .filter(|s| s.queue_wait_ms > starvation_threshold_ms)
        .count();
    let elastic_starvation_violations = el_user
        .iter()
        .filter(|s| s.queue_wait_ms > starvation_threshold_ms)
        .count();

    let completion_rate_pct = (iso_done as f64 / trace_rows as f64) * 100.0;
    let elastic_completion_rate_pct = (el_done as f64 / trace_rows as f64) * 100.0;
    let p95_reduction_pct = reduction_pct(shared_pool_user_p95_ms, isolated_user_p95_ms);
    let p99_reduction_pct = reduction_pct(shared_pool_user_p99_ms, isolated_user_p99_ms);
    let queue_p95_reduction_pct =
        reduction_pct(shared_pool_user_queue_p95_ms, isolated_user_queue_p95_ms);
    let elastic_user_p95_reduction_pct =
        reduction_pct(shared_pool_user_p95_ms, elastic_user_p95_ms);
    let elastic_bg_p95_reduction_vs_isolated_pct =
        reduction_pct(isolated_bg_p95_ms, elastic_bg_p95_ms);

    Ok(SchedulerBenchReport {
        dataset_name: "HPMLL/BurstGPT v2.0 (BurstGPT_without_fails_3.csv slice)".to_owned(),
        trace_rows,
        foreground_turns,
        background_turns,
        unique_foreground_sessions,
        total_concurrency: cfg.total_concurrency,
        user_pool_slots: cfg.user_pool_slots,
        system_pool_slots: cfg.system_pool_slots,
        elastic_user_slots: cfg.elastic_user_slots,
        elastic_system_slots: cfg.elastic_system_slots,
        elastic_shared_slots: cfg.elastic_shared_slots,
        arrival_scale: cfg.arrival_scale,
        service_scale: cfg.service_scale,
        offered_load_multiplier: cfg.arrival_scale / cfg.service_scale,
        shared_pool_user_p50_ms,
        shared_pool_user_p95_ms,
        shared_pool_user_p99_ms,
        shared_pool_user_queue_p95_ms,
        shared_pool_user_queue_p99_ms,
        shared_pool_bg_p95_ms,
        shared_pool_bg_p99_ms,
        isolated_user_p50_ms,
        isolated_user_p95_ms,
        isolated_user_p99_ms,
        isolated_user_queue_p95_ms,
        isolated_user_queue_p99_ms,
        isolated_user_queue_max_ms,
        isolated_bg_p95_ms,
        isolated_bg_p99_ms,
        elastic_user_p50_ms,
        elastic_user_p95_ms,
        elastic_user_p99_ms,
        elastic_user_queue_p95_ms,
        elastic_user_queue_p99_ms,
        elastic_user_queue_max_ms,
        elastic_bg_p95_ms,
        elastic_bg_p99_ms,
        p95_reduction_pct,
        p99_reduction_pct,
        queue_p95_reduction_pct,
        elastic_user_p95_reduction_pct,
        elastic_bg_p95_reduction_vs_isolated_pct,
        completion_rate_pct,
        starvation_violations,
        elastic_completion_rate_pct,
        elastic_starvation_violations,
    })
}

/// Fair baseline: equal total concurrency (`SharedPool(N)`) + per-session FIFO serialization,
/// without foreground/background pool isolation.
async fn measure_shared_pool_baseline(
    events: &[TraceEvent],
    service_ms: &[u64],
    cfg: BurstReplayConfig,
) -> (Vec<LatencySample>, Vec<LatencySample>, usize) {
    let shared_sem = Arc::new(Semaphore::new(cfg.total_concurrency));
    let mut session_locks: HashMap<String, Arc<AsyncMutex<()>>> = HashMap::new();
    for ev in events {
        session_locks
            .entry(ev.session_id.clone())
            .or_insert_with(|| Arc::new(AsyncMutex::new(())));
    }

    let user_samples = Arc::new(Mutex::new(Vec::new()));
    let bg_samples = Arc::new(Mutex::new(Vec::new()));
    let completed = Arc::new(AtomicUsize::new(0));
    let mut tasks = Vec::with_capacity(events.len());

    let replay_start = Instant::now();
    for ev in events {
        let target_offset = Duration::from_secs_f64(ev.offset_sec / cfg.arrival_scale);
        if let Some(wait) = target_offset.checked_sub(replay_start.elapsed())
            && !wait.is_zero()
        {
            tokio::time::sleep(wait).await;
        }

        let submitted_at = Instant::now();
        let lane_lock = Arc::clone(&session_locks[&ev.session_id]);
        let sem = Arc::clone(&shared_sem);
        let delay = Duration::from_millis(service_ms[ev.row_idx]);
        let is_user = ev.origin.is_user();
        let sink = if is_user {
            Arc::clone(&user_samples)
        } else {
            Arc::clone(&bg_samples)
        };
        let done = Arc::clone(&completed);

        tasks.push(tokio::spawn(async move {
            // Same acquisition order as `SessionLane`: serialize within session, then acquire pool permit.
            let _lane_guard = lane_lock.lock().await;
            let _permit = sem.acquire_owned().await.expect("shared semaphore open");
            let queue_wait_ms = submitted_at.elapsed().as_secs_f64() * 1000.0;
            tokio::time::sleep(delay).await;
            let e2e_ms = submitted_at.elapsed().as_secs_f64() * 1000.0;
            done.fetch_add(1, Ordering::Relaxed);
            sink.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(LatencySample {
                    e2e_ms,
                    queue_wait_ms,
                });
        }));
    }

    for task in tasks {
        let _ = task.await;
    }

    let u = user_samples
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let b = bg_samples
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    (u, b, completed.load(Ordering::Relaxed))
}

/// Experiment: real `SpineScheduler` with [`OriginPools`] (`hard_isolated` or `elastic`) + `SessionLane`.
async fn measure_origin_pools(
    events: &[TraceEvent],
    service_ms: &[u64],
    cfg: BurstReplayConfig,
    pools: PoolConfig,
) -> (Vec<LatencySample>, Vec<LatencySample>, usize) {
    let start_waits_ms = Arc::new(Mutex::new(HashMap::with_capacity(events.len())));
    let submit_times_cell = Arc::new(Mutex::new(HashMap::with_capacity(events.len())));

    let scheduler = SpineScheduler::new(
        Arc::new(DynamicSubmitExecutor {
            submit_times: Arc::clone(&submit_times_cell),
            start_waits_ms: Arc::clone(&start_waits_ms),
            service_ms: Arc::new(service_ms.to_vec()),
        }),
        SchedulerConfig {
            pools,
            lane_idle_ttl: Duration::from_secs(30),
            shutdown_grace: Duration::from_secs(5),
        },
    );

    let user_samples = Arc::new(Mutex::new(Vec::new()));
    let bg_samples = Arc::new(Mutex::new(Vec::new()));
    let completed = Arc::new(AtomicUsize::new(0));
    let mut awaiters = Vec::with_capacity(events.len());

    let replay_start = Instant::now();
    for ev in events {
        let target_offset = Duration::from_secs_f64(ev.offset_sec / cfg.arrival_scale);
        if let Some(wait) = target_offset.checked_sub(replay_start.elapsed())
            && !wait.is_zero()
        {
            tokio::time::sleep(wait).await;
        }

        let submitted_at = Instant::now();
        submit_times_cell
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ev.row_idx, submitted_at);

        let req = match ev.origin {
            Origin::User => TurnRequest::user(ev.session_id.clone(), ev.row_idx.to_string()),
            Origin::Cron | Origin::Subagent => {
                TurnRequest::cron(ev.session_id.clone(), ev.row_idx.to_string())
            }
        };
        let handle = scheduler.submit(req).expect("submit burstgpt turn");

        let sink = if ev.origin.is_user() {
            Arc::clone(&user_samples)
        } else {
            Arc::clone(&bg_samples)
        };
        let done = Arc::clone(&completed);
        let waits = Arc::clone(&start_waits_ms);
        let row_idx = ev.row_idx;

        awaiters.push(tokio::spawn(async move {
            if let Ok(TurnReceipt::Executed {
                outcome: TurnOutcome::Completed { .. },
                ..
            }) = handle.wait().await
            {
                done.fetch_add(1, Ordering::Relaxed);
            }
            let e2e_ms = submitted_at.elapsed().as_secs_f64() * 1000.0;
            let queue_wait_ms = waits
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&row_idx)
                .copied()
                .unwrap_or(0.0);
            sink.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(LatencySample {
                    e2e_ms,
                    queue_wait_ms,
                });
        }));
    }

    for task in awaiters {
        let _ = task.await;
    }
    scheduler.shutdown(None).await;

    let u = user_samples
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let b = bg_samples
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    (u, b, completed.load(Ordering::Relaxed))
}

fn parse_burstgpt_csv(raw: &str) -> Result<Vec<TraceEvent>, String> {
    let mut lines = raw.lines();
    let header = lines
        .next()
        .ok_or_else(|| "empty BurstGPT CSV file".to_owned())?
        .trim_end_matches('\r');
    let expected_header = "Timestamp,Session ID,Elapsed time,Model,Request tokens,Response tokens,Total tokens,Log Type";
    if header != expected_header {
        return Err(format!(
            "unexpected BurstGPT CSV header: got `{header}`, expected `{expected_header}`"
        ));
    }

    let mut events = Vec::new();
    let mut first_ts: Option<f64> = None;

    for (idx, line) in lines.enumerate() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() != 8 {
            return Err(format!(
                "malformed BurstGPT CSV row {}: expected 8 columns, got {}",
                idx + 2,
                cols.len()
            ));
        }

        let ts: f64 = cols[0]
            .parse()
            .map_err(|e| format!("invalid Timestamp at row {}: {e}", idx + 2))?;
        let base_ts = *first_ts.get_or_insert(ts);
        let offset_sec = (ts - base_ts).max(0.0);

        let raw_elapsed: f64 = cols[2]
            .parse()
            .map_err(|e| format!("invalid Elapsed time at row {}: {e}", idx + 2))?;
        // BurstGPT rounds sub-second durations to integer `0`; floor to 0.5s.
        let elapsed_sec = if raw_elapsed <= 0.0 { 0.5 } else { raw_elapsed };

        let origin = match cols[7].trim() {
            "Conversation log" => Origin::User,
            "API log" => Origin::Cron,
            other => {
                return Err(format!("unexpected Log Type `{other}` at row {}", idx + 2));
            }
        };

        let raw_sid = cols[1].trim();
        let session_id = if raw_sid.is_empty() {
            // BurstGPT stateless API calls leave Session ID empty; each API job gets its own lane.
            format!("api-job-{idx}")
        } else {
            raw_sid.to_owned()
        };

        events.push(TraceEvent {
            row_idx: events.len(),
            offset_sec,
            session_id,
            origin,
            elapsed_sec,
        });
    }

    Ok(events)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn scale_service_ms(elapsed_sec: f64, cfg: BurstReplayConfig) -> u64 {
    let raw_ms = ((elapsed_sec / cfg.service_scale) * 1000.0).round();
    let clamped = raw_ms.max(0.0) as u64;
    clamped.clamp(cfg.min_service_ms, cfg.max_service_ms)
}

fn reduction_pct(baseline: f64, ours: f64) -> f64 {
    if baseline > 0.0 {
        ((baseline - ours) / baseline) * 100.0
    } else {
        0.0
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn percentile(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let idx = ((samples.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    samples[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_burstgpt_v2_8_column_csv_and_assigns_stateless_api_lanes() {
        let sample = "\
Timestamp,Session ID,Elapsed time,Model,Request tokens,Response tokens,Total tokens,Log Type
100.0,sess-uuid-1,4,GPT-4,500,200,700,Conversation log
101.0,,0,ChatGPT,120,40,160,API log
102.0,sess-uuid-1,12,GPT-4,800,300,1100,Conversation log
";
        let events = parse_burstgpt_csv(sample).expect("parse sample");
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].origin, Origin::User);
        assert_eq!(events[0].session_id, "sess-uuid-1");
        assert!((events[0].offset_sec - 0.0).abs() < f64::EPSILON);
        assert!((events[0].elapsed_sec - 4.0).abs() < f64::EPSILON);

        assert_eq!(events[1].origin, Origin::Cron);
        assert_eq!(events[1].session_id, "api-job-1");
        assert!((events[1].elapsed_sec - 0.5).abs() < f64::EPSILON);

        assert_eq!(events[2].origin, Origin::User);
        assert_eq!(events[2].session_id, "sess-uuid-1");
        assert!((events[2].offset_sec - 2.0).abs() < f64::EPSILON);
    }
}
