use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use orangeagent_spine::{ProcessFileLock, SpineError};
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::daemon::CliDaemonBackend;

/// Default maximum lifetime for runtime-scheduled crons (7 days).
pub const CRON_MAX_LIFETIME_SECS: u64 = 7 * 24 * 3600;
/// Maximum deterministic anti-thundering-herd jitter window in seconds.
pub const CRON_MAX_JITTER_SECS: u64 = 30;

/// Single scheduled task definition loaded from `cron.json` or registered at runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronJobSpec {
    pub id: String,
    pub schedule: String,
    pub session_id: String,
    pub prompt: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub created_at_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_secs: Option<u64>,
}

/// Compute a deterministic anti-thundering-herd jitter offset in `[0, max_jitter_secs)`
/// from `job_id` using FNV-1a 64-bit hashing.
pub fn deterministic_jitter_secs(job_id: &str, max_jitter_secs: u64) -> u64 {
    if max_jitter_secs <= 1 {
        return 0;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in job_id.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash % max_jitter_secs
}

fn default_true() -> bool {
    true
}

/// Top-level JSON configuration file for `orangeagent serve` cron jobs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronConfigFile {
    #[serde(default)]
    pub jobs: Vec<CronJobSpec>,
}

/// Parsed cron trigger schedule (`@every <N><s|m|h>` or standard 5-field UTC cron).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CronSchedule {
    Every(Duration),
    FiveField {
        minute: BTreeSet<u32>,
        hour: BTreeSet<u32>,
        dom: BTreeSet<u32>,
        month: BTreeSet<u32>,
        dow: BTreeSet<u32>,
    },
}

impl CronSchedule {
    /// Parse either `@every <N>s|m|h` or a 5-field cron expression (`min hour dom mon dow`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("@every ") {
            let spec = rest.trim();
            if spec.len() < 2 {
                return Err(format!("invalid @every duration `{raw}`"));
            }
            let (num_str, unit) = spec.split_at(spec.len() - 1);
            let count: u64 = num_str
                .parse()
                .map_err(|_| format!("invalid @every number in `{raw}`"))?;
            if count == 0 {
                return Err("@every duration must be >= 1s".to_owned());
            }
            let secs = match unit {
                "s" => count,
                "m" => count.saturating_mul(60),
                "h" => count.saturating_mul(3600),
                _ => return Err(format!("unsupported @every unit `{unit}` in `{raw}`")),
            };
            return Ok(Self::Every(Duration::from_secs(secs)));
        }

        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(format!(
                "cron expression `{raw}` must have 5 fields or `@every <N><s|m|h>`"
            ));
        }

        Ok(Self::FiveField {
            minute: parse_cron_field(fields[0], 0, 59)?,
            hour: parse_cron_field(fields[1], 0, 23)?,
            dom: parse_cron_field(fields[2], 1, 31)?,
            month: parse_cron_field(fields[3], 1, 12)?,
            dow: parse_cron_field(fields[4], 0, 6)?,
        })
    }

    /// Check whether a 5-field schedule matches the UTC timestamp `unix_secs`.
    pub fn matches_unix_secs(&self, unix_secs: u64) -> bool {
        let Self::FiveField {
            minute,
            hour,
            dom,
            month,
            dow,
        } = self
        else {
            return false;
        };

        let (m_val, h_val, day_of_month, mon_val, weekday) = utc_fields_from_unix(unix_secs);
        minute.contains(&m_val)
            && hour.contains(&h_val)
            && dom.contains(&day_of_month)
            && month.contains(&mon_val)
            && dow.contains(&weekday)
    }
}

fn parse_cron_field(field: &str, min: u32, max: u32) -> Result<BTreeSet<u32>, String> {
    let mut set = BTreeSet::new();
    for part in field.split(',') {
        let (range_part, step) = if let Some((lhs, rhs)) = part.split_once('/') {
            let s: u32 = rhs
                .parse()
                .map_err(|_| format!("invalid cron step `{rhs}`"))?;
            if s == 0 {
                return Err("cron step must be > 0".to_owned());
            }
            (lhs, s)
        } else {
            (part, 1)
        };

        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let lo: u32 = a
                .parse()
                .map_err(|_| format!("invalid cron range start `{a}`"))?;
            let hi: u32 = b
                .parse()
                .map_err(|_| format!("invalid cron range end `{b}`"))?;
            if lo < min || hi > max || lo > hi {
                return Err(format!(
                    "cron range `{range_part}` out of bounds {min}..={max}"
                ));
            }
            (lo, hi)
        } else {
            let val: u32 = range_part
                .parse()
                .map_err(|_| format!("invalid cron value `{range_part}`"))?;
            if val < min || val > max {
                return Err(format!("cron value `{val}` out of bounds {min}..={max}"));
            }
            (val, val)
        };

        let mut cur = start;
        while cur <= end {
            set.insert(cur);
            cur = cur.saturating_add(step);
        }
    }
    Ok(set)
}

/// Convert UNIX epoch seconds to UTC `(minute, hour, day_of_month, month, day_of_week)`.
fn utc_fields_from_unix(unix_secs: u64) -> (u32, u32, u32, u32, u32) {
    let days = i64::try_from(unix_secs / 86_400).unwrap_or(0);
    let secs_of_day = u32::try_from(unix_secs % 86_400).unwrap_or(0);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    // 1970-01-01 was Thursday (4).
    let dow = u32::try_from((days + 4).rem_euclid(7)).unwrap_or(0);

    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = u64::try_from(z - era * 146_097).unwrap_or(0);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dom = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let month = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);

    (minute, hour, dom, month, dow)
}

/// Result of attempting to fire a single [`CronJobSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CronTriggerOutcome {
    Executed,
    SkippedLocked,
    Failed(String),
}

#[derive(Clone)]
struct CompiledCronJob {
    spec: CronJobSpec,
    schedule: CronSchedule,
}

/// Lightweight multi-process-safe cron scheduler backed by [`ProcessFileLock`] and
/// runtime job management (`schedule_cron` / `list_crons` / `cancel_cron`).
#[derive(Clone)]
pub struct CronScheduler {
    jobs: Arc<StdMutex<Vec<CompiledCronJob>>>,
    lock_dir: PathBuf,
}

impl CronScheduler {
    /// Create an empty runtime-capable cron scheduler.
    pub fn new(lock_dir: impl Into<PathBuf>) -> Self {
        Self {
            jobs: Arc::new(StdMutex::new(Vec::new())),
            lock_dir: lock_dir.into(),
        }
    }

    /// Load cron jobs from `config_path` if it exists; returns `Ok(None)` when absent.
    pub fn load_optional(
        config_path: &Path,
        lock_dir: impl Into<PathBuf>,
    ) -> Result<Option<Self>, String> {
        if !config_path.exists() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(config_path).map_err(|err| {
            format!(
                "failed to read cron config `{}`: {err}",
                config_path.display()
            )
        })?;
        let parsed: CronConfigFile = serde_json::from_str(&raw).map_err(|err| {
            format!(
                "invalid cron config JSON `{}`: {err}",
                config_path.display()
            )
        })?;
        let mut jobs = Vec::new();
        for spec in parsed.jobs {
            if !spec.enabled {
                continue;
            }
            let schedule = CronSchedule::parse(&spec.schedule)?;
            jobs.push(CompiledCronJob { spec, schedule });
        }
        Ok(Some(Self {
            jobs: Arc::new(StdMutex::new(jobs)),
            lock_dir: lock_dir.into(),
        }))
    }

    /// Register or replace a cron job at runtime with automatic 7-day expiry.
    pub fn schedule_cron(
        &self,
        id: impl Into<String>,
        session_id: impl Into<String>,
        schedule_expr: impl Into<String>,
        prompt: impl Into<String>,
        now_secs: u64,
    ) -> Result<CronJobSpec, String> {
        let id = id.into();
        let schedule_str = schedule_expr.into();
        let schedule = CronSchedule::parse(&schedule_str)?;
        let spec = CronJobSpec {
            id: id.clone(),
            schedule: schedule_str,
            session_id: session_id.into(),
            prompt: prompt.into(),
            enabled: true,
            created_at_secs: now_secs,
            expires_at_secs: Some(now_secs.saturating_add(CRON_MAX_LIFETIME_SECS)),
        };
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|j| j.spec.id != id);
        guard.push(CompiledCronJob {
            spec: spec.clone(),
            schedule,
        });
        Ok(spec)
    }

    /// List active (non-expired) cron jobs, pruning any past their 7-day expiry.
    pub fn list_crons(&self, now_secs: u64) -> Vec<CronJobSpec> {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|j| j.spec.expires_at_secs.is_none_or(|exp| now_secs < exp));
        guard.iter().map(|j| j.spec.clone()).collect()
    }

    /// Cancel a scheduled cron job by `id`. Returns `true` if a job was removed.
    pub fn cancel_cron(&self, id: &str) -> bool {
        let mut guard = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = guard.len();
        guard.retain(|j| j.spec.id != id);
        guard.len() < before
    }

    /// Acquire a non-blocking `flock` lock for `job` and run `runner` while holding the lease.
    pub async fn try_run_job<F, Fut>(
        job: &CronJobSpec,
        lock_dir: &Path,
        runner: F,
    ) -> CronTriggerOutcome
    where
        F: FnOnce(String, String) -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        let lock_path = lock_dir.join(format!("cron-{}.lock", sanitize_id(&job.id)));
        let lease = match ProcessFileLock::try_acquire(&lock_path, format!("cron:{}", job.id)) {
            Ok(lease) => lease,
            Err(SpineError::LockContended { .. }) => return CronTriggerOutcome::SkippedLocked,
            Err(err) => return CronTriggerOutcome::Failed(err.to_string()),
        };

        let outcome = match runner(job.session_id.clone(), job.prompt.clone()).await {
            Ok(()) => CronTriggerOutcome::Executed,
            Err(err) => CronTriggerOutcome::Failed(err),
        };
        drop(lease);
        outcome
    }

    /// Create an empty scheduler backed by `lock_dir` (and optional persistence path).
    pub fn empty(lock_dir: impl Into<PathBuf>) -> Self {
        Self {
            jobs: Arc::new(StdMutex::new(Vec::new())),
            lock_dir: lock_dir.into(),
        }
    }

    /// Load `config_path` if it exists, or return an empty scheduler so runtime
    /// `schedule_cron` calls can register jobs dynamically.
    pub fn load_or_empty(config_path: &Path, lock_dir: impl Into<PathBuf>) -> Result<Self, String> {
        let lock_dir = lock_dir.into();
        match Self::load_optional(config_path, &lock_dir)? {
            Some(sched) => Ok(sched),
            None => Ok(Self::empty(lock_dir)),
        }
    }

    /// Spawn the background ticker loop until `cancel` is triggered.
    pub fn spawn(
        self,
        backend: Arc<CliDaemonBackend>,
        cancel: CancellationToken,
    ) -> JoinHandle<()> {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let started_at = Instant::now();
            let mut last_every: HashMap<String, Instant> = HashMap::new();
            let mut last_minute: HashMap<String, u64> = HashMap::new();

            loop {
                tokio::select! {
                    () = cancel.cancelled() => break,
                    _ = interval.tick() => {
                        let now_instant = Instant::now();
                        let unix_secs = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map_or(0, |d| d.as_secs());
                        let minute_bucket = unix_secs / 60;

                        let snapshot: Vec<CompiledCronJob> = {
                            let mut guard = self
                                .jobs
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.retain(|j| {
                                j.spec
                                    .expires_at_secs
                                    .is_none_or(|exp| unix_secs < exp)
                            });
                            guard.clone()
                        };

                        for job in &snapshot {
                            let jitter =
                                deterministic_jitter_secs(&job.spec.id, CRON_MAX_JITTER_SECS);
                            let should_fire = match &job.schedule {
                                CronSchedule::Every(dur) => match last_every.get(&job.spec.id) {
                                    // Apply deterministic initial phase jitter once, then fire at exact `*dur`.
                                    None => {
                                        let initial_phase =
                                            Duration::from_secs(jitter % (*dur).as_secs().max(1));
                                        now_instant.duration_since(started_at) >= initial_phase
                                    }
                                    Some(prev) => now_instant.duration_since(*prev) >= *dur,
                                },
                                CronSchedule::FiveField { .. } => {
                                    (unix_secs % 60) >= jitter
                                        && last_minute.get(&job.spec.id).copied()
                                            != Some(minute_bucket)
                                        && job.schedule.matches_unix_secs(unix_secs)
                                }
                            };

                            if !should_fire {
                                continue;
                            }

                            match &job.schedule {
                                CronSchedule::Every(_) => {
                                    last_every.insert(job.spec.id.clone(), now_instant);
                                }
                                CronSchedule::FiveField { .. } => {
                                    last_minute.insert(job.spec.id.clone(), minute_bucket);
                                }
                            }

                            let spec = job.spec.clone();
                            let lock_dir = self.lock_dir.clone();
                            let backend_clone = Arc::clone(&backend);
                            tokio::spawn(async move {
                                let res = Self::try_run_job(
                                    &spec,
                                    &lock_dir,
                                    |session_id, prompt| async move {
                                        backend_clone.submit_cron_turn(&session_id, &prompt).await
                                    },
                                )
                                .await;
                                if let CronTriggerOutcome::Failed(err) = res {
                                    eprintln!("cron job `{}` failed: {err}", spec.id);
                                }
                            });
                        }
                    }
                }
            }
        })
    }
}

fn sanitize_id(raw: &str) -> String {
    raw.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Register runtime cron management tools (`schedule_cron`, `list_crons`, `cancel_cron`).
pub fn register_cron_tools(
    registry: &mut orangeagent_core::ToolRegistry,
    scheduler: CronScheduler,
    default_session_id: impl Into<String>,
) {
    let default_session_id = default_session_id.into();
    registry.register(Arc::new(ScheduleCronTool {
        scheduler: scheduler.clone(),
        default_session_id,
    }));
    registry.register(Arc::new(ListCronsTool {
        scheduler: scheduler.clone(),
    }));
    registry.register(Arc::new(CancelCronTool { scheduler }));
}

struct ScheduleCronTool {
    scheduler: CronScheduler,
    default_session_id: String,
}

#[derive(Debug, Deserialize)]
struct ScheduleCronArgs {
    id: String,
    schedule: String,
    prompt: String,
    #[serde(default)]
    session_id: Option<String>,
}

#[async_trait::async_trait]
impl orangeagent_core::Tool for ScheduleCronTool {
    fn name(&self) -> &str {
        "schedule_cron"
    }

    fn description(&self) -> &str {
        "Schedule or replace a recurring cron job (5-field cron or `@every <N>s|m|h`) with automatic 7-day expiry."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Unique identifier for this cron job." },
                "schedule": { "type": "string", "description": "Cron expression (e.g. `*/5 * * * *` or `@every 60s`)." },
                "prompt": { "type": "string", "description": "Prompt delivered when the cron triggers." },
                "session_id": { "type": "string", "description": "Optional target session ID (defaults to current session)." }
            },
            "required": ["id", "schedule", "prompt"]
        })
    }

    fn concurrency_mode(&self) -> orangeagent_core::ConcurrencyMode {
        orangeagent_core::ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        _ctx: &orangeagent_core::ToolContext,
    ) -> orangeagent_core::ToolOutput {
        let parsed: ScheduleCronArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return orangeagent_core::ToolOutput::error(format!("invalid args: {err}")),
        };
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let session_id = parsed
            .session_id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| self.default_session_id.clone());
        match self.scheduler.schedule_cron(
            parsed.id,
            session_id,
            parsed.schedule,
            parsed.prompt,
            now_secs,
        ) {
            Ok(spec) => orangeagent_core::ToolOutput::ok(
                serde_json::to_string(&spec).unwrap_or_else(|_| "scheduled".to_owned()),
            ),
            Err(err) => orangeagent_core::ToolOutput::error(err),
        }
    }
}

struct ListCronsTool {
    scheduler: CronScheduler,
}

#[async_trait::async_trait]
impl orangeagent_core::Tool for ListCronsTool {
    fn name(&self) -> &str {
        "list_crons"
    }

    fn description(&self) -> &str {
        "List active (non-expired) scheduled cron jobs."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }

    fn concurrency_mode(&self) -> orangeagent_core::ConcurrencyMode {
        orangeagent_core::ConcurrencyMode::ReadOnlyParallel
    }

    async fn execute(
        &self,
        _args: serde_json::Value,
        _ctx: &orangeagent_core::ToolContext,
    ) -> orangeagent_core::ToolOutput {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let jobs = self.scheduler.list_crons(now_secs);
        orangeagent_core::ToolOutput::ok(
            serde_json::to_string(&jobs).unwrap_or_else(|_| "[]".to_owned()),
        )
    }
}

struct CancelCronTool {
    scheduler: CronScheduler,
}

#[derive(Debug, Deserialize)]
struct CancelCronArgs {
    id: String,
}

#[async_trait::async_trait]
impl orangeagent_core::Tool for CancelCronTool {
    fn name(&self) -> &str {
        "cancel_cron"
    }

    fn description(&self) -> &str {
        "Cancel an active scheduled cron job by its `id`."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Cron job ID to cancel." }
            },
            "required": ["id"]
        })
    }

    fn concurrency_mode(&self) -> orangeagent_core::ConcurrencyMode {
        orangeagent_core::ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        _ctx: &orangeagent_core::ToolContext,
    ) -> orangeagent_core::ToolOutput {
        let parsed: CancelCronArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return orangeagent_core::ToolOutput::error(format!("invalid args: {err}")),
        };
        let removed = self.scheduler.cancel_cron(&parsed.id);
        orangeagent_core::ToolOutput::ok(
            serde_json::json!({ "id": parsed.id, "cancelled": removed }).to_string(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::sync::Notify;

    use super::*;

    #[test]
    fn cron_schedule_parses_every_and_five_field_expressions() {
        assert_eq!(
            CronSchedule::parse("@every 30s").expect("every 30s"),
            CronSchedule::Every(Duration::from_secs(30))
        );
        assert_eq!(
            CronSchedule::parse("@every 5m").expect("every 5m"),
            CronSchedule::Every(Duration::from_secs(300))
        );

        let sched = CronSchedule::parse("*/15 9-17 * * 1-5").expect("five field");
        // 2026-12-02T09:15:00Z is a Wednesday (dow=3).
        let wed_0915 = 1_796_202_900_u64;
        assert!(sched.matches_unix_secs(wed_0915));
        assert!(!sched.matches_unix_secs(wed_0915 + 60));
    }

    #[tokio::test]
    async fn cron_flock_prevents_concurrent_reentry_across_schedulers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lock_dir = dir.path().join("locks");
        let job = CronJobSpec {
            id: "nightly-audit".to_owned(),
            schedule: "@every 10s".to_owned(),
            session_id: "cron-audit".to_owned(),
            prompt: "run audit".to_owned(),
            enabled: true,
            created_at_secs: 0,
            expires_at_secs: None,
        };

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let runs = Arc::new(AtomicUsize::new(0));

        let job_first = job.clone();
        let lock_first = lock_dir.clone();
        let entered_first = Arc::clone(&entered);
        let release_first = Arc::clone(&release);
        let runs_first = Arc::clone(&runs);

        let first = tokio::spawn(async move {
            CronScheduler::try_run_job(&job_first, &lock_first, |_, _| async move {
                runs_first.fetch_add(1, Ordering::SeqCst);
                entered_first.notify_one();
                release_first.notified().await;
                Ok(())
            })
            .await
        });

        entered.notified().await;

        let runs_second = Arc::clone(&runs);
        let second = CronScheduler::try_run_job(&job, &lock_dir, |_, _| async move {
            runs_second.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .await;
        assert_eq!(second, CronTriggerOutcome::SkippedLocked);

        release.notify_one();
        assert_eq!(
            first.await.expect("first join"),
            CronTriggerOutcome::Executed
        );
        assert_eq!(runs.load(Ordering::SeqCst), 1);

        let runs_third = Arc::clone(&runs);
        let third = CronScheduler::try_run_job(&job, &lock_dir, |_, _| async move {
            runs_third.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .await;
        assert_eq!(third, CronTriggerOutcome::Executed);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn runtime_cron_schedule_list_cancel_jitter_and_seven_day_expiry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let scheduler = CronScheduler::new(dir.path());
        let t0 = 1_700_000_000;

        let spec = scheduler
            .schedule_cron("job-a", "sess-1", "@every 60s", "check status", t0)
            .expect("schedule");
        assert_eq!(spec.expires_at_secs, Some(t0 + CRON_MAX_LIFETIME_SECS));
        assert_eq!(scheduler.list_crons(t0 + 100).len(), 1);

        // Deterministic jitter
        let j1 = deterministic_jitter_secs("job-a", CRON_MAX_JITTER_SECS);
        let j2 = deterministic_jitter_secs("job-a", CRON_MAX_JITTER_SECS);
        assert_eq!(j1, j2);
        assert!(j1 < CRON_MAX_JITTER_SECS);

        // Cancel removes job
        assert!(scheduler.cancel_cron("job-a"));
        assert!(!scheduler.cancel_cron("job-a"));
        assert_eq!(scheduler.list_crons(t0 + 100).len(), 0);

        // 7-day auto-expiry prunes expired jobs
        scheduler
            .schedule_cron("job-b", "sess-1", "*/5 * * * *", "nightly", t0)
            .expect("schedule b");
        assert_eq!(
            scheduler.list_crons(t0 + CRON_MAX_LIFETIME_SECS - 1).len(),
            1
        );
        assert_eq!(
            scheduler.list_crons(t0 + CRON_MAX_LIFETIME_SECS).len(),
            0,
            "cron must auto-expire after 7 days"
        );
    }
}
