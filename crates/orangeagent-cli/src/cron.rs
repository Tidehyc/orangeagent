use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use orangeagent_spine::{ProcessFileLock, SpineError};
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::daemon::CliDaemonBackend;

/// Single scheduled task definition loaded from `cron.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronJobSpec {
    pub id: String,
    pub schedule: String,
    pub session_id: String,
    pub prompt: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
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

struct CompiledCronJob {
    spec: CronJobSpec,
    schedule: CronSchedule,
}

/// Lightweight multi-process-safe cron scheduler backed by [`ProcessFileLock`].
pub struct CronScheduler {
    jobs: Vec<CompiledCronJob>,
    lock_dir: PathBuf,
}

impl CronScheduler {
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
            jobs,
            lock_dir: lock_dir.into(),
        }))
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

    /// Spawn the background ticker loop until `cancel` is triggered.
    pub fn spawn(
        self,
        backend: Arc<CliDaemonBackend>,
        cancel: CancellationToken,
    ) -> JoinHandle<()> {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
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

                        for job in &self.jobs {
                            let should_fire = match &job.schedule {
                                CronSchedule::Every(dur) => last_every
                                    .get(&job.spec.id)
                                    .is_none_or(|prev| now_instant.duration_since(*prev) >= *dur),
                                CronSchedule::FiveField { .. } => {
                                    last_minute.get(&job.spec.id).copied() != Some(minute_bucket)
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
}
