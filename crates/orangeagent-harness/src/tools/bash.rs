use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, SteerQueue, Tool, ToolContext, ToolOutput};
use orangeagent_sandbox::{OsSandbox, SandboxCommand, TerminationReason};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::process::{Child, Command};
use tokio::sync::{Notify, mpsc};
use tokio_util::sync::CancellationToken;

use crate::WorkspaceContext;

const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 600;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 30 * 1024;
const DEFAULT_WATCHDOG_TIMEOUT_SECS: u64 = 45;
const RECENT_TAIL_CAP: usize = 512;
const KILL_GRACE_MS: u64 = 150;
const DRAIN_AFTER_KILL_MS: u64 = 250;

/// Lifecycle state tracked for background `bash` tasks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BackgroundBashStatus {
    Running,
    Stalled {
        idle_secs: u64,
        interactive_prompt: bool,
    },
    Completed {
        exit_code: i32,
    },
    TimedOut,
    Killed,
    Failed {
        error: String,
    },
}

impl BackgroundBashStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Stalled { .. } => "stalled",
            Self::Completed { .. } => "completed",
            Self::TimedOut => "timed_out",
            Self::Killed => "killed",
            Self::Failed { .. } => "failed",
        }
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Running | Self::Stalled { .. })
    }
}

#[derive(Debug, Clone)]
struct BackgroundBashEntry {
    task_id: String,
    command: String,
    status: BackgroundBashStatus,
    pid: Option<u32>,
    started_at: Instant,
    output_preview: String,
    cancel: CancellationToken,
}

/// Snapshot of a tracked background bash task returned by [`BackgroundBashTracker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundBashInfo {
    pub task_id: String,
    pub command: String,
    #[serde(flatten)]
    pub status: BackgroundBashStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub elapsed_ms: u64,
    pub output_preview: String,
}

/// Thread-safe registry tracking background `bash` tasks and their cancellation tokens.
#[derive(Debug, Default, Clone)]
pub struct BackgroundBashTracker {
    next_id: Arc<AtomicU64>,
    tasks: Arc<StdMutex<BTreeMap<String, BackgroundBashEntry>>>,
}

impl BackgroundBashTracker {
    pub fn new() -> Self {
        Self::default()
    }

    fn allocate_task_id(&self) -> String {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        format!("bash-{id}")
    }

    fn insert(
        &self,
        task_id: String,
        command: String,
        pid: Option<u32>,
        cancel: CancellationToken,
    ) {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(
            task_id.clone(),
            BackgroundBashEntry {
                task_id,
                command,
                status: BackgroundBashStatus::Running,
                pid,
                started_at: Instant::now(),
                output_preview: String::new(),
                cancel,
            },
        );
    }

    fn set_pid(&self, task_id: &str, pid: Option<u32>) {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = guard.get_mut(task_id) {
            entry.pid = pid;
        }
    }

    fn update_status(&self, task_id: &str, status: BackgroundBashStatus, preview: Option<String>) {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = guard.get_mut(task_id) {
            entry.status = status;
            if let Some(text) = preview {
                entry.output_preview = text;
            }
        }
    }

    fn update_preview(&self, task_id: &str, preview: String) {
        let mut guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = guard.get_mut(task_id) {
            entry.output_preview = preview;
        }
    }

    pub fn status(&self, task_id: &str) -> Option<BackgroundBashStatus> {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(task_id)
            .map(|e| e.status.clone())
    }

    pub fn info(&self, task_id: &str) -> Option<BackgroundBashInfo> {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(task_id)
            .map(entry_to_info)
    }

    pub fn list(&self) -> Vec<BackgroundBashInfo> {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(entry_to_info)
            .collect()
    }

    /// Request cancellation (PGID termination) for a running background bash task.
    pub fn stop(&self, task_id: &str) -> Result<BackgroundBashInfo, String> {
        let guard = self
            .tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = guard.get(task_id) else {
            return Err(format!("unknown background bash task `{task_id}`"));
        };
        entry.cancel.cancel();
        Ok(entry_to_info(entry))
    }
}

fn entry_to_info(entry: &BackgroundBashEntry) -> BackgroundBashInfo {
    BackgroundBashInfo {
        task_id: entry.task_id.clone(),
        command: entry.command.clone(),
        status: entry.status.clone(),
        pid: entry.pid,
        elapsed_ms: u64::try_from(entry.started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
        output_preview: entry.output_preview.clone(),
    }
}

/// Shell execution tool (`ConcurrencyMode::ExclusiveSequential` by default; read-only commands
/// opt into parallel execution, and `run_in_background: true` dispatches asynchronously).
///
/// Runs commands inside the workspace with configurable timeout, dedicated Unix process-group
/// (`PGID`) isolation so timeout/cancellation terminates all descendant processes without
/// leaving orphans, bounded head+tail output truncation, and a 45-second no-output watchdog
/// for background tasks.
pub struct BashTool {
    workspace: WorkspaceContext,
    default_timeout: Duration,
    max_output_bytes: usize,
    watchdog_timeout: Duration,
    sandbox: Option<Arc<OsSandbox>>,
    steer: Option<SteerQueue>,
    notification_tx: Option<mpsc::UnboundedSender<String>>,
    background_cancel: Option<CancellationToken>,
    tracker: BackgroundBashTracker,
}

impl BashTool {
    pub fn new(workspace: WorkspaceContext) -> Self {
        Self {
            workspace,
            default_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            watchdog_timeout: Duration::from_secs(DEFAULT_WATCHDOG_TIMEOUT_SECS),
            sandbox: None,
            steer: None,
            notification_tx: None,
            background_cancel: None,
            tracker: BackgroundBashTracker::new(),
        }
    }

    /// Enforce OS-native process isolation ([`OsSandbox`]) on all executed shell commands.
    #[must_use]
    pub fn with_sandbox(mut self, sandbox: Arc<OsSandbox>) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    /// Attach a [`SteerQueue`] so completed, stalled, or killed background tasks inject
    /// `<task_notification>` messages into the active agent loop.
    #[must_use]
    pub fn with_steer(mut self, steer: SteerQueue) -> Self {
        self.steer = Some(steer);
        self
    }

    /// Share a session-scoped [`BackgroundBashTracker`] across turns so `bash_task` can
    /// inspect and stop background commands launched in earlier turns.
    #[must_use]
    pub fn with_tracker(mut self, tracker: BackgroundBashTracker) -> Self {
        self.tracker = tracker;
        self
    }

    /// Bind background task lifetimes to a session-scoped [`CancellationToken`] instead of
    /// the per-turn token so tasks survive normal turn completion and terminate on session exit.
    #[must_use]
    pub fn with_background_cancel(mut self, cancel: CancellationToken) -> Self {
        self.background_cancel = Some(cancel);
        self
    }

    /// Optional channel receiving `<task_notification>` payloads to wake idle TUI/Daemon loops.
    #[must_use]
    pub fn with_notification_tx(mut self, tx: mpsc::UnboundedSender<String>) -> Self {
        self.notification_tx = Some(tx);
        self
    }

    #[must_use]
    pub fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    #[must_use]
    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes.max(128);
        self
    }

    #[must_use]
    pub fn with_watchdog_timeout(mut self, timeout: Duration) -> Self {
        self.watchdog_timeout = timeout.max(Duration::from_millis(10));
        self
    }

    pub fn tracker(&self) -> &BackgroundBashTracker {
        &self.tracker
    }
}

#[derive(Debug, Deserialize)]
struct BashArgs {
    command: String,
    #[serde(default)]
    workdir: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
    #[serde(default)]
    run_in_background: bool,
}

struct CapturedStream {
    text: String,
    total_bytes: usize,
    truncated: bool,
}

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn description(&self) -> &str {
        "Execute a bash command inside the workspace with timeout, process-group cleanup, and bounded output."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command executed via `bash -c`."
                },
                "workdir": {
                    "type": "string",
                    "description": "Optional working directory inside the workspace (default: workspace root)."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT_SECS,
                    "description": "Execution timeout in seconds (default: 120, max: 600)."
                },
                "run_in_background": {
                    "type": "boolean",
                    "description": "When true, run the command asynchronously in the background, immediately returning `task_id` and injecting `<task_notification>` on completion or 45s stall."
                }
            },
            "required": ["command"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        if args
            .get("run_in_background")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return false;
        }
        args.get("command")
            .and_then(Value::as_str)
            .is_some_and(is_read_only_shell_command)
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("bash cancelled");
        }

        let parsed: BashArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::error(format!("invalid arguments for `bash`: {err}")),
        };

        let workdir = match &parsed.workdir {
            Some(raw) => match self.workspace.resolve_existing_path(raw) {
                Ok(path) if path.is_dir() => path,
                Ok(_) => return ToolOutput::error(format!("workdir `{raw}` is not a directory")),
                Err(err) => return ToolOutput::error(err),
            },
            None => self.workspace.root().to_path_buf(),
        };

        let timeout = parsed.timeout_secs.map_or(self.default_timeout, |secs| {
            Duration::from_secs(secs.clamp(1, MAX_TIMEOUT_SECS))
        });

        if parsed.run_in_background {
            return self.spawn_background_command(&parsed.command, &workdir, timeout, ctx);
        }

        self.run_command(&parsed.command, &workdir, timeout, ctx)
            .await
    }
}

impl BashTool {
    async fn run_sandboxed_command(
        &self,
        sandbox: &OsSandbox,
        command: &str,
        workdir: &std::path::Path,
        timeout: Duration,
        ctx: &ToolContext,
    ) -> ToolOutput {
        let sb_cmd = SandboxCommand::shell(command, workdir)
            .with_timeout(timeout)
            .with_max_output_bytes(self.max_output_bytes);
        match sandbox.execute(sb_cmd, ctx.cancel.clone()).await {
            Ok(out) => {
                let stdout = CapturedStream {
                    text: out.stdout,
                    total_bytes: 0,
                    truncated: out.stdout_truncated,
                };
                let stderr = CapturedStream {
                    text: out.stderr,
                    total_bytes: 0,
                    truncated: out.stderr_truncated,
                };
                let note = match out.termination {
                    TerminationReason::Exited => None,
                    TerminationReason::TimedOut => Some(format!(
                        "command timed out after {}s (sandbox process group terminated)",
                        timeout.as_secs()
                    )),
                    TerminationReason::Cancelled => {
                        Some("command cancelled (sandbox process group terminated)".to_owned())
                    }
                };
                let body = format_output(out.exit_code, note.as_deref(), &stdout, &stderr);
                if out.termination == TerminationReason::Exited && out.exit_code == 0 {
                    ToolOutput::ok(body)
                } else {
                    ToolOutput::error(body)
                }
            }
            Err(err) => ToolOutput::error(format!("sandbox execution failed: {err}")),
        }
    }

    async fn run_command(
        &self,
        command: &str,
        workdir: &std::path::Path,
        timeout: Duration,
        ctx: &ToolContext,
    ) -> ToolOutput {
        if let Some(sandbox) = &self.sandbox {
            return self
                .run_sandboxed_command(sandbox, command, workdir, timeout, ctx)
                .await;
        }

        let mut cmd = Command::new("bash");
        cmd.arg("-c")
            .arg(command)
            .current_dir(workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => return ToolOutput::error(format!("failed to spawn bash: {err}")),
        };

        let child_pid = child.id();
        let per_stream_cap = (self.max_output_bytes / 2).max(64);
        let stdout_task = child
            .stdout
            .take()
            .map(|r| tokio::spawn(drain_capped_stream(r, per_stream_cap)));
        let stderr_task = child
            .stderr
            .take()
            .map(|r| tokio::spawn(drain_capped_stream(r, per_stream_cap)));

        let wait_outcome = tokio::select! {
            res = child.wait() => WaitOutcome::Exited(res),
            () = tokio::time::sleep(timeout) => WaitOutcome::TimedOut,
            () = ctx.cancel.cancelled() => WaitOutcome::Cancelled,
        };

        match wait_outcome {
            WaitOutcome::Exited(Ok(status)) => {
                let stdout = collect_stream(stdout_task, None).await;
                let stderr = collect_stream(stderr_task, None).await;
                let code = status.code().unwrap_or(-1);
                let body = format_output(code, None, &stdout, &stderr);
                if status.success() {
                    ToolOutput::ok(body)
                } else {
                    ToolOutput::error(body)
                }
            }
            WaitOutcome::Exited(Err(err)) => {
                kill_process_group(child_pid, &mut child).await;
                ToolOutput::error(format!("failed waiting for bash process: {err}"))
            }
            WaitOutcome::TimedOut => {
                kill_process_group(child_pid, &mut child).await;
                let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
                let stdout = collect_stream(stdout_task, grace).await;
                let stderr = collect_stream(stderr_task, grace).await;
                let reason = format!(
                    "command timed out after {}s (process group terminated)",
                    timeout.as_secs()
                );
                ToolOutput::error(format_output(-1, Some(&reason), &stdout, &stderr))
            }
            WaitOutcome::Cancelled => {
                kill_process_group(child_pid, &mut child).await;
                let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
                let stdout = collect_stream(stdout_task, grace).await;
                let stderr = collect_stream(stderr_task, grace).await;
                ToolOutput::error(format_output(
                    -1,
                    Some("command cancelled (process group terminated)"),
                    &stdout,
                    &stderr,
                ))
            }
        }
    }

    fn spawn_background_command(
        &self,
        command: &str,
        workdir: &std::path::Path,
        timeout: Duration,
        ctx: &ToolContext,
    ) -> ToolOutput {
        let task_id = self.tracker.allocate_task_id();
        let task_cancel = self
            .background_cancel
            .as_ref()
            .unwrap_or(&ctx.cancel)
            .child_token();
        let started_at = Instant::now();

        if let Some(sandbox) = &self.sandbox {
            return self.spawn_sandboxed_background(
                sandbox,
                &task_id,
                command,
                workdir,
                timeout,
                started_at,
                task_cancel,
            );
        }

        let mut cmd = Command::new("bash");
        cmd.arg("-c")
            .arg(command)
            .current_dir(workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => return ToolOutput::error(format!("failed to spawn bash: {err}")),
        };

        let child_pid = child.id();
        self.tracker.insert(
            task_id.clone(),
            command.to_owned(),
            child_pid,
            task_cancel.clone(),
        );

        let per_stream_cap = (self.max_output_bytes / 2).max(64);
        let activity = Arc::new(StdMutex::new(LiveActivity::new()));
        let output_notify = Arc::new(Notify::new());

        let stdout_task = child.stdout.take().map(|r| {
            tokio::spawn(drain_live_stream(
                r,
                per_stream_cap,
                Arc::clone(&activity),
                Arc::clone(&output_notify),
                self.tracker.clone(),
                task_id.clone(),
            ))
        });
        let stderr_task = child.stderr.take().map(|r| {
            tokio::spawn(drain_live_stream(
                r,
                per_stream_cap,
                Arc::clone(&activity),
                Arc::clone(&output_notify),
                self.tracker.clone(),
                task_id.clone(),
            ))
        });

        let tracker = self.tracker.clone();
        let steer = self.steer.clone();
        let notification_tx = self.notification_tx.clone();
        let cmd_str = command.to_owned();
        let watchdog_timeout = self.watchdog_timeout;
        let tid = task_id.clone();

        tokio::spawn(run_unsandboxed_background_task(
            child,
            child_pid,
            stdout_task,
            stderr_task,
            timeout,
            watchdog_timeout,
            task_cancel,
            activity,
            output_notify,
            tracker,
            steer,
            notification_tx,
            tid,
            cmd_str,
            started_at,
        ));

        ToolOutput::ok(
            json!({
                "task_id": task_id,
                "status": "running",
                "pid": child_pid,
                "message": "Background bash task started. Completion or stall notifications will be injected via <task_notification>."
            })
            .to_string(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_sandboxed_background(
        &self,
        sandbox: &Arc<OsSandbox>,
        task_id: &str,
        command: &str,
        workdir: &std::path::Path,
        timeout: Duration,
        started_at: Instant,
        task_cancel: CancellationToken,
    ) -> ToolOutput {
        self.tracker.insert(
            task_id.to_owned(),
            command.to_owned(),
            None,
            task_cancel.clone(),
        );
        let sb = Arc::clone(sandbox);
        let cmd_str = command.to_owned();
        let wd = workdir.to_path_buf();
        let tracker = self.tracker.clone();
        let steer = self.steer.clone();
        let notification_tx = self.notification_tx.clone();
        let watchdog_timeout = self.watchdog_timeout;
        let max_output_bytes = self.max_output_bytes;
        let tid = task_id.to_owned();

        tokio::spawn(run_sandboxed_background_task(
            sb,
            tid,
            cmd_str,
            wd,
            timeout,
            watchdog_timeout,
            max_output_bytes,
            started_at,
            task_cancel,
            tracker,
            steer,
            notification_tx,
        ));

        ToolOutput::ok(
            json!({
                "task_id": task_id,
                "status": "running",
                "message": "Background bash task started. Completion or stall notifications will be injected via <task_notification>."
            })
            .to_string(),
        )
    }
}

fn deliver_bg_notification(
    steer: Option<&SteerQueue>,
    notification_tx: Option<&mpsc::UnboundedSender<String>>,
    payload: String,
) {
    if let Some(q) = steer {
        q.push(payload.clone());
    }
    if let Some(tx) = notification_tx {
        let _ = tx.send(payload);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_unsandboxed_background_task(
    mut child: Child,
    child_pid: Option<u32>,
    stdout_task: Option<tokio::task::JoinHandle<CapturedStream>>,
    stderr_task: Option<tokio::task::JoinHandle<CapturedStream>>,
    timeout: Duration,
    watchdog_timeout: Duration,
    task_cancel: CancellationToken,
    activity: Arc<StdMutex<LiveActivity>>,
    output_notify: Arc<Notify>,
    tracker: BackgroundBashTracker,
    steer: Option<SteerQueue>,
    notification_tx: Option<mpsc::UnboundedSender<String>>,
    tid: String,
    cmd_str: String,
    started_at: Instant,
) {
    let outcome = wait_with_watchdog(
        &mut child,
        timeout,
        watchdog_timeout,
        &task_cancel,
        &activity,
        &output_notify,
        &tracker,
        steer.as_ref(),
        notification_tx.as_ref(),
        &tid,
        &cmd_str,
        started_at,
    )
    .await;

    finalize_unsandboxed_background(
        outcome,
        child_pid,
        &mut child,
        stdout_task,
        stderr_task,
        timeout,
        started_at.elapsed(),
        &tracker,
        steer.as_ref(),
        notification_tx.as_ref(),
        &tid,
        &cmd_str,
    )
    .await;
    tracker.set_pid(&tid, None);
}

#[allow(clippy::too_many_arguments)]
async fn run_sandboxed_background_task(
    sb: Arc<OsSandbox>,
    tid: String,
    cmd_str: String,
    wd: std::path::PathBuf,
    timeout: Duration,
    watchdog_timeout: Duration,
    max_output_bytes: usize,
    started_at: Instant,
    task_cancel: CancellationToken,
    tracker: BackgroundBashTracker,
    steer: Option<SteerQueue>,
    notification_tx: Option<mpsc::UnboundedSender<String>>,
) {
    let sb_cmd = SandboxCommand::shell(&cmd_str, &wd)
        .with_timeout(timeout)
        .with_max_output_bytes(max_output_bytes);
    let mut prepared = match sb.prepare_command(&sb_cmd).await {
        Ok(p) => p,
        Err(err) => {
            let msg = format!("sandbox preparation failed: {err}");
            tracker.update_status(
                &tid,
                BackgroundBashStatus::Failed { error: msg.clone() },
                Some(msg.clone()),
            );
            deliver_bg_notification(
                steer.as_ref(),
                notification_tx.as_ref(),
                format_error_notification(&tid, &cmd_str, started_at.elapsed(), &msg),
            );
            return;
        }
    };

    prepared
        .command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    prepared.command.process_group(0);

    let mut child = match prepared.command.spawn() {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("failed to spawn sandboxed bash: {err}");
            tracker.update_status(
                &tid,
                BackgroundBashStatus::Failed { error: msg.clone() },
                Some(msg.clone()),
            );
            deliver_bg_notification(
                steer.as_ref(),
                notification_tx.as_ref(),
                format_error_notification(&tid, &cmd_str, started_at.elapsed(), &msg),
            );
            return;
        }
    };

    let child_pid = child.id();
    tracker.set_pid(&tid, child_pid);
    let per_stream_cap = (max_output_bytes / 2).max(64);
    let activity = Arc::new(StdMutex::new(LiveActivity::new()));
    let output_notify = Arc::new(Notify::new());
    let stdout_task = child.stdout.take().map(|r| {
        tokio::spawn(drain_live_stream(
            r,
            per_stream_cap,
            Arc::clone(&activity),
            Arc::clone(&output_notify),
            tracker.clone(),
            tid.clone(),
        ))
    });
    let stderr_task = child.stderr.take().map(|r| {
        tokio::spawn(drain_live_stream(
            r,
            per_stream_cap,
            Arc::clone(&activity),
            Arc::clone(&output_notify),
            tracker.clone(),
            tid.clone(),
        ))
    });

    run_unsandboxed_background_task(
        child,
        child_pid,
        stdout_task,
        stderr_task,
        timeout,
        watchdog_timeout,
        task_cancel,
        activity,
        output_notify,
        tracker,
        steer,
        notification_tx,
        tid,
        cmd_str,
        started_at,
    )
    .await;
    drop(prepared);
}

#[allow(clippy::too_many_arguments)]
async fn wait_with_watchdog(
    child: &mut Child,
    timeout: Duration,
    watchdog_timeout: Duration,
    task_cancel: &CancellationToken,
    activity: &Arc<StdMutex<LiveActivity>>,
    output_notify: &Arc<Notify>,
    tracker: &BackgroundBashTracker,
    steer: Option<&SteerQueue>,
    notification_tx: Option<&mpsc::UnboundedSender<String>>,
    tid: &str,
    cmd_str: &str,
    started_at: Instant,
) -> WaitOutcome {
    let overall_deadline = tokio::time::Instant::now() + timeout;
    let mut watchdog_alerted = false;

    loop {
        let next_watchdog = {
            let guard = activity
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tokio::time::Instant::from_std(guard.last_output_at) + watchdog_timeout
        };

        tokio::select! {
            res = child.wait() => return WaitOutcome::Exited(res),
            () = tokio::time::sleep_until(overall_deadline) => return WaitOutcome::TimedOut,
            () = task_cancel.cancelled() => return WaitOutcome::Cancelled,
            () = tokio::time::sleep_until(next_watchdog), if !watchdog_alerted => {
                let (idle, tail_text) = {
                    let guard = activity
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (guard.last_output_at.elapsed(), guard.recent_tail_text())
                };
                if idle >= watchdog_timeout {
                    watchdog_alerted = true;
                    let interactive = detect_interactive_prompt(&tail_text);
                    let idle_secs = idle.as_secs().max(1);
                    tracker.update_status(
                        tid,
                        BackgroundBashStatus::Stalled {
                            idle_secs,
                            interactive_prompt: interactive,
                        },
                        Some(tail_text.clone()),
                    );
                    deliver_bg_notification(
                        steer,
                        notification_tx,
                        format_stalled_notification(
                            tid,
                            cmd_str,
                            idle_secs,
                            interactive,
                            &tail_text,
                            started_at.elapsed(),
                        ),
                    );
                }
            }
            () = output_notify.notified() => {
                if watchdog_alerted {
                    watchdog_alerted = false;
                    tracker.update_status(tid, BackgroundBashStatus::Running, None);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn finalize_unsandboxed_background(
    outcome: WaitOutcome,
    child_pid: Option<u32>,
    child: &mut Child,
    stdout_task: Option<tokio::task::JoinHandle<CapturedStream>>,
    stderr_task: Option<tokio::task::JoinHandle<CapturedStream>>,
    timeout: Duration,
    elapsed: Duration,
    tracker: &BackgroundBashTracker,
    steer: Option<&SteerQueue>,
    notification_tx: Option<&mpsc::UnboundedSender<String>>,
    tid: &str,
    cmd_str: &str,
) {
    match outcome {
        WaitOutcome::Exited(Ok(status)) => {
            let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
            let stdout = collect_stream(stdout_task, grace).await;
            let stderr = collect_stream(stderr_task, grace).await;
            let code = status.code().unwrap_or(-1);
            let status_str = if status.success() {
                "completed"
            } else {
                "failed"
            };
            let preview = format_output(code, None, &stdout, &stderr);
            tracker.update_status(
                tid,
                BackgroundBashStatus::Completed { exit_code: code },
                Some(preview),
            );
            deliver_bg_notification(
                steer,
                notification_tx,
                format_task_notification(
                    tid, cmd_str, status_str, code, elapsed, None, &stdout, &stderr,
                ),
            );
        }
        WaitOutcome::Exited(Err(err)) => {
            kill_process_group(child_pid, child).await;
            let msg = format!("failed waiting for bash process: {err}");
            tracker.update_status(
                tid,
                BackgroundBashStatus::Failed { error: msg.clone() },
                Some(msg.clone()),
            );
            deliver_bg_notification(
                steer,
                notification_tx,
                format_error_notification(tid, cmd_str, elapsed, &msg),
            );
        }
        WaitOutcome::TimedOut => {
            kill_process_group(child_pid, child).await;
            let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
            let stdout = collect_stream(stdout_task, grace).await;
            let stderr = collect_stream(stderr_task, grace).await;
            let reason = format!(
                "command timed out after {}s (process group terminated)",
                timeout.as_secs()
            );
            let preview = format_output(-1, Some(&reason), &stdout, &stderr);
            tracker.update_status(tid, BackgroundBashStatus::TimedOut, Some(preview));
            deliver_bg_notification(
                steer,
                notification_tx,
                format_task_notification(
                    tid,
                    cmd_str,
                    "timed_out",
                    -1,
                    elapsed,
                    Some(&reason),
                    &stdout,
                    &stderr,
                ),
            );
        }
        WaitOutcome::Cancelled => {
            kill_process_group(child_pid, child).await;
            let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
            let stdout = collect_stream(stdout_task, grace).await;
            let stderr = collect_stream(stderr_task, grace).await;
            let reason = "command killed (process group terminated)";
            let preview = format_output(-1, Some(reason), &stdout, &stderr);
            tracker.update_status(tid, BackgroundBashStatus::Killed, Some(preview));
            deliver_bg_notification(
                steer,
                notification_tx,
                format_task_notification(
                    tid,
                    cmd_str,
                    "killed",
                    -1,
                    elapsed,
                    Some(reason),
                    &stdout,
                    &stderr,
                ),
            );
        }
    }
}

/// Companion tool for inspecting and stopping background `bash` tasks.
pub struct BashTaskTool {
    tracker: BackgroundBashTracker,
}

impl BashTaskTool {
    pub fn new(tracker: BackgroundBashTracker) -> Self {
        Self { tracker }
    }
}

#[derive(Debug, Deserialize)]
struct BashTaskArgs {
    action: String,
    #[serde(default)]
    task_id: Option<String>,
}

#[async_trait]
impl Tool for BashTaskTool {
    fn name(&self) -> &str {
        "bash_task"
    }

    fn description(&self) -> &str {
        "Inspect status, list, or stop (PGID-kill) background `bash` tasks started with `run_in_background: true`."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "status", "stop"],
                    "description": "Operation to perform on background bash tasks."
                },
                "task_id": {
                    "type": "string",
                    "description": "Target background task ID (required for `status` and `stop`)."
                }
            },
            "required": ["action"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        matches!(
            args.get("action").and_then(Value::as_str),
            Some("list" | "status")
        )
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("bash_task cancelled");
        }
        let parsed: BashTaskArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => {
                return ToolOutput::error(format!("invalid arguments for `bash_task`: {err}"));
            }
        };

        match parsed.action.as_str() {
            "list" => {
                let tasks = self.tracker.list();
                ToolOutput::ok(json!({ "tasks": tasks }).to_string())
            }
            "status" => {
                let Some(id) = parsed.task_id.as_deref() else {
                    return ToolOutput::error("`task_id` is required for `status`");
                };
                match self.tracker.info(id) {
                    Some(info) => ToolOutput::ok(json!(info).to_string()),
                    None => ToolOutput::error(format!("unknown background bash task `{id}`")),
                }
            }
            "stop" => {
                let Some(id) = parsed.task_id.as_deref() else {
                    return ToolOutput::error("`task_id` is required for `stop`");
                };
                if let Err(err) = self.tracker.stop(id) {
                    return ToolOutput::error(err);
                }
                // Briefly yield so the background task can complete PGID termination.
                for _ in 0..20 {
                    if let Some(status) = self.tracker.status(id)
                        && status.is_terminal()
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                match self.tracker.info(id) {
                    Some(info) => {
                        ToolOutput::ok(json!({ "stopped": true, "task": info }).to_string())
                    }
                    None => ToolOutput::error(format!("unknown background bash task `{id}`")),
                }
            }
            other => ToolOutput::error(format!(
                "unsupported `bash_task` action `{other}` (expected `list`, `status`, or `stop`)"
            )),
        }
    }
}

struct LiveActivity {
    last_output_at: Instant,
    recent_tail: VecDeque<u8>,
}

impl LiveActivity {
    fn new() -> Self {
        Self {
            last_output_at: Instant::now(),
            recent_tail: VecDeque::new(),
        }
    }

    fn record(&mut self, bytes: &[u8]) {
        self.last_output_at = Instant::now();
        push_tail(&mut self.recent_tail, bytes, RECENT_TAIL_CAP);
    }

    fn recent_tail_text(&self) -> String {
        let bytes: Vec<u8> = self.recent_tail.iter().copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn detect_interactive_prompt(tail: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "(y/n)",
        "[y/n]",
        "(yes/no)",
        "[yes/no]",
        "password:",
        "passphrase",
        "continue?",
        "proceed?",
        "are you sure",
        "press enter",
        "press any key",
    ];
    let lower = tail.to_ascii_lowercase();
    let trimmed = lower.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    PATTERNS.iter().any(|p| trimmed.contains(p))
}

fn escape_xml_attr(raw: &str) -> String {
    raw.replace(['"', '<', '>'], "_")
}

#[allow(clippy::too_many_arguments)]
fn format_task_notification(
    task_id: &str,
    command: &str,
    status: &str,
    exit_code: i32,
    elapsed: Duration,
    reason: Option<&str>,
    stdout: &CapturedStream,
    stderr: &CapturedStream,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<task_notification task_id=\"{}\" type=\"bash\" status=\"{}\" exit_code=\"{}\" elapsed_ms=\"{}\">",
        escape_xml_attr(task_id),
        escape_xml_attr(status),
        exit_code,
        elapsed.as_millis()
    );
    let _ = writeln!(out, "command: {command}");
    let body = format_output(exit_code, reason, stdout, stderr);
    if !body.is_empty() {
        out.push_str(&body);
        if !body.ends_with('\n') {
            out.push('\n');
        }
    }
    out.push_str("</task_notification>");
    out
}

fn format_stalled_notification(
    task_id: &str,
    command: &str,
    idle_secs: u64,
    interactive_prompt: bool,
    recent_tail: &str,
    elapsed: Duration,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<task_notification task_id=\"{}\" type=\"bash\" status=\"stalled\" interactive_prompt=\"{}\" idle_secs=\"{}\" elapsed_ms=\"{}\">",
        escape_xml_attr(task_id),
        interactive_prompt,
        idle_secs,
        elapsed.as_millis()
    );
    let _ = writeln!(out, "command: {command}");
    let _ = writeln!(
        out,
        "reason: no output for {idle_secs}s (interactive_prompt={interactive_prompt}); process may be blocked waiting for stdin. Use `bash_task` with `action: \"stop\"` and `task_id: \"{task_id}\"` to terminate it."
    );
    if !recent_tail.trim().is_empty() {
        let _ = writeln!(out, "--- recent output ---");
        out.push_str(recent_tail.trim_end());
        out.push('\n');
    }
    out.push_str("</task_notification>");
    out
}

fn format_error_notification(
    task_id: &str,
    command: &str,
    elapsed: Duration,
    error: &str,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<task_notification task_id=\"{}\" type=\"bash\" status=\"failed\" exit_code=\"-1\" elapsed_ms=\"{}\">",
        escape_xml_attr(task_id),
        elapsed.as_millis()
    );
    let _ = writeln!(out, "command: {command}");
    let _ = writeln!(out, "error: {error}");
    out.push_str("</task_notification>");
    out
}

async fn drain_live_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
    activity: Arc<StdMutex<LiveActivity>>,
    notify: Arc<Notify>,
    tracker: BackgroundBashTracker,
    task_id: String,
) -> CapturedStream {
    let mut buf_acc = CappedStreamAccumulator::new(max_bytes);
    let mut buf = [0u8; 8192];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let slice = &buf[..n];
                buf_acc.push(slice);
                let preview = {
                    let mut guard = activity
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.record(slice);
                    guard.recent_tail_text()
                };
                tracker.update_preview(&task_id, preview);
                notify.notify_waiters();
            }
        }
    }

    buf_acc.finish()
}

enum WaitOutcome {
    Exited(std::io::Result<std::process::ExitStatus>),
    TimedOut,
    Cancelled,
}

async fn kill_process_group(pid: Option<u32>, child: &mut Child) {
    #[cfg(unix)]
    if let Some(raw_pid) = pid
        && let Ok(pgid) = i32::try_from(raw_pid)
    {
        use nix::sys::signal::{Signal, killpg};
        use nix::unistd::Pid;

        let group = Pid::from_raw(pgid);
        let _ = killpg(group, Signal::SIGTERM);

        let deadline = tokio::time::Instant::now() + Duration::from_millis(KILL_GRACE_MS);
        let mut child_reaped = false;

        while tokio::time::Instant::now() < deadline {
            if !child_reaped && matches!(child.try_wait(), Ok(Some(_))) {
                child_reaped = true;
            }
            if child_reaped && killpg(group, None).is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Escalate to SIGKILL for the entire group in case a descendant trapped SIGTERM.
        let _ = killpg(group, Signal::SIGKILL);
        if !child_reaped {
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
        }
        return;
    }

    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
}

async fn collect_stream(
    handle: Option<tokio::task::JoinHandle<CapturedStream>>,
    timeout: Option<Duration>,
) -> CapturedStream {
    let Some(task) = handle else {
        return CapturedStream {
            text: String::new(),
            total_bytes: 0,
            truncated: false,
        };
    };

    let joined = match timeout {
        Some(limit) => match tokio::time::timeout(limit, task).await {
            Ok(Ok(stream)) => Some(stream),
            _ => None,
        },
        None => task.await.ok(),
    };

    joined.unwrap_or(CapturedStream {
        text: String::new(),
        total_bytes: 0,
        truncated: false,
    })
}

struct CappedStreamAccumulator {
    max_bytes: usize,
    head_budget: usize,
    tail_budget: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total_bytes: usize,
}

impl CappedStreamAccumulator {
    fn new(max_bytes: usize) -> Self {
        let head_budget = max_bytes / 2;
        let tail_budget = max_bytes.saturating_sub(head_budget);
        Self {
            max_bytes,
            head_budget,
            tail_budget,
            head: Vec::new(),
            tail: VecDeque::new(),
            total_bytes: 0,
        }
    }

    fn push(&mut self, slice: &[u8]) {
        let n = slice.len();
        self.total_bytes += n;
        if self.head.len() < self.head_budget {
            let take = (self.head_budget - self.head.len()).min(n);
            self.head.extend_from_slice(&slice[..take]);
            if take < n {
                push_tail(&mut self.tail, &slice[take..], self.tail_budget);
            }
        } else {
            push_tail(&mut self.tail, slice, self.tail_budget);
        }
    }

    fn finish(mut self) -> CapturedStream {
        if self.total_bytes <= self.max_bytes {
            self.head.extend(self.tail);
            return CapturedStream {
                text: String::from_utf8_lossy(&self.head).into_owned(),
                total_bytes: self.total_bytes,
                truncated: false,
            };
        }

        let tail_bytes: Vec<u8> = self.tail.into_iter().collect();
        let kept = self.head.len() + tail_bytes.len();
        let omitted = self.total_bytes.saturating_sub(kept);
        let head_str = String::from_utf8_lossy(&self.head);
        let tail_str = String::from_utf8_lossy(&tail_bytes);
        let text = format!(
            "{head_str}\n... [truncated {omitted} bytes of {} total bytes] ...\n{tail_str}",
            self.total_bytes
        );
        CapturedStream {
            text,
            total_bytes: self.total_bytes,
            truncated: true,
        }
    }
}

async fn drain_capped_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> CapturedStream {
    let mut acc = CappedStreamAccumulator::new(max_bytes);
    let mut buf = [0u8; 8192];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => acc.push(&buf[..n]),
        }
    }

    acc.finish()
}

fn push_tail(tail: &mut VecDeque<u8>, bytes: &[u8], cap: usize) {
    if cap == 0 {
        return;
    }
    if bytes.len() >= cap {
        tail.clear();
        tail.extend(&bytes[bytes.len() - cap..]);
        return;
    }
    let overflow = (tail.len() + bytes.len()).saturating_sub(cap);
    for _ in 0..overflow {
        tail.pop_front();
    }
    tail.extend(bytes);
}

fn format_output(
    exit_code: i32,
    note: Option<&str>,
    stdout: &CapturedStream,
    stderr: &CapturedStream,
) -> String {
    let mut out = String::new();
    if let Some(msg) = note {
        let _ = writeln!(out, "{msg}");
    }
    let _ = writeln!(out, "exit_code: {exit_code}");

    if !stdout.text.is_empty() {
        let _ = writeln!(
            out,
            "--- stdout ({} bytes{}) ---",
            stdout.total_bytes,
            if stdout.truncated { ", truncated" } else { "" }
        );
        out.push_str(&stdout.text);
        if !stdout.text.ends_with('\n') {
            out.push('\n');
        }
    }

    if !stderr.text.is_empty() {
        let _ = writeln!(
            out,
            "--- stderr ({} bytes{}) ---",
            stderr.total_bytes,
            if stderr.truncated { ", truncated" } else { "" }
        );
        out.push_str(&stderr.text);
        if !stderr.text.ends_with('\n') {
            out.push('\n');
        }
    }

    out.trim_end().to_owned()
}

/// Conservatively classify whether a shell command is strictly read-only and safe to run
/// concurrently with other read-only tools (no redirections, subshells, substitutions,
/// or state-mutating programs/flags).
pub(crate) fn is_read_only_shell_command(command: &str) -> bool {
    let Some(segments) = parse_readonly_segments(command) else {
        return false;
    };
    !segments.is_empty() && segments.iter().all(|seg| is_read_only_segment(seg))
}

fn parse_readonly_segments(command: &str) -> Option<Vec<Vec<String>>> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut segments: Vec<Vec<String>> = Vec::new();
    let mut cur_seg: Vec<String> = Vec::new();
    let mut cur_tok = String::new();
    let mut has_tok = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(ch) = chars.next() {
        if matches!(ch, '\n' | '\r' | '\0' | '`') {
            return None;
        }
        if escaped {
            cur_tok.push(ch);
            has_tok = true;
            escaped = false;
            continue;
        }
        if !in_single && ch == '\\' {
            escaped = true;
            continue;
        }
        if !in_single && ch == '$' {
            // Reject parameter/command expansions (`$VAR`, `$(...)`, `${...}`) outside single quotes.
            return None;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            has_tok = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            has_tok = true;
            continue;
        }
        if in_single || in_double {
            cur_tok.push(ch);
            has_tok = true;
            continue;
        }

        match ch {
            '<' | '>' | '(' | ')' | '{' | '}' => return None,
            ';' | '&' | '|' => {
                if ch == '&' && chars.peek() != Some(&'&') {
                    return None;
                }
                if (ch == '&' || ch == '|') && chars.peek() == Some(&ch) {
                    let _ = chars.next();
                }
                flush_token(&mut cur_tok, &mut has_tok, &mut cur_seg);
                if cur_seg.is_empty() {
                    return None;
                }
                segments.push(std::mem::take(&mut cur_seg));
            }
            c if c.is_whitespace() => flush_token(&mut cur_tok, &mut has_tok, &mut cur_seg),
            other => {
                cur_tok.push(other);
                has_tok = true;
            }
        }
    }

    if in_single || in_double || escaped {
        return None;
    }
    flush_token(&mut cur_tok, &mut has_tok, &mut cur_seg);
    if cur_seg.is_empty() {
        return None;
    }
    segments.push(cur_seg);
    Some(segments)
}

fn flush_token(tok: &mut String, has_tok: &mut bool, seg: &mut Vec<String>) {
    if *has_tok {
        seg.push(std::mem::take(tok));
        *has_tok = false;
    }
}

fn normalize_readonly_cmd(raw: &str) -> Option<&str> {
    if raw.is_empty() || raw.contains('=') {
        return None;
    }
    if !raw.contains('/') {
        return Some(raw);
    }
    raw.strip_prefix("/bin/")
        .or_else(|| raw.strip_prefix("/usr/bin/"))
        .or_else(|| raw.strip_prefix("/usr/local/bin/"))
        .filter(|name| !name.is_empty() && !name.contains('/'))
}

fn is_read_only_segment(tokens: &[String]) -> bool {
    let Some(cmd) = tokens.first().and_then(|t| normalize_readonly_cmd(t)) else {
        return false;
    };
    let rest = &tokens[1..];
    match cmd {
        "ls" | "dir" | "vdir" | "pwd" | "cat" | "tac" | "nl" | "head" | "tail" | "wc" | "cut"
        | "tr" | "rev" | "fold" | "fmt" | "column" | "expand" | "unexpand" | "grep"
        | "egrep" | "fgrep" | "ag" | "ack" | "stat" | "file" | "readlink" | "realpath"
        | "basename" | "dirname" | "du" | "df" | "which" | "uname" | "id" | "whoami"
        | "printenv" | "echo" | "printf" | "diff" | "cmp" | "comm"
        | "md5sum" | "sha1sum" | "sha256sum" | "sha512sum" | "cksum" | "jq" => true,
        "tree" => !rest.iter().any(|t| {
            t == "-o" || t == "--output" || t.starts_with("-o") || t.starts_with("--output=")
        }),
        "uniq" => {
            let mut positional = 0usize;
            let mut after_double_dash = false;
            for t in rest {
                if !after_double_dash && t == "--" {
                    after_double_dash = true;
                    continue;
                }
                if after_double_dash || !t.starts_with('-') || t == "-" {
                    positional += 1;
                }
            }
            positional <= 1
        }
        "date" => !rest.iter().any(|t| {
            t == "-s" || t == "--set" || t.starts_with("-s") || t.starts_with("--set=")
        }),
        "hostname" => rest.iter().all(|t| t.starts_with('-')),
        "rg" => !rest.iter().any(|t| t == "--pre" || t.starts_with("--pre=")),
        "sort" => !rest.iter().any(|t| {
            t.starts_with("--ou")
                || t.starts_with("--comp")
                || (!t.starts_with("--") && t.starts_with('-') && t[1..].contains('o'))
        }),
        "find" => is_read_only_find(rest),
        "git" => is_read_only_git(rest),
        _ => false,
    }
}

fn is_read_only_find(args: &[String]) -> bool {
    !args.iter().any(|t| {
        matches!(
            t.as_str(),
            "-delete"
                | "-exec"
                | "-execdir"
                | "-ok"
                | "-okdir"
                | "-fls"
                | "-fprint"
                | "-fprint0"
                | "-fprintf"
        ) || t.starts_with("-exec")
            || t.starts_with("-ok")
            || t.starts_with("-fprint")
    })
}

fn is_read_only_git(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if !arg.starts_with('-') {
            break;
        }
        match arg {
            "-p"
            | "--paginate"
            | "--no-pager"
            | "-P"
            | "--literal-pathspecs"
            | "--glob-pathspecs"
            | "--noglob-pathspecs"
            | "--no-optional-locks"
            | "--bare" => {
                i += 1;
            }
            "-C" | "--git-dir" | "--work-tree" => {
                if i + 1 >= args.len() {
                    return false;
                }
                i += 2;
            }
            a if a.starts_with("-C")
                || a.starts_with("--git-dir=")
                || a.starts_with("--work-tree=") =>
            {
                i += 1;
            }
            _ => return false,
        }
    }

    let Some(sub) = args.get(i).map(String::as_str) else {
        return false;
    };
    let sub_args = &args[i + 1..];
    match sub {
        "grep" => !sub_args.iter().any(|a| {
            a == "--output"
                || a.starts_with("--output=")
                || a == "-O"
                || a == "--open-files-in-pager"
                || a.starts_with("--open-files-in-pager=")
                || (!a.starts_with("--") && a.starts_with('-') && a[1..].contains('O'))
        }),
        "status" | "diff" | "log" | "show" | "blame" | "shortlog" | "ls-files"
        | "ls-tree" | "rev-parse" | "rev-list" | "describe" | "merge-base" | "cat-file"
        | "check-ignore" => !sub_args
            .iter()
            .any(|a| a == "--output" || a.starts_with("--output=")),
        "branch" => is_read_only_git_branch(sub_args),
        "tag" => is_read_only_git_tag(sub_args),
        "remote" => {
            sub_args.is_empty()
                || matches!(
                    sub_args.first().map(String::as_str),
                    Some("-v" | "--verbose" | "show" | "get-url")
                ) && sub_args.len() <= 2
        }
        "reflog" => {
            (sub_args.is_empty() || matches!(sub_args.first().map(String::as_str), Some("show")))
                && !sub_args
                    .iter()
                    .any(|a| a == "--output" || a.starts_with("--output="))
        }
        "stash" => {
            matches!(sub_args.first().map(String::as_str), Some("list" | "show"))
                && !sub_args
                    .iter()
                    .any(|a| a == "--output" || a.starts_with("--output="))
        }
        _ => false,
    }
}

fn is_read_only_git_branch(args: &[String]) -> bool {
    let mut explicitly_list = false;
    let mut expect_flag_val = false;
    for arg in args {
        if expect_flag_val {
            expect_flag_val = false;
            continue;
        }
        match arg.as_str() {
            "-a" | "--all" | "-r" | "--remotes" | "-v" | "-vv" | "--verbose" | "--show-current"
            | "--abbrev" | "--no-abbrev" | "--color" | "--no-color" => {}
            "-l" | "--list" => explicitly_list = true,
            "--merged" | "--no-merged" | "--contains" | "--no-contains" | "--points-at"
            | "--sort" => expect_flag_val = true,
            a if a.starts_with("--merged=")
                || a.starts_with("--no-merged=")
                || a.starts_with("--contains=")
                || a.starts_with("--no-contains=")
                || a.starts_with("--points-at=")
                || a.starts_with("--sort=") => {}
            a if !a.starts_with('-') && explicitly_list => {}
            _ => return false,
        }
    }
    !expect_flag_val
}

fn is_read_only_git_tag(args: &[String]) -> bool {
    let mut explicitly_list = false;
    let mut expect_val = false;
    for arg in args {
        if expect_val {
            expect_val = false;
            continue;
        }
        match arg.as_str() {
            "-l" | "--list" => explicitly_list = true,
            "--sort" | "--contains" | "--no-contains" | "--merged" | "--no-merged"
            | "--points-at" => expect_val = true,
            a if a.starts_with("--sort=")
                || a.starts_with("--contains=")
                || a.starts_with("--points-at=") => {}
            a if !a.starts_with('-') && explicitly_list => {}
            _ => return false,
        }
    }
    !expect_val
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use tokio_util::sync::CancellationToken;

    use super::*;

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn bash_executes_command_in_workspace_and_reports_exit_status() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("marker.txt"), "ok").expect("seed");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws);

        let ok = tool
            .execute(json!({ "command": "cat marker.txt" }), &dummy_ctx())
            .await;
        assert!(!ok.is_error, "unexpected error: {}", ok.content);
        assert!(ok.content.contains("exit_code: 0"));
        assert!(ok.content.contains("ok"));

        let fail = tool
            .execute(json!({ "command": "echo boom >&2; exit 7" }), &dummy_ctx())
            .await;
        assert!(fail.is_error);
        assert!(fail.content.contains("exit_code: 7"));
        assert!(fail.content.contains("boom"));
    }

    #[tokio::test]
    async fn bash_kills_entire_process_group_on_timeout_without_orphans() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws).with_default_timeout(Duration::from_millis(300));

        let start = Instant::now();
        let out = tool
            .execute(
                json!({
                    "command": "(trap '' TERM; sleep 30) & echo $! > grandchild.pid; wait"
                }),
                &dummy_ctx(),
            )
            .await;
        let elapsed = start.elapsed();

        assert!(out.is_error);
        assert!(out.content.contains("timed out"));
        assert!(
            elapsed < Duration::from_secs(4),
            "timeout cleanup took too long: {elapsed:?}"
        );

        #[cfg(unix)]
        {
            let pid_text = std::fs::read_to_string(dir.path().join("grandchild.pid"))
                .expect("grandchild pid file should exist");
            let grandchild_pid: i32 = pid_text.trim().parse().expect("valid pid");
            for _ in 0..10 {
                if !is_process_running(grandchild_pid) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(
                !is_process_running(grandchild_pid),
                "grandchild process {grandchild_pid} leaked as an orphan!"
            );
        }
    }

    #[cfg(unix)]
    fn is_process_running(pid: i32) -> bool {
        use nix::sys::signal::kill;
        use nix::unistd::Pid;

        if kill(Pid::from_raw(pid), None).is_err() {
            return false;
        }
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(") ")
            && rest.starts_with('Z')
        {
            return false;
        }
        true
    }

    #[tokio::test]
    async fn bash_truncates_large_output_preserving_head_and_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws).with_max_output_bytes(512);

        let out = tool
            .execute(
                json!({
                    "command": "echo START_MARKER; for i in $(seq 1 200); do echo line_$i; done; echo END_MARKER"
                }),
                &dummy_ctx(),
            )
            .await;
        assert!(!out.is_error, "unexpected error: {}", out.content);
        assert!(out.content.contains("START_MARKER"));
        assert!(out.content.contains("END_MARKER"));
        assert!(out.content.contains("truncated"));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn bash_with_os_sandbox_allows_workspace_and_blocks_outside_host_writes() {
        use orangeagent_sandbox::SandboxPolicy;

        let dir = tempfile::tempdir().expect("tempdir");
        let ws_dir = dir.path().join("ws");
        let outside_dir = dir.path().join("outside");
        let scratch_dir = dir.path().join("scratch");
        std::fs::create_dir_all(&ws_dir).expect("mkdir ws");
        std::fs::create_dir_all(&outside_dir).expect("mkdir outside");

        let helper = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(|root| root.join("target/debug/orangeagent-sandbox-exec"));
        let Some(helper_path) = helper.filter(|p| p.is_file()) else {
            // Helper binary is built during workspace test/build; skip if running isolated lib test cold.
            return;
        };

        let policy = SandboxPolicy::workspace_offline(&ws_dir)
            .with_scratch_dir(&scratch_dir)
            .with_helper_binary(helper_path);
        let (sandbox, _report) = OsSandbox::new_probed(&policy).await.expect("sandbox probe");

        let ws = WorkspaceContext::new(&ws_dir).expect("ws");
        let tool = BashTool::new(ws).with_sandbox(Arc::new(sandbox));

        let ok = tool
            .execute(
                json!({ "command": "printf 'inside' > ok.txt && cat ok.txt" }),
                &dummy_ctx(),
            )
            .await;
        assert!(!ok.is_error, "workspace write failed: {}", ok.content);
        assert!(ok.content.contains("inside"));

        let target = outside_dir.join("escape.txt");
        let blocked = tool
            .execute(
                json!({ "command": format!("touch \"{}\"", target.display()) }),
                &dummy_ctx(),
            )
            .await;
        assert!(
            blocked.is_error,
            "outside write must fail: {}",
            blocked.content
        );
        assert!(!target.exists());
    }

    #[test]
    fn step34_bash_is_concurrency_safe_allows_readonly_whitelist_and_rejects_mutations() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws);

        assert_eq!(
            tool.concurrency_mode(),
            ConcurrencyMode::ExclusiveSequential
        );

        let safe_cmds = [
            "git status",
            "git status -s",
            "git diff HEAD~1 -- crates/orangeagent-core/src/tool.rs",
            "git log -n 5 --oneline",
            "git show HEAD:Cargo.toml",
            "git branch --show-current",
            "git branch -a",
            "ls",
            "ls -la crates/",
            "pwd",
            "cat Cargo.toml",
            "rg 'fn execute' crates/",
            "head -n 20 Cargo.toml",
            "tail -n 20 Cargo.toml",
            "wc -l Cargo.toml",
            "git log -n 5 --oneline | head -n 2",
            "pwd && ls -la",
            "find crates -name '*.rs'",
            "which cargo",
        ];
        for cmd in safe_cmds {
            assert!(
                tool.is_concurrency_safe(&json!({ "command": cmd })),
                "expected read-only command to be concurrency-safe: `{cmd}`"
            );
        }

        let unsafe_cmds = [
            "echo hi > out.txt",
            "cat a >> b",
            "cat < in.txt",
            "git status 2> err.log",
            "rm -rf target",
            "rm marker.txt",
            "cargo build",
            "cargo test",
            "git checkout -- .",
            "git commit -m 'msg'",
            "git push origin main",
            "git branch new-branch",
            "git tag v1.0",
            "ls && rm a",
            "ls; touch b",
            "cat $(echo a)",
            "cat `echo a`",
            "cat <(ls)",
            "tee out.txt",
            "ls | tee out.txt",
            "find . -delete",
            "find . -exec rm {} +",
            "sort -o sorted.txt Cargo.toml",
            "sed -i 's/a/b/' file.txt",
            "rg --pre cat foo",
            "echo hi &",
            "FOO=bar ls",
            "./ls -la",
            "git status\nrm -rf target",
            "tree -o out.txt",
            "uniq in.txt out.txt",
            "uniq -- in.txt out.txt",
            "date -s '2026-01-01'",
            "date --set=now",
            "hostname evil",
            "sort --ou=sorted.txt Cargo.toml",
            "sort --comp=sh Cargo.toml",
            "git grep -O vim foo",
            "git grep --open-files-in-pager=vim foo",
            "git stash show -p --output=out.patch",
            "git reflog show -p --output=out.patch",
            "",
            "   ",
        ];
        for cmd in unsafe_cmds {
            assert!(
                !tool.is_concurrency_safe(&json!({ "command": cmd })),
                "expected command to remain strictly sequential: `{cmd}`"
            );
        }
        assert!(!tool.is_concurrency_safe(&json!({})));
        assert!(!tool.is_concurrency_safe(&json!({ "command": "ls", "run_in_background": true })));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step34_agent_loop_runs_readonly_bash_calls_concurrently_and_serializes_writes() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use async_trait::async_trait;
        use orangeagent_ai::{
            FinishReason, LlmProvider, Message, ProviderFamily, StreamEvent, VcrInteraction,
            VcrItem, VcrProvider,
        };
        use orangeagent_core::{
            AgentHook, AgentLoop, CompositeHook, HookDecision, HookEvent, HookPhase, LoopConfig,
            SteerQueue, ToolRegistry, TurnOutcome,
        };

        struct ConcurrencyProbeHook {
            in_flight: AtomicUsize,
            max_during_readonly: AtomicUsize,
            active_when_write_started: AtomicUsize,
            completed_before_write: AtomicUsize,
        }

        #[async_trait]
        impl AgentHook for ConcurrencyProbeHook {
            fn name(&self) -> &str {
                "concurrency-probe"
            }

            async fn on_event(&self, event: &HookEvent) -> HookDecision {
                if event.phase == HookPhase::BeforeToolUse
                    && event.tool_name.as_deref() == Some("bash")
                {
                    let cmd = event
                        .payload
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    if cmd.contains('>') {
                        self.active_when_write_started
                            .store(active, Ordering::SeqCst);
                    } else {
                        self.max_during_readonly.fetch_max(active, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                } else if event.phase == HookPhase::AfterToolUse
                    && event.tool_name.as_deref() == Some("bash")
                {
                    let cmd = event
                        .payload
                        .get("arguments")
                        .and_then(|a| a.get("command"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    self.in_flight.fetch_sub(1, Ordering::SeqCst);
                    if !cmd.contains('>') {
                        self.completed_before_write.fetch_add(1, Ordering::SeqCst);
                    }
                }
                HookDecision::PassThrough
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("hello.txt"), "world").expect("write");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let bash = Arc::new(BashTool::new(ws));

        let mut registry = ToolRegistry::new();
        registry.register(bash);

        let probe = Arc::new(ConcurrencyProbeHook {
            in_flight: AtomicUsize::new(0),
            max_during_readonly: AtomicUsize::new(0),
            active_when_write_started: AtomicUsize::new(0),
            completed_before_write: AtomicUsize::new(0),
        });
        let mut hooks = CompositeHook::new();
        hooks.push(Arc::clone(&probe) as Arc<dyn AgentHook>);

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "turn-0".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "b1".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: json!({ "command": "git status" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 1,
                                id: "b2".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 1,
                                json_fragment: json!({ "command": "ls" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 2,
                                id: "b3".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 2,
                                json_fragment: json!({ "command": "echo hi > written.txt" })
                                    .to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "turn-1".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta { text: "ok".into() },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::Stop,
                            },
                        },
                    ],
                },
            ],
            false,
        ));

        let agent = AgentLoop::new(provider, registry, hooks, LoopConfig::new("gpt-4o"));
        let mut messages = vec![Message::user("inspect and write")];
        let outcome = agent
            .run_turn(
                "turn_bash_step34",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert_eq!(
            probe.max_during_readonly.load(Ordering::SeqCst),
            2,
            "`bash(\"git status\")` and `bash(\"ls\")` must run in parallel"
        );
        assert_eq!(
            probe.active_when_write_started.load(Ordering::SeqCst),
            1,
            "redirection write must execute sequentially after parallel batch finishes"
        );
        assert_eq!(probe.completed_before_write.load(Ordering::SeqCst), 2);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("written.txt"))
                .expect("written.txt created")
                .trim(),
            "hi"
        );
    }

    #[tokio::test]
    async fn step36_bash_run_in_background_returns_immediately_and_injects_task_notification() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let steer = SteerQueue::new();
        let tool = BashTool::new(ws).with_steer(steer.clone());

        let start = Instant::now();
        let out = tool
            .execute(
                json!({
                    "command": "sleep 0.15 && echo bg-done",
                    "run_in_background": true
                }),
                &dummy_ctx(),
            )
            .await;
        let elapsed = start.elapsed();

        assert!(!out.is_error, "unexpected error: {}", out.content);
        assert!(
            elapsed < Duration::from_millis(120),
            "background bash should return immediately, took {elapsed:?}"
        );
        let parsed: Value = serde_json::from_str(&out.content).expect("json response");
        let task_id = parsed["task_id"].as_str().expect("task_id").to_owned();
        assert_eq!(parsed["status"], "running");

        let mut drained = Vec::new();
        for _ in 0..40 {
            drained.extend(steer.drain_all());
            if drained
                .iter()
                .any(|m| m.contains("<task_notification") && m.contains("status=\"completed\""))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let notif = drained
            .iter()
            .find(|m| m.contains(&task_id) && m.contains("status=\"completed\""))
            .unwrap_or_else(|| panic!("missing completion <task_notification>, got: {drained:?}"));
        assert!(notif.contains("exit_code=\"0\""), "notif: {notif}");
        assert!(notif.contains("bg-done"), "notif: {notif}");
        assert!(matches!(
            tool.tracker().status(&task_id),
            Some(BackgroundBashStatus::Completed { exit_code: 0 })
        ));
    }

    #[tokio::test]
    async fn step36_bash_background_watchdog_detects_interactive_prompt_and_allows_pgid_stop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let steer = SteerQueue::new();
        let tool = BashTool::new(ws)
            .with_steer(steer.clone())
            .with_watchdog_timeout(Duration::from_millis(50));
        let task_tool = BashTaskTool::new(tool.tracker().clone());

        let out = tool
            .execute(
                json!({
                    "command": "printf 'Proceed? (y/n) '; (trap '' TERM; sleep 30) & echo $! > grandchild.pid; wait",
                    "run_in_background": true
                }),
                &dummy_ctx(),
            )
            .await;
        assert!(!out.is_error, "unexpected error: {}", out.content);
        let parsed: Value = serde_json::from_str(&out.content).expect("json response");
        let task_id = parsed["task_id"].as_str().expect("task_id").to_owned();

        let mut drained = Vec::new();
        for _ in 0..200 {
            drained.extend(steer.drain_all());
            if drained.iter().any(|m| m.contains("status=\"stalled\"")) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let stalled = drained
            .iter()
            .find(|m| m.contains(&task_id) && m.contains("status=\"stalled\""))
            .unwrap_or_else(|| panic!("missing watchdog <task_notification>, got: {drained:?}"));
        assert!(
            stalled.contains("interactive_prompt=\"true\""),
            "expected interactive prompt detection: {stalled}"
        );

        let stop_out = task_tool
            .execute(
                json!({ "action": "stop", "task_id": task_id }),
                &dummy_ctx(),
            )
            .await;
        assert!(!stop_out.is_error, "stop failed: {}", stop_out.content);

        let pid_str = std::fs::read_to_string(dir.path().join("grandchild.pid"))
            .expect("grandchild.pid should exist");
        let pid: i32 = pid_str.trim().parse().expect("valid pid");
        #[cfg(unix)]
        {
            for _ in 0..30 {
                if !is_process_running(pid) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(
                !is_process_running(pid),
                "grandchild process {pid} survived PGID kill!"
            );
        }

        let mut after_stop = Vec::new();
        for _ in 0..60 {
            after_stop.extend(steer.drain_all());
            if after_stop.iter().any(|m| m.contains("status=\"killed\"")) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            after_stop
                .iter()
                .any(|m| m.contains(&task_id) && m.contains("status=\"killed\"")),
            "expected killed notification, got: {after_stop:?}"
        );
    }

    #[tokio::test]
    async fn step36_bash_task_tool_lists_and_queries_status() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws);
        let task_tool = BashTaskTool::new(tool.tracker().clone());

        let out = tool
            .execute(
                json!({
                    "command": "echo working; sleep 5",
                    "run_in_background": true
                }),
                &dummy_ctx(),
            )
            .await;
        assert!(!out.is_error);
        let task_id = serde_json::from_str::<Value>(&out.content).expect("json")["task_id"]
            .as_str()
            .expect("task_id")
            .to_owned();

        tokio::time::sleep(Duration::from_millis(80)).await;

        let list_out = task_tool
            .execute(json!({ "action": "list" }), &dummy_ctx())
            .await;
        assert!(!list_out.is_error);
        assert!(list_out.content.contains(&task_id));

        let status_out = task_tool
            .execute(
                json!({ "action": "status", "task_id": task_id }),
                &dummy_ctx(),
            )
            .await;
        assert!(!status_out.is_error);
        assert!(status_out.content.contains("working"));

        let stop_out = task_tool
            .execute(
                json!({ "action": "stop", "task_id": task_id }),
                &dummy_ctx(),
            )
            .await;
        assert!(!stop_out.is_error);
    }
}
