use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use orangeagent_ai::{LlmProvider, Message, ModelRole, RoleModelProfile, TokenUsage};
use orangeagent_core::{
    AgentLoop, CompositeHook, ConcurrencyMode, ForkSnapshotHandle, LoopConfig, SteerQueue, Tool,
    ToolContext, ToolOutput, ToolRegistry, TurnOutcome,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard, Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use crate::{
    WorkspaceContext, WorktreeLease, WorktreeManager, WorktreeSummary, register_readonly_tools,
};

const DEFAULT_SUBAGENT_MAX_ITERATIONS: usize = 10;
const MAX_SUBAGENT_ITERATIONS: usize = 25;
const DEFAULT_SUBAGENT_TIMEOUT_SECS: u64 = 120;
const DEFAULT_MAX_SYNC_CONCURRENCY: usize = 8;

const READONLY_SUBAGENT_SYSTEM_PROMPT: &str = "\
You are a read-only exploration subagent of OrangeAgent. \
Use `read`, `grep`, and `glob` to inspect the workspace accurately and concisely. \
Never invent file paths or symbol names you did not observe. Summarize findings clearly for the parent agent.";

const WRITE_SUBAGENT_SYSTEM_PROMPT: &str = "\
You are an isolated coding subagent of OrangeAgent. \
Inspect files with `read`/`grep`/`glob` before modifying them with `edit`/`write`, and verify edits with `bash` when helpful. \
Keep changes focused on your assigned task and summarize exact modified files and verification results.";

/// Execution capability mode of a subagent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentMode {
    /// Default mode: mounts only `read`, `grep`, `glob` and prefers [`ModelRole::ExploreSubagent`].
    #[default]
    ReadOnly,
    /// Full core coding tools (`read`, `grep`, `glob`, `write`, `edit`, `bash`) on [`ModelRole::Main`].
    Write,
    /// Prompt-Cache-aligned fork of the parent loop (`system`/`tools`/`model`/`messages`/`thinking`),
    /// cloned `read_tracker`, and parent-terminal approval bubbling via `write_hooks_factory`.
    Fork,
}

impl SubagentMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Write => "write",
            Self::Fork => "fork",
        }
    }
}

/// Workspace isolation mode requested for a subagent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentIsolation {
    /// Reuse the parent workspace path directly (default for `read_only`; serialized lock for `write`).
    None,
    /// Create a temporary detached `git worktree` (default for `write`) so parallel writers never conflict.
    Worktree,
}

impl SubagentIsolation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Worktree => "worktree",
        }
    }
}

/// Lifecycle state tracked for spawned background subagents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BackgroundTaskStatus {
    Queued,
    Running,
    Completed,
    Failed { error: String },
    Cancelled,
}

/// Final report produced when a subagent completes, fails, or is cancelled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundSubagentReport {
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub mode: SubagentMode,
    pub model: String,
    pub status: String,
    pub iterations: usize,
    pub elapsed_ms: u64,
    pub usage: TokenUsage,
    pub output: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<WorktreeSummary>,
}

impl BackgroundSubagentReport {
    /// Format a structured XML-tagged message suitable for `SteerQueue` or `SpineScheduler` injection.
    pub fn format_for_injection(&self) -> String {
        let mut out = String::new();
        let label_attr = self
            .label
            .as_deref()
            .map_or_else(String::new, |l| format!(" label=\"{}\"", escape_attr(l)));
        let _ = writeln!(
            out,
            "<subagent_result task_id=\"{}\"{label_attr} mode=\"{}\" model=\"{}\" status=\"{}\" iterations=\"{}\" elapsed_ms=\"{}\">",
            escape_attr(&self.task_id),
            self.mode.as_str(),
            escape_attr(&self.model),
            escape_attr(&self.status),
            self.iterations,
            self.elapsed_ms,
        );
        if let Some(wt) = &self.worktree {
            let _ = writeln!(
                out,
                "worktree_path: {} (removed={}, dirty={})",
                wt.path.display(),
                wt.removed,
                wt.is_dirty
            );
            if !wt.changed_files.is_empty() {
                let _ = writeln!(out, "changed_files: {}", wt.changed_files.join(", "));
            }
            if !wt.diff_stat.is_empty() {
                let _ = writeln!(out, "diff_stat:\n{}", wt.diff_stat);
            }
        }
        out.push_str(self.output.trim());
        if !self.output.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("</subagent_result>");
        out
    }
}

fn resolve_child_sandbox(
    config: &SubagentRuntimeConfig,
    isolation: SubagentIsolation,
    child_root: &Path,
) -> Option<Arc<orangeagent_sandbox::OsSandbox>> {
    let parent_sb = config.os_sandbox.as_ref()?;
    if isolation == SubagentIsolation::None {
        return Some(Arc::clone(parent_sb));
    }
    let mut policy = match parent_sb.plan().profile {
        orangeagent_sandbox::SandboxProfile::WorkspaceOffline => {
            orangeagent_sandbox::SandboxPolicy::workspace_offline(child_root)
        }
        orangeagent_sandbox::SandboxProfile::DependencyInstall => {
            orangeagent_sandbox::SandboxPolicy::dependency_install(child_root)
        }
        orangeagent_sandbox::SandboxProfile::ReadOnly => {
            orangeagent_sandbox::SandboxPolicy::read_only(child_root)
        }
    };
    policy.mode = parent_sb.plan().mode;
    match orangeagent_sandbox::OsSandbox::new(&policy) {
        Ok(sb) => Some(Arc::new(sb)),
        Err(_) => Some(Arc::clone(parent_sb)),
    }
}

fn escape_attr(raw: &str) -> String {
    raw.replace(['"', '<', '>'], "_")
}

/// Decoupled scheduling/injection sink for `background = true` subagents.
///
/// Implemented in `orangeagent-harness` via [`ChannelSubagentSink`] for lightweight local runs,
/// and in `orangeagent-cli` via `SpineSubagentSink` / `TuiSubagentSink` wired to `OriginPools`
/// and `SpineScheduler`, preserving the strict DAG (`harness` never depends on `spine`).
#[async_trait]
pub trait BackgroundSubagentSink: Send + Sync {
    /// Acquire a background execution slot (e.g. `OriginPools::acquire(Origin::Subagent)`).
    async fn acquire_slot(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Send + Sync>, String>;

    /// Deliver a finished background subagent report back to the parent session/frontend.
    async fn deliver_result(&self, report: BackgroundSubagentReport) -> Result<(), String>;
}

/// Default harness-local [`BackgroundSubagentSink`] forwarding reports to [`SteerQueue`]
/// and/or an unbounded observer channel while bounding background concurrency with a semaphore.
#[derive(Clone)]
pub struct ChannelSubagentSink {
    sem: Arc<Semaphore>,
    steer: Option<SteerQueue>,
    report_tx: Option<mpsc::UnboundedSender<BackgroundSubagentReport>>,
}

impl ChannelSubagentSink {
    pub fn new(
        max_concurrency: usize,
        steer: Option<SteerQueue>,
        report_tx: Option<mpsc::UnboundedSender<BackgroundSubagentReport>>,
    ) -> Self {
        Self {
            sem: Arc::new(Semaphore::new(max_concurrency.max(1))),
            steer,
            report_tx,
        }
    }
}

#[async_trait]
impl BackgroundSubagentSink for ChannelSubagentSink {
    async fn acquire_slot(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Send + Sync>, String> {
        if cancel.is_cancelled() {
            return Err("background subagent cancelled before slot acquisition".to_owned());
        }
        let sem = Arc::clone(&self.sem);
        let permit = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err("background subagent cancelled waiting for slot".to_owned()),
            res = sem.acquire_owned() => res.map_err(|_| "background subagent semaphore closed".to_owned())?,
        };
        Ok(Box::new(permit))
    }

    async fn deliver_result(&self, report: BackgroundSubagentReport) -> Result<(), String> {
        if let Some(steer) = &self.steer {
            steer.push(report.format_for_injection());
        }
        if let Some(tx) = &self.report_tx {
            tx.send(report)
                .map_err(|err| format!("failed to deliver background subagent report: {err}"))?;
        }
        Ok(())
    }
}

/// Thread-safe registry tracking background subagent task states.
#[derive(Debug, Default, Clone)]
pub struct SubagentTracker {
    states: Arc<StdMutex<BTreeMap<String, BackgroundTaskStatus>>>,
}

impl SubagentTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&self, task_id: impl Into<String>, status: BackgroundTaskStatus) {
        self.states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(task_id.into(), status);
    }

    pub fn status(&self, task_id: &str) -> Option<BackgroundTaskStatus> {
        self.states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(task_id)
            .cloned()
    }

    pub fn snapshot(&self) -> BTreeMap<String, BackgroundTaskStatus> {
        self.states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// Optional factory building safety/approval hooks for write-capable child subagents.
pub type SubagentHooksFactory =
    Arc<dyn Fn(&Path, CancellationToken) -> CompositeHook + Send + Sync>;

/// Dependency injection bundle for [`SubagentTool`].
#[derive(Clone)]
pub struct SubagentRuntimeConfig {
    pub workspace: WorkspaceContext,
    pub main_provider: Arc<dyn LlmProvider>,
    pub explore_provider: Option<Arc<dyn LlmProvider>>,
    pub model_profile: RoleModelProfile,
    pub worktree_manager: Arc<WorktreeManager>,
    pub background_sink: Option<Arc<dyn BackgroundSubagentSink>>,
    pub background_cancel: CancellationToken,
    pub write_hooks_factory: Option<SubagentHooksFactory>,
    pub fork_snapshot: Option<ForkSnapshotHandle>,
    pub os_sandbox: Option<Arc<orangeagent_sandbox::OsSandbox>>,
    pub default_max_iterations: usize,
    pub default_timeout: Duration,
    pub max_sync_concurrency: usize,
}

impl SubagentRuntimeConfig {
    pub fn new(
        workspace: WorkspaceContext,
        main_provider: Arc<dyn LlmProvider>,
        model_profile: RoleModelProfile,
    ) -> Self {
        let worktree_manager = Arc::new(WorktreeManager::with_defaults(workspace.root()));
        Self {
            workspace,
            main_provider,
            explore_provider: None,
            model_profile,
            worktree_manager,
            background_sink: None,
            background_cancel: CancellationToken::new(),
            write_hooks_factory: None,
            fork_snapshot: None,
            os_sandbox: None,
            default_max_iterations: DEFAULT_SUBAGENT_MAX_ITERATIONS,
            default_timeout: Duration::from_secs(DEFAULT_SUBAGENT_TIMEOUT_SECS),
            max_sync_concurrency: DEFAULT_MAX_SYNC_CONCURRENCY,
        }
    }

    #[must_use]
    pub fn with_explore_provider(mut self, provider: Arc<dyn LlmProvider>) -> Self {
        self.explore_provider = Some(provider);
        self
    }

    #[must_use]
    pub fn with_worktree_manager(mut self, manager: Arc<WorktreeManager>) -> Self {
        self.worktree_manager = manager;
        self
    }

    #[must_use]
    pub fn with_background_sink(mut self, sink: Arc<dyn BackgroundSubagentSink>) -> Self {
        self.background_sink = Some(sink);
        self
    }

    #[must_use]
    pub fn with_background_cancel(mut self, cancel: CancellationToken) -> Self {
        self.background_cancel = cancel;
        self
    }

    #[must_use]
    pub fn with_write_hooks_factory(mut self, factory: SubagentHooksFactory) -> Self {
        self.write_hooks_factory = Some(factory);
        self
    }

    #[must_use]
    pub fn with_fork_snapshot(mut self, handle: ForkSnapshotHandle) -> Self {
        self.fork_snapshot = Some(handle);
        self
    }

    #[must_use]
    pub fn with_sandbox(mut self, sandbox: Arc<orangeagent_sandbox::OsSandbox>) -> Self {
        self.os_sandbox = Some(sandbox);
        self
    }

    #[must_use]
    pub fn with_default_max_iterations(mut self, max_iterations: usize) -> Self {
        self.default_max_iterations = max_iterations.clamp(1, MAX_SUBAGENT_ITERATIONS);
        self
    }

    #[must_use]
    pub fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout.max(Duration::from_millis(50));
        self
    }

    #[must_use]
    pub fn with_max_sync_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_sync_concurrency = max_concurrency.max(1);
        self
    }
}

/// Dual-mode subagent launcher (`ConcurrencyMode::ReadOnlyParallel`).
///
/// - Synchronous (`background = false`, default): runs multiple read-only explorers or isolated
///   worktree writers concurrently inside the parent turn via `join_all`.
/// - Asynchronous (`background = true`): enqueues onto [`BackgroundSubagentSink`] (e.g.
///   `OriginPools(Origin::Subagent)` + `SpineScheduler` `BusyPolicy::Inject`), returns `task_id`
///   immediately, and survives parent turn completion.
/// - Child subagents have depth fixed at 1 (never receive `subagent` or `ask_user`).
pub struct SubagentTool {
    config: Arc<SubagentRuntimeConfig>,
    next_task_seq: Arc<AtomicU64>,
    sync_semaphore: Arc<Semaphore>,
    direct_write_lock: Arc<AsyncMutex<()>>,
    tracker: SubagentTracker,
}

impl SubagentTool {
    pub fn new(config: SubagentRuntimeConfig) -> Self {
        let sync_semaphore = Arc::new(Semaphore::new(config.max_sync_concurrency.max(1)));
        Self {
            config: Arc::new(config),
            next_task_seq: Arc::new(AtomicU64::new(1)),
            sync_semaphore,
            direct_write_lock: Arc::new(AsyncMutex::new(())),
            tracker: SubagentTracker::new(),
        }
    }

    pub fn tracker(&self) -> &SubagentTracker {
        &self.tracker
    }

    fn allocate_task_id(&self) -> String {
        let seq = self.next_task_seq.fetch_add(1, Ordering::Relaxed);
        format!("subagent-{seq}")
    }
}

#[derive(Debug, Deserialize)]
struct SubagentArgs {
    task: String,
    #[serde(default)]
    mode: SubagentMode,
    #[serde(default)]
    isolation: Option<SubagentIsolation>,
    #[serde(default)]
    background: bool,
    #[serde(default)]
    max_iterations: Option<usize>,
    #[serde(default)]
    label: Option<String>,
}

struct CapturedForkState {
    snapshot: Option<orangeagent_core::ForkParentSnapshot>,
    read_tracker: crate::ReadFileTracker,
}

struct SubagentJobSpec {
    task_id: String,
    label: Option<String>,
    task: String,
    mode: SubagentMode,
    isolation: SubagentIsolation,
    max_iterations: usize,
    captured_fork: Option<CapturedForkState>,
}

#[async_trait]
impl Tool for SubagentTool {
    fn name(&self) -> &str {
        "subagent"
    }

    fn description(&self) -> &str {
        "Spawn a focused child subagent (default: parallel read-only exploration; optional `mode=write` with `git worktree` isolation and `background=true` async completion)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Self-contained instruction and expected deliverable for the subagent."
                },
                "mode": {
                    "type": "string",
                    "enum": ["read_only", "write", "fork"],
                    "description": "Tool & model tier (`read_only`: read/grep/glob + explore model; `write`: core coding tools + main model; `fork`: inherit parent 5-item Prompt Cache prefix + cloned read_tracker + parent approval hooks). Default: `read_only`."
                },
                "isolation": {
                    "type": "string",
                    "enum": ["none", "worktree"],
                    "description": "Workspace isolation (`none` default for read_only; `worktree` default for write to avoid file edit conflicts)."
                },
                "background": {
                    "type": "boolean",
                    "description": "When true, immediately return `task_id` and inject results asynchronously on completion."
                },
                "max_iterations": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SUBAGENT_ITERATIONS,
                    "description": "Maximum child ReAct iterations (default: 10, max: 25)."
                },
                "label": {
                    "type": "string",
                    "description": "Short human-readable tag for logs and worktree naming."
                }
            },
            "required": ["task"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ReadOnlyParallel
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        if args
            .get("background")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return false;
        }
        let mode = args
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("read_only");
        let isolation = args.get("isolation").and_then(Value::as_str);
        match mode {
            // Fork defaults to `isolation: "none"` (shared parent workspace) and can write.
            "fork" => matches!(isolation, Some("worktree")),
            // Write defaults to `isolation: "worktree"`; only unsafe when explicitly `none`.
            "write" => !matches!(isolation, Some("none")),
            _ => true,
        }
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        let parsed: SubagentArgs = match serde_json::from_value(args) {
            Ok(args) => args,
            Err(err) => {
                return ToolOutput::error(format!("invalid arguments for `subagent`: {err}"));
            }
        };

        let task = parsed.task.trim().to_owned();
        if task.is_empty() {
            return ToolOutput::error("`subagent` requires a non-empty `task`.");
        }

        let isolation = parsed.isolation.unwrap_or(match parsed.mode {
            SubagentMode::ReadOnly | SubagentMode::Fork => SubagentIsolation::None,
            SubagentMode::Write => SubagentIsolation::Worktree,
        });
        let label = parsed
            .label
            .map(|l| l.trim().to_owned())
            .filter(|l| !l.is_empty());
        let max_iterations = parsed
            .max_iterations
            .unwrap_or(self.config.default_max_iterations)
            .clamp(1, MAX_SUBAGENT_ITERATIONS);

        let captured_fork = (parsed.mode == SubagentMode::Fork).then(|| CapturedForkState {
            snapshot: self
                .config
                .fork_snapshot
                .as_ref()
                .and_then(ForkSnapshotHandle::get),
            read_tracker: self.config.workspace.read_tracker().snapshot_clone(),
        });

        let job = SubagentJobSpec {
            task_id: self.allocate_task_id(),
            label,
            task,
            mode: parsed.mode,
            isolation,
            max_iterations,
            captured_fork,
        };

        if parsed.background {
            return self.launch_background(job);
        }

        self.run_sync(job, &ctx.cancel).await
    }
}

impl SubagentTool {
    async fn run_sync(
        &self,
        job: SubagentJobSpec,
        parent_cancel: &CancellationToken,
    ) -> ToolOutput {
        if parent_cancel.is_cancelled() {
            return ToolOutput::error("subagent cancelled before starting.");
        }

        let sem = Arc::clone(&self.sync_semaphore);
        let _permit = tokio::select! {
            biased;
            () = parent_cancel.cancelled() => return ToolOutput::error("subagent cancelled while queued."),
            res = sem.acquire_owned() => match res {
                Ok(p) => p,
                Err(_) => return ToolOutput::error("subagent concurrency limiter closed."),
            }
        };

        let child_cancel = parent_cancel.child_token();
        let report = execute_job(&self.config, &self.direct_write_lock, &job, child_cancel).await;
        format_sync_output(&report, job.isolation)
    }

    fn launch_background(&self, job: SubagentJobSpec) -> ToolOutput {
        let Some(sink) = self.config.background_sink.as_ref().map(Arc::clone) else {
            return ToolOutput::error(
                "background subagent execution is unavailable (no BackgroundSubagentSink configured).",
            );
        };

        let (_, target) = select_provider_and_target(&self.config, job.mode);
        let queued_payload = json!({
            "task_id": job.task_id,
            "label": job.label,
            "status": "queued_background",
            "mode": job.mode,
            "isolation": job.isolation,
            "model": target.model,
        });

        self.tracker
            .set(job.task_id.clone(), BackgroundTaskStatus::Queued);
        let tracker = self.tracker.clone();
        let config = Arc::clone(&self.config);
        let write_lock = Arc::clone(&self.direct_write_lock);
        let bg_cancel = self.config.background_cancel.child_token();

        tokio::spawn(async move {
            let slot = match sink.acquire_slot(&bg_cancel).await {
                Ok(slot) => slot,
                Err(err) => {
                    let status = if bg_cancel.is_cancelled() {
                        BackgroundTaskStatus::Cancelled
                    } else {
                        BackgroundTaskStatus::Failed { error: err.clone() }
                    };
                    tracker.set(job.task_id.clone(), status);
                    let report = make_error_report(
                        &job,
                        select_provider_and_target(&config, job.mode)
                            .1
                            .model
                            .clone(),
                        "cancelled",
                        err,
                        0,
                        None,
                    );
                    let _ = sink.deliver_result(report).await;
                    return;
                }
            };

            tracker.set(job.task_id.clone(), BackgroundTaskStatus::Running);
            let report = execute_job(&config, &write_lock, &job, bg_cancel.clone()).await;
            drop(slot);

            let final_state = if report.status == "cancelled" || bg_cancel.is_cancelled() {
                BackgroundTaskStatus::Cancelled
            } else if report.is_error {
                BackgroundTaskStatus::Failed {
                    error: report.output.clone(),
                }
            } else {
                BackgroundTaskStatus::Completed
            };
            tracker.set(job.task_id.clone(), final_state);
            let _ = sink.deliver_result(report).await;
        });

        ToolOutput::ok(
            serde_json::to_string_pretty(&queued_payload)
                .unwrap_or_else(|_| queued_payload.to_string()),
        )
    }
}

async fn execute_job(
    config: &SubagentRuntimeConfig,
    direct_write_lock: &Arc<AsyncMutex<()>>,
    job: &SubagentJobSpec,
    job_cancel: CancellationToken,
) -> BackgroundSubagentReport {
    let started = Instant::now();
    let (provider, target) = select_provider_and_target(config, job.mode);
    let model = target.model.clone();

    let captured_read_tracker = job.captured_fork.as_ref().map(|c| &c.read_tracker);
    let (child_ws, lease, direct_guard) = match prepare_child_workspace(
        config,
        direct_write_lock,
        job.mode,
        job.isolation,
        job.label.as_deref(),
        captured_read_tracker,
    )
    .await
    {
        Ok(prep) => prep,
        Err(err) => {
            return make_error_report(job, model, "failed", err, elapsed_ms(&started), None);
        }
    };

    let (registry, hooks, loop_cfg, mut messages) = build_child_runtime(
        config,
        job,
        child_ws,
        &model,
        target.max_tokens,
        &job_cancel,
    );

    let agent = AgentLoop::new(provider, registry, hooks, loop_cfg);
    let steer = SteerQueue::new();

    let outcome_res = tokio::time::timeout(
        config.default_timeout,
        agent.run_turn(
            job.task_id.clone(),
            &mut messages,
            &steer,
            None,
            job_cancel.clone(),
        ),
    )
    .await;

    drop(direct_guard);

    let wt_summary = if let Some(lease_ref) = &lease {
        match config
            .worktree_manager
            .inspect_and_finalize(lease_ref)
            .await
        {
            Ok(summary) => Some(summary),
            Err(err) => {
                if outcome_res.is_ok() {
                    let msg = format!("worktree finalization failed: {err}");
                    return make_error_report(
                        job,
                        model,
                        "failed",
                        msg,
                        elapsed_ms(&started),
                        None,
                    );
                }
                None
            }
        }
    } else {
        None
    };

    if let Ok(outcome) = outcome_res {
        return report_from_outcome(job, model, outcome, elapsed_ms(&started), wt_summary);
    }

    job_cancel.cancel();
    make_error_report(
        job,
        model,
        "timed_out",
        format!(
            "subagent timed out after {}ms",
            config.default_timeout.as_millis()
        ),
        elapsed_ms(&started),
        wt_summary,
    )
}

async fn prepare_child_workspace(
    config: &SubagentRuntimeConfig,
    direct_write_lock: &Arc<AsyncMutex<()>>,
    mode: SubagentMode,
    isolation: SubagentIsolation,
    label: Option<&str>,
    captured_read_tracker: Option<&crate::ReadFileTracker>,
) -> Result<
    (
        WorkspaceContext,
        Option<WorktreeLease>,
        Option<OwnedMutexGuard<()>>,
    ),
    String,
> {
    match isolation {
        SubagentIsolation::Worktree => {
            let lease = config
                .worktree_manager
                .create(label)
                .await
                .map_err(|err| format!("failed to allocate git worktree isolation: {err}"))?;
            let mut ws = WorkspaceContext::new(&lease.path).map_err(|err| {
                format!(
                    "failed to open isolated worktree `{}`: {err}",
                    lease.path.display()
                )
            })?;
            if !config.workspace.extra_read_roots().is_empty() {
                ws = ws.with_extra_read_roots(config.workspace.extra_read_roots().iter().cloned());
            }
            if mode == SubagentMode::Fork {
                let source = captured_read_tracker.unwrap_or_else(|| config.workspace.read_tracker());
                let cloned = source.snapshot_clone_remapped(config.workspace.root(), ws.root());
                ws = ws.with_read_tracker(cloned);
            }
            Ok((ws, Some(lease), None))
        }
        SubagentIsolation::None => {
            let guard = if matches!(mode, SubagentMode::Write | SubagentMode::Fork) {
                Some(Arc::clone(direct_write_lock).lock_owned().await)
            } else {
                None
            };
            let mut ws = WorkspaceContext::new(config.workspace.root()).map_err(|err| {
                format!(
                    "failed to bind subagent workspace `{}`: {err}",
                    config.workspace.root().display()
                )
            })?;
            if !config.workspace.extra_read_roots().is_empty() {
                ws = ws.with_extra_read_roots(config.workspace.extra_read_roots().iter().cloned());
            }
            if mode == SubagentMode::Fork {
                let source = captured_read_tracker.unwrap_or_else(|| config.workspace.read_tracker());
                ws = ws.with_read_tracker(source.snapshot_clone());
            }
            Ok((ws, None, guard))
        }
    }
}

fn select_provider_and_target(
    config: &SubagentRuntimeConfig,
    mode: SubagentMode,
) -> (Arc<dyn LlmProvider>, &orangeagent_ai::ModelTarget) {
    match mode {
        SubagentMode::ReadOnly => {
            let provider = config
                .explore_provider
                .as_ref()
                .map_or_else(|| Arc::clone(&config.main_provider), Arc::clone);
            (
                provider,
                config.model_profile.target_for(ModelRole::ExploreSubagent),
            )
        }
        SubagentMode::Write | SubagentMode::Fork => (
            Arc::clone(&config.main_provider),
            config.model_profile.target_for(ModelRole::Main),
        ),
    }
}

struct ForkDepthGuardTool {
    inner: Arc<dyn Tool>,
}

#[async_trait]
impl Tool for ForkDepthGuardTool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn description(&self) -> &str {
        self.inner.description()
    }

    fn parameters_schema(&self) -> Value {
        self.inner.parameters_schema()
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        self.inner.concurrency_mode()
    }

    fn definition(&self) -> orangeagent_ai::ToolDefinition {
        self.inner.definition()
    }

    async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
        ToolOutput::error(
            "nested `subagent` calls are disabled inside a forked subagent (depth=1).",
        )
    }
}

fn build_child_runtime(
    config: &SubagentRuntimeConfig,
    job: &SubagentJobSpec,
    child_ws: WorkspaceContext,
    default_model: &str,
    default_max_tokens: Option<u32>,
    job_cancel: &CancellationToken,
) -> (ToolRegistry, CompositeHook, LoopConfig, Vec<Message>) {
    let mut registry = ToolRegistry::new();
    let root = child_ws.root().to_path_buf();
    let hooks = match job.mode {
        SubagentMode::ReadOnly => {
            register_readonly_tools(&mut registry, child_ws);
            CompositeHook::new()
        }
        SubagentMode::Write | SubagentMode::Fork => {
            let child_sandbox = resolve_child_sandbox(config, job.isolation, &root);
            crate::register_core_tools_with_sandbox(&mut registry, child_ws, child_sandbox);
            config
                .write_hooks_factory
                .as_ref()
                .map_or_else(CompositeHook::new, |factory| {
                    factory(&root, job_cancel.clone())
                })
        }
    };

    let fork_snap = if job.mode == SubagentMode::Fork {
        match &job.captured_fork {
            Some(captured) => captured.snapshot.clone(),
            None => config
                .fork_snapshot
                .as_ref()
                .and_then(ForkSnapshotHandle::get),
        }
    } else {
        None
    };

    if let Some(snap) = fork_snap {
        for (name, tool) in snap.registry.iter() {
            if name == "compact" {
                continue;
            }
            if name == "subagent" {
                registry.register(Arc::new(ForkDepthGuardTool {
                    inner: Arc::clone(tool),
                }));
            } else if registry.get(name).is_none() {
                registry.register(Arc::clone(tool));
            }
        }
        let mut loop_cfg = LoopConfig::new(snap.model);
        loop_cfg.system = snap.system;
        loop_cfg.max_iterations = job.max_iterations;
        loop_cfg.max_tokens = snap.max_tokens;
        loop_cfg.temperature = snap.temperature;
        let mut messages = snap.messages;
        messages.push(Message::user(job.task.clone()));
        return (registry, hooks, loop_cfg, messages);
    }

    let mut loop_cfg = LoopConfig::new(default_model);
    loop_cfg.system = Some(match job.mode {
        SubagentMode::ReadOnly => READONLY_SUBAGENT_SYSTEM_PROMPT.to_owned(),
        SubagentMode::Write | SubagentMode::Fork => WRITE_SUBAGENT_SYSTEM_PROMPT.to_owned(),
    });
    loop_cfg.max_iterations = job.max_iterations;
    loop_cfg.max_tokens = default_max_tokens;
    let messages = vec![Message::user(job.task.clone())];
    (registry, hooks, loop_cfg, messages)
}

fn report_from_outcome(
    job: &SubagentJobSpec,
    model: String,
    outcome: TurnOutcome,
    elapsed_ms: u64,
    worktree: Option<WorktreeSummary>,
) -> BackgroundSubagentReport {
    match outcome {
        TurnOutcome::Completed {
            final_text,
            iterations,
            total_usage,
        } => BackgroundSubagentReport {
            task_id: job.task_id.clone(),
            label: job.label.clone(),
            mode: job.mode,
            model,
            status: "completed".to_owned(),
            iterations,
            elapsed_ms,
            usage: total_usage,
            output: if final_text.trim().is_empty() {
                "(subagent completed with empty output)".to_owned()
            } else {
                final_text
            },
            is_error: false,
            worktree,
        },
        TurnOutcome::Interrupted {
            reason,
            iterations,
            total_usage,
        } => BackgroundSubagentReport {
            task_id: job.task_id.clone(),
            label: job.label.clone(),
            mode: job.mode,
            model,
            status: "cancelled".to_owned(),
            iterations,
            elapsed_ms,
            usage: total_usage,
            output: format!("subagent interrupted: {reason}"),
            is_error: true,
            worktree,
        },
        TurnOutcome::Failed {
            error,
            iterations,
            total_usage,
        } => BackgroundSubagentReport {
            task_id: job.task_id.clone(),
            label: job.label.clone(),
            mode: job.mode,
            model,
            status: "failed".to_owned(),
            iterations,
            elapsed_ms,
            usage: total_usage,
            output: format!("subagent failed: {error}"),
            is_error: true,
            worktree,
        },
    }
}

fn make_error_report(
    job: &SubagentJobSpec,
    model: String,
    status: &str,
    output: String,
    elapsed_ms: u64,
    worktree: Option<WorktreeSummary>,
) -> BackgroundSubagentReport {
    BackgroundSubagentReport {
        task_id: job.task_id.clone(),
        label: job.label.clone(),
        mode: job.mode,
        model,
        status: status.to_owned(),
        iterations: 0,
        elapsed_ms,
        usage: TokenUsage::default(),
        output,
        is_error: true,
        worktree,
    }
}

fn format_sync_output(
    report: &BackgroundSubagentReport,
    isolation: SubagentIsolation,
) -> ToolOutput {
    let payload = json!({
        "task_id": report.task_id,
        "label": report.label,
        "mode": report.mode,
        "isolation": isolation,
        "model": report.model,
        "status": report.status,
        "iterations": report.iterations,
        "elapsed_ms": report.elapsed_ms,
        "usage": report.usage,
        "output": report.output,
        "worktree": report.worktree,
    });
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    if report.is_error {
        ToolOutput::error(text)
    } else {
        ToolOutput::ok(text)
    }
}

fn elapsed_ms(started: &Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use orangeagent_ai::{
        AiError, EventStream, FinishReason, ModelTarget, ProviderFamily, ProviderRequest,
        StreamEvent, stream_from_events,
    };
    use tokio::process::Command;

    use super::*;
    use crate::WorktreeConfig;

    #[derive(Clone)]
    struct RecordedReq {
        model: String,
        tool_names: Vec<String>,
    }

    struct ExploreMockProvider {
        delay: Duration,
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
        recorded: Arc<StdMutex<Vec<RecordedReq>>>,
    }

    impl ExploreMockProvider {
        fn new(delay: Duration) -> Self {
            Self {
                delay,
                in_flight: AtomicUsize::new(0),
                peak_in_flight: AtomicUsize::new(0),
                recorded: Arc::new(StdMutex::new(Vec::new())),
            }
        }
    }

    #[async_trait]
    impl LlmProvider for ExploreMockProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<EventStream, AiError> {
            let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(current, Ordering::SeqCst);

            let tool_names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
            let last_msg = req
                .messages
                .last()
                .map_or_else(String::new, Message::text_content);
            self.recorded
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(RecordedReq {
                    model: req.model.clone(),
                    tool_names,
                });

            tokio::select! {
                () = cancel.cancelled() => {
                    self.in_flight.fetch_sub(1, Ordering::SeqCst);
                    return Err(AiError::Cancelled);
                }
                () = tokio::time::sleep(self.delay) => {}
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);

            Ok(stream_from_events(
                vec![
                    Ok(StreamEvent::TextDelta {
                        text: format!("explored: {last_msg}"),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ],
                cancel,
            ))
        }
    }

    struct ParentParallelSubagentProvider {
        step: AtomicUsize,
        subagent_calls: usize,
        recorded_final_msgs: Arc<StdMutex<Vec<String>>>,
    }

    #[async_trait]
    impl LlmProvider for ParentParallelSubagentProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<EventStream, AiError> {
            let turn = self.step.fetch_add(1, Ordering::SeqCst);
            if turn == 0 {
                let mut events = Vec::new();
                for idx in 0..self.subagent_calls {
                    events.push(Ok(StreamEvent::ToolCallStart {
                        index: idx,
                        id: format!("call_{idx}"),
                        name: "subagent".to_owned(),
                    }));
                    events.push(Ok(StreamEvent::ToolCallArgsDelta {
                        index: idx,
                        json_fragment: json!({
                            "task": format!("inspect module #{idx}"),
                            "mode": "read_only",
                            "label": format!("exp-{idx}")
                        })
                        .to_string(),
                    }));
                }
                events.push(Ok(StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                }));
                Ok(stream_from_events(events, cancel))
            } else {
                let collected: Vec<String> =
                    req.messages.iter().map(Message::text_content).collect();
                *self
                    .recorded_final_msgs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = collected;
                Ok(stream_from_events(
                    vec![
                        Ok(StreamEvent::TextDelta {
                            text: "All 4 parallel explorations summarized.".to_owned(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::Stop,
                        }),
                    ],
                    cancel,
                ))
            }
        }
    }

    #[tokio::test]
    async fn parallel_readonly_subagents_achieve_at_least_2x_speedup_and_use_explore_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("README.md"), "# OrangeAgent\n").expect("seed");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");

        let parent_provider = Arc::new(ParentParallelSubagentProvider {
            step: AtomicUsize::new(0),
            subagent_calls: 4,
            recorded_final_msgs: Arc::new(StdMutex::new(Vec::new())),
        });
        let explore_provider = Arc::new(ExploreMockProvider::new(Duration::from_millis(80)));

        let profile = RoleModelProfile {
            main: ModelTarget::new(ProviderFamily::OpenAiChat, "main-smart-model"),
            explore_subagent: Some(ModelTarget::new(
                ProviderFamily::OpenAiChat,
                "fast-explore-model",
            )),
            compactor: None,
            fallbacks: Vec::new(),
        };

        let sub_cfg = SubagentRuntimeConfig::new(ws.clone(), parent_provider.clone(), profile)
            .with_explore_provider(explore_provider.clone());
        let sub_tool = Arc::new(SubagentTool::new(sub_cfg));

        let mut registry = ToolRegistry::new();
        register_readonly_tools(&mut registry, ws);
        registry.register(sub_tool);

        let agent = AgentLoop::new(
            parent_provider.clone(),
            registry,
            CompositeHook::new(),
            LoopConfig::new("main-smart-model"),
        );

        let mut messages = vec![Message::user("Explore 4 areas")];
        let started = Instant::now();
        let outcome = agent
            .run_turn(
                "turn-par",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        let wall_ms = started.elapsed().as_millis();

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        // Sequential would be >= 320ms; parallel must be > 2x faster (target < 220ms).
        assert!(
            wall_ms < 220,
            "expected >=2x parallel speedup (<220ms vs 320ms sequential), actual {wall_ms}ms"
        );
        assert!(
            explore_provider.peak_in_flight.load(Ordering::SeqCst) >= 3,
            "expected concurrent in-flight subagents >= 3"
        );

        let recorded = explore_provider
            .recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(recorded.len(), 4);
        for req in recorded.iter() {
            assert_eq!(req.model, "fast-explore-model");
            assert_eq!(req.tool_names, vec!["glob", "grep", "read"]);
        }
    }

    async fn git_exec(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(dir)
            .args(args)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@orangeagent.local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@orangeagent.local")
            .env("GIT_TERMINAL_PROMPT", "0")
            .output()
            .await
            .expect("git");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    struct ConcurrentWriterSubagentMock;

    #[async_trait]
    impl LlmProvider for ConcurrentWriterSubagentMock {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<EventStream, AiError> {
            let tool_names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
            assert!(
                !tool_names
                    .iter()
                    .any(|t| t == "subagent" || t == "ask_user")
            );

            // Step 1 of child: read src/lib.rs; Step 2: write new content; Step 3: conclude.
            let msg_count = req.messages.len();
            if msg_count == 1 {
                return Ok(stream_from_events(
                    vec![
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "r1".to_owned(),
                            name: "read".to_owned(),
                        }),
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: json!({ "path": "src/lib.rs" }).to_string(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::ToolCalls,
                        }),
                    ],
                    cancel,
                ));
            }
            if msg_count == 3 {
                let first_task = req.messages[0].text_content();
                let replacement = if first_task.contains("writer-A") {
                    "pub fn answer() -> i32 { 111 }\n"
                } else {
                    "pub fn answer() -> i32 { 222 }\n"
                };
                return Ok(stream_from_events(
                    vec![
                        Ok(StreamEvent::ToolCallStart {
                            index: 0,
                            id: "w1".to_owned(),
                            name: "write".to_owned(),
                        }),
                        Ok(StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: json!({
                                "path": "src/lib.rs",
                                "content": replacement
                            })
                            .to_string(),
                        }),
                        Ok(StreamEvent::Done {
                            reason: FinishReason::ToolCalls,
                        }),
                    ],
                    cancel,
                ));
            }
            Ok(stream_from_events(
                vec![
                    Ok(StreamEvent::TextDelta {
                        text: "edited src/lib.rs in isolated worktree".to_owned(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ],
                cancel,
            ))
        }
    }

    #[tokio::test]
    async fn concurrent_worktree_write_subagents_have_zero_conflicts_and_leave_main_clean() {
        let dir = tempfile::tempdir().expect("tempdir");
        let repo = dir.path().join("repo");
        let wt_base = dir.path().join("wt");
        std::fs::create_dir_all(repo.join("src")).expect("mkdir");
        std::fs::write(repo.join("src/lib.rs"), "pub fn answer() -> i32 { 0 }\n").expect("write");
        git_exec(&repo, &["init"]).await;
        git_exec(&repo, &["add", "."]).await;
        git_exec(&repo, &["commit", "-m", "init"]).await;

        let ws = WorkspaceContext::new(&repo).expect("ws");
        let wt_mgr = Arc::new(WorktreeManager::new(
            &repo,
            WorktreeConfig::default_for_workspace(&repo).with_base_dir(&wt_base),
        ));
        let provider = Arc::new(ConcurrentWriterSubagentMock);
        let profile =
            RoleModelProfile::single(ModelTarget::new(ProviderFamily::OpenAiChat, "main-coder"));

        let tool = SubagentTool::new(
            SubagentRuntimeConfig::new(ws, provider, profile).with_worktree_manager(wt_mgr.clone()),
        );

        let ctx_a = ToolContext {
            turn_id: "t".to_owned(),
            call_id: "ca".to_owned(),
            cancel: CancellationToken::new(),
        };
        let ctx_b = ToolContext {
            turn_id: "t".to_owned(),
            call_id: "cb".to_owned(),
            cancel: CancellationToken::new(),
        };

        let (out_a, out_b) = tokio::join!(
            tool.execute(
                json!({
                    "task": "writer-A: update src/lib.rs to 111",
                    "mode": "write",
                    "isolation": "worktree",
                    "label": "writer-a"
                }),
                &ctx_a
            ),
            tool.execute(
                json!({
                    "task": "writer-B: update src/lib.rs to 222",
                    "mode": "write",
                    "isolation": "worktree",
                    "label": "writer-b"
                }),
                &ctx_b
            )
        );

        assert!(!out_a.is_error, "writer A failed: {}", out_a.content);
        assert!(!out_b.is_error, "writer B failed: {}", out_b.content);

        let json_a: Value = serde_json::from_str(&out_a.content).expect("json A");
        let json_b: Value = serde_json::from_str(&out_b.content).expect("json B");
        let wt_a = json_a["worktree"]["path"].as_str().expect("wt A path");
        let wt_b = json_b["worktree"]["path"].as_str().expect("wt B path");
        assert_ne!(wt_a, wt_b);
        assert_eq!(json_a["worktree"]["changed_files"], json!(["src/lib.rs"]));
        assert_eq!(json_b["worktree"]["changed_files"], json!(["src/lib.rs"]));
        assert!(
            std::fs::read_to_string(Path::new(wt_a).join("src/lib.rs"))
                .expect("read wt_a")
                .contains("111")
        );
        assert!(
            std::fs::read_to_string(Path::new(wt_b).join("src/lib.rs"))
                .expect("read wt_b")
                .contains("222")
        );

        // Main workspace remains completely untouched.
        assert_eq!(
            std::fs::read_to_string(repo.join("src/lib.rs")).expect("read main"),
            "pub fn answer() -> i32 { 0 }\n"
        );

        assert_eq!(wt_mgr.cleanup_all().await, 2);
    }

    #[tokio::test]
    async fn non_git_workspace_worktree_request_fails_cleanly_without_touching_workspace() {
        let plain = tempfile::tempdir().expect("plain");
        let ws = WorkspaceContext::new(plain.path()).expect("ws");
        let provider = Arc::new(ExploreMockProvider::new(Duration::from_millis(1)));
        let profile =
            RoleModelProfile::single(ModelTarget::new(ProviderFamily::OpenAiChat, "main-coder"));
        let tool = SubagentTool::new(SubagentRuntimeConfig::new(ws, provider, profile));

        let out = tool
            .execute(
                json!({ "task": "make edits", "mode": "write", "isolation": "worktree" }),
                &ToolContext {
                    turn_id: "t".to_owned(),
                    call_id: "c".to_owned(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;

        assert!(out.is_error);
        assert!(out.content.contains("git worktree"));
    }

    #[tokio::test]
    async fn background_subagent_returns_immediately_reinjects_via_steer_and_survives_parent_turn_end()
     {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let provider = Arc::new(ExploreMockProvider::new(Duration::from_millis(60)));
        let profile = RoleModelProfile::single(ModelTarget::new(
            ProviderFamily::OpenAiChat,
            "explore-model",
        ));

        let steer = SteerQueue::new();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let sink = Arc::new(ChannelSubagentSink::new(2, Some(steer.clone()), Some(tx)));

        let bg_cancel = CancellationToken::new();
        let tool = SubagentTool::new(
            SubagentRuntimeConfig::new(ws, provider, profile)
                .with_background_sink(sink)
                .with_background_cancel(bg_cancel),
        );

        let parent_cancel = CancellationToken::new();
        let started = Instant::now();
        let out = tool
            .execute(
                json!({
                    "task": "deep background scan",
                    "background": true,
                    "label": "bg-scan"
                }),
                &ToolContext {
                    turn_id: "parent-turn".to_owned(),
                    call_id: "call-bg".to_owned(),
                    cancel: parent_cancel.clone(),
                },
            )
            .await;
        assert!(started.elapsed() < Duration::from_millis(40));
        assert!(!out.is_error);

        // Simulate parent turn finishing/cancelling right after enqueueing: background task continues.
        parent_cancel.cancel();

        let parsed: Value = serde_json::from_str(&out.content).expect("json");
        let task_id = parsed["task_id"].as_str().expect("task_id").to_owned();
        assert_eq!(parsed["status"], json!("queued_background"));

        let report = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("timeout")
            .expect("report");
        assert_eq!(report.task_id, task_id);
        assert_eq!(report.status, "completed");
        assert!(report.output.contains("deep background scan"));
        assert_eq!(
            tool.tracker().status(&task_id),
            Some(BackgroundTaskStatus::Completed)
        );

        let drained = steer.drain_all();
        assert_eq!(drained.len(), 1);
        assert!(drained[0].contains("<subagent_result"));
        assert!(drained[0].contains(&task_id));
    }

    #[tokio::test]
    async fn parent_cancel_aborts_sync_subagent_promptly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let provider = Arc::new(ExploreMockProvider::new(Duration::from_secs(5)));
        let profile = RoleModelProfile::single(ModelTarget::new(
            ProviderFamily::OpenAiChat,
            "explore-model",
        ));
        let tool = SubagentTool::new(SubagentRuntimeConfig::new(ws, provider, profile));

        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            cancel_trigger.cancel();
        });

        let started = Instant::now();
        let out = tool
            .execute(
                json!({ "task": "slow scan" }),
                &ToolContext {
                    turn_id: "t".to_owned(),
                    call_id: "c".to_owned(),
                    cancel,
                },
            )
            .await;

        assert!(out.is_error);
        assert!(started.elapsed() < Duration::from_millis(500));
    }

    struct RecordingSubagentProvider {
        requests: StdMutex<Vec<orangeagent_ai::ProviderRequest>>,
        tool_call_on_first: Option<(String, Value)>,
    }

    impl RecordingSubagentProvider {
        fn new(tool_call_on_first: Option<(String, Value)>) -> Self {
            Self {
                requests: StdMutex::new(Vec::new()),
                tool_call_on_first,
            }
        }

        fn recorded(&self) -> Vec<orangeagent_ai::ProviderRequest> {
            self.requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        }
    }

    #[async_trait]
    impl LlmProvider for RecordingSubagentProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::Anthropic
        }

        async fn stream(
            &self,
            req: orangeagent_ai::ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<orangeagent_ai::EventStream, orangeagent_ai::AiError> {
            let call_idx = {
                let mut guard = self
                    .requests
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let idx = guard.len();
                guard.push(req);
                idx
            };

            let events = if call_idx == 0
                && let Some((name, args)) = &self.tool_call_on_first
            {
                vec![
                    Ok(orangeagent_ai::StreamEvent::ThinkingDelta {
                        text: "parent reasoning".to_owned(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::ThinkingSignature {
                        signature: "sig-parent-1".to_owned(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_parent_1".to_owned(),
                        name: name.clone(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: args.to_string(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::Done {
                        reason: orangeagent_ai::FinishReason::ToolCalls,
                    }),
                ]
            } else {
                vec![
                    Ok(orangeagent_ai::StreamEvent::TextDelta {
                        text: "fork complete".to_owned(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::Done {
                        reason: orangeagent_ai::FinishReason::Stop,
                    }),
                ]
            };

            Ok(orangeagent_ai::stream_from_events(events, cancel))
        }
    }

    #[tokio::test]
    async fn fork_mode_aligns_five_item_prefix_fnv1a_hash_with_parent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let fork_handle = ForkSnapshotHandle::new();

        let child_provider = Arc::new(RecordingSubagentProvider::new(None));
        let profile = RoleModelProfile::single(ModelTarget::new(
            ProviderFamily::Anthropic,
            "claude-sonnet-4-5",
        ));
        let subagent = SubagentTool::new(
            SubagentRuntimeConfig::new(ws.clone(), child_provider.clone(), profile)
                .with_fork_snapshot(fork_handle.clone()),
        );

        let mut parent_registry = ToolRegistry::new();
        crate::register_core_tools(&mut parent_registry, ws);
        parent_registry.register(Arc::new(subagent));

        let parent_provider = Arc::new(RecordingSubagentProvider::new(Some((
            "subagent".to_owned(),
            json!({ "mode": "fork", "task": "verify fork prefix" }),
        ))));
        let mut parent_cfg = LoopConfig::new("claude-sonnet-4-5");
        parent_cfg.system = Some("Parent static system prompt.".to_owned());
        parent_cfg.max_tokens = Some(4096);
        parent_cfg.temperature = Some(0.2);

        let parent_loop = AgentLoop::new(
            parent_provider.clone(),
            parent_registry,
            CompositeHook::new(),
            parent_cfg,
        )
        .with_fork_snapshot(fork_handle);

        let mut messages = vec![
            Message::user("initial question"),
            Message {
                role: orangeagent_ai::Role::Assistant,
                content: vec![
                    orangeagent_ai::ContentBlock::Thinking {
                        text: "prior thinking".to_owned(),
                        signature: Some("sig-0".to_owned()),
                        provider: Some(ProviderFamily::Anthropic),
                    },
                    orangeagent_ai::ContentBlock::Text {
                        text: "prior answer".to_owned(),
                    },
                ],
            },
            Message::user("please fork"),
        ];

        let outcome = parent_loop
            .run_turn(
                "parent-turn",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(outcome, TurnOutcome::Completed { .. }));

        let parent_reqs = parent_provider.recorded();
        let child_reqs = child_provider.recorded();
        assert_eq!(parent_reqs.len(), 2);
        assert_eq!(child_reqs.len(), 1);

        let parent_req = &parent_reqs[0];
        let child_req = &child_reqs[0];
        let parent_fp = orangeagent_context::ForkPrefixFingerprint::from_request(parent_req);
        let child_fp = orangeagent_context::ForkPrefixFingerprint::from_request_prefix(
            child_req,
            parent_req.messages.len(),
        );
        assert_eq!(parent_fp.system_hash, child_fp.system_hash);
        assert_eq!(parent_fp.tools_hash, child_fp.tools_hash);
        assert_eq!(parent_fp.model_hash, child_fp.model_hash);
        assert_eq!(parent_fp.messages_hash, child_fp.messages_hash);
        assert_eq!(parent_fp.thinking_hash, child_fp.thinking_hash);
        assert_eq!(parent_fp.combined_hash, child_fp.combined_hash);
        assert_eq!(child_req.messages.len(), parent_req.messages.len() + 1);
    }

    #[tokio::test]
    async fn fork_mode_clones_parent_read_tracker_without_mutating_parent() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("a.txt"), "before\n").expect("write a");
        std::fs::write(dir.path().join("b.txt"), "other\n").expect("write b");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let a_canon = std::fs::canonicalize(dir.path().join("a.txt")).expect("canon a");
        let b_canon = std::fs::canonicalize(dir.path().join("b.txt")).expect("canon b");
        ws.read_tracker().record_read(a_canon.clone(), b"before\n");

        let child_provider = Arc::new(ScriptedToolProvider::new(vec![
            (
                "edit",
                json!({ "path": "a.txt", "old_text": "before", "new_text": "after" }),
            ),
            ("read", json!({ "path": "b.txt" })),
        ]));
        let profile =
            RoleModelProfile::single(ModelTarget::new(ProviderFamily::OpenAiChat, "main-model"));
        let tool = SubagentTool::new(SubagentRuntimeConfig::new(
            ws.clone(),
            child_provider,
            profile,
        ));

        let out = tool
            .execute(
                json!({ "mode": "fork", "task": "edit a.txt and read b.txt" }),
                &ToolContext {
                    turn_id: "t".to_owned(),
                    call_id: "c".to_owned(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;

        assert!(
            !out.is_error,
            "fork edit should succeed using inherited read_tracker: {}",
            out.content
        );
        let updated = std::fs::read_to_string(dir.path().join("a.txt")).expect("read a");
        assert_eq!(updated, "after\n");
        assert!(
            !ws.read_tracker().has_read(&b_canon),
            "child read of b.txt must not mutate parent read_tracker"
        );
    }

    struct ScriptedToolProvider {
        calls: StdMutex<Vec<(&'static str, Value)>>,
    }

    impl ScriptedToolProvider {
        fn new(mut calls: Vec<(&'static str, Value)>) -> Self {
            calls.reverse();
            Self {
                calls: StdMutex::new(calls),
            }
        }
    }

    #[async_trait]
    impl LlmProvider for ScriptedToolProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            _req: orangeagent_ai::ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<orangeagent_ai::EventStream, orangeagent_ai::AiError> {
            let next = self
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pop();
            let events = if let Some((name, args)) = next {
                vec![
                    Ok(orangeagent_ai::StreamEvent::ToolCallStart {
                        index: 0,
                        id: format!("call_{name}"),
                        name: (*name).to_owned(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: args.to_string(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::Done {
                        reason: orangeagent_ai::FinishReason::ToolCalls,
                    }),
                ]
            } else {
                vec![
                    Ok(orangeagent_ai::StreamEvent::TextDelta {
                        text: "done".to_owned(),
                    }),
                    Ok(orangeagent_ai::StreamEvent::Done {
                        reason: orangeagent_ai::FinishReason::Stop,
                    }),
                ]
            };
            Ok(orangeagent_ai::stream_from_events(events, cancel))
        }
    }

    #[test]
    fn fork_and_unisolated_write_are_not_concurrency_safe() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let provider: Arc<dyn LlmProvider> = Arc::new(ScriptedToolProvider {
            calls: StdMutex::new(Vec::new()),
        });
        let profile = RoleModelProfile::single(orangeagent_ai::ModelTarget::new(
            orangeagent_ai::ProviderFamily::Anthropic,
            "claude-sonnet-4-6",
        ));
        let tool = SubagentTool::new(SubagentRuntimeConfig::new(ws, provider, profile));

        assert!(tool.is_concurrency_safe(&json!({ "task": "explore" })));
        assert!(tool.is_concurrency_safe(&json!({ "task": "explore", "mode": "read_only" })));
        assert!(tool.is_concurrency_safe(&json!({ "task": "edit", "mode": "write" })));
        assert!(
            !tool.is_concurrency_safe(
                &json!({ "task": "edit", "mode": "write", "isolation": "none" })
            )
        );
        assert!(!tool.is_concurrency_safe(&json!({ "task": "fork task", "mode": "fork" })));
        assert!(tool.is_concurrency_safe(
            &json!({ "task": "fork wt", "mode": "fork", "isolation": "worktree" })
        ));
        assert!(
            !tool.is_concurrency_safe(&json!({ "task": "bg explore", "background": true }))
        );
        assert!(
            !tool.is_concurrency_safe(
                &json!({ "task": "bg write", "mode": "write", "background": true })
            )
        );
        assert!(
            !tool.is_concurrency_safe(
                &json!({ "task": "bg fork", "mode": "fork", "isolation": "worktree", "background": true })
            )
        );
    }

    #[tokio::test]
    async fn audit3_background_fork_captures_snapshot_before_slot_wait() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("a.txt"), "alpha\n").expect("write a");
        std::fs::write(dir.path().join("b.txt"), "beta\n").expect("write b");

        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let a_canon = std::fs::canonicalize(dir.path().join("a.txt")).expect("canon a");
        let b_canon = std::fs::canonicalize(dir.path().join("b.txt")).expect("canon b");
        ws.read_tracker().record_read(a_canon, b"alpha\n");

        let fork_handle = ForkSnapshotHandle::new();
        let make_snap = |label: &str| orangeagent_core::ForkParentSnapshot {
            model: "claude-sonnet-4-5".to_owned(),
            system: Some("sys".to_owned()),
            tools: Vec::new(),
            messages: vec![Message::user(label)],
            max_tokens: Some(1024),
            temperature: Some(0.0),
            registry: ToolRegistry::new(),
        };
        fork_handle.update(make_snap("v1-before-enqueue"));

        let (report_tx, mut report_rx) = mpsc::unbounded_channel();
        let sink = Arc::new(ChannelSubagentSink::new(1, None, Some(report_tx)));
        // Hold the sole background slot so the spawned fork task deterministically waits.
        let held_slot = sink
            .acquire_slot(&CancellationToken::new())
            .await
            .expect("hold slot");

        let child_provider = Arc::new(RecordingSubagentProvider::new(None));
        let profile = RoleModelProfile::single(ModelTarget::new(
            ProviderFamily::Anthropic,
            "claude-sonnet-4-5",
        ));
        let tool = SubagentTool::new(
            SubagentRuntimeConfig::new(ws.clone(), child_provider.clone(), profile)
                .with_fork_snapshot(fork_handle.clone())
                .with_background_sink(sink),
        );

        let out = tool
            .execute(
                json!({ "mode": "fork", "task": "check snapshot", "background": true }),
                &ToolContext {
                    turn_id: "t".to_owned(),
                    call_id: "c".to_owned(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;
        assert!(!out.is_error, "enqueue failed: {}", out.content);
        assert!(out.content.contains("queued_background"));

        // Yield once so the spawned task definitely parks on acquire_slot.
        tokio::time::sleep(Duration::from_millis(25)).await;

        // Advance parent snapshot and read_tracker while child is queued.
        fork_handle.update(make_snap("v2-after-enqueue"));
        ws.read_tracker().record_read(b_canon, b"beta\n");

        // Release slot and wait for child completion.
        drop(held_slot);
        let report = tokio::time::timeout(Duration::from_secs(5), report_rx.recv())
            .await
            .expect("timeout waiting for bg fork")
            .expect("report channel closed");
        assert!(!report.is_error, "bg fork failed: {}", report.output);

        let child_reqs = child_provider.recorded();
        assert_eq!(child_reqs.len(), 1);
        let joined = child_reqs[0]
            .messages
            .iter()
            .map(Message::text_content)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            joined.contains("v1-before-enqueue") && !joined.contains("v2-after-enqueue"),
            "background fork must use enqueue-time snapshot, got messages:\n{joined}"
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit3_fork_child_filters_parent_compact_tool_and_preserves_other_tools() {
        struct CustomExtraTool;
        #[async_trait]
        impl Tool for CustomExtraTool {
            fn name(&self) -> &str {
                "custom_extra"
            }
            fn description(&self) -> &str {
                "extra test tool"
            }
            fn parameters_schema(&self) -> Value {
                json!({ "type": "object" })
            }
            async fn execute(&self, _args: Value, _ctx: &ToolContext) -> ToolOutput {
                ToolOutput::ok("extra-ok")
            }
        }

        struct CompactAndSubagentProbeProvider {
            requests: StdMutex<Vec<orangeagent_ai::ProviderRequest>>,
        }
        #[async_trait]
        impl LlmProvider for CompactAndSubagentProbeProvider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::OpenAiChat
            }
            async fn stream(
                &self,
                req: orangeagent_ai::ProviderRequest,
                cancel: CancellationToken,
            ) -> Result<orangeagent_ai::EventStream, orangeagent_ai::AiError> {
                let idx = {
                    let mut guard = self
                        .requests
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let i = guard.len();
                    guard.push(req);
                    i
                };
                let events = if idx == 0 {
                    vec![
                        Ok(orangeagent_ai::StreamEvent::ToolCallStart {
                            index: 0,
                            id: "call_compact".to_owned(),
                            name: "compact".to_owned(),
                        }),
                        Ok(orangeagent_ai::StreamEvent::ToolCallArgsDelta {
                            index: 0,
                            json_fragment: r#"{"mode":"full"}"#.to_owned(),
                        }),
                        Ok(orangeagent_ai::StreamEvent::ToolCallStart {
                            index: 1,
                            id: "call_sub".to_owned(),
                            name: "subagent".to_owned(),
                        }),
                        Ok(orangeagent_ai::StreamEvent::ToolCallArgsDelta {
                            index: 1,
                            json_fragment: r#"{"task":"nested"}"#.to_owned(),
                        }),
                        Ok(orangeagent_ai::StreamEvent::Done {
                            reason: orangeagent_ai::FinishReason::ToolCalls,
                        }),
                    ]
                } else {
                    vec![
                        Ok(orangeagent_ai::StreamEvent::TextDelta {
                            text: "probe done".to_owned(),
                        }),
                        Ok(orangeagent_ai::StreamEvent::Done {
                            reason: orangeagent_ai::FinishReason::Stop,
                        }),
                    ]
                };
                Ok(orangeagent_ai::stream_from_events(events, cancel))
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let fork_handle = ForkSnapshotHandle::new();
        let parent_trigger = orangeagent_core::CompactionTrigger::new();

        let probe_provider = Arc::new(CompactAndSubagentProbeProvider {
            requests: StdMutex::new(Vec::new()),
        });
        let profile =
            RoleModelProfile::single(ModelTarget::new(ProviderFamily::OpenAiChat, "main-model"));
        let subagent = Arc::new(SubagentTool::new(
            SubagentRuntimeConfig::new(ws.clone(), probe_provider.clone(), profile)
                .with_fork_snapshot(fork_handle.clone()),
        ));

        let mut parent_registry = ToolRegistry::new();
        crate::register_core_tools(&mut parent_registry, ws);
        parent_registry.register(Arc::new(crate::CompactTool::new(parent_trigger.clone())));
        parent_registry.register(Arc::new(CustomExtraTool));
        parent_registry.register(Arc::clone(&subagent) as Arc<dyn Tool>);

        fork_handle.update(orangeagent_core::ForkParentSnapshot {
            model: "main-model".to_owned(),
            system: Some("parent sys".to_owned()),
            tools: parent_registry.definitions(),
            messages: vec![Message::user("parent msg")],
            max_tokens: Some(1024),
            temperature: Some(0.0),
            registry: parent_registry,
        });

        let out = subagent
            .execute(
                json!({ "mode": "fork", "task": "probe tools" }),
                &ToolContext {
                    turn_id: "t".to_owned(),
                    call_id: "c".to_owned(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;
        assert!(!out.is_error, "fork probe failed: {}", out.content);

        assert!(
            !parent_trigger.is_pending(),
            "fork child must NOT trigger parent CompactionTrigger"
        );

        let reqs = probe_provider
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(reqs.len(), 2);
        let child_tool_names: Vec<&str> = reqs[0].tools.iter().map(|t| t.name.as_str()).collect();
        assert!(
            !child_tool_names.contains(&"compact"),
            "fork child tools must filter out parent compact tool, got: {child_tool_names:?}"
        );
        assert!(child_tool_names.contains(&"read"));
        assert!(child_tool_names.contains(&"subagent"));
        assert!(child_tool_names.contains(&"custom_extra"));

        let sub_res = reqs[1]
            .messages
            .iter()
            .filter(|m| m.role == orangeagent_ai::Role::Tool)
            .flat_map(|m| m.content.iter())
            .find_map(|b| match b {
                orangeagent_ai::ContentBlock::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } if tool_call_id == "call_sub" => Some(content.clone()),
                _ => None,
            })
            .expect("missing subagent tool result");
        assert!(
            sub_res.contains("nested `subagent` calls are disabled"),
            "ForkDepthGuardTool must remain active, got: {sub_res}"
        );
    }
}
