use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, Tool, ToolContext, ToolOutput};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

/// Lifecycle status of a persistent `.tasks/*.json` task node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
}

impl TaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
        }
    }
}

/// Persistent 9-field task record stored in `.tasks/<id>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskRecord {
    pub id: String,
    pub subject: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_form: Option<String>,
    #[serde(default)]
    pub status: TaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(default)]
    pub blocks: Vec<String>,
    #[serde(default)]
    pub blocked_by: Vec<String>,
    #[serde(default)]
    pub metadata: Value,
}

#[derive(Debug, Error)]
pub enum TaskError {
    #[error("task `{id}` not found")]
    NotFound { id: String },
    #[error("task `{id}` is already claimed by `{owner}`")]
    AlreadyClaimed { id: String, owner: String },
    #[error("task `{id}` cannot start while blocked by: {blockers:?}")]
    BlockedBy { id: String, blockers: Vec<String> },
    #[error("invalid task input: {0}")]
    InvalidInput(String),
    #[error("task store I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("task JSON error at {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}

/// Persistent `.tasks/*.json` DAG store with `flock` double-locking and `.highwatermark`.
///
/// Locking discipline (deadlock-free):
/// - List/graph operations (`create`, `list`, `delete`, dependency updates) acquire `.tasks/.lock`.
/// - Per-task mutations (`claim`, `update_status`) acquire `.tasks/<id>.lock` (after `.tasks/.lock`
///   whenever both are needed), preventing TOCTOU races on concurrent claims.
/// - `.tasks/.highwatermark` tracks the highest allocated numeric ID so deleted IDs are never reused.
#[derive(Debug, Clone)]
pub struct TaskStore {
    dir: PathBuf,
}

impl TaskStore {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn create(
        &self,
        subject: impl Into<String>,
        description: impl Into<String>,
        active_form: Option<String>,
        blocked_by: Vec<String>,
    ) -> Result<TaskRecord, TaskError> {
        let subject = subject.into();
        if subject.trim().is_empty() {
            return Err(TaskError::InvalidInput("subject must not be empty".into()));
        }

        let _list_lock = self.acquire_lock(".lock")?;
        // Pre-validate and load all blockers before mutating `.highwatermark` or any task files.
        let mut validated_blockers = Vec::with_capacity(blocked_by.len());
        for blocker_id in blocked_by {
            let blocker_id = validate_task_id(&blocker_id)?;
            let blocker = self.read_record_unlocked(&blocker_id)?;
            validated_blockers.push(blocker);
        }

        let next_id = self.bump_highwatermark()?;
        let id = next_id.to_string();

        let mut active_blockers = Vec::new();
        for mut blocker in validated_blockers {
            if blocker.status != TaskStatus::Completed {
                active_blockers.push(blocker.id.clone());
            }
            if !blocker.blocks.contains(&id) {
                blocker.blocks.push(id.clone());
                self.write_record_unlocked(&blocker)?;
            }
        }

        let record = TaskRecord {
            id,
            subject,
            description: description.into(),
            active_form,
            status: TaskStatus::Pending,
            owner: None,
            blocks: Vec::new(),
            blocked_by: active_blockers,
            metadata: Value::Object(serde_json::Map::new()),
        };
        self.write_record_unlocked(&record)?;
        Ok(record)
    }

    pub fn get(&self, id: &str) -> Result<TaskRecord, TaskError> {
        let id = validate_task_id(id)?;
        let _task_lock = self.acquire_lock(&format!("{id}.lock"))?;
        self.read_record_unlocked(&id)
    }

    pub fn list(&self) -> Result<Vec<TaskRecord>, TaskError> {
        let _list_lock = self.acquire_lock(".lock")?;
        if !self.dir.exists() {
            return Ok(Vec::new());
        }
        let mut records = Vec::new();
        let entries = fs::read_dir(&self.dir).map_err(|source| TaskError::Io {
            path: self.dir.clone(),
            source,
        })?;
        for entry in entries {
            let entry = entry.map_err(|source| TaskError::Io {
                path: self.dir.clone(),
                source,
            })?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && stem.chars().all(|c| c.is_ascii_digit())
            {
                records.push(read_record_from_path(&path, stem)?);
            }
        }
        records.sort_by_key(|r| r.id.parse::<u64>().unwrap_or(u64::MAX));
        Ok(records)
    }

    pub fn claim(&self, id: &str, owner: impl Into<String>) -> Result<TaskRecord, TaskError> {
        let id = validate_task_id(id)?;
        let owner = owner.into();
        if owner.trim().is_empty() {
            return Err(TaskError::InvalidInput("owner must not be empty".into()));
        }

        let _task_lock = self.acquire_lock(&format!("{id}.lock"))?;
        let mut record = self.read_record_unlocked(&id)?;
        if let Some(existing) = &record.owner {
            return Err(TaskError::AlreadyClaimed {
                id,
                owner: existing.clone(),
            });
        }
        if !record.blocked_by.is_empty() {
            return Err(TaskError::BlockedBy {
                id,
                blockers: record.blocked_by,
            });
        }
        record.owner = Some(owner);
        record.status = TaskStatus::InProgress;
        self.write_record_unlocked(&record)?;
        Ok(record)
    }

    pub fn update_status(
        &self,
        id: &str,
        status: TaskStatus,
        owner: Option<String>,
    ) -> Result<TaskRecord, TaskError> {
        let id = validate_task_id(id)?;
        // Acquire list lock when completing (may mutate downstream `blockedBy` lists)
        // before per-task lock to maintain strict global lock order.
        let _list_lock = if status == TaskStatus::Completed {
            Some(self.acquire_lock(".lock")?)
        } else {
            None
        };
        let _task_lock = self.acquire_lock(&format!("{id}.lock"))?;

        let mut record = self.read_record_unlocked(&id)?;
        if status == TaskStatus::InProgress && !record.blocked_by.is_empty() {
            return Err(TaskError::BlockedBy {
                id,
                blockers: record.blocked_by,
            });
        }
        if let Some(new_owner) = owner {
            record.owner = if new_owner.trim().is_empty() {
                None
            } else {
                Some(new_owner)
            };
        }
        record.status = status;
        self.write_record_unlocked(&record)?;

        if status == TaskStatus::Completed {
            for blocked_id in &record.blocks {
                let _downstream_lock = self.acquire_lock(&format!("{blocked_id}.lock"))?;
                if let Ok(mut downstream) = self.read_record_unlocked(blocked_id) {
                    downstream.blocked_by.retain(|b| b != &id);
                    self.write_record_unlocked(&downstream)?;
                }
            }
        }
        Ok(record)
    }

    pub fn delete(&self, id: &str) -> Result<(), TaskError> {
        let id = validate_task_id(id)?;
        let _list_lock = self.acquire_lock(".lock")?;
        let _task_lock = self.acquire_lock(&format!("{id}.lock"))?;
        let path = self.task_path(&id);
        if !path.exists() {
            return Err(TaskError::NotFound { id });
        }
        let record = self.read_record_unlocked(&id)?;

        // Clean up edges in neighboring tasks while keeping `.highwatermark` untouched.
        for blocker_id in &record.blocked_by {
            if let Ok(mut blocker) = self.read_record_unlocked(blocker_id) {
                blocker.blocks.retain(|b| b != &id);
                self.write_record_unlocked(&blocker)?;
            }
        }
        for blocked_id in &record.blocks {
            if let Ok(mut blocked) = self.read_record_unlocked(blocked_id) {
                blocked.blocked_by.retain(|b| b != &id);
                self.write_record_unlocked(&blocked)?;
            }
        }

        fs::remove_file(&path).map_err(|source| TaskError::Io { path, source })?;
        Ok(())
    }

    fn task_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn acquire_lock(&self, name: &str) -> Result<File, TaskError> {
        fs::create_dir_all(&self.dir).map_err(|source| TaskError::Io {
            path: self.dir.clone(),
            source,
        })?;
        let lock_path = self.dir.join(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|source| TaskError::Io {
                path: lock_path.clone(),
                source,
            })?;
        file.lock().map_err(|source| TaskError::Io {
            path: lock_path,
            source,
        })?;
        Ok(file)
    }

    fn bump_highwatermark(&self) -> Result<u64, TaskError> {
        let hw_path = self.dir.join(".highwatermark");
        let mut current = if hw_path.exists() {
            let raw = fs::read_to_string(&hw_path).map_err(|source| TaskError::Io {
                path: hw_path.clone(),
                source,
            })?;
            raw.trim().parse::<u64>().unwrap_or(0)
        } else {
            0
        };

        // Also scan existing files in case `.highwatermark` was deleted or absent.
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("json")
                    && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                    && let Ok(n) = stem.parse::<u64>()
                {
                    current = current.max(n);
                }
            }
        }

        let next = current + 1;
        write_atomic(&hw_path, next.to_string().as_bytes())?;
        Ok(next)
    }

    fn read_record_unlocked(&self, id: &str) -> Result<TaskRecord, TaskError> {
        let path = self.task_path(id);
        if !path.exists() {
            return Err(TaskError::NotFound { id: id.to_owned() });
        }
        read_record_from_path(&path, id)
    }

    fn write_record_unlocked(&self, record: &TaskRecord) -> Result<(), TaskError> {
        let path = self.task_path(&record.id);
        let bytes = serde_json::to_vec_pretty(record).map_err(|source| TaskError::Json {
            path: path.clone(),
            source,
        })?;
        write_atomic(&path, &bytes)
    }
}

fn read_record_from_path(path: &Path, id: &str) -> Result<TaskRecord, TaskError> {
    let raw = fs::read_to_string(path).map_err(|source| TaskError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&raw)
        .map_err(|source| TaskError::Json {
            path: path.to_path_buf(),
            source,
        })
        .map(|mut rec: TaskRecord| {
            if rec.id.is_empty() {
                id.clone_into(&mut rec.id);
            }
            rec
        })
}

fn validate_task_id(raw: &str) -> Result<String, TaskError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.chars().all(|c| c.is_ascii_digit()) {
        return Err(TaskError::InvalidInput(format!(
            "invalid task id `{raw}` (expected positive integer string)"
        )));
    }
    Ok(trimmed.to_owned())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), TaskError> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|source| TaskError::Io {
                path: tmp.clone(),
                source,
            })?;
        f.write_all(bytes).map_err(|source| TaskError::Io {
            path: tmp.clone(),
            source,
        })?;
        f.sync_data().map_err(|source| TaskError::Io {
            path: tmp.clone(),
            source,
        })?;
    }
    fs::rename(&tmp, path).map_err(|source| TaskError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Persistent `.tasks/*.json` DAG management tool (`task`).
pub struct TaskGraphTool {
    store: TaskStore,
}

impl TaskGraphTool {
    pub fn new(store: TaskStore) -> Self {
        Self { store }
    }
}

#[derive(Debug, Deserialize)]
struct TaskGraphArgs {
    action: String,
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    subject: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default, alias = "activeForm")]
    active_form: Option<String>,
    #[serde(default, alias = "blockedBy")]
    blocked_by: Vec<String>,
    #[serde(default)]
    status: Option<TaskStatus>,
    #[serde(default)]
    owner: Option<String>,
}

#[async_trait]
impl Tool for TaskGraphTool {
    fn name(&self) -> &str {
        "task"
    }

    fn description(&self) -> &str {
        "Manage persistent `.tasks/*.json` task DAG nodes (`create`, `get`, `list`, `claim`, `update`, `delete`)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "get", "list", "claim", "update", "delete"]
                },
                "task_id": { "type": "string" },
                "subject": { "type": "string" },
                "description": { "type": "string" },
                "active_form": { "type": "string" },
                "blocked_by": {
                    "type": "array",
                    "items": { "type": "string" }
                },
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "completed"]
                },
                "owner": { "type": "string" }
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
            Some("get" | "list")
        )
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("task cancelled");
        }
        let parsed: TaskGraphArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::error(format!("invalid arguments for `task`: {err}")),
        };

        let res = match parsed.action.as_str() {
            "create" => {
                let Some(subject) = parsed.subject else {
                    return ToolOutput::error("`subject` is required for `create`");
                };
                self.store
                    .create(
                        subject,
                        parsed.description.unwrap_or_default(),
                        parsed.active_form,
                        parsed.blocked_by,
                    )
                    .map(|r| json!(r))
            }
            "get" => {
                let Some(id) = parsed.task_id.as_deref() else {
                    return ToolOutput::error("`task_id` is required for `get`");
                };
                self.store.get(id).map(|r| json!(r))
            }
            "list" => self.store.list().map(|tasks| json!({ "tasks": tasks })),
            "claim" => {
                let Some(id) = parsed.task_id.as_deref() else {
                    return ToolOutput::error("`task_id` is required for `claim`");
                };
                let owner = parsed.owner.unwrap_or_else(|| "agent".to_owned());
                self.store.claim(id, owner).map(|r| json!(r))
            }
            "update" => {
                let Some(id) = parsed.task_id.as_deref() else {
                    return ToolOutput::error("`task_id` is required for `update`");
                };
                let Some(status) = parsed.status else {
                    return ToolOutput::error("`status` is required for `update`");
                };
                self.store
                    .update_status(id, status, parsed.owner)
                    .map(|r| json!(r))
            }
            "delete" => {
                let Some(id) = parsed.task_id.as_deref() else {
                    return ToolOutput::error("`task_id` is required for `delete`");
                };
                self.store
                    .delete(id)
                    .map(|()| json!({ "deleted": true, "task_id": id }))
            }
            other => {
                return ToolOutput::error(format!("unsupported `task` action `{other}`"));
            }
        };

        match res {
            Ok(val) => ToolOutput::ok(val.to_string()),
            Err(err) => ToolOutput::error(err.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn step37_concurrent_claim_has_zero_toctou_conflicts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Arc::new(TaskStore::new(dir.path().join(".tasks")));
        let task = store
            .create("Implement parser", "Details", None, vec![])
            .expect("create");

        let mut handles = Vec::new();
        for idx in 0..8 {
            let st = Arc::clone(&store);
            let tid = task.id.clone();
            handles.push(std::thread::spawn(move || {
                st.claim(&tid, format!("worker-{idx}"))
            }));
        }

        let mut ok_count = 0usize;
        let mut conflict_count = 0usize;
        for h in handles {
            match h.join().expect("thread join") {
                Ok(_) => ok_count += 1,
                Err(TaskError::AlreadyClaimed { .. }) => conflict_count += 1,
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert_eq!(ok_count, 1, "exactly one worker must win the claim");
        assert_eq!(
            conflict_count, 7,
            "all other 7 contenders must see AlreadyClaimed"
        );
    }

    #[test]
    fn step37_blocked_task_cannot_start_until_dependency_completes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = TaskStore::new(dir.path().join(".tasks"));
        let t1 = store.create("Step A", "First", None, vec![]).expect("t1");
        let t2 = store
            .create("Step B", "Depends on A", None, vec![t1.id.clone()])
            .expect("t2");

        let blocked_err = store
            .update_status(&t2.id, TaskStatus::InProgress, Some("alice".into()))
            .expect_err("must reject starting blocked task");
        assert!(matches!(blocked_err, TaskError::BlockedBy { .. }));

        store
            .update_status(&t1.id, TaskStatus::Completed, None)
            .expect("complete t1");

        let started = store
            .update_status(&t2.id, TaskStatus::InProgress, Some("alice".into()))
            .expect("t2 should start once t1 completed");
        assert_eq!(started.status, TaskStatus::InProgress);
        assert_eq!(started.blocked_by, Vec::<String>::new());
    }

    #[test]
    fn step37_highwatermark_prevents_id_reuse_after_delete() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = TaskStore::new(dir.path().join(".tasks"));
        let t1 = store.create("One", "", None, vec![]).expect("t1");
        let t2 = store.create("Two", "", None, vec![]).expect("t2");
        assert_eq!(t1.id, "1");
        assert_eq!(t2.id, "2");

        store.delete(&t2.id).expect("delete t2");
        let t3 = store.create("Three", "", None, vec![]).expect("t3");
        assert_eq!(t3.id, "3", "ID 2 must never be reused after deletion");
    }
}
