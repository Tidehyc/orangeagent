//! `orangeagent-spine` — Multi-session scheduling kernel (`OriginPools`, per-session
//! `SessionLane`, `BusyPolicy`, 4-phase graceful shutdown), cross-process `flock` locks,
//! tree-structured append-only JSONL session persistence, and rebuildable SQLite WAL
//! derived index with on-demand `memory_search`.

mod lane;
pub mod lock;
pub mod memory_dir;
pub mod memory_search;
pub mod pools;
pub mod scheduler;
pub mod session;
pub mod tasks;
pub mod transport;
pub mod turn;

pub use lock::{LockLease, ProcessFileLock};
pub use memory_dir::{
    AUTODREAM_MIN_INTERVAL_SECS, AUTODREAM_MIN_SESSIONS, AUTODREAM_STALE_LOCK_SECS,
    AUTODREAM_THROTTLE_SECS, AutoDreamConfig, AutoDreamConsolidator, AutoDreamOutcome,
    AutoDreamState, MAX_MEMORY_INDEX_BYTES, MAX_MEMORY_INDEX_LINES,
    MAX_PERSISTED_ACTIVE_CONSTRAINTS, MAX_PERSISTED_RETIRED_CONSTRAINTS, MemoryCategory,
    MemoryDirStore, MemoryEntry, PostTurnMemoryExtractor, STICKY_CONSTRAINTS_MEMORY_SLUG,
    StickySyncReport, constraint_fingerprint, is_durable_cross_session_constraint,
    parse_memory_file, render_memory_file, sanitize_slug, truncate_memory_index, unix_now_secs,
};
pub use memory_search::MemorySearchTool;
pub use pools::{OriginPools, PoolConfig, PoolStats};
pub use scheduler::{SchedulerConfig, ShutdownReport, SpineScheduler};
pub use session::jsonl::{
    CompactionSpanMeta, EntryKind, JsonlSessionStore, JsonlSpanRecallSink, LoadReport,
    SessionEntry, SessionStoreError,
};
pub use session::sqlite::{
    MemorySearchHit, RebuildReport, SessionRecord, SqliteIndexError, SqliteSessionIndex,
    UsageLedgerEntry, UsageSummary,
};
pub use tasks::{TaskError, TaskGraphTool, TaskRecord, TaskStatus, TaskStore};
pub use turn::{
    BusyPolicy, Origin, SpineError, TurnContext, TurnExecutor, TurnHandle, TurnReceipt, TurnRequest,
};
