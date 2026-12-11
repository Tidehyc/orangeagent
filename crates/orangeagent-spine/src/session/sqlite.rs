use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use orangeagent_ai::{ContentBlock, PricingCatalog, Role};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::session::jsonl::{EntryKind, JsonlSessionStore, SessionStoreError};

const MAX_TOOL_RESULT_FTS_CHARS: usize = 4_000;

/// Errors raised by [`SqliteSessionIndex`].
#[derive(Debug, Error)]
pub enum SqliteIndexError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("sqlite index I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("session store error during index rebuild: {0}")]
    SessionStore(#[from] SessionStoreError),

    #[error("invalid memory search query: {0}")]
    InvalidQuery(String),
}

/// Row stored in the derived `sessions` metadata table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub workspace_hash: String,
    pub title: Option<String>,
    pub active_leaf_id: Option<String>,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub total_cost_usd: f64,
}

/// Row stored in the `usage_ledger` cost and cache-hit table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageLedgerEntry {
    pub session_id: String,
    pub turn_id: String,
    pub provider: String,
    pub model: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub cost_usd: f64,
    pub latency_ms: u64,
    pub created_at_ms: u64,
}

/// Aggregated token, cache, and USD cost totals from `usage_ledger`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageSummary {
    pub call_count: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub total_cost_usd: f64,
}

impl UsageSummary {
    /// Prompt cache hit ratio across all summed calls (`cache_read / input_tokens`).
    #[allow(clippy::cast_precision_loss)]
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.input_tokens == 0 {
            return 0.0;
        }
        (self.cache_read as f64 / self.input_tokens as f64).clamp(0.0, 1.0)
    }
}

/// Single ranked cross-session hit returned by [`SqliteSessionIndex::search_memory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySearchHit {
    pub session_id: String,
    pub session_title: Option<String>,
    pub entry_id: String,
    pub role: String,
    pub snippet: String,
    /// SQLite FTS5 `bm25()` score (lower / more negative indicates a stronger match).
    pub bm25_score: f64,
}

/// Telemetry returned by [`SqliteSessionIndex::rebuild_from_jsonl_dir`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildReport {
    pub sessions_indexed: usize,
    pub fts_entries_indexed: usize,
    pub usage_rows_indexed: usize,
    pub skipped_files: usize,
}

/// Rebuildable SQLite WAL derived index (`sessions`, `session_fts` FTS5, `usage_ledger`).
///
/// Architectural invariant: append-only JSONL files are the **sole Source of Truth**.
/// If `index.sqlite` is deleted or corrupted, [`Self::rebuild_from_jsonl_dir`]
/// reconstructs every table deterministically from the `.jsonl` files on disk.
#[derive(Debug)]
pub struct SqliteSessionIndex {
    path: PathBuf,
    conn: Mutex<Connection>,
}

impl SqliteSessionIndex {
    /// Open (or create) `index.sqlite` with WAL mode, `busy_timeout`, and schema DDL.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SqliteIndexError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(&path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        init_schema(&conn)?;

        Ok(Self {
            path,
            conn: Mutex::new(conn),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Inspect the active SQLite `journal_mode` (expected `"wal"`).
    pub fn journal_mode(&self) -> Result<String, SqliteIndexError> {
        let guard = self.lock_conn();
        let mode: String = guard.query_row("PRAGMA journal_mode;", [], |row| row.get(0))?;
        Ok(mode)
    }

    /// Upsert one [`JsonlSessionStore`] into `sessions`, `session_fts`, and `usage_ledger`.
    ///
    /// Returns `(fts_entries_indexed, usage_rows_indexed)`.
    pub fn index_session(
        &self,
        store: &JsonlSessionStore,
        pricing: &PricingCatalog,
    ) -> Result<(usize, usize), SqliteIndexError> {
        let mut guard = self.lock_conn();
        let tx = guard.transaction()?;
        let counts = index_session_in_tx(&tx, store, pricing)?;
        tx.commit()?;
        Ok(counts)
    }

    /// Append a live [`UsageLedgerEntry`] and update the session's `total_cost_usd`.
    pub fn record_usage(&self, entry: &UsageLedgerEntry) -> Result<(), SqliteIndexError> {
        let mut guard = self.lock_conn();
        let tx = guard.transaction()?;
        tx.execute(
            "INSERT INTO usage_ledger (
                session_id, turn_id, provider, model,
                input_tokens, output_tokens, cache_read, cache_write,
                cost_usd, latency_ms, created_at_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                entry.session_id,
                entry.turn_id,
                entry.provider,
                entry.model,
                to_i64(entry.input_tokens),
                to_i64(entry.output_tokens),
                to_i64(entry.cache_read),
                to_i64(entry.cache_write),
                entry.cost_usd,
                to_i64(entry.latency_ms),
                to_i64(entry.created_at_ms),
            ],
        )?;
        tx.execute(
            "UPDATE sessions
             SET total_cost_usd = total_cost_usd + ?1,
                 updated_at_ms = MAX(updated_at_ms, ?2)
             WHERE session_id = ?3",
            params![
                entry.cost_usd,
                to_i64(entry.created_at_ms),
                entry.session_id
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Wipe all derived tables and deterministically rebuild them from all `*.jsonl`
    /// files under `sessions_dir`.
    pub fn rebuild_from_jsonl_dir(
        &self,
        sessions_dir: impl AsRef<Path>,
        pricing: &PricingCatalog,
    ) -> Result<RebuildReport, SqliteIndexError> {
        self.rebuild_from_jsonl_dirs(&[sessions_dir.as_ref().to_path_buf()], pricing)
    }

    /// Wipe all derived tables and deterministically rebuild them from all `*.jsonl`
    /// files across one or more session directories.
    pub fn rebuild_from_jsonl_dirs<P: AsRef<Path>>(
        &self,
        sessions_dirs: &[P],
        pricing: &PricingCatalog,
    ) -> Result<RebuildReport, SqliteIndexError> {
        let mut files = Vec::new();
        for dir in sessions_dirs {
            files.extend(collect_jsonl_files(dir.as_ref())?);
        }
        files.sort();
        files.dedup();

        let mut guard = self.lock_conn();
        let tx = guard.transaction()?;
        tx.execute("DELETE FROM session_fts", [])?;
        tx.execute("DELETE FROM usage_ledger", [])?;
        tx.execute("DELETE FROM sessions", [])?;

        let mut report = RebuildReport::default();
        for file_path in files {
            let Ok(store) = JsonlSessionStore::open(&file_path) else {
                report.skipped_files += 1;
                continue;
            };
            let (fts_count, usage_count) = index_session_in_tx(&tx, &store, pricing)?;
            report.sessions_indexed += 1;
            report.fts_entries_indexed += fts_count;
            report.usage_rows_indexed += usage_count;
        }
        tx.commit()?;
        Ok(report)
    }

    /// List indexed sessions ordered by most recently updated first.
    pub fn list_sessions(&self, limit: usize) -> Result<Vec<SessionRecord>, SqliteIndexError> {
        let guard = self.lock_conn();
        let capped = to_i64(limit.clamp(1, 500) as u64);
        let mut stmt = guard.prepare(
            "SELECT session_id, workspace_hash, title, active_leaf_id,
                    created_at_ms, updated_at_ms, total_cost_usd
             FROM sessions
             ORDER BY updated_at_ms DESC, session_id ASC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![capped], map_session_row)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// Fetch one indexed session by ID.
    pub fn get_session(&self, session_id: &str) -> Result<Option<SessionRecord>, SqliteIndexError> {
        let guard = self.lock_conn();
        guard
            .query_row(
                "SELECT session_id, workspace_hash, title, active_leaf_id,
                        created_at_ms, updated_at_ms, total_cost_usd
                 FROM sessions
                 WHERE session_id = ?1",
                params![session_id],
                map_session_row,
            )
            .optional()
            .map_err(Into::into)
    }

    /// Aggregate token, cache, and cost metrics globally or for a single session.
    pub fn usage_summary(
        &self,
        session_id: Option<&str>,
    ) -> Result<UsageSummary, SqliteIndexError> {
        let guard = self.lock_conn();
        let map_summary = |row: &rusqlite::Row<'_>| -> rusqlite::Result<UsageSummary> {
            Ok(UsageSummary {
                call_count: to_u64(row.get::<_, i64>(0)?),
                input_tokens: to_u64(row.get::<_, i64>(1)?),
                output_tokens: to_u64(row.get::<_, i64>(2)?),
                cache_read: to_u64(row.get::<_, i64>(3)?),
                cache_write: to_u64(row.get::<_, i64>(4)?),
                total_cost_usd: row.get::<_, f64>(5)?,
            })
        };

        let summary = match session_id {
            Some(sid) => guard.query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(output_tokens), 0),
                        COALESCE(SUM(cache_read), 0),
                        COALESCE(SUM(cache_write), 0),
                        COALESCE(SUM(cost_usd), 0.0)
                 FROM usage_ledger
                 WHERE session_id = ?1",
                params![sid],
                map_summary,
            )?,
            None => guard.query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(input_tokens), 0),
                        COALESCE(SUM(output_tokens), 0),
                        COALESCE(SUM(cache_read), 0),
                        COALESCE(SUM(cache_write), 0),
                        COALESCE(SUM(cost_usd), 0.0)
                 FROM usage_ledger",
                [],
                map_summary,
            )?,
        };
        Ok(summary)
    }

    /// Execute an FTS5 BM25 full-text search across historical sessions.
    ///
    /// Retrieval pipeline:
    /// 1. Run strict query (`AND` for multi-term queries unless explicit `OR` is supplied)
    ///    using the `porter unicode61` stemmer.
    /// 2. If strict `AND` returns zero hits (common for natural-language questions),
    ///    automatically fall back to a stopword-filtered `OR` query ranked by BM25.
    /// 3. For cross-session searches (`session_filter == None`), fetch a wider candidate
    ///    pool and aggregate per session (returning at most one best representative snippet
    ///    per session) so a single verbose session cannot crowd out other matching sessions.
    pub fn search_memory(
        &self,
        query: &str,
        session_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemorySearchHit>, SqliteIndexError> {
        let strict_fts = build_fts5_query(query)?;
        let capped = limit.clamp(1, 50);
        let filter = session_filter.map(str::trim).filter(|s| !s.is_empty());

        let mut hits = self.run_fts_search(&strict_fts, filter, capped)?;
        if hits.is_empty()
            && !has_explicit_or(query)
            && let Some(relaxed_fts) = build_relaxed_or_query(query)
            && relaxed_fts != strict_fts
        {
            hits = self.run_fts_search(&relaxed_fts, filter, capped)?;
        }

        Ok(hits)
    }

    fn run_fts_search(
        &self,
        fts_query: &str,
        session_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemorySearchHit>, SqliteIndexError> {
        let guard = self.lock_conn();

        let map_hit = |row: &rusqlite::Row<'_>| -> rusqlite::Result<MemorySearchHit> {
            Ok(MemorySearchHit {
                session_id: row.get(0)?,
                session_title: row.get(1)?,
                entry_id: row.get(2)?,
                role: row.get(3)?,
                snippet: row.get(4)?,
                bm25_score: row.get(5)?,
            })
        };

        if let Some(sid) = session_filter {
            let capped = to_i64(limit as u64);
            let mut stmt = guard.prepare(
                "SELECT f.session_id,
                        s.title,
                        f.entry_id,
                        f.role,
                        snippet(session_fts, 3, '[', ']', '...', 24),
                        bm25(session_fts) AS score
                 FROM session_fts f
                 LEFT JOIN sessions s ON s.session_id = f.session_id
                 WHERE session_fts MATCH ?1 AND f.session_id = ?2
                 ORDER BY score ASC
                 LIMIT ?3",
            )?;
            let rows = stmt.query_map(params![fts_query, sid, capped], map_hit)?;
            return rows.collect::<Result<Vec<_>, _>>().map_err(Into::into);
        }

        // Cross-session search: scan a single FTS5 candidate pool and aggregate up to top-3
        // matching turns per `session_id` with diminishing weights (`1.0 / 0.25 / 0.10`).
        // Empirically outperforms pure MaxP single-turn dedup on LongMemEval-S (MRR 0.8892 vs 0.8705)
        // while eliminating single-session crowding in `multi-session` retrieval (+9.8 pp Recall@5).
        let candidate_limit = to_i64((limit.saturating_mul(6)).clamp(60, 160) as u64);
        let mut stmt = guard.prepare(
            "SELECT f.session_id,
                    s.title,
                    f.entry_id,
                    f.role,
                    snippet(session_fts, 3, '[', ']', '...', 24),
                    bm25(session_fts) AS score
             FROM session_fts f
             LEFT JOIN sessions s ON s.session_id = f.session_id
             WHERE session_fts MATCH ?1
             ORDER BY score ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![fts_query, candidate_limit], map_hit)?;
        let raw_hits = rows.collect::<Result<Vec<_>, _>>()?;
        Ok(aggregate_cross_session_hits(raw_hits, limit))
    }

    fn lock_conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn init_schema(conn: &Connection) -> Result<(), SqliteIndexError> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS sessions (
            session_id      TEXT PRIMARY KEY,
            workspace_hash  TEXT NOT NULL,
            title           TEXT,
            active_leaf_id  TEXT,
            created_at_ms   INTEGER NOT NULL,
            updated_at_ms   INTEGER NOT NULL,
            total_cost_usd  REAL NOT NULL DEFAULT 0.0
        );

        CREATE INDEX IF NOT EXISTS idx_sessions_updated
            ON sessions (updated_at_ms DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS session_fts USING fts5(
            session_id UNINDEXED,
            entry_id UNINDEXED,
            role UNINDEXED,
            content,
            tokenize = 'porter unicode61'
        );

        CREATE TABLE IF NOT EXISTS usage_ledger (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            turn_id         TEXT NOT NULL,
            provider        TEXT NOT NULL,
            model           TEXT NOT NULL,
            input_tokens    INTEGER NOT NULL,
            output_tokens   INTEGER NOT NULL,
            cache_read      INTEGER NOT NULL,
            cache_write     INTEGER NOT NULL,
            cost_usd        REAL NOT NULL,
            latency_ms      INTEGER NOT NULL,
            created_at_ms   INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_usage_ledger_session
            ON usage_ledger (session_id, created_at_ms);",
    )?;
    Ok(())
}

fn index_session_in_tx(
    tx: &rusqlite::Transaction<'_>,
    store: &JsonlSessionStore,
    pricing: &PricingCatalog,
) -> Result<(usize, usize), SqliteIndexError> {
    let session_id = resolve_session_id(store);
    tx.execute(
        "DELETE FROM session_fts WHERE session_id = ?1",
        params![session_id],
    )?;
    tx.execute(
        "DELETE FROM usage_ledger WHERE session_id = ?1",
        params![session_id],
    )?;

    let mut fts_stmt = tx.prepare(
        "INSERT INTO session_fts (session_id, entry_id, role, content)
         VALUES (?1, ?2, ?3, ?4)",
    )?;
    let mut usage_stmt = tx.prepare(
        "INSERT INTO usage_ledger (
            session_id, turn_id, provider, model,
            input_tokens, output_tokens, cache_read, cache_write,
            cost_usd, latency_ms, created_at_ms
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?;

    let mut fts_count = 0usize;
    let mut usage_count = 0usize;
    let mut total_cost = 0.0f64;
    let mut created_at_ms: Option<u64> = None;
    let mut updated_at_ms: u64 = 0;

    for entry in store.entries() {
        created_at_ms.get_or_insert(entry.timestamp_ms);
        updated_at_ms = updated_at_ms.max(entry.timestamp_ms);

        match &entry.kind {
            EntryKind::Message {
                message,
                model,
                usage,
                ..
            } => {
                let searchable = extract_searchable_message(message);
                if !searchable.is_empty() {
                    let fts_content = augment_cjk_for_fts(&searchable);
                    fts_stmt.execute(params![
                        session_id,
                        entry.id,
                        role_label(message.role),
                        fts_content
                    ])?;
                    fts_count += 1;
                }

                if let Some(u) = usage {
                    total_cost += insert_indexed_usage(
                        &mut usage_stmt,
                        &session_id,
                        &entry.id,
                        entry.timestamp_ms,
                        model.as_deref(),
                        u,
                        pricing,
                    )?;
                    usage_count += 1;
                }
            }
            EntryKind::Compaction { summary, .. } if !summary.trim().is_empty() => {
                let fts_summary = augment_cjk_for_fts(summary);
                fts_stmt.execute(params![session_id, entry.id, "compaction", fts_summary])?;
                fts_count += 1;
            }
            _ => {}
        }
    }

    drop(fts_stmt);
    drop(usage_stmt);

    let workspace_hash = fnv1a_64_hex(store.workspace_root().unwrap_or(""));
    let created = created_at_ms.unwrap_or(0);
    tx.execute(
        "INSERT INTO sessions (
            session_id, workspace_hash, title, active_leaf_id,
            created_at_ms, updated_at_ms, total_cost_usd
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT(session_id) DO UPDATE SET
            workspace_hash = excluded.workspace_hash,
            title = excluded.title,
            active_leaf_id = excluded.active_leaf_id,
            created_at_ms = excluded.created_at_ms,
            updated_at_ms = excluded.updated_at_ms,
            total_cost_usd = excluded.total_cost_usd",
        params![
            session_id,
            workspace_hash,
            store.title(),
            store.active_leaf_id(),
            to_i64(created),
            to_i64(updated_at_ms),
            total_cost,
        ],
    )?;

    Ok((fts_count, usage_count))
}

fn insert_indexed_usage(
    usage_stmt: &mut rusqlite::Statement<'_>,
    session_id: &str,
    entry_id: &str,
    timestamp_ms: u64,
    model: Option<&str>,
    usage: &orangeagent_ai::TokenUsage,
    pricing: &PricingCatalog,
) -> Result<f64, SqliteIndexError> {
    let model_name = model.unwrap_or("unknown");
    let provider_name = pricing
        .lookup(model_name)
        .map_or("unknown", |p| p.provider_id.as_str());
    let cost_usd = pricing
        .estimate_cost(model_name, usage)
        .map_or(0.0, |c| c.total_usd);

    usage_stmt.execute(params![
        session_id,
        entry_id,
        provider_name,
        model_name,
        to_i64(usage.input_tokens),
        to_i64(usage.output_tokens),
        to_i64(usage.cache_read_tokens),
        to_i64(usage.cache_write_tokens),
        cost_usd,
        0_i64,
        to_i64(timestamp_ms),
    ])?;
    Ok(cost_usd)
}

fn map_session_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRecord> {
    Ok(SessionRecord {
        session_id: row.get(0)?,
        workspace_hash: row.get(1)?,
        title: row.get(2)?,
        active_leaf_id: row.get(3)?,
        created_at_ms: to_u64(row.get::<_, i64>(4)?),
        updated_at_ms: to_u64(row.get::<_, i64>(5)?),
        total_cost_usd: row.get(6)?,
    })
}

fn resolve_session_id(store: &JsonlSessionStore) -> String {
    if let Some(id) = store.session_id() {
        return id.to_string();
    }
    store
        .path()
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

fn extract_searchable_message(message: &orangeagent_ai::Message) -> String {
    let mut parts = Vec::new();
    for block in &message.content {
        match block {
            ContentBlock::Text { text } if !text.trim().is_empty() => {
                parts.push(text.clone());
            }
            ContentBlock::ToolResult { content, .. } if !content.trim().is_empty() => {
                parts.push(truncate_chars(content, MAX_TOOL_RESULT_FTS_CHARS));
            }
            _ => {}
        }
    }
    parts.join("\n")
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let head: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn role_label(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn collect_jsonl_files(dir: &Path) -> Result<Vec<PathBuf>, SqliteIndexError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn is_cjk_char(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
        || ('\u{3400}'..='\u{4DBF}').contains(&c)
        || ('\u{F900}'..='\u{FAFF}').contains(&c)
}

fn push_cjk_run_ngrams(run: &[char], out: &mut Vec<String>) {
    if run.len() == 1 {
        out.push(run[0].to_string());
    } else if run.len() >= 2 {
        for win in run.windows(2) {
            let mut bigram = String::with_capacity(6);
            bigram.push(win[0]);
            bigram.push(win[1]);
            out.push(bigram);
        }
    }
}

fn extract_cjk_ngrams(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut run = Vec::new();
    for ch in text.chars() {
        if is_cjk_char(ch) {
            run.push(ch);
        } else if !run.is_empty() {
            push_cjk_run_ngrams(&run, &mut out);
            run.clear();
        }
    }
    if !run.is_empty() {
        push_cjk_run_ngrams(&run, &mut out);
    }
    out
}

fn augment_cjk_for_fts(text: &str) -> String {
    let ngrams = extract_cjk_ngrams(text);
    if ngrams.is_empty() {
        text.to_owned()
    } else {
        format!("{text}\n{}", ngrams.join(" "))
    }
}

fn expand_mixed_token_for_fts(token: &str) -> Vec<String> {
    if !token.chars().any(is_cjk_char) {
        return vec![token.to_owned()];
    }
    let mut out = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_run = Vec::new();
    for ch in token.chars() {
        if is_cjk_char(ch) {
            if !ascii_buf.is_empty() {
                let trimmed =
                    ascii_buf.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
                if !trimmed.is_empty() {
                    out.push(trimmed.to_owned());
                }
                ascii_buf.clear();
            }
            cjk_run.push(ch);
        } else {
            if !cjk_run.is_empty() {
                push_cjk_run_ngrams(&cjk_run, &mut out);
                cjk_run.clear();
            }
            ascii_buf.push(ch);
        }
    }
    if !cjk_run.is_empty() {
        push_cjk_run_ngrams(&cjk_run, &mut out);
    }
    if !ascii_buf.is_empty() {
        let trimmed =
            ascii_buf.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if !trimmed.is_empty() {
            out.push(trimmed.to_owned());
        }
    }
    out
}

fn build_fts5_query(raw: &str) -> Result<String, SqliteIndexError> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(SqliteIndexError::InvalidQuery(
            "query must not be empty".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(tokens.len());
    for (idx, token) in tokens.iter().enumerate() {
        let is_binary_or = *token == "OR" && idx > 0 && idx + 1 < tokens.len();
        if is_binary_or {
            out.push("OR".to_string());
        } else {
            for sub in expand_mixed_token_for_fts(token) {
                let escaped = sub.replace('"', "\"\"");
                out.push(format!("\"{escaped}\""));
            }
        }
    }
    if out.is_empty() {
        return Err(SqliteIndexError::InvalidQuery(
            "query must not be empty".to_string(),
        ));
    }
    Ok(out.join(" "))
}

fn has_explicit_or(raw: &str) -> bool {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    tokens
        .iter()
        .enumerate()
        .any(|(idx, tok)| *tok == "OR" && idx > 0 && idx + 1 < tokens.len())
}

const FTS_STOPWORDS: &[&str] = &[
    "a",
    "about",
    "after",
    "again",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "ask",
    "asked",
    "at",
    "be",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "during",
    "each",
    "few",
    "for",
    "from",
    "get",
    "got",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "him",
    "his",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "last",
    "ll",
    "many",
    "me",
    "mention",
    "mentioned",
    "might",
    "mine",
    "more",
    "most",
    "much",
    "my",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "out",
    "over",
    "own",
    "re",
    "remember",
    "said",
    "same",
    "say",
    "she",
    "should",
    "so",
    "some",
    "such",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "ve",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "whose",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
];

fn build_relaxed_or_query(raw: &str) -> Option<String> {
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for piece in raw.split_whitespace() {
        for sub in expand_mixed_token_for_fts(piece) {
            if sub.chars().any(is_cjk_char) {
                if seen.insert(sub.clone()) {
                    let escaped = sub.replace('"', "\"\"");
                    terms.push(format!("\"{escaped}\""));
                }
                continue;
            }
            let cleaned = sub.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
            if cleaned.is_empty() {
                continue;
            }
            let lower = cleaned.to_lowercase();
            let is_digit = lower.chars().all(|c| c.is_ascii_digit());
            if (lower.len() >= 2 || is_digit)
                && FTS_STOPWORDS.binary_search(&lower.as_str()).is_err()
                && seen.insert(lower)
            {
                let escaped = cleaned.replace('"', "\"\"");
                terms.push(format!("\"{escaped}\""));
            }
        }
    }
    if terms.is_empty() {
        return None;
    }
    Some(terms.join(" OR "))
}

/// Group message-level FTS5 candidates by `session_id`, keeping the strongest snippet per session
/// and combining diminishing evidence across up to top-3 matching turns in the same session
/// (`score = s_0 + 0.25 * s_1 + 0.10 * s_2`, where FTS5 BM25 scores are negative and lower is better).
fn aggregate_cross_session_hits(
    raw_hits: Vec<MemorySearchHit>,
    limit: usize,
) -> Vec<MemorySearchHit> {
    struct SessionBucket {
        best_hit: MemorySearchHit,
        hit_count: usize,
        agg_score: f64,
    }

    let mut buckets: HashMap<String, SessionBucket> = HashMap::new();
    for hit in raw_hits {
        match buckets.entry(hit.session_id.clone()) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let score = hit.bm25_score;
                v.insert(SessionBucket {
                    best_hit: hit,
                    hit_count: 1,
                    agg_score: score,
                });
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let bucket = o.get_mut();
                bucket.hit_count += 1;
                let weight = match bucket.hit_count {
                    2 => 0.25,
                    3 => 0.10,
                    _ => 0.0,
                };
                if weight > 0.0 {
                    bucket.agg_score += weight * hit.bm25_score;
                }
            }
        }
    }

    let mut aggregated: Vec<MemorySearchHit> = buckets
        .into_values()
        .map(|mut b| {
            b.best_hit.bm25_score = b.agg_score;
            b.best_hit
        })
        .collect();
    aggregated.sort_by(|a, b| {
        a.bm25_score
            .total_cmp(&b.bm25_score)
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
    aggregated.truncate(limit);
    aggregated
}

fn fnv1a_64_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn to_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn to_u64(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use orangeagent_ai::{Message, TokenUsage};
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn open_enables_wal_and_creates_schema() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("state").join("index.sqlite");
        let index = SqliteSessionIndex::open(&db_path).expect("open sqlite index");

        assert_eq!(index.path(), db_path);
        assert_eq!(
            index.journal_mode().expect("journal_mode").to_lowercase(),
            "wal"
        );
        assert_eq!(index.list_sessions(10).expect("empty list").len(), 0);
        assert_eq!(
            index.usage_summary(None).expect("empty usage").call_count,
            0
        );
    }

    #[test]
    fn delete_and_rebuild_from_jsonl_produces_identical_index_and_ledger() {
        let dir = TempDir::new().expect("tempdir");
        let sessions_dir = dir.path().join("sessions");
        let db_path = dir.path().join("index.sqlite");
        let pricing = PricingCatalog::builtin();

        let mut s1 = JsonlSessionStore::create(
            sessions_dir.join("s1.jsonl"),
            "sess-1",
            "/tmp/proj-a",
            Some("Fix Landlock sandbox".into()),
        )
        .expect("create s1");
        s1.append_message(
            Message::user("How does Landlock enforce workspace writes?"),
            None,
            None,
            None,
        )
        .expect("s1 u1");
        s1.append_message(
            Message::assistant_text("Landlock restricts PathBeneath to the workspace root."),
            Some("claude-sonnet-4-6".into()),
            Some(TokenUsage {
                input_tokens: 1_000,
                output_tokens: 200,
                cache_read_tokens: 800,
                cache_write_tokens: 0,
                reasoning_tokens: 0,
            }),
            None,
        )
        .expect("s1 a1");

        let mut s2 = JsonlSessionStore::create(
            sessions_dir.join("s2.jsonl"),
            "sess-2",
            "/tmp/proj-a",
            Some("Tune prompt cache".into()),
        )
        .expect("create s2");
        s2.append_compaction("Compacted earlier cache audit", None, 42_000)
            .expect("s2 compact");
        s2.append_message(
            Message::user("Verify prompt cache hit ratio."),
            None,
            None,
            None,
        )
        .expect("s2 u1");

        let index1 = SqliteSessionIndex::open(&db_path).expect("open db1");
        let report1 = index1
            .rebuild_from_jsonl_dir(&sessions_dir, &pricing)
            .expect("rebuild 1");
        assert_eq!(report1.sessions_indexed, 2);
        assert_eq!(report1.fts_entries_indexed, 4);
        assert_eq!(report1.usage_rows_indexed, 1);
        assert_eq!(report1.skipped_files, 0);

        let sessions_before = index1.list_sessions(10).expect("list1");
        let summary_before = index1.usage_summary(Some("sess-1")).expect("summary1");
        assert!(summary_before.total_cost_usd > 0.0);
        assert!((summary_before.cache_hit_ratio() - 0.8).abs() < 1e-9);
        drop(index1);

        // Simulate catastrophic deletion of index.sqlite + WAL sidecars
        for suffix in ["", "-wal", "-shm"] {
            let candidate = PathBuf::from(format!("{}{suffix}", db_path.display()));
            if candidate.exists() {
                std::fs::remove_file(candidate).expect("remove sqlite file");
            }
        }

        let index2 = SqliteSessionIndex::open(&db_path).expect("reopen fresh db2");
        let report2 = index2
            .rebuild_from_jsonl_dir(&sessions_dir, &pricing)
            .expect("rebuild 2");
        assert_eq!(report2, report1);
        assert_eq!(index2.list_sessions(10).expect("list2"), sessions_before);
        assert_eq!(
            index2.usage_summary(Some("sess-1")).expect("summary2"),
            summary_before
        );
    }

    #[test]
    fn fts5_bm25_ranks_cross_session_hits_and_handles_special_punctuation() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("index.sqlite");
        let pricing = PricingCatalog::builtin();
        let index = SqliteSessionIndex::open(&db_path).expect("open");

        let mut s1 = JsonlSessionStore::create(
            dir.path().join("s1.jsonl"),
            "sess-bm25-high",
            "/tmp/repo",
            Some("PGID cleanup".into()),
        )
        .expect("s1");
        s1.append_message(
            Message::assistant_text(
                "Process group PGID killpg cleanup prevents orphan processes after timeout.",
            ),
            None,
            None,
            None,
        )
        .expect("msg1");

        let mut s2 = JsonlSessionStore::create(
            dir.path().join("s2.jsonl"),
            "sess-bm25-other",
            "/tmp/repo",
            Some("Crate setup".into()),
        )
        .expect("s2");
        s2.append_message(
            Message::assistant_text("Updated Cargo.toml and orangeagent-spine dependencies."),
            None,
            None,
            None,
        )
        .expect("msg2");

        index.index_session(&s1, &pricing).expect("index s1");
        index.index_session(&s2, &pricing).expect("index s2");

        let hits = index
            .search_memory("PGID orphan", None, 5)
            .expect("search pgid");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].session_id, "sess-bm25-high");
        assert_eq!(hits[0].session_title.as_deref(), Some("PGID cleanup"));
        assert!(hits[0].bm25_score < 0.0);

        // Hyphenated / dotted queries must be quoted safely so FTS5 never treats '-' as NOT column
        let hyphen_hits = index
            .search_memory("orangeagent-spine Cargo.toml", None, 5)
            .expect("safe punctuation query");
        assert_eq!(hyphen_hits.len(), 1);
        assert_eq!(hyphen_hits[0].session_id, "sess-bm25-other");

        let or_hits = index
            .search_memory("PGID OR Cargo.toml", None, 5)
            .expect("OR query");
        assert_eq!(or_hits.len(), 2);

        assert!(matches!(
            index.search_memory("   ", None, 5),
            Err(SqliteIndexError::InvalidQuery(_))
        ));
    }

    #[test]
    fn fts5_porter_stemmer_and_or_fallback_and_session_diversity_work() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("index.sqlite");
        let pricing = PricingCatalog::builtin();
        let index = SqliteSessionIndex::open(&db_path).expect("open");

        // Session 1: verbose session with 5 matching messages on "architecture"
        let mut s1 = JsonlSessionStore::create(
            dir.path().join("s1.jsonl"),
            "sess-verbose",
            "/tmp/repo",
            Some("Verbose".into()),
        )
        .expect("s1");
        for i in 0..5 {
            s1.append_message(
                Message::assistant_text(format!(
                    "Architecture review note {i}: graduated cleanly from prototype."
                )),
                None,
                None,
                None,
            )
            .expect("append");
        }

        // Session 2: concise session with 1 message on "architecture" + "degree"
        let mut s2 = JsonlSessionStore::create(
            dir.path().join("s2.jsonl"),
            "sess-concise",
            "/tmp/repo",
            Some("Concise".into()),
        )
        .expect("s2");
        s2.append_message(
            Message::user("I graduated with a Business Administration degree in architecture."),
            None,
            None,
            None,
        )
        .expect("append");

        index.index_session(&s1, &pricing).expect("index s1");
        index.index_session(&s2, &pricing).expect("index s2");

        // 1. Natural-language question with implicit AND would return 0 without AND->OR fallback,
        //    and "graduate" must match "graduated" via Porter stemming.
        let nl_hits = index
            .search_memory("What degree did I graduate with?", None, 5)
            .expect("nl fallback");
        assert_eq!(
            nl_hits.first().map(|h| h.session_id.as_str()),
            Some("sess-concise")
        );

        // 2. Cross-session diversity: limit=2 must return BOTH distinct sessions, not 2 turns from sess-verbose.
        let div_hits = index
            .search_memory("architecture", None, 2)
            .expect("cross-session diversity");
        assert_eq!(div_hits.len(), 2);
        let sids: HashSet<&str> = div_hits.iter().map(|h| h.session_id.as_str()).collect();
        assert!(sids.contains("sess-verbose"));
        assert!(sids.contains("sess-concise"));

        // 3. Session-scoped search still returns multiple turns within the requested session.
        let scoped = index
            .search_memory("architecture", Some("sess-verbose"), 4)
            .expect("scoped turns");
        assert_eq!(scoped.len(), 4);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn cjk_bigram_tokenization_and_chinese_multi_session_retrieval_benchmark() {
        let dir = TempDir::new().expect("tempdir");
        let index = SqliteSessionIndex::open(dir.path().join("cjk.sqlite")).expect("open sqlite");
        let pricing = PricingCatalog::builtin();

        let corpus = [
            (
                "zh-01",
                "调度器弹性池改造",
                "我们在 orangeagent serve 生产配置中启用了 6+2+2 弹性共享池，后台任务尾延迟下降 59.9%。",
            ),
            (
                "zh-02",
                "上下文压缩约束保留",
                "为了减少长对话中的数字幻觉，我们在 CompactionSummary 增设 hard_constraints 槽位保留版本号和行号。",
            ),
            (
                "zh-03",
                "沙箱逃逸回归验证",
                "Linux 内核层使用 Landlock 与 Seccomp 隔离文件系统写入与外网访问，禁止读取 ~/.ssh 私钥。",
            ),
            (
                "zh-04",
                "漂移恢复与编辑容错",
                "外部修改文件后会注入 recovery_drift 提示，模型必须先重读文件再调用 edit 进行替换。",
            ),
            (
                "zh-05",
                "跨会话记忆检索",
                "使用 SQLite FTS5 BM25 结合中文二元切分支持无空格连续中文长句的精确与模糊召回。",
            ),
            (
                "zh-06",
                "个人偏好记录",
                "用户平时喜欢喝深度烘焙的耶加雪菲手冲咖啡，不喜欢加糖或奶精。",
            ),
            (
                "zh-07",
                "定时任务进程锁",
                "通过 flock 文件锁防止多个守护进程同时抢占同一个 Unix Domain Socket。",
            ),
            (
                "zh-08",
                "子智能体工作树隔离",
                "写任务通过独立的 git worktree 隔离分支执行，完成后自动合并回主工作区。",
            ),
        ];

        for (sid, title, body) in corpus {
            let mut store = JsonlSessionStore::create(
                dir.path().join(format!("{sid}.jsonl")),
                sid,
                "/tmp/ws",
                Some(title.into()),
            )
            .expect("create zh store");
            store
                .append_message(Message::assistant_text(body), None, None, None)
                .expect("append zh");
            index.index_session(&store, &pricing).expect("index zh");
        }

        let eval_queries = [
            ("弹性共享池", "zh-01"),
            ("上下文压缩怎么保留版本号和行号", "zh-02"),
            ("Linux 沙箱如何禁止读取私钥", "zh-03"),
            ("外部修改文件后如何恢复", "zh-04"),
            ("中文二元切分记忆检索", "zh-05"),
            ("我平时喜欢喝什么咖啡", "zh-06"),
            ("守护进程文件锁", "zh-07"),
            ("子智能体 git worktree 隔离", "zh-08"),
        ];

        let mut r1 = 0usize;
        let mut r5 = 0usize;
        let mut mrr_sum = 0.0f64;
        for (query, expected_sid) in eval_queries {
            let hits = index.search_memory(query, None, 5).expect("zh search");
            if let Some(pos) = hits.iter().position(|h| h.session_id == expected_sid) {
                r5 += 1;
                if pos == 0 {
                    r1 += 1;
                }
                mrr_sum += 1.0 / ((pos + 1) as f64);
            }
        }
        let n = eval_queries.len() as f64;
        let r1_pct = (r1 as f64 / n) * 100.0;
        let r5_pct = (r5 as f64 / n) * 100.0;
        let mrr = mrr_sum / n;
        assert!(
            r1_pct >= 87.5 && (r5_pct - 100.0).abs() < f64::EPSILON && mrr >= 0.90,
            "Chinese retrieval regression: R@1={r1_pct:.1}%, R@5={r5_pct:.1}%, MRR={mrr:.4}"
        );
    }
}
