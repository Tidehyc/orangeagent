use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use orangeagent_spine::{
    JsonlSessionStore, RebuildReport, SessionRecord, SqliteSessionIndex, UsageSummary,
};

use crate::cli::{SessionSubcommand, SessionsArgs};
use crate::runner::load_layered_pricing_catalog;
use crate::tui::time_machine::default_data_dir;

/// Execute `orangeagent sessions <subcommand>` and return formatted output.
pub fn run_sessions_command(args: &SessionsArgs) -> Result<String, String> {
    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);
    let db_path = data_dir.join("index.sqlite");
    let index = SqliteSessionIndex::open(&db_path)
        .map_err(|err| format!("failed to open SQLite index `{}`: {err}", db_path.display()))?;

    match &args.subcommand {
        SessionSubcommand::List { limit, json } => {
            let sessions = index
                .list_sessions(*limit)
                .map_err(|err| format!("failed to list sessions: {err}"))?;
            format_sessions_list(&sessions, *json)
        }
        SessionSubcommand::Show { session_id, json } => {
            let record = index
                .get_session(session_id)
                .map_err(|err| format!("failed to inspect session `{session_id}`: {err}"))?
                .ok_or_else(|| format!("session `{session_id}` not found in SQLite index"))?;
            format_session_record(&record, *json)
        }
        SessionSubcommand::Usage { session, json } => {
            let summary = index
                .usage_summary(session.as_deref())
                .map_err(|err| format!("failed to compute usage summary: {err}"))?;
            format_usage_summary(session.as_deref(), &summary, *json)
        }
        SessionSubcommand::Rebuild { json } => {
            let session_dirs = discover_session_dirs(&data_dir);
            let pricing = load_layered_pricing_catalog(&data_dir);
            let report = index
                .rebuild_from_jsonl_dirs(&session_dirs, &pricing)
                .map_err(|err| format!("failed to rebuild SQLite index: {err}"))?;
            format_rebuild_report(&report, *json)
        }
        SessionSubcommand::Rename {
            session_id,
            title,
            json,
        } => {
            let trimmed = title.trim();
            if trimmed.is_empty() {
                return Err("session title cannot be empty".to_owned());
            }
            let session_path = resolve_session_path(&data_dir, session_id)?;
            let mut store = JsonlSessionStore::open(&session_path).map_err(|err| {
                format!("failed to open session `{}`: {err}", session_path.display())
            })?;
            store
                .update_title(trimmed)
                .map_err(|err| format!("failed to update session title: {err}"))?;
            let pricing = load_layered_pricing_catalog(&data_dir);
            let display_id = store.session_id().unwrap_or(session_id).to_owned();
            index
                .index_session(&store, &pricing)
                .map_err(|err| format!("failed to re-index session `{display_id}`: {err}"))?;
            if *json {
                serde_json::to_string_pretty(&serde_json::json!({
                    "session_id": display_id,
                    "title": trimmed,
                    "path": session_path,
                }))
                .map_err(|err| format!("failed to serialize output: {err}"))
            } else {
                Ok(format!("Renamed session `{display_id}` to \"{trimmed}\""))
            }
        }
    }
}

fn discover_session_dirs(data_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let daemon_sessions = data_dir.join("sessions");
    if daemon_sessions.is_dir() {
        dirs.push(daemon_sessions);
    }
    let projects_dir = data_dir.join("projects");
    if let Ok(entries) = std::fs::read_dir(projects_dir) {
        for entry in entries.flatten() {
            let proj_sessions = entry.path().join("sessions");
            if proj_sessions.is_dir() {
                dirs.push(proj_sessions);
            }
        }
    }
    dirs
}

fn resolve_session_path(data_dir: &Path, session_id_or_path: &str) -> Result<PathBuf, String> {
    let candidate = Path::new(session_id_or_path);
    if candidate.is_file() {
        return Ok(candidate.to_path_buf());
    }
    let normalized = session_id_or_path
        .strip_suffix(".jsonl")
        .unwrap_or(session_id_or_path);
    if normalized.is_empty()
        || !normalized
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
        || normalized.contains("..")
    {
        return Err(format!("invalid session identifier `{session_id_or_path}`"));
    }
    let daemon_path = data_dir
        .join("sessions")
        .join(format!("{normalized}.jsonl"));
    if daemon_path.is_file() {
        return Ok(daemon_path);
    }
    for dir in discover_session_dirs(data_dir) {
        let proj_path = dir.join(format!("{normalized}.jsonl"));
        if proj_path.is_file() {
            return Ok(proj_path);
        }
    }
    Ok(daemon_path)
}

fn format_sessions_list(sessions: &[SessionRecord], json: bool) -> Result<String, String> {
    if json {
        return serde_json::to_string_pretty(sessions)
            .map_err(|err| format!("failed to serialize sessions: {err}"));
    }
    if sessions.is_empty() {
        return Ok("No indexed sessions found.".to_owned());
    }
    let mut out = String::new();
    for rec in sessions {
        let title = rec.title.as_deref().unwrap_or("(untitled)");
        let leaf = rec.active_leaf_id.as_deref().unwrap_or("-");
        let _ = writeln!(
            out,
            "{}  {}  leaf={}  cost=${:.4}",
            rec.session_id, title, leaf, rec.total_cost_usd
        );
    }
    Ok(out.trim_end().to_owned())
}

fn format_session_record(record: &SessionRecord, json: bool) -> Result<String, String> {
    if json {
        return serde_json::to_string_pretty(record)
            .map_err(|err| format!("failed to serialize session: {err}"));
    }
    Ok(format!(
        "Session: {}\nTitle: {}\nWorkspace Hash: {}\nActive Leaf: {}\nTotal Cost USD: ${:.6}\nCreated At Ms: {}\nUpdated At Ms: {}",
        record.session_id,
        record.title.as_deref().unwrap_or("(untitled)"),
        record.workspace_hash,
        record.active_leaf_id.as_deref().unwrap_or("-"),
        record.total_cost_usd,
        record.created_at_ms,
        record.updated_at_ms
    ))
}

fn format_usage_summary(
    session_id: Option<&str>,
    summary: &UsageSummary,
    json: bool,
) -> Result<String, String> {
    if json {
        return serde_json::to_string_pretty(&serde_json::json!({
            "session_id": session_id,
            "summary": summary,
            "cache_hit_pct": summary.cache_hit_ratio() * 100.0,
        }))
        .map_err(|err| format!("failed to serialize usage summary: {err}"));
    }
    let scope = session_id.unwrap_or("all sessions");
    Ok(format!(
        "Usage ({scope}): calls={}, input={}, output={}, cache_read={}, cache_write={}, cache_hit={:.1}%, cost=${:.6}",
        summary.call_count,
        summary.input_tokens,
        summary.output_tokens,
        summary.cache_read,
        summary.cache_write,
        summary.cache_hit_ratio() * 100.0,
        summary.total_cost_usd
    ))
}

fn format_rebuild_report(report: &RebuildReport, json: bool) -> Result<String, String> {
    if json {
        return serde_json::to_string_pretty(report)
            .map_err(|err| format!("failed to serialize rebuild report: {err}"));
    }
    Ok(format!(
        "Rebuilt SQLite index: sessions={}, fts_entries={}, usage_rows={}, skipped_files={}",
        report.sessions_indexed,
        report.fts_entries_indexed,
        report.usage_rows_indexed,
        report.skipped_files
    ))
}

#[cfg(test)]
mod tests {
    use orangeagent_ai::{Message, PricingCatalog, TokenUsage};
    use orangeagent_spine::JsonlSessionStore;

    use super::*;

    #[test]
    fn sessions_cli_lists_shows_usage_renames_and_rebuilds_from_jsonl() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sessions_dir = dir.path().join("sessions");
        std::fs::create_dir_all(&sessions_dir).expect("mkdir");
        let session_path = sessions_dir.join("s-alpha.jsonl");

        let mut store = JsonlSessionStore::open_or_create(
            &session_path,
            "s-alpha",
            "/tmp/ws",
            Some("Initial Name".to_owned()),
        )
        .expect("open store");
        store
            .append_message(
                Message::assistant_text("ok"),
                Some("gpt-4o-mini".to_owned()),
                Some(TokenUsage {
                    input_tokens: 1000,
                    output_tokens: 200,
                    cache_read_tokens: 400,
                    cache_write_tokens: 0,
                    reasoning_tokens: 0,
                }),
                None,
            )
            .expect("append assistant message with usage");

        let rebuild = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::Rebuild { json: true },
        })
        .expect("rebuild");
        let rebuild_json: serde_json::Value = serde_json::from_str(&rebuild).expect("json");
        assert_eq!(rebuild_json["sessions_indexed"], 1);
        assert_eq!(rebuild_json["usage_rows_indexed"], 1);

        let list = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::List {
                limit: 10,
                json: true,
            },
        })
        .expect("list");
        assert!(list.contains("s-alpha"));
        assert!(list.contains("Initial Name"));

        let show = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::Show {
                session_id: "s-alpha".to_owned(),
                json: true,
            },
        })
        .expect("show");
        assert!(show.contains("\"session_id\": \"s-alpha\""));

        let usage = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::Usage {
                session: Some("s-alpha".to_owned()),
                json: true,
            },
        })
        .expect("usage");
        let usage_json: serde_json::Value = serde_json::from_str(&usage).expect("usage json");
        assert_eq!(usage_json["summary"]["call_count"], 1);
        assert_eq!(usage_json["summary"]["input_tokens"], 1000);

        let renamed = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::Rename {
                session_id: "s-alpha".to_owned(),
                title: "Auth Refactor".to_owned(),
                json: false,
            },
        })
        .expect("rename");
        assert!(renamed.contains("Auth Refactor"));

        let idx = SqliteSessionIndex::open(dir.path().join("index.sqlite")).expect("open db");
        let rec = idx
            .get_session("s-alpha")
            .expect("get")
            .expect("record exists");
        assert_eq!(rec.title.as_deref(), Some("Auth Refactor"));
        // Verify JSONL persisted metadata matches when rebuilt from scratch.
        let verify_report = idx
            .rebuild_from_jsonl_dir(&sessions_dir, &PricingCatalog::builtin())
            .expect("rebuild check");
        assert_eq!(verify_report.sessions_indexed, 1);
        let after = idx
            .get_session("s-alpha")
            .expect("get after")
            .expect("exists");
        assert_eq!(after.title.as_deref(), Some("Auth Refactor"));
    }

    #[test]
    fn sessions_rebuild_and_rename_discover_tui_project_sessions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tui_sessions_dir = dir
            .path()
            .join("projects")
            .join("ws-hash-1")
            .join("sessions");
        std::fs::create_dir_all(&tui_sessions_dir).expect("mkdir tui");
        let tui_path = tui_sessions_dir.join("tui-sess-1.jsonl");
        let mut tui_store = JsonlSessionStore::open_or_create(
            &tui_path,
            "tui-sess-1",
            "/tmp/ws",
            Some("TUI Initial".to_owned()),
        )
        .expect("open tui store");
        tui_store
            .append_message(
                Message::assistant_text("tui reply"),
                Some("gpt-4o-mini".to_owned()),
                None,
                None,
            )
            .expect("append tui message");

        let rebuild_all = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::Rebuild { json: true },
        })
        .expect("rebuild tui projects");
        let rebuild_all_json: serde_json::Value = serde_json::from_str(&rebuild_all).expect("json");
        assert_eq!(rebuild_all_json["sessions_indexed"], 1);

        let tui_renamed = run_sessions_command(&SessionsArgs {
            data_dir: Some(dir.path().to_path_buf()),
            subcommand: SessionSubcommand::Rename {
                session_id: "tui-sess-1".to_owned(),
                title: "TUI Renamed".to_owned(),
                json: false,
            },
        })
        .expect("rename tui session by id");
        assert!(tui_renamed.contains("TUI Renamed"));
        let idx = SqliteSessionIndex::open(dir.path().join("index.sqlite")).expect("open db");
        assert_eq!(
            idx.get_session("tui-sess-1")
                .expect("get tui")
                .expect("tui exists")
                .title
                .as_deref(),
            Some("TUI Renamed")
        );
    }
}
