use std::fmt::Write as _;
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use orangeagent_ai::{Message, ProviderRequest, StreamEvent};
use orangeagent_harness::{WorkspaceContext, WorkspaceExtensions};
use orangeagent_sandbox::{OsSandbox, SandboxPolicy};
use orangeagent_spine::SqliteSessionIndex;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::cli::DoctorArgs;
use crate::runner::build_provider_from_params;
use crate::tui::time_machine::default_data_dir;

const LLM_PROBE_TIMEOUT: Duration = Duration::from_secs(15);

/// Severity status for a single [`DoctorCheck`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

/// Individual diagnostic check item emitted by [`run_doctor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
}

/// Aggregated report returned by `orangeagent doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub checks: Vec<DoctorCheck>,
}

/// Execute local health diagnostics and optional `--probe` LLM connectivity check.
pub async fn run_doctor(args: &DoctorArgs, cancel: CancellationToken) -> DoctorReport {
    let mut checks = Vec::new();
    let data_dir = args.data_dir.clone().unwrap_or_else(default_data_dir);

    let ws_ctx = match WorkspaceContext::new(&args.workspace) {
        Ok(ctx) => {
            checks.push(DoctorCheck {
                name: "workspace".to_owned(),
                status: CheckStatus::Ok,
                detail: format!("valid workspace root `{}`", ctx.root().display()),
                latency_ms: None,
            });
            Some(ctx)
        }
        Err(err) => {
            checks.push(DoctorCheck {
                name: "workspace".to_owned(),
                status: CheckStatus::Fail,
                detail: format!("invalid workspace `{}`: {err}", args.workspace.display()),
                latency_ms: None,
            });
            None
        }
    };

    checks.push(check_data_dir(&data_dir));
    checks.push(check_sqlite_index(&data_dir));

    if let Some(ws) = &ws_ctx {
        checks.push(check_sandbox(ws.root()).await);
        let extensions = WorkspaceExtensions::discover(ws.root(), Some(&data_dir));
        checks.push(DoctorCheck {
            name: "extensions".to_owned(),
            status: CheckStatus::Ok,
            detail: format!(
                "AGENTS.md={}, skills={}, hooks={}",
                extensions.instructions.documents.len(),
                extensions.skills.skills.len(),
                extensions.hooks.rules.len(),
            ),
            latency_ms: None,
        });
    }

    if args.probe {
        checks.push(run_llm_probe(args, cancel).await);
    }

    let ok = checks.iter().all(|check| check.status != CheckStatus::Fail);
    DoctorReport { ok, checks }
}

fn check_data_dir(data_dir: &std::path::Path) -> DoctorCheck {
    if let Err(err) = std::fs::create_dir_all(data_dir) {
        return DoctorCheck {
            name: "data_dir".to_owned(),
            status: CheckStatus::Fail,
            detail: format!("failed to create `{}`: {err}", data_dir.display()),
            latency_ms: None,
        };
    }

    let probe_file = data_dir.join(format!(".doctor-probe-{}", std::process::id()));
    match std::fs::write(&probe_file, b"ok") {
        Ok(()) => {
            let _ = std::fs::remove_file(&probe_file);
            DoctorCheck {
                name: "data_dir".to_owned(),
                status: CheckStatus::Ok,
                detail: format!("writable `{}`", data_dir.display()),
                latency_ms: None,
            }
        }
        Err(err) => DoctorCheck {
            name: "data_dir".to_owned(),
            status: CheckStatus::Fail,
            detail: format!("data_dir `{}` is not writable: {err}", data_dir.display()),
            latency_ms: None,
        },
    }
}

fn check_sqlite_index(data_dir: &std::path::Path) -> DoctorCheck {
    let db_path = data_dir.join("index.sqlite");
    match SqliteSessionIndex::open(&db_path) {
        Ok(_) => DoctorCheck {
            name: "sqlite_index".to_owned(),
            status: CheckStatus::Ok,
            detail: format!("SQLite WAL ready (`{}`)", db_path.display()),
            latency_ms: None,
        },
        Err(err) => DoctorCheck {
            name: "sqlite_index".to_owned(),
            status: CheckStatus::Fail,
            detail: format!("failed to open `{}`: {err}", db_path.display()),
            latency_ms: None,
        },
    }
}

async fn check_sandbox(workspace_root: &std::path::Path) -> DoctorCheck {
    let started = Instant::now();
    let policy = SandboxPolicy::workspace_offline(workspace_root);
    let sandbox = match OsSandbox::new(&policy) {
        Ok(sb) => sb,
        Err(err) => {
            return DoctorCheck {
                name: "sandbox".to_owned(),
                status: CheckStatus::Warn,
                detail: format!("sandbox init unavailable: {err}"),
                latency_ms: Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
            };
        }
    };

    match sandbox.probe().await {
        Ok(report) => DoctorCheck {
            name: "sandbox".to_owned(),
            status: CheckStatus::Ok,
            detail: format!(
                "backend={:?}, write_outside_blocked={}, network_blocked={}, pdeathsig={}",
                report.backend,
                report.write_outside_blocked,
                report.network_blocked,
                report.pdeathsig_armed
            ),
            latency_ms: Some(u64::try_from(report.elapsed.as_millis()).unwrap_or(u64::MAX)),
        },
        Err(err) => DoctorCheck {
            name: "sandbox".to_owned(),
            status: CheckStatus::Warn,
            detail: format!("sandbox probe warning: {err}"),
            latency_ms: Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        },
    }
}

async fn run_llm_probe(args: &DoctorArgs, cancel: CancellationToken) -> DoctorCheck {
    let started = Instant::now();
    let provider = match build_provider_from_params(
        args.provider,
        args.base_url.as_deref(),
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        None,
        args.vcr_strict_hash,
    ) {
        Ok(p) => p,
        Err(err) => {
            return DoctorCheck {
                name: "llm_probe".to_owned(),
                status: CheckStatus::Fail,
                detail: err,
                latency_ms: Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
            };
        }
    };

    let req = ProviderRequest {
        model: args.model.clone(),
        system: None,
        messages: vec![Message::user("Respond with OK.")],
        tools: Vec::new(),
        max_tokens: Some(8),
        temperature: Some(0.0),
    };

    let probe_fut = async {
        let mut stream = provider
            .stream(req, cancel.clone())
            .await
            .map_err(|err| format!("provider stream failed: {err}"))?;
        let mut saw_output = false;
        while let Some(item) = stream.next().await {
            match item {
                Ok(StreamEvent::TextDelta { .. } | StreamEvent::Done { .. }) => {
                    saw_output = true;
                    break;
                }
                Ok(_) => {}
                Err(err) => return Err(format!("stream error: {err}")),
            }
        }
        if saw_output {
            Ok(())
        } else {
            Err("provider stream ended without output".to_owned())
        }
    };

    match tokio::time::timeout(LLM_PROBE_TIMEOUT, probe_fut).await {
        Ok(Ok(())) => DoctorCheck {
            name: "llm_probe".to_owned(),
            status: CheckStatus::Ok,
            detail: format!("provider={:?}, model={}", args.provider, args.model),
            latency_ms: Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        },
        Ok(Err(err)) => DoctorCheck {
            name: "llm_probe".to_owned(),
            status: CheckStatus::Fail,
            detail: err,
            latency_ms: Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        },
        Err(_) => DoctorCheck {
            name: "llm_probe".to_owned(),
            status: CheckStatus::Fail,
            detail: format!("LLM probe timed out after {}s", LLM_PROBE_TIMEOUT.as_secs()),
            latency_ms: Some(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        },
    }
}

/// Render [`DoctorReport`] as pretty human-readable text or JSON.
pub fn format_doctor_report(report: &DoctorReport, json: bool) -> String {
    if json {
        return serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".to_owned());
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "OrangeAgent Doctor: {}",
        if report.ok { "HEALTHY" } else { "FAILED" }
    );
    for check in &report.checks {
        let badge = match check.status {
            CheckStatus::Ok => "OK",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
        };
        if let Some(ms) = check.latency_ms {
            let _ = writeln!(out, "  [{badge}] {} ({ms}ms): {}", check.name, check.detail);
        } else {
            let _ = writeln!(out, "  [{badge}] {}: {}", check.name, check.detail);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use orangeagent_ai::{FinishReason, StreamEvent, VcrCassette, VcrInteraction, VcrItem};

    use super::*;
    use crate::cli::ProviderArg;

    #[tokio::test]
    async fn doctor_local_checks_pass_on_valid_workspace() {
        let ws = tempfile::tempdir().expect("ws");
        let data = tempfile::tempdir().expect("data");
        let args = DoctorArgs {
            workspace: ws.path().to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            provider: ProviderArg::OpenaiChat,
            base_url: None,
            api_key: None,
            data_dir: Some(data.path().to_path_buf()),
            probe: false,
            json: false,
            vcr_replay: None,
            vcr_strict_hash: false,
        };

        let report = run_doctor(&args, CancellationToken::new()).await;
        assert!(report.ok, "report failed: {report:?}");
        assert!(report.checks.iter().any(|c| c.name == "workspace"));
        assert!(report.checks.iter().any(|c| c.name == "sqlite_index"));
        assert!(!report.checks.iter().any(|c| c.name == "llm_probe"));
    }

    #[tokio::test]
    async fn doctor_probe_succeeds_with_vcr_cassette_and_reports_latency() {
        let ws = tempfile::tempdir().expect("ws");
        let data = tempfile::tempdir().expect("data");
        let cassette_path = data.path().join("probe.jsonl");
        let cassette = VcrCassette {
            interactions: vec![VcrInteraction {
                request_hash: "any".to_owned(),
                model: "gpt-4o-mini".to_owned(),
                initial_error: None,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "OK".to_owned(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
            }],
        };
        cassette.save_jsonl(&cassette_path).expect("write cassette");

        let args = DoctorArgs {
            workspace: ws.path().to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            provider: ProviderArg::OpenaiChat,
            base_url: None,
            api_key: None,
            data_dir: Some(data.path().to_path_buf()),
            probe: true,
            json: true,
            vcr_replay: Some(cassette_path),
            vcr_strict_hash: false,
        };

        let report = run_doctor(&args, CancellationToken::new()).await;
        assert!(report.ok, "probe report failed: {report:?}");
        let probe_check = report
            .checks
            .iter()
            .find(|c| c.name == "llm_probe")
            .expect("llm_probe present");
        assert_eq!(probe_check.status, CheckStatus::Ok);
        assert!(probe_check.latency_ms.is_some());
        let formatted = format_doctor_report(&report, true);
        assert!(formatted.contains("llm_probe"));
    }
}
