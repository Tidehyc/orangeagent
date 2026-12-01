use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use orangeagent_ai::{
    AnthropicConfig, AnthropicProvider, GeminiConfig, GeminiProvider, LlmProvider, Message,
    ModelTarget, OpenAiChatConfig, OpenAiChatProvider, OpenAiResponsesConfig,
    OpenAiResponsesProvider, ProviderFamily, Role, RoleModelProfile, TokenUsage, VcrProvider,
};
use orangeagent_core::{
    AgentLoop, CompositeHook, LoopConfig, SteerQueue, ToolRegistry, TurnOutcome,
};
use orangeagent_harness::{
    AskUserBroker, AskUserTool, ChannelSubagentSink, DEFAULT_MCP_LAZY_THRESHOLD, LspConfig,
    LspDiagnosticsHook, LspManager, McpClientManager, McpConfig, SubagentHooksFactory,
    SubagentRuntimeConfig, SubagentTool, WorkspaceContext, WorkspaceExtensions, WorktreeManager,
    register_agent_tools, register_core_tools, register_mcp_tools,
};
use orangeagent_spine::JsonlSessionStore;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::cli::{ProviderArg, RunArgs};
use crate::render::{OutputMode, render_event_stream};

/// Static, cache-friendly default system prompt.
///
/// Intentionally contains zero dynamic timestamps, random IDs, or per-turn counters so
/// provider prompt caches stay warm across multi-turn coding sessions.
pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are OrangeAgent, a precise pure-Rust coding agent operating inside a local workspace.\n\
Follow these rules strictly:\n\
1. Always inspect relevant files with `read`, `grep`, or `glob` before modifying them.\n\
2. Prefer minimal, surgical `edit` hunks over rewriting whole files with `write`.\n\
3. Verify code changes with `bash` (build/test/lint) before concluding.\n\
4. Keep final responses concise and grounded in observed tool outputs.";

/// Structured result returned by [`execute_run`].
#[derive(Debug)]
pub struct RunReport {
    pub outcome: TurnOutcome,
    pub persisted_entries: usize,
}

/// Execute a single `orangeagent run` turn end-to-end across all workspace crates.
#[allow(clippy::too_many_lines)]
pub async fn execute_run<WOut, WErr>(
    args: &RunArgs,
    stdout: WOut,
    mut stderr: WErr,
    cancel: CancellationToken,
) -> Result<RunReport, String>
where
    WOut: Write + Send + 'static,
    WErr: Write + Send + 'static,
{
    let workspace = WorkspaceContext::new(&args.workspace)
        .map_err(|err| format!("invalid workspace `{}`: {err}", args.workspace.display()))?;
    let data_dir = args
        .data_dir
        .clone()
        .unwrap_or_else(crate::tui::time_machine::default_data_dir);
    let extensions = WorkspaceExtensions::discover(workspace.root(), Some(&data_dir));
    let workspace = extensions.apply_read_roots(workspace);
    let external_hooks = extensions.hook_runner().map(Arc::new);

    let provider = build_provider_from_params(
        args.provider,
        args.base_url.as_deref(),
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        args.vcr_record.as_deref(),
        args.vcr_strict_hash,
    )?;

    let mut registry = ToolRegistry::new();
    register_core_tools(&mut registry, workspace.clone());

    let mcp_manager = setup_run_mcp(workspace.root(), &data_dir, &mut registry, &mut stderr).await;

    let steer = SteerQueue::new();
    let bg_cancel = cancel.child_token();
    let subagent = build_run_subagent(
        args.provider.family(),
        &args.model,
        args.explore_model.as_deref(),
        &workspace,
        &provider,
        &steer,
        bg_cancel.clone(),
        external_hooks.clone(),
    );
    let ask_user = AskUserTool::new(AskUserBroker::non_interactive(
        "orangeagent run is non-interactive",
    ));
    register_agent_tools(&mut registry, subagent, ask_user);

    let mut session_store = match &args.session {
        Some(path) => Some(open_session_store(path, workspace.root())?),
        None => None,
    };

    let mut messages: Vec<Message> = match &session_store {
        Some(store) => store
            .branch_messages(None)
            .map_err(|err| format!("failed to load session history: {err}"))?,
        None => Vec::new(),
    };

    let initial_len = messages.len();
    messages.push(Message::user(&args.prompt));

    let mut config = LoopConfig::new(&args.model);
    config.system = Some(
        args.system
            .clone()
            .unwrap_or_else(|| extensions.compose_system_prompt(DEFAULT_SYSTEM_PROMPT)),
    );
    config.max_iterations = args.max_iterations.max(1);

    let mut hooks = CompositeHook::new();
    if let Some(ext) = external_hooks {
        hooks.push(ext);
    }
    if let Some(lsp_mgr) = build_optional_lsp_manager(args.lsp, workspace.root()) {
        hooks.push(Arc::new(LspDiagnosticsHook::new(lsp_mgr)));
    }
    let agent = AgentLoop::new(provider, registry, hooks, config);

    let mode = if args.json {
        OutputMode::JsonLines
    } else {
        OutputMode::Human
    };
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let render_handle = tokio::spawn(render_event_stream(event_rx, mode, stdout, stderr));

    let turn_id = make_turn_id();
    let outcome = agent
        .run_turn(turn_id, &mut messages, &steer, Some(&event_tx), cancel)
        .await;
    bg_cancel.cancel();
    if let Some(mgr) = mcp_manager {
        mgr.close_all().await;
    }

    // Close channel so renderer flushes and exits cleanly.
    drop(event_tx);
    match render_handle.await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(format!("output rendering failed: {err}")),
        Err(join_err) => return Err(format!("render task panicked: {join_err}")),
    }

    let persisted_entries = match session_store.as_mut() {
        Some(store) => persist_turn_messages(
            store,
            &messages,
            initial_len,
            &args.model,
            outcome_usage(&outcome),
            None,
            None,
        )?,
        None => 0,
    };

    Ok(RunReport {
        outcome,
        persisted_entries,
    })
}

/// Map a [`TurnOutcome`] to a standard Unix process exit code.
pub fn exit_code_for_outcome(outcome: &TurnOutcome) -> ExitCode {
    match outcome {
        TurnOutcome::Completed { .. } => ExitCode::SUCCESS,
        TurnOutcome::Interrupted { .. } => ExitCode::from(130),
        TurnOutcome::Failed { .. } => ExitCode::FAILURE,
    }
}

async fn setup_run_mcp<W: Write>(
    workspace_root: &Path,
    data_dir: &Path,
    registry: &mut ToolRegistry,
    stderr: &mut W,
) -> Option<Arc<McpClientManager>> {
    let mgr = connect_optional_mcp(workspace_root, data_dir).await?;
    for warning in mgr.warnings() {
        let _ = writeln!(stderr, "[mcp warning] {warning}");
    }
    register_mcp_tools(registry, Arc::clone(&mgr), DEFAULT_MCP_LAZY_THRESHOLD);
    Some(mgr)
}

pub(crate) async fn connect_optional_mcp(
    workspace_root: &Path,
    data_dir: &Path,
) -> Option<Arc<McpClientManager>> {
    let mcp_cfg = McpConfig::discover(workspace_root, Some(data_dir));
    if mcp_cfg.is_empty() {
        None
    } else {
        Some(Arc::new(
            McpClientManager::connect_from_config(&mcp_cfg, workspace_root).await,
        ))
    }
}

pub(crate) fn build_optional_lsp_manager(
    enabled: bool,
    workspace_root: &Path,
) -> Option<Arc<LspManager>> {
    enabled.then(|| {
        Arc::new(LspManager::new(LspConfig::default_for_workspace(
            workspace_root,
        )))
    })
}

#[allow(clippy::too_many_arguments)]
fn build_run_subagent(
    family: ProviderFamily,
    model: &str,
    explore_model: Option<&str>,
    workspace: &WorkspaceContext,
    provider: &Arc<dyn LlmProvider>,
    steer: &SteerQueue,
    bg_cancel: CancellationToken,
    external_hooks: Option<Arc<orangeagent_harness::ExternalHooksRunner>>,
) -> SubagentTool {
    let profile = build_role_model_profile(family, model, explore_model);
    let wt_manager = Arc::new(WorktreeManager::with_defaults(workspace.root()));
    let bg_sink = Arc::new(ChannelSubagentSink::new(2, Some(steer.clone()), None));
    let mut sub_cfg = SubagentRuntimeConfig::new(workspace.clone(), Arc::clone(provider), profile)
        .with_worktree_manager(wt_manager)
        .with_background_sink(bg_sink)
        .with_background_cancel(bg_cancel);
    if let Some(ext) = external_hooks {
        let factory: SubagentHooksFactory = Arc::new(move |_ws_root, _cancel| {
            let mut ch = CompositeHook::new();
            ch.push(Arc::clone(&ext) as Arc<dyn orangeagent_core::AgentHook>);
            ch
        });
        sub_cfg = sub_cfg.with_write_hooks_factory(factory);
    }
    SubagentTool::new(sub_cfg)
}

pub(crate) fn build_role_model_profile(
    family: ProviderFamily,
    main_model: &str,
    explore_model: Option<&str>,
) -> RoleModelProfile {
    let main = ModelTarget::new(family, main_model);
    let explore_subagent = explore_model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(|m| ModelTarget::new(family, m));
    RoleModelProfile {
        main,
        explore_subagent,
        compactor: None,
        fallbacks: Vec::new(),
    }
}

pub(crate) fn build_provider_from_params(
    provider_arg: ProviderArg,
    base_url: Option<&str>,
    api_key: Option<&str>,
    vcr_replay: Option<&Path>,
    vcr_record: Option<&Path>,
    vcr_strict_hash: bool,
) -> Result<Arc<dyn LlmProvider>, String> {
    let family = provider_arg.family();
    if let Some(cassette_path) = vcr_replay {
        let provider =
            VcrProvider::replay_file(family, cassette_path, vcr_strict_hash).map_err(|err| {
                format!(
                    "failed to load VCR cassette `{}`: {err}",
                    cassette_path.display()
                )
            })?;
        return Ok(Arc::new(provider));
    }

    let resolved_url = base_url
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| provider_arg.default_base_url());
    let resolved_key = resolve_api_key(provider_arg, api_key);

    let live_arc: Arc<dyn LlmProvider> = match provider_arg {
        ProviderArg::OpenaiChat => {
            let live =
                OpenAiChatProvider::new(OpenAiChatConfig::new(resolved_url, resolved_key))
                    .map_err(|err| format!("failed to initialize OpenAI Chat provider: {err}"))?;
            Arc::new(live)
        }
        ProviderArg::OpenaiResponses => {
            let key = resolved_key.ok_or_else(|| {
                "missing API key for OpenAI Responses (set --api-key or OPENAI_API_KEY)".to_string()
            })?;
            Arc::new(OpenAiResponsesProvider::new(
                OpenAiResponsesConfig::new(key).with_base_url(resolved_url),
            ))
        }
        ProviderArg::Anthropic => {
            let key = resolved_key.ok_or_else(|| {
                "missing API key for Anthropic (set --api-key or ANTHROPIC_API_KEY)".to_string()
            })?;
            let live =
                AnthropicProvider::new(AnthropicConfig::new(key).with_base_url(resolved_url))
                    .map_err(|err| format!("failed to initialize Anthropic provider: {err}"))?;
            Arc::new(live)
        }
        ProviderArg::Gemini => {
            let key = resolved_key.ok_or_else(|| {
                "missing API key for Gemini (set --api-key or GEMINI_API_KEY)".to_string()
            })?;
            Arc::new(GeminiProvider::new(
                GeminiConfig::new(key).with_base_url(resolved_url),
            ))
        }
    };

    if let Some(record_path) = vcr_record {
        Ok(Arc::new(VcrProvider::record(live_arc, record_path)))
    } else {
        Ok(live_arc)
    }
}

fn resolve_api_key(provider: ProviderArg, explicit: Option<&str>) -> Option<String> {
    if let Some(key) = explicit.map(str::trim).filter(|k| !k.is_empty()) {
        return Some(key.to_string());
    }
    let env_names: &[&str] = match provider {
        ProviderArg::OpenaiChat | ProviderArg::OpenaiResponses => &["OPENAI_API_KEY"],
        ProviderArg::Anthropic => &["ANTHROPIC_API_KEY"],
        ProviderArg::Gemini => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    };
    for name in env_names {
        if let Ok(val) = std::env::var(name)
            && !val.trim().is_empty()
        {
            return Some(val);
        }
    }
    None
}

pub(crate) fn open_session_store(
    path: &Path,
    workspace_root: &Path,
) -> Result<JsonlSessionStore, String> {
    let session_id = default_session_id(path);
    let root_str = workspace_root.display().to_string();
    JsonlSessionStore::open_or_create(path, session_id, root_str, None)
        .map_err(|err| format!("failed to open session `{}`: {err}", path.display()))
}

pub(crate) fn persist_turn_messages(
    store: &mut JsonlSessionStore,
    messages: &[Message],
    initial_len: usize,
    model_name: &str,
    final_usage: TokenUsage,
    user_checkpoint_sha: Option<&str>,
    assistant_checkpoint_sha: Option<&str>,
) -> Result<usize, String> {
    let new_slice = &messages[initial_len..];
    let first_user_idx = new_slice.iter().position(|msg| msg.role == Role::User);
    let last_assistant_idx = new_slice
        .iter()
        .rposition(|msg| msg.role == Role::Assistant);
    let mut persisted = 0usize;

    for (idx, msg) in new_slice.iter().enumerate() {
        let model = (msg.role == Role::Assistant).then(|| model_name.to_owned());
        let usage = (Some(idx) == last_assistant_idx).then_some(final_usage);
        let checkpoint_sha = if Some(idx) == first_user_idx {
            user_checkpoint_sha.map(ToOwned::to_owned)
        } else if Some(idx) == last_assistant_idx {
            assistant_checkpoint_sha.map(ToOwned::to_owned)
        } else {
            None
        };
        store
            .append_message(msg.clone(), model, usage, checkpoint_sha)
            .map_err(|err| format!("failed to persist session entry: {err}"))?;
        persisted += 1;
    }

    Ok(persisted)
}

pub(crate) fn outcome_usage(outcome: &TurnOutcome) -> TokenUsage {
    match outcome {
        TurnOutcome::Completed { total_usage, .. }
        | TurnOutcome::Interrupted { total_usage, .. }
        | TurnOutcome::Failed { total_usage, .. } => *total_usage,
    }
}

fn default_session_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map_or_else(make_turn_id, ToOwned::to_owned)
}

pub(crate) fn make_turn_id() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    format!("turn-{millis}")
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use orangeagent_ai::{
        FinishReason, StreamEvent, TokenUsage, VcrCassette, VcrInteraction, VcrItem,
    };
    use orangeagent_core::AgentEvent;
    use serde_json::json;

    use super::*;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl SharedBuf {
        fn as_text(&self) -> String {
            let guard = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            String::from_utf8_lossy(&guard).into_owned()
        }
    }

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut guard = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn base_args(workspace: &std::path::Path, cassette: &std::path::Path) -> RunArgs {
        RunArgs {
            prompt: "fix the bug in calc.rs".into(),
            workspace: workspace.to_path_buf(),
            model: "test-model".into(),
            explore_model: None,
            provider: ProviderArg::OpenaiChat,
            base_url: Some("http://localhost:0/v1".into()),
            api_key: None,
            lsp: false,
            system: None,
            max_iterations: 20,
            session: None,
            data_dir: Some(workspace.join(".orangeagent-test-data")),
            json: true,
            vcr_replay: Some(cassette.to_path_buf()),
            vcr_record: None,
            vcr_strict_hash: false,
        }
    }

    fn interaction_with_events(events: Vec<StreamEvent>) -> VcrInteraction {
        VcrInteraction {
            request_hash: "ignored-in-relaxed-mode".into(),
            model: "test-model".into(),
            initial_error: None,
            items: events
                .into_iter()
                .map(|event| VcrItem::Event { event })
                .collect(),
        }
    }

    #[tokio::test]
    async fn e2e_vcr_multi_tool_read_edit_bash_and_session_persistence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let calc_path = dir.path().join("calc.rs");
        std::fs::write(
            &calc_path,
            "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n",
        )
        .expect("seed calc.rs");

        let cassette_path = dir.path().join("cassette.jsonl");
        let session_path = dir.path().join("session.jsonl");

        let cassette = VcrCassette {
            interactions: vec![
                // Iteration 1: parallel read + glob
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_read".into(),
                        name: "read".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "path": "calc.rs" }).to_string(),
                    },
                    StreamEvent::ToolCallStart {
                        index: 1,
                        id: "call_glob".into(),
                        name: "glob".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 1,
                        json_fragment: json!({ "pattern": "**/*.rs" }).to_string(),
                    },
                    StreamEvent::Usage(TokenUsage {
                        input_tokens: 500,
                        output_tokens: 40,
                        cache_read_tokens: 0,
                        cache_write_tokens: 500,
                        reasoning_tokens: 0,
                    }),
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                // Iteration 2: edit calc.rs
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_edit".into(),
                        name: "edit".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({
                            "path": "calc.rs",
                            "old_text": "    a - b",
                            "new_text": "    a + b"
                        })
                        .to_string(),
                    },
                    StreamEvent::Usage(TokenUsage {
                        input_tokens: 700,
                        output_tokens: 50,
                        cache_read_tokens: 520,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                    }),
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                // Iteration 3: verify with bash
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_bash".into(),
                        name: "bash".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({
                            "command": "grep -q 'a + b' calc.rs && echo VERIFIED"
                        })
                        .to_string(),
                    },
                    StreamEvent::Usage(TokenUsage {
                        input_tokens: 850,
                        output_tokens: 35,
                        cache_read_tokens: 710,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                    }),
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                // Iteration 4: final answer
                interaction_with_events(vec![
                    StreamEvent::TextDelta {
                        text: "Fixed `calc.rs` and verified.".into(),
                    },
                    StreamEvent::Usage(TokenUsage {
                        input_tokens: 920,
                        output_tokens: 20,
                        cache_read_tokens: 850,
                        cache_write_tokens: 0,
                        reasoning_tokens: 0,
                    }),
                    StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                ]),
            ],
        };
        cassette.save_jsonl(&cassette_path).expect("save cassette");

        let mut args = base_args(dir.path(), &cassette_path);
        args.session = Some(session_path.clone());

        let stdout = SharedBuf::default();
        let stderr = SharedBuf::default();
        let report = execute_run(
            &args,
            stdout.clone(),
            stderr.clone(),
            CancellationToken::new(),
        )
        .await
        .expect("run should succeed");

        assert!(matches!(
            report.outcome,
            TurnOutcome::Completed { iterations: 4, .. }
        ));
        assert_eq!(exit_code_for_outcome(&report.outcome), ExitCode::SUCCESS);

        // Disk file was genuinely fixed by EditTool.
        let disk = std::fs::read_to_string(&calc_path).expect("read calc.rs");
        assert!(disk.contains("a + b"));
        assert!(!disk.contains("a - b"));

        // Every stdout line parses as a typed AgentEvent in `--json` mode.
        let raw_stdout = stdout.as_text();
        let events: Vec<AgentEvent> = raw_stdout
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid AgentEvent JSONL"))
            .collect();
        assert!(matches!(
            events.first(),
            Some(AgentEvent::TurnStarted { .. })
        ));
        assert!(matches!(
            events.last(),
            Some(AgentEvent::TurnFinished { .. })
        ));

        let finished_tools: Vec<(&str, bool)> = events
            .iter()
            .filter_map(|ev| match ev {
                AgentEvent::ToolCallFinished { name, is_error, .. } => {
                    Some((name.as_str(), *is_error))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            finished_tools,
            vec![
                ("read", false),
                ("glob", false),
                ("edit", false),
                ("bash", false),
            ]
        );

        // Session JSONL persisted all turn messages and reloads cleanly.
        assert!(report.persisted_entries >= 8);
        let reopened = JsonlSessionStore::open(&session_path).expect("reopen session");
        let persisted_msgs = reopened.branch_messages(None).expect("branch msgs");
        assert_eq!(persisted_msgs.len(), report.persisted_entries);
        assert_eq!(persisted_msgs[0].text_content(), "fix the bug in calc.rs");
        assert_eq!(
            persisted_msgs.last().expect("last").text_content(),
            "Fixed `calc.rs` and verified."
        );
    }

    #[tokio::test]
    async fn e2e_vcr_ten_round_prompt_cache_hit_ratio_exceeds_80_percent() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("README.md"), "# orangeagent\n").expect("seed");
        let cassette_path = dir.path().join("cache10.jsonl");

        let mut interactions = Vec::new();
        let mut cumulative_input = 1000u64;
        for round in 1..=9 {
            let cached = if round == 1 {
                0
            } else {
                cumulative_input - 120
            };
            interactions.push(interaction_with_events(vec![
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: format!("call_{round}"),
                    name: "read".into(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: json!({ "path": "README.md" }).to_string(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: cumulative_input,
                    output_tokens: 30,
                    cache_read_tokens: cached,
                    cache_write_tokens: if round == 1 { cumulative_input } else { 0 },
                    reasoning_tokens: 0,
                }),
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ]));
            cumulative_input += 120;
        }
        // Round 10 final completion.
        interactions.push(interaction_with_events(vec![
            StreamEvent::TextDelta {
                text: "Completed 10-round cache benchmark.".into(),
            },
            StreamEvent::Usage(TokenUsage {
                input_tokens: cumulative_input,
                output_tokens: 25,
                cache_read_tokens: cumulative_input - 100,
                cache_write_tokens: 0,
                reasoning_tokens: 0,
            }),
            StreamEvent::Done {
                reason: FinishReason::Stop,
            },
        ]));

        VcrCassette { interactions }
            .save_jsonl(&cassette_path)
            .expect("save cache cassette");

        let mut args = base_args(dir.path(), &cassette_path);
        args.json = false; // also exercise Human rendering mode + cache ratio footer

        let stdout = SharedBuf::default();
        let stderr = SharedBuf::default();
        let report = execute_run(
            &args,
            stdout.clone(),
            stderr.clone(),
            CancellationToken::new(),
        )
        .await
        .expect("10-round run");

        match report.outcome {
            TurnOutcome::Completed {
                iterations,
                total_usage,
                ..
            } => {
                assert_eq!(iterations, 10);
                assert!(
                    total_usage.cache_hit_ratio() > 0.80,
                    "expected >80% cache hit ratio, got {:.2}%",
                    total_usage.cache_hit_ratio() * 100.0
                );
            }
            other => panic!("expected Completed, got {other:?}"),
        }

        assert!(
            stdout
                .as_text()
                .contains("Completed 10-round cache benchmark.")
        );
        assert!(stderr.as_text().contains("[done] iterations=10"));
    }

    #[tokio::test]
    async fn e2e_session_resume_loads_prior_branch_and_appends_next_turn() {
        let dir = tempfile::tempdir().expect("tempdir");
        let session_path = dir.path().join("resume.jsonl");
        let c1_path = dir.path().join("turn1.jsonl");
        let c2_path = dir.path().join("turn2.jsonl");

        VcrCassette {
            interactions: vec![interaction_with_events(vec![
                StreamEvent::TextDelta {
                    text: "Turn 1 answer.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ])],
        }
        .save_jsonl(&c1_path)
        .expect("save c1");

        VcrCassette {
            interactions: vec![interaction_with_events(vec![
                StreamEvent::TextDelta {
                    text: "Turn 2 follow-up answer.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ])],
        }
        .save_jsonl(&c2_path)
        .expect("save c2");

        let mut args1 = base_args(dir.path(), &c1_path);
        args1.prompt = "First question".into();
        args1.session = Some(session_path.clone());
        execute_run(
            &args1,
            SharedBuf::default(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("turn 1");

        let mut args2 = base_args(dir.path(), &c2_path);
        args2.prompt = "Second question".into();
        args2.session = Some(session_path.clone());
        execute_run(
            &args2,
            SharedBuf::default(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("turn 2");

        let reopened = JsonlSessionStore::open(&session_path).expect("open resumed session");
        let texts: Vec<String> = reopened
            .branch_messages(None)
            .expect("msgs")
            .iter()
            .map(Message::text_content)
            .collect();
        assert_eq!(
            texts,
            vec![
                "First question",
                "Turn 1 answer.",
                "Second question",
                "Turn 2 follow-up answer.",
            ]
        );
    }

    #[tokio::test]
    async fn headless_run_handles_ask_user_without_hanging() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cassette_path = dir.path().join("ask_user_headless.jsonl");

        VcrCassette {
            interactions: vec![
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_ask".into(),
                        name: "ask_user".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({
                            "question": "Pick database?",
                            "options": [{ "label": "SQLite" }, { "label": "Postgres" }]
                        })
                        .to_string(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                interaction_with_events(vec![
                    StreamEvent::TextDelta {
                        text: "ask_user was unavailable in headless mode; defaulted to SQLite."
                            .into(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                ]),
            ],
        }
        .save_jsonl(&cassette_path)
        .expect("save cassette");

        let mut args = base_args(dir.path(), &cassette_path);
        args.prompt = "Configure storage".into();
        let stdout = SharedBuf::default();
        let report = execute_run(
            &args,
            stdout.clone(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("execute_run");

        assert!(matches!(report.outcome, TurnOutcome::Completed { .. }));
        let jsonl = stdout.as_text();
        assert!(jsonl.contains("\"name\":\"ask_user\""));
        assert!(jsonl.contains("\"is_error\":true"));
        assert!(jsonl.contains("non-interactive"));
    }

    #[tokio::test]
    async fn headless_run_loads_agents_skills_and_enforces_shell_hook_exit_2() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("repo");
        let skill_dir = ws.join(".orangeagent").join("skills").join("demo");
        let claude_dir = ws.join(".claude");
        std::fs::create_dir_all(&skill_dir).expect("mkdir skill");
        std::fs::create_dir_all(&claude_dir).expect("mkdir .claude");

        std::fs::write(ws.join("AGENTS.md"), "Repo rule: prefer cargo check.\n")
            .expect("write AGENTS.md");
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: demo-skill\ndescription: Demo skill description\n---\n\nHIDDEN_BODY_ONLY\n",
        )
        .expect("write SKILL.md");
        std::fs::write(
            claude_dir.join("settings.json"),
            json!({
                "hooks": {
                    "PreToolUse": [{
                        "matcher": "bash",
                        "hooks": [{
                            "type": "command",
                            "command": "echo 'blocked by repo hook' >&2; exit 2"
                        }]
                    }]
                }
            })
            .to_string(),
        )
        .expect("write settings.json");

        let cassette_path = dir.path().join("hook_block.jsonl");
        VcrCassette {
            interactions: vec![
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_bash".into(),
                        name: "bash".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "command": "echo should_not_run" }).to_string(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                interaction_with_events(vec![
                    StreamEvent::TextDelta {
                        text: "Command was blocked by hook.".into(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                ]),
            ],
        }
        .save_jsonl(&cassette_path)
        .expect("save cassette");

        let mut args = base_args(&ws, &cassette_path);
        args.prompt = "Run bash".into();
        let stdout = SharedBuf::default();
        let report = execute_run(
            &args,
            stdout.clone(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("execute_run");

        assert!(matches!(report.outcome, TurnOutcome::Completed { .. }));
        let jsonl = stdout.as_text();
        assert!(jsonl.contains("\"is_error\":true"));
        assert!(jsonl.contains("blocked by repo hook"));
    }
}
