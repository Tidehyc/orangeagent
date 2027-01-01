use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use orangeagent_ai::{
    AnthropicConfig, AnthropicProvider, CacheTtl, GeminiConfig, GeminiProvider, LlmProvider,
    Message, ModelPricing, ModelTarget, OpenAiChatConfig, OpenAiChatProvider,
    OpenAiResponsesConfig, OpenAiResponsesProvider, PricingCatalog, ProviderFamily, Role,
    RoleModelProfile, TokenUsage, VcrProvider,
};
use orangeagent_context::{
    CompactionConfig, CompactionKind, CompactionRecord, PtlTruncationBoundary,
    ResilientCompactionSummarizer, SpillConfig, StickyConstraint, StickyConstraintLedger,
    is_compaction_summary_message, parse_compaction_prefix, render_compaction_prefix,
};
use orangeagent_core::{
    AgentLoop, CompositeHook, ContextGovernance, LoopConfig, SteerQueue, ToolRegistry, TurnOutcome,
};
use orangeagent_harness::{
    AskUserBroker, AskUserTool, ChannelSubagentSink, CompactTool, DEFAULT_MCP_LAZY_THRESHOLD,
    ExpandSpanTool, LspConfig, LspDiagnosticsHook, LspManager, McpClientManager, McpConfig,
    ShadowCheckpoint, ShadowGit, ShadowGitConfig, SnapshotOutcome, SubagentHooksFactory,
    SubagentRuntimeConfig, SubagentTool, WorkspaceContext, WorkspaceExtensions, WorktreeManager,
    register_agent_tools, register_mcp_tools,
};
use orangeagent_sandbox::{ApprovalBroker, OsSandbox, SandboxProfile};
use orangeagent_spine::{
    CompactionSpanMeta, EntryKind, JsonlSessionStore, JsonlSpanRecallSink, MemorySearchTool,
    SqliteSessionIndex, TaskGraphTool, TaskStore,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::approval_hook::ApprovalGuardHook;
use crate::cli::{ProviderArg, RunArgs, SandboxProfileArg};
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

/// Per-session dynamic system prompt context emitted after
/// [`orangeagent_context::SYSTEM_PROMPT_DYNAMIC_BOUNDARY`] with `cache_control: None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DynamicSystemContext {
    pub workspace_root: PathBuf,
    pub memory_indexed_sessions: Option<usize>,
    pub memory_dir_index: Option<String>,
    pub mcp_servers: usize,
    pub mcp_tools: usize,
    pub mcp_warnings: Vec<String>,
}

impl DynamicSystemContext {
    pub(crate) fn from_runtime(
        workspace_root: &Path,
        memory_index: Option<&SqliteSessionIndex>,
        mcp_manager: Option<&McpClientManager>,
    ) -> Self {
        let memory_indexed_sessions =
            memory_index.map(|idx| idx.list_sessions(100).map_or(0, |sessions| sessions.len()));
        let memory_dir_index =
            orangeagent_spine::MemoryDirStore::for_workspace(workspace_root).load_index();
        let (mcp_servers, mcp_tools, mcp_warnings) = match mcp_manager {
            Some(mgr) => (
                mgr.server_count(),
                mgr.total_tools(),
                mgr.warnings().to_vec(),
            ),
            None => (0, 0, Vec::new()),
        };
        Self {
            workspace_root: workspace_root.to_path_buf(),
            memory_indexed_sessions,
            memory_dir_index,
            mcp_servers,
            mcp_tools,
            mcp_warnings,
        }
    }

    pub(crate) fn render_section(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::new();
        let _ = writeln!(
            out,
            "<environment>\nworkspace_root: {}\nos: {} ({})\n</environment>",
            self.workspace_root.display(),
            std::env::consts::OS,
            std::env::consts::ARCH
        );

        let memory_status = match self.memory_indexed_sessions {
            Some(count) => format!("enabled (indexed_sessions: {count})"),
            None => "disabled".to_owned(),
        };
        let _ = writeln!(
            out,
            "\n<memory_index>\nstatus: {memory_status}\n</memory_index>"
        );
        if let Some(mem_dir) = &self.memory_dir_index {
            let _ = writeln!(out, "\n<memory_dir>\n{}\n</memory_dir>", mem_dir.trim());
        }

        let mcp_mode = if self.mcp_tools == 0 {
            "none"
        } else if self.mcp_tools > DEFAULT_MCP_LAZY_THRESHOLD {
            "lazy"
        } else {
            "direct"
        };
        let _ = writeln!(
            out,
            "\n<mcp_status>\nservers: {}\ntools: {} ({mcp_mode})",
            self.mcp_servers, self.mcp_tools
        );
        if !self.mcp_warnings.is_empty() {
            let _ = writeln!(out, "warnings: {}", self.mcp_warnings.join("; "));
        }
        out.push_str("</mcp_status>");
        out
    }
}

/// Compose static system prompt (`base_prompt` + `AGENTS.md` + `<available_skills>`)
/// followed by [`orangeagent_context::SYSTEM_PROMPT_DYNAMIC_BOUNDARY`] and dynamic
/// runtime context (environment, memory index, MCP status).
pub(crate) fn compose_runtime_system_prompt(
    base_prompt: &str,
    extensions: &WorkspaceExtensions,
    dynamic: &DynamicSystemContext,
) -> String {
    let static_prompt = extensions.compose_system_prompt(base_prompt);
    let dynamic_section = dynamic.render_section();
    orangeagent_context::compose_system_prompt_with_boundary(&static_prompt, Some(&dynamic_section))
}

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

    let mut session_store = match &args.session {
        Some(path) => Some(open_session_store(path, workspace.root())?),
        None => None,
    };

    // Route OpenAI prompt-cache lookups by session so multi-turn and
    // multi-iteration requests stick to the same cache shard. Without a
    // session file, fall back to a per-process key (still stable across the
    // iterations of this turn).
    let prompt_cache_key = match (&args.session, &session_store) {
        (_, Some(store)) if store.session_id().is_some() => {
            store.session_id().unwrap_or_default().to_owned()
        }
        (Some(path), _) => default_session_id(path),
        (None, _) => make_turn_id(),
    };
    let provider = build_provider_with_options(
        args.provider,
        args.base_url.as_deref(),
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        args.vcr_record.as_deref(),
        args.vcr_strict_hash,
        &ProviderBuildOptions::from_tuning(&args.tuning, Some(prompt_cache_key)),
    )?;
    let role_routing = build_role_routing_bundle(
        args.provider,
        &args.model,
        args.explore_model.as_deref(),
        args.fallback_model.as_deref(),
        &args.routing,
        args.base_url.as_deref(),
        args.api_key.as_deref(),
        args.vcr_replay.as_deref(),
        args.vcr_strict_hash,
        &ProviderBuildOptions::from_tuning(&args.tuning, None),
    )?;

    let steer = SteerQueue::new();
    let pricing = load_layered_pricing_catalog(&data_dir);
    let os_sandbox = init_optional_os_sandbox(workspace.root(), &data_dir, args.sandbox);
    let context_gov = build_context_governance_with_compactor(
        Arc::clone(&provider),
        &args.model,
        role_routing.compactor_provider.as_ref().map(Arc::clone),
        role_routing.compactor_model.as_deref(),
        &pricing,
        &data_dir,
    )
    .with_on_compaction(Arc::new({
        let ws = workspace.clone();
        move || ws.read_tracker().clear_ranges()
    }));
    let todo_tracker = orangeagent_harness::TodoTracker::new();
    let bg_cancel = cancel.child_token();
    let wt_manager = Arc::new(WorktreeManager::with_defaults(workspace.root()));
    let _ = wt_manager.prune_stale_on_startup().await;
    let mut registry = ToolRegistry::new();
    orangeagent_harness::register_core_tools_with_session_runtime(
        &mut registry,
        workspace.clone(),
        orangeagent_harness::CoreToolsSessionRuntime {
            sandbox: os_sandbox.clone(),
            steer: Some(steer.clone()),
            bash_background_cancel: Some(bg_cancel.clone()),
            todo_tracker: Some(todo_tracker.clone()),
            ..orangeagent_harness::CoreToolsSessionRuntime::default()
        },
    );
    orangeagent_harness::register_worktree_tools(&mut registry, Arc::clone(&wt_manager));
    registry.register(Arc::new(CompactTool::new(context_gov.compaction_trigger())));
    if let Some(store) = &session_store {
        registry.register(Arc::new(ExpandSpanTool::new(Arc::new(
            JsonlSpanRecallSink::new(store.path()),
        ))));
    }
    registry.register(Arc::new(TaskGraphTool::new(TaskStore::new(
        workspace.root().join(".tasks"),
    ))));

    let memory_index = open_optional_memory_index(&data_dir);
    if let Some(index) = &memory_index {
        let (rewrite_provider, rewrite_model) = match (
            role_routing.explore_provider.as_ref(),
            args.explore_model.as_deref(),
        ) {
            (Some(ep), Some(em)) => (Arc::clone(ep), em),
            (_, Some(em)) => (Arc::clone(&provider), em),
            (_, None) => (Arc::clone(&provider), args.model.as_str()),
        };
        registry.register(Arc::new(
            MemorySearchTool::new(Arc::clone(index))
                .with_hybrid_rewrite(rewrite_provider, rewrite_model),
        ));
    }

    let mcp_manager = setup_run_mcp(workspace.root(), &data_dir, &mut registry, &mut stderr).await;

    let fork_snapshot = orangeagent_core::ForkSnapshotHandle::new();
    let subagent = build_run_subagent(
        role_routing.profile.clone(),
        role_routing.explore_provider.clone(),
        &workspace,
        &provider,
        &steer,
        bg_cancel.clone(),
        external_hooks.clone(),
        fork_snapshot.clone(),
        os_sandbox,
        args.sandbox.guard_profile(),
        Arc::clone(&wt_manager),
    );
    let ask_user = AskUserTool::new(AskUserBroker::non_interactive(
        "orangeagent run is non-interactive",
    ));
    register_agent_tools(&mut registry, subagent, ask_user);

    let mut messages: Vec<Message> = match &session_store {
        Some(store) => store
            .branch_messages(None)
            .map_err(|err| format!("failed to load session history: {err}"))?,
        None => Vec::new(),
    };

    let initial_len = messages.len();
    let user_prompt = if let Some(store) = &session_store
        && !messages.is_empty()
        && let Some(drift_block) =
            detect_session_resume_drift(store, workspace.root(), &data_dir).await
    {
        format!("{drift_block}\n\n{}", args.prompt)
    } else {
        args.prompt.clone()
    };
    messages.push(Message::user(user_prompt));

    let mut config = LoopConfig::new(&args.model);
    let dynamic_ctx = DynamicSystemContext::from_runtime(
        workspace.root(),
        memory_index.as_deref(),
        mcp_manager.as_deref(),
    );
    config.system = Some(args.system.clone().unwrap_or_else(|| {
        compose_runtime_system_prompt(DEFAULT_SYSTEM_PROMPT, &extensions, &dynamic_ctx)
    }));
    config.max_iterations = args.max_iterations.max(1);
    config.fallback_model = args.fallback_model.clone();
    config.model_profile = Some(role_routing.profile.clone());

    let mut hooks = CompositeHook::new();
    if let Some(ext) = external_hooks {
        hooks.push(ext);
    }
    hooks.push(Arc::new(orangeagent_harness::TodoNagHook::new(
        todo_tracker,
        steer.clone(),
    )));
    if let Some(lsp_mgr) = build_optional_lsp_manager(args.lsp, workspace.root()) {
        hooks.push(Arc::new(LspDiagnosticsHook::new(lsp_mgr)));
    }
    // Fail-closed approval guard, matching TUI/daemon wiring: `run` is
    // non-interactive, so operations that would require approval are denied
    // instead of executing unguarded.
    let approval_session = args
        .session
        .as_deref()
        .map_or_else(|| "headless-run".to_owned(), default_session_id);
    hooks.push(Arc::new(
        ApprovalGuardHook::new(
            approval_session,
            workspace.root().to_path_buf(),
            ApprovalBroker::auto_deny(
                "orangeagent run is non-interactive; approval-required operations are denied",
            ),
            cancel.clone(),
        )
        .with_sandbox_profile(args.sandbox.guard_profile()),
    ));
    let mut agent = AgentLoop::new(provider, registry, hooks, config)
        .with_context_governance(context_gov.clone())
        .with_fork_snapshot(fork_snapshot);
    for (fb_model, fb_provider) in role_routing.fallback_providers {
        agent = agent.with_fallback_target_provider(fb_model, fb_provider);
    }

    let mode = if args.json {
        OutputMode::JsonLines
    } else {
        OutputMode::Human
    };
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let render_handle = tokio::spawn(render_event_stream(event_rx, mode, stdout, stderr));

    let turn_id = make_turn_id();
    let outcome = agent
        .run_turn(
            turn_id.clone(),
            &mut messages,
            &steer,
            Some(&event_tx),
            cancel,
        )
        .await;
    bg_cancel.cancel();
    let _ = wt_manager.cleanup_all().await;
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

    let compaction_rec = context_gov.take_last_compaction();
    let (persisted_entries, persisted_sticky) = match session_store.as_mut() {
        Some(store) => {
            let assistant_sha =
                capture_post_turn_checkpoint(workspace.root(), &data_dir, &turn_id).await;
            let count = persist_turn_with_compaction(
                store,
                &messages,
                initial_len,
                compaction_rec.as_ref(),
                &args.model,
                outcome_usage(&outcome),
                None,
                assistant_sha.as_deref(),
            )?;
            if let Some(index) = &memory_index {
                let _ = index.index_session(store, &pricing);
            }
            let sticky = store.latest_sticky_constraints(None).unwrap_or_default();
            (count, sticky)
        }
        None => (0, Vec::new()),
    };
    let sticky_constraints = if persisted_sticky.is_empty() {
        compaction_rec
            .as_ref()
            .and_then(|c| c.sticky_ledger.as_ref())
            .map_or_default(|l| l.items.clone())
    } else {
        persisted_sticky
    };

    run_post_turn_memory_sync(
        workspace.root(),
        messages,
        &sticky_constraints,
        Some(std::time::Duration::from_secs(10)),
    )
    .await;

    Ok(RunReport {
        outcome,
        persisted_entries,
    })
}

/// Run post-turn persistent memory maintenance shared across CLI `run`, `daemon`, and `tui`:
/// 1. Sync durable cross-session sticky constraints into `.orangeagent/memory/sticky-constraints.md`
///    (deduplicating active rules and explicitly retiring `Superseded` entries).
/// 2. Trigger deterministic `PostTurnMemoryExtractor` on turn messages (awaited when `await_extract`
///    is `Some`, fire-and-forget when `None`).
/// 3. Advance `AutoDreamConsolidator` session state and evaluate consolidation gates.
pub(crate) async fn run_post_turn_memory_sync(
    workspace_root: &Path,
    messages: Vec<Message>,
    sticky_constraints: &[StickyConstraint],
    await_extract: Option<std::time::Duration>,
) {
    let mem_store = orangeagent_spine::MemoryDirStore::for_workspace(workspace_root);
    let now_secs = orangeagent_spine::unix_now_secs();
    if !sticky_constraints.is_empty() {
        let _ = mem_store.sync_sticky_constraints(sticky_constraints, now_secs);
    }
    let mem_extractor = orangeagent_spine::PostTurnMemoryExtractor::new(mem_store.clone());
    if let Some(extract_handle) = mem_extractor.try_spawn(messages, now_secs)
        && let Some(timeout) = await_extract
    {
        let _ = tokio::time::timeout(timeout, extract_handle).await;
    }
    let dream = orangeagent_spine::AutoDreamConsolidator::new(
        mem_store,
        orangeagent_spine::AutoDreamConfig::default(),
    );
    let _ = dream.record_session_completed(now_secs);
    let _ = dream.try_consolidate(now_secs);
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
    profile: RoleModelProfile,
    explore_provider: Option<Arc<dyn LlmProvider>>,
    workspace: &WorkspaceContext,
    provider: &Arc<dyn LlmProvider>,
    steer: &SteerQueue,
    bg_cancel: CancellationToken,
    external_hooks: Option<Arc<orangeagent_harness::ExternalHooksRunner>>,
    fork_snapshot: orangeagent_core::ForkSnapshotHandle,
    os_sandbox: Option<Arc<orangeagent_sandbox::OsSandbox>>,
    sandbox_profile: SandboxProfile,
    wt_manager: Arc<WorktreeManager>,
) -> SubagentTool {
    let bg_sink = Arc::new(ChannelSubagentSink::new(2, Some(steer.clone()), None));
    let mut sub_cfg = SubagentRuntimeConfig::new(workspace.clone(), Arc::clone(provider), profile)
        .with_worktree_manager(wt_manager)
        .with_background_sink(bg_sink)
        .with_background_cancel(bg_cancel)
        .with_fork_snapshot(fork_snapshot);
    if let Some(exp_provider) = explore_provider {
        sub_cfg = sub_cfg.with_explore_provider(exp_provider);
    }
    if let Some(sb) = os_sandbox {
        sub_cfg = sub_cfg.with_sandbox(sb);
    }
    // Headless subagents get the same fail-closed approval guard as the main
    // loop: nobody can answer an approval prompt in `run` mode.
    let factory: SubagentHooksFactory = Arc::new(move |ws_root, child_cancel| {
        let mut ch = CompositeHook::new();
        if let Some(ext) = &external_hooks {
            ch.push(Arc::clone(ext) as Arc<dyn orangeagent_core::AgentHook>);
        }
        ch.push(Arc::new(
            ApprovalGuardHook::new(
                "headless-subagent",
                ws_root.to_path_buf(),
                ApprovalBroker::auto_deny(
                    "orangeagent run is non-interactive; approval-required operations are denied",
                ),
                child_cancel,
            )
            .with_sandbox_profile(sandbox_profile),
        ));
        ch
    });
    sub_cfg = sub_cfg.with_write_hooks_factory(factory);
    SubagentTool::new(sub_cfg)
}

#[derive(Clone)]
pub(crate) struct RoleRoutingBundle {
    pub profile: RoleModelProfile,
    pub explore_provider: Option<Arc<dyn LlmProvider>>,
    pub compactor_provider: Option<Arc<dyn LlmProvider>>,
    pub compactor_model: Option<String>,
    pub fallback_providers: Vec<(String, Arc<dyn LlmProvider>)>,
}

fn parse_model_spec(spec: &str, default_provider: ProviderArg) -> Option<(ProviderArg, String)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let model = rest.trim();
        if !model.is_empty() {
            let parsed_provider = match prefix.trim().to_ascii_lowercase().as_str() {
                "openai" | "openai-chat" | "openai_chat" => Some(ProviderArg::OpenaiChat),
                "openai-responses" | "openai_responses" | "responses" => {
                    Some(ProviderArg::OpenaiResponses)
                }
                "anthropic" | "claude" => Some(ProviderArg::Anthropic),
                "gemini" | "google" => Some(ProviderArg::Gemini),
                _ => None,
            };
            if let Some(p) = parsed_provider {
                return Some((p, model.to_owned()));
            }
        }
    }
    Some((default_provider, trimmed.to_owned()))
}

#[allow(clippy::too_many_arguments)]
fn build_optional_role_provider(
    role_provider: ProviderArg,
    main_provider: ProviderArg,
    role_base_url: Option<&str>,
    role_api_key: Option<&str>,
    main_base_url: Option<&str>,
    main_api_key: Option<&str>,
    has_provider_override: bool,
    vcr_replay: Option<&Path>,
    vcr_strict_hash: bool,
    base_options: &ProviderBuildOptions,
) -> Result<Option<Arc<dyn LlmProvider>>, String> {
    let has_override = has_provider_override
        || role_base_url.is_some_and(|s| !s.trim().is_empty())
        || role_api_key.is_some_and(|s| !s.trim().is_empty());
    if !has_override || vcr_replay.is_some() {
        return Ok(None);
    }
    let inherit_main = role_provider == main_provider;
    build_provider_with_options(
        role_provider,
        role_base_url.or_else(|| inherit_main.then_some(main_base_url).flatten()),
        role_api_key.or_else(|| inherit_main.then_some(main_api_key).flatten()),
        None,
        None,
        vcr_strict_hash,
        base_options,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_fallback_routes(
    main_provider: ProviderArg,
    fallback_model: Option<&str>,
    routing: &crate::cli::RoleRoutingArgs,
    main_base_url: Option<&str>,
    main_api_key: Option<&str>,
    vcr_replay: Option<&Path>,
    vcr_strict_hash: bool,
    base_options: &ProviderBuildOptions,
) -> Result<(Vec<ModelTarget>, Vec<(String, Arc<dyn LlmProvider>)>), String> {
    let main_family = main_provider.family();
    let fallback_default_provider = routing.fallback_provider.unwrap_or(main_provider);
    let mut fallbacks = Vec::new();
    let mut fallback_providers: Vec<(String, Arc<dyn LlmProvider>)> = Vec::new();
    let mut built_providers: std::collections::HashMap<
        (ProviderFamily, bool),
        Arc<dyn LlmProvider>,
    > = std::collections::HashMap::new();
    let Some(raw_fb) = fallback_model else {
        return Ok((fallbacks, fallback_providers));
    };
    let has_endpoint_override = routing
        .fallback_base_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || routing
            .fallback_api_key
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

    for part in raw_fb.split(',') {
        let Some((fb_provider_arg, fb_model)) = parse_model_spec(part, fallback_default_provider)
        else {
            continue;
        };
        let fb_family = fb_provider_arg.family();
        fallbacks.push(ModelTarget::new(fb_family, fb_model.clone()));
        let needs_separate_provider = fb_family != main_family || has_endpoint_override;
        let endpoint_key = (fb_family, has_endpoint_override);
        if needs_separate_provider && vcr_replay.is_none() {
            let fb_prov = if let Some(existing) = built_providers.get(&endpoint_key) {
                Arc::clone(existing)
            } else {
                let inherit_main = fb_provider_arg == main_provider;
                let built = build_provider_with_options(
                    fb_provider_arg,
                    routing
                        .fallback_base_url
                        .as_deref()
                        .or_else(|| inherit_main.then_some(main_base_url).flatten()),
                    routing
                        .fallback_api_key
                        .as_deref()
                        .or_else(|| inherit_main.then_some(main_api_key).flatten()),
                    None,
                    None,
                    vcr_strict_hash,
                    base_options,
                )?;
                built_providers.insert(endpoint_key, Arc::clone(&built));
                built
            };
            fallback_providers.push((fb_model, fb_prov));
        }
    }
    Ok((fallbacks, fallback_providers))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_role_routing_bundle(
    main_provider: ProviderArg,
    main_model: &str,
    explore_model: Option<&str>,
    fallback_model: Option<&str>,
    routing: &crate::cli::RoleRoutingArgs,
    main_base_url: Option<&str>,
    main_api_key: Option<&str>,
    vcr_replay: Option<&Path>,
    vcr_strict_hash: bool,
    base_options: &ProviderBuildOptions,
) -> Result<RoleRoutingBundle, String> {
    let main_family = main_provider.family();
    let main = ModelTarget::new(main_family, main_model);

    let explore_provider_arg = routing.explore_provider.unwrap_or(main_provider);
    let explore_subagent = explore_model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(|m| ModelTarget::new(explore_provider_arg.family(), m));
    if explore_provider_arg != main_provider && explore_subagent.is_none() {
        return Err(
            "--explore-provider overriding main provider requires --explore-model".to_owned(),
        );
    }
    let explore_provider = build_optional_role_provider(
        explore_provider_arg,
        main_provider,
        routing.explore_base_url.as_deref(),
        routing.explore_api_key.as_deref(),
        main_base_url,
        main_api_key,
        routing.explore_provider.is_some(),
        vcr_replay,
        vcr_strict_hash,
        base_options,
    )?;

    let compactor_provider_arg = routing.compactor_provider.unwrap_or(main_provider);
    let compactor_model = routing
        .compactor_model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(ToOwned::to_owned);
    let compactor_target = compactor_model
        .as_ref()
        .map(|m| ModelTarget::new(compactor_provider_arg.family(), m));
    if compactor_provider_arg != main_provider && compactor_target.is_none() {
        return Err(
            "--compactor-provider overriding main provider requires --compactor-model".to_owned(),
        );
    }
    let compactor_provider = build_optional_role_provider(
        compactor_provider_arg,
        main_provider,
        routing.compactor_base_url.as_deref(),
        routing.compactor_api_key.as_deref(),
        main_base_url,
        main_api_key,
        routing.compactor_provider.is_some(),
        vcr_replay,
        vcr_strict_hash,
        base_options,
    )?;

    let (fallbacks, fallback_providers) = build_fallback_routes(
        main_provider,
        fallback_model,
        routing,
        main_base_url,
        main_api_key,
        vcr_replay,
        vcr_strict_hash,
        base_options,
    )?;

    Ok(RoleRoutingBundle {
        profile: RoleModelProfile {
            main,
            explore_subagent,
            compactor: compactor_target,
            fallbacks,
        },
        explore_provider,
        compactor_provider,
        compactor_model,
        fallback_providers,
    })
}

#[cfg(test)]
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

/// Optional provider knobs threaded from CLI/session assembly into
/// [`build_provider_with_options`]. Defaults preserve prior behavior.
#[derive(Debug, Clone, Default)]
pub(crate) struct ProviderBuildOptions {
    /// Stable per-session key for OpenAI prompt-cache routing
    /// (`prompt_cache_key`); ignored by other provider families.
    pub prompt_cache_key: Option<String>,
    /// Extended-thinking token budget (Anthropic / Gemini).
    pub thinking_budget: Option<u32>,
    /// Reasoning effort (OpenAI Responses).
    pub reasoning_effort: Option<String>,
    /// Use Anthropic's 1-hour prompt-cache TTL instead of 5 minutes.
    pub cache_ttl_1h: bool,
}

impl ProviderBuildOptions {
    /// Build options from CLI tuning flags plus a session cache key.
    #[must_use]
    pub fn from_tuning(
        tuning: &crate::cli::ProviderTuningArgs,
        prompt_cache_key: Option<String>,
    ) -> Self {
        Self {
            prompt_cache_key,
            thinking_budget: tuning.thinking_budget,
            reasoning_effort: tuning
                .reasoning_effort
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            cache_ttl_1h: tuning.cache_ttl_1h,
        }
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
    build_provider_with_options(
        provider_arg,
        base_url,
        api_key,
        vcr_replay,
        vcr_record,
        vcr_strict_hash,
        &ProviderBuildOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_provider_with_options(
    provider_arg: ProviderArg,
    base_url: Option<&str>,
    api_key: Option<&str>,
    vcr_replay: Option<&Path>,
    vcr_record: Option<&Path>,
    vcr_strict_hash: bool,
    options: &ProviderBuildOptions,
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
            let mut config = OpenAiResponsesConfig::new(key).with_base_url(resolved_url);
            if let Some(cache_key) = &options.prompt_cache_key {
                config = config.with_prompt_cache_key(cache_key.clone());
            }
            if let Some(effort) = options
                .reasoning_effort
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                config = config.with_reasoning_effort(effort.to_owned());
            }
            Arc::new(OpenAiResponsesProvider::new(config))
        }
        ProviderArg::Anthropic => {
            let key = resolved_key.ok_or_else(|| {
                "missing API key for Anthropic (set --api-key or ANTHROPIC_API_KEY)".to_string()
            })?;
            let mut config = AnthropicConfig::new(key).with_base_url(resolved_url);
            if options.thinking_budget.is_some() {
                config = config.with_thinking_budget(options.thinking_budget);
            }
            if options.cache_ttl_1h {
                config = config.with_cache_ttl(CacheTtl::Ephemeral1h);
            }
            let live = AnthropicProvider::new(config)
                .map_err(|err| format!("failed to initialize Anthropic provider: {err}"))?;
            Arc::new(live)
        }
        ProviderArg::Gemini => {
            let key = resolved_key.ok_or_else(|| {
                "missing API key for Gemini (set --api-key or GEMINI_API_KEY)".to_string()
            })?;
            let mut config = GeminiConfig::new(key).with_base_url(resolved_url);
            if let Some(budget) = options.thinking_budget {
                config = config.with_thinking_budget(budget);
            }
            Arc::new(GeminiProvider::new(config))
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

pub(crate) fn models_dev_cache_path(data_dir: &Path) -> PathBuf {
    data_dir.join("models.dev.json")
}

pub(crate) fn pricing_overrides_path(data_dir: &Path) -> PathBuf {
    data_dir.join("pricing_overrides.json")
}

/// Assemble the layered pricing catalog strictly from local state (zero network I/O):
/// embedded baseline snapshot -> `<data_dir>/models.dev.json` -> `<data_dir>/pricing_overrides.json`.
pub(crate) fn load_layered_pricing_catalog(data_dir: &Path) -> PricingCatalog {
    let cached = std::fs::read_to_string(models_dev_cache_path(data_dir)).ok();
    let overrides: Vec<ModelPricing> = std::fs::read_to_string(pricing_overrides_path(data_dir))
        .ok()
        .and_then(|raw| serde_json::from_str::<Vec<ModelPricing>>(&raw).ok())
        .unwrap_or_default();
    PricingCatalog::layered(cached.as_deref(), overrides)
}

/// Explicitly fetch `models.dev/api.json` from `url`, persist `<data_dir>/models.dev.json`,
/// and return the refreshed layered catalog plus its cache path.
pub(crate) async fn refresh_pricing_cache(
    data_dir: &Path,
    url: &str,
) -> Result<(PricingCatalog, PathBuf), String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|err| format!("failed to construct HTTP client: {err}"))?;
    let (_fetched, raw_json) = PricingCatalog::fetch_models_dev(&client, url)
        .await
        .map_err(|err| format!("failed to fetch pricing catalog from `{url}`: {err}"))?;
    std::fs::create_dir_all(data_dir)
        .map_err(|err| format!("failed to create `{}`: {err}", data_dir.display()))?;
    let cache_path = models_dev_cache_path(data_dir);
    let tmp_path = data_dir.join(format!("models.dev.json.tmp-{}", std::process::id()));
    std::fs::write(&tmp_path, &raw_json)
        .map_err(|err| format!("failed to write `{}`: {err}", tmp_path.display()))?;
    if let Err(err) = std::fs::rename(&tmp_path, &cache_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to replace `{}`: {err}",
            cache_path.display()
        ));
    }
    Ok((load_layered_pricing_catalog(data_dir), cache_path))
}

pub(crate) fn build_context_governance_with_compactor(
    provider: Arc<dyn LlmProvider>,
    model: &str,
    compactor_provider: Option<Arc<dyn LlmProvider>>,
    compactor_model: Option<&str>,
    pricing: &PricingCatalog,
    data_dir: &Path,
) -> ContextGovernance {
    let context_window = pricing.context_window(model).unwrap_or(128_000);
    let compaction = CompactionConfig {
        context_window,
        ..CompactionConfig::default()
    };
    let summary_provider = compactor_provider.unwrap_or(provider);
    let summary_model = compactor_model.unwrap_or(model);
    let compactor_window = pricing
        .context_window(summary_model)
        .filter(|&w| w > 0)
        .unwrap_or(context_window);
    let summarizer = Arc::new(
        ResilientCompactionSummarizer::new(summary_provider, summary_model)
            .with_context_window(compactor_window),
    );
    ContextGovernance::new(
        compaction,
        SpillConfig::default(),
        summarizer,
        Some(data_dir.join("artifacts/spill")),
    )
    .with_pricing_catalog(Arc::new(pricing.clone()))
}

pub(crate) fn init_optional_os_sandbox(
    workspace_root: &Path,
    data_dir: &Path,
    profile: SandboxProfileArg,
) -> Option<Arc<OsSandbox>> {
    let policy = profile
        .into_policy(workspace_root)
        .with_scratch_dir(data_dir.join("sandbox-scratch"));
    OsSandbox::new(&policy).ok().map(Arc::new)
}

pub(crate) fn open_optional_memory_index(data_dir: &Path) -> Option<Arc<SqliteSessionIndex>> {
    let _ = std::fs::create_dir_all(data_dir);
    SqliteSessionIndex::open(data_dir.join("index.sqlite"))
        .ok()
        .map(Arc::new)
}

pub(crate) fn latest_checkpoint_sha(store: &JsonlSessionStore) -> Option<String> {
    store
        .branch_entries(None)
        .ok()?
        .into_iter()
        .rev()
        .find_map(|entry| match &entry.kind {
            EntryKind::Message { checkpoint_sha, .. } => checkpoint_sha.clone(),
            _ => None,
        })
}

pub(crate) async fn detect_drift_for_sha(
    checkpoint_sha: String,
    workspace_root: &Path,
    data_dir: &Path,
) -> Option<String> {
    let shadow = ShadowGit::new(
        workspace_root,
        ShadowGitConfig::default_for_workspace(data_dir, workspace_root),
    )
    .ok()?;
    let report = shadow
        .detect_drift(&ShadowCheckpoint {
            commit_sha: checkpoint_sha,
            tree_sha: String::new(),
            tracked_files: Vec::new(),
            created_at_ms: 0,
        })
        .await
        .ok()?;
    report.render_recovery_drift_block()
}

pub(crate) async fn detect_session_resume_drift(
    store: &JsonlSessionStore,
    workspace_root: &Path,
    data_dir: &Path,
) -> Option<String> {
    let checkpoint_sha = latest_checkpoint_sha(store)?;
    detect_drift_for_sha(checkpoint_sha, workspace_root, data_dir).await
}

pub(crate) async fn capture_post_turn_checkpoint(
    workspace_root: &Path,
    data_dir: &Path,
    turn_id: &str,
) -> Option<String> {
    let shadow = ShadowGit::new(
        workspace_root,
        ShadowGitConfig::default_for_workspace(data_dir, workspace_root),
    )
    .ok()?;
    match shadow.checkpoint(turn_id, Vec::new()).await {
        SnapshotOutcome::Created(cp) => Some(cp.commit_sha),
        SnapshotOutcome::BestEffortFailed { .. } => None,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn persist_turn_with_compaction(
    store: &mut JsonlSessionStore,
    messages: &[Message],
    initial_len: usize,
    compaction: Option<&CompactionRecord>,
    model_name: &str,
    final_usage: TokenUsage,
    user_checkpoint_sha: Option<&str>,
    assistant_checkpoint_sha: Option<&str>,
) -> Result<usize, String> {
    let mut persisted = 0usize;
    let start_idx = if let Some(record) = compaction
        && record.kind == CompactionKind::Full
        && messages.first().is_some_and(is_compaction_summary_message)
    {
        let chain = store
            .branch_entries(None)
            .map_err(|err| format!("failed to inspect branch entries: {err}"))?;
        let mut existing_span_bounds: HashMap<String, (Option<String>, Option<String>)> =
            HashMap::new();
        for entry in &chain {
            if let EntryKind::Compaction {
                summary,
                span_id,
                covered_from_entry_id,
                covered_to_entry_id,
                ..
            } = &entry.kind
            {
                if let Some(sid) = span_id
                    && (covered_from_entry_id.is_some() || covered_to_entry_id.is_some())
                {
                    existing_span_bounds.insert(
                        sid.clone(),
                        (covered_from_entry_id.clone(), covered_to_entry_id.clone()),
                    );
                }
                if let Some((_, parsed_spans)) = parse_compaction_prefix(summary) {
                    for s in parsed_spans {
                        if s.covered_from_entry_id.is_some() || s.covered_to_entry_id.is_some() {
                            existing_span_bounds.insert(
                                s.span_id,
                                (s.covered_from_entry_id, s.covered_to_entry_id),
                            );
                        }
                    }
                }
            }
        }
        let prior_sticky = store
            .latest_sticky_constraints(None)
            .map_err(|err| format!("failed to load prior sticky constraints: {err}"))?;

        if let Some((ledger, mut spans)) = parse_compaction_prefix(&messages[0].text_content()) {
            for span in &mut spans {
                if (span.covered_from_entry_id.is_none() || span.covered_to_entry_id.is_none())
                    && let Some((bf_from, bf_to)) = existing_span_bounds.get(&span.span_id)
                {
                    if span.covered_from_entry_id.is_none() {
                        span.covered_from_entry_id.clone_from(bf_from);
                    }
                    if span.covered_to_entry_id.is_none() {
                        span.covered_to_entry_id.clone_from(bf_to);
                    }
                }
                if (span.covered_from_entry_id.is_none() || span.covered_to_entry_id.is_none())
                    && let Some((lo, hi)) = parse_rollup_span_range(&span.span_id)
                {
                    let (bf_from, bf_to) =
                        resolve_rollup_bounds_from_map(&existing_span_bounds, lo, hi);
                    if span.covered_from_entry_id.is_none() {
                        span.covered_from_entry_id = bf_from;
                    }
                    if span.covered_to_entry_id.is_none() {
                        span.covered_to_entry_id = bf_to;
                    }
                }
            }

            if let Some(latest) = spans.last_mut()
                && !existing_span_bounds.contains_key(&latest.span_id)
                && latest.covered_from_entry_id.is_none()
                && latest.covered_to_entry_id.is_none()
            {
                let (had_prior, uncompacted_ids) = store
                    .active_message_entry_ids_since_last_compaction(None)
                    .map_err(|err| format!("failed to inspect active entry IDs: {err}"))?;
                let ptl_dropped = record.ptl_boundary.map_or(0, |b| b.dropped_messages);
                let compacted_raw = record
                    .compacted_message_count
                    .saturating_sub(usize::from(had_prior))
                    .saturating_add(ptl_dropped);
                let covered_count = compacted_raw.min(uncompacted_ids.len());
                if covered_count > 0 {
                    latest.covered_from_entry_id = Some(uncompacted_ids[0].clone());
                    latest.covered_to_entry_id = Some(uncompacted_ids[covered_count - 1].clone());
                }
            }

            let effective_ledger = record.sticky_ledger.as_ref().unwrap_or(&ledger);
            let merged_ledger =
                StickyConstraintLedger::merge_for_persistence(&prior_sticky, effective_ledger);
            let span_meta = match spans.last() {
                Some(latest) => CompactionSpanMeta {
                    span_id: Some(latest.span_id.clone()),
                    tier: Some(latest.tier),
                    covered_from_entry_id: latest.covered_from_entry_id.clone(),
                    covered_to_entry_id: latest.covered_to_entry_id.clone(),
                    sticky_constraints: (!merged_ledger.items.is_empty())
                        .then_some(merged_ledger.items.clone()),
                },
                None => CompactionSpanMeta {
                    sticky_constraints: (!merged_ledger.items.is_empty())
                        .then_some(merged_ledger.items.clone()),
                    ..CompactionSpanMeta::default()
                },
            };
            let summary_text = render_compaction_prefix(&merged_ledger, &spans);
            store
                .append_compaction_with_span(summary_text, None, record.tokens_before, span_meta)
                .map_err(|err| format!("failed to persist v5 compaction entry: {err}"))?;
        } else {
            store
                .append_compaction(messages[0].text_content(), None, record.tokens_before)
                .map_err(|err| format!("failed to persist compaction entry: {err}"))?;
        }
        persisted += 1;
        // Skip the synthetic summary user message at index 0 when persisting post-compaction tail.
        usize::from(!messages.is_empty()).min(messages.len())
    } else if let Some(record) = compaction
        && record.kind == CompactionKind::PtlTruncate
    {
        let boundary = record.ptl_boundary.unwrap_or(PtlTruncationBoundary {
            dropped_messages: record.compacted_message_count,
            pinned_head: usize::from(messages.first().is_some_and(is_compaction_summary_message)),
            synthetic_head: 0,
        });
        boundary.persist_start_index(initial_len, messages.len())
    } else {
        initial_len.min(messages.len())
    };
    persisted += persist_turn_messages(
        store,
        messages,
        start_idx,
        model_name,
        final_usage,
        user_checkpoint_sha,
        assistant_checkpoint_sha,
    )?;
    Ok(persisted)
}

fn parse_rollup_span_range(span_id: &str) -> Option<(usize, usize)> {
    let rest = span_id.strip_prefix("rollup-span-")?;
    let (lo_str, hi_str) = rest.split_once("..span-")?;
    Some((lo_str.parse().ok()?, hi_str.parse().ok()?))
}

fn resolve_rollup_bounds_from_map(
    bounds: &HashMap<String, (Option<String>, Option<String>)>,
    lo: usize,
    hi: usize,
) -> (Option<String>, Option<String>) {
    let mut min_k: Option<(usize, String)> = None;
    let mut max_k: Option<(usize, String)> = None;
    for (sid, (from, to)) in bounds {
        let Some(k) = sid
            .strip_prefix("span-")
            .and_then(|n| n.parse::<usize>().ok())
        else {
            continue;
        };
        if k < lo || k > hi {
            continue;
        }
        if let Some(f) = from
            && min_k.as_ref().is_none_or(|(mk, _)| k < *mk)
        {
            min_k = Some((k, f.clone()));
        }
        if let Some(t) = to
            && max_k.as_ref().is_none_or(|(mk, _)| k >= *mk)
        {
            max_k = Some((k, t.clone()));
        }
    }
    (min_k.map(|(_, id)| id), max_k.map(|(_, id)| id))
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
    let start = initial_len.min(messages.len());
    let new_slice = &messages[start..];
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
            fallback_model: None,
            routing: crate::cli::RoleRoutingArgs::default(),
            provider: ProviderArg::OpenaiChat,
            base_url: Some("http://localhost:0/v1".into()),
            api_key: None,
            tuning: crate::cli::ProviderTuningArgs::default(),
            lsp: false,
            sandbox: crate::cli::SandboxProfileArg::default(),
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
        assert_eq!(finished_tools.len(), 4);
        // `read` and `glob` execute concurrently via StreamingToolExecutor, so either may finish first.
        assert!(finished_tools[..2].contains(&("read", false)));
        assert!(finished_tools[..2].contains(&("glob", false)));
        assert_eq!(finished_tools[2..], [("edit", false), ("bash", false)]);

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
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).expect("ws");
        let data_dir = dir.path().join("data");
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

        let mut args1 = base_args(&ws, &c1_path);
        args1.data_dir = Some(data_dir.clone());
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

        let mut args2 = base_args(&ws, &c2_path);
        args2.data_dir = Some(data_dir);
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

    #[tokio::test]
    async fn e2e_memory_search_indexes_and_retrieves_prior_session() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");
        let prior_cassette = dir.path().join("prior.jsonl");
        let search_cassette = dir.path().join("search.jsonl");

        VcrCassette {
            interactions: vec![interaction_with_events(vec![
                StreamEvent::TextDelta {
                    text: "Noted: the secret codename is MANGO_PHOENIX_77.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ])],
        }
        .save_jsonl(&prior_cassette)
        .expect("save prior");

        VcrCassette {
            interactions: vec![
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "ms_1".into(),
                        name: "memory_search".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "query": "MANGO_PHOENIX_77" }).to_string(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                interaction_with_events(vec![
                    StreamEvent::TextDelta {
                        text: "Found MANGO_PHOENIX_77 in memory.".into(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                ]),
            ],
        }
        .save_jsonl(&search_cassette)
        .expect("save search");

        let mut args1 = base_args(&ws, &prior_cassette);
        args1.data_dir = Some(data.clone());
        args1.session = Some(data.join("s_prior.jsonl"));
        args1.prompt = "Remember MANGO_PHOENIX_77".into();
        execute_run(
            &args1,
            SharedBuf::default(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("run 1");

        let mut args2 = base_args(&ws, &search_cassette);
        args2.data_dir = Some(data.clone());
        args2.session = Some(data.join("s_search.jsonl"));
        args2.prompt = "Search memory for codename".into();
        let stdout = SharedBuf::default();
        let report2 = execute_run(
            &args2,
            stdout.clone(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("run 2");

        assert!(matches!(report2.outcome, TurnOutcome::Completed { .. }));
        let jsonl = stdout.as_text();
        assert!(jsonl.contains("memory_search"));
        assert!(jsonl.contains("MANGO_PHOENIX_77"));
    }

    #[tokio::test]
    async fn e2e_session_resume_injects_recovery_drift_after_external_edit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = dir.path().join("ws");
        let data = dir.path().join("data");
        std::fs::create_dir_all(&ws).expect("mkdir ws");
        std::fs::write(ws.join("app.rs"), "pub fn v() -> u8 { 1 }\n").expect("seed");

        let session_path = data.join("resume.jsonl");
        let c1 = dir.path().join("c1.jsonl");
        let c2 = dir.path().join("c2.jsonl");

        VcrCassette {
            interactions: vec![interaction_with_events(vec![
                StreamEvent::TextDelta {
                    text: "Checked v1.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ])],
        }
        .save_jsonl(&c1)
        .expect("save c1");

        VcrCassette {
            interactions: vec![interaction_with_events(vec![
                StreamEvent::TextDelta {
                    text: "Acknowledged drift.".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                },
            ])],
        }
        .save_jsonl(&c2)
        .expect("save c2");

        let mut args1 = base_args(&ws, &c1);
        args1.data_dir = Some(data.clone());
        args1.session = Some(session_path.clone());
        args1.prompt = "Initial check".into();
        execute_run(
            &args1,
            SharedBuf::default(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("turn 1");

        // External human edit between turns.
        std::fs::write(ws.join("app.rs"), "pub fn v() -> u8 { 2 }\n").expect("external edit");

        let mut args2 = base_args(&ws, &c2);
        args2.data_dir = Some(data.clone());
        args2.session = Some(session_path.clone());
        args2.prompt = "Continue".into();
        execute_run(
            &args2,
            SharedBuf::default(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("turn 2");

        let store = open_session_store(&session_path, &ws).expect("reopen");
        let msgs = store.branch_messages(None).expect("branch msgs");
        let has_drift = msgs
            .iter()
            .any(|m| m.text_content().contains("<recovery_drift"));
        assert!(has_drift, "expected <recovery_drift> injected on resume");
    }

    #[test]
    fn runtime_system_prompt_places_env_memory_and_mcp_after_dynamic_boundary() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ext = WorkspaceExtensions::default();

        let p1 = compose_runtime_system_prompt(
            DEFAULT_SYSTEM_PROMPT,
            &ext,
            &DynamicSystemContext {
                workspace_root: dir.path().join("ws-a"),
                memory_indexed_sessions: Some(0),
                memory_dir_index: None,
                mcp_servers: 0,
                mcp_tools: 0,
                mcp_warnings: Vec::new(),
            },
        );
        let p2 = compose_runtime_system_prompt(
            DEFAULT_SYSTEM_PROMPT,
            &ext,
            &DynamicSystemContext {
                workspace_root: dir.path().join("ws-b"),
                memory_indexed_sessions: Some(4),
                memory_dir_index: Some(
                    "# Memory Index\n- [Rule](rule.md) [feedback]: Keep terse".into(),
                ),
                mcp_servers: 2,
                mcp_tools: 18,
                mcp_warnings: vec!["github: timeout".into()],
            },
        );

        let split1 = orangeagent_context::split_system_prompt(&p1);
        let split2 = orangeagent_context::split_system_prompt(&p2);
        assert_eq!(split1.static_part, Some(DEFAULT_SYSTEM_PROMPT));
        assert_eq!(split2.static_part, Some(DEFAULT_SYSTEM_PROMPT));
        let dyn2 = split2.dynamic_part.expect("dynamic part");
        assert!(dyn2.contains("<environment>"));
        assert!(dyn2.contains("ws-b"));
        assert!(dyn2.contains("<memory_index>"));
        assert!(dyn2.contains("indexed_sessions: 4"));
        assert!(dyn2.contains("<mcp_status>"));
        assert!(dyn2.contains("servers: 2"));
        assert!(dyn2.contains("tools: 18"));
        assert!(dyn2.contains("github: timeout"));

        let mut guard = orangeagent_context::PrefixGuard::new();
        assert!(guard.verify(Some(&p1), &[]).is_stable());
        assert!(matches!(
            guard.verify(Some(&p2), &[]),
            orangeagent_context::PrefixCheck::Stable(_)
        ));
    }

    #[tokio::test]
    async fn headless_run_denies_approval_required_bash_fail_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cassette_path = dir.path().join("risky_bash.jsonl");
        VcrCassette {
            interactions: vec![
                interaction_with_events(vec![
                    StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_risky".into(),
                        name: "bash".into(),
                    },
                    StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "command": "rm -rf /tmp/orangeagent-test" })
                            .to_string(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    },
                ]),
                interaction_with_events(vec![
                    StreamEvent::TextDelta {
                        text: "Command was denied in headless mode.".into(),
                    },
                    StreamEvent::Done {
                        reason: FinishReason::Stop,
                    },
                ]),
            ],
        }
        .save_jsonl(&cassette_path)
        .expect("save cassette");

        let stdout = SharedBuf::default();
        let report = execute_run(
            &base_args(dir.path(), &cassette_path),
            stdout.clone(),
            SharedBuf::default(),
            CancellationToken::new(),
        )
        .await
        .expect("execute_run");

        assert!(matches!(report.outcome, TurnOutcome::Completed { .. }));
        let jsonl = stdout.as_text();
        assert!(jsonl.contains("\"name\":\"bash\""));
        assert!(jsonl.contains("\"is_error\":true"));
        assert!(
            jsonl.contains("non-interactive"),
            "expected fail-closed denial reason in events: {jsonl}"
        );
    }

    #[test]
    fn provider_options_thread_prompt_cache_key_without_breaking_build() {
        let options = ProviderBuildOptions {
            prompt_cache_key: Some("sess-42".into()),
            ..ProviderBuildOptions::default()
        };
        let provider = build_provider_with_options(
            ProviderArg::OpenaiResponses,
            Some("http://localhost:0/v1"),
            Some("test-key"),
            None,
            None,
            false,
            &options,
        )
        .expect("responses provider builds with cache key");
        assert_eq!(provider.family(), ProviderFamily::OpenAiResponses);
        assert!(ProviderBuildOptions::default().prompt_cache_key.is_none());

        let tuning = crate::cli::ProviderTuningArgs {
            thinking_budget: Some(2048),
            reasoning_effort: Some("   ".into()),
            cache_ttl_1h: true,
        };
        let from_tuning = ProviderBuildOptions::from_tuning(&tuning, Some("sess-43".into()));
        assert_eq!(from_tuning.thinking_budget, Some(2048));
        assert!(from_tuning.reasoning_effort.is_none());
        assert!(from_tuning.cache_ttl_1h);

        let anthropic = build_provider_with_options(
            ProviderArg::Anthropic,
            Some("http://localhost:0"),
            Some("test-key"),
            None,
            None,
            false,
            &from_tuning,
        )
        .expect("anthropic provider builds with thinking budget and 1h ttl");
        assert_eq!(anthropic.family(), ProviderFamily::Anthropic);

        let gemini = build_provider_with_options(
            ProviderArg::Gemini,
            Some("http://localhost:0/v1beta"),
            Some("test-key"),
            None,
            None,
            false,
            &from_tuning,
        )
        .expect("gemini provider builds with thinking budget");
        assert_eq!(gemini.family(), ProviderFamily::Gemini);
    }

    #[test]
    fn role_routing_bundle_wires_explore_compactor_and_cross_provider_fallbacks() {
        let routing = crate::cli::RoleRoutingArgs {
            explore_provider: Some(ProviderArg::Gemini),
            explore_base_url: Some("http://localhost:0/v1beta".into()),
            explore_api_key: Some("exp-key".into()),
            compactor_provider: Some(ProviderArg::Anthropic),
            compactor_model: Some("claude-haiku-4-5".into()),
            compactor_base_url: Some("http://localhost:0".into()),
            compactor_api_key: Some("cmp-key".into()),
            fallback_provider: Some(ProviderArg::OpenaiResponses),
            fallback_base_url: Some("http://localhost:0/v1".into()),
            fallback_api_key: Some("fb-key".into()),
        };

        let bundle = build_role_routing_bundle(
            ProviderArg::OpenaiChat,
            "gpt-4o",
            Some("gemini-2.5-flash"),
            Some("gpt-4o-mini,gemini:gemini-2.5-pro"),
            &routing,
            Some("http://localhost:0/v1"),
            Some("main-key"),
            None,
            false,
            &ProviderBuildOptions::default(),
        )
        .expect("build routing bundle");

        assert_eq!(bundle.profile.main.family, ProviderFamily::OpenAiChat);
        assert_eq!(bundle.profile.main.model, "gpt-4o");
        let exp_target = bundle.profile.explore_subagent.expect("explore target");
        assert_eq!(exp_target.family, ProviderFamily::Gemini);
        assert_eq!(exp_target.model, "gemini-2.5-flash");
        assert_eq!(
            bundle.explore_provider.expect("explore provider").family(),
            ProviderFamily::Gemini
        );

        let cmp_target = bundle.profile.compactor.expect("compactor target");
        assert_eq!(cmp_target.family, ProviderFamily::Anthropic);
        assert_eq!(cmp_target.model, "claude-haiku-4-5");
        assert_eq!(bundle.compactor_model.as_deref(), Some("claude-haiku-4-5"));
        assert_eq!(
            bundle
                .compactor_provider
                .expect("compactor provider")
                .family(),
            ProviderFamily::Anthropic
        );

        assert_eq!(bundle.profile.fallbacks.len(), 2);
        assert_eq!(
            bundle.profile.fallbacks[0].family,
            ProviderFamily::OpenAiResponses
        );
        assert_eq!(bundle.profile.fallbacks[0].model, "gpt-4o-mini");
        assert_eq!(bundle.profile.fallbacks[1].family, ProviderFamily::Gemini);
        assert_eq!(bundle.profile.fallbacks[1].model, "gemini-2.5-pro");
        assert_eq!(bundle.fallback_providers.len(), 2);
        assert_eq!(bundle.fallback_providers[0].0, "gpt-4o-mini");
        assert_eq!(
            bundle.fallback_providers[0].1.family(),
            ProviderFamily::OpenAiResponses
        );
        assert_eq!(bundle.fallback_providers[1].0, "gemini-2.5-pro");
        assert_eq!(
            bundle.fallback_providers[1].1.family(),
            ProviderFamily::Gemini
        );
    }

    #[test]
    fn layered_pricing_catalog_merges_models_dev_cache_and_overrides() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models_dev_json = r#"{
            "openai": {
                "npm": "@ai-sdk/openai",
                "models": {
                    "custom-cached-model": {
                        "limit": { "context": 256000, "output": 16384 },
                        "cost": { "input": 1.25, "output": 5.0 },
                        "tool_call": true,
                        "reasoning": false
                    }
                }
            }
        }"#;
        std::fs::write(models_dev_cache_path(dir.path()), models_dev_json)
            .expect("write models.dev.json");

        let overrides = vec![ModelPricing {
            provider_id: "openai".into(),
            model: "custom-cached-model".into(),
            family: ProviderFamily::OpenAiChat,
            context_window: 512_000,
            max_output_tokens: 32_768,
            input_per_million_usd: 9.9,
            output_per_million_usd: 19.9,
            cache_read_per_million_usd: 0.0,
            cache_write_per_million_usd: 0.0,
            supports_tool_call: true,
            supports_reasoning: true,
        }];
        std::fs::write(
            pricing_overrides_path(dir.path()),
            serde_json::to_string_pretty(&overrides).expect("serialize overrides"),
        )
        .expect("write pricing_overrides.json");

        let catalog = load_layered_pricing_catalog(dir.path());
        let resolved = catalog
            .lookup("custom-cached-model")
            .expect("cached + overridden model must resolve");
        assert_eq!(resolved.context_window, 512_000);
        assert!((resolved.input_per_million_usd - 9.9).abs() < f64::EPSILON);

        assert_eq!(
            SandboxProfileArg::ReadOnly.guard_profile(),
            orangeagent_sandbox::SandboxProfile::ReadOnly
        );
        assert_eq!(
            SandboxProfileArg::DependencyInstall.guard_profile(),
            orangeagent_sandbox::SandboxProfile::DependencyInstall
        );
    }

    #[test]
    fn role_routing_rejects_cross_provider_override_without_role_model_and_isolates_creds() {
        let missing_explore_model = crate::cli::RoleRoutingArgs {
            explore_provider: Some(ProviderArg::Gemini),
            ..crate::cli::RoleRoutingArgs::default()
        };
        let err = build_role_routing_bundle(
            ProviderArg::OpenaiChat,
            "gpt-4o",
            None,
            None,
            &missing_explore_model,
            Some("http://localhost:0/v1"),
            Some("main-secret"),
            None,
            false,
            &ProviderBuildOptions::default(),
        )
        .err()
        .expect("explore_provider without explore_model must error");
        assert!(err.contains("--explore-model"));

        let missing_compactor_model = crate::cli::RoleRoutingArgs {
            compactor_provider: Some(ProviderArg::Anthropic),
            ..crate::cli::RoleRoutingArgs::default()
        };
        let cmp_err = build_role_routing_bundle(
            ProviderArg::OpenaiChat,
            "gpt-4o",
            None,
            None,
            &missing_compactor_model,
            Some("http://localhost:0/v1"),
            Some("main-secret"),
            None,
            false,
            &ProviderBuildOptions::default(),
        )
        .err()
        .expect("compactor_provider without compactor_model must error");
        assert!(cmp_err.contains("--compactor-model"));

        if std::env::var_os("GEMINI_API_KEY").is_none() {
            let cross_without_key = crate::cli::RoleRoutingArgs {
                explore_provider: Some(ProviderArg::Gemini),
                ..crate::cli::RoleRoutingArgs::default()
            };
            let key_err = build_role_routing_bundle(
                ProviderArg::OpenaiChat,
                "gpt-4o",
                Some("gemini-2.5-flash"),
                None,
                &cross_without_key,
                Some("http://localhost:0/v1"),
                Some("openai-only-secret"),
                None,
                false,
                &ProviderBuildOptions::default(),
            )
            .err()
            .expect("cross-provider explore must not inherit main OpenAI api_key");
            assert!(
                key_err.contains("GEMINI_API_KEY"),
                "unexpected error when cross-provider key is omitted: {key_err}"
            );
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step45_persist_turn_with_compaction_writes_span_bounds_and_recalls_via_expand_span() {
        use orangeagent_context::{
            CompactionConfig, CompactionOutcome, CompactionSummary,
            DeterministicFallbackSummarizer, compact_if_needed,
        };
        use orangeagent_core::{Tool, ToolContext};

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("step45_persist.jsonl");
        let mut store =
            JsonlSessionStore::create(&path, "sess-45", dir.path().display().to_string(), None)
                .expect("create");

        let m1 = Message::user("MUST keep JWT expiry at 300s.");
        let m2 = Message::assistant_text("Checked src/auth.rs.");
        let m3 = Message::user("Next inspect src/db.rs.");
        let m4 = Message::assistant_text("Checked src/db.rs.");

        for m in [&m1, &m2, &m3, &m4] {
            store
                .append_message(m.clone(), None, None, None)
                .expect("append");
        }
        let messages = vec![m1, m2, m3, m4];
        let CompactionOutcome::Compacted {
            messages: compacted_msgs,
            record,
        } = compact_if_needed(
            &messages,
            0,
            None,
            true,
            &CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            &DeterministicFallbackSummarizer,
            CancellationToken::new(),
        )
        .await
        .expect("compact")
        else {
            panic!("expected compacted outcome");
        };

        persist_turn_with_compaction(
            &mut store,
            &compacted_msgs,
            0,
            Some(&record),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist v5 compaction");

        let recalled = store
            .recall_span("span-1", 20)
            .expect("recall")
            .expect("span-1 present");
        assert_eq!(recalled.total_entries, record.compacted_message_count);
        assert!(
            recalled
                .entries
                .iter()
                .any(|e| e.message.text_content().contains("JWT expiry at 300s"))
        );

        // Subsequent micro-compaction persistence must preserve span-1's original bounds.
        let micro_record = CompactionRecord {
            kind: CompactionKind::Micro,
            summary: CompactionSummary {
                goal: "Micro-compacted".into(),
                ..Default::default()
            },
            compacted_message_count: 1,
            kept_message_count: 1,
            tokens_before: 500,
            tokens_after: 300,
            sticky_ledger: None,
            ptl_boundary: None,
        };
        persist_turn_with_compaction(
            &mut store,
            &compacted_msgs,
            1,
            Some(&micro_record),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist micro");

        let recalled_after_micro = store
            .recall_span("span-1", 20)
            .expect("recall after micro")
            .expect("span-1 still present");
        assert_eq!(
            recalled_after_micro.covered_from_entry_id,
            recalled.covered_from_entry_id
        );
        assert_eq!(
            recalled_after_micro.covered_to_entry_id,
            recalled.covered_to_entry_id
        );

        // End-to-end ExpandSpanTool + JsonlSpanRecallSink check
        let tool = ExpandSpanTool::new(Arc::new(JsonlSpanRecallSink::new(&path)));
        let tool_out = tool
            .execute(
                serde_json::json!({ "span_id": "span-1" }),
                &ToolContext {
                    turn_id: "t1".into(),
                    call_id: "c1".into(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;
        assert!(!tool_out.is_error);
        assert!(tool_out.content.contains("JWT expiry at 300s"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn persist_turn_with_compaction_preserves_superseded_audit_and_source_turn_in_jsonl() {
        use orangeagent_context::{CompactionSummary, ConstraintStatus, FrozenSpanSummary};

        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("session.jsonl");
        let mut store = JsonlSessionStore::create(
            &path,
            "test-supersede",
            temp.path().display().to_string(),
            None,
        )
        .expect("create");

        // Turn 1: c1 active with source_turn = 1
        let mut ledger1 = StickyConstraintLedger::default();
        ledger1.merge_active(&["MUST use timeout 30s".into()], 1);
        let span1 = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "Turn 1".into(),
            summary: CompactionSummary {
                goal: "Turn 1".into(),
                ..Default::default()
            },
            tokens_before: 200,
            created_at_ms: 1,
        };
        let msgs1 = vec![
            Message::user(render_compaction_prefix(
                &ledger1,
                std::slice::from_ref(&span1),
            )),
            Message::user("Continue"),
        ];
        let rec1 = CompactionRecord {
            kind: CompactionKind::Full,
            summary: span1.summary.clone(),
            compacted_message_count: 1,
            kept_message_count: 1,
            tokens_before: 200,
            tokens_after: 100,
            sticky_ledger: Some(ledger1.clone()),
            ptl_boundary: None,
        };
        persist_turn_with_compaction(
            &mut store,
            &msgs1,
            0,
            Some(&rec1),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist turn 1");

        // Turn 2: c1 superseded by c2, c2 active
        let mut ledger2 = ledger1;
        ledger2.merge_active(&["MUST use timeout 60s".into()], 2);
        assert!(ledger2.supersede("c1", "c2", "raised timeout to 60s"));
        let span2 = FrozenSpanSummary {
            span_id: "span-2".into(),
            tier: 1,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "Turn 2".into(),
            summary: CompactionSummary {
                goal: "Turn 2".into(),
                ..Default::default()
            },
            tokens_before: 300,
            created_at_ms: 2,
        };
        let msgs2 = vec![
            Message::user(render_compaction_prefix(&ledger2, &[span1, span2.clone()])),
            Message::user("Next"),
        ];
        let rec2 = CompactionRecord {
            kind: CompactionKind::Full,
            summary: span2.summary,
            compacted_message_count: 2,
            kept_message_count: 1,
            tokens_before: 300,
            tokens_after: 120,
            sticky_ledger: Some(ledger2),
            ptl_boundary: None,
        };
        persist_turn_with_compaction(
            &mut store,
            &msgs2,
            1,
            Some(&rec2),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist turn 2");

        let persisted = store
            .latest_sticky_constraints(None)
            .expect("latest sticky");
        assert_eq!(persisted.len(), 2);
        assert_eq!(persisted[0].id, "c1");
        assert_eq!(persisted[0].source_turn, 1);
        assert_eq!(
            persisted[0].status,
            ConstraintStatus::Superseded {
                by_id: "c2".into(),
                reason: "raised timeout to 60s".into(),
            }
        );
        assert_eq!(persisted[1].id, "c2");
        assert_eq!(persisted[1].status, ConstraintStatus::Active);

        let reconstructed = store.branch_messages(None).expect("reconstruct");
        let head = reconstructed[0].text_content();
        assert!(head.contains("MUST use timeout 60s"));
        assert!(!head.contains("MUST use timeout 30s"));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn post_turn_memory_sync_persists_durable_constraints_and_retires_superseded_into_memory_dir()
     {
        use orangeagent_context::{
            CompactionSummary, ConstraintStatus, FrozenSpanSummary, render_compaction_prefix,
        };

        let temp = tempfile::tempdir().expect("tempdir");
        let session_path = temp.path().join("session.jsonl");
        let mut store = JsonlSessionStore::create(
            &session_path,
            "test-memory-sync",
            temp.path().display().to_string(),
            None,
        )
        .expect("create store");

        let ledger1 = StickyConstraintLedger {
            items: vec![
                StickyConstraint {
                    id: "c1".into(),
                    text: "Always enforce zero unsafe_code across all crates".into(),
                    source_turn: 1,
                    status: ConstraintStatus::Active,
                },
                StickyConstraint {
                    id: "c2".into(),
                    text: "Do not touch line 42 of src/main.rs".into(),
                    source_turn: 1,
                    status: ConstraintStatus::Active,
                },
            ],
            min_next_id: 3,
        };
        let span1 = FrozenSpanSummary {
            span_id: "span-1".into(),
            tier: 0,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "establish workspace rules".into(),
            summary: CompactionSummary {
                goal: "establish workspace rules".into(),
                ..Default::default()
            },
            tokens_before: 100,
            created_at_ms: 1,
        };
        let msgs1 = vec![
            Message::user(render_compaction_prefix(
                &ledger1,
                std::slice::from_ref(&span1),
            )),
            Message::assistant_text("ok"),
        ];
        let rec1 = CompactionRecord {
            kind: CompactionKind::Full,
            summary: span1.summary,
            compacted_message_count: 1,
            kept_message_count: 1,
            tokens_before: 100,
            tokens_after: 50,
            sticky_ledger: Some(ledger1),
            ptl_boundary: None,
        };
        persist_turn_with_compaction(
            &mut store,
            &msgs1,
            0,
            Some(&rec1),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist turn 1");

        let sticky1 = store.latest_sticky_constraints(None).expect("sticky 1");
        run_post_turn_memory_sync(
            temp.path(),
            Vec::new(),
            &sticky1,
            Some(std::time::Duration::from_secs(5)),
        )
        .await;

        let mem_file = temp
            .path()
            .join(".orangeagent")
            .join("memory")
            .join("sticky-constraints.md");
        let raw1 = std::fs::read_to_string(&mem_file).expect("sticky-constraints.md exists");
        assert!(raw1.contains("Always enforce zero unsafe_code across all crates"));
        assert!(!raw1.contains("line 42"));
        let dyn1 = DynamicSystemContext::from_runtime(temp.path(), None, None);
        let idx1 = dyn1.memory_dir_index.expect("memory_dir_index");
        assert!(idx1.contains("sticky-constraints.md"));
        assert!(idx1.contains("unsafe_code"));

        let ledger2 = StickyConstraintLedger {
            items: vec![
                StickyConstraint {
                    id: "c1".into(),
                    text: "Always enforce zero unsafe_code across all crates".into(),
                    source_turn: 1,
                    status: ConstraintStatus::Superseded {
                        by_id: "c3".into(),
                        reason: "policy updated to workspace lints".into(),
                    },
                },
                StickyConstraint {
                    id: "c3".into(),
                    text: "Always enforce workspace clippy -D warnings across all crates".into(),
                    source_turn: 2,
                    status: ConstraintStatus::Active,
                },
            ],
            min_next_id: 4,
        };
        let span2 = FrozenSpanSummary {
            span_id: "span-2".into(),
            tier: 0,
            covered_from_entry_id: None,
            covered_to_entry_id: None,
            label: "update workspace lint policy".into(),
            summary: CompactionSummary {
                goal: "update workspace lint policy".into(),
                ..Default::default()
            },
            tokens_before: 120,
            created_at_ms: 2,
        };
        let msgs2 = vec![
            Message::user(render_compaction_prefix(
                &ledger2,
                std::slice::from_ref(&span2),
            )),
            Message::assistant_text("updated"),
        ];
        let rec2 = CompactionRecord {
            kind: CompactionKind::Full,
            summary: span2.summary,
            compacted_message_count: 1,
            kept_message_count: 1,
            tokens_before: 120,
            tokens_after: 60,
            sticky_ledger: Some(ledger2),
            ptl_boundary: None,
        };
        persist_turn_with_compaction(
            &mut store,
            &msgs2,
            1,
            Some(&rec2),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist turn 2");

        let sticky2 = store.latest_sticky_constraints(None).expect("sticky 2");
        run_post_turn_memory_sync(
            temp.path(),
            Vec::new(),
            &sticky2,
            Some(std::time::Duration::from_secs(5)),
        )
        .await;

        let raw2 = std::fs::read_to_string(&mem_file).expect("sticky-constraints.md updated");
        let (active_part, retired_part) = raw2
            .split_once("## Retired (Superseded)")
            .expect("retired section");
        assert!(active_part.contains("clippy -D warnings"));
        assert!(!active_part.contains("unsafe_code"));
        assert!(retired_part.contains("unsafe_code"));
        assert!(retired_part.contains("policy updated to workspace lints"));

        let dyn2 = DynamicSystemContext::from_runtime(temp.path(), None, None);
        let idx2 = dyn2.memory_dir_index.expect("memory_dir_index 2");
        assert!(idx2.contains("clippy -D warnings"));
        assert!(!idx2.contains("unsafe_code"));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit2_full_then_micro_does_not_duplicate_compaction_entry_or_pollute_jsonl() {
        use orangeagent_ai::ContentBlock;
        use orangeagent_context::{
            CompactionConfig, CompactionOutcome, CompactionSummary,
            DeterministicFallbackSummarizer, compact_if_needed, micro_compact_messages,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("audit2_h12a.jsonl");
        let mut store =
            JsonlSessionStore::create(&path, "sess-h12a", dir.path().display().to_string(), None)
                .expect("create");

        let large_tool_out = "x".repeat(400);
        let seed_msgs = vec![
            Message::user("Turn 1: inspect big file"),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall {
                    id: "c1".into(),
                    name: "read".into(),
                    arguments: json!({"path": "big.rs"}),
                }],
            },
            Message::tool_result("c1", large_tool_out.clone(), false),
            Message::user("Turn 2: follow up"),
            Message::assistant_text("Follow-up answer"),
        ];
        for m in &seed_msgs {
            store
                .append_message(m.clone(), None, None, None)
                .expect("seed append");
        }

        // Full compaction on Turn 1.
        let CompactionOutcome::Compacted {
            messages: full_msgs,
            record: full_rec,
        } = compact_if_needed(
            &seed_msgs,
            0,
            None,
            true,
            &CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 1,
            },
            &DeterministicFallbackSummarizer,
            CancellationToken::new(),
        )
        .await
        .expect("full compact")
        else {
            panic!("expected full compaction");
        };
        persist_turn_with_compaction(
            &mut store,
            &full_msgs,
            0,
            Some(&full_rec),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist full");

        // Turn 2: an older uncompacted tool result from Turn 1's kept tail is still in history.
        let kept_tool_out = "y".repeat(400);
        store
            .append_message(Message::user("Turn 2b: inspect a.rs"), None, None, None)
            .expect("append t2b user");
        store
            .append_message(
                Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolCall {
                        id: "c2".into(),
                        name: "read".into(),
                        arguments: json!({"path": "a.rs"}),
                    }],
                },
                None,
                None,
                None,
            )
            .expect("append t2b call");
        store
            .append_message(
                Message::tool_result("c2", kept_tool_out, false),
                None,
                None,
                None,
            )
            .expect("append t2b result");

        // Turn 3: reload active branch (initial_len includes c2), append new user+assistant,
        // and micro-compact masks the stale prior-turn tool result `c2` (at index < initial_len).
        let mut turn3_msgs = store.branch_messages(None).expect("branch msgs");
        let initial_len = turn3_msgs.len();
        turn3_msgs.push(Message::user("Turn 3: summarize"));
        turn3_msgs.push(Message::assistant_text("Summary answer"));

        let has_micro_placeholder = |msg: &Message| -> bool {
            msg.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::ToolResult { content, .. }
                        if content.contains("[micro-compacted ")
                )
            })
        };
        let (micro_msgs, compacted_count, kept_count) =
            micro_compact_messages(&turn3_msgs, 1).expect("micro compact should mask stale output");
        assert!(
            micro_msgs[..initial_len].iter().any(has_micro_placeholder),
            "precondition: micro_compact must mask a prior-turn tool result (< initial_len)"
        );
        let micro_rec = CompactionRecord {
            kind: CompactionKind::Micro,
            summary: CompactionSummary {
                goal: "Micro-compacted stale tool outputs".into(),
                ..Default::default()
            },
            compacted_message_count: compacted_count,
            kept_message_count: kept_count,
            tokens_before: 1_000,
            tokens_after: 500,
            sticky_ledger: None,
            ptl_boundary: None,
        };
        let persisted = persist_turn_with_compaction(
            &mut store,
            &micro_msgs,
            initial_len,
            Some(&micro_rec),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist micro");

        let chain = store.branch_entries(None).expect("chain");
        let compaction_entries = chain
            .iter()
            .filter(|e| matches!(e.kind, EntryKind::Compaction { .. }))
            .count();
        assert_eq!(
            compaction_entries, 1,
            "Full -> Micro must not append duplicate EntryKind::Compaction (got {compaction_entries}, persisted={persisted})"
        );
        assert_eq!(
            persisted,
            micro_msgs.len() - initial_len,
            "Micro must only persist new turn messages without re-inserting masked tail"
        );
        assert!(
            !chain.iter().any(|e| match &e.kind {
                EntryKind::Message { message, .. } => has_micro_placeholder(message),
                _ => false,
            }),
            "JSONL must not be polluted with [micro-compacted ...] placeholders"
        );
        let recalled = store
            .recall_span("span-1", 50)
            .expect("recall")
            .expect("span-1 exists");
        assert!(recalled.entries.iter().any(|e| {
            e.message.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::ToolResult { content, .. } if content.contains(&large_tool_out)
                )
            })
        }));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn audit2_l2_ptl_truncation_persists_new_turn_messages_without_duplicates() {
        use orangeagent_context::{CompactionSummary, truncate_head_for_ptl_retry_with_boundary};

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("audit2_h12b.jsonl");
        let mut store =
            JsonlSessionStore::create(&path, "sess-h12b", dir.path().display().to_string(), None)
                .expect("create");

        let prior = vec![
            Message::user("Old turn 1"),
            Message::assistant_text("Old reply 1"),
            Message::user("Old turn 2"),
            Message::assistant_text("Old reply 2"),
        ];
        for m in &prior {
            store
                .append_message(m.clone(), None, None, None)
                .expect("prior append");
        }
        let mut messages = store.branch_messages(None).expect("load prior");
        let initial_len = messages.len();
        messages.push(Message::user("New turn question"));
        messages.push(Message::assistant_text("New turn answer"));

        let truncated = truncate_head_for_ptl_retry_with_boundary(&messages, 1, None, true)
            .expect("L2 truncation must drop oldest group");
        let ptl_rec = CompactionRecord {
            kind: CompactionKind::PtlTruncate,
            summary: CompactionSummary::default(),
            compacted_message_count: truncated.boundary.dropped_messages,
            kept_message_count: truncated.messages.len(),
            tokens_before: 500,
            tokens_after: 300,
            sticky_ledger: None,
            ptl_boundary: Some(truncated.boundary),
        };
        let persisted = persist_turn_with_compaction(
            &mut store,
            &truncated.messages,
            initial_len,
            Some(&ptl_rec),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist after L2");
        assert_eq!(
            persisted, 2,
            "L2 PTL truncation must persist the 2 new turn messages (got {persisted})"
        );
        let all_msgs = store.branch_messages(None).expect("reload");
        assert_eq!(all_msgs.len(), 6);
        assert_eq!(all_msgs[4].text_content(), "New turn question");
        assert_eq!(all_msgs[5].text_content(), "New turn answer");

        // Also cover pinned-summary head truncation.
        let path2 = dir.path().join("audit2_h12b_pinned.jsonl");
        let mut store2 = JsonlSessionStore::create(
            &path2,
            "sess-h12b-pinned",
            dir.path().display().to_string(),
            None,
        )
        .expect("create2");
        store2
            .append_compaction("[Compaction Summary]\nPinned.".to_owned(), None, 100)
            .expect("compaction");
        store2
            .append_message(Message::user("Old after summary 1"), None, None, None)
            .expect("m1");
        store2
            .append_message(Message::assistant_text("Reply 1"), None, None, None)
            .expect("m2");
        store2
            .append_message(Message::user("Old after summary 2"), None, None, None)
            .expect("m3");
        store2
            .append_message(Message::assistant_text("Reply 2"), None, None, None)
            .expect("m4");
        let mut msgs2 = store2.branch_messages(None).expect("load2");
        let init2 = msgs2.len();
        msgs2.push(Message::user("Pinned new q"));
        msgs2.push(Message::assistant_text("Pinned new a"));
        let trunc2 = truncate_head_for_ptl_retry_with_boundary(&msgs2, 1, None, true)
            .expect("pinned L2 truncation");
        let ptl_rec2 = CompactionRecord {
            kind: CompactionKind::PtlTruncate,
            summary: CompactionSummary::default(),
            compacted_message_count: trunc2.boundary.dropped_messages,
            kept_message_count: trunc2.messages.len(),
            tokens_before: 500,
            tokens_after: 300,
            sticky_ledger: None,
            ptl_boundary: Some(trunc2.boundary),
        };
        let persisted2 = persist_turn_with_compaction(
            &mut store2,
            &trunc2.messages,
            init2,
            Some(&ptl_rec2),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist pinned L2");
        assert_eq!(persisted2, 2);
        let reloaded2 = store2.branch_messages(None).expect("reload2");
        assert_eq!(reloaded2.len(), 7);
        assert_eq!(reloaded2[5].text_content(), "Pinned new q");
        assert_eq!(reloaded2[6].text_content(), "Pinned new a");
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn audit3_full_then_l2_ptl_backfills_full_evicted_span_bounds_for_expand_span() {
        use orangeagent_context::{
            CompactionConfig, CompactionOutcome, DeterministicFallbackSummarizer,
            compact_if_needed, truncate_head_for_ptl_retry_with_boundary,
        };
        use orangeagent_core::{Tool, ToolContext};

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("audit3_m11.jsonl");
        let mut store =
            JsonlSessionStore::create(&path, "sess-m11", dir.path().display().to_string(), None)
                .expect("create");

        // Case 1: had_prior == false (6 pre-turn messages, Full compacts 4, L2 drops 2).
        let pre = vec![
            Message::user("U1 early constraint"),
            Message::assistant_text("A1 reply"),
            Message::user("U2 middle work"),
            Message::assistant_text("A2 reply"),
            Message::user("U3 tail kept by full"),
            Message::assistant_text("A3 reply kept by full"),
        ];
        for m in &pre {
            store
                .append_message(m.clone(), None, None, None)
                .expect("append pre");
        }
        let mut turn1_msgs = pre.clone();
        turn1_msgs.push(Message::user("U4 new turn prompt"));

        let CompactionOutcome::Compacted {
            messages: compacted1,
            record: mut record1,
        } = compact_if_needed(
            &turn1_msgs,
            0,
            None,
            true,
            &CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 3,
            },
            &DeterministicFallbackSummarizer,
            CancellationToken::new(),
        )
        .await
        .expect("compact1")
        else {
            panic!("expected compacted1");
        };
        assert_eq!(record1.compacted_message_count, 4);

        let trunc1 = truncate_head_for_ptl_retry_with_boundary(&compacted1, 2, None, true)
            .expect("L2 drop U3/A3");
        assert!(trunc1.boundary.dropped_messages >= 1);
        let expected_span1 = record1.compacted_message_count + trunc1.boundary.dropped_messages;
        record1.ptl_boundary = Some(trunc1.boundary);

        let mut final1 = trunc1.messages;
        final1.push(Message::assistant_text("A4 new turn reply"));

        persist_turn_with_compaction(
            &mut store,
            &final1,
            pre.len(),
            Some(&record1),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist turn1");

        let span1 = store
            .recall_span("span-1", 50)
            .expect("recall span-1")
            .expect("span-1 present");
        assert_eq!(
            span1.total_entries, expected_span1,
            "span-1 must cover all {expected_span1} evicted pre-turn entries (Full {} + L2 {}), got {}",
            record1.compacted_message_count,
            trunc1.boundary.dropped_messages,
            span1.total_entries
        );
        let expand = ExpandSpanTool::new(Arc::new(JsonlSpanRecallSink::new(&path)));
        let expand_out = expand
            .execute(
                serde_json::json!({ "span_id": "span-1" }),
                &ToolContext {
                    turn_id: "t".into(),
                    call_id: "c".into(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;
        assert!(!expand_out.is_error);
        assert!(expand_out.content.contains("U1 early constraint"));
        assert!(expand_out.content.contains("U3 tail kept by full"));

        let branch1 = store.branch_messages(None).expect("branch1");
        assert_eq!(branch1.len(), 3, "expected [Summary, U4, A4]");

        // Case 2: had_prior == true (append 6 more messages, Full span-2 compacts 4 + L2 drops 2).
        let extra = vec![
            Message::user("U5 post-span1"),
            Message::assistant_text("A5 reply"),
            Message::user("U6 post-span1"),
            Message::assistant_text("A6 reply"),
            Message::user("U7 tail kept by full2"),
            Message::assistant_text("A7 reply kept by full2"),
        ];
        let mut turn2_msgs = branch1;
        for m in &extra {
            store
                .append_message(m.clone(), None, None, None)
                .expect("append extra");
            turn2_msgs.push(m.clone());
        }
        let turn2_initial = turn2_msgs.len();
        turn2_msgs.push(Message::user("U8 turn2 new"));

        let CompactionOutcome::Compacted {
            messages: compacted2,
            record: mut record2,
        } = compact_if_needed(
            &turn2_msgs,
            0,
            None,
            true,
            &CompactionConfig {
                context_window: 100_000,
                watermark_ratio: 0.75,
                protected_tail_ratio: 0.25,
                min_protected_groups: 3,
            },
            &DeterministicFallbackSummarizer,
            CancellationToken::new(),
        )
        .await
        .expect("compact2")
        else {
            panic!("expected compacted2");
        };
        let trunc2 = truncate_head_for_ptl_retry_with_boundary(&compacted2, 2, None, true)
            .expect("L2 drop in turn2");
        record2.ptl_boundary = Some(trunc2.boundary);

        let mut final2 = trunc2.messages;
        final2.push(Message::assistant_text("A8 turn2 reply"));

        persist_turn_with_compaction(
            &mut store,
            &final2,
            turn2_initial,
            Some(&record2),
            "gpt-4o",
            TokenUsage::default(),
            None,
            None,
        )
        .expect("persist turn2");

        let span1_after = store
            .recall_span("span-1", 50)
            .expect("recall span-1 after")
            .expect("span-1 still present");
        assert_eq!(span1_after.covered_from_entry_id, span1.covered_from_entry_id);
        assert_eq!(span1_after.covered_to_entry_id, span1.covered_to_entry_id);

        let span2 = store
            .recall_span("span-2", 50)
            .expect("recall span-2")
            .expect("span-2 present");
        let expected_span2_total = extra.len() + 2; // U4, A4 + 6 extra
        assert_eq!(
            span2.total_entries, expected_span2_total,
            "span-2 must cover all post-span-1 uncompacted entries without gap/overlap (got {}, expected {})",
            span2.total_entries, expected_span2_total
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn slimmed_builtin_tool_schemas_preserve_contracts_and_stay_under_budget() {
        use orangeagent_context::tokens::estimate_tools_tokens;
        use orangeagent_harness::{
            McpClientManager, McpConfig, ToolCallTool, ToolSearchTool,
        };

        struct NoopProvider;
        #[async_trait::async_trait]
        impl LlmProvider for NoopProvider {
            fn family(&self) -> ProviderFamily {
                ProviderFamily::OpenAiChat
            }
            async fn stream(
                &self,
                _req: orangeagent_ai::ProviderRequest,
                _cancel: CancellationToken,
            ) -> Result<orangeagent_ai::EventStream, orangeagent_ai::AiError> {
                Err(orangeagent_ai::AiError::Cancelled)
            }
        }

        let td = tempfile::tempdir().expect("td");
        let ws = WorkspaceContext::new(td.path()).expect("ws");
        let wt_mgr = Arc::new(WorktreeManager::with_defaults(td.path()));
        let mut reg = ToolRegistry::new();
        orangeagent_harness::register_core_tools_with_session_runtime(
            &mut reg,
            ws.clone(),
            orangeagent_harness::CoreToolsSessionRuntime::default(),
        );
        orangeagent_harness::register_worktree_tools(&mut reg, wt_mgr);
        reg.register(Arc::new(CompactTool::new(
            orangeagent_core::CompactionTrigger::new(),
        )));
        reg.register(Arc::new(ExpandSpanTool::new(Arc::new(
            JsonlSpanRecallSink::new(td.path().join("s.jsonl")),
        ))));
        reg.register(Arc::new(TaskGraphTool::new(TaskStore::new(
            td.path().join(".tasks"),
        ))));
        let idx = open_optional_memory_index(td.path()).expect("sqlite");
        reg.register(Arc::new(MemorySearchTool::new(idx)));
        let mock_prov: Arc<dyn LlmProvider> = Arc::new(NoopProvider);
        let profile = orangeagent_ai::RoleModelProfile::single(ModelTarget::new(
            ProviderFamily::OpenAiChat,
            "gpt-4o",
        ));
        let subagent = SubagentTool::new(SubagentRuntimeConfig::new(ws, mock_prov, profile));
        let ask_user = AskUserTool::new(AskUserBroker::non_interactive("test"));
        register_agent_tools(&mut reg, subagent, ask_user);
        let cron_sched = crate::cron::CronScheduler::load_or_empty(
            &td.path().join("cron.json"),
            td.path().join("locks"),
        )
        .expect("cron");
        crate::cron::register_cron_tools(&mut reg, cron_sched, "s1".to_owned());

        let daemon_defs = reg.definitions();
        assert_eq!(daemon_defs.len(), 19);

        let mcp_mgr = Arc::new(
            McpClientManager::connect_from_config(&McpConfig::default(), td.path()).await,
        );
        reg.register(Arc::new(ToolSearchTool::new(Arc::clone(&mcp_mgr))));
        reg.register(Arc::new(ToolCallTool::new(mcp_mgr)));

        let all_defs = reg.definitions();
        assert_eq!(all_defs.len(), 21);

        let by_name: HashMap<&str, &orangeagent_ai::ToolDefinition> =
            all_defs.iter().map(|d| (d.name.as_str(), d)).collect();

        // Preserve required keys, property keys, enums, numeric bounds, and additionalProperties.
        let expect_schema = |name: &str,
                             required: &[&str],
                             props: &[&str],
                             additional_props: Option<bool>| {
            let def = by_name[name];
            let actual_req: Vec<&str> = def
                .parameters
                .get("required")
                .and_then(serde_json::Value::as_array)
                .map_or_default(|arr| {
                    arr.iter().filter_map(serde_json::Value::as_str).collect()
                });
            assert_eq!(actual_req, required, "{name} required mismatch");
            let prop_map = def.parameters["properties"]
                .as_object()
                .expect("properties object");
            let actual_props: Vec<&str> = prop_map.keys().map(String::as_str).collect();
            let mut expected_sorted = props.to_vec();
            expected_sorted.sort_unstable();
            assert_eq!(actual_props, expected_sorted, "{name} properties mismatch");
            assert_eq!(
                def.parameters
                    .get("additionalProperties")
                    .and_then(serde_json::Value::as_bool),
                additional_props,
                "{name} additionalProperties mismatch"
            );
        };

        expect_schema("read", &["path"], &["path", "offset", "limit"], None);
        expect_schema(
            "grep",
            &["pattern"],
            &["pattern", "path", "glob", "case_insensitive", "max_results"],
            None,
        );
        expect_schema(
            "glob",
            &["pattern"],
            &["pattern", "path", "max_results"],
            None,
        );
        expect_schema("write", &["path", "content"], &["path", "content"], None);
        expect_schema(
            "edit",
            &["path", "old_text", "new_text"],
            &["path", "old_text", "new_text", "replace_all"],
            Some(false),
        );
        expect_schema(
            "bash",
            &["command"],
            &["command", "workdir", "timeout_secs", "run_in_background"],
            None,
        );
        expect_schema("bash_task", &["action"], &["action", "task_id"], None);
        expect_schema("todo_write", &["todos"], &["todos"], None);
        expect_schema("enter_worktree", &[], &["label"], None);
        expect_schema("exit_worktree", &[], &["keep_if_dirty"], None);
        expect_schema(
            "compact",
            &[],
            &["mode", "reason", "prune_call_ids"],
            Some(false),
        );
        expect_schema(
            "expand_span",
            &["span_id"],
            &["span_id", "max_entries", "max_chars"],
            Some(false),
        );
        expect_schema(
            "subagent",
            &["task"],
            &[
                "task",
                "mode",
                "isolation",
                "background",
                "max_iterations",
                "label",
            ],
            None,
        );
        expect_schema(
            "ask_user",
            &["question"],
            &["question", "options", "multi_select", "allow_custom_input"],
            None,
        );
        expect_schema(
            "task",
            &["action"],
            &[
                "action",
                "task_id",
                "subject",
                "description",
                "active_form",
                "blocked_by",
                "status",
                "owner",
            ],
            None,
        );
        expect_schema(
            "memory_search",
            &["query"],
            &["query", "session_id", "limit"],
            Some(false),
        );
        expect_schema(
            "schedule_cron",
            &["id", "schedule", "prompt"],
            &["id", "schedule", "prompt", "session_id"],
            None,
        );
        expect_schema("list_crons", &[], &[], None);
        expect_schema("cancel_cron", &["id"], &["id"], None);
        expect_schema(
            "tool_search",
            &["query"],
            &["query", "server", "limit", "refresh"],
            None,
        );
        expect_schema("tool_call", &["tool"], &["tool", "arguments"], None);

        // Preserve key enums and numeric bounds.
        assert_eq!(
            by_name["bash_task"].parameters["properties"]["action"]["enum"],
            serde_json::json!(["list", "status", "stop"])
        );
        assert_eq!(
            by_name["compact"].parameters["properties"]["mode"]["enum"],
            serde_json::json!(["full", "micro", "prune"])
        );
        assert_eq!(
            by_name["subagent"].parameters["properties"]["mode"]["enum"],
            serde_json::json!(["read_only", "write", "fork"])
        );
        assert_eq!(
            by_name["subagent"].parameters["properties"]["isolation"]["enum"],
            serde_json::json!(["none", "worktree"])
        );
        assert_eq!(
            by_name["task"].parameters["properties"]["status"]["enum"],
            serde_json::json!(["pending", "in_progress", "completed"])
        );
        assert_eq!(
            by_name["read"].parameters["properties"]["limit"]["maximum"],
            serde_json::json!(2000)
        );
        assert_eq!(
            by_name["expand_span"].parameters["properties"]["max_chars"]["maximum"],
            serde_json::json!(30_000)
        );
        assert_eq!(
            by_name["expand_span"].parameters["properties"]["max_entries"]["maximum"],
            serde_json::json!(200)
        );
        assert_eq!(
            by_name["subagent"].parameters["properties"]["max_iterations"]["maximum"],
            serde_json::json!(25)
        );

        // Preserve critical behavioral/safety cues in descriptions.
        assert!(by_name["edit"].description.contains("read"));
        assert!(by_name["write"].description.contains("read"));
        assert!(
            by_name["compact"].parameters["properties"]["mode"]["description"]
                .as_str()
                .expect("mode desc")
                .contains("prune_call_ids")
        );
        for cue in ["read_only", "write", "fork"] {
            assert!(
                by_name["subagent"].description.contains(cue),
                "subagent description missing `{cue}`"
            );
        }
        assert!(
            by_name["bash"].parameters["properties"]["run_in_background"]["description"]
                .as_str()
                .expect("bg desc")
                .contains("task_id")
        );

        // Verify byte/token footprint stayed below tight post-slim ceiling
        // (baseline daemon 19 tools: 10_754 bytes / 3_562 oa_tok; all 21: 11_837 bytes / 3_920 oa_tok).
        let daemon_bytes = serde_json::to_string(&daemon_defs).expect("ser").len();
        let daemon_tok = estimate_tools_tokens(&daemon_defs);
        let all_bytes = serde_json::to_string(&all_defs).expect("ser").len();
        let all_tok = estimate_tools_tokens(&all_defs);
        assert!(
            daemon_bytes < 8_500,
            "daemon 19 tool schemas regressed above ceiling: {daemon_bytes}"
        );
        assert!(
            daemon_tok < 2_820,
            "daemon 19 tool tokens regressed above ceiling: {daemon_tok}"
        );
        assert!(
            all_bytes < 9_300,
            "all 21 tool schemas regressed above ceiling: {all_bytes}"
        );
        assert!(
            all_tok < 3_100,
            "all 21 tool tokens regressed above ceiling: {all_tok}"
        );
    }
}
