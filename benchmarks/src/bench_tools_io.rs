use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use orangeagent_ai::{
    ContentBlock, FinishReason, Message, ProviderFamily, StreamEvent, VcrInteraction, VcrItem,
    VcrProvider, fingerprint_request,
};
use orangeagent_core::{
    AgentLoop, CompositeHook, ConcurrencyMode, LoopConfig, SteerQueue, Tool, ToolContext,
    ToolOutput, ToolRegistry, TurnOutcome,
};
use orangeagent_harness::{GlobTool, GrepTool, ReadTool, WorkspaceContext};
use orangeagent_sandbox::{OsSandbox, SandboxCommand, SandboxPolicy, TerminationReason};
use serde::Serialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

/// Measured concurrency speedup (`ReadOnlyParallel`) and PGID runaway kill latency.
#[derive(Debug, Clone, Serialize)]
pub struct ToolsIoBenchReport {
    pub parallel_file_count: usize,
    pub sequential_read_ms: f64,
    pub parallel_read_ms: f64,
    pub read_speedup: f64,
    pub pgid_kill_runs: usize,
    pub pgid_kill_max_ms: f64,
    pub surviving_orphans: usize,
}

struct ModeOverrideTool {
    inner: Arc<dyn Tool>,
    mode: ConcurrencyMode,
}

#[async_trait]
impl Tool for ModeOverrideTool {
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
        self.mode
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        self.inner.execute(args, ctx).await
    }
}

/// Benchmark sequential vs `ReadOnlyParallel` real filesystem I/O (`read` + `grep` + `glob`)
/// dispatched through `AgentLoop` (zero artificial `sleep`), plus 3 real Linux `OsSandbox`
/// runaway `SIGTERM`-trapping `PGID` kill cycles.
#[allow(clippy::cast_precision_loss)]
pub async fn run_tools_io_bench(helper_binary: Option<&Path>) -> ToolsIoBenchReport {
    let dir = tempfile::tempdir().expect("tempdir");
    let ws_path = dir.path().join("ws");
    std::fs::create_dir_all(ws_path.join("src")).expect("mkdir ws/src");

    // Seed a realistic 120-file repository (~8 KB each) so `read`, `grep`, and `glob`
    // exercise real OS directory traversal, metadata stat, and file-read syscalls.
    let total_files = 120usize;
    let body_padding =
        "// padding line for realistic source file size in I/O benchmark\n".repeat(120);
    for i in 0..total_files {
        let rel = format!("src/mod_{i:03}.rs");
        let marker = if i % 10 == 0 {
            "pub fn target_dispatch_hook() -> usize { 42 }\n"
        } else {
            "pub fn helper_noop() -> usize { 0 }\n"
        };
        std::fs::write(
            ws_path.join(&rel),
            format!("pub const MOD_ID_{i}: usize = {i};\n{marker}{body_padding}"),
        )
        .expect("seed file");
    }

    let mut tool_calls = Vec::with_capacity(16);
    for i in 0..8usize {
        let rel = format!("src/mod_{:03}.rs", i * 15);
        tool_calls.push(ContentBlock::ToolCall {
            id: format!("read_{i}"),
            name: "read".to_owned(),
            arguments: json!({ "path": rel }),
        });
    }
    for (idx, pat) in [
        "target_dispatch_hook",
        "MOD_ID_0",
        "helper_noop",
        "MOD_ID_1",
    ]
    .iter()
    .enumerate()
    {
        tool_calls.push(ContentBlock::ToolCall {
            id: format!("grep_{idx}"),
            name: "grep".to_owned(),
            arguments: json!({ "pattern": pat }),
        });
    }
    for (idx, pat) in ["src/*.rs", "src/mod_0*.rs", "src/mod_1*.rs", "**/*.rs"]
        .iter()
        .enumerate()
    {
        tool_calls.push(ContentBlock::ToolCall {
            id: format!("glob_{idx}"),
            name: "glob".to_owned(),
            arguments: json!({ "pattern": pat }),
        });
    }

    let ws_ctx = WorkspaceContext::new(&ws_path).expect("ws ctx");
    // Warm OS page cache once so sequential vs parallel measures scheduling + syscall concurrency.
    let _ = run_io_batch_turn(&ws_ctx, ConcurrencyMode::ReadOnlyParallel, &tool_calls).await;
    let seq_ms =
        run_io_batch_turn(&ws_ctx, ConcurrencyMode::ExclusiveSequential, &tool_calls).await;
    let par_ms = run_io_batch_turn(&ws_ctx, ConcurrencyMode::ReadOnlyParallel, &tool_calls).await;
    let read_speedup = if par_ms > 0.0 { seq_ms / par_ms } else { 0.0 };

    let (pgid_kill_runs, pgid_kill_max_ms, surviving_orphans) =
        run_pgid_kill_bench(&ws_path, dir.path(), helper_binary).await;

    ToolsIoBenchReport {
        parallel_file_count: tool_calls.len(),
        sequential_read_ms: seq_ms,
        parallel_read_ms: par_ms,
        read_speedup,
        pgid_kill_runs,
        pgid_kill_max_ms,
        surviving_orphans,
    }
}

async fn run_io_batch_turn(
    ws_ctx: &WorkspaceContext,
    mode: ConcurrencyMode,
    tool_calls: &[ContentBlock],
) -> f64 {
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(ModeOverrideTool {
        inner: Arc::new(ReadTool::new(ws_ctx.clone())),
        mode,
    }));
    registry.register(Arc::new(ModeOverrideTool {
        inner: Arc::new(GrepTool::new(ws_ctx.clone())),
        mode,
    }));
    registry.register(Arc::new(ModeOverrideTool {
        inner: Arc::new(GlobTool::new(ws_ctx.clone())),
        mode,
    }));

    let provider = build_eight_reads_vcr_provider(&registry, tool_calls);

    let agent_loop = AgentLoop::new(
        Arc::new(provider),
        registry,
        CompositeHook::default(),
        LoopConfig::new("vcr-bench"),
    );

    let mut msgs = vec![Message::user("read all 8 files")];
    let started = Instant::now();
    let outcome = agent_loop
        .run_turn(
            "bench-io-turn",
            &mut msgs,
            &SteerQueue::new(),
            None,
            CancellationToken::new(),
        )
        .await;
    assert!(matches!(outcome, TurnOutcome::Completed { .. }));
    started.elapsed().as_secs_f64() * 1000.0
}

fn build_eight_reads_vcr_provider(
    registry: &ToolRegistry,
    tool_calls: &[ContentBlock],
) -> VcrProvider {
    let req = orangeagent_ai::ProviderRequest {
        model: "vcr-bench".to_owned(),
        system: None,
        messages: vec![Message::user("read all 8 files")],
        tools: registry.definitions(),
        max_tokens: None,
        temperature: None,
    };
    let req_hash = fingerprint_request(&req);

    let mut items_turn1: Vec<VcrItem> = Vec::with_capacity(tool_calls.len() * 2 + 1);
    for (index, block) in tool_calls.iter().enumerate() {
        let ContentBlock::ToolCall {
            id,
            name,
            arguments,
        } = block
        else {
            unreachable!();
        };
        items_turn1.push(VcrItem::Event {
            event: StreamEvent::ToolCallStart {
                index,
                id: id.clone(),
                name: name.clone(),
            },
        });
        items_turn1.push(VcrItem::Event {
            event: StreamEvent::ToolCallArgsDelta {
                index,
                json_fragment: arguments.to_string(),
            },
        });
    }
    items_turn1.push(VcrItem::Event {
        event: StreamEvent::Done {
            reason: FinishReason::ToolCalls,
        },
    });

    VcrProvider::from_interactions(
        ProviderFamily::OpenAiChat,
        vec![
            VcrInteraction {
                model: "vcr-bench".to_owned(),
                request_hash: req_hash.clone(),
                items: items_turn1,
                initial_error: None,
            },
            VcrInteraction {
                model: "vcr-bench".to_owned(),
                request_hash: req_hash,
                items: vec![
                    VcrItem::Event {
                        event: StreamEvent::TextDelta {
                            text: "all 8 read".to_owned(),
                        },
                    },
                    VcrItem::Event {
                        event: StreamEvent::Done {
                            reason: FinishReason::Stop,
                        },
                    },
                ],
                initial_error: None,
            },
        ],
        false,
    )
}

async fn run_pgid_kill_bench(
    ws: &Path,
    base: &Path,
    helper_binary: Option<&Path>,
) -> (usize, f64, usize) {
    let runs = 3usize;
    let scratch = base.join("scratch");
    let mut policy = SandboxPolicy::workspace_offline(ws).with_scratch_dir(&scratch);
    if let Some(helper) = helper_binary {
        policy = policy.with_helper_binary(helper);
    }

    let (sandbox, _) = OsSandbox::new_probed(&policy)
        .await
        .expect("probe sandbox for pgid bench");

    let mut max_ms = 0.0f64;
    let mut orphans = 0usize;

    for i in 0..runs {
        let pid_file = ws.join(format!("grandchild_{i}.pid"));
        let script = format!(
            "trap '' TERM; \
             bash -c 'trap \"\" TERM; while true; do sleep 0.05; done' & \
             echo $! > \"{}\"; \
             wait",
            pid_file.display()
        );
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let wait_path = pid_file.clone();

        let killer = tokio::spawn(async move {
            let deadline = Instant::now() + Duration::from_secs(3);
            while !wait_path.exists() && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
            let started = Instant::now();
            cancel_trigger.cancel();
            started
        });

        let out = sandbox
            .execute(
                SandboxCommand::shell(script, ws).with_timeout(Duration::from_secs(10)),
                cancel,
            )
            .await
            .expect("execute runaway");
        let kill_started = killer.await.expect("join killer");
        let elapsed_ms = kill_started.elapsed().as_secs_f64() * 1000.0;
        if elapsed_ms > max_ms {
            max_ms = elapsed_ms;
        }
        assert_eq!(out.termination, TerminationReason::Cancelled);

        #[cfg(unix)]
        if let Ok(raw) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = raw.trim().parse::<i32>()
            && nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_ok()
        {
            orphans += 1;
        }
    }

    (runs, max_ms, orphans)
}
