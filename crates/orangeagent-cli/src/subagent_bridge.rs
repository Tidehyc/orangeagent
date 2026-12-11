use std::sync::Arc;

use async_trait::async_trait;
use orangeagent_core::{AgentHook, CompositeHook};
use orangeagent_harness::{
    BackgroundSubagentReport, BackgroundSubagentSink, ExternalHooksRunner, SubagentHooksFactory,
};
use orangeagent_sandbox::{ApprovalBroker, SandboxProfile};
use orangeagent_spine::{BusyPolicy, Origin, OriginPools, SpineScheduler, TurnRequest};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::approval_hook::ApprovalGuardHook;

/// Build a [`SubagentHooksFactory`] that bubbles child write/exec approval requests
/// (`write`, `edit`, `bash`) to the parent session's [`ApprovalBroker`], alongside any
/// configured [`ExternalHooksRunner`].
#[cfg_attr(not(test), allow(dead_code))]
pub fn build_approval_hooks_factory(
    session_id: impl Into<String>,
    approval_broker: ApprovalBroker,
    external_hooks: Option<Arc<ExternalHooksRunner>>,
) -> SubagentHooksFactory {
    build_approval_hooks_factory_with_profile(
        session_id,
        approval_broker,
        external_hooks,
        SandboxProfile::WorkspaceOffline,
    )
}

pub fn build_approval_hooks_factory_with_profile(
    session_id: impl Into<String>,
    approval_broker: ApprovalBroker,
    external_hooks: Option<Arc<ExternalHooksRunner>>,
    sandbox_profile: SandboxProfile,
) -> SubagentHooksFactory {
    let session_id = session_id.into();
    Arc::new(move |ws_root, child_cancel| {
        let mut sub_hooks = CompositeHook::new();
        if let Some(ext) = &external_hooks {
            sub_hooks.push(Arc::clone(ext) as Arc<dyn AgentHook>);
        }
        sub_hooks.push(Arc::new(
            ApprovalGuardHook::new(
                session_id.clone(),
                ws_root.to_path_buf(),
                approval_broker.clone(),
                child_cancel,
            )
            .with_sandbox_profile(sandbox_profile),
        ));
        sub_hooks
    })
}

/// Production [`BackgroundSubagentSink`] bridging `orangeagent-harness` background subagents
/// into `orangeagent-spine`:
///
/// 1. Acquires execution capacity strictly from [`OriginPools`] using [`Origin::Subagent`]
///    so background work never starves interactive [`Origin::User`] turns.
/// 2. Submits completed `<subagent_result>` reports back into the parent session lane with
///    [`BusyPolicy::Inject`] (steering the active turn immediately, or degrading cleanly to
///    an appended follow-up turn if the parent turn already finished).
#[derive(Clone)]
pub struct SpineSubagentSink {
    pools: OriginPools,
    scheduler: SpineScheduler,
    parent_session_id: String,
}

impl SpineSubagentSink {
    pub fn new(
        pools: OriginPools,
        scheduler: SpineScheduler,
        parent_session_id: impl Into<String>,
    ) -> Self {
        Self {
            pools,
            scheduler,
            parent_session_id: parent_session_id.into(),
        }
    }
}

#[async_trait]
impl BackgroundSubagentSink for SpineSubagentSink {
    async fn acquire_slot(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Send + Sync>, String> {
        let permit = self
            .pools
            .acquire(Origin::Subagent, cancel)
            .await
            .map_err(|err| format!("failed to acquire Origin::Subagent pool slot: {err}"))?;
        Ok(Box::new(permit))
    }

    async fn deliver_result(&self, report: BackgroundSubagentReport) -> Result<(), String> {
        let req = TurnRequest::subagent(&self.parent_session_id, report.format_for_injection())
            .with_busy_policy(BusyPolicy::Inject);
        self.scheduler
            .submit(req)
            .map(|_| ())
            .map_err(|err| format!("failed to submit background subagent report to spine: {err}"))
    }
}

/// Interactive TUI [`BackgroundSubagentSink`] bounding concurrency via [`OriginPools`]
/// (`Origin::Subagent`) and forwarding completion reports to the TUI event loop.
#[derive(Clone)]
pub struct TuiSubagentSink {
    pools: OriginPools,
    report_tx: mpsc::UnboundedSender<BackgroundSubagentReport>,
}

impl TuiSubagentSink {
    pub fn new(
        pools: OriginPools,
        report_tx: mpsc::UnboundedSender<BackgroundSubagentReport>,
    ) -> Self {
        Self { pools, report_tx }
    }
}

#[async_trait]
impl BackgroundSubagentSink for TuiSubagentSink {
    async fn acquire_slot(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn Send + Sync>, String> {
        let permit = self
            .pools
            .acquire(Origin::Subagent, cancel)
            .await
            .map_err(|err| format!("failed to acquire Origin::Subagent pool slot: {err}"))?;
        Ok(Box::new(permit))
    }

    async fn deliver_result(&self, report: BackgroundSubagentReport) -> Result<(), String> {
        self.report_tx
            .send(report)
            .map_err(|err| format!("failed to forward background subagent report to TUI: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use orangeagent_ai::{
        AiError, EventStream, FinishReason, LlmProvider, ModelTarget, ProviderFamily,
        ProviderRequest, RoleModelProfile, StreamEvent, TokenUsage, stream_from_events,
    };
    use orangeagent_core::{Tool, ToolContext, TurnOutcome};
    use orangeagent_harness::{SubagentRuntimeConfig, SubagentTool, WorkspaceContext};
    use orangeagent_spine::{
        PoolConfig, SchedulerConfig, SpineScheduler, TurnContext, TurnExecutor, TurnReceipt,
    };
    use serde_json::json;
    use tokio::sync::{Mutex as AsyncMutex, Notify};

    use super::*;

    struct DelayedExploreProvider(Duration);

    #[async_trait]
    impl LlmProvider for DelayedExploreProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            _req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<EventStream, AiError> {
            tokio::time::sleep(self.0).await;
            Ok(stream_from_events(
                vec![
                    Ok(StreamEvent::TextDelta {
                        text: "bg finding: module X is clean".to_owned(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ],
                cancel,
            ))
        }
    }

    struct RecordingExecutor {
        gate: Arc<Notify>,
        steered: Arc<AsyncMutex<Vec<String>>>,
        executed: Arc<AsyncMutex<Vec<String>>>,
    }

    #[async_trait]
    impl TurnExecutor for RecordingExecutor {
        async fn execute(&self, ctx: TurnContext) -> TurnOutcome {
            self.executed
                .lock()
                .await
                .push(format!("{:?}:{}", ctx.origin, ctx.text));

            if ctx.text == "active-parent-turn" {
                self.gate.notified().await;
                let drained = ctx.steer.drain_all();
                self.steered.lock().await.extend(drained);
            }

            TurnOutcome::Completed {
                final_text: format!("done: {}", ctx.text),
                iterations: 1,
                total_usage: TokenUsage::default(),
            }
        }
    }

    #[tokio::test]
    async fn spine_subagent_sink_injects_into_active_turn_and_appends_when_idle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");

        let pools = OriginPools::new(PoolConfig::hard_isolated(2, 2));
        let gate = Arc::new(Notify::new());
        let steered = Arc::new(AsyncMutex::new(Vec::new()));
        let executed = Arc::new(AsyncMutex::new(Vec::new()));

        let scheduler = SpineScheduler::new(
            Arc::new(RecordingExecutor {
                gate: Arc::clone(&gate),
                steered: Arc::clone(&steered),
                executed: Arc::clone(&executed),
            }),
            SchedulerConfig {
                pools: PoolConfig::hard_isolated(2, 2),
                ..SchedulerConfig::default()
            },
        );

        let sink = Arc::new(SpineSubagentSink::new(
            pools,
            scheduler.clone(),
            "parent-session",
        ));

        let provider = Arc::new(DelayedExploreProvider(Duration::from_millis(35)));
        let profile = RoleModelProfile::single(ModelTarget::new(
            ProviderFamily::OpenAiChat,
            "explore-model",
        ));
        let subagent = SubagentTool::new(
            SubagentRuntimeConfig::new(ws, provider, profile).with_background_sink(sink),
        );

        // 1. Busy case: start an active parent turn, spawn background subagent -> delivered via Inject.
        let active_handle = scheduler
            .submit(TurnRequest::user("parent-session", "active-parent-turn"))
            .expect("submit active user turn");
        tokio::time::sleep(Duration::from_millis(15)).await;

        let out1 = subagent
            .execute(
                json!({ "task": "check A", "background": true, "label": "bg-a" }),
                &ToolContext {
                    turn_id: "t1".into(),
                    call_id: "c1".into(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;
        assert!(!out1.is_error);

        // Wait enough time for background subagent to finish & inject into SteerQueue.
        tokio::time::sleep(Duration::from_millis(100)).await;
        gate.notify_one();

        let receipt1 = active_handle.wait().await.expect("wait active");
        assert!(matches!(receipt1, TurnReceipt::Executed { .. }));
        {
            let steered_guard = steered.lock().await;
            assert_eq!(steered_guard.len(), 1);
            assert!(steered_guard[0].contains("<subagent_result"));
            assert!(steered_guard[0].contains("bg finding: module X is clean"));
        }

        // 2. Idle case: parent session has no active turn -> BusyPolicy::Inject degrades to Append turn.
        let out2 = subagent
            .execute(
                json!({ "task": "check B", "background": true, "label": "bg-b" }),
                &ToolContext {
                    turn_id: "t2".into(),
                    call_id: "c2".into(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;
        assert!(!out2.is_error);

        tokio::time::sleep(Duration::from_millis(100)).await;
        {
            let executed_guard = executed.lock().await;
            assert!(
                executed_guard
                    .iter()
                    .any(|entry| entry.starts_with("Subagent:<subagent_result")
                        && entry.contains("bg-b")),
                "expected idle background subagent report to execute as appended Subagent turn: {executed_guard:?}"
            );
        }

        let _ = scheduler.shutdown(Some(Duration::from_secs(1))).await;
    }

    struct ForkBashMockProvider {
        step: std::sync::atomic::AtomicUsize,
    }

    impl ForkBashMockProvider {
        fn new() -> Self {
            Self {
                step: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl LlmProvider for ForkBashMockProvider {
        fn family(&self) -> ProviderFamily {
            ProviderFamily::OpenAiChat
        }

        async fn stream(
            &self,
            _req: ProviderRequest,
            cancel: CancellationToken,
        ) -> Result<EventStream, AiError> {
            let idx = self.step.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let events = if idx == 0 {
                vec![
                    Ok(StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_bash_fork".to_owned(),
                        name: "bash".to_owned(),
                    }),
                    Ok(StreamEvent::ToolCallArgsDelta {
                        index: 0,
                        json_fragment: json!({ "command": "git push --force origin main" })
                            .to_string(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::ToolCalls,
                    }),
                ]
            } else {
                vec![
                    Ok(StreamEvent::TextDelta {
                        text: "fork done".to_owned(),
                    }),
                    Ok(StreamEvent::Done {
                        reason: FinishReason::Stop,
                    }),
                ]
            };
            Ok(stream_from_events(events, cancel))
        }
    }

    #[tokio::test]
    async fn fork_mode_bubbles_write_approval_to_parent_terminal_broker() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let (broker, mut pending_rx) = orangeagent_sandbox::ApprovalBroker::channel();
        let hooks_factory = build_approval_hooks_factory("parent-sess", broker, None);

        let provider = Arc::new(ForkBashMockProvider::new());
        let profile =
            RoleModelProfile::single(ModelTarget::new(ProviderFamily::OpenAiChat, "main-model"));
        let subagent = SubagentTool::new(
            SubagentRuntimeConfig::new(ws, provider, profile)
                .with_write_hooks_factory(hooks_factory),
        );

        let responder = tokio::spawn(async move {
            let pending = tokio::time::timeout(Duration::from_secs(2), pending_rx.recv())
                .await
                .expect("approval timeout")
                .expect("approval request");
            let summary = pending.request.summary.clone();
            let _ = pending.respond(orangeagent_sandbox::ApprovalDecision::Deny {
                reason: "denied by parent terminal".to_owned(),
            });
            summary
        });

        let out = subagent
            .execute(
                json!({ "mode": "fork", "task": "push branch" }),
                &ToolContext {
                    turn_id: "t-fork".into(),
                    call_id: "c-fork".into(),
                    cancel: CancellationToken::new(),
                },
            )
            .await;

        assert!(!out.is_error, "subagent turn completes after hook denial");
        let bubbled_summary = responder.await.expect("responder join");
        assert!(
            bubbled_summary.contains("git push"),
            "expected parent terminal broker to receive bash approval, got: {bubbled_summary}"
        );
    }
}
