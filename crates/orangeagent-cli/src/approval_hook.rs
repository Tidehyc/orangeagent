use std::path::{Path, PathBuf};

use async_trait::async_trait;
use orangeagent_core::{AgentHook, HookDecision, HookEvent, HookPhase};
use orangeagent_sandbox::{
    ApprovalBroker, ApprovalOutcome, CommandGuard, GuardDecision, OperationRequest, RiskAssessment,
    RiskCategory, SandboxProfile,
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

/// `BeforeToolUse` lifecycle hook bridging `orangeagent-core` tool execution
/// with [`CommandGuard`] and [`ApprovalBroker`].
#[derive(Clone)]
pub struct ApprovalGuardHook {
    session_id: String,
    workspace_root: PathBuf,
    guard: CommandGuard,
    broker: ApprovalBroker,
    cancel: CancellationToken,
    sandbox_profile: SandboxProfile,
}

impl ApprovalGuardHook {
    pub fn new(
        session_id: impl Into<String>,
        workspace_root: impl Into<PathBuf>,
        broker: ApprovalBroker,
        cancel: CancellationToken,
    ) -> Self {
        let raw_ws = workspace_root.into();
        let workspace_root = std::fs::canonicalize(&raw_ws).unwrap_or(raw_ws);
        let guard = CommandGuard::new(&workspace_root);
        Self {
            session_id: session_id.into(),
            workspace_root,
            guard,
            broker,
            cancel,
            sandbox_profile: SandboxProfile::WorkspaceOffline,
        }
    }

    /// Override the [`SandboxProfile`] passed to `CommandGuard` for shell command checks.
    #[must_use]
    pub const fn with_sandbox_profile(mut self, profile: SandboxProfile) -> Self {
        self.sandbox_profile = profile;
        self
    }

    /// Expose the underlying [`CommandGuard`] (for tests or inspection).
    pub fn guard(&self) -> &CommandGuard {
        &self.guard
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let candidate = Path::new(raw);
        if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.workspace_root.join(candidate)
        }
    }

    fn build_request(
        &self,
        tool_name: &str,
        payload: &Value,
    ) -> Option<(OperationRequest, String, String)> {
        match tool_name {
            "bash" => {
                let command = payload.get("command").and_then(Value::as_str)?;
                let workdir = payload
                    .get("workdir")
                    .and_then(Value::as_str)
                    .map_or_else(|| self.workspace_root.clone(), |w| self.resolve_path(w));
                let summary = format!("bash: {}", truncate_single_line(command, 60));
                let detail = format!("command: {command}\nworkdir: {}", workdir.display());
                Some((
                    OperationRequest::ShellCommand {
                        command: command.to_owned(),
                        workdir,
                        profile: self.sandbox_profile,
                    },
                    summary,
                    detail,
                ))
            }
            "write" | "edit" => {
                let raw_path = payload.get("path").and_then(Value::as_str)?;
                let resolved = self.resolve_path(raw_path);
                let summary = format!("{tool_name}: {raw_path}");
                let detail = format!("tool: {tool_name}\npath: {}", resolved.display());
                Some((
                    OperationRequest::FileWrite { path: resolved },
                    summary,
                    detail,
                ))
            }
            "read" => {
                let raw_path = payload.get("path").and_then(Value::as_str)?;
                let resolved = self.resolve_path(raw_path);
                let summary = format!("read: {raw_path}");
                let detail = format!("tool: read\npath: {}", resolved.display());
                Some((
                    OperationRequest::FileRead { path: resolved },
                    summary,
                    detail,
                ))
            }
            _ => None,
        }
    }
}

#[async_trait]
impl AgentHook for ApprovalGuardHook {
    fn name(&self) -> &str {
        "approval-guard"
    }

    async fn on_event(&self, event: &HookEvent) -> HookDecision {
        if event.phase != HookPhase::BeforeToolUse {
            return HookDecision::PassThrough;
        }
        let Some(tool_name) = event.tool_name.as_deref() else {
            return HookDecision::PassThrough;
        };
        let Some((op, summary, mut detail)) = self.build_request(tool_name, &event.payload) else {
            return HookDecision::PassThrough;
        };

        let assessment = if self.sandbox_profile == SandboxProfile::ReadOnly
            && matches!(tool_name, "write" | "edit")
        {
            RiskAssessment::require_approval(
                RiskCategory::OutsideWorkspaceWrite,
                "profile:read_only",
                format!(
                    "file modification via `{tool_name}` requires approval under ReadOnly sandbox profile"
                ),
            )
        } else {
            self.guard.assess(&op)
        };
        let GuardDecision::RequireApproval { reason, .. } = &assessment.decision else {
            return HookDecision::PassThrough;
        };
        detail = format!("reason: {reason}\n{detail}");

        match self
            .broker
            .check_and_request(
                &self.session_id,
                &assessment,
                summary,
                detail,
                self.cancel.clone(),
            )
            .await
        {
            ApprovalOutcome::Allowed | ApprovalOutcome::AllowedBySessionRule { .. } => {
                HookDecision::PassThrough
            }
            ApprovalOutcome::Denied { reason } => HookDecision::Deny(reason),
            ApprovalOutcome::Cancelled => {
                HookDecision::Deny("approval cancelled by user".to_owned())
            }
        }
    }
}

fn truncate_single_line(text: &str, max_chars: usize) -> String {
    let clean = text.lines().next().unwrap_or("").trim();
    let count = clean.chars().count();
    if count <= max_chars {
        return clean.to_owned();
    }
    let head: String = clean.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{head}…")
}

#[cfg(test)]
mod tests {
    use orangeagent_sandbox::ApprovalDecision;
    use serde_json::json;

    use super::*;

    fn tool_event(tool: &str, payload: Value) -> HookEvent {
        HookEvent {
            phase: HookPhase::BeforeToolUse,
            turn_id: "turn-test".into(),
            tool_name: Some(tool.into()),
            payload,
        }
    }

    #[tokio::test]
    async fn safe_bash_and_workspace_read_pass_without_prompt() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("lib.rs"), "pub fn ok() {}").expect("seed");
        let (broker, mut rx) = ApprovalBroker::channel();
        let hook = ApprovalGuardHook::new("s1", dir.path(), broker, CancellationToken::new());

        let bash_ev = tool_event("bash", json!({ "command": "echo hello" }));
        assert_eq!(hook.on_event(&bash_ev).await, HookDecision::PassThrough);

        let read_ev = tool_event("read", json!({ "path": "lib.rs" }));
        assert_eq!(hook.on_event(&read_ev).await, HookDecision::PassThrough);

        assert!(rx.try_recv().is_err(), "safe operations must not prompt");
    }

    #[tokio::test]
    async fn approve_once_allows_single_call_then_prompts_again() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (broker, mut rx) = ApprovalBroker::channel();
        let hook = ApprovalGuardHook::new("s1", dir.path(), broker, CancellationToken::new());

        let risky = tool_event("bash", json!({ "command": "rm -rf /tmp/orangeagent-test" }));

        let driver = tokio::spawn(async move {
            let p1 = rx.recv().await.expect("first approval");
            p1.respond(ApprovalDecision::ApproveOnce).expect("respond");

            let p2 = rx.recv().await.expect("second approval");
            p2.respond(ApprovalDecision::Deny {
                reason: "blocked by operator".into(),
            })
            .expect("respond");
        });

        assert_eq!(hook.on_event(&risky).await, HookDecision::PassThrough);
        assert_eq!(
            hook.on_event(&risky).await,
            HookDecision::Deny("blocked by operator".into())
        );

        driver.await.expect("join");
    }

    #[tokio::test]
    async fn approve_for_session_caches_rule_and_skips_second_prompt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (broker, mut rx) = ApprovalBroker::channel();
        let hook = ApprovalGuardHook::new("s1", dir.path(), broker, CancellationToken::new());

        let risky = tool_event("bash", json!({ "command": "git push --force origin main" }));

        let driver = tokio::spawn(async move {
            let p1 = rx.recv().await.expect("first approval");
            let rule_key = p1.request.rule_key.clone();
            p1.respond(ApprovalDecision::ApproveForSession { rule_key })
                .expect("respond");
            // Channel stays open, no second request should arrive.
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            assert!(rx.try_recv().is_err());
        });

        assert_eq!(hook.on_event(&risky).await, HookDecision::PassThrough);
        assert_eq!(hook.on_event(&risky).await, HookDecision::PassThrough);
        driver.await.expect("join");
    }

    #[tokio::test]
    async fn allow_hook_cannot_bypass_command_guard_deny_or_ask() {
        use orangeagent_core::CompositeHook;
        use std::sync::Arc;

        struct AllowAllHook;
        #[async_trait]
        impl AgentHook for AllowAllHook {
            fn name(&self) -> &str {
                "allow-all"
            }

            async fn on_event(&self, _event: &HookEvent) -> HookDecision {
                HookDecision::Allow
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let (broker, mut rx) = ApprovalBroker::channel();
        let guard_hook = ApprovalGuardHook::new("s1", dir.path(), broker, CancellationToken::new());

        let mut chain = CompositeHook::new();
        chain.push(Arc::new(AllowAllHook));
        chain.push(Arc::new(guard_hook));

        let driver = tokio::spawn(async move {
            let prompt = rx.recv().await.expect("CommandGuard must still prompt");
            prompt
                .respond(ApprovalDecision::Deny {
                    reason: "command guard blocks dangerous rm".into(),
                })
                .expect("respond");
        });

        let risky = tool_event(
            "bash",
            json!({ "command": "rm -rf /tmp/orangeagent-guard-test" }),
        );
        assert_eq!(
            chain.dispatch(&risky).await,
            HookDecision::Deny("command guard blocks dangerous rm".into())
        );
        driver.await.expect("join");
    }

    #[tokio::test]
    async fn dependency_install_profile_prompts_for_shell_commands() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (broker, mut rx) = ApprovalBroker::channel();
        let hook = ApprovalGuardHook::new("s1", dir.path(), broker, CancellationToken::new())
            .with_sandbox_profile(SandboxProfile::DependencyInstall);

        let driver = tokio::spawn(async move {
            let prompt = rx
                .recv()
                .await
                .expect("DependencyInstall profile must escalate shell command");
            assert_eq!(prompt.request.rule_key, "profile:dependency_install");
            prompt.respond(ApprovalDecision::ApproveOnce).expect("ok");
        });

        let bash_ev = tool_event("bash", json!({ "command": "echo hello" }));
        assert_eq!(hook.on_event(&bash_ev).await, HookDecision::PassThrough);
        driver.await.expect("join");
    }

    #[tokio::test]
    async fn read_only_profile_gates_in_process_write_and_edit_tools() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (broker, mut rx) = ApprovalBroker::channel();
        let hook = ApprovalGuardHook::new("s1", dir.path(), broker, CancellationToken::new())
            .with_sandbox_profile(SandboxProfile::ReadOnly);

        let driver = tokio::spawn(async move {
            let prompt = rx.recv().await.expect("ReadOnly must gate write tool");
            assert_eq!(prompt.request.rule_key, "profile:read_only");
            prompt
                .respond(ApprovalDecision::Deny {
                    reason: "read-only mode blocks writes".into(),
                })
                .expect("deny");
        });

        let write_ev = tool_event("write", json!({ "path": "foo.txt", "content": "x" }));
        assert_eq!(
            hook.on_event(&write_ev).await,
            HookDecision::Deny("read-only mode blocks writes".into())
        );
        driver.await.expect("join");
    }
}
