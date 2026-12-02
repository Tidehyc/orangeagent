use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::guard::{GuardDecision, RiskAssessment, RiskCategory};

/// Unique monotonic identifier assigned to each approval prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApprovalId(pub u64);

/// Event sent to TUI / Gateway / headless policy consumers when a high-risk action pauses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub id: ApprovalId,
    pub session_id: String,
    pub category: RiskCategory,
    pub rule_key: String,
    pub summary: String,
    pub detail: String,
}

/// Three-state decision returned by the user or policy frontend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "choice", rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Allow only this single execution.
    ApproveOnce,
    /// Allow this execution and cache `rule_key` for the remainder of the session.
    ApproveForSession { rule_key: String },
    /// Deny execution and surface `reason` to the model as tool feedback.
    Deny { reason: String },
}

/// Resolved execution outcome returned to the calling tool/sandbox wrapper.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ApprovalOutcome {
    Allowed,
    AllowedBySessionRule { rule_key: String },
    Denied { reason: String },
    Cancelled,
}

impl ApprovalOutcome {
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allowed | Self::AllowedBySessionRule { .. })
    }
}

/// In-flight approval item holding the request metadata and one-shot reply channel.
#[derive(Debug)]
pub struct PendingApproval {
    pub request: ApprovalRequest,
    responder: oneshot::Sender<ApprovalDecision>,
}

impl PendingApproval {
    /// Create a [`PendingApproval`] paired with its one-shot decision receiver.
    pub fn channel(request: ApprovalRequest) -> (Self, oneshot::Receiver<ApprovalDecision>) {
        let (tx, rx) = oneshot::channel();
        (
            Self {
                request,
                responder: tx,
            },
            rx,
        )
    }

    pub fn respond(self, decision: ApprovalDecision) -> Result<(), ApprovalDecision> {
        self.responder.send(decision)
    }
}

/// Asynchronous three-state approval coordinator with per-session in-memory whitelisting.
#[derive(Clone)]
pub struct ApprovalBroker {
    next_id: Arc<AtomicU64>,
    session_rules: Arc<Mutex<HashMap<String, BTreeSet<String>>>>,
    sender: Option<mpsc::UnboundedSender<PendingApproval>>,
    auto_deny_reason: String,
}

impl ApprovalBroker {
    /// Interactive approval broker wired to an async UI/gateway consumer channel.
    pub fn channel() -> (Self, mpsc::UnboundedReceiver<PendingApproval>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let broker = Self {
            next_id: Arc::new(AtomicU64::new(1)),
            session_rules: Arc::new(Mutex::new(HashMap::new())),
            sender: Some(tx),
            auto_deny_reason: "approval channel closed".to_owned(),
        };
        (broker, rx)
    }

    /// Fail-closed headless broker that automatically rejects any operation requiring approval.
    pub fn auto_deny(reason: impl Into<String>) -> Self {
        Self {
            next_id: Arc::new(AtomicU64::new(1)),
            session_rules: Arc::new(Mutex::new(HashMap::new())),
            sender: None,
            auto_deny_reason: reason.into(),
        }
    }

    /// Evaluate `assessment`:
    /// - returns `Allowed` immediately when safe;
    /// - returns `AllowedBySessionRule` if `session_id` already approved `rule_key`;
    /// - otherwise dispatches [`PendingApproval`] and awaits the user/cancellation.
    pub async fn check_and_request(
        &self,
        session_id: &str,
        assessment: &RiskAssessment,
        summary: impl Into<String>,
        detail: impl Into<String>,
        cancel: CancellationToken,
    ) -> ApprovalOutcome {
        let GuardDecision::RequireApproval {
            category,
            reason: _,
            rule_key,
        } = &assessment.decision
        else {
            return ApprovalOutcome::Allowed;
        };

        if self.has_session_rule(session_id, rule_key) {
            return ApprovalOutcome::AllowedBySessionRule {
                rule_key: rule_key.clone(),
            };
        }

        if cancel.is_cancelled() {
            return ApprovalOutcome::Cancelled;
        }

        let Some(tx) = &self.sender else {
            return ApprovalOutcome::Denied {
                reason: self.auto_deny_reason.clone(),
            };
        };

        let request = ApprovalRequest {
            id: ApprovalId(self.next_id.fetch_add(1, Ordering::Relaxed)),
            session_id: session_id.to_owned(),
            category: *category,
            rule_key: rule_key.clone(),
            summary: summary.into(),
            detail: detail.into(),
        };

        let (resp_tx, resp_rx) = oneshot::channel();
        if tx
            .send(PendingApproval {
                request,
                responder: resp_tx,
            })
            .is_err()
        {
            return ApprovalOutcome::Denied {
                reason: self.auto_deny_reason.clone(),
            };
        }

        tokio::select! {
            biased;
            () = cancel.cancelled() => ApprovalOutcome::Cancelled,
            res = resp_rx => match res {
                Ok(ApprovalDecision::ApproveOnce) => ApprovalOutcome::Allowed,
                Ok(ApprovalDecision::ApproveForSession { rule_key: approved_rule }) => {
                    let stored = if approved_rule.is_empty() {
                        rule_key.clone()
                    } else {
                        approved_rule
                    };
                    self.insert_session_rule(session_id, stored);
                    ApprovalOutcome::Allowed
                }
                Ok(ApprovalDecision::Deny { reason }) => ApprovalOutcome::Denied { reason },
                Err(_) => ApprovalOutcome::Denied {
                    reason: self.auto_deny_reason.clone(),
                },
            }
        }
    }

    pub fn session_whitelist(&self, session_id: &str) -> Vec<String> {
        let guard = self
            .session_rules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(session_id)
            .map_or_default(|set| set.iter().cloned().collect())
    }

    pub fn clear_session(&self, session_id: &str) {
        let mut guard = self
            .session_rules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(session_id);
    }

    fn has_session_rule(&self, session_id: &str, rule_key: &str) -> bool {
        let guard = self
            .session_rules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .get(session_id)
            .is_some_and(|rules| rules.contains(rule_key))
    }

    fn insert_session_rule(&self, session_id: &str, rule_key: String) {
        let mut guard = self
            .session_rules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entry(session_id.to_owned())
            .or_default()
            .insert(rule_key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn approve_once_allows_single_call_and_prompts_again() {
        let (broker, mut rx) = ApprovalBroker::channel();
        let assessment = RiskAssessment::require_approval(
            RiskCategory::DestructiveCommand,
            "cmd:rm_rf",
            "recursive delete",
        );

        let responder = tokio::spawn(async move {
            let p1 = rx.recv().await.expect("first approval");
            assert_eq!(p1.request.rule_key, "cmd:rm_rf");
            p1.respond(ApprovalDecision::ApproveOnce).expect("send");

            let p2 = rx.recv().await.expect("second approval");
            p2.respond(ApprovalDecision::Deny {
                reason: "stop deleting".to_owned(),
            })
            .expect("send");
        });

        let out1 = broker
            .check_and_request(
                "s1",
                &assessment,
                "rm",
                "rm -rf build",
                CancellationToken::new(),
            )
            .await;
        assert_eq!(out1, ApprovalOutcome::Allowed);
        assert_eq!(broker.session_whitelist("s1"), Vec::<String>::new());

        let out2 = broker
            .check_and_request(
                "s1",
                &assessment,
                "rm",
                "rm -rf src",
                CancellationToken::new(),
            )
            .await;
        assert_eq!(
            out2,
            ApprovalOutcome::Denied {
                reason: "stop deleting".to_owned(),
            }
        );
        responder.await.expect("join");
    }

    #[tokio::test]
    async fn approve_for_session_caches_per_session_rule_without_leaking_across_sessions() {
        let (broker, mut rx) = ApprovalBroker::channel();
        let assessment = RiskAssessment::require_approval(
            RiskCategory::NetworkEscalation,
            "profile:dependency_install",
            "cargo fetch",
        );

        let responder = tokio::spawn(async move {
            let p1 = rx.recv().await.expect("s1 prompt");
            p1.respond(ApprovalDecision::ApproveForSession {
                rule_key: "profile:dependency_install".to_owned(),
            })
            .expect("send");

            // Session s2 must still prompt because session whitelists are isolated.
            let p2 = rx.recv().await.expect("s2 prompt");
            assert_eq!(p2.request.session_id, "s2");
            p2.respond(ApprovalDecision::Deny {
                reason: "s2 offline only".to_owned(),
            })
            .expect("send");
        });

        assert_eq!(
            broker
                .check_and_request(
                    "s1",
                    &assessment,
                    "fetch",
                    "cargo fetch",
                    CancellationToken::new()
                )
                .await,
            ApprovalOutcome::Allowed
        );
        assert_eq!(
            broker
                .check_and_request(
                    "s1",
                    &assessment,
                    "fetch",
                    "npm install",
                    CancellationToken::new()
                )
                .await,
            ApprovalOutcome::AllowedBySessionRule {
                rule_key: "profile:dependency_install".to_owned(),
            }
        );
        assert_eq!(
            broker.session_whitelist("s1"),
            vec!["profile:dependency_install".to_owned()]
        );

        let s2_out = broker
            .check_and_request(
                "s2",
                &assessment,
                "fetch",
                "cargo fetch",
                CancellationToken::new(),
            )
            .await;
        assert_eq!(
            s2_out,
            ApprovalOutcome::Denied {
                reason: "s2 offline only".to_owned(),
            }
        );
        responder.await.expect("join");
    }

    #[tokio::test]
    async fn deny_and_dropped_channel_fail_closed_with_reason() {
        let broker = ApprovalBroker::auto_deny("headless fail-closed");
        let assessment = RiskAssessment::require_approval(
            RiskCategory::CredentialPathAccess,
            "cred:.ssh",
            "ssh key",
        );
        let out = broker
            .check_and_request(
                "s1",
                &assessment,
                "cat",
                "cat ~/.ssh/id_rsa",
                CancellationToken::new(),
            )
            .await;
        assert_eq!(
            out,
            ApprovalOutcome::Denied {
                reason: "headless fail-closed".to_owned(),
            }
        );

        let (chan_broker, rx) = ApprovalBroker::channel();
        drop(rx);
        let dropped_out = chan_broker
            .check_and_request(
                "s1",
                &assessment,
                "cat",
                "cat ~/.ssh/id_rsa",
                CancellationToken::new(),
            )
            .await;
        assert!(!dropped_out.is_allowed());
    }

    #[tokio::test]
    async fn cancellation_unblocks_suspended_approval_immediately() {
        let (broker, mut rx) = ApprovalBroker::channel();
        let assessment = RiskAssessment::require_approval(
            RiskCategory::GitForceOperation,
            "cmd:git_force_push",
            "git push --force",
        );
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();

        tokio::spawn(async move {
            let _held = rx.recv().await.expect("receive pending");
            cancel_trigger.cancel();
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        });

        let out = broker
            .check_and_request("s1", &assessment, "git", "git push --force", cancel)
            .await;
        assert_eq!(out, ApprovalOutcome::Cancelled);
    }
}
