use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, Tool, ToolContext, ToolOutput};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

/// Unique monotonic identifier assigned to each [`AskUserRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AskUserId(pub u64);

/// Selectable choice presented inside an [`AskUserRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionOption {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl QuestionOption {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            description: None,
        }
    }

    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// Structured clarification question dispatched by [`AskUserTool`] to the frontend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserRequest {
    pub id: AskUserId,
    pub turn_id: String,
    pub call_id: String,
    pub question: String,
    #[serde(default)]
    pub options: Vec<QuestionOption>,
    #[serde(default)]
    pub multi_select: bool,
    #[serde(default = "default_true")]
    pub allow_custom_input: bool,
}

fn default_true() -> bool {
    true
}

/// Structured answer returned by the frontend (TUI / Gateway) for an [`AskUserRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserAnswer {
    #[serde(default)]
    pub selected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_text: Option<String>,
    #[serde(default)]
    pub cancelled: bool,
}

impl AskUserAnswer {
    pub fn single(label: impl Into<String>) -> Self {
        Self {
            selected: vec![label.into()],
            custom_text: None,
            cancelled: false,
        }
    }

    pub fn multi(labels: Vec<String>) -> Self {
        Self {
            selected: labels,
            custom_text: None,
            cancelled: false,
        }
    }

    pub fn custom(text: impl Into<String>) -> Self {
        Self {
            selected: Vec::new(),
            custom_text: Some(text.into()),
            cancelled: false,
        }
    }

    pub fn cancelled() -> Self {
        Self {
            selected: Vec::new(),
            custom_text: None,
            cancelled: true,
        }
    }
}

/// Pending question item paired with a one-shot reply channel.
#[derive(Debug)]
pub struct PendingQuestion {
    pub request: AskUserRequest,
    responder: oneshot::Sender<AskUserAnswer>,
}

impl PendingQuestion {
    /// Create a [`PendingQuestion`] paired with its one-shot answer receiver.
    pub fn channel(request: AskUserRequest) -> (Self, oneshot::Receiver<AskUserAnswer>) {
        let (tx, rx) = oneshot::channel();
        (
            Self {
                request,
                responder: tx,
            },
            rx,
        )
    }

    pub fn respond(self, answer: AskUserAnswer) -> Result<(), AskUserAnswer> {
        self.responder.send(answer)
    }
}

/// Outcome returned by [`AskUserBroker::ask`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AskUserOutcome {
    Answered(AskUserAnswer),
    Unavailable { reason: String },
    Cancelled,
}

/// Asynchronous coordinator suspending [`AskUserTool`] until the user responds or cancels.
#[derive(Clone)]
pub struct AskUserBroker {
    next_id: Arc<AtomicU64>,
    sender: Option<mpsc::UnboundedSender<PendingQuestion>>,
    unavailable_reason: String,
}

impl AskUserBroker {
    /// Interactive question broker wired to an async TUI/Gateway consumer channel.
    pub fn channel() -> (Self, mpsc::UnboundedReceiver<PendingQuestion>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let broker = Self {
            next_id: Arc::new(AtomicU64::new(1)),
            sender: Some(tx),
            unavailable_reason: "question channel closed".to_owned(),
        };
        (broker, rx)
    }

    /// Headless/non-interactive broker that fails immediately instead of blocking forever.
    pub fn non_interactive(reason: impl Into<String>) -> Self {
        Self {
            next_id: Arc::new(AtomicU64::new(1)),
            sender: None,
            unavailable_reason: reason.into(),
        }
    }

    /// Assign a monotonic [`AskUserId`], forward the question, and wait for a response or cancel.
    pub async fn ask(&self, mut req: AskUserRequest, cancel: CancellationToken) -> AskUserOutcome {
        if cancel.is_cancelled() {
            return AskUserOutcome::Cancelled;
        }

        let Some(tx) = &self.sender else {
            return AskUserOutcome::Unavailable {
                reason: self.unavailable_reason.clone(),
            };
        };

        req.id = AskUserId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let (resp_tx, resp_rx) = oneshot::channel();
        if tx
            .send(PendingQuestion {
                request: req,
                responder: resp_tx,
            })
            .is_err()
        {
            return AskUserOutcome::Unavailable {
                reason: self.unavailable_reason.clone(),
            };
        }

        tokio::select! {
            biased;
            () = cancel.cancelled() => AskUserOutcome::Cancelled,
            res = resp_rx => match res {
                Ok(answer) => AskUserOutcome::Answered(answer),
                Err(_) => AskUserOutcome::Unavailable {
                    reason: self.unavailable_reason.clone(),
                },
            }
        }
    }
}

/// Interactive clarification tool (`ConcurrencyMode::ExclusiveSequential`).
///
/// Suspends the active turn to ask the user a structured single-select, multi-select,
/// or free-text question before continuing.
pub struct AskUserTool {
    broker: AskUserBroker,
}

impl AskUserTool {
    pub fn new(broker: AskUserBroker) -> Self {
        Self { broker }
    }
}

#[derive(Debug, Deserialize)]
struct AskUserArgs {
    question: String,
    #[serde(default)]
    options: Vec<RawQuestionOption>,
    #[serde(default)]
    multi_select: bool,
    #[serde(default = "default_true")]
    allow_custom_input: bool,
}

#[derive(Debug, Deserialize)]
struct RawQuestionOption {
    label: String,
    #[serde(default)]
    description: Option<String>,
}

#[async_trait]
impl Tool for AskUserTool {
    fn name(&self) -> &str {
        "ask_user"
    }

    fn description(&self) -> &str {
        "Pause and ask the user a structured clarification question (single-select, multi-select, or free-text)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Clear, concise question presented to the user."
                },
                "options": {
                    "type": "array",
                    "description": "Optional selectable choices shown to the user.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {
                                "type": "string",
                                "description": "Short selectable option label."
                            },
                            "description": {
                                "type": "string",
                                "description": "Optional rationale or trade-off hint."
                            }
                        },
                        "required": ["label"]
                    }
                },
                "multi_select": {
                    "type": "boolean",
                    "description": "Allow selecting multiple options simultaneously (default: false)."
                },
                "allow_custom_input": {
                    "type": "boolean",
                    "description": "Allow the user to type a custom free-text response (default: true)."
                }
            },
            "required": ["question"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        let parsed: AskUserArgs = match serde_json::from_value(args) {
            Ok(args) => args,
            Err(err) => {
                return ToolOutput::error(format!("invalid arguments for `ask_user`: {err}"));
            }
        };

        let question = parsed.question.trim().to_owned();
        if question.is_empty() {
            return ToolOutput::error("`ask_user` requires a non-empty `question`.");
        }

        let mut options = Vec::with_capacity(parsed.options.len());
        for opt in parsed.options {
            let label = opt.label.trim().to_owned();
            if label.is_empty() {
                return ToolOutput::error(
                    "each option in `ask_user` must have a non-empty `label`.",
                );
            }
            let description = opt
                .description
                .map(|d| d.trim().to_owned())
                .filter(|d| !d.is_empty());
            options.push(QuestionOption { label, description });
        }

        if options.is_empty() && !parsed.allow_custom_input {
            return ToolOutput::error(
                "`ask_user` requires either at least one option or `allow_custom_input: true`.",
            );
        }

        let request = AskUserRequest {
            id: AskUserId(0),
            turn_id: ctx.turn_id.clone(),
            call_id: ctx.call_id.clone(),
            question: question.clone(),
            options,
            multi_select: parsed.multi_select,
            allow_custom_input: parsed.allow_custom_input,
        };

        match self.broker.ask(request, ctx.cancel.clone()).await {
            AskUserOutcome::Answered(answer) => {
                if answer.cancelled {
                    ToolOutput::error("User dismissed the question without answering.")
                } else {
                    let payload = json!({
                        "question": question,
                        "selected": answer.selected,
                        "custom_text": answer.custom_text,
                    });
                    ToolOutput::ok(
                        serde_json::to_string_pretty(&payload)
                            .unwrap_or_else(|_| payload.to_string()),
                    )
                }
            }
            AskUserOutcome::Unavailable { reason } => ToolOutput::error(format!(
                "ask_user unavailable in non-interactive mode: {reason}. Proceed with a documented assumption or ask in your final response."
            )),
            AskUserOutcome::Cancelled => {
                ToolOutput::error("ask_user cancelled because the turn was interrupted.")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx(cancel: CancellationToken) -> ToolContext {
        ToolContext {
            turn_id: "turn-1".to_owned(),
            call_id: "call-1".to_owned(),
            cancel,
        }
    }

    #[tokio::test]
    async fn single_select_and_multi_select_roundtrip() {
        let (broker, mut rx) = AskUserBroker::channel();
        let tool = AskUserTool::new(broker);

        let responder = tokio::spawn(async move {
            let p1 = rx.recv().await.expect("single question");
            assert_eq!(p1.request.id, AskUserId(1));
            assert!(!p1.request.multi_select);
            p1.respond(AskUserAnswer::single("SQLite"))
                .expect("send single");

            let p2 = rx.recv().await.expect("multi question");
            assert_eq!(p2.request.id, AskUserId(2));
            assert!(p2.request.multi_select);
            p2.respond(AskUserAnswer::multi(vec![
                "unit".to_owned(),
                "integration".to_owned(),
            ]))
            .expect("send multi");
        });

        let out1 = tool
            .execute(
                json!({
                    "question": "Which storage backend?",
                    "options": [
                        { "label": "SQLite", "description": "Embedded WAL DB" },
                        { "label": "JSONL" }
                    ]
                }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(!out1.is_error);
        let parsed1: Value = serde_json::from_str(&out1.content).expect("json 1");
        assert_eq!(parsed1["selected"], json!(["SQLite"]));

        let out2 = tool
            .execute(
                json!({
                    "question": "Which test suites should run?",
                    "multi_select": true,
                    "options": [
                        { "label": "unit" },
                        { "label": "integration" },
                        { "label": "bench" }
                    ]
                }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(!out2.is_error);
        let parsed2: Value = serde_json::from_str(&out2.content).expect("json 2");
        assert_eq!(parsed2["selected"], json!(["unit", "integration"]));

        responder.await.expect("join");
    }

    #[tokio::test]
    async fn custom_free_text_and_dismissed_answer_handling() {
        let (broker, mut rx) = AskUserBroker::channel();
        let tool = AskUserTool::new(broker);

        let responder = tokio::spawn(async move {
            let p1 = rx.recv().await.expect("custom");
            p1.respond(AskUserAnswer::custom("Use OAuth2 PKCE"))
                .expect("send custom");

            let p2 = rx.recv().await.expect("dismissed");
            p2.respond(AskUserAnswer::cancelled()).expect("send cancel");
        });

        let out1 = tool
            .execute(
                json!({ "question": "Preferred auth flow?" }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(!out1.is_error);
        let parsed1: Value = serde_json::from_str(&out1.content).expect("json");
        assert_eq!(parsed1["custom_text"], json!("Use OAuth2 PKCE"));

        let out2 = tool
            .execute(
                json!({ "question": "Confirm migration?" }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(out2.is_error);
        assert!(out2.content.contains("dismissed"));

        responder.await.expect("join");
    }

    #[tokio::test]
    async fn non_interactive_broker_returns_structured_error_without_hanging() {
        let tool = AskUserTool::new(AskUserBroker::non_interactive("headless run"));
        let out = tool
            .execute(
                json!({ "question": "Proceed?" }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("non-interactive"));
        assert!(out.content.contains("headless run"));
    }

    #[tokio::test]
    async fn cancellation_unblocks_waiting_question_immediately() {
        let (broker, mut rx) = AskUserBroker::channel();
        let tool = AskUserTool::new(broker);
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();

        tokio::spawn(async move {
            let _held = rx.recv().await.expect("receive pending question");
            cancel_trigger.cancel();
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        });

        let out = tool
            .execute(json!({ "question": "Choose a path" }), &test_ctx(cancel))
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("cancelled"));
    }

    #[tokio::test]
    async fn validation_rejects_empty_question_and_unanswerable_schema() {
        let tool = AskUserTool::new(AskUserBroker::non_interactive("unused"));
        let empty_q = tool
            .execute(
                json!({ "question": "   " }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(empty_q.is_error);

        let no_opts_no_custom = tool
            .execute(
                json!({
                    "question": "Pick one",
                    "options": [],
                    "allow_custom_input": false
                }),
                &test_ctx(CancellationToken::new()),
            )
            .await;
        assert!(no_opts_no_custom.is_error);
    }
}
