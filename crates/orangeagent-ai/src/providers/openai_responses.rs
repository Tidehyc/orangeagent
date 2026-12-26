use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::cache::strip_system_prompt_boundary;
use crate::error::AiError;
use crate::providers::openai_chat::SseLineDecoder;
use crate::providers::{EventStream, LlmProvider, parse_retry_after_ms};
use crate::types::{
    ContentBlock, FinishReason, Message, ProviderFamily, ProviderRequest, Role, StreamEvent,
    TokenUsage, sanitize_for_provider,
};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Configuration for [`OpenAiResponsesProvider`].
#[derive(Debug, Clone)]
pub struct OpenAiResponsesConfig {
    pub api_key: String,
    pub base_url: String,
    pub request_timeout: Duration,
    /// Optional stable key for OpenAI prompt cache routing.
    pub prompt_cache_key: Option<String>,
    /// Optional reasoning effort (`"low"`, `"medium"`, `"high"`).
    pub reasoning_effort: Option<String>,
}

impl OpenAiResponsesConfig {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            request_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            prompt_cache_key: None,
            reasoning_effort: None,
        }
    }

    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    #[must_use]
    pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(key.into());
        self
    }

    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    pub fn endpoint_url(&self) -> String {
        format!("{}/responses", self.base_url.trim_end_matches('/'))
    }
}

/// Native OpenAI `/responses` SSE provider supporting `encrypted_content` and `prompt_cache_key`.
#[derive(Debug, Clone)]
pub struct OpenAiResponsesProvider {
    config: OpenAiResponsesConfig,
    client: reqwest::Client,
}

impl OpenAiResponsesProvider {
    pub fn new(config: OpenAiResponsesConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(config.request_timeout)
            .build()
            .unwrap_or_default();
        Self { config, client }
    }
}

#[async_trait]
impl LlmProvider for OpenAiResponsesProvider {
    fn family(&self) -> ProviderFamily {
        ProviderFamily::OpenAiResponses
    }

    async fn stream(
        &self,
        req: ProviderRequest,
        cancel: CancellationToken,
    ) -> Result<EventStream, AiError> {
        let body = build_request_body(&req, &self.config);
        let headers = build_headers(&self.config)?;

        let send_fut = self
            .client
            .post(self.config.endpoint_url())
            .headers(headers)
            .json(&body)
            .send();

        let response = tokio::select! {
            () = cancel.cancelled() => return Err(AiError::Cancelled),
            res = send_fut => res.map_err(|e| AiError::Network(e.to_string()))?,
        };

        let status = response.status();
        if !status.is_success() {
            let retry_after_ms = parse_retry_after_ms(response.headers());
            let err_body = response.text().await.unwrap_or_default();
            return Err(classify_http_error(
                status.as_u16(),
                &err_body,
                retry_after_ms,
            ));
        }

        let byte_stream = Box::pin(response.bytes_stream());
        Ok(build_sse_event_stream(byte_stream, cancel))
    }
}

fn build_headers(config: &OpenAiResponsesConfig) -> Result<HeaderMap, AiError> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let auth = HeaderValue::from_str(&format!("Bearer {}", config.api_key))
        .map_err(|e| AiError::Authentication(format!("invalid API key header: {e}")))?;
    headers.insert(AUTHORIZATION, auth);
    Ok(headers)
}

fn classify_http_error(status: u16, body: &str, retry_after_ms: Option<u64>) -> AiError {
    let lower = body.to_ascii_lowercase();
    if status == 429 {
        return AiError::RateLimited {
            retry_after_ms,
            message: body.to_string(),
        };
    }
    if status == 401 || status == 403 {
        return AiError::Authentication(body.to_string());
    }
    if status == 400
        && (lower.contains("context_length_exceeded")
            || lower.contains("maximum context length")
            || lower.contains("too many tokens"))
    {
        return AiError::ContextOverflow {
            message: body.to_string(),
        };
    }
    if status == 400 || status == 404 || status == 422 {
        return AiError::InvalidRequest(body.to_string());
    }
    AiError::Http {
        status,
        message: body.to_string(),
        retry_after_ms,
    }
}

/// Convert a normalized [`ProviderRequest`] into an OpenAI `/responses` JSON payload.
pub fn build_request_body(req: &ProviderRequest, config: &OpenAiResponsesConfig) -> Value {
    let sanitized = sanitize_for_provider(&req.messages, ProviderFamily::OpenAiResponses);
    let mut system_parts = Vec::new();
    if let Some(sys) = &req.system {
        let clean = strip_system_prompt_boundary(sys);
        if !clean.is_empty() {
            system_parts.push(clean.into_owned());
        }
    }

    let mut input = Vec::new();
    for msg in &sanitized {
        match msg.role {
            Role::System => {
                let text = msg.text_content();
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            Role::User => push_user_input(msg, &mut input),
            Role::Assistant => push_assistant_input(msg, &mut input),
            Role::Tool => push_tool_input(msg, &mut input),
        }
    }

    let mut body = json!({
        "model": req.model,
        "input": input,
        "stream": true,
        "store": false,
    });

    if !system_parts.is_empty() {
        body["instructions"] = json!(system_parts.join("\n\n"));
    }
    if let Some(max_tokens) = req.max_tokens {
        body["max_output_tokens"] = json!(max_tokens);
    }
    if let Some(temp) = req.temperature
        && config.reasoning_effort.is_none()
    {
        body["temperature"] = json!(temp);
    }
    if let Some(cache_key) = &config.prompt_cache_key
        && !cache_key.is_empty()
    {
        body["prompt_cache_key"] = json!(cache_key);
    }
    if let Some(effort) = &config.reasoning_effort {
        body["reasoning"] = json!({
            "effort": effort,
            "summary": "auto",
        });
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();
        body["tools"] = Value::Array(tools);
    }

    body
}

fn push_user_input(msg: &Message, out: &mut Vec<Value>) {
    let content: Vec<Value> = msg
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } if !text.is_empty() => Some(json!({
                "type": "input_text",
                "text": text,
            })),
            _ => None,
        })
        .collect();
    if !content.is_empty() {
        out.push(json!({
            "type": "message",
            "role": "user",
            "content": content,
        }));
    }
}

fn push_assistant_input(msg: &Message, out: &mut Vec<Value>) {
    let mut text_parts = Vec::new();
    for block in &msg.content {
        match block {
            ContentBlock::Thinking {
                text, signature, ..
            } => {
                flush_assistant_text(&mut text_parts, out);
                if let Some(sig) = signature {
                    let item = json!({
                        "type": "reasoning",
                        "summary": if text.is_empty() {
                            json!([])
                        } else {
                            json!([{ "type": "summary_text", "text": text }])
                        },
                        "encrypted_content": sig,
                    });
                    out.push(item);
                }
            }
            ContentBlock::Text { text } if !text.is_empty() => {
                text_parts.push(json!({
                    "type": "output_text",
                    "text": text,
                }));
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } => {
                flush_assistant_text(&mut text_parts, out);
                out.push(json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": name,
                    "arguments": arguments.to_string(),
                }));
            }
            _ => {}
        }
    }
    flush_assistant_text(&mut text_parts, out);
}

fn flush_assistant_text(parts: &mut Vec<Value>, out: &mut Vec<Value>) {
    if !parts.is_empty() {
        out.push(json!({
            "type": "message",
            "role": "assistant",
            "content": std::mem::take(parts),
        }));
    }
}

fn push_tool_input(msg: &Message, out: &mut Vec<Value>) {
    for block in &msg.content {
        if let ContentBlock::ToolResult {
            tool_call_id,
            content,
            ..
        } = block
        {
            out.push(json!({
                "type": "function_call_output",
                "call_id": tool_call_id,
                "output": content,
            }));
        }
    }
}

/// Stateful SSE parser for OpenAI `/responses` streaming events.
#[derive(Debug, Default)]
pub struct OpenAiResponsesSseParser {
    current_event: Option<String>,
    data_lines: Vec<String>,
    item_to_index: HashMap<String, usize>,
    next_tool_index: usize,
    saw_tool_call: bool,
    done_emitted: bool,
}

impl OpenAiResponsesSseParser {
    /// Feed one decoded SSE line (without trailing `\n`).
    pub fn push_line(&mut self, line: &str) -> Result<Vec<StreamEvent>, AiError> {
        if line.is_empty() {
            return self.flush_frame();
        }
        if line.starts_with(':') {
            return Ok(Vec::new());
        }
        if let Some(ev) = line.strip_prefix("event:") {
            self.current_event = Some(ev.trim().to_string());
            return Ok(Vec::new());
        }
        if let Some(data) = line.strip_prefix("data:") {
            self.data_lines.push(data.trim_start().to_string());
        }
        Ok(Vec::new())
    }

    /// Flush any buffered SSE frame when the stream ends without a trailing blank line.
    pub fn flush(&mut self) -> Result<Vec<StreamEvent>, AiError> {
        self.flush_frame()
    }

    fn flush_frame(&mut self) -> Result<Vec<StreamEvent>, AiError> {
        let event_name = self.current_event.take();
        if self.data_lines.is_empty() {
            return Ok(Vec::new());
        }
        let payload = self.data_lines.join("\n");
        self.data_lines.clear();

        if payload == "[DONE]" {
            return Ok(Vec::new());
        }

        let value: Value = serde_json::from_str(&payload)
            .map_err(|e| AiError::Protocol(format!("invalid responses SSE JSON: {e}")))?;

        let ty = value
            .get("type")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .or(event_name)
            .unwrap_or_default();

        self.handle_event(&ty, &value)
    }

    fn handle_event(&mut self, ty: &str, value: &Value) -> Result<Vec<StreamEvent>, AiError> {
        let mut events = Vec::new();
        match ty {
            "response.output_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    events.push(StreamEvent::TextDelta {
                        text: delta.to_string(),
                    });
                }
            }
            "response.reasoning_summary_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    events.push(StreamEvent::ThinkingDelta {
                        text: delta.to_string(),
                    });
                }
            }
            "response.output_item.added" => self.handle_item_added(value, &mut events),
            "response.function_call_arguments.delta" => {
                self.handle_function_args_delta(value, &mut events);
            }
            "response.output_item.done" => Self::handle_item_done(value, &mut events),
            "response.completed" | "response.incomplete" => {
                self.handle_terminal_response(ty, value, &mut events);
            }
            "response.failed" | "error" => {
                let msg = value
                    .get("response")
                    .and_then(|r| r.get("error"))
                    .or_else(|| value.get("error"))
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("OpenAI Responses stream failed");
                return Err(AiError::Protocol(msg.to_string()));
            }
            _ => {}
        }
        Ok(events)
    }

    fn handle_item_added(&mut self, value: &Value, events: &mut Vec<StreamEvent>) {
        let Some(item) = value.get("item") else {
            return;
        };
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            return;
        }
        let raw_item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(raw_item_id)
            .to_string();
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        let key = if raw_item_id.is_empty() {
            call_id.as_str()
        } else {
            raw_item_id
        };
        let index = self.allocate_index(key);
        self.saw_tool_call = true;
        events.push(StreamEvent::ToolCallStart {
            index,
            id: call_id,
            name,
        });
    }

    fn handle_function_args_delta(&mut self, value: &Value, events: &mut Vec<StreamEvent>) {
        let item_id = value
            .get("item_id")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let delta = value
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if delta.is_empty() {
            return;
        }
        let index = if item_id.is_empty() {
            self.next_tool_index.saturating_sub(1)
        } else {
            self.allocate_index(item_id)
        };
        events.push(StreamEvent::ToolCallArgsDelta {
            index,
            json_fragment: delta.to_string(),
        });
    }

    fn handle_item_done(value: &Value, events: &mut Vec<StreamEvent>) {
        let Some(item) = value.get("item") else {
            return;
        };
        if item.get("type").and_then(Value::as_str) == Some("reasoning")
            && let Some(sig) = item.get("encrypted_content").and_then(Value::as_str)
            && !sig.is_empty()
        {
            events.push(StreamEvent::ThinkingSignature {
                signature: sig.to_string(),
            });
        }
    }

    fn handle_terminal_response(&mut self, ty: &str, value: &Value, events: &mut Vec<StreamEvent>) {
        let response = value.get("response").unwrap_or(value);
        if let Some(usage_val) = response.get("usage")
            && let Ok(usage) = serde_json::from_value::<ResponsesUsage>(usage_val.clone())
        {
            let cache_read = usage.input_tokens_details.map_or(0, |d| d.cached_tokens);
            let reasoning = usage
                .output_tokens_details
                .map_or(0, |d| d.reasoning_tokens);
            events.push(StreamEvent::Usage(TokenUsage {
                input_tokens: usage.input_tokens,
                output_tokens: usage.output_tokens,
                cache_read_tokens: cache_read,
                cache_write_tokens: 0,
                reasoning_tokens: reasoning,
            }));
        }

        if !self.done_emitted {
            self.done_emitted = true;
            let reason = if ty == "response.incomplete" {
                let incomplete_reason = response
                    .get("incomplete_details")
                    .and_then(|d| d.get("reason"))
                    .and_then(Value::as_str);
                match incomplete_reason {
                    Some("content_filter") => FinishReason::ContentFilter,
                    _ => FinishReason::Length,
                }
            } else if self.saw_tool_call {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            };
            events.push(StreamEvent::Done { reason });
        }
    }

    fn allocate_index(&mut self, item_id: &str) -> usize {
        if let Some(&idx) = self.item_to_index.get(item_id) {
            return idx;
        }
        let idx = self.next_tool_index;
        self.next_tool_index += 1;
        if !item_id.is_empty() {
            self.item_to_index.insert(item_id.to_string(), idx);
        }
        idx
    }
}

#[derive(Debug, Deserialize)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    input_tokens_details: Option<InputTokensDetails>,
    #[serde(default)]
    output_tokens_details: Option<OutputTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct InputTokensDetails {
    #[serde(default)]
    cached_tokens: u64,
}

#[derive(Debug, Deserialize)]
struct OutputTokensDetails {
    #[serde(default)]
    reasoning_tokens: u64,
}

fn build_sse_event_stream<S, B, E>(byte_stream: S, cancel: CancellationToken) -> EventStream
where
    S: futures::Stream<Item = Result<B, E>> + Send + Unpin + 'static,
    B: AsRef<[u8]> + Send + 'static,
    E: std::fmt::Display + Send + 'static,
{
    let state = (
        byte_stream,
        SseLineDecoder::default(),
        OpenAiResponsesSseParser::default(),
        VecDeque::<Result<StreamEvent, AiError>>::new(),
        cancel,
        false,
    );

    let stream = futures::stream::unfold(
        state,
        |(mut byte_stream, mut decoder, mut parser, mut pending, cancel, mut done)| async move {
            loop {
                if let Some(item) = pending.pop_front() {
                    return Some((item, (byte_stream, decoder, parser, pending, cancel, done)));
                }
                if done {
                    return None;
                }

                let next_chunk = tokio::select! {
                    () = cancel.cancelled() => {
                        return Some((
                            Err(AiError::Cancelled),
                            (byte_stream, decoder, parser, pending, cancel, true),
                        ));
                    }
                    chunk = byte_stream.next() => chunk,
                };

                match next_chunk {
                    Some(Ok(bytes)) => {
                        for line in decoder.push_bytes(bytes.as_ref()) {
                            match parser.push_line(&line) {
                                Ok(evs) => {
                                    for ev in evs {
                                        pending.push_back(Ok(ev));
                                    }
                                }
                                Err(err) => {
                                    pending.push_back(Err(err));
                                    done = true;
                                    break;
                                }
                            }
                        }
                    }
                    Some(Err(err)) => {
                        return Some((
                            Err(AiError::Network(err.to_string())),
                            (byte_stream, decoder, parser, pending, cancel, true),
                        ));
                    }
                    None => {
                        if let Some(rem) = decoder.flush_remaining() {
                            match parser.push_line(&rem) {
                                Ok(evs) => {
                                    for ev in evs {
                                        pending.push_back(Ok(ev));
                                    }
                                }
                                Err(err) => pending.push_back(Err(err)),
                            }
                        }
                        match parser.flush() {
                            Ok(evs) => {
                                for ev in evs {
                                    pending.push_back(Ok(ev));
                                }
                            }
                            Err(err) => pending.push_back(Err(err)),
                        }
                        done = true;
                    }
                }
            }
        },
    );

    Box::pin(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolDefinition;

    #[test]
    fn build_request_body_includes_encrypted_reasoning_and_cache_key() {
        let cfg = OpenAiResponsesConfig::new("sk-test")
            .with_prompt_cache_key("sess-42")
            .with_reasoning_effort("medium");

        let req = ProviderRequest {
            model: "o4-mini".to_string(),
            system: Some("Be concise.".to_string()),
            messages: vec![
                Message::user("hi"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Thinking {
                            text: "step 1".to_string(),
                            signature: Some("enc_sig_abc".to_string()),
                            provider: Some(ProviderFamily::OpenAiResponses),
                        },
                        ContentBlock::ToolCall {
                            id: "call_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "a.rs"}),
                        },
                    ],
                },
                Message::tool_result("call_1", "fn main() {}", false),
            ],
            tools: vec![ToolDefinition {
                name: "read_file".to_string(),
                description: "Read a file".to_string(),
                parameters: json!({"type": "object"}),
            }],
            max_tokens: Some(1024),
            temperature: None,
        };

        let body = build_request_body(&req, &cfg);
        assert_eq!(body["model"], "o4-mini");
        assert_eq!(body["instructions"], "Be concise.");
        assert_eq!(body["prompt_cache_key"], "sess-42");
        assert_eq!(body["store"], false);
        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(body["reasoning"]["effort"], "medium");
        assert_eq!(body["input"][1]["type"], "reasoning");
        assert_eq!(body["input"][1]["encrypted_content"], "enc_sig_abc");
        assert_eq!(body["input"][2]["type"], "function_call");
        assert_eq!(body["input"][2]["call_id"], "call_1");
        assert_eq!(body["input"][3]["type"], "function_call_output");
        assert_eq!(body["input"][3]["call_id"], "call_1");
    }

    #[test]
    fn sse_parser_emits_reasoning_text_tool_calls_usage_and_done() {
        let frames = [
            "event: response.reasoning_summary_text.delta",
            r#"data: {"type":"response.reasoning_summary_text.delta","delta":"thinking..."}"#,
            "",
            "event: response.output_item.done",
            r#"data: {"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","encrypted_content":"enc_xyz"}}"#,
            "",
            "event: response.output_item.added",
            r#"data: {"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","call_id":"call_99","name":"bash"}}"#,
            "",
            "event: response.function_call_arguments.delta",
            r#"data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"cmd\":\"ls\"}"}"#,
            "",
            "event: response.output_text.delta",
            r#"data: {"type":"response.output_text.delta","delta":"Done."}"#,
            "",
            "event: response.completed",
            r#"data: {"type":"response.completed","response":{"usage":{"input_tokens":100,"output_tokens":20,"input_tokens_details":{"cached_tokens":60},"output_tokens_details":{"reasoning_tokens":12}}}}"#,
            "",
        ];

        let mut parser = OpenAiResponsesSseParser::default();
        let mut all = Vec::new();
        for line in frames {
            all.extend(parser.push_line(line).expect("parse frame"));
        }
        all.extend(parser.flush().expect("flush"));

        assert_eq!(
            all,
            vec![
                StreamEvent::ThinkingDelta {
                    text: "thinking...".to_string()
                },
                StreamEvent::ThinkingSignature {
                    signature: "enc_xyz".to_string()
                },
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_99".to_string(),
                    name: "bash".to_string(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: "{\"cmd\":\"ls\"}".to_string(),
                },
                StreamEvent::TextDelta {
                    text: "Done.".to_string()
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 100,
                    output_tokens: 20,
                    cache_read_tokens: 60,
                    cache_write_tokens: 0,
                    reasoning_tokens: 12,
                }),
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ]
        );
    }

    #[test]
    fn sanitize_strips_foreign_anthropic_signature_for_responses() {
        let cfg = OpenAiResponsesConfig::new("sk-test");
        let req = ProviderRequest {
            model: "gpt-4.1".to_string(),
            system: None,
            messages: vec![Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Thinking {
                        text: String::new(),
                        signature: Some("anthropic_sig".to_string()),
                        provider: Some(ProviderFamily::Anthropic),
                    },
                    ContentBlock::Text {
                        text: "hello".to_string(),
                    },
                ],
            }],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
        };

        let body = build_request_body(&req, &cfg);
        assert_eq!(body["input"].as_array().map(Vec::len), Some(1));
        assert_eq!(body["input"][0]["role"], "assistant");
        assert_eq!(body["input"][0]["content"][0]["text"], "hello");
    }

    #[test]
    fn audit_responses_omits_unsigned_foreign_reasoning_with_nonempty_text() {
        let cfg = OpenAiResponsesConfig::new("sk-test");
        let req = ProviderRequest {
            model: "gpt-4.1".to_string(),
            system: None,
            messages: vec![Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Thinking {
                        text: "foreign plan text".to_string(),
                        signature: Some("anthropic_sig".to_string()),
                        provider: Some(ProviderFamily::Anthropic),
                    },
                    ContentBlock::Text {
                        text: "hello".to_string(),
                    },
                ],
            }],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
        };
        let body = build_request_body(&req, &cfg);
        let input = body["input"].as_array().expect("input array");
        assert!(
            input.iter().all(|item| item["type"] != "reasoning"),
            "unsigned reasoning item must not be emitted with store:false: {body}"
        );
    }

    #[test]
    fn audit_responses_omits_temperature_when_reasoning_effort_set() {
        let cfg = OpenAiResponsesConfig::new("sk-test").with_reasoning_effort("medium");
        let req = ProviderRequest {
            model: "o4-mini".to_string(),
            system: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            max_tokens: Some(1024),
            temperature: Some(0.5),
        };
        let body = build_request_body(&req, &cfg);
        assert!(
            body.get("temperature").is_none(),
            "temperature must be omitted when reasoning_effort is set: {body}"
        );
    }

    #[tokio::test]
    async fn audit_responses_eof_flush_preserves_trailing_cr_frame_events() {
        let payload = b"event: response.completed\r\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":5}}}\r\n\r";
        let bytes_stream = futures::stream::iter(vec![Ok::<_, reqwest::Error>(
            payload.as_slice(),
        )]);
        let mut ev_stream = build_sse_event_stream(bytes_stream, CancellationToken::new());
        let mut events = Vec::new();
        while let Some(item) = ev_stream.next().await {
            events.push(item.expect("stream event"));
        }
        assert!(
            events.iter().any(|e| matches!(e, StreamEvent::Done { .. })),
            "expected Done event on trailing \\r EOF, got {events:?}"
        );
    }
}
