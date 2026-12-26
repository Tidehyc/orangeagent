use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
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

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Configuration for [`GeminiProvider`].
#[derive(Debug, Clone)]
pub struct GeminiConfig {
    pub api_key: String,
    pub base_url: String,
    pub request_timeout: Duration,
    /// Optional Gemini `cachedContent` resource name (e.g. `cachedContents/abc123`).
    pub cached_content: Option<String>,
    /// Optional thinking token budget for Gemini 2.5+ thinking models.
    pub thinking_budget: Option<u32>,
}

impl GeminiConfig {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            request_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            cached_content: None,
            thinking_budget: None,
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
    pub fn with_cached_content(mut self, cached_content: impl Into<String>) -> Self {
        self.cached_content = Some(cached_content.into());
        self
    }

    #[must_use]
    pub fn with_thinking_budget(mut self, budget: u32) -> Self {
        self.thinking_budget = Some(budget);
        self
    }

    pub fn endpoint_url(&self, model: &str) -> String {
        let model_path = model.strip_prefix("models/").unwrap_or(model);
        format!(
            "{}/models/{model_path}:streamGenerateContent?alt=sse",
            self.base_url.trim_end_matches('/')
        )
    }
}

/// Native Google Gemini `streamGenerateContent?alt=sse` provider.
#[derive(Debug, Clone)]
pub struct GeminiProvider {
    config: GeminiConfig,
    client: reqwest::Client,
}

impl GeminiProvider {
    pub fn new(config: GeminiConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(config.request_timeout)
            .build()
            .unwrap_or_default();
        Self { config, client }
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    fn family(&self) -> ProviderFamily {
        ProviderFamily::Gemini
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
            .post(self.config.endpoint_url(&req.model))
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

fn build_headers(config: &GeminiConfig) -> Result<HeaderMap, AiError> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    let key = HeaderValue::from_str(&config.api_key)
        .map_err(|e| AiError::Authentication(format!("invalid API key header: {e}")))?;
    headers.insert(HeaderName::from_static("x-goog-api-key"), key);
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
        && (lower.contains("token count exceeds")
            || lower.contains("exceeds the maximum number of tokens")
            || lower.contains("context length"))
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

/// Convert a normalized [`ProviderRequest`] into a Gemini `streamGenerateContent` JSON payload.
pub fn build_request_body(req: &ProviderRequest, config: &GeminiConfig) -> Value {
    let sanitized = sanitize_for_provider(&req.messages, ProviderFamily::Gemini);
    let call_names = collect_call_names(&sanitized);

    let mut system_parts = Vec::new();
    if let Some(sys) = &req.system {
        let clean = strip_system_prompt_boundary(sys);
        if !clean.is_empty() {
            system_parts.push(json!({ "text": clean.as_ref() }));
        }
    }

    let mut contents: Vec<Value> = Vec::new();
    for msg in &sanitized {
        if msg.role == Role::System {
            let text = msg.text_content();
            if !text.is_empty() {
                system_parts.push(json!({ "text": text }));
            }
            continue;
        }
        let (role, parts) = convert_message_parts(msg, &call_names);
        if parts.is_empty() {
            continue;
        }
        if let Some(last) = contents.last_mut()
            && last.get("role").and_then(Value::as_str) == Some(role)
            && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
        {
            arr.extend(parts);
        } else {
            contents.push(json!({
                "role": role,
                "parts": parts,
            }));
        }
    }

    let mut body = json!({
        "contents": contents,
    });

    if !system_parts.is_empty() {
        body["systemInstruction"] = json!({
            "parts": system_parts,
        });
    }
    if let Some(cc) = &config.cached_content
        && !cc.is_empty()
    {
        body["cachedContent"] = json!(cc);
    }
    if !req.tools.is_empty() {
        let decls: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();
        body["tools"] = json!([{ "functionDeclarations": decls }]);
    }

    let gen_cfg = build_generation_config(req, config);
    if !gen_cfg.as_object().is_none_or(serde_json::Map::is_empty) {
        body["generationConfig"] = gen_cfg;
    }

    body
}

fn collect_call_names(messages: &[Message]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for msg in messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall { id, name, .. } = block {
                map.insert(id.clone(), name.clone());
            }
        }
    }
    map
}

fn convert_message_parts(
    msg: &Message,
    call_names: &HashMap<String, String>,
) -> (&'static str, Vec<Value>) {
    let role = match msg.role {
        Role::Assistant => "model",
        Role::User | Role::Tool | Role::System => "user",
    };

    let mut parts = Vec::new();
    for block in &msg.content {
        match block {
            ContentBlock::Thinking {
                text, signature, ..
            } => {
                if !text.is_empty() || signature.is_some() {
                    let mut part = json!({
                        "thought": true,
                        "text": text,
                    });
                    if let Some(sig) = signature {
                        part["thoughtSignature"] = json!(sig);
                    }
                    parts.push(part);
                }
            }
            ContentBlock::Text { text } if !text.is_empty() => {
                parts.push(json!({ "text": text }));
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
            } => {
                parts.push(json!({
                    "functionCall": {
                        "id": id,
                        "name": name,
                        "args": arguments,
                    }
                }));
            }
            ContentBlock::ToolResult {
                tool_call_id,
                content,
                is_error,
            } => {
                let name = call_names
                    .get(tool_call_id)
                    .cloned()
                    .unwrap_or_else(|| tool_call_id.clone());
                let response = if *is_error {
                    json!({ "error": content })
                } else {
                    json!({ "output": content })
                };
                parts.push(json!({
                    "functionResponse": {
                        "id": tool_call_id,
                        "name": name,
                        "response": response,
                    }
                }));
            }
            ContentBlock::Text { .. } => {}
        }
    }

    (role, parts)
}

fn build_generation_config(req: &ProviderRequest, config: &GeminiConfig) -> Value {
    let mut cfg = serde_json::Map::new();
    if let Some(max_tokens) = req.max_tokens {
        cfg.insert("maxOutputTokens".to_string(), json!(max_tokens));
    }
    if let Some(temp) = req.temperature {
        cfg.insert("temperature".to_string(), json!(temp));
    }
    if let Some(budget) = config.thinking_budget {
        cfg.insert(
            "thinkingConfig".to_string(),
            json!({
                "thinkingBudget": budget,
                "includeThoughts": true,
            }),
        );
    }
    Value::Object(cfg)
}

/// Stateful SSE parser for Gemini `streamGenerateContent?alt=sse`.
#[derive(Debug, Default)]
pub struct GeminiSseParser {
    next_tool_index: usize,
    saw_tool_call: bool,
    done_emitted: bool,
    pending_usage: Option<TokenUsage>,
}

impl GeminiSseParser {
    /// Parse a single SSE line (`data: ...`). Blank lines and comments are ignored.
    pub fn push_line(&mut self, line: &str) -> Result<Vec<StreamEvent>, AiError> {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') || trimmed.starts_with("event:") {
            return Ok(Vec::new());
        }
        let Some(data) = trimmed.strip_prefix("data:") else {
            return Ok(Vec::new());
        };
        let payload = data.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return Ok(Vec::new());
        }
        self.parse_data(payload)
    }

    /// Parse one JSON `data:` payload into normalized [`StreamEvent`]s.
    pub fn parse_data(&mut self, json_str: &str) -> Result<Vec<StreamEvent>, AiError> {
        let chunk: GeminiChunk = serde_json::from_str(json_str)
            .map_err(|e| AiError::Protocol(format!("invalid Gemini SSE JSON: {e}")))?;

        if let Some(err_val) = chunk.error {
            let status = err_val
                .get("code")
                .and_then(Value::as_u64)
                .and_then(|c| u16::try_from(c).ok())
                .unwrap_or(500);
            return Err(classify_http_error(status, &err_val.to_string(), None));
        }

        let mut events = Vec::new();
        let mut finish_reason = None;
        if let Some(candidate) = chunk.candidates.into_iter().next() {
            if let Some(content) = candidate.content {
                for part in content.parts {
                    self.convert_part(part, &mut events);
                }
            }
            finish_reason = candidate.finish_reason;
        }

        if let Some(usage) = chunk.usage_metadata {
            self.pending_usage = Some(TokenUsage {
                input_tokens: usage.prompt_token_count,
                output_tokens: usage.candidates_token_count,
                cache_read_tokens: usage.cached_content_token_count,
                cache_write_tokens: 0,
                reasoning_tokens: usage.thoughts_token_count,
            });
        }

        if let Some(reason) = finish_reason
            && !reason.is_empty()
            && reason != "FINISH_REASON_UNSPECIFIED"
            && !self.done_emitted
        {
            self.done_emitted = true;
            if let Some(usage) = self.pending_usage.take() {
                events.push(StreamEvent::Usage(usage));
            }
            events.push(StreamEvent::Done {
                reason: self.map_finish_reason(&reason),
            });
        }

        Ok(events)
    }

    /// Flush any deferred cumulative usage snapshot at EOF.
    pub fn flush(&mut self) -> Vec<StreamEvent> {
        self.pending_usage
            .take()
            .into_iter()
            .map(StreamEvent::Usage)
            .collect()
    }

    fn convert_part(&mut self, part: GeminiPart, events: &mut Vec<StreamEvent>) {
        if let Some(text) = part.text
            && !text.is_empty()
        {
            if part.thought {
                events.push(StreamEvent::ThinkingDelta { text });
            } else {
                events.push(StreamEvent::TextDelta { text });
            }
        }
        if let Some(sig) = part.thought_signature
            && !sig.is_empty()
        {
            events.push(StreamEvent::ThinkingSignature { signature: sig });
        }
        if let Some(fc) = part.function_call {
            static NEXT_GEMINI_CALL_ID: AtomicU64 = AtomicU64::new(1);
            let index = self.next_tool_index;
            self.next_tool_index += 1;
            self.saw_tool_call = true;
            let id = fc.id.unwrap_or_else(|| {
                let seq = NEXT_GEMINI_CALL_ID.fetch_add(1, Ordering::Relaxed);
                format!("gemini_call_{seq}")
            });
            events.push(StreamEvent::ToolCallStart {
                index,
                id,
                name: fc.name,
            });
            let args_json = fc.args.unwrap_or_else(|| json!({})).to_string();
            events.push(StreamEvent::ToolCallArgsDelta {
                index,
                json_fragment: args_json,
            });
        }
    }

    fn map_finish_reason(&self, reason: &str) -> FinishReason {
        match reason {
            "STOP" => {
                if self.saw_tool_call {
                    FinishReason::ToolCalls
                } else {
                    FinishReason::Stop
                }
            }
            "MAX_TOKENS" => FinishReason::Length,
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
                FinishReason::ContentFilter
            }
            other => FinishReason::Other(other.to_string()),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiChunk {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    usage_metadata: Option<GeminiUsageMetadata>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiCandidate {
    #[serde(default)]
    content: Option<GeminiContent>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiContent {
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thought: bool,
    #[serde(default)]
    thought_signature: Option<String>,
    #[serde(default)]
    function_call: Option<GeminiFunctionCall>,
}

#[derive(Debug, Deserialize)]
struct GeminiFunctionCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(clippy::struct_field_names)]
struct GeminiUsageMetadata {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    cached_content_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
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
        GeminiSseParser::default(),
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
                        for ev in parser.flush() {
                            pending.push_back(Ok(ev));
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
    fn build_request_body_maps_thinking_function_response_and_cached_content() {
        let cfg = GeminiConfig::new("goog-key")
            .with_cached_content("cachedContents/demo-1")
            .with_thinking_budget(2048);

        let req = ProviderRequest {
            model: "gemini-2.5-pro".to_string(),
            system: Some("System rules".to_string()),
            messages: vec![
                Message::user("check file"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Thinking {
                            text: "need to read".to_string(),
                            signature: Some("gem_sig_1".to_string()),
                            provider: Some(ProviderFamily::Gemini),
                        },
                        ContentBlock::ToolCall {
                            id: "fc_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "lib.rs"}),
                        },
                    ],
                },
                Message::tool_result("fc_1", "pub fn ok() {}", false),
            ],
            tools: vec![ToolDefinition {
                name: "read_file".to_string(),
                description: "Read file".to_string(),
                parameters: json!({"type": "object"}),
            }],
            max_tokens: Some(4096),
            temperature: Some(0.2),
        };

        let body = build_request_body(&req, &cfg);
        assert_eq!(body["cachedContent"], "cachedContents/demo-1");
        assert_eq!(
            body["systemInstruction"]["parts"][0]["text"],
            "System rules"
        );
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 4096);
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            2048
        );
        assert_eq!(body["contents"][1]["role"], "model");
        assert_eq!(body["contents"][1]["parts"][0]["thought"], true);
        assert_eq!(
            body["contents"][1]["parts"][0]["thoughtSignature"],
            "gem_sig_1"
        );
        assert_eq!(
            body["contents"][1]["parts"][1]["functionCall"]["name"],
            "read_file"
        );
        assert_eq!(body["contents"][2]["role"], "user");
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["name"],
            "read_file"
        );
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["response"]["output"],
            "pub fn ok() {}"
        );
    }

    #[test]
    fn sse_parser_emits_thoughts_signature_function_call_usage_and_done() {
        let lines = [
            r#"data: {"candidates":[{"content":{"parts":[{"text":"hmm","thought":true,"thoughtSignature":"sig_g"}]}}]}"#,
            r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"call_g1","name":"grep","args":{"q":"main"}}}]}}]}"#,
            r#"data: {"candidates":[{"content":{"parts":[{"text":"Found it."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":30,"cachedContentTokenCount":80,"thoughtsTokenCount":10}}"#,
        ];

        let mut parser = GeminiSseParser::default();
        let mut out = Vec::new();
        for line in lines {
            out.extend(parser.push_line(line).expect("parse gemini line"));
        }

        assert_eq!(
            out,
            vec![
                StreamEvent::ThinkingDelta {
                    text: "hmm".to_string()
                },
                StreamEvent::ThinkingSignature {
                    signature: "sig_g".to_string()
                },
                StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call_g1".to_string(),
                    name: "grep".to_string(),
                },
                StreamEvent::ToolCallArgsDelta {
                    index: 0,
                    json_fragment: r#"{"q":"main"}"#.to_string(),
                },
                StreamEvent::TextDelta {
                    text: "Found it.".to_string()
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 120,
                    output_tokens: 30,
                    cache_read_tokens: 80,
                    cache_write_tokens: 0,
                    reasoning_tokens: 10,
                }),
                StreamEvent::Done {
                    reason: FinishReason::ToolCalls,
                },
            ]
        );
    }

    #[test]
    fn endpoint_url_strips_optional_models_prefix() {
        let cfg = GeminiConfig::new("k").with_base_url("https://example.test/v1beta/");
        assert_eq!(
            cfg.endpoint_url("models/gemini-2.5-flash"),
            "https://example.test/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            cfg.endpoint_url("gemini-2.5-flash"),
            "https://example.test/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn audit_gemini_sse_emits_usage_once_across_multiple_chunks() {
        let mut parser = GeminiSseParser::default();
        let lines = [
            r#"data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":10}}"#,
            r#"data: {"candidates":[{"content":{"parts":[{"text":"b"}]}}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":20}}"#,
            r#"data: {"candidates":[{"content":{"parts":[{"text":"c"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":30}}"#,
        ];
        let mut out = Vec::new();
        for line in lines {
            out.extend(parser.push_line(line).expect("parse"));
        }
        let usages: Vec<TokenUsage> = out
            .into_iter()
            .filter_map(|e| match e {
                StreamEvent::Usage(u) => Some(u),
                _ => None,
            })
            .collect();
        assert_eq!(usages.len(), 1, "expected 1 Usage event, got {usages:?}");
        assert_eq!(usages[0].input_tokens, 1000);
        assert_eq!(usages[0].output_tokens, 30);
    }

    #[test]
    fn audit_gemini_sse_surfaces_midstream_error_payload() {
        let mut parser = GeminiSseParser::default();
        let res = parser.push_line(
            r#"data: {"error":{"code":503,"message":"The model is overloaded."}}"#,
        );
        assert!(res.is_err(), "expected error, got {res:?}");
    }

    #[test]
    fn audit_gemini_synthetic_tool_call_ids_are_unique_across_parsers() {
        let mut p1 = GeminiSseParser::default();
        let mut p2 = GeminiSseParser::default();
        let e1 = p1
            .push_line(r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{}}}]}}]}"#)
            .expect("p1");
        let e2 = p2
            .push_line(r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"bash","args":{}}}]}}]}"#)
            .expect("p2");
        let id1 = match &e1[0] {
            StreamEvent::ToolCallStart { id, .. } => id.clone(),
            other => panic!("unexpected {other:?}"),
        };
        let id2 = match &e2[0] {
            StreamEvent::ToolCallStart { id, .. } => id.clone(),
            other => panic!("unexpected {other:?}"),
        };
        assert_ne!(id1, id2);
    }

    #[test]
    fn audit_gemini_ignores_unspecified_finish_reason() {
        let mut parser = GeminiSseParser::default();
        let e1 = parser
            .push_line(r#"data: {"candidates":[{"finishReason":"FINISH_REASON_UNSPECIFIED"}]}"#)
            .expect("e1");
        assert!(e1.is_empty(), "expected no Done for unspecified, got {e1:?}");
        let e2 = parser
            .push_line(r#"data: {"candidates":[{"finishReason":"MAX_TOKENS"}]}"#)
            .expect("e2");
        assert_eq!(
            e2,
            vec![StreamEvent::Done {
                reason: FinishReason::Length
            }]
        );
    }
}
