use orangeagent_ai::{ContentBlock, Message, ToolDefinition, strip_system_prompt_boundary};

const MESSAGE_FRAMING_TOKENS: u64 = 4;

/// Default output token reserve subtracted from the active model's context window
/// when computing [`available_message_budget`].
pub const DEFAULT_OUTPUT_RESERVE_TOKENS: u64 = 4_096;

/// Deterministic CJK-safe token count heuristic for pre-flight budgeting
/// and protected-tail sizing.
pub fn estimate_text_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let byte_est = u64::try_from(text.len().div_ceil(4)).unwrap_or(u64::MAX);
    let char_est = u64::try_from(text.chars().count().div_ceil(3)).unwrap_or(u64::MAX);
    byte_est.max(char_est).max(1)
}

/// Estimate tokens consumed by a single [`ContentBlock`].
pub fn estimate_block_tokens(block: &ContentBlock) -> u64 {
    match block {
        ContentBlock::Text { text } | ContentBlock::Thinking { text, .. } => {
            estimate_text_tokens(text)
        }
        ContentBlock::ToolCall {
            name, arguments, ..
        } => {
            let args_str = serde_json::to_string(arguments).unwrap_or_default();
            estimate_text_tokens(name) + estimate_text_tokens(&args_str) + 8
        }
        ContentBlock::ToolResult { content, .. } => estimate_text_tokens(content) + 6,
    }
}

/// Estimate tokens consumed by a single [`Message`], including role/framing overhead.
pub fn estimate_message_tokens(msg: &Message) -> u64 {
    let body: u64 = msg.content.iter().map(estimate_block_tokens).sum();
    MESSAGE_FRAMING_TOKENS + body
}

/// Estimate total tokens across a slice of [`Message`]s.
pub fn estimate_messages_tokens(messages: &[Message]) -> u64 {
    messages.iter().map(estimate_message_tokens).sum()
}

/// Estimate tokens consumed by the static [`ToolDefinition`] schema list.
pub fn estimate_tools_tokens(tools: &[ToolDefinition]) -> u64 {
    tools
        .iter()
        .map(|tool| {
            let schema_str = serde_json::to_string(&tool.parameters).unwrap_or_default();
            estimate_text_tokens(&tool.name)
                + estimate_text_tokens(&tool.description)
                + estimate_text_tokens(&schema_str)
                + 12
        })
        .sum()
}

/// Estimate tokens consumed by the system prompt (excluding any dynamic boundary marker).
pub fn estimate_system_tokens(system: Option<&str>) -> u64 {
    system.map_or(0, |s| {
        let clean = strip_system_prompt_boundary(s);
        if clean.is_empty() {
            0
        } else {
            estimate_text_tokens(clean.as_ref()) + MESSAGE_FRAMING_TOKENS
        }
    })
}

/// Compute the remaining token budget available for conversation messages after
/// subtracting system prompt, tool schemas, and output reserve from `active_window`.
pub fn available_message_budget(
    active_window: u64,
    system_tokens: u64,
    tools_tokens: u64,
    output_reserve: u64,
) -> u64 {
    active_window
        .saturating_sub(system_tokens)
        .saturating_sub(tools_tokens)
        .saturating_sub(output_reserve)
}

/// Estimate total prompt tokens for `(system, tools, messages)`.
pub fn estimate_request_tokens(
    system: Option<&str>,
    tools: &[ToolDefinition],
    messages: &[Message],
) -> u64 {
    estimate_system_tokens(system)
        + estimate_tools_tokens(tools)
        + estimate_messages_tokens(messages)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn token_estimator_handles_empty_ascii_cjk_and_tool_requests() {
        assert_eq!(estimate_text_tokens(""), 0);
        assert!(estimate_text_tokens("hi") >= 1);
        assert!(estimate_text_tokens("你好世界测试文本") >= 3);

        let tools = vec![ToolDefinition {
            name: "read".into(),
            description: "Read a UTF-8 file".into(),
            parameters: json!({ "type": "object" }),
        }];
        let msgs = vec![Message::user("inspect Cargo.toml")];
        let total = estimate_request_tokens(Some("You are OrangeAgent."), &tools, &msgs);
        assert!(total > estimate_messages_tokens(&msgs));
    }

    #[test]
    fn available_message_budget_subtracts_overhead_and_saturates_at_zero() {
        assert_eq!(available_message_budget(10_000, 1_000, 500, 2_000), 6_500);
        assert_eq!(available_message_budget(4_000, 2_500, 1_000, 1_000), 0);
        assert_eq!(available_message_budget(0, 100, 100, 100), 0);
    }
}
