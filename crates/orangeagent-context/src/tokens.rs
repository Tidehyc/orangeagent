use orangeagent_ai::{ContentBlock, Message, ToolDefinition, strip_system_prompt_boundary};

const MESSAGE_FRAMING_TOKENS: u64 = 4;

/// Default output token reserve subtracted from the active model's context window
/// when computing [`available_message_budget`].
pub const DEFAULT_OUTPUT_RESERVE_TOKENS: u64 = 4_096;

/// Return `true` for CJK ideographs, punctuation, kana, bopomofo, hangul, and
/// fullwidth/halfwidth forms that typically tokenize at >= 1.5 tokens/char.
fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{1100}'..='\u{11FF}' // Hangul Jamo
            | '\u{3000}'..='\u{303F}' // CJK Symbols and Punctuation
            | '\u{3040}'..='\u{30FF}' // Hiragana & Katakana
            | '\u{3100}'..='\u{312F}' // Bopomofo
            | '\u{3130}'..='\u{318F}' // Hangul Compatibility Jamo
            | '\u{31F0}'..='\u{31FF}' // Katakana Phonetic Extensions
            | '\u{3400}'..='\u{4DBF}' // CJK Unified Ideographs Extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
            | '\u{AC00}'..='\u{D7AF}' // Hangul Syllables
            | '\u{F900}'..='\u{FAFF}' // CJK Compatibility Ideographs
            | '\u{FF00}'..='\u{FFEF}' // Halfwidth and Fullwidth Forms
            | '\u{20000}'..='\u{2FA1F}' // CJK Unified Ideographs Extensions B-F & Compat
    )
}

/// Deterministic CJK-aware token count heuristic for pre-flight budgeting
/// and protected-tail sizing.
///
/// Uses integer scaling (12 units = 1 token):
/// - ASCII: 4 units (`1/3 ≈ 0.33` tok/char) — unchanged for code/JSON/English.
/// - CJK: 18 units (`1.50` tok/char) — avoids 2x-2.7x underestimation without
///   aggressively busting cache on `o200k_base`/Gemini (~1.0-1.5 tok/char).
/// - 4-byte non-CJK (emoji/supplementary symbols): 24 units (`2.00` tok/char).
/// - Other 3-byte non-ASCII: 15 units (`1.25` tok/char).
/// - Other 2-byte non-ASCII: 9 units (`0.75` tok/char).
pub fn estimate_text_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let mut units: u64 = 0;
    for ch in text.chars() {
        let weight = if ch.is_ascii() {
            4
        } else if is_cjk_char(ch) {
            18
        } else {
            match ch.len_utf8() {
                4 => 24,
                3 => 15,
                _ => 9,
            }
        };
        units = units.saturating_add(weight);
    }
    units.div_ceil(12).max(1)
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

    #[test]
    fn audit2_cjk_token_estimator_covers_cjk_ascii_code_mixed_and_monotonicity() {
        let cjk_1000 = "汉".repeat(1_000);
        let cjk_est = estimate_text_tokens(&cjk_1000);
        assert!(
            (1_450..=2_000).contains(&cjk_est),
            "1000 CJK chars should estimate in [1450, 2000], got {cjk_est}"
        );

        let ascii_300 = "a".repeat(300);
        let ascii_est = estimate_text_tokens(&ascii_300);
        assert_eq!(
            ascii_est, 100,
            "pure ASCII must not be inflated (got {ascii_est})"
        );

        let code = r#"fn compute(x: usize, y: usize) -> usize { serde_json::json!({"sum": x + y}).to_string().len() }"#;
        let code_est = estimate_text_tokens(code);
        let code_min = u64::try_from(code.len().div_ceil(4)).unwrap();
        let code_max = u64::try_from(code.len().div_ceil(3)).unwrap();
        assert!(
            (code_min..=code_max).contains(&code_est),
            "ASCII code estimate {code_est} outside [{code_min}, {code_max}]"
        );

        let mixed = format!("{}{}", "中".repeat(500), "x".repeat(500));
        let mixed_est = estimate_text_tokens(&mixed);
        assert!(
            mixed_est >= 900 && mixed_est > estimate_text_tokens(&"x".repeat(1_000)),
            "mixed CJK+ASCII should be >=900 and above pure ASCII, got {mixed_est}"
        );

        // Monotonicity and determinism
        let a = "hello 你好";
        let b = " world 世界";
        let est_a = estimate_text_tokens(a);
        let est_ab = estimate_text_tokens(&format!("{a}{b}"));
        assert!(est_a <= est_ab);
        assert_eq!(est_ab, estimate_text_tokens(&format!("{a}{b}")));
    }
}
