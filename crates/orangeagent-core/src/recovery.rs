use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const DEFAULT_MAX_EMPTY_RETRIES: usize = 2;
const DEFAULT_MAX_MALFORMED_JSON_RETRIES: usize = 2;
const DEFAULT_MAX_TRANSIENT_RETRIES: usize = 5;
const DEFAULT_OVERLOADED_FALLBACK_THRESHOLD: usize = 3;
const DEFAULT_INITIAL_BACKOFF_MS: u64 = 500;
const DEFAULT_MAX_BACKOFF_MS: u64 = 32_000;
const DEFAULT_MAX_RETRY_AFTER_MS: u64 = 60_000;
const DEFAULT_JITTER_RATIO_PCT: u8 = 25;
const DEFAULT_MAX_TOTAL_ATTEMPTS_PER_CALL: usize = 16;
const DEFAULT_MAX_TOKENS_ESCALATION_TARGET: u32 = 65_536;
const DEFAULT_MAX_TOKENS_CONTINUATION_RETRIES: usize = 3;

const fn default_max_empty_retries() -> usize {
    DEFAULT_MAX_EMPTY_RETRIES
}
const fn default_max_malformed_json_retries() -> usize {
    DEFAULT_MAX_MALFORMED_JSON_RETRIES
}
const fn default_max_transient_retries() -> usize {
    DEFAULT_MAX_TRANSIENT_RETRIES
}
const fn default_overloaded_fallback_threshold() -> usize {
    DEFAULT_OVERLOADED_FALLBACK_THRESHOLD
}
const fn default_initial_backoff_ms() -> u64 {
    DEFAULT_INITIAL_BACKOFF_MS
}
const fn default_max_backoff_ms() -> u64 {
    DEFAULT_MAX_BACKOFF_MS
}
const fn default_max_retry_after_ms() -> u64 {
    DEFAULT_MAX_RETRY_AFTER_MS
}
const fn default_jitter_ratio_pct() -> u8 {
    DEFAULT_JITTER_RATIO_PCT
}
const fn default_max_total_attempts_per_call() -> usize {
    DEFAULT_MAX_TOTAL_ATTEMPTS_PER_CALL
}
const fn default_max_tokens_escalation_target() -> u32 {
    DEFAULT_MAX_TOKENS_ESCALATION_TARGET
}
const fn default_max_tokens_continuation_retries() -> usize {
    DEFAULT_MAX_TOKENS_CONTINUATION_RETRIES
}

/// Bounded self-healing limits for transient LLM API errors and output glitches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryConfig {
    /// Maximum consecutive empty assistant responses before failing the turn.
    #[serde(default = "default_max_empty_retries")]
    pub max_empty_retries: usize,
    /// Maximum consecutive malformed tool-argument JSON attempts before failing the turn.
    #[serde(default = "default_max_malformed_json_retries")]
    pub max_malformed_json_retries: usize,
    /// Maximum consecutive transient API retries per active model before failing.
    #[serde(default = "default_max_transient_retries")]
    pub max_transient_retries: usize,
    /// Consecutive HTTP 529 overloaded responses required before switching to fallback model.
    #[serde(default = "default_overloaded_fallback_threshold")]
    pub overloaded_fallback_threshold: usize,
    /// Initial exponential backoff base delay in milliseconds (default: 500ms).
    #[serde(default = "default_initial_backoff_ms")]
    pub initial_backoff_ms: u64,
    /// Upper bound for exponential backoff + jitter in milliseconds (default: 32s).
    #[serde(default = "default_max_backoff_ms")]
    pub max_backoff_ms: u64,
    /// Upper bound clamping server-provided `Retry-After` delays in milliseconds (default: 60s).
    #[serde(default = "default_max_retry_after_ms")]
    pub max_retry_after_ms: u64,
    /// Random additive jitter upper percentage in `[0, jitter_ratio_pct]` (default: 25%).
    #[serde(default = "default_jitter_ratio_pct")]
    pub jitter_ratio_pct: u8,
    /// Hard safety ceiling on total provider calls within a single `invoke_model` invocation.
    #[serde(default = "default_max_total_attempts_per_call")]
    pub max_total_attempts_per_call: usize,
    /// Stage-1 silent `max_tokens` escalation target when truncated by `FinishReason::Length`.
    #[serde(default = "default_max_tokens_escalation_target")]
    pub max_tokens_escalation_target: u32,
    /// Maximum Stage-2 bounded continuation prompts after `max_tokens` escalation (default: 3).
    #[serde(default = "default_max_tokens_continuation_retries")]
    pub max_tokens_continuation_retries: usize,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            max_empty_retries: DEFAULT_MAX_EMPTY_RETRIES,
            max_malformed_json_retries: DEFAULT_MAX_MALFORMED_JSON_RETRIES,
            max_transient_retries: DEFAULT_MAX_TRANSIENT_RETRIES,
            overloaded_fallback_threshold: DEFAULT_OVERLOADED_FALLBACK_THRESHOLD,
            initial_backoff_ms: DEFAULT_INITIAL_BACKOFF_MS,
            max_backoff_ms: DEFAULT_MAX_BACKOFF_MS,
            max_retry_after_ms: DEFAULT_MAX_RETRY_AFTER_MS,
            jitter_ratio_pct: DEFAULT_JITTER_RATIO_PCT,
            max_total_attempts_per_call: DEFAULT_MAX_TOTAL_ATTEMPTS_PER_CALL,
            max_tokens_escalation_target: DEFAULT_MAX_TOKENS_ESCALATION_TARGET,
            max_tokens_continuation_retries: DEFAULT_MAX_TOKENS_CONTINUATION_RETRIES,
        }
    }
}

/// Decision returned by [`RecoveryState::on_transient_error`] for retryable API/network faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransientDecision {
    /// Sleep `delay_ms` (cancellable) and retry the current active model.
    RetryAfterDelay { attempt: usize, delay_ms: u64 },
    /// Switch to the next unused fallback model after consecutive HTTP 529 overloads.
    SwitchToFallback,
    /// All retry / fallback budgets are exhausted; abort the turn.
    Exhausted,
}

/// Tracks consecutive recovery attempts within a single turn.
///
/// Counters reset as soon as the model produces valid progress so long multi-step
/// turns are never penalized for earlier transient glitches.
#[derive(Debug, Clone)]
pub struct RecoveryState {
    config: RecoveryConfig,
    empty_attempts: usize,
    malformed_json_attempts: usize,
    transient_attempts: usize,
    consecutive_529: usize,
    total_api_attempts: usize,
    max_tokens_escalated: bool,
    max_tokens_continuation_attempts: usize,
}

impl RecoveryState {
    pub fn new(config: RecoveryConfig) -> Self {
        Self {
            config,
            empty_attempts: 0,
            malformed_json_attempts: 0,
            transient_attempts: 0,
            consecutive_529: 0,
            total_api_attempts: 0,
            max_tokens_escalated: false,
            max_tokens_continuation_attempts: 0,
        }
    }

    /// Clear consecutive failure counters after valid non-truncated model progress.
    pub fn reset(&mut self) {
        self.empty_attempts = 0;
        self.malformed_json_attempts = 0;
        self.max_tokens_continuation_attempts = 0;
    }

    /// Reset per-call API attempt counters at the beginning of a model invocation.
    pub fn begin_model_call(&mut self) {
        self.transient_attempts = 0;
        self.consecutive_529 = 0;
        self.total_api_attempts = 0;
    }

    /// Reset transient retry and consecutive-529 counters after a successful model response.
    pub fn on_model_success(&mut self) {
        self.transient_attempts = 0;
        self.consecutive_529 = 0;
    }

    /// Whether Stage-1 silent `max_tokens` escalation has already occurred in this turn.
    pub fn is_max_tokens_escalated(&self) -> bool {
        self.max_tokens_escalated
    }

    /// Compute retry delay in milliseconds.
    ///
    /// Server-provided `Retry-After` takes priority (clamped to `max_retry_after_ms`);
    /// otherwise computes exponential backoff
    /// `min(initial * 2^(attempt-1), max) + jitter(0..=jitter_ratio_pct%)`,
    /// clamped at `max_backoff_ms`.
    pub fn compute_backoff_ms(&self, attempt: usize, retry_after_ms: Option<u64>) -> u64 {
        if let Some(explicit) = retry_after_ms {
            return explicit.min(self.config.max_retry_after_ms);
        }
        let shift = attempt.saturating_sub(1).min(20);
        let base = self
            .config
            .initial_backoff_ms
            .saturating_mul(1u64 << shift)
            .min(self.config.max_backoff_ms);
        if self.config.jitter_ratio_pct == 0 || base == 0 {
            return base;
        }
        let max_jitter = base.saturating_mul(u64::from(self.config.jitter_ratio_pct)) / 100;
        let jitter = if max_jitter == 0 {
            0
        } else {
            pseudo_random_u64(attempt as u64 ^ self.total_api_attempts as u64) % (max_jitter + 1)
        };
        base.saturating_add(jitter).min(self.config.max_backoff_ms)
    }

    /// Decide whether a retryable API/network failure should wait and retry, switch
    /// to a fallback model (after consecutive 529 responses), or abort cleanly.
    pub fn on_transient_error(
        &mut self,
        is_529: bool,
        retry_after_ms: Option<u64>,
        has_fallback: bool,
    ) -> TransientDecision {
        self.total_api_attempts += 1;
        if self.total_api_attempts > self.config.max_total_attempts_per_call {
            return TransientDecision::Exhausted;
        }

        if is_529 {
            self.consecutive_529 += 1;
        } else {
            self.consecutive_529 = 0;
        }

        let threshold = self.config.overloaded_fallback_threshold.max(1);
        if is_529 && has_fallback && self.consecutive_529 >= threshold {
            self.consecutive_529 = 0;
            self.transient_attempts = 0;
            return TransientDecision::SwitchToFallback;
        }

        if self.transient_attempts >= self.config.max_transient_retries {
            if has_fallback {
                self.consecutive_529 = 0;
                self.transient_attempts = 0;
                return TransientDecision::SwitchToFallback;
            }
            return TransientDecision::Exhausted;
        }

        self.transient_attempts += 1;
        let delay_ms = self.compute_backoff_ms(self.transient_attempts, retry_after_ms);
        TransientDecision::RetryAfterDelay {
            attempt: self.transient_attempts,
            delay_ms,
        }
    }

    /// Decide whether a non-retryable but fallback-eligible error (e.g., Auth 401/403)
    /// should switch immediately to an unused fallback model within the per-call attempt ceiling.
    pub fn on_non_retryable_fallback(&mut self, has_fallback: bool) -> TransientDecision {
        self.total_api_attempts += 1;
        if self.total_api_attempts > self.config.max_total_attempts_per_call || !has_fallback {
            return TransientDecision::Exhausted;
        }
        self.consecutive_529 = 0;
        self.transient_attempts = 0;
        TransientDecision::SwitchToFallback
    }

    /// Attempt Stage-1 silent `max_tokens` escalation (e.g., 8K -> 64K) on truncation.
    ///
    /// Returns `Some(escalated_max_tokens)` at most once per turn when `current_max_tokens`
    /// is unset or smaller than `max_tokens_escalation_target`.
    pub fn try_escalate_max_tokens(&mut self, current_max_tokens: Option<u32>) -> Option<u32> {
        if self.max_tokens_escalated {
            return None;
        }
        let target = self.config.max_tokens_escalation_target;
        if current_max_tokens.is_none_or(|current| current < target) {
            self.max_tokens_escalated = true;
            Some(target)
        } else {
            self.max_tokens_escalated = true;
            None
        }
    }

    /// Attempt Stage-2 bounded continuation after `max_tokens` truncation.
    ///
    /// Returns `Some((attempt, continuation_prompt))` while within
    /// `max_tokens_continuation_retries`, or `None` once exhausted.
    pub fn on_max_tokens_continuation(&mut self) -> Option<(usize, String)> {
        if self.max_tokens_continuation_attempts >= self.config.max_tokens_continuation_retries {
            return None;
        }
        self.max_tokens_continuation_attempts += 1;
        let prompt =
            "Your previous response was truncated because it reached the max_tokens limit. \
                      Continue directly from where you stopped without repeating earlier content."
                .to_string();
        Some((self.max_tokens_continuation_attempts, prompt))
    }

    /// Record an empty assistant response (no text and no tool calls).
    ///
    /// Returns `Some((attempt, steer_prompt))` if a retry is permitted, or `None`
    /// once `max_empty_retries` is exhausted.
    pub fn on_empty_response(&mut self) -> Option<(usize, String)> {
        if self.empty_attempts >= self.config.max_empty_retries {
            return None;
        }
        self.empty_attempts += 1;
        let prompt = "Your previous response was empty (no text and no tool calls). \
                      Please either invoke a tool or provide a direct answer."
            .to_string();
        Some((self.empty_attempts, prompt))
    }

    /// Record a malformed JSON tool-call argument payload.
    ///
    /// Returns `Some((attempt, error_feedback))` to feed back as a `ToolOutput::error`
    /// so the model can self-correct, or `None` once the retry budget is exhausted.
    pub fn on_malformed_tool_args(
        &mut self,
        tool_name: &str,
        parse_err: &str,
    ) -> Option<(usize, String)> {
        if self.malformed_json_attempts >= self.config.max_malformed_json_retries {
            return None;
        }
        self.malformed_json_attempts += 1;
        let feedback = format!(
            "Invalid JSON arguments for tool `{tool_name}`: {parse_err}. \
             Please retry with a valid JSON object matching the tool schema."
        );
        Some((self.malformed_json_attempts, feedback))
    }
}

fn pseudo_random_u64(salt: u64) -> u64 {
    let time_entropy = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
        d.as_secs().rotate_left(32) ^ u64::from(d.subsec_nanos())
    });
    let mut x = time_entropy ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Parse raw tool-call argument text into a JSON object [`Value`].
///
/// Empty/whitespace-only strings are normalized to `{}` (some OpenAI-compatible
/// endpoints omit `{}` for zero-argument tools). Non-object JSON values such as
/// bare strings or arrays are rejected because tool schemas always expect an object.
pub fn parse_tool_arguments(raw: &str) -> Result<Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Value::Object(Map::new()));
    }

    let parsed: Value = serde_json::from_str(trimmed).map_err(|err| err.to_string())?;
    if !parsed.is_object() {
        return Err(format!("expected JSON object, got {parsed}"));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parse_tool_arguments_handles_empty_valid_and_invalid_inputs() {
        assert_eq!(parse_tool_arguments("").expect("empty"), json!({}));
        assert_eq!(parse_tool_arguments("   ").expect("whitespace"), json!({}));
        assert_eq!(
            parse_tool_arguments(r#"{"path":"src/lib.rs"}"#).expect("valid object"),
            json!({ "path": "src/lib.rs" })
        );
        assert!(parse_tool_arguments(r#"{"path": "#).is_err());
        assert!(parse_tool_arguments("[1, 2, 3]").is_err());
    }

    #[test]
    fn recovery_state_enforces_budget_and_resets_on_progress() {
        let mut state = RecoveryState::new(RecoveryConfig {
            max_empty_retries: 2,
            max_malformed_json_retries: 1,
            ..RecoveryConfig::default()
        });

        assert_eq!(state.on_empty_response().map(|(n, _)| n), Some(1));
        assert_eq!(state.on_empty_response().map(|(n, _)| n), Some(2));
        assert!(state.on_empty_response().is_none());

        state.reset();
        assert_eq!(state.on_empty_response().map(|(n, _)| n), Some(1));

        assert_eq!(
            state.on_malformed_tool_args("read", "EOF").map(|(n, _)| n),
            Some(1)
        );
        assert!(state.on_malformed_tool_args("read", "EOF").is_none());
    }

    #[test]
    fn exponential_backoff_respects_bounds_jitter_and_retry_after() {
        let state = RecoveryState::new(RecoveryConfig::default());

        assert_eq!(state.compute_backoff_ms(1, Some(1_234)), 1_234);

        for (attempt, min_ms, max_ms) in [
            (1, 500, 625),
            (2, 1_000, 1_250),
            (3, 2_000, 2_500),
            (7, 32_000, 32_000),
            (10, 32_000, 32_000),
        ] {
            let delay = state.compute_backoff_ms(attempt, None);
            assert!(
                (min_ms..=max_ms).contains(&delay),
                "attempt {attempt}: {delay}ms outside [{min_ms}, {max_ms}]"
            );
        }
    }

    #[test]
    fn transient_529_fallback_and_reset_prevent_infinite_loops() {
        let mut state = RecoveryState::new(RecoveryConfig::default());
        state.begin_model_call();

        assert!(matches!(
            state.on_transient_error(true, None, true),
            TransientDecision::RetryAfterDelay { attempt: 1, .. }
        ));
        assert!(matches!(
            state.on_transient_error(true, None, true),
            TransientDecision::RetryAfterDelay { attempt: 2, .. }
        ));
        assert_eq!(
            state.on_transient_error(true, None, true),
            TransientDecision::SwitchToFallback
        );

        // If fallback also hits 529 repeatedly with no further fallback left, budget exhausts cleanly.
        for _ in 0..DEFAULT_MAX_TRANSIENT_RETRIES {
            let d = state.on_transient_error(true, None, false);
            assert!(matches!(d, TransientDecision::RetryAfterDelay { .. }));
        }
        assert_eq!(
            state.on_transient_error(true, None, false),
            TransientDecision::Exhausted
        );

        // A single intermittent 529 followed by success resets consecutive_529.
        state.begin_model_call();
        assert!(matches!(
            state.on_transient_error(true, None, true),
            TransientDecision::RetryAfterDelay { attempt: 1, .. }
        ));
        state.on_model_success();
        assert!(matches!(
            state.on_transient_error(true, None, true),
            TransientDecision::RetryAfterDelay { attempt: 1, .. }
        ));
    }

    #[test]
    fn max_tokens_two_stage_recovery_respects_escalation_and_continuation_cap() {
        let mut state = RecoveryState::new(RecoveryConfig::default());

        assert_eq!(state.try_escalate_max_tokens(Some(8_192)), Some(65_536));
        assert_eq!(state.try_escalate_max_tokens(Some(8_192)), None);

        assert_eq!(state.on_max_tokens_continuation().map(|(n, _)| n), Some(1));
        assert_eq!(state.on_max_tokens_continuation().map(|(n, _)| n), Some(2));
        assert_eq!(state.on_max_tokens_continuation().map(|(n, _)| n), Some(3));
        assert!(state.on_max_tokens_continuation().is_none());

        state.reset();
        assert_eq!(state.on_max_tokens_continuation().map(|(n, _)| n), Some(1));
    }

    #[test]
    fn audit2_non_529_transient_error_switches_to_fallback_after_retry_exhaustion() {
        let mut state = RecoveryState::new(RecoveryConfig::default());
        state.begin_model_call();

        for expected in 1..=DEFAULT_MAX_TRANSIENT_RETRIES {
            assert!(matches!(
                state.on_transient_error(false, None, true),
                TransientDecision::RetryAfterDelay { attempt, .. } if attempt == expected
            ));
        }
        assert_eq!(
            state.on_transient_error(false, None, true),
            TransientDecision::SwitchToFallback,
            "non-529 transient error must switch to fallback once retries are exhausted"
        );

        // Once no fallback remains, retrying the fallback exhausts cleanly without looping.
        for _ in 0..DEFAULT_MAX_TRANSIENT_RETRIES {
            assert!(matches!(
                state.on_transient_error(false, None, false),
                TransientDecision::RetryAfterDelay { .. }
            ));
        }
        assert_eq!(
            state.on_transient_error(false, None, false),
            TransientDecision::Exhausted
        );
    }

    #[test]
    fn audit2_retry_after_clamped_to_max_retry_after_ms() {
        let state = RecoveryState::new(RecoveryConfig::default());
        assert_eq!(state.compute_backoff_ms(1, Some(1_234)), 1_234);
        let clamped = state.compute_backoff_ms(1, Some(86_400_000));
        assert!(
            clamped <= 60_000,
            "Retry-After 86400s must be clamped to <=60_000ms, got {clamped}ms"
        );
    }
}
