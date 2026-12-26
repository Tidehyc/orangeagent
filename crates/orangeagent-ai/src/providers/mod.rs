pub mod anthropic;
pub mod gemini;
pub mod openai_chat;
pub mod openai_responses;

use std::pin::Pin;

use async_trait::async_trait;
use futures::Stream;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use tokio_util::sync::CancellationToken;

pub use anthropic::{AnthropicConfig, AnthropicProvider};
pub use gemini::{GeminiConfig, GeminiProvider};
pub use openai_chat::{OpenAiChatConfig, OpenAiChatProvider};
pub use openai_responses::{OpenAiResponsesConfig, OpenAiResponsesProvider};

use crate::{AiError, ProviderFamily, ProviderRequest, StreamEvent};

/// Boxed, pinned, `Send` async stream of [`StreamEvent`] items.
///
/// Using a type alias keeps [`LlmProvider::stream`] readable while still allowing
/// dynamic dispatch (`dyn LlmProvider`) across heterogeneous HTTP/VCR backends.
pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, AiError>> + Send>>;

/// Unified asynchronous streaming contract implemented by every LLM wire adapter
/// (OpenAI Chat, OpenAI Responses, Anthropic, Gemini) as well as [`crate::VcrProvider`].
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Identify which wire protocol family this provider speaks.
    fn family(&self) -> ProviderFamily;

    /// Start a streaming completion request, aborting cooperatively when `cancel` fires.
    async fn stream(
        &self,
        req: ProviderRequest,
        cancel: CancellationToken,
    ) -> Result<EventStream, AiError>;
}

/// Convert an in-memory sequence of events into a cancellation-aware [`EventStream`].
///
/// Checks `cancel` before yielding each item; once cancelled it emits a single
/// `Err(AiError::Cancelled)` and terminates the stream cleanly.
pub fn stream_from_events(
    events: Vec<Result<StreamEvent, AiError>>,
    cancel: CancellationToken,
) -> EventStream {
    let iter = events.into_iter();
    Box::pin(futures::stream::unfold(
        (iter, cancel, false),
        |(mut iter, cancel, terminated)| async move {
            if terminated {
                return None;
            }
            if cancel.is_cancelled() {
                return Some((Err(AiError::Cancelled), (iter, cancel, true)));
            }
            let next = iter.next()?;
            Some((next, (iter, cancel, false)))
        },
    ))
}

/// Parse a non-negative integer or decimal `Retry-After` HTTP header (in seconds) into
/// milliseconds, rounding sub-millisecond fractions upward and saturating on overflow.
pub(crate) fn parse_retry_after_ms(headers: &HeaderMap) -> Option<u64> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    let (int_part, frac_part) = if let Some((i, f)) = raw.split_once('.') {
        if i.is_empty()
            || f.is_empty()
            || !i.bytes().all(|b| b.is_ascii_digit())
            || !f.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        (i, f)
    } else {
        if !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        (raw, "")
    };
    let secs: u64 = int_part.parse().ok()?;
    let mut frac_ms: u64 = 0;
    let mut scale: u64 = 100;
    let mut has_sub_ms_nonzero = false;
    for &byte in frac_part.as_bytes() {
        let digit = u64::from(byte - b'0');
        if scale > 0 {
            frac_ms = frac_ms.saturating_add(digit.saturating_mul(scale));
            scale /= 10;
        } else if digit != 0 {
            has_sub_ms_nonzero = true;
        }
    }
    if has_sub_ms_nonzero {
        frac_ms = frac_ms.saturating_add(1);
    }
    Some(secs.saturating_mul(1_000).saturating_add(frac_ms))
}

#[cfg(test)]
mod tests {
    use reqwest::header::HeaderValue;

    use super::*;

    fn headers_with(val: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(RETRY_AFTER, HeaderValue::from_str(val).expect("header"));
        h
    }

    #[test]
    fn audit2_parse_retry_after_supports_decimal_seconds() {
        assert_eq!(parse_retry_after_ms(&headers_with("2")), Some(2_000));
        assert_eq!(parse_retry_after_ms(&headers_with("1.5")), Some(1_500));
        assert_eq!(parse_retry_after_ms(&headers_with("0.25")), Some(250));
        assert_eq!(parse_retry_after_ms(&headers_with("-1")), None);
        assert_eq!(parse_retry_after_ms(&headers_with("NaN")), None);
        assert_eq!(parse_retry_after_ms(&headers_with("inf")), None);
    }
}
