use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ProviderFamily;

/// Anthropic Messages API allows at most 4 explicit `cache_control` breakpoints per request.
pub const MAX_ANTHROPIC_CACHE_BREAKPOINTS: usize = 4;

/// Sentinel separating the globally cacheable static system prompt prefix from
/// per-session/per-turn dynamic context (workspace environment, memory index, MCP status).
///
/// Content before this boundary receives Anthropic's `SystemEnd` `cache_control` breakpoint;
/// content after this marker is emitted in a separate uncached block (`cache_control: None`).
pub const SYSTEM_PROMPT_DYNAMIC_BOUNDARY: &str = "<!-- SYSTEM_PROMPT_DYNAMIC_BOUNDARY -->";

/// Static and dynamic slices parsed from a single `system` prompt string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemPromptParts<'a> {
    pub static_part: Option<&'a str>,
    pub dynamic_part: Option<&'a str>,
    pub has_boundary: bool,
}

/// Split `system` at [`SYSTEM_PROMPT_DYNAMIC_BOUNDARY`] (first occurrence) into static and
/// dynamic sections. When the boundary is absent, the entire non-empty prompt is static.
pub fn split_system_prompt(system: &str) -> SystemPromptParts<'_> {
    let Some((raw_static, raw_dynamic)) = system.split_once(SYSTEM_PROMPT_DYNAMIC_BOUNDARY) else {
        return SystemPromptParts {
            static_part: (!system.trim().is_empty()).then_some(system),
            dynamic_part: None,
            has_boundary: false,
        };
    };

    let static_part = (!raw_static.trim().is_empty()).then(|| raw_static.trim_end());
    let dynamic_part = (!raw_dynamic.trim().is_empty()).then(|| raw_dynamic.trim());
    SystemPromptParts {
        static_part,
        dynamic_part,
        has_boundary: true,
    }
}

/// Strip [`SYSTEM_PROMPT_DYNAMIC_BOUNDARY`] and join non-empty sections for providers
/// that take a single system prompt string without per-block `cache_control`.
pub fn strip_system_prompt_boundary(system: &str) -> Cow<'_, str> {
    if !system.contains(SYSTEM_PROMPT_DYNAMIC_BOUNDARY) {
        return Cow::Borrowed(system);
    }
    let parts = split_system_prompt(system);
    match (parts.static_part, parts.dynamic_part) {
        (Some(s), Some(d)) => Cow::Owned(format!("{s}\n\n{d}")),
        (Some(s), None) => Cow::Borrowed(s),
        (None, Some(d)) => Cow::Borrowed(d),
        (None, None) => Cow::Borrowed(""),
    }
}

/// Prompt cache retention TTL supported by Anthropic's explicit `cache_control`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheTtl {
    /// Standard 5-minute ephemeral cache (default, no extra beta header required).
    #[default]
    Ephemeral5m,
    /// Extended 1-hour ephemeral cache (requires `extended-cache-ttl-2025-04-11` beta header).
    Ephemeral1h,
}

impl CacheTtl {
    /// Serialize into Anthropic's wire `cache_control` object.
    pub fn to_anthropic_json(self) -> Value {
        match self {
            Self::Ephemeral5m => json!({ "type": "ephemeral" }),
            Self::Ephemeral1h => json!({ "type": "ephemeral", "ttl": "1h" }),
        }
    }

    /// Whether this TTL requires Anthropic's extended-cache-ttl beta header.
    pub fn requires_extended_ttl_beta(self) -> bool {
        matches!(self, Self::Ephemeral1h)
    }
}

/// Canonical four-breakpoint placement slots for Anthropic prompt caching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBreakpointSlot {
    /// End of the static `tools` schema array.
    ToolsEnd,
    /// End of the static `system` prompt blocks.
    SystemEnd,
    /// Penultimate cacheable history turn (anchors prior prefix while tail grows).
    HistoryPenultimate,
    /// Latest cacheable history turn (maximizes hit on next turn's incremental append).
    HistoryLatest,
}

/// Concrete cache breakpoint placement plan for a single request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachePlan {
    pub ttl: CacheTtl,
    pub mark_last_tool: bool,
    pub mark_system: bool,
    /// Up to 2 ascending indices into the serialized `wire_messages` array.
    pub message_indices: Vec<usize>,
}

impl CachePlan {
    /// Produce a no-op cache plan with 0 breakpoints.
    pub fn disabled() -> Self {
        Self {
            ttl: CacheTtl::default(),
            mark_last_tool: false,
            mark_system: false,
            message_indices: Vec::new(),
        }
    }

    /// Build Anthropic's canonical up-to-4-breakpoint rolling cache plan.
    ///
    /// Layout:
    /// 1. Last tool definition (`ToolsEnd`, if `has_tools`)
    /// 2. Last system block (`SystemEnd`, if `has_system`)
    /// 3. Last up to 2 cacheable message turns in ascending order (`HistoryPenultimate`, `HistoryLatest`)
    pub fn for_anthropic(
        has_tools: bool,
        has_system: bool,
        cacheable_message_indices: &[usize],
        ttl: CacheTtl,
    ) -> Self {
        let len = cacheable_message_indices.len();
        let start = len.saturating_sub(2);
        let message_indices = cacheable_message_indices[start..].to_vec();

        let plan = Self {
            ttl,
            mark_last_tool: has_tools,
            mark_system: has_system,
            message_indices,
        };
        debug_assert!(plan.total_breakpoints() <= MAX_ANTHROPIC_CACHE_BREAKPOINTS);
        plan
    }

    /// Total number of `cache_control` markers this plan will emit.
    pub fn total_breakpoints(&self) -> usize {
        usize::from(self.mark_last_tool)
            + usize::from(self.mark_system)
            + self.message_indices.len()
    }

    /// Return the ordered list of active breakpoint slots in this plan.
    pub fn slots(&self) -> Vec<CacheBreakpointSlot> {
        let mut out = Vec::with_capacity(self.total_breakpoints());
        if self.mark_last_tool {
            out.push(CacheBreakpointSlot::ToolsEnd);
        }
        if self.mark_system {
            out.push(CacheBreakpointSlot::SystemEnd);
        }
        match self.message_indices.len() {
            0 => {}
            1 => out.push(CacheBreakpointSlot::HistoryLatest),
            _ => {
                out.push(CacheBreakpointSlot::HistoryPenultimate);
                out.push(CacheBreakpointSlot::HistoryLatest);
            }
        }
        out
    }
}

/// Whether the given [`ProviderFamily`] uses explicit `cache_control` markers in requests.
pub fn supports_explicit_cache_control(family: ProviderFamily) -> bool {
    matches!(family, ProviderFamily::Anthropic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_places_up_to_four_breakpoints_in_canonical_order() {
        let p0 = CachePlan::for_anthropic(true, true, &[], CacheTtl::Ephemeral5m);
        assert_eq!(p0.total_breakpoints(), 2);
        assert_eq!(p0.message_indices, Vec::<usize>::new());
        assert_eq!(
            p0.slots(),
            vec![
                CacheBreakpointSlot::ToolsEnd,
                CacheBreakpointSlot::SystemEnd
            ]
        );

        let p1 = CachePlan::for_anthropic(true, true, &[2], CacheTtl::Ephemeral5m);
        assert_eq!(p1.total_breakpoints(), 3);
        assert_eq!(p1.message_indices, vec![2]);
        assert_eq!(
            p1.slots(),
            vec![
                CacheBreakpointSlot::ToolsEnd,
                CacheBreakpointSlot::SystemEnd,
                CacheBreakpointSlot::HistoryLatest,
            ]
        );

        let p2 = CachePlan::for_anthropic(true, true, &[0, 3], CacheTtl::Ephemeral5m);
        assert_eq!(p2.total_breakpoints(), 4);
        assert_eq!(p2.message_indices, vec![0, 3]);

        let p5 = CachePlan::for_anthropic(true, true, &[0, 1, 2, 4, 7], CacheTtl::Ephemeral1h);
        assert_eq!(p5.total_breakpoints(), MAX_ANTHROPIC_CACHE_BREAKPOINTS);
        assert_eq!(p5.message_indices, vec![4, 7]);
        assert_eq!(
            p5.slots(),
            vec![
                CacheBreakpointSlot::ToolsEnd,
                CacheBreakpointSlot::SystemEnd,
                CacheBreakpointSlot::HistoryPenultimate,
                CacheBreakpointSlot::HistoryLatest,
            ]
        );

        let no_tools = CachePlan::for_anthropic(false, false, &[1, 2, 3], CacheTtl::Ephemeral5m);
        assert_eq!(no_tools.total_breakpoints(), 2);
        assert_eq!(no_tools.message_indices, vec![2, 3]);
    }

    #[test]
    fn disabled_plan_and_ttl_serialization() {
        let disabled = CachePlan::disabled();
        assert_eq!(disabled.total_breakpoints(), 0);
        assert_eq!(disabled.slots(), Vec::<CacheBreakpointSlot>::new());

        assert_eq!(
            CacheTtl::Ephemeral5m.to_anthropic_json(),
            json!({ "type": "ephemeral" })
        );
        assert!(!CacheTtl::Ephemeral5m.requires_extended_ttl_beta());

        assert_eq!(
            CacheTtl::Ephemeral1h.to_anthropic_json(),
            json!({ "type": "ephemeral", "ttl": "1h" })
        );
        assert!(CacheTtl::Ephemeral1h.requires_extended_ttl_beta());

        assert!(supports_explicit_cache_control(ProviderFamily::Anthropic));
        assert!(!supports_explicit_cache_control(ProviderFamily::OpenAiChat));
        assert!(!supports_explicit_cache_control(
            ProviderFamily::OpenAiResponses
        ));
        assert!(!supports_explicit_cache_control(ProviderFamily::Gemini));
    }

    #[test]
    fn split_system_prompt_handles_boundary_and_empty_segments() {
        let plain = split_system_prompt("Static prompt only");
        assert_eq!(plain.static_part, Some("Static prompt only"));
        assert_eq!(plain.dynamic_part, None);
        assert!(!plain.has_boundary);
        assert_eq!(
            strip_system_prompt_boundary("Static prompt only").as_ref(),
            "Static prompt only"
        );

        let both = format!(
            "Static prompt\n\n{SYSTEM_PROMPT_DYNAMIC_BOUNDARY}\n\nEnv: /ws\nMCP: 2 servers"
        );
        let split_both = split_system_prompt(&both);
        assert_eq!(split_both.static_part, Some("Static prompt"));
        assert_eq!(split_both.dynamic_part, Some("Env: /ws\nMCP: 2 servers"));
        assert!(split_both.has_boundary);
        assert_eq!(
            strip_system_prompt_boundary(&both).as_ref(),
            "Static prompt\n\nEnv: /ws\nMCP: 2 servers"
        );

        let dyn_only = format!("{SYSTEM_PROMPT_DYNAMIC_BOUNDARY}\n\nDynamic only");
        let split_dyn = split_system_prompt(&dyn_only);
        assert_eq!(split_dyn.static_part, None);
        assert_eq!(split_dyn.dynamic_part, Some("Dynamic only"));
        assert!(split_dyn.has_boundary);
        assert_eq!(
            strip_system_prompt_boundary(&dyn_only).as_ref(),
            "Dynamic only"
        );

        let static_trailing = format!("Static prompt\n\n{SYSTEM_PROMPT_DYNAMIC_BOUNDARY}\n\n");
        let split_trailing = split_system_prompt(&static_trailing);
        assert_eq!(split_trailing.static_part, Some("Static prompt"));
        assert_eq!(split_trailing.dynamic_part, None);
        assert!(split_trailing.has_boundary);
        assert_eq!(
            strip_system_prompt_boundary(&static_trailing).as_ref(),
            "Static prompt"
        );
    }
}
