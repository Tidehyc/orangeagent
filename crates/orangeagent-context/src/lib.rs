//! `orangeagent-context` — Prompt-Cache-first context engine:
//! 1. Entry-point Spill-to-Disk artifact pointer (>30KB / >500 lines)
//! 2. Static Prefix Contract & Drift Guard
//! 3. 75% High-Watermark Atomic Closure Compaction (0 orphaned `tool_call_id`s)

pub mod assembler;
pub mod compaction;
pub mod error;
pub mod prefix;
pub mod spill;
pub mod tokens;

pub use assembler::{AssembledContext, ContextAssembler};
pub use compaction::{
    ClosureViolation, CompactionConfig, CompactionOutcome, CompactionRecord, CompactionSummarizer,
    CompactionSummary, DEFAULT_CACHE_EXPIRY_SECS, DEFAULT_PROTECTED_TAIL_RATIO,
    DEFAULT_WATERMARK_RATIO, DeterministicFallbackSummarizer, LlmCompactionSummarizer,
    MAX_CONSECUTIVE_COMPACTION_FAILURES, ResilientCompactionSummarizer, compact_if_needed,
    compact_if_needed_with_reserve, dehydrate_tail_group_for_ptl, find_atomic_split_index,
    is_compaction_summary_message, merge_deterministic_compaction_artifacts,
    merge_deterministic_modified_files, micro_compact_if_cache_expired, micro_compact_messages,
    partition_atomic_groups, truncate_head_for_ptl_retry, validate_tool_call_closure,
};
pub use error::ContextError;
pub use prefix::{
    ForkPrefixFingerprint, PrefixCheck, PrefixFingerprint, PrefixGuard,
    SYSTEM_PROMPT_DYNAMIC_BOUNDARY, SkillSummary, StaticPrefixSpec, SystemPromptParts,
    attach_dynamic_reminder, compose_system_prompt_with_boundary, detect_volatile_system_prompt,
    split_system_prompt,
};
pub use spill::{
    DEFAULT_HEAD_LINES, DEFAULT_MAX_INLINE_BYTES, DEFAULT_MAX_INLINE_LINES, DEFAULT_TAIL_LINES,
    DEFAULT_TURN_TOOL_BUDGET_BYTES, SpillConfig, SpillOutcome, TurnToolOutputItem,
    enforce_turn_tool_result_budget, spill_tool_output,
};
pub use tokens::{
    DEFAULT_OUTPUT_RESERVE_TOKENS, available_message_budget, estimate_block_tokens,
    estimate_message_tokens, estimate_messages_tokens, estimate_request_tokens,
    estimate_system_tokens, estimate_text_tokens, estimate_tools_tokens,
};
