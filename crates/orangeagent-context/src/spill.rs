use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::ContextError;

/// Default inline byte cap before spilling full tool output to disk (`30 KB`).
pub const DEFAULT_MAX_INLINE_BYTES: usize = 30 * 1024;
/// Default aggregate per-turn tool output byte budget before largest-first spilling (`200 KB`).
pub const DEFAULT_TURN_TOOL_BUDGET_BYTES: usize = 200 * 1024;
/// Default inline line cap before spilling full tool output to disk (`500` lines).
pub const DEFAULT_MAX_INLINE_LINES: usize = 500;
/// Default head lines preserved in the inline pointer preview.
pub const DEFAULT_HEAD_LINES: usize = 80;
/// Default tail lines preserved in the inline pointer preview.
pub const DEFAULT_TAIL_LINES: usize = 80;

const SINGLE_LINE_HEAD_BYTES: usize = 2_048;
const SINGLE_LINE_TAIL_BYTES: usize = 2_048;

/// Policy controlling entry-point Spill-to-Disk of large tool outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpillConfig {
    pub max_inline_bytes: usize,
    pub max_inline_lines: usize,
    pub head_lines: usize,
    pub tail_lines: usize,
}

impl Default for SpillConfig {
    fn default() -> Self {
        Self {
            max_inline_bytes: DEFAULT_MAX_INLINE_BYTES,
            max_inline_lines: DEFAULT_MAX_INLINE_LINES,
            head_lines: DEFAULT_HEAD_LINES,
            tail_lines: DEFAULT_TAIL_LINES,
        }
    }
}

/// Result of passing a tool output through the Spill-to-Disk gate before enqueueing.
///
/// Once spilled and formatted, `inline_content` is immutable for the rest of the
/// conversation, preserving Prompt Cache prefixes 100%.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillOutcome {
    pub inline_content: String,
    pub spilled_path: Option<PathBuf>,
    pub original_bytes: usize,
    pub original_lines: usize,
}

/// Spill oversized tool outputs (`> max_inline_bytes` or `> max_inline_lines`) atomically
/// to `<artifacts_root>/<safe_turn_id>/<safe_call_id>.txt` and return a bounded
/// head+tail preview with an explicit inspection pointer.
pub fn spill_tool_output(
    artifacts_root: &Path,
    turn_id: &str,
    call_id: &str,
    raw_output: &str,
    config: &SpillConfig,
) -> Result<SpillOutcome, ContextError> {
    let original_bytes = raw_output.len();
    let lines: Vec<&str> = raw_output.lines().collect();
    let original_lines = lines.len();

    if original_bytes <= config.max_inline_bytes && original_lines <= config.max_inline_lines {
        return Ok(SpillOutcome {
            inline_content: raw_output.to_string(),
            spilled_path: None,
            original_bytes,
            original_lines,
        });
    }

    let safe_turn = sanitize_segment(turn_id);
    let safe_call = sanitize_segment(call_id);
    let target_dir = artifacts_root.join(safe_turn);
    fs::create_dir_all(&target_dir)?;

    let target_path = target_dir.join(format!("{safe_call}.txt"));
    atomic_write(&target_path, raw_output.as_bytes())?;

    let preview = build_preview(raw_output, &lines, &target_path, config);
    Ok(SpillOutcome {
        inline_content: preview,
        spilled_path: Some(target_path),
        original_bytes,
        original_lines,
    })
}

/// Single tool result candidate evaluated by [`enforce_turn_tool_result_budget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnToolOutputItem {
    pub call_id: String,
    pub tool_name: String,
    pub content: String,
}

/// Enforce an aggregate per-turn byte budget across all tool outputs in a turn by
/// spilling the largest eligible outputs to disk first.
///
/// Exempts `read` outputs (to prevent read/spill loops) and outputs already replaced
/// by a spill pointer. Returns the number of items spilled by this pass.
pub fn enforce_turn_tool_result_budget(
    artifacts_root: &Path,
    turn_id: &str,
    items: &mut [TurnToolOutputItem],
    turn_budget_bytes: usize,
    config: &SpillConfig,
) -> Result<usize, ContextError> {
    let mut total_bytes: usize = items.iter().map(|it| it.content.len()).sum();
    if total_bytes <= turn_budget_bytes {
        return Ok(0);
    }

    let mut candidate_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            (item.tool_name != "read"
                && !item.content.is_empty()
                && !item.content.contains("[Full output saved to "))
            .then_some(idx)
        })
        .collect();
    candidate_indices.sort_by(|&a, &b| {
        items[b]
            .content
            .len()
            .cmp(&items[a].content.len())
            .then(a.cmp(&b))
    });

    let mut spilled_count = 0usize;
    let safe_turn = sanitize_segment(turn_id);
    let target_dir = artifacts_root.join(safe_turn);

    for idx in candidate_indices {
        if total_bytes <= turn_budget_bytes {
            break;
        }
        let old_len = items[idx].content.len();
        if old_len <= SINGLE_LINE_HEAD_BYTES + SINGLE_LINE_TAIL_BYTES {
            continue;
        }
        fs::create_dir_all(&target_dir)?;
        let safe_call = sanitize_segment(&items[idx].call_id);
        let target_path = target_dir.join(format!("{safe_call}.txt"));
        atomic_write(&target_path, items[idx].content.as_bytes())?;

        let compact_cfg = SpillConfig {
            max_inline_bytes: config.max_inline_bytes,
            max_inline_lines: config.max_inline_lines,
            head_lines: config.head_lines.min(16),
            tail_lines: config.tail_lines.min(16),
        };
        let lines: Vec<&str> = items[idx].content.lines().collect();
        let mut preview = build_preview(&items[idx].content, &lines, &target_path, &compact_cfg);
        if preview.len() > SINGLE_LINE_HEAD_BYTES + SINGLE_LINE_TAIL_BYTES + 512 {
            // Fall back to byte-bounded head+tail preview when lines themselves are wide.
            let head = utf8_prefix(&items[idx].content, SINGLE_LINE_HEAD_BYTES);
            let tail = utf8_suffix(&items[idx].content, SINGLE_LINE_TAIL_BYTES);
            let omitted = old_len.saturating_sub(head.len() + tail.len());
            preview = format!(
                "{head}\n... [omitted {omitted} bytes / {old_len} total bytes] ...\n{tail}\n\n[Full output saved to {}, use read/grep to inspect]",
                target_path.display()
            );
        }

        if preview.len() < old_len {
            total_bytes = total_bytes.saturating_sub(old_len - preview.len());
            items[idx].content = preview;
            spilled_count += 1;
        }
    }

    Ok(spilled_count)
}

fn sanitize_segment(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

fn atomic_write(target: &Path, bytes: &[u8]) -> Result<(), ContextError> {
    static NEXT_SPILL_TMP_NONCE: AtomicU64 = AtomicU64::new(0);
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact.txt");
    let nonce = NEXT_SPILL_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = target.with_file_name(format!("{file_name}.{}.{nonce}.tmp", std::process::id()));

    let mut file = File::create(&tmp_path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp_path, target)?;
    Ok(())
}

fn build_preview(
    raw_output: &str,
    lines: &[&str],
    target_path: &Path,
    config: &SpillConfig,
) -> String {
    let total_lines = lines.len();
    let total_bytes = raw_output.len();
    let pointer = format!(
        "[Full output saved to {}, use read/grep to inspect]",
        target_path.display()
    );

    if total_lines > config.head_lines + config.tail_lines {
        let head = lines[..config.head_lines].join("\n");
        let tail_start = total_lines.saturating_sub(config.tail_lines);
        let tail = lines[tail_start..].join("\n");
        let omitted = total_lines.saturating_sub(config.head_lines + config.tail_lines);
        let line_preview = format!(
            "{head}\n... [omitted {omitted} lines / {total_bytes} total bytes] ...\n{tail}\n\n{pointer}"
        );
        if line_preview.len()
            <= config
                .max_inline_bytes
                .max(SINGLE_LINE_HEAD_BYTES + SINGLE_LINE_TAIL_BYTES + 512)
        {
            return line_preview;
        }
    }

    let head = utf8_prefix(raw_output, SINGLE_LINE_HEAD_BYTES);
    let tail = utf8_suffix(raw_output, SINGLE_LINE_TAIL_BYTES);
    let omitted_bytes = total_bytes.saturating_sub(head.len() + tail.len());
    format!(
        "{head}\n... [omitted {omitted_bytes} bytes / {total_bytes} total bytes] ...\n{tail}\n\n{pointer}"
    )
}

pub(crate) fn utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub(crate) fn utf8_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn small_output_passes_through_without_creating_artifact() {
        let dir = TempDir::new().expect("tempdir");
        let raw = "line 1\nline 2\nline 3";
        let outcome = spill_tool_output(dir.path(), "t1", "c1", raw, &SpillConfig::default())
            .expect("small pass-through");

        assert_eq!(outcome.inline_content, raw);
        assert!(outcome.spilled_path.is_none());
        assert_eq!(outcome.original_lines, 3);
    }

    #[test]
    fn large_bytes_or_lines_spills_atomically_with_80_head_and_80_tail_pointer() {
        let dir = TempDir::new().expect("tempdir");
        let cfg = SpillConfig::default();

        // Case 1: 600 lines (> 500 line threshold) + hostile path-traversal segments
        let many_lines: String = (1..=600)
            .map(|i| format!("line-{i:04}: payload"))
            .collect::<Vec<_>>()
            .join("\n");
        let outcome = spill_tool_output(dir.path(), "../../turn/1", "../call:9", &many_lines, &cfg)
            .expect("spill many lines");

        let spilled = outcome.spilled_path.expect("spilled file created");
        assert!(spilled.starts_with(dir.path()));
        assert_eq!(
            std::fs::read_to_string(&spilled).expect("read artifact"),
            many_lines
        );
        assert!(outcome.inline_content.contains("line-0080: payload"));
        assert!(!outcome.inline_content.contains("line-0081: payload"));
        assert!(outcome.inline_content.contains("omitted 440 lines"));
        assert!(outcome.inline_content.contains("line-0521: payload"));
        assert!(!outcome.inline_content.contains("line-0520: payload"));
        assert!(outcome.inline_content.contains("use read/grep to inspect"));

        // Case 2: single minified 40KB line with multi-byte UTF-8 characters (> 30KB byte threshold)
        let huge_line = "中".repeat(14_000);
        assert!(huge_line.len() > DEFAULT_MAX_INLINE_BYTES);
        let outcome2 = spill_tool_output(dir.path(), "turn_2", "call_2", &huge_line, &cfg)
            .expect("spill 1-line");
        let spilled2 = outcome2.spilled_path.expect("spilled2");
        assert_eq!(
            std::fs::read_to_string(&spilled2).expect("read artifact2"),
            huge_line
        );
        assert!(outcome2.inline_content.len() < 5_000);
        assert!(outcome2.inline_content.contains("use read/grep to inspect"));
    }

    #[test]
    fn turn_tool_budget_spills_ten_25kb_outputs_largest_first_and_exempts_read() {
        let dir = TempDir::new().expect("tempdir");
        let cfg = SpillConfig::default();

        let mut items: Vec<TurnToolOutputItem> = (1..=10)
            .map(|i| TurnToolOutputItem {
                call_id: format!("call_{i}"),
                tool_name: "bash".to_owned(),
                content: format!("item-{i:02}: {}", "x".repeat(25 * 1024)),
            })
            .collect();
        items.push(TurnToolOutputItem {
            call_id: "call_read".to_owned(),
            tool_name: "read".to_owned(),
            content: "r".repeat(25 * 1024),
        });

        let spilled = enforce_turn_tool_result_budget(
            dir.path(),
            "turn_budget",
            &mut items,
            DEFAULT_TURN_TOOL_BUDGET_BYTES,
            &cfg,
        )
        .expect("enforce budget");

        assert!(
            spilled >= 3,
            "expected >=3 largest bash outputs spilled, got {spilled}"
        );
        let non_read_bytes: usize = items
            .iter()
            .filter(|it| it.tool_name != "read")
            .map(|it| it.content.len())
            .sum();
        assert!(
            non_read_bytes <= DEFAULT_TURN_TOOL_BUDGET_BYTES,
            "non-read bytes {non_read_bytes} still exceeded budget"
        );
        let read_item = items
            .iter()
            .find(|it| it.tool_name == "read")
            .expect("read item");
        assert_eq!(read_item.content.len(), 25 * 1024);
        assert!(!read_item.content.contains("[Full output saved to "));
    }

    #[test]
    fn audit_spill_wide_multiline_output_respects_inline_byte_cap() {
        let dir = TempDir::new().expect("tempdir");
        let cfg = SpillConfig::default();
        let wide_line = "x".repeat(2048);
        let raw = (0..200)
            .map(|_| wide_line.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(raw.len() > 400_000);

        let outcome =
            spill_tool_output(dir.path(), "t_wide", "c_wide", &raw, &cfg).expect("spill wide");
        assert!(outcome.spilled_path.is_some());
        assert!(
            outcome.inline_content.len() <= cfg.max_inline_bytes,
            "inline_content leaked {} bytes (cap {})",
            outcome.inline_content.len(),
            cfg.max_inline_bytes
        );
    }

    #[test]
    fn audit_concurrent_spill_with_colliding_sanitized_ids_does_not_fail_enoent() {
        let dir = TempDir::new().expect("tempdir");
        let cfg = SpillConfig::default();
        let payload_a = "a".repeat(40_000);
        let payload_b = "b".repeat(40_000);

        let root_a = dir.path().to_path_buf();
        let root_b = dir.path().to_path_buf();
        let ta = std::thread::spawn(move || {
            for _ in 0..40 {
                spill_tool_output(&root_a, "t1", "call:1", &payload_a, &cfg)
                    .expect("thread A spill must not fail");
            }
        });
        let tb = std::thread::spawn(move || {
            for _ in 0..40 {
                spill_tool_output(&root_b, "t1", "call/1", &payload_b, &cfg)
                    .expect("thread B spill must not fail");
            }
        });
        ta.join().expect("thread A join");
        tb.join().expect("thread B join");
    }
}
