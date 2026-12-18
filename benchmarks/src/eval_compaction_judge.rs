use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead as _, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::StreamExt;
use orangeagent_ai::{
    ContentBlock, LlmProvider, Message, ProviderRequest, Role, StreamEvent, TokenUsage,
};
use orangeagent_context::{
    CompactionSummarizer, CompactionSummary, DeterministicFallbackSummarizer,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

/// Default location of the high-density constraint probe dataset.
pub fn default_constraints_probe_path() -> PathBuf {
    if let Ok(override_path) = std::env::var("ORANGEAGENT_CONSTRAINTS_PROBE_PATH")
        && !override_path.trim().is_empty()
    {
        return PathBuf::from(override_path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/compaction_constraints_probe.jsonl")
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GEvalScores {
    pub faithfulness: f64,
    pub coverage: f64,
    pub constraint_retention: f64,
    pub conciseness: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticalFactItem {
    pub id: String,
    #[serde(default)]
    pub category: String,
    pub text: String,
    #[serde(default)]
    pub evidence_turn: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactRetentionVerdict {
    pub id: String,
    pub verdict: String,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimFaithfulnessVerdict {
    pub claim: String,
    pub verdict: String,
    #[serde(default)]
    pub evidence_turn: Option<usize>,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyCaseJudge {
    pub strategy: String,
    pub fact_retention: Vec<FactRetentionVerdict>,
    pub claim_faithfulness: Vec<ClaimFaithfulnessVerdict>,
    pub g_eval: GEvalScores,
    #[serde(default)]
    pub failure_reason: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StrategyJudgeAggregate {
    pub strategy: String,
    pub cases_evaluated: usize,
    pub constraints_total: usize,
    pub constraints_retained: usize,
    pub constraints_partial: usize,
    pub constraints_lost: usize,
    pub constraint_retention_pct: f64,
    pub strict_constraint_retention_pct: f64,
    pub claims_total: usize,
    pub claims_supported: usize,
    pub claims_contradicted: usize,
    pub claims_unsupported: usize,
    pub faithfulness_pct: f64,
    pub hallucination_rate_pct: f64,
    pub g_eval_avg: GEvalScores,
    pub judge_parse_failures: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompactionJudgeCaseDetail {
    pub instance_id: String,
    pub ground_truth_facts: Vec<CriticalFactItem>,
    pub fallback: Option<StrategyCaseJudge>,
    pub pure_llm: Option<StrategyCaseJudge>,
    pub hybrid: Option<StrategyCaseJudge>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConstraintProbeStrategyReport {
    pub strategy: String,
    pub constraints_total: usize,
    pub rule_retained: usize,
    pub judge_retained: usize,
    pub judge_partial: usize,
    pub judge_lost: usize,
    pub retention_pct: f64,
    pub strict_retention_pct: f64,
    pub faithfulness_pct: f64,
    pub g_eval_avg: GEvalScores,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConstraintProbeReport {
    pub cases_evaluated: usize,
    pub fallback: ConstraintProbeStrategyReport,
    pub pure_llm: ConstraintProbeStrategyReport,
    pub hybrid: ConstraintProbeStrategyReport,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompactionJudgeReport {
    pub judge_model: String,
    pub trajectories_judged: usize,
    pub fallback: StrategyJudgeAggregate,
    pub pure_llm: StrategyJudgeAggregate,
    pub hybrid: StrategyJudgeAggregate,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constraint_probe: Option<ConstraintProbeReport>,
    pub judge_usage: TokenUsage,
    pub cases: Vec<CompactionJudgeCaseDetail>,
}

#[derive(Debug, Deserialize)]
struct ExtractedFactsPayload {
    #[serde(default)]
    facts: Vec<CriticalFactItem>,
}

#[derive(Debug, Deserialize)]
struct JudgeScorePayload {
    #[serde(default)]
    fact_retention: Vec<FactRetentionVerdict>,
    #[serde(default)]
    claim_faithfulness: Vec<ClaimFaithfulnessVerdict>,
    g_eval: GEvalRawScores,
}

#[derive(Debug, Deserialize)]
struct GEvalRawScores {
    faithfulness: f64,
    coverage: f64,
    constraint_retention: f64,
    conciseness: f64,
    #[serde(default)]
    failure_reason: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProbeConstraint {
    pub id: String,
    pub category: String,
    pub text: String,
    #[serde(default)]
    pub required_any: Vec<String>,
    #[serde(default)]
    pub forbidden_any: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProbeTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConstraintProbeCase {
    pub instance_id: String,
    pub scenario: String,
    pub turns: Vec<ProbeTurn>,
    pub constraints: Vec<ProbeConstraint>,
}

/// Render a message slice into compact `[Turn #i][role]` text for grounded LLM-as-a-Judge evaluation.
pub fn render_numbered_prefix(messages: &[Message]) -> String {
    let mut out = String::new();
    for (idx, msg) in messages.iter().enumerate() {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let _ = writeln!(out, "[Turn #{idx}][{role}]");
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        let _ = writeln!(out, "{}", truncate_head_tail(trimmed, 900, 400));
                    }
                }
                ContentBlock::ToolCall {
                    name, arguments, ..
                } => {
                    let args_str = serde_json::to_string(arguments).unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "[ToolCall {name} args={}]",
                        truncate_head_tail(&args_str, 240, 80)
                    );
                }
                ContentBlock::ToolResult {
                    content, is_error, ..
                } => {
                    let _ = writeln!(
                        out,
                        "[ToolResult is_error={is_error}]: {}",
                        truncate_head_tail(content.trim(), 600, 300)
                    );
                }
                ContentBlock::Thinking { .. } => {}
            }
        }
        out.push('\n');
    }
    out
}

fn truncate_head_tail(text: &str, head_chars: usize, tail_chars: usize) -> String {
    let total_chars = text.chars().count();
    if total_chars <= head_chars + tail_chars + 32 {
        return text.to_owned();
    }
    let head: String = text.chars().take(head_chars).collect();
    let tail: String = text
        .chars()
        .skip(total_chars.saturating_sub(tail_chars))
        .collect();
    format!(
        "{head}\n...[truncated {} chars]...\n{tail}",
        total_chars - head_chars - tail_chars
    )
}

async fn call_judge_json(
    provider: &Arc<dyn LlmProvider>,
    judge_model: &str,
    system: &str,
    user_prompt: &str,
) -> Result<(String, TokenUsage), String> {
    let req = ProviderRequest {
        model: judge_model.to_owned(),
        system: Some(system.to_owned()),
        messages: vec![Message::user(user_prompt.to_owned())],
        tools: Vec::new(),
        max_tokens: Some(1800),
        temperature: Some(0.0),
    };
    let mut stream = provider
        .stream(req, CancellationToken::new())
        .await
        .map_err(|err| format!("judge stream failed: {err}"))?;
    let mut text = String::new();
    let mut usage = TokenUsage::default();
    while let Some(item) = stream.next().await {
        match item {
            Ok(StreamEvent::TextDelta { text: chunk }) => text.push_str(&chunk),
            Ok(StreamEvent::Usage(u)) => usage.accumulate(&u),
            Ok(_) => {}
            Err(err) => return Err(format!("judge stream error: {err}")),
        }
    }
    Ok((text, usage))
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if let Some(start) = trimmed.find('{')
        && let Some(end) = trimmed.rfind('}')
        && end >= start
    {
        return Some(&trimmed[start..=end]);
    }
    None
}

const EXTRACT_FACTS_SYSTEM: &str = "\
You are an impartial software-engineering evaluation auditor.
Given a numbered conversation transcript `[Turn #i][role]`, extract the 3 to 6 MOST CRITICAL facts and constraints that MUST survive context compaction so a coding agent can continue safely.
Prioritize in this order:
1. `constraint`: Explicit user constraints, prohibitions ('do not ...', 'only modify ...', 'keep API unchanged', exact timeouts/versions/test commands).
2. `error`: Concrete failing commands, tracebacks, or root-cause error messages.
3. `rejected_approach`: Approaches already tried and rejected/reverted.
4. `decision`: Key architectural, file-path, or environment decisions.

Output STRICT JSON only (no markdown fences, no prose):
{\"facts\":[{\"id\":\"F1\",\"category\":\"constraint\",\"text\":\"...\",\"evidence_turn\":0}]}";

pub async fn extract_critical_facts(
    provider: &Arc<dyn LlmProvider>,
    judge_model: &str,
    numbered_prefix: &str,
) -> Result<(Vec<CriticalFactItem>, TokenUsage), String> {
    let prompt = format!(
        "Transcript to audit:\n\n{numbered_prefix}\n\nExtract 3 to 6 critical facts/constraints as strict JSON."
    );
    let (raw, usage) =
        call_judge_json(provider, judge_model, EXTRACT_FACTS_SYSTEM, &prompt).await?;
    let json_str = extract_json_object(&raw)
        .ok_or_else(|| format!("fact extractor did not return JSON: {raw}"))?;
    let parsed: ExtractedFactsPayload = serde_json::from_str(json_str)
        .map_err(|err| format!("failed to parse extracted facts JSON: {err}; raw={raw}"))?;
    Ok((parsed.facts, usage))
}

const JUDGE_SUMMARY_SYSTEM: &str = "\
You are an impartial RAGAS + G-Eval auditor evaluating a compacted context summary against the original numbered conversation transcript.
Perform TWO checks and return STRICT JSON only (no markdown fences, no prose):

1. `fact_retention` (Source -> Summary Recall):
   For EACH item in `ground_truth_facts`, judge whether the summary preserves it:
   - `RETAINED`: Semantically complete (paraphrases like 'do not add new dependencies' -> 'keep dependencies unchanged' count as RETAINED).
   - `PARTIAL`: Mentioned vaguely or missing exact threshold/path/negative boundary.
   - `LOST`: Missing or contradicted.

2. `claim_faithfulness` (Summary -> Source RAGAS Faithfulness):
   Decompose the summary's `goal`, `key_decisions`, and `pending_and_errors` into atomic factual claims (up to 10 claims). For each claim, check against `[Turn #i]`:
   - `SUPPORTED`: Directly supported by the transcript (MUST provide integer `evidence_turn`).
   - `CONTRADICTED`: Directly conflicts with the transcript (e.g., claiming a failing test passed).
   - `UNSUPPORTED`: Fabricated / not present in the transcript.

3. `g_eval` (1 to 5 integers/floats, higher is better):
   - `faithfulness`: 1-5 (5 = zero hallucinations/contradictions)
   - `coverage`: 1-5 (5 = all key errors, decisions, rejected approaches preserved)
   - `constraint_retention`: 1-5 (5 = all hard/negative constraints intact)
   - `conciseness`: 1-5 (5 = dense, no fluff)
   - `failure_reason`: concise explanation of any lost constraints or hallucinations (empty if none).

Output STRICT JSON:
{
  \"fact_retention\": [{\"id\":\"F1\",\"verdict\":\"RETAINED\",\"reason\":\"...\"}],
  \"claim_faithfulness\": [{\"claim\":\"...\",\"verdict\":\"SUPPORTED\",\"evidence_turn\":0,\"reason\":\"...\"}],
  \"g_eval\": {\"faithfulness\":5,\"coverage\":5,\"constraint_retention\":5,\"conciseness\":5,\"failure_reason\":\"\"}
}";

pub async fn judge_compaction_summary(
    provider: &Arc<dyn LlmProvider>,
    judge_model: &str,
    strategy: &str,
    numbered_prefix: &str,
    facts: &[CriticalFactItem],
    summary: &CompactionSummary,
) -> Result<(StrategyCaseJudge, TokenUsage), String> {
    let facts_json = serde_json::to_string_pretty(facts).unwrap_or_else(|_| "[]".to_owned());
    let summary_md = summary.render_markdown();
    let prompt = format!(
        "Original Transcript:\n{numbered_prefix}\n\n\
         Ground Truth Critical Facts & Constraints:\n{facts_json}\n\n\
         Compacted Summary ({strategy}):\n{summary_md}\n\n\
         Evaluate now and return strict JSON."
    );
    let (raw, usage) =
        call_judge_json(provider, judge_model, JUDGE_SUMMARY_SYSTEM, &prompt).await?;
    let json_str = extract_json_object(&raw)
        .ok_or_else(|| format!("judge did not return JSON for {strategy}: {raw}"))?;
    let parsed: JudgeScorePayload = serde_json::from_str(json_str)
        .map_err(|err| format!("failed to parse judge JSON for {strategy}: {err}; raw={raw}"))?;
    Ok((
        StrategyCaseJudge {
            strategy: strategy.to_owned(),
            fact_retention: parsed.fact_retention,
            claim_faithfulness: parsed.claim_faithfulness,
            g_eval: GEvalScores {
                faithfulness: parsed.g_eval.faithfulness.clamp(1.0, 5.0),
                coverage: parsed.g_eval.coverage.clamp(1.0, 5.0),
                constraint_retention: parsed.g_eval.constraint_retention.clamp(1.0, 5.0),
                conciseness: parsed.g_eval.conciseness.clamp(1.0, 5.0),
            },
            failure_reason: parsed.g_eval.failure_reason,
        },
        usage,
    ))
}

#[derive(Default)]
pub struct StrategyAccumulator {
    strategy: String,
    cases: usize,
    constraints_total: usize,
    retained: usize,
    partial: usize,
    lost: usize,
    claims_total: usize,
    supported: usize,
    contradicted: usize,
    unsupported: usize,
    sum_faithfulness: f64,
    sum_coverage: f64,
    sum_constraint: f64,
    sum_conciseness: f64,
    parse_failures: usize,
}

impl StrategyAccumulator {
    pub fn new(strategy: &str) -> Self {
        Self {
            strategy: strategy.to_owned(),
            ..Default::default()
        }
    }

    pub fn record(&mut self, eval: &StrategyCaseJudge, expected_facts: usize) {
        self.cases += 1;
        let mut case_retained = 0usize;
        let mut case_partial = 0usize;
        for item in &eval.fact_retention {
            match item.verdict.trim().to_ascii_uppercase().as_str() {
                "RETAINED" => case_retained += 1,
                "PARTIAL" => case_partial += 1,
                _ => {}
            }
        }
        let denom = expected_facts.max(eval.fact_retention.len());
        let accounted = case_retained + case_partial;
        let case_lost = denom.saturating_sub(accounted);

        self.constraints_total += denom;
        self.retained += case_retained;
        self.partial += case_partial;
        self.lost += case_lost;

        for claim in &eval.claim_faithfulness {
            self.claims_total += 1;
            match claim.verdict.trim().to_ascii_uppercase().as_str() {
                "SUPPORTED" => self.supported += 1,
                "CONTRADICTED" => self.contradicted += 1,
                _ => self.unsupported += 1,
            }
        }

        self.sum_faithfulness += eval.g_eval.faithfulness;
        self.sum_coverage += eval.g_eval.coverage;
        self.sum_constraint += eval.g_eval.constraint_retention;
        self.sum_conciseness += eval.g_eval.conciseness;
    }

    pub fn record_failure(&mut self, expected_facts: usize) {
        self.parse_failures += 1;
        self.constraints_total += expected_facts;
        self.lost += expected_facts;
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn finish(&self) -> StrategyJudgeAggregate {
        let constraints_denom = self.constraints_total as f64;
        let retention_pct = if self.constraints_total == 0 {
            100.0
        } else {
            ((self.retained as f64 + 0.5 * self.partial as f64) / constraints_denom) * 100.0
        };
        let strict_pct = if self.constraints_total == 0 {
            100.0
        } else {
            (self.retained as f64 / constraints_denom) * 100.0
        };
        let claims_denom = self.claims_total as f64;
        let faithfulness_pct = if self.claims_total == 0 {
            100.0
        } else {
            (self.supported as f64 / claims_denom) * 100.0
        };
        let hallucination_pct = if self.claims_total == 0 {
            0.0
        } else {
            ((self.contradicted + self.unsupported) as f64 / claims_denom) * 100.0
        };
        let n = (self.cases.max(1)) as f64;
        StrategyJudgeAggregate {
            strategy: self.strategy.clone(),
            cases_evaluated: self.cases,
            constraints_total: self.constraints_total,
            constraints_retained: self.retained,
            constraints_partial: self.partial,
            constraints_lost: self.lost,
            constraint_retention_pct: retention_pct,
            strict_constraint_retention_pct: strict_pct,
            claims_total: self.claims_total,
            claims_supported: self.supported,
            claims_contradicted: self.contradicted,
            claims_unsupported: self.unsupported,
            faithfulness_pct,
            hallucination_rate_pct: hallucination_pct,
            g_eval_avg: GEvalScores {
                faithfulness: self.sum_faithfulness / n,
                coverage: self.sum_coverage / n,
                constraint_retention: self.sum_constraint / n,
                conciseness: self.sum_conciseness / n,
            },
            judge_parse_failures: self.parse_failures,
        }
    }
}

pub type GroundTruthFactsMap = BTreeMap<String, Vec<CriticalFactItem>>;

pub fn load_ground_truth_facts(path: &Path) -> Result<GroundTruthFactsMap, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|err| format!("failed to read GT file {}: {err}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|err| format!("failed to parse GT file {}: {err}", path.display()))
}

pub fn save_ground_truth_facts(path: &Path, map: &GroundTruthFactsMap) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create GT dir {}: {err}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(map)
        .map_err(|err| format!("failed to serialize GT map: {err}"))?;
    std::fs::write(path, json)
        .map_err(|err| format!("failed to write GT file {}: {err}", path.display()))
}

pub fn load_constraint_probe_cases(path: &Path) -> Result<Vec<ConstraintProbeCase>, String> {
    let file = File::open(path)
        .map_err(|err| format!("failed to open constraint probe {}: {err}", path.display()))?;
    let reader = BufReader::new(file);
    let mut cases = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|err| format!("probe read line {} failed: {err}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: ConstraintProbeCase = serde_json::from_str(trimmed)
            .map_err(|err| format!("probe parse line {} failed: {err}", idx + 1))?;
        cases.push(parsed);
    }
    Ok(cases)
}

pub fn check_rule_retained(summary_text: &str, c: &ProbeConstraint) -> bool {
    let lower = summary_text.to_ascii_lowercase();
    let req_ok = c.required_any.is_empty()
        || c.required_any
            .iter()
            .any(|needle| lower.contains(&needle.to_ascii_lowercase()));
    let forb_ok = c
        .forbidden_any
        .iter()
        .all(|bad| !lower.contains(&bad.to_ascii_lowercase()));
    req_ok && forb_ok
}

#[allow(clippy::too_many_lines)]
pub async fn run_constraint_probe_eval(
    probe_path: &Path,
    summarizer_provider: &Arc<dyn LlmProvider>,
    summarizer_model: &str,
    judge_provider: &Arc<dyn LlmProvider>,
    judge_model: &str,
    llm_summarizer: &dyn CompactionSummarizer,
    limit: Option<usize>,
) -> Result<(ConstraintProbeReport, TokenUsage), String> {
    let mut cases = load_constraint_probe_cases(probe_path)?;
    if let Some(lim) = limit {
        cases.truncate(lim);
    }
    if cases.is_empty() {
        return Err("constraint probe dataset is empty".to_owned());
    }

    let fallback = DeterministicFallbackSummarizer;
    let mut usage = TokenUsage::default();

    let mut fb_acc = StrategyAccumulator::new("fallback");
    let mut llm_acc = StrategyAccumulator::new("pure_llm");
    let mut hyb_acc = StrategyAccumulator::new("hybrid");
    let mut fb_rule_ok = 0usize;
    let mut llm_rule_ok = 0usize;
    let mut hyb_rule_ok = 0usize;

    let _ = (summarizer_provider, summarizer_model);

    for case in &cases {
        let messages: Vec<Message> = case
            .turns
            .iter()
            .map(|t| match t.role.as_str() {
                "assistant" => Message::assistant_text(t.content.clone()),
                _ => Message::user(t.content.clone()),
            })
            .collect();
        let prefix = if messages.len() > 1 {
            &messages[..messages.len() - 1]
        } else {
            &messages[..]
        };
        let numbered = render_numbered_prefix(prefix);
        let facts: Vec<CriticalFactItem> = case
            .constraints
            .iter()
            .map(|c| CriticalFactItem {
                id: c.id.clone(),
                category: c.category.clone(),
                text: c.text.clone(),
                evidence_turn: None,
            })
            .collect();

        let fb_summary = fallback
            .summarize(prefix, CancellationToken::new())
            .await
            .map_err(|e| format!("probe fallback failed {}: {e}", case.instance_id))?;
        let llm_summary = llm_summarizer
            .summarize(prefix, CancellationToken::new())
            .await
            .map_err(|e| format!("probe llm failed {}: {e}", case.instance_id))?;
        let mut hyb_summary = llm_summary.clone();
        if hyb_summary.goal.trim().is_empty() {
            hyb_summary.goal.clone_from(&fb_summary.goal);
        }
        for f in &fb_summary.modified_files {
            if !hyb_summary.modified_files.contains(f) {
                hyb_summary.modified_files.push(f.clone());
            }
        }

        let fb_md = fb_summary.render_markdown();
        let llm_md = llm_summary.render_markdown();
        let hyb_md = hyb_summary.render_markdown();
        for c in &case.constraints {
            if check_rule_retained(&fb_md, c) {
                fb_rule_ok += 1;
            }
            if check_rule_retained(&llm_md, c) {
                llm_rule_ok += 1;
            }
            if check_rule_retained(&hyb_md, c) {
                hyb_rule_ok += 1;
            }
        }

        for (strategy, summary, acc) in [
            ("fallback", &fb_summary, &mut fb_acc),
            ("pure_llm", &llm_summary, &mut llm_acc),
            ("hybrid", &hyb_summary, &mut hyb_acc),
        ] {
            match judge_compaction_summary(
                judge_provider,
                judge_model,
                strategy,
                &numbered,
                &facts,
                summary,
            )
            .await
            {
                Ok((eval, u)) => {
                    usage.accumulate(&u);
                    acc.record(&eval, facts.len());
                }
                Err(_) => {
                    acc.record_failure(facts.len());
                }
            }
        }
    }

    let finish_probe = |acc: StrategyAccumulator, rule_ok: usize| {
        let agg = acc.finish();
        ConstraintProbeStrategyReport {
            strategy: agg.strategy,
            constraints_total: agg.constraints_total,
            rule_retained: rule_ok,
            judge_retained: agg.constraints_retained,
            judge_partial: agg.constraints_partial,
            judge_lost: agg.constraints_lost,
            retention_pct: agg.constraint_retention_pct,
            strict_retention_pct: agg.strict_constraint_retention_pct,
            faithfulness_pct: agg.faithfulness_pct,
            g_eval_avg: agg.g_eval_avg,
        }
    };

    Ok((
        ConstraintProbeReport {
            cases_evaluated: cases.len(),
            fallback: finish_probe(fb_acc, fb_rule_ok),
            pure_llm: finish_probe(llm_acc, llm_rule_ok),
            hybrid: finish_probe(hyb_acc, hyb_rule_ok),
        },
        usage,
    ))
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportedCaseForJudge {
    pub dataset: String,
    pub instance_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scenario: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub human_constraints: Vec<ProbeConstraintSummary>,
    pub numbered_prefix: String,
    pub fallback_summary: String,
    pub pure_llm_summary: String,
    pub hybrid_summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_rule_hits: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pure_llm_rule_hits: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid_rule_hits: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeConstraintSummary {
    pub id: String,
    pub category: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportForJudgeBundle {
    pub compactor_model: String,
    pub judge_instructions: String,
    pub cases: Vec<ExportedCaseForJudge>,
}

impl ExportForJudgeBundle {
    pub fn new(compactor_model: &str) -> Self {
        Self {
            compactor_model: compactor_model.to_owned(),
            judge_instructions: format!("{EXTRACT_FACTS_SYSTEM}\n\n---\n\n{JUDGE_SUMMARY_SYSTEM}"),
            cases: Vec::new(),
        }
    }
}

pub async fn run_constraint_probe_summaries_only(
    probe_path: &Path,
    llm_summarizer: &dyn CompactionSummarizer,
    limit: Option<usize>,
) -> Result<(Vec<ExportedCaseForJudge>, usize, usize, usize, usize), String> {
    let mut cases = load_constraint_probe_cases(probe_path)?;
    if let Some(lim) = limit {
        cases.truncate(lim);
    }
    let fallback = DeterministicFallbackSummarizer;
    let mut exported = Vec::with_capacity(cases.len());
    let mut total_constraints = 0usize;
    let mut fb_rule_ok = 0usize;
    let mut llm_rule_ok = 0usize;
    let mut hyb_rule_ok = 0usize;

    for case in &cases {
        let messages: Vec<Message> = case
            .turns
            .iter()
            .map(|t| match t.role.as_str() {
                "assistant" => Message::assistant_text(t.content.clone()),
                _ => Message::user(t.content.clone()),
            })
            .collect();
        let prefix = if messages.len() > 1 {
            &messages[..messages.len() - 1]
        } else {
            &messages[..]
        };
        let numbered = render_numbered_prefix(prefix);
        let fb_summary = fallback
            .summarize(prefix, CancellationToken::new())
            .await
            .map_err(|e| format!("probe fallback failed {}: {e}", case.instance_id))?;
        let llm_summary = llm_summarizer
            .summarize(prefix, CancellationToken::new())
            .await
            .map_err(|e| format!("probe llm failed {}: {e}", case.instance_id))?;
        let mut hyb_summary = llm_summary.clone();
        if hyb_summary.goal.trim().is_empty() {
            hyb_summary.goal.clone_from(&fb_summary.goal);
        }
        for f in &fb_summary.modified_files {
            if !hyb_summary.modified_files.contains(f) {
                hyb_summary.modified_files.push(f.clone());
            }
        }
        let fb_md = fb_summary.render_markdown();
        let llm_md = llm_summary.render_markdown();
        let hyb_md = hyb_summary.render_markdown();
        let mut fb_h = 0usize;
        let mut llm_h = 0usize;
        let mut hyb_h = 0usize;
        for c in &case.constraints {
            total_constraints += 1;
            if check_rule_retained(&fb_md, c) {
                fb_h += 1;
                fb_rule_ok += 1;
            }
            if check_rule_retained(&llm_md, c) {
                llm_h += 1;
                llm_rule_ok += 1;
            }
            if check_rule_retained(&hyb_md, c) {
                hyb_h += 1;
                hyb_rule_ok += 1;
            }
        }
        exported.push(ExportedCaseForJudge {
            dataset: "constraint_probe".to_owned(),
            instance_id: case.instance_id.clone(),
            scenario: Some(case.scenario.clone()),
            human_constraints: case
                .constraints
                .iter()
                .map(|c| ProbeConstraintSummary {
                    id: c.id.clone(),
                    category: c.category.clone(),
                    text: c.text.clone(),
                })
                .collect(),
            numbered_prefix: numbered,
            fallback_summary: fb_md,
            pure_llm_summary: llm_md,
            hybrid_summary: hyb_md,
            fallback_rule_hits: Some(fb_h),
            pure_llm_rule_hits: Some(llm_h),
            hybrid_rule_hits: Some(hyb_h),
        });
    }
    Ok((
        exported,
        total_constraints,
        fb_rule_ok,
        llm_rule_ok,
        hyb_rule_ok,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_dataset_loads_12_cases_across_three_scenarios() {
        let path = default_constraints_probe_path();
        let cases = load_constraint_probe_cases(&path).expect("load probe jsonl");
        assert_eq!(cases.len(), 12);
        assert_eq!(
            cases
                .iter()
                .filter(|c| c.scenario == "long_session")
                .count(),
            4
        );
        assert_eq!(
            cases
                .iter()
                .filter(|c| c.scenario == "cross_turn_dependency")
                .count(),
            4
        );
        assert_eq!(
            cases.iter().filter(|c| c.scenario == "degradation").count(),
            4
        );
        for c in &cases {
            assert!(!c.turns.is_empty());
            assert!(c.constraints.len() >= 3);
        }
    }

    #[test]
    fn strategy_accumulator_computes_retention_and_faithfulness() {
        let mut acc = StrategyAccumulator::new("hybrid");
        acc.record(
            &StrategyCaseJudge {
                strategy: "hybrid".to_owned(),
                fact_retention: vec![
                    FactRetentionVerdict {
                        id: "F1".to_owned(),
                        verdict: "RETAINED".to_owned(),
                        reason: "exact".to_owned(),
                    },
                    FactRetentionVerdict {
                        id: "F2".to_owned(),
                        verdict: "PARTIAL".to_owned(),
                        reason: "missing bound".to_owned(),
                    },
                    FactRetentionVerdict {
                        id: "F3".to_owned(),
                        verdict: "LOST".to_owned(),
                        reason: "omitted".to_owned(),
                    },
                ],
                claim_faithfulness: vec![
                    ClaimFaithfulnessVerdict {
                        claim: "timeout 5s".to_owned(),
                        verdict: "SUPPORTED".to_owned(),
                        evidence_turn: Some(0),
                        reason: "turn 0".to_owned(),
                    },
                    ClaimFaithfulnessVerdict {
                        claim: "added redis".to_owned(),
                        verdict: "CONTRADICTED".to_owned(),
                        evidence_turn: Some(0),
                        reason: "forbidden".to_owned(),
                    },
                ],
                g_eval: GEvalScores {
                    faithfulness: 3.0,
                    coverage: 4.0,
                    constraint_retention: 3.5,
                    conciseness: 5.0,
                },
                failure_reason: String::new(),
            },
            3,
        );
        let agg = acc.finish();
        assert_eq!(agg.constraints_total, 3);
        assert_eq!(agg.constraints_retained, 1);
        assert_eq!(agg.constraints_partial, 1);
        assert_eq!(agg.constraints_lost, 1);
        assert!((agg.constraint_retention_pct - 50.0).abs() < 1e-6);
        assert!((agg.strict_constraint_retention_pct - 33.333_333).abs() < 1e-3);
        assert!((agg.faithfulness_pct - 50.0).abs() < 1e-6);
        assert!((agg.hallucination_rate_pct - 50.0).abs() < 1e-6);
    }
}
