use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;

/// Normalized descriptor for an external MCP tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolEntry {
    pub server: String,
    pub name: String,
    pub qualified_name: String,
    pub description: String,
    pub input_schema: Value,
    pub read_only_hint: bool,
}

impl McpToolEntry {
    /// Build a [`McpToolEntry`] with deterministic `mcp__<server>__<tool>` naming.
    pub fn new(
        server: impl Into<String>,
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        read_only_hint: bool,
    ) -> Self {
        let server = server.into();
        let name = name.into();
        let qualified_name = format!(
            "mcp__{}__{}",
            sanitize_tool_segment(&server),
            sanitize_tool_segment(&name)
        );
        Self {
            server,
            name,
            qualified_name,
            description: description.into(),
            input_schema,
            read_only_hint,
        }
    }
}

/// Ranked BM25 search result returned by [`Bm25ToolIndex::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct Bm25SearchHit {
    pub tool: McpToolEntry,
    pub score: f64,
}

#[derive(Debug, Clone)]
struct IndexedDoc {
    tool: McpToolEntry,
    term_freqs: HashMap<String, usize>,
    length: usize,
}

/// In-memory Okapi BM25 index over external MCP tools (`name`, `server`, `description`, schema).
///
/// Used when total external tools exceed the lazy-disclosure threshold (`> 8`), allowing
/// `tool_search` to discover relevant tools without mutating the main `ToolRegistry` prefix.
#[derive(Debug, Clone, Default)]
pub struct Bm25ToolIndex {
    docs: Vec<IndexedDoc>,
    doc_freq: HashMap<String, usize>,
    avg_doc_len: f64,
}

impl Bm25ToolIndex {
    /// Build an Okapi BM25 index from `tools`.
    #[allow(clippy::cast_precision_loss)]
    pub fn build(tools: Vec<McpToolEntry>) -> Self {
        let mut docs = Vec::with_capacity(tools.len());
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        for tool in tools {
            let term_freqs = build_weighted_term_freqs(&tool);
            let length: usize = term_freqs.values().sum();
            total_len += length;

            let unique_terms: HashSet<&str> = term_freqs.keys().map(String::as_str).collect();
            for term in unique_terms {
                *doc_freq.entry(term.to_owned()).or_insert(0) += 1;
            }

            docs.push(IndexedDoc {
                tool,
                term_freqs,
                length,
            });
        }

        let avg_doc_len = if docs.is_empty() {
            1.0
        } else {
            (total_len as f64) / (docs.len() as f64)
        }
        .max(1.0);

        Self {
            docs,
            doc_freq,
            avg_doc_len,
        }
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Search for matching tools ordered by Okapi BM25 score descending.
    #[allow(clippy::cast_precision_loss)]
    pub fn search(
        &self,
        query: &str,
        server_filter: Option<&str>,
        limit: usize,
    ) -> Vec<Bm25SearchHit> {
        let limit = limit.max(1);
        let q_tokens = tokenize(query);
        if q_tokens.is_empty() || self.docs.is_empty() {
            return Vec::new();
        }

        let n_docs = self.docs.len() as f64;
        let mut seen = HashSet::with_capacity(q_tokens.len());
        let mut query_idfs: Vec<(&str, f64)> = Vec::with_capacity(q_tokens.len());
        for tok in &q_tokens {
            if seen.insert(tok.as_str())
                && let Some(&df_u) = self.doc_freq.get(tok.as_str())
                && df_u > 0
            {
                let df = df_u as f64;
                let idf = (((n_docs - df + 0.5) / (df + 0.5)) + 1.0).ln();
                query_idfs.push((tok.as_str(), idf));
            }
        }
        if query_idfs.is_empty() {
            return Vec::new();
        }

        let filter_trimmed = server_filter.map(str::trim);
        let mut scored: Vec<(usize, f64)> = Vec::new();

        for (doc_idx, doc) in self.docs.iter().enumerate() {
            if let Some(filter) = filter_trimmed
                && !doc.tool.server.eq_ignore_ascii_case(filter)
            {
                continue;
            }

            let mut score = 0.0f64;
            let len_norm = BM25_K1 * (1.0 - BM25_B + BM25_B * ((doc.length as f64) / self.avg_doc_len));

            for &(term, idf) in &query_idfs {
                let Some(&tf) = doc.term_freqs.get(term) else {
                    continue;
                };
                let tf_f = tf as f64;
                score += idf * ((tf_f * (BM25_K1 + 1.0)) / (tf_f + len_norm));
            }

            if score > 0.0 {
                scored.push((doc_idx, score));
            }
        }

        scored.sort_by(|&(ia, sa), &(ib, sb)| {
            sb.total_cmp(&sa)
                .then_with(|| self.docs[ia].tool.qualified_name.cmp(&self.docs[ib].tool.qualified_name))
        });
        scored.truncate(limit);
        scored
            .into_iter()
            .map(|(idx, score)| Bm25SearchHit {
                tool: self.docs[idx].tool.clone(),
                score,
            })
            .collect()
    }
}

fn build_weighted_term_freqs(tool: &McpToolEntry) -> HashMap<String, usize> {
    let mut freqs = HashMap::new();
    add_weighted(&mut freqs, &tool.name, 3);
    add_weighted(&mut freqs, &tool.qualified_name, 2);
    add_weighted(&mut freqs, &tool.server, 2);
    add_weighted(&mut freqs, &tool.description, 1);

    let mut schema_text = String::new();
    collect_schema_terms(&tool.input_schema, &mut schema_text);
    add_weighted(&mut freqs, &schema_text, 1);
    freqs
}

fn add_weighted(freqs: &mut HashMap<String, usize>, text: &str, weight: usize) {
    for tok in tokenize(text) {
        *freqs.entry(tok).or_insert(0) += weight;
    }
}

fn collect_schema_terms(schema: &Value, out: &mut String) {
    let Some(obj) = schema.as_object() else {
        return;
    };
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for (prop_name, prop_val) in props {
            out.push(' ');
            out.push_str(prop_name);
            if let Some(desc) = prop_val.get("description").and_then(Value::as_str) {
                out.push(' ');
                out.push_str(desc);
            }
            collect_schema_terms(prop_val, out);
        }
    }
}

/// Tokenize ASCII identifiers (`snake_case`, `camelCase`, `kebab-case`) and CJK characters.
pub(crate) fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_is_lower = false;

    for ch in text.chars() {
        if is_cjk(ch) {
            flush_token(&mut current, &mut tokens);
            tokens.push(ch.to_string());
            prev_is_lower = false;
        } else if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_uppercase() && prev_is_lower {
                flush_token(&mut current, &mut tokens);
            }
            current.push(ch.to_ascii_lowercase());
            prev_is_lower = ch.is_ascii_lowercase();
        } else {
            flush_token(&mut current, &mut tokens);
            prev_is_lower = false;
        }
    }
    flush_token(&mut current, &mut tokens);
    tokens
}

fn flush_token(buf: &mut String, out: &mut Vec<String>) {
    if !buf.is_empty() {
        out.push(std::mem::take(buf));
    }
}

fn is_cjk(ch: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&ch)
}

fn sanitize_tool_segment(raw: &str) -> String {
    let mapped: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = mapped.trim_matches('_');
    if trimmed.is_empty() {
        "unnamed".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn sample_tools_35() -> Vec<McpToolEntry> {
        let mut out = Vec::new();
        for idx in 0..33 {
            out.push(McpToolEntry::new(
                if idx % 2 == 0 { "linear" } else { "slack" },
                format!("generic_action_{idx}"),
                format!("Perform generic workflow step {idx}"),
                json!({ "type": "object", "properties": { "id": { "type": "string" } } }),
                idx % 2 == 0,
            ));
        }
        out.push(McpToolEntry::new(
            "github",
            "createPullRequest",
            "Open a new pull request on GitHub repository",
            json!({
                "type": "object",
                "properties": {
                    "headBranch": { "type": "string", "description": "Source git branch" },
                    "baseBranch": { "type": "string", "description": "Target merge branch" }
                }
            }),
            false,
        ));
        out.push(McpToolEntry::new(
            "postgres",
            "execute_readonly_sql",
            "Run a SELECT SQL query against analytics database",
            json!({
                "type": "object",
                "properties": {
                    "sql": { "type": "string", "description": "Readonly SQL statement" }
                }
            }),
            true,
        ));
        out
    }

    #[test]
    fn bm25_ranks_exact_tool_first_across_35_tools_with_camelcase_and_schema_tokens() {
        let index = Bm25ToolIndex::build(sample_tools_35());
        assert_eq!(index.len(), 35);

        let hits = index.search("pull request headBranch github", None, 5);
        assert_ne!(hits.len(), 0);
        assert_eq!(
            hits[0].tool.qualified_name,
            "mcp__github__createPullRequest"
        );

        let sql_hits = index.search("select sql analytics", None, 3);
        assert_ne!(sql_hits.len(), 0);
        assert_eq!(
            sql_hits[0].tool.qualified_name,
            "mcp__postgres__execute_readonly_sql"
        );
    }

    #[test]
    fn bm25_supports_server_filter_and_handles_empty_or_unmatched_queries() {
        let index = Bm25ToolIndex::build(sample_tools_35());
        assert_eq!(index.search("", None, 5).len(), 0);
        assert_eq!(index.search("nonexistent_quantum_widget", None, 5).len(), 0);

        let filtered = index.search("generic workflow", Some("slack"), 5);
        assert_ne!(filtered.len(), 0);
        assert!(filtered.iter().all(|h| h.tool.server == "slack"));
    }
}
