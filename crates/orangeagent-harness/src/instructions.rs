use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::workspace::atomic_write_file;

const DEFAULT_MAX_FILE_BYTES: usize = 16 * 1024;
const DEFAULT_MAX_TOTAL_BYTES: usize = 32 * 1024;
const INSTRUCTION_FILENAMES: [&str; 2] = ["AGENTS.md", "CLAUDE.md"];

/// Precedence scope of a discovered instruction file (ordered from lowest to highest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstructionScope {
    UserGlobal,
    RepositoryAncestor,
    WorkspaceLocal,
}

impl InstructionScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UserGlobal => "user_global",
            Self::RepositoryAncestor => "repository_ancestor",
            Self::WorkspaceLocal => "workspace_local",
        }
    }
}

/// One discovered instruction document (`AGENTS.md` / `CLAUDE.md`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionDocument {
    pub path: PathBuf,
    pub scope: InstructionScope,
    pub filename: String,
    pub content: String,
    pub truncated: bool,
}

/// Discovery parameters for hierarchical `AGENTS.md` / `CLAUDE.md` loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstructionDiscoveryConfig {
    pub workspace_root: PathBuf,
    pub user_config_dir: Option<PathBuf>,
    pub max_file_bytes: usize,
    pub max_total_bytes: usize,
}

impl InstructionDiscoveryConfig {
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            user_config_dir: None,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
        }
    }

    #[must_use]
    pub fn with_user_config_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.user_config_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn with_max_file_bytes(mut self, max_bytes: usize) -> Self {
        self.max_file_bytes = max_bytes.max(128);
        self
    }

    #[must_use]
    pub fn with_max_total_bytes(mut self, max_bytes: usize) -> Self {
        self.max_total_bytes = max_bytes.max(128);
        self
    }
}

/// Ordered bundle of hierarchical `AGENTS.md` / `CLAUDE.md` documents.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionBundle {
    pub git_root: Option<PathBuf>,
    pub documents: Vec<InstructionDocument>,
}

impl InstructionBundle {
    /// Discover instruction files in deterministic precedence order:
    /// `UserGlobal` (`~/.orangeagent/{AGENTS,CLAUDE}.md`) -> `RepositoryAncestor`
    /// (Git root downward) -> `WorkspaceLocal` (`workspace_root`).
    pub fn discover(config: &InstructionDiscoveryConfig) -> Self {
        let canonical_ws = std::fs::canonicalize(&config.workspace_root)
            .unwrap_or_else(|_| config.workspace_root.clone());
        let git_root = find_git_root(&canonical_ws);

        let mut candidates: Vec<(PathBuf, InstructionScope, &str)> = Vec::new();
        if let Some(user_dir) = &config.user_config_dir {
            for name in INSTRUCTION_FILENAMES {
                candidates.push((user_dir.join(name), InstructionScope::UserGlobal, name));
            }
        }

        let dir_chain = build_directory_chain(&canonical_ws, git_root.as_deref());
        let last_idx = dir_chain.len().saturating_sub(1);
        for (idx, dir) in dir_chain.iter().enumerate() {
            let scope = if idx == last_idx {
                InstructionScope::WorkspaceLocal
            } else {
                InstructionScope::RepositoryAncestor
            };
            for name in INSTRUCTION_FILENAMES {
                candidates.push((dir.join(name), scope, name));
            }
        }

        let mut seen_canonical = HashSet::new();
        let mut documents = Vec::new();
        let mut remaining_total = config.max_total_bytes;

        for (path, scope, filename) in candidates {
            if remaining_total == 0 {
                break;
            }
            if !path.is_file() {
                continue;
            }
            let canonical_file = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen_canonical.insert(canonical_file) {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }

            let budget = config.max_file_bytes.min(remaining_total);
            let (content, truncated) = truncate_utf8_with_marker(trimmed, budget);
            remaining_total = remaining_total.saturating_sub(content.len());
            documents.push(InstructionDocument {
                path,
                scope,
                filename: filename.to_owned(),
                content,
                truncated,
            });
        }

        Self {
            git_root,
            documents,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// Render a deterministic, prompt-cache-stable `<project_instructions>` section.
    pub fn render_system_prompt_section(&self) -> Option<String> {
        if self.documents.is_empty() {
            return None;
        }
        let mut out = String::from(
            "<project_instructions>\n\
             Follow these discovered project and user instructions. \
             Later/more specific scopes override earlier ones when rules conflict.\n",
        );
        for doc in &self.documents {
            let _ = writeln!(
                out,
                "<instruction scope=\"{}\" path=\"{}\">\n{}\n</instruction>",
                doc.scope.as_str(),
                doc.path.display(),
                doc.content.trim_end()
            );
        }
        out.push_str("</project_instructions>");
        Some(out)
    }
}

/// Atomically persist a cross-session user coding preference into `<user_config_dir>/AGENTS.md`
/// under `## <heading>`, avoiding duplicate entries.
pub fn persist_user_preference_rule(
    user_config_dir: &Path,
    heading: &str,
    rule: &str,
) -> Result<PathBuf, String> {
    let clean_heading = heading.trim();
    let clean_rule = rule.trim();
    if clean_heading.is_empty() || clean_rule.is_empty() {
        return Err("heading and rule must both be non-empty".to_owned());
    }

    let target = user_config_dir.join("AGENTS.md");
    let existing = if target.exists() {
        std::fs::read_to_string(&target).map_err(|err| {
            format!(
                "failed to read existing user instructions `{}`: {err}",
                target.display()
            )
        })?
    } else {
        String::new()
    };

    let bullet = if clean_rule.starts_with("- ") {
        clean_rule.to_owned()
    } else {
        format!("- {clean_rule}")
    };
    let rule_body = bullet.trim_start_matches("- ").trim();
    if existing.lines().any(|line| {
        let normalized = line.trim().trim_start_matches("- ").trim();
        normalized == rule_body
    }) {
        return Ok(target);
    }

    let section_header = format!("## {clean_heading}");
    let updated = insert_rule_under_heading(&existing, &section_header, &bullet);
    atomic_write_file(&target, updated.as_bytes())?;
    Ok(target)
}

fn insert_rule_under_heading(existing: &str, section_header: &str, bullet: &str) -> String {
    if existing.trim().is_empty() {
        return format!("{section_header}\n{bullet}\n");
    }

    let mut lines: Vec<String> = existing.lines().map(ToOwned::to_owned).collect();
    if let Some(header_idx) = lines.iter().position(|line| line.trim() == section_header) {
        let mut insert_at = header_idx + 1;
        while insert_at < lines.len() && !lines[insert_at].trim_start().starts_with("## ") {
            insert_at += 1;
        }
        while insert_at > header_idx + 1 && lines[insert_at - 1].trim().is_empty() {
            insert_at -= 1;
        }
        lines.insert(insert_at, bullet.to_owned());
        let mut out = lines.join("\n");
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out
    } else {
        let mut out = existing.trim_end_matches(['\r', '\n']).to_owned();
        out.push_str("\n\n");
        out.push_str(section_header);
        out.push('\n');
        out.push_str(bullet);
        out.push('\n');
        out
    }
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start);
    while let Some(dir) = current {
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        current = dir.parent();
    }
    None
}

fn build_directory_chain(workspace_root: &Path, git_root: Option<&Path>) -> Vec<PathBuf> {
    let Some(root) = git_root else {
        return vec![workspace_root.to_path_buf()];
    };
    if !workspace_root.starts_with(root) {
        return vec![workspace_root.to_path_buf()];
    }
    let mut chain = Vec::new();
    let mut current = Some(workspace_root);
    while let Some(dir) = current {
        chain.push(dir.to_path_buf());
        if dir == root {
            break;
        }
        current = dir.parent();
    }
    chain.reverse();
    chain
}

fn truncate_utf8_with_marker(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let marker = "\n... [truncated]";
    let content_limit = max_bytes.saturating_sub(marker.len());
    let mut end = content_limit.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (format!("{}{marker}", &text[..end]), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_hierarchy_in_precedence_order_and_deduplicates_symlinks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let user_cfg = dir.path().join("user-cfg");
        let repo = dir.path().join("repo");
        let nested = repo.join("crates").join("app");
        std::fs::create_dir_all(&user_cfg).expect("mkdir user_cfg");
        std::fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
        std::fs::create_dir_all(&nested).expect("mkdir nested");

        std::fs::write(
            user_cfg.join("AGENTS.md"),
            "global rule: prefer cargo test\n",
        )
        .expect("write global");
        std::fs::write(repo.join("AGENTS.md"), "repo rule: forbid unsafe\n").expect("write repo");
        std::fs::write(nested.join("AGENTS.md"), "local rule: keep TUI inline\n")
            .expect("write nested");

        #[cfg(unix)]
        std::os::unix::fs::symlink(nested.join("AGENTS.md"), nested.join("CLAUDE.md"))
            .expect("symlink CLAUDE.md");

        let cfg = InstructionDiscoveryConfig::new(&nested).with_user_config_dir(&user_cfg);
        let bundle = InstructionBundle::discover(&cfg);
        assert_eq!(bundle.git_root.as_deref(), Some(repo.as_path()));
        assert_eq!(bundle.documents.len(), 3);
        assert_eq!(bundle.documents[0].scope, InstructionScope::UserGlobal);
        assert_eq!(
            bundle.documents[1].scope,
            InstructionScope::RepositoryAncestor
        );
        assert_eq!(bundle.documents[2].scope, InstructionScope::WorkspaceLocal);

        let rendered = bundle
            .render_system_prompt_section()
            .expect("rendered section");
        let idx_global = rendered.find("global rule").expect("global");
        let idx_repo = rendered.find("repo rule").expect("repo");
        let idx_local = rendered.find("local rule").expect("local");
        assert!(idx_global < idx_repo && idx_repo < idx_local);
    }

    #[test]
    fn truncates_oversized_instruction_files_within_utf8_bounds() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("AGENTS.md"), "中文规则测试".repeat(40))
            .expect("write oversized");

        let cfg = InstructionDiscoveryConfig::new(dir.path())
            .with_max_file_bytes(140)
            .with_max_total_bytes(140);
        let bundle = InstructionBundle::discover(&cfg);
        assert_eq!(bundle.documents.len(), 1);
        assert!(bundle.documents[0].truncated);
        assert!(bundle.documents[0].content.len() <= 140);
        assert!(bundle.documents[0].content.ends_with("... [truncated]"));
    }

    #[test]
    fn persists_user_preference_rule_across_sessions_without_duplication() {
        let dir = tempfile::tempdir().expect("tempdir");
        let user_cfg = dir.path().join("orangeagent-home");
        let ws = dir.path().join("workspace");
        std::fs::create_dir_all(&ws).expect("mkdir ws");

        let path1 = persist_user_preference_rule(
            &user_cfg,
            "User Preferences",
            "Always run cargo fmt before committing.",
        )
        .expect("persist first");
        let path2 = persist_user_preference_rule(
            &user_cfg,
            "User Preferences",
            "Always run cargo fmt before committing.",
        )
        .expect("persist duplicate");
        assert_eq!(path1, path2);

        let raw = std::fs::read_to_string(&path1).expect("read AGENTS.md");
        assert_eq!(
            raw.matches("Always run cargo fmt before committing.")
                .count(),
            1
        );

        let bundle = InstructionBundle::discover(
            &InstructionDiscoveryConfig::new(&ws).with_user_config_dir(&user_cfg),
        );
        assert_eq!(bundle.documents.len(), 1);
        assert!(
            bundle
                .render_system_prompt_section()
                .expect("prompt")
                .contains("Always run cargo fmt before committing.")
        );
    }
}
