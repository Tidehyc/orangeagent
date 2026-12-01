use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const SKILL_FILENAME: &str = "SKILL.md";
const DEFAULT_MAX_SCAN_DEPTH: usize = 4;

/// Origin scope of a discovered `SKILL.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillScope {
    UserGlobal,
    WorkspaceLocal,
}

impl SkillScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UserGlobal => "user_global",
            Self::WorkspaceLocal => "workspace_local",
        }
    }
}

/// Lightweight metadata extracted from `SKILL.md` YAML frontmatter.
///
/// Body instructions are intentionally omitted from [`SkillCatalog::render_system_prompt_section`]
/// so the model loads full instructions on demand via [`crate::ReadTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillMetadata {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub display_path: String,
    pub scope: SkillScope,
    pub body_start_line: usize,
}

/// Discovery configuration for progressive `SKILL.md` loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillDiscoveryConfig {
    pub workspace_root: PathBuf,
    pub user_config_dir: Option<PathBuf>,
    pub extra_skill_dirs: Vec<PathBuf>,
    pub max_depth: usize,
}

impl SkillDiscoveryConfig {
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            user_config_dir: None,
            extra_skill_dirs: Vec::new(),
            max_depth: DEFAULT_MAX_SCAN_DEPTH,
        }
    }

    #[must_use]
    pub fn with_user_config_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.user_config_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn with_extra_skill_dirs(mut self, dirs: impl IntoIterator<Item = PathBuf>) -> Self {
        self.extra_skill_dirs.extend(dirs);
        self
    }

    #[must_use]
    pub fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth.max(1);
        self
    }
}

/// Deterministic skill catalog populated from global & workspace `SKILL.md` frontmatter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillCatalog {
    pub skills: Vec<SkillMetadata>,
    pub warnings: Vec<String>,
    read_roots: Vec<PathBuf>,
}

impl SkillCatalog {
    /// Discover all valid `SKILL.md` files under `<user_config_dir>/skills`, `extra_skill_dirs`,
    /// and `<workspace_root>/.orangeagent/skills`.
    ///
    /// Workspace-local skills override user-global skills of the same `name`.
    pub fn discover(config: &SkillDiscoveryConfig) -> Self {
        let canonical_ws = std::fs::canonicalize(&config.workspace_root)
            .unwrap_or_else(|_| config.workspace_root.clone());

        let mut scan_roots: Vec<(PathBuf, SkillScope)> = Vec::new();
        if let Some(user_dir) = &config.user_config_dir {
            scan_roots.push((user_dir.join("skills"), SkillScope::UserGlobal));
        }
        for dir in &config.extra_skill_dirs {
            scan_roots.push((dir.clone(), SkillScope::UserGlobal));
        }
        scan_roots.push((
            canonical_ws.join(".orangeagent").join("skills"),
            SkillScope::WorkspaceLocal,
        ));

        let mut by_name: BTreeMap<String, SkillMetadata> = BTreeMap::new();
        let mut warnings = Vec::new();
        let mut read_roots = Vec::new();

        for (root, scope) in scan_roots {
            if !root.is_dir() {
                continue;
            }
            let canon_root = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
            if !canon_root.starts_with(&canonical_ws) && !read_roots.contains(&canon_root) {
                read_roots.push(canon_root.clone());
            }

            let mut files = Vec::new();
            collect_skill_files(&canon_root, 0, config.max_depth, &mut files);
            files.sort();

            for file in files {
                match parse_skill_file(&file, scope, &canonical_ws) {
                    Ok(meta) => {
                        by_name.insert(meta.name.clone(), meta);
                    }
                    Err(reason) => warnings.push(format!("{}: {reason}", file.display())),
                }
            }
        }

        Self {
            skills: by_name.into_values().collect(),
            warnings,
            read_roots,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&SkillMetadata> {
        self.skills.iter().find(|s| s.name == name)
    }

    /// Directories outside the workspace root that hold discovered global skills
    /// (safe to pass into [`crate::WorkspaceContext::with_extra_read_roots`]).
    pub fn skill_read_roots(&self) -> &[PathBuf] {
        &self.read_roots
    }

    /// Render a prompt-cache-friendly `<available_skills>` section containing ONLY `name`,
    /// `description`, `scope`, and `path` (never preloading skill bodies).
    pub fn render_system_prompt_section(&self) -> Option<String> {
        if self.skills.is_empty() {
            return None;
        }
        let mut out = String::from(
            "<available_skills>\n\
             The following skills are available via progressive disclosure. \
             Only metadata is loaded here; when a task matches a skill, call `read` on its `path` to load full instructions.\n",
        );
        for skill in &self.skills {
            let _ = writeln!(
                out,
                "- name: \"{}\" | scope: \"{}\" | path: \"{}\" | description: {}",
                escape_inline(&skill.name),
                skill.scope.as_str(),
                escape_inline(&skill.display_path),
                skill.description
            );
        }
        out.push_str("</available_skills>");
        Some(out)
    }

    /// Load the Markdown body of `name` (skipping the YAML frontmatter header).
    pub fn load_skill_body(&self, name: &str) -> Result<String, String> {
        let meta = self
            .get(name)
            .ok_or_else(|| format!("unknown skill `{name}`"))?;
        let raw = std::fs::read_to_string(&meta.path)
            .map_err(|err| format!("failed to read skill `{}`: {err}", meta.path.display()))?;
        let lines: Vec<&str> = raw.lines().collect();
        let start = meta.body_start_line.saturating_sub(1).min(lines.len());
        Ok(lines[start..].join("\n").trim().to_owned())
    }
}

fn collect_skill_files(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(name_str.as_ref(), ".git" | "target" | "node_modules") {
                continue;
            }
            collect_skill_files(&path, depth + 1, max_depth, out);
        } else if path.is_file() && name_str == SKILL_FILENAME {
            out.push(path);
        }
    }
}

fn parse_skill_file(
    path: &Path,
    scope: SkillScope,
    canonical_ws: &Path,
) -> Result<SkillMetadata, String> {
    let raw = std::fs::read_to_string(path).map_err(|err| format!("read error: {err}"))?;
    let (frontmatter, body_start_line) = extract_frontmatter(&raw)?;
    let fields = parse_simple_yaml_map(&frontmatter);

    let name = fields
        .get("name")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty `name` in SKILL.md frontmatter".to_owned())?;
    let description = fields
        .get("description")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty `description` in SKILL.md frontmatter".to_owned())?;

    let canonical_file = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let display_path = match scope {
        SkillScope::WorkspaceLocal => canonical_file
            .strip_prefix(canonical_ws)
            .unwrap_or(&canonical_file)
            .to_string_lossy()
            .replace('\\', "/"),
        SkillScope::UserGlobal => canonical_file.to_string_lossy().replace('\\', "/"),
    };

    Ok(SkillMetadata {
        name,
        description,
        path: canonical_file,
        display_path,
        scope,
        body_start_line,
    })
}

fn extract_frontmatter(raw: &str) -> Result<(String, usize), String> {
    let mut lines = raw.lines().enumerate();
    let Some((_, first)) = lines.next() else {
        return Err("empty SKILL.md".to_owned());
    };
    if first.trim().trim_start_matches('\u{feff}') != "---" {
        return Err("missing opening `---` YAML frontmatter delimiter".to_owned());
    }

    let mut fm_lines = Vec::new();
    for (idx, line) in lines {
        let trimmed = line.trim();
        if trimmed == "---" || trimmed == "..." {
            return Ok((fm_lines.join("\n"), idx + 2));
        }
        fm_lines.push(line);
    }
    Err("unclosed YAML frontmatter (missing closing `---`)".to_owned())
}

fn parse_simple_yaml_map(frontmatter: &str) -> BTreeMap<String, String> {
    let lines: Vec<&str> = frontmatter.lines().collect();
    let mut map = BTreeMap::new();
    let mut idx = 0usize;

    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || line.starts_with([' ', '\t']) {
            idx += 1;
            continue;
        }
        let Some((raw_key, raw_val)) = trimmed.split_once(':') else {
            idx += 1;
            continue;
        };
        let key = raw_key.trim().to_owned();
        let val = raw_val.trim();

        if val == ">" || val == "|" || val == ">-" || val == "|-" {
            let folded = val.starts_with('>');
            let mut block_lines = Vec::new();
            idx += 1;
            while idx < lines.len() {
                let next = lines[idx];
                if !next.trim().is_empty() && !next.starts_with([' ', '\t']) {
                    break;
                }
                block_lines.push(next.trim());
                idx += 1;
            }
            let joined = if folded {
                block_lines
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                block_lines.join("\n").trim().to_owned()
            };
            map.insert(key, joined);
            continue;
        }

        map.insert(key, unquote_yaml_scalar(val));
        idx += 1;
    }

    map
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        return trimmed[1..trimmed.len() - 1].to_owned();
    }
    trimmed.to_owned()
}

fn escape_inline(raw: &str) -> String {
    raw.replace(['"', '\n', '\r'], " ")
}

#[cfg(test)]
mod tests {
    use orangeagent_core::{Tool, ToolContext};
    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::{ReadTool, WorkspaceContext, WriteTool};

    #[test]
    fn progressive_disclosure_injects_only_frontmatter_and_workspace_overrides_global() {
        let dir = tempfile::tempdir().expect("tempdir");
        let user_cfg = dir.path().join("user-cfg");
        let ws = dir.path().join("ws");

        let global_skill_a = user_cfg.join("skills").join("rust-review");
        let global_skill_b = user_cfg.join("skills").join("shared-skill");
        let ws_skill_b = ws.join(".orangeagent").join("skills").join("shared-skill");
        std::fs::create_dir_all(&global_skill_a).expect("mkdir");
        std::fs::create_dir_all(&global_skill_b).expect("mkdir");
        std::fs::create_dir_all(&ws_skill_b).expect("mkdir");

        std::fs::write(
            global_skill_a.join("SKILL.md"),
            "---\nname: rust-review\ndescription: >\n  Perform strict Rust\n  safety checks.\n---\n\nBODY_SECRET_TOKEN_123\n",
        )
        .expect("write global A");
        std::fs::write(
            global_skill_b.join("SKILL.md"),
            "---\nname: shared-skill\ndescription: global version\n---\n\nGLOBAL_BODY\n",
        )
        .expect("write global B");
        std::fs::write(
            ws_skill_b.join("SKILL.md"),
            "---\nname: shared-skill\ndescription: workspace override version\n---\n\nWORKSPACE_BODY\n",
        )
        .expect("write ws B");

        let catalog =
            SkillCatalog::discover(&SkillDiscoveryConfig::new(&ws).with_user_config_dir(&user_cfg));
        assert_eq!(catalog.warnings.len(), 0);
        assert_eq!(catalog.skills.len(), 2);

        let shared = catalog.get("shared-skill").expect("shared-skill");
        assert_eq!(shared.scope, SkillScope::WorkspaceLocal);
        assert_eq!(shared.description, "workspace override version");

        let review = catalog.get("rust-review").expect("rust-review");
        assert_eq!(review.description, "Perform strict Rust safety checks.");

        let section = catalog
            .render_system_prompt_section()
            .expect("rendered skills");
        assert!(section.contains("rust-review"));
        assert!(section.contains("Perform strict Rust safety checks."));
        assert!(!section.contains("BODY_SECRET_TOKEN_123"));
        assert!(!section.contains("WORKSPACE_BODY"));
        assert_eq!(
            catalog.load_skill_body("rust-review").expect("body"),
            "BODY_SECRET_TOKEN_123"
        );
    }

    #[tokio::test]
    async fn read_tool_loads_global_skill_on_demand_while_write_tool_blocks_global_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let user_cfg = dir.path().join("user-cfg");
        let ws_dir = dir.path().join("ws");
        let global_skill = user_cfg.join("skills").join("debug-helper");
        std::fs::create_dir_all(&global_skill).expect("mkdir skill");
        std::fs::create_dir_all(&ws_dir).expect("mkdir ws");

        let skill_path = global_skill.join("SKILL.md");
        std::fs::write(
            &skill_path,
            "---\nname: debug-helper\ndescription: Systematic debugging\n---\n\n# Step 1\nReproduce cleanly.\n",
        )
        .expect("write skill");

        let catalog = SkillCatalog::discover(
            &SkillDiscoveryConfig::new(&ws_dir).with_user_config_dir(&user_cfg),
        );
        let ctx = WorkspaceContext::new(&ws_dir)
            .expect("ws")
            .with_extra_read_roots(catalog.skill_read_roots().iter().cloned());

        let read_tool = ReadTool::new(ctx.clone());
        let write_tool = WriteTool::new(ctx);
        let tctx = ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        };

        let read_out = read_tool
            .execute(json!({ "path": skill_path.display().to_string() }), &tctx)
            .await;
        assert!(!read_out.is_error, "read failed: {}", read_out.content);
        assert!(read_out.content.contains("Reproduce cleanly."));

        let write_out = write_tool
            .execute(
                json!({
                    "path": skill_path.display().to_string(),
                    "content": "hacked"
                }),
                &tctx,
            )
            .await;
        assert!(write_out.is_error, "write outside workspace must fail");
    }

    #[test]
    fn malformed_skill_frontmatter_records_warning_without_crashing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let broken = dir
            .path()
            .join(".orangeagent")
            .join("skills")
            .join("broken");
        let valid = dir.path().join(".orangeagent").join("skills").join("valid");
        std::fs::create_dir_all(&broken).expect("mkdir broken");
        std::fs::create_dir_all(&valid).expect("mkdir valid");

        std::fs::write(broken.join("SKILL.md"), "no frontmatter here\n").expect("write broken");
        std::fs::write(
            valid.join("SKILL.md"),
            "---\nname: valid-skill\ndescription: works\n---\n\nbody\n",
        )
        .expect("write valid");

        let catalog = SkillCatalog::discover(&SkillDiscoveryConfig::new(dir.path()));
        assert_eq!(catalog.skills.len(), 1);
        assert_eq!(catalog.skills[0].name, "valid-skill");
        assert_eq!(catalog.warnings.len(), 1);
    }
}
