//! `orangeagent-harness` — Concrete coding tools (`read`, `grep`, `glob`, `write`, `edit`, `bash`,
//! and later `subagent`, `ask_user`) bound to a sandboxed workspace root.

pub mod hooks;
pub mod instructions;
pub mod lsp;
pub mod mcp;
pub mod shadow_git;
pub mod skills;
pub mod tools;
pub mod workspace;
pub mod worktree;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use orangeagent_core::ToolRegistry;

pub use hooks::{
    ExternalHookConfig, ExternalHookRule, ExternalHooksRunner, HookFailMode, HookTransport,
    expand_env_vars_with, parse_hook_json_decision, parse_http_hook_response,
};
pub use instructions::{
    InstructionBundle, InstructionDiscoveryConfig, InstructionDocument, InstructionScope,
    persist_user_preference_rule,
};
pub use lsp::{
    LspClientSession, LspConfig, LspDiagnostic, LspDiagnosticsHook, LspManager, LspServerSpec,
    StdioLspClient,
};
pub use mcp::{
    Bm25SearchHit, Bm25ToolIndex, DEFAULT_MCP_LAZY_THRESHOLD, DirectMcpTool, McpCallOutcome,
    McpClientManager, McpClientSession, McpConfig, McpRegistrationMode, McpRegistrationReport,
    McpServerConfig, McpServerTransportConfig, McpToolEntry, RmcpSession, ToolCallTool,
    ToolSearchTool, register_mcp_tools,
};
pub use shadow_git::{
    DriftKind, DriftedFile, ShadowCheckpoint, ShadowGit, ShadowGitConfig, SnapshotOutcome,
    WorkspaceDriftReport,
};
pub use skills::{SkillCatalog, SkillDiscoveryConfig, SkillMetadata, SkillScope};
pub use tools::ask_user::{
    AskUserAnswer, AskUserBroker, AskUserId, AskUserOutcome, AskUserRequest, AskUserTool,
    PendingQuestion, QuestionOption,
};
pub use tools::bash::{
    BackgroundBashInfo, BackgroundBashStatus, BackgroundBashTracker, BashTaskTool, BashTool,
};
pub use tools::compact::CompactTool;
pub use tools::edit::EditTool;
pub use tools::glob::GlobTool;
pub use tools::grep::GrepTool;
pub use tools::read::ReadTool;
pub use tools::subagent::{
    BackgroundSubagentReport, BackgroundSubagentSink, BackgroundTaskStatus, ChannelSubagentSink,
    SubagentHooksFactory, SubagentIsolation, SubagentMode, SubagentRuntimeConfig, SubagentTool,
    SubagentTracker,
};
pub use tools::todo::{TodoItem, TodoNagHook, TodoStatus, TodoTracker, TodoWriteTool};
pub use tools::write::WriteTool;
pub use workspace::{ReadFileTracker, WorkspaceContext};
pub use worktree::{
    WorktreeCleanupPolicy, WorktreeConfig, WorktreeError, WorktreeLease, WorktreeManager,
    WorktreeSummary,
};

/// Register the read-only inspection and search tools (`read`, `grep`, `glob`) into `registry`.
pub fn register_readonly_tools(registry: &mut ToolRegistry, workspace: WorkspaceContext) {
    registry.register(Arc::new(ReadTool::new(workspace.clone())));
    registry.register(Arc::new(GrepTool::new(workspace.clone())));
    registry.register(Arc::new(GlobTool::new(workspace)));
}

/// Register all 6 core coding tools (`read`, `grep`, `glob`, `write`, `edit`, `bash`) into `registry`.
pub fn register_core_tools(registry: &mut ToolRegistry, workspace: WorkspaceContext) {
    register_core_tools_with_sandbox(registry, workspace, None);
}

/// Register all 6 core coding tools, optionally binding `bash` to an [`orangeagent_sandbox::OsSandbox`].
pub fn register_core_tools_with_sandbox(
    registry: &mut ToolRegistry,
    workspace: WorkspaceContext,
    sandbox: Option<Arc<orangeagent_sandbox::OsSandbox>>,
) {
    register_core_tools_with_runtime(registry, workspace, sandbox, None);
}

/// Register all core coding tools (including `bash_task`), optionally binding `bash` to an
/// [`orangeagent_sandbox::OsSandbox`] and a [`orangeagent_core::SteerQueue`] for background
/// `<task_notification>` delivery.
pub fn register_core_tools_with_runtime(
    registry: &mut ToolRegistry,
    workspace: WorkspaceContext,
    sandbox: Option<Arc<orangeagent_sandbox::OsSandbox>>,
    steer: Option<orangeagent_core::SteerQueue>,
) {
    register_readonly_tools(registry, workspace.clone());
    registry.register(Arc::new(WriteTool::new(workspace.clone())));
    registry.register(Arc::new(EditTool::new(workspace.clone())));
    let mut bash = BashTool::new(workspace);
    if let Some(sb) = sandbox {
        bash = bash.with_sandbox(sb);
    }
    if let Some(q) = steer {
        bash = bash.with_steer(q);
    }
    let bash_task = BashTaskTool::new(bash.tracker().clone());
    registry.register(Arc::new(bash));
    registry.register(Arc::new(bash_task));
    registry.register(Arc::new(TodoWriteTool::new()));
}

/// Register the Step 20 delegation & clarification tools (`subagent` + `ask_user`) into `registry`.
pub fn register_agent_tools(
    registry: &mut ToolRegistry,
    subagent: SubagentTool,
    ask_user: AskUserTool,
) {
    registry.register(Arc::new(subagent));
    registry.register(Arc::new(ask_user));
}

/// Discovered `AGENTS.md` / `SKILL.md` / external hooks bundle for a workspace session.
#[derive(Debug, Clone, Default)]
pub struct WorkspaceExtensions {
    pub workspace_root: PathBuf,
    pub instructions: InstructionBundle,
    pub skills: SkillCatalog,
    pub hooks: ExternalHookConfig,
}

impl WorkspaceExtensions {
    /// Discover hierarchical instructions, progressive skills, and external lifecycle hooks.
    pub fn discover(workspace_root: &Path, user_config_dir: Option<&Path>) -> Self {
        let mut inst_cfg = InstructionDiscoveryConfig::new(workspace_root);
        let mut skill_cfg = SkillDiscoveryConfig::new(workspace_root);
        if let Some(dir) = user_config_dir {
            inst_cfg = inst_cfg.with_user_config_dir(dir);
            skill_cfg = skill_cfg.with_user_config_dir(dir);
        }
        Self {
            workspace_root: workspace_root.to_path_buf(),
            instructions: InstructionBundle::discover(&inst_cfg),
            skills: SkillCatalog::discover(&skill_cfg),
            hooks: ExternalHookConfig::discover(workspace_root, user_config_dir),
        }
    }

    /// Extend `workspace` with read-only access to discovered global skill directories.
    #[must_use]
    pub fn apply_read_roots(&self, workspace: WorkspaceContext) -> WorkspaceContext {
        let roots = self.skills.skill_read_roots();
        if roots.is_empty() {
            workspace
        } else {
            workspace.with_extra_read_roots(roots.iter().cloned())
        }
    }

    /// Compose static system prompt sections. Returns `base_prompt` unchanged when no
    /// instructions or skills were discovered, preserving cache/test parity.
    pub fn compose_system_prompt(&self, base_prompt: &str) -> String {
        let mut out = base_prompt.to_owned();
        if let Some(inst_section) = self.instructions.render_system_prompt_section() {
            out.push_str("\n\n");
            out.push_str(&inst_section);
        }
        if let Some(skill_section) = self.skills.render_system_prompt_section() {
            out.push_str("\n\n");
            out.push_str(&skill_section);
        }
        out
    }

    /// Build an [`ExternalHooksRunner`] if at least one external hook rule was discovered.
    pub fn hook_runner(&self) -> Option<ExternalHooksRunner> {
        if self.hooks.is_empty() {
            None
        } else {
            Some(ExternalHooksRunner::new(
                &self.workspace_root,
                self.hooks.rules.clone(),
            ))
        }
    }
}
