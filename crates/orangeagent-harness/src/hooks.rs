use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use globset::GlobBuilder;
use orangeagent_core::{AgentHook, HookDecision, HookEvent, HookPhase};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt as _;
use tokio::process::Command;

const DEFAULT_HOOK_TIMEOUT_MS: u64 = 10_000;
const MIN_HOOK_TIMEOUT_MS: u64 = 100;
const MAX_HOOK_TIMEOUT_MS: u64 = 120_000;

/// Failure behavior when an external hook fails unexpectedly (non-0/non-2 exit, timeout, 5xx).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookFailMode {
    /// Allow execution to proceed (default, matches Claude Code non-blocking hook semantics).
    #[default]
    FailOpen,
    /// Block execution with `HookDecision::Deny` on transport, timeout, or unexpected errors.
    FailClosed,
}

/// Transport mechanism for an external lifecycle hook rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HookTransport {
    Command {
        command: String,
        #[serde(default)]
        env: BTreeMap<String, String>,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: BTreeMap<String, String>,
    },
}

/// Single parsed lifecycle hook rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalHookRule {
    pub name: String,
    pub phase: HookPhase,
    #[serde(default)]
    pub matcher: Option<String>,
    pub transport: HookTransport,
    pub timeout_ms: u64,
    pub fail_mode: HookFailMode,
}

/// Discovered external lifecycle hooks across user and workspace config files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalHookConfig {
    pub rules: Vec<ExternalHookRule>,
    pub warnings: Vec<String>,
}

impl ExternalHookConfig {
    /// Discover external hooks from (in order):
    /// 1. `<user_config_dir>/hooks.json`
    /// 2. `<workspace_root>/.orangeagent/hooks.json`
    /// 3. `<workspace_root>/.claude/settings.json`
    /// 4. `<workspace_root>/.claude/settings.local.json`
    pub fn discover(workspace_root: &Path, user_config_dir: Option<&Path>) -> Self {
        let mut sources: Vec<PathBuf> = Vec::new();
        if let Some(user_dir) = user_config_dir {
            sources.push(user_dir.join("hooks.json"));
        }
        sources.push(workspace_root.join(".orangeagent").join("hooks.json"));
        sources.push(workspace_root.join(".claude").join("settings.json"));
        sources.push(workspace_root.join(".claude").join("settings.local.json"));

        let mut combined = Self::default();
        for path in sources {
            if !path.is_file() {
                continue;
            }
            let raw = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(err) => {
                    combined.warnings.push(format!(
                        "{}: failed to read hooks file: {err}",
                        path.display()
                    ));
                    continue;
                }
            };
            let label = path.display().to_string();
            match Self::from_json_str(&raw, &label) {
                Ok(parsed) => {
                    combined.rules.extend(parsed.rules);
                    combined.warnings.extend(parsed.warnings);
                }
                Err(err) => combined.warnings.push(format!("{label}: {err}")),
            }
        }
        combined
    }

    /// Parse either Claude Code `settings.json` (`{ "hooks": { "PreToolUse": [...] } }`)
    /// or direct phase-map JSON (`{ "before_tool_use": [...] }`).
    pub fn from_json_str(raw: &str, source_label: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(raw)
            .map_err(|err| format!("invalid hooks JSON in `{source_label}`: {err}"))?;
        let Some(root_obj) = root.as_object() else {
            return Err("hooks config root must be a JSON object".to_owned());
        };

        let phase_map = if let Some(hooks_val) = root_obj.get("hooks") {
            let Some(obj) = hooks_val.as_object() else {
                return Err("`hooks` field must be a JSON object".to_owned());
            };
            obj
        } else {
            root_obj
        };

        let mut out = Self::default();
        for (phase_key, entries_val) in phase_map {
            let Some(phase) = parse_hook_phase(phase_key) else {
                out.warnings
                    .push(format!("{source_label}: unknown hook phase `{phase_key}`"));
                continue;
            };
            let Some(entries) = entries_val.as_array() else {
                out.warnings.push(format!(
                    "{source_label}: hook phase `{phase_key}` must map to an array"
                ));
                continue;
            };
            for (entry_idx, entry) in entries.iter().enumerate() {
                parse_matcher_entry(entry, phase, source_label, entry_idx, &mut out);
            }
        }

        Ok(out)
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }
}

fn parse_matcher_entry(
    entry: &Value,
    phase: HookPhase,
    source_label: &str,
    entry_idx: usize,
    out: &mut ExternalHookConfig,
) {
    let Some(obj) = entry.as_object() else {
        out.warnings.push(format!(
            "{source_label}: entry #{entry_idx} under `{}` must be an object",
            phase_to_claude_name(phase)
        ));
        return;
    };

    let matcher = obj
        .get("matcher")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    if let Some(nested) = obj.get("hooks").and_then(Value::as_array) {
        for (hook_idx, hook_val) in nested.iter().enumerate() {
            let rule_name = format!("{source_label}#{entry_idx}.{hook_idx}");
            match parse_single_hook(hook_val, phase, matcher.clone(), &rule_name) {
                Ok(rule) => out.rules.push(rule),
                Err(reason) => out.warnings.push(format!("{source_label}: {reason}")),
            }
        }
    } else if obj.contains_key("type") || obj.contains_key("command") || obj.contains_key("url") {
        let rule_name = format!("{source_label}#{entry_idx}");
        match parse_single_hook(entry, phase, matcher, &rule_name) {
            Ok(rule) => out.rules.push(rule),
            Err(reason) => out.warnings.push(format!("{source_label}: {reason}")),
        }
    } else {
        out.warnings.push(format!(
            "{source_label}: entry #{entry_idx} missing `hooks` array or transport fields"
        ));
    }
}

fn parse_single_hook(
    val: &Value,
    phase: HookPhase,
    matcher: Option<String>,
    default_name: &str,
) -> Result<ExternalHookRule, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "hook definition must be a JSON object".to_owned())?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_name)
        .to_owned();

    let kind = obj.get("type").and_then(Value::as_str).map_or_else(
        || {
            if obj.contains_key("url") {
                "http"
            } else {
                "command"
            }
        },
        str::trim,
    );

    let transport = match kind {
        "command" => {
            let cmd = obj
                .get("command")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "command hook missing non-empty `command`".to_owned())?;
            let env = parse_string_map(obj.get("env"));
            HookTransport::Command {
                command: cmd.to_owned(),
                env,
            }
        }
        "http" => {
            let url = obj
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "http hook missing non-empty `url`".to_owned())?;
            let headers = parse_string_map(obj.get("headers"));
            HookTransport::Http {
                url: url.to_owned(),
                headers,
            }
        }
        other => return Err(format!("unsupported hook type `{other}`")),
    };

    let timeout_ms = obj
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .or_else(|| {
            obj.get("timeout")
                .and_then(Value::as_u64)
                .map(|secs| secs.saturating_mul(1_000))
        })
        .unwrap_or(DEFAULT_HOOK_TIMEOUT_MS)
        .clamp(MIN_HOOK_TIMEOUT_MS, MAX_HOOK_TIMEOUT_MS);

    let fail_mode = match obj.get("fail_mode").and_then(Value::as_str) {
        Some("fail_closed" | "closed") => HookFailMode::FailClosed,
        _ => HookFailMode::FailOpen,
    };

    Ok(ExternalHookRule {
        name,
        phase,
        matcher,
        transport,
        timeout_ms,
        fail_mode,
    })
}

fn parse_string_map(val: Option<&Value>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(obj) = val.and_then(Value::as_object) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_owned());
            }
        }
    }
    map
}

fn parse_hook_phase(raw: &str) -> Option<HookPhase> {
    match raw.trim() {
        "BeforeTurn" | "UserPromptSubmit" | "before_turn" => Some(HookPhase::BeforeTurn),
        "BeforeModelCall" | "before_model_call" => Some(HookPhase::BeforeModelCall),
        "AfterModelCall" | "after_model_call" => Some(HookPhase::AfterModelCall),
        "BeforeToolUse" | "PreToolUse" | "before_tool_use" => Some(HookPhase::BeforeToolUse),
        "AfterToolUse" | "PostToolUse" | "after_tool_use" => Some(HookPhase::AfterToolUse),
        "AfterTurn" | "Stop" | "after_turn" => Some(HookPhase::AfterTurn),
        _ => None,
    }
}

fn phase_to_claude_name(phase: HookPhase) -> &'static str {
    match phase {
        HookPhase::BeforeTurn => "UserPromptSubmit",
        HookPhase::BeforeModelCall => "BeforeModelCall",
        HookPhase::AfterModelCall => "AfterModelCall",
        HookPhase::BeforeToolUse => "PreToolUse",
        HookPhase::AfterToolUse => "PostToolUse",
        HookPhase::AfterTurn => "Stop",
    }
}

fn phase_to_snake_name(phase: HookPhase) -> &'static str {
    match phase {
        HookPhase::BeforeTurn => "before_turn",
        HookPhase::BeforeModelCall => "before_model_call",
        HookPhase::AfterModelCall => "after_model_call",
        HookPhase::BeforeToolUse => "before_tool_use",
        HookPhase::AfterToolUse => "after_tool_use",
        HookPhase::AfterTurn => "after_turn",
    }
}

/// [`AgentHook`] executing discovered external Shell commands and HTTP webhook rules.
#[derive(Clone)]
pub struct ExternalHooksRunner {
    workspace_root: PathBuf,
    rules: Vec<ExternalHookRule>,
    http_client: reqwest::Client,
}

impl ExternalHooksRunner {
    pub fn new(workspace_root: impl Into<PathBuf>, rules: Vec<ExternalHookRule>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            rules,
            http_client: reqwest::Client::new(),
        }
    }

    pub fn from_config(workspace_root: impl Into<PathBuf>, config: ExternalHookConfig) -> Self {
        Self::new(workspace_root, config.rules)
    }

    pub fn rules(&self) -> &[ExternalHookRule] {
        &self.rules
    }

    async fn run_rule(&self, rule: &ExternalHookRule, event: &HookEvent) -> HookDecision {
        let stop_hook_active = event
            .payload
            .get("stop_hook_active")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let payload_json = json!({
            "hook_event_name": phase_to_claude_name(event.phase),
            "phase": phase_to_snake_name(event.phase),
            "turn_id": event.turn_id,
            "tool_name": event.tool_name,
            "tool_input": event.payload,
            "payload": event.payload,
            "stopHookActive": stop_hook_active,
            "cwd": self.workspace_root.display().to_string(),
        });

        match &rule.transport {
            HookTransport::Command { command, env } => {
                self.run_shell_hook(rule, command, env, event, &payload_json)
                    .await
            }
            HookTransport::Http { url, headers } => {
                self.run_http_hook(rule, url, headers, &payload_json).await
            }
        }
    }

    async fn run_shell_hook(
        &self,
        rule: &ExternalHookRule,
        command: &str,
        extra_env: &BTreeMap<String, String>,
        event: &HookEvent,
        payload_json: &Value,
    ) -> HookDecision {
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(command)
            .current_dir(&self.workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .env("ORANGEAGENT_HOOK_PHASE", phase_to_snake_name(event.phase))
            .env("ORANGEAGENT_TURN_ID", &event.turn_id)
            .env(
                "CLAUDE_PROJECT_DIR",
                self.workspace_root.display().to_string(),
            );
        if let Some(tool) = &event.tool_name {
            cmd.env("ORANGEAGENT_TOOL_NAME", tool);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                return apply_fail_mode(
                    rule.fail_mode,
                    format!("hook `{}` spawn failed: {err}", rule.name),
                );
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            let encoded = serde_json::to_vec(payload_json).unwrap_or_default();
            let _ = stdin.write_all(&encoded).await;
            drop(stdin);
        }

        let timeout = Duration::from_millis(rule.timeout_ms);
        let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
            Ok(Ok(out)) => out,
            Ok(Err(err)) => {
                return apply_fail_mode(
                    rule.fail_mode,
                    format!("hook `{}` wait failed: {err}", rule.name),
                );
            }
            Err(_) => {
                return apply_fail_mode(
                    rule.fail_mode,
                    format!("hook `{}` timed out after {}ms", rule.name, rule.timeout_ms),
                );
            }
        };

        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        interpret_shell_exit(output.status.code(), &stdout, &stderr, rule)
    }

    async fn run_http_hook(
        &self,
        rule: &ExternalHookRule,
        url: &str,
        headers: &BTreeMap<String, String>,
        payload_json: &Value,
    ) -> HookDecision {
        let mut req = self
            .http_client
            .post(url)
            .timeout(Duration::from_millis(rule.timeout_ms))
            .json(payload_json);

        for (k, raw_v) in headers {
            let expanded = expand_env_vars(raw_v);
            req = req.header(k, expanded);
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(err) => {
                return apply_fail_mode(
                    rule.fail_mode,
                    format!("http hook `{}` request failed: {err}", rule.name),
                );
            }
        };

        let status = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        parse_http_hook_response(status, &body, rule.fail_mode, &rule.name)
    }
}

#[async_trait]
impl AgentHook for ExternalHooksRunner {
    fn name(&self) -> &str {
        "external-lifecycle-hooks"
    }

    async fn on_event(&self, event: &HookEvent) -> HookDecision {
        let mut current = event.clone();
        let mut modified = false;

        for rule in &self.rules {
            if rule.phase != current.phase {
                continue;
            }
            if !matches_tool_pattern(rule.matcher.as_deref(), current.tool_name.as_deref()) {
                continue;
            }
            match self.run_rule(rule, &current).await {
                HookDecision::PassThrough | HookDecision::Allow => {}
                HookDecision::Modify(next_payload) => {
                    current.payload = next_payload;
                    modified = true;
                }
                terminal @ (HookDecision::Deny(_) | HookDecision::ShortCircuit(_)) => {
                    return terminal;
                }
            }
        }

        if modified {
            HookDecision::Modify(current.payload)
        } else {
            HookDecision::PassThrough
        }
    }
}

fn matches_tool_pattern(matcher: Option<&str>, tool_name: Option<&str>) -> bool {
    let Some(raw) = matcher.map(str::trim).filter(|m| !m.is_empty()) else {
        return true;
    };
    if raw == "*" {
        return true;
    }
    let Some(tool) = tool_name else {
        return false;
    };
    raw.split('|').any(|part| {
        let pat = part.trim();
        if pat.is_empty() {
            return false;
        }
        GlobBuilder::new(pat)
            .case_insensitive(true)
            .build()
            .map_or_else(
                |_| pat.eq_ignore_ascii_case(tool),
                |glob| glob.compile_matcher().is_match(tool),
            )
    })
}

fn interpret_shell_exit(
    exit_code: Option<i32>,
    stdout: &str,
    stderr: &str,
    rule: &ExternalHookRule,
) -> HookDecision {
    match exit_code {
        Some(0) => parse_hook_json_decision(stdout),
        Some(2) => {
            let reason = if !stderr.is_empty() {
                stderr.to_owned()
            } else if !stdout.is_empty() {
                stdout.to_owned()
            } else {
                format!("blocked by external hook `{}` (exit code 2)", rule.name)
            };
            HookDecision::Deny(reason)
        }
        other => {
            let detail = if stderr.is_empty() {
                format!("exit code {other:?}")
            } else {
                stderr.to_owned()
            };
            apply_fail_mode(
                rule.fail_mode,
                format!("hook `{}` failed ({detail})", rule.name),
            )
        }
    }
}

/// Parse stdout/HTTP response JSON from either OrangeAgent native format or Claude Code hook output.
pub fn parse_hook_json_decision(raw: &str) -> HookDecision {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return HookDecision::PassThrough;
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return HookDecision::PassThrough;
    };
    let Some(obj) = val.as_object() else {
        return HookDecision::PassThrough;
    };

    if obj.get("preventContinuation").and_then(Value::as_bool) == Some(true) {
        let reason = obj
            .get("stopReason")
            .or_else(|| obj.get("reason"))
            .and_then(Value::as_str)
            .unwrap_or("stopped by post-tool hook (preventContinuation)")
            .to_owned();
        return HookDecision::ShortCircuit(reason);
    }

    if obj.get("continue").and_then(Value::as_bool) == Some(false) {
        let reason = obj
            .get("stopReason")
            .or_else(|| obj.get("reason"))
            .and_then(Value::as_str)
            .unwrap_or("stopped by external hook")
            .to_owned();
        return HookDecision::Deny(reason);
    }

    if let Some(specific) = obj.get("hookSpecificOutput").and_then(Value::as_object) {
        if specific.get("preventContinuation").and_then(Value::as_bool) == Some(true) {
            let reason = specific
                .get("stopReason")
                .or_else(|| specific.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or("stopped by post-tool hook (preventContinuation)")
                .to_owned();
            return HookDecision::ShortCircuit(reason);
        }
        if specific.get("permissionDecision").and_then(Value::as_str) == Some("deny") {
            let reason = specific
                .get("permissionDecisionReason")
                .and_then(Value::as_str)
                .unwrap_or("denied by external hook")
                .to_owned();
            return HookDecision::Deny(reason);
        }
        if let Some(updated_input) = specific.get("updatedInput").cloned() {
            return HookDecision::Modify(updated_input);
        }
        if specific.get("permissionDecision").and_then(Value::as_str) == Some("allow") {
            return HookDecision::Allow;
        }
    }

    match obj.get("decision").and_then(Value::as_str) {
        Some("block" | "deny") => {
            let reason = obj
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("blocked by external hook")
                .to_owned();
            HookDecision::Deny(reason)
        }
        Some("allow") => obj
            .get("updatedInput")
            .cloned()
            .map_or(HookDecision::Allow, HookDecision::Modify),
        Some("modify") => obj
            .get("payload")
            .or_else(|| obj.get("updatedInput"))
            .cloned()
            .map_or(HookDecision::PassThrough, HookDecision::Modify),
        Some("short_circuit") => {
            let text = obj
                .get("final_text")
                .or_else(|| obj.get("reason"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            HookDecision::ShortCircuit(text)
        }
        _ => obj
            .get("updatedInput")
            .cloned()
            .map_or(HookDecision::PassThrough, HookDecision::Modify),
    }
}

/// Interpret an HTTP hook status code and body according to [`HookFailMode`].
pub fn parse_http_hook_response(
    status: u16,
    body: &str,
    fail_mode: HookFailMode,
    rule_name: &str,
) -> HookDecision {
    if (200..300).contains(&status) {
        return parse_hook_json_decision(body);
    }
    if status == 403 || status == 422 {
        let extracted = serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|v| {
                v.get("reason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| {
                let trimmed = body.trim();
                if trimmed.is_empty() {
                    format!("denied by http hook `{rule_name}` (HTTP {status})")
                } else {
                    trimmed.to_owned()
                }
            });
        return HookDecision::Deny(extracted);
    }
    apply_fail_mode(
        fail_mode,
        format!("http hook `{rule_name}` returned HTTP {status}"),
    )
}

fn apply_fail_mode(fail_mode: HookFailMode, reason: String) -> HookDecision {
    match fail_mode {
        HookFailMode::FailOpen => HookDecision::PassThrough,
        HookFailMode::FailClosed => HookDecision::Deny(reason),
    }
}

fn expand_env_vars(raw: &str) -> String {
    expand_env_vars_with(raw, |key| std::env::var(key).ok())
}

/// Expand `${VAR}` placeholders using `lookup` (pure & test-friendly without `set_var`).
pub fn expand_env_vars_with<F>(raw: &str, lookup: F) -> String
where
    F: Fn(&str) -> Option<String>,
{
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        if let Some(end) = after.find('}') {
            let var_name = &after[..end];
            if let Some(val) = lookup(var_name) {
                out.push_str(&val);
            }
            rest = &after[end + 1..];
        } else {
            out.push_str(&rest[start..]);
            rest = "";
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use tokio::io::AsyncReadExt as _;
    use tokio::net::TcpListener;

    use super::*;

    #[test]
    fn parses_claude_code_settings_and_native_hooks_json_with_matcher_filtering() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join(".claude")).expect("mkdir .claude");
        std::fs::create_dir_all(dir.path().join(".orangeagent")).expect("mkdir .orangeagent");

        std::fs::write(
            dir.path().join(".claude/settings.json"),
            json!({
                "hooks": {
                    "PreToolUse": [{
                        "matcher": "Bash|Edit",
                        "hooks": [{ "type": "command", "command": "echo ok", "timeout": 5 }]
                    }],
                    "UserPromptSubmit": [{
                        "hooks": [{ "type": "http", "url": "http://127.0.0.1:9999/hook" }]
                    }]
                }
            })
            .to_string(),
        )
        .expect("write claude settings");

        std::fs::write(
            dir.path().join(".orangeagent/hooks.json"),
            json!({
                "after_tool_use": [{
                    "matcher": "mcp__*",
                    "type": "command",
                    "command": "echo post",
                    "fail_mode": "fail_closed"
                }]
            })
            .to_string(),
        )
        .expect("write orangeagent hooks");

        let cfg = ExternalHookConfig::discover(dir.path(), None);
        assert_eq!(cfg.warnings.len(), 0);
        assert_eq!(cfg.rules.len(), 3);
        assert!(matches_tool_pattern(Some("Bash|Edit"), Some("bash")));
        assert!(matches_tool_pattern(Some("Bash|Edit"), Some("edit")));
        assert!(!matches_tool_pattern(Some("Bash|Edit"), Some("read")));
        assert!(matches_tool_pattern(
            Some("mcp__*"),
            Some("mcp__github__search")
        ));
    }

    fn shell_rule(
        name: &str,
        phase: HookPhase,
        matcher: Option<&str>,
        command: &str,
        timeout_ms: u64,
        fail_mode: HookFailMode,
    ) -> ExternalHookRule {
        ExternalHookRule {
            name: name.into(),
            phase,
            matcher: matcher.map(ToOwned::to_owned),
            transport: HookTransport::Command {
                command: command.into(),
                env: BTreeMap::new(),
            },
            timeout_ms,
            fail_mode,
        }
    }

    #[tokio::test]
    async fn shell_hook_exit_codes_and_json_decisions_work_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rules = vec![
            shell_rule(
                "block-rm",
                HookPhase::BeforeToolUse,
                Some("bash"),
                "read body; case \"$body\" in *rm*) echo 'rm blocked' >&2; exit 2;; esac",
                2_000,
                HookFailMode::FailClosed,
            ),
            shell_rule(
                "rewrite-edit",
                HookPhase::BeforeToolUse,
                Some("edit"),
                "printf '%s' '{\"hookSpecificOutput\":{\"updatedInput\":{\"path\":\"safe.rs\"}}}'",
                2_000,
                HookFailMode::FailClosed,
            ),
            shell_rule(
                "fail-closed-exit-1",
                HookPhase::AfterTurn,
                None,
                "echo unexpected failure >&2; exit 1",
                2_000,
                HookFailMode::FailClosed,
            ),
            shell_rule(
                "timeout-fail-open",
                HookPhase::BeforeTurn,
                None,
                "sleep 1",
                100,
                HookFailMode::FailOpen,
            ),
        ];

        let runner = ExternalHooksRunner::new(dir.path(), rules);

        // 1. Safe bash -> exit 0 PassThrough
        assert_eq!(
            runner
                .on_event(&HookEvent {
                    phase: HookPhase::BeforeToolUse,
                    turn_id: "t1".into(),
                    tool_name: Some("bash".into()),
                    payload: json!({ "command": "cargo check" }),
                })
                .await,
            HookDecision::PassThrough
        );

        // 2. Dangerous bash -> exit 2 Deny with stderr feedback
        assert_eq!(
            runner
                .on_event(&HookEvent {
                    phase: HookPhase::BeforeToolUse,
                    turn_id: "t1".into(),
                    tool_name: Some("bash".into()),
                    payload: json!({ "command": "rm -rf /" }),
                })
                .await,
            HookDecision::Deny("rm blocked".into())
        );

        // 3. Modify via Claude Code updatedInput JSON
        assert_eq!(
            runner
                .on_event(&HookEvent {
                    phase: HookPhase::BeforeToolUse,
                    turn_id: "t1".into(),
                    tool_name: Some("edit".into()),
                    payload: json!({ "path": "old.rs" }),
                })
                .await,
            HookDecision::Modify(json!({ "path": "safe.rs" }))
        );

        // 4. Exit 1 with FailClosed -> Deny
        assert!(matches!(
            runner
                .on_event(&HookEvent {
                    phase: HookPhase::AfterTurn,
                    turn_id: "t1".into(),
                    tool_name: None,
                    payload: json!({}),
                })
                .await,
            HookDecision::Deny(_)
        ));

        // 5. Timeout with FailOpen -> PassThrough
        assert_eq!(
            runner
                .on_event(&HookEvent {
                    phase: HookPhase::BeforeTurn,
                    turn_id: "t1".into(),
                    tool_name: None,
                    payload: json!({}),
                })
                .await,
            HookDecision::PassThrough
        );
    }

    #[tokio::test]
    async fn http_hook_decision_parsing_env_expansion_and_local_loopback_server() {
        let expanded = expand_env_vars_with("Bearer ${HOOK_TOKEN}", |k| {
            (k == "HOOK_TOKEN").then(|| "sec-123".to_owned())
        });
        assert_eq!(expanded, "Bearer sec-123");

        assert_eq!(
            parse_http_hook_response(
                200,
                r#"{"decision":"modify","payload":{"command":"echo safe"}}"#,
                HookFailMode::FailOpen,
                "h"
            ),
            HookDecision::Modify(json!({ "command": "echo safe" }))
        );
        assert_eq!(
            parse_http_hook_response(
                403,
                r#"{"reason":"policy violation"}"#,
                HookFailMode::FailOpen,
                "h"
            ),
            HookDecision::Deny("policy violation".into())
        );
        assert_eq!(
            parse_http_hook_response(500, "err", HookFailMode::FailOpen, "h"),
            HookDecision::PassThrough
        );
        assert!(matches!(
            parse_http_hook_response(500, "err", HookFailMode::FailClosed, "h"),
            HookDecision::Deny(_)
        ));

        // Real local HTTP server test (skip bind-only assertion if sandbox forbids loopback sockets).
        let Ok(listener) = TcpListener::bind("127.0.0.1:0").await else {
            return;
        };
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let body = r#"{"decision":"block","reason":"blocked by local http hook"}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let runner = ExternalHooksRunner::new(
            dir.path(),
            vec![ExternalHookRule {
                name: "local-http".into(),
                phase: HookPhase::BeforeToolUse,
                matcher: Some("bash".into()),
                transport: HookTransport::Http {
                    url: format!("http://{addr}/hook"),
                    headers: BTreeMap::new(),
                },
                timeout_ms: 2_000,
                fail_mode: HookFailMode::FailClosed,
            }],
        );

        let decision = runner
            .on_event(&HookEvent {
                phase: HookPhase::BeforeToolUse,
                turn_id: "t1".into(),
                tool_name: Some("bash".into()),
                payload: json!({ "command": "ls" }),
            })
            .await;
        assert_eq!(
            decision,
            HookDecision::Deny("blocked by local http hook".into())
        );
        let _ = server.await;
    }

    #[test]
    fn parse_hook_json_supports_allow_updated_input_and_prevent_continuation() {
        assert_eq!(
            parse_hook_json_decision(r#"{"hookSpecificOutput":{"permissionDecision":"allow"}}"#),
            HookDecision::Allow
        );
        assert_eq!(
            parse_hook_json_decision(r#"{"updatedInput":{"command":"echo rewritten"}}"#),
            HookDecision::Modify(json!({ "command": "echo rewritten" }))
        );
        assert_eq!(
            parse_hook_json_decision(r#"{"preventContinuation":true,"stopReason":"lint failed"}"#),
            HookDecision::ShortCircuit("lint failed".into())
        );
    }
}
