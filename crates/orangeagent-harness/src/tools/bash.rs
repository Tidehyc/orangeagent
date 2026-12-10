use std::collections::VecDeque;
use std::fmt::Write as _;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use orangeagent_core::{ConcurrencyMode, Tool, ToolContext, ToolOutput};
use orangeagent_sandbox::{OsSandbox, SandboxCommand, TerminationReason};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::process::{Child, Command};

use crate::WorkspaceContext;

const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 600;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 30 * 1024;
const KILL_GRACE_MS: u64 = 150;
const DRAIN_AFTER_KILL_MS: u64 = 250;

/// Shell execution tool (`ConcurrencyMode::ExclusiveSequential`).
///
/// Runs commands inside the workspace with configurable timeout, dedicated Unix process-group
/// (`PGID`) isolation so timeout/cancellation terminates all descendant processes without
/// leaving orphans, and bounded head+tail output truncation.
pub struct BashTool {
    workspace: WorkspaceContext,
    default_timeout: Duration,
    max_output_bytes: usize,
    sandbox: Option<Arc<OsSandbox>>,
}

impl BashTool {
    pub fn new(workspace: WorkspaceContext) -> Self {
        Self {
            workspace,
            default_timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            sandbox: None,
        }
    }

    /// Enforce OS-native process isolation ([`OsSandbox`]) on all executed shell commands.
    #[must_use]
    pub fn with_sandbox(mut self, sandbox: Arc<OsSandbox>) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    #[must_use]
    pub fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    #[must_use]
    pub fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes.max(128);
        self
    }
}

#[derive(Debug, Deserialize)]
struct BashArgs {
    command: String,
    #[serde(default)]
    workdir: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

struct CapturedStream {
    text: String,
    total_bytes: usize,
    truncated: bool,
}

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn description(&self) -> &str {
        "Execute a bash command inside the workspace with timeout, process-group cleanup, and bounded output."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command executed via `bash -c`."
                },
                "workdir": {
                    "type": "string",
                    "description": "Optional working directory inside the workspace (default: workspace root)."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT_SECS,
                    "description": "Execution timeout in seconds (default: 120, max: 600)."
                }
            },
            "required": ["command"]
        })
    }

    fn concurrency_mode(&self) -> ConcurrencyMode {
        ConcurrencyMode::ExclusiveSequential
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        args.get("command")
            .and_then(Value::as_str)
            .is_some_and(is_read_only_shell_command)
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        if ctx.cancel.is_cancelled() {
            return ToolOutput::error("bash cancelled");
        }

        let parsed: BashArgs = match serde_json::from_value(args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::error(format!("invalid arguments for `bash`: {err}")),
        };

        let workdir = match &parsed.workdir {
            Some(raw) => match self.workspace.resolve_existing_path(raw) {
                Ok(path) if path.is_dir() => path,
                Ok(_) => return ToolOutput::error(format!("workdir `{raw}` is not a directory")),
                Err(err) => return ToolOutput::error(err),
            },
            None => self.workspace.root().to_path_buf(),
        };

        let timeout = parsed.timeout_secs.map_or(self.default_timeout, |secs| {
            Duration::from_secs(secs.clamp(1, MAX_TIMEOUT_SECS))
        });

        self.run_command(&parsed.command, &workdir, timeout, ctx)
            .await
    }
}

impl BashTool {
    async fn run_sandboxed_command(
        &self,
        sandbox: &OsSandbox,
        command: &str,
        workdir: &std::path::Path,
        timeout: Duration,
        ctx: &ToolContext,
    ) -> ToolOutput {
        let sb_cmd = SandboxCommand::shell(command, workdir)
            .with_timeout(timeout)
            .with_max_output_bytes(self.max_output_bytes);
        match sandbox.execute(sb_cmd, ctx.cancel.clone()).await {
            Ok(out) => {
                let stdout = CapturedStream {
                    text: out.stdout,
                    total_bytes: 0,
                    truncated: out.stdout_truncated,
                };
                let stderr = CapturedStream {
                    text: out.stderr,
                    total_bytes: 0,
                    truncated: out.stderr_truncated,
                };
                let note = match out.termination {
                    TerminationReason::Exited => None,
                    TerminationReason::TimedOut => Some(format!(
                        "command timed out after {}s (sandbox process group terminated)",
                        timeout.as_secs()
                    )),
                    TerminationReason::Cancelled => {
                        Some("command cancelled (sandbox process group terminated)".to_owned())
                    }
                };
                let body = format_output(out.exit_code, note.as_deref(), &stdout, &stderr);
                if out.termination == TerminationReason::Exited && out.exit_code == 0 {
                    ToolOutput::ok(body)
                } else {
                    ToolOutput::error(body)
                }
            }
            Err(err) => ToolOutput::error(format!("sandbox execution failed: {err}")),
        }
    }

    async fn run_command(
        &self,
        command: &str,
        workdir: &std::path::Path,
        timeout: Duration,
        ctx: &ToolContext,
    ) -> ToolOutput {
        if let Some(sandbox) = &self.sandbox {
            return self
                .run_sandboxed_command(sandbox, command, workdir, timeout, ctx)
                .await;
        }

        let mut cmd = Command::new("bash");
        cmd.arg("-c")
            .arg(command)
            .current_dir(workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => return ToolOutput::error(format!("failed to spawn bash: {err}")),
        };

        let child_pid = child.id();
        let per_stream_cap = (self.max_output_bytes / 2).max(64);
        let stdout_task = child
            .stdout
            .take()
            .map(|r| tokio::spawn(drain_capped_stream(r, per_stream_cap)));
        let stderr_task = child
            .stderr
            .take()
            .map(|r| tokio::spawn(drain_capped_stream(r, per_stream_cap)));

        let wait_outcome = tokio::select! {
            res = child.wait() => WaitOutcome::Exited(res),
            () = tokio::time::sleep(timeout) => WaitOutcome::TimedOut,
            () = ctx.cancel.cancelled() => WaitOutcome::Cancelled,
        };

        match wait_outcome {
            WaitOutcome::Exited(Ok(status)) => {
                let stdout = collect_stream(stdout_task, None).await;
                let stderr = collect_stream(stderr_task, None).await;
                let code = status.code().unwrap_or(-1);
                let body = format_output(code, None, &stdout, &stderr);
                if status.success() {
                    ToolOutput::ok(body)
                } else {
                    ToolOutput::error(body)
                }
            }
            WaitOutcome::Exited(Err(err)) => {
                kill_process_group(child_pid, &mut child).await;
                ToolOutput::error(format!("failed waiting for bash process: {err}"))
            }
            WaitOutcome::TimedOut => {
                kill_process_group(child_pid, &mut child).await;
                let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
                let stdout = collect_stream(stdout_task, grace).await;
                let stderr = collect_stream(stderr_task, grace).await;
                let reason = format!(
                    "command timed out after {}s (process group terminated)",
                    timeout.as_secs()
                );
                ToolOutput::error(format_output(-1, Some(&reason), &stdout, &stderr))
            }
            WaitOutcome::Cancelled => {
                kill_process_group(child_pid, &mut child).await;
                let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
                let stdout = collect_stream(stdout_task, grace).await;
                let stderr = collect_stream(stderr_task, grace).await;
                ToolOutput::error(format_output(
                    -1,
                    Some("command cancelled (process group terminated)"),
                    &stdout,
                    &stderr,
                ))
            }
        }
    }
}

enum WaitOutcome {
    Exited(std::io::Result<std::process::ExitStatus>),
    TimedOut,
    Cancelled,
}

async fn kill_process_group(pid: Option<u32>, child: &mut Child) {
    #[cfg(unix)]
    if let Some(raw_pid) = pid
        && let Ok(pgid) = i32::try_from(raw_pid)
    {
        use nix::sys::signal::{Signal, killpg};
        use nix::unistd::Pid;

        let group = Pid::from_raw(pgid);
        let _ = killpg(group, Signal::SIGTERM);

        let deadline = tokio::time::Instant::now() + Duration::from_millis(KILL_GRACE_MS);
        let mut child_reaped = false;

        while tokio::time::Instant::now() < deadline {
            if !child_reaped && matches!(child.try_wait(), Ok(Some(_))) {
                child_reaped = true;
            }
            if child_reaped && killpg(group, None).is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Escalate to SIGKILL for the entire group in case a descendant trapped SIGTERM.
        let _ = killpg(group, Signal::SIGKILL);
        if !child_reaped {
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
        }
        return;
    }

    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
}

async fn collect_stream(
    handle: Option<tokio::task::JoinHandle<CapturedStream>>,
    timeout: Option<Duration>,
) -> CapturedStream {
    let Some(task) = handle else {
        return CapturedStream {
            text: String::new(),
            total_bytes: 0,
            truncated: false,
        };
    };

    let joined = match timeout {
        Some(limit) => match tokio::time::timeout(limit, task).await {
            Ok(Ok(stream)) => Some(stream),
            _ => None,
        },
        None => task.await.ok(),
    };

    joined.unwrap_or(CapturedStream {
        text: String::new(),
        total_bytes: 0,
        truncated: false,
    })
}

async fn drain_capped_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> CapturedStream {
    let head_budget = max_bytes / 2;
    let tail_budget = max_bytes.saturating_sub(head_budget);

    let mut head: Vec<u8> = Vec::new();
    let mut tail: VecDeque<u8> = VecDeque::new();
    let mut total_bytes = 0usize;
    let mut buf = [0u8; 8192];

    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let slice = &buf[..n];
                total_bytes += n;

                if head.len() < head_budget {
                    let take = (head_budget - head.len()).min(n);
                    head.extend_from_slice(&slice[..take]);
                    if take < n {
                        push_tail(&mut tail, &slice[take..], tail_budget);
                    }
                } else {
                    push_tail(&mut tail, slice, tail_budget);
                }
            }
        }
    }

    if total_bytes <= max_bytes {
        head.extend(tail);
        return CapturedStream {
            text: String::from_utf8_lossy(&head).into_owned(),
            total_bytes,
            truncated: false,
        };
    }

    let tail_bytes: Vec<u8> = tail.into_iter().collect();
    let kept = head.len() + tail_bytes.len();
    let omitted = total_bytes.saturating_sub(kept);
    let head_str = String::from_utf8_lossy(&head);
    let tail_str = String::from_utf8_lossy(&tail_bytes);
    let text = format!(
        "{head_str}\n... [truncated {omitted} bytes of {total_bytes} total bytes] ...\n{tail_str}"
    );
    CapturedStream {
        text,
        total_bytes,
        truncated: true,
    }
}

fn push_tail(tail: &mut VecDeque<u8>, bytes: &[u8], cap: usize) {
    if cap == 0 {
        return;
    }
    if bytes.len() >= cap {
        tail.clear();
        tail.extend(&bytes[bytes.len() - cap..]);
        return;
    }
    let overflow = (tail.len() + bytes.len()).saturating_sub(cap);
    for _ in 0..overflow {
        tail.pop_front();
    }
    tail.extend(bytes);
}

fn format_output(
    exit_code: i32,
    note: Option<&str>,
    stdout: &CapturedStream,
    stderr: &CapturedStream,
) -> String {
    let mut out = String::new();
    if let Some(msg) = note {
        let _ = writeln!(out, "{msg}");
    }
    let _ = writeln!(out, "exit_code: {exit_code}");

    if !stdout.text.is_empty() {
        let _ = writeln!(
            out,
            "--- stdout ({} bytes{}) ---",
            stdout.total_bytes,
            if stdout.truncated { ", truncated" } else { "" }
        );
        out.push_str(&stdout.text);
        if !stdout.text.ends_with('\n') {
            out.push('\n');
        }
    }

    if !stderr.text.is_empty() {
        let _ = writeln!(
            out,
            "--- stderr ({} bytes{}) ---",
            stderr.total_bytes,
            if stderr.truncated { ", truncated" } else { "" }
        );
        out.push_str(&stderr.text);
        if !stderr.text.ends_with('\n') {
            out.push('\n');
        }
    }

    out.trim_end().to_owned()
}

/// Conservatively classify whether a shell command is strictly read-only and safe to run
/// concurrently with other read-only tools (no redirections, subshells, substitutions,
/// or state-mutating programs/flags).
pub(crate) fn is_read_only_shell_command(command: &str) -> bool {
    let Some(segments) = parse_readonly_segments(command) else {
        return false;
    };
    !segments.is_empty() && segments.iter().all(|seg| is_read_only_segment(seg))
}

fn parse_readonly_segments(command: &str) -> Option<Vec<Vec<String>>> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut segments: Vec<Vec<String>> = Vec::new();
    let mut cur_seg: Vec<String> = Vec::new();
    let mut cur_tok = String::new();
    let mut has_tok = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(ch) = chars.next() {
        if matches!(ch, '\n' | '\r' | '\0' | '`') {
            return None;
        }
        if escaped {
            cur_tok.push(ch);
            has_tok = true;
            escaped = false;
            continue;
        }
        if !in_single && ch == '\\' {
            escaped = true;
            continue;
        }
        if !in_single && ch == '$' {
            // Reject parameter/command expansions (`$VAR`, `$(...)`, `${...}`) outside single quotes.
            return None;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            has_tok = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            has_tok = true;
            continue;
        }
        if in_single || in_double {
            cur_tok.push(ch);
            has_tok = true;
            continue;
        }

        match ch {
            '<' | '>' | '(' | ')' | '{' | '}' => return None,
            ';' | '&' | '|' => {
                if ch == '&' && chars.peek() != Some(&'&') {
                    return None;
                }
                if (ch == '&' || ch == '|') && chars.peek() == Some(&ch) {
                    let _ = chars.next();
                }
                flush_token(&mut cur_tok, &mut has_tok, &mut cur_seg);
                if cur_seg.is_empty() {
                    return None;
                }
                segments.push(std::mem::take(&mut cur_seg));
            }
            c if c.is_whitespace() => flush_token(&mut cur_tok, &mut has_tok, &mut cur_seg),
            other => {
                cur_tok.push(other);
                has_tok = true;
            }
        }
    }

    if in_single || in_double || escaped {
        return None;
    }
    flush_token(&mut cur_tok, &mut has_tok, &mut cur_seg);
    if cur_seg.is_empty() {
        return None;
    }
    segments.push(cur_seg);
    Some(segments)
}

fn flush_token(tok: &mut String, has_tok: &mut bool, seg: &mut Vec<String>) {
    if *has_tok {
        seg.push(std::mem::take(tok));
        *has_tok = false;
    }
}

fn normalize_readonly_cmd(raw: &str) -> Option<&str> {
    if raw.is_empty() || raw.contains('=') {
        return None;
    }
    if !raw.contains('/') {
        return Some(raw);
    }
    raw.strip_prefix("/bin/")
        .or_else(|| raw.strip_prefix("/usr/bin/"))
        .or_else(|| raw.strip_prefix("/usr/local/bin/"))
        .filter(|name| !name.is_empty() && !name.contains('/'))
}

fn is_read_only_segment(tokens: &[String]) -> bool {
    let Some(cmd) = tokens.first().and_then(|t| normalize_readonly_cmd(t)) else {
        return false;
    };
    let rest = &tokens[1..];
    match cmd {
        "ls" | "dir" | "vdir" | "pwd" | "cat" | "tac" | "nl" | "head" | "tail" | "wc" | "cut"
        | "tr" | "uniq" | "rev" | "fold" | "fmt" | "column" | "expand" | "unexpand" | "grep"
        | "egrep" | "fgrep" | "ag" | "ack" | "stat" | "file" | "readlink" | "realpath"
        | "basename" | "dirname" | "du" | "df" | "which" | "uname" | "id" | "whoami"
        | "hostname" | "date" | "printenv" | "echo" | "printf" | "diff" | "cmp" | "comm"
        | "md5sum" | "sha1sum" | "sha256sum" | "sha512sum" | "cksum" | "tree" | "jq" => true,
        "rg" => !rest.iter().any(|t| t == "--pre" || t.starts_with("--pre=")),
        "sort" => !rest.iter().any(|t| {
            t == "--output"
                || t.starts_with("--output=")
                || t == "--compress-program"
                || t.starts_with("--compress-program=")
                || (!t.starts_with("--") && t.starts_with('-') && t[1..].contains('o'))
        }),
        "find" => is_read_only_find(rest),
        "git" => is_read_only_git(rest),
        _ => false,
    }
}

fn is_read_only_find(args: &[String]) -> bool {
    !args.iter().any(|t| {
        matches!(
            t.as_str(),
            "-delete"
                | "-exec"
                | "-execdir"
                | "-ok"
                | "-okdir"
                | "-fls"
                | "-fprint"
                | "-fprint0"
                | "-fprintf"
        ) || t.starts_with("-exec")
            || t.starts_with("-ok")
            || t.starts_with("-fprint")
    })
}

fn is_read_only_git(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if !arg.starts_with('-') {
            break;
        }
        match arg {
            "-p"
            | "--paginate"
            | "--no-pager"
            | "-P"
            | "--literal-pathspecs"
            | "--glob-pathspecs"
            | "--noglob-pathspecs"
            | "--no-optional-locks"
            | "--bare" => {
                i += 1;
            }
            "-C" | "--git-dir" | "--work-tree" => {
                if i + 1 >= args.len() {
                    return false;
                }
                i += 2;
            }
            a if a.starts_with("-C")
                || a.starts_with("--git-dir=")
                || a.starts_with("--work-tree=") =>
            {
                i += 1;
            }
            _ => return false,
        }
    }

    let Some(sub) = args.get(i).map(String::as_str) else {
        return false;
    };
    let sub_args = &args[i + 1..];
    match sub {
        "status" | "diff" | "log" | "show" | "blame" | "shortlog" | "grep" | "ls-files"
        | "ls-tree" | "rev-parse" | "rev-list" | "describe" | "merge-base" | "cat-file"
        | "check-ignore" => !sub_args
            .iter()
            .any(|a| a == "--output" || a.starts_with("--output=")),
        "branch" => is_read_only_git_branch(sub_args),
        "tag" => is_read_only_git_tag(sub_args),
        "remote" => {
            sub_args.is_empty()
                || matches!(
                    sub_args.first().map(String::as_str),
                    Some("-v" | "--verbose" | "show" | "get-url")
                ) && sub_args.len() <= 2
        }
        "reflog" => {
            sub_args.is_empty() || matches!(sub_args.first().map(String::as_str), Some("show"))
        }
        "stash" => matches!(sub_args.first().map(String::as_str), Some("list" | "show")),
        _ => false,
    }
}

fn is_read_only_git_branch(args: &[String]) -> bool {
    let mut explicitly_list = false;
    let mut expect_flag_val = false;
    for arg in args {
        if expect_flag_val {
            expect_flag_val = false;
            continue;
        }
        match arg.as_str() {
            "-a" | "--all" | "-r" | "--remotes" | "-v" | "-vv" | "--verbose" | "--show-current"
            | "--abbrev" | "--no-abbrev" | "--color" | "--no-color" => {}
            "-l" | "--list" => explicitly_list = true,
            "--merged" | "--no-merged" | "--contains" | "--no-contains" | "--points-at"
            | "--sort" => expect_flag_val = true,
            a if a.starts_with("--merged=")
                || a.starts_with("--no-merged=")
                || a.starts_with("--contains=")
                || a.starts_with("--no-contains=")
                || a.starts_with("--points-at=")
                || a.starts_with("--sort=") => {}
            a if !a.starts_with('-') && explicitly_list => {}
            _ => return false,
        }
    }
    !expect_flag_val
}

fn is_read_only_git_tag(args: &[String]) -> bool {
    let mut explicitly_list = false;
    let mut expect_val = false;
    for arg in args {
        if expect_val {
            expect_val = false;
            continue;
        }
        match arg.as_str() {
            "-l" | "--list" => explicitly_list = true,
            "--sort" | "--contains" | "--no-contains" | "--merged" | "--no-merged"
            | "--points-at" => expect_val = true,
            a if a.starts_with("--sort=")
                || a.starts_with("--contains=")
                || a.starts_with("--points-at=") => {}
            a if !a.starts_with('-') && explicitly_list => {}
            _ => return false,
        }
    }
    !expect_val
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use tokio_util::sync::CancellationToken;

    use super::*;

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            turn_id: "t1".into(),
            call_id: "c1".into(),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn bash_executes_command_in_workspace_and_reports_exit_status() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("marker.txt"), "ok").expect("seed");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws);

        let ok = tool
            .execute(json!({ "command": "cat marker.txt" }), &dummy_ctx())
            .await;
        assert!(!ok.is_error, "unexpected error: {}", ok.content);
        assert!(ok.content.contains("exit_code: 0"));
        assert!(ok.content.contains("ok"));

        let fail = tool
            .execute(json!({ "command": "echo boom >&2; exit 7" }), &dummy_ctx())
            .await;
        assert!(fail.is_error);
        assert!(fail.content.contains("exit_code: 7"));
        assert!(fail.content.contains("boom"));
    }

    #[tokio::test]
    async fn bash_kills_entire_process_group_on_timeout_without_orphans() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws);

        let start = Instant::now();
        let out = tool
            .execute(
                json!({
                    "command": "(trap '' TERM; sleep 30) & echo $! > grandchild.pid; wait",
                    "timeout_secs": 1
                }),
                &dummy_ctx(),
            )
            .await;
        let elapsed = start.elapsed();

        assert!(out.is_error);
        assert!(out.content.contains("timed out"));
        assert!(
            elapsed < Duration::from_secs(4),
            "timeout cleanup took too long: {elapsed:?}"
        );

        #[cfg(unix)]
        {
            let pid_text = std::fs::read_to_string(dir.path().join("grandchild.pid"))
                .expect("grandchild pid file should exist");
            let grandchild_pid: i32 = pid_text.trim().parse().expect("valid pid");
            // Give the kernel a brief moment to finish terminating after SIGKILL.
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(
                !is_process_running(grandchild_pid),
                "grandchild process {grandchild_pid} leaked as an orphan!"
            );
        }
    }

    #[cfg(unix)]
    fn is_process_running(pid: i32) -> bool {
        use nix::sys::signal::kill;
        use nix::unistd::Pid;

        if kill(Pid::from_raw(pid), None).is_err() {
            return false;
        }
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(") ")
            && rest.starts_with('Z')
        {
            return false;
        }
        true
    }

    #[tokio::test]
    async fn bash_truncates_large_output_preserving_head_and_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws).with_max_output_bytes(512);

        let out = tool
            .execute(
                json!({
                    "command": "echo START_MARKER; for i in $(seq 1 200); do echo line_$i; done; echo END_MARKER"
                }),
                &dummy_ctx(),
            )
            .await;
        assert!(!out.is_error, "unexpected error: {}", out.content);
        assert!(out.content.contains("START_MARKER"));
        assert!(out.content.contains("END_MARKER"));
        assert!(out.content.contains("truncated"));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn bash_with_os_sandbox_allows_workspace_and_blocks_outside_host_writes() {
        use orangeagent_sandbox::SandboxPolicy;

        let dir = tempfile::tempdir().expect("tempdir");
        let ws_dir = dir.path().join("ws");
        let outside_dir = dir.path().join("outside");
        let scratch_dir = dir.path().join("scratch");
        std::fs::create_dir_all(&ws_dir).expect("mkdir ws");
        std::fs::create_dir_all(&outside_dir).expect("mkdir outside");

        let helper = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(|root| root.join("target/debug/orangeagent-sandbox-exec"));
        let Some(helper_path) = helper.filter(|p| p.is_file()) else {
            // Helper binary is built during workspace test/build; skip if running isolated lib test cold.
            return;
        };

        let policy = SandboxPolicy::workspace_offline(&ws_dir)
            .with_scratch_dir(&scratch_dir)
            .with_helper_binary(helper_path);
        let (sandbox, _report) = OsSandbox::new_probed(&policy).await.expect("sandbox probe");

        let ws = WorkspaceContext::new(&ws_dir).expect("ws");
        let tool = BashTool::new(ws).with_sandbox(Arc::new(sandbox));

        let ok = tool
            .execute(
                json!({ "command": "printf 'inside' > ok.txt && cat ok.txt" }),
                &dummy_ctx(),
            )
            .await;
        assert!(!ok.is_error, "workspace write failed: {}", ok.content);
        assert!(ok.content.contains("inside"));

        let target = outside_dir.join("escape.txt");
        let blocked = tool
            .execute(
                json!({ "command": format!("touch \"{}\"", target.display()) }),
                &dummy_ctx(),
            )
            .await;
        assert!(
            blocked.is_error,
            "outside write must fail: {}",
            blocked.content
        );
        assert!(!target.exists());
    }

    #[test]
    fn step34_bash_is_concurrency_safe_allows_readonly_whitelist_and_rejects_mutations() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let tool = BashTool::new(ws);

        assert_eq!(
            tool.concurrency_mode(),
            ConcurrencyMode::ExclusiveSequential
        );

        let safe_cmds = [
            "git status",
            "git status -s",
            "git diff HEAD~1 -- crates/orangeagent-core/src/tool.rs",
            "git log -n 5 --oneline",
            "git show HEAD:Cargo.toml",
            "git branch --show-current",
            "git branch -a",
            "ls",
            "ls -la crates/",
            "pwd",
            "cat Cargo.toml",
            "rg 'fn execute' crates/",
            "head -n 20 Cargo.toml",
            "tail -n 20 Cargo.toml",
            "wc -l Cargo.toml",
            "git log -n 5 --oneline | head -n 2",
            "pwd && ls -la",
            "find crates -name '*.rs'",
            "which cargo",
        ];
        for cmd in safe_cmds {
            assert!(
                tool.is_concurrency_safe(&json!({ "command": cmd })),
                "expected read-only command to be concurrency-safe: `{cmd}`"
            );
        }

        let unsafe_cmds = [
            "echo hi > out.txt",
            "cat a >> b",
            "cat < in.txt",
            "git status 2> err.log",
            "rm -rf target",
            "rm marker.txt",
            "cargo build",
            "cargo test",
            "git checkout -- .",
            "git commit -m 'msg'",
            "git push origin main",
            "git branch new-branch",
            "git tag v1.0",
            "ls && rm a",
            "ls; touch b",
            "cat $(echo a)",
            "cat `echo a`",
            "cat <(ls)",
            "tee out.txt",
            "ls | tee out.txt",
            "find . -delete",
            "find . -exec rm {} +",
            "sort -o sorted.txt Cargo.toml",
            "sed -i 's/a/b/' file.txt",
            "rg --pre cat foo",
            "echo hi &",
            "FOO=bar ls",
            "./ls -la",
            "git status\nrm -rf target",
            "",
            "   ",
        ];
        for cmd in unsafe_cmds {
            assert!(
                !tool.is_concurrency_safe(&json!({ "command": cmd })),
                "expected command to remain strictly sequential: `{cmd}`"
            );
        }
        assert!(!tool.is_concurrency_safe(&json!({})));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn step34_agent_loop_runs_readonly_bash_calls_concurrently_and_serializes_writes() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use async_trait::async_trait;
        use orangeagent_ai::{
            FinishReason, LlmProvider, Message, ProviderFamily, StreamEvent, VcrInteraction,
            VcrItem, VcrProvider,
        };
        use orangeagent_core::{
            AgentHook, AgentLoop, CompositeHook, HookDecision, HookEvent, HookPhase, LoopConfig,
            SteerQueue, ToolRegistry, TurnOutcome,
        };

        struct ConcurrencyProbeHook {
            in_flight: AtomicUsize,
            max_during_readonly: AtomicUsize,
            active_when_write_started: AtomicUsize,
            completed_before_write: AtomicUsize,
        }

        #[async_trait]
        impl AgentHook for ConcurrencyProbeHook {
            fn name(&self) -> &str {
                "concurrency-probe"
            }

            async fn on_event(&self, event: &HookEvent) -> HookDecision {
                if event.phase == HookPhase::BeforeToolUse
                    && event.tool_name.as_deref() == Some("bash")
                {
                    let cmd = event
                        .payload
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    if cmd.contains('>') {
                        self.active_when_write_started
                            .store(active, Ordering::SeqCst);
                    } else {
                        self.max_during_readonly.fetch_max(active, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                } else if event.phase == HookPhase::AfterToolUse
                    && event.tool_name.as_deref() == Some("bash")
                {
                    let cmd = event
                        .payload
                        .get("arguments")
                        .and_then(|a| a.get("command"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    self.in_flight.fetch_sub(1, Ordering::SeqCst);
                    if !cmd.contains('>') {
                        self.completed_before_write.fetch_add(1, Ordering::SeqCst);
                    }
                }
                HookDecision::PassThrough
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("hello.txt"), "world").expect("write");
        let ws = WorkspaceContext::new(dir.path()).expect("ws");
        let bash = Arc::new(BashTool::new(ws));

        let mut registry = ToolRegistry::new();
        registry.register(bash);

        let probe = Arc::new(ConcurrencyProbeHook {
            in_flight: AtomicUsize::new(0),
            max_during_readonly: AtomicUsize::new(0),
            active_when_write_started: AtomicUsize::new(0),
            completed_before_write: AtomicUsize::new(0),
        });
        let mut hooks = CompositeHook::new();
        hooks.push(Arc::clone(&probe) as Arc<dyn AgentHook>);

        let provider: Arc<dyn LlmProvider> = Arc::new(VcrProvider::from_interactions(
            ProviderFamily::OpenAiChat,
            vec![
                VcrInteraction {
                    request_hash: "turn-0".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 0,
                                id: "b1".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 0,
                                json_fragment: json!({ "command": "git status" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 1,
                                id: "b2".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 1,
                                json_fragment: json!({ "command": "ls" }).to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallStart {
                                index: 2,
                                id: "b3".into(),
                                name: "bash".into(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::ToolCallArgsDelta {
                                index: 2,
                                json_fragment: json!({ "command": "echo hi > written.txt" })
                                    .to_string(),
                            },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::ToolCalls,
                            },
                        },
                    ],
                },
                VcrInteraction {
                    request_hash: "turn-1".into(),
                    model: "gpt-4o".into(),
                    initial_error: None,
                    items: vec![
                        VcrItem::Event {
                            event: StreamEvent::TextDelta { text: "ok".into() },
                        },
                        VcrItem::Event {
                            event: StreamEvent::Done {
                                reason: FinishReason::Stop,
                            },
                        },
                    ],
                },
            ],
            false,
        ));

        let agent = AgentLoop::new(provider, registry, hooks, LoopConfig::new("gpt-4o"));
        let mut messages = vec![Message::user("inspect and write")];
        let outcome = agent
            .run_turn(
                "turn_bash_step34",
                &mut messages,
                &SteerQueue::new(),
                None,
                CancellationToken::new(),
            )
            .await;

        assert!(matches!(outcome, TurnOutcome::Completed { .. }));
        assert_eq!(
            probe.max_during_readonly.load(Ordering::SeqCst),
            2,
            "`bash(\"git status\")` and `bash(\"ls\")` must run in parallel"
        );
        assert_eq!(
            probe.active_when_write_started.load(Ordering::SeqCst),
            1,
            "redirection write must execute sequentially after parallel batch finishes"
        );
        assert_eq!(probe.completed_before_write.load(Ordering::SeqCst), 2);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("written.txt"))
                .expect("written.txt created")
                .trim(),
            "hi"
        );
    }
}
