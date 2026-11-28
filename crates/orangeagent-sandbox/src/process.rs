use std::collections::VecDeque;
use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio::process::{Child, Command};
use tokio_util::sync::CancellationToken;

use crate::error::SandboxError;
use crate::exec::{SandboxOutput, TerminationReason};

const SIGTERM_GRACE_MS: u64 = 100;
const SIGKILL_WAIT_MS: u64 = 150;
const DRAIN_AFTER_KILL_MS: u64 = 80;

pub(crate) struct CapturedStream {
    pub text: String,
    pub truncated: bool,
}

enum WaitOutcome {
    Exited(std::io::Result<std::process::ExitStatus>),
    TimedOut,
    Cancelled,
}

/// Spawn and supervise a command in its own Unix process group (`PGID`), capturing
/// bounded head+tail `stdout`/`stderr` and terminating the entire process tree on
/// timeout or cancellation without leaving orphan descendants.
pub(crate) async fn run_managed_command(
    mut cmd: Command,
    timeout: Duration,
    max_output_bytes: usize,
    cancel: CancellationToken,
) -> Result<SandboxOutput, SandboxError> {
    let started = Instant::now();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(unix)]
    cmd.process_group(0);

    let program_label = cmd.as_std().get_program().to_string_lossy().into_owned();
    if cancel.is_cancelled() {
        return Ok(SandboxOutput {
            exit_code: -1,
            stdout: String::new(),
            stderr: "command cancelled before spawn".to_owned(),
            stdout_truncated: false,
            stderr_truncated: false,
            termination: TerminationReason::Cancelled,
            elapsed: started.elapsed(),
        });
    }

    let mut child = cmd.spawn().map_err(|source| SandboxError::SpawnFailed {
        program: program_label,
        source,
    })?;

    let child_pid = child.id();
    let per_stream_cap = (max_output_bytes / 2).max(64);
    let stdout_task = child
        .stdout
        .take()
        .map(|r| tokio::spawn(drain_capped_stream(r, per_stream_cap)));
    let stderr_task = child
        .stderr
        .take()
        .map(|r| tokio::spawn(drain_capped_stream(r, per_stream_cap)));

    let wait_outcome = tokio::select! {
        biased;
        () = cancel.cancelled() => WaitOutcome::Cancelled,
        () = tokio::time::sleep(timeout) => WaitOutcome::TimedOut,
        res = child.wait() => WaitOutcome::Exited(res),
    };

    match wait_outcome {
        WaitOutcome::Exited(Ok(status)) => {
            let stdout = collect_stream(stdout_task, None).await;
            let stderr = collect_stream(stderr_task, None).await;
            Ok(SandboxOutput {
                exit_code: status.code().unwrap_or(-1),
                stdout: stdout.text,
                stderr: stderr.text,
                stdout_truncated: stdout.truncated,
                stderr_truncated: stderr.truncated,
                termination: TerminationReason::Exited,
                elapsed: started.elapsed(),
            })
        }
        WaitOutcome::Exited(Err(err)) => {
            kill_process_group(child_pid, &mut child).await;
            Err(SandboxError::WaitFailed(err))
        }
        WaitOutcome::TimedOut | WaitOutcome::Cancelled => {
            let termination = if matches!(wait_outcome, WaitOutcome::TimedOut) {
                TerminationReason::TimedOut
            } else {
                TerminationReason::Cancelled
            };
            kill_process_group(child_pid, &mut child).await;
            let grace = Some(Duration::from_millis(DRAIN_AFTER_KILL_MS));
            let stdout = collect_stream(stdout_task, grace).await;
            let stderr = collect_stream(stderr_task, grace).await;
            Ok(SandboxOutput {
                exit_code: -1,
                stdout: stdout.text,
                stderr: stderr.text,
                stdout_truncated: stdout.truncated,
                stderr_truncated: stderr.truncated,
                termination,
                elapsed: started.elapsed(),
            })
        }
    }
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

        let mut child_reaped = false;
        let term_deadline = tokio::time::Instant::now() + Duration::from_millis(SIGTERM_GRACE_MS);
        while tokio::time::Instant::now() < term_deadline {
            if !child_reaped && matches!(child.try_wait(), Ok(Some(_))) {
                child_reaped = true;
            }
            if child_reaped && killpg(group, None).is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Escalate to SIGKILL across the entire PGID in case descendants trap SIGTERM.
        let _ = killpg(group, Signal::SIGKILL);
        if !child_reaped {
            let _ = child.kill().await;
        }

        let kill_deadline = tokio::time::Instant::now() + Duration::from_millis(SIGKILL_WAIT_MS);
        while tokio::time::Instant::now() < kill_deadline {
            if !child_reaped && matches!(child.try_wait(), Ok(Some(_))) {
                child_reaped = true;
            }
            if child_reaped && killpg(group, None).is_err() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        return;
    }

    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_millis(SIGKILL_WAIT_MS), child.wait()).await;
}

async fn collect_stream(
    handle: Option<tokio::task::JoinHandle<CapturedStream>>,
    timeout: Option<Duration>,
) -> CapturedStream {
    let Some(task) = handle else {
        return CapturedStream {
            text: String::new(),
            truncated: false,
        };
    };

    let joined = match timeout {
        Some(limit) => tokio::time::timeout(limit, task)
            .await
            .ok()
            .and_then(Result::ok),
        None => task.await.ok(),
    };

    joined.unwrap_or(CapturedStream {
        text: String::new(),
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
