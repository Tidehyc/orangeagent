# OrangeAgent

**A fast, sandboxed, single-binary coding agent written in pure Rust.**

[![Rust](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](https://www.rust-lang.org)
[![Safety](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#security--sandboxing)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

[English](#english) | [中文](#中文)

---

## English

OrangeAgent is a terminal-first AI coding agent engineered for predictable performance, strict OS-level isolation, and multi-surface workflows. On the M5.5 release baseline, the main `orangeagent` binary compiles to `13.88 MB` with `6.94 ms` cold-start latency (P50, P95 `7.92 ms`, n=20, `orangeagent --help`) — on Linux, OS sandboxing uses the companion `orangeagent-sandbox-exec` trampoline binary from `orangeagent-sandbox` — and enforces `#![forbid(unsafe_code)]` across the entire workspace.

> 📖 Interactive Course: [Learn OrangeAgent](https://tidehyc.github.io/learn-orangeagent/) — 13 lessons breaking down OrangeAgent's milestones alongside `codex-rs`.

### Features

- **Inline Terminal UI**: Preserves native terminal scrollback (zero alternate-screen hijack) with streaming Markdown and diff rendering, adaptive terminal theming (`NO_COLOR` / ANSI256 / truecolor via `Theme::default()`), collapsible tool cards, interactive approval prompts, surfaced `AgentEvent::PrefixDrifted` warnings and `AgentEvent::ContextCompacted` telemetry, `/rename`, and `/tree` conversation + Shadow-Git workspace time travel.
- **Four LLM Wire Protocols, Routing & Resilience**: Native streaming for **Anthropic Messages** (4-breakpoint `cache_control`, `thinking.signature` passthrough), **OpenAI Chat Completions**, **OpenAI Responses** (session-derived `prompt_cache_key`), and **Gemini**; cross-provider role routing (`explore`, `compactor`, `fallback`), provider tuning (`--thinking-budget`, `--reasoning-effort`, `--cache-ttl-1h`), layered `PricingCatalog` (`models.dev` refresh), `429`/`529` exponential backoff + jitter with automatic fallback after 3 consecutive `529`s, two-stage `max_tokens` recovery, stream error holdback, and deterministic VCR record/replay.
- **Prompt-Cache-First Context Engine**: Static/dynamic system prompt boundary (`SYSTEM_PROMPT_DYNAMIC_BOUNDARY`), FNV-1a `PrefixGuard`, `> 30 KB` / `500`-line spill-to-disk (exempting `read` to prevent spill loops) with unchanged-file `FILE_UNCHANGED_STUB` deduplication, `200 KB` per-turn tool output budget, 60-minute cache-expiry time-triggered `micro_compact`, compaction circuit breaker, and the **M5.5 Compaction v5** pipeline: dynamic `available_message_budget` (deducting system/tools/output reserve and tracking fallback window switches), DCP `compact` (`full` / `micro` / `prune` with `reason` focus forwarding and `prune_call_ids`), Span-based frozen summaries with Tier-2 rollup, immutable `StickyConstraintLedger` (persisted via backward-compatible JSONL fields), read-only `expand_span` recall (decoupled via `SpanRecallSink`), and an L0–L4 overflow safety ladder (Map-Reduce pre-summary guard, post-compact shedding, summary-pinned middle truncation, in-place tail dehydration incl. oversized `read`, and `ContextError::UnrecoverableBudget` fail-fast) preserving atomic `tool_call`/`tool_result` closure.
- **Streaming Execution & Async Shell**: Per-argument `is_concurrency_safe` (parallelizing read-only `bash` commands), `StreamingToolExecutor` overlapping tool execution with streaming LLM output, and background `bash` (`run_in_background`) with `bash_task` control (`list`/`status`/`stop`) and a 45-second stall/interactive-prompt watchdog.
- **Planning, Fork Subagents & Dual-Track Memory**: `todo_write` (unfinished items preserved across compaction) + persistent `.tasks/*.json` DAG (`flock` double-lock); `SubagentMode::Fork` (5-item prefix-cache alignment, cloned `read_tracker`, approval bubbling) + `git worktree`-isolated subagents + session-level `enter_worktree`/`exit_worktree`; structured `.orangeagent/memory/*.md` + `MEMORY.md` index with post-turn extraction and 4-layer gated `autoDream`, complementing SQLite WAL + FTS5 `memory_search`.
- **OS-Native Sandboxing & Hook Safety**: Zero-`unsafe` process isolation via Linux **Landlock** + **Seccomp BPF** (and **Seatbelt** on macOS) with selectable `--sandbox` profiles (`workspace-offline`, `dependency-install`, `read-only`, `danger-full-access`), `setrlimit` resource caps, credential env sanitization, process-group cleanup, `CommandGuard`, fail-closed approval guard in headless `run` mode, and hook invariants (`allow` cannot override static `deny`/`ask`, `stopHookActive` loop guard, `updatedInput`, `preventContinuation`).
- **Daemon, IDE & Automation**:
  - `serve` / `attach`: Background UDS (`0600`) + HTTP/SSE daemon with elastic `OriginPools` (`6+2+2` server default), idle lane reaping, and runtime cron tools with deterministic jitter & 7-day expiry.
  - `acp`: Agent Client Protocol (`stdio` JSON-RPC 2.0) for native integration in **Zed** and **Neovim**.
  - `sessions`: Query indexed sessions, inspect token/cache/USD usage ledgers, rename, or rebuild `index.sqlite` from JSONL.
  - `doctor --probe`: Built-in diagnostics for workspace health, SQLite, OS sandbox enforcement, `models.dev` pricing refresh, and live LLM connectivity.
- **Extensible Harness**: Hierarchical `AGENTS.md` instructions, on-demand `SKILL.md` skills, shell/HTTP lifecycle hooks, native MCP client (`rmcp`) with BM25 lazy discovery + reconnect + on-demand `tools/list` catalog refresh (`tool_search(refresh: true)` / `/mcp-refresh`) + graceful shutdown, and optional post-write LSP diagnostics.

### Installation

Build from source (requires Rust toolchain supporting Edition 2024):

```bash
git clone https://github.com/Tidehyc/orangeagent.git
cd orangeagent

# Install `orangeagent` into ~/.cargo/bin (plus `orangeagent-sandbox-exec` on Linux for OS sandboxing)
cargo install --path crates/orangeagent-cli
cargo install --path crates/orangeagent-sandbox

# Or build release binaries at target/release/orangeagent (and target/release/orangeagent-sandbox-exec on Linux)
cargo build --release --bin orangeagent --bin orangeagent-sandbox-exec
```

### Quick Start

Configure your provider and API key:

```bash
export ORANGEAGENT_PROVIDER="anthropic"          # openai-chat | openai-responses | anthropic | gemini
export ORANGEAGENT_MODEL="claude-sonnet-4-6"
export ANTHROPIC_API_KEY="sk-ant-..."            # or OPENAI_API_KEY / GEMINI_API_KEY / GOOGLE_API_KEY / ORANGEAGENT_API_KEY
```

Launch OrangeAgent in your repository:

```bash
# Interactive Inline TUI (default, workspace-offline sandbox)
orangeagent -w /path/to/repo

# Enable post-write LSP diagnostics or select a sandbox profile
orangeagent -w /path/to/repo --lsp --sandbox dependency-install
```

### CLI Reference

| Command | Description |
| :--- | :--- |
| `orangeagent` | Start the interactive Inline Viewport TUI (`--sandbox`, `--lsp`, tuning & role routing flags) |
| `orangeagent run "<prompt>"` | Execute a single non-interactive turn (`--json` emits JSONL events; fail-closed approval guard) |
| `orangeagent serve` | Start the background UDS + HTTP/SSE daemon (`--cron-config`, elastic pool concurrency flags) |
| `orangeagent attach [session_id]` | Attach an interactive TUI to a running daemon session |
| `orangeagent acp` | Start an ACP `stdio` JSON-RPC 2.0 server for Zed / Neovim |
| `orangeagent sessions <subcommand>` | `list`, `show`, `usage`, `rename`, or `rebuild` the local SQLite session index |
| `orangeagent doctor [--probe] [--refresh-pricing]` | Verify workspace, SQLite index, OS sandbox, `models.dev` pricing cache, and LLM probe |

<details>
<summary>Environment Variables &amp; Project Extensions</summary>

- **Core & sandbox**: `ORANGEAGENT_PROVIDER`, `ORANGEAGENT_MODEL`, `ORANGEAGENT_BASE_URL`, `ORANGEAGENT_API_KEY`, `ORANGEAGENT_SANDBOX`, `ORANGEAGENT_SANDBOX_HELPER`, `ORANGEAGENT_LSP`, `ORANGEAGENT_DATA_DIR`.
- **Role routing overrides**: `ORANGEAGENT_EXPLORE_{MODEL,PROVIDER,BASE_URL,API_KEY}`, `ORANGEAGENT_COMPACTOR_{MODEL,PROVIDER,BASE_URL,API_KEY}`, `ORANGEAGENT_FALLBACK_{MODEL,PROVIDER,BASE_URL,API_KEY}`.
- **Provider tuning**: `ORANGEAGENT_THINKING_BUDGET`, `ORANGEAGENT_REASONING_EFFORT`, `ORANGEAGENT_CACHE_TTL_1H`.
- **Daemon & pricing**: `ORANGEAGENT_SOCKET`, `ORANGEAGENT_USER_CONCURRENCY`, `ORANGEAGENT_SYSTEM_CONCURRENCY`, `ORANGEAGENT_SHARED_CONCURRENCY`, `ORANGEAGENT_PRICING_URL`.
- **Offline VCR**: `--vcr-record <file.jsonl>`, `--vcr-replay <file.jsonl>`, `--vcr-strict-hash`.
- **Workspace extensions**: Place `AGENTS.md` / `CLAUDE.md` along the directory chain from Git root down to `-w <workspace>` (plus `<data_dir>/AGENTS.md`), skills under `.orangeagent/skills/<name>/SKILL.md`, structured memory under `.orangeagent/memory/` (`MEMORY.md`), lifecycle hooks in `.orangeagent/hooks.json` (also loads `<data_dir>/hooks.json`, `.claude/settings.json`, and `.claude/settings.local.json`), and MCP servers in `.mcp.json` or `.orangeagent/mcp.json` (also loads `<data_dir>/mcp.json`).

</details>

### Architecture

```text
crates/
├── orangeagent-cli       # CLI entrypoint, Inline TUI, Daemon runner, Sessions CLI, Cron, Doctor
├── orangeagent-spine     # JSONL session tree & read-only span recall, SQLite FTS5, tasks/memory dir, scheduler, Daemon, ACP
├── orangeagent-harness   # Core tools, Shadow-Git snapshots, subagent/fork/worktree, MCP, LSP, hooks
├── orangeagent-sandbox   # Landlock/Seccomp/Seatbelt trampoline, SandboxProfile, ApprovalBroker, CommandGuard
├── orangeagent-context   # Cache-safe prompt assembly, spill-to-disk, v5 span-frozen compaction, Sticky Ledger, L0–L4 ladder
├── orangeagent-core      # ReAct AgentLoop, StreamingToolExecutor, recovery, SteerQueue, SpanRecallSink, Hook chain
└── orangeagent-ai        # Four wire protocols, layered PricingCatalog, role router, VCR
```

### Security & Sandboxing

- `#![forbid(unsafe_code)]` enforced across all workspace crates.
- On Linux, untrusted shell commands execute inside the companion single-threaded `orangeagent-sandbox-exec` trampoline (Landlock + Seccomp BPF; resolved next to `orangeagent`, via `PATH`, or via `ORANGEAGENT_SANDBOX_HELPER`), and on macOS via Seatbelt (`/usr/bin/sandbox-exec`), with four selectable `--sandbox` profiles: `workspace-offline` (default, blocks network access and host writes outside the workspace), `dependency-install`, `read-only`, and `danger-full-access`.
- Sensitive credential paths (e.g., `~/.ssh`, `~/.aws`, `~/.gnupg`) and destructive commands are checked by `CommandGuard` and require explicit interactive approval via `ApprovalBroker` (headless `run` mode installs a fail-closed auto-deny approval guard).
- External hooks enforce strict safety invariants: a hook `allow` decision cannot override static `deny` or `ask` rules, and `stopHookActive` prevents infinite `Stop` hook loops.

### Development

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p orangeagent-ai -p orangeagent-core -p orangeagent-context -p orangeagent-sandbox -p orangeagent-spine -p orangeagent-harness -p orangeagent-cli
cargo test -p orangeagent-bench --test m5_5_compaction_v5 -- --nocapture
cargo run --release -p orangeagent-bench --bin m4-eval -- --binary target/release/orangeagent --runs 20
```

### License

Dual-licensed under MIT or Apache-2.0, at your option.

---

## 中文

OrangeAgent 是一个完全基于纯 Rust 打造的终端原生 AI Coding Agent。在 M5.5 发布基线上，主二进制 `orangeagent` 编译为 **`13.88 MB`** 可执行文件，冷启动 P50 **`6.94 ms`**（P95 `7.92 ms`，n=20，`orangeagent --help`）——Linux 下 OS 沙箱还需伴随二进制 `orangeagent-sandbox-exec`（来自 `orangeagent-sandbox`）——全仓启用 `#![forbid(unsafe_code)]`，兼顾极简交互体验与生产级 OS 沙箱、并发调度及多端接入能力。

> 📖 交互式教程：[Learn OrangeAgent](https://tidehyc.github.io/learn-orangeagent/) —— 13 节课逐个拆解本仓的里程碑机制，并对照 `codex-rs` 实现。

### 核心特性

- **原生内联终端界面（Inline TUI）**：不接管 Alternate Screen，完整保留终端原生滚轮与历史输出；支持流式 Markdown 与 Diff 渲染、自适应终端配色（`NO_COLOR` / ANSI256 / truecolor）、可折叠工具卡片、交互式审批弹窗、`AgentEvent::PrefixDrifted` 前缀漂移告警与 `AgentEvent::ContextCompacted` 压缩观测、`/rename` 重命名，以及 `/tree` 会话分支与 Shadow-Git 工作区时光机回滚。
- **四协议原生流式、角色路由与韧性恢复**：支持 **Anthropic Messages**（显式 4 断点 `cache_control` 与 `thinking.signature` 透传）、**OpenAI Chat Completions**、**OpenAI Responses**（会话级 `prompt_cache_key`）与 **Gemini**；支持跨 Provider 角色路由（`explore` / `compactor` / `fallback`）、推理与缓存调优（`--thinking-budget`、`--reasoning-effort`、`--cache-ttl-1h`）、分层 `PricingCatalog`（支持 `models.dev` 刷新）、`429`/`529` 指数退避 + Jitter 与连续 3 次 `529` 自动切备模、`max_tokens` 两段恢复、流式可恢复错误扣留，以及确定性 VCR 录制/回放。
- **Prompt Cache 优先上下文引擎**：`SYSTEM_PROMPT_DYNAMIC_BOUNDARY` 动静系统提示词边界、FNV-1a `PrefixGuard`、超大工具输出（`> 30 KB` / `500` 行）自动落盘（豁免 `read` 防落盘死循环）+ 未变文件 `FILE_UNCHANGED_STUB` 去重、单轮 `200 KB` 工具输出总预算、60 分钟缓存过期触发型 `micro_compact`、压缩熔断，以及 **M5.5 上下文压缩 v5** 全链路：动态 `available_message_budget`（扣除系统提示词/工具/输出预留并随 Fallback 模型窗口刷新）、DCP 定向 `compact`（支持 `full` / `micro` / `prune`、`reason` 焦点透传与 `prune_call_ids`）、Span 分段冻结摘要 + Tier-2 Rollup、不可衰减外置 `StickyConstraintLedger`（向后兼容 JSONL 持久化）、基于 `SpanRecallSink` 解耦的只读 `expand_span` 原始片段回查，以及 L0–L4 五级溢出保底阶梯（摘要器 Map-Reduce 防爆窗、压缩后逐级瘦身、钉住摘要中段截断、尾部单组超大输出含 `read` 原地脱水、`ContextError::UnrecoverableBudget` 诊断 Fail-Fast），全程保持 `tool_call`/`tool_result` 原子闭包。
- **流式并发执行与异步 Shell**：参数级 `is_concurrency_safe`（支持只读 `bash` 命令并发）、`StreamingToolExecutor` 流式边下边执行，以及后台 `bash`（`run_in_background`）配合 `bash_task` 控制（`list`/`status`/`stop`）和 45 秒无输出/交互卡死看门狗。
- **持久化规划、Fork 子智能体与双轨记忆**：`todo_write`（未完成项跨压缩保留）+ 落盘 `.tasks/*.json` 任务图（`flock` 双锁防竞态）；`SubagentMode::Fork`（5 项前缀对齐复用父级缓存、克隆 `read_tracker`、审批冒泡）+ `git worktree` 写隔离子智能体 + 主会话 `enter_worktree`/`exit_worktree`；结构化 `.orangeagent/memory/*.md` + `MEMORY.md` 索引（Turn 后异步抽取 + 4 层门控 `autoDream`），与 SQLite WAL + FTS5 `memory_search` 互补。
- **零 `unsafe` 原生 OS 沙箱与 Hook 安全不变量**：基于 Linux **Landlock + Seccomp BPF**（macOS **Seatbelt**）实现无外部依赖的进程隔离，支持 4 档 `--sandbox` 策略（`workspace-offline`、`dependency-install`、`read-only`、`danger-full-access`），结合 `setrlimit` 资源限制、凭据环境变量净化、进程组级联强杀、`CommandGuard`、无头 `run` 模式 Fail-Closed 审批守卫，以及 Hook 安全不变量（`allow` 不可覆写静态 `deny`/`ask`、`stopHookActive` 防循环锁、`updatedInput` / `preventContinuation`）。
- **Daemon、IDE 与自动化支持**：
  - `serve` / `attach`：UDS（`0600`）+ HTTP/SSE 后台守护进程，默认启用 `OriginPools(6+2+2)` 弹性调度池、空闲 Lane 回收与带防惊群 Jitter / 7 天过期的运行时 Cron 工具。
  - `acp`：实现 Agent Client Protocol（`stdio` JSON-RPC 2.0），可在 **Zed** 与 **Neovim** 中作为原生 Agent 直接拉起。
  - `sessions`：查询会话索引、统计 Token / 缓存命中与 USD 成本账本、重命名会话或从 JSONL 重建 `index.sqlite`。
  - `doctor --probe`：一键体检工作区、SQLite 索引、OS 沙箱隔离、`models.dev` 定价缓存刷新与模型首包连通性。
- **可扩展工程脚手架**：层级 `AGENTS.md` 规则发现、`SKILL.md` 按需技能披露、Shell/HTTP 生命周期 Hooks、原生 MCP 客户端（`rmcp` + BM25 懒披露 + 断连重连 + 按需 `tools/list` 目录刷新（`tool_search(refresh: true)` / `/mcp-refresh`） + 优雅退出）与可选写后 LSP 诊断。

### 安装

从源码构建（需支持 Rust 2024 Edition 的工具链）：

```bash
git clone https://github.com/Tidehyc/orangeagent.git
cd orangeagent

# 安装到 ~/.cargo/bin（Linux OS 沙箱还需安装伴随二进制 orangeagent-sandbox-exec）
cargo install --path crates/orangeagent-cli
cargo install --path crates/orangeagent-sandbox

# 或编译 Release 二进制（产物位于 target/release/orangeagent，Linux 沙箱还需 target/release/orangeagent-sandbox-exec）
cargo build --release --bin orangeagent --bin orangeagent-sandbox-exec
```

### 快速开始

配置模型协议与 API Key：

```bash
export ORANGEAGENT_PROVIDER="anthropic"          # openai-chat | openai-responses | anthropic | gemini
export ORANGEAGENT_MODEL="claude-sonnet-4-6"
export ANTHROPIC_API_KEY="sk-ant-..."            # 或 OPENAI_API_KEY / GEMINI_API_KEY / GOOGLE_API_KEY / ORANGEAGENT_API_KEY
```

在目标项目目录下启动：

```bash
# 启动默认交互式 Inline TUI（默认 workspace-offline 沙箱）
orangeagent -w /path/to/repo

# 开启写后 LSP 诊断并按需切换沙箱策略
orangeagent -w /path/to/repo --lsp --sandbox dependency-install
```

### 常用命令

| 命令 | 说明 |
| :--- | :--- |
| `orangeagent` | 启动交互式 Inline Viewport TUI（支持 `--sandbox`、`--lsp`、调优与角色路由参数） |
| `orangeagent run "<prompt>"` | 非交互执行单轮任务（`--json` 输出 JSONL 事件流；内置 Fail-Closed 审批守卫） |
| `orangeagent serve` | 启动后台 UDS + HTTP/SSE Daemon（支持 `--cron-config` 与弹性池并发参数） |
| `orangeagent attach [session_id]` | 将终端 TUI 无感附着到运行中的 Daemon 会话 |
| `orangeagent acp` | 启动面向 Zed / Neovim 的 ACP `stdio` 服务 |
| `orangeagent sessions <subcommand>` | `list` / `show` / `usage` / `rename` / `rebuild` 本地 SQLite 会话与成本索引 |
| `orangeagent doctor [--probe] [--refresh-pricing]` | 检查工作区、SQLite、沙箱隔离、刷新 `models.dev` 定价缓存与 LLM 连通性 |

<details>
<summary>环境变量与项目扩展配置</summary>

- **核心与沙箱**：`ORANGEAGENT_PROVIDER`、`ORANGEAGENT_MODEL`、`ORANGEAGENT_BASE_URL`、`ORANGEAGENT_API_KEY`、`ORANGEAGENT_SANDBOX`、`ORANGEAGENT_SANDBOX_HELPER`、`ORANGEAGENT_LSP`、`ORANGEAGENT_DATA_DIR`。
- **角色路由覆盖**：`ORANGEAGENT_EXPLORE_{MODEL,PROVIDER,BASE_URL,API_KEY}`、`ORANGEAGENT_COMPACTOR_{MODEL,PROVIDER,BASE_URL,API_KEY}`、`ORANGEAGENT_FALLBACK_{MODEL,PROVIDER,BASE_URL,API_KEY}`。
- **推理与缓存调优**：`ORANGEAGENT_THINKING_BUDGET`、`ORANGEAGENT_REASONING_EFFORT`、`ORANGEAGENT_CACHE_TTL_1H`。
- **守护进程与定价**：`ORANGEAGENT_SOCKET`、`ORANGEAGENT_USER_CONCURRENCY`、`ORANGEAGENT_SYSTEM_CONCURRENCY`、`ORANGEAGENT_SHARED_CONCURRENCY`、`ORANGEAGENT_PRICING_URL`。
- **离线录制回放**：`--vcr-record <file.jsonl>`、`--vcr-replay <file.jsonl>`、`--vcr-strict-hash`。
- **项目级扩展**：沿 Git 根目录到 `-w <workspace>` 的目录链加载 `AGENTS.md` / `CLAUDE.md`（外加 `<data_dir>/AGENTS.md`）；技能位于 `.orangeagent/skills/<name>/SKILL.md`；结构化记忆位于 `.orangeagent/memory/`（`MEMORY.md`）；外部钩子位于 `.orangeagent/hooks.json`（同时读取 `<data_dir>/hooks.json`、`.claude/settings.json` 与 `.claude/settings.local.json`）；MCP 服务位于 `.mcp.json` 或 `.orangeagent/mcp.json`（同时读取 `<data_dir>/mcp.json`）。

</details>

### 仓库结构

```text
crates/
├── orangeagent-cli       # CLI 入口、Inline TUI、Daemon 宿主、Sessions CLI、Cron 调度、Doctor 体检
├── orangeagent-spine     # JSONL 会话树与只读 Span 回查、SQLite FTS5、任务图与结构化记忆、调度器、Daemon、ACP
├── orangeagent-harness   # 核心工具集、Shadow-Git 快照、Subagent/Fork/Worktree、MCP、LSP、Hooks
├── orangeagent-sandbox   # Landlock/Seccomp/Seatbelt 沙箱、SandboxProfile、ApprovalBroker、CommandGuard
├── orangeagent-context   # 缓存安全上下文装配、大输出落盘、v5 分段冻结压缩、Sticky 账本、L0–L4 保底阶梯
├── orangeagent-core      # ReAct AgentLoop、StreamingToolExecutor、韧性恢复、SteerQueue、SpanRecallSink、Hook 拦截链
└── orangeagent-ai        # 四协议流式引擎、分层 PricingCatalog、角色路由、VCR 录制回放
```

### 安全与沙箱

- 全仓强制启用 `#![forbid(unsafe_code)]`。
- Linux 下 Shell 命令运行在伴随单线程沙箱跳板 `orangeagent-sandbox-exec`（Landlock + Seccomp BPF；按同目录、`PATH` 或 `ORANGEAGENT_SANDBOX_HELPER` 解析）中，macOS 下使用 Seatbelt（`/usr/bin/sandbox-exec`）；提供 4 档可选 `--sandbox` 策略：`workspace-offline`（默认，阻断外网与工作区外写入）、`dependency-install`、`read-only` 与 `danger-full-access`。
- 涉及敏感凭据目录（如 `~/.ssh`、`~/.aws`、`~/.gnupg`）或高危操作时，经 `CommandGuard` 评估并通过 `ApprovalBroker` 挂起等待授权；无头 `run` 模式默认挂载 Fail-Closed 自动拒绝审批守卫。
- 外部生命周期 Hooks 强制遵守安全不变量：`allow` 返回不得覆写静态 `deny`/`ask` 规则，且通过 `stopHookActive` 防止 `Stop` Hook 自纠死循环。

### 开发与测试

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p orangeagent-ai -p orangeagent-core -p orangeagent-context -p orangeagent-sandbox -p orangeagent-spine -p orangeagent-harness -p orangeagent-cli
cargo test -p orangeagent-bench --test m5_5_compaction_v5 -- --nocapture
cargo run --release -p orangeagent-bench --bin m4-eval -- --binary target/release/orangeagent --runs 20
```

### 开源协议

本项目基于 MIT 或 Apache-2.0 双协议开源。
