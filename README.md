# OrangeAgent

**A fast, sandboxed, single-binary coding agent written in pure Rust.**

[![Rust](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](https://www.rust-lang.org)
[![Safety](https://img.shields.io/badge/unsafe-forbidden-brightgreen.svg)](#security--sandboxing)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

[English](#english) | [中文](#中文)

---

## English

OrangeAgent is a terminal-first AI coding agent engineered for predictable performance, strict OS-level isolation, and multi-surface workflows. It compiles to a single `12.74 MB` binary with `8.64 ms` cold-start latency (P50, P95 10.88 ms, n=20, `orangeagent --help`) and `#![forbid(unsafe_code)]` across the entire workspace.

### Features

- **Inline Terminal UI**: Preserves native terminal scrollback (zero alternate-screen hijack) with streaming Markdown and diff rendering, collapsible tool cards, interactive approval prompts, and `/tree` conversation + Shadow-Git workspace time travel.
- **Four LLM Wire Protocols**: Native streaming support for **Anthropic Messages** (with 4-breakpoint `cache_control` and `thinking.signature` passthrough), **OpenAI Chat Completions**, **OpenAI Responses**, and **Gemini**, alongside deterministic VCR record/replay for offline testing.
- **Prompt-Cache-First Context Engine**: FNV-1a static prefix guarding, automatic spill-to-disk for oversized tool outputs (`> 30 KB` / `500` lines), and atomic `tool_call`/`tool_result` closure compaction.
- **OS-Native Sandboxing**: Zero-`unsafe` process isolation via Linux **Landlock** + **Seccomp BPF** (and **Seatbelt** on macOS), `setrlimit` resource caps, credential env sanitization, process-group cleanup, and `CommandGuard` risk assessment.
- **Concurrent & Recoverable Runtime**: Append-only tree-structured JSONL sessions, SQLite WAL + FTS5 full-text memory search (`memory_search`), foreground/background lane scheduling, and `git worktree`-isolated subagents.
- **Daemon, IDE & Automation**:
  - `serve` / `attach`: Background UDS (`0600`) + HTTP/SSE daemon for multi-terminal session observation and `flock`-guarded cron jobs.
  - `acp`: Agent Client Protocol (`stdio` JSON-RPC 2.0) for native integration in **Zed** and **Neovim**.
  - `doctor --probe`: Built-in diagnostics for workspace health, SQLite, OS sandbox enforcement, and live LLM connectivity.
- **Extensible Harness**: Hierarchical `AGENTS.md` instructions, on-demand `SKILL.md` skills, shell/HTTP lifecycle hooks, native MCP client (`rmcp`) with BM25 lazy tool discovery, and optional post-write LSP diagnostics.

### Installation

Build from source (requires Rust toolchain supporting Edition 2024):

```bash
git clone https://github.com/Tidehyc/orangeagent.git
cd orangeagent

# Install `orangeagent` into ~/.cargo/bin
cargo install --path crates/orangeagent-cli

# Or build the standalone release binary at target/release/orangeagent
cargo build --release --bin orangeagent
```

### Quick Start

Configure your provider and API key:

```bash
export ORANGEAGENT_PROVIDER="anthropic"          # openai-chat | openai-responses | anthropic | gemini
export ORANGEAGENT_MODEL="claude-sonnet-4-6"
export ANTHROPIC_API_KEY="sk-ant-..."            # or OPENAI_API_KEY / GEMINI_API_KEY / ORANGEAGENT_API_KEY
```

Launch OrangeAgent in your repository:

```bash
# Interactive Inline TUI (default)
orangeagent -w /path/to/repo

# Enable post-write LSP diagnostics
orangeagent -w /path/to/repo --lsp
```

### CLI Reference

| Command | Description |
| :--- | :--- |
| `orangeagent` | Start the interactive Inline Viewport TUI |
| `orangeagent run "<prompt>"` | Execute a single non-interactive turn (`--json` emits JSONL events) |
| `orangeagent serve` | Start the background UDS + HTTP/SSE daemon (with optional `--cron-config`) |
| `orangeagent attach [session_id]` | Attach an interactive TUI to a running daemon session |
| `orangeagent acp` | Start an ACP `stdio` JSON-RPC 2.0 server for Zed / Neovim |
| `orangeagent doctor [--probe]` | Verify workspace, SQLite index, OS sandbox, extensions, and LLM probe |

<details>
<summary>Environment Variables &amp; Project Extensions</summary>

- **Provider overrides**: `ORANGEAGENT_PROVIDER`, `ORANGEAGENT_MODEL`, `ORANGEAGENT_EXPLORE_MODEL`, `ORANGEAGENT_BASE_URL`, `ORANGEAGENT_API_KEY`, `ORANGEAGENT_LSP`, `ORANGEAGENT_DATA_DIR`.
- **Offline VCR**: `--vcr-record <file.jsonl>` / `--vcr-replay <file.jsonl>`.
- **Workspace extensions**: Place `AGENTS.md` at repo root or subdirectories, skills under `.orangeagent/skills/<name>/SKILL.md`, lifecycle hooks in `hooks.json`, and MCP servers in `.mcp.json`.

</details>

### Architecture

```text
crates/
├── orangeagent-cli       # CLI entrypoint, Inline TUI, Daemon runner, Cron scheduler, Doctor
├── orangeagent-spine     # JSONL session tree, SQLite FTS5 index, scheduler, UDS/SSE Daemon, ACP
├── orangeagent-harness   # Core tools, Shadow-Git snapshots, subagent/worktree, MCP, LSP, hooks
├── orangeagent-sandbox   # Landlock/Seccomp/Seatbelt trampoline, ApprovalBroker, CommandGuard
├── orangeagent-context   # Cache-safe prompt assembly, spill-to-disk, atomic compaction
├── orangeagent-core      # ReAct AgentLoop, ToolRegistry, SteerQueue, Hook chain
└── orangeagent-ai        # Streaming wire protocols, pricing catalog, role router, VCR
```

### Security & Sandboxing

- `#![forbid(unsafe_code)]` enforced across all workspace crates.
- Untrusted shell commands execute inside a single-threaded sandbox trampoline (`WorkspaceOffline` by default, blocking network access and host writes outside the workspace).
- Sensitive credential paths (e.g., `~/.ssh`, `~/.aws`, `~/.gnupg`) and destructive commands require explicit interactive approval via `ApprovalBroker`.

### Development

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p orangeagent-ai -p orangeagent-core -p orangeagent-context -p orangeagent-sandbox -p orangeagent-spine -p orangeagent-harness -p orangeagent-cli
cargo run -p orangeagent-bench --bin m4-eval -- --binary target/release/orangeagent --runs 10
```

### License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

---

## 中文

OrangeAgent 是一个完全基于纯 Rust 打造的终端原生 AI Coding Agent。它将整个运行时编译为单个 **`12.74 MB`** 可执行文件，冷启动 P50 **`8.64 ms`**（P95 10.88 ms，n=20，`orangeagent --help`），全仓启用 `#![forbid(unsafe_code)]`，兼顾极简交互体验与生产级 OS 沙箱、并发调度及多端接入能力。

> 📖 交互式教程：[Learn OrangeAgent](https://tidehyc.github.io/learn-orangeagent/) —— 13 节课逐个拆解本仓的里程碑机制，并对照 codex-rs 实现。

### 核心特性

- **原生内联终端界面（Inline TUI）**：不接管 Alternate Screen，完整保留终端原生滚轮与历史输出；支持流式 Markdown 与 Diff 渲染、可折叠工具卡片、交互式审批弹窗，以及 `/tree` 会话分支与 Shadow-Git 工作区时光机回滚。
- **四协议原生流式引擎**：支持 **Anthropic Messages**（显式 4 断点 `cache_control` 与 `thinking.signature` 透传）、**OpenAI Chat Completions**、**OpenAI Responses** 与 **Gemini**，内置确定性 VCR 流量录制与离线回放。
- **Prompt Cache 优先上下文引擎**：FNV-1a 静态前缀保护、超大工具输出（`> 30 KB` / `500` 行）自动落盘引用，以及保持 `tool_call`/`tool_result` 完整配对的原子压缩。
- **零 `unsafe` 原生 OS 沙箱**：基于 Linux **Landlock + Seccomp BPF**（macOS **Seatbelt**）实现无外部依赖的进程隔离，结合 `setrlimit` 资源限制、敏感环境变量净化、进程组级联强杀与 `CommandGuard` 高危命令守卫。
- **可恢复存储与并发调度**：树状 Append-only JSONL 会话存储、SQLite WAL + FTS5 全文记忆检索（`memory_search`）、前后台隔离调度池，以及基于 `git worktree` 的并发写隔离 Subagent。
- **Daemon、IDE 与自动化支持**：
  - `serve` / `attach`：UDS（`0600`）+ HTTP/SSE 后台守护进程，支持多终端同时观测同一运行中会话及 `flock` 防重入定时任务。
  - `acp`：实现 Agent Client Protocol（`stdio` JSON-RPC 2.0），可在 **Zed** 与 **Neovim** 中作为原生 Agent 直接拉起。
  - `doctor --probe`：一键体检工作区、SQLite 索引、OS 沙箱状态与模型首包连通性。
- **可扩展工程脚手架**：层级 `AGENTS.md` 规则发现、`SKILL.md` 按需技能披露、Shell/HTTP 生命周期 Hooks、原生 MCP 客户端（`rmcp` + BM25 工具懒披露）与可选写后 LSP 诊断。

### 安装

从源码构建（需支持 Rust 2024 Edition 的工具链）：

```bash
git clone https://github.com/Tidehyc/orangeagent.git
cd orangeagent

# 安装到 ~/.cargo/bin
cargo install --path crates/orangeagent-cli

# 或仅编译 Release 单二进制（产物位于 target/release/orangeagent）
cargo build --release --bin orangeagent
```

### 快速开始

配置模型协议与 API Key：

```bash
export ORANGEAGENT_PROVIDER="anthropic"          # openai-chat | openai-responses | anthropic | gemini
export ORANGEAGENT_MODEL="claude-sonnet-4-6"
export ANTHROPIC_API_KEY="sk-ant-..."            # 或 OPENAI_API_KEY / GEMINI_API_KEY / ORANGEAGENT_API_KEY
```

在目标项目目录下启动：

```bash
# 启动默认交互式 Inline TUI
orangeagent -w /path/to/repo

# 开启写后 LSP 诊断（<=300ms 超时）
orangeagent -w /path/to/repo --lsp
```

### 常用命令

| 命令 | 说明 |
| :--- | :--- |
| `orangeagent` | 启动交互式 Inline Viewport TUI |
| `orangeagent run "<prompt>"` | 非交互执行单轮任务（加 `--json` 输出 JSONL 事件流） |
| `orangeagent serve` | 启动后台 UDS + HTTP/SSE Daemon（支持 `--cron-config`） |
| `orangeagent attach [session_id]` | 将终端 TUI 无感附着到运行中的 Daemon 会话 |
| `orangeagent acp` | 启动面向 Zed / Neovim 的 ACP `stdio` 服务 |
| `orangeagent doctor [--probe]` | 检查工作区、SQLite、沙箱隔离与 LLM 在线连通性 |

<details>
<summary>环境变量与项目扩展配置</summary>

- **环境变量覆盖**：`ORANGEAGENT_PROVIDER`、`ORANGEAGENT_MODEL`、`ORANGEAGENT_EXPLORE_MODEL`、`ORANGEAGENT_BASE_URL`、`ORANGEAGENT_API_KEY`、`ORANGEAGENT_LSP`、`ORANGEAGENT_DATA_DIR`。
- **离线录制回放**：`--vcr-record <file.jsonl>` / `--vcr-replay <file.jsonl>`。
- **项目级扩展**：支持根目录与子目录 `AGENTS.md`、`.orangeagent/skills/<name>/SKILL.md`、`hooks.json` 外部钩子与 `.mcp.json` MCP 服务配置。

</details>

### 仓库结构

```text
crates/
├── orangeagent-cli       # CLI 入口、Inline TUI、Daemon 宿主、Cron 调度、Doctor 体检
├── orangeagent-spine     # JSONL 会话树、SQLite FTS5 索引、并发调度器、UDS/SSE Daemon、ACP
├── orangeagent-harness   # 核心工具集、Shadow-Git 快照、Subagent/Worktree、MCP、LSP、Hooks
├── orangeagent-sandbox   # Landlock/Seccomp/Seatbelt 沙箱、ApprovalBroker、CommandGuard
├── orangeagent-context   # 缓存安全上下文装配、大输出落盘、原子闭包压缩
├── orangeagent-core      # ReAct AgentLoop、ToolRegistry、SteerQueue、Hook 拦截链
└── orangeagent-ai        # 四协议流式引擎、模型计价表、角色路由、VCR 录制回放
```

### 安全与沙箱

- 全仓强制启用 `#![forbid(unsafe_code)]`。
- Shell 命令默认运行在 `WorkspaceOffline` 沙箱中，阻止未授权外网访问与工作区外写操作。
- 涉及敏感凭据目录（如 `~/.ssh`、`~/.aws`、`~/.gnupg`）或高危操作时，通过 `ApprovalBroker` 挂起并等待显式授权。

### 开发与测试

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p orangeagent-ai -p orangeagent-core -p orangeagent-context -p orangeagent-sandbox -p orangeagent-spine -p orangeagent-harness -p orangeagent-cli
cargo run -p orangeagent-bench --bin m4-eval -- --binary target/release/orangeagent --runs 10
```

### 开源协议

本项目基于 MIT 或 Apache-2.0 双协议开源。
