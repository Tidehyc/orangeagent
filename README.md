# OrangeAgent

[English](#english) | [中文](#中文)

---

## English

A pure-Rust, single-binary Coding Agent & Harness combining minimalist model-surface ergonomics (`Pi`) with production-grade runtime concurrency, prompt-cache discipline, native OS sandboxing, and recoverable execution (`CodeFlow`, `Codex`, `OpenCode`, `Claude Code`).

### Architecture Overview

OrangeAgent is organized as a modular Cargo workspace with strict one-way dependencies:

- `orangeagent-ai` *(M2 ready)* — Multi-provider streaming wire protocols (OpenAI Chat Completions compatible + native Anthropic Messages with explicit 4-breakpoint `cache_control` and `thinking.signature` passthrough; Responses / Gemini planned), cross-provider thinking sanitization, structured error verdicts, `models.dev` pricing catalog, static `RoleModelProfile` router, and deterministic VCR record/replay.
- `orangeagent-core` *(M1/M2 ready)* — Minimal event-driven ReAct loop (`AgentLoop`), `AgentEvent` / `EventSink`, `ToolRegistry` (`ReadOnlyParallel` vs `ExclusiveSequential`), bounded malformed-JSON/empty recovery, mid-turn `SteerQueue`, 6-phase `AgentHook` chain, and hierarchical `CancellationToken` trees.
- `orangeagent-context` *(M2 ready)* — Prompt-cache-safe context assembly, 30KB/500-line atomic spill-to-disk pointers, FNV-1a static prefix guard, and 75% high-watermark `tool_call`/`tool_result` atomic-closure compaction.
- `orangeagent-sandbox` *(M2 ready)* — Zero-`unsafe`, zero-external-dependency native OS sandboxing via a single-threaded trampoline (Linux Landlock ABI V6 + Seccomp BPF + `setrlimit` + env sanitization + `PR_SET_PDEATHSIG` + PGID kill; macOS Seatbelt), fail-closed startup probes, dual profiles (`WorkspaceOffline` / `DependencyInstall`), `ApprovalBroker` three-state async flow, and `CommandGuard`.
- `orangeagent-spine` *(M2 ready)* — Tree-structured append-only JSONL session store (`id` / `parent_id`, `/branch` time travel, torn-tail recovery), SQLite WAL/FTS5 derived index (`porter unicode61` + `AND→OR` fallback + Top-3 session aggregation) with full JSONL rebuild and on-demand `memory_search` tool, `OriginPools` foreground/background isolation, `SessionLane` + `BusyPolicy` (`Append`/`Inject`/`Interrupt`), 4-phase graceful shutdown, and cross-process `flock` lock; Daemon/ACP transports scheduled for M4.
- `orangeagent-harness` *(M2 ready)* — `WorkspaceContext` containment, `ReadFileTracker` anti-blind-edit guard, core 6 tools (`read`, atomic `write`, multi-hunk fuzzy `edit`, PGID-safe `bash`, in-process `grep` / `glob`), plus out-of-band Shadow-Git sidecar snapshots and `<recovery_drift>` workspace drift detection; dual-mode `subagent` + `worktree`, `ask_user`, LSP diagnostics, `AGENTS.md`/`SKILL.md`, and lazy-disclosure MCP planned in M3.
- `orangeagent-cli` *(M1/M2 ready — `run` mode)* — Single-binary CLI entrypoint (`orangeagent run` with streaming terminal UI, headless `--json` JSONL events, `--session`, and `--vcr-replay`/`--vcr-record`); `ratatui` inline TUI, `/tree` time machine, Daemon, and ACP scheduled for M3/M4.
- `benchmarks` *(M2 eval suite)* — Reproducible offline benchmark & evaluation suite (`m2-eval`) backed by real open-source datasets (`BurstGPT v2.0`, `LongMemEval-S`, `SWE-Gym/OpenHands`, `RedCode-Exec`) and local Git diff verification.

### Status

**Phase M1 & Phase M2 (Steps 1–17) complete** — full pure-Rust harness kernel operational across all 7 workspace crates plus `benchmarks`, with `#![forbid(unsafe_code)]` workspace-wide, verified by **111 offline unit, integration, and real-dataset evaluation tests** (`cargo test --workspace`).

Phase M3 (inline TUI, `/tree` time machine, subagent/worktree, `AGENTS.md`/`SKILL.md`, MCP) is in progress.

### Quick Start

```bash
# Prepare deterministic benchmark slices (optional, required for m2-eval)
python3 benchmarks/scripts/prepare_datasets.py

# Run formatting, strict clippy lints, and all 111 offline tests
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Run the Phase M2 reproducible benchmark & evaluation suite
cargo run -p orangeagent-bench --bin m2-eval

# Replay a recorded VCR cassette offline (zero API cost)
cargo run -p orangeagent-cli -- run \
  --workspace . \
  --vcr-replay ./tape.jsonl \
  --json \
  "Inspect the repo and summarize key modules"

# Run against a live OpenAI Chat Completions compatible endpoint with session persistence
ORANGEAGENT_BASE_URL="https://api.deepseek.com/v1" \
ORANGEAGENT_API_KEY="sk-..." \
ORANGEAGENT_MODEL="deepseek-v4-pro" \
cargo run -p orangeagent-cli -- run \
  --workspace . \
  --session ./.orangeagent/session.jsonl \
  "Read README.md and check cargo test"
```

---

## 中文

基于纯 Rust 单二进制打造的 Coding Agent 与 Harness 平台：兼具极简透明的模型交互表面（参考 `Pi`），以及生产级的并发调度、Prompt Cache 前缀保护、原生 OS 沙箱与可恢复执行底盘（融合 `CodeFlow`、`Codex`、`OpenCode`、`Claude Code` 工程实践）。

### 架构总览

OrangeAgent 采用模块化 Cargo Workspace 划分，保持严格单向无环依赖：

- `orangeagent-ai` *（M2 已完成）* — 多协议流式引擎（已实现 OpenAI Chat Completions 兼容协议与 Anthropic Messages 原生流式适配器，含显式 4 断点 `cache_control`、`thinking.signature` 透传与跨厂商净化、结构化错误判决、`models.dev` 计价表、静态 `RoleModelProfile` 分层路由与零成本 VCR 录制/回放；M3 补齐 Responses / Gemini）。
- `orangeagent-core` *（M1/M2 已完成）* — 极简事件驱动 ReAct 主循环（`AgentLoop`）、`AgentEvent` / `EventSink`、工具并发分类注册表（`ReadOnlyParallel` vs `ExclusiveSequential`）、空响应/畸形 JSON 受限自愈、回合内插话队列 `SteerQueue`、6 阶段 `AgentHook` 拦截链与层级 `CancellationToken` 取消树。
- `orangeagent-context` *（M2 已完成）* — Prompt Cache 优先上下文装配、30KB/500 行大输出原子落盘指针、FNV-1a 静态前缀校验与 75% 高水位 `tool_call`/`tool_result` 原子闭包压缩。
- `orangeagent-sandbox` *（M2 已完成）* — 全仓零 `unsafe`、零外部依赖原生 OS 沙箱（单线程 Trampoline 落地 Linux Landlock ABI V6 + Seccomp BPF + `setrlimit` + 敏感环境变量净化 + `PR_SET_PDEATHSIG` + PGID 两阶段强杀；macOS Seatbelt）、Fail-closed 启动探针、双 Profile（`WorkspaceOffline` / `DependencyInstall`）、三态异步审批流 `ApprovalBroker` 与高危命令守卫 `CommandGuard`。
- `orangeagent-spine` *（M2 已完成）* — 树状 Append-only JSONL 会话主存储（`id` / `parent_id`、非破坏 `/branch` 分叉、崩溃尾行截断自愈）、SQLite WAL/FTS5 派生索引（`porter unicode61` + `AND→OR` 降级 + Top-3 会话聚合）与全量重建 + 按需 `memory_search` 工具、`OriginPools` 双池隔离、会话级 `SessionLane` + `BusyPolicy`（`Append`/`Inject`/`Interrupt`）、4 阶段优雅停机与跨进程 `flock` 防重入锁；M4 补齐 Daemon 与 ACP 传输层。
- `orangeagent-harness` *（M2 已完成）* — 统一工作区边界校验 `WorkspaceContext`、防盲改哈希追踪 `ReadFileTracker`、基础 6 工具（`read`、原子 `write`、多 Hunk 模糊 `edit`、PGID 清理 `bash`、进程内 `grep` / `glob`），以及脱离用户 `.git` 的 Shadow-Git 旁路快照与 `<recovery_drift>` 工作区漂移检测；M3 补齐双模 `subagent` + `worktree`、`ask_user`、LSP 诊断、`AGENTS.md`/`SKILL.md` 与 MCP 懒披露。
- `orangeagent-cli` *（M1/M2 已完成 `run` 闭环）* — 单二进制统一入口（`orangeagent run` 流式终端输出、`--json` 无头评测事件流、`--session` 续聊、`--vcr-replay`/`--vcr-record`）；M3/M4 补齐 `ratatui` 内联 TUI、`/tree` 时光机、Daemon 与 ACP 适配。
- `benchmarks` *（M2 自动化评测闭环）* — 基于真实开源数据集（`BurstGPT v2.0`、`LongMemEval-S`、`SWE-Gym/OpenHands`、`RedCode-Exec`）与本地真实仓库 diff 对账的可复现离线评测套件（`m2-eval`）。

### 当前进度

**Phase M1 与 Phase M2（Step 1–17）已完成** —— 全仓 7 个核心 Crate 与 `benchmarks` 评测套件全部落地，全仓启用 `#![forbid(unsafe_code)]`，**111 条离线单测、集成测试与真实数据集门禁测试全部通过**（`cargo test --workspace`）。

当前正在推进 **Phase M3**（原生内联 TUI、`/tree` 时光机、双模 `subagent`/`worktree`、`AGENTS.md`/`SKILL.md` 与 MCP 懒披露）。

### 快速开始

```bash
# 准备确定性评测数据切片（可选，运行 m2-eval 前执行）
python3 benchmarks/scripts/prepare_datasets.py

# 运行格式检查、严格 Clippy 校验与全部 111 条离线测试
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 运行 Phase M2 可复现评测与量化套件
cargo run -p orangeagent-bench --bin m2-eval

# 离线回放 VCR 录制磁带（0 Token 费用）
cargo run -p orangeagent-cli -- run \
  --workspace . \
  --vcr-replay ./tape.jsonl \
  --json \
  "Inspect the repo and summarize key modules"

# 接入兼容 OpenAI Chat 的真实模型 API 并开启 JSONL 会话持久化
ORANGEAGENT_BASE_URL="https://api.deepseek.com/v1" \
ORANGEAGENT_API_KEY="sk-..." \
ORANGEAGENT_MODEL="deepseek-v4-pro" \
cargo run -p orangeagent-cli -- run \
  --workspace . \
  --session ./.orangeagent/session.jsonl \
  "Read README.md and check cargo test"
```
