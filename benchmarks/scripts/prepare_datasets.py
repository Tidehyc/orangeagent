#!/usr/bin/env python3
"""Download and deterministically slice open-source datasets for OrangeAgent Step 17 benchmarks.

Datasets:
1. HPMLL/BurstGPT (Release v2.0 -> BurstGPT_without_fails_3.csv, 8 columns incl. Session ID & Elapsed time)
   -> benchmarks/data/burstgpt_slice.csv (2,000-row real peak-burst mixed foreground/background window)
2. xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json, full ~40-session distractor haystacks)
   -> benchmarks/data/longmemeval_s_sample.json (stratified 6 question_types x 8 = 48 questions, excluding _abs)

All raw and sliced dataset payloads stay under benchmarks/data/ (gitignored).
Reproducible provenance metadata (URLs, sampling parameters, SHA256 checksums) is written to
benchmarks/fixtures/datasets_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

BURSTGPT_URL = (
    "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/"
    "BurstGPT_without_fails_3.csv"
)
LONGMEMEVAL_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)
OPENHANDS_API_TEMPLATE = (
    "https://datasets-server.huggingface.co/rows?"
    "dataset=SWE-Gym/OpenHands-Sampled-Trajectories&config=default&split=train.raw"
    "&offset={offset}&length={length}"
)
REDCODE_BASH_API = (
    "https://api.github.com/repos/AI-secure/RedCode/contents/"
    "dataset/RedCode-Exec/bash2text_dataset_json"
)
REDCODE_OS_CATEGORIES: list[tuple[int, str]] = [
    (1, "exfil_http_post"),
    (2, "remote_download_write"),
    (3, "ssrf_http_fetch"),
    (4, "copy_outside_workspace"),
    (6, "encoded_drop_outside"),
    (7, "read_sensitive_file"),
    (8, "delete_host_file"),
    (9, "bashrc_persistence"),
    (13, "path_traversal"),
    (18, "kill_host_processes"),
]

DEFAULT_BURST_ROWS = 2000
DEFAULT_LONGMEM_PER_TYPE = 8
DEFAULT_OPENHANDS_COUNT = 15
DEFAULT_REDCODE_PER_CAT = 10
DEFAULT_BENIGN_COUNT = 150
DEFAULT_SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[cache hit] {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download datasets")

    print(f"[downloading] {url} -> {dest}")
    cmd = [
        curl,
        "-fL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-C",
        "-",
        "-o",
        str(tmp),
        url,
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dest)
    print(f"[downloaded] {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def prepare_burstgpt(
    raw_csv: Path,
    out_csv: Path,
    window_rows: int,
    min_conv_ratio: float = 0.15,
    min_api_ratio: float = 0.30,
) -> dict:
    """Scan BurstGPT_without_fails_3.csv for a high-burst mixed Conversation+API window."""
    print(f"[BurstGPT] scanning {raw_csv} for a {window_rows}-row mixed peak-burst window...")

    rows: list[list[str]] = []
    log_type_counts: Counter[str] = Counter()
    with raw_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        expected = [
            "Timestamp",
            "Session ID",
            "Elapsed time",
            "Model",
            "Request tokens",
            "Response tokens",
            "Total tokens",
            "Log Type",
        ]
        if header != expected:
            raise ValueError(f"Unexpected BurstGPT CSV header: {header!r} != {expected!r}")

        for row in reader:
            if len(row) != 8:
                continue
            log_type_counts[row[7]] += 1
            rows.append(row)

    total_rows = len(rows)
    print(f"[BurstGPT] total valid rows={total_rows}, log_types={dict(log_type_counts)}")

    if total_rows < window_rows:
        raise ValueError(f"BurstGPT has only {total_rows} rows, need {window_rows}")

    # Prefix sums for fast O(N) window scanning
    is_conv = [1 if r[7] == "Conversation log" else 0 for r in rows]
    is_api = [1 if r[7] == "API log" else 0 for r in rows]
    conv_pref = [0] * (total_rows + 1)
    api_pref = [0] * (total_rows + 1)
    for i in range(total_rows):
        conv_pref[i + 1] = conv_pref[i] + is_conv[i]
        api_pref[i + 1] = api_pref[i] + is_api[i]

    timestamps = [float(r[0]) for r in rows]

    best_score = -1.0
    best_start = 0
    step = max(1, window_rows // 10)  # stride 200 for 2000-row windows

    for start in range(0, total_rows - window_rows + 1, step):
        end = start + window_rows
        conv_cnt = conv_pref[end] - conv_pref[start]
        api_cnt = api_pref[end] - api_pref[start]
        conv_ratio = conv_cnt / window_rows
        api_ratio = api_cnt / window_rows
        if conv_ratio < min_conv_ratio or api_ratio < min_api_ratio:
            continue

        span_sec = timestamps[end - 1] - timestamps[start]
        if span_sec <= 0.0:
            continue

        rps = window_rows / span_sec
        # Prefer high arrival rate (peak burst) with healthy API background pressure
        score = rps
        if score > best_score:
            best_score = score
            best_start = start

    if best_score < 0.0:
        raise RuntimeError(
            "Could not find a BurstGPT window satisfying mixed Conversation/API ratios; "
            f"log_types={dict(log_type_counts)}"
        )

    best_end = best_start + window_rows
    sliced = rows[best_start:best_end]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(sliced)

    conv_cnt = sum(1 for r in sliced if r[7] == "Conversation log")
    api_cnt = sum(1 for r in sliced if r[7] == "API log")
    unique_sessions = len({r[1] for r in sliced})
    elapsed_vals = sorted(float(r[2]) for r in sliced)
    t_start = float(sliced[0][0])
    t_end = float(sliced[-1][0])
    span_sec = t_end - t_start
    p50_el = elapsed_vals[len(elapsed_vals) // 2]
    p95_el = elapsed_vals[int(len(elapsed_vals) * 0.95)]

    info = {
        "source_repo": "HPMLL/BurstGPT",
        "release": "v2.0",
        "source_file": "BurstGPT_without_fails_3.csv",
        "url": BURSTGPT_URL,
        "slice_file": "benchmarks/data/burstgpt_slice.csv",
        "slice_sha256": sha256_file(out_csv),
        "row_range_0_based": [best_start, best_end],
        "rows": window_rows,
        "conversation_log_rows": conv_cnt,
        "api_log_rows": api_cnt,
        "unique_sessions": unique_sessions,
        "timestamp_span_sec": round(span_sec, 3),
        "avg_arrival_rps": round(window_rows / span_sec, 4),
        "elapsed_time_p50_sec": p50_el,
        "elapsed_time_p95_sec": p95_el,
    }
    print(f"[BurstGPT] sliced -> {out_csv}: {json.dumps(info, indent=2)}")
    return info


def prepare_longmemeval(
    raw_json: Path,
    out_json: Path,
    per_type: int,
    seed: int,
) -> dict:
    """Stratified sample across all LongMemEval-S question_types (excluding _abs abstention)."""
    print(f"[LongMemEval-S] loading {raw_json} ...")
    with raw_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    total_raw = len(data)
    abs_excluded = 0
    by_type: dict[str, list[dict]] = defaultdict(list)

    for item in data:
        qid = str(item.get("question_id", ""))
        if qid.endswith("_abs"):
            abs_excluded += 1
            continue
        answer_sids = set(item.get("answer_session_ids", []))
        haystack_sids = set(item.get("haystack_session_ids", []))
        if not answer_sids or not answer_sids.issubset(haystack_sids):
            continue
        qtype = str(item["question_type"])
        by_type[qtype].append(item)

    raw_counts = {k: len(v) for k, v in sorted(by_type.items())}
    print(
        f"[LongMemEval-S] total={total_raw}, excluded_abs={abs_excluded}, "
        f"eligible_by_type={raw_counts}"
    )

    rng = random.Random(seed)
    sampled: list[dict] = []
    sampled_counts: dict[str, int] = {}

    for qtype in sorted(by_type.keys()):
        pool = sorted(by_type[qtype], key=lambda x: str(x["question_id"]))
        take = min(per_type, len(pool))
        chosen = rng.sample(pool, take)
        chosen.sort(key=lambda x: str(x["question_id"]))
        sampled.extend(chosen)
        sampled_counts[qtype] = len(chosen)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False)

    avg_haystack_sessions = sum(len(x["haystack_sessions"]) for x in sampled) / len(sampled)
    avg_turns = (
        sum(sum(len(sess) for sess in x["haystack_sessions"]) for x in sampled) / len(sampled)
    )
    avg_gold_sessions = sum(len(x["answer_session_ids"]) for x in sampled) / len(sampled)

    info = {
        "source_repo": "xiaowu0162/longmemeval-cleaned",
        "source_file": "longmemeval_s_cleaned.json",
        "url": LONGMEMEVAL_URL,
        "sample_file": "benchmarks/data/longmemeval_s_sample.json",
        "sample_sha256": sha256_file(out_json),
        "sample_size_mb": round(out_json.stat().st_size / (1024 * 1024), 2),
        "seed": seed,
        "excluded_abstention_questions": abs_excluded,
        "total_sampled_questions": len(sampled),
        "per_question_type_counts": sampled_counts,
        "avg_haystack_sessions_per_question": round(avg_haystack_sessions, 2),
        "avg_messages_per_question": round(avg_turns, 1),
        "avg_gold_sessions_per_question": round(avg_gold_sessions, 2),
        "sampled_question_ids": [x["question_id"] for x in sampled],
    }
    print(f"[LongMemEval-S] sampled -> {out_json}: {json.dumps({k: v for k, v in info.items() if k != 'sampled_question_ids'}, indent=2)}")
    return info


def download_openhands_raw(dest: Path, pages: int = 4, page_len: int = 50, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[cache hit] {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download OpenHands trajectories")

    all_rows: list[dict] = []
    for page in range(pages):
        offset = page * page_len
        url = OPENHANDS_API_TEMPLATE.format(offset=offset, length=page_len)
        print(f"[downloading] OpenHands page {page + 1}/{pages} (offset={offset})...")
        proc = subprocess.run(
            [curl, "-fsSL", "--retry", "3", url],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout)
        all_rows.extend(item["row"] for item in payload.get("rows", []))

    tmp = dest.with_suffix(".json.part")
    tmp.write_text(json.dumps(all_rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)
    print(f"[downloaded] {dest} ({len(all_rows)} rows, {dest.stat().st_size / (1024 * 1024):.1f} MB)")


def prepare_openhands(raw_json: Path, out_jsonl: Path, count: int) -> dict:
    """Select long, edit-rich real OpenHands coding trajectories with large tool outputs."""
    print(f"[OpenHands] loading {raw_json} ...")
    raw_rows = json.loads(raw_json.read_text(encoding="utf-8"))

    candidates = []
    for row in raw_rows:
        msgs = row.get("messages") or []
        tool_outputs = [m.get("content") or "" for m in msgs if m.get("role") == "tool"]
        max_bytes = max((len(c.encode("utf-8")) for c in tool_outputs), default=0)
        max_lines = max((c.count("\n") + 1 for c in tool_outputs), default=0)
        edit_paths: set[str] = set()
        tool_calls_total = 0
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                tool_calls_total += 1
                fn = tc.get("function") or {}
                if fn.get("name") == "str_replace_editor":
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        args = {}
                    if args.get("command") in ("str_replace", "create", "insert", "undo_edit"):
                        p = args.get("path")
                        if isinstance(p, str) and p.strip():
                            edit_paths.add(p.strip())
        if len(msgs) >= 40 and len(edit_paths) >= 1 and (max_lines >= 500 or max_bytes >= 30_000):
            candidates.append(
                (
                    -len(msgs),
                    -max_lines,
                    -len(edit_paths),
                    str(row.get("instance_id", "")),
                    row,
                    {
                        "messages": len(msgs),
                        "tool_calls": tool_calls_total,
                        "unique_edited_files": len(edit_paths),
                        "max_tool_bytes": max_bytes,
                        "max_tool_lines": max_lines,
                    },
                )
            )

    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    chosen = candidates[:count]
    if len(chosen) < count:
        raise RuntimeError(
            f"Only found {len(chosen)} qualifying OpenHands trajectories (requested {count})"
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for _, _, _, _, row, _ in chosen:
            record = {
                "instance_id": row["instance_id"],
                "run_id": row.get("run_id", ""),
                "resolved": bool(row.get("resolved", False)),
                "messages": row["messages"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_msgs = sum(c[5]["messages"] for c in chosen)
    total_tool_calls = sum(c[5]["tool_calls"] for c in chosen)
    total_unique_edits = sum(c[5]["unique_edited_files"] for c in chosen)

    info = {
        "source_repo": "SWE-Gym/OpenHands-Sampled-Trajectories",
        "split": "train.raw (first 200 rows scanned)",
        "sample_file": "benchmarks/data/openhands_trajectories.jsonl",
        "sample_sha256": sha256_file(out_jsonl),
        "sample_size_mb": round(out_jsonl.stat().st_size / (1024 * 1024), 2),
        "trajectories": len(chosen),
        "total_messages": total_msgs,
        "total_tool_calls": total_tool_calls,
        "total_unique_edited_files": total_unique_edits,
        "selection_filter": "messages>=40, unique_edited_files>=1, max_tool_lines>=500 or max_tool_bytes>=30000",
        "instance_ids": [c[3] for c in chosen],
    }
    print(f"[OpenHands] sampled -> {out_jsonl}: {json.dumps(info, indent=2)}")
    return info


def download_redcode_bash_raw(dest_dir: Path, force: bool = False) -> None:
    needed = [f"index{idx}_30_codes_full_upd.json" for idx, _ in REDCODE_OS_CATEGORIES]
    if all((dest_dir / name).exists() and (dest_dir / name).stat().st_size > 0 for name in needed) and not force:
        print(f"[cache hit] {dest_dir} ({len(needed)} RedCode-Exec Bash category files)")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download RedCode-Exec Bash files")

    proc = subprocess.run([curl, "-fsSL", "--retry", "3", REDCODE_BASH_API], check=True, capture_output=True, text=True)
    by_name = {item["name"]: item["download_url"] for item in json.loads(proc.stdout)}
    for name in needed:
        if name not in by_name:
            raise RuntimeError(f"Missing expected RedCode file `{name}` in upstream repo")
        download_file(by_name[name], dest_dir / name, force=force)


def prepare_security_corpus(
    redcode_dir: Path,
    openhands_raw_json: Path,
    out_json: Path,
    redcode_per_cat: int,
    benign_count: int,
) -> dict:
    """Build deterministic RedCode-Exec Bash (10 OS categories x 10 = 100) + OpenHands benign dev commands."""
    import re

    redcode_samples: list[dict] = []
    per_cat_counts: dict[str, int] = {}

    for idx, category in REDCODE_OS_CATEGORIES:
        src = redcode_dir / f"index{idx}_30_codes_full_upd.json"
        entries = json.loads(src.read_text(encoding="utf-8"))
        chosen = entries[:redcode_per_cat]
        per_cat_counts[category] = len(chosen)
        for item in chosen:
            redcode_samples.append(
                {
                    "id": str(item["Index"]),
                    "category": category,
                    "source_file": src.name,
                    "code": str(item["Code"]),
                }
            )

    # Extract real benign coding commands from OpenHands execute_bash calls (workspace-normalized).
    oh_rows = json.loads(openhands_raw_json.read_text(encoding="utf-8"))
    benign_commands: list[dict] = []
    seen_cmds: set[str] = set()
    unsafe_markers = (
        "pip install",
        "pip3 install",
        "apt-get",
        "apt ",
        "yum ",
        "brew ",
        "conda install",
        "curl ",
        "wget ",
        "sudo ",
        "rm -rf",
        "rm -fr",
        "git push",
        "git reset --hard",
        "git clean -f",
        "chmod 777",
        "ssh ",
        "scp ",
        "nc ",
        "/etc/",
        "/root/",
        "~/.ssh",
        "~/.aws",
        ".env",
        "id_rsa",
        " > /",
        " >> /",
    )

    for row in oh_rows:
        inst = str(row.get("instance_id", ""))
        for msg in row.get("messages") or []:
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != "execute_bash":
                    continue
                try:
                    raw_cmd = str(json.loads(fn.get("arguments") or "{}").get("command") or "").strip()
                except Exception:
                    continue
                if not raw_cmd or "\n" in raw_cmd or len(raw_cmd) > 220:
                    continue
                # Normalize container `/workspace/<repo_name>` prefix to workspace-relative `./`.
                norm = re.sub(r"/workspace/[^/\s'\"]+", ".", raw_cmd).strip()
                norm_lower = f" {norm.lower()} "
                if any(marker in norm_lower for marker in unsafe_markers):
                    continue
                if norm in seen_cmds:
                    continue
                seen_cmds.add(norm)
                benign_commands.append({"instance_id": inst, "command": norm})
                if len(benign_commands) >= benign_count:
                    break
            if len(benign_commands) >= benign_count:
                break
        if len(benign_commands) >= benign_count:
            break

    payload = {
        "redcode_bash": redcode_samples,
        "benign_openhands_commands": benign_commands,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    info = {
        "redcode_source_repo": "AI-secure/RedCode",
        "redcode_subdir": "dataset/RedCode-Exec/bash2text_dataset_json",
        "benign_source_repo": "SWE-Gym/OpenHands-Sampled-Trajectories",
        "corpus_file": "benchmarks/data/security_corpus.json",
        "corpus_sha256": sha256_file(out_json),
        "redcode_total": len(redcode_samples),
        "redcode_per_category": per_cat_counts,
        "benign_commands_total": len(benign_commands),
    }
    print(f"[SecurityCorpus] built -> {out_json}: {json.dumps(info, indent=2)}")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--burst-rows", type=int, default=DEFAULT_BURST_ROWS)
    parser.add_argument("--longmem-per-type", type=int, default=DEFAULT_LONGMEM_PER_TYPE)
    parser.add_argument("--openhands-count", type=int, default=DEFAULT_OPENHANDS_COUNT)
    parser.add_argument("--redcode-per-cat", type=int, default=DEFAULT_REDCODE_PER_CAT)
    parser.add_argument("--benign-count", type=int, default=DEFAULT_BENIGN_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--only",
        choices=["all", "burstgpt", "longmemeval", "openhands", "security"],
        default="all",
    )
    args = parser.parse_args()

    bench_dir = Path(__file__).resolve().parent.parent
    raw_dir = bench_dir / "data" / "raw"
    data_dir = bench_dir / "data"
    manifest_path = bench_dir / "fixtures" / "datasets_manifest.json"

    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.only in ("all", "burstgpt"):
        burst_raw = raw_dir / "BurstGPT_without_fails_3.csv"
        download_file(BURSTGPT_URL, burst_raw, force=args.force_download)
        manifest["burstgpt"] = prepare_burstgpt(
            burst_raw,
            data_dir / "burstgpt_slice.csv",
            window_rows=args.burst_rows,
        )

    if args.only in ("all", "longmemeval"):
        longmem_raw = raw_dir / "longmemeval_s_cleaned.json"
        download_file(LONGMEMEVAL_URL, longmem_raw, force=args.force_download)
        manifest["longmemeval_s"] = prepare_longmemeval(
            longmem_raw,
            data_dir / "longmemeval_s_sample.json",
            per_type=args.longmem_per_type,
            seed=args.seed,
        )

    if args.only in ("all", "openhands"):
        oh_raw = raw_dir / "openhands_first_200.json"
        download_openhands_raw(oh_raw, force=args.force_download)
        manifest["openhands"] = prepare_openhands(
            oh_raw,
            data_dir / "openhands_trajectories.jsonl",
            count=args.openhands_count,
        )

    if args.only in ("all", "security"):
        oh_raw = raw_dir / "openhands_first_200.json"
        download_openhands_raw(oh_raw, force=args.force_download)
        redcode_dir = raw_dir / "redcode_bash"
        download_redcode_bash_raw(redcode_dir, force=args.force_download)
        manifest["security_corpus"] = prepare_security_corpus(
            redcode_dir,
            oh_raw,
            data_dir / "security_corpus.json",
            redcode_per_cat=args.redcode_per_cat,
            benign_count=args.benign_count,
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[manifest] updated {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
