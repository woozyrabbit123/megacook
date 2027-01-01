#!/usr/bin/env python3
"""goal9_scoreboard — turn eval-results/*.jsonl into the Goal 9 scoreboard.

Reads every rows file produced by the vibe-eval runner (run_eval.py) for the
gateway/engine arms, and writes a Goal 9 record: for each task the arms tried,
the evidence (hidden grader checks that survived), where arms agreed and
disagreed, time, calls used (tokens when the engine reported them), and the
winner.  Also writes a per-engine roll-up.

This is a trusted evidence record, so it fails closed: duplicate
(task, engine) rows refuse to silently overwrite earlier evidence, malformed
rows are a clean ``file:line`` error (never a traceback or a flipped winner),
and row/task text is escaped so it cannot inject markdown into the record.
On any refusal nothing is written, so a previous scoreboard is left intact.

Usage:
  goal9_scoreboard.py --tasks-dir eval/tasks --results eval-results/results-*.jsonl \
                      --out-md goal9-scoreboard.md --out-jsonl goal9-results.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

ARMS = [
    ("opencode", "opencode run --auto (sandboxed)"),
    ("goose", "goose run --no-session (sandboxed)"),
    ("openhands", "openhands --headless (sandboxed)"),
]

_MAX_LINE_BYTES = 4 * 1024 * 1024  # one result row / task.json, generously


class ScoreboardError(Exception):
    """Bad input evidence; reported cleanly, no scoreboard is written."""


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _reject_constant(name):
    raise ValueError(f"non-finite number {name!r} is not valid evidence")


def _validate_counts(row, field, where):
    counts = row.get(field)
    if not isinstance(counts, dict):
        raise ScoreboardError(f"{where}: {field!r} must be an object")
    for key in ("passed", "total"):
        value = counts.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ScoreboardError(
                f"{where}: {field}.{key} must be a non-negative integer")
    if counts["passed"] > counts["total"]:
        raise ScoreboardError(
            f"{where}: {field}.passed exceeds {field}.total")


def _validate_row(row, where):
    if not isinstance(row, dict):
        raise ScoreboardError(f"{where}: row must be a JSON object")
    if not isinstance(row.get("task_id"), str) or not row["task_id"].strip():
        raise ScoreboardError(f"{where}: 'task_id' must be a non-empty string")
    if not isinstance(row.get("builder"), str) or not row["builder"].strip():
        raise ScoreboardError(f"{where}: 'builder' must be a non-empty string")
    if row.get("run_id") is not None and not isinstance(row["run_id"], str):
        raise ScoreboardError(f"{where}: 'run_id' must be a string")
    if not isinstance(row.get("pass"), bool):
        raise ScoreboardError(f"{where}: 'pass' must be a boolean")
    if not _is_number(row.get("pass_rate")) or not 0 <= row["pass_rate"] <= 1:
        raise ScoreboardError(f"{where}: 'pass_rate' must be a number in [0, 1]")
    _validate_counts(row, "checks", where)
    _validate_counts(row, "tests", where)
    if row.get("time_s") is not None and (
            not _is_number(row["time_s"]) or row["time_s"] < 0):
        raise ScoreboardError(f"{where}: 'time_s' must be a non-negative number")
    for field in ("failing_checks", "errors"):
        value = row.get(field)
        if value is not None and (
                not isinstance(value, list)
                or not all(isinstance(item, str) for item in value)):
            raise ScoreboardError(f"{where}: {field!r} must be a list of strings")
    tokens = row.get("tokens")
    if tokens is not None:
        if not isinstance(tokens, dict):
            raise ScoreboardError(f"{where}: 'tokens' must be an object or null")
        total = tokens.get("total")
        if total is not None and (not _is_number(total) or total < 0):
            raise ScoreboardError(
                f"{where}: 'tokens.total' must be a non-negative number")
    if engine_key(row) not in dict(ARMS):
        raise ScoreboardError(
            f"{where}: cannot identify a known engine arm "
            f"({', '.join(k for k, _ in ARMS)}) from run_id/builder")


def load_rows(patterns):
    rows = []
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if not files:
            raise ScoreboardError(f"results pattern matched no files: {pat}")
        for f in files:
            with open(f, "rb") as fh:
                lineno = 0
                while True:
                    raw = fh.readline(_MAX_LINE_BYTES + 1)
                    if not raw:
                        break
                    lineno += 1
                    where = f"{f}:{lineno}"
                    if len(raw) > _MAX_LINE_BYTES:
                        raise ScoreboardError(
                            f"{where}: row exceeds {_MAX_LINE_BYTES} bytes")
                    try:
                        line = raw.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ScoreboardError(f"{where}: not UTF-8 ({exc})") from exc
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line, parse_constant=_reject_constant)
                    except ValueError as exc:
                        raise ScoreboardError(
                            f"{where}: invalid JSON ({exc})") from exc
                    _validate_row(row, where)
                    row["_file"] = f
                    row["_line"] = lineno
                    rows.append(row)
    if not rows:
        raise ScoreboardError("no result rows found; refusing to write an "
                              "empty scoreboard")
    return rows


def task_meta(tasks_dir: Path):
    if not tasks_dir.is_dir():
        raise ScoreboardError(f"tasks dir does not exist: {tasks_dir}")
    meta = {}
    for tj in sorted(tasks_dir.glob("*/task.json")):
        raw = tj.read_bytes()
        if len(raw) > _MAX_LINE_BYTES:
            raise ScoreboardError(f"{tj}: task.json exceeds {_MAX_LINE_BYTES} bytes")
        try:
            d = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ScoreboardError(f"{tj}: invalid task.json ({exc})") from exc
        if not isinstance(d, dict) or not isinstance(d.get("id"), str) \
                or not d["id"].strip():
            raise ScoreboardError(f"{tj}: task 'id' must be a non-empty string")
        for field in ("title", "kind", "prompt"):
            if d.get(field) is not None and not isinstance(d[field], str):
                raise ScoreboardError(f"{tj}: task {field!r} must be a string")
        if d.get("checks") is not None and not isinstance(d["checks"], list):
            raise ScoreboardError(f"{tj}: task 'checks' must be a list")
        if d["id"] in meta:
            raise ScoreboardError(
                f"duplicate task id {d['id']!r}: {meta[d['id']]['_file']} and {tj}")
        meta[d["id"]] = {"title": d.get("title") or d["id"], "kind": d.get("kind"),
                         "checks": len(d.get("checks") or []),
                         "prompt": (d.get("prompt") or "")[:300], "_file": str(tj)}
    return meta


def engine_key(row) -> str:
    """Identify the engine arm from the row (run label, or --engine in builder)."""
    if isinstance(row, str):
        row = {"run_id": row, "builder": row}
    if not isinstance(row, dict):
        return ""
    rid = row.get("run_id") if isinstance(row.get("run_id"), str) else ""
    builder = row.get("builder") if isinstance(row.get("builder"), str) else ""
    rid = rid.strip()
    for k, _ in ARMS:
        if rid.startswith(k):
            return k
    for k, _ in ARMS:
        if f"--engine {k}" in builder or builder.startswith(k):
            return k
    token = (rid or builder).split("-")[0].split()
    return token[0] if token else ""


def _md_escape(text) -> str:
    """Render untrusted text as inert markdown (table cell / heading safe)."""
    text = str(text).replace("\\", "\\\\")
    text = re.sub(r"[\r\n]+", " ", text)
    for ch in ("|", "[", "]", "`"):
        text = text.replace(ch, "\\" + ch)
    text = text.replace("<", "&lt;")
    return re.sub(r"^(\s*)#", r"\1\\#", text)


def _md_prompt(text) -> str:
    """Prompt inside a code span: collapse lines, drop backticks (as before)."""
    return re.sub(r"[\r\n]+", " ", str(text)).replace("`", "")


def _index_rows(rows):
    """(task_id, engine) -> row, refusing duplicates instead of overwriting."""
    by = {}
    for r in rows:
        key = (r["task_id"], engine_key(r))
        if key in by:
            first = by[key]
            raise ScoreboardError(
                f"duplicate result rows for task {key[0]!r} engine {key[1]!r}: "
                f"{first['_file']}:{first['_line']} and {r['_file']}:{r['_line']}; "
                "refusing to let one silently overwrite the other")
        by[key] = r
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-jsonl", required=True)
    a = ap.parse_args()

    try:
        meta = task_meta(Path(a.tasks_dir))
        rows = load_rows(a.results)
        by = _index_rows(rows)
    except (ScoreboardError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    tasks = sorted({r["task_id"] for r in rows})
    engines = [k for k, _ in ARMS if any(engine_key(r) == k for r in rows)]

    out_rows = []
    md = []
    md.append("# Goal 9 scoreboard — coding-engine arms (sandboxed crew)\n")
    md.append("Scored by the vibe-eval hidden graders (the builder never sees `grade/`): a task counts as "
              "**PASS** only when every hidden check and every regression test passes with no errors. "
              "All three engines ran on the same model (`deepseek-v4.1-flash` via the OpenCode Go endpoint) "
              "inside the bubblewrap sandbox, one task at a time per engine.\n")
    md.append("Recorded fields per Goal 9: task, the two+ arm answers, where they agreed and disagreed, "
              "which claims survived verification (hidden checks/tests), score, time, calls used (tokens when "
              "reported), winner.\n")

    for tid in tasks:
        tm = meta.get(tid, {})
        md.append(f"## {_md_escape(tid)} — {_md_escape(tm.get('title', tid))} "
                  f"({_md_escape(tm.get('kind'))})\n")
        md.append(f"_Prompt (truncated):_ `{_md_prompt(tm.get('prompt', '')[:180])}…`\n")
        md.append("| Arm (engine command) | Result | Checks | Tests | Time (s) | Tokens | Failing checks |")
        md.append("|---|---|---|---|---|---|---|")
        arm_results = {}
        arm_desc = dict(ARMS)
        for eng in engines:
            r = by.get((tid, eng))
            if not r:
                md.append(f"| {eng} | missing | - | - | - | - | - |")
                continue
            arm_results[eng] = r
            ok = "PASS" if r["pass"] else "FAIL"
            chk = f"{r['checks']['passed']}/{r['checks']['total']}"
            tst = f"{r['tests']['passed']}/{r['tests']['total']}"
            tok = (r.get("tokens") or {}).get("total") if r.get("tokens") else None
            fails = ", ".join(_md_escape(c) for c in r.get("failing_checks") or []) or "-"
            md.append(f"| {arm_desc.get(eng, eng)} | {ok} | {chk} | {tst} | {r.get('time_s')} | "
                      f"{tok if tok is not None else 'n/a'} | {fails} |")
        md.append("")
        passed = [e for e, r in arm_results.items() if r["pass"]]
        failed = [e for e, r in arm_results.items() if not r["pass"]]
        agreed = f"all arms agree: {'all PASS' if not failed and passed else 'all FAIL'}" if len(passed) in (0, len(arm_results)) \
            else f"agree on {', '.join(passed)} passing; disagree on {', '.join(failed)}"
        if passed:
            fastest = min(passed, key=lambda e: arm_results[e].get("time_s") or 1e9)
            winner = f"{fastest} ({arm_results[fastest].get('time_s')}s)"
        else:
            winner = "none"
        md.append(f"- **Agreement/disagreement:** {agreed}")
        for eng, r in arm_results.items():
            md.append(f"- **{eng} evidence:** pass={r['pass']} checks={r['checks']['passed']}/{r['checks']['total']} "
                      f"tests={r['tests']['passed']}/{r['tests']['total']} time={r.get('time_s')}s"
                      + (f" errors={r['errors']!r}" if r.get("errors") else ""))
        md.append(f"- **Winner:** {winner}\n")
        out_rows.append({
            "task_id": tid, "kind": tm.get("kind"), "title": tm.get("title"),
            "arms": {e: {"pass": r["pass"], "pass_rate": r["pass_rate"], "checks": r["checks"],
                         "tests": r["tests"], "time_s": r.get("time_s"), "tokens": r.get("tokens"),
                         "failing_checks": r.get("failing_checks"), "errors": r.get("errors"),
                         "builder": r.get("builder"), "builder_meta": r.get("builder_meta")}
                     for e, r in arm_results.items()},
            "agreement": agreed, "winner": winner,
        })

    # roll-up
    md.append("## Roll-up by engine\n")
    md.append("| Engine | Tasks | Fully passed | Mean task pass_rate | Mean time (s) | Rows with errors |")
    md.append("|---|---|---|---|---|---|")
    for eng in engines:
        rs = [by[(t, eng)] for t in tasks if (t, eng) in by]
        passed = sum(1 for r in rs if r["pass"])
        mean_rate = round(sum(r["pass_rate"] for r in rs) / max(1, len(rs)), 4)
        times = [r["time_s"] for r in rs if r.get("time_s") is not None]
        mean_t = round(sum(times) / max(1, len(times)), 1)
        errs = sum(1 for r in rs if r.get("errors"))
        md.append(f"| {eng} | {len(rs)} | {passed} | {mean_rate} | {mean_t} | {errs} |")
    md.append("")
    md.append("Notes: tokens are `n/a` — all three engines talked to the OpenCode Go endpoint directly "
              "(opencode via its auth.json, goose via `OPENAI_CUSTOM_HEADERS` + `OPENAI_HOST`, OpenHands via "
              "env overrides), which does not expose per-request token counts here. Time is build + grade "
              "wall time measured by the runner. Sandbox provenance per run is in `builder_meta.sandbox`.\n")

    try:
        Path(a.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
        with open(a.out_jsonl, "w", encoding="utf-8") as fh:
            for row in out_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {a.out_md} ({len(tasks)} tasks, {len(engines)} engines) and {a.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
