#!/usr/bin/env python3
"""goal9_scoreboard — turn eval-results/*.jsonl into the Goal 9 scoreboard.

Reads every rows file produced by the vibe-eval runner (run_eval.py) for the
gateway/engine arms, and writes a Goal 9 record: for each task the arms tried,
the evidence (hidden grader checks that survived), where arms agreed and
disagreed, time, calls used (tokens when the engine reported them), and the
winner.  Also writes a per-engine roll-up.

Usage:
  goal9_scoreboard.py --tasks-dir eval/tasks --results eval-results/results-*.jsonl \
                      --out-md goal9-scoreboard.md --out-jsonl goal9-results.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

ARMS = [
    ("opencode", "opencode run --auto (sandboxed)"),
    ("goose", "goose run --no-session (sandboxed)"),
    ("openhands", "openhands --headless (sandboxed)"),
]


def load_rows(patterns):
    rows = []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    r["_file"] = f
                    rows.append(r)
    return rows


def task_meta(tasks_dir: Path):
    meta = {}
    for tj in sorted(tasks_dir.glob("*/task.json")):
        d = json.loads(tj.read_text(encoding="utf-8"))
        meta[d["id"]] = {"title": d.get("title", d["id"]), "kind": d.get("kind"),
                         "checks": len(d.get("checks", [])), "prompt": d.get("prompt", "")[:300]}
    return meta


def engine_key(row) -> str:
    """Identify the engine arm from the row (run label, or --engine in builder)."""
    if isinstance(row, str):
        row = {"run_id": row, "builder": row}
    rid = (row.get("run_id") or "").strip()
    for k, _ in ARMS:
        if rid.startswith(k):
            return k
    builder = row.get("builder") or ""
    for k, _ in ARMS:
        if f"--engine {k}" in builder or builder.startswith(k):
            return k
    return (rid or builder).split("-")[0].split()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-jsonl", required=True)
    a = ap.parse_args()

    meta = task_meta(Path(a.tasks_dir))
    rows = load_rows(a.results)
    tasks = sorted({r["task_id"] for r in rows})
    engines = [k for k, _ in ARMS if any(engine_key(r["builder"]) == k for r in rows)]
    by = {(r["task_id"], engine_key(r["builder"])): r for r in rows}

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
        md.append(f"## {tid} — {tm.get('title', tid)} ({tm.get('kind')})\n")
        md.append(f"_Prompt (truncated):_ `{tm.get('prompt', '')[:180].replace('`', '')}…`\n")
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
            fails = ", ".join(r.get("failing_checks") or []) or "-"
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
                      + (f" errors={r['errors']}" if r.get("errors") else ""))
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

    Path(a.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(a.out_jsonl, "w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {a.out_md} ({len(tasks)} tasks, {len(engines)} engines) and {a.out_jsonl}")


if __name__ == "__main__":
    raise SystemExit(main())
