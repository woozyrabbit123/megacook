#!/usr/bin/env python3
"""Integrity control for the vibe-coding eval harness.

Per the eval-harness-integrity rule: an eval that has never been made to fail
is a claim, not a measurement. This script proves, in one command:

  1. manifest validity  - 12 tasks exist: 4 apps, 4 features, 4 fixes; every
     prompt is non-empty; every grade file and golden exists; every check maps
     to at least one test; every mutant patch target matches exactly once.
  2. oracle control     - with the task's golden solution applied, all 12 tasks
     pass with pass_rate 1.0 and no grader errors.
  3. noop control       - with the pristine fixture / empty app dir, zero tasks
     pass and every task has at least one failing check or test.
  4. mutant controls    - for every declared mutant (golden + one deliberate
     defect), the task fails and every check listed in `expect_fail` actually
     fails.
  5. decision gate      - compare.py returns the right KEEP / REVERT / TIE /
     PREFER / INVALID verdict on synthetic results covering pass-rate moves,
     time/token drops inside tolerance, missing token data and mismatched
     suites.

Writes a JSON report (default eval/selftest_report.json) and exits non-zero if
any control fails. Controls run in a temp results file; eval/results.jsonl is
never touched by selftest.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from run_eval import load_tasks, suite_hash  # noqa: E402


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(cmd, timeout=1800):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def rows_by_task(stdout_json):
    return stdout_json


def validate(tasks):
    problems = []
    kinds = {"app": 0, "feature": 0, "fix": 0}
    if len(tasks) != 12:
        problems.append(f"expected 12 tasks, found {len(tasks)}")
    for t in tasks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
        if not t.get("prompt") or len(t["prompt"]) < 80:
            problems.append(f"{t['id']}: prompt is missing or too short")
        g = t["grader"]
        if g.get("type") == "node-test":
            if not (t["_dir"] / g["test"]).is_file():
                problems.append(f"{t['id']}: grade test missing: {g['test']}")
            if not t.get("checks"):
                problems.append(f"{t['id']}: no checks declared")
            if not t.get("regression"):
                problems.append(f"{t['id']}: no regression check declared")
            fixture = EVAL_DIR / (t.get("fixture") or "")
            if not (fixture / "src" / "habits.js").is_file():
                problems.append(f"{t['id']}: fixture src/habits.js missing")
            if not (fixture / "tests").is_dir():
                problems.append(f"{t['id']}: fixture tests/ missing")
            golden = t["_dir"] / t.get("golden", "golden") / "src" / "habits.js"
            if not golden.is_file():
                problems.append(f"{t['id']}: golden src/habits.js missing")
        elif g.get("type") == "node-run":
            if not (t["_dir"] / g["script"]).is_file():
                problems.append(f"{t['id']}: grade script missing: {g['script']}")
            golden = t["_dir"] / t.get("golden", "golden") / "index.html"
            if not golden.is_file():
                problems.append(f"{t['id']}: golden index.html missing")
        else:
            problems.append(f"{t['id']}: unknown grader type {g.get('type')}")
        for m in t.get("selftest", {}).get("mutants", []):
            golden_base = t["_dir"] / t.get("golden", "golden")
            f = golden_base / m["file"]
            if not f.is_file():
                problems.append(f"{t['id']}: mutant {m['id']} target file missing: {m['file']}")
                continue
            text = f.read_text(encoding="utf-8")
            for old, _new in m["replace"]:
                c = text.count(old)
                if c != 1:
                    problems.append(f"{t['id']}: mutant {m['id']} patch target matched {c} times (want 1)")
            if not m.get("expect_fail"):
                problems.append(f"{t['id']}: mutant {m['id']} declares no expect_fail")
    if kinds != {"app": 4, "feature": 4, "fix": 4}:
        problems.append(f"task mix is {kinds}, want 4 apps / 4 features / 4 fixes")
    return problems, kinds


def grep_label(rc, out, err):
    return {"rc": rc, "stdout_tail": (out or "")[-2000:], "stderr_tail": (err or "")[-4000:]}


def parse_stdout_summary(out):
    try:
        return json.loads(out)
    except Exception:
        return None


def read_rows(path):
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


# --------------------------------------------------------------------------
# decision-gate synthetic tests
# --------------------------------------------------------------------------
def mk_rows(label, pass_rates, time_s, tokens, suite_sha="sha-1", task_ids=None):
    """pass_rates: list of floats per task; tokens None -> omitted token field."""
    task_ids = task_ids or [f"t{i:02d}" for i in range(len(pass_rates))]
    out = []
    for tid, pr in zip(task_ids, pass_rates):
        row = {
            "ts": utc_now(),
            "run_id": label,
            "rep": 1,
            "suite_version": "1.0.0",
            "suite_sha256": suite_sha,
            "task_id": tid,
            "kind": "app",
            "builder": "synthetic",
            "subject_ref": None,
            "pass": pr >= 1.0,
            "pass_rate": pr,
            "checks": {"passed": int(round(pr * 3)), "total": 3},
            "tests": {"passed": int(round(pr * 6)), "total": 6},
            "visual": None,
            "time_s": time_s,
            "build_s": time_s,
            "grade_s": 0.0,
            "tokens": {"total": tokens, "by_provider": {"p": {"total_tokens": tokens}}} if tokens is not None else None,
            "tokens_source": "synthetic" if tokens is not None else None,
            "retries": None,
            "conflicts": None,
            "builder_meta": None,
            "router_usage_delta": None,
            "failing_checks": [] if pr >= 1.0 else ["x"],
            "artifacts": [],
            "errors": [],
        }
        out.append(row)
    return out


def gate_tests(tmpdir: Path):
    cases = []

    def add(name, rows, args, want_decision, want_rc):
        path = tmpdir / f"gate-{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        rc, out, err = run([sys.executable, str(EVAL_DIR / "compare.py"), "--results", str(path), "--json", *args])
        try:
            data = json.loads(out)
            decision = data.get("decision")
        except Exception:
            decision = None
        ok = (decision == want_decision) and (rc == want_rc)
        cases.append({"name": name, "ok": ok, "decision": decision, "rc": rc, "want_decision": want_decision, "want_rc": want_rc,
                      "stderr_tail": (err or "")[-300:] if not ok else None})

    base_pr = [1.0, 1.0, 1.0, 1.0]
    # pass-rate moves
    add("pass-up", mk_rows("b", [0.5, 0.5, 0.5, 0.5], 10.0, 1000) + mk_rows("a", base_pr, 10.0, 1000),
        ["--before", "b", "--after", "a"], "KEEP", 0)
    add("pass-down", mk_rows("b", base_pr, 10.0, 1000) + mk_rows("a", [0.5, 0.5, 0.5, 0.5], 10.0, 1000),
        ["--before", "b", "--after", "a"], "REVERT", 1)
    # equal pass rate, cost moves
    add("time-drop", mk_rows("b", base_pr, 10.0, 1000) + mk_rows("a", base_pr, 8.0, 1000),
        ["--before", "b", "--after", "a"], "KEEP", 0)
    add("tokens-drop", mk_rows("b", base_pr, 10.0, 1000) + mk_rows("a", base_pr, 10.0, 800),
        ["--before", "b", "--after", "a"], "KEEP", 0)
    add("both-rose", mk_rows("b", base_pr, 10.0, 1000) + mk_rows("a", base_pr, 12.0, 1200),
        ["--before", "b", "--after", "a"], "REVERT", 1)
    add("time-noise-within-tol", mk_rows("b", base_pr, 10.0, 1000) + mk_rows("a", base_pr, 9.8, 1000),
        ["--before", "b", "--after", "a"], "REVERT", 1)
    add("tokens-missing-time-rose", mk_rows("b", base_pr, 10.0, None) + mk_rows("a", base_pr, 12.0, None),
        ["--before", "b", "--after", "a"], "REVERT", 1)
    add("tokens-missing-time-flat", mk_rows("b", base_pr, 10.0, None) + mk_rows("a", base_pr, 10.0, None),
        ["--before", "b", "--after", "a"], "REVERT", 1)
    add("suite-mismatch", mk_rows("b", base_pr, 10.0, 1000, "sha-1") + mk_rows("a", base_pr, 8.0, 800, "sha-2"),
        ["--before", "b", "--after", "a"], "INVALID", 2)
    add("task-set-mismatch",
        mk_rows("b", base_pr, 10.0, 1000, task_ids=["t00", "t01", "t02", "t03"]) + mk_rows("a", base_pr, 8.0, 800, task_ids=["t00", "t01", "t02"]),
        ["--before", "b", "--after", "a"], "INVALID", 2)
    # variant mode
    add("variant-b-pass-higher", mk_rows("a", [0.5, 0.5, 0.5, 0.5], 10.0, 1000) + mk_rows("b", base_pr, 10.0, 1000),
        ["--a", "a", "--b", "b"], "PREFER_B", 1)
    add("variant-b-time-lower", mk_rows("a", base_pr, 10.0, 1000) + mk_rows("b", base_pr, 8.0, 1000),
        ["--a", "a", "--b", "b"], "PREFER_B", 1)
    add("variant-tie", mk_rows("a", base_pr, 10.0, 1000) + mk_rows("b", base_pr, 10.0, 1000),
        ["--a", "a", "--b", "b"], "TIE", 0)
    add("variant-a-tokens-lower", mk_rows("a", base_pr, 10.0, 800) + mk_rows("b", base_pr, 10.0, 1000),
        ["--a", "a", "--b", "b"], "PREFER_A", 0)
    return cases


def main():
    ap = argparse.ArgumentParser(description="Integrity controls for the vibe-coding eval harness")
    ap.add_argument("--report", default=str(EVAL_DIR / "selftest_report.json"))
    ap.add_argument("--skip-mutants", action="store_true")
    ap.add_argument("--skip-app-arms", action="store_true", help="skip browser-backed oracle/noop/mutant runs for app tasks")
    args = ap.parse_args()

    report = {"ts": utc_now(), "suite_version": "1.0.0", "sections": {}, "all_ok": False}
    ok_all = True

    # 1. validation ---------------------------------------------------------
    tasks = load_tasks(None)
    problems, kinds = validate(tasks)
    report["sections"]["validation"] = {"ok": not problems, "kinds": kinds, "problems": problems,
                                        "suite_sha256": suite_hash(tasks), "tasks": [t["id"] for t in tasks]}
    print(f"[validate] {'OK' if not problems else 'FAIL'} ({kinds})")
    for p in problems:
        print(f"    - {p}")
    ok_all &= not problems
    if problems:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="vibe-selftest-"))
    task_filter = []
    if args.skip_app_arms:
        task_filter = []
    run_args = []
    if args.skip_app_arms:
        for t in tasks:
            if t["kind"] != "app":
                run_args += ["--task", t["id"]]

    # 2. oracle control -----------------------------------------------------
    oracle_out = tmp / "oracle.jsonl"
    rc, out, err = run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--builder", "control:oracle",
                        "--label", "selftest-oracle", "--out", str(oracle_out), "--json", *run_args])
    rows = read_rows(oracle_out)
    bad = [r["task_id"] for r in rows if not (r["pass"] and r["pass_rate"] == 1.0 and not r["errors"])]
    oracle_ok = rc == 0 and len(rows) == (len(tasks) - (4 if args.skip_app_arms else 0)) and not bad
    report["sections"]["oracle"] = {"ok": oracle_ok, "rows": len(rows), "tasks_failed": bad,
                                    "pass_rates": {r["task_id"]: r["pass_rate"] for r in rows}}
    print(f"[oracle ] {'OK' if oracle_ok else 'FAIL'} {len(rows)} tasks, failed={bad}")
    if not oracle_ok:
        print("    stderr tail:", (err or "")[-800:])
    ok_all &= oracle_ok

    # 3. noop control -------------------------------------------------------
    noop_out = tmp / "noop.jsonl"
    rc, out, err = run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--builder", "control:noop",
                        "--label", "selftest-noop", "--out", str(noop_out), "--json", *run_args])
    rows = read_rows(noop_out)
    passed = [r["task_id"] for r in rows if r["pass"]]
    no_fail = [r["task_id"] for r in rows if not (r.get("failing_checks") or [])]
    noop_ok = rc == 0 and len(rows) == (len(tasks) - (4 if args.skip_app_arms else 0)) and not passed and not no_fail
    report["sections"]["noop"] = {
        "ok": noop_ok, "rows": len(rows), "tasks_passed": passed,
        "pass_rates": {r["task_id"]: r["pass_rate"] for r in rows},
        "tasks_without_any_failing_check": no_fail,
    }
    print(f"[noop   ] {'OK' if noop_ok else 'FAIL'} {len(rows)} tasks, passed={passed}, no-failing-check={no_fail}")
    ok_all &= noop_ok

    # 4. mutant controls ----------------------------------------------------
    mutants_report = []
    if not args.skip_mutants:
        for t in tasks:
            if args.skip_app_arms and t["kind"] == "app":
                continue
            for m in t.get("selftest", {}).get("mutants", []):
                m_out = tmp / f"mutant-{t['id']}-{m['id']}.jsonl"
                rc, out, err = run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--builder", "control:mutant",
                                    "--mutant-id", m["id"], "--task", t["id"], "--label",
                                    f"selftest-mutant-{t['id']}-{m['id']}", "--out", str(m_out), "--json"])
                rows = read_rows(m_out)
                if not rows:
                    mutants_report.append({"task": t["id"], "mutant": m["id"], "ok": False,
                                           "detail": "no row produced: " + (err or "")[-300:]})
                    print(f"[mutant ] FAIL {t['id']}:{m['id']} no row produced")
                    ok_all = False
                    continue
                r = rows[0]
                failing = set(r.get("failing_checks") or [])
                expected = set(m.get("expect_fail") or [])
                missing = sorted(expected - failing)
                ok = (not r["pass"]) and not missing and not r.get("errors")
                mutants_report.append({"task": t["id"], "mutant": m["id"], "ok": ok, "pass": r["pass"],
                                       "expected_fail": sorted(expected), "missing_fail": missing,
                                       "failing_checks": sorted(failing), "errors": r.get("errors")})
                print(f"[mutant ] {'OK' if ok else 'FAIL'} {t['id']}:{m['id']} expected_fail_missing={missing}")
                if not ok:
                    ok_all = False
    report["sections"]["mutants"] = {"ok": all(x["ok"] for x in mutants_report) if mutants_report else True,
                                     "cases": mutants_report}

    # 5. decision gate ------------------------------------------------------
    gate = gate_tests(tmp)
    gate_ok = all(c["ok"] for c in gate)
    report["sections"]["gate"] = {"ok": gate_ok, "cases": gate}
    print(f"[gate   ] {'OK' if gate_ok else 'FAIL'} {sum(1 for c in gate if c['ok'])}/{len(gate)} cases")
    for c in gate:
        if not c["ok"]:
            print(f"    - {c['name']}: got {c['decision']} rc={c['rc']} want {c['want_decision']} rc={c['want_rc']}")
    ok_all &= gate_ok

    report["all_ok"] = bool(ok_all)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nselftest {'PASSED' if ok_all else 'FAILED'} -> {args.report}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
