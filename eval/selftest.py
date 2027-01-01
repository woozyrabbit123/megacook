#!/usr/bin/env python3
"""Integrity control for the vibe-coding eval harness.

Per the eval-harness-integrity rule: an eval that has never been made to fail
is a claim, not a measurement. This script proves, in one command:

  1. manifest validity  - 12 tasks exist: 4 apps, 4 features, 4 fixes; every
     prompt is non-empty; every grade file and golden exists; every check maps
     to at least one test; every mutant patch target matches exactly once.
     Task, mutant and check ids must be unique, and malformed manifest shapes
     are reported as problems, never raised as tracebacks.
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

Result rows are judged against the exact expected task-id set: a duplicate
row plus a missing task, an extra row, a mutant row for the wrong task, or a
malformed row/line is a section failure with detail in the report, not a pass
and not a traceback.

Writes a JSON report (default eval/selftest_report.json) atomically, refusing
to write through a symlink, and exits non-zero if any control that ran fails.
Controls run in a temp results file (cleaned up afterwards);
eval/results.jsonl is never touched by selftest.

Skipped controls (--skip-mutants / --skip-app-arms) are recorded in the
report's ``skipped`` list with ``partial: true`` and ``all_ok: false``: a
partial run can never be mistaken for a full proof. The exit code still
reflects the controls that did run (0 if they all passed), so the flags stay
usable as a quick check; ``all_ok`` is the full-proof claim.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from run_eval import load_tasks, suite_hash  # noqa: E402

# Subprocess output is drained through a bounded tail buffer; a runaway
# control cannot balloon memory or blow up the judging code/report.
MAX_OUTPUT_CHARS = 200_000


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bounded(text):
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    elif not isinstance(text, str):
        text = str(text)
    return text[-MAX_OUTPUT_CHARS:]


def _drain_tail(stream, sink):
    """Read stream to EOF keeping only the last MAX_OUTPUT_CHARS chars."""
    total = 0
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            sink.append(chunk)
            total += len(chunk)
            while total > MAX_OUTPUT_CHARS and len(sink) > 1:
                total -= len(sink.pop(0))
    except (OSError, ValueError):
        pass


def run(cmd, timeout=1800):
    """Run a control subprocess; timeouts/OS errors are results, not raises.

    Output is drained concurrently into bounded tail buffers, so a control
    printing without limit cannot exhaust memory (or deadlock on a full pipe).
    """
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             errors="replace")
    except (OSError, ValueError) as e:
        return 127, "", f"failed to run {cmd[0] if cmd else cmd!r}: {e}"
    out_chunks, err_chunks = [], []
    threads = [threading.Thread(target=_drain_tail, args=(p.stdout, out_chunks),
                                daemon=True),
               threading.Thread(target=_drain_tail, args=(p.stderr, err_chunks),
                                daemon=True)]
    for th in threads:
        th.start()
    timed_out = False
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        p.kill()
        rc = p.wait()
    for th in threads:
        th.join(timeout=5)
    out = _bounded("".join(out_chunks))
    err = _bounded("".join(err_chunks))
    if timed_out:
        note = f"[timed out after {timeout}s: {' '.join(str(c) for c in cmd)}]"
        return 124, out, (err + "\n" + note) if err else note
    return rc, out, err


def rows_by_task(stdout_json):
    return stdout_json


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _duplicate_problems(owner, ids, what):
    counts = Counter(ids)
    return [f"{owner}: duplicate {what} id {i!r} (x{counts[i]})"
            for i in sorted(counts) if counts[i] > 1]


def _check_problems(label, t, *, required):
    """Validate checks/regression shapes; return problems."""
    problems = []
    check_ids = []
    checks = t.get("checks")
    if checks is None:
        if required:
            problems.append(f"{label}: no checks declared")
    elif not isinstance(checks, list) or not checks:
        problems.append(f"{label}: checks must be a non-empty list")
    else:
        for i, c in enumerate(checks):
            if not isinstance(c, dict):
                problems.append(f"{label}: check[{i}] is not an object")
                continue
            if _nonempty_str(c.get("id")):
                check_ids.append(c["id"])
            else:
                problems.append(f"{label}: check[{i}] has no valid id")
            tests = c.get("tests")
            if not isinstance(tests, list) or not tests or \
                    not all(_nonempty_str(x) for x in tests):
                problems.append(
                    f"{label}: check {c.get('id', i)!r} maps to no tests")
    regression = t.get("regression")
    if regression is None:
        if required:
            problems.append(f"{label}: no regression check declared")
    elif not isinstance(regression, dict):
        problems.append(f"{label}: regression must be an object")
    else:
        if _nonempty_str(regression.get("id")):
            check_ids.append(regression["id"])
        else:
            problems.append(f"{label}: regression check has no valid id")
        mapped = regression.get("tests") or regression.get("tests_prefix")
        if not isinstance(mapped, list) or not mapped or \
                not all(_nonempty_str(x) for x in mapped):
            problems.append(f"{label}: regression check maps to no tests")
    problems += _duplicate_problems(label, check_ids, "check")
    return problems


def _mutant_problems(label, t, task_dir, golden_name):
    problems = []
    selftest = t.get("selftest", {})
    if not isinstance(selftest, dict):
        return [f"{label}: selftest must be an object"]
    mutants = selftest.get("mutants", [])
    if not isinstance(mutants, list):
        return [f"{label}: selftest.mutants must be a list"]
    mutant_ids = []
    for i, m in enumerate(mutants):
        if not isinstance(m, dict):
            problems.append(f"{label}: mutant[{i}] is not an object")
            continue
        if _nonempty_str(m.get("id")):
            mutant_ids.append(m["id"])
            mlabel = f"{label}: mutant {m['id']}"
        else:
            problems.append(f"{label}: mutant[{i}] has no valid id")
            mlabel = f"{label}: mutant[{i}]"
        expect_fail = m.get("expect_fail")
        if not isinstance(expect_fail, list) or not expect_fail or \
                not all(_nonempty_str(x) for x in expect_fail):
            problems.append(f"{mlabel} declares no valid expect_fail")
        elif len(set(expect_fail)) != len(expect_fail):
            problems.append(f"{mlabel} expect_fail has duplicate entries")
        replace = m.get("replace")
        pairs = []
        if not isinstance(replace, list) or not replace:
            problems.append(f"{mlabel} replace must be a non-empty list of pairs")
        else:
            for j, pair in enumerate(replace):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or \
                        not _nonempty_str(pair[0]) or not isinstance(pair[1], str):
                    problems.append(
                        f"{mlabel} replace[{j}] is not a [old, new] string pair")
                else:
                    pairs.append(pair)
        if not _nonempty_str(m.get("file")):
            problems.append(f"{mlabel} has no valid target file")
            continue
        if task_dir is None or golden_name is None:
            continue  # already reported; cannot resolve the target
        f = task_dir / golden_name / m["file"]
        if not f.is_file():
            problems.append(f"{mlabel} target file missing: {m['file']}")
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            problems.append(f"{mlabel} target file unreadable: {e}")
            continue
        for old, _new in pairs:
            c = text.count(old)
            if c != 1:
                problems.append(
                    f"{mlabel} patch target matched {c} times (want 1)")
    problems += _duplicate_problems(label, mutant_ids, "mutant")
    return problems


def validate(tasks):
    """Collect manifest problems; malformed shapes are problems, not raises."""
    problems = []
    kinds = {"app": 0, "feature": 0, "fix": 0}
    if not isinstance(tasks, list):
        return [f"tasks must be a list, got {type(tasks).__name__}"], kinds
    if len(tasks) != 12:
        problems.append(f"expected 12 tasks, found {len(tasks)}")
    task_ids = []
    for i, t in enumerate(tasks):
        if not isinstance(t, dict):
            problems.append(f"task[{i}] is not an object")
            continue
        if _nonempty_str(t.get("id")):
            task_ids.append(t["id"])
            label = t["id"]
        else:
            problems.append(f"task[{i}] has no valid id")
            label = f"task[{i}]"
        if t.get("kind") in kinds:
            kinds[t["kind"]] += 1
        else:
            problems.append(f"{label}: unknown or missing kind {t.get('kind')!r}")
        prompt = t.get("prompt")
        if not isinstance(prompt, str) or len(prompt) < 80:
            problems.append(f"{label}: prompt is missing or too short")
        raw_dir = t.get("_dir")
        if isinstance(raw_dir, (str, os.PathLike)) and str(raw_dir):
            task_dir = Path(raw_dir)
        else:
            problems.append(f"{label}: missing task directory (_dir)")
            task_dir = None
        golden_name = t.get("golden", "golden")
        if not _nonempty_str(golden_name):
            problems.append(f"{label}: golden must be a non-empty string")
            golden_name = None
        grader = t.get("grader")
        if not isinstance(grader, dict):
            problems.append(f"{label}: grader must be an object")
            grader = {}
        gtype = grader.get("type")
        if gtype == "node-test":
            if not _nonempty_str(grader.get("test")):
                problems.append(f"{label}: grader test path missing or invalid")
            elif task_dir is not None and \
                    not (task_dir / grader["test"]).is_file():
                problems.append(f"{label}: grade test missing: {grader['test']}")
            problems += _check_problems(label, t, required=True)
            if not _nonempty_str(t.get("fixture")):
                problems.append(f"{label}: fixture missing or invalid")
            else:
                fixture = EVAL_DIR / t["fixture"]
                if not (fixture / "src" / "habits.js").is_file():
                    problems.append(f"{label}: fixture src/habits.js missing")
                if not (fixture / "tests").is_dir():
                    problems.append(f"{label}: fixture tests/ missing")
            if task_dir is not None and golden_name is not None and \
                    not (task_dir / golden_name / "src" / "habits.js").is_file():
                problems.append(f"{label}: golden src/habits.js missing")
        elif gtype == "node-run":
            if not _nonempty_str(grader.get("script")):
                problems.append(f"{label}: grader script path missing or invalid")
            elif task_dir is not None and \
                    not (task_dir / grader["script"]).is_file():
                problems.append(f"{label}: grade script missing: {grader['script']}")
            problems += _check_problems(label, t, required=False)
            if task_dir is not None and golden_name is not None and \
                    not (task_dir / golden_name / "index.html").is_file():
                problems.append(f"{label}: golden index.html missing")
        elif grader:
            problems.append(f"{label}: unknown grader type {gtype!r}")
        problems += _mutant_problems(label, t, task_dir, golden_name)
    problems += _duplicate_problems("manifest", task_ids, "task")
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
    """Read result rows; malformed lines/files are problems, not raises.

    Returns (rows, problems). Parsed non-object lines are kept in rows so the
    judging helpers can flag them with the exact task-set mismatch.
    """
    rows = []
    problems = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return [], [f"results file missing: {Path(path).name}"]
    except (OSError, UnicodeDecodeError) as e:
        return [], [f"results file unreadable: {e}"]
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            problems.append(f"malformed JSON on line {n}: {e.msg}")
    return rows, problems


# --------------------------------------------------------------------------
# result-row judging: exact expected task-id set, fail closed on malformed
# --------------------------------------------------------------------------
def _valid_pass_rate(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value) and 0.0 <= value <= 1.0


def _row_set_problems(rows, expected_ids):
    problems = []
    seen = []
    if not isinstance(rows, list):
        return [f"rows must be a list, got {type(rows).__name__}"], seen
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            problems.append(f"row {i} is not an object")
        elif not _nonempty_str(r.get("task_id")):
            problems.append(f"row {i} has no valid task_id")
        else:
            seen.append(r["task_id"])
    problems += _duplicate_problems("rows", seen, "task")
    missing = sorted(set(expected_ids) - set(seen))
    extra = sorted(set(seen) - set(expected_ids))
    if missing:
        problems.append(f"missing rows for tasks: {', '.join(missing)}")
    if extra:
        problems.append(f"unexpected rows for tasks: {', '.join(extra)}")
    return problems, seen


def _pass_rates(rows):
    rates = {}
    if isinstance(rows, list):
        for r in rows:
            if isinstance(r, dict) and _nonempty_str(r.get("task_id")) \
                    and _valid_pass_rate(r.get("pass_rate")) \
                    and r["task_id"] not in rates:
                rates[r["task_id"]] = r["pass_rate"]
    return rates


def _errors_problem(label, r):
    errors = r.get("errors")
    if not isinstance(errors, list):
        return f"{label}: errors field missing or not a list"
    if errors:
        return f"{label}: grader errors present: {errors!r}"[:500]
    return None


def judge_oracle(rows, expected_ids, rc=0, read_problems=()):
    problems = list(read_problems)
    set_problems, _seen = _row_set_problems(rows, expected_ids)
    problems += set_problems
    if rc != 0:
        problems.append(f"run_eval exited {rc}")
    bad = []
    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict) or not _nonempty_str(r.get("task_id")):
                continue
            tid = r["task_id"]
            reasons = []
            if r.get("pass") is not True:
                reasons.append(f"pass is {r.get('pass')!r}, want true")
            if not _valid_pass_rate(r.get("pass_rate")) or r["pass_rate"] != 1.0:
                reasons.append(f"pass_rate is {r.get('pass_rate')!r}, want 1.0")
            err = _errors_problem(tid, r)
            if err:
                reasons.append(err)
            failing = r.get("failing_checks")
            if not isinstance(failing, list):
                reasons.append("failing_checks missing or not a list")
            elif failing:
                reasons.append(f"failing_checks not empty: {failing!r}"[:500])
            if reasons:
                bad.append(tid)
                problems.append(f"{tid}: " + "; ".join(reasons))
    return {"ok": not problems, "rows": len(rows) if isinstance(rows, list) else 0,
            "expected_tasks": list(expected_ids), "tasks_failed": bad,
            "pass_rates": _pass_rates(rows), "problems": problems, "rc": rc}


def judge_noop(rows, expected_ids, rc=0, read_problems=()):
    problems = list(read_problems)
    set_problems, _seen = _row_set_problems(rows, expected_ids)
    problems += set_problems
    if rc != 0:
        problems.append(f"run_eval exited {rc}")
    passed = []
    no_fail = []
    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict) or not _nonempty_str(r.get("task_id")):
                continue
            tid = r["task_id"]
            if r.get("pass") is True:
                passed.append(tid)
            elif r.get("pass") is not False:
                problems.append(f"{tid}: pass is {r.get('pass')!r}, want false")
            if not _valid_pass_rate(r.get("pass_rate")):
                problems.append(f"{tid}: pass_rate is {r.get('pass_rate')!r}, invalid")
            err = _errors_problem(tid, r)
            if err:
                problems.append(err)
            failing = r.get("failing_checks")
            if not isinstance(failing, list) or not failing or \
                    not all(_nonempty_str(x) for x in failing):
                no_fail.append(tid)
    return {"ok": not problems and not passed and not no_fail,
            "rows": len(rows) if isinstance(rows, list) else 0,
            "expected_tasks": list(expected_ids), "tasks_passed": passed,
            "pass_rates": _pass_rates(rows),
            "tasks_without_any_failing_check": no_fail,
            "problems": problems, "rc": rc}


def judge_mutant(rows, task_id, expect_fail, rc=0, read_problems=()):
    problems = list(read_problems)
    set_problems, _seen = _row_set_problems(rows, [task_id])
    problems += set_problems
    if rc != 0:
        problems.append(f"run_eval exited {rc}")
    expected = set(expect_fail) if isinstance(expect_fail, (list, tuple, set)) else set()
    row = None
    if isinstance(rows, list):
        matches = [r for r in rows if isinstance(r, dict)
                   and r.get("task_id") == task_id]
        if len(matches) == 1:
            row = matches[0]
    failing = set()
    missing = sorted(expected)
    if row is None:
        if not problems:
            problems.append(f"no row produced for task {task_id}")
    else:
        if row.get("pass") is not False:
            problems.append(f"{task_id}: mutant pass is {row.get('pass')!r}, want false")
        err = _errors_problem(task_id, row)
        if err:
            problems.append(err)
        raw_failing = row.get("failing_checks")
        if not isinstance(raw_failing, list) or \
                not all(_nonempty_str(x) for x in raw_failing):
            problems.append(f"{task_id}: failing_checks missing or malformed")
        else:
            failing = set(raw_failing)
            missing = sorted(expected - failing)
    return {"ok": not problems and not missing,
            "rows": len(rows) if isinstance(rows, list) else 0,
            "pass": row.get("pass") if row else None,
            "expected_fail": sorted(expected), "missing_fail": missing,
            "failing_checks": sorted(failing),
            "errors": row.get("errors") if row else None,
            "problems": problems, "rc": rc}


def write_report(path, report):
    """Atomically write the JSON report, refusing to follow a symlink.

    The temp file lives in the report's directory and is os.replace()d over
    the target; replace never follows a symlink at the target, and an
    existing symlink target is refused outright so a planted link cannot
    redirect the evidence file. Parent directories are created.
    """
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"refusing to write report through symlink: {p}")
    if p.exists() and not p.is_file():
        raise ValueError(f"report path exists and is not a file: {p}")
    parent = p.parent if str(p.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(parent), prefix=p.name + ".",
                                    suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(report, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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
            decision = data.get("decision") if isinstance(data, dict) else None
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



def _emit_report(path, report):
    """Write the report; a report that cannot be written is a failure."""
    try:
        write_report(path, report)
    except (OSError, ValueError) as e:
        print(f"[report ] FAIL cannot write report: {e}", file=sys.stderr)
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Integrity controls for the vibe-coding eval harness")
    ap.add_argument("--report", default=str(EVAL_DIR / "selftest_report.json"))
    ap.add_argument("--skip-mutants", action="store_true")
    ap.add_argument("--skip-app-arms", action="store_true", help="skip browser-backed oracle/noop/mutant runs for app tasks")
    args = ap.parse_args()

    skipped = []
    if args.skip_mutants:
        skipped.append("mutants")
    if args.skip_app_arms:
        skipped.append("app_arms")
    report = {"ts": utc_now(), "suite_version": "1.0.0", "sections": {},
              "skipped": skipped, "partial": bool(skipped), "all_ok": False}
    # ok of the controls that actually ran; all_ok additionally requires a
    # full (unskipped) run.
    ran_ok = True

    # 1. validation ---------------------------------------------------------
    tasks = []
    problems = []
    kinds = {"app": 0, "feature": 0, "fix": 0}
    try:
        tasks = load_tasks(None)
    except (Exception, SystemExit) as e:
        problems = [f"load_tasks failed: {e}"]
    if not problems:
        try:
            problems, kinds = validate(tasks)
        except Exception as e:  # validate() should not raise; fail closed
            problems = [f"validate failed: {type(e).__name__}: {e}"]
    sha = None
    if tasks and not problems:
        try:
            sha = suite_hash(tasks)
        except Exception as e:
            problems = [f"suite_hash failed: {type(e).__name__}: {e}"]
    elif tasks:
        try:
            sha = suite_hash(tasks)
        except Exception:
            sha = None
    report["sections"]["validation"] = {
        "ok": not problems, "kinds": kinds, "problems": problems,
        "suite_sha256": sha,
        "tasks": [t.get("id") if isinstance(t, dict) else None
                  for t in tasks] if isinstance(tasks, list) else [],
    }
    print(f"[validate] {'OK' if not problems else 'FAIL'} ({kinds})")
    for p in problems:
        print(f"    - {p}")
    if problems:
        _emit_report(args.report, report)
        return 1

    expected_tasks = [t for t in tasks
                      if not (args.skip_app_arms and t["kind"] == "app")]
    expected_ids = [t["id"] for t in expected_tasks]
    skipped_task_ids = [t["id"] for t in tasks if t["id"] not in expected_ids]
    run_args = []
    if args.skip_app_arms:
        for tid in expected_ids:
            run_args += ["--task", tid]

    tmp = Path(tempfile.mkdtemp(prefix="vibe-selftest-"))
    try:
        # 2. oracle control -------------------------------------------------
        oracle_out = tmp / "oracle.jsonl"
        rc, out, err = run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--builder", "control:oracle",
                            "--label", "selftest-oracle", "--out", str(oracle_out), "--json", *run_args])
        rows, read_problems = read_rows(oracle_out)
        oracle = judge_oracle(rows, expected_ids, rc=rc, read_problems=read_problems)
        if args.skip_app_arms:
            oracle["partial"] = True
            oracle["skipped_tasks"] = skipped_task_ids
        report["sections"]["oracle"] = oracle
        print(f"[oracle ] {'OK' if oracle['ok'] else 'FAIL'} {oracle['rows']} tasks, failed={oracle['tasks_failed']}")
        for p in oracle["problems"]:
            print(f"    - {p}")
        if not oracle["ok"]:
            print("    stderr tail:", (err or "")[-800:])
        ran_ok &= oracle["ok"]

        # 3. noop control ---------------------------------------------------
        noop_out = tmp / "noop.jsonl"
        rc, out, err = run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--builder", "control:noop",
                            "--label", "selftest-noop", "--out", str(noop_out), "--json", *run_args])
        rows, read_problems = read_rows(noop_out)
        noop = judge_noop(rows, expected_ids, rc=rc, read_problems=read_problems)
        if args.skip_app_arms:
            noop["partial"] = True
            noop["skipped_tasks"] = skipped_task_ids
        report["sections"]["noop"] = noop
        print(f"[noop   ] {'OK' if noop['ok'] else 'FAIL'} {noop['rows']} tasks, passed={noop['tasks_passed']}, no-failing-check={noop['tasks_without_any_failing_check']}")
        for p in noop["problems"]:
            print(f"    - {p}")
        if not noop["ok"]:
            print("    stderr tail:", (err or "")[-800:])
        ran_ok &= noop["ok"]

        # 4. mutant controls ------------------------------------------------
        if args.skip_mutants:
            report["sections"]["mutants"] = {
                "ok": False, "skipped": True, "cases": [],
                "problems": ["mutant controls skipped (--skip-mutants); "
                             "this is not a full proof"],
            }
            print("[mutant ] SKIPPED (--skip-mutants)")
        else:
            mutants_report = []
            case_no = 0
            for t in expected_tasks:
                for m in t.get("selftest", {}).get("mutants", []):
                    case_no += 1
                    m_out = tmp / f"mutant-{case_no}.jsonl"
                    rc, out, err = run([sys.executable, str(EVAL_DIR / "run_eval.py"), "--builder", "control:mutant",
                                        "--mutant-id", m["id"], "--task", t["id"], "--label",
                                        f"selftest-mutant-{t['id']}-{m['id']}", "--out", str(m_out), "--json"])
                    rows, read_problems = read_rows(m_out)
                    case = judge_mutant(rows, t["id"], m.get("expect_fail"),
                                        rc=rc, read_problems=read_problems)
                    case = {"task": t["id"], "mutant": m["id"], **case}
                    if not rows and err:
                        case["detail"] = "no row produced: " + err[-300:]
                    mutants_report.append(case)
                    print(f"[mutant ] {'OK' if case['ok'] else 'FAIL'} {t['id']}:{m['id']} expected_fail_missing={case['missing_fail']}")
                    for p in case["problems"]:
                        print(f"    - {p}")
            mutants_section = {
                "ok": bool(mutants_report) and all(x["ok"] for x in mutants_report),
                "cases": mutants_report,
                "problems": [] if mutants_report else ["no mutant controls ran"],
            }
            if args.skip_app_arms:
                mutants_section["partial"] = True
                mutants_section["skipped_tasks"] = skipped_task_ids
            report["sections"]["mutants"] = mutants_section
            ran_ok &= mutants_section["ok"]

        # 5. decision gate --------------------------------------------------
        gate_problems = []
        try:
            gate = gate_tests(tmp)
        except Exception as e:
            gate = []
            gate_problems = [f"gate tests failed to run: {type(e).__name__}: {e}"]
        if not gate and not gate_problems:
            gate_problems = ["no gate cases ran"]
        gate_ok = bool(gate) and all(c["ok"] for c in gate)
        report["sections"]["gate"] = {"ok": gate_ok, "cases": gate,
                                      "problems": gate_problems}
        print(f"[gate   ] {'OK' if gate_ok else 'FAIL'} {sum(1 for c in gate if c['ok'])}/{len(gate)} cases")
        for c in gate:
            if not c["ok"]:
                print(f"    - {c['name']}: got {c['decision']} rc={c['rc']} want {c['want_decision']} rc={c['want_rc']}")
        for p in gate_problems:
            print(f"    - {p}")
        ran_ok &= gate_ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    report["sections_run_ok"] = bool(ran_ok)
    report["all_ok"] = bool(ran_ok and not skipped)
    if not _emit_report(args.report, report):
        return 1
    if report["all_ok"]:
        print(f"\nselftest PASSED -> {args.report}")
    elif ran_ok and skipped:
        print(f"\nselftest PARTIAL (skipped: {', '.join(skipped)}; "
              f"not a full proof) -> {args.report}")
    else:
        print(f"\nselftest FAILED -> {args.report}")
    return 0 if ran_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
