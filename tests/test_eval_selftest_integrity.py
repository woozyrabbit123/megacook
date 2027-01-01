"""Integrity-of-the-integrity-control tests for eval/selftest.py.

selftest.py is the proof that the eval harness can pass and can fail, so its
own judging must fail closed: duplicate task/mutant/check ids, duplicate or
missing result rows, malformed tasks/rows, and skipped controls must never
produce an indistinguishable-from-full-proof ``all_ok: true`` report, and
malformed input must produce a report instead of a traceback.

Everything here is stubbed/offline: no run_eval/compare subprocesses except
the tiny ``run()`` timeout/output probes.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_selftest():
    spec = importlib.util.spec_from_file_location(
        "eval_selftest_under_test", REPO / "eval" / "selftest.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load_selftest()

PROMPT = "x" * 120


def _task(tmp_path, tid, kind, *, checks=None, mutants=None, regression=None):
    """A minimal shape-valid node-run task rooted at tmp_path/<tid>."""
    d = tmp_path / tid
    (d / "grade").mkdir(parents=True, exist_ok=True)
    (d / "grade" / "run.mjs").write_text("// grader\n", encoding="utf-8")
    (d / "golden").mkdir(parents=True, exist_ok=True)
    (d / "golden" / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (d / "golden" / "src").mkdir(parents=True, exist_ok=True)
    (d / "golden" / "src" / "habits.js").write_text("export {};\n", encoding="utf-8")
    t = {
        "id": tid,
        "kind": kind,
        "title": tid,
        "prompt": PROMPT,
        "grader": {"type": "node-run", "script": "grade/run.mjs"},
        "golden": "golden",
        "_dir": d,
        "selftest": {"mutants": mutants or []},
    }
    if checks is not None:
        t["checks"] = checks
    if regression is not None:
        t["regression"] = regression
    return t


def _twelve(tmp_path, ids=None):
    kinds = ["app"] * 4 + ["feature"] * 4 + ["fix"] * 4
    ids = ids or [f"t{i:02d}" for i in range(12)]
    # Distinct dirs even when ids repeat, so only the id duplication is wrong.
    tasks = []
    for i, (tid, kind) in enumerate(zip(ids, kinds)):
        t = _task(tmp_path / f"slot{i}", tid, kind)
        tasks.append(t)
    return tasks


# ---------------------------------------------------------------------------
# validate(): duplicates and malformed shapes
# ---------------------------------------------------------------------------

def test_validate_real_suite_is_clean():
    tasks = st.load_tasks(None)
    problems, kinds = st.validate(tasks)
    assert problems == []
    assert kinds == {"app": 4, "feature": 4, "fix": 4}


def test_validate_flags_duplicate_task_ids(tmp_path):
    ids = ["dup"] * 4 + [f"t{i:02d}" for i in range(4, 12)]
    problems, _kinds = st.validate(_twelve(tmp_path, ids))
    assert any("duplicate" in p and "dup" in p for p in problems), problems


def test_validate_flags_duplicate_mutant_ids(tmp_path):
    mutant = {"id": "m1", "file": "index.html",
              "replace": [["<html>", "<html><!--x-->"]], "expect_fail": ["c1"]}
    t = _task(tmp_path, "t00", "app", mutants=[dict(mutant), dict(mutant)])
    problems, _ = st.validate([t])
    assert any("duplicate" in p and "mutant" in p and "m1" in p for p in problems), problems


def test_validate_flags_duplicate_check_ids(tmp_path):
    checks = [{"id": "c1", "tests": ["a"]}, {"id": "c1", "tests": ["b"]}]
    t = _task(tmp_path, "t00", "app", checks=checks,
              regression={"id": "c1", "tests_prefix": ["base:"]})
    problems, _ = st.validate([t])
    assert any("duplicate" in p and "check" in p and "c1" in p for p in problems), problems


@pytest.mark.parametrize("tasks", [
    [{"id": "a"}],                                   # missing kind/prompt/grader/_dir
    ["not-a-dict", None, 42],
    [{"id": 7, "kind": "app", "prompt": PROMPT, "grader": {"type": "node-run", "script": "x"}}],
    [{"id": "a", "kind": "weird", "prompt": 123, "grader": "nope", "_dir": "/tmp"}],
    [{"id": "a", "kind": "app", "prompt": PROMPT, "grader": {"type": "node-run"},
      "_dir": "/tmp", "selftest": {"mutants": "nope"}}],
    [{"id": "a", "kind": "app", "prompt": PROMPT,
      "grader": {"type": "node-test", "test": 5}, "_dir": "/tmp",
      "checks": [{"tests": []}, "junk"], "regression": "junk",
      "selftest": {"mutants": [{"id": "m"}, {"file": "f", "replace": "junk",
                                "expect_fail": "c1"}, "junk"]}}],
    None,
    {"id": "a"},
    "tasks",
])
def test_validate_malformed_never_raises(tasks):
    problems, kinds = st.validate(tasks)
    assert problems, "malformed input must be reported, not silently ok"
    assert set(kinds) == {"app", "feature", "fix"}


# ---------------------------------------------------------------------------
# main() with stubbed arms
# ---------------------------------------------------------------------------

def _fake_tasks():
    kinds = ["app"] * 4 + ["feature"] * 4 + ["fix"] * 4
    return [
        {"id": f"t{i:02d}", "kind": kind,
         "selftest": {"mutants": [{"id": "m1", "expect_fail": ["c1"]}]}}
        for i, kind in enumerate(kinds)
    ]


def _row(tid, *, passed, pass_rate, failing=(), errors=()):
    return {"task_id": tid, "pass": passed, "pass_rate": pass_rate,
            "failing_checks": list(failing), "errors": list(errors)}


class _Stub:
    """Stub run(): writes rows for the requested label/tasks to --out."""

    def __init__(self, tasks, overrides=None):
        self.tasks = tasks
        self.overrides = overrides or {}   # label-prefix -> rows | raw text
        self.out_parents = []

    def __call__(self, cmd, timeout=1800):
        cmd = [str(c) for c in cmd]
        label = cmd[cmd.index("--label") + 1]
        out = Path(cmd[cmd.index("--out") + 1])
        self.out_parents.append(out.parent)
        selected = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--task"]
        ids = selected or [t["id"] for t in self.tasks]
        for prefix, payload in self.overrides.items():
            if label.startswith(prefix):
                if isinstance(payload, str):
                    out.write_text(payload, encoding="utf-8")
                else:
                    rows = payload(ids) if callable(payload) else payload
                    out.write_text("".join(json.dumps(r) + "\n" for r in rows),
                                   encoding="utf-8")
                return 0, "", ""
        if "oracle" in label:
            rows = [_row(t, passed=True, pass_rate=1.0) for t in ids]
        elif "noop" in label:
            rows = [_row(t, passed=False, pass_rate=0.5, failing=["c1"]) for t in ids]
        else:  # mutant: exactly the one selected task, failing c1
            rows = [_row(t, passed=False, pass_rate=0.5, failing=["c1"]) for t in ids]
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return 0, "", ""


def _run_main(monkeypatch, tmp_path, *, overrides=None, argv=(), tasks=None,
              report_name="report.json", load_error=None):
    tasks = _fake_tasks() if tasks is None else tasks
    stub = _Stub(tasks, overrides)
    if load_error is not None:
        def boom(_selected):
            raise load_error
        monkeypatch.setattr(st, "load_tasks", boom)
    else:
        monkeypatch.setattr(st, "load_tasks", lambda _selected: tasks)
    monkeypatch.setattr(st, "validate",
                        lambda _t: ([], {"app": 4, "feature": 4, "fix": 4}))
    monkeypatch.setattr(st, "suite_hash", lambda _t: "sha-test")
    monkeypatch.setattr(st, "run", stub)
    monkeypatch.setattr(st, "gate_tests",
                        lambda _tmp: [{"name": "x", "ok": True, "decision": "KEEP",
                                       "rc": 0, "want_decision": "KEEP", "want_rc": 0}])
    report_path = tmp_path / report_name
    monkeypatch.setattr(sys, "argv",
                        ["selftest.py", "--report", str(report_path), *argv])
    rc = st.main()
    report = json.loads(report_path.read_text(encoding="utf-8")) \
        if report_path.is_file() and not report_path.is_symlink() else None
    return rc, report, report_path, stub


def test_main_full_stubbed_run_passes(monkeypatch, tmp_path):
    rc, report, _p, stub = _run_main(monkeypatch, tmp_path)
    assert rc == 0
    assert report["all_ok"] is True
    assert report.get("partial") is False
    assert report.get("skipped") == []
    # temp dir cleaned up
    assert stub.out_parents and all(not p.exists() for p in stub.out_parents)


def test_main_skip_mutants_is_not_a_full_pass(monkeypatch, tmp_path):
    rc, report, _p, _s = _run_main(monkeypatch, tmp_path, argv=["--skip-mutants"])
    assert report["all_ok"] is False
    assert report.get("partial") is True
    assert "mutants" in report.get("skipped", [])
    assert report["sections"]["mutants"].get("skipped") is True
    assert report["sections"]["mutants"]["ok"] is False


def test_main_skip_app_arms_is_not_a_full_pass(monkeypatch, tmp_path):
    rc, report, _p, _s = _run_main(monkeypatch, tmp_path, argv=["--skip-app-arms"])
    assert report["all_ok"] is False
    assert report.get("partial") is True
    assert "app_arms" in report.get("skipped", [])
    assert report["sections"]["oracle"]["rows"] == 8


def test_main_oracle_duplicate_plus_missing_row_fails(monkeypatch, tmp_path):
    def dup_rows(ids):
        rows = [_row(t, passed=True, pass_rate=1.0) for t in ids]
        rows[-1] = _row(ids[0], passed=True, pass_rate=1.0)  # dup t00, t11 missing
        return rows
    rc, report, _p, _s = _run_main(
        monkeypatch, tmp_path, overrides={"selftest-oracle": dup_rows})
    assert rc != 0
    assert report["all_ok"] is False
    oracle = report["sections"]["oracle"]
    assert oracle["ok"] is False
    problems = " ".join(oracle.get("problems", []))
    assert "duplicate" in problems and "t11" in problems, oracle


def test_main_noop_duplicate_plus_missing_row_fails(monkeypatch, tmp_path):
    def dup_rows(ids):
        rows = [_row(t, passed=False, pass_rate=0.5, failing=["c1"]) for t in ids]
        rows[-1] = _row(ids[0], passed=False, pass_rate=0.5, failing=["c1"])
        return rows
    rc, report, _p, _s = _run_main(
        monkeypatch, tmp_path, overrides={"selftest-noop": dup_rows})
    assert rc != 0
    assert report["sections"]["noop"]["ok"] is False
    assert report["sections"]["noop"].get("problems")


def test_main_mutant_wrong_task_and_extra_row_fails(monkeypatch, tmp_path):
    def wrong(ids):
        return [_row("someone-else", passed=False, pass_rate=0.5, failing=["c1"]),
                _row(ids[0], passed=False, pass_rate=0.5, failing=["c1"])]
    rc, report, _p, _s = _run_main(
        monkeypatch, tmp_path, overrides={"selftest-mutant": wrong})
    assert rc != 0
    assert report["sections"]["mutants"]["ok"] is False
    assert all(not c["ok"] for c in report["sections"]["mutants"]["cases"])


def test_main_malformed_jsonl_row_is_section_failure_not_traceback(monkeypatch, tmp_path):
    rc, report, _p, _s = _run_main(
        monkeypatch, tmp_path,
        overrides={"selftest-oracle": '{"task_id": "t00", broken\n'})
    assert rc != 0
    assert report is not None
    assert report["sections"]["oracle"]["ok"] is False
    assert report["sections"]["oracle"].get("problems")


def test_main_malformed_row_fields_are_section_failure(monkeypatch, tmp_path):
    def bad(ids):
        rows = [_row(t, passed=True, pass_rate=1.0) for t in ids]
        rows[3] = {"task_id": ids[3]}  # no pass/pass_rate/errors
        rows[4] = "not-a-dict"
        return rows
    rc, report, _p, _s = _run_main(
        monkeypatch, tmp_path, overrides={"selftest-oracle": bad})
    assert rc != 0
    assert report["sections"]["oracle"]["ok"] is False
    assert report["sections"]["oracle"].get("problems")


def test_main_load_tasks_failure_still_writes_report(monkeypatch, tmp_path):
    rc, report, _p, _s = _run_main(
        monkeypatch, tmp_path, load_error=SystemExit("duplicate task id t00"))
    assert rc != 0
    assert report is not None
    assert report["all_ok"] is False
    assert report["sections"]["validation"]["ok"] is False
    assert any("duplicate" in p
               for p in report["sections"]["validation"]["problems"])


def test_main_report_refuses_symlink_target(monkeypatch, tmp_path):
    victim = tmp_path / "victim.json"
    victim.write_text("ORIGINAL", encoding="utf-8")
    (tmp_path / "report.json").symlink_to(victim)
    rc, _report, _p, _s = _run_main(monkeypatch, tmp_path)
    assert rc != 0
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


def test_main_report_creates_parent_and_leaves_no_temp(monkeypatch, tmp_path):
    rc, report, report_path, _s = _run_main(
        monkeypatch, tmp_path, report_name="nested/deeper/report.json")
    assert rc == 0
    assert report["all_ok"] is True
    assert [p.name for p in report_path.parent.iterdir()] == ["report.json"]


# ---------------------------------------------------------------------------
# run(): timeout and bounded output
# ---------------------------------------------------------------------------

def test_run_timeout_is_reported_not_raised():
    rc, out, err = st.run(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)
    assert rc != 0
    assert "timed out" in (err + out).lower() or "timeout" in (err + out).lower()


def test_run_output_is_bounded():
    rc, out, err = st.run(
        [sys.executable, "-c",
         "import sys; sys.stdout.write('x' * 5000000); sys.stderr.write('y' * 5000000)"],
        timeout=60)
    assert rc == 0
    assert len(out) <= 300000
    assert len(err) <= 300000
