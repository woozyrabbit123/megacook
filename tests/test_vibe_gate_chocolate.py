"""Vibe acceptance gate: fail-closed re-verification of a saved build.

Distinct from a status report: the gate re-checks build-report.json +
build-state.json against the *current* spec/DAG and returns a pass/fail
verdict with reasons, so a stale, tampered or internally inconsistent
"passed" report cannot be promoted.
"""
from __future__ import annotations

import json
import os

import pytest

from megacook.vibe.build import VibeBuildError, acceptance_gate, require_acceptance_gate
from megacook.vibe.dag import parallel_waves, render_dag_md
from megacook.vibe.spec import render_spec_md

BASE = "a" * 40
TIP = "b" * 40


def make_plan(tmp_path):
    tasks = [
        {"id": "T-1", "title": "One", "files": ["a.txt"], "depends_on": [],
         "test": "tests/test_app.py::test_1", "acceptance": ["AC-1"], "hard": False},
        {"id": "T-2", "title": "Two", "files": ["b.txt"], "depends_on": ["T-1"],
         "test": "tests/test_app.py::test_2", "acceptance": ["AC-2"], "hard": False},
    ]
    spec = {
        "title": "Widget", "summary": "A widget.", "goals": ["Build it"],
        "non_goals": [], "requirements": ["It works"], "stack": "python",
        "approach": "Small files.", "plan_steps": ["Build each task"],
        "implementation": {"conventions": [], "files": [
            {"path": "a.txt", "purpose": "a"}, {"path": "b.txt", "purpose": "b"}]},
        "converge": ["All checks pass"],
        "acceptance": [
            {"id": "AC-1", "statement": "T-1 is done.",
             "tests": ["tests/test_app.py::test_1"]},
            {"id": "AC-2", "statement": "T-2 is done.",
             "tests": ["tests/test_app.py::test_2"]},
        ],
    }
    waves = parallel_waves(tasks)
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "02-spec.json").write_text(json.dumps(spec, indent=2))
    (plan / "dag.json").write_text(json.dumps({"tasks": tasks, "waves": waves}, indent=2))
    (plan / "spec.md").write_text(render_spec_md(spec, tasks, waves))
    (plan / "dag.md").write_text(render_dag_md(tasks, waves))
    return plan


def good_report():
    return {
        "plan_dir": "/x/plan", "repo": "/x/repo", "branch": "vibe-build/plan-1234abcd",
        "base_commit": BASE, "integration_commit": TIP, "status": "passed",
        "waves": [["T-1"], ["T-2"]],
        "tasks": {"T-1": {"status": "completed", "attempts": 1},
                  "T-2": {"status": "completed", "attempts": 1}},
        "acceptance": {
            "AC-1": {"statement": "T-1 is done.", "ok": True,
                     "tests": {"tests/test_app.py::test_1":
                               {"ok": True, "rc": 0, "output_tail": "1 passed"}}},
            "AC-2": {"statement": "T-2 is done.", "ok": True,
                     "tests": {"tests/test_app.py::test_2":
                               {"ok": True, "rc": 0, "output_tail": "1 passed"}}},
        },
        "recovered_interrupted": [], "finished_at": "2027-01-01T00:00:00+00:00",
    }


def good_state():
    return {"plan_dir": "/x/plan", "repo": "/x/repo",
            "branch": "vibe-build/plan-1234abcd", "base_commit": BASE,
            "status": "passed",
            "tasks": {"T-1": {"status": "completed", "attempts": 1},
                      "T-2": {"status": "completed", "attempts": 1}},
            "updated_at": "2027-01-01T00:00:00+00:00"}


def write(plan, report="good", state="good"):
    if report == "good":
        (plan / "build-report.json").write_text(json.dumps(good_report()))
    elif report is not None:
        (plan / "build-report.json").write_text(
            report if isinstance(report, str) else json.dumps(report))
    if state == "good":
        (plan / "build-state.json").write_text(json.dumps(good_state()))
    elif state is not None:
        (plan / "build-state.json").write_text(
            state if isinstance(state, str) else json.dumps(state))


def test_gate_passes_consistent_passed_build(tmp_path):
    plan = make_plan(tmp_path)
    write(plan)
    gate = acceptance_gate(plan)
    assert gate["ok"] is True and gate["verdict"] == "pass" and gate["reasons"] == []
    assert gate["checks"] == {"total": 2, "passed": 2, "failed": []}
    assert gate["tasks"] == {"total": 2, "completed": 2, "incomplete": []}
    assert gate["branch"] == "vibe-build/plan-1234abcd"
    assert gate["integration_commit"] == TIP
    assert require_acceptance_gate(plan)["ok"] is True


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r.update(status="failed"), "status"),
    (lambda r: r["acceptance"]["AC-1"].update(ok=False), "AC-1"),
    (lambda r: r["acceptance"]["AC-1"]["tests"]
     ["tests/test_app.py::test_1"].update(ok=False, rc=1), "AC-1"),
    # ok=True but non-zero rc is an inconsistency, not a pass.
    (lambda r: r["acceptance"]["AC-2"]["tests"]
     ["tests/test_app.py::test_2"].update(rc=1), "AC-2"),
    # Truthy is not True.
    (lambda r: r["acceptance"]["AC-1"].update(ok="yes"), "AC-1"),
    (lambda r: r["acceptance"].pop("AC-2"), "AC-2"),
    (lambda r: r["acceptance"].update({"AC-9": {"statement": "x", "ok": True,
                                                "tests": {}}}), "AC-9"),
    (lambda r: r["acceptance"]["AC-1"].update(statement="tampered"), "AC-1"),
    (lambda r: r["acceptance"]["AC-1"].update(tests={}), "AC-1"),
    (lambda r: r["acceptance"]["AC-1"]["tests"].update(
        {"tests/test_evil.py::test_x": {"ok": True, "rc": 0}}), "AC-1"),
    (lambda r: r["tasks"]["T-2"].update(status="blocked"), "T-2"),
    (lambda r: r["tasks"].pop("T-1"), "T-1"),
    (lambda r: r["tasks"].update({"T-9": {"status": "completed"}}), "T-9"),
    (lambda r: r.update(branch="main"), "branch"),
    (lambda r: r.update(integration_commit="not-a-sha"), "integration_commit"),
    (lambda r: r.update(base_commit=None), "base_commit"),
    (lambda r: r.update(finished_at="whenever"), "finished_at"),
])
def test_gate_fails_closed_on_inconsistent_report(tmp_path, mutate, needle):
    plan = make_plan(tmp_path)
    report = good_report()
    mutate(report)
    write(plan, report=report)
    gate = acceptance_gate(plan)
    assert gate["ok"] is False and gate["verdict"] == "fail"
    assert any(needle in reason for reason in gate["reasons"]), gate["reasons"]
    with pytest.raises(VibeBuildError):
        require_acceptance_gate(plan)


@pytest.mark.parametrize("state,needle", [
    (None, "build-state.json"),
    ("{not json", "build-state.json"),
    ({**good_state(), "status": "running"}, "build-state.json"),
    ({**good_state(), "branch": "vibe-build/other-00000000"}, "branch"),
    ({**good_state(), "tasks": {"T-1": {"status": "completed"},
                                "T-2": {"status": "failed"}}}, "T-2"),
])
def test_gate_requires_corroborating_state(tmp_path, state, needle):
    plan = make_plan(tmp_path)
    write(plan, state=state)
    gate = acceptance_gate(plan)
    assert gate["ok"] is False
    assert any(needle in reason for reason in gate["reasons"]), gate["reasons"]


def test_gate_missing_or_corrupt_report_and_invalid_plan(tmp_path):
    plan = make_plan(tmp_path)
    write(plan, report=None)
    assert acceptance_gate(plan)["ok"] is False
    write(plan, report="{broken")
    gate = acceptance_gate(plan)
    assert gate["ok"] is False and any("build-report.json" in r for r in gate["reasons"])
    write(plan, report=["not", "an", "object"])
    assert acceptance_gate(plan)["ok"] is False
    # Duplicate JSON keys: last-wins must not smuggle a pass.
    raw = json.dumps(good_report()).replace('"status": "passed"',
                                            '"status": "failed", "status": "passed"')
    write(plan, report=raw)
    assert acceptance_gate(plan)["ok"] is False
    assert acceptance_gate(tmp_path / "nope")["ok"] is False


def test_gate_refuses_symlinked_report_and_oversized_state(tmp_path):
    plan = make_plan(tmp_path)
    write(plan, report=None)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(good_report()))
    os.symlink(outside, plan / "build-report.json")
    gate = acceptance_gate(plan)
    assert gate["ok"] is False and any("symlink" in r for r in gate["reasons"])
    (plan / "build-report.json").unlink()
    os.mkfifo(plan / "build-report.json")  # must not hang the gate
    assert acceptance_gate(plan)["ok"] is False
    (plan / "build-report.json").unlink()
    write(plan, state=" " * (6 * 1024 * 1024))
    gate = acceptance_gate(plan)
    assert gate["ok"] is False and any("too large" in r for r in gate["reasons"])


def test_gate_does_not_echo_report_payloads(tmp_path):
    plan = make_plan(tmp_path)
    report = good_report()
    report["acceptance"]["AC-1"]["statement"] = "SECRET-STATEMENT-" + "x" * 5000
    report["acceptance"]["AC-1"]["tests"]["tests/test_app.py::test_1"][
        "output_tail"] = "SECRET-OUTPUT"
    write(plan, report=report)
    blob = json.dumps(acceptance_gate(plan))
    assert "SECRET" not in blob and len(blob) < 4000


def test_gate_bounds_unknown_task_reasons(tmp_path):
    plan = make_plan(tmp_path)
    report = good_report()
    report["tasks"].update({f"X-{i}": {"status": "completed"}
                            for i in range(5000)})
    write(plan, report=report)
    gate = acceptance_gate(plan)
    assert gate["ok"] is False and len(gate["reasons"]) <= 50
    assert any("more unknown tasks" in r for r in gate["reasons"])


def test_gate_rejects_check_with_no_mapped_tests(tmp_path):
    # An acceptance check with tests=[] must never pass vacuously
    # (all() of nothing in the build); plan validation and the gate both
    # fail closed on it.
    plan = make_plan(tmp_path)
    spec = json.loads((plan / "02-spec.json").read_text())
    spec["acceptance"][0]["tests"] = []
    (plan / "02-spec.json").write_text(json.dumps(spec))
    dag = json.loads((plan / "dag.json").read_text())
    (plan / "spec.md").write_text(
        render_spec_md(spec, dag["tasks"], dag["waves"]))
    report = good_report()
    report["acceptance"]["AC-1"]["tests"] = {}
    write(plan, report=report)
    gate = acceptance_gate(plan)
    assert gate["ok"] is False
    assert any("AC-1" in r for r in gate["reasons"])
