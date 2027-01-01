"""Offline vibe plan report: phases, waves, estimates and conflicts.

The report is a read-only structural summary of a plan directory.  It runs
nothing, calls no model, and must not echo free text (request, summaries,
titles, statements, assumptions or questions) from the artifacts.
"""
import json
import os

import pytest

from megacook.vibe.client import VibeError
from megacook.vibe.dag import parallel_waves
from megacook.vibe.plan import plan_report, render_plan_report
from megacook.vibe.spec import render_spec_md

SECRET = "sk-plan-report-secret-12345"

SPEC = {
    "title": f"Habit tracker {SECRET}",
    "summary": f"Track habits. {SECRET}",
    "goals": ["Add habits"],
    "non_goals": [],
    "requirements": ["A habit can be added"],
    "stack": "plain HTML/CSS/JS",
    "approach": "One static page.",
    "plan_steps": ["Build it"],
    "implementation": {
        "conventions": [],
        "files": [
            {"path": "src/a.py", "purpose": "a"},
            {"path": "src/b.py", "purpose": "b"},
            {"path": "index.html", "purpose": "shell"},
            {"path": "unused.css", "purpose": "never touched by a task"},
        ],
    },
    "converge": ["All checks pass"],
    "acceptance": [
        {"id": "AC-1", "statement": f"Adding works. {SECRET}",
         "tests": ["tests/test_a.py::test_one", "tests/test_a.py::test_two"]},
        {"id": "AC-2", "statement": "Page renders.",
         "tests": ["tests/test_a.py::test_three"]},
    ],
}

TASKS = [
    {"id": "T-1", "title": f"Core {SECRET}", "files": ["src/a.py", "index.html"],
     "depends_on": [], "test": "tests/test_a.py::test_one",
     "acceptance": ["AC-1"], "hard": False},
    {"id": "T-2", "title": "Hard part", "files": ["src/b.py"],
     "depends_on": ["T-1"], "test": "tests/test_a.py::test_two",
     "acceptance": ["AC-1"], "hard": True},
    {"id": "T-3", "title": "Shell", "files": ["index.html"],
     "depends_on": [], "test": "tests/test_a.py::test_three",
     "acceptance": ["AC-2"], "hard": False},
]

INTAKE = {
    "request": f"build it {SECRET}",
    "summary": f"summary {SECRET}",
    "assumptions": [{"id": "A-1", "text": f"where {SECRET}", "default": "local",
                     "why": "simple"}],
    "questions": [],
    "dropped_questions": [],
    "status": "ready",
    "model": "free-model",
}


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def _planned(tmp_path, waves=None):
    run = tmp_path / "run"
    run.mkdir()
    waves = waves if waves is not None else parallel_waves(TASKS)
    _write(run / "00-request.md", f"# Request\n\n{SECRET}\n")
    _write(run / "01-intake.json", json.dumps(INTAKE))
    _write(run / "02-spec.json", json.dumps(SPEC))
    _write(run / "dag.json", json.dumps({"tasks": TASKS, "waves": waves}))
    _write(run / "spec.md", render_spec_md(SPEC, TASKS, waves, INTAKE))
    _write(run / "state.json", json.dumps({
        "run_id": "vibe-test", "status": "planned", "request": SECRET,
        "title": SPEC["title"], "assumptions": 1, "acceptance_checks": 2,
        "mapped_tests": 3, "tasks": 3, "waves": len(waves),
    }))
    return run


def _snapshot(run):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(run.iterdir()) if p.is_file() and not p.is_symlink()}


def test_planned_report_phases_estimates_conflicts_and_no_leakage(tmp_path):
    run = _planned(tmp_path)
    before = _snapshot(run)
    report = plan_report(run)
    assert _snapshot(run) == before  # read path writes nothing

    assert report["schema_version"] == 1
    assert report["kind"] == "vibe-plan-report"
    assert report["status"] == "planned"
    assert report["ready_to_build"] is True
    assert report["run_id"] == "vibe-test"
    assert report["execution"] == {"performed": False, "model_calls": 0,
                                    "spend_gbp": 0}
    assert [(p["name"], p["status"]) for p in report["phases"]] == [
        ("intake", "complete"), ("spec", "complete"), ("dag", "complete")]
    assert report["totals"] == {
        "assumptions": 1, "questions": 0, "acceptance_checks": 2,
        "mapped_test_refs": 3, "unique_tests": 3, "tasks": 3, "waves": 2,
        "hard_tasks": 1, "files_touched": 3, "spec_files": 4,
    }
    assert report["waves"] == [
        {"wave": 1, "tasks": ["T-1"], "width": 1, "hard_tasks": 0,
         "files": ["index.html", "src/a.py"]},
        {"wave": 2, "tasks": ["T-2", "T-3"], "width": 2, "hard_tasks": 1,
         "files": ["index.html", "src/b.py"]},
    ]
    by_id = {t["id"]: t for t in report["tasks"]}
    assert by_id["T-1"]["dependents"] == ["T-2"]
    assert by_id["T-2"]["depth"] == 2 and by_id["T-2"]["wave"] == 2
    assert by_id["T-1"]["downstream_tasks"] == 1
    assert report["estimates"]["total_work_units"] == 5   # hard task = 3
    assert report["estimates"]["parallel_wave_units"] == 4  # max per wave
    assert report["estimates"]["parallelism_ratio"] == 1.25
    assert report["estimates"]["max_parallelism"] == 2
    assert report["estimates"]["critical_path"] == ["T-1", "T-2"]
    assert report["estimates"]["critical_path_units"] == 4
    assert report["estimates"]["scheduler_waves"] == 2
    assert report["estimates"]["waves_vs_scheduler"] == 0
    assert "not time" in report["estimates"]["basis"]

    assert report["conflicts"]["total"] == 1
    assert report["conflicts"]["pairs"] == [{
        "tasks": ["T-1", "T-3"], "files": ["index.html"], "waves": [1, 2],
        "ordered_by_dependency": False}]
    assert report["conflicts"]["hotspots"] == [
        {"path": "index.html", "tasks": ["T-1", "T-3"], "count": 2}]
    assert report["files"]["spec_files_not_touched"] == ["unused.css"]
    assert report["files"]["task_files_not_in_spec"] == []
    assert report["acceptance"] == [
        {"id": "AC-1", "tests": ["tests/test_a.py::test_one",
                                  "tests/test_a.py::test_two"],
         "tasks": ["T-1", "T-2"]},
        {"id": "AC-2", "tests": ["tests/test_a.py::test_three"],
         "tasks": ["T-3"]},
    ]
    assert report["blockers"] == []
    assert SECRET not in json.dumps(report)


def test_render_is_deterministic_structural_and_secret_free(tmp_path):
    report = plan_report(_planned(tmp_path))
    text = render_plan_report(report)
    assert text == render_plan_report(report)
    assert "status: planned" in text
    assert "wave 2: T-2, T-3" in text
    assert "critical path: T-1 -> T-2 (4 units)" in text
    assert "conflict: T-1 / T-3 share index.html" in text
    assert "AC-1: tasks T-1, T-2" in text
    assert SECRET not in text


def test_stored_suboptimal_waves_are_reported_not_rewritten(tmp_path):
    run = _planned(tmp_path, waves=[["T-1"], ["T-3"], ["T-2"]])
    report = plan_report(run)
    assert report["totals"]["waves"] == 3
    assert report["estimates"]["scheduler_waves"] == 2
    assert report["estimates"]["waves_vs_scheduler"] == 1
    assert report["estimates"]["parallel_wave_units"] == 5


def test_needs_input_report_blocks_without_echoing_questions(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    intake = dict(INTAKE, status="needs_input", questions=[
        {"id": "Q-1", "question": f"accounts? {SECRET}",
         "changes_build": True, "why": "scope"}])
    _write(run / "01-intake.json", json.dumps(intake))
    _write(run / "state.json", json.dumps({
        "run_id": "vibe-wait", "status": "needs_input", "request": SECRET,
        "assumptions": intake["assumptions"], "questions": intake["questions"]}))
    report = plan_report(run)
    assert report["status"] == "needs_input"
    assert report["ready_to_build"] is False
    assert [(p["name"], p["status"]) for p in report["phases"]] == [
        ("intake", "blocked"), ("spec", "not_started"), ("dag", "not_started")]
    assert report["totals"]["questions"] == 1
    assert report["totals"]["tasks"] == 0
    assert report["estimates"]["critical_path"] == []
    assert report["estimates"]["total_work_units"] == 0
    assert report["blockers"] == [
        "intake has 1 unanswered build-changing question(s)"]
    assert SECRET not in json.dumps(report)
    assert SECRET not in render_plan_report(report)


@pytest.mark.parametrize("mutate", [
    lambda run: _write(run / "dag.json", "{not json " + SECRET),
    lambda run: _write(run / "state.json", json.dumps(
        {"run_id": "vibe-test", "status": "planned", "tasks": 99})),
    lambda run: _write(run / "dag.json", json.dumps(
        {"tasks": TASKS, "waves": [["T-1", "T-3"], ["T-2"]]})),
    lambda run: _write(run / "02-spec.json",
                       '{"title": "x", "title": "' + SECRET + '"}'),
    lambda run: _write(run / "state.json", '{"status": NaN}'),
    lambda run: _write(run / "01-intake.json", "[" * 5000 + "]" * 5000),
])
def test_corrupt_or_inconsistent_plan_fails_closed_without_echo(tmp_path, mutate):
    run = _planned(tmp_path)
    mutate(run)
    with pytest.raises(VibeError) as exc:
        plan_report(run)
    assert SECRET not in str(exc.value)


def test_symlink_fifo_and_oversized_artifacts_are_rejected(tmp_path):
    run = _planned(tmp_path)
    outside = tmp_path / "outside.md"
    _write(outside, SECRET)
    (run / "spec.md").unlink()
    (run / "spec.md").symlink_to(outside)
    with pytest.raises(VibeError):
        plan_report(run)

    # fresh plan in a sibling dir for the FIFO case
    other = tmp_path / "other"
    other.mkdir()
    run2 = _planned(other)
    (run2 / "dag.json").unlink()
    os.mkfifo(run2 / "dag.json")
    with pytest.raises(VibeError):
        plan_report(run2)

    third = tmp_path / "third"
    third.mkdir()
    run3 = _planned(third)
    _write(run3 / "spec.md", "x" * (1024 * 1024 + 1))
    with pytest.raises(VibeError):
        plan_report(run3)


def test_task_count_is_bounded_before_pairwise_conflict_work(tmp_path):
    run = _planned(tmp_path)
    many = [dict(TASKS[0], id=f"T-{i}") for i in range(257)]
    _write(run / "dag.json", json.dumps({"tasks": many, "waves": []}))
    with pytest.raises(VibeError):
        plan_report(run)


def test_missing_or_non_directory_plan_fails_closed(tmp_path):
    with pytest.raises(VibeError):
        plan_report(tmp_path / "nope")
    plain = tmp_path / "plain"
    _write(plain, "not a dir")
    with pytest.raises(VibeError):
        plan_report(plain)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(VibeError):
        plan_report(empty)


def test_renderer_rejects_forged_report_instead_of_echoing_it():
    with pytest.raises(VibeError):
        render_plan_report({"status": f"planned\n{SECRET}"})
    with pytest.raises(VibeError):
        render_plan_report("not a report")
    with pytest.raises(VibeError):
        render_plan_report({"kind": "vibe-plan-report", "status": "planned",
                            "tasks": [{"id": f"T-1\n{SECRET}"}]})


def test_hand_made_plan_without_intake_or_state_still_reports(tmp_path):
    # build_plan accepts spec+dag alone; the report must not demand more.
    run = _planned(tmp_path)
    (run / "01-intake.json").unlink()
    (run / "state.json").unlink()
    report = plan_report(run)
    assert report["status"] == "planned"
    assert report["run_id"] is None
    assert report["totals"]["assumptions"] is None
    assert report["phases"][0]["status"] == "unknown"
    assert "status: planned" in render_plan_report(report)
