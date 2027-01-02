"""Offline spec summary / coverage report (chocolate).

The summary is a pure, read-only projection of a spec (+ optional DAG tasks):
counts, acceptance->test->task coverage and gaps, with NO free-text payload
(title, summary, statements, purposes, goals...) ever copied into it.
"""
import copy
import json

import pytest

from megacook.vibe.client import VibeError
from megacook.vibe.spec import render_spec_summary, spec_summary

SECRET = "sk-live-SECRET-PAYLOAD-12345"

SPEC = {
    "title": f"Habit tracker {SECRET}",
    "summary": f"Track habits. {SECRET}",
    "goals": ["Add habits", "Tick today"],
    "non_goals": ["Sync"],
    "requirements": ["Add", "Tick", "Render"],
    "stack": "plain HTML/CSS/JS",
    "approach": f"One page. {SECRET}",
    "plan_steps": ["Store", "Page"],
    "implementation": {
        "conventions": ["No libraries"],
        "files": [
            {"path": "index.html", "purpose": f"shell {SECRET}"},
            {"path": "src/store.js", "purpose": "storage"},
            {"path": "styles.css", "purpose": "styles"},
        ],
    },
    "converge": ["All checks pass"],
    "acceptance": [
        {"id": "AC-1", "statement": f"Adding works {SECRET}",
         "tests": ["tests/test_h.py::test_add"]},
        {"id": "AC-2", "statement": "Ticking persists",
         "tests": ["tests/test_h.py::test_tick", "tests/test_h.py::test_streak"]},
    ],
    "model": "some/model",
}

TASKS = [
    {"id": "T-1", "title": f"Store {SECRET}", "files": ["src/store.js"],
     "depends_on": [], "test": "tests/test_h.py::test_tick",
     "acceptance": ["AC-2"], "hard": False},
    {"id": "T-2", "title": "Streak", "files": ["src/store.js"],
     "depends_on": ["T-1"], "test": "tests/test_h.py::test_streak",
     "acceptance": ["AC-2"], "hard": True},
    {"id": "T-3", "title": "Page", "files": ["index.html", "styles.css"],
     "depends_on": ["T-1"], "test": "tests/test_h.py::test_add",
     "acceptance": ["AC-1"], "hard": False},
]


def test_full_coverage_summary_counts_and_mapping():
    s = spec_summary(copy.deepcopy(SPEC), copy.deepcopy(TASKS))
    assert s["complete"] is True and s["gaps"] == []
    assert s["tasks_provided"] is True and s["coverage_complete"] is True
    assert s["counts"] == {
        "goals": 2, "non_goals": 1, "requirements": 3, "plan_steps": 2,
        "converge": 1, "conventions": 1, "files": 3,
        "acceptance_checks": 2, "mapped_tests": 3, "test_mappings": 3,
        "tasks": 3, "hard_tasks": 1,
    }
    assert s["files"] == ["index.html", "src/store.js", "styles.css"]
    assert s["uncovered_files"] == []
    by_id = {a["id"]: a for a in s["acceptance"]}
    assert by_id["AC-1"]["tests"] == ["tests/test_h.py::test_add"]
    assert by_id["AC-1"]["covered_by"] == ["T-3"]
    assert by_id["AC-2"]["covered_by"] == ["T-1", "T-2"]
    assert by_id["AC-2"]["uncovered_tests"] == []
    assert s["acceptance_covered_pct"] == 100.0
    assert s["tests_covered_pct"] == 100.0
    json.dumps(s)  # JSON-serialisable, offline report


def test_no_payload_dump_in_summary_or_render():
    s = spec_summary(copy.deepcopy(SPEC), copy.deepcopy(TASKS))
    blob = json.dumps(s) + render_spec_summary(s)
    assert SECRET not in blob
    for payload in ("Habit tracker", "Adding works", "shell", "One page", "Store"):
        assert payload not in blob
    md = render_spec_summary(s)
    assert "AC-1" in md and "AC-2" in md and "100" in md and "T-3" in md


def test_without_tasks_coverage_is_unknown_not_complete():
    s = spec_summary(copy.deepcopy(SPEC))
    assert s["tasks_provided"] is False
    assert s["coverage_complete"] is None
    assert s["acceptance_covered_pct"] is None and s["tests_covered_pct"] is None
    assert s["counts"]["tasks"] == 0
    assert s["gaps"] == []  # spec-internal shape is fine; coverage unproven
    assert s["complete"] is False  # never claim done without task coverage


def test_gaps_report_uncovered_check_test_and_file():
    tasks = [copy.deepcopy(TASKS[0])]  # only T-1: AC-1 bare, streak test bare
    s = spec_summary(copy.deepcopy(SPEC), tasks)
    assert s["complete"] is False and s["coverage_complete"] is False
    kinds = {(g["kind"], g.get("id")) for g in s["gaps"]}
    assert ("acceptance_not_covered", "AC-1") in kinds
    assert ("test_not_covered", "AC-2") in kinds
    assert ("file_not_touched", "index.html") in kinds
    assert ("file_not_touched", "styles.css") in kinds
    assert s["uncovered_files"] == ["index.html", "styles.css"]
    assert s["acceptance_covered_pct"] == 50.0
    assert s["tests_covered_pct"] == pytest.approx(33.3)
    by_id = {a["id"]: a for a in s["acceptance"]}
    assert by_id["AC-2"]["uncovered_tests"] == ["tests/test_h.py::test_streak"]


def test_task_claiming_unknown_or_unmapped_work_is_a_gap():
    tasks = copy.deepcopy(TASKS) + [
        {"id": "T-9", "title": "x", "files": ["src/ghost.js"], "depends_on": ["T-404"],
         "test": "tests/test_h.py::test_add", "acceptance": ["AC-9"], "hard": False},
        {"id": "T-8", "title": "y", "files": ["index.html"], "depends_on": [],
         "test": "tests/test_h.py::test_tick", "acceptance": ["AC-1"], "hard": False},
    ]
    s = spec_summary(copy.deepcopy(SPEC), tasks)
    kinds = {(g["kind"], g.get("id")) for g in s["gaps"]}
    assert ("task_unknown_acceptance", "T-9") in kinds
    assert ("task_file_not_in_spec", "T-9") in kinds
    assert ("task_unknown_dependency", "T-9") in kinds
    assert ("task_test_not_mapped", "T-8") in kinds
    assert s["complete"] is False


def test_corrupt_nested_state_fails_closed_without_echoing_payload():
    spec = copy.deepcopy(SPEC)
    spec["acceptance"] = [
        {"id": "AC-1", "statement": SECRET, "tests": []},
        {"id": "AC-1", "statement": "dup", "tests": ["tests/test_h.py::test_add"]},
        {"id": f"AC-{SECRET}", "statement": "bad", "tests": ["not a test id"]},
        "garbage",
        {"id": "AC-3", "statement": "ok", "tests": ["not a test id"]},
    ]
    spec["implementation"] = {"conventions": "nope", "files": [
        {"path": "../../etc/passwd", "purpose": SECRET},
        {"path": "index.html", "purpose": "a"},
        {"path": "index.html", "purpose": "dup"},
        42,
    ]}
    spec["goals"] = "not-a-list"
    s = spec_summary(spec, [{"id": "T-1"}, "junk", {"id": SECRET}])
    assert s["complete"] is False and s["gaps"]
    blob = json.dumps(s) + render_spec_summary(s)
    assert SECRET not in blob and "passwd" not in blob and "garbage" not in blob
    kinds = {g["kind"] for g in s["gaps"]}
    assert {"acceptance_without_tests", "duplicate_acceptance",
            "invalid_acceptance_id", "invalid_test_id", "invalid_file_path",
            "duplicate_file", "invalid_section"} <= kinds


def test_empty_spec_is_not_complete():
    s = spec_summary({}, [])
    assert s["complete"] is False
    assert s["counts"]["acceptance_checks"] == 0
    assert s["acceptance_covered_pct"] is None
    assert {g["kind"] for g in s["gaps"]} >= {"no_acceptance_checks", "no_files"}


def test_top_level_wrong_types_raise_without_echo():
    with pytest.raises(VibeError):
        spec_summary([SECRET])
    with pytest.raises(VibeError):
        spec_summary(copy.deepcopy(SPEC), tasks={"id": SECRET})
    with pytest.raises(VibeError):
        render_spec_summary("nope")


def test_unbounded_input_is_refused():
    spec = copy.deepcopy(SPEC)
    spec["acceptance"] = [
        {"id": f"AC-{i}", "statement": "x", "tests": [f"tests/test_h.py::test_{i}"]}
        for i in range(5000)
    ]
    with pytest.raises(VibeError, match="too large"):
        spec_summary(spec)
    with pytest.raises(VibeError, match="too large"):
        spec_summary(copy.deepcopy(SPEC), [copy.deepcopy(TASKS[0])] * 5000)


def test_inputs_are_not_mutated():
    spec, tasks = copy.deepcopy(SPEC), copy.deepcopy(TASKS)
    before = (copy.deepcopy(spec), copy.deepcopy(tasks))
    spec_summary(spec, tasks)
    assert (spec, tasks) == before
