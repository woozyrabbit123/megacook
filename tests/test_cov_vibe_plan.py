"""Behavioural coverage for megacook.vibe.plan: run-id derivation, state-dir runs,
defensive stage checks and check_run_dir failure paths."""
import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from megacook.vibe import VibeError, check_run_dir, plan_request
from megacook.vibe import plan as plan_mod
from megacook.vibe.spec import normalise_spec

T0 = datetime(2026, 12, 30, 5, 0, 0, tzinfo=timezone.utc)

INTAKE_OK = {
    "summary": "A habit tracker that stores daily ticks in the browser.",
    "assumptions": [
        {"text": "Where habits are stored", "default": "browser localStorage",
         "why": "no backend requested"},
    ],
    "questions": [],
}

SPEC_OK = {
    "title": "Habit tracker",
    "summary": "Track daily habits in the browser with streaks.",
    "goals": ["Add habits", "Tick a habit for today", "Show streaks that survive reload"],
    "non_goals": ["Cross-device sync"],
    "requirements": [
        "A habit can be added and appears in the list",
        "Ticking a habit records today's tick and persists across reload",
        "The page renders the habit list",
    ],
    "stack": "plain HTML/CSS/JS with localStorage",
    "approach": "One static page; a small store module owns localStorage; streak maths is a pure function.",
    "plan_steps": ["Write the storage module", "Write the streak function", "Build the page shell",
                   "Wire the add-habit form", "Style the list"],
    "implementation": {
        "conventions": ["No external libraries", "All state in localStorage"],
        "files": [
            {"path": "index.html", "purpose": "page shell and habit list"},
            {"path": "src/store.js", "purpose": "load/save habits in localStorage"},
            {"path": "src/streaks.js", "purpose": "consecutive-day streak counting"},
            {"path": "src/app.js", "purpose": "add-habit form and rendering"},
            {"path": "styles.css", "purpose": "layout and list styles"},
        ],
    },
    "converge": ["All acceptance checks pass", "The static page loads without console errors"],
    "acceptance": [
        {"id": "AC-1", "statement": "Adding a habit stores it and shows it in the list.",
         "tests": ["tests/test_habits.py::test_add_habit"]},
        {"id": "AC-2", "statement": "Ticking a habit for today increments its streak and survives reload.",
         "tests": ["tests/test_habits.py::test_tick_and_persist",
                   "tests/test_habits.py::test_streak_counts_consecutive_days"]},
        {"id": "AC-3", "statement": "The page renders the habit list with no console errors.",
         "tests": ["tests/test_ui.py::test_page_renders"]},
    ],
}

DAG_OK = {
    "tasks": [
        {"id": "T-1", "title": "Storage module", "files": ["src/store.js"], "depends_on": [],
         "test": "tests/test_habits.py::test_tick_and_persist", "acceptance": ["AC-2"], "hard": False},
        {"id": "T-2", "title": "Streak function", "files": ["src/streaks.js"], "depends_on": ["T-1"],
         "test": "tests/test_habits.py::test_streak_counts_consecutive_days",
         "acceptance": ["AC-2"], "hard": True},
        {"id": "T-3", "title": "Add-habit form and render", "files": ["src/app.js", "index.html"],
         "depends_on": ["T-1"], "test": "tests/test_habits.py::test_add_habit",
         "acceptance": ["AC-1"], "hard": False},
        {"id": "T-4", "title": "Page shell", "files": ["index.html"], "depends_on": [],
         "test": "tests/test_ui.py::test_page_renders", "acceptance": ["AC-3"], "hard": False},
        {"id": "T-5", "title": "Styles", "files": ["styles.css"], "depends_on": [],
         "test": "tests/test_ui.py::test_page_renders", "acceptance": ["AC-3"], "hard": False},
    ]
}


class StubClient:
    """Deterministic per-stage client; records every call and prompt."""

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.calls = []

    def complete(self, role, model, messages, task_id):
        self.calls.append({"stage": role, "model": model, "task_id": task_id})
        value = self.replies.get(role)
        if value is None:
            value = {"intake": INTAKE_OK, "spec": SPEC_OK, "dag": DAG_OK}[role]
        if isinstance(value, str):
            return value, model
        return json.dumps(value), model


def _run(cfg, tmp_path, client=None, **kw):
    kw.setdefault("out_root", tmp_path / "run")
    kw.setdefault("run_id", "vibe-test")
    return plan_request(kw.pop("request", "Build a habit tracker that saves in the browser"),
                        client or StubClient(), cfg=cfg, now=T0, **kw)


# ---------------------------------------------------------------------------
# run_dag defensive internal checks
# ---------------------------------------------------------------------------

def test_run_dag_raises_when_mapping_check_disagrees(monkeypatch, cfg):
    spec = normalise_spec(copy.deepcopy(SPEC_OK))
    monkeypatch.setattr(plan_mod, "mapping_errors", lambda s, t: ["T-9 is unmapped"])
    with pytest.raises(VibeError) as exc:
        plan_mod.run_dag(spec, StubClient(), cfg, calls=[], task_id="t-1")
    assert "internal DAG mapping check failed" in str(exc.value)
    assert "T-9 is unmapped" in str(exc.value)


def test_run_dag_raises_when_scheduler_check_fails(monkeypatch, cfg):
    spec = normalise_spec(copy.deepcopy(SPEC_OK))
    monkeypatch.setattr(plan_mod, "validate_waves", lambda tasks, waves: ["wave 1 overlaps"])
    with pytest.raises(VibeError) as exc:
        plan_mod.run_dag(spec, StubClient(), cfg, calls=[], task_id="t-1")
    assert "internal scheduler check failed" in str(exc.value)
    assert "wave 1 overlaps" in str(exc.value)


def test_run_dag_returns_tasks_waves_and_model(cfg):
    spec = normalise_spec(copy.deepcopy(SPEC_OK))
    client = StubClient()
    calls = []
    tasks, waves, model = plan_mod.run_dag(spec, client, cfg, calls=calls, task_id="t-1")
    assert len(tasks) == 5
    assert waves == [["T-1", "T-4", "T-5"], ["T-2", "T-3"]]
    assert model == client.calls[0]["model"]
    assert len(calls) == 1 and calls[0]["stage"] == "dag"


# ---------------------------------------------------------------------------
# plan_request: input validation, run-id/state-dir derivation, artifact check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["", "   ", "\n", None])
def test_plan_request_rejects_blank_request_before_any_model_call(text, cfg, tmp_path):
    client = StubClient()
    with pytest.raises(VibeError) as exc:
        _run(cfg, tmp_path, client, request=text)
    assert "request is empty" in str(exc.value)
    assert client.calls == []
    assert not (tmp_path / "run").exists()


def test_plan_request_derives_run_id_and_writes_under_state_dir(cfg):
    request = "  Build a habit tracker that saves in the browser  "
    res = plan_request(request, StubClient(), cfg=cfg, now=T0)
    # Generated ids are vibe-<UTC second>-<64 CSPRNG bits as hex>: readable
    # and sortable, but never derivable from the request (see
    # tests/test_vibe_run_id_uniqueness.py).
    assert re.fullmatch(r"vibe-20261230T050000Z-[0-9a-f]{16}", res["run_id"])
    expected = res["run_id"]
    assert res["run_id"] == expected
    out = cfg["server"]["state_dir"] + "/vibe/" + expected
    assert res["out_dir"] == out
    assert res["status"] == "planned"
    out_path = Path(out)
    assert (out_path / "00-request.md").is_file()
    assert request.strip() in (out_path / "00-request.md").read_text()
    assert (out_path / "dag.md").is_file()
    state = json.loads((out_path / "state.json").read_text())
    assert state["run_id"] == expected
    assert state["status"] == "planned"
    assert state["assumptions"] == 1
    assert res["artifacts"][-1] == "state.json"
    assert check_run_dir(out_path) == []


def test_plan_request_raises_when_own_artifact_check_fails(monkeypatch, cfg, tmp_path):
    monkeypatch.setattr(plan_mod, "check_run_dir", lambda path: ["spec.md: forged problem"])
    with pytest.raises(VibeError) as exc:
        _run(cfg, tmp_path)
    assert "plan failed its own artifact check" in str(exc.value)
    assert "forged problem" in str(exc.value)
    # state.json is written only after the check passes
    assert not (tmp_path / "run" / "state.json").exists()


# ---------------------------------------------------------------------------
# check_run_dir: malformed and drifting artifacts
# ---------------------------------------------------------------------------

def _planned_run(cfg, tmp_path):
    _run(cfg, tmp_path)
    run = tmp_path / "run"
    assert check_run_dir(run) == []
    return run


def _edit_json(run, name, mutate):
    data = json.loads((run / name).read_text())
    mutate(data)
    (run / name).write_text(json.dumps(data))


def test_check_run_dir_reports_unreadable_spec_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    (run / "02-spec.json").write_text("{not valid json")
    errs = check_run_dir(run)
    assert any(e.startswith("02-spec.json: unreadable JSON") for e in errs), errs


def test_check_run_dir_rejects_non_object_spec_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    (run / "02-spec.json").write_text(json.dumps(["not", "an", "object"]))
    errs = check_run_dir(run)
    assert "02-spec.json: must be a JSON object" in errs


def test_check_run_dir_catches_acceptance_id_drift_from_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    _edit_json(run, "02-spec.json", lambda d: d["acceptance"][0].update({"id": "AC-9"}))
    errs = check_run_dir(run)
    assert "spec.md acceptance-check ids differ from 02-spec.json" in errs


def test_check_run_dir_catches_test_mapping_drift_from_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    _edit_json(run, "02-spec.json", lambda d: d["acceptance"][0].update(
        {"tests": ["tests/test_habits.py::test_add_habit_renamed"]}))
    errs = check_run_dir(run)
    assert "spec.md tests for AC-1 differ from 02-spec.json" in errs


def test_check_run_dir_catches_statement_drift_from_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    _edit_json(run, "02-spec.json", lambda d: d["acceptance"][1].update(
        {"statement": "Something else entirely."}))
    errs = check_run_dir(run)
    assert "spec.md statement for AC-2 differs from 02-spec.json" in errs


def test_check_run_dir_reports_unreadable_dag_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    (run / "dag.json").write_text("{oops")
    errs = check_run_dir(run)
    assert any(e.startswith("dag.json: unreadable JSON") for e in errs), errs


def test_check_run_dir_rejects_non_object_dag_json(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    (run / "dag.json").write_text(json.dumps([{"tasks": []}]))
    errs = check_run_dir(run)
    assert "dag.json: must be an object with tasks and waves" in errs


def test_check_run_dir_stops_at_invalid_tasks_before_mapping_and_waves(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    _edit_json(run, "dag.json", lambda d: d["tasks"][0].update({"files": []}))
    errs = check_run_dir(run)
    assert any(e.startswith("dag.json:") and "files must be a non-empty list" in e
               for e in errs), errs
    assert not any(e.startswith(("mapping:", "waves:")) for e in errs), errs


def test_check_run_dir_rejects_waves_that_are_not_a_list(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    _edit_json(run, "dag.json", lambda d: d.update({"waves": {"wave": ["T-1"]}}))
    errs = check_run_dir(run)
    assert "dag.json: waves must be a list of task-id lists" in errs


def test_check_run_dir_catches_invalid_wave_partition(cfg, tmp_path):
    run = _planned_run(cfg, tmp_path)
    _edit_json(run, "dag.json", lambda d: d.update({"waves": [["T-1"]]}))
    errs = check_run_dir(run)
    assert any(e.startswith("waves: tasks missing from waves") for e in errs), errs
