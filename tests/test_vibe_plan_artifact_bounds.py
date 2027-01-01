"""check_run_dir / load_plan must fail closed on planted plan artifacts.

The plan directory is the gate before ``vibe build`` executes tasks, and its
artifacts are model/agent-written, so a planted symlink, FIFO, oversized,
non-UTF-8, duplicate-key, non-finite or deeply-nested artifact must be
reported as a problem -- never followed, buffered unbounded, accepted with
last-key-wins semantics, or raised as a raw crash.
"""
import json
import os

import pytest

from megacook.vibe import build as build_mod
from megacook.vibe.build import VibeBuildError, load_plan
from megacook.vibe.dag import normalise_tasks, parallel_waves
from megacook.vibe.plan import check_run_dir
from megacook.vibe.spec import normalise_spec, render_spec_md

SPEC = {
    "title": "Habit tracker",
    "summary": "Track daily habits in the browser.",
    "goals": ["Add habits"],
    "non_goals": [],
    "requirements": ["A habit can be added"],
    "stack": "plain HTML/CSS/JS",
    "approach": "One static page; a small store module owns localStorage.",
    "plan_steps": ["Write the store module"],
    "implementation": {
        "conventions": ["No external libraries"],
        "files": [{"path": "src/store.js", "purpose": "load/save habits"}],
    },
    "converge": ["All acceptance checks pass"],
    "acceptance": [
        {"id": "AC-1", "statement": "Adding a habit shows it in the list.",
         "tests": ["tests/test_habits.py::test_add_habit"]},
    ],
}
DAG = {"tasks": [
    {"id": "T-1", "title": "Storage module", "files": ["src/store.js"],
     "depends_on": [], "test": "tests/test_habits.py::test_add_habit",
     "acceptance": ["AC-1"], "hard": False},
]}


def _run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    spec = normalise_spec(json.loads(json.dumps(SPEC)))
    tasks = normalise_tasks(json.loads(json.dumps(DAG)))
    waves = parallel_waves(tasks)
    (run / "spec.md").write_text(render_spec_md(spec, tasks, waves))
    (run / "02-spec.json").write_text(json.dumps(spec))
    (run / "dag.json").write_text(json.dumps({"tasks": tasks, "waves": waves}))
    assert check_run_dir(run) == []
    return run


def test_valid_run_still_loads(tmp_path):
    run = _run(tmp_path)
    spec, tasks, waves = load_plan(run)
    assert spec["title"] == "Habit tracker"
    assert [t["id"] for t in tasks] == ["T-1"]
    assert waves == [["T-1"]]


@pytest.mark.parametrize("name", ["spec.md", "02-spec.json", "dag.json"])
def test_symlinked_artifact_refused(tmp_path, name):
    run = _run(tmp_path)
    outside = tmp_path / "outside"
    outside.write_bytes((run / name).read_bytes())
    (run / name).unlink()
    (run / name).symlink_to(outside)
    errs = check_run_dir(run)
    assert errs and any(name in e for e in errs), errs
    with pytest.raises(VibeBuildError):
        load_plan(run)


@pytest.mark.parametrize("name", ["spec.md", "02-spec.json", "dag.json"])
def test_hardlinked_artifact_refused(tmp_path, name):
    run = _run(tmp_path)
    os.link(run / name, tmp_path / "alias")
    errs = check_run_dir(run)
    assert errs and any(name in e for e in errs), errs


def test_fifo_artifact_refused_without_blocking(tmp_path):
    run = _run(tmp_path)
    (run / "dag.json").unlink()
    os.mkfifo(run / "dag.json")
    errs = check_run_dir(run)
    assert errs and any("dag.json" in e for e in errs), errs


def test_non_utf8_spec_md_reported_not_raised(tmp_path):
    run = _run(tmp_path)
    (run / "spec.md").write_bytes(b"\xff\xfe not utf-8")
    errs = check_run_dir(run)
    assert errs and any("spec.md" in e for e in errs), errs


def test_oversized_artifact_refused(tmp_path):
    run = _run(tmp_path)
    with open(run / "spec.md", "a") as fh:
        fh.write(" " * (8 * 1024 * 1024 + 1))
    errs = check_run_dir(run)
    assert errs and any("spec.md" in e for e in errs), errs


@pytest.mark.parametrize("name", ["02-spec.json", "dag.json"])
def test_duplicate_keys_refused(tmp_path, name):
    run = _run(tmp_path)
    valid = (run / name).read_text()
    key = "title" if name == "02-spec.json" else "tasks"
    (run / name).write_text('{"%s": null, %s' % (key, valid[1:]))
    errs = check_run_dir(run)
    assert errs and any(name in e for e in errs), errs


@pytest.mark.parametrize("name", ["02-spec.json", "dag.json"])
@pytest.mark.parametrize("constant", ["NaN", "Infinity", "1e999"])
def test_non_finite_numbers_refused(tmp_path, name, constant):
    run = _run(tmp_path)
    valid = (run / name).read_text()
    (run / name).write_text(valid[:-1] + f', "extra": {constant}}}')
    errs = check_run_dir(run)
    assert errs and any(name in e for e in errs), errs


def test_deeply_nested_dag_reported_not_raised(tmp_path):
    run = _run(tmp_path)
    (run / "dag.json").write_text(
        '{"tasks": [], "x": ' + "[" * 100_000 + "]" * 100_000 + "}")
    errs = check_run_dir(run)
    assert errs and any("dag.json" in e for e in errs), errs


def test_load_plan_refuses_non_object_after_check(tmp_path, monkeypatch):
    run = _run(tmp_path)
    (run / "dag.json").write_text(json.dumps(["not", "an", "object"]))
    monkeypatch.setattr(build_mod, "check_run_dir", lambda path: [])
    with pytest.raises(VibeBuildError):
        load_plan(run)
