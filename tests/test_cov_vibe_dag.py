"""Behavioural coverage for megacook.vibe.dag: conflict model, task validation, wave checks."""
from megacook.vibe.dag import paths_conflict, validate_tasks, validate_waves


def _task(**overrides):
    task = {
        "id": "T-1",
        "title": "Build the page",
        "files": ["src/app.py"],
        "depends_on": [],
        "test": "tests/test_app.py::test_page",
        "acceptance": ["AC-1"],
        "hard": False,
    }
    task.update(overrides)
    return task


def test_paths_conflict_overlapping_wildcard_prefixes():
    assert paths_conflict("src/*.py", "src/*.js") is True
    assert paths_conflict("src/*.py", "docs/*.md") is False


def test_validate_tasks_reports_duplicate_files_and_bad_acceptance_and_hard():
    assert validate_tasks({"tasks": [_task()]}) == []
    dup = validate_tasks({"tasks": [_task(files=["src/app.py", "./src/app.py"])]})
    assert any("duplicate entries in files" in e for e in dup)
    bad_acc = validate_tasks({"tasks": [_task(acceptance=["AC-1", 7])]})
    assert any("acceptance ids must be strings" in e for e in bad_acc)
    bad_hard = validate_tasks({"tasks": [_task(hard="yes")]})
    assert any("hard must be true or false" in e for e in bad_hard)


def test_validate_tasks_dependency_pass_skips_malformed_entries():
    tasks = [
        _task(),
        "not a task object",
        _task(id="bad id!"),
        _task(id="T-2", depends_on=["", 3]),
    ]
    errs = validate_tasks({"tasks": tasks})
    assert any("tasks[1] must be an object" in e for e in errs)
    assert any("tasks[2].id must be a short id" in e for e in errs)
    assert any("task T-2: depends_on must be a list of task ids" in e for e in errs)
    assert all(isinstance(e, str) for e in errs)


def test_validate_waves_rejects_empty_unknown_and_duplicate_tasks():
    tasks = [_task(id="T-1")]
    assert any("wave 1 is empty or not a list" in e for e in validate_waves(tasks, [[]]))
    assert any("wave 1 is empty or not a list" in e for e in validate_waves(tasks, ["T-1"]))
    unknown = validate_waves(tasks, [["T-9"]])
    assert any("wave 1 names unknown task T-9" in e for e in unknown)
    assert any("tasks missing from waves: T-1" in e for e in unknown)
    duplicate = validate_waves(tasks, [["T-1"], ["T-1"]])
    assert any("task T-1 appears in more than one wave" in e for e in duplicate)
