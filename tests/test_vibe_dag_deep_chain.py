"""validate_tasks must return errors, never raise, on deep dependency chains.

The DAG reply comes from a model, so its size is not under our control.
Cycle detection used to recurse once per dependency hop, so a chain longer
than the interpreter recursion limit crashed validation with RecursionError
instead of returning a list of error strings (breaking the repair loop in
ask_json, which only handles a returned error list).
"""
from megacook.vibe.dag import validate_tasks

DEPTH = 2000


def _chain(cycle=False):
    tasks = []
    for i in range(DEPTH):
        if i + 1 < DEPTH:
            deps = [f"T-{i + 1}"]
        elif cycle:
            deps = ["T-0"]
        else:
            deps = []
        tasks.append({
            "id": f"T-{i}",
            "title": f"Task {i}",
            "files": [f"src/f{i}.py"],
            "depends_on": deps,
            "test": "tests/test_x.py::test_x",
            "acceptance": ["AC-1"],
        })
    return {"tasks": tasks}


def test_validate_tasks_deep_valid_chain_returns_no_errors():
    assert validate_tasks(_chain()) == []


def test_validate_tasks_deep_cycle_reports_error_not_recursion():
    errs = validate_tasks(_chain(cycle=True))
    assert any(e.startswith("dependency cycle:") for e in errs)


def test_validate_tasks_small_cycle_message_unchanged():
    tasks = [
        {"id": "T-1", "title": "a", "files": ["src/a.py"], "depends_on": ["T-2"],
         "test": "tests/test_x.py::test_x", "acceptance": ["AC-1"]},
        {"id": "T-2", "title": "b", "files": ["src/b.py"], "depends_on": ["T-1"],
         "test": "tests/test_x.py::test_x", "acceptance": ["AC-1"]},
    ]
    assert validate_tasks({"tasks": tasks}) == ["dependency cycle: T-1 -> T-2 -> T-1"]
