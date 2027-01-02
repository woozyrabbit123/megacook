"""Schedule report: critical path, conflict delay, bottlenecks, hotspots."""
import pytest

from megacook.vibe.client import VibeError
from megacook.vibe.dag import schedule_report


def task(tid, files, deps=()):
    return {"id": tid, "files": files, "depends_on": list(deps)}


def test_critical_path_conflict_delay_and_bottlenecks():
    report = schedule_report([
        task("T-1", ["a.py"]), task("T-2", ["a.py"]),
        task("T-3", ["b.py"], ["T-1"]), task("T-4", ["c.py"], ["T-3"]),
    ])
    assert report["critical_path"] == ["T-1", "T-3", "T-4"]
    assert report["waves"] == 3 and report["max_parallelism"] == 2
    assert report["conflict_delayed"] == [
        {"id": "T-2", "depth": 1, "wave": 2, "conflict_delay_waves": 1}]
    assert report["bottlenecks"][0] == {
        "id": "T-1", "transitive_dependents": 2, "depth": 1, "wave": 1}
    assert report["file_hotspots"] == [{"file": "a.py", "tasks": ["T-1", "T-2"]}]
    assert "critical path 3" in report["summary"]


def test_diamond_and_no_conflict_delay():
    report = schedule_report([
        task("T-1", ["a.py"]), task("T-2", ["b.py"], ["T-1"]),
        task("T-3", ["c.py"], ["T-1"]), task("T-4", ["d.py"], ["T-2", "T-3"]),
    ])
    assert report["critical_path_length"] == 3
    assert report["wave_sizes"] == [1, 2, 1]
    assert report["conflict_delayed"] == []
    assert report["bottlenecks"][0]["transitive_dependents"] == 3


def test_deep_chain_does_not_recurse():
    tasks = [task(f"T-{i}", [f"f{i}.py"], [f"T-{i-1}"] if i else [])
             for i in range(1500)]
    report = schedule_report(tasks)
    assert report["critical_path_length"] == 1500
    assert report["bottlenecks"][0]["transitive_dependents"] == 1499


@pytest.mark.parametrize("tasks", [
    [], "nope", [task("T-1", ["a.py"]), task("T-1", ["b.py"])],
    [task("T-1", ["a.py"], ["T-9"])], [task("T-1", ["a.py"], ["T-1"])],
    [task("T-1", ["a.py"], ["T-2"]), task("T-2", ["b.py"], ["T-1"])],
    [{"id": "bad id!", "files": [], "depends_on": []}],
    [task("T-1", ["x" * 600])],
])
def test_malformed_tasks_fail_closed(tasks):
    with pytest.raises(VibeError):
        schedule_report(tasks)


def test_limit_bounds_rankings():
    tasks = [task(f"T-{i}", ["shared.py"]) for i in range(30)]
    report = schedule_report(tasks, limit=5)
    assert len(report["bottlenecks"]) == 5
    assert report["file_hotspots"][0]["tasks"] == sorted(
        t["id"] for t in tasks)
    with pytest.raises(VibeError):
        schedule_report(tasks, limit=0)
