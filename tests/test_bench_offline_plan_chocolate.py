"""Offline benchmark plan/inventory: preflight without solving or writing."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import offline_engine

REPO = Path(__file__).resolve().parents[1]


def _standard(task_id="s01-slugify-titles", **over):
    task = {"id": task_id, "kind": "standard", "input": {"titles": ["Hello World"]}}
    task.update(over)
    return task


def _demo(tmp_path, task_id="a01-habit-tracker"):
    ref = tmp_path / "index.html"
    ref.write_text("<html><body>x</body></html>\n", encoding="utf-8")
    return {"id": task_id, "kind": "demo", "reference": str(ref)}


def test_plan_fixed_suite_all_solvable_with_coverage(tmp_path):
    suite = json.loads((REPO / "benchmarks" / "tasks.json").read_text(encoding="utf-8"))
    tasks = []
    for entry in suite["tasks"]:
        task = dict(entry)
        if task["kind"] == "demo":
            task["reference"] = str(
                REPO / "eval" / "tasks" / task["id"] / "golden" / "index.html")
        tasks.append(task)

    result = offline_engine.plan_offline(tasks)

    assert result["ok"] is True
    assert result["total"] == 8
    assert result["examined"] == 8
    assert result["truncated"] is False
    assert result["solvable"] == [t["id"] for t in tasks]
    assert result["missing_solver_ids"] == []
    assert result["invalid"] == []
    assert result["duplicates"] == []
    assert result["by_kind"]["demo"] == {
        "total": 3, "solvable": 3, "missing_solver": 0, "invalid": 0,
        "duplicate": 0}
    assert result["by_kind"]["standard"] == {
        "total": 5, "solvable": 5, "missing_solver": 0, "invalid": 0,
        "duplicate": 0}
    cov = result["coverage"]
    assert cov["registered_solvers"] == sorted(offline_engine.HANDLERS)
    assert cov["used_solvers"] == sorted(offline_engine.HANDLERS)
    assert cov["unused_solvers"] == []
    assert cov["demo_solver"] == "demo-reference"
    assert cov["coverage_rate"] == 1.0
    assert result["usage"] == {"free_tokens": 0, "paid_tokens": 0}
    json.dumps(result)  # plan is plain JSON data
    assert list(tmp_path.iterdir()) == []  # wrote nothing


def test_plan_accepts_suite_dict_and_single_task(tmp_path):
    suite = {"name": "x", "tasks": [_standard(), _demo(tmp_path)]}
    assert offline_engine.plan_offline(suite)["solvable"] == [
        "s01-slugify-titles", "a01-habit-tracker"]
    assert offline_engine.plan_offline(_standard())["solvable"] == ["s01-slugify-titles"]
    assert offline_engine.solvable_task_ids(suite) == [
        "s01-slugify-titles", "a01-habit-tracker"]


def test_inventory_lists_registered_solvers_without_tasks():
    inv = offline_engine.offline_inventory()
    assert inv["engine"] == "offline"
    assert inv["standard_solvers"] == sorted(offline_engine.HANDLERS)
    assert inv["demo_solver"] == "demo-reference"
    assert inv["usage"] == {"free_tokens": 0, "paid_tokens": 0}
    json.dumps(inv)


def test_missing_solvers_and_unknown_kind_are_reported_not_raised():
    tasks = [
        _standard(),
        _standard("s99-not-built", input={}),
        {"id": "x01-mystery", "kind": "telepathy", "input": {}},
        {"id": "a99-demo", "kind": "demo"},  # reference never resolved
        {"id": "a98-demo", "kind": "demo", "reference": "/nonexistent/index.html"},
    ]
    result = offline_engine.plan_offline(tasks)
    assert result["ok"] is False
    assert result["solvable"] == ["s01-slugify-titles"]
    assert result["missing_solver_ids"] == [
        "s99-not-built", "x01-mystery", "a99-demo", "a98-demo"]
    reasons = {row["id"]: row["reason"] for row in result["tasks"]}
    assert "no offline solver" in reasons["s99-not-built"]
    assert "unknown kind" in reasons["x01-mystery"]
    assert "reference" in reasons["a99-demo"]
    assert "reference" in reasons["a98-demo"]
    assert result["coverage"]["unused_solvers"] == sorted(
        set(offline_engine.HANDLERS) - {"s01-slugify-titles"})
    assert result["coverage"]["coverage_rate"] == pytest.approx(0.2)


def test_malformed_tasks_are_invalid_with_bounded_output():
    huge_id = "x" * 100_000
    tasks = [
        None,
        "s01-slugify-titles",
        {"kind": "standard", "input": {}},                       # no id
        {"id": huge_id, "kind": "standard", "input": {}},        # huge id
        {"id": "../escape", "kind": "standard", "input": {}},    # unsafe id
        {"id": "s04-file-transform\n", "kind": "standard",
         "input": {"files": []}},                                # newline id
        {"id": "s01-slugify-titles", "kind": "standard"},        # no input
        {"id": "s02-json-aggregate", "kind": "standard",
         "input": {"orders": "not-a-list"}},                     # wrong input shape
        {"id": "s03-csv-summary", "kind": "standard", "input": []},
        {"id": "ok-kind", "kind": ["standard"], "input": {}},    # non-str kind
        {"id": "s05-log-filter", "kind": "standard", "input": {"log": ""}},
    ]
    result = offline_engine.plan_offline(tasks)
    assert result["ok"] is False
    assert result["solvable"] == ["s05-log-filter"]
    assert len(result["invalid"]) == 9
    assert result["missing_solver_ids"] == ["ok-kind"]
    # Nothing hostile is echoed back at size.
    assert huge_id not in json.dumps(result)
    assert len(json.dumps(result)) < 10_000
    for row in result["invalid"]:
        assert row["status"] == "invalid"
        assert row["reason"]


def test_duplicates_flagged_and_counted_once(tmp_path):
    result = offline_engine.plan_offline(
        [_standard(), _standard(), _demo(tmp_path), _demo(tmp_path)])
    assert result["ok"] is False
    assert result["solvable"] == ["s01-slugify-titles", "a01-habit-tracker"]
    assert result["duplicates"] == ["s01-slugify-titles", "a01-habit-tracker"]
    assert [r["status"] for r in result["tasks"]] == [
        "solvable", "duplicate", "solvable", "duplicate"]


def test_empty_and_bad_top_level():
    empty = offline_engine.plan_offline([])
    assert empty["ok"] is False
    assert empty["total"] == 0
    assert empty["solvable"] == []
    assert empty["coverage"]["coverage_rate"] == 0.0
    for bad in (None, "tasks", b"tasks", 42, {"name": "no tasks"},
                {"tasks": "s01"}, {"tasks": None}):
        with pytest.raises(TypeError):
            offline_engine.plan_offline(bad)


def test_huge_iterable_is_capped_without_consuming_it_all():
    consumed = 0

    def gen():
        nonlocal consumed
        while True:
            consumed += 1
            yield _standard(f"s{consumed:05d}-x", input={})

    result = offline_engine.plan_offline(gen())
    assert result["truncated"] is True
    assert result["examined"] == offline_engine.MAX_PLAN_TASKS
    assert result["ok"] is False
    # At most one lookahead item past the cap is pulled.
    assert consumed <= offline_engine.MAX_PLAN_TASKS + 1


def test_huge_input_payload_is_not_copied_or_walked():
    task = _standard(input={"titles": ["x" * 1_000_000] * 1000})
    result = offline_engine.plan_offline([task])
    assert result["solvable"] == ["s01-slugify-titles"]
    assert len(json.dumps(result)) < 5_000


def test_plan_never_calls_solvers_or_writes(monkeypatch, tmp_path):
    def explode(*args, **kwargs):
        raise AssertionError("plan must not solve/write")

    for task_id in list(offline_engine.HANDLERS):
        monkeypatch.setitem(offline_engine.HANDLERS, task_id, explode)
    monkeypatch.setattr(Path, "write_text", explode)
    monkeypatch.setattr(Path, "write_bytes", explode)
    monkeypatch.setattr(Path, "mkdir", explode)

    tasks = [
        {"id": tid, "kind": "standard",
         "input": {"titles": [], "orders": [], "csv": "", "files": [], "log": ""}}
        for tid in sorted(offline_engine.HANDLERS)
    ]
    result = offline_engine.plan_offline(tasks)
    assert result["ok"] is True
    assert list(tmp_path.iterdir()) == []


def test_exploding_stream_and_task_are_invalid_not_crashes():
    def gen():
        yield _standard()
        raise RuntimeError("boom " * 10_000)

    result = offline_engine.plan_offline(gen())
    assert result["ok"] is False
    assert result["truncated"] is True
    assert result["solvable"] == ["s01-slugify-titles"]
    assert result["invalid"][0]["reason"] == "task stream raised while iterating"
    assert "boom" not in json.dumps(result)

    class Hostile(dict):
        def get(self, *args, **kwargs):
            raise RuntimeError("nope")

    result = offline_engine.plan_offline([Hostile(), _standard()])
    assert result["invalid"][0]["reason"] == "task could not be inspected"
    assert result["solvable"] == ["s01-slugify-titles"]
