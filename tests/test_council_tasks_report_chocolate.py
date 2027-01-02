"""Council task inventory report: read-only, bounded, malformed-aware."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council import common  # noqa: E402


def _task(tid="t1", ttype="bug", kind="doc_facts", evidence="verified_source",
          prompt="prompt one"):
    return {
        "id": tid, "type": ttype, "title": f"Title {tid}", "prompt": prompt,
        "answer_hint": "{}", "ground_truth": "truth", "oracle": {"a": 1},
        "wrong": {"a": 2}, "evidence_kind": evidence,
        "verify": {"kind": kind, "params": {}},
    }


def _codes(report):
    return [p["code"] for p in report["problems"]]


def test_real_suite_inventory_by_kind_and_transport():
    report = common.tasks_report()
    assert report["schema"] == "council-tasks-report/1"
    assert report["ok"] is True and report["problems"] == []
    assert report["total"] == report["valid"] == 6
    assert report["malformed"] == 0
    assert report["by_type"] == {"bug": 2, "design": 2, "research": 2}
    assert report["by_verify_kind"]["config_predictions"] == 2
    assert sum(report["by_verify_kind"].values()) == 6
    assert sum(report["by_evidence_kind"].values()) == 6
    assert report["duplicate_ids"] == [] and report["duplicate_prompts"] == []
    assert report["transports"] == {
        "solo": "opencode-go", "proposer": "opencode-go",
        "falsifier": "opencode-go", "arbiter": "opencode-go",
        "grader": "opencode-go"}
    assert report["by_transport"] == {"opencode-go": 5}
    assert [t["id"] for t in report["tasks"]] == sorted(t["id"] for t in report["tasks"])
    assert all(len(t["sha256"]) == 64 for t in report["tasks"])
    # suite hash is the existing suite hash, order-independent
    tasks = common.load_tasks()
    assert report["suite_sha256"] == common.suite_sha256(
        sorted(tasks, key=lambda t: t["id"]))
    json.dumps(report)  # fully serialisable


def test_custom_models_inventory_by_transport():
    report = common.tasks_report([_task()], models={
        "solo": "go/a", "falsifier": "local/b", "grader": "openrouter/free",
        "extra": "go/c"})
    assert report["ok"] is True
    assert report["by_transport"] == {
        "opencode-go": 2, "local-arbiter": 1, "megacook-router": 1}
    assert report["models"]["grader"] == "openrouter/free"


def test_suite_hash_changes_with_prompt_but_not_order():
    a, b = _task("a", prompt="p1"), _task("b", prompt="p2")
    h1 = common.tasks_report([a, b])["suite_sha256"]
    assert h1 == common.tasks_report([b, a])["suite_sha256"]
    changed = copy.deepcopy(b)
    changed["prompt"] = "different"
    assert common.tasks_report([a, changed])["suite_sha256"] != h1


def test_duplicate_ids_and_prompts_are_detected_and_void_hash():
    report = common.tasks_report([
        _task("dup", prompt="same"), _task("dup", prompt="other"),
        _task("third", prompt="same")])
    assert report["ok"] is False
    assert report["duplicate_ids"] == ["dup"]
    assert report["duplicate_prompts"] == [{
        "sha256": hashlib.sha256(b"same").hexdigest(), "ids": ["dup", "third"]}]
    assert "duplicate_id" in _codes(report)
    assert "duplicate_prompt" in _codes(report)
    assert report["suite_sha256"] is None


def test_malformed_in_memory_tasks_never_raise():
    bad = [
        None, "nope", 42, [], {},
        _task(""), _task("x" * 500),
        {**_task("ok1"), "type": "mystery"},
        {**_task("ok2"), "verify": {"params": {}}},
        {**_task("ok3"), "verify": "doc_facts"},
        {**_task("ok4"), "verify": {"kind": "doc_facts", "params": []}},
        {**_task("ok5"), "prompt": "   "},
        {**_task("ok6"), "oracle": float("nan")},
        {**_task("ok7"), "oracle": {1, 2}},          # not JSON-serialisable
        {k: v for k, v in _task("ok8").items() if k != "ground_truth"},
        _task("ok9", prompt="lone surrogate \ud800"),
    ]
    report = common.tasks_report(bad)
    assert report["ok"] is False
    assert report["total"] == len(bad)
    assert report["valid"] == 0
    assert report["malformed"] == len(bad)
    assert report["suite_sha256"] is None
    assert report["by_type"] == {}
    codes = set(_codes(report))
    assert {"not_a_task", "missing_field", "invalid_field",
            "unknown_type", "not_serialisable"} <= codes
    json.dumps(report)


def test_malformed_models_are_flagged_not_counted():
    report = common.tasks_report([_task()], models={
        "solo": "go/a", "bad": 42, "": "go/b", "long": "x" * 500})
    assert report["ok"] is False
    assert report["by_transport"] == {"opencode-go": 1}
    assert _codes(report).count("invalid_model") == 3
    # a bad model map does not void an otherwise clean suite hash
    assert report["suite_sha256"] is not None
    assert common.tasks_report([_task()], models={})["ok"] is False
    assert common.tasks_report([_task()], models="go/a")["ok"] is False
    assert "invalid_models" in _codes(common.tasks_report([_task()], models="go/a"))


def test_empty_and_conflicting_inputs():
    for report in (common.tasks_report([]), common.tasks_report(tasks=[])):
        assert report["ok"] is False and report["total"] == 0
        assert "no_tasks" in _codes(report) and report["suite_sha256"] is None
    both = common.tasks_report([_task()], tasks_dir=common.TASKS_DIR)
    assert both["ok"] is False and "conflicting_inputs" in _codes(both)
    assert common.tasks_report(tasks="not-a-list")["ok"] is False
    assert "invalid_tasks" in _codes(common.tasks_report(tasks="not-a-list"))


def test_unbounded_input_is_capped():
    many = [_task(f"t{i}", prompt=f"p{i}") for i in range(common.MAX_REPORT_TASKS + 50)]
    report = common.tasks_report(many)
    assert report["ok"] is False and "too_many_tasks" in _codes(report)
    assert report["total"] <= common.MAX_REPORT_TASKS
    assert len(report["tasks"]) <= common.MAX_REPORT_TASKS
    huge_prompt = common.tasks_report([_task(prompt="x" * (common.MAX_TASK_FIELD_CHARS + 1))])
    assert huge_prompt["valid"] == 0 and "invalid_field" in _codes(huge_prompt)
    # problems list itself is bounded even for a pile of junk
    junk = common.tasks_report([{}] * common.MAX_REPORT_TASKS)
    assert len(junk["problems"]) <= common.MAX_REPORT_PROBLEMS
    assert junk["problems_truncated"] > 0


def test_directory_report_reads_only_and_flags_bad_files(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(_task("a")), encoding="utf-8")
    (tmp_path / "b.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "c.json").write_text('{"id": "c", "id": "c2"}', encoding="utf-8")
    (tmp_path / "d.json").write_text('{"id": NaN}', encoding="utf-8")
    (tmp_path / "e.json").write_text(json.dumps([1, 2]), encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = common.tasks_report(tasks_dir=tmp_path)
    after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert before == after  # reads only: nothing created, appended or rewritten
    assert report["ok"] is False
    assert report["total"] == 5 and report["valid"] == 1 and report["malformed"] == 4
    assert report["files"] == 5 and report["ignored_files"] == 1
    codes = set(_codes(report))
    assert {"invalid_json", "duplicate_key", "not_a_task"} <= codes
    sources = {p["source"] for p in report["problems"]}
    assert {"b.json", "c.json", "d.json", "e.json"} <= sources
    assert report["suite_sha256"] is None


def test_directory_missing_oversize_and_symlink(tmp_path):
    missing = tmp_path / "nope"
    report = common.tasks_report(tasks_dir=missing)
    assert report["ok"] is False and "missing_dir" in _codes(report)
    assert not missing.exists()  # never creates the directory

    big = tmp_path / "big.json"
    big.write_text('{"id": "' + "x" * common.MAX_TASK_FILE_BYTES + '"}',
                   encoding="utf-8")
    report = common.tasks_report(tasks_dir=tmp_path)
    assert report["valid"] == 0 and "file_too_large" in _codes(report)

    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_task("linked")), encoding="utf-8")
    link_dir = tmp_path / "tasks"
    link_dir.mkdir()
    (link_dir / "linked.json").symlink_to(outside)
    report = common.tasks_report(tasks_dir=link_dir)
    assert report["valid"] == 0 and "symlink_file" in _codes(report)

    fifo_dir = tmp_path / "fifo"
    fifo_dir.mkdir()
    import os
    os.mkfifo(fifo_dir / "pipe.json")
    report = common.tasks_report(tasks_dir=fifo_dir)  # must not block
    assert report["valid"] == 0 and "not_a_file" in _codes(report)


def test_report_does_not_mutate_input_or_append_anywhere(tmp_path, monkeypatch):
    tasks = [_task("a"), _task("b", prompt="p2")]
    snapshot = copy.deepcopy(tasks)

    def boom(*a, **k):
        raise AssertionError("report must not append")

    monkeypatch.setattr(common, "append_row", boom)
    report = common.tasks_report(tasks)
    assert report["ok"] is True and tasks == snapshot
    # default-dir report also leaves the scoreboard byte-identical
    before = common.SCOREBOARD.read_bytes() if common.SCOREBOARD.exists() else None
    assert common.tasks_report()["ok"] is True
    after = common.SCOREBOARD.read_bytes() if common.SCOREBOARD.exists() else None
    assert before == after
