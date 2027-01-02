import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location(
    "eval_compare", Path(__file__).resolve().parent.parent / "eval" / "compare.py")
compare = importlib.util.module_from_spec(spec); spec.loader.exec_module(compare)

def row(label, task, passed=True, ts="2026-12-30T00:00:00Z"):
    return {"run_id": label, "task_id": task, "pass": passed, "pass_rate": 1.0 if passed else 0.0,
            "time_s": 2.0, "tokens": {"total": 10}, "suite_sha256": "abc",
            "builder": "free/model", "ts": ts}

def test_list_labels_latest_block_and_block_count():
    rows = [row("before", "t1"), row("after", "t1", False),
            row("before", "t1"), row("before", "t2")]
    out = compare.list_labels(rows)
    assert [r["label"] for r in out["labels"]] == ["before", "after"]
    before = out["labels"][0]
    assert before["blocks"] == 2 and before["rows_in_latest_block"] == 2
    assert before["tasks_passed"] == 2 and before["suite_sha256"] == "abc"

def test_list_labels_empty_and_junk():
    assert compare.list_labels([])["label_count"] == 0
    assert compare.list_labels([{"no": "label"}, "junk"])["label_count"] == 0

def test_list_labels_cli(tmp_path, capsys, monkeypatch):
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps(row("before", "t1")) + "\n")
    monkeypatch.setattr(sys, "argv", ["compare.py", "--results", str(results),
                                      "--list-labels", "--json"])
    assert compare.main() == 0
    assert json.loads(capsys.readouterr().out)["labels"][0]["label"] == "before"
    monkeypatch.setattr(sys, "argv", ["compare.py", "--results", str(tmp_path / "nope"),
                                      "--list-labels"])
    assert compare.main() == 2

def test_list_labels_cannot_bypass_decision_gate(tmp_path, monkeypatch):
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps(row("before", "t1")) + "\n"
                       + json.dumps(row("after", "t1", False)) + "\n")
    monkeypatch.setattr(sys, "argv", ["compare.py", "--results", str(results),
                                      "--list-labels", "--before", "before",
                                      "--after", "after"])
    assert compare.main() == 2

def test_list_labels_junk_breaks_block_and_unhashable_skipped():
    out = compare.list_labels([row("a", "t1"), {"no": "label"}, row("a", "t2"),
                               {"run_id": ["x"], "task_id": "t3"}])
    assert out["labels"][0]["blocks"] == 2
    assert out["labels"][0]["rows_in_latest_block"] == 1
    assert compare.list_labels(iter([row("a", "t1")]))["labels"][0]["tasks"] == 1
