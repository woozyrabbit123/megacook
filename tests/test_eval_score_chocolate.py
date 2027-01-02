import json

from megacook.eval_score import compare_models, main, score_results

TASKS = [
    {"id": "task-a", "prompt": "secret prompt a", "category": "code_fix",
     "difficulty": "easy", "oracle": {"type": "regex", "pattern": "yes"}},
    {"id": "task-b", "prompt": "secret prompt b", "category": "planning",
     "difficulty": "hard", "oracle": {"type": "regex", "pattern": "42"}},
]


def test_score_tolerates_missing_extra_duplicate_without_echo():
    rows = [{"id": "task-a", "output": "yes"}, {"id": "task-a", "output": "yes"},
            {"id": "zzz", "output": "x"}]
    out = score_results(TASKS, rows)
    assert out["passed"] == 1 and out["total"] == 2
    assert out["missing"] == ["task-b"] and out["extra"] == ["zzz"]
    assert out["duplicates"] == ["task-a"]
    assert out["by_difficulty"]["hard"]["passed"] == 0
    assert "secret prompt" not in json.dumps(out)


def test_compare_models_ranks_and_flags_regression():
    good = [{"id": "task-a", "output": "yes"}, {"id": "task-b", "output": "42"}]
    bad = [{"id": "task-a", "output": "no"}, {"id": "task-b", "output": "42"}]
    out = compare_models(TASKS, {"m-good": good, "m-bad": bad},
                         baseline="m-good")
    assert out["ranking"] == ["m-good", "m-bad"]
    assert out["models"]["m-bad"]["regressions_vs_baseline"] == ["task-a"]
    assert out["models"]["m-good"]["pass_rate"] == 1.0


def test_cli_scores_files(tmp_path, capsys):
    s = tmp_path / "set.jsonl"; r = tmp_path / "res.jsonl"
    s.write_text("\n".join(json.dumps(t) for t in TASKS))
    r.write_text(json.dumps({"id": "task-a", "output": "yes"}))
    assert main(["score", str(s), str(r), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] == 1 and payload["missing"] == ["task-b"]
