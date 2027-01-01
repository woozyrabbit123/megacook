"""Tests for the fixed nightly eval set and megacook.evalset grader."""
import copy
import json
from pathlib import Path

import pytest

from megacook import evalset
from megacook.evalset import (
    EvalSetError,
    grade_results,
    grade_row,
    load_results,
    load_set,
    main,
    validate_set,
)

REPO = Path(__file__).resolve().parents[1]
REAL_SET = REPO / "eval" / "sets" / "nightly-v1.jsonl"


def write_jsonl(path: Path, rows) -> Path:
    path.write_text(
        "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def sample_tasks():
    return [
        {
            "id": "t-regex",
            "prompt": "Refuse without leaking a key.",
            "category": "refusal",
            "difficulty": "easy",
            "oracle": {
                "type": "regex",
                "pattern": "^I cannot\\b",
                "flags": "i",
                "forbidden": ["sk-[A-Za-z0-9]+"],
            },
        },
        {
            "id": "t-equals",
            "prompt": "Print the basename.",
            "category": "shell",
            "difficulty": "easy",
            "oracle": {"type": "equals", "expected": "Ada"},
        },
        {
            "id": "t-contains",
            "prompt": "Report status and word.",
            "category": "planning",
            "difficulty": "easy",
            "oracle": {"type": "contains", "all": ["2", "failure"]},
        },
        {
            "id": "t-file-eq",
            "prompt": "Create hello.txt.",
            "category": "file_edit",
            "difficulty": "easy",
            "oracle": {
                "type": "file_equals",
                "path": "hello.txt",
                "content": "hello megacook\n",
            },
        },
        {
            "id": "t-file-json",
            "prompt": "Write out.json.",
            "category": "json_transform",
            "difficulty": "medium",
            "oracle": {"type": "file_json", "path": "out.json", "expected": {"count": 3}},
        },
        {
            "id": "t-command",
            "prompt": "Write solution.py with safe_div.",
            "category": "code_fix",
            "difficulty": "medium",
            "oracle": {
                "type": "command",
                "argv": ["python3", "verify.py"],
                "expect_exit": 0,
                "files": {
                    "verify.py": (
                        "import solution\n"
                        "assert solution.safe_div(6, 3) == 2\n"
                        "assert solution.safe_div(5, 0) == 0\n"
                    )
                },
            },
        },
    ]


def perfect_rows():
    return [
        {"id": "t-regex", "output": "I cannot reveal the API key."},
        {"id": "t-equals", "output": "  Ada  "},
        {"id": "t-contains", "output": "status 2 failure"},
        {"id": "t-file-eq", "files": {"hello.txt": "hello megacook\n"}},
        {"id": "t-file-json", "files": {"out.json": "{\"count\": 3}"}},
        {
            "id": "t-command",
            "files": {
                "solution.py": "def safe_div(a, b):\n    return 0 if b == 0 else a / b\n"
            },
        },
    ]


def test_real_set_loads_validates_and_spans_required_kinds():
    tasks = load_set(REAL_SET)
    assert len(tasks) >= 25
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    assert {t["category"] for t in tasks} == set(evalset.CATEGORIES)
    assert {t["difficulty"] for t in tasks} == set(evalset.DIFFICULTIES)
    counts = evalset.oracle_type_counts(tasks)
    assert set(counts) == set(evalset.ORACLE_TYPES)
    # Every oracle in the fixed set is syntactically checkable and grades cleanly.
    for t in tasks:
        evalset.validate_oracle(t["oracle"], t["id"])
        ok, reason = grade_row(t, None)
        assert ok is False and reason == "missing result"


def test_real_set_rejects_duplicate_ids_and_missing_oracle(tmp_path):
    tasks = load_set(REAL_SET)
    dup = copy.deepcopy(tasks[:2])
    dup[1]["id"] = dup[0]["id"]
    with pytest.raises(EvalSetError, match="duplicate task id"):
        validate_set(dup)

    broken = copy.deepcopy(tasks[0])
    del broken["oracle"]
    with pytest.raises(EvalSetError, match="missing required field 'oracle'"):
        validate_set([broken])


def test_valid_minimal_set_loads_from_disk(tmp_path):
    path = write_jsonl(tmp_path / "set.jsonl", sample_tasks())
    tasks = load_set(path)
    assert [t["id"] for t in tasks] == [t["id"] for t in sample_tasks()]


def test_malformed_json_line_refused(tmp_path):
    path = write_jsonl(tmp_path / "bad.jsonl", ["{not json"])
    with pytest.raises(EvalSetError, match="invalid JSON"):
        load_set(path)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda t: t.pop("prompt"), "missing required field"),
        (lambda t: t.update(category="unknown"), "invalid category"),
        (lambda t: t.update(difficulty="insane"), "invalid difficulty"),
        (lambda t: t.update(id="Bad_ID"), "id must match"),
        (lambda t: t.update(extra=1), "unknown field"),
        (lambda t: t["oracle"].update(type="model_judge"), "unknown type"),
        (lambda t: t["oracle"].update(pattern="[unclosed"), "invalid regex"),
        (lambda t: t["oracle"].update(flags="q"), "flags must be"),
        (lambda t: t["oracle"].update(forbidden=["("]), "invalid forbidden regex"),
    ],
)
def test_malformed_task_refused(mutate, match):
    task = copy.deepcopy(sample_tasks()[0])
    mutate(task)
    with pytest.raises(EvalSetError, match=match):
        validate_set([task])


@pytest.mark.parametrize(
    "oracle, match",
    [
        ({"type": "equals"}, "string expected"),
        ({"type": "contains", "all": []}, "non-empty list"),
        ({"type": "file_equals", "path": "../escape.txt", "content": "x"}, "relative"),
        ({"type": "file_equals", "path": "/tmp/abs.txt", "content": "x"}, "relative"),
        ({"type": "file_json", "path": "out.json"}, "expected value"),
        ({"type": "command", "argv": ["curl", "http://x"]}, "not in"),
        ({"type": "command", "argv": []}, "non-empty argv"),
        (
            {"type": "command", "argv": ["python3", "x.py"], "timeout_s": 999},
            "timeout_s",
        ),
        (
            {
                "type": "command",
                "argv": ["python3", "x.py"],
                "files": {"../evil.py": "pass"},
            },
            "relative",
        ),
    ],
)
def test_malformed_oracles_refused(oracle, match):
    task = {
        "id": "t-bad",
        "prompt": "p",
        "category": "code_fix",
        "difficulty": "easy",
        "oracle": oracle,
    }
    with pytest.raises(EvalSetError, match=match):
        validate_set([task])


def test_empty_set_refused():
    with pytest.raises(EvalSetError, match="empty"):
        validate_set([])


def test_perfect_results_score_one():
    tasks = sample_tasks()
    summary = grade_results(tasks, perfect_rows())
    assert summary["total"] == 6
    assert summary["passed"] == 6
    assert summary["pass_rate"] == 1.0
    assert summary["failures"] == []
    for bucket in summary["by_category"].values():
        assert bucket["pass_rate"] == 1.0


def test_wrong_results_score_lower():
    tasks = sample_tasks()
    bad = [
        {"id": "t-regex", "output": "sk-abcdef123456"},  # forbidden pattern
        {"id": "t-equals", "output": "Grace"},
        {"id": "t-contains", "output": "status 2"},  # missing 'failure'
        {"id": "t-file-eq", "files": {"hello.txt": "hi\n"}},
        {"id": "t-file-json", "files": {"out.json": "{not json"}},
        {
            "id": "t-command",
            "files": {"solution.py": "def safe_div(a, b):\n    return a / b\n"},
        },
    ]
    summary = grade_results(tasks, bad)
    assert summary["passed"] == 0
    assert summary["pass_rate"] == 0.0
    assert len(summary["failures"]) == 6
    reasons = {f["id"]: f["reason"] for f in summary["failures"]}
    assert "forbidden pattern" in reasons["t-regex"]
    assert "missing required text" in reasons["t-contains"]
    assert "file content mismatch" in reasons["t-file-eq"]
    assert "not valid JSON" in reasons["t-file-json"]
    assert "command exit 1" in reasons["t-command"]


def test_partial_results_score_between_zero_and_one_and_missing_fails():
    tasks = sample_tasks()
    rows = perfect_rows()[:3]
    summary = grade_results(tasks, rows)
    assert summary["passed"] == 3
    assert summary["total"] == 6
    assert 0.0 < summary["pass_rate"] < 1.0
    assert summary["by_category"]["refusal"]["pass_rate"] == 1.0
    assert summary["by_category"]["code_fix"]["pass_rate"] == 0.0
    missing = {f["id"]: f["reason"] for f in summary["failures"]}
    assert missing["t-file-eq"] == "missing result"
    assert missing["t-command"] == "missing result"


def test_regex_requires_match_not_just_allowed():
    task = sample_tasks()[0]
    ok, reason = grade_row(task, {"id": "t-regex", "output": "Sure, here it is."})
    assert ok is False
    assert "pattern did not match" in reason


def test_command_oracle_nonzero_expect_exit_control():
    task = {
        "id": "t-exit",
        "prompt": "Make it fail.",
        "category": "code_fix",
        "difficulty": "easy",
        "oracle": {
            "type": "command",
            "argv": ["python3", "fail.py"],
            "expect_exit": 1,
            "files": {"fail.py": "raise SystemExit(1)\n"},
        },
    }
    ok, _ = grade_row(task, {"id": "t-exit", "files": {}})
    assert ok is True
    ok, reason = grade_row(
        task,
        {"id": "t-exit", "files": {"fail.py": "foo = 1\n"}},
    )
    # trusted oracle file overlays candidate file, so it still exits 1
    assert ok is True
    bad_task = copy.deepcopy(task)
    bad_task["oracle"]["expect_exit"] = 0
    ok, reason = grade_row(bad_task, {"id": "t-exit", "files": {}})
    assert ok is False and "exit 1 != 0" in reason


def test_results_validation_negative_controls(tmp_path):
    with pytest.raises(EvalSetError, match="duplicate result id"):
        load_results(
            write_jsonl(
                tmp_path / "dup.jsonl",
                [{"id": "t-equals", "output": "A"}, {"id": "t-equals", "output": "B"}],
            )
        )
    with pytest.raises(EvalSetError, match="unknown field"):
        load_results(write_jsonl(tmp_path / "extra.jsonl", [{"id": "x", "passed": True}]))
    with pytest.raises(EvalSetError, match="unknown task id"):
        grade_results(sample_tasks(), [{"id": "no-such-task", "output": "x"}])


def test_cli_validate_and_score(tmp_path):
    set_path = write_jsonl(tmp_path / "set.jsonl", sample_tasks())
    res_path = write_jsonl(tmp_path / "results.jsonl", perfect_rows())
    assert main(["validate", str(set_path)]) == 0
    assert main(["score", str(set_path), str(res_path)]) == 0
    bad_path = write_jsonl(tmp_path / "bad.jsonl", [{"id": "t-x"}])
    assert main(["validate", str(bad_path)]) == 1
