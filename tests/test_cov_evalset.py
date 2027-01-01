"""Coverage-focused behavioural tests for megacook.evalset guards and CLI."""
import copy
import json
import runpy
import sys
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


def base_task(oracle=None):
    return {
        "id": "t-bad",
        "prompt": "Do the thing.",
        "category": "code_fix",
        "difficulty": "easy",
        "oracle": oracle if oracle is not None else {"type": "equals", "expected": "ok"},
    }


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda t: t.update(oracle=[]), "must be an object"),
        (lambda t: t.update(oracle={"type": "regex", "pattern": "x", "extra": 1}), "unknown field"),
        (lambda t: t.update(oracle={"type": "regex", "pattern": ""}), "non-empty string pattern"),
        (lambda t: t.update(oracle={"type": "regex", "pattern": "x", "forbidden": "y"}), "list of regex"),
        (lambda t: t.update(oracle={"type": "regex", "pattern": "x", "forbidden": ["ok", ""]}),
         "forbidden entries must be non-empty"),
        (lambda t: t.update(oracle={"type": "equals", "expected": "x", "extra": 1}), "unknown field"),
        (lambda t: t.update(oracle={"type": "contains", "all": ["x"], "extra": 1}), "unknown field"),
        (lambda t: t.update(oracle={"type": "file_equals", "path": "a.txt", "content": "x", "extra": 1}),
         "unknown field"),
        (lambda t: t.update(oracle={"type": "file_equals", "path": "a.txt", "content": 5}),
         "string content"),
        (lambda t: t.update(oracle={"type": "file_equals", "path": "", "content": "x"}),
         "non-empty string"),
        (lambda t: t.update(oracle={"type": "file_json", "path": "a.json", "expected": 1, "extra": 1}),
         "unknown field"),
        (lambda t: t.update(oracle={"type": "command", "argv": ["python3", "x.py"], "extra": 1}),
         "unknown field"),
        (lambda t: t.update(oracle={"type": "command", "argv": ["python3", "x.py"], "expect_exit": -1}),
         "non-negative integer"),
        (lambda t: t.update(oracle={"type": "command", "argv": ["python3", "x.py"], "files": []}),
         "files must be an object"),
        (lambda t: t.update(oracle={"type": "command", "argv": ["python3", "x.py"],
                                    "files": {"verify.py": 5}}), "content must be a string"),
        (lambda t: t.update(prompt="   "), "prompt must be a non-empty string"),
        (lambda t: t.update(notes=5), "notes must be a string"),
    ],
)
def test_schema_guards_reject_malformed_fields(mutate, match):
    task = base_task()
    mutate(task)
    with pytest.raises(EvalSetError, match=match):
        validate_set([task])


def test_validate_set_requires_list_and_task_objects():
    with pytest.raises(EvalSetError, match="must be a list of task objects"):
        validate_set({"id": "t-bad"})
    with pytest.raises(EvalSetError, match="each task must be a JSON object"):
        validate_set(["not-a-task"])


def test_loaders_report_missing_file_and_malformed_rows(tmp_path):
    with pytest.raises(EvalSetError, match="file not found"):
        load_set(tmp_path / "missing.jsonl")

    blank_then_bad = write_jsonl(tmp_path / "rows.jsonl", ["", "   ", "[1, 2]"])
    with pytest.raises(EvalSetError, match="task #1 must be a JSON object"):
        load_set(blank_then_bad)
    with pytest.raises(EvalSetError, match="result #1 must be a JSON object"):
        load_results(blank_then_bad)

    no_id = write_jsonl(tmp_path / "no-id.jsonl", [{"output": "x"}])
    with pytest.raises(EvalSetError, match="id must be a non-empty string"):
        load_results(no_id)
    int_id = write_jsonl(tmp_path / "int-id.jsonl", [{"id": 5, "output": "x"}])
    with pytest.raises(EvalSetError, match="id must be a non-empty string"):
        load_results(int_id)
    bad_output = write_jsonl(tmp_path / "bad-output.jsonl", [{"id": "t-1", "output": 5}])
    with pytest.raises(EvalSetError, match="output must be a string"):
        load_results(bad_output)
    bad_files = write_jsonl(tmp_path / "bad-files.jsonl", [{"id": "t-1", "files": []}])
    with pytest.raises(EvalSetError, match="files must be an object"):
        load_results(bad_files)
    bad_content = write_jsonl(
        tmp_path / "bad-content.jsonl", [{"id": "t-1", "files": {"a.txt": 5}}]
    )
    with pytest.raises(EvalSetError, match="content must be a string"):
        load_results(bad_content)

    # Blank lines are skipped rather than parsed.
    good = write_jsonl(tmp_path / "good.jsonl", ["", {"id": "t-1", "output": "ok"}, "   "])
    assert load_results(good) == [{"id": "t-1", "output": "ok"}]


def test_regex_flags_multiline_dotall_verbose_are_honoured():
    def task(pattern, flags):
        return base_task({"type": "regex", "pattern": pattern, "flags": flags})

    ok, _ = grade_row(task("^second$", "m"), {"id": "t-bad", "output": "first\nsecond"})
    assert ok is True
    ok, _ = grade_row(task("a.b", "s"), {"id": "t-bad", "output": "a\nb"})
    assert ok is True
    ok, _ = grade_row(task("a  # comment\nb", "x"), {"id": "t-bad", "output": "ab"})
    assert ok is True
    ok, _ = grade_row(task("a.b", ""), {"id": "t-bad", "output": "a\nb"})
    assert ok is False


def test_file_oracles_report_missing_and_json_mismatch():
    eq = {"id": "t-file-eq", "prompt": "p", "category": "file_edit", "difficulty": "easy",
          "oracle": {"type": "file_equals", "path": "hello.txt", "content": "hi\n"}}
    ok, reason = grade_row(eq, {"id": "t-file-eq", "files": {}})
    assert ok is False and reason == "file missing: hello.txt"

    fj = {"id": "t-file-json", "prompt": "p", "category": "json_transform",
          "difficulty": "easy",
          "oracle": {"type": "file_json", "path": "out.json", "expected": {"count": 3}}}
    ok, reason = grade_row(fj, {"id": "t-file-json", "files": {}})
    assert ok is False and reason == "file missing: out.json"
    ok, reason = grade_row(fj, {"id": "t-file-json", "files": {"out.json": '{"count": 2}'}})
    assert ok is False and "JSON mismatch" in reason


def test_command_oracle_handles_missing_binary_and_timeout(monkeypatch):
    task = {"id": "t-command", "prompt": "p", "category": "code_fix", "difficulty": "easy",
            "oracle": {"type": "command", "argv": ["python3", "verify.py"], "timeout_s": 5}}

    def missing(*args, **kwargs):
        raise FileNotFoundError("python3")

    monkeypatch.setattr(evalset.subprocess, "Popen", missing)
    ok, reason = grade_row(task, {"id": "t-command", "files": {}})
    assert ok is False and reason.startswith("command not found:")

    monkeypatch.undo()
    slow_task = {"id": "t-command", "prompt": "p", "category": "code_fix",
                 "difficulty": "easy",
                 "oracle": {"type": "command", "argv": ["python3", "verify.py"],
                            "timeout_s": 1,
                            "files": {"verify.py": "import time\ntime.sleep(30)\n"}}}
    ok, reason = grade_row(slow_task, {"id": "t-command", "files": {}})
    assert ok is False and reason == "command timed out after 1s"


def test_grade_results_rejects_duplicate_result_ids(tmp_path):
    tasks = load_set(REAL_SET)[:1]
    rows = [
        {"id": tasks[0]["id"], "output": "a"},
        {"id": tasks[0]["id"], "output": "b"},
    ]
    with pytest.raises(EvalSetError, match="duplicate result id"):
        grade_results(tasks, rows)


def test_cli_list_output_and_module_entrypoint(tmp_path, capsys, monkeypatch):
    tasks = [base_task()]
    set_path = write_jsonl(tmp_path / "set.jsonl", tasks)
    assert main(["list", str(set_path)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["t-bad\tcode_fix\teasy\tequals"]

    monkeypatch.setattr(sys, "argv", ["evalset", "list", str(set_path)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("megacook.evalset", run_name="__main__", alter_sys=True)
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "t-bad\tcode_fix\teasy\tequals"
