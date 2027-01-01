"""Regression tests for #273: evalset grader isolation and clean failures."""
import json

import pytest

from megacook import evalset
from megacook.evalset import (
    EvalSetError,
    grade_results,
    grade_row,
    load_results,
    load_set,
    main,
    validate_oracle,
)


def command_task(verify, **oracle_kw):
    oracle = {"type": "command", "argv": ["python3", "verify.py"],
              "files": {"verify.py": verify}}
    oracle.update(oracle_kw)
    return {"id": "t-cmd", "prompt": "p", "category": "code_fix",
            "difficulty": "easy", "oracle": oracle}


def test_command_oracle_does_not_inherit_secret_env(monkeypatch):
    monkeypatch.setenv("MEGACOOK_TEST_SECRET", "sentinel")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sentinel2")
    verify = (
        "import os, sys\n"
        "leaked = [k for k in os.environ if 'SECRET' in k or 'API_KEY' in k]\n"
        "print('leaked:', leaked)\n"
        "sys.exit(1 if leaked else 0)\n"
    )
    ok, reason = grade_row(command_task(verify), {"id": "t-cmd", "files": {}})
    assert ok is True, reason


def test_command_oracle_output_is_bounded(monkeypatch):
    monkeypatch.setattr(evalset, "MAX_COMMAND_OUTPUT_BYTES", 4096)
    verify = "import sys\nsys.stdout.write('x' * 200000)\nsys.stdout.flush()\n"
    ok, reason = grade_row(command_task(verify), {"id": "t-cmd", "files": {}})
    assert ok is False
    assert "output" in reason and "4096" in reason


def test_command_oracle_stderr_is_bounded_too(monkeypatch):
    monkeypatch.setattr(evalset, "MAX_COMMAND_OUTPUT_BYTES", 4096)
    verify = "import sys\nsys.stderr.write('y' * 200000)\nsys.stderr.flush()\n"
    ok, reason = grade_row(command_task(verify), {"id": "t-cmd", "files": {}})
    assert ok is False
    assert "output" in reason


def test_conflicting_candidate_paths_fail_cleanly():
    task = command_task("import sys; sys.exit(0)\n")
    ok, reason = grade_row(task, {"id": "t-cmd",
                                  "files": {"a": "x", "a/b": "y"}})
    assert ok is False
    assert "conflict" in reason


@pytest.mark.parametrize("bad", [".", "a/./b", "a//b", "a/", "./a", "a/../b",
                                 "/abs", "a\x00b"])
def test_noncanonical_paths_rejected_in_oracle(bad):
    with pytest.raises(EvalSetError):
        validate_oracle({"type": "file_equals", "path": bad, "content": "x"},
                        "t-x")


def test_conflicting_oracle_files_rejected_at_validation():
    with pytest.raises(EvalSetError):
        validate_oracle(
            {"type": "command", "argv": ["python3", "verify.py"],
             "files": {"a": "x", "a/b": "y"}}, "t-x")


def test_oracle_overlay_of_candidate_file_still_works():
    verify = ("import pathlib, sys\n"
              "sys.exit(0 if pathlib.Path('data.txt').read_text() == 'oracle' else 1)\n")
    task = command_task(verify)
    task["oracle"]["files"]["data.txt"] = "oracle"
    ok, reason = grade_row(task, {"id": "t-cmd",
                                  "files": {"data.txt": "candidate"}})
    assert ok is True, reason


def test_non_utf8_files_raise_evalset_error(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"\xff\xfe\n")
    with pytest.raises(EvalSetError):
        load_set(bad)
    with pytest.raises(EvalSetError):
        load_results(bad)
    assert main(["validate", str(bad)]) == 1
    assert "INVALID:" in capsys.readouterr().err


def test_grade_results_validates_rows():
    tasks = [{"id": "t-eq", "prompt": "p", "category": "shell",
              "difficulty": "easy",
              "oracle": {"type": "equals", "expected": "x"}}]
    for rows in ([{"id": "t-eq", "output": 123}],
                 [{"id": "t-eq", "files": "nope"}],
                 [{"id": "t-eq", "files": {"a": 1}}],
                 [{"id": 123, "output": "x"}],
                 [{"id": "t-eq", "output": "x", "extra": 1}],
                 ["nope"]):
        with pytest.raises(EvalSetError):
            grade_results(tasks, rows)


def test_file_json_bool_is_not_int():
    task = {"id": "t-fj", "prompt": "p", "category": "json_transform",
            "difficulty": "easy",
            "oracle": {"type": "file_json", "path": "x.json", "expected": 1}}
    ok, _ = grade_row(task, {"id": "t-fj", "files": {"x.json": "true"}})
    assert ok is False
    ok, _ = grade_row(task, {"id": "t-fj", "files": {"x.json": "1"}})
    assert ok is True
    # Nested bool/int confusion is also a mismatch.
    task["oracle"]["expected"] = {"flag": True, "n": [1]}
    ok, _ = grade_row(task, {"id": "t-fj",
                             "files": {"x.json": json.dumps({"flag": 1, "n": [True]})}})
    assert ok is False


def test_command_output_exactly_at_cap_passes(monkeypatch):
    monkeypatch.setattr(evalset, "MAX_COMMAND_OUTPUT_BYTES", 4096)
    verify = "import sys\nsys.stdout.write('x' * 4096)\n"
    ok, reason = grade_row(command_task(verify), {"id": "t-cmd", "files": {}})
    assert ok is True, reason
