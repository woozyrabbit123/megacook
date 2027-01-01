"""Evalset command-oracle hardening (issue #277).

Candidate code runs by design (verify.py imports solution.py), so the
oracle subprocess must not inherit the grader's environment, its output
and lifetime must be bounded, and malformed candidate file maps must
fail the row instead of crashing grading or writing outside the temp dir.
"""
import json
import os
import shutil
import time

import pytest

from megacook.evalset import (
    EvalSetError,
    grade_results,
    grade_row,
    load_results,
    load_set,
    main,
    validate_set,
)


def command_task(verify="print('ok')\n", timeout_s=5, files=None, argv=None):
    oracle = {
        "type": "command",
        "argv": argv or ["python3", "verify.py"],
        "expect_exit": 0,
        "timeout_s": timeout_s,
        "files": {"verify.py": verify, **(files or {})},
    }
    return {"id": "t-cmd", "prompt": "p", "category": "code_fix",
            "difficulty": "easy", "oracle": oracle}


def test_candidate_code_cannot_see_grader_env(monkeypatch):
    monkeypatch.setenv("FAKE_PROVIDER_API_KEY", "dummy-secret-value")
    monkeypatch.setenv("PYTHONPATH", "/tmp/evil-injection")
    monkeypatch.setenv("HOME", "/nonexistent-grader-home")
    verify = (
        "import os, solution\n"
        "assert 'FAKE_PROVIDER_API_KEY' not in os.environ, 'secret leaked'\n"
        "assert 'PYTHONPATH' not in os.environ, 'pythonpath leaked'\n"
        "assert solution.X == 'absent'\n"
        "home = os.environ['HOME']\n"
        "assert home != '/nonexistent-grader-home' and os.path.isdir(home)\n"
        "assert os.path.isdir(os.environ['TMPDIR'])\n"
        "print('clean')\n"
    )
    row = {"id": "t-cmd", "files": {
        "solution.py": "import os\nX = os.environ.get('FAKE_PROVIDER_API_KEY', 'absent')\n"}}
    ok, reason = grade_row(command_task(verify), row)
    assert ok is True, reason


def test_oracle_path_drops_relative_entries(monkeypatch):
    monkeypatch.setenv("PATH", ".:relative/bin:/usr/bin:/bin:")
    verify = (
        "import os\n"
        "parts = os.environ['PATH'].split(':')\n"
        "assert parts and all(p.startswith('/') for p in parts), parts\n"
        "print('ok')\n"
    )
    ok, reason = grade_row(command_task(verify), {"id": "t-cmd", "files": {}})
    assert ok is True, reason


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_node_oracle_still_runs_with_scrubbed_env(monkeypatch):
    monkeypatch.setenv("FAKE_PROVIDER_API_KEY", "dummy-secret-value")
    task = command_task(
        files={"verify.js": (
            "if (process.env.FAKE_PROVIDER_API_KEY) process.exit(3);\n"
            "const s = require('./solution.js');\n"
            "if (s.add(2, 3) !== 5) process.exit(4);\n"
        )},
        argv=["node", "verify.js"],
    )
    del task["oracle"]["files"]["verify.py"]
    row = {"id": "t-cmd", "files": {"solution.js": "exports.add = (a, b) => a + b;\n"}}
    ok, reason = grade_row(task, row)
    assert ok is True, reason


@pytest.mark.parametrize("bad", [".", "./a.txt", "a//b.txt", "a/", "a/./b.txt",
                                 "../escape.txt", "/abs.txt", "a/../b.txt", "a\x00b"])
def test_bad_candidate_paths_fail_row_without_writing(bad, tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    ok, reason = grade_row(command_task(), {"id": "t-cmd", "files": {bad: "x"}})
    assert ok is False
    assert "path" in reason
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("files", [
    {"a": "x", "a/b": "y"},
    {"a/b": "y", "a": "x"},
    {"a/b/c": "y", "a/b": "x"},
])
def test_conflicting_candidate_paths_fail_row(files):
    ok, reason = grade_row(command_task(), {"id": "t-cmd", "files": files})
    assert ok is False and "conflicting" in reason


def test_cross_overlay_conflict_fails_row_but_same_path_overlay_wins():
    task = command_task("import solution\nassert solution.X == 1\n")
    ok, reason = grade_row(task, {"id": "t-cmd", "files": {"verify.py/evil": "x"}})
    assert ok is False and "conflicting" in reason
    # Oracle file replacing the candidate's same path is the documented overlay.
    row = {"id": "t-cmd", "files": {"solution.py": "X = 1\n", "verify.py": "raise SystemExit(9)\n"}}
    ok, reason = grade_row(task, row)
    assert ok is True, reason


def test_conflicting_oracle_files_rejected_at_validate():
    task = command_task(files={"a": "x", "a/b": "y"})
    with pytest.raises(EvalSetError, match="conflicting"):
        validate_set([task])


def test_conflicting_result_files_rejected_at_load(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps({"id": "t-1", "files": {"a": "x", "a/b": "y"}}) + "\n")
    with pytest.raises(EvalSetError, match="conflicting"):
        load_results(path)


def test_dot_paths_rejected_at_load_and_validate(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps({"id": "t-1", "files": {".": "x"}}) + "\n")
    with pytest.raises(EvalSetError, match="path"):
        load_results(path)
    task = {"id": "t-file", "prompt": "p", "category": "file_edit",
            "difficulty": "easy",
            "oracle": {"type": "file_equals", "path": "./a.txt", "content": "x"}}
    with pytest.raises(EvalSetError, match="path"):
        validate_set([task])


def test_output_flood_fails_promptly_and_bounded():
    verify = (
        "import sys\n"
        "chunk = 'x' * 65536\n"
        "for _ in range(100000):\n"
        "    sys.stdout.write(chunk); sys.stdout.flush()\n"
    )
    started = time.monotonic()
    ok, reason = grade_row(command_task(verify, timeout_s=30),
                           {"id": "t-cmd", "files": {}})
    elapsed = time.monotonic() - started
    assert ok is False and "output exceeded" in reason
    assert elapsed < 10, elapsed
    assert len(reason) < 500


def test_stderr_flood_also_capped():
    verify = (
        "import sys\n"
        "chunk = 'e' * 65536\n"
        "for _ in range(100000):\n"
        "    sys.stderr.write(chunk); sys.stderr.flush()\n"
    )
    ok, reason = grade_row(command_task(verify, timeout_s=30),
                           {"id": "t-cmd", "files": {}})
    assert ok is False and "output exceeded" in reason


def test_timeout_kills_process_group_grandchildren(tmp_path):
    marker = tmp_path / "grandchild-survived"
    inner = f"import time; time.sleep(2); open({str(marker)!r}, 'w').write('x')"
    verify = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {inner!r}])\n"
        "time.sleep(30)\n"
    )
    started = time.monotonic()
    ok, reason = grade_row(command_task(verify, timeout_s=1),
                           {"id": "t-cmd", "files": {}})
    elapsed = time.monotonic() - started
    assert ok is False and reason == "command timed out after 1s"
    assert elapsed < 5, elapsed
    time.sleep(2.5)
    assert not marker.exists(), "grandchild survived the oracle timeout"


def test_non_utf8_files_raise_evalset_error(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b'{"id": "t-1", "output": "\xff"}\n')
    with pytest.raises(EvalSetError, match="UTF-8"):
        load_results(bad)
    with pytest.raises(EvalSetError, match="UTF-8"):
        load_set(bad)
    assert main(["validate", str(bad)]) == 1
    assert "INVALID:" in capsys.readouterr().err


def test_grade_results_validates_row_shapes():
    tasks = [{"id": "t-eq", "prompt": "p", "category": "planning",
              "difficulty": "easy", "oracle": {"type": "equals", "expected": "ok"}}]
    with pytest.raises(EvalSetError, match="result #1"):
        grade_results(tasks, ["not-a-row"])
    with pytest.raises(EvalSetError, match="output must be a string"):
        grade_results(tasks, [{"id": "t-eq", "output": 5}])
    with pytest.raises(EvalSetError, match="conflicting"):
        grade_results(tasks, [{"id": "t-eq", "files": {"a": "x", "a/b": "y"}}])
    # Negative control: a well-formed row still grades.
    summary = grade_results(tasks, [{"id": "t-eq", "output": "ok"}])
    assert summary["passed"] == 1


def test_grade_row_rejects_non_string_output_and_files():
    task = {"id": "t-re", "prompt": "p", "category": "planning",
            "difficulty": "easy", "oracle": {"type": "regex", "pattern": "ok"}}
    ok, reason = grade_row(task, {"id": "t-re", "output": 5})
    assert ok is False and "output" in reason
    ok, reason = grade_row(command_task(), {"id": "t-cmd", "files": []})
    assert ok is False and "files" in reason
    ok, reason = grade_row(command_task(), {"id": "t-cmd", "files": {"a.py": 5}})
    assert ok is False and "content" in reason


def test_missing_oracle_binary_reports_not_found(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent-oracle-bin")
    task = command_task(argv=["node", "verify.js"],
                        files={"verify.js": "process.exit(0);\n"})
    del task["oracle"]["files"]["verify.py"]
    ok, reason = grade_row(task, {"id": "t-cmd", "files": {}})
    assert ok is False and reason == "command not found: node"


def test_normal_command_oracle_unchanged():
    task = command_task("import solution\nassert solution.add(2, 3) == 5\nprint('ok')\n")
    row = {"id": "t-cmd", "files": {"solution.py": "def add(a, b):\n    return a + b\n"}}
    assert grade_row(task, row) == (True, "ok")
    bad = {"id": "t-cmd", "files": {"solution.py": "def add(a, b):\n    return 0\n"}}
    ok, reason = grade_row(task, bad)
    assert ok is False and reason.startswith("command exit 1 != 0: ")
    assert "AssertionError" in reason
