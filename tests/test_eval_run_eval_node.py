"""Node-test invocation in eval/run_eval.py (Node 24 portability).

Node 24 rejects a directory argument to ``node --test`` (it treats the path as a
file and fails with MODULE_NOT_FOUND / zero tests). The eval harness must hand
Node explicit test file paths, exactly like council/verify.py does.
"""
import importlib.util
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_run_eval():
    spec = importlib.util.spec_from_file_location(
        "eval_run_eval_under_test", REPO / "eval" / "run_eval.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _task(tmp_path):
    grade = tmp_path / "grade" / "grade.test.mjs"
    grade.parent.mkdir(parents=True, exist_ok=True)
    grade.write_text("// grader\n", encoding="utf-8")
    return {"_dir": tmp_path, "grader": {"test": "grade/grade.test.mjs"}}


def _fake_run(calls, tap):
    def fake(args, **kwargs):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout=tap, stderr="")

    return fake


TAP_ONE_OK = "TAP version 13\n1..1\nok 1 - passes\n"


def test_grade_node_test_passes_explicit_files_not_directory(tmp_path, monkeypatch):
    mod = _load_run_eval()
    workdir = tmp_path / "workdir"
    tests = workdir / "tests"
    (tests / "nested").mkdir(parents=True)
    (tests / "habits.test.mjs").write_text("// baseline\n", encoding="utf-8")
    (tests / "nested" / "extra.test.js").write_text("// baseline\n", encoding="utf-8")
    (tests / "helper.mjs").write_text("// not a test file\n", encoding="utf-8")

    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run(calls, TAP_ONE_OK))

    mod.grade_node_test(_task(tmp_path), workdir, tmp_path / "artifacts", 30)

    assert calls, "node --test was not invoked"
    args = calls[0]
    assert args[:3] == ["node", "--test", "--test-reporter=tap"]
    passed = args[3:]
    # No directory argument (Node 24 break), only explicit *.test.* files.
    assert "tests" not in passed
    assert "tests/" not in passed
    assert passed[0] == "tests/habits.test.mjs"
    assert passed[1] == "tests/nested/extra.test.js"
    assert "tests/helper.mjs" not in passed
    assert passed[-1] == str(tmp_path / "grade" / "grade.test.mjs")


def test_grade_node_test_missing_tests_dir_still_errors(tmp_path, monkeypatch):
    mod = _load_run_eval()
    workdir = tmp_path / "workdir"
    workdir.mkdir()

    calls = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_run(calls, TAP_ONE_OK))

    info = mod.grade_node_test(_task(tmp_path), workdir, tmp_path / "artifacts", 30)

    assert any("tests/ directory missing" in e for e in info["errors"])
    # The grader path is still handed to node so grading can run.
    assert calls[0][-1] == str(tmp_path / "grade" / "grade.test.mjs")
