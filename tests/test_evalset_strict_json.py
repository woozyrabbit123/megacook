"""Strict, bounded JSON loading for the eval grader (issue #346).

Duplicate keys must never last-wins (a wrong candidate answer was passing
a file_json oracle), NaN/Infinity are not JSON, deep nesting must fail
cleanly instead of crashing the grader, and set/results files are read
bounded without following planted links.
"""
import json
import os

import pytest

from megacook import evalset
from megacook.evalset import EvalSetError, grade_results, grade_row, load_results, load_set

TASK = {
    "id": "abc-task",
    "prompt": "p",
    "category": "shell",
    "difficulty": "easy",
    "oracle": {"type": "equals", "expected": "x"},
}


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_duplicate_keys_in_set_line_rejected(tmp_path):
    line = ('{"id":"abc-task","id":"xyz-task","prompt":"p","category":"shell",'
            '"difficulty":"easy","oracle":{"type":"equals","expected":"x"}}')
    with pytest.raises(EvalSetError, match="duplicate"):
        load_set(_write(tmp_path / "s.jsonl", line + "\n"))


def test_duplicate_keys_in_results_line_rejected(tmp_path):
    line = '{"id":"abc-task","output":"wrong","output":"x"}'
    with pytest.raises(EvalSetError, match="duplicate"):
        load_results(_write(tmp_path / "r.jsonl", line + "\n"))


def test_duplicate_keys_in_candidate_file_json_do_not_pass():
    task = {**TASK, "oracle": {"type": "file_json", "path": "a.json",
                                "expected": {"a": 1}}}
    ok, reason = grade_row(task, {"id": "abc-task",
                                  "files": {"a.json": '{"a": 2, "a": 1}'}})
    assert not ok
    assert "not valid JSON" in reason


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_json_constants_in_set_rejected(tmp_path, constant):
    task = {**TASK, "oracle": {"type": "file_json", "path": "a.json",
                               "expected": 0}}
    line = json.dumps(task).replace('"expected": 0', f'"expected": {constant}')
    with pytest.raises(EvalSetError):
        load_set(_write(tmp_path / "s.jsonl", line + "\n"))


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_json_constants_in_candidate_file_fail_row(constant):
    task = {**TASK, "oracle": {"type": "file_json", "path": "a.json",
                               "expected": {"a": 1}}}
    ok, reason = grade_row(task, {"id": "abc-task",
                                  "files": {"a.json": '{"a": %s}' % constant}})
    assert not ok
    assert "not valid JSON" in reason


def test_deep_nesting_in_candidate_file_fails_row_not_grader():
    task = {**TASK, "oracle": {"type": "file_json", "path": "a.json",
                               "expected": {}}}
    deep = "[" * 10000 + "]" * 10000
    ok, reason = grade_row(task, {"id": "abc-task", "files": {"a.json": deep}})
    assert not ok
    assert "not valid JSON" in reason


def test_deep_nesting_in_set_line_is_evalset_error(tmp_path):
    line = ('{"id":"abc-task","prompt":"p","category":"shell",'
            '"difficulty":"easy","oracle":{"type":"file_json","path":"a.json",'
            '"expected":' + "[" * 10000 + "]" * 10000 + "}}")
    with pytest.raises(EvalSetError):
        load_set(_write(tmp_path / "s.jsonl", line + "\n"))


def test_symlinked_set_file_refused(tmp_path):
    real = _write(tmp_path / "real.jsonl", json.dumps(TASK) + "\n")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    with pytest.raises(EvalSetError):
        load_set(link)


def test_hardlinked_results_file_refused(tmp_path):
    real = _write(tmp_path / "real.jsonl", '{"id":"abc-task","output":"x"}\n')
    link = tmp_path / "link.jsonl"
    os.link(real, link)
    with pytest.raises(EvalSetError):
        load_results(link)


def test_fifo_set_file_refused_without_hanging(tmp_path):
    fifo = tmp_path / "fifo.jsonl"
    os.mkfifo(fifo)
    with pytest.raises(EvalSetError):
        load_set(fifo)


def test_oversized_set_file_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(evalset, "MAX_JSONL_BYTES", 64)
    with pytest.raises(EvalSetError, match="cap|exceeds"):
        load_set(_write(tmp_path / "s.jsonl", json.dumps(TASK) + "\n"))


def test_missing_file_still_file_not_found(tmp_path):
    with pytest.raises(EvalSetError, match="file not found"):
        load_set(tmp_path / "nope.jsonl")


def test_non_utf8_set_file_rejected(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_bytes(b'{"id": "abc-task", "prompt": "\xff"}\n')
    with pytest.raises(EvalSetError):
        load_set(path)


def test_newline_task_id_rejected():
    with pytest.raises(EvalSetError, match="id must match"):
        evalset.validate_set([{**TASK, "id": "abc-task\n"}])


def test_well_formed_set_and_results_unchanged(tmp_path):
    tasks = load_set(_write(tmp_path / "s.jsonl", json.dumps(TASK) + "\n"))
    rows = load_results(_write(tmp_path / "r.jsonl",
                                '{"id":"abc-task","output":"x"}\n'))
    summary = grade_results(tasks, rows)
    assert summary["passed"] == 1 and summary["total"] == 1


def test_shipped_eval_set_still_validates():
    from pathlib import Path
    shipped = Path(__file__).resolve().parent.parent / "eval" / "sets" / "nightly-v1.jsonl"
    tasks = load_set(shipped)
    assert tasks


@pytest.mark.parametrize("literal", ["1e999", "-1e999", "2e999"])
def test_overflow_float_in_set_rejected(tmp_path, literal):
    # Milk review #365: parse_constant only sees literal Infinity; 1e999
    # overflowed to inf and a distinct 2e999 candidate compared equal.
    task = {**TASK, "oracle": {"type": "file_json", "path": "a.json",
                               "expected": 0}}
    line = json.dumps(task).replace('"expected": 0', f'"expected": {literal}')
    with pytest.raises(EvalSetError):
        load_set(_write(tmp_path / "s.jsonl", line + "\n"))


@pytest.mark.parametrize("literal", ["1e999", "-1e999"])
def test_overflow_float_in_candidate_fails_row(literal):
    task = {**TASK, "oracle": {"type": "file_json", "path": "a.json",
                               "expected": {"a": 1}}}
    ok, _ = grade_row(task, {"id": "abc-task",
                             "files": {"a.json": '{"a": %s}' % literal}})
    assert not ok


def test_lone_surrogate_in_set_rejected_paired_ok(tmp_path):
    line = ('{"id":"abc-task","prompt":"\\ud800","category":"shell",'
            '"difficulty":"easy","oracle":{"type":"equals","expected":"x"}}')
    with pytest.raises(EvalSetError):
        load_set(_write(tmp_path / "s.jsonl", line + "\n"))
    paired = line.replace("\\ud800", "\\ud83d\\ude00")
    assert load_set(_write(tmp_path / "s2.jsonl", paired + "\n"))


def test_lone_surrogate_results_path_and_content_fail_cleanly(tmp_path):
    with pytest.raises(EvalSetError):
        load_results(_write(tmp_path / "r.jsonl",
                            '{"id":"abc-task","files":{"\\ud800.py":"x"}}\n'))
    # Python-API path (no file load): grade_row must fail the row, not raise.
    task = {**TASK, "oracle": {"type": "command",
                               "argv": ["python3", "-c", "pass"]}}
    ok, _ = grade_row(task, {"id": "abc-task",
                             "files": {"\ud800.py": "x"}})
    assert not ok
    ok, _ = grade_row(task, {"id": "abc-task",
                             "files": {"a.py": "\ud800"}})
    assert not ok
