"""Loader/validator error echoes must be bounded and escaped.

A hostile eval set or results file (up to the 64 MiB JSONL cap) must not
make EvalSetError messages -- printed to stderr by main() -- echo megabytes
of attacker text, raw ESC/newline terminal escapes, or lone surrogates, and
hostile JSON (deep nesting, huge ints) must fail as EvalSetError, not as an
uncaught RecursionError/ValueError traceback.
"""
import json
import os

import pytest

from megacook.evalset import (
    EvalSetError,
    grade_results,
    grade_row,
    load_results,
    load_set,
    main,
    validate_oracle,
    validate_set,
)

HUGE = "A" * 100_000
ESC = "\x1b[31mRED\x1b[0m\nforged"
SURROGATE = "bad\ud800id"


def task(**kw):
    base = {"id": "t-ok", "prompt": "p", "category": "shell",
            "difficulty": "easy", "oracle": {"type": "equals", "expected": "x"}}
    base.update(kw)
    return base


def error_of(fn):
    with pytest.raises(EvalSetError) as excinfo:
        fn()
    return str(excinfo.value)


def assert_bounded_escaped(msg, limit=600):
    assert len(msg) < limit, len(msg)
    assert "\x1b" not in msg
    assert "\n" not in msg
    msg.encode("utf-8")  # no lone surrogates


def test_huge_task_id_echo_bounded():
    assert_bounded_escaped(error_of(lambda: validate_set([{"id": HUGE}])))
    assert_bounded_escaped(error_of(lambda: validate_set([{"id": [HUGE]}])))


def test_esc_and_surrogate_task_id_escaped():
    msg = error_of(lambda: validate_set([{"id": ESC}]))
    assert_bounded_escaped(msg)
    assert "\\x1b" in msg
    msg = error_of(lambda: validate_set([{"id": SURROGATE}]))
    assert_bounded_escaped(msg)
    assert "\\ud800" in msg


def test_deep_nested_task_id_does_not_crash():
    deep = []
    cur = deep
    for _ in range(5000):
        nxt = []
        cur.append(nxt)
        cur = nxt
    assert_bounded_escaped(error_of(lambda: validate_set([{"id": deep}])))


def test_huge_category_difficulty_and_oracle_type_bounded():
    assert_bounded_escaped(error_of(lambda: validate_set([task(category=HUGE)])))
    assert_bounded_escaped(error_of(lambda: validate_set([task(category=[HUGE])])))
    assert_bounded_escaped(error_of(lambda: validate_set([task(difficulty={HUGE: 1})])))
    assert_bounded_escaped(error_of(lambda: validate_oracle({"type": HUGE}, "t-ok")))
    assert_bounded_escaped(error_of(lambda: validate_oracle({"type": [HUGE]}, "t-ok")))
    assert_bounded_escaped(error_of(lambda: validate_oracle({"type": "nope"}, HUGE)))
    assert_bounded_escaped(error_of(lambda: validate_oracle({"type": "nope"}, ESC)))


def test_huge_int_category_does_not_crash():
    assert_bounded_escaped(error_of(lambda: validate_set([task(category=10 ** 100000)])))


def test_unknown_fields_bounded_by_size_and_count():
    msg = error_of(lambda: validate_set(
        [task(**{HUGE + str(i): 1 for i in range(50)})]))
    assert_bounded_escaped(msg, limit=2500)
    msg = error_of(lambda: validate_set(
        [task(**{f"k{i:06d}": 1 for i in range(20000)})]))
    assert_bounded_escaped(msg, limit=2500)
    assert "more" in msg
    msg = error_of(lambda: validate_oracle(
        {"type": "equals", "expected": "x", HUGE: 1}, "t-ok"))
    assert_bounded_escaped(msg, limit=2500)


def test_huge_oracle_values_bounded():
    cases = [
        {"type": "regex", "pattern": "(" + HUGE},
        {"type": "regex", "pattern": "x", "forbidden": ["(" + HUGE]},
        {"type": "command", "argv": [HUGE]},
        {"type": "file_equals", "path": "../" + HUGE, "content": "x"},
        {"type": "command", "argv": ["python3", "v.py"],
         "files": {HUGE: "x", HUGE + "/b": "y"}},
    ]
    for oracle in cases:
        assert_bounded_escaped(
            error_of(lambda o=oracle: validate_oracle(o, "t-ok")))


def test_deep_and_huge_int_json_fail_as_evalset_error(tmp_path):
    deep = tmp_path / "deep.jsonl"
    deep.write_text("[" * 100000 + "]" * 100000 + "\n")
    assert_bounded_escaped(error_of(lambda: load_set(deep)))
    assert_bounded_escaped(error_of(lambda: load_results(deep)))
    bigint = tmp_path / "bigint.jsonl"
    bigint.write_text('{"id": ' + "9" * 100000 + "}\n")
    assert_bounded_escaped(error_of(lambda: load_set(bigint)))
    assert main(["validate", str(deep)]) == 1
    assert main(["validate", str(bigint)]) == 1


def test_hostile_ids_via_json_file_bounded_and_escaped(tmp_path):
    huge = tmp_path / "huge.jsonl"
    huge.write_text(json.dumps({"id": "A" * 1_000_000}) + "\n")
    assert_bounded_escaped(error_of(lambda: load_set(huge)))
    esc = tmp_path / "esc.jsonl"
    esc.write_text('{"id": "\\u001b[31mX\\nforged"}\n')
    msg = error_of(lambda: load_set(esc))
    assert_bounded_escaped(msg)
    assert "\\x1b" in msg
    sur = tmp_path / "sur.jsonl"
    sur.write_text('{"id": "bad\\ud800id"}\n')
    msg = error_of(lambda: load_set(sur))
    assert_bounded_escaped(msg)
    assert "\\ud800" in msg
    assert main(["validate", str(sur)]) == 1


def test_hostile_paths_fail_cleanly(tmp_path):
    assert_bounded_escaped(error_of(lambda: load_set(tmp_path / HUGE)))
    msg = error_of(lambda: load_set(tmp_path / ESC))
    assert_bounded_escaped(msg)
    assert_bounded_escaped(error_of(lambda: load_set("bad\ud800.jsonl")))
    assert_bounded_escaped(error_of(lambda: load_set("a\x00b.jsonl")))


def test_symlink_and_fifo_handling(tmp_path):
    real = tmp_path / "real.jsonl"
    real.write_text(json.dumps(task()) + "\n")
    link = tmp_path / "link.jsonl"
    os.symlink(real, link)
    assert len(load_set(link)) == 1
    dangling = tmp_path / "dangling.jsonl"
    os.symlink(tmp_path / "missing.jsonl", dangling)
    assert_bounded_escaped(error_of(lambda: load_set(dangling)))
    fifo = tmp_path / "fifo.jsonl"
    os.mkfifo(fifo)
    assert_bounded_escaped(error_of(lambda: load_set(fifo)))


def test_results_echoes_bounded(tmp_path):
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps({"id": "t-ok", HUGE: 1}) + "\n")
    assert_bounded_escaped(error_of(lambda: load_results(extra)), limit=2500)
    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps({"id": HUGE}) + "\n" + json.dumps({"id": HUGE}) + "\n")
    assert_bounded_escaped(error_of(lambda: load_results(dup)))
    badpath = tmp_path / "badpath.jsonl"
    badpath.write_text(json.dumps(
        {"id": "t-ok", "files": {"../" + HUGE: "x"}}) + "\n")
    assert_bounded_escaped(error_of(lambda: load_results(badpath)))


def test_grade_results_unknown_and_duplicate_ids_bounded():
    msg = error_of(lambda: grade_results(
        [task()], [{"id": HUGE + str(i)} for i in range(50)]))
    assert_bounded_escaped(msg, limit=2500)
    assert "more" in msg
    assert_bounded_escaped(error_of(lambda: grade_results(
        [task()], [{"id": HUGE}, {"id": HUGE}])))


def test_grade_row_reasons_bounded():
    cases = [
        (task(oracle={"type": "regex", "pattern": HUGE}),
         {"id": "t-ok", "output": "no"}),
        (task(oracle={"type": "contains", "all": [HUGE]}),
         {"id": "t-ok", "output": "no"}),
        (task(oracle={"type": "file_equals", "path": HUGE, "content": "x"}),
         {"id": "t-ok", "files": {}}),
    ]
    for t, row in cases:
        ok, reason = grade_row(t, row)
        assert ok is False
        assert_bounded_escaped(reason)


def test_grade_row_hostile_file_json_fails_row_not_crashes():
    t = task(oracle={"type": "file_json", "path": "x.json", "expected": 1})
    for content in ("[" * 100000 + "]" * 100000, "9" * 100000):
        ok, reason = grade_row(t, {"id": "t-ok", "files": {"x.json": content}})
        assert ok is False
        assert_bounded_escaped(reason)


def test_small_messages_unchanged():
    assert error_of(lambda: validate_set([task(category="unknown")])) == \
        "task t-ok: invalid category 'unknown'"
    assert error_of(lambda: validate_set([task(extra=1)])) == \
        "task t-ok: unknown field(s) ['extra']"
    assert error_of(lambda: validate_oracle({"type": "model_judge"}, "t-ok")) == \
        "task t-ok: oracle has unknown type 'model_judge'"
    assert error_of(lambda: validate_set([task(), task()])) == \
        "duplicate task id 't-ok'"
