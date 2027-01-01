"""Council scoreboard must fail closed on planted/corrupt/forged rows.

The scoreboard drives the roll-up's keep/drop and routing recommendations,
so a symlinked/FIFO/oversized file, duplicate JSON keys (last-wins can flip
``winner``), NaN/Infinity scores, or a winner that contradicts the recorded
scores must never be silently trusted or crash the roll-up with a raw
KeyError/TypeError/RecursionError.
"""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council import common, rollup  # noqa: E402

VALID_LINE = '{"task_id": "t1", "winner": "tie", "score": {"solo": 1.0, "council": 1.0}}\n'


def _row(**over):
    row = {
        "task_id": "t1", "task_type": "bug", "ts": "2026-12-30T06:00:00Z",
        "winner": "council", "agree": False,
        "score": {"solo": 0.5, "council": 1.0},
        "calls_used": {"solo": 1, "council": 3, "grader": 1, "total": 5},
        "time_s": {"solo": 2.0, "council": 6.0, "grader": 1.0, "total": 9.0},
        "verification": {"proposal": {"score": 0.5}},
        "council": {"falsifier": {"verdict": "SOUND"}, "arbiter_changed": True},
        "grader": {"agrees_with_evidence": True},
        "models": {"solo": "A", "proposer": "A", "falsifier": "B",
                   "arbiter": "C", "grader": "D"},
    }
    row.update(over)
    return row


# ---------------------------------------------------------------- read_rows

def test_read_rows_missing_is_empty_and_valid_rows_load(tmp_path):
    assert common.read_rows(tmp_path / "nope.jsonl") == []
    p = tmp_path / "sb.jsonl"
    p.write_text("\n" + VALID_LINE + "\n", encoding="utf-8")
    assert common.read_rows(p)[0]["task_id"] == "t1"


def test_read_rows_refuses_symlink(tmp_path):
    target = tmp_path / "target.jsonl"
    target.write_text(VALID_LINE, encoding="utf-8")
    link = tmp_path / "sb.jsonl"
    link.symlink_to(target)
    with pytest.raises(common.ScoreboardError):
        common.read_rows(link)


def test_read_rows_refuses_fifo_without_blocking(tmp_path):
    fifo = tmp_path / "sb.jsonl"
    os.mkfifo(fifo)
    with pytest.raises(common.ScoreboardError):
        common.read_rows(fifo)


def test_read_rows_refuses_oversized(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "MAX_SCOREBOARD_BYTES", 32)
    p = tmp_path / "sb.jsonl"
    p.write_text(VALID_LINE, encoding="utf-8")
    with pytest.raises(common.ScoreboardError):
        common.read_rows(p)


@pytest.mark.parametrize("line", [
    '{"task_id": "t1", "winner": "solo", "winner": "council"}',   # duplicate key flips winner
    '{"task_id": "t1", "score": {"solo": NaN, "council": 1.0}}',
    '{"task_id": "t1", "score": {"solo": Infinity, "council": 1.0}}',
    '{"task_id": "t1", "score": {"solo": -Infinity, "council": 1.0}}',
    '["not", "an", "object"]',
    '"just a string"',
    '{"task_id": "t1", ',                                          # truncated
    '{"nested": {"a": 1, "a": 2}}',                                # nested duplicate
])
def test_read_rows_refuses_corrupt_lines(tmp_path, line):
    p = tmp_path / "sb.jsonl"
    p.write_text(VALID_LINE + line + "\n", encoding="utf-8")
    with pytest.raises(common.ScoreboardError) as exc:
        common.read_rows(p)
    assert "2" in str(exc.value)  # line number named


def test_read_rows_refuses_non_utf8_and_deep_nesting(tmp_path):
    p = tmp_path / "sb.jsonl"
    p.write_bytes(b'{"task_id": "\xff"}\n')
    with pytest.raises(common.ScoreboardError):
        common.read_rows(p)
    p.write_text('{"a": ' + "[" * 5000 + "]" * 5000 + "}\n", encoding="utf-8")
    with pytest.raises(common.ScoreboardError):
        common.read_rows(p)


# --------------------------------------------------------------- append_row

def test_append_row_roundtrip(tmp_path):
    p = tmp_path / "sub" / "sb.jsonl"
    common.append_row(p, {"task_id": "t1", "winner": "tie"})
    common.append_row(p, {"task_id": "t2", "winner": "solo"})
    assert [r["task_id"] for r in common.read_rows(p)] == ["t1", "t2"]


def test_append_row_refuses_symlink_and_leaves_target_untouched(tmp_path):
    target = tmp_path / "target.jsonl"
    target.write_text(VALID_LINE, encoding="utf-8")
    link = tmp_path / "sb.jsonl"
    link.symlink_to(target)
    with pytest.raises(common.ScoreboardError):
        common.append_row(link, {"task_id": "evil"})
    assert target.read_text(encoding="utf-8") == VALID_LINE


def test_append_row_refuses_fifo_without_blocking(tmp_path):
    fifo = tmp_path / "sb.jsonl"
    os.mkfifo(fifo)
    with pytest.raises(common.ScoreboardError):
        common.append_row(fifo, {"task_id": "t1"})


@pytest.mark.parametrize("row", [
    {"task_id": "t1", "score": float("nan")},
    {"task_id": "t1", "nested": {"x": float("inf")}},
    ["not", "a", "dict"],
    "nope",
    None,
])
def test_append_row_refuses_unserialisable_rows_and_writes_nothing(tmp_path, row):
    p = tmp_path / "sb.jsonl"
    with pytest.raises((common.ScoreboardError, ValueError, TypeError)):
        common.append_row(p, row)
    assert not p.exists()


def test_canonical_json_refuses_non_finite():
    with pytest.raises(ValueError):
        common.canonical_json({"x": math.nan})


def test_parse_json_answer_refuses_non_finite_and_duplicate_keys():
    for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}'):
        obj, err = common.parse_json_answer(text)
        assert obj is None and err, text


# ------------------------------------------------------------------ rollup

def test_rollup_valid_row_still_scores():
    r = rollup.build_rollup([_row()])
    assert r["totals"]["council_wins"] == 1


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(winner="solo"),                       # contradicts scores
    lambda r: r.update(winner="tie"),                        # contradicts scores
    lambda r: r.update(winner="nobody"),
    lambda r: r.pop("winner"),
    lambda r: r.pop("task_id"),
    lambda r: r.update(task_id=""),
    lambda r: r.update(task_id=7),
    lambda r: r.update(ts=123),
    lambda r: r.update(score={"solo": float("nan"), "council": 1.0}),
    lambda r: r.update(score={"solo": 0.5, "council": float("inf")}),
    lambda r: r.update(score={"solo": -0.1, "council": 1.0}),
    lambda r: r.update(score={"solo": 0.5, "council": 1.5}),
    lambda r: r.update(score={"solo": True, "council": 1.0}),
    lambda r: r.update(score={"solo": 0.5}),
    lambda r: r.update(score="high"),
    lambda r: r.pop("score"),
    lambda r: r.update(calls_used={"solo": -1, "council": 3, "grader": 1}),
    lambda r: r.update(calls_used={"solo": True, "council": 3, "grader": 1}),
    lambda r: r.update(calls_used={"solo": 1.5, "council": 3, "grader": 1}),
    lambda r: r.update(time_s={"solo": -2.0, "council": 6.0, "grader": 1.0}),
    lambda r: r.update(time_s={"solo": float("inf"), "council": 6.0, "grader": 1.0}),
    lambda r: r.update(models={"solo": 42}),
    lambda r: r.update(served_by_mismatches=["falsifier"]),
    lambda r: r.update(agree="yes"),
    lambda r: r.update(grader="yes"),
    lambda r: r.update(verification={"proposal": {"score": float("nan")}}),
    lambda r: r.update(council={"falsifier": {"verdict": 3}, "arbiter_changed": True}),
])
def test_rollup_refuses_forged_or_malformed_rows(mutate):
    row = copy.deepcopy(_row())
    mutate(row)
    with pytest.raises(ValueError):
        rollup.build_rollup([row])


def test_rollup_refuses_non_dict_rows():
    with pytest.raises(ValueError):
        rollup.build_rollup([["not", "a", "row"]])
    with pytest.raises(ValueError):
        rollup.build_rollup("not rows")
