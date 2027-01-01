"""#274: consult ledger rows validate fail-closed on write, load and reporting.

Corrupt state must never inflate hit rates, be silently coerced, or crash
reporting with a raw exception -- it raises UsageError (``path:line`` on disk).
"""
import json
import os
from unittest import mock

import pytest

from megacook.consult import ledger
from megacook.consult.errors import UsageError


def _row(**kw):
    base = {"ts": "2026-12-30T21:00:00Z", "id": "c1", "item": "thing",
            "question": "Should we ship it?",
            "surfaces": [{"name": "perplexity", "role": "attack"},
                         {"name": "grok", "role": "propose"}],
            "rounds": 1, "result": "unresolved", "changed": [], "hit_for": [],
            "verified": False, "note": ""}
    base.update(kw)
    return base


@pytest.mark.parametrize("kw", [
    {"verified": "false"}, {"verified": 1}, {"verified": "true"},
    {"rounds": float("nan")}, {"rounds": float("inf")}, {"rounds": True},
    {"rounds": -3}, {"rounds": 0}, {"rounds": 1.9}, {"rounds": "3"},
    {"changed": "x.py"}, {"changed": [42]}, {"changed": [""]},
    {"hit_for": "grok"}, {"hit_for": [None]}, {"hit_for": ["grok", "grok"]},
    {"ts": 123}, {"ts": {"x": 1}}, {"id": 42}, {"id": "  "},
    {"question": ["q"]}, {"item": {"a": 1}}, {"note": 7},
    {"result": 3},
    {"surfaces": [{"name": "grok", "role": "propose"},
                  {"name": "grok", "role": "attack"}]},
    {"surfaces": [{"name": 42, "role": "propose"}]},
    {"surfaces": [{"name": "grok", "role": "propose", "extra": 1}]},
    {"surfaces": ["grok"]},
    {"unknown_key": 1},
])
def test_validate_row_rejects_malformed_rows(kw):
    with pytest.raises(UsageError):
        ledger.validate_row(_row(**kw))


def test_validate_row_keeps_defaults_for_missing_optional_fields():
    row = _row()
    for key in ("ts", "item", "note", "rounds", "changed", "hit_for", "verified"):
        del row[key]
    clean = ledger.validate_row(row)
    assert clean["rounds"] == 1 and clean["changed"] == [] and clean["hit_for"] == []
    assert clean["verified"] is False and clean["item"] == "" and clean["note"] == ""
    assert clean["ts"].endswith("Z")
    # A well-formed row round-trips unchanged.
    assert ledger.validate_row(_row()) == _row()


def test_verified_false_string_cannot_satisfy_the_verified_gate():
    with pytest.raises(UsageError, match="verified must be true or false"):
        ledger.validate_row(_row(result="verified-change", verified="false",
                                 hit_for=["grok"]))


def test_load_rows_reports_corrupt_rows_with_file_and_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    good = json.dumps(_row(id="a"))
    for bad in (_row(id="b", verified="false"),
                _row(id="b", hit_for="grok"),
                _row(id="b", rounds="3"),
                _row(id="b", extra=1)):
        path.write_text(good + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(UsageError) as exc:
            ledger.load_rows(path)
        assert f"{path}:2:" in str(exc.value)


def test_load_rows_rejects_non_utf8_with_file_and_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_bytes(json.dumps(_row()).encode() + b"\n\xff\xfe\n")
    with pytest.raises(UsageError) as exc:
        ledger.load_rows(path)
    assert f"{path}:2: invalid UTF-8" in str(exc.value)


def test_reporting_validates_caller_supplied_rows():
    for report in (ledger.summary, ledger.hit_rates, ledger.daily_line):
        with pytest.raises(UsageError):
            report(["nope"])
        with pytest.raises(UsageError):
            report([_row(verified="false", result="verified-change",
                         hit_for=["grok"])])
        with pytest.raises(UsageError):
            report([_row(hit_for="grok", result="verified-change", verified=True)])
        with pytest.raises(UsageError):
            report("not-a-list")
    with pytest.raises(UsageError):
        ledger.daily_line([_row()], day=20261230)


def test_well_formed_ledger_hit_rates_unchanged(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1"), path=path)
    ledger.append_row(_row(id="c2", result="verified-change", verified=True,
                           changed=["x.py"], hit_for=["grok"]), path=path)
    rows = ledger.load_rows(path)
    assert ledger.hit_rates(rows)["grok"] == {"consults": 2, "hits": 1, "rate": 0.5}
    info = ledger.summary(rows)
    assert info["consults"] == 2 and info["hits"] == 1 and info["best_win"] == ["x.py"]
    assert "1 verified hits" in ledger.daily_line(path=path)


def test_append_row_refuses_a_symlinked_ledger(tmp_path):
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("sentinel\n", encoding="utf-8")
    link = tmp_path / "ledger.jsonl"
    link.symlink_to(target)
    with pytest.raises(UsageError, match="symlinked ledger"):
        ledger.append_row(_row(), path=link)
    assert target.read_text(encoding="utf-8") == "sentinel\n"


def test_append_row_refuses_a_non_regular_ledger(tmp_path):
    fifo = tmp_path / "ledger.jsonl"
    os.mkfifo(fifo)
    # Opening a fifo O_WRONLY would block; patch os.open to hand back a
    # directory fd instead so the fstat regular-file check is what fires.
    dir_fd = os.open(tmp_path, os.O_RDONLY)
    real_open = os.open
    calls = []

    def fake_open(path, flags, mode=0o777):
        calls.append(path)
        # First open is the directory lock; the ledger open gets the dir fd.
        return real_open(path, flags, mode) if len(calls) == 1 else dir_fd

    # append_row takes ownership of the fd it opens and closes it.
    with mock.patch.object(ledger.os, "open", side_effect=fake_open):
        with pytest.raises(UsageError, match="not a regular file"):
            ledger.append_row(_row(), path=fifo)


def test_append_row_loops_until_the_whole_line_is_written(tmp_path):
    path = tmp_path / "ledger.jsonl"
    real_write = os.write

    def short_write(fd, data):
        return real_write(fd, bytes(data[:5]))

    with mock.patch.object(ledger.os, "write", side_effect=short_write):
        ledger.append_row(_row(), path=path)
    rows = ledger.load_rows(path)
    assert len(rows) == 1 and rows[0]["id"] == "c1"


def test_append_row_short_write_zero_is_an_error(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with mock.patch.object(ledger.os, "write", return_value=0):
        with pytest.raises(OSError, match="short write"):
            ledger.append_row(_row(), path=path)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"),
                                 True, "now", 10 ** 30, -10 ** 18])
def test_utc_now_and_make_id_reject_bad_timestamps(bad):
    with pytest.raises(UsageError):
        ledger.utc_now(bad)
    with pytest.raises(UsageError):
        ledger.make_id(bad)
    assert ledger.utc_now(0) == "1970-01-01T00:00:00Z"
    assert ledger.make_id(0).startswith("0101-000000-")


def test_record_outcome_rejects_coerced_verified_and_bad_id(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(), path=path)
    with pytest.raises(UsageError, match="verified must be true or false"):
        ledger.record_outcome("c1", result="verified-change", verified="yes",
                              hit_for=["grok"], path=path)
    with pytest.raises(UsageError, match="consult id"):
        ledger.record_outcome(42, result="rejected", path=path)
    # The single-name hit_for convenience still works via record_outcome.
    updated = ledger.record_outcome("c1", result="verified-change", verified=True,
                                    changed=["x.py"], hit_for="grok", path=path)
    assert updated["hit_for"] == ["grok"]
