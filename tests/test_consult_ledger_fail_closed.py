"""#367: consult ledger file handling fails closed on planted/corrupt state.

``append_row`` already refused a symlinked/non-regular ledger, but
``load_rows`` followed symlinks, blocked on FIFOs, buffered unbounded
input, let duplicate JSON keys rewrite a row last-wins and crashed raw
(``RecursionError``) on deeply nested JSON.  ``append_row`` also wrote
through hardlinks, left a loose-permission ledger at 0644, and crashed
raw (``UnicodeEncodeError``) on a lone-surrogate row that validation had
accepted.  All of these must raise ``UsageError`` and write nothing.
"""
import json
import os
import signal

import pytest

from megacook.consult import ledger
from megacook.consult.errors import UsageError


def _row(**kw):
    base = {"ts": "2026-12-30T21:00:00Z", "id": "c1", "item": "thing",
            "question": "Should we ship it?",
            "surfaces": [{"name": "grok", "role": "propose"}],
            "rounds": 1, "result": "unresolved", "changed": [], "hit_for": [],
            "verified": False, "note": ""}
    base.update(kw)
    return base


def test_load_rows_refuses_symlinked_ledger(tmp_path):
    target = tmp_path / "elsewhere.jsonl"
    ledger.append_row(_row(), path=target)
    link = tmp_path / "ledger.jsonl"
    link.symlink_to(target)
    with pytest.raises(UsageError, match="symlinked ledger"):
        ledger.load_rows(link)
    with pytest.raises(UsageError, match="symlinked ledger"):
        ledger.record_outcome("c1", result="rejected", path=link)


def test_load_rows_refuses_hardlinked_ledger(tmp_path):
    target = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(), path=target)
    hard = tmp_path / "hard.jsonl"
    os.link(target, hard)
    with pytest.raises(UsageError, match="not a private regular file"):
        ledger.load_rows(hard)


def test_load_rows_refuses_fifo_without_blocking(tmp_path):
    fifo = tmp_path / "ledger.jsonl"
    os.mkfifo(fifo)

    def _timeout(signum, frame):
        raise TimeoutError("load_rows blocked opening a FIFO")

    old = signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, 5)
    try:
        with pytest.raises(UsageError, match="not a private regular file"):
            ledger.load_rows(fifo)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def test_load_rows_rejects_duplicate_keys_instead_of_last_wins(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        '{"id":"c1","id":"evil","question":"q",'
        '"surfaces":[{"name":"grok","role":"propose"}],"result":"unresolved"}\n',
        encoding="utf-8")
    with pytest.raises(UsageError, match="duplicate key") as exc:
        ledger.load_rows(path)
    assert f"{path}:1:" in str(exc.value)
    # Duplicates nested inside a surface object are rejected too.
    path.write_text(
        '{"id":"c1","question":"q",'
        '"surfaces":[{"name":"grok","name":"evil","role":"propose"}],'
        '"result":"unresolved"}\n', encoding="utf-8")
    with pytest.raises(UsageError, match="duplicate key"):
        ledger.load_rows(path)


def test_load_rows_rejects_non_finite_constants(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        '{"id":"c1","question":"q",'
        '"surfaces":[{"name":"grok","role":"propose"}],'
        '"result":"unresolved","rounds":NaN}\n', encoding="utf-8")
    with pytest.raises(UsageError, match="non-finite") as exc:
        ledger.load_rows(path)
    assert f"{path}:1:" in str(exc.value)


def test_load_rows_deep_nesting_is_usage_error_not_recursion(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        '{"id":"c1","question":"q",'
        '"surfaces":[{"name":"grok","role":"propose"}],'
        '"result":"unresolved","changed":' + "[" * 10000 + "]" * 10000 + "}\n",
        encoding="utf-8")
    with pytest.raises(UsageError) as exc:
        ledger.load_rows(path)
    assert f"{path}:1:" in str(exc.value)


def test_load_rows_bounds_total_and_row_size(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1"), path=path)
    ledger.append_row(_row(id="c2"), path=path)
    size = path.stat().st_size
    monkeypatch.setattr(ledger, "MAX_LEDGER_BYTES", size - 1)
    with pytest.raises(UsageError, match="exceeds"):
        ledger.load_rows(path)
    monkeypatch.setattr(ledger, "MAX_LEDGER_BYTES", size)
    monkeypatch.setattr(ledger, "MAX_LEDGER_ROW_BYTES", 10)
    with pytest.raises(UsageError, match="row exceeds") as exc:
        ledger.load_rows(path)
    assert f"{path}:1:" in str(exc.value)


def test_append_row_refuses_hardlinked_ledger(tmp_path):
    target = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(), path=target)
    before = target.read_bytes()
    hard = tmp_path / "hard.jsonl"
    os.link(target, hard)
    with pytest.raises(UsageError, match="hardlink"):
        ledger.append_row(_row(id="c2"), path=hard)
    assert target.read_bytes() == before


def test_append_row_tightens_existing_ledger_to_0600(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(), path=path)
    os.chmod(path, 0o644)
    ledger.append_row(_row(id="c2"), path=path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert [r["id"] for r in ledger.load_rows(path)] == ["c1", "c2"]


def test_append_row_refuses_row_over_row_cap_and_writes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(ledger, "MAX_LEDGER_ROW_BYTES", 10)
    with pytest.raises(UsageError, match="row exceeds"):
        ledger.append_row(_row(), path=path)
    assert not path.exists()


def test_append_row_refuses_to_grow_ledger_over_total_cap(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(), path=path)
    before = path.read_bytes()
    monkeypatch.setattr(ledger, "MAX_LEDGER_BYTES", len(before) + 10)
    with pytest.raises(UsageError, match="exceed"):
        ledger.append_row(_row(id="c2"), path=path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kw", [
    {"question": "bad\ud800"}, {"id": "c\ud800"}, {"note": "\udfff"},
    {"item": "\ud800"}, {"changed": ["x\ud800.py"]},
    {"surfaces": [{"name": "gr\ud800ok", "role": "propose"}]},
    {"surfaces": [{"name": "grok", "role": "prop\ud800ose"}]},
])
def test_validate_row_rejects_lone_surrogates(kw):
    with pytest.raises(UsageError, match="UTF-8"):
        ledger.validate_row(_row(**kw))


def test_append_row_surrogate_row_writes_nothing(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(UsageError, match="UTF-8"):
        ledger.append_row(_row(question="bad\ud800"), path=path)
    assert not path.exists()


def test_validate_row_rejects_absurd_rounds():
    with pytest.raises(UsageError, match="rounds"):
        ledger.validate_row(_row(rounds=10 ** 30))


def test_record_outcome_refuses_row_over_row_cap_and_writes_nothing(
        tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(), path=path)
    before = path.read_bytes()
    monkeypatch.setattr(ledger, "MAX_LEDGER_ROW_BYTES", len(before))
    with pytest.raises(UsageError, match="row exceeds"):
        ledger.record_outcome("c1", result="rejected", note="x" * 500, path=path)
    assert path.read_bytes() == before


def test_missing_and_well_formed_ledger_unchanged(tmp_path):
    path = tmp_path / "ledger.jsonl"
    assert ledger.load_rows(path) == []
    ledger.append_row(_row(id="c1"), path=path)
    # A final row without a trailing newline still loads.
    with open(path, "ab") as fh:
        fh.write(json.dumps(_row(id="c2")).encode("utf-8"))
    assert [r["id"] for r in ledger.load_rows(path)] == ["c1", "c2"]
    updated = ledger.record_outcome(
        "c2", result="verified-change", verified=True, hit_for="grok", path=path)
    assert updated["hit_for"] == ["grok"]
    assert ledger.hit_rates(path=path)["grok"]["hits"] == 1
