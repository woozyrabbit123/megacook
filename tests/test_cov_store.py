"""Behavioural coverage for megacook.store edge cases and recovery paths."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

import pytest

from megacook.store import (
    MARKER,
    Store,
    day_window,
    month_window,
    parse_retry_after,
)


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc).timestamp()


def test_day_window_before_reset_belongs_to_previous_day():
    # 03:00 is before the 06:30 reset, so the window started yesterday at 06:30.
    now = _utc(2026, 12, 29, 3, 0)
    start, end = day_window(now, "UTC", "06:30")
    assert datetime.fromtimestamp(start, timezone.utc) == datetime(
        2026, 12, 28, 6, 30, tzinfo=timezone.utc)
    assert datetime.fromtimestamp(end, timezone.utc) == datetime(
        2026, 12, 29, 6, 30, tzinfo=timezone.utc)
    assert start <= now < end


def test_month_window_december_rolls_into_next_year():
    now = _utc(2026, 12, 15, 12, 0)
    start, end = month_window(now, "UTC")
    assert datetime.fromtimestamp(start, timezone.utc) == datetime(
        2026, 12, 1, tzinfo=timezone.utc)
    assert datetime.fromtimestamp(end, timezone.utc) == datetime(
        2027, 1, 1, tzinfo=timezone.utc)


def test_month_window_non_december_stays_in_same_year():
    now = _utc(2026, 11, 30, 23, 59)
    start, end = month_window(now, "UTC")
    assert datetime.fromtimestamp(start, timezone.utc) == datetime(
        2026, 11, 1, tzinfo=timezone.utc)
    assert datetime.fromtimestamp(end, timezone.utc) == datetime(
        2026, 12, 1, tzinfo=timezone.utc)


def test_parse_retry_after_handles_non_finite_and_naive_dates():
    now = _utc(2026, 12, 29, 0, 0)
    assert parse_retry_after("nan", now) == 0.0
    assert parse_retry_after("inf", now) == 0.0
    assert parse_retry_after("-inf", now) == 0.0
    # A date without a timezone is treated as UTC, not rejected.
    naive = "Wed, 21 Oct 2015 07:28:00"
    base = _utc(2015, 10, 21, 7, 27)
    assert parse_retry_after(naive, base) == pytest.approx(60.0)
    assert parse_retry_after(None, base) == 0.0


def test_store_adopts_existing_database_without_marker(tmp_path, cfg):
    state = tmp_path / "state"
    state.mkdir()
    db_path = state / "megacook.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE legacy (id INTEGER PRIMARY KEY, note TEXT)")
    db.execute("INSERT INTO legacy(note) VALUES('keep me')")
    db.commit()
    db.close()
    cfg["server"]["state_dir"] = str(state)

    store = Store(cfg)

    marker = state / MARKER
    assert marker.exists()
    assert (marker.stat().st_mode & 0o777) == 0o600
    assert store.get_state("missing") is None
    db = sqlite3.connect(db_path)
    assert db.execute("SELECT note FROM legacy").fetchall() == [("keep me",)]
    db.close()


def test_store_migrates_old_usage_table_columns(tmp_path, cfg):
    state = tmp_path / "state"
    state.mkdir()
    db_path = state / "megacook.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("""CREATE TABLE usage (
        id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, ts REAL NOT NULL,
        success INTEGER NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER,
        total_tokens INTEGER, reasoning_tokens INTEGER, cached_tokens INTEGER)""")
    db.execute("""INSERT INTO usage(model, ts, success, prompt_tokens,
        completion_tokens, total_tokens, reasoning_tokens, cached_tokens)
        VALUES ('legacy/model', 1.0, 1, 2, 3, 5, 0, 0)""")
    db.commit()
    db.close()
    (state / MARKER).write_text("", encoding="utf-8")
    cfg["server"]["state_dir"] = str(state)

    Store(cfg)

    db = sqlite3.connect(db_path)
    columns = {row[1] for row in db.execute("PRAGMA table_info(usage)")}
    rows = db.execute("SELECT model, total_tokens, task_id, role FROM usage").fetchall()
    db.close()
    assert {"task_id", "role"} <= columns
    assert rows == [("legacy/model", 5, None, None)]


def test_tx_rolls_back_on_exception(store):
    with pytest.raises(RuntimeError, match="boom"):
        with store.tx() as db:
            db.execute("INSERT INTO state(key,value) VALUES(?,?)", ("k", "v"))
            raise RuntimeError("boom")
    assert store.get_state("k") is None


def test_ledger_touch_tolerates_bad_latency_and_usage_values(store, clock):
    with store.tx() as db:
        store._ledger_touch(
            db, "groq", clock.now, attempt=True, success=True,
            latency="not-a-number",
            usage={"prompt_tokens": "bad", "completion_tokens": None,
                   "total_tokens": "also-bad"})
    row = store.provider_ledger()["groq"]
    assert row["requests"] == 1
    assert row["mean_latency_seconds"] == 0.0
    assert row["total_tokens"] == 0
    assert row["prompt_tokens"] == 0


def test_record_survives_usage_insert_failure_and_logs_warning(store, caplog):
    with store.tx() as db:
        db.execute("DROP TABLE usage")
    with caplog.at_level("WARNING", logger="megacook"):
        store.record("groq", "openai/gpt-oss-20b", True, 0.2,
                     usage={"prompt_tokens": 3, "total_tokens": 5})
    assert "usage row not recorded" in caplog.text
    assert store.ranking([("groq", "openai/gpt-oss-20b")])[0]["requests"] == 1
    assert store.provider_ledger()["groq"]["total_tokens"] == 5


def test_provider_health_empty_provider_list(store):
    assert store.provider_health([]) == {}


def test_unavailable_bare_marker_and_corrupt_state(store):
    store.set_state("bare", "1")
    assert store.unavailable("bare") is True

    store.set_state("corrupt", "{not valid json")
    assert store.unavailable("corrupt") is True

    store.set_state("wrong-shape", json.dumps({"until": "not-a-number"}))
    assert store.unavailable("wrong-shape") is True

    store.set_state("missing-until", json.dumps({"other": 1}))
    assert store.unavailable("missing-until") is True
