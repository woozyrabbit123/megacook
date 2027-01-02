"""Read-only store/quota report: inventory without creating or leaking state."""
from __future__ import annotations

import json
import os
import sqlite3

from megacook.store import MARKER, main, store_report

NOW = 1_800_000_000.0


def _planted_db(path):
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE buckets (key TEXT PRIMARY KEY, tokens REAL NOT NULL,
            updated REAL NOT NULL, day_start REAL NOT NULL, daily_used REAL NOT NULL);
        CREATE TABLE minute_events (bucket TEXT NOT NULL, ts REAL NOT NULL);
        CREATE TABLE cooldowns (provider TEXT PRIMARY KEY, until REAL NOT NULL,
            failures INTEGER NOT NULL);
        CREATE TABLE events (id INTEGER PRIMARY KEY, model TEXT, ts REAL,
            success INTEGER, latency REAL, error TEXT);
        CREATE TABLE usage (id INTEGER PRIMARY KEY, model TEXT, ts REAL, success INTEGER);
        CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE nodes (node_id TEXT PRIMARY KEY, name TEXT, token_digest TEXT,
            addr TEXT, capabilities TEXT, registered_at REAL, last_seen REAL);
        CREATE TABLE planted_secret_table (x TEXT);
        """
    )
    db.executemany("INSERT INTO buckets VALUES(?,?,?,?,?)", [
        ("provider:groq", 9.0, NOW - 10, NOW - 3600, 3.0),
        ("model:groq/openai/gpt-oss-20b", 4.0, NOW - 5, NOW - 3600, 2.0),
        ("provider:bad", -1.0, NOW, NOW, 0.0),                 # negative: corrupt
        ("secret-planted-key", 1.0, NOW, NOW, 0.0),            # unknown prefix
        ("provider:texty", "lots", NOW, NOW, 0.0),             # TEXT in REAL col
    ])
    db.executemany("INSERT INTO cooldowns VALUES(?,?,?)", [
        ("groq", NOW + 120, 2),
        ("old-provider", NOW - 120, 1),
        ("bad\x01provider", NOW + 60, 1),                      # control char
    ])
    db.executemany("INSERT INTO minute_events VALUES(?,?)", [
        ("provider:groq", NOW - 30), ("provider:groq", NOW - 3600),
        ("provider:groq", "not-a-time"),
    ])
    db.execute("INSERT INTO events VALUES(1,'groq/m',?,0,0.1,'SECRET-ERROR-TEXT')", (NOW,))
    db.execute("INSERT INTO usage VALUES(1,'groq/m',?,1)", (NOW,))
    db.execute("INSERT INTO state VALUES('k','SECRET-STATE-VALUE')")
    db.execute("INSERT INTO nodes VALUES('n1','SECRET-NAME','SECRET-DIGEST',"
               "'10.0.0.9','{}',?,?)", (NOW, NOW))
    db.commit()
    db.close()


def test_report_inventories_persisted_state_without_leaking_or_writing(tmp_path):
    path = tmp_path / "megacook.sqlite3"
    _planted_db(path)
    (tmp_path / MARKER).write_text("")
    before = (path.stat().st_size, path.stat().st_mtime_ns, sorted(os.listdir(tmp_path)))

    out = store_report(path, now=NOW)

    assert out["error"] is None
    assert out["db_exists"] is True and out["marker_present"] is True
    assert out["read_only"] is True and out["creates_nothing"] is True
    assert out["spend_gbp"] == 0.0
    assert [b["key"] for b in out["buckets"]] == [
        "model:groq/openai/gpt-oss-20b", "provider:groq"]
    groq = out["buckets"][1]
    assert groq["daily_used"] == 3.0 and groq["tokens"] == 9.0
    assert out["buckets_total"] == 5 and out["corrupt_rows"] == 4  # 3 buckets + 1 cooldown
    assert out["cooldowns_total"] == 3 and out["cooldowns_active"] == 1
    assert out["minute_events_last_minute"] == 1
    assert out["tables"]["usage"] == 1 and out["tables"]["nodes"] == 1
    assert out["tables"]["provider_ledger"] is None
    assert "provider_ledger" in out["missing_tables"]
    assert out["extra_tables_count"] == 1
    blob = json.dumps(out)
    for secret in ("SECRET-ERROR-TEXT", "SECRET-STATE-VALUE", "SECRET-NAME",
                   "SECRET-DIGEST", "10.0.0.9", "secret-planted-key",
                   "planted_secret_table"):
        assert secret not in blob
    assert (path.stat().st_size, path.stat().st_mtime_ns,
            sorted(os.listdir(tmp_path))) == before  # no WAL/journal created


def test_report_on_real_store_and_cli_json(store, clock, capsys):
    store.record("groq", "openai/gpt-oss-20b", True, 0.2,
                 usage={"prompt_tokens": 3, "total_tokens": 5})
    store.set_state("k", "SECRET-STATE-VALUE")
    out = store_report(store.path, now=clock.now)
    assert out["error"] is None and out["missing_tables"] == []
    assert out["tables"]["usage"] == 1 and out["marker_present"] is True
    assert "SECRET-STATE-VALUE" not in json.dumps(out)

    assert main(["report", "--db", str(store.path), "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["db_exists"] is True and cli["tables"]["usage"] == 1
    assert main(["report", "--db", str(store.path)]) == 0
    assert "store report" in capsys.readouterr().out


def test_missing_empty_symlink_and_wal_are_reported_not_created(tmp_path):
    missing = tmp_path / "nope" / "megacook.sqlite3"
    out = store_report(missing, now=NOW)
    assert out["db_exists"] is False and out["db_kind"] == "missing"
    assert out["error"] and not missing.parent.exists()  # creates nothing
    assert main(["report", "--db", str(missing), "--json"]) == 1

    empty = tmp_path / "empty.sqlite3"
    empty.write_bytes(b"")
    (tmp_path / MARKER).write_text("")
    out = store_report(empty, now=NOW)
    assert out["db_exists"] is True and "empty" in out["error"]

    real = tmp_path / "real.sqlite3"
    _planted_db(real)
    link = tmp_path / "link.sqlite3"
    link.symlink_to(real)
    out = store_report(link, now=NOW)
    assert out["db_kind"] == "symlink" and out["error"] and out["buckets"] == []

    (tmp_path / "real.sqlite3-wal").write_bytes(b"uncheckpointed")
    out = store_report(real, now=NOW)
    assert out["error"] and "WAL" in out["error"] and out["buckets"] == []


def test_corrupt_db_and_bounded_listing(tmp_path):
    path = tmp_path / "megacook.sqlite3"
    path.write_bytes(b"this is not sqlite at all" * 10)
    out = store_report(path, now=NOW)
    assert out["error"] and out["buckets"] == []

    path.unlink()
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE buckets (key TEXT PRIMARY KEY, tokens REAL, "
               "updated REAL, day_start REAL, daily_used REAL)")
    db.executemany("INSERT INTO buckets VALUES(?,?,?,?,?)",
                   [(f"provider:p{i:03d}", 1.0, NOW, NOW, 0.0) for i in range(20)])
    db.commit()
    db.close()
    out = store_report(path, now=NOW, limit=5)
    assert len(out["buckets"]) == 5 and out["buckets_total"] == 20
    assert out["buckets_truncated"] is True
    out = store_report(path, now=NOW, limit=10 ** 9)  # clamped, no crash
    assert len(out["buckets"]) == 20


def test_fifo_wal_and_partial_active_and_truncation_semantics(tmp_path):
    path = tmp_path / "megacook.sqlite3"
    _planted_db(path)
    os.mkfifo(str(path) + "-wal")  # lstat size 0: must not slip through
    out = store_report(path, now=NOW)
    assert out["error"] and "WAL" in out["error"] and out["buckets"] == []
    os.unlink(str(path) + "-wal")

    # Corrupt rows inside the scan window are not "truncation".
    out = store_report(path, now=NOW, limit=100)
    assert out["corrupt_rows"] >= 3
    assert out["buckets_truncated"] is False
    assert out["cooldowns_truncated"] is False
    assert out["cooldowns_active_partial"] is False

    # More cooldowns than the 512 scan window: active count is partial.
    db = sqlite3.connect(path)
    db.executemany("INSERT INTO cooldowns VALUES(?,?,?)",
                   [(f"p{i:04d}", NOW + 60, 1) for i in range(600)])
    db.commit()
    db.close()
    out = store_report(path, now=NOW, limit=5)
    assert out["cooldowns_total"] == 603
    assert out["cooldowns_active_partial"] is True
    assert out["cooldowns_truncated"] is True
