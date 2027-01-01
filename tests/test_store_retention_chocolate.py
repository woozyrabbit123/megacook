"""Offline store-retention planner: plan only, deletes nothing, withholds content."""
import json
import sqlite3

import pytest

from megacook import store_retention as sr
from megacook.store_retention import plan_from_store, plan_retention, render_plan

NOW = 1_800_000_000.0
DAY = 86400.0


def row(table="events", rid=1, age_days=0, **kw):
    r = {"table": table, "id": rid, "ts": NOW - age_days * DAY, "bytes": 100}
    r.update(kw)
    return r


def ids(plan):
    return {(c["table"], c["id"]) for c in plan["candidates"]}


def test_age_and_count_candidates_newest_always_kept():
    rows = [row(rid=i, age_days=100 - i) for i in range(1, 6)]  # id5 newest, 95d
    plan = plan_retention(rows, now=NOW, max_age_seconds=30 * DAY)
    assert ids(plan) == {("events", i) for i in range(1, 5)}
    assert plan["totals"]["rows"] == 5
    assert plan["totals"]["keep"] == 1
    assert plan["totals"]["estimated_rows_reclaimed"] == 4
    assert plan["totals"]["estimated_bytes_reclaimed"] == 400
    assert plan["deletes_nothing"] is True
    assert plan["content_withheld"] is True
    assert all("age" in c["reasons"] for c in plan["candidates"])

    # Count policy alone: keep newest 2 per table even when all are fresh.
    fresh = [row(rid=i, age_days=5 - i) for i in range(1, 5)]
    plan = plan_retention(fresh, now=NOW, max_age_seconds=365 * DAY,
                          max_rows_per_table=2)
    assert ids(plan) == {("events", 1), ("events", 2)}
    assert all("count" in c["reasons"] for c in plan["candidates"])

    # max_rows_per_table=0 still never prunes the newest row of a table.
    plan = plan_retention(fresh, now=NOW, max_age_seconds=365 * DAY,
                          max_rows_per_table=0)
    assert ("events", 4) not in ids(plan)
    assert plan["totals"]["keep"] >= 1


def test_private_rows_flagged_for_earlier_prune_content_withheld():
    secret = "mail owner-secret@example.com about my health"
    rows = [
        row(rid=1, age_days=10, error=secret),          # private: 10d > 7d
        row(rid=2, age_days=10, error="plain timeout"),  # public: 10d < 30d
        row(rid=3, age_days=1, classification="private"),
        row(rid=4, age_days=0),                          # newest, kept anyway
    ]
    plan = plan_retention(rows, now=NOW, max_age_seconds=30 * DAY,
                          private_max_age_seconds=7 * DAY)
    assert ids(plan) == {("events", 1)}
    cand = plan["candidates"][0]
    assert cand["classification"] == "private"
    assert "private_age" in cand["reasons"]
    assert plan["totals"]["private_rows"] == 2
    assert plan["totals"]["private_prune_candidates"] == 1
    blob = json.dumps(plan)
    assert "owner-secret" not in blob and "my health" not in blob
    assert secret not in render_plan(plan)


def test_backup_keep_policy_protects_rows_newer_than_newest_kept_snapshot():
    rows = [row(rid=i, age_days=100 - i * 10) for i in range(1, 6)]
    # Snapshots at 50d and 5d ago; keep=1 -> only the 5d snapshot is retained,
    # so rows newer than it (none here except...) use a fresher row instead.
    rows.append(row(rid=6, age_days=2))   # newer than newest snapshot: protected
    rows.append(row(rid=7, age_days=1))   # newest overall
    cfg = {"backup": {"keep": 1}}
    plan = plan_retention(rows, cfg=cfg, now=NOW, max_age_seconds=30 * DAY,
                          backup_snapshots=[NOW - 50 * DAY, NOW - 5 * DAY])
    assert plan["backup"]["keep"] == 1
    assert plan["backup"]["snapshots_considered"] == 2
    assert plan["backup"]["newest_kept_snapshot_at"] == NOW - 5 * DAY
    assert ("events", 6) not in ids(plan)
    assert ("events", 7) not in ids(plan)
    assert plan["totals"]["backup_protected"] >= 1
    # Old rows at/before the kept snapshot remain candidates.
    assert ("events", 1) in ids(plan)

    # Corrupt backup timestamps are ignored, not trusted as protection.
    plan = plan_retention(rows, cfg=cfg, now=NOW, max_age_seconds=30 * DAY,
                          backup_snapshots=["junk", float("nan"), None, True])
    assert plan["backup"]["snapshots_considered"] == 0
    assert any("backup" in w for w in plan["warnings"])


def test_corrupt_and_future_timestamps_never_pruned():
    rows = [
        row(rid=1, age_days=100),
        {"table": "events", "id": 2, "ts": "2020-01-01", "bytes": 10},
        {"table": "events", "id": 3, "ts": float("nan"), "bytes": 10},
        {"table": "events", "id": 4, "ts": float("inf"), "bytes": 10},
        {"table": "events", "id": 5, "ts": True, "bytes": 10},
        {"table": "events", "id": 6, "ts": -5, "bytes": 10},
        {"table": "events", "id": 7, "ts": NOW + 365 * DAY, "bytes": 10},
        {"table": "events", "id": 8, "bytes": 10},
        row(rid=9, age_days=0),
        "not-a-row",
        {"table": "events", "id": 1, "ts": NOW - 100 * DAY, "bytes": 10},  # dup
    ]
    plan = plan_retention(rows, now=NOW, max_age_seconds=30 * DAY)
    assert ids(plan) == {("events", 1)}
    assert plan["totals"]["corrupt_timestamps"] == 7
    assert plan["totals"]["invalid_rows"] == 1
    assert plan["totals"]["duplicate_rows"] == 1
    assert plan["totals"]["keep"] == plan["totals"]["rows"] - 1


def test_huge_counts_and_bytes_are_bounded(monkeypatch):
    monkeypatch.setattr(sr, "MAX_SCAN_ROWS", 50)
    monkeypatch.setattr(sr, "MAX_CANDIDATES_LISTED", 5)
    rows = [row(rid=i, age_days=100, bytes=10**30) for i in range(200)]
    rows.append(row(rid=999, age_days=0))
    plan = plan_retention(rows, now=NOW, max_age_seconds=30 * DAY)
    assert plan["truncated"] is True
    assert plan["totals"]["rows"] == 50
    assert len(plan["candidates"]) == 5
    assert plan["candidates_truncated"] is True
    assert plan["totals"]["estimated_bytes_reclaimed"] <= 50 * sr.MAX_ROW_BYTES
    json.dumps(plan)  # JSON-safe despite hostile magnitudes


def test_invalid_policy_rejected_and_stats_composed():
    with pytest.raises(ValueError):
        plan_retention([], now=NOW, max_age_seconds=-1)
    with pytest.raises(ValueError):
        plan_retention([], now=float("nan"))
    with pytest.raises(ValueError):
        plan_retention([], now=NOW, max_age_seconds=DAY,
                       private_max_age_seconds=2 * DAY)
    with pytest.raises(ValueError):
        plan_retention([], now=NOW, max_rows_per_table=True)
    plan = plan_retention(
        [row(rid=1, age_days=100), row(rid=2, age_days=0)], now=NOW,
        max_age_seconds=30 * DAY,
        store_stats={"requests": 42, "successful": 40, "evil": "x" * 5000,
                     "nested": {"a": 1}})
    assert plan["store_stats"]["requests"] == 42
    assert "evil" not in plan["store_stats"]
    assert "nested" not in plan["store_stats"]


def test_plan_from_store_reads_history_and_deletes_nothing(cfg, store, clock):
    cfg["backup"] = {"dir": str(store.path.parent / "backups"), "keep": 2}
    now = clock()
    with store.tx() as db:
        for i in range(4):
            db.execute(
                "INSERT INTO events(model,ts,success,latency,error) VALUES(?,?,?,?,?)",
                ("p/m", now - (100 - i) * DAY, 0, 0.1,
                 "contact owner-secret@example.com" if i == 0 else "timeout"))
        db.execute("INSERT INTO usage(model,ts,success,total_tokens) VALUES(?,?,?,?)",
                   ("p/m", now - 100 * DAY, 1, 10))
        db.execute("INSERT INTO usage(model,ts,success,total_tokens) VALUES(?,?,?,?)",
                   ("p/m", now, 1, 10))
    before = sqlite3.connect(store.path).execute(
        "SELECT (SELECT COUNT(*) FROM events), (SELECT COUNT(*) FROM usage)").fetchone()
    plan = plan_from_store(store, cfg=cfg, now=now, max_age_seconds=30 * DAY,
                           private_max_age_seconds=7 * DAY,
                           backup_snapshots=[now - DAY])
    after = sqlite3.connect(store.path).execute(
        "SELECT (SELECT COUNT(*) FROM events), (SELECT COUNT(*) FROM usage)").fetchone()
    assert before == after == (4, 2)
    assert plan["by_table"]["events"]["rows"] == 4
    assert plan["by_table"]["usage"]["rows"] == 2
    assert plan["totals"]["estimated_rows_reclaimed"] >= 3
    assert "owner-secret" not in json.dumps(plan)
    assert plan["store_stats"]  # usage/task/etc summaries composed, sanitised
    text = render_plan(plan)
    assert "deletes nothing" in text and "owner-secret" not in text


def test_hostile_shapes_fail_closed():
    rows = [
        row(rid=1, age_days=100, error={"nested": "secret"}),  # unclassifiable
        row(rid=2, age_days=100, classification="secret"),      # unknown label
        {"table": "events", "id": 3, "ts": NOW + 60, "bytes": 1},  # future, in skew
        {"table": "events", "id": 4, "ts": NOW + 120, "bytes": 1},
        row(rid=5, age_days=0),
    ]
    plan = plan_retention(rows, now=NOW, max_age_seconds=30 * DAY,
                          max_rows_per_table=1,
                          backup_snapshots=(NOW - DAY for _ in range(10**6)))
    assert plan["totals"]["private_rows"] == 2
    assert ("events", 3) not in ids(plan) and ("events", 4) not in ids(plan)
    assert plan["backup"]["snapshots_considered"] == 10_000


def test_plan_from_store_unreadable_store_is_empty_plan_not_crash(tmp_path):
    class FakeStore:
        path = tmp_path / "missing.sqlite3"
        cfg = {"backup": {"dir": str(tmp_path / "backups"), "keep": 2}}
    plan = plan_from_store(FakeStore(), now=NOW)
    assert plan["totals"]["rows"] == 0
    assert plan["deletes_nothing"] is True
    assert plan["warnings"]
