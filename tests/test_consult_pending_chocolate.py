"""Pending-outcomes queue: unresolved consults by age, oldest first."""
import json

import pytest

from megacook.consult import ledger
from megacook.consult.errors import UsageError

NOW = 1_800_000_000.0  # 2027-01-15T08:00:00Z


def row(rid, ts, result="unresolved", **kw):
    base = {"id": rid, "ts": ts, "item": f"item-{rid}",
            "question": "SECRET QUESTION TEXT",
            "surfaces": [{"name": "gemini", "role": "propose"},
                         {"name": "claude", "role": "attack"}],
            "rounds": 2, "result": result, "changed": [], "hit_for": [],
            "verified": result in ledger.HIT_RESULTS, "note": "SECRET NOTE"}
    base.update(kw)
    return base


def test_pending_buckets_stale_and_oldest_first():
    rows = [
        row("fresh", "2027-01-15T07:00:00Z"),
        row("week", "2027-01-05T08:00:00Z"),
        row("ancient", "2026-11-01T08:00:00Z"),
        row("done", "2026-11-01T08:00:00Z", result="verified-change",
            hit_for=["gemini"]),
        row("rejected", "2026-11-01T08:00:00Z", result="rejected"),
        row("future", "2027-02-01T08:00:00Z"),
        row("badts", "not-a-timestamp"),
    ]
    out = ledger.pending_outcomes(rows, now=NOW, older_than_days=7)
    assert out["pending"] == 5 and out["stale"] == 2
    assert out["buckets"] == {"under_1d": 1, "1_to_7d": 0, "7_to_30d": 1,
                              "over_30d": 1, "future": 1, "bad_timestamp": 1}
    assert [r["id"] for r in out["oldest"]] == [
        "ancient", "week", "fresh", "future", "badts"]
    assert out["oldest"][-1]["age_days"] is None
    assert out["oldest"][-1]["ts"] is None  # unparseable ts never echoed
    assert out["per_surface"] == {"claude": 5, "gemini": 5}
    assert "SECRET" not in json.dumps(out)


def test_pending_limit_and_validation():
    rows = [row(f"c{i}", "2027-01-01T08:00:00Z") for i in range(10)]
    out = ledger.pending_outcomes(rows, now=NOW, limit=3)
    assert len(out["oldest"]) == 3 and out["truncated"] is True
    for bad in ({"limit": 0}, {"limit": True}, {"older_than_days": -1},
                {"older_than_days": float("nan")}):
        with pytest.raises(UsageError):
            ledger.pending_outcomes(rows, now=NOW, **bad)
    with pytest.raises(UsageError):
        ledger.pending_outcomes([{"id": "x"}], now=NOW)  # corrupt row


def test_pending_from_ledger_file(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(row("a", "2027-01-01T08:00:00Z"), path=path)
    ledger.record_outcome("a", result="rejected", path=path)
    ledger.append_row(row("b", "2027-01-02T08:00:00Z"), path=path)
    out = ledger.pending_outcomes(path=path, now=NOW)
    assert out["pending"] == 1 and out["oldest"][0]["id"] == "b"
