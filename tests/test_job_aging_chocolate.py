"""Offline job-aging / starvation report (chocolate).

Composes remote_queue job/status rows and batch manifests read-only:
ids and ages only, never prompt/result text.
"""
import copy
import json
import math

import pytest

from megacook.job_aging import (
    aging_report,
    combined_aging_report,
    rows_from_batch_manifest,
    rows_from_queue_status,
)

NOW = 1_800_000_000.0


def job(jid, age, state="pending", **kw):
    row = {"id": jid, "state": state, "created_ts": NOW - age,
           "attempts": kw.pop("attempts", 0), "prompt": "SECRET-PROMPT"}
    row.update(kw)
    return row


def test_buckets_starved_and_bump_order_oldest_first():
    rows = [job("fresh", 30), job("mid", 600), job("old", 7200),
            job("older", 20000, attempts=2), job("edge", 3600)]
    r = aging_report(rows, now=NOW, starvation_threshold_seconds=3600)
    assert r["waiting"] == 5
    assert r["starved_count"] == 3  # >= threshold, boundary included
    assert [e["id"] for e in r["starved"]] == ["older", "old", "edge"]
    assert r["priority_bump_order"] == ["older", "old", "edge"]
    assert r["starved"][0]["age_seconds"] == 20000.0
    assert r["oldest_waiting_age_seconds"] == 20000.0
    buckets = {b["label"]: b["count"] for b in r["buckets"]}
    assert buckets == {"<1m": 1, "1m-5m": 0, "5m-15m": 1,
                       "15m-1h": 0, "1h-4h": 2, ">=4h": 1}
    # Bucket boundary: exactly 3600 lands in 1h-4h, ids oldest-first.
    assert [b for b in r["buckets"] if b["label"] == "1h-4h"][0]["job_ids"] == ["old", "edge"]
    json.dumps(r)  # JSON-serialisable
    assert "SECRET-PROMPT" not in json.dumps(r)


def test_live_leased_excluded_from_bumps_expired_lease_waits():
    rows = [
        job("leased-old", 99999, state="leased",
            lease={"lease_until_ts": NOW + 60}),
        job("expired", 5000, state="leased",
            lease={"lease_until_ts": NOW - 1}),
        job("done-old", 99999, state="done"),
        job("failed-old", 99999, state="failed"),
    ]
    r = aging_report(rows, now=NOW, starvation_threshold_seconds=3600)
    assert r["live_leased"] == 1
    assert r["terminal"] == 2
    assert r["waiting"] == 1
    assert r["expired_lease_waiting"] == 1
    assert r["priority_bump_order"] == ["expired"]
    assert r["total_rows"] == 4


def test_clock_skew_fail_closed_small_skew_clamped():
    rows = [job("future", -10_000), job("slightly-future", -30),
            job("ok", 10)]
    r = aging_report(rows, now=NOW, max_clock_skew_seconds=60)
    assert r["clock_skew_rows"] == 1
    assert r["corrupt_rows"] == 1
    assert r["waiting"] == 2
    assert "future" not in r["priority_bump_order"]
    ages = {e["id"]: e["age_seconds"] for e in r["waiting_jobs"]}
    assert ages["slightly-future"] == 0.0


def test_corrupt_rows_counted_and_excluded():
    rows = [
        job("good", 5000),
        "not-a-dict",
        {"state": "pending", "created_ts": NOW - 5},                 # no id
        {"id": "bad-state", "state": "weird", "created_ts": NOW - 5},
        {"id": "no-ts", "state": "pending"},
        {"id": "nan-ts", "state": "pending", "created_ts": math.nan},
        {"id": "bool-ts", "state": "pending", "created_ts": True},
        {"id": "bad-attempts", "state": "pending",
         "created_ts": NOW - 5, "attempts": -1},
        job("good", 99999),                                          # duplicate
        {"id": "leased-no-lease", "state": "leased",
         "created_ts": NOW - 99999},
        {"id": "ctrl\nid", "state": "pending", "created_ts": NOW - 5},
    ]
    r = aging_report(rows, now=NOW, starvation_threshold_seconds=3600)
    assert r["total_rows"] == len(rows)
    assert r["waiting"] == 1
    assert r["corrupt_rows"] == len(rows) - 1
    assert r["priority_bump_order"] == ["good"]
    # Accounting invariant.
    assert r["total_rows"] == (r["waiting"] + r["live_leased"]
                                + r["terminal"] + r["corrupt_rows"])


def test_iso_timestamps_from_queue_status_shape():
    status = {
        "ok": True,
        "jobs": [
            {"id": "a", "state": "pending",
             "created_at": "2027-01-15T08:00:00Z", "attempts": 1,
             "lease_until": None},
            {"id": "b", "state": "leased",
             "created_at": "2027-01-15T07:00:00Z", "attempts": 1,
             "lease_until": "2027-01-15T09:05:00Z"},
        ],
        "active": [{"job_id": "b", "lease_until": "2027-01-15T09:05:00Z"}],
    }
    # 2027-01-15T09:00:00Z
    now = 1800003600.0
    rows = rows_from_queue_status(status)
    r = aging_report(rows, now=now, starvation_threshold_seconds=1800)
    assert r["waiting"] == 1 and r["live_leased"] == 1
    assert r["priority_bump_order"] == ["a"]
    assert r["starved"][0]["age_seconds"] == 3600.0


def test_batch_manifest_pending_only_and_terminal_manifest():
    manifest = {
        "version": 1, "kind": "run", "status": "running",
        "created_at": "2027-01-15T08:00:00+00:00",
        "order": ['"r1"', '"r2"', '"r3"'],
        "results": {'"r1"': {"status": "ok", "result": "SECRET-RESULT"}},
    }
    rows = rows_from_batch_manifest(manifest)
    r = aging_report(rows, now=1800003600.0,
                     starvation_threshold_seconds=1800)
    assert r["waiting"] == 2
    assert sorted(r["priority_bump_order"]) == ['"r2"', '"r3"']
    assert "SECRET-RESULT" not in json.dumps(r)
    done = dict(manifest, status="complete")
    assert rows_from_batch_manifest(done) == [] or all(
        row["state"] != "pending" for row in rows_from_batch_manifest(done))


def test_combined_report_and_no_mutation():
    status = {"jobs": [{"id": "q1", "state": "pending",
                        "created_at": "2027-01-15T08:00:00Z"}],
              "active": []}
    manifest = {"status": "paused",
                "created_at": "2027-01-15T06:00:00+00:00",
                "order": ["b1"], "results": {}}
    before = copy.deepcopy((status, manifest))
    r = combined_aging_report(queue_status=status, batch_manifest=manifest,
                              now=1800003600.0,
                              starvation_threshold_seconds=1800)
    assert (status, manifest) == before
    assert r["waiting"] == 2
    assert r["priority_bump_order"] == ["b1", "q1"]  # oldest first


def test_rows_input_not_mutated_and_tie_break_deterministic():
    rows = [job("zeta", 5000, attempts=1), job("alpha", 5000, attempts=3),
            job("beta", 5000, attempts=3)]
    before = copy.deepcopy(rows)
    r = aging_report(rows, now=NOW, starvation_threshold_seconds=3600)
    assert rows == before
    # Same age: more attempts first, then id.
    assert r["priority_bump_order"] == ["alpha", "beta", "zeta"]


@pytest.mark.parametrize("kwargs", [
    {"now": math.nan}, {"now": math.inf}, {"now": True}, {"now": -5},
    {"now": NOW, "starvation_threshold_seconds": 0},
    {"now": NOW, "starvation_threshold_seconds": math.inf},
    {"now": NOW, "max_clock_skew_seconds": -1},
    {"now": NOW, "bucket_edges_seconds": (300, 60)},
    {"now": NOW, "bucket_edges_seconds": ()},
    {"now": NOW, "bucket_edges_seconds": (60, 60)},
])
def test_bad_config_fails_closed(kwargs):
    with pytest.raises(ValueError):
        aging_report([job("a", 10)], **kwargs)


def test_empty_and_custom_buckets():
    r = aging_report([], now=NOW)
    assert r["waiting"] == 0 and r["starved"] == []
    assert r["oldest_waiting_age_seconds"] is None
    r = aging_report([job("a", 90)], now=NOW,
                     bucket_edges_seconds=(60, 120))
    assert [(b["label"], b["count"]) for b in r["buckets"]] == [
        ("<1m", 0), ("1m-2m", 1), (">=2m", 0)]


def test_real_remote_queue_store_rows(tmp_path):
    """Compose with the real QueueStore state shape, offline."""
    from megacook.remote_queue import QueueStore
    clock = [NOW - 7200]
    store = QueueStore(tmp_path / "q.json", clock=lambda: clock[0])
    store.enqueue("SECRET-PROMPT", job_id="old-job")
    clock[0] = NOW - 10
    store.enqueue("fresh", job_id="fresh-job")
    status = store.status()
    r = combined_aging_report(queue_status=status, now=NOW,
                              starvation_threshold_seconds=3600)
    assert r["waiting"] == 2
    assert r["priority_bump_order"] == ["old-job"]
    assert "SECRET-PROMPT" not in json.dumps(r)


def test_hostile_rows_fail_closed():
    rows = [
        # Naive ISO timestamp: timezone unknown.
        {"id": "naive", "state": "pending",
         "created_at": "2027-01-15T08:00:00"},
        # created_ts / created_at disagree wildly.
        {"id": "disagree", "state": "pending", "created_ts": NOW - 99999,
         "created_at": "2027-01-15T08:00:00Z"},
        # Pending yet holding a live lease: contradictory, never bump.
        job("pending-leased", 99999, lease={"lease_until_ts": NOW + 60}),
        # Leased with corrupt lease timestamp.
        job("bad-lease", 99999, state="leased",
            lease={"lease_until_ts": "soon"}),
    ]
    r = aging_report(rows, now=NOW)
    assert r["waiting"] == 0 and r["corrupt_rows"] == 4
    assert r["priority_bump_order"] == []


def test_adapter_hostile_inputs():
    with pytest.raises(ValueError):
        rows_from_queue_status({"jobs": "nope"})
    with pytest.raises(ValueError):
        rows_from_batch_manifest({"status": "mystery", "order": []})
    # Unhashable batch id is counted corrupt, not a crash.
    rows = rows_from_batch_manifest(
        {"status": "running", "order": [["x"], "ok"],
         "results": {}, "created_at": "2027-01-15T08:00:00Z"})
    r = aging_report(rows, now=1800003600.0)
    assert r["waiting"] == 1 and r["corrupt_rows"] == 1
    # Duplicate id across sources: counted once, duplicate corrupt.
    r = combined_aging_report(
        rows=[job("dup", 5000)],
        queue_status={"jobs": [{"id": "dup", "state": "pending",
                                "created_ts": NOW - 5000}]},
        now=NOW)
    assert r["waiting"] == 1 and r["corrupt_rows"] == 1
