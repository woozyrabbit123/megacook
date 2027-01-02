"""Lease-expiry forecast: classification, skew guard, corrupt-row safety."""
import copy
import json
import math

import pytest

from megacook.lease_expiry import forecast_lease_expiry, render_lease_expiry
from megacook.remote_queue import QueueStore

NOW = 1_800_000_000.0


def leased(job_id, until, *, acquired=None, attempts=1, max_attempts=3, **extra):
    job = {
        "id": job_id, "state": "leased", "prompt": "SECRET PROMPT",
        "attempts": attempts, "max_attempts": max_attempts,
        "lease": {"lease_id": "l-secret", "node": "rig-a", "worker_id": "w1",
                  "lease_until_ts": until, "heartbeats": 2},
    }
    if acquired is not None:
        job["lease"]["acquired_ts"] = acquired
    job.update(extra)
    return job


def by_id(forecast):
    return {e["job_id"]: e for e in forecast["entries"]}


def test_classifies_expired_soon_live_and_reclaim_order():
    jobs = [
        leased("live", NOW + 3600),
        leased("soon", NOW + 120),
        leased("old", NOW - 900, attempts=1),
        leased("older", NOW - 7200, attempts=3),  # attempts exhausted -> fail
        {"id": "pend", "state": "pending", "lease": None},
        {"id": "done", "state": "done", "lease": None},
    ]
    f = forecast_lease_expiry({"jobs": jobs, "last_seen_ts": NOW}, now=NOW)
    assert f["counts"] == {"expired": 2, "expiring_soon": 1, "live": 1,
                           "corrupt": 0, "not_leased": 2}
    # Longest-expired first: the safest reclaim order.
    assert f["reclaim_order"] == ["older", "old"]
    entries = by_id(f)
    assert entries["older"]["on_reclaim"] == "fail"
    assert entries["old"]["on_reclaim"] == "requeue"
    assert entries["live"]["reclaimable"] is False
    assert entries["soon"]["reclaimable"] is False
    assert f["seconds_to_next_expiry"] == 120
    assert "SECRET" not in json.dumps(f)  # prompts/lease ids never echoed


def test_boundaries_skew_window_is_not_reclaimable():
    jobs = [
        leased("at-skew-edge", NOW - 30),       # exactly skew past -> expired
        leased("inside-skew", NOW - 29.5),      # could be clock error -> soon
        leased("at-soon-edge", NOW + 300),
        leased("past-soon", NOW + 301),
    ]
    f = forecast_lease_expiry(jobs, now=NOW, soon_seconds=300, skew_seconds=30)
    entries = by_id(f)
    assert entries["at-skew-edge"]["status"] == "expired"
    assert entries["at-skew-edge"]["reclaimable"] is True
    assert entries["inside-skew"]["status"] == "expiring_soon"
    assert entries["inside-skew"]["reason"] == "lapsed_within_skew_window"
    assert entries["inside-skew"]["reclaimable"] is False
    assert entries["at-soon-edge"]["status"] == "expiring_soon"
    assert entries["past-soon"]["status"] == "live"
    assert f["reclaim_order"] == ["at-skew-edge"]


def test_backward_clock_step_fails_closed():
    # last_seen far ahead of now: wall clock stepped back, trust nothing.
    jobs = [leased("dead", NOW - 99999)]
    f = forecast_lease_expiry({"jobs": jobs, "last_seen_ts": NOW + 3600}, now=NOW)
    assert f["clock"]["suspect"] is True
    assert f["reclaim_order"] == []
    assert by_id(f)["dead"]["reclaimable"] is False
    assert "clock suspect" in render_lease_expiry(f)


def test_corrupt_last_seen_fails_closed_but_small_clamp_applies():
    jobs = [leased("dead", NOW - 99999)]
    for bad in (math.nan, math.inf, "soon", True, 10 ** 30):
        f = forecast_lease_expiry({"jobs": jobs, "last_seen_ts": bad}, now=NOW)
        assert f["clock"]["suspect"] is True and f["reclaim_order"] == []
    # Within skew, QueueStore's monotonic clamp is mirrored, not suspect.
    f = forecast_lease_expiry({"jobs": [leased("x", NOW + 10)],
                               "last_seen_ts": NOW + 20}, now=NOW)
    assert f["clock"]["suspect"] is False
    assert f["effective_now"] == NOW + 20


@pytest.mark.parametrize("until", [math.nan, math.inf, -math.inf, "123", True,
                                   None, -5, 10 ** 30, 99999999999.0, [1], {}])
def test_corrupt_timestamps_never_reclaimable(until):
    f = forecast_lease_expiry([leased("bad", until)], now=NOW)
    entry = f["entries"][0]
    assert entry["status"] == "corrupt" and entry["reclaimable"] is False
    assert f["reclaim_order"] == [] and f["counts"]["corrupt"] == 1


def test_corrupt_rows():
    jobs = [
        "not-a-dict",
        {"state": "leased", "lease": {"lease_until_ts": NOW - 9999}},  # no id
        {"id": "nolease", "state": "leased", "lease": None},
        {"id": "pendlease", "state": "pending",
         "lease": {"lease_until_ts": NOW - 9999}},
        leased("dup", NOW - 9999),
        leased("dup", NOW - 9999),
        leased("future", NOW + 3600, acquired=NOW + 3600),
        leased("backwards", NOW + 10, acquired=NOW + 20),
        leased("badacq", NOW - 9999, acquired="yesterday"),
    ]
    f = forecast_lease_expiry(jobs, now=NOW)
    assert f["counts"]["corrupt"] == len(jobs)
    assert f["reclaim_order"] == []
    assert all(not e["reclaimable"] for e in f["entries"])
    reasons = {e["reason"] for e in f["entries"]}
    assert {"row_not_an_object", "missing_job_id", "missing_lease",
            "lease_on_non_leased_job", "duplicate_job_id",
            "acquired_in_future", "expires_before_acquired",
            "bad_acquired_ts"} <= reasons


def test_input_not_mutated_and_params_validated():
    jobs = [leased("a", NOW - 9999)]
    snapshot = copy.deepcopy(jobs)
    forecast_lease_expiry({"jobs": jobs, "last_seen_ts": NOW}, now=NOW)
    assert jobs == snapshot
    for kwargs in ({"now": math.nan}, {"now": "x"}, {"now": NOW, "soon_seconds": -1},
                   {"now": NOW, "skew_seconds": math.inf},
                   {"now": NOW, "soon_seconds": 10 ** 9}):
        with pytest.raises(ValueError):
            forecast_lease_expiry(jobs, **kwargs)
    with pytest.raises(ValueError):
        forecast_lease_expiry({"nope": []}, now=NOW)
    with pytest.raises(ValueError):
        forecast_lease_expiry(42, now=NOW)


def test_status_payload_shape_composes():
    status = {
        "ok": True, "now": "2027-01-15T08:00:00Z",
        "active": [{"job_id": "s1", "node": "rig-a", "worker_id": "w9",
                    "lease_until": "2027-01-15T08:02:00Z", "attempt": 1}],
        "jobs": [
            {"id": "s1", "state": "leased", "attempts": 1,
             "lease_node": "rig-a", "lease_until": "2027-01-15T08:02:00Z"},
            {"id": "s2", "state": "pending", "attempts": 0,
             "lease_node": None, "lease_until": None},
            {"id": "s3", "state": "leased", "attempts": 1,
             "lease_node": "rig-b", "lease_until": "not-a-date"},
        ],
    }
    import calendar
    import time
    now = float(calendar.timegm(time.strptime("2027-01-15T08:00:00Z",
                                              "%Y-%m-%dT%H:%M:%SZ")))
    f = forecast_lease_expiry(status, now=now)
    entries = by_id(f)
    assert entries["s1"]["status"] == "expiring_soon"
    assert entries["s1"]["worker_id"] == "w9"
    assert entries["s3"]["status"] == "corrupt"
    assert f["counts"]["not_leased"] == 1 and f["reclaim_order"] == []


def test_real_queue_store_state_file_round_trip(tmp_path):
    clock = [NOW]
    store = QueueStore(tmp_path / "q.json", lease_seconds=120,
                       clock=lambda: clock[0])
    store.enqueue("do the thing", job_id="job-1")
    claimed = store.claim("rig-a", "w1")["job"]
    assert claimed["id"] == "job-1"
    state = json.loads((tmp_path / "q.json").read_text())
    live = forecast_lease_expiry(state, now=NOW + 10)
    assert by_id(live)["job-1"]["status"] == "expiring_soon"
    assert live["reclaim_order"] == []
    # Forecast far past expiry WITHOUT calling any store method (which would
    # reap): the state file is untouched and the job is reclaimable in order.
    before = (tmp_path / "q.json").read_text()
    dead = forecast_lease_expiry(state, now=NOW + 3600)
    assert dead["reclaim_order"] == ["job-1"]
    assert by_id(dead)["job-1"]["on_reclaim"] == "requeue"
    assert (tmp_path / "q.json").read_text() == before
    text = render_lease_expiry(dead)
    assert "job-1" in text and "RECLAIMABLE" in text
    assert "do the thing" not in text
