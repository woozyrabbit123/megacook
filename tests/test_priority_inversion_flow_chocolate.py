"""Priority-inversion detector: advisory only, never steals a live lease."""
import json
import math

import pytest

from megacook.priority_inversion_flow import (
    classify_lease,
    detect_priority_inversions,
    main,
)

NOW = 1_800_000_000.0


def holder(job_id="low-1", priority="background", lease_until=NOW + 600, **kw):
    job = {"id": job_id, "state": "leased", "priority": priority,
           "created_ts": NOW - 3600,
           "lease": {"lease_id": "l-1", "node": "rig-a", "worker_id": "w-1",
                     "acquired_ts": NOW - 900, "lease_until_ts": lease_until},
           "prompt": "SECRET PROMPT TEXT"}
    job.update(kw)
    return job


def waiter(job_id="high-1", priority="interactive", waited=900, **kw):
    job = {"id": job_id, "state": "pending", "priority": priority,
           "created_ts": NOW - waited, "prompt": "SECRET WAITER PROMPT"}
    job.update(kw)
    return job


def detect(jobs, capacity=None, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("wait_threshold_seconds", 300)
    return detect_priority_inversions(jobs, capacity, **kw)


def test_live_low_holder_blocks_high_waiter_with_boost_not_preempt():
    r = detect([holder(), waiter()])
    assert r["advisory_only"] is True
    assert r["inversion_count"] == 1
    inv = r["inversions"][0]
    assert inv["holder_id"] == "low-1" and inv["waiter_id"] == "high-1"
    assert inv["holder_priority"] == "background"
    assert inv["waiter_priority"] == "interactive"
    assert inv["waiter_wait_seconds"] == 900
    assert inv["lease_state"] == "live"
    assert r["preempt_candidates"] == []
    boost = r["inheritance_boosts"]
    assert len(boost) == 1
    assert boost[0]["holder_id"] == "low-1"
    assert boost[0]["boost_to_priority"] == "interactive"
    assert "SECRET" not in json.dumps(r)


def test_expired_lease_is_only_preempt_candidate_and_gets_no_boost():
    r = detect([holder(lease_until=NOW - 1), waiter()])
    assert [c["holder_id"] for c in r["preempt_candidates"]] == ["low-1"]
    assert r["preempt_candidates"][0]["reason"] == "lease_expired"
    assert r["inheritance_boosts"] == []


def test_provably_dead_flag_is_preempt_candidate():
    h = holder()
    h["lease"]["provably_dead"] = True
    h["lease"].pop("lease_until_ts")
    r = detect([h, waiter()])
    assert r["preempt_candidates"][0]["reason"] == "provably_dead"


@pytest.mark.parametrize("lease", [
    None, {}, {"lease_until_ts": math.nan}, {"lease_until_ts": math.inf},
    {"lease_until_ts": "soon"}, {"lease_until_ts": True},
    {"lease_until_ts": NOW + 600, "provably_dead": True},  # conflict
    {"lease_state": "dead"},  # bare claim, not proof
    {"worker_dead": "yes"},  # truthy string is not proof
])
def test_unknown_lease_state_never_preempted(lease):
    h = holder()
    h["lease"] = lease
    r = detect([h, waiter()])
    assert r["inversion_count"] == 1
    assert r["inversions"][0]["lease_state"] == "unknown"
    assert r["preempt_candidates"] == []
    assert len(r["inheritance_boosts"]) == 1  # boost is the safe remedy


def test_classify_lease_boundaries():
    assert classify_lease({"lease_until_ts": NOW}, NOW) == "expired"
    assert classify_lease({"lease_until_ts": NOW + 0.001}, NOW) == "live"
    assert classify_lease(None, NOW) == "unknown"
    assert classify_lease({"lease_until_ts": math.nan}, NOW) == "unknown"


def test_empty_queue_and_no_waiters_are_clean():
    for jobs in ([], {"jobs": []}, [holder()], [waiter()]):
        r = detect(jobs)
        assert r["inversion_count"] == 0
        assert r["preempt_candidates"] == [] and r["inheritance_boosts"] == []


def test_equal_and_lower_priority_waiters_are_not_inversions():
    r = detect([holder(priority="normal"),
                waiter("eq", "normal"), waiter("lo", "background")])
    assert r["inversion_count"] == 0


def test_wait_must_be_strictly_beyond_threshold():
    assert detect([holder(), waiter(waited=300)])["inversion_count"] == 0
    assert detect([holder(), waiter(waited=301)])["inversion_count"] == 1


@pytest.mark.parametrize("bad_wait", [math.nan, math.inf, -5, True, "ages"])
def test_nan_and_bad_ages_never_count_as_long_wait(bad_wait):
    w = waiter()
    w["created_ts"] = NOW - bad_wait if isinstance(bad_wait, (int, float)) \
        and not isinstance(bad_wait, bool) else bad_wait
    r = detect([holder(), w])
    assert r["inversion_count"] == 0
    assert r["counts"]["unknown_wait"] == 1


def test_future_created_ts_is_unknown_wait_not_negative():
    r = detect([holder(), waiter(waited=-1000)])
    assert r["inversion_count"] == 0 and r["counts"]["unknown_wait"] == 1


def test_missing_or_unknown_priority_excluded_never_assumed():
    h, w = holder(), waiter()
    del h["priority"]
    r = detect([h, w])
    assert r["inversion_count"] == 0 and r["counts"]["unknown_priority"] == 1
    r = detect([holder(priority="urgent!!"), waiter()])
    assert r["inversion_count"] == 0 and r["counts"]["unknown_priority"] == 1


def test_meta_priority_and_numeric_priority():
    h = holder()
    del h["priority"]
    h["meta"] = {"priority": "background"}
    assert detect([h, waiter()])["inversion_count"] == 1
    r = detect([holder(priority=1), waiter(priority=5)])
    assert r["inversion_count"] == 1
    assert detect([holder(priority=5), waiter(priority=1)])["inversion_count"] == 0
    assert detect([holder(priority=math.nan), waiter()])["inversion_count"] == 0


def test_free_capacity_means_waiter_is_not_blocked():
    cap = {"current_workers": 4, "target_workers": 4, "queue_depth": 1}
    r = detect([holder(), waiter()], cap)
    assert r["inversion_count"] == 0
    assert r["capacity"]["free_slots"] == 3
    assert r["capacity"]["waiter_can_claim"] is True


def test_full_capacity_from_autoscaler_and_queue_caps_shapes():
    cap = {"current_workers": 1, "target_workers": 3, "queue_depth": 1}
    r = detect([holder(), waiter()], cap)
    assert r["inversion_count"] == 1 and r["capacity"]["free_slots"] == 0
    assert r["capacity"]["capacity_incoming"] is True
    r = detect([holder(), waiter()], {"caps": {"max_active": 1}})
    assert r["inversion_count"] == 1 and r["capacity"]["total_slots"] == 1


def test_hostile_capacity_values_are_unknown_not_free():
    r = detect([holder(), waiter()],
               {"current_workers": math.nan, "free_slots": True})
    assert r["capacity"]["known"] is False
    assert r["inversion_count"] == 1  # premise: leased holders occupy slots


def test_done_failed_and_duplicate_jobs_ignored():
    jobs = [holder(), holder(), waiter(),
            waiter("done-1", state="done"), holder("f-1", state="failed")]
    r = detect(jobs)
    assert r["inversion_count"] == 1
    assert r["counts"]["duplicates_skipped"] == 1


def test_multiple_waiters_boost_to_highest_and_pairs_capped():
    jobs = [holder()] + [waiter(f"h-{i}", "normal", 400 + i) for i in range(5)]
    jobs.append(waiter("top", "interactive", 2000))
    r = detect(jobs, max_pairs=2)
    assert r["inversion_count"] == 6
    assert len(r["inversions"]) == 2 and r["inversions_truncated"] is True
    assert r["inheritance_boosts"][0]["boost_to_priority"] == "interactive"
    assert r["inheritance_boosts"][0]["blocked_waiter_ids"][0] == "top"


def test_status_shape_flat_lease_fields_and_iso_times():
    jobs = {"jobs": [
        {"id": "low", "state": "running", "priority": "background",
         "lease_until_ts": NOW + 60, "lease_node": "rig-a"},
        {"id": "high", "state": "queued", "priority": "interactive",
         "wait_seconds": 999},
    ]}
    r = detect(jobs)
    assert r["inversion_count"] == 1
    assert r["inversions"][0]["holder_node"] == "rig-a"


def test_bad_threshold_and_now_rejected():
    with pytest.raises(ValueError):
        detect([holder(), waiter()], wait_threshold_seconds=math.nan)
    with pytest.raises(ValueError):
        detect([holder(), waiter()], now=math.inf)
    with pytest.raises(ValueError):
        detect("not-jobs")


def test_cli_json_round_trip_and_strict_nan_rejection(tmp_path, capsys):
    path = tmp_path / "snap.json"
    path.write_text(json.dumps({"jobs": [holder(), waiter()],
                                "capacity": {"current_workers": 1}}))
    assert main(["--input", str(path), "--now", str(NOW)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["inversion_count"] == 1 and "SECRET" not in json.dumps(out)
    path.write_text('{"jobs": [{"id": "x", "created_ts": NaN}]}')
    assert main(["--input", str(path), "--now", str(NOW)]) == 2
    assert "error" in capsys.readouterr().err


def test_unknown_priority_holder_still_occupies_a_slot():
    mystery = holder("mystery")
    del mystery["priority"]
    r = detect([holder(), mystery, waiter()], {"current_workers": 2})
    assert r["capacity"]["free_slots"] == 0
    assert r["inversion_count"] == 1
