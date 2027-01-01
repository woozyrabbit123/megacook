"""Offline admission control: accept / defer / reject, executes nothing."""
import copy
import json
import subprocess
import sys

import pytest

from megacook.admission_control_flow import evaluate, evaluate_batch, main


def snap(**kw):
    base = {
        "total_slots": 4,
        "busy_slots": 1,
        "reserved_slots": 1,
        "quota_remaining": 10,
        "quota_total": 100,
        "quota_reset_in_seconds": 60,
        "local_slots_free": 2,
        "expected_wait_seconds": 30,
    }
    base.update(kw)
    return base


def job(**kw):
    base = {"id": "j1", "priority": "normal", "estimated_seconds": 10,
            "deadline_in_seconds": 600, "quota_units": 1}
    base.update(kw)
    return base


# --- accept path -----------------------------------------------------------

def test_accept_within_capacity_quota_deadline():
    d = evaluate(job(), snap())
    assert d["decision"] == "accept"
    assert d["placement"] == "any"
    assert d["consumes"] == {"slots": 1, "quota_units": 1}
    assert d["retry_after_seconds"] is None


def test_priority_may_use_reserved_headroom_normal_may_not():
    # free = 3, reserved = 3: only priority work may dip into the reserve.
    s = snap(busy_slots=1, reserved_slots=3)
    normal = evaluate(job(), s)
    assert normal["decision"] == "defer"
    assert "reserved_headroom" in normal["reasons"]
    prio = evaluate(job(priority="priority"), s)
    assert prio["decision"] == "accept"
    assert "uses_reserved_headroom" in prio["reasons"]


def test_low_priority_also_respects_reserve():
    d = evaluate(job(priority="low"), snap(busy_slots=3, reserved_slots=1))
    assert d["decision"] == "defer" and "reserved_headroom" in d["reasons"]


# --- capacity --------------------------------------------------------------

def test_capacity_full_defers_with_retry_hint():
    d = evaluate(job(priority="priority"), snap(busy_slots=4, reserved_slots=0))
    assert d["decision"] == "defer"
    assert "capacity_full" in d["reasons"]
    assert d["retry_after_seconds"] == 30
    assert d["consumes"] == {"slots": 0, "quota_units": 0}


def test_unknown_capacity_fails_closed_to_defer_never_accept():
    for s in (snap(total_slots=None), snap(busy_slots=None),
              snap(reserved_slots=None), snap(quota_remaining=None),
              snap(total_slots="4"), snap(busy_slots=99), snap(total_slots=True),
              snap(total_slots=float("nan")), "not-a-dict", None):
        d = evaluate(job(), s)
        assert d["decision"] == "defer", s
        assert "capacity_unknown" in d["reasons"] or "quota_unknown" in d["reasons"]


def test_slots_needed_beyond_free_defers():
    d = evaluate(job(slots_needed=3), snap())  # free 3 minus reserve 1 = 2 usable
    assert d["decision"] == "defer"
    assert evaluate(job(slots_needed=2), snap())["decision"] == "accept"


# --- quota -----------------------------------------------------------------

def test_quota_exhausted_defers_until_reset():
    d = evaluate(job(quota_units=5), snap(quota_remaining=2))
    assert d["decision"] == "defer"
    assert "quota_exhausted" in d["reasons"]
    assert d["retry_after_seconds"] == 60


def test_quota_unknown_reset_still_defers_without_hint():
    d = evaluate(job(quota_units=5),
                 snap(quota_remaining=2, quota_reset_in_seconds=None))
    assert d["decision"] == "defer" and d["retry_after_seconds"] is None


def test_quota_units_beyond_total_ever_rejects():
    d = evaluate(job(quota_units=101), snap())
    assert d["decision"] == "reject"
    assert "quota_exceeds_total" in d["reasons"]


def test_zero_quota_job_ignores_unknown_quota():
    d = evaluate(job(quota_units=0), snap(quota_remaining=None))
    assert d["decision"] == "accept"


# --- deadline feasibility ----------------------------------------------------

def test_estimate_beyond_deadline_rejects_outright():
    d = evaluate(job(estimated_seconds=700), snap())
    assert d["decision"] == "reject"
    assert "deadline_infeasible" in d["reasons"]


def test_deferral_that_would_miss_deadline_rejects_instead():
    # Full now; waiting the expected 30s + 10s run misses a 35s deadline.
    d = evaluate(job(priority="priority", deadline_in_seconds=35),
                 snap(busy_slots=4, reserved_slots=0))
    assert d["decision"] == "reject"
    assert "would_miss_deadline_if_deferred" in d["reasons"]


def test_quota_reset_after_deadline_rejects():
    d = evaluate(job(quota_units=5, deadline_in_seconds=65),
                 snap(quota_remaining=0))  # reset 60 + run 10 > 65
    assert d["decision"] == "reject"
    assert "would_miss_deadline_if_deferred" in d["reasons"]


def test_no_deadline_never_deadline_rejects():
    d = evaluate(job(deadline_in_seconds=None, estimated_seconds=10**5),
                 snap(busy_slots=4, reserved_slots=0))
    assert d["decision"] == "defer"


def test_exact_deadline_fit_accepts():
    d = evaluate(job(estimated_seconds=600), snap())
    assert d["decision"] == "accept"


# --- private jobs: local only ------------------------------------------------

def test_private_job_admitted_local_only():
    d = evaluate(job(private=True), snap())
    assert d["decision"] == "accept"
    assert d["placement"] == "local-only"


def test_private_job_requesting_remote_rejects():
    d = evaluate(job(private=True, placement="remote"), snap())
    assert d["decision"] == "reject"
    assert "private_remote_forbidden" in d["reasons"]


def test_private_job_without_local_capacity_defers_despite_global_free():
    d = evaluate(job(private=True), snap(local_slots_free=0))
    assert d["decision"] == "defer"
    assert "local_capacity_full" in d["reasons"]


def test_private_job_unknown_local_capacity_fails_closed():
    d = evaluate(job(private=True), snap(local_slots_free=None))
    assert d["decision"] == "defer"
    assert "capacity_unknown" in d["reasons"]


def test_nonprivate_remote_placement_preserved():
    assert evaluate(job(placement="remote"), snap())["placement"] == "remote"


# --- invalid jobs --------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {}, {"id": ""}, {"id": "x" * 129}, {"id": "a\nb"}, {"id": 7},
    job(priority="urgent"), job(estimated_seconds=0),
    job(estimated_seconds=-1), job(estimated_seconds=float("inf")),
    job(estimated_seconds="10"), job(estimated_seconds=True),
    job(deadline_in_seconds=-5), job(quota_units=-1), job(quota_units=1.5),
    job(quota_units=True), job(private="yes"), job(placement="moon"),
    job(slots_needed=0), job(slots_needed=10**9), "nope", None,
])
def test_invalid_job_rejects_not_crashes(bad):
    d = evaluate(bad, snap())
    assert d["decision"] == "reject"
    assert "invalid_job" in d["reasons"]


# --- batch ---------------------------------------------------------------------

def test_batch_priority_first_and_consumes_capacity_and_quota():
    s = snap(total_slots=3, busy_slots=0, reserved_slots=1,
             quota_remaining=2, local_slots_free=2)
    jobs = [job(id="normal1"), job(id="prio", priority="priority"),
            job(id="normal2")]
    out = evaluate_batch(jobs, s)
    by_id = {d["job_id"]: d for d in out["decisions"]}
    # Original order preserved in output...
    assert [d["job_id"] for d in out["decisions"]] == ["normal1", "prio", "normal2"]
    # ...but priority admitted first, normal1 takes the non-reserved slot,
    # normal2 then has neither slot nor quota left.
    assert by_id["prio"]["decision"] == "accept"
    assert by_id["normal1"]["decision"] == "accept"
    assert by_id["normal2"]["decision"] == "defer"
    assert out["summary"] == {"accept": 2, "defer": 1, "reject": 0}
    assert out["remaining"]["quota_remaining"] == 0
    # The one free slot left is the reserved headroom, still held.
    assert out["remaining"]["free_slots"] == 1


def test_batch_duplicate_ids_reject_later_ones():
    out = evaluate_batch([job(id="dup"), job(id="dup")], snap())
    assert out["decisions"][0]["decision"] == "accept"
    assert out["decisions"][1]["decision"] == "reject"
    assert "duplicate_job_id" in out["decisions"][1]["reasons"]


def test_batch_does_not_mutate_inputs():
    jobs, s = [job(), job(id="j2", private=True)], snap()
    frozen = copy.deepcopy((jobs, s))
    evaluate_batch(jobs, s)
    assert (jobs, s) == frozen


def test_batch_unknown_capacity_defers_everything_valid():
    out = evaluate_batch([job(), job(id="j2", priority="priority")],
                         snap(total_slots=None))
    assert out["summary"] == {"accept": 0, "defer": 2, "reject": 0}
    assert out["remaining"]["free_slots"] is None


def test_batch_rejects_oversized_and_nonlist():
    with pytest.raises(ValueError):
        evaluate_batch([job(id=f"j{i}") for i in range(1001)], snap())
    with pytest.raises(ValueError):
        evaluate_batch("nope", snap())


# --- CLI -----------------------------------------------------------------------

def _run_cli(payload, *args):
    return subprocess.run(
        [sys.executable, "-m", "megacook.admission_control_flow", *args],
        input=payload, capture_output=True, text=True, timeout=30)


def test_cli_json_round_trip():
    payload = json.dumps({"snapshot": snap(),
                          "jobs": [job(), job(id="p", private=True)]})
    r = _run_cli(payload, "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["summary"]["accept"] == 2
    assert out["decisions"][1]["placement"] == "local-only"
    assert out["executed"] is False


def test_cli_human_output():
    r = _run_cli(json.dumps({"snapshot": snap(), "jobs": [job()]}))
    assert r.returncode == 0
    assert "j1: accept" in r.stdout


@pytest.mark.parametrize("payload", [
    "not json", "[]", "{}", '{"snapshot": {}, "jobs": {}}',
    '{"snapshot": {}, "jobs": [], "jobs": []}',  # duplicate key
    '{"snapshot": {}, "jobs": [{"id": NaN}]}',
    '{"snapshot": {}, "jobs": [], "extra": 1}',
])
def test_cli_malformed_input_exits_2(payload):
    r = _run_cli(payload, "--json")
    assert r.returncode == 2
    assert r.stdout == ""


def test_cli_oversized_input_exits_2():
    r = _run_cli(" " * (1024 * 1024 + 1), "--json")
    assert r.returncode == 2


def test_main_missing_input_file_exits_2(capsys):
    assert main(["--json", "--input", "/nonexistent/nope.json"]) == 2


# --- hostile review ------------------------------------------------------------

def test_typo_private_key_rejects_instead_of_admitting_public():
    bad = job()
    bad["privte"] = True
    assert evaluate(bad, snap())["decision"] == "reject"


def test_unknown_snapshot_key_fails_closed():
    s = snap()
    s["total_slotz"] = 99
    assert evaluate(job(), s)["decision"] == "defer"


def test_reserve_larger_than_total_is_untrustworthy():
    d = evaluate(job(), snap(reserved_slots=99))
    assert d["decision"] == "defer" and "capacity_unknown" in d["reasons"]


def test_batch_private_jobs_consume_local_capacity():
    out = evaluate_batch([job(id="a", private=True),
                          job(id="b", private=True)],
                         snap(local_slots_free=1))
    assert [d["decision"] for d in out["decisions"]] == ["accept", "defer"]
    assert out["remaining"]["local_slots_free"] == 0


def test_unknown_wait_with_deadline_flags_at_risk_not_reject():
    d = evaluate(job(priority="priority"),
                 snap(busy_slots=4, reserved_slots=0,
                      expected_wait_seconds=None))
    assert d["decision"] == "defer"
    assert "deadline_at_risk" in d["reasons"]
    assert d["retry_after_seconds"] is None


def test_capacity_and_quota_both_reported_retry_is_latest():
    d = evaluate(job(priority="priority", quota_units=5),
                 snap(busy_slots=4, reserved_slots=0, quota_remaining=0))
    assert d["decision"] == "defer"
    assert {"capacity_full", "quota_exhausted"} <= set(d["reasons"])
    assert d["retry_after_seconds"] == 60  # quota reset, later than wait 30


def test_invalid_job_id_not_echoed_unbounded_or_with_controls():
    for bad_id in ("x" * 5000, "a\nINJECTED"):
        d = evaluate(job(id=bad_id), snap())
        assert d["decision"] == "reject" and d["job_id"] is None
