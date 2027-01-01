"""Disk I/O contention scheduling planner (offline, pure)."""
import copy
import json
import math

import pytest

from megacook.io_scheduling_flow import (
    IoSchedulingError, backup_job, cache_job, checkpoint_job,
    plan_io_scheduling)

NOW = 1_000_000
DEV = {"id": "nvme0", "bytes_per_sec": 1000, "iops": 100}


def job(jid, kind="store", device="nvme0", nbytes=1000, ops=0,
        bw=1000, iops=None, **kw):
    row = {"id": jid, "kind": kind, "device": device, "bytes": nbytes,
           "ops": ops}
    if bw is not None:
        row["bytes_per_sec"] = bw
    if iops is not None:
        row["iops"] = iops
    row.update(kw)
    return row


def plan(jobs, devices=(DEV,), **kw):
    kw.setdefault("now", NOW)
    return plan_io_scheduling(list(devices), jobs, **kw)


def by_id(rows):
    return {r["job_id"]: r for r in rows}


# --- staggering under contention -------------------------------------------

def test_full_rate_jobs_stagger_instead_of_piling_up():
    result = plan([job("a"), job("b"), job("c")])
    starts = [r["start"] for r in result["scheduled"]]
    assert starts == [NOW, NOW + 1, NOW + 2]
    assert result["devices"]["nvme0"]["peak_bytes_per_sec"] == 1000


def test_half_rate_jobs_share_the_device():
    result = plan([job("a", bw=500), job("b", bw=500), job("c", bw=500)])
    rows = by_id(result["scheduled"])
    assert rows["a"]["start"] == rows["b"]["start"] == NOW
    assert rows["c"]["start"] == NOW + 2  # 1000 bytes at 500 B/s
    assert rows["a"]["duration_seconds"] == 2


def test_iops_budget_binds_independently_of_bandwidth():
    # Tiny bytes, many ops: IOPS demand serialises despite free bandwidth.
    jobs = [job("a", nbytes=10, ops=100, bw=10, iops=100),
            job("b", nbytes=10, ops=100, bw=10, iops=100)]
    rows = by_id(plan(jobs)["scheduled"])
    assert rows["a"]["duration_seconds"] == 1
    assert rows["b"]["start"] == NOW + 1


def test_demand_over_budget_is_clamped_and_throttled():
    rows = by_id(plan([job("big", nbytes=4000, bw=10_000)])["scheduled"])
    assert rows["big"]["allocated_bytes_per_sec"] == 1000
    assert rows["big"]["throttled"] is True
    assert rows["big"]["duration_seconds"] == 4


def test_reserved_headroom_shrinks_effective_budget():
    dev = dict(DEV, reserved_bytes_per_sec=400)
    rows = by_id(plan([job("a", bw=1000)], devices=[dev])["scheduled"])
    assert rows["a"]["allocated_bytes_per_sec"] == 600
    assert rows["a"]["throttled"] is True


def test_no_headroom_defers_instead_of_dividing_by_zero():
    dev = dict(DEV, reserved_bytes_per_sec=1000)
    result = plan([job("a")], devices=[dev])
    assert result["scheduled"] == []
    assert result["deferred"][0]["reason"] == "no_headroom"


def test_devices_are_independent():
    dev2 = {"id": "sata0", "bytes_per_sec": 1000, "iops": 100}
    result = plan([job("a"), job("b", device="sata0")],
                  devices=[DEV, dev2])
    assert [r["start"] for r in result["scheduled"]] == [NOW, NOW]


def test_earliest_start_and_deadline_and_horizon():
    result = plan([
        job("later", earliest_start=NOW + 50),
        job("tight", nbytes=5000, deadline=NOW + 3),
        job("far", earliest_start=NOW + 90000),
    ])
    rows = by_id(result["scheduled"])
    assert rows["later"]["start"] == NOW + 50
    reasons = {r["job_id"]: r["reason"] for r in result["deferred"]}
    assert reasons == {"tight": "deadline_missed",
                       "far": "beyond_horizon"}


# --- priority: live checkpoints first, bulk to idle windows ----------------

def test_live_checkpoint_jumps_ahead_of_earlier_bulk_and_store():
    result = plan([
        job("backup1", kind="backup", nbytes=9000),
        job("store1"),
        job("ckpt", kind="checkpoint", live=True),
    ], idle_windows=[{"start": NOW + 100, "end": NOW + 200}])
    rows = by_id(result["scheduled"])
    assert rows["ckpt"]["tier"] == 0 and rows["ckpt"]["start"] == NOW
    assert rows["store1"]["start"] == NOW + 1
    assert rows["backup1"]["start"] == NOW + 100  # idle window, not NOW + 2
    assert rows["backup1"]["idle_window"] == {"start": NOW + 100,
                                              "end": NOW + 200}


def test_deferrable_without_idle_window_is_deferred_not_squeezed_in():
    result = plan([job("backup1", kind="backup"), job("cache1", kind="cache")])
    assert result["scheduled"] == []
    assert {r["reason"] for r in result["deferred"]} == {"no_idle_window"}


def test_deferrable_must_fit_wholly_inside_one_window():
    result = plan(
        [job("backup1", kind="backup", nbytes=5000)],  # 5s at full rate
        idle_windows=[{"start": NOW, "end": NOW + 3},
                      {"start": NOW + 10, "end": NOW + 20}])
    row = result["scheduled"][0]
    assert row["start"] == NOW + 10 and row["finish"] == NOW + 15


def test_deferrable_still_respects_budget_inside_window():
    jobs = [job("b1", kind="backup", nbytes=2000),
            job("b2", kind="backup", nbytes=2000)]
    result = plan(jobs, idle_windows=[{"start": NOW, "end": NOW + 3}])
    assert [r["job_id"] for r in result["scheduled"]] == ["b1"]
    assert result["deferred"][0]["job_id"] == "b2"
    assert result["deferred"][0]["reason"] == "no_idle_window"


def test_explicit_non_deferrable_backup_runs_now():
    result = plan([job("backup1", kind="backup", deferrable=False)])
    assert result["scheduled"][0]["start"] == NOW
    assert result["scheduled"][0]["tier"] == 2


def test_background_store_is_deferrable_interactive_is_tier1():
    result = plan([
        job("bg", priority="background"),
        job("fg", priority="interactive"),
        job("load", kind="model_load"),
    ], idle_windows=[{"start": NOW + 60, "end": NOW + 120}])
    rows = by_id(result["scheduled"])
    assert rows["fg"]["tier"] == 1 and rows["fg"]["start"] == NOW
    assert rows["load"]["tier"] == 2 and rows["load"]["start"] == NOW + 1
    assert rows["bg"]["tier"] == 3 and rows["bg"]["start"] == NOW + 60


def test_per_device_idle_window_does_not_leak_to_other_device():
    dev2 = {"id": "sata0", "bytes_per_sec": 1000, "iops": 100}
    result = plan([job("b1", kind="backup", device="sata0")],
                  devices=[DEV, dev2],
                  idle_windows=[{"device": "nvme0", "start": NOW,
                                 "end": NOW + 60}])
    assert result["deferred"][0]["reason"] == "no_idle_window"


def test_overlapping_idle_windows_merge():
    result = plan([job("b1", kind="backup", nbytes=5000)],
                  idle_windows=[{"start": NOW, "end": NOW + 3},
                                {"start": NOW + 2, "end": NOW + 6}])
    assert result["scheduled"][0]["start"] == NOW


# --- unknown budget fails closed -------------------------------------------

@pytest.mark.parametrize("device", [
    {"id": "nvme0"},
    {"id": "nvme0", "bytes_per_sec": 1000},
    {"id": "nvme0", "iops": 100},
    {"id": "nvme0", "bytes_per_sec": None, "iops": 100},
    {"id": "nvme0", "bytes_per_sec": 0, "iops": 100},
    {"id": "nvme0", "bytes_per_sec": 1000, "iops": 0},
])
def test_unknown_device_budget_defers_everything(device):
    result = plan([job("a"), job("ckpt", kind="checkpoint", live=True)],
                  devices=[device])
    assert result["scheduled"] == []
    assert {r["reason"] for r in result["deferred"]} == \
        {"unknown_device_budget"}
    assert result["devices"]["nvme0"]["known_budget"] is False
    # A deferred live checkpoint is a violation, not silently dropped.
    assert {"job_id": "ckpt", "reason": "live_checkpoint_deferred"} \
        in result["violations"]


def test_job_on_unlisted_device_fails_closed():
    result = plan([job("a", device="mystery0")])
    assert result["deferred"][0]["reason"] == "unknown_device_budget"


def test_unavailable_device_defers():
    result = plan([job("a")], devices=[dict(DEV, available=False)])
    assert result["deferred"][0]["reason"] == "device_unavailable"


# --- live leases pinned ------------------------------------------------------

def leased(jid, until, **kw):
    return job(jid, state="leased",
               lease={"lease_id": f"L-{jid}", "lease_until_ts": until}, **kw)


def test_live_lease_is_pinned_and_others_schedule_around_it():
    result = plan([leased("running-backup", NOW + 600, kind="backup",
                          nbytes=3000, deferrable=False),
                   job("store1")])
    assert result["pinned"][0]["job_id"] == "running-backup"
    assert result["pinned"][0]["finish"] == NOW + 3
    assert result["scheduled"][0]["start"] == NOW + 3


def test_expired_lease_becomes_pending_again():
    result = plan([leased("old", NOW - 1)])
    assert result["pinned"] == []
    assert result["scheduled"][0]["expired_lease"] is True
    assert result["scheduled"][0]["start"] == NOW


def test_pinned_over_budget_is_reported_not_throttled_away():
    result = plan([leased("hog", NOW + 600, bw=5000), job("store1")])
    assert {"job_id": "hog", "reason": "pinned_over_budget"} \
        in result["violations"]
    assert result["pinned"][0]["allocated_bytes_per_sec"] == 5000
    # Waits out the hog's 1000 bytes at its demanded 5000 B/s.
    assert result["scheduled"][0]["start"] == NOW + 0.2


def test_pinned_on_unknown_budget_is_a_violation():
    result = plan([leased("x", NOW + 600)], devices=[{"id": "nvme0"}])
    assert result["pinned"][0]["job_id"] == "x"
    assert {"job_id": "x", "reason": "pinned_on_unknown_budget"} \
        in result["violations"]


def test_kill_switch_plans_no_new_starts_but_reports_pinned():
    result = plan([leased("live", NOW + 600),
                   job("ckpt", kind="checkpoint", live=True)],
                  kill_switch_active=True)
    assert result["scheduled"] == []
    assert [r["job_id"] for r in result["pinned"]] == ["live"]
    assert result["deferred"][0]["reason"] == "kill_switch_active"


def test_schedule_cap_defers_the_rest_in_priority_order():
    result = plan([job("a"), job("b"),
                   job("ckpt", kind="checkpoint", live=True)],
                  max_scheduled=1)
    assert [r["job_id"] for r in result["scheduled"]] == ["ckpt"]
    assert {r["reason"] for r in result["deferred"]} == {"schedule_cap"}


# --- corrupt / partial writes never counted complete ------------------------

def test_verified_done_is_completed_and_not_rescheduled():
    result = plan([job("b1", kind="backup", state="done",
                       integrity="verified", bytes_written=1000)])
    assert result["completed"] == [{"job_id": "b1", "kind": "backup",
                                    "device_id": "nvme0", "verified": True}]
    assert result["scheduled"] == [] and result["incomplete"] == []


def test_checksum_evidence_completes_like_backup_manifest():
    result = plan([job("b1", kind="backup", state="done", checksum_ok=True)])
    assert [r["job_id"] for r in result["completed"]] == ["b1"]


@pytest.mark.parametrize("evidence,reason", [
    ({}, "unverified_write"),
    ({"integrity": "unverified"}, "unverified_write"),
    ({"integrity": "partial"}, "partial_write"),
    ({"integrity": "corrupt"}, "corrupt_write"),
    ({"integrity": "verified", "checksum_ok": False}, "corrupt_write"),
    ({"integrity": "verified", "bytes_written": 999}, "partial_write"),
    ({"integrity": "verified", "bytes_written": 1001}, "corrupt_write"),
    ({"checksum_ok": True, "bytes_written": 1}, "partial_write"),
])
def test_unproven_done_is_incomplete_and_rewritten_in_full(evidence, reason):
    result = plan([job("b1", kind="backup", state="done", **evidence)],
                  idle_windows=[{"start": NOW, "end": NOW + 60}])
    assert result["completed"] == []
    row = result["incomplete"][0]
    assert row["reason"] == reason
    assert row["counted_complete"] is False and row["rescheduled"] is True
    # Full rewrite at full size: the partial write earns no head start.
    assert result["scheduled"][0]["bytes"] == 1000
    assert result["scheduled"][0]["rewrite_of_incomplete"] is True


def test_partial_state_job_is_replanned_not_counted():
    result = plan([job("c1", kind="checkpoint", state="partial")])
    assert result["completed"] == []
    assert result["incomplete"][0]["reason"] == "partial_write"
    assert result["scheduled"][0]["start"] == NOW


def test_failed_is_terminal_skipped():
    result = plan([job("x", state="failed")])
    assert result["skipped"][0]["reason"] == "terminal_failed"
    assert result["scheduled"] == [] and result["incomplete"] == []


def test_incomplete_rewrite_deferred_when_no_idle_window():
    result = plan([job("b1", kind="backup", state="done",
                       integrity="corrupt")])
    assert result["incomplete"][0]["rescheduled"] is False
    assert result["deferred"][0]["reason"] == "no_idle_window"
    assert result["completed"] == []


# --- adapters composing existing shapes -------------------------------------

def test_checkpoint_adapter_live_status_gets_tier0():
    row = checkpoint_job({"job_id": "w1", "status": "running"},
                         device="nvme0", bytes=1000, bytes_per_sec=1000)
    result = plan([job("store1"), row])
    rows = by_id(result["scheduled"])
    assert rows["w1"]["tier"] == 0 and rows["w1"]["start"] == NOW
    assert rows["store1"]["start"] == NOW + 1


def test_checkpoint_adapter_resumable_is_not_live_and_terminal_refused():
    row = checkpoint_job({"job_id": "w1", "status": "resumable"},
                         device="nvme0", bytes=1000, bytes_per_sec=1000)
    assert plan([row])["scheduled"][0]["tier"] == 1
    with pytest.raises(IoSchedulingError):
        checkpoint_job({"job_id": "w1", "status": "done"},
                       device="nvme0", bytes=1, bytes_per_sec=1)
    with pytest.raises(IoSchedulingError):
        checkpoint_job({"job_id": "w1", "status": "mystery"},
                       device="nvme0", bytes=1, bytes_per_sec=1)


def test_backup_adapter_only_ok_verify_counts_complete():
    good = backup_job({"ok": True, "integrity": "ok", "snapshot": "/x"},
                      job_id="b1", device="nvme0", bytes=1000,
                      bytes_per_sec=1000)
    assert [r["job_id"] for r in plan([good])["completed"]] == ["b1"]
    bad = backup_job({"ok": False, "integrity": "ok"},
                     job_id="b2", device="nvme0", bytes=1000,
                     bytes_per_sec=1000)
    result = plan([bad], idle_windows=[{"start": NOW, "end": NOW + 60}])
    assert result["completed"] == []
    assert result["incomplete"][0]["reason"] == "unverified_write"


def test_cache_adapter_uses_snapshot_bytes_and_entries():
    row = cache_job({"entries": 100, "bytes": 1000, "hits": 3},
                    job_id="flush", device="nvme0",
                    bytes_per_sec=1000, iops=100)
    result = plan([row], idle_windows=[{"start": NOW, "end": NOW + 60}])
    assert result["scheduled"][0]["duration_seconds"] == 1
    assert result["scheduled"][0]["tier"] == 3
    with pytest.raises(IoSchedulingError):
        cache_job({"entries": 0, "bytes": 0}, job_id="f", device="nvme0",
                  bytes_per_sec=1)


# --- strict validation -------------------------------------------------------

@pytest.mark.parametrize("jobs", [
    [job("a"), job("a")],                                  # duplicate id
    [job("a", kind="defrag")],                             # unknown kind
    [job("a", state="sleeping")],                          # unknown state
    [job("a", priority="urgent")],                         # unknown priority
    [job("a", mystery=1)],                                 # unknown key
    [job("a", nbytes=True)],                               # bool as number
    [job("a", nbytes="1000")],                             # string number
    [job("a", bw=math.nan)],
    [job("a", bw=math.inf)],
    [job("a", bw=0)],
    [job("a", bw=None)],                                   # missing demand
    [job("a", nbytes=0, ops=0)],                           # nothing to do
    [job("a", ops=10)],                                    # ops, no iops
    [job("a", live=True)],                                 # live non-ckpt
    [job("a", kind="checkpoint", live=True, deferrable=True)],
    [job("a", checkpoint_status="running")],               # status non-ckpt
    [job("a", state="running")],                           # running, no lease
    [job("a", lease={"lease_id": "L", "lease_until_ts": NOW + 9})],
    [job("a", state="leased", lease={"lease_id": "L"})],   # no expiry proof
    [job("a", earliest_start=NOW + 10, deadline=NOW + 5)],
    [job("a", integrity="verified")],                      # pending+verified
    [job("a", state="failed", integrity="verified")],
    [job("a", remaining_bytes=1001)],
    [job(" a")],                                           # padded id
    ["not-a-dict"],
])
def test_malformed_jobs_raise(jobs):
    with pytest.raises(IoSchedulingError):
        plan(jobs)


@pytest.mark.parametrize("devices", [
    [DEV, DEV],
    [dict(DEV, bytes_per_sec=-1)],
    [dict(DEV, bytes_per_sec="1000")],
    [dict(DEV, iops=math.inf)],
    [dict(DEV, available="yes")],
    [dict(DEV, raid_level=5)],
    [dict(DEV, device="other")],                           # conflicting ids
])
def test_malformed_devices_raise(devices):
    with pytest.raises(IoSchedulingError):
        plan([job("a")], devices=devices)


@pytest.mark.parametrize("kwargs", [
    {"now": True}, {"now": math.nan}, {"now": "now"},
    {"horizon_seconds": 0}, {"horizon_seconds": 8 * 86400},
    {"kill_switch_active": "yes"}, {"max_scheduled": -1},
    {"idle_windows": [{"start": NOW + 5, "end": NOW}]},
    {"idle_windows": [{"device": "ghost", "start": NOW, "end": NOW + 5}]},
    {"idle_windows": [{"start": NOW, "end": NOW + 5, "label": "night"}]},
])
def test_malformed_plan_arguments_raise(kwargs):
    kwargs.setdefault("now", NOW)
    with pytest.raises(IoSchedulingError):
        plan_io_scheduling([DEV], [job("a")], **kwargs)


def test_bounds_are_enforced():
    with pytest.raises(IoSchedulingError):
        plan([job(f"j{i}") for i in range(2001)])
    with pytest.raises(IoSchedulingError):
        plan([], devices=[dict(DEV, id=f"d{i}") for i in range(129)])


def test_error_is_a_value_error():
    assert issubclass(IoSchedulingError, ValueError)


# --- purity / determinism ----------------------------------------------------

def test_inputs_not_mutated_and_plan_is_deterministic_json():
    devices = [dict(DEV)]
    jobs = [job("b1", kind="backup", nbytes=2500),
            job("ckpt", kind="checkpoint", live=True, nbytes=333),
            job("s1", ops=30, iops=7, nbytes=100, bw=90)]
    windows = [{"start": NOW + 10, "end": NOW + 100}]
    frozen = copy.deepcopy((devices, jobs, windows))
    first = plan_io_scheduling(devices, jobs, now=NOW, idle_windows=windows)
    second = plan_io_scheduling(devices, jobs, now=NOW, idle_windows=windows)
    assert (devices, jobs, windows) == frozen
    assert json.dumps(first, sort_keys=True) == \
        json.dumps(second, sort_keys=True)


def test_peak_never_exceeds_budget_without_pinned_work():
    jobs = [job(f"j{i}", nbytes=700 * (i + 1), bw=300 + 100 * i,
                ops=10 * i, iops=25) for i in range(8)]
    jobs.append(job("ckpt", kind="checkpoint", live=True, bw=900))
    result = plan(jobs)
    stats = result["devices"]["nvme0"]
    assert stats["peak_bytes_per_sec"] <= 1000
    assert stats["peak_iops"] <= 100
    assert len(result["scheduled"]) == 9
    # Independent overlap audit of the reported plan.
    for row in result["scheduled"]:
        concurrent = [r for r in result["scheduled"]
                      if r["start"] <= row["start"] < r["finish"]]
        assert sum(r["allocated_bytes_per_sec"] for r in concurrent) <= 1000
        assert sum(r["allocated_iops"] for r in concurrent) <= 100


def test_empty_plan_is_well_formed():
    result = plan([])
    assert result["scheduled"] == [] and result["deferred"] == []
    assert result["devices"]["nvme0"]["known_budget"] is True
    json.dumps(result)


def test_exact_fit_gap_between_contending_jobs_is_used():
    # Two full-rate jobs leave a 1s gap at NOW+1..NOW+2 once a third is
    # pinned by earliest_start; a 1s job must fit exactly in the gap.
    result = plan([
        job("a"),
        job("c", earliest_start=NOW + 2, deadline=NOW + 3),
        job("gap", priority="background", deferrable=False),
    ])
    rows = by_id(result["scheduled"])
    assert rows["a"]["start"] == NOW
    assert rows["gap"]["start"] == NOW + 1
    assert rows["c"]["start"] == NOW + 2


def test_two_pinned_jobs_together_over_budget_is_a_violation():
    result = plan([leased("p1", NOW + 600, bw=700),
                   leased("p2", NOW + 600, bw=700)])
    assert {"device_id": "nvme0", "reason": "pinned_over_budget"} \
        in result["violations"]


def test_terminal_checkpoint_status_without_terminal_state_raises():
    with pytest.raises(IoSchedulingError):
        plan([job("c1", kind="checkpoint", checkpoint_status="done")])
    # Matching terminal state with verification still counts complete.
    result = plan([job("c1", kind="checkpoint", checkpoint_status="done",
                       state="done", integrity="verified")])
    assert [r["job_id"] for r in result["completed"]] == ["c1"]
