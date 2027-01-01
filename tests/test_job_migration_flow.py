"""Offline stay-vs-migrate planner: break-even, checkpoint/lease safety,
proven-free target capacity, privacy, and fail-closed malformed input."""
from __future__ import annotations

import json
import math

import pytest

from megacook.job_migration_flow import (
    MigrationError, MigrationPolicy, plan_migration, plan_migrations,
)

NOW = 1_700_000_000.0


def job(**over):
    base = {
        "job_id": "job-1", "status": "running", "source_node": "rig-a",
        "remaining_seconds": 3600.0, "target_speedup": 2.0,
        "has_checkpoint": True, "checkpoint_bytes": 10_000_000,
        "checkpoint_at": NOW - 30, "checkpoint_seconds": 5.0,
        "restore_seconds": 10.0, "bandwidth_bytes_per_sec": 1_000_000.0,
        "memory_mb": 512, "slots": 1,
        "lease_until_ts": NOW + 3600,
    }
    base.update(over)
    return base


def target(**over):
    base = {
        "node_id": "rig-b", "peer_status": "healthy",
        "free_memory_mb": 8192, "free_slots": 4,
        "capacity_observed_at": NOW - 10,
    }
    base.update(over)
    return base


def plan(j=None, t=None, policy=None):
    return plan_migration(job() if j is None else j,
                          target() if t is None else t,
                          now=NOW, policy=policy)


# ---------------------------------------------------------------- happy path

def test_migrates_when_break_even_clearly_met():
    d = plan()
    assert d.action == "migrate" and d.reasons == ("break_even_met",)
    assert d.transfer_seconds == pytest.approx(10.0)
    assert d.downtime_seconds == pytest.approx(25.0)  # 5 pause + 10 xfer + 10 restore
    assert d.stay_finish_seconds == pytest.approx(3600.0)
    assert d.migrate_finish_seconds == pytest.approx(25.0 + 1800.0)
    assert d.saving_seconds == pytest.approx(1775.0)
    # downtime / (1 - 1/speedup) = 25 / 0.5
    assert d.break_even_remaining_seconds == pytest.approx(50.0)
    assert d.target_node == "rig-b" and d.job_id == "job-1"


def test_stays_when_remaining_work_too_small_to_amortise():
    d = plan(job(remaining_seconds=60.0))
    assert d.action == "stay" and "below_break_even" in d.reasons


def test_stays_when_target_not_faster_and_no_rescue():
    d = plan(job(target_speedup=1.0))
    assert d.action == "stay" and "below_break_even" in d.reasons
    assert d.break_even_remaining_seconds is None


def test_queue_wait_on_source_counts_toward_stay():
    d = plan(job(status="queued", lease_until_ts=None, has_checkpoint=False,
                 checkpoint_bytes=None, spec_bytes=1000,
                 remaining_seconds=600.0, target_speedup=1.0,
                 source_queue_wait_seconds=3600.0))
    assert d.action == "migrate"
    assert d.stay_finish_seconds == pytest.approx(4200.0)


def test_queued_job_needs_no_checkpoint_but_needs_known_spec_size():
    ok = plan(job(status="pending", lease_until_ts=None, has_checkpoint=False,
                  checkpoint_bytes=None, spec_bytes=0))
    assert ok.action == "migrate" and ok.transfer_seconds == 0.0
    unknown = plan(job(status="pending", lease_until_ts=None,
                       has_checkpoint=False, checkpoint_bytes=None))
    assert unknown.action == "stay"
    assert "unknown_transfer_size" in unknown.reasons


def test_deadline_rescue_bypasses_minimum_saving():
    # Saving is tiny but staying misses the deadline and migrating meets it.
    d = plan(job(remaining_seconds=100.0, target_speedup=1.1,
                 checkpoint_bytes=0, checkpoint_seconds=0.0,
                 restore_seconds=0.0, deadline_ts=NOW + 95))
    assert d.action == "migrate" and d.reasons == ("deadline_rescue",)


def test_never_migrates_into_missing_a_deadline_stay_would_meet():
    d = plan(job(remaining_seconds=100.0, target_speedup=0.5,
                 deadline_ts=NOW + 150, source_status="draining"))
    assert d.action == "stay" and "deadline_missed_by_migration" in d.reasons


def test_source_draining_migrates_even_without_saving():
    d = plan(job(target_speedup=1.0, source_status="draining"))
    assert d.action == "migrate" and d.reasons == ("source_unavailable",)


def test_deadline_slack_reported():
    d = plan(job(deadline_ts=NOW + 4000))
    assert d.deadline_slack_stay_seconds == pytest.approx(400.0)
    assert d.deadline_slack_migrate_seconds == pytest.approx(4000 - 1825.0)


def test_max_downtime_cap_blocks_running_migration():
    d = plan(policy=MigrationPolicy(max_downtime_seconds=10.0))
    assert d.action == "stay" and "downtime_over_limit" in d.reasons


def test_already_on_target_stays():
    d = plan(job(source_node="rig-b"))
    assert d.action == "stay" and "already_on_target" in d.reasons


def test_terminal_job_stays():
    for status in ("done", "failed", "cancelled"):
        d = plan(job(status=status))
        assert d.action == "stay" and "terminal" in d.reasons


# ------------------------------------------------------- checkpoint / lease

def test_live_lease_without_checkpoint_never_migrates():
    d = plan(job(has_checkpoint=False, source_status="down"))
    assert d.action == "stay" and "live_lease_without_checkpoint" in d.reasons


def test_running_without_checkpoint_blocked_even_if_lease_expired():
    d = plan(job(has_checkpoint=False, lease_until_ts=NOW - 5))
    assert d.action == "stay" and "no_checkpoint" in d.reasons


def test_unknown_checkpoint_size_fails_closed():
    d = plan(job(checkpoint_bytes=None))
    assert d.action == "stay" and "unknown_transfer_size" in d.reasons


def test_unknown_bandwidth_fails_closed():
    d = plan(job(bandwidth_bytes_per_sec=None))
    assert d.action == "stay" and "unknown_bandwidth" in d.reasons
    # ...but a known zero-byte transfer needs no bandwidth.
    d = plan(job(bandwidth_bytes_per_sec=None, checkpoint_bytes=0))
    assert d.action == "migrate" and d.transfer_seconds == 0.0


def test_unknown_downtime_components_fail_closed_for_running():
    for field in ("checkpoint_seconds", "restore_seconds"):
        j = job()
        del j[field]
        d = plan(j)
        assert d.action == "stay" and "unknown_downtime" in d.reasons


def test_stale_checkpoint_blocked():
    d = plan(job(checkpoint_at=NOW - 10_000))
    assert d.action == "stay" and "stale_checkpoint" in d.reasons


def test_unknown_checkpoint_age_blocked_for_live_lease():
    j = job()
    del j["checkpoint_at"]
    d = plan(j)
    assert d.action == "stay" and "unknown_checkpoint_age" in d.reasons


def test_stale_checkpoint_rescue_from_dead_source_counts_rework():
    d = plan(job(checkpoint_at=NOW - 600, lease_until_ts=NOW - 60,
                 source_status="down", target_speedup=1.0))
    assert d.action == "migrate" and d.reasons == ("source_unavailable",)
    assert d.rework_seconds == pytest.approx(600.0)
    assert d.migrate_finish_seconds == pytest.approx(25.0 + 4200.0)


def test_lease_expiring_during_migration_blocked():
    d = plan(job(lease_until_ts=NOW + 20))  # downtime is 25s + margin
    assert d.action == "stay"
    assert "lease_expires_during_migration" in d.reasons
    ok = plan(job(lease_until_ts=NOW + 20,
                  lease_renewable_during_migration=True))
    assert ok.action == "migrate"


def test_resumable_job_migrates_from_checkpoint():
    d = plan(job(status="resumable", lease_until_ts=None))
    assert d.action == "migrate"


def test_remote_queue_lease_shape_is_understood():
    j = job()
    del j["lease_until_ts"], j["source_node"]
    j["lease"] = {"lease_id": "l-abc", "node": "rig-a",
                  "lease_until_ts": NOW + 3600}
    assert plan(j).action == "migrate"
    j["has_checkpoint"] = False
    d = plan(j)
    assert d.action == "stay" and "live_lease_without_checkpoint" in d.reasons


# ------------------------------------------------------------- target proof

@pytest.mark.parametrize("status", ["degraded", "down", "unknown", None])
def test_unhealthy_or_unknown_peer_never_receives(status):
    d = plan(t=target(peer_status=status))
    assert d.action == "stay" and "target_not_healthy" in d.reasons


def test_degraded_peer_allowed_only_by_policy():
    d = plan(t=target(peer_status="degraded"),
             policy=MigrationPolicy(allow_degraded_target=True))
    assert d.action == "migrate"


def test_stale_or_missing_capacity_proof_blocked():
    for observed in (NOW - 10_000, None):
        d = plan(t=target(capacity_observed_at=observed))
        assert d.action == "stay"
        assert "capacity_not_proven_fresh" in d.reasons


def test_future_capacity_proof_blocked():
    d = plan(t=target(capacity_observed_at=NOW + 3600))
    assert d.action == "stay" and "capacity_not_proven_fresh" in d.reasons


def test_memory_headroom_enforced():
    # 512 MiB need, 15% headroom: 600 free is not enough, 1024 is.
    d = plan(t=target(free_memory_mb=600))
    assert d.action == "stay" and "insufficient_target_memory" in d.reasons
    assert plan(t=target(free_memory_mb=1024)).action == "migrate"
    d = plan(t=target(free_memory_mb=600),
             policy=MigrationPolicy(memory_headroom_fraction=0.0))
    assert d.action == "migrate"


def test_slot_headroom_and_unknown_capacity():
    d = plan(t=target(free_slots=0))
    assert d.action == "stay" and "insufficient_target_slots" in d.reasons
    d = plan(t=target(free_slots=1),
             policy=MigrationPolicy(reserve_slots=1))
    assert d.action == "stay" and "insufficient_target_slots" in d.reasons
    for field in ("free_memory_mb", "free_slots"):
        t = target()
        del t[field]
        d = plan(t=t)
        assert d.action == "stay" and "unknown_target_capacity" in d.reasons


def test_unknown_memory_need_blocked():
    j = job()
    del j["memory_mb"]
    d = plan(j)
    assert d.action == "stay" and "unknown_memory_need" in d.reasons


# ------------------------------------------------------------------- privacy

@pytest.mark.parametrize("flag", [{"private": True}, {"local_only": True},
                                  {"privacy": "local-only"},
                                  {"privacy": "private"}])
def test_private_job_never_leaves_the_host(flag):
    d = plan(job(**flag, source_status="down"))
    assert d.action == "stay" and "private_local_only" in d.reasons
    ok = plan(job(**flag), target(is_local=True))
    assert ok.action == "migrate"


def test_unknown_privacy_value_fails_closed():
    d = plan(job(privacy="sort-of-secret"))
    assert d.action == "stay" and "invalid_privacy" in d.reasons


# -------------------------------------------------------------- malformed

@pytest.mark.parametrize("field,value", [
    ("remaining_seconds", math.nan), ("remaining_seconds", math.inf),
    ("remaining_seconds", -1), ("remaining_seconds", "3600"),
    ("remaining_seconds", True), ("checkpoint_bytes", -5),
    ("checkpoint_bytes", 1.5), ("bandwidth_bytes_per_sec", 0),
    ("bandwidth_bytes_per_sec", math.nan), ("target_speedup", 0),
    ("target_speedup", math.inf), ("memory_mb", -1),
    ("deadline_ts", math.nan), ("lease_until_ts", "soon"),
    ("checkpoint_at", math.inf),
])
def test_malformed_job_fields_fail_closed(field, value):
    d = plan(job(**{field: value}))
    assert d.action == "stay"
    assert any(r.startswith("invalid_") for r in d.reasons)


@pytest.mark.parametrize("field,value", [
    ("free_memory_mb", math.nan), ("free_slots", -1),
    ("free_slots", 1.5), ("capacity_observed_at", "now"),
    ("peer_status", 42),
])
def test_malformed_target_fields_fail_closed(field, value):
    d = plan(t=target(**{field: value}))
    assert d.action == "stay"
    assert any(r.startswith("invalid_") or r == "target_not_healthy"
               for r in d.reasons)


def test_unknown_status_and_missing_ids_fail_closed():
    assert plan(job(status="teleporting")).action == "stay"
    j = job()
    del j["job_id"]
    d = plan(j)
    assert d.action == "stay" and "invalid_job_id" in d.reasons
    t = target()
    del t["node_id"]
    assert plan(t=t).action == "stay"


def test_unknown_remaining_work_fails_closed():
    j = job()
    del j["remaining_seconds"]
    d = plan(j)
    assert d.action == "stay" and "unknown_remaining_work" in d.reasons


def test_caller_errors_raise():
    with pytest.raises(MigrationError):
        plan_migration("nope", target(), now=NOW)
    with pytest.raises(MigrationError):
        plan_migration(job(), target(), now=math.nan)
    with pytest.raises(MigrationError):
        MigrationPolicy(min_saving_fraction=2.0)
    with pytest.raises(MigrationError):
        MigrationPolicy(memory_headroom_fraction=math.nan)


def test_decision_is_json_safe_and_immutable():
    d = plan(job(target_speedup=1.0, source_status="down"))
    payload = json.loads(json.dumps(d.to_dict(), allow_nan=False))
    assert payload["action"] == "migrate"
    assert payload["break_even_remaining_seconds"] is None
    with pytest.raises(Exception):
        d.action = "stay"


# --------------------------------------------------------------------- batch

def test_batch_picks_best_target_and_reserves_capacity():
    big = target(node_id="rig-b", free_slots=1, free_memory_mb=1024)
    small = target(node_id="rig-c", free_slots=1, free_memory_mb=1024)
    jobs = [job(job_id="j1"), job(job_id="j2"), job(job_id="j3")]
    decisions = plan_migrations(jobs, [big, small], now=NOW)
    migrated = [d for d in decisions if d.action == "migrate"]
    # Two targets with one slot each: the third job must not oversubscribe.
    assert len(migrated) == 2
    assert {d.target_node for d in migrated} == {"rig-b", "rig-c"}
    stayed = [d for d in decisions if d.action == "stay"]
    assert len(stayed) == 1
    assert "insufficient_target_slots" in stayed[0].reasons


def test_batch_allocates_to_earliest_deadline_first():
    only = target(free_slots=1, free_memory_mb=1024)
    late = job(job_id="late", deadline_ts=NOW + 100_000)
    urgent = job(job_id="urgent", deadline_ts=NOW + 4000)
    decisions = plan_migrations([late, urgent], [only], now=NOW)
    by_id = {d.job_id: d for d in decisions}
    assert by_id["urgent"].action == "migrate"
    assert by_id["late"].action == "stay"
    # Output preserves input order regardless of allocation order.
    assert [d.job_id for d in decisions] == ["late", "urgent"]


def test_batch_duplicate_job_ids_never_both_migrate():
    decisions = plan_migrations([job(), job()], [target()], now=NOW)
    assert [d.action for d in decisions] == ["stay", "stay"]
    assert all("duplicate_job_id" in d.reasons for d in decisions)


def test_batch_duplicate_target_ids_are_excluded():
    decisions = plan_migrations([job()], [target(), target()], now=NOW)
    assert decisions[0].action == "stay"


def test_queued_row_with_live_lease_still_needs_checkpoint():
    d = plan(job(status="pending", has_checkpoint=False,
                 checkpoint_bytes=None, spec_bytes=100))
    assert d.action == "stay"
    assert "live_lease_without_checkpoint" in d.reasons


def test_huge_ints_fail_closed_not_overflow():
    assert plan(job(remaining_seconds=10 ** 400)).action == "stay"
    assert plan(job(checkpoint_bytes=10 ** 400)).action == "stay"
    with pytest.raises(MigrationError):
        plan_migration(job(), target(), now=10 ** 400)


def test_freshness_boundaries_are_inclusive():
    assert plan(job(checkpoint_at=NOW - 300),
                target(capacity_observed_at=NOW - 120)).action == "migrate"
    assert plan(job(checkpoint_at=NOW - 301)).action == "stay"
    assert plan(t=target(capacity_observed_at=NOW - 121)).action == "stay"


def test_inputs_are_not_mutated():
    import copy
    j, t = job(), target()
    j_before, t_before = copy.deepcopy(j), copy.deepcopy(t)
    plan_migrations([j, job(job_id="j2")], [t], now=NOW)
    assert j == j_before and t == t_before


def test_batch_no_targets_and_malformed_job_isolated():
    assert plan_migrations([job()], [], now=NOW)[0].reasons == ("no_target",)
    decisions = plan_migrations(
        [job(job_id="bad", remaining_seconds=math.nan), job(job_id="good")],
        [target()], now=NOW)
    assert decisions[0].action == "stay"
    assert decisions[1].action == "migrate"
