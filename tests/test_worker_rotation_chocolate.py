"""Offline worker-rotation plan: keep/rotate/retire, never executes."""
from __future__ import annotations

import copy
import json
import math
import os

import pytest

from megacook.worker_checkpoint import proc_start_time
from megacook.worker_rotation import plan_worker_rotation

NOW = 1_000_000.0


def worker(wid="w1", **kw):
    base = {"worker_id": wid, "heartbeat_at": NOW - 5, "started_at": NOW - 600}
    base.update(kw)
    return base


def cp(job="j1", status="done", owner=None, **kw):
    base = {
        "version": 1, "job_id": job, "status": status, "owner": owner,
        "created_at": NOW - 600, "updated_at": NOW - 60,
        "heartbeat_at": NOW - 60, "model": "opencode/free-a",
    }
    base.update(kw)
    return base


def by_id(plan):
    return {w["worker_id"]: w for w in plan["workers"]}


def test_healthy_keep_degraded_rotate_down_terminal_retire():
    plan = plan_worker_rotation(
        pool_status={"desired": 3, "running": 1, "queue_depth": 0},
        workers=[
            worker("healthy"),
            worker("degraded", heartbeat_at=NOW - 15 * 3),
            worker("down", heartbeat_at=NOW - 15 * 6, started_at=NOW - 90_000),
        ],
        checkpoints=[cp("j-down", owner={"instance": "down", "pid": 999999})],
        now=NOW,
    )
    got = by_id(plan)
    assert got["healthy"]["action"] == "keep"
    assert got["degraded"]["action"] == "rotate"
    assert "heartbeat_degraded" in got["degraded"]["reasons"]
    assert got["down"]["action"] == "retire"
    assert "heartbeat_down" in got["down"]["reasons"]
    assert plan["executes"] is False and plan["dry_run"] is True
    assert plan["summary"] == {"keep": 1, "rotate": 1, "retire": 1, "blocked": 0, "total": 3}


def test_live_lease_never_rotated_even_when_down_aged_and_failing():
    plan = plan_worker_rotation(
        pool_status={"desired": 0, "by_model": {"opencode/free-a": {"ok": 0, "failed": 9, "rate_limited": 9}}},
        workers=[worker("leased", heartbeat_at=NOW - 100_000, started_at=NOW - 200_000,
                        model="opencode/free-a", lease_until_ts=NOW + 60)],
        now=NOW,
    )
    w = plan["workers"][0]
    assert w["action"] == "keep" and w["lease_live"] is True
    assert w["reasons"][0] == "live_lease"


def test_lease_expiry_boundary_and_iso_lease():
    plan = plan_worker_rotation(workers=[
        worker("expired", heartbeat_at=NOW - 1000, started_at=NOW - 90_000,
               lease={"worker_id": "expired", "lease_until_ts": NOW}),
        worker("iso", lease={"worker_id": "iso", "lease_until": "1970-01-12T13:46:40Z"}),
    ], now=NOW)
    got = by_id(plan)
    assert got["expired"]["lease_live"] is False
    assert got["expired"]["action"] == "retire"
    # NOW is 1970-01-12T13:46:40Z exactly: lease at expiry is not live.
    assert got["iso"]["lease_live"] is False


@pytest.mark.parametrize("lease", [
    {"lease_until_ts": float("nan")},
    {"lease_until_ts": "soon"},
    {"lease_until_ts": True},
    {},
    {"worker_id": "someone-else", "lease_until_ts": NOW + 60},
])
def test_unverifiable_lease_fails_closed_to_keep(lease):
    plan = plan_worker_rotation(
        workers=[worker("w", heartbeat_at=NOW - 100_000, started_at=NOW - 200_000, lease=lease)],
        now=NOW)
    w = plan["workers"][0]
    assert w["action"] == "keep" and w["blocked"] is True
    assert "lease_unverifiable" in w["reasons"]


def test_active_checkpoint_live_owner_is_a_live_lease():
    owner = {"instance": "w", "pid": os.getpid(), "start": proc_start_time(os.getpid())}
    plan = plan_worker_rotation(
        workers=[worker("w", heartbeat_at=NOW - 100_000)],
        checkpoints=[cp("j-live", status="running", owner=owner, heartbeat_at=NOW - 100_000)],
        now=NOW)
    w = plan["workers"][0]
    assert w["action"] == "keep" and w["lease_live"] is True


def test_active_checkpoint_dead_owner_rotates_to_recover_and_resumable_rotates():
    dead = {"instance": "a", "pid": 999999, "start": 1}
    plan = plan_worker_rotation(workers=[worker("a"), worker("b")], checkpoints=[
        cp("j-a", status="running", owner=dead),
        cp("j-b", status="resumable", owner={"instance": "b", "pid": 999998, "start": 1}),
    ], now=NOW)
    got = by_id(plan)
    assert got["a"]["action"] == "rotate" and "active_checkpoint_owner_dead" in got["a"]["reasons"]
    assert got["b"]["action"] == "rotate" and "resumable_checkpoint" in got["b"]["reasons"]


def test_active_checkpoint_without_owner_or_child_identity_keeps_blocked():
    plan = plan_worker_rotation(workers=[worker("w")],
                                checkpoints=[cp("j", status="claimed", owner=None)], now=NOW)
    # Unmatched ownerless checkpoint is surfaced as its own worker, not hidden.
    actions = {w["action"] for w in plan["workers"]}
    assert actions == {"keep"}
    assert any(w["blocked"] for w in plan["workers"])


def test_corrupt_checkpoint_keeps_blocked_and_leaks_nothing():
    secret = "sk-planted-secret-value"
    bad = cp("j-bad", status="corrupt", owner={"instance": "w", "pid": 999999},
             error=f"boom {secret}", answer=secret, session_id=secret,
             workdir=f"/home/x/{secret}", prompt=secret)
    plan = plan_worker_rotation(
        pool_status={"queue_file": f"/home/x/{secret}", "checkpoint_dir": f"/home/x/{secret}"},
        workers=[worker("w", heartbeat_at=NOW - 100_000, started_at=NOW - 200_000,
                        api_key=secret)],
        checkpoints=[bad], now=NOW)
    w = by_id(plan)["w"]
    assert w["action"] == "keep" and w["blocked"] is True
    assert "corrupt_checkpoint" in w["reasons"]
    assert secret not in json.dumps(plan)


@pytest.mark.parametrize("heartbeat_at", [NOW + 3600, float("nan"), float("inf"), "recent", True])
def test_future_or_corrupt_heartbeat_is_unknown_never_healthy_or_retired(heartbeat_at):
    plan = plan_worker_rotation(
        workers=[worker("w", heartbeat_at=heartbeat_at, started_at=NOW - 200_000)], now=NOW)
    w = plan["workers"][0]
    assert w["action"] == "keep" and w["blocked"] is True
    assert w["liveness"] == "unknown"


def test_derived_workers_grouped_by_checkpoint_owner_and_unmatched_surfaced():
    plan = plan_worker_rotation(checkpoints=[
        cp("j1", owner={"instance": "inst-a", "pid": 999999}),
        cp("j2", owner={"instance": "inst-a", "pid": 999999}),
        cp("j3", status="resumable", owner={"instance": "inst-b", "pid": 999998}),
    ], now=NOW)
    got = by_id(plan)
    assert got["inst-a"]["checkpoint_counts"]["done"] == 2
    assert got["inst-a"]["job_ids"] == ["j1", "j2"]
    assert got["inst-b"]["action"] == "rotate"

    plan2 = plan_worker_rotation(workers=[worker("explicit")],
                                 checkpoints=[cp("jx", status="resumable",
                                                 owner={"instance": "other", "pid": 999997})],
                                 now=NOW)
    assert set(by_id(plan2)) == {"explicit", "other"}


def test_pool_backoff_defers_rotation_but_not_retirement():
    plan = plan_worker_rotation(
        pool_status={"desired": 2, "backoff_remaining": 120},
        workers=[worker("degraded", heartbeat_at=NOW - 45),
                 worker("down", heartbeat_at=NOW - 1000, started_at=NOW - 90_000)],
        now=NOW)
    got = by_id(plan)
    assert got["degraded"]["action"] == "keep" and got["degraded"]["deferred"] is True
    assert "pool_backoff_active" in got["degraded"]["reasons"]
    assert got["down"]["action"] == "retire"
    assert "pool_backoff_active" in plan["warnings"]


def test_surplus_over_desired_retires_oldest_idle_but_never_leased():
    plan = plan_worker_rotation(
        pool_status={"desired": 2},
        workers=[worker("young", started_at=NOW - 60),
                 worker("old", started_at=NOW - 3000),
                 worker("leased", started_at=NOW - 5000, lease_until_ts=NOW + 60)],
        now=NOW)
    got = by_id(plan)
    assert got["leased"]["action"] == "keep"
    assert got["old"]["action"] == "retire" and "surplus_over_desired" in got["old"]["reasons"]
    assert got["young"]["action"] == "keep"


def test_model_failures_and_unknown_model_rotate():
    plan = plan_worker_rotation(
        pool_status={"models": ["opencode/free-a"],
                     "by_model": {"opencode/free-a": {"ok": 1, "failed": 5, "rate_limited": 0}}},
        workers=[worker("failing", model="opencode/free-a"),
                 worker("stale-model", model="opencode/gone")],
        now=NOW)
    got = by_id(plan)
    assert got["failing"]["action"] == "rotate" and "model_failure_rate" in got["failing"]["reasons"]
    assert got["stale-model"]["action"] == "rotate" and "model_not_in_pool" in got["stale-model"]["reasons"]


def test_peer_heartbeat_applies_only_to_matching_worker():
    plan = plan_worker_rotation(
        heartbeat={"peer_id": "peer-node", "peer_status": "down", "last_peer_ts": NOW - 1000},
        workers=[{"worker_id": "peer-node", "started_at": NOW - 90_000},
                 worker("local")],
        now=NOW)
    got = by_id(plan)
    assert plan["heartbeat"]["liveness"] == "down"
    assert got["peer-node"]["action"] == "retire"
    assert got["local"]["action"] == "keep" and got["local"]["liveness"] == "healthy"


def test_aged_healthy_worker_rotates_and_recent_down_worker_rotates_not_retires():
    plan = plan_worker_rotation(workers=[
        worker("aged", started_at=NOW - 7200),
        worker("recent-down", heartbeat_at=NOW - 1000, started_at=NOW - 1200),
    ], now=NOW)
    got = by_id(plan)
    assert got["aged"]["action"] == "rotate" and "worker_age" in got["aged"]["reasons"]
    assert got["recent-down"]["action"] == "rotate"


def test_duplicate_workers_and_conflicting_checkpoints_fail_closed():
    plan = plan_worker_rotation(workers=[
        worker("dup", heartbeat_at=NOW - 100_000, started_at=NOW - 200_000),
        worker("dup", lease_until_ts=NOW + 60),
    ], checkpoints=[
        cp("same", status="done", owner={"instance": "dup", "pid": 999999}),
        cp("same", status="running", owner={"instance": "dup", "pid": os.getpid(),
                                            "start": proc_start_time(os.getpid())}),
    ], now=NOW)
    assert len(plan["workers"]) == 1
    assert plan["workers"][0]["action"] == "keep"


def test_inputs_unmutated_and_plan_deterministic():
    pool = {"desired": 1, "by_model": {"opencode/free-a": {"ok": 0, "failed": 4}}}
    workers = [worker("b", model="opencode/free-a"), worker("a")]
    checkpoints = [cp("j", owner={"instance": "a", "pid": 999999})]
    snapshot = copy.deepcopy((pool, workers, checkpoints))
    first = plan_worker_rotation(pool_status=pool, workers=workers,
                                 checkpoints=checkpoints, now=NOW)
    second = plan_worker_rotation(pool_status=pool, workers=workers,
                                  checkpoints=checkpoints, now=NOW)
    assert first == second
    assert (pool, workers, checkpoints) == snapshot
    json.dumps(first, allow_nan=False)  # strict-JSON safe


@pytest.mark.parametrize("kwargs", [
    {"now": float("nan")},
    {"now": NOW, "heartbeat_interval": 0},
    {"now": NOW, "miss_threshold": 6, "down_threshold": 3},
    {"now": NOW, "rotate_after_seconds": 100, "retire_after_seconds": 50},
    {"now": NOW, "workers": [{"heartbeat_at": NOW}]},
    {"now": NOW, "workers": [worker(f"w{i}") for i in range(10001)]},
])
def test_invalid_inputs_raise(kwargs):
    kwargs.setdefault("workers", [worker("w")])
    with pytest.raises(ValueError):
        plan_worker_rotation(**kwargs)


def test_empty_inputs_are_an_empty_plan_not_an_error():
    plan = plan_worker_rotation(now=NOW)
    assert plan["workers"] == [] and plan["summary"]["total"] == 0
    assert math.isfinite(plan["generated_at"])


def test_active_checkpoint_unverifiable_child_or_owner_identity_keeps_blocked():
    dead = {"instance": "a", "pid": 999999, "start": 1}
    plan = plan_worker_rotation(workers=[worker("a"), worker("b")], checkpoints=[
        cp("j-a", status="running", owner=dead, child_pid=os.getpid(), child_start="bogus"),
        cp("j-b", status="running", owner={"instance": "b", "pid": os.getpid(), "start": "bogus"}),
    ], now=NOW)
    got = by_id(plan)
    assert got["a"]["action"] == "keep" and got["a"]["blocked"] is True
    assert got["b"]["action"] == "keep" and got["b"]["blocked"] is True


def test_absurd_future_lease_is_unverifiable_not_live_forever():
    plan = plan_worker_rotation(
        workers=[worker("w", heartbeat_at=NOW - 100_000, lease_until_ts=NOW + 10 * 365 * 86400)],
        now=NOW)
    w = plan["workers"][0]
    assert w["action"] == "keep" and w["blocked"] is True and w["lease_live"] is False


def test_identical_duplicate_checkpoint_deduped_and_surplus_skips_unknown():
    dup = cp("j", owner={"instance": "known", "pid": 999999})
    plan = plan_worker_rotation(
        pool_status={"desired": 1},
        workers=[worker("known"), {"worker_id": "mystery", "started_at": NOW - 500}],
        checkpoints=[dup, dict(dup)], now=NOW)
    got = by_id(plan)
    assert got["known"]["checkpoint_counts"]["done"] == 1
    assert got["mystery"]["action"] == "keep"  # unknown liveness: never surplus-retired


def test_composes_real_checkpoint_store_inventory(tmp_path):
    from megacook.worker_checkpoint import CheckpointStore, current_owner

    store = CheckpointStore(tmp_path / "checkpoints")
    claimed = store.claim({"id": "live-job", "prompt": "x"}, current_owner("pool-live"))
    store.save({**claimed, "status": "running"})
    other = store.claim({"id": "stuck-job", "prompt": "y"},
                        {"pid": 999999, "start": 1, "instance": "pool-dead"})
    store.save({**other, "status": "resumable", "owner": None})
    import time as _time
    plan = plan_worker_rotation(
        pool_status={"desired": 2, "running": 1, "queue_depth": 1,
                     "checkpoints": store.summary()},
        heartbeat={"peer_id": "pool-live", "peer_status": "healthy",
                   "last_peer_ts": _time.time()},
        checkpoints=store.all_checkpoints(),
    )
    got = by_id(plan)
    assert got["pool-live"]["action"] == "keep" and got["pool-live"]["lease_live"] is True
    # Resumable checkpoint's owner was cleared; it surfaces under its job id.
    assert any(w["action"] == "rotate" and "resumable_checkpoint" in w["reasons"]
               for w in plan["workers"])
