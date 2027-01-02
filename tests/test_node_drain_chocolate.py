"""Offline node-drain plan: heartbeat peer + remote_queue leases + checkpoints.

The plan executes nothing: it takes snapshots (queue status/state rows,
checkpoint rows, peer state) and says which jobs must finish, which may be
requeued only after lease expiry, checkpoint readiness, and whether the
node is safe to stop.  A live lease is never requeued early.
"""
from __future__ import annotations

import copy
import json

import pytest

from megacook.node_drain import plan_node_drain
from megacook.remote_queue import QueueStore
from megacook.worker_checkpoint import CheckpointStore

NOW = 1_800_000_000.0
NODE = "rig-a"


def peer(**over):
    base = {"peer_id": "rig-b", "peer_status": "healthy",
            "last_peer_ts": NOW - 5, "interval_seconds": 15,
            "miss_threshold": 3, "down_threshold": 6}
    base.update(over)
    return base


def leased(job_id="j1", until=NOW + 600, node=NODE, attempts=1, max_attempts=3,
           **over):
    job = {"id": job_id, "state": "leased", "attempts": attempts,
           "max_attempts": max_attempts, "prompt": "SECRET-PROMPT",
           "lease": {"lease_id": "l-secretlease", "node": node,
                     "worker_id": "w1", "acquired_ts": NOW - 60,
                     "lease_until_ts": until}}
    job.update(over)
    return job


def cp(job_id="j1", status="running", **over):
    base = {"version": 1, "job_id": job_id, "status": status,
            "session_id": "ses-secret", "steps": 4,
            "created_at": NOW - 120, "updated_at": NOW - 10,
            "heartbeat_at": NOW - 10, "answer": "SECRET-ANSWER",
            "owner": {"pid": 4242, "start": 99, "instance": "inst-1"}}
    base.update(over)
    return base


def plan(jobs, checkpoints=(), peer_state=None, **kw):
    return plan_node_drain(NODE, now=NOW, peer=peer() if peer_state is None
                           else peer_state,
                           queue={"jobs": jobs}, checkpoints=list(checkpoints),
                           **kw)


def entry(result, job_id="j1"):
    return next(e for e in result["jobs"] if e["job_id"] == job_id)


# ------------------------------------------------------------------ verdicts

def test_no_jobs_healthy_peer_is_safe_to_stop():
    r = plan([])
    assert r["safe_to_stop"] is True
    assert r["verdict"] == "safe_to_stop"
    assert r["handover_ready"] is True
    assert r["earliest_safe_stop_at"] == NOW
    assert r["wait_seconds"] == 0
    assert r["finish_job_ids"] == r["requeue_job_ids"] == []


def test_live_lease_must_finish_never_requeue_early():
    r = plan([leased()], [cp()])
    e = entry(r)
    assert r["safe_to_stop"] is False
    assert r["verdict"] == "wait_for_leases"
    assert e["action"] == "finish"
    assert e["lease_live"] is True
    assert e["requeue_not_before"] == NOW + 600 + 60  # expiry + skew guard
    assert r["finish_job_ids"] == ["j1"] and r["requeue_job_ids"] == []
    assert r["earliest_safe_stop_at"] == NOW + 660
    assert r["wait_seconds"] == 660


def test_checkpoint_ready_does_not_authorise_early_requeue():
    r = plan([leased()], [cp(status="resumable")])
    e = entry(r)
    assert e["checkpoint_ready"] is True
    assert e["action"] == "finish" and r["requeue_job_ids"] == []


def test_expired_lease_requeues_only_after_expiry_plus_skew():
    # Expired 30s ago but inside the 60s skew window: server clock may
    # still see it live, so it must wait.
    r = plan([leased(until=NOW - 30)], [cp()])
    assert entry(r)["action"] == "wait_lease_expiry"
    assert r["safe_to_stop"] is False and r["requeue_job_ids"] == []
    # Expired beyond skew: requeueable, node safe to stop.
    r = plan([leased(until=NOW - 61)], [cp()])
    e = entry(r)
    assert e["action"] == "requeue_after_lease_expiry"
    assert e["lease_live"] is False
    assert r["requeue_job_ids"] == ["j1"] and r["safe_to_stop"] is True


def test_expired_lease_at_max_attempts_will_fail_not_requeue():
    r = plan([leased(until=NOW - 3600, attempts=3, max_attempts=3)], [cp()])
    assert entry(r)["action"] == "will_fail_on_lease_expiry"
    assert r["will_fail_job_ids"] == ["j1"] and r["requeue_job_ids"] == []
    assert r["safe_to_stop"] is True


def test_other_node_lease_and_pending_and_terminal_do_not_block():
    jobs = [leased("j-other", node="rig-b"),
            {"id": "j-pend", "state": "pending", "attempts": 0},
            {"id": "j-done", "state": "done", "attempts": 1, "lease": None}]
    r = plan(jobs)
    assert r["safe_to_stop"] is True
    assert r["counts"]["other_node_leases"] == 1
    assert r["counts"]["pending"] == 1
    assert [e["job_id"] for e in r["jobs"]] == []


def test_status_snapshot_shape_iso_lease_until():
    # QueueStore.status() rows: lease_node/lease_until (ISO), no lease dict,
    # max_attempts only at top level, plus an "active" list.
    status = {"ok": True, "max_attempts": 3,
              "jobs": [{"id": "j1", "state": "leased", "attempts": 1,
                        "lease_node": NODE,
                        "lease_until": "2027-01-15T08:10:00Z"}],
              "active": [{"job_id": "j1", "node": NODE, "worker_id": "w1",
                          "lease_until": "2027-01-15T08:10:00Z"}]}
    # NOW is 2027-01-15T08:00:00Z, so expiry is NOW+600.
    r = plan_node_drain(NODE, now=NOW, peer=peer(), queue=status,
                        checkpoints=[cp()])
    assert entry(r)["action"] == "finish"
    assert entry(r)["lease_until_ts"] == NOW + 600


def test_active_entry_without_leased_row_is_hidden_lease_blocker():
    status = {"jobs": [], "active": [{"job_id": "ghost", "node": NODE,
                                      "worker_id": "w1"}]}
    r = plan_node_drain(NODE, now=NOW, peer=peer(), queue=status,
                        checkpoints=[])
    assert r["safe_to_stop"] is False and r["verdict"] == "blocked"
    assert any("ghost" in b for b in r["blockers"])


# ---------------------------------------------------------------- checkpoints

def test_checkpoint_readiness_variants():
    cases = [
        (cp(status="resumable"), True),
        (cp(status="claimed", session_id=None, steps=0), True),
        (cp(status="running"), True),                       # fresh + session
        (cp(status="running", session_id=None, steps=9), False),  # progress, no session
        (cp(status="running", updated_at=NOW - 7200,
            heartbeat_at=NOW - 7200), False),               # stale
        (cp(status="done"), True),                          # terminal: nothing to resume
        (cp(status="corrupt"), False),
        (cp(status="running", steps="many"), False),        # corrupt field
        (cp(status="running", updated_at=NOW + 3600), False),  # future: skew
    ]
    for checkpoint, ready in cases:
        r = plan([leased(until=NOW - 3600)], [checkpoint])
        assert entry(r)["checkpoint_ready"] is ready, checkpoint["status"]


def test_missing_checkpoint_for_expired_job_warns_but_still_requeues():
    r = plan([leased(until=NOW - 3600)], [])
    e = entry(r)
    assert e["checkpoint_status"] == "missing"
    assert e["checkpoint_ready"] is False
    assert e["action"] == "requeue_after_lease_expiry"
    assert r["safe_to_stop"] is True and r["warnings"]


def test_orphan_active_checkpoint_blocks_stop():
    r = plan([], [cp("local-only", status="running")])
    assert r["safe_to_stop"] is False and r["verdict"] == "blocked"
    assert any("local-only" in b for b in r["blockers"])
    # Terminal orphan is history, not work.
    assert plan([], [cp("old", status="done")])["safe_to_stop"] is True
    # Corrupt orphan might be running work: fail closed.
    assert plan([], [cp("mystery", status="corrupt")])["safe_to_stop"] is False


def test_duplicate_checkpoint_rows_are_not_ready():
    r = plan([leased(until=NOW - 3600)], [cp(), cp()])
    assert entry(r)["checkpoint_ready"] is False
    assert any("duplicate" in w for w in r["warnings"])


# --------------------------------------------------------------------- peer

def test_peer_down_or_unknown_blocks_handover_not_stop():
    for status, ts in [("down", NOW - 3600), ("unknown", None),
                       ("degraded", NOW - 60), ("disabled", None)]:
        p = peer(peer_status=status, last_peer_ts=ts)
        r = plan([], peer_state=p)
        assert r["handover_ready"] is False, status
        assert r["safe_to_stop"] is True  # no live lease: stopping is safe
        assert r["peer"]["status"] == status


def test_peer_healthy_claim_contradicted_by_stale_ts_is_recomputed():
    r = plan([], peer_state=peer(peer_status="healthy",
                                 last_peer_ts=NOW - 3600))
    assert r["peer"]["status"] == "down" and r["handover_ready"] is False


def test_peer_future_timestamp_beyond_skew_is_unknown():
    r = plan([], peer_state=peer(last_peer_ts=NOW + 3600))
    assert r["peer"]["status"] == "unknown"
    assert r["handover_ready"] is False
    assert any("skew" in w for w in r["warnings"])


def test_peer_is_self_or_garbage_is_not_handover_ready():
    assert plan([], peer_state=peer(peer_id=NODE))["handover_ready"] is False
    r = plan([], peer_state={"peer_status": "banana"})
    assert r["peer"]["status"] == "unknown" and r["handover_ready"] is False
    r = plan([], peer_state=None)
    # peer=None via helper means default; call directly for the real None.
    r = plan_node_drain(NODE, now=NOW, peer=None, queue={"jobs": []},
                        checkpoints=[])
    assert r["peer"]["status"] == "unknown" and r["safe_to_stop"] is True


# -------------------------------------------------------------- corrupt rows

@pytest.mark.parametrize("mutate", [
    lambda j: j["lease"].update(lease_until_ts="soon"),
    lambda j: j["lease"].update(lease_until_ts=float("nan")),
    lambda j: j["lease"].update(lease_until_ts=True),
    lambda j: j["lease"].pop("lease_until_ts"),
    lambda j: j["lease"].update(lease_until_ts=99_999_999_999.0),  # absurd
    lambda j: j.update(lease=None),
    lambda j: j["lease"].pop("node"),
    lambda j: j.update(id="../escape"),
    lambda j: j.update(state="leased-ish"),
])
def test_corrupt_leased_row_is_treated_live_and_blocks(mutate):
    job = leased()
    mutate(job)
    r = plan([job], [cp()])
    assert r["safe_to_stop"] is False
    assert r["requeue_job_ids"] == []
    assert r["blockers"]


def test_duplicate_job_rows_block_even_if_one_expired():
    r = plan([leased(until=NOW - 3600), leased(until=NOW + 600)], [cp()])
    assert r["safe_to_stop"] is False and r["requeue_job_ids"] == []
    assert any("duplicate" in b for b in r["blockers"])


def test_corrupt_attempts_on_expired_lease_warns_outcome_unknown():
    r = plan([leased(until=NOW - 3600, attempts="one")], [cp()])
    e = entry(r)
    assert e["action"] == "requeue_or_fail_after_lease_expiry"
    assert r["requeue_job_ids"] == [] and r["will_fail_job_ids"] == []
    assert r["safe_to_stop"] is True and r["warnings"]


def test_non_dict_and_oversized_inputs_fail_closed():
    r = plan(["junk", 42], [])
    assert r["safe_to_stop"] is False and r["blockers"]
    many = [{"id": "j%d" % i, "state": "pending"} for i in range(10_001)]
    r = plan(many, [])
    assert r["safe_to_stop"] is False and r["verdict"] == "blocked"


@pytest.mark.parametrize("kwargs", [
    {"now": float("nan")}, {"now": -1}, {"now": "now"}, {"now": True},
    {"max_skew_seconds": -1}, {"max_skew_seconds": float("inf")},
    {"max_skew_seconds": 999_999},
])
def test_invalid_clock_arguments_raise(kwargs):
    kw = {"now": NOW}
    kw.update(kwargs)
    with pytest.raises(ValueError):
        plan_node_drain(NODE, peer=peer(), queue={"jobs": []},
                        checkpoints=[], **kw)


def test_invalid_top_level_arguments_raise():
    with pytest.raises(ValueError):
        plan_node_drain("", now=NOW, queue={"jobs": []})
    with pytest.raises(ValueError):
        plan_node_drain(NODE, now=NOW, queue={"nope": []})
    with pytest.raises(ValueError):
        plan_node_drain(NODE, now=NOW, queue={"jobs": []},
                        checkpoints="nope")


# ------------------------------------------------------- secrecy / no execution

def test_prompts_answers_lease_and_session_ids_withheld():
    r = plan([leased()], [cp()])
    blob = json.dumps(r)
    for secret in ("SECRET-PROMPT", "SECRET-ANSWER", "l-secretlease",
                   "ses-secret"):
        assert secret not in blob
    assert entry(r)["has_session"] is True


def test_plan_is_pure_and_does_not_mutate_inputs():
    jobs, checkpoints, p = [leased()], [cp()], peer()
    queue = {"jobs": jobs}
    before = copy.deepcopy((queue, checkpoints, p))
    plan_node_drain(NODE, now=NOW, peer=p, queue=queue,
                    checkpoints=checkpoints)
    assert (queue, checkpoints, p) == before


def test_next_actions_stop_claiming_first_and_never_abandon_live():
    r = plan([leased()], [cp()])
    assert "stop claiming" in r["next_actions"][0]
    assert any("do not requeue" in a for a in r["next_actions"])


# ---------------------------------------------------------------- integration

def test_real_queue_and_checkpoint_snapshots(tmp_path):
    clock = [NOW]
    store = QueueStore(tmp_path / "queue.json", clock=lambda: clock[0],
                       lease_seconds=600.0)
    store.enqueue("SECRET-PROMPT", job_id="j1")
    claimed = store.claim(NODE, "w1")["job"]
    assert claimed["lease_id"]
    cps = CheckpointStore(tmp_path / "cp")
    cps.save({"version": 1, "job_id": "j1", "status": "running",
              "session_id": "ses-secret", "steps": 2,
              "created_at": NOW - 30, "updated_at": NOW - 5,
              "heartbeat_at": NOW - 5}, touch=False)
    status = store.status()
    snapshot = cps.all_checkpoints()
    queue_bytes = (tmp_path / "queue.json").read_bytes()
    cp_bytes = cps.checkpoint_path("j1").read_bytes()

    r = plan_node_drain(NODE, now=NOW, peer=peer(), queue=status,
                        checkpoints=snapshot)
    assert entry(r)["action"] == "finish"
    assert entry(r)["checkpoint_ready"] is True
    assert r["safe_to_stop"] is False
    blob = json.dumps(r)
    assert "SECRET-PROMPT" not in blob and claimed["lease_id"] not in blob
    # Executes nothing: neither store changed under the plan.
    assert (tmp_path / "queue.json").read_bytes() == queue_bytes
    assert cps.checkpoint_path("j1").read_bytes() == cp_bytes


def test_heartbeat_shaped_peer_object_and_mapping_checkpoints():
    class FakeHeartbeat:
        peer_status = "healthy"
        last_peer_ts = NOW - 5
        h = {"peer_id": "rig-b", "interval_seconds": 15,
             "miss_threshold": 3, "down_threshold": 6}
    r = plan_node_drain(NODE, now=NOW, peer=FakeHeartbeat(),
                        queue=[leased(until=NOW - 3600)],
                        checkpoints={"j1": cp()})
    assert r["handover_ready"] is True and r["safe_to_stop"] is True
    assert entry(r)["checkpoint_ready"] is True


def test_contradictory_flat_and_nested_lease_blocks():
    job = leased(node="rig-b")
    job["lease_node"] = NODE  # status field says here, nested lease says peer
    r = plan([job], [cp()])
    assert r["safe_to_stop"] is False and r["blockers"]


def test_corrupt_peer_thresholds_fail_closed():
    r = plan([], peer_state=peer(interval_seconds="fast"))
    assert r["handover_ready"] is False
    assert r["peer"]["status"] in ("down", "unknown")


def test_huge_corrupt_state_is_not_echoed():
    job = leased()
    job["state"] = "x" * 5000
    r = plan([job], [cp()])
    assert r["safe_to_stop"] is False
    assert "x" * 100 not in json.dumps(r)
