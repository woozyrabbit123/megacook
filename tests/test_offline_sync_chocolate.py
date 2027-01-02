"""Reconnect sync planner: pure plan, hash/id only, conflicts never merged."""
import copy
import json
from datetime import datetime, timezone

import pytest

from megacook.offline_sync import MAX_ENTRIES, SyncError, plan_sync

NOW = 1_800_000_000.0
SECRET = "SECRET-PROMPT-AND-ANSWER-TEXT"


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def job(jid="j1", state="pending", attempts=0, lease_until=None, node=None,
        worker=None, outcome=None):
    return {"id": jid, "state": state, "attempts": attempts,
            "lease_until": iso(lease_until) if lease_until else None,
            "lease_node": node, "lease_worker_id": worker,
            "outcome": outcome, "prompt": SECRET, "answer": SECRET}


def claim(item="j1", bot="atlas", status="claimed", ts=NOW - 60):
    return {"item": item, "bot": bot, "status": status, "ts": iso(ts),
            "note": SECRET}


def cp(jid="j1", status="running", updated=NOW - 60, steps=3, sha="a" * 64):
    return {"job_id": jid, "status": status, "updated_at": updated,
            "heartbeat_at": updated, "steps": steps, "prompt_sha256": sha,
            "answer": SECRET, "session_id": SECRET}


def snap(queue=(), claims=(), checkpoints=()):
    return {"queue": list(queue), "claims": list(claims),
            "checkpoints": list(checkpoints)}


def actions(plan, kind=None):
    return [(s["action"], s["kind"], s["id"], s["reason"])
            for s in plan["steps"] if kind is None or s["kind"] == kind]


# --------------------------------------------------------------- queue jobs
def test_empty_and_identical_are_in_sync():
    assert plan_sync(snap(), snap(), now=NOW)["ok"] is True
    plan = plan_sync(snap([job()]), snap([job()]), now=NOW)
    assert plan["steps"] == [] and plan["counts"]["in_sync"] == 1


def test_one_sided_jobs_upload_and_download():
    plan = plan_sync(snap([job("a")]), snap([job("b", "done", 1, outcome="done")]),
                     now=NOW)
    assert ("upload", "queue", "a", "local_only") in actions(plan)
    assert ("download", "queue", "b", "remote_only") in actions(plan)
    assert plan["ok"] is True


def test_terminal_wins_over_pending_both_directions():
    up = plan_sync(snap([job(state="done", attempts=1, outcome="done")]),
                   snap([job()]), now=NOW)
    assert actions(up) == [("upload", "queue", "j1", "terminal_wins")]
    down = plan_sync(snap([job()]),
                     snap([job(state="failed", attempts=1, outcome="failed")]),
                     now=NOW)
    assert actions(down) == [("download", "queue", "j1", "terminal_wins")]


def test_both_terminal_different_outcome_is_conflict_never_merged():
    plan = plan_sync(snap([job(state="done", attempts=1, outcome="done")]),
                     snap([job(state="failed", attempts=1, outcome="failed")]),
                     now=NOW)
    assert actions(plan) == [("conflict", "queue", "j1", "terminal_mismatch")]
    assert plan["ok"] is False


def test_higher_attempts_wins_and_expired_lease_is_not_live():
    plan = plan_sync(snap([job(state="leased", attempts=2,
                                lease_until=NOW - 10, node="rig")]),
                     snap([job(attempts=1)]), now=NOW)
    assert actions(plan) == [("upload", "queue", "j1", "newer_attempt")]


def test_live_lease_wins_and_holds_transfer():
    plan = plan_sync(snap([job()]),
                     snap([job(state="leased", attempts=1,
                                lease_until=NOW + 60, node="rig", worker="w1")]),
                     now=NOW)
    assert actions(plan) == [("hold", "queue", "j1", "live_lease")]
    assert plan["steps"][0]["winner"] == "remote"
    assert plan["ok"] is True  # safe deferral, not a conflict


def test_live_lease_vs_terminal_is_conflict():
    plan = plan_sync(snap([job(state="done", attempts=1, outcome="done")]),
                     snap([job(state="leased", attempts=1,
                                lease_until=NOW + 60, node="rig", worker="w1")]),
                     now=NOW)
    assert actions(plan) == [("conflict", "queue", "j1", "live_lease_vs_terminal")]


def test_two_live_leases_different_holders_conflict_same_holder_in_sync():
    a = job(state="leased", attempts=1, lease_until=NOW + 60, node="r1", worker="w1")
    b = job(state="leased", attempts=1, lease_until=NOW + 90, node="r2", worker="w2")
    assert actions(plan_sync(snap([a]), snap([b]), now=NOW)) == [
        ("conflict", "queue", "j1", "double_lease")]
    assert plan_sync(snap([a]), snap([dict(a)]), now=NOW)["steps"] == []


def test_remote_queue_status_shape_active_lease_recognised():
    remote = {"queue": {"jobs": [job(state="leased", attempts=1)],
                        "active": [{"job_id": "j1", "node": "rig",
                                    "worker_id": "w1",
                                    "lease_until": iso(NOW + 60), "attempt": 1}]},
              "claims": [], "checkpoints": []}
    plan = plan_sync(snap([job()]), remote, now=NOW)
    assert actions(plan) == [("hold", "queue", "j1", "live_lease")]


# ------------------------------------------------------------------- claims
def test_claim_one_sided_and_newer_per_bot_wins():
    assert actions(plan_sync(snap(claims=[claim()]), snap(), now=NOW)) == [
        ("upload", "claim", "j1", "local_only")]
    plan = plan_sync(snap(claims=[claim(status="claimed", ts=NOW - 600)]),
                     snap(claims=[claim(status="released", ts=NOW - 60)]), now=NOW)
    assert actions(plan) == [("download", "claim", "j1", "newer_claim")]


def test_double_claim_by_two_bots_conflicts_stale_claim_does_not():
    plan = plan_sync(snap(claims=[claim(bot="atlas")]),
                     snap(claims=[claim(bot="sentinel")]), now=NOW)
    assert actions(plan) == [("conflict", "claim", "j1", "double_claim")]
    stale = claim(bot="atlas", ts=NOW - 49 * 3600)
    plan = plan_sync(snap(claims=[stale]),
                     snap(claims=[claim(bot="sentinel")]), now=NOW)
    assert all(a != "conflict" for a, *_ in actions(plan))


def test_same_bot_same_ts_different_status_conflicts():
    plan = plan_sync(snap(claims=[claim(status="claimed")]),
                     snap(claims=[claim(status="done")]), now=NOW)
    assert actions(plan) == [("conflict", "claim", "j1", "claim_mismatch")]


def test_zc_snapshot_open_claims_shape():
    remote = {"queue": [], "claims": {"open_claims": [claim()]}, "checkpoints": []}
    assert actions(plan_sync(snap(), remote, now=NOW)) == [
        ("download", "claim", "j1", "remote_only")]


# -------------------------------------------------------------- checkpoints
def test_checkpoint_one_sided_and_newer_wins():
    assert actions(plan_sync(snap(checkpoints=[cp()]), snap(), now=NOW)) == [
        ("upload", "checkpoint", "j1", "local_only")]
    plan = plan_sync(snap(checkpoints=[cp(updated=NOW - 600, steps=2)]),
                     snap(checkpoints=[cp(updated=NOW - 60, steps=9)]), now=NOW)
    assert actions(plan) == [("download", "checkpoint", "j1", "newer_checkpoint")]
    assert plan["steps"][0]["winner"] == "remote"


def test_checkpoint_equal_time_more_steps_wins_equal_steps_conflicts():
    plan = plan_sync(snap(checkpoints=[cp(steps=8)]),
                     snap(checkpoints=[cp(steps=3)]), now=NOW)
    assert actions(plan) == [("upload", "checkpoint", "j1", "newer_checkpoint")]
    plan = plan_sync(snap(checkpoints=[cp(status="running")]),
                     snap(checkpoints=[cp(status="resumable")]), now=NOW)
    assert actions(plan) == [("conflict", "checkpoint", "j1", "checkpoint_mismatch")]


def test_checkpoint_prompt_hash_mismatch_never_merges_even_if_newer():
    plan = plan_sync(snap(checkpoints=[cp(updated=NOW - 10, sha="b" * 64)]),
                     snap(checkpoints=[cp(updated=NOW - 600)]), now=NOW)
    assert actions(plan) == [("conflict", "checkpoint", "j1", "prompt_mismatch")]


def test_terminal_checkpoint_wins_running_resurrection_conflicts():
    plan = plan_sync(snap(checkpoints=[cp(status="done", updated=NOW - 10)]),
                     snap(checkpoints=[cp(status="running", updated=NOW - 600)]),
                     now=NOW)
    assert actions(plan) == [("upload", "checkpoint", "j1", "newer_checkpoint")]
    plan = plan_sync(snap(checkpoints=[cp(status="running", updated=NOW - 10)]),
                     snap(checkpoints=[cp(status="done", updated=NOW - 600)]),
                     now=NOW)
    assert actions(plan) == [("conflict", "checkpoint", "j1", "terminal_resurrection")]


def test_live_remote_lease_gates_local_checkpoint_upload():
    local = snap([job()], checkpoints=[cp(updated=NOW - 10, steps=9)])
    remote = snap([job(state="leased", attempts=1, lease_until=NOW + 60,
                        node="rig", worker="w1")],
                  checkpoints=[cp(updated=NOW - 600, steps=2)])
    plan = plan_sync(local, remote, now=NOW)
    assert ("hold", "checkpoint", "j1", "live_lease") in actions(plan)
    assert not any(a == "upload" for a, *_ in actions(plan))


# ------------------------------------------------- ordering / hash-id only
def test_order_conflicts_then_downloads_then_uploads():
    local = snap([job("up"), job("both", state="done", attempts=1, outcome="done")],
                 claims=[claim("c-up")], checkpoints=[cp("k-up")])
    remote = snap([job("down", "done", 1, outcome="done"),
                   job("both", state="failed", attempts=1, outcome="failed")],
                  claims=[claim("c-down")], checkpoints=[cp("k-down")])
    plan = plan_sync(local, remote, now=NOW)
    assert [s["action"] for s in plan["steps"]] == [
        "conflict", "download", "download", "download",
        "upload", "upload", "upload"]
    # downloads: queue, claim, checkpoint; uploads: checkpoint, queue, claim
    assert [s["kind"] for s in plan["steps"][1:4]] == ["queue", "claim", "checkpoint"]
    assert [s["kind"] for s in plan["steps"][4:]] == ["checkpoint", "queue", "claim"]


def test_hash_and_id_only_no_payload_text_anywhere():
    plan = plan_sync(snap([job("a")], [claim("a")], [cp("a")]), snap(), now=NOW)
    blob = json.dumps(plan)
    assert SECRET not in blob
    for step in plan["steps"]:
        for key in ("local_digest", "remote_digest"):
            assert step[key] is None or (
                len(step[key]) == 64 and all(c in "0123456789abcdef" for c in step[key]))
    assert len(plan["digest"]) == 64


def test_pure_deterministic_and_input_order_independent():
    local = snap([job("b"), job("a")], [claim("b"), claim("a")])
    remote = snap([job("c", "done", 1, outcome="done")])
    before = copy.deepcopy((local, remote))
    p1 = plan_sync(local, remote, now=NOW)
    shuffled = snap([job("a"), job("b")], [claim("a"), claim("b")])
    p2 = plan_sync(shuffled, remote, now=NOW)
    assert (local, remote) == before
    assert p1 == p2


# ------------------------------------------------------- hostile: corrupt
def test_corrupt_entries_flagged_rest_still_planned():
    local = snap([job("good"), {"id": "bad", "state": "weird", "attempts": 0},
                  {"id": "bool", "state": "pending", "attempts": True},
                  "not-a-dict", {"state": "pending"}],
                 claims=[{"item": "x", "bot": "atlas", "status": "claimed",
                          "ts": "not-a-time"}],
                 checkpoints=[cp("ok"), cp("badcp", status="exploded")])
    plan = plan_sync(local, snap(), now=NOW)
    assert ("upload", "queue", "good", "local_only") in actions(plan)
    assert ("upload", "checkpoint", "ok", "local_only") in actions(plan)
    conflicts = [s for s in plan["steps"] if s["action"] == "conflict"]
    assert len(conflicts) == 6
    assert all(s["reason"] == "corrupt_entry" for s in conflicts)
    assert plan["ok"] is False


def test_top_level_corruption_fails_closed():
    for bad in (None, [], "x", {"queue": "x"}, {"claims": 3},
                {"checkpoints": {}}, {"queue": {"jobs": "x"}}):
        with pytest.raises(SyncError):
            plan_sync(bad, snap(), now=NOW)
    with pytest.raises(SyncError):
        plan_sync(snap(), snap(), now=float("nan"))
    with pytest.raises(SyncError):
        plan_sync(snap([job(str(i)) for i in range(MAX_ENTRIES + 1)]), snap(),
                  now=NOW)


def test_identical_duplicates_collapse_conflicting_duplicates_conflict():
    plan = plan_sync(snap([job(), job()], checkpoints=[cp(), cp()]), snap(), now=NOW)
    assert plan["counts"]["upload"] == 2 and plan["ok"] is True
    plan = plan_sync(snap([job(), job(state="done", attempts=1, outcome="done")]),
                     snap(), now=NOW)
    assert actions(plan) == [("conflict", "queue", "j1", "duplicate_entry")]


# ---------------------------------------------------------- hostile: skew
def test_future_checkpoint_does_not_win_by_clock_skew():
    plan = plan_sync(snap(checkpoints=[cp(updated=NOW + 86400, steps=99)]),
                     snap(checkpoints=[cp(updated=NOW - 60)]), now=NOW)
    assert actions(plan) == [("conflict", "checkpoint", "j1", "clock_skew")]


def test_future_claim_and_far_future_lease_flagged():
    plan = plan_sync(snap(claims=[claim(ts=NOW + 86400)]), snap(), now=NOW)
    assert actions(plan) == [("conflict", "claim", "j1", "clock_skew")]
    plan = plan_sync(snap([job(state="leased", attempts=1,
                                lease_until=NOW + 86400, node="r", worker="w")]),
                     snap([job()]), now=NOW)
    assert actions(plan) == [("conflict", "queue", "j1", "clock_skew")]


def test_small_skew_within_tolerance_accepted():
    plan = plan_sync(snap(checkpoints=[cp(updated=NOW + 60, steps=9)]),
                     snap(checkpoints=[cp(updated=NOW - 60, steps=2)]), now=NOW)
    assert actions(plan) == [("upload", "checkpoint", "j1", "newer_checkpoint")]


def test_hostile_raw_store_shape_and_unserialisable_corrupt():
    raw = {"id": "j1", "state": "leased", "attempts": 1, "lease_until": None,
           "lease": {"lease_until_ts": NOW + 60, "node": "rig",
                     "worker_id": "w1", "lease_id": SECRET},
           "result": None, "prompt": SECRET}
    plan = plan_sync(snap([job()]), snap([raw]), now=NOW)
    assert actions(plan) == [("hold", "queue", "j1", "live_lease")]
    assert SECRET not in json.dumps(plan)
    plan = plan_sync(snap([{"id": "x", "state": b"pending", "junk": {1, 2}}]),
                     snap(), now=NOW)
    assert actions(plan) == [("conflict", "queue", "x", "corrupt_entry")]


def test_hostile_more_conflict_shapes():
    # one-sided live lease holds; expired lease beats pending at equal attempts
    plan = plan_sync(snap([job(state="leased", attempts=1,
                                lease_until=NOW + 60, node="r", worker="w")]),
                     snap(), now=NOW)
    assert actions(plan) == [("hold", "queue", "j1", "live_lease")]
    plan = plan_sync(snap([job()]),
                     snap([job(state="leased", attempts=0,
                                lease_until=NOW - 5, node="r", worker="w")]),
                     now=NOW)
    assert actions(plan) == [("download", "queue", "j1", "expired_lease")]
    # terminal facing a later requeue attempt is not silently overwritten
    plan = plan_sync(snap([job(state="done", attempts=1, outcome="done")]),
                     snap([job(attempts=2)]), now=NOW)
    assert actions(plan) == [("conflict", "queue", "j1",
                               "terminal_vs_newer_attempt")]
    # claims can legitimately move both ways for different bots
    plan = plan_sync(snap(claims=[claim("a", "atlas", "released", NOW - 10),
                                   claim("a", "sentinel", "released", NOW - 600)]),
                     snap(claims=[claim("a", "atlas", "released", NOW - 600),
                                   claim("a", "sentinel", "done", NOW - 10)]),
                     now=NOW)
    assert sorted(a for a, *_ in actions(plan)) == ["download", "upload"]
