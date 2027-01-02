"""zc_handoff: offline planner composing zc claims, heartbeat, queue leases."""
import copy
import json

import pytest

from megacook import remote_queue, zc
from megacook.zc_handoff import plan_handoff

NOW = 1_800_000_000.0
ISO = lambda ts: zc._iso(zc.datetime.fromtimestamp(ts, zc.timezone.utc))


def claim(item="job-1", bot="atlas", status="claimed", age=3600, **extra):
    return {"ts": ISO(NOW - age), "bot": bot, "item": item,
            "status": status, "note": "private note body", **extra}


def peers(**over):
    base = {"atlas": {"last_ts": NOW - 3600},          # down
            "sentinel": {"last_ts": NOW - 5},           # healthy
            "bigz": {"last_ts": NOW - 5}}               # healthy
    base.update(over)
    return base


def queue_job(**over):
    job = {"id": "job-1", "kind": "prompt", "state": "leased",
           "attempts": 1, "max_attempts": 3, "model": None,
           "lease_node": "atlas", "lease_until": ISO(NOW - 60),
           "prompt": "secret prompt body"}
    job.update(over)
    return {"jobs": [job], "active": [],
            "caps": {"max_active": 4, "per_node": {}, "default_per_node": 2}}


def codes(plan):
    return [b["code"] for b in plan["blockers"]]


def test_down_holder_expired_lease_hands_off_with_ordered_steps():
    plan = plan_handoff([claim()], peers(), queue_job(), now=NOW)
    assert plan["ok"] and plan["summary"]["assigned"] == 1
    (a,) = plan["assignments"]
    assert (a["item"], a["from"]) == ("job-1", "atlas")
    assert a["to"] == "bigz"  # least loaded, then peer id
    assert [s["action"] for s in a["steps"]] == [
        "confirm_holder_down", "confirm_lease_expired",
        "requeue_expired_lease", "claim_item", "claim_job",
        "verify_new_holder", "record_handoff"]
    assert [s["seq"] for s in plan["steps"]] == list(range(1, 8))
    assert plan["peers"] == {"atlas": "down", "bigz": "healthy",
                             "sentinel": "healthy"}


def test_live_claim_of_healthy_holder_never_reassigned():
    plan = plan_handoff([claim(bot="sentinel", age=47 * 3600)], peers(),
                        queue_job(lease_node="sentinel",
                                  lease_until=ISO(NOW - 60)), now=NOW)
    assert plan["assignments"] == []
    assert plan["kept"][0]["code"] == "live_claim"


def test_down_holder_live_lease_waits_never_steals():
    plan = plan_handoff([claim()], peers(),
                        queue_job(lease_until=ISO(NOW + 300)), now=NOW)
    assert plan["assignments"] == [] and codes(plan) == ["live_lease"]
    assert plan["blockers"][0]["wait_until"] == NOW + 300


@pytest.mark.parametrize("last_ts,state", [(NOW - 50, "degraded"),
                                           (None, "unknown")])
def test_degraded_or_unknown_holder_not_confirmed_down(last_ts, state):
    p = peers(atlas={"last_ts": last_ts} if last_ts else {})
    plan = plan_handoff([claim()], p, queue_job(), now=NOW)
    assert plan["assignments"] == []
    assert codes(plan) == ["peer_not_confirmed_down"]
    assert plan["peers"]["atlas"] == state


def test_missing_holder_liveness_and_future_heartbeat_fail_closed():
    p = peers()
    del p["atlas"]
    assert codes(plan_handoff([claim()], p, None, now=NOW)) == \
        ["unknown_holder_liveness"]
    p = peers(atlas={"last_ts": NOW + 10_000})
    plan = plan_handoff([claim()], p, None, now=NOW)
    assert plan["peers"]["atlas"] == "unknown"
    assert codes(plan) == ["peer_not_confirmed_down"]


def test_claim_after_last_heartbeat_blocks():
    # Atlas claimed 10 min ago but heartbeat last saw it an hour ago: it may
    # be alive on a path heartbeat cannot see.
    plan = plan_handoff([claim(age=600)], peers(), None, now=NOW)
    assert plan["assignments"] == []
    assert codes(plan) == ["activity_after_last_heartbeat"]


def test_zc_only_claim_hands_off_without_queue():
    plan = plan_handoff([claim(item="sar-review")], peers(), None, now=NOW)
    (a,) = plan["assignments"]
    assert [s["action"] for s in a["steps"]] == [
        "confirm_holder_down", "claim_item", "verify_new_holder",
        "record_handoff"]


def test_queue_only_lease_hands_off_and_status_active_shape():
    q = queue_job()
    q["jobs"][0].pop("lease_node")
    q["active"] = [{"job_id": "job-1", "node": "atlas",
                    "worker_id": "atlas-1", "lease_until": ISO(NOW - 60),
                    "attempt": 1}]
    plan = plan_handoff(None, peers(), q, now=NOW)
    assert plan["summary"]["assigned"] == 1
    assert "claim_item" not in [s["action"] for s in plan["steps"]]


def test_real_queue_store_status_composes(tmp_path):
    clock = [NOW - 3600]
    store = remote_queue.QueueStore(str(tmp_path / "q.json"),
                                    lease_seconds=60, clock=lambda: clock[0])
    store.enqueue("do the thing", job_id="job-1")
    got = store.claim("atlas", "atlas-1")
    assert got["job"]["id"] == "job-1"
    clock[0] = NOW  # lease long expired in the snapshot the caller holds
    status = {"jobs": [{"id": "job-1", "state": "leased", "attempts": 1,
                        "max_attempts": 3, "model": None,
                        "lease_node": "atlas",
                        "lease_until": got["job"]["lease_until"]}],
              "caps": {"max_active": 4, "default_per_node": 2}}
    plan = plan_handoff([claim()], peers(), status, now=NOW)
    assert plan["summary"]["assigned"] == 1


@pytest.mark.parametrize("claims,code", [
    ([claim(), claim(status="done", age=7200)], "done_sticky"),
    ([claim(), claim(bot="bigz")], "corrupt_record"),          # same ts clash
    ([claim(age=-10_000)], "corrupt_record"),                  # future claim
    ([{"ts": "nope", "bot": "atlas", "item": "job-1",
       "status": "claimed"}], "corrupt_record"),
    (["junk"], "corrupt_claim"),
    ([claim(item="sk-12345678")], "corrupt_claim"),            # secret-like id
])
def test_corrupt_or_done_claims_never_reassigned(claims, code):
    plan = plan_handoff(claims, peers(), None, now=NOW)
    assert plan["assignments"] == [] and code in codes(plan)
    assert "sk-12345678" not in json.dumps(plan)


def test_holder_conflict_and_terminal_and_attempts_block():
    plan = plan_handoff([claim()], peers(),
                        queue_job(lease_node="bigz"), now=NOW)
    assert codes(plan) == ["holder_conflict"]
    plan = plan_handoff([claim()], peers(),
                        queue_job(state="failed"), now=NOW)
    assert codes(plan) == ["terminal_job"]
    plan = plan_handoff([claim()], peers(),
                        queue_job(attempts=3), now=NOW)
    assert codes(plan) == ["attempts_exhausted"]


def test_released_pending_and_expired_claims_ignored():
    plan = plan_handoff([claim(status="released"),
                         claim(item="old", age=49 * 3600)], peers(),
                        queue_job(state="pending", lease_node=None,
                                  lease_until=None), now=NOW)
    assert plan["assignments"] == [] and plan["blockers"] == []
    assert plan["summary"]["ignored"] >= 1


def test_capacity_model_and_global_cap_blockers():
    full = peers(sentinel={"last_ts": NOW - 5, "capacity": 0},
                 bigz={"last_ts": NOW - 5, "capacity": 0})
    assert codes(plan_handoff([claim()], full, None, now=NOW)) == \
        ["at_capacity"]
    picky = peers(sentinel={"last_ts": NOW - 5, "models": ["m-a"]},
                  bigz={"last_ts": NOW - 5, "models": ["m-b"]})
    assert codes(plan_handoff([claim()], picky,
                              queue_job(model="m-c"), now=NOW)) == \
        ["no_capable_peer"]
    q = queue_job()
    q["caps"]["max_active"] = 0
    assert codes(plan_handoff([claim()], peers(), q, now=NOW)) == \
        ["at_global_cap"]
    down_all = {k: {"last_ts": NOW - 3600} for k in peers()}
    assert codes(plan_handoff([claim()], down_all, None, now=NOW)) == \
        ["no_live_peer"]


def test_load_balancing_is_deterministic_and_respects_capacity():
    claims = [claim(item=f"job-{i}") for i in range(4)]
    p = peers(sentinel={"last_ts": NOW - 5, "capacity": 1},
              bigz={"last_ts": NOW - 5, "capacity": 1})
    plan = plan_handoff(claims, p, None, now=NOW)
    assert [(a["item"], a["to"]) for a in plan["assignments"]] == \
        [("job-0", "bigz"), ("job-1", "sentinel")]
    assert codes(plan) == ["at_capacity", "at_capacity"]
    again = plan_handoff(list(reversed(claims)),
                         dict(reversed(list(p.items()))), None, now=NOW)
    assert json.dumps(plan, sort_keys=True) == \
        json.dumps(again, sort_keys=True)


def test_payload_bodies_withheld_secret_names_only():
    claims = [claim(api_token="tok-value-123", password="hunter2")]
    q = queue_job(prompt="prompt body", meta={"api_key": "key-value"})
    plan = plan_handoff(claims, peers(), q, now=NOW)
    blob = json.dumps(plan)
    for leaked in ("private note body", "prompt body", "tok-value-123",
                   "hunter2", "key-value"):
        assert leaked not in blob
    assert plan["secret_names"] == ["api_key", "api_token", "password"]
    assert "note" in plan["withheld_fields"]
    assert "prompt" in plan["withheld_fields"]


def test_inputs_not_mutated_and_snapshot_shape_accepted():
    claims, p, q = [claim()], peers(), queue_job()
    frozen = copy.deepcopy((claims, p, q))
    plan = plan_handoff({"open_claims": claims}, p, q, now=ISO(NOW))
    assert plan["summary"]["assigned"] == 1
    assert (claims, p, q) == frozen


def test_bad_arguments_fail_closed():
    with pytest.raises(ValueError):
        plan_handoff([], {}, None, now="whenever")
    with pytest.raises(ValueError):
        plan_handoff([], {}, None, now=NOW, down_threshold=1,
                     miss_threshold=3)
    with pytest.raises(ValueError):
        plan_handoff("junk", {}, None, now=NOW)
