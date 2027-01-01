"""Behavioural tests for megacook.fair_share_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.fair_share_flow import (
    FairShareError, capacity_from_remaining, plan_fair_share,
)

FREE = {"free": True, "paid": False}


def cap(cid="remote", slots=4, **kw):
    return {"id": cid, "slots": slots, **FREE, **kw}


def jobs(tenant, n, **kw):
    return [{"id": f"{tenant}{i}", "tenant": tenant, **kw} for i in range(n)]


def test_weighted_share_three_to_one():
    plan = plan_fair_share(jobs("a", 6) + jobs("b", 6), [cap(slots=8)],
                           [{"id": "a", "weight": 3}, {"id": "b", "weight": 1}])
    assert plan["tenants"]["a"]["planned_jobs"] == 6
    assert plan["tenants"]["b"]["planned_jobs"] == 2
    assert plan["tenants"]["a"]["guaranteed_share"] == 0.75
    assert plan["tenants"]["a"]["deficit"] == pytest.approx(0.0)
    assert [a["order"] for a in plan["assignments"]] == list(range(8))
    json.dumps(plan)  # plan is JSON-serialisable


def test_equal_weights_no_starvation_under_flood():
    plan = plan_fair_share(jobs("flood", 100) + jobs("small", 1),
                           [cap(slots=4)],
                           [{"id": "flood", "weight": 1},
                            {"id": "small", "weight": 1}])
    assigned = [a["job_id"] for a in plan["assignments"]]
    assert "small0" in assigned
    assert plan["tenants"]["small"]["max_wait_assignments"] <= 1


def test_served_history_lets_behind_tenant_catch_up():
    plan = plan_fair_share(jobs("a", 4) + jobs("b", 4), [cap(slots=2)],
                           [{"id": "a", "weight": 1, "served": 100},
                            {"id": "b", "weight": 1, "served": 0}])
    assert [a["tenant"] for a in plan["assignments"]] == ["b", "b"]


def test_idle_share_redistributed():
    plan = plan_fair_share(jobs("a", 4), [cap(slots=4)],
                           [{"id": "a", "weight": 1}, {"id": "idle", "weight": 9}])
    assert plan["tenants"]["a"]["planned_jobs"] == 4
    assert plan["tenants"]["a"]["guaranteed_share"] == 1.0
    assert plan["tenants"]["idle"]["active"] is False
    assert plan["tenants"]["idle"]["max_wait_assignments"] is None


def test_cost_counts_against_share_and_fifo_kept():
    big = [{"id": "a0", "tenant": "a", "cost": 3},
           {"id": "a1", "tenant": "a", "cost": 1}]
    plan = plan_fair_share(big + jobs("b", 4), [cap(slots=3)],
                           [{"id": "a", "weight": 1}, {"id": "b", "weight": 1}])
    ids = [a["job_id"] for a in plan["assignments"]]
    assert ids.index("a0") < 3 and "b0" in ids and "b1" in ids
    assert "a1" not in ids  # a already consumed 3 units of service


@pytest.mark.parametrize("row,reason", [
    ({"id": "p", "slots": 5, "free": True, "paid": True}, "paid_capacity"),
    ({"id": "u", "slots": 5}, "not_proven_free"),
    ({"id": "u", "slots": 5, "free": True}, "not_proven_free"),
    ({"id": "u", "slots": 5, "paid": False}, "not_proven_free"),
    ({"id": "u", "slots": 5, **FREE, "available": False}, "unavailable"),
])
def test_paid_and_unknown_capacity_excluded(row, reason):
    plan = plan_fair_share(jobs("a", 2), [row], [{"id": "a", "weight": 1}])
    assert plan["assignments"] == []
    assert plan["capacity"]["excluded"] == [
        {"id": row["id"], "reason": reason, "slots": 5}]
    assert {d["reason"] for d in plan["deferred"]} == {"no_proven_free_capacity"}


def test_private_jobs_local_only_and_local_reserved():
    rows = jobs("pub", 2) + [{"id": "secret", "tenant": "pub", "private": True}]
    plan = plan_fair_share(rows, [cap("rig", slots=1, local=True)],
                           [{"id": "pub", "weight": 1}])
    assert [(a["job_id"], a["capacity_id"]) for a in plan["assignments"]] == \
        [("secret", "rig")]
    assert {d["reason"] for d in plan["deferred"]} == \
        {"local_reserved_for_private"}


def test_private_without_local_defers_and_share_redistributes():
    rows = [{"id": "s0", "tenant": "priv", "trust": "private"}] + jobs("pub", 2)
    plan = plan_fair_share(rows, [cap(slots=2)],
                           [{"id": "priv", "weight": 9},
                            {"id": "pub", "weight": 1}])
    assert plan["tenants"]["pub"]["planned_jobs"] == 2
    assert plan["tenants"]["pub"]["guaranteed_share"] == 1.0
    assert plan["deferred"][0]["reason"] == "private_no_local_capacity"


def test_public_prefers_remote_preserving_local():
    plan = plan_fair_share(jobs("a", 1),
                           [cap("rig", slots=1, local=True), cap("r", slots=1)],
                           [{"id": "a", "weight": 1}])
    assert plan["assignments"][0]["capacity_id"] == "r"


def leased(jid="a0", node="remote", until=2000.0, **kw):
    return {"id": jid, "tenant": "a", "state": "leased", **kw,
            "lease": {"lease_id": "L1", "node": node, "worker_id": "w1",
                      "lease_until_ts": until}}


def test_live_lease_pinned_and_consumes_slot():
    plan = plan_fair_share([leased()] + jobs("b", 2), [cap(slots=2)],
                           [{"id": "a", "weight": 1}, {"id": "b", "weight": 1}],
                           now=1000.0)
    assert [p["job_id"] for p in plan["pinned"]] == ["a0"]
    assert plan["tenants"]["b"]["planned_jobs"] == 1  # one slot already held
    assert plan["capacity"]["proven_free_slots"] == 2


def test_expired_lease_replanned():
    plan = plan_fair_share([leased(until=500.0)], [cap(slots=1)],
                           [{"id": "a", "weight": 1}], now=1000.0)
    assert plan["pinned"] == []
    assert [a["job_id"] for a in plan["assignments"]] == ["a0"]


def test_private_pinned_on_remote_is_violation_not_blessed():
    plan = plan_fair_share([leased(private=True)], [cap(slots=1)],
                           [{"id": "a", "weight": 1}], now=1000.0)
    assert plan["pinned"] and plan["violations"] == [
        {"job_id": "a0", "reason": "private_pinned_on_remote_capacity"}]


def test_pinned_on_unproven_capacity_is_violation():
    plan = plan_fair_share([leased(node="mystery")], [cap(slots=1)],
                           [{"id": "a", "weight": 1}], now=1000.0)
    assert plan["violations"][0]["reason"] == "pinned_on_unproven_capacity"
    assert plan["capacity"]["remaining_slots"] == 1


def test_kill_switch_plans_nothing_new_but_reports_pinned():
    plan = plan_fair_share([leased()] + jobs("b", 1), [cap(slots=2)],
                           [{"id": "a", "weight": 1}, {"id": "b", "weight": 1}],
                           now=1000.0, kill_switch_active=True)
    assert plan["assignments"] == [] and len(plan["pinned"]) == 1
    assert plan["deferred"][0]["reason"] == "kill_switch_active"


def test_terminal_jobs_skipped_and_cap_respected():
    rows = [{"id": "a0", "tenant": "a", "state": "done"}] + jobs("b", 3)
    plan = plan_fair_share(rows, [cap(slots=9)],
                           [{"id": "a", "weight": 1}, {"id": "b", "weight": 1}],
                           max_assignments=1)
    assert plan["skipped"][0]["reason"] == "terminal_done"
    assert len(plan["assignments"]) == 1
    assert {d["reason"] for d in plan["deferred"]} == {"assignment_cap"}


def test_capacity_from_remaining_requires_proof():
    pools = [{"provider": "groq", "remaining": 3, "pacing_factor": 0.5},
             {"provider": "mystery", "remaining": 9, "pacing_factor": 1.0},
             {"provider": "local", "remaining": 1, "pacing_factor": 1.0}]
    rows = capacity_from_remaining(pools, proven_free={"groq", "local"},
                                   local_providers={"local"})
    plan = plan_fair_share(
        [{"id": "s", "tenant": "a", "private": True}] + jobs("b", 5), rows,
        [{"id": "a", "weight": 1}, {"id": "b", "weight": 1}])
    used = {a["capacity_id"] for a in plan["assignments"]}
    assert used <= {"groq", "local"}
    assert plan["capacity"]["excluded"][0]["id"] == "mystery"
    secret = next(a for a in plan["assignments"] if a["job_id"] == "s")
    assert secret["capacity_id"] == "local"


def test_inputs_not_mutated():
    rows, capacity = jobs("a", 2), [cap()]
    tenants = [{"id": "a", "weight": 1}]
    snapshot = copy.deepcopy((rows, capacity, tenants))
    plan_fair_share(rows, capacity, tenants)
    assert (rows, capacity, tenants) == snapshot


@pytest.mark.parametrize("mutate", [
    lambda j, c, t: t[0].update(weight=math.nan),
    lambda j, c, t: t[0].update(weight=math.inf),
    lambda j, c, t: t[0].update(weight=0),
    lambda j, c, t: t[0].update(weight=True),
    lambda j, c, t: t[0].update(weight="2"),
    lambda j, c, t: t[0].pop("weight"),
    lambda j, c, t: t.append({"id": "a", "weight": 1}),
    lambda j, c, t: t[0].update(surprise=1),
    lambda j, c, t: j[0].update(cost=math.nan),
    lambda j, c, t: j[0].update(cost=0),
    lambda j, c, t: j[0].update(tenant="ghost"),
    lambda j, c, t: j[0].update(state="running"),
    lambda j, c, t: j[0].update(trust="semi-private"),
    lambda j, c, t: j[0].update(private="yes"),
    lambda j, c, t: j.append(dict(j[0])),
    lambda j, c, t: j[0].update(surprise=1),
    lambda j, c, t: c[0].update(slots=1.5),
    lambda j, c, t: c[0].update(slots=-1),
    lambda j, c, t: c[0].update(free="true"),
    lambda j, c, t: c.append(cap()),
    lambda j, c, t: c[0].update(surprise=1),
])
def test_malformed_fails_closed(mutate):
    rows, capacity = jobs("a", 1), [cap()]
    tenants = [{"id": "a", "weight": 1}]
    mutate(rows, capacity, tenants)
    with pytest.raises(FairShareError):
        plan_fair_share(rows, capacity, tenants)


@pytest.mark.parametrize("kwargs", [
    {"now": math.nan}, {"now": -1}, {"max_assignments": True},
    {"max_assignments": -1}, {"kill_switch_active": "yes"},
])
def test_malformed_options_fail_closed(kwargs):
    with pytest.raises(FairShareError):
        plan_fair_share(jobs("a", 1), [cap()], [{"id": "a", "weight": 1}],
                        **kwargs)


def test_leased_without_now_or_lease_record_fails_closed():
    tenants = [{"id": "a", "weight": 1}]
    with pytest.raises(FairShareError):
        plan_fair_share([leased()], [cap()], tenants)  # liveness unproven
    bad = leased()
    del bad["lease"]["lease_until_ts"]
    with pytest.raises(FairShareError):
        plan_fair_share([bad], [cap()], tenants, now=1.0)
    with pytest.raises(FairShareError):
        plan_fair_share([{"id": "x", "tenant": "a", "state": "leased"}],
                        [cap()], tenants, now=1.0)


def test_empty_plan():
    plan = plan_fair_share([], [], [])
    assert plan["assignments"] == [] and plan["tenants"] == {}


def test_reserved_public_job_retried_when_local_slot_remains():
    rows = jobs("pub", 1) + [{"id": "secret", "tenant": "pub", "private": True}]
    plan = plan_fair_share(rows, [cap("rig", slots=2, local=True)],
                           [{"id": "pub", "weight": 1}])
    assert {a["job_id"] for a in plan["assignments"]} == {"pub0", "secret"}
    assert plan["deferred"] == []
