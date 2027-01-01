"""Behavioural tests for megacook.noisy_neighbor_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.noisy_neighbor_flow import (
    NoisyNeighborError, node_from_detect, plan_noisy_neighbors,
)

NOW = 1_700_000_000.0
CAP = {"cpu": 8, "ram_mb": 8192, "vram_mb": 8192, "io": 100, "quota": 1000}


def node(nid="n1", status="healthy", **kw):
    return {"id": nid, "capacity": dict(CAP), "heartbeat_status": status, **kw}


def tenant(tid, weight=1, **kw):
    return {"id": tid, "weight": weight, **kw}


def worker(wid, tid, cpu, node_id="n1", full=False, **kw):
    usage = {"cpu": cpu}
    if full:
        usage.update(ram_mb=512, vram_mb=0, io=5, quota=10)
    row = {"id": wid, "tenant": tid, "node": node_id, "usage": usage,
           "samples": 60, "window_seconds": 600}
    row.update(kw)
    return row


def lease(wid, node_id="n1", until=NOW + 600):
    return {"lease_id": f"l-{wid}", "node": node_id, "worker_id": wid,
            "lease_until_ts": until, "heartbeats": 3}


def row_for(plan, tid, node_id="n1"):
    return next(r for r in plan["tenants"]
                if r["tenant"] == tid and r["node"] == node_id)


def actions(plan):
    return [(r["action"], r["worker_id"]) for r in plan["recommendations"]]


def severe(**hog_kw):
    """hog (weight 1) at 3.25x fair cpu, victim (weight 3) starved+slowed.

    6.5/8 cpu also fits an empty same-size node under the 0.85 ceiling.
    """
    hog_kw.setdefault("full", True)
    return plan_noisy_neighbors(
        [node(), node("n2")],
        [tenant("hog", 1), tenant("victim", 3)],
        [worker("h1", "hog", 6.5, **hog_kw),
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0)],
        now=NOW)


# -- fair share / verdicts ---------------------------------------------------

def test_weighted_fair_share_across_all_resources():
    plan = plan_noisy_neighbors(
        [node()], [tenant("a", 3), tenant("b", 1)],
        [worker("a1", "a", 6, usage={"cpu": 6, "ram_mb": 6144,
                                     "vram_mb": 6144, "io": 75,
                                     "quota": 750}),
         worker("b1", "b", 2, usage={"cpu": 2, "ram_mb": 2048,
                                     "vram_mb": 2048, "io": 25,
                                     "quota": 250})])
    a = row_for(plan, "a")
    assert a["share"] == 0.75
    assert a["fair_share"] == {"cpu": 6.0, "ram_mb": 6144.0,
                               "vram_mb": 6144.0, "io": 75.0, "quota": 750.0}
    assert set(a["ratio"].values()) == {1.0}
    assert a["verdict"] == "ok" and plan["recommendations"] == []


def test_moderate_noisy_throttled_to_fair_share_with_victim_score():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("victim")],
        [worker("h1", "hog", 7),
         worker("v1", "victim", 1, slowdown_ratio=1.5)])
    hog = row_for(plan, "hog")
    assert hog["verdict"] == "noisy" and hog["max_ratio"] == 1.75
    assert hog["victims"] == ["v1"] and hog["interference_score"] > 0
    assert actions(plan) == [("throttle", "h1")]
    rec = plan["recommendations"][0]
    assert rec["limits"] == {"cpu": 4.0}  # only the over-fair resource
    assert rec["disrupts_live_lease"] is False
    assert rec["evidence"]["victims"] == ["v1"]
    victim = plan["victims"][0]
    assert victim["worker_id"] == "v1"
    assert victim["suspected_sources"] == ["hog"]
    assert victim["starved_resources"] == ["cpu"]
    assert 0 < victim["interference_score"] <= 1
    json.dumps(plan, allow_nan=False)


def test_borrowing_idle_capacity_is_not_noise():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("victim")],
        [worker("h1", "hog", 6), worker("v1", "victim", 0)])
    assert row_for(plan, "hog")["verdict"] == "borrowing"
    assert plan["recommendations"] == [] and plan["victims"] == []


def test_lone_tenant_saturating_node_is_never_noisy():
    plan = plan_noisy_neighbors([node()], [tenant("solo")],
                                [worker("s1", "solo", 8)])
    assert row_for(plan, "solo")["verdict"] == "ok"
    assert plan["recommendations"] == []


def test_over_share_under_pressure_without_victim_is_watch_only():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("peer")],
        [worker("h1", "hog", 7), worker("p1", "peer", 4)])
    assert row_for(plan, "hog")["verdict"] == "watch"
    assert plan["recommendations"] == []


def test_quota_and_io_hogging_detected_like_cpu():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("victim")],
        [worker("h1", "hog", 1, usage={"cpu": 1, "io": 90, "quota": 900}),
         worker("v1", "victim", 1,
                usage={"cpu": 1, "io": 5, "quota": 50},
                slowdown_ratio=1.4)])
    hog = row_for(plan, "hog")
    assert hog["verdict"] == "noisy"
    assert hog["ratio"]["io"] == pytest.approx(1.8)
    assert hog["ratio"]["quota"] == pytest.approx(1.8)
    rec = plan["recommendations"][0]
    assert rec["action"] == "throttle"
    assert rec["limits"] == {"io": 50.0, "quota": 500.0}
    assert plan["victims"][0]["starved_resources"] == ["io", "quota"]


def test_worker_ratio_against_its_slice_of_tenant_share():
    plan = plan_noisy_neighbors(
        [node()], [tenant("a"), tenant("b")],
        [worker("a1", "a", 3), worker("a2", "a", 1), worker("b1", "b", 4)])
    rows = {w["worker_id"]: w for w in plan["workers"]}
    assert rows["a1"]["ratio_vs_worker_share"]["cpu"] == 1.5
    assert rows["a2"]["ratio_vs_worker_share"]["cpu"] == 0.5
    assert row_for(plan, "a")["verdict"] == "ok"  # tenant within its share


# -- thin / incomplete evidence ----------------------------------------------

@pytest.mark.parametrize("thin", [{"samples": 5}, {"window_seconds": 60}])
def test_thin_evidence_is_inconclusive_never_actionable(thin):
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("victim")],
        [worker("h1", "hog", 7, **thin),
         worker("v1", "victim", 1, slowdown_ratio=3.0)])
    assert row_for(plan, "hog")["verdict"] == "inconclusive"
    assert plan["inconclusive"][0]["reason"] == "thin_evidence"
    assert plan["recommendations"] == []


def test_thin_victim_evidence_does_not_convict():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("victim")],
        [worker("h1", "hog", 7),
         worker("v1", "victim", 1, samples=2, slowdown_ratio=3.0)])
    assert row_for(plan, "hog")["verdict"] == "inconclusive"
    assert plan["recommendations"] == [] and plan["victims"] == []


def test_unmeasured_neighbor_usage_is_inconclusive_not_zero():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("victim")],
        [worker("h1", "hog", 7),
         worker("v1", "victim", 0, usage={"ram_mb": 128},
                slowdown_ratio=3.0)])
    hog = row_for(plan, "hog")
    assert hog["verdict"] == "inconclusive"
    assert hog["reason"] == "incomplete_colocated_measurement"
    assert plan["recommendations"] == []


def test_unknown_capacity_is_inconclusive_not_zero():
    plan = plan_noisy_neighbors(
        [{"id": "n1", "capacity": {"cpu": 8}, "heartbeat_status": "healthy"}],
        [tenant("a")],
        [worker("a1", "a", 2, usage={"cpu": 2, "vram_mb": 4000})])
    a = row_for(plan, "a")
    assert a["ratio"]["vram_mb"] is None and a["verdict"] == "inconclusive"
    assert a["reason"] == "unknown_capacity_for_measured_usage"


def test_policy_thresholds_are_honoured():
    rows = ([node()], [tenant("hog"), tenant("victim")],
            [worker("h1", "hog", 7),
             worker("v1", "victim", 1, slowdown_ratio=1.5)])
    strict = plan_noisy_neighbors(*rows, policy={"over_ratio": 2.0})
    assert row_for(strict, "hog")["verdict"] == "ok"
    assert strict["policy"]["over_ratio"] == 2.0
    lax = plan_noisy_neighbors(*rows, policy={"min_samples": 100})
    assert row_for(lax, "hog")["verdict"] == "inconclusive"


# -- severe: migrate / isolate, lease & checkpoint safety --------------------

def test_severe_with_checkpoint_and_live_lease_migrates():
    plan = severe(state="leased", lease=lease("h1"),
                  checkpoint={"status": "running", "job_id": "j1"})
    assert row_for(plan, "hog")["verdict"] == "noisy"
    assert actions(plan) == [("migrate", "h1")]
    rec = plan["recommendations"][0]
    assert rec["target_node"] == "n2" and rec["lease_live"] is True
    assert rec["disrupts_live_lease"] is False


def test_live_lease_without_checkpoint_is_isolated_never_migrated():
    plan = severe(state="leased", lease=lease("h1"))
    assert actions(plan) == [("isolate", "h1")]
    rec = plan["recommendations"][0]
    assert "live_lease_without_checkpoint" in rec["reasons"]
    assert rec["target_node"] is None
    assert rec["limits"]["cpu"] == 2.0  # hog fair share on n1
    assert all(r["action"] != "kill" for r in plan["recommendations"])


def test_terminal_checkpoint_does_not_prove_migratability():
    plan = severe(state="leased", lease=lease("h1"),
                  checkpoint={"status": "done"})
    assert actions(plan) == [("isolate", "h1")]


def test_expired_lease_is_pending_again_and_may_move():
    plan = severe(state="leased", lease=lease("h1", until=NOW - 1))
    assert actions(plan) == [("migrate", "h1")]
    assert plan["recommendations"][0]["lease_live"] is False


@pytest.mark.parametrize("status", ["degraded", "down", "unknown"])
def test_unhealthy_node_is_not_a_migration_target(status):
    plan = plan_noisy_neighbors(
        [node(), node("n2", status=status)],
        [tenant("hog", 1), tenant("victim", 3)],
        [worker("h1", "hog", 6.5, full=True, checkpointed=True),
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0)],
        now=NOW)
    assert actions(plan) == [("isolate", "h1")]
    assert "no_proven_migration_target" in \
        plan["recommendations"][0]["reasons"]


def test_target_must_fit_every_measured_resource():
    small = node("n2")
    small["capacity"] = {**CAP, "ram_mb": 1024}
    plan = plan_noisy_neighbors(
        [node(), small], [tenant("hog", 1), tenant("victim", 3)],
        [worker("h1", "hog", 6.5, usage={"cpu": 6.5, "ram_mb": 900,
                                       "vram_mb": 0, "io": 5, "quota": 10},
                checkpointed=True),
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0)],
        now=NOW)
    # 900/1024 = 0.88 > 0.85 ceiling: no proven fit, isolate instead.
    assert actions(plan) == [("isolate", "h1")]


def test_planned_arrivals_consume_target_headroom():
    plan = plan_noisy_neighbors(
        [node(), node("n2")],
        [tenant("hog", 1), tenant("victim", 3)],
        [worker("h1", "hog", 3.5, full=True, checkpointed=True),
         worker("h2", "hog", 3.5, full=True, checkpointed=True),
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0)],
        now=NOW)
    # Each hog worker fits n2 alone (3.5/8); together 7/8 > ceiling.
    assert sorted(actions(plan)) == [("isolate", "h2"), ("migrate", "h1")]


def test_unmeasured_usage_cannot_prove_migration_fit():
    plan = plan_noisy_neighbors(
        [node(), node("n2")], [tenant("hog", 1), tenant("victim", 3)],
        [worker("h1", "hog", 6.5, checkpointed=True),  # cpu measured only
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0)],
        now=NOW)
    assert actions(plan) == [("isolate", "h1")]


def test_extreme_figures_stay_finite_json():
    plan = plan_noisy_neighbors(
        [{"id": "n1", "capacity": {"cpu": 1e-6},
          "heartbeat_status": "healthy"}],
        [tenant("a", 1e-6), tenant("b", 1e6)],
        [worker("a1", "a", 1e12), worker("b1", "b", 1e12,
                                         slowdown_ratio=1e6)])
    json.dumps(plan, allow_nan=False)


def test_kill_switch_reports_but_plans_no_action():
    plan = plan_noisy_neighbors(
        [node(), node("n2")], [tenant("hog", 1), tenant("victim", 3)],
        [worker("h1", "hog", 6.5, full=True, checkpointed=True),
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0)],
        now=NOW, kill_switch_active=True)
    assert row_for(plan, "hog")["verdict"] == "noisy"
    assert actions(plan) == [("observe", "h1")]
    assert plan["kill_switch_active"] is True


# -- private / untrusted separation ------------------------------------------

def _trust_plan(**untrusted_kw):
    untrusted_kw.setdefault("full", True)
    return plan_noisy_neighbors(
        [node(), node("n2")],
        [tenant("priv", private=True), tenant("wild", trust="untrusted")],
        [worker("p1", "priv", 1, full=True),
         worker("u1", "wild", 1, **untrusted_kw)],
        now=NOW)


def test_private_untrusted_colocation_moves_untrusted_away():
    plan = _trust_plan(checkpointed=True)
    assert plan["violations"] == [{
        "node": "n1", "reason": "private_untrusted_colocation",
        "private_tenants": ["priv"], "untrusted_tenants": ["wild"]}]
    assert actions(plan) == [("migrate", "u1")]  # private worker untouched
    assert plan["recommendations"][0]["target_node"] == "n2"


def test_private_untrusted_live_lease_without_checkpoint_isolates():
    plan = _trust_plan(state="leased", lease=lease("u1"))
    assert actions(plan) == [("isolate", "u1")]
    assert "private_untrusted_colocation" in \
        plan["recommendations"][0]["reasons"]


def test_migration_never_creates_private_untrusted_colocation():
    plan = plan_noisy_neighbors(
        [node(), node("n2")],
        [tenant("hog", 1, private=True), tenant("victim", 3),
         tenant("wild", untrusted=True)],
        [worker("h1", "hog", 6.5, full=True, checkpointed=True),
         worker("v1", "victim", 1, full=True, slowdown_ratio=2.0),
         worker("u1", "wild", 1, node_id="n2", full=True)],
        now=NOW)
    # n2 hosts an untrusted tenant, so the private hog cannot move there.
    assert actions(plan) == [("isolate", "h1")]


def test_private_and_public_colocation_is_fine():
    plan = plan_noisy_neighbors(
        [node()], [tenant("priv", trust="private"), tenant("pub")],
        [worker("p1", "priv", 2), worker("q1", "pub", 2)])
    assert plan["violations"] == [] and plan["recommendations"] == []


# -- adapters / determinism ----------------------------------------------------

def test_node_from_detect_composes_resources_shape():
    facts = {"platform": "Linux", "cpu": {"logical": 8, "physical": 4,
                                          "model": "x"},
             "memory": {"total_mb": 16384, "available_mb": 8000,
                        "effective_total_mb": 8192},
             "gpu": {"vendor": "nvidia", "name": "g", "count": 1,
                     "vram_mb": 8192, "vram_source": "dedicated"},
             "keys": {"ready_providers": []}}
    row = node_from_detect("rig", facts, io=100, quota=1000,
                           heartbeat_status="healthy")
    plan = plan_noisy_neighbors([row], [tenant("a")],
                                [worker("a1", "a", 4, node_id="rig")])
    assert plan["nodes"][0]["capacity"] == {
        "cpu": 8.0, "ram_mb": 8192.0, "vram_mb": 8192.0,
        "io": 100.0, "quota": 1000.0}


def test_detect_shape_accepted_directly_and_unknown_vram_stays_unknown():
    plan = plan_noisy_neighbors(
        [{"node_id": "rig", "cpu": {"logical": 4},
          "memory": {"total_mb": 4096},
          "gpu": {"vram_mb": None, "vram_source": None},
          "heartbeat_status": "healthy"}],
        [tenant("a")], [worker("a1", "a", 2, node_id="rig")])
    cap = plan["nodes"][0]["capacity"]
    assert cap["cpu"] == 4.0 and cap["ram_mb"] == 4096.0
    assert cap["vram_mb"] is None and cap["io"] is None


def test_deterministic_json_and_inputs_not_mutated():
    nodes = [node("n2"), node()]
    tenants = [tenant("victim", 3), tenant("hog", 1)]
    workers = [worker("v1", "victim", 1, full=True, slowdown_ratio=2.0),
               worker("h1", "hog", 6.5, full=True, checkpointed=True)]
    snapshot = copy.deepcopy((nodes, tenants, workers))
    first = plan_noisy_neighbors(nodes, tenants, workers, now=NOW)
    second = plan_noisy_neighbors(list(reversed(nodes)),
                                  list(reversed(tenants)),
                                  list(reversed(workers)), now=NOW)
    assert json.dumps(first, sort_keys=True, allow_nan=False) == \
        json.dumps(second, sort_keys=True, allow_nan=False)
    assert (nodes, tenants, workers) == snapshot


def test_terminal_workers_ignored():
    plan = plan_noisy_neighbors(
        [node()], [tenant("a"), tenant("b")],
        [worker("a1", "a", 8, state="done"), worker("b1", "b", 1)])
    assert plan["summary"]["terminal_workers_ignored"] == 1
    assert [w["worker_id"] for w in plan["workers"]] == ["b1"]
    assert plan["recommendations"] == []


def test_empty_inputs_plan_empty():
    plan = plan_noisy_neighbors([], [], [])
    assert plan["summary"]["workers"] == 0
    assert plan["recommendations"] == [] and plan["victims"] == []


# -- strict validation ---------------------------------------------------------

def _bad(nodes=None, tenants=None, workers=None, **kw):
    with pytest.raises(NoisyNeighborError):
        plan_noisy_neighbors(
            [node()] if nodes is None else nodes,
            [tenant("a")] if tenants is None else tenants,
            [worker("a1", "a", 1)] if workers is None else workers, **kw)


def test_validation_rejects_malformed_input():
    _bad(nodes=[node(), node()])                                  # dup node
    _bad(nodes=[{"id": "n1", "surprise": 1}])                     # unknown key
    _bad(nodes=[node(status="sleepy")])                           # bad status
    _bad(nodes=[{"id": "n1", "capacity": {"cpu": -1}}])           # negative
    _bad(nodes=[{"id": "n1", "capacity": {"cpu": True}}])         # bool number
    _bad(nodes=[{"id": "n1", "capacity": {"cpu": "8"}}])          # no coercion
    _bad(nodes=[{"id": "n1", "capacity": {"cpu": math.inf}}])
    _bad(nodes=[{"id": "n1", "cpu": 8, "capacity": {"cpu": 4}}])  # conflict
    _bad(tenants=[{"id": "a"}])                                   # no weight
    _bad(tenants=[tenant("a", 0)])
    _bad(tenants=[tenant("a"), tenant("a")])                      # dup tenant
    _bad(tenants=[tenant("a", trust="secret")])
    _bad(tenants=[tenant("a", private=True, untrusted=True)])
    _bad(workers=[worker("a1", "ghost", 1)])                      # unknown tenant
    _bad(workers=[worker("a1", "a", 1, node_id="ghost")])         # unknown node
    _bad(workers=[worker("a1", "a", 1), worker("a1", "a", 1)])    # dup worker
    _bad(workers=[worker("a1", "a", math.nan)])
    _bad(workers=[worker("a1", "a", -1)])
    _bad(workers=[{"id": "a1", "tenant": "a", "node": "n1",
                   "usage": {"cpu": 1}}])                         # no evidence
    _bad(workers=[worker("a1", "a", 1, samples=True)])
    _bad(workers=[worker("a1", "a", 1, usage={"disk": 1})])
    _bad(workers=[worker("a1", "a", 1, slowdown_ratio=0)])
    _bad(workers=[worker("a1", "a", 1, state="leased")])          # lease missing
    _bad(workers=[worker("a1", "a", 1, state="running")])
    _bad(workers=[worker("a1", "a", 1, checkpoint={"status": "lost"})])
    _bad(workers=[worker("a1", "a", 1, checkpointed=True,
                         checkpoint={"status": "done"})])         # conflict
    _bad(policy={"over_ratio": 0.5})
    _bad(policy={"severe_ratio": 1.0})                            # < over_ratio
    _bad(policy={"mystery": 1})
    _bad(kill_switch_active="yes")


def test_lease_validation_and_now_required():
    leased = [worker("a1", "a", 1, state="leased", lease=lease("a1"))]
    _bad(workers=leased)                                          # now missing
    _bad(workers=[worker("a1", "a", 1, state="leased",
                         lease=lease("a1", node_id="n2"))], now=NOW)
    _bad(workers=[worker("a1", "a", 1, state="leased",
                         lease={"lease_id": "l1", "node": "n1"})], now=NOW)
    dup = [worker("a1", "a", 1, state="leased", lease=lease("a1")),
           worker("a2", "a", 1, state="leased",
                  lease={**lease("a2"), "lease_id": "l-a1"})]
    _bad(workers=dup, now=NOW)


def test_usage_on_zero_capacity_resource_is_contradictory():
    _bad(nodes=[{"id": "n1", "capacity": {"cpu": 8, "vram_mb": 0},
                 "heartbeat_status": "healthy"}],
         workers=[worker("a1", "a", 1, usage={"cpu": 1, "vram_mb": 10})])


def test_hostile_inputs_fail_closed():
    _bad(nodes=[{"id": "n\x001", "capacity": {"cpu": 8}}])
    _bad(nodes=[{"id": "n\ud800", "capacity": {"cpu": 8}}])
    _bad(nodes=[{"id": "n1", "capacity": {"cpu": 1e-300}}])
    _bad(tenants=[tenant("a", 10 ** 400)])
    _bad(workers=[worker("a1", "a", 1, job_id="j1"),
                  worker("a2", "a", 1, job_id="j1")])
    _bad(workers=[worker("a1", "a", 1, job_id="j1",
                         checkpoint={"status": "running", "job_id": "j2"})])


def test_idle_neighbor_is_not_a_victim():
    plan = plan_noisy_neighbors(
        [node()], [tenant("hog"), tenant("idle")],
        [worker("h1", "hog", 7),
         worker("i1", "idle", 0, slowdown_ratio=3.0)])
    assert row_for(plan, "hog")["verdict"] == "watch"
    assert plan["victims"] == [] and plan["recommendations"] == []
    assert row_for(plan, "hog")["interference_score"] == 0.0


def test_bounds_enforced():
    _bad(nodes=[node(f"n{i}") for i in range(257)])
    _bad(workers=[worker("a1", "a", 1, samples=10 ** 10)])
    with pytest.raises(NoisyNeighborError):
        node_from_detect("rig", {"cpu": {"logical": "8"}})
