"""Behavioural tests for megacook.memory_pressure_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.memory_pressure_flow import (
    MemoryPressureError, node_from_memory, plan_memory_pressure,
)

NOW = 1_700_000_000.0


def node(nid="rig", total=16384, available=8192, swap_total=4096,
         swap_free=4096, **kw):
    row = {"id": nid, "total_mb": total, "available_mb": available,
           "swap_total_mb": swap_total, "swap_free_mb": swap_free,
           "status": "healthy"}
    row.update(kw)
    return row


def model(mid, nid="rig", mb=2048, **kw):
    return {"id": mid, "node": nid, "footprint_mb": mb, **kw}


def job(jid, mb=512, **kw):
    return {"id": jid, "footprint_mb": mb, **kw}


POLICY = {"reserve_mb": 1024, "worker_mb": 512}


def test_healthy_node_admits_within_headroom_and_reports_limits():
    plan = plan_memory_pressure(
        [node()], [], [job("a", 1024), job("b", 8192)], policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["verdict"] == "ok" and rig["oom_risk"] == "low"
    assert rig["used_mb"] == 8192 and rig["used_fraction"] == 0.5
    assert rig["headroom_mb"] == 8192 - 1024
    assert rig["max_additional_workers"] == (8192 - 1024) // 512
    assert [a["job_id"] for a in plan["admissions"]] == ["a"]
    assert plan["deferred"] == [{"job_id": "b", "reason": "insufficient_headroom"}]
    assert rig["remaining_mb"] == 8192 - 1024 - 1024
    json.dumps(plan, allow_nan=False)


def test_dynamic_reserve_mirrors_resources_plan():
    # 16 GiB: resources.plan reserves 12.5% = 2048 MiB.
    plan = plan_memory_pressure([node()], [], [])
    assert plan["nodes"]["rig"]["reserve_mb"] == 2048
    small = plan_memory_pressure(
        [node(total=2048, available=1024, swap_total=0, swap_free=0)], [], [])
    assert small["nodes"]["rig"]["reserve_mb"] == 384  # floor


def test_unknown_total_or_available_fails_closed():
    for row in (node(total=None), node(available=None),
                {k: v for k, v in node().items() if k != "available_mb"}):
        plan = plan_memory_pressure([row], [], [job("a")], policy=POLICY)
        rig = plan["nodes"]["rig"]
        assert rig["verdict"] == "unknown" and rig["oom_risk"] == "unknown"
        assert rig["max_additional_workers"] == 0
        assert plan["admissions"] == []
        assert plan["deferred"][0]["reason"] == "unknown_memory"


def test_unknown_swap_fails_closed_but_zero_swap_is_known():
    plan = plan_memory_pressure([node(swap_total=None, swap_free=None)], [],
                                [job("a")], policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["swap"]["state"] == "unknown"
    assert plan["admissions"] == []
    assert plan["deferred"][0]["reason"] == "unknown_swap"
    ok = plan_memory_pressure([node(swap_total=0, swap_free=0)], [],
                              [job("a")], policy=POLICY)
    assert ok["nodes"]["rig"]["swap"]["state"] == "none"
    assert [a["job_id"] for a in ok["admissions"]] == ["a"]


def test_swap_pressure_adds_extra_reserve_like_autoscaler():
    # 95% swap used >= 0.90 default fraction: +1024 MiB extra reserve.
    plan = plan_memory_pressure(
        [node(swap_free=204)], [], [job("a", 6144)], policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["swap"]["state"] == "pressure"
    assert rig["swap_extra_reserve_mb"] == 1024
    assert rig["headroom_mb"] == 8192 - 1024 - 1024
    assert [a["job_id"] for a in plan["admissions"]] == ["a"]  # exactly fits
    assert rig["verdict"] == "pressure"


def test_swap_thrash_by_occupancy_blocks_admission_and_evicts_idle():
    # Swap mostly used while RAM nearly exhausted: thrashing, not just pressure.
    plan = plan_memory_pressure(
        [node(available=1024, swap_free=512)],
        [model("idle", mb=2048, idle_seconds=3600)],
        [job("a")], policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["swap"]["state"] == "thrashing"
    assert "swap_thrashing" in rig["reasons"]
    assert plan["admissions"] == []
    assert plan["deferred"][0]["reason"] == "swap_thrashing"
    assert [e["model_id"] for e in plan["evictions"]] == ["idle"]


def test_swap_thrash_by_paging_rates():
    plan = plan_memory_pressure(
        [node(swap_free=2048, swap_in_mb_per_sec=4.0,
              swap_out_mb_per_sec=4.0)], [], [job("a")], policy=POLICY)
    assert plan["nodes"]["rig"]["swap"]["state"] == "thrashing"
    assert plan["admissions"] == []
    one_way = plan_memory_pressure(
        [node(swap_free=2048, swap_in_mb_per_sec=4.0,
              swap_out_mb_per_sec=0.0)], [], [job("a")], policy=POLICY)
    assert one_way["nodes"]["rig"]["swap"]["state"] != "thrashing"


def test_eviction_order_idle_undemanded_first_oldest_first():
    models = [
        model("demanded", mb=1024, idle_seconds=99999, demand=3),
        model("recent", mb=1024, idle_seconds=10),
        model("ancient", mb=1024, idle_seconds=9999),
        model("pinned", mb=4096, idle_seconds=99999, pinned=True),
        model("busy", mb=4096, idle_seconds=99999, in_use=True),
        model("mystery", mb=None, idle_seconds=99999),
    ]
    # available 512 < reserve 1024: must reclaim >= 512, one model suffices,
    # and it must be the oldest idle undemanded one.
    plan = plan_memory_pressure([node(available=512)], models, [],
                                policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["eviction_order"] == ["ancient", "recent", "demanded"]
    assert [e["model_id"] for e in plan["evictions"]] == ["ancient"]
    assert plan["evictions"][0]["reason"] == "restore_headroom"
    assert rig["unknown_resident_models"] == ["mystery"]
    assert rig["verdict"] in ("watch", "pressure")


def test_eviction_never_touches_pinned_in_use_or_unknown_size():
    models = [model("pinned", mb=8192, pinned=True, idle_seconds=10**6),
              model("busy", mb=8192, active_jobs=2, idle_seconds=10**6),
              model("mystery", mb=None, idle_seconds=10**6)]
    plan = plan_memory_pressure([node(available=256)], models, [job("a")],
                                policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert plan["evictions"] == [] and rig["eviction_order"] == []
    assert rig["verdict"] == "critical" and rig["oom_risk"] == "severe"
    assert rig["headroom_mb"] < 0
    assert plan["admissions"] == []


def test_demanded_idle_evicted_only_after_undemanded_exhausted():
    models = [model("undemanded", mb=256, idle_seconds=5),
              model("demanded", mb=2048, idle_seconds=99999, demand=1)]
    plan = plan_memory_pressure([node(available=256)], models, [],
                                policy=POLICY)
    assert [e["model_id"] for e in plan["evictions"]] == \
        ["undemanded", "demanded"]


def test_model_required_by_pending_job_is_demanded_tier():
    models = [model("needed", mb=2048, idle_seconds=99999),
              model("spare", mb=2048, idle_seconds=1)]
    plan = plan_memory_pressure(
        [node(available=4096)], models,
        [job("a", 512, model="needed")], policy=POLICY)
    assert plan["nodes"]["rig"]["eviction_order"] == ["spare", "needed"]
    assert [(a["job_id"], a["node"]) for a in plan["admissions"]] == \
        [("a", "rig")]


def test_eviction_assists_admission_that_otherwise_does_not_fit():
    # Headroom 3072-1024=2048; job needs 3072; evicting idle 2048 makes room.
    plan = plan_memory_pressure(
        [node(available=3072)],
        [model("idle", mb=2048, idle_seconds=600)],
        [job("big", 3072)], policy=POLICY)
    assert [e["model_id"] for e in plan["evictions"]] == ["idle"]
    assert plan["evictions"][0]["reason"] == "admit:big"
    assert [a["job_id"] for a in plan["admissions"]] == ["big"]


def test_no_eviction_when_everything_fits():
    plan = plan_memory_pressure(
        [node()], [model("idle", idle_seconds=99999)], [job("a")],
        policy=POLICY)
    assert plan["evictions"] == []
    assert plan["nodes"]["rig"]["eviction_order"] == ["idle"]


def test_desired_model_load_admitted_then_job_uses_it():
    models = [model("new", mb=4096, resident=False, desired=True, demand=2)]
    plan = plan_memory_pressure([node()], models,
                                [job("a", 512, model="new")], policy=POLICY)
    assert [(l["model_id"], l["node"]) for l in plan["loads"]] == \
        [("new", "rig")]
    assert [(a["job_id"], a["node"]) for a in plan["admissions"]] == \
        [("a", "rig")]
    assert plan["nodes"]["rig"]["remaining_mb"] == 8192 - 1024 - 4096 - 512


def test_unknown_size_load_and_job_never_admitted():
    models = [model("new", mb=None, resident=False, desired=True)]
    plan = plan_memory_pressure([node()], models,
                                [job("a", None), job("b", 512, model="new")],
                                policy=POLICY)
    assert plan["loads"] == []
    assert plan["deferred_loads"] == [
        {"model_id": "new", "reason": "unknown_footprint"}]
    reasons = {d["job_id"]: d["reason"] for d in plan["deferred"]}
    assert reasons == {"a": "unknown_footprint", "b": "model_not_resident"}


def test_job_for_nonresident_undesired_model_deferred():
    models = [model("cold", resident=False)]
    plan = plan_memory_pressure([node()], models,
                                [job("a", 512, model="cold")], policy=POLICY)
    assert plan["admissions"] == []
    assert plan["deferred"][0]["reason"] == "model_not_resident"


def test_best_fit_node_choice_and_node_pinning():
    nodes = [node("big", available=12288), node("small", available=4096)]
    plan = plan_memory_pressure(
        nodes, [], [job("a", 1024), job("b", 1024, node="big")],
        policy=POLICY)
    assert [(a["job_id"], a["node"]) for a in plan["admissions"]] == \
        [("a", "small"), ("b", "big")]


def test_priority_orders_admission_fifo_within_priority():
    plan = plan_memory_pressure(
        [node(available=2560)], [],
        [job("low", 1024), job("high", 1024, priority=5), job("mid", 1024)],
        policy=POLICY)  # headroom 1536: only one fits
    assert [a["job_id"] for a in plan["admissions"]] == ["high"]


def test_live_lease_pinned_never_killed_and_model_protected():
    lease = {"lease_id": "L1", "node": "rig", "lease_until_ts": NOW + 60}
    jobs = [{"id": "live", "footprint_mb": None, "state": "leased",
             "model": "m", "lease": lease},
            job("new", 512)]
    plan = plan_memory_pressure(
        [node(available=512)], [model("m", idle_seconds=99999)], jobs,
        now=NOW, policy=POLICY)
    assert [p["job_id"] for p in plan["pinned"]] == ["live"]
    assert plan["evictions"] == []  # m is in use by the live lease
    assert plan["nodes"]["rig"]["pinned_jobs"] == ["live"]


def test_expired_lease_is_pending_again():
    lease = {"lease_id": "L1", "node": "rig", "lease_until_ts": NOW - 1}
    jobs = [{"id": "again", "footprint_mb": 512, "state": "leased",
             "lease": lease}]
    plan = plan_memory_pressure([node()], [], jobs, now=NOW, policy=POLICY)
    assert plan["pinned"] == []
    assert [a["job_id"] for a in plan["admissions"]] == ["again"]


def test_live_lease_on_unknown_node_pinned_with_violation():
    lease = {"lease_id": "L1", "node": "ghost", "lease_until_ts": NOW + 60}
    jobs = [{"id": "live", "footprint_mb": 512, "state": "leased",
             "lease": lease}]
    plan = plan_memory_pressure([node()], [], jobs, now=NOW, policy=POLICY)
    assert [p["job_id"] for p in plan["pinned"]] == ["live"]
    assert plan["violations"] == [
        {"job_id": "live", "reason": "pinned_on_unknown_node"}]


def test_terminal_jobs_skipped():
    plan = plan_memory_pressure(
        [node()], [], [job("d", state="done"), job("f", state="failed")],
        policy=POLICY)
    assert {s["job_id"] for s in plan["skipped"]} == {"d", "f"}
    assert plan["admissions"] == [] and plan["deferred"] == []


def test_kill_switch_freezes_admissions_loads_and_evictions():
    models = [model("idle", idle_seconds=99999),
              model("new", resident=False, desired=True)]
    plan = plan_memory_pressure(
        [node(available=512)], models, [job("a")], policy=POLICY,
        kill_switch_active=True)
    assert plan["admissions"] == [] and plan["loads"] == []
    assert plan["evictions"] == []
    assert plan["deferred"][0]["reason"] == "kill_switch_active"
    assert plan["nodes"]["rig"]["eviction_order"] == ["idle"]  # still reported


def test_degraded_and_down_nodes_take_no_new_work():
    for status in ("degraded", "down", "unknown"):
        plan = plan_memory_pressure([node(status=status)], [], [job("a")],
                                    policy=POLICY)
        assert plan["admissions"] == []
        assert plan["deferred"][0]["reason"] == f"node_{status}"


def test_cgroup_limit_caps_effective_total_and_available():
    plan = plan_memory_pressure(
        [node(cgroup_limit_mb=4096)], [], [job("a", 4096)], policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["effective_total_mb"] == 4096
    assert rig["available_mb"] == 4096  # capped, host figure was 8192
    assert plan["admissions"] == []  # 4096 - 1024 reserve < 4096 job


def test_nested_memory_shape_and_adapter():
    row = {"id": "rig", "status": "healthy",
           "memory": {"total_mb": 16384, "available_mb": 8192,
                      "swap_total_mb": 0, "swap_free_mb": 0}}
    plan = plan_memory_pressure([row], [], [job("a")], policy=POLICY)
    assert [a["job_id"] for a in plan["admissions"]] == ["a"]
    adapted = node_from_memory(
        "rig", {"total_mb": 16384, "available_mb": 8192,
                "swap_total_mb": 4096, "swap_free_mb": 4096},
        status="healthy")
    plan = plan_memory_pressure([adapted], [], [job("a")], policy=POLICY)
    assert [a["job_id"] for a in plan["admissions"]] == ["a"]
    with pytest.raises(MemoryPressureError):
        node_from_memory("rig", {"total_mb": "lots"})
    with pytest.raises(MemoryPressureError):
        node_from_memory("rig", {"bogus_mb": 1})


def test_derived_figures_from_used():
    row = node()
    del row["available_mb"], row["swap_free_mb"]
    row.update(used_mb=8192, swap_used_mb=1024)
    plan = plan_memory_pressure([row], [], [job("a")], policy=POLICY)
    rig = plan["nodes"]["rig"]
    assert rig["available_mb"] == 8192
    assert rig["swap"]["free_mb"] == 3072
    assert [a["job_id"] for a in plan["admissions"]] == ["a"]


def test_deterministic_and_inputs_not_mutated():
    nodes = [node("b"), node("a")]
    models = [model("m2", "b", idle_seconds=5), model("m1", "a", idle_seconds=9)]
    jobs = [job("j2"), job("j1")]
    snapshot = copy.deepcopy((nodes, models, jobs))
    first = plan_memory_pressure(nodes, models, jobs, policy=POLICY)
    second = plan_memory_pressure(nodes, models, jobs, policy=POLICY)
    assert first == second
    assert list(first["nodes"]) == ["a", "b"]
    assert (nodes, models, jobs) == snapshot
    assert json.dumps(first, sort_keys=True) == \
        json.dumps(second, sort_keys=True)


@pytest.mark.parametrize("nodes,models,jobs,kw", [
    ([node(total=True)], [], [], {}),
    ([node(total="16384")], [], [], {}),
    ([node(total=math.nan)], [], [], {}),
    ([node(available=math.inf)], [], [], {}),
    ([node(available=99999)], [], [], {}),          # available > total
    ([node(swap_free=99999)], [], [], {}),          # swap free > swap total
    ([node(total=-1)], [], [], {}),
    ([node(status="sleepy")], [], [], {}),
    ([node(bogus=1)], [], [], {}),
    ([node(), node()], [], [], {}),                 # duplicate node
    ([node()], [model("m", nid="ghost")], [], {}),  # model on unknown node
    ([node()], [model("m"), model("m")], [], {}),   # duplicate model
    ([node()], [model("m", mb=-5)], [], {}),
    ([node()], [model("m", pinned="yes")], [], {}),
    ([node()], [], [job("a"), job("a")], {}),       # duplicate job
    ([node()], [], [job("a", node="ghost")], {}),
    ([node()], [], [job("a", model="ghost")], {}),
    ([node()], [], [job("a", state="running")], {}),
    ([node()], [], [job("a", state="leased")], {}),  # leased, no lease
    ([node()], [], [{"id": "a", "footprint_mb": 1, "state": "leased",
                      "lease": {"lease_id": "L", "node": "rig"}}],
     {"now": NOW}),                                  # no lease_until_ts
    ([node()], [], [job("a", lease={"lease_id": "L", "node": "rig",
                                     "lease_until_ts": NOW + 1})],
     {"now": NOW}),                                  # lease on pending job
    ([node()], [], [], {"policy": {"reserve_mb": -1}}),
    ([node()], [], [], {"policy": {"bogus": 1}}),
    ([node()], [], [], {"policy": {"swap_pressure_fraction": 1.5}}),
    ([node()], [], [], {"kill_switch_active": "yes"}),
    ("not-a-list", [], [], {}),
    ([node(id=" padded ")], [], [], {}),
])
def test_malformed_input_raises_dedicated_error(nodes, models, jobs, kw):
    with pytest.raises(MemoryPressureError):
        plan_memory_pressure(nodes, models, jobs, **kw)
    with pytest.raises(ValueError):  # dedicated error is a ValueError
        plan_memory_pressure(nodes, models, jobs, **kw)


def test_bounds_enforced():
    with pytest.raises(MemoryPressureError):
        plan_memory_pressure([node(f"n{i}") for i in range(257)], [], [])
    with pytest.raises(MemoryPressureError):
        plan_memory_pressure([node(total=1 << 30)], [], [])


def test_summary_counts():
    plan = plan_memory_pressure(
        [node("ok"), node("bad", available=128)],
        [model("idle", "bad", idle_seconds=100)],
        [job("a")], policy=POLICY)
    summary = plan["summary"]
    assert summary["nodes"] == 2
    assert summary["admitted_jobs"] == 1
    assert summary["evictions"] == 1
    assert summary["reclaim_mb"] == 2048


@pytest.mark.parametrize("nodes,models,jobs,kw", [
    ([node(swap_free=3000, swap_used_mb=3000)], [], [], {}),
    ([node(effective_total_mb=99999)], [], [], {}),
    ([node(swap_total=0, swap_free=0, swap_in_mb_per_sec=1.0)], [], [], {}),
    ([node(id="bad\ud800")], [], [], {}),
    ([node()], [], [], {"policy": {"swap_pressure_fraction": 0}}),
    ([node()], [], [{"id": "a", "footprint_mb": 1, "state": "leased",
                      "node": "rig",
                      "lease": {"lease_id": "L", "node": "other",
                                "lease_until_ts": NOW + 1}}], {"now": NOW}),
])
def test_hostile_inconsistencies_raise(nodes, models, jobs, kw):
    with pytest.raises(MemoryPressureError):
        plan_memory_pressure(nodes, models, jobs, **kw)


def test_zero_footprint_model_never_evicted_and_empty_fleet_defers():
    plan = plan_memory_pressure(
        [node(available=256)], [model("free", mb=0, idle_seconds=99999)],
        [], policy=POLICY)
    assert plan["evictions"] == []
    assert plan["nodes"]["rig"]["eviction_order"] == []
    empty = plan_memory_pressure([], [], [job("a")])
    assert empty["deferred"] == [
        {"job_id": "a", "reason": "insufficient_headroom"}]
    assert empty["summary"]["nodes"] == 0


def test_job_pinned_away_from_its_model_deferred():
    plan = plan_memory_pressure(
        [node("rig"), node("other")], [model("m", "rig")],
        [job("a", 512, model="m", node="other")], policy=POLICY)
    assert plan["deferred"] == [
        {"job_id": "a", "reason": "model_on_other_node"}]
