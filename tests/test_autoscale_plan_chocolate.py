"""Offline autoscale dry-run: queue + peer/resource snapshot -> plan.

Pure composition of autoscaler demand/RAM-cap semantics, resources.plan
sizing and heartbeat.classify_peer staleness.  Nothing spawns, writes or
reads the host: every figure is injected.
"""
import copy
import json
import math

import pytest

from megacook.autoscale_plan import format_autoscale_plan, plan_autoscale

NOW = 10_000.0


def node(node_id, current=1, cap=4, seen=NOW, **extra):
    entry = {"node_id": node_id, "current_workers": current, "last_seen_ts": seen}
    if cap is not None:
        entry["max_workers"] = cap
    entry.update(extra)
    return entry


def facts(total_mb=16384, logical=8):
    return {
        "memory": {"total_mb": total_mb, "available_mb": total_mb // 2,
                   "swap_total_mb": 0, "swap_free_mb": 0,
                   "cgroup_limit_mb": None, "effective_total_mb": total_mb},
        "cpu": {"logical": logical, "physical": logical // 2, "model": "test"},
        "gpu": {"vendor": None, "name": None, "count": 0,
                "vram_mb": None, "vram_source": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": []},
        "container": False,
    }


def alloc(plan):
    return {a["node_id"]: a["allocated_workers"] for a in plan["allocation"]}


def test_scale_up_balances_extra_by_headroom():
    plan = plan_autoscale(queue_depth=20, nodes=[node("a", 1, 4), node("b", 1, 8)],
                          now=NOW, tasks_per_worker=2)
    assert plan["dry_run"] is True and plan["applied"] is False
    assert plan["demand_workers"] == 10
    assert plan["current_workers"] == 2
    assert plan["desired_workers"] == 10
    assert plan["capacity_workers"] == 12
    assert plan["verdict"] == "scale_up"
    assert plan["refused"] is False
    assert alloc(plan) == {"a": 3, "b": 7}
    assert sum(alloc(plan).values()) == plan["desired_workers"]


def test_scale_down_trims_proportionally_and_hold_when_equal():
    nodes = [node("a", 4, 4), node("b", 8, 8)]
    plan = plan_autoscale(queue_depth=4, nodes=nodes, now=NOW, tasks_per_worker=2)
    assert plan["desired_workers"] == 2
    assert plan["verdict"] == "scale_down"
    assert alloc(plan) == {"a": 1, "b": 1}

    hold = plan_autoscale(queue_depth=24, nodes=nodes, now=NOW, tasks_per_worker=2)
    assert hold["desired_workers"] == 12
    assert hold["verdict"] == "hold"
    assert alloc(hold) == {"a": 4, "b": 8}


def test_demand_ceils_and_min_floor_applies_on_empty_queue():
    plan = plan_autoscale(queue_depth=5, nodes=[node("a", 0, 8)], now=NOW,
                          tasks_per_worker=2.5, min_workers=3)
    assert plan["demand_workers"] == 2
    assert plan["desired_workers"] == 3

    empty = plan_autoscale(queue_depth=0, nodes=[node("a", 2, 8)], now=NOW,
                           min_workers=1)
    assert empty["demand_workers"] == 0
    assert empty["desired_workers"] == 1
    assert empty["verdict"] == "scale_down"


def test_global_max_ceiling_is_a_blocker():
    plan = plan_autoscale(queue_depth=100, nodes=[node("a", 1, 50)], now=NOW,
                          tasks_per_worker=1, max_workers=6)
    assert plan["desired_workers"] == 6
    assert "max_workers_ceiling" in plan["blockers"]


@pytest.mark.parametrize("switch", [True, 1, "false", None])
def test_kill_switch_refuses_and_holds_current(switch):
    plan = plan_autoscale(queue_depth=10 ** 6,
                          nodes=[node("a", 2, 8), node("b", 1, 8)],
                          now=NOW, kill_switch_on=switch)
    assert plan["kill_switch_on"] is True
    assert plan["refused"] is True
    assert plan["verdict"] == "hold"
    assert plan["desired_workers"] == 3
    assert alloc(plan) == {"a": 2, "b": 1}
    assert "kill_switch_on" in plan["blockers"]


def test_stale_unknown_and_future_peers_are_excluded():
    nodes = [
        node("fresh", 1, 4, seen=NOW - 10),
        node("degraded", 3, 8, seen=NOW - 45),      # >= 15*3 miss threshold
        node("down", 2, 8, seen=NOW - 90),          # >= 15*6 down threshold
        node("unknown", 1, 8, seen=None),
        node("future", 1, 8, seen=NOW + 3600),      # beyond 60s skew
        node("nan", 1, 8, seen=math.nan),
        {"node_id": "local", "current_workers": 1, "max_workers": 4,
         "local": True},
    ]
    plan = plan_autoscale(queue_depth=100, nodes=nodes, now=NOW,
                          tasks_per_worker=1)
    assert plan["capacity_workers"] == 8
    assert plan["current_workers"] == 2
    assert plan["excluded_current_workers"] == 8
    assert plan["desired_workers"] == 8
    assert alloc(plan)["fresh"] == 4 and alloc(plan)["local"] == 4
    for stale in ("degraded", "down", "unknown", "future", "nan"):
        assert alloc(plan)[stale] == 0
    assert "peer_degraded:degraded" in plan["blockers"]
    assert "peer_down:down" in plan["blockers"]
    assert "peer_unknown:unknown" in plan["blockers"]
    assert "peer_clock_skew:future" in plan["blockers"]
    assert "insufficient_capacity" in plan["blockers"]


def test_resource_facts_cap_via_resources_plan():
    # 16 GiB / 8 logical -> resources.plan max_workers == 4 (cpu cap).
    plan = plan_autoscale(queue_depth=100, now=NOW, tasks_per_worker=1,
                          nodes=[node("a", 1, None, facts=facts())])
    assert plan["capacity_workers"] == 4
    assert alloc(plan) == {"a": 4}


def test_ram_snapshot_cap_matches_autoscaler_formula_and_swap_pressure():
    base = node("a", 2, None, available_mb=4096, reserve_mb=2048, worker_mb=512)
    plan = plan_autoscale(queue_depth=100, nodes=[base], now=NOW,
                          tasks_per_worker=1)
    assert plan["capacity_workers"] == 6  # 2 + (4096-2048)//512

    swapped = dict(base, swap_total_mb=1000, swap_free_mb=100)
    plan = plan_autoscale(queue_depth=100, nodes=[swapped], now=NOW,
                          tasks_per_worker=1)
    # 90% swap used -> extra 1024 reserve: 2 + (4096-3072)//512 == 4.
    assert plan["capacity_workers"] == 4


def test_capacity_is_the_minimum_of_all_caps():
    entry = node("a", 1, 10, facts=facts(), available_mb=100000,
                 reserve_mb=0, worker_mb=512)
    plan = plan_autoscale(queue_depth=100, nodes=[entry], now=NOW,
                          tasks_per_worker=1)
    assert plan["capacity_workers"] == 4  # resources plan is tightest


def test_unknown_capacity_cannot_grow_past_current():
    plan = plan_autoscale(queue_depth=100, now=NOW, tasks_per_worker=1,
                          nodes=[node("a", 2, None), node("b", 0, None)])
    assert plan["capacity_workers"] == 2
    assert plan["desired_workers"] == 2
    assert plan["verdict"] == "hold"
    assert "capacity_unknown:a" in plan["blockers"]


def test_over_capacity_current_is_forced_down_to_capacity():
    plan = plan_autoscale(queue_depth=100, nodes=[node("a", 9, 4)], now=NOW,
                          tasks_per_worker=1)
    assert plan["desired_workers"] == 4
    assert plan["verdict"] == "scale_down"
    assert alloc(plan) == {"a": 4}


def test_min_workers_unreachable_and_no_nodes():
    plan = plan_autoscale(queue_depth=0, nodes=[node("a", 1, 2)], now=NOW,
                          min_workers=5)
    assert plan["desired_workers"] == 2
    assert "min_workers_unreachable" in plan["blockers"]

    empty = plan_autoscale(queue_depth=10, nodes=[], now=NOW)
    assert empty["desired_workers"] == 0
    assert empty["verdict"] == "hold"
    assert "no_eligible_nodes" in empty["blockers"]
    assert empty["allocation"] == []


@pytest.mark.parametrize("depth", [-1, math.nan, math.inf, True, "5", 1.5,
                                   2 ** 63, None])
def test_invalid_queue_depth_fails_closed(depth):
    with pytest.raises(ValueError):
        plan_autoscale(queue_depth=depth, nodes=[node("a")], now=NOW)


def test_huge_queue_is_clamped_to_capacity_not_allocated():
    plan = plan_autoscale(queue_depth=10 ** 12, nodes=[node("a", 1, 4)],
                          now=NOW, tasks_per_worker=1)
    assert plan["desired_workers"] == 4
    assert alloc(plan) == {"a": 4}
    assert "insufficient_capacity" in plan["blockers"]


@pytest.mark.parametrize("kwargs", [
    {"tasks_per_worker": 0}, {"tasks_per_worker": -1},
    {"tasks_per_worker": math.nan}, {"tasks_per_worker": True},
    {"min_workers": -1}, {"min_workers": 5, "max_workers": 2},
    {"max_workers": -1}, {"heartbeat_interval_seconds": 0},
    {"miss_threshold": -1}, {"miss_threshold": 6, "down_threshold": 3},
    {"now": math.nan}, {"now": -1}, {"max_skew_seconds": -1},
])
def test_invalid_parameters_fail_closed(kwargs):
    kwargs.setdefault("now", NOW)
    with pytest.raises(ValueError):
        plan_autoscale(queue_depth=1, nodes=[node("a")], **kwargs)


def test_malformed_nodes_are_excluded_not_trusted():
    nodes = [
        node("good", 1, 4),
        node("good", 5, 99),                       # duplicate id
        node("bad-current", -1, 99),
        node("bool-current", True, 99),
        node("bad-cap", 1, -3),
        node("bad-facts", 1, None, facts={"memory": {}}),
        node("bad-memory", 1, None, available_mb=math.inf),
        node("bad-worker-mb", 1, None, available_mb=4096, worker_mb=0),
        {"current_workers": 1, "max_workers": 99},  # no id
        "not-a-mapping",
    ]
    plan = plan_autoscale(queue_depth=100, nodes=nodes, now=NOW,
                          tasks_per_worker=1)
    assert plan["capacity_workers"] == 4
    assert plan["desired_workers"] == 4
    for blocker in ("duplicate_node:good", "invalid_current_workers:bad-current",
                    "invalid_capacity:bad-cap", "invalid_resource_facts:bad-facts",
                    "invalid_memory:bad-memory"):
        assert blocker in plan["blockers"], plan["blockers"]


def test_absurd_capacity_is_capped_with_blocker():
    plan = plan_autoscale(queue_depth=10 ** 9, now=NOW, tasks_per_worker=1,
                          nodes=[node("a", 1, 10 ** 12)])
    assert plan["capacity_workers"] <= 1_000_000
    assert plan["desired_workers"] == plan["capacity_workers"]
    assert "capacity_capped:a" in plan["blockers"]


def test_ram_cap_quotient_overflow_is_capped_not_a_crash():
    entry = node("a", 1, None, available_mb=1e308, reserve_mb=0,
                 worker_mb=5e-324)
    plan = plan_autoscale(queue_depth=10 ** 9, nodes=[entry], now=NOW,
                          tasks_per_worker=1)
    assert plan["capacity_workers"] == 1_000_000
    assert "capacity_capped:a" in plan["blockers"]


def test_unknown_capacity_huge_current_is_still_sanity_capped():
    plan = plan_autoscale(queue_depth=0, now=NOW,
                          nodes=[node("a", 10 ** 12, None)])
    assert plan["capacity_workers"] == 1_000_000
    assert "capacity_capped:a" in plan["blockers"]


def test_control_characters_in_node_id_are_rejected():
    plan = plan_autoscale(queue_depth=10, now=NOW, tasks_per_worker=1,
                          nodes=[node("evil\nblockers: none", 1, 99),
                                 node("good", 1, 4)])
    assert plan["capacity_workers"] == 4
    assert "invalid_node_id:0" in plan["blockers"]
    assert "evil" not in format_autoscale_plan(plan)


def test_too_many_nodes_fails_closed():
    with pytest.raises(ValueError):
        plan_autoscale(queue_depth=1, now=NOW,
                       nodes=[node(f"n{i}") for i in range(257)])


def test_plan_is_json_serialisable_deterministic_and_does_not_mutate_input():
    nodes = [node("b", 1, 8, facts=facts()), node("a", 1, 8, facts=facts())]
    snapshot = copy.deepcopy(nodes)
    first = plan_autoscale(queue_depth=7, nodes=nodes, now=NOW,
                           tasks_per_worker=2)
    second = plan_autoscale(queue_depth=7, nodes=list(reversed(nodes)),
                            now=NOW, tasks_per_worker=2)
    assert nodes == snapshot
    assert json.loads(json.dumps(first)) == first
    assert alloc(first) == alloc(second)


def test_format_summary_names_verdict_allocation_and_blockers():
    plan = plan_autoscale(queue_depth=100, nodes=[node("a", 1, 4)], now=NOW,
                          tasks_per_worker=1, kill_switch_on=True)
    text = format_autoscale_plan(plan)
    assert "hold" in text
    assert "a" in text and "kill_switch_on" in text
    assert "dry" in text.lower()
