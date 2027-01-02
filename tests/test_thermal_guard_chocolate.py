"""Offline thermal guard plan: verdicts, shed order, fail-closed unknowns."""
from __future__ import annotations

import json
import math

import pytest

from megacook import thermal_guard as tg


def node(node_id, temp_c, workers=4, **extra):
    return {"node_id": node_id, "temp_c": temp_c,
            "current_workers": workers, **extra}


def test_cool_warm_hot_verdicts_and_caps():
    plan = tg.thermal_guard_plan([
        node("cool", 50.0), node("warm", 78.0), node("hot", 90.0),
    ], max_workers=8, min_workers=1)
    by_id = {n["node_id"]: n for n in plan["nodes"]}
    assert by_id["cool"]["verdict"] == "cool"
    assert by_id["cool"]["action"] == "keep"
    assert by_id["cool"]["recommended_workers"] == 4
    assert by_id["warm"]["verdict"] == "warm"
    assert by_id["warm"]["action"] == "scale_down"
    assert by_id["warm"]["recommended_workers"] == 2  # halved
    assert by_id["hot"]["verdict"] == "hot"
    assert by_id["hot"]["action"] == "shed"
    assert by_id["hot"]["recommended_workers"] == 0
    assert plan["verdict"] == "hot"
    assert plan["action"] == "shed"
    assert plan["executes"] is False and plan["dry_run"] is True
    assert plan["current_workers"] == 12
    assert plan["recommended_workers"] == 6
    assert plan["shed_workers"] == 6
    json.dumps(plan, allow_nan=False)  # strict-JSON safe


def test_shed_order_hottest_first_unknown_first():
    plan = tg.thermal_guard_plan([
        node("cool", 40.0), node("warm", 80.0), node("hotter", 95.0),
        node("hot", 88.0), node("mystery", None),
    ])
    assert plan["shed_order"] == ["mystery", "hotter", "hot", "warm"]
    assert plan["scale_down_order"] == plan["shed_order"]
    assert plan["verdict"] == "unknown"  # fail-closed outranks hot
    mystery = plan["nodes"][-1]
    assert mystery["verdict"] == "unknown"
    assert mystery["action"] == "shed"
    assert mystery["recommended_workers"] == 0
    assert mystery["temp_c"] is None


@pytest.mark.parametrize("bad", [
    None, float("nan"), float("inf"), float("-inf"), True, False,
    "80", -1.0, -273.15, 151.0, 85000, 10 ** 400, [80], {"c": 80},
])
def test_untrustworthy_temp_is_unknown_and_sheds_first(bad):
    plan = tg.thermal_guard_plan([node("hot", 99.0), node("bad", bad)])
    bad_node = plan["nodes"][1]
    assert bad_node["verdict"] == "unknown"
    assert bad_node["recommended_workers"] == 0
    assert plan["shed_order"][0] == "bad"
    json.dumps(plan, allow_nan=False)


def test_threshold_boundaries():
    assert tg.classify_temp(74.9) == "cool"
    assert tg.classify_temp(75.0) == "warm"
    assert tg.classify_temp(84.9) == "warm"
    assert tg.classify_temp(85.0) == "hot"
    assert tg.classify_temp(None) == "unknown"
    plan = tg.thermal_guard_plan([node("a", 60.0)], warm_c=55.0, hot_c=65.0)
    assert plan["nodes"][0]["verdict"] == "warm"


@pytest.mark.parametrize("warm,hot", [
    (85.0, 75.0), (75.0, 75.0), (float("nan"), 85.0), (75.0, float("inf")),
    (True, 85.0), (-5.0, 85.0), (75.0, 200.0), ("75", 85.0),
])
def test_invalid_thresholds_raise(warm, hot):
    with pytest.raises(ValueError):
        tg.thermal_guard_plan([node("a", 50.0)], warm_c=warm, hot_c=hot)


def test_autoscaler_caps_bound_recommendations():
    # Cool node may not exceed the autoscaler ceiling; warm halving keeps
    # at least min_workers while it still has workers.
    plan = tg.thermal_guard_plan([
        node("cool", 40.0, workers=20), node("warm", 80.0, workers=1),
    ], max_workers=8, min_workers=1)
    by_id = {n["node_id"]: n for n in plan["nodes"]}
    assert by_id["cool"]["recommended_workers"] == 8
    assert by_id["cool"]["worker_cap"] == 8
    assert by_id["warm"]["recommended_workers"] == 1
    assert by_id["warm"]["worker_cap"] == 4


@pytest.mark.parametrize("kwargs", [
    {"max_workers": True}, {"max_workers": -1}, {"max_workers": float("nan")},
    {"max_workers": 10 ** 400}, {"max_workers": 2.5}, {"min_workers": -1},
    {"min_workers": 9, "max_workers": 8},
])
def test_invalid_caps_raise(kwargs):
    with pytest.raises(ValueError):
        tg.thermal_guard_plan([node("a", 50.0)], **kwargs)


@pytest.mark.parametrize("bad_workers", [
    True, -1, 2.5, float("nan"), float("inf"), 10 ** 400, "4",
])
def test_invalid_current_workers_fail_closed_not_crash(bad_workers):
    plan = tg.thermal_guard_plan([node("a", 40.0, workers=bad_workers)])
    entry = plan["nodes"][0]
    assert entry["current_workers"] is None
    assert entry["recommended_workers"] == 0
    assert entry["action"] == "shed"
    assert plan["shed_order"] == ["a"]


def test_load_escalates_but_never_clears_unknown_temp():
    plan = tg.thermal_guard_plan([
        node("loaded", 60.0, load1=16.0, cpu_logical=8),
        node("loaded-warm", 80.0, load1=16.0, cpu_logical=8),
        node("no-temp", None, load1=0.0, cpu_logical=8),
        node("bad-load", 50.0, load1=float("nan"), cpu_logical=8),
    ])
    by_id = {n["node_id"]: n for n in plan["nodes"]}
    assert by_id["loaded"]["verdict"] == "warm"       # 2.0 load/core
    assert by_id["loaded-warm"]["verdict"] == "hot"
    assert by_id["no-temp"]["verdict"] == "unknown"   # low load proves nothing
    assert by_id["bad-load"]["verdict"] == "warm"     # untrusted load: fail closed
    assert by_id["loaded"]["load_per_core"] == 2.0


def test_heartbeat_peers_gate_receiving_shed_work():
    plan = tg.thermal_guard_plan([
        node("hot", 95.0),
        node("peer-ok", 45.0, workers=2, peer_status="healthy"),
        node("peer-down", 40.0, workers=2, peer_status="down"),
        node("peer-degraded", 42.0, workers=2, peer_status="degraded"),
        node("peer-warm", 80.0, workers=2, peer_status="healthy"),
    ], max_workers=8)
    # Only a cool, healthy peer may receive shed work, coolest first.
    assert [r["node_id"] for r in plan["receivers"]] == ["peer-ok"]
    assert plan["receivers"][0]["headroom_workers"] == 6
    by_id = {n["node_id"]: n for n in plan["nodes"]}
    assert by_id["peer-down"]["can_receive"] is False
    assert by_id["peer-ok"]["can_receive"] is True


def test_duplicate_and_malformed_nodes_raise():
    with pytest.raises(ValueError):
        tg.thermal_guard_plan([node("a", 50.0), node("a", 60.0)])
    with pytest.raises(ValueError):
        tg.thermal_guard_plan([{"temp_c": 50.0}])
    with pytest.raises(ValueError):
        tg.thermal_guard_plan([node("", 50.0)])
    with pytest.raises(ValueError):
        tg.thermal_guard_plan([node("a", 50.0)] * (tg.MAX_NODES + 1))
    with pytest.raises(ValueError):
        tg.thermal_guard_plan("not-a-list")


def test_empty_plan_is_cool_and_executes_nothing():
    plan = tg.thermal_guard_plan([])
    assert plan["verdict"] == "cool" and plan["action"] == "keep"
    assert plan["shed_order"] == [] and plan["recommended_workers"] == 0


def test_compose_resources_autoscaler_and_heartbeat():
    facts = {"cpu": {"logical": 8}, "memory": {"total_mb": 16384}}
    sizing = {"min_workers": 1, "max_workers": 4}
    local = tg.node_from_resources(facts, sizing, node_id="rig",
                                   temp_c=88.0, load1=4.0, current_workers=4)
    assert local["cpu_logical"] == 8 and local["max_workers"] == 4
    # Caller readings win; absent readings stay unknown (fail closed).
    bare = tg.node_from_resources(facts, sizing, node_id="rig")
    assert bare["temp_c"] is None
    caps = tg.caps_from_autoscaler({"autoscaler": {"min_workers": 1,
                                                   "max_workers": 8}})
    assert caps == {"min_workers": 1, "max_workers": 8}
    # A live decision's tighter ram/quota caps bound the ceiling too.
    caps = tg.caps_from_autoscaler({"max_workers": 8, "ram_cap": 3,
                                    "quota_cap": 5, "min_workers": 1})
    assert caps["max_workers"] == 3
    peer = tg.peer_node("peer", "healthy",
                        {"temp_c": 44.0, "load1": 1.0, "current_workers": 2})
    assert peer["peer_status"] == "healthy" and peer["temp_c"] == 44.0
    plan = tg.thermal_guard_plan([local, peer], **caps)
    assert plan["shed_order"] == ["rig"]
    assert [r["node_id"] for r in plan["receivers"]] == ["peer"]


def test_probe_local_temps_reads_sysfs_millidegrees(tmp_path):
    zone = tmp_path / "thermal_zone0"
    zone.mkdir()
    (zone / "temp").write_text("62500\n")
    (zone / "type").write_text("x86_pkg_temp\n")
    bad = tmp_path / "thermal_zone1"
    bad.mkdir()
    (bad / "temp").write_text("not-a-number\n")
    readings = tg.probe_local_temps(root=str(tmp_path))
    assert readings == [{"zone": "thermal_zone0", "temp_c": 62.5}]
    assert tg.probe_local_temps(root=str(tmp_path / "missing")) == []


def test_cap_only_nodes_plan_from_caps():
    # No current count supplied (the composition helpers' default):
    # recommend the verdict's cap, unlike an untrustworthy count.
    plan = tg.thermal_guard_plan([
        {"node_id": "cool", "temp_c": 40.0},
        {"node_id": "warm", "temp_c": 80.0},
        {"node_id": "hot", "temp_c": 95.0},
    ], max_workers=8, min_workers=1)
    by_id = {n["node_id"]: n for n in plan["nodes"]}
    assert by_id["cool"]["recommended_workers"] == 8
    assert by_id["warm"]["recommended_workers"] == 4
    assert by_id["hot"]["recommended_workers"] == 0
    assert plan["shed_order"] == ["hot", "warm"]
    # Generator input is accepted and consumed once.
    plan = tg.thermal_guard_plan(iter([node("a", 40.0)]))
    assert plan["nodes"][0]["node_id"] == "a"


def test_local_reading_prefers_caller_then_probe():
    probed = tg.local_reading(
        temp_probe=lambda: [{"zone": "z0", "temp_c": 70.0},
                            {"zone": "z1", "temp_c": 82.0}],
        load_reader=lambda: 3.0)
    assert probed == {"temp_c": 82.0, "load1": 3.0}  # hottest zone wins
    caller = tg.local_reading(temp_c=50.0, load1=1.0,
                              temp_probe=lambda: [{"zone": "z", "temp_c": 99.0}],
                              load_reader=lambda: 9.0)
    assert caller == {"temp_c": 50.0, "load1": 1.0}
    none = tg.local_reading(temp_probe=lambda: [], load_reader=lambda: None)
    assert none == {"temp_c": None, "load1": None}
    assert math.isfinite(tg.DEFAULT_HOT_C)
