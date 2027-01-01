"""CPU topology/affinity planner: pin local workers without SMT/NUMA fights."""
import copy
import json

import pytest

from megacook.cpu_affinity_flow import (
    CpuAffinityError,
    plan_cpu_affinity,
    topology_from_lscpu,
    topology_from_resources,
    workers_from_local_models,
    workers_from_target,
)

NOW = 1_700_000_000.0


def topology(numa_nodes=2, cores_per_numa=4, smt=2, sockets_per_numa=1):
    """Linux-style enumeration: first thread of every core, then siblings."""
    physical = []
    for node in range(numa_nodes):
        for i in range(cores_per_numa):
            socket = node * sockets_per_numa + (i % sockets_per_numa)
            physical.append((node, socket, i))
    cpus = []
    for thread in range(smt):
        for idx, (node, socket, core) in enumerate(physical):
            cpus.append({"id": thread * len(physical) + idx, "core": core,
                         "socket": socket, "numa_node": node, "online": True})
    return {"platform": "linux", "logical": len(cpus),
            "physical": len(physical), "cpus": cpus}


def worker(wid, threads=1, **kw):
    return {"id": wid, "kind": "worker", "threads": threads, **kw}


def leased(wid, cpus, until=NOW + 600, **kw):
    return worker(wid, state="leased", current_cpus=cpus,
                  lease={"lease_id": f"lease-{wid}", "node": "rig-1",
                         "lease_until_ts": until}, **kw)


def by_id(rows):
    return {r["worker_id"]: r for r in rows}


# --- happy path -------------------------------------------------------------

def test_pins_workers_to_distinct_physical_cores_not_smt_siblings():
    plan = plan_cpu_affinity(topology(), [worker("a"), worker("b")], now=NOW)
    got = by_id(plan["assignments"])
    assert plan["verdict"] == "ok"
    # Reserved system+router take NUMA0 cores 0,1 (cpus 0,1); workers get the
    # next physical cores' first threads -- never a sibling (cpu 8..15).
    assert got["a"]["cpus"] == [2]
    assert got["b"]["cpus"] == [3]
    assert got["a"]["sibling_cpus"] == [10]
    assert got["a"]["cpulist"] == "2"
    assert got["a"]["numa_nodes"] == [0]
    assert plan["reserved"]["system"]["cpus"] == [0]
    assert plan["reserved"]["router"]["cpus"] == [1]
    assert plan["reserved"]["system"]["sibling_cpus"] == [8]


def test_multi_thread_model_gets_whole_cores_on_one_numa_node():
    plan = plan_cpu_affinity(
        topology(), [{"id": "llama", "kind": "local_model", "threads": 4,
                      "model": "llama3.1:8b"}], now=NOW)
    (row,) = plan["assignments"]
    # NUMA0 has only 2 cores left after reserve, so the model lands whole on
    # NUMA1 rather than straddling nodes.
    assert row["numa_nodes"] == [1]
    assert row["cpus"] == [4, 5, 6, 7]
    assert row["cpulist"] == "4-7"
    assert row["cross_numa"] is False and row["smt_shared"] is False


def test_larger_workers_pack_first():
    plan = plan_cpu_affinity(topology(cores_per_numa=3),
                             [worker("small"), worker("big", 3)], now=NOW)
    assert [r["worker_id"] for r in plan["assignments"]] == ["big", "small"]
    assert by_id(plan["assignments"])["big"]["numa_nodes"] == [1]


def test_preferred_numa_honoured_and_strict_numa_defers():
    plan = plan_cpu_affinity(topology(), [worker("a", numa_node=1)], now=NOW)
    assert plan["assignments"][0]["numa_nodes"] == [1]
    assert plan["assignments"][0]["preference_met"] is True

    plan = plan_cpu_affinity(
        topology(cores_per_numa=2),
        [worker("a", 2, numa_node=0, strict_numa=True)], now=NOW)
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "preferred_numa_unavailable"
    assert plan["verdict"] == "oversubscribed"


def test_cross_numa_only_when_explicitly_allowed():
    topo = topology(cores_per_numa=3)  # 1 free core on NUMA0, 3 on NUMA1
    plan = plan_cpu_affinity(topo, [worker("big", 4)], now=NOW)
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "cross_numa_required"

    plan = plan_cpu_affinity(topo, [worker("big", 4)], now=NOW,
                             allow_cross_numa=True)
    (row,) = plan["assignments"]
    assert row["numa_nodes"] == [0, 1] and row["cross_numa"] is True
    assert {"worker_id": "big", "reason": "cross_numa"} in plan["warnings"]


def test_smt_sibling_sharing_refused_by_default_allowed_on_request():
    topo = topology(numa_nodes=1, cores_per_numa=3)  # 1 free physical core
    plan = plan_cpu_affinity(topo, [worker("a"), worker("b")], now=NOW)
    assert [r["worker_id"] for r in plan["assignments"]] == ["a"]
    assert plan["deferred"][0]["reason"] == "smt_sibling_contention"
    assert plan["verdict"] == "oversubscribed"

    plan = plan_cpu_affinity(topo, [worker("a"), worker("b")], now=NOW,
                             allow_smt_sharing=True)
    got = by_id(plan["assignments"])
    assert got["b"]["cpus"] == [5]  # sibling of a's core (cpu 2)
    assert got["b"]["smt_shared"] is True
    assert got["a"]["sibling_cpus"] == []  # no longer held idle
    assert {"worker_id": "b", "reason": "smt_shared"} in plan["warnings"]


def test_reserve_can_be_zero_and_shortfall_is_reported():
    plan = plan_cpu_affinity(topology(numa_nodes=1, cores_per_numa=2),
                             [worker("a")], now=NOW,
                             reserve_system_cores=0, reserve_router_cores=0)
    assert plan["assignments"][0]["cpus"] == [0]
    assert plan["reserved"]["system"]["cpus"] == []

    plan = plan_cpu_affinity(topology(numa_nodes=1, cores_per_numa=1),
                             [worker("a")], now=NOW)
    assert plan["reserved"]["shortfall"] == 1
    assert plan["assignments"] == []
    assert plan["verdict"] == "oversubscribed"


def test_offline_cpus_are_never_assigned():
    topo = topology(numa_nodes=1, cores_per_numa=4)
    for cpu in topo["cpus"]:
        if cpu["id"] in (2, 6):  # core 2 fully offline
            cpu["online"] = False
    plan = plan_cpu_affinity(topo, [worker("a"), worker("b")], now=NOW)
    assert by_id(plan["assignments"])["a"]["cpus"] == [3]
    assert plan["deferred"][0]["worker_id"] == "b"
    assert plan["summary"]["offline_cpus"] == 2


def test_summary_counts_and_oversubscription_ratio():
    plan = plan_cpu_affinity(topology(), [worker("a", 8)], now=NOW)
    s = plan["summary"]
    assert (s["logical_cpus"], s["physical_cores"], s["numa_nodes"],
            s["sockets"]) == (16, 8, 2, 2)
    assert s["usable_physical_cores"] == 6
    assert s["demand_physical_cores"] == 8
    assert s["oversubscription_ratio"] == round(8 / 6, 4)
    assert plan["verdict"] == "oversubscribed"
    assert {n["numa_node"]: n["free_physical_cores"]
            for n in plan["numa"]} == {0: 2, 1: 4}


# --- live leases: never re-pin ---------------------------------------------

def test_live_worker_is_pinned_and_its_core_and_sibling_avoided():
    plan = plan_cpu_affinity(topology(), [leased("live", [2]), worker("new")],
                             now=NOW)
    (pinned,) = plan["pinned"]
    assert pinned["worker_id"] == "live" and pinned["cpus"] == [2]
    assert plan["assignments"][0]["cpus"] == [3]  # not 2, not sibling 10
    assert plan["violations"] == []


def test_expired_lease_is_replannable():
    plan = plan_cpu_affinity(
        topology(), [leased("old", [7], until=NOW - 1)], now=NOW)
    assert plan["pinned"] == []
    assert plan["assignments"][0]["cpus"] == [2]


def test_live_violations_reported_but_worker_not_moved():
    plan = plan_cpu_affinity(
        topology(),
        [leased("a", [0, 4]),          # reserved core + cross-NUMA span
         leased("b", [8]),             # SMT sibling of a's core 0
         leased("c", [8])],            # same cpu as b
        now=NOW)
    reasons = {(v["worker_id"], v["reason"]) for v in plan["violations"]}
    assert ("a", "reserved_core_overlap") in reasons
    assert ("a", "cross_numa_span") in reasons
    assert ("b", "smt_sibling_sharing") in reasons
    assert ("c", "shared_cpu") in reasons
    assert by_id(plan["pinned"])["a"]["cpus"] == [0, 4]


def test_live_worker_with_unknown_affinity_blocks_new_pinning():
    row = leased("live", [])
    plan = plan_cpu_affinity(topology(), [row, worker("new")], now=NOW)
    assert plan["verdict"] == "live_affinity_unknown"
    assert plan["assignments"] == [] and plan["reserved"]["system"]["cpus"] == []
    assert plan["deferred"][0]["reason"] == "live_affinity_unknown"
    assert plan["pinned"][0]["cpus"] == []


def test_live_worker_on_unknown_cpu_blocks_new_pinning():
    plan = plan_cpu_affinity(topology(), [leased("live", [99]), worker("n")],
                             now=NOW)
    assert plan["verdict"] == "live_affinity_unknown"
    assert {"worker_id": "live", "reason": "unknown_cpu"} in plan["violations"]
    assert plan["assignments"] == []


def test_now_required_to_prove_lease_liveness():
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topology(), [leased("live", [2])])


def test_kill_switch_plans_no_new_assignments():
    plan = plan_cpu_affinity(topology(), [leased("live", [2]), worker("new")],
                             now=NOW, kill_switch_active=True)
    assert plan["verdict"] == "kill_switch_active"
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "kill_switch_active"
    assert plan["pinned"][0]["cpus"] == [2]


def test_terminal_workers_skipped():
    plan = plan_cpu_affinity(topology(), [worker("a", state="done"),
                                          worker("b", state="failed")], now=NOW)
    assert [r["reason"] for r in plan["skipped"]] == ["terminal_done",
                                                      "terminal_failed"]


# --- unknown topology fails closed ------------------------------------------

@pytest.mark.parametrize("topo", [
    None, {}, {"platform": "linux"},
    {"platform": "linux", "cpus": []},
    {"platform": "linux", "logical": 16, "physical": 8},  # counts only
    {"platform": "darwin", "cpus": topology()["cpus"]},   # Linux only
    {"cpus": topology()["cpus"]},                          # platform unknown
])
def test_unknown_topology_gives_no_pinning_advice(topo):
    plan = plan_cpu_affinity(topo, [worker("a")], now=NOW)
    assert plan["verdict"] == "unknown_topology"
    assert plan["assignments"] == []
    assert plan["reserved"]["system"]["cpus"] == []
    assert plan["deferred"][0]["reason"] == "unknown_topology"


def test_missing_numa_or_core_field_is_unknown_not_guessed():
    topo = topology()
    topo["cpus"][3]["numa_node"] = None
    plan = plan_cpu_affinity(topo, [worker("a")], now=NOW)
    assert plan["verdict"] == "unknown_topology"
    assert "numa_node" in plan["topology"]["unknown_reason"]


def test_resources_facts_alone_cannot_pin():
    facts = {"platform": "Linux", "cpu": {"logical": 16, "physical": 8,
                                          "model": "x"}}
    plan = plan_cpu_affinity(topology_from_resources(facts), [worker("a")],
                             now=NOW)
    assert plan["verdict"] == "unknown_topology"
    assert plan["assignments"] == []


# --- adapters ----------------------------------------------------------------

def test_topology_from_lscpu_string_and_int_forms():
    data = {"cpus": [
        {"cpu": "0", "core": "0", "socket": "0", "node": "0", "online": "yes"},
        {"cpu": "1", "core": "1", "socket": "0", "node": "0", "online": "yes"},
        {"cpu": 2, "core": 0, "socket": 0, "node": 0, "online": True},
        {"cpu": 3, "core": 1, "socket": 0, "node": 0, "online": False},
    ]}
    plan = plan_cpu_affinity(topology_from_lscpu(data), [worker("a")], now=NOW,
                             reserve_system_cores=1, reserve_router_cores=0)
    assert plan["assignments"][0]["cpus"] == [1]
    assert plan["summary"]["physical_cores"] == 2


def test_workers_from_local_models_and_target():
    section = {"enabled": True, "max_concurrency": 1, "endpoints": [
        {"url": "http://127.0.0.1:11434/v1", "models": ["llama3.1:8b"],
         "provider": "local"},
        {"url": "http://127.0.0.1:8080/v1", "models": ["qwen2.5:3b"],
         "provider": "local-2"}]}
    rows = workers_from_local_models(section, threads_per_model=2)
    assert [r["id"] for r in rows] == ["local", "local-2"]
    assert all(r["kind"] == "local_model" and r["threads"] == 2 for r in rows)
    assert workers_from_local_models({"enabled": False, "endpoints": []},
                                     threads_per_model=2) == []
    with pytest.raises(CpuAffinityError):
        workers_from_local_models(
            {"enabled": True, "endpoints": [
                {"models": ["big-cloud"], "provider": "local"}]},
            threads_per_model=1)

    assert [r["id"] for r in workers_from_target({"target_workers": 3})] == \
        ["worker-1", "worker-2", "worker-3"]
    assert len(workers_from_target(2, threads_per_worker=2)) == 2


# --- strict validation --------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda t, w: t["cpus"].append(dict(t["cpus"][0])),          # duplicate cpu
    lambda t, w: t["cpus"][0].update(id=True),                  # bool id
    lambda t, w: t["cpus"][0].update(id="0"),                   # string id
    lambda t, w: t["cpus"][0].update(extra=1),                  # unknown key
    lambda t, w: t.update(logical=99),                          # count mismatch
    lambda t, w: t["cpus"][8].update(numa_node=1),              # sibling split
    lambda t, w: w.append(worker("a")),                         # duplicate id
    lambda t, w: w[0].update(threads=0),
    lambda t, w: w[0].update(threads=1.5),
    lambda t, w: w[0].update(kind="gpu"),
    lambda t, w: w[0].update(state="running"),
    lambda t, w: w[0].update(current_cpus=[2]),                 # pending+cpus
    lambda t, w: w[0].update(bogus=1),
    lambda t, w: w[0].update(model="x-cloud", kind="local_model"),
])
def test_malformed_input_raises(mutate):
    topo, workers = topology(), [worker("a")]
    mutate(topo, workers)
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topo, workers, now=NOW)


@pytest.mark.parametrize("kwargs", [
    {"reserve_system_cores": -1}, {"reserve_router_cores": True},
    {"allow_smt_sharing": "yes"}, {"kill_switch_active": 1},
    {"now": float("nan")}, {"now": "now"},
])
def test_malformed_options_raise(kwargs):
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topology(), [worker("a")], **{"now": NOW, **kwargs})


def test_lease_shape_validated():
    row = leased("live", [2])
    row["lease"]["lease_until_ts"] = float("inf")
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topology(), [row], now=NOW)
    row = worker("a", state="leased", current_cpus=[2])  # no lease record
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topology(), [row], now=NOW)


def test_bounds_enforced():
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topology(), [worker(f"w{i}") for i in range(1001)],
                          now=NOW)
    topo = topology()
    topo["cpus"] = topo["cpus"] * 300
    with pytest.raises(CpuAffinityError):
        plan_cpu_affinity(topo, [], now=NOW)


# --- determinism / purity -----------------------------------------------------

def test_deterministic_json_and_input_not_mutated():
    topo, workers = topology(), [worker("b", 2), worker("a"), leased("l", [4])]
    snapshot = copy.deepcopy((topo, workers))
    one = plan_cpu_affinity(topo, workers, now=NOW)
    shuffled = copy.deepcopy(topo)
    shuffled["cpus"] = list(reversed(shuffled["cpus"]))
    two = plan_cpu_affinity(shuffled, copy.deepcopy(workers), now=NOW)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    json.dumps(one, allow_nan=False)
    assert (topo, workers) == snapshot


def test_socket_preference_and_lscpu_dash_node():
    topo = topology(numa_nodes=1, cores_per_numa=4, sockets_per_numa=2)
    plan = plan_cpu_affinity(topo, [worker("a", socket=1)], now=NOW)
    assert plan["assignments"][0]["sockets"] == [1]
    data = {"cpus": [{"cpu": "0", "core": "0", "socket": "0", "node": "-",
                      "online": "yes"}]}
    plan = plan_cpu_affinity(topology_from_lscpu(data), [worker("a")], now=NOW)
    assert plan["verdict"] == "unknown_topology"
