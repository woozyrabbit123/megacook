"""Topology-aware placement planner: locality scoring, unknown-topology
deprioritisation, and private-jobs-stay-local, all offline/advisory."""
import json
import math

import pytest

from megacook.topology_aware_flow import main, plan_placement


def node(node_id, *, local=False, numa=(0, 1), gpu_numa=0, vram=24576,
         models=("llama-8b",), ram_available=64000, cpu_logical=32):
    """A node in resources.detect()-shaped form plus topology/models."""
    entry = {
        "id": node_id,
        "local": local,
        "cpu": {"logical": cpu_logical, "physical": 16, "model": "Test CPU"},
        "memory": {"total_mb": 128000, "available_mb": ram_available,
                   "effective_total_mb": 128000},
        "gpu": {"vendor": "nvidia", "name": "Test GPU", "count": 1,
                "vram_mb": vram, "vram_source": "dedicated",
                "devices": [{"vendor": "nvidia", "name": "Test GPU",
                             "vram_mb": vram, "vram_source": "dedicated",
                             "numa_node": gpu_numa}]},
        "models": list(models) if models is not None else None,
    }
    if numa is not None:
        entry["topology"] = {"numa_nodes": list(numa)}
    if models is None:
        del entry["models"]
    return entry


JOB = {"id": "job-1", "model": "llama-8b", "origin_node": "rig-a",
       "preferred_numa": 0, "gpu_required": True, "vram_mb": 8000}


def by_id(plan):
    return {c["node_id"]: c for c in plan["candidates"]}


# --- co-location / locality scoring -------------------------------------

def test_model_and_data_colocated_local_numa_wins():
    plan = plan_placement(JOB, [
        node("rig-b", gpu_numa=0),                    # remote, model resident
        node("rig-a", local=True, gpu_numa=0),        # origin + model + NUMA 0
    ])
    assert plan["advisory_only"] is True
    assert plan["executes_nothing"] is True
    assert plan["verdict"] == "placed"
    assert plan["chosen_node_id"] == "rig-a"
    chosen = by_id(plan)["rig-a"]
    assert chosen["locality"] == "local_node"
    assert chosen["score_breakdown"]["model_colocated"] > 0
    assert chosen["score_breakdown"]["same_node_as_origin"] > 0
    assert chosen["score_breakdown"]["gpu_numa_local"] > 0
    assert chosen["recommended_numa_node"] == 0
    assert plan["ranking"][0] == "rig-a"


def test_cross_node_penalty_applied_and_remote_can_still_win_on_model():
    # Origin node lacks the model and its GPU is on the wrong NUMA node;
    # the remote node has the model on the right NUMA node.
    plan = plan_placement(JOB, [
        node("rig-a", local=True, gpu_numa=1, models=("other",)),
        node("rig-b", gpu_numa=0, models=("llama-8b",)),
    ])
    cands = by_id(plan)
    assert cands["rig-b"]["score_breakdown"]["cross_node_penalty"] < 0
    assert cands["rig-b"]["locality"] == "cross_node"
    assert cands["rig-a"]["score_breakdown"]["gpu_numa_remote"] < 0
    assert cands["rig-a"]["score_breakdown"]["model_cold_load"] < 0
    assert plan["chosen_node_id"] == "rig-b"


def test_cross_numa_gpu_penalised_vs_same_numa():
    job = dict(JOB, origin_node=None)
    plan = plan_placement(job, [
        node("wrong-numa", gpu_numa=1),
        node("right-numa", gpu_numa=0),
    ])
    cands = by_id(plan)
    assert cands["right-numa"]["score"] > cands["wrong-numa"]["score"]
    assert plan["chosen_node_id"] == "right-numa"
    assert "cross_numa_gpu" in cands["wrong-numa"]["flags"]


def test_single_numa_node_is_inherently_local():
    job = {"id": "j", "model": "llama-8b", "gpu_required": True,
           "vram_mb": 8000}  # no preferred NUMA known
    plan = plan_placement(job, [node("solo", numa=(0,), gpu_numa=0)])
    cand = by_id(plan)["solo"]
    assert cand["topology_known"] is True
    assert cand["score_breakdown"]["gpu_numa_local"] > 0
    assert cand["recommended_numa_node"] == 0


def test_recommended_pinning_when_job_numa_unknown():
    job = {"id": "j", "model": "llama-8b", "gpu_required": True,
           "vram_mb": 8000}
    plan = plan_placement(job, [node("rig", gpu_numa=1)])
    cand = by_id(plan)["rig"]
    # No locality bonus is assumed, but the planner says where to pin.
    assert cand["score_breakdown"]["gpu_numa_local"] == 0
    assert cand["recommended_numa_node"] == 1
    assert "job_numa_unknown" in cand["flags"]


def test_model_resident_on_matching_numa_scores_extra():
    rich = node("rich")
    rich["models"] = [{"name": "llama-8b", "numa_node": 0}]
    plain = node("plain")  # model resident, NUMA of the copy unknown
    plan = plan_placement(dict(JOB, origin_node=None), [plain, rich])
    cands = by_id(plan)
    assert cands["rich"]["score"] > cands["plain"]["score"]
    assert "model_numa_unknown" in cands["plain"]["flags"]
    assert plan["chosen_node_id"] == "rich"


# --- unknown topology: flagged, deprioritised, never assumed local ------

def test_unknown_topology_flagged_and_below_known_cross_node():
    job = dict(JOB)  # origin rig-a
    unknown = node("rig-a", local=True, numa=None, gpu_numa=None)
    known_remote = node("rig-b", gpu_numa=0)
    plan = plan_placement(job, [unknown, known_remote])
    cands = by_id(plan)
    assert cands["rig-a"]["topology_known"] is False
    assert "unknown_topology" in cands["rig-a"]["flags"]
    assert cands["rig-a"]["score_breakdown"]["unknown_topology_penalty"] < 0
    # Even though rig-a is the origin/local node, unknown topology must
    # not be treated as local NUMA affinity: no NUMA bonus, and it ranks
    # below the known-topology remote node all else being equal-ish.
    assert cands["rig-a"]["score_breakdown"]["gpu_numa_local"] == 0
    assert cands["rig-a"]["numa_locality"] == "unknown"
    assert plan["ranking"].index("rig-b") < plan["ranking"].index("rig-a")
    assert any("unknown topology" in w for w in plan["warnings"])


def test_unknown_topology_never_reported_as_local_numa():
    job = {"id": "j", "model": "llama-8b"}
    plan = plan_placement(job, [node("mystery", numa=None, gpu_numa=None)])
    cand = by_id(plan)["mystery"]
    assert cand["numa_locality"] == "unknown"
    assert cand["recommended_numa_node"] is None


def test_invalid_topology_shapes_are_unknown_not_crashes():
    for bad in ("two", [], {"numa_nodes": "many"}, {"numa_nodes": []},
                {"numa_nodes": [0, 0]}, {"numa_nodes": [-1]},
                {"numa_nodes": [True]}, 42):
        entry = node("rig")
        entry["topology"] = bad
        plan = plan_placement({"id": "j"}, [entry])
        cand = by_id(plan)["rig"]
        assert cand["topology_known"] is False, bad
        assert "unknown_topology" in cand["flags"], bad


def test_numa_count_shape_accepted_but_gpu_affinity_still_needed():
    entry = node("rig", gpu_numa=None)
    entry["topology"] = {"numa_nodes": 2}
    plan = plan_placement(JOB, [entry])
    cand = by_id(plan)["rig"]
    assert cand["topology_known"] is True
    assert cand["numa_nodes"] == [0, 1]
    # GPU affinity unknown: no NUMA bonus assumed.
    assert cand["score_breakdown"]["gpu_numa_local"] == 0
    assert "gpu_numa_unknown" in cand["flags"]


def test_gpu_numa_outside_declared_topology_is_unknown():
    plan = plan_placement(JOB, [node("rig", numa=(0, 1), gpu_numa=7)])
    cand = by_id(plan)["rig"]
    assert cand["score_breakdown"]["gpu_numa_local"] == 0
    assert "gpu_numa_unknown" in cand["flags"]


# --- private jobs: local node only ---------------------------------------

def test_private_job_only_local_node_eligible():
    job = dict(JOB, private=True)
    plan = plan_placement(job, [
        node("rig-b", gpu_numa=0),                 # better score, remote
        node("rig-a", local=True, gpu_numa=1, models=("other",)),
    ])
    cands = by_id(plan)
    assert cands["rig-b"]["eligible"] is False
    assert "private_job_remote_node" in cands["rig-b"]["ineligible_reasons"]
    assert plan["chosen_node_id"] == "rig-a"


def test_private_job_with_no_local_node_is_blocked_not_placed_remote():
    job = dict(JOB, private=True)
    plan = plan_placement(job, [node("rig-b"), node("rig-c")])
    assert plan["chosen_node_id"] is None
    assert plan["verdict"] == "blocked_private_no_local_node"
    assert plan["ranking"] == []


def test_private_job_local_node_via_local_node_id_param():
    job = dict(JOB, private=True)
    plan = plan_placement(job, [node("rig-a"), node("rig-b")],
                          local_node_id="rig-a")
    assert plan["chosen_node_id"] == "rig-a"
    assert by_id(plan)["rig-b"]["eligible"] is False


def test_ambiguous_private_flag_fails_closed():
    for job in (dict(JOB, private="yes"), dict(JOB, private=1),
                dict(JOB, trust="private"), dict(JOB, privacy="private")):
        plan = plan_placement(job, [node("rig-b")])
        assert plan["job"]["private"] is True, job
        assert plan["chosen_node_id"] is None, job


def test_ambiguous_local_flag_is_never_assumed_local():
    entry = node("rig-b")
    entry["local"] = "yes"  # truthy but not a boolean claim
    plan = plan_placement(dict(JOB, private=True), [entry])
    cand = by_id(plan)["rig-b"]
    assert cand["is_local"] is False
    assert "invalid_local_flag" in cand["flags"]
    assert plan["chosen_node_id"] is None


def test_multiple_local_claims_block_private_placement():
    plan = plan_placement(dict(JOB, private=True), [
        node("rig-a", local=True), node("rig-b", local=True)])
    assert plan["chosen_node_id"] is None
    assert plan["verdict"] == "blocked_private_ambiguous_local_node"
    assert any("local" in w for w in plan["warnings"])


def test_private_local_node_with_unknown_topology_still_local_but_flagged():
    # Privacy is about the node, not NUMA: a known-local node stays
    # eligible, but its topology is still flagged unknown, never local.
    plan = plan_placement(dict(JOB, private=True), [
        node("rig-a", local=True, numa=None, gpu_numa=None),
        node("rig-b"),
    ])
    assert plan["chosen_node_id"] == "rig-a"
    cand = by_id(plan)["rig-a"]
    assert "unknown_topology" in cand["flags"]
    assert cand["numa_locality"] == "unknown"


# --- hard eligibility: GPU / RAM / CPU fit --------------------------------

def test_gpu_required_but_vram_too_small_or_unknown_is_ineligible():
    small = node("small", vram=4000)
    unknown = node("unknown", vram=None)
    unknown["gpu"]["devices"][0]["vram_mb"] = None
    plan = plan_placement(JOB, [small, unknown, node("fits")])
    cands = by_id(plan)
    assert cands["small"]["eligible"] is False
    assert "insufficient_vram" in cands["small"]["ineligible_reasons"]
    assert cands["unknown"]["eligible"] is False
    assert "unknown_vram" in cands["unknown"]["ineligible_reasons"]
    assert plan["chosen_node_id"] == "fits"


def test_no_gpu_node_ineligible_when_gpu_required():
    cpu_only = node("cpu-only")
    cpu_only["gpu"] = {"vendor": None, "name": None, "count": 0,
                       "vram_mb": None, "vram_source": None}
    plan = plan_placement(JOB, [cpu_only])
    assert plan["chosen_node_id"] is None
    assert plan["verdict"] == "no_eligible_node"
    assert "no_gpu" in by_id(plan)["cpu-only"]["ineligible_reasons"]


def test_ram_and_cpu_requirements_enforced_when_known():
    job = {"id": "j", "ram_mb": 32000, "cpu_logical": 16}
    plan = plan_placement(job, [
        node("tiny", ram_available=8000, cpu_logical=4),
        node("roomy", ram_available=64000, cpu_logical=32),
    ])
    cands = by_id(plan)
    assert cands["tiny"]["eligible"] is False
    assert "insufficient_ram" in cands["tiny"]["ineligible_reasons"]
    assert "insufficient_cpu" in cands["tiny"]["ineligible_reasons"]
    assert plan["chosen_node_id"] == "roomy"


def test_unknown_models_flagged_not_assumed_resident():
    plan = plan_placement(dict(JOB, origin_node=None),
                          [node("known"), node("unknown", models=None)])
    cands = by_id(plan)
    assert cands["unknown"]["score_breakdown"]["model_colocated"] == 0
    assert "unknown_models" in cands["unknown"]["flags"]
    assert plan["chosen_node_id"] == "known"


# --- validation / determinism / hostile inputs ----------------------------

def test_deterministic_tie_break_by_node_id():
    job = {"id": "j", "model": "llama-8b"}
    plan = plan_placement(job, [node("zeta"), node("alpha")])
    assert plan["ranking"] == ["alpha", "zeta"]
    assert plan["chosen_node_id"] == "alpha"


def test_duplicate_node_ids_flagged():
    plan = plan_placement({"id": "j"}, [node("rig"), node("rig")])
    assert all("duplicate_node_id" in c["flags"] for c in plan["candidates"])


def test_bad_job_figures_raise():
    for job in ({"vram_mb": math.inf}, {"vram_mb": -1}, {"ram_mb": True},
                {"preferred_numa": -1}, {"preferred_numa": 1.5},
                {"preferred_numa": True}, {"cpu_logical": 0}):
        with pytest.raises(ValueError):
            plan_placement(job, [node("rig")])


def test_bad_node_shapes_raise_or_flag_never_crash():
    with pytest.raises(ValueError):
        plan_placement({"id": "j"}, "not-a-list")
    with pytest.raises(ValueError):
        plan_placement({"id": "j"}, ["not-a-dict"])
    with pytest.raises(ValueError):
        plan_placement("not-a-dict", [node("rig")])
    weird = {"id": "weird", "cpu": "many", "memory": [1],
             "gpu": {"devices": "lots"}, "models": "llama-8b",
             "topology": {"numa_nodes": [0]}}
    plan = plan_placement({"id": "j", "model": "llama-8b"}, [weird])
    cand = by_id(plan)["weird"]
    assert cand["topology_known"] is True
    assert cand["score_breakdown"]["model_colocated"] == 0


def test_empty_nodes_and_no_model_job():
    plan = plan_placement({"id": "j"}, [])
    assert plan["verdict"] == "no_eligible_node"
    assert plan["chosen_node_id"] is None
    plan = plan_placement({"id": "j"}, [node("rig")])
    assert plan["chosen_node_id"] == "rig"
    assert by_id(plan)["rig"]["score_breakdown"]["model_colocated"] == 0


def test_result_is_json_serialisable_and_inputs_not_mutated():
    nodes = [node("rig-a", local=True), node("rig-b", numa=None, gpu_numa=None)]
    snapshot = json.dumps(nodes, sort_keys=True)
    job = dict(JOB, private=True)
    plan = plan_placement(job, nodes)
    json.dumps(plan)
    assert json.dumps(nodes, sort_keys=True) == snapshot
    assert job == dict(JOB, private=True)


# --- CLI -------------------------------------------------------------------

def test_cli_json(capsys):
    nodes = [node("rig-a", local=True), node("rig-b")]
    rc = main(["--nodes-json", json.dumps(nodes),
               "--job-json", json.dumps(JOB), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["chosen_node_id"] == "rig-a"
    assert out["advisory_only"] is True


def test_cli_flags_and_private_block_exit_code(capsys):
    nodes = [node("rig-b")]
    rc = main(["--nodes-json", json.dumps(nodes), "--model", "llama-8b",
               "--private", "--gpu-required", "--vram-mb", "8000",
               "--origin-node", "rig-a", "--preferred-numa", "0", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 3
    assert out["verdict"] == "blocked_private_no_local_node"


def test_cli_bad_json_is_error_exit_2(capsys):
    rc = main(["--nodes-json", "{nope", "--json"])
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_cli_human_output(capsys):
    rc = main(["--nodes-json", json.dumps([node("rig-a", local=True)]),
               "--job-json", json.dumps(JOB)])
    text = capsys.readouterr().out
    assert rc == 0
    assert "rig-a" in text
    assert "advisory" in text


def test_best_gpu_prefers_fitting_gpu_on_preferred_numa():
    entry = node("rig", gpu_numa=1, vram=49152)
    entry["gpu"]["devices"].append(
        {"vendor": "nvidia", "name": "Small GPU", "vram_mb": 16384,
         "vram_source": "dedicated", "numa_node": 0})
    entry["gpu"]["count"] = 2
    plan = plan_placement(JOB, [entry])  # needs 8000 MiB, prefers NUMA 0
    cand = by_id(plan)["rig"]
    assert cand["gpu_numa_node"] == 0
    assert cand["best_gpu_vram_mb"] == 16384
    assert cand["score_breakdown"]["gpu_numa_local"] > 0


def test_duplicate_local_entries_block_private():
    plan = plan_placement(dict(JOB, private=True), [
        node("rig-a", local=True), node("rig-a", local=True)])
    assert plan["chosen_node_id"] is None
    assert plan["verdict"] == "blocked_private_ambiguous_local_node"
