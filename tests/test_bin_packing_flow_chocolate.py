"""bin_packing_flow: multidimensional placement, FFD vs best-fit, fail-closed."""
import io
import json
import subprocess
import sys

import pytest

from megacook.bin_packing_flow import (
    MAX_INPUT_BYTES, BinPackingError, main, pack,
)


def node(node_id, cpu=4, ram_mb=4096, vram_mb=0, **extra):
    return {"id": node_id, "cpu": cpu, "ram_mb": ram_mb,
            "vram_mb": vram_mb, **extra}


def job(job_id, cpu=1, ram_mb=512, vram_mb=0, **extra):
    return {"id": job_id, "cpu": cpu, "ram_mb": ram_mb,
            "vram_mb": vram_mb, **extra}


def placed(report, strategy="first_fit_decreasing"):
    return {row["job_id"]: row["node_id"]
            for row in report["strategies"][strategy]["placements"]}


# ------------------------------------------------------------- core packing

def test_first_fit_decreasing_orders_largest_first():
    report = pack({"nodes": [node("a", cpu=4), node("b", cpu=4)],
                   "jobs": [job("small", cpu=1), job("big", cpu=3),
                            job("mid", cpu=2)]})
    assert report["job_order"] == ["big", "mid", "small"]
    assert placed(report) == {"big": "a", "mid": "b", "small": "a"}
    assert report["summary"]["placed"] == 3
    assert report["unplaceable"] == []


def test_best_fit_can_beat_first_fit_and_is_recommended():
    # FFD fills the big node first and strands the last job; best-fit
    # tucks the first job into the small node and places everything.
    report = pack({
        "nodes": [node("big", cpu=10, ram_mb=10240),
                  node("small", cpu=6, ram_mb=6144)],
        "jobs": [job("j1", cpu=6, ram_mb=6144), job("j2", cpu=5, ram_mb=5120),
                 job("j3", cpu=5, ram_mb=5120)],
    })
    assert report["strategies"]["first_fit_decreasing"]["placed_count"] == 2
    assert report["strategies"]["best_fit"]["placed_count"] == 3
    assert placed(report, "best_fit") == {"j1": "small", "j2": "big",
                                          "j3": "big"}
    assert report["comparison"]["recommended"] == "best_fit"
    assert report["placements"] == report["strategies"]["best_fit"]["placements"]


def test_multidimensional_fit_needs_every_dimension():
    report = pack({
        "nodes": [node("cpu-rich", cpu=16, ram_mb=1024, vram_mb=0),
                  node("gpu", cpu=2, ram_mb=8192, vram_mb=8192)],
        "jobs": [job("model", cpu=2, ram_mb=4096, vram_mb=4096)],
    })
    assert placed(report) == {"model": "gpu"}


def test_fractional_cpu_demands_sum_exactly():
    report = pack({"nodes": [node("a", cpu=1)],
                   "jobs": [job("x", cpu=0.1), job("y", cpu=0.2),
                            job("z", cpu=0.7)]})
    assert report["summary"]["placed"] == 3
    dims = report["strategies"]["first_fit_decreasing"]["dimensions"]
    assert dims["cpu"]["free"] == 0


def test_waste_and_fragmentation_per_dimension():
    report = pack({
        "nodes": [node("a", cpu=4, ram_mb=4096), node("b", cpu=4, ram_mb=4096)],
        "jobs": [job("j", cpu=4, ram_mb=1024)],
    })
    dims = report["strategies"]["first_fit_decreasing"]["dimensions"]
    assert dims["cpu"]["capacity"] == 8
    assert dims["cpu"]["used"] == 4
    assert dims["cpu"]["waste"] == 4
    assert dims["cpu"]["waste_ratio"] == 0.5
    # All free CPU is one block on b: no fragmentation, none stranded on a.
    assert dims["cpu"]["largest_free_block"] == 4
    assert dims["cpu"]["fragmentation"] == 0.0
    assert dims["cpu"]["waste_on_used_nodes"] == 0
    assert dims["cpu"]["free_on_unused_nodes"] == 4
    # Free RAM is split 3072/4096 across both nodes.
    assert dims["ram_mb"]["fragmentation"] == pytest.approx(1 - 4096 / 7168, abs=1e-6)
    assert dims["ram_mb"]["waste_on_used_nodes"] == 3072


def test_unplaceable_names_binding_dimension_and_shortfall():
    report = pack({
        "nodes": [node("a", cpu=8, ram_mb=2048, vram_mb=1024)],
        "jobs": [job("hog", cpu=2, ram_mb=4096, vram_mb=512)],
    })
    (row,) = report["unplaceable"]
    assert row["binding_dimension"] == "ram_mb"
    assert row["reason"] == "exceeds_every_node_capacity"
    assert row["closest_node"] == "a"
    assert row["shortfall"] == 2048
    assert row["max_free_any_node"]["ram_mb"] == 2048


def test_unplaceable_when_fragmented_not_oversized():
    report = pack({
        "nodes": [node("a", cpu=4), node("b", cpu=4)],
        "jobs": [job("j1", cpu=3), job("j2", cpu=3), job("j3", cpu=2)],
    })
    (row,) = report["strategies"]["first_fit_decreasing"]["unplaceable"]
    assert row["job_id"] == "j3"
    assert row["binding_dimension"] == "cpu"
    assert row["reason"] == "fragmented_or_full"
    assert row["shortfall"] == 1


def test_no_nodes_at_all():
    report = pack({"nodes": [], "jobs": [job("j", cpu=2)]})
    (row,) = report["unplaceable"]
    assert row["reason"] == "no_eligible_node"
    assert report["summary"]["placed"] == 0


def test_empty_plan_is_valid_and_deterministic():
    report = pack({"nodes": [], "jobs": []})
    assert report["ok"] is True
    assert report["now"] is None
    assert report["comparison"]["recommended"] == "first_fit_decreasing"


# ---------------------------------------------- resources / queue / heartbeat

def test_resources_facts_shape_is_capacity():
    facts = {"cpu": {"logical": 8, "physical": 4},
             "memory": {"total_mb": 16384, "effective_total_mb": 8192},
             "gpu": {"vram_mb": 6144}}
    report = pack({"nodes": [{"id": "rig", "local": True,
                              "resources": facts}],
                   "jobs": [job("j", cpu=8, ram_mb=8192, vram_mb=6144)]})
    assert placed(report) == {"j": "rig"}
    assert report["nodes"][0]["capacity"] == {
        "cpu": 8, "ram_mb": 8192, "vram_mb": 6144}


def test_remote_queue_meta_demand_and_status_rows():
    report = pack({
        "nodes": [node("laptop", cpu=4), node("oracle", cpu=2)],
        "jobs": [
            {"id": "j-1", "state": "pending", "model": "auto",
             "meta": {"cpu": 2, "ram_mb": 1024, "vram_mb": 0}},
            {"id": "j-2", "state": "done", "cpu": 1, "ram_mb": 1,
             "vram_mb": 0},
        ],
    })
    assert placed(report) == {"j-1": "laptop"}
    assert report["excluded_jobs"] == [{"id": "j-2",
                                        "reasons": ["state_done"]}]


def test_heartbeat_peer_down_degraded_unknown_excluded_healthy_ok():
    report = pack({
        "nodes": [node("down-node", peer_status="down"),
                  node("sick", peer_status="degraded"),
                  node("mystery", peer_status="unknown"),
                  node("fine", peer_status="healthy")],
        "jobs": [job("j", cpu=4)],
    })
    assert placed(report) == {"j": "fine"}
    reasons = {row["id"]: row["reasons"] for row in report["excluded_nodes"]}
    assert reasons == {"down-node": ["peer_down"], "sick": ["peer_degraded"],
                       "mystery": ["peer_unknown"]}


def test_heartbeat_last_ts_classified_with_thresholds():
    now = 1_000_000.0
    report = pack({
        "now": now,
        "heartbeat": {"interval_seconds": 15, "miss_threshold": 3,
                      "down_threshold": 6},
        "nodes": [node("fresh", heartbeat={"last_ts": now - 10}),
                  node("stale", heartbeat={"last_ts": now - 100})],
        "jobs": [job("j", cpu=4)],
    })
    assert placed(report) == {"j": "fresh"}
    assert report["excluded_nodes"] == [{"id": "stale",
                                         "reasons": ["peer_down"]}]


def test_peers_list_composes_and_unknown_peer_warns():
    report = pack({
        "nodes": [node("a"), node("b")],
        "peers": [{"node_id": "a", "status": "down"},
                  {"node_id": "ghost", "status": "healthy"}],
        "jobs": [job("j", cpu=4)],
    })
    assert placed(report) == {"j": "b"}
    assert any("ghost" in warning for warning in report["warnings"])


def test_local_node_exempt_from_peer_gate_but_flagged():
    report = pack({
        "nodes": [node("self", local=True, peer_status="down")],
        "jobs": [job("secret", cpu=2, private=True)],
    })
    assert placed(report) == {"secret": "self"}
    assert any("local" in warning for warning in report["warnings"])


# --------------------------------------------------------- private / unknown

def test_private_job_only_on_local_node():
    report = pack({
        "nodes": [node("remote", cpu=16), node("self", cpu=2, local=True)],
        "jobs": [job("secret", cpu=2, private=True),
                 job("public", cpu=8)],
    })
    assert placed(report)["secret"] == "self"
    assert placed(report)["public"] == "remote"


def test_private_job_unplaceable_without_local_node():
    report = pack({"nodes": [node("remote", cpu=16)],
                   "jobs": [job("secret", cpu=1, local_only=True)]})
    (row,) = report["unplaceable"]
    assert row["binding_dimension"] == "local"
    assert row["reason"] == "no_local_node"


def test_private_flag_in_meta_counts():
    report = pack({
        "nodes": [node("remote", cpu=16)],
        "jobs": [{"id": "j", "cpu": 1, "ram_mb": 1, "vram_mb": 0,
                  "meta": {"private": True}}],
    })
    assert report["summary"]["placed"] == 0


def test_unknown_capacity_node_excluded_and_flagged():
    report = pack({
        "nodes": [{"id": "mystery", "cpu": 8, "ram_mb": 8192,
                   "vram_mb": None},
                  node("known", cpu=2)],
        "jobs": [job("j", cpu=2)],
    })
    assert placed(report) == {"j": "known"}
    assert report["excluded_nodes"] == [
        {"id": "mystery", "reasons": ["unknown_capacity:vram_mb"]}]


def test_unknown_demand_job_excluded_and_flagged():
    report = pack({
        "nodes": [node("a")],
        "jobs": [{"id": "j", "cpu": 1, "ram_mb": 512}, job("k")],
    })
    assert placed(report) == {"k": "a"}
    assert report["excluded_jobs"] == [
        {"id": "j", "reasons": ["unknown_demand:vram_mb"]}]


def test_explicit_zero_vram_is_known_not_unknown():
    report = pack({"nodes": [node("a", vram_mb=0)],
                   "jobs": [job("j", vram_mb=0)]})
    assert report["summary"]["placed"] == 1
    assert report["excluded_nodes"] == []


# ------------------------------------------------------------------- leases

def test_live_lease_pinned_and_counts_against_capacity():
    now = 1_000_000.0
    report = pack({
        "now": now,
        "nodes": [node("a", cpu=4), node("b", cpu=4)],
        "jobs": [
            job("running", cpu=3, state="leased", lease_node="a",
                lease_until_ts=now + 60),
            job("waiting", cpu=2),
        ],
    })
    assert report["pinned"][0]["job_id"] == "running"
    assert report["pinned"][0]["counted_against_capacity"] is True
    # Only 1 CPU free on a, so waiting must go to b in both strategies.
    assert placed(report) == {"waiting": "b"}
    assert placed(report, "best_fit") == {"waiting": "b"}


def test_expired_lease_requeues_as_pending():
    now = 1_000_000.0
    report = pack({
        "now": now,
        "nodes": [node("a", cpu=4)],
        "jobs": [job("stale", cpu=4, state="leased", lease_node="a",
                     lease_until_ts=now - 1)],
    })
    assert report["pinned"] == []
    assert placed(report) == {"stale": "a"}
    assert any("expired" in warning for warning in report["warnings"])


def test_lease_without_expiry_assumed_live():
    report = pack({
        "nodes": [node("a", cpu=4)],
        "jobs": [job("running", cpu=4, state="leased", lease_node="a"),
                 job("waiting", cpu=1)],
    })
    assert report["pinned"][0]["flags"] == [
        "lease_expiry_unknown_assumed_live"]
    assert report["summary"]["placed"] == 0


def test_remote_queue_active_rows_pin_capacity():
    now = 1_000_000.0
    report = pack({
        "now": now,
        "nodes": [node("a", cpu=4)],
        "jobs": [job("running", cpu=3, state="leased"),
                 job("waiting", cpu=2)],
        "active": [{"job_id": "running", "node": "a",
                    "lease_until": "1970-01-12T13:46:40Z"}],
    })
    # 1_000_000 is exactly 1970-01-12T13:46:40Z: expiry == now is expired,
    # so the lease requeues and running (3 CPU) wins the node over waiting.
    assert report["pinned"] == []
    assert placed(report) == {"running": "a"}
    assert [row["job_id"] for row in report["unplaceable"]] == ["waiting"]


def test_active_row_with_live_iso_expiry_pins():
    report = pack({
        "now": 1_000_000.0,
        "nodes": [node("a", cpu=4)],
        "jobs": [job("running", cpu=3, state="leased"),
                 job("waiting", cpu=2)],
        "active": [{"job_id": "running", "node": "a",
                    "lease_until": "1970-01-12T14:46:40Z"}],
    })
    assert report["pinned"][0]["node_id"] == "a"
    assert report["summary"]["placed"] == 0


def test_lease_for_unlisted_job_still_pins_its_demand():
    report = pack({
        "nodes": [node("a", cpu=4)],
        "jobs": [job("waiting", cpu=2)],
        "leases": [{"job_id": "ghost-job", "node": "a", "cpu": 3,
                    "ram_mb": 512, "vram_mb": 0}],
    })
    assert report["pinned"][0]["job_id"] == "ghost-job"
    assert report["summary"]["placed"] == 0


def test_pinned_overcommit_blocks_new_work_and_warns():
    report = pack({
        "nodes": [node("a", cpu=2)],
        "jobs": [job("running", cpu=4, state="leased", lease_node="a"),
                 job("tiny", cpu=0, ram_mb=0)],
    })
    node_row = report["strategies"]["first_fit_decreasing"]["nodes"][0]
    assert node_row["overcommitted"] == ["cpu"]
    assert node_row["free"]["cpu"] == -2
    assert report["summary"]["placed"] == 0
    assert any("overcommitted" in warning for warning in report["warnings"])


def test_private_pinned_on_remote_flagged_not_moved():
    report = pack({
        "nodes": [node("remote", cpu=4)],
        "jobs": [job("secret", cpu=1, private=True, state="leased",
                     lease_node="remote")],
    })
    assert "privacy_violation_pinned_on_remote_node" in \
        report["pinned"][0]["flags"]


def test_pinned_on_unknown_node_flagged_uncounted():
    report = pack({
        "nodes": [node("a", cpu=4)],
        "jobs": [job("running", cpu=4, state="leased", lease_node="ghost"),
                 job("waiting", cpu=4)],
    })
    assert "pinned_unknown_node" in report["pinned"][0]["flags"]
    assert report["pinned"][0]["counted_against_capacity"] is False
    assert placed(report) == {"waiting": "a"}


# --------------------------------------------------------------- validation

@pytest.mark.parametrize("payload", [
    None, [], "x", {},
    {"nodes": []},
    {"jobs": []},
    {"nodes": {}, "jobs": []},
    {"nodes": [], "jobs": [], "surprise": 1},
    {"nodes": [node("a"), node("a")], "jobs": []},
    {"nodes": [], "jobs": [job("j"), job("j")]},
    {"nodes": [{"cpu": 1, "ram_mb": 1, "vram_mb": 0}], "jobs": []},
    {"nodes": [node("bad id!")], "jobs": []},
    {"nodes": [node("a", cpu=True)], "jobs": []},
    {"nodes": [node("a", cpu="4")], "jobs": []},
    {"nodes": [node("a", cpu=-1)], "jobs": []},
    {"nodes": [node("a", cpu=float("nan"))], "jobs": []},
    {"nodes": [node("a", ram_mb=float("inf"))], "jobs": []},
    {"nodes": [node("a", cpu=10 ** 9)], "jobs": []},
    {"nodes": [node("a")], "jobs": [job("j", cpu=False)]},
    {"nodes": [node("a")], "jobs": [job("j", ram_mb=-5)]},
    {"nodes": [node("a", local="yes")], "jobs": []},
    {"nodes": [node("a", local=True, is_local=False)], "jobs": []},
    {"nodes": [node("a")], "jobs": [job("j", private=1)]},
    {"nodes": [node("a")], "jobs": [job("j", state="running")]},
    {"nodes": [node("a", cpu=4, capacity={"cpu": 8})], "jobs": []},
    {"nodes": [node("a")], "jobs": [job("j", lease_until_ts="soon")]},
    {"nodes": [node("a")], "jobs": [], "now": float("nan")},
    {"nodes": [node("a")], "jobs": [], "now": True},
    {"nodes": [node(f"n{i}") for i in range(300)], "jobs": []},
    {"nodes": [], "jobs": [job(f"j{i}") for i in range(5000)]},
])
def test_invalid_payloads_fail_closed(payload):
    with pytest.raises(BinPackingError):
        pack(payload)


def test_conflicting_lease_rows_fail():
    with pytest.raises(BinPackingError):
        pack({"nodes": [node("a"), node("b")],
              "jobs": [job("j", state="leased", lease_node="a")],
              "leases": [{"job_id": "j", "node": "b"}]})


# ---------------------------------------------------------------------- CLI

def run_cli(text, *args):
    out, err = io.StringIO(), io.StringIO()
    code = main(list(args), stdin=io.StringIO(text), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_json_round_trip():
    payload = {"nodes": [node("a")], "jobs": [job("j")]}
    code, out, err = run_cli(json.dumps(payload), "--json")
    assert code == 0 and err == ""
    report = json.loads(out)
    assert report["placements"][0]["node_id"] == "a"


def test_cli_human_summary():
    code, out, _ = run_cli(json.dumps({"nodes": [node("a")],
                                       "jobs": [job("j")]}))
    assert code == 0
    assert "j -> a" in out


@pytest.mark.parametrize("text", [
    "", "not json", "[]", '{"nodes": [], "jobs": [], "jobs": []}',
    '{"nodes": [{"id": "a", "cpu": NaN, "ram_mb": 1, "vram_mb": 0}],'
    ' "jobs": []}',
    '{"nodes": [{"id": "a", "cpu": Infinity, "ram_mb": 1, "vram_mb": 0}],'
    ' "jobs": []}',
    '{"nodes": [{"id": "a", "cpu": true, "ram_mb": 1, "vram_mb": 0}],'
    ' "jobs": []}',
    "x" * (MAX_INPUT_BYTES + 1),
])
def test_cli_bad_input_exits_2(text):
    code, out, err = run_cli(text, "--json")
    assert code == 2
    assert out == ""
    assert "bin_packing_flow:" in err


def test_cli_module_entrypoint():
    payload = json.dumps({"nodes": [node("a")], "jobs": [job("j")]})
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.bin_packing_flow", "--json"],
        input=payload, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["summary"]["placed"] == 1
    bad = subprocess.run(
        [sys.executable, "-m", "megacook.bin_packing_flow", "--json"],
        input="{", capture_output=True, text=True, timeout=30)
    assert bad.returncode == 2

def test_future_peer_timestamp_does_not_pin_healthy():
    now = 1_000_000.0
    report = pack({
        "now": now,
        "nodes": [node("from-future", heartbeat={"last_ts": now + 10 ** 6}),
                  node("fine", peer_status="healthy")],
        "jobs": [job("j", cpu=4)],
    })
    assert placed(report) == {"j": "fine"}
    assert report["excluded_nodes"] == [
        {"id": "from-future", "reasons": ["peer_unknown"]}]


def test_worst_peer_signal_wins():
    report = pack({
        "nodes": [node("a", peer_status="healthy"),
                  node("b", peer_status="healthy")],
        "peers": [{"node_id": "a", "status": "down"}],
        "jobs": [job("j", cpu=4)],
    })
    assert placed(report) == {"j": "b"}


def test_huge_int_and_now_conflict_fail():
    with pytest.raises(BinPackingError):
        pack({"nodes": [node("a", cpu=10 ** 100)], "jobs": []})
    with pytest.raises(BinPackingError):
        pack({"nodes": [], "jobs": [], "now": 1, "now_ts": 2})
