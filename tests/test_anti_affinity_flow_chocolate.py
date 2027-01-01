"""Anti-affinity placement: spread, worst-case loss, minimal moves."""

import io
import itertools
import json
import random

import pytest

from megacook.anti_affinity_flow import (
    AntiAffinityError,
    main,
    plan_anti_affinity,
)

NOW = 1_700_000_000


def node(nid, domain="d-" + "x", status="healthy", free=True, capacity=None):
    entry = {"node_id": nid, "peer_status": status, "proven_free": free}
    if domain is not None:
        entry["failure_domain"] = domain
    if capacity is not None:
        entry["capacity"] = capacity
    return entry


def replica(rid, at=None, group="workers", lease="none"):
    entry = {"id": rid, "group": group, "lease_status": lease}
    if at is not None:
        entry["node"] = at
    return entry


def codes(report, key="violations"):
    return [v["code"] for v in report[key]]


def test_spreads_replicas_and_reports_worst_single_failure():
    payload = {
        "nodes": [node("a", "house"), node("b", "shed"), node("c", "cloud")],
        "replicas": [replica("w1", "a"), replica("w2", "a"),
                     replica("w3", "a")],
    }
    report = plan_anti_affinity(payload)
    assert report["current"]["max_lost_per_node_failure"]["count"] == 3
    assert report["current"]["max_lost_per_domain_failure"]["count"] == 3
    assert report["current"]["min_survivors_per_domain_failure"] == 0
    assert "node_over_limit" in codes(report)
    assert "domain_over_limit" in codes(report)
    # One stays, two move: provably minimal.
    assert report["minimal_moves"] == 2
    assert report["minimal_moves_proven"] is True
    assert report["projected"]["max_lost_per_node_failure"]["count"] == 1
    assert report["projected"]["max_lost_per_domain_failure"]["count"] == 1
    assert report["projected"]["min_survivors_per_domain_failure"] == 2
    assert report["projected_violations"] == []
    assert report["fully_fixable"] is True
    targets = {p["to_node_id"] for p in report["placements"]}
    assert targets == {"a", "b", "c"}


def test_already_spread_needs_no_moves():
    payload = {
        "nodes": [node("a", "house"), node("b", "shed")],
        "replicas": [replica("w1", "a"), replica("w2", "b")],
    }
    report = plan_anti_affinity(payload)
    assert report["moves"] == []
    assert report["violations"] == []
    assert [p["kind"] for p in report["placements"]] == ["stay", "stay"]


def test_unknown_domain_is_one_worst_case_domain_and_flagged():
    payload = {
        "nodes": [node("a", None), node("b", None), node("c", "cloud")],
        "replicas": [replica("w1", "a"), replica("w2", "b")],
    }
    report = plan_anti_affinity(payload)
    assert report["unknown_domain_node_ids"] == ["a", "b"]
    assert report["current"]["replicas_on_unknown_domain"] == 2
    worst = report["current"]["max_lost_per_domain_failure"]
    assert worst == {"count": 2, "domain_ids": [None], "unknown_domain": True}
    assert "unknown_domain" in codes(report)
    assert "domain_over_limit" in codes(report)
    # a/b cannot both hold the group: one replica must move to c.
    assert report["minimal_moves"] == 1
    assert {m["to_node_id"] for m in report["moves"]} == {"c"}
    assert report["projected"]["max_lost_per_domain_failure"]["count"] == 1


def test_unknown_domain_only_nodes_cannot_fake_spread():
    payload = {
        "nodes": [node("a", None), node("b", None)],
        "replicas": [replica("w1", "a"), replica("w2", "b")],
    }
    report = plan_anti_affinity(payload)
    assert report["counts"]["placed_replicas"] == 1
    assert len(report["unplaced_replica_ids"]) == 1
    assert report["fully_fixable"] is False
    assert "domain_over_limit" in codes(report, "projected_violations")


def test_live_and_unknown_leases_never_move_but_expired_do():
    payload = {
        "now_ts": NOW,
        "nodes": [node("a", "house", status="down", free=False),
                  node("b", "shed"), node("c", "cloud"), node("d", "loft")],
        "replicas": [
            replica("live1", "a", lease="live"),
            replica("unk1", "a", lease="unknown"),
            replica("exp1", "a", lease="expired"),
            {"id": "exp2", "group": "workers", "node": "a",
             "lease_until_ts": NOW - 5},
        ],
    }
    report = plan_anti_affinity(payload)
    moved = {m["replica_id"] for m in report["moves"]}
    assert moved == {"exp1", "exp2"}
    assert report["blocked_fixed_replica_ids"] == ["live1", "unk1"]
    projected = {p["replica_id"]: p["node_id"]
                 for p in report["projected_placement"]}
    assert projected["live1"] == "a" and projected["unk1"] == "a"
    assert report["fully_fixable"] is False  # fixed pair still violates


def test_lease_without_now_is_unknown_and_immovable():
    payload = {
        "nodes": [node("a", "house"), node("b", "shed")],
        "replicas": [replica("w1", "a"), replica("w2", "a")],
        "leases": [{"job_id": "w2", "node": "a", "worker_id": "wk-1",
                    "lease_until": "2099-01-01T00:00:00Z", "attempt": 1}],
    }
    report = plan_anti_affinity(payload)
    assert {m["replica_id"] for m in report["moves"]} == {"w1"}
    classes = {p["replica_id"]: p["lease_class"]
               for p in report["projected_placement"]}
    assert classes["w2"] == "unknown"


def test_remote_queue_lease_shape_live_then_expired():
    base = {
        "nodes": [node("a", "house"), node("b", "shed")],
        "replicas": [replica("job-1", "a"), replica("job-2", "a")],
        "leases": [
            {"job_id": "job-1", "node": "a", "worker_id": "wk-1",
             "lease_id": "l-abc", "lease_until_ts": NOW + 60, "attempt": 1},
            {"job_id": "job-2", "node": "a", "worker_id": "wk-2",
             "lease_id": "l-def", "lease_until_ts": NOW - 60, "attempt": 2},
        ],
    }
    report = plan_anti_affinity({**base, "now_ts": NOW})
    assert {m["replica_id"] for m in report["moves"]} == {"job-2"}
    # Worker/lease ids from the queue shape are never echoed.
    assert "wk-1" not in json.dumps(report)
    assert "l-abc" not in json.dumps(report)


def test_only_proven_free_healthy_nodes_are_targets():
    payload = {
        "nodes": [node("a", "house"),
                  node("b", "shed", free=False),
                  node("c", "cloud", status="degraded"),
                  node("d", "loft", status="down"),
                  {"node_id": "e", "failure_domain": "attic",
                   "peer_status": "healthy"}],  # proven_free missing
        "replicas": [replica("w1", "a"), replica("w2", "a")],
    }
    report = plan_anti_affinity(payload)
    assert report["eligible_node_ids"] == ["a"]
    assert report["counts"]["placed_replicas"] == 1
    assert len(report["unplaced_replica_ids"]) == 1
    assert report["moves"] == []


def test_capacity_and_fixed_occupancy_force_moves():
    payload = {
        "nodes": [node("a", "house", capacity=1), node("b", "shed"),
                  node("c", "cloud")],
        "replicas": [replica("w1", "a", group="g1"),
                     replica("w2", "a", group="g2"),
                     replica("w3", "a", group="g3", lease="live")],
    }
    report = plan_anti_affinity(payload)
    assert "capacity_exceeded" in codes(report)
    # Live w3 keeps a's only slot; both movable replicas must leave.
    assert {m["replica_id"] for m in report["moves"]} == {"w1", "w2"}
    assert report["projected_violations"] == []


def test_fixed_replica_consumes_domain_budget():
    payload = {
        "nodes": [node("a", "house"), node("b", "house"), node("c", "shed")],
        "replicas": [replica("w1", "a", lease="live"),
                     replica("w2", "b")],
    }
    report = plan_anti_affinity(payload)
    assert report["moves"] == [{"replica_id": "w2", "group_id": "workers",
                                "from_node_id": "b", "to_node_id": "c"}]


def test_max_per_domain_two_spreads_across_nodes_not_domains():
    payload = {
        "max_per_node": 1, "max_per_domain": 2,
        "nodes": [node("a", "house"), node("b", "house"), node("c", "house")],
        "replicas": [replica("w1", "a"), replica("w2", "a"),
                     replica("w3", "a")],
    }
    report = plan_anti_affinity(payload)
    assert report["counts"]["placed_replicas"] == 2
    assert report["minimal_moves"] == 1
    assert report["projected"]["max_lost_per_domain_failure"]["count"] == 3
    assert report["projected"]["per_group"][0][
        "max_lost_per_domain_failure"] == 3


def test_new_replica_placement_is_not_a_move():
    payload = {
        "nodes": [node("a", "house"), node("b", "shed")],
        "replicas": [replica("w1", "a"), replica("w2")],
    }
    report = plan_anti_affinity(payload)
    assert report["moves"] == []
    assert report["counts"]["new_placements"] == 1
    new = [p for p in report["placements"] if p["kind"] == "new"]
    assert new[0]["to_node_id"] == "b" and new[0]["from_node_id"] is None


def test_unknown_current_node_is_violation_and_moves():
    payload = {
        "nodes": [node("a", "house")],
        "replicas": [replica("w1", "ghost")],
    }
    report = plan_anti_affinity(payload)
    assert "unknown_node" in codes(report)
    assert report["moves"][0]["to_node_id"] == "a"
    assert report["projected_violations"] == []


def test_per_group_worst_loss():
    payload = {
        "nodes": [node("a", "house"), node("b", "shed")],
        "replicas": [replica("w1", "a", group="g1"),
                     replica("w2", "a", group="g1"),
                     replica("x1", "b", group="g2")],
    }
    report = plan_anti_affinity(payload)
    per_group = {g["group_id"]: g for g in report["current"]["per_group"]}
    assert per_group["g1"]["max_lost_per_node_failure"] == 2
    assert per_group["g2"]["max_lost_per_domain_failure"] == 1


def test_deterministic_under_input_reordering():
    payload = {
        "nodes": [node("c", "cloud"), node("a", "house"), node("b", "shed")],
        "replicas": [replica("w3", "a"), replica("w1", "a"),
                     replica("w2", "a")],
    }
    shuffled = {"nodes": list(reversed(payload["nodes"])),
                "replicas": list(reversed(payload["replicas"]))}
    assert plan_anti_affinity(payload) == plan_anti_affinity(shuffled)


def test_empty_and_no_nodes():
    report = plan_anti_affinity({"nodes": [], "replicas": []})
    assert report["counts"]["replicas"] == 0
    assert report["current"]["max_lost_per_domain_failure"]["count"] == 0
    report = plan_anti_affinity({"nodes": [],
                                 "replicas": [replica("w1", "a")]})
    assert report["unplaced_replica_ids"] == ["w1"]


def _brute_optimum(payload):
    """Max placed, max existing placed, min moves (test oracle)."""
    nodes = {n["node_id"]: n for n in payload["nodes"]}
    eligible = [nid for nid, n in nodes.items()
                if n.get("proven_free") is True
                and n.get("peer_status") in ("healthy", "local")]
    max_node = payload.get("max_per_node", 1)
    max_domain = payload.get("max_per_domain", 1)
    fixed = [r for r in payload["replicas"]
             if r.get("lease_status") in ("live", "unknown")]
    movable = [r for r in payload["replicas"] if r not in fixed]

    def domain(nid):
        return nodes[nid].get("failure_domain") if nid in nodes else None

    fixed_gn, fixed_gd, fixed_load = {}, {}, {}
    for r in fixed:
        if r.get("node") is None:
            continue
        fixed_gn[(r["group"], r["node"])] = \
            fixed_gn.get((r["group"], r["node"]), 0) + 1
        fixed_gd[(r["group"], domain(r["node"]))] = \
            fixed_gd.get((r["group"], domain(r["node"])), 0) + 1
        fixed_load[r["node"]] = fixed_load.get(r["node"], 0) + 1
    best = None
    for choice in itertools.product([None] + eligible, repeat=len(movable)):
        gn, gd, load = dict(fixed_gn), dict(fixed_gd), dict(fixed_load)
        placed = moves = existing_placed = 0
        ok = True
        for r, target in zip(movable, choice):
            if target is None:
                continue
            placed += 1
            if r.get("node") is not None:
                existing_placed += 1
                if target != r["node"]:
                    moves += 1
            gn[(r["group"], target)] = gn.get((r["group"], target), 0) + 1
            gd[(r["group"], domain(target))] = \
                gd.get((r["group"], domain(target)), 0) + 1
            load[target] = load.get(target, 0) + 1
            cap = nodes[target].get("capacity")
            if gn[(r["group"], target)] > max(
                    max_node, fixed_gn.get((r["group"], target), 0)) \
                    or gd[(r["group"], domain(target))] > max(
                        max_domain,
                        fixed_gd.get((r["group"], domain(target)), 0)) \
                    or (cap is not None and load[target] > max(
                        cap, fixed_load.get(target, 0))):
                ok = False
                break
        if ok and (best is None
                   or (placed, existing_placed, -moves) > best):
            best = (placed, existing_placed, -moves)
    return best[0], -best[2]


def test_minimal_moves_match_brute_force_on_random_small_cases():
    rng = random.Random(20270101)
    for _ in range(250):
        nodes = []
        for i in range(rng.randint(1, 4)):
            entry = node(f"n{i}",
                         rng.choice([None, "d1", "d2", "d3"]),
                         status=rng.choice(["healthy", "healthy", "down",
                                            "degraded"]),
                         free=rng.random() < 0.8)
            if rng.random() < 0.4:
                entry["capacity"] = rng.randint(0, 3)
            nodes.append(entry)
        replicas = []
        for j in range(rng.randint(0, 6)):
            replicas.append(replica(
                f"r{j}",
                rng.choice([None] + [n["node_id"] for n in nodes] + ["ghost"]),
                group=rng.choice(["g1", "g2"]),
                lease=rng.choice(["none", "expired", "live", "unknown"])))
        payload = {"nodes": nodes, "replicas": replicas,
                   "max_per_node": rng.randint(1, 2),
                   "max_per_domain": rng.randint(1, 2)}
        report = plan_anti_affinity(payload)
        placed, moves = _brute_optimum(payload)
        assert report["counts"]["placed_replicas"] == placed, payload
        assert report["minimal_moves"] == moves, payload
        # No live/unknown replica ever appears in moves.
        fixed_ids = {r["id"] for r in replicas
                     if r["lease_status"] in ("live", "unknown")}
        assert not fixed_ids & {m["replica_id"] for m in report["moves"]}


# ------------------------------------------------------------------ CLI

def run_cli(text, argv=("--json",)):
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), stdin=io.StringIO(text), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_json_round_trip():
    payload = {"nodes": [node("a", "house")],
               "replicas": [replica("w1", "a")]}
    code, out, _ = run_cli(json.dumps(payload))
    assert code == 0
    assert json.loads(out)["ok"] is True


@pytest.mark.parametrize("text", [
    "not json",
    '{"nodes": [], "replicas": [], "max_per_node": NaN}',
    '{"nodes": [], "replicas": [], "max_per_node": Infinity}',
    '{"nodes": [], "nodes": [], "replicas": []}',  # duplicate key
    '{"nodes": [], "replicas": [], "prompt": "secret-text"}',
    '[]',
    '{"nodes": [], "replicas": [], "max_per_node": true}',
    '{"nodes": [], "replicas": [], "max_per_node": 1.0}',
    '{"nodes": [], "replicas": [], "now_ts": true}',
    '{"nodes": [{"node_id": "a\\nb"}], "replicas": []}',
    '{"nodes": [{"node_id": "a", "capacity": true}], "replicas": []}',
    '{"nodes": [{"node_id": "a", "proven_free": 1}], "replicas": []}',
    '{"nodes": [{"node_id": "a"}, {"node_id": "a"}], "replicas": []}',
    '{"nodes": [], "replicas": [{"id": "w"}, {"id": "w"}]}',
    '{"nodes": [], "replicas": [{"id": "w", "state": "done"}]}',
    '{"nodes": [], "replicas": [], "leases": [{"job_id": "ghost"}]}',
])
def test_cli_rejects_malformed_input_exit2_without_echo(text):
    code, out, _ = run_cli(text)
    assert code == 2
    body = json.loads(out)
    assert body["ok"] is False and body["error"] == "invalid_input"
    assert "secret-text" not in out


def test_cli_requires_json_flag_and_caps_input():
    code, _, err = run_cli("{}", argv=())
    assert code == 2 and "usage" in err
    code, _, _ = run_cli("{}", argv=("--json", "--extra"))
    assert code == 2
    code, out, _ = run_cli(" " * 300_000)
    assert code == 2 and json.loads(out)["ok"] is False


def test_caps_and_bool_counts_rejected_directly():
    with pytest.raises(AntiAffinityError):
        plan_anti_affinity({"nodes": [node(f"n{i}", f"d{i}")
                                      for i in range(33)],
                            "replicas": []})
    with pytest.raises(AntiAffinityError):
        plan_anti_affinity({"nodes": [], "replicas": [
            replica(f"r{i}") for i in range(65)]})
    with pytest.raises(AntiAffinityError):
        plan_anti_affinity({"nodes": [], "replicas": [],
                            "now_ts": float("nan")})
    with pytest.raises(AntiAffinityError):
        plan_anti_affinity({"nodes": [node("a", "house", capacity=-1)],
                            "replicas": []})
    with pytest.raises(AntiAffinityError):
        plan_anti_affinity("nope")


def test_module_is_local_only():
    import megacook.anti_affinity_flow as module
    source = open(module.__file__, encoding="utf-8").read()
    for banned in ("socket", "urllib", "subprocess", "requests", "open("):
        assert banned not in source


def test_fixed_replica_with_no_node_is_blocked_not_fixable():
    payload = {"nodes": [node("a", "house")],
               "replicas": [replica("w1", lease="live")]}
    report = plan_anti_affinity(payload)
    assert report["blocked_fixed_replica_ids"] == ["w1"]
    assert report["fully_fixable"] is False
    assert report["moves"] == []
