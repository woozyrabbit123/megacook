"""Offline workload-balance plan: queue + capacity + heartbeat peers.

Ids/counts only, mutates/dispatches nothing, never moves a live lease.
"""
import copy
import json
import os

import pytest

from megacook.workload_balance import build_plan, main

NOW = 1_800_000_000.0
SECRET = "sk-live-SECRETVALUE123"


def peer(node, cap, age=1.0, **kw):
    return {"node_id": node, "capacity": cap, "last_ts": NOW - age, **kw}


def queue(pending=(), leased=(), caps=None):
    jobs = [{"id": j, "state": "pending", "prompt": SECRET} for j in pending]
    jobs += [{"id": j, "state": "leased", "lease_node": n,
              "lease_until": "2027-02-01T00:00:00Z", "prompt": SECRET}
             for j, n in leased]  # lease_until after NOW
    return {"counts": {"pending": len(pending), "leased": len(leased)},
            "caps": caps or {}, "jobs": jobs,
            "active": [{"job_id": j, "node": n} for j, n in leased]}


def test_balances_pending_by_load_ratio_respecting_caps():
    # a: cap4, 2 leased -> ratio .5; b: cap2, 0 leased. Pending spread to
    # equalise ratio, never exceeding either cap.
    plan = build_plan(queue(pending=["p1", "p2", "p3", "p4"],
                            leased=[("l1", "a"), ("l2", "a")]),
                      [peer("a", 4), peer("b", 2)], now=NOW)
    got = [(x["job_id"], x["node"]) for x in plan["assignments"]]
    assert got == [("p1", "b"), ("p2", "a"), ("p3", "b"), ("p4", "a")]
    by = {p["node"]: p for p in plan["peers"]}
    assert by["a"]["leased"] == 2 and by["a"]["suggested"] == 2
    assert by["a"]["headroom"] == 0 and by["b"]["headroom"] == 0
    assert plan["summary"]["assigned"] == 4 and plan["summary"]["unassigned"] == 0


def test_live_leases_pinned_never_reassigned():
    plan = build_plan(queue(pending=["p1"], leased=[("l1", "down-node")]),
                      [peer("down-node", 4, age=10_000), peer("b", 4)], now=NOW)
    assert plan["pinned"] == [{"job_id": "l1", "node": "down-node"}]
    assert [x["job_id"] for x in plan["assignments"]] == ["p1"]
    assert plan["assignments"][0]["node"] == "b"


def test_only_healthy_peers_receive_work():
    peers = [peer("ok", 1), peer("stale", 9, age=100),      # degraded (interval 30, miss 3)
             peer("gone", 9, age=10_000),                    # down
             {"node_id": "never", "capacity": 9}]            # unknown: no ts
    plan = build_plan(queue(pending=["p1", "p2"]), peers, now=NOW)
    assert [x["node"] for x in plan["assignments"]] == ["ok"]
    assert plan["unassigned"] == [{"job_id": "p2", "reason": "at_capacity"}]
    health = {p["node"]: p["health"] for p in plan["peers"]}
    assert health == {"ok": "healthy", "stale": "degraded",
                      "gone": "down", "never": "unknown"}


def test_future_peer_timestamp_beyond_skew_is_not_healthy():
    plan = build_plan(queue(pending=["p1"]),
                      [peer("skewed", 4, age=-3600), peer("b", 4)], now=NOW)
    assert plan["assignments"][0]["node"] == "b"
    assert {p["node"]: p["health"] for p in plan["peers"]}["skewed"] == "down"


def test_queue_caps_and_global_cap_bound_suggestions():
    caps = {"max_active": 3, "per_node": {"a": 1}, "default_per_node": 5}
    plan = build_plan(queue(pending=["p1", "p2", "p3", "p4"],
                            leased=[("l1", "b")], caps=caps),
                      [peer("a", 9), peer("b", 9)], now=NOW)
    by = {p["node"]: p for p in plan["peers"]}
    assert by["a"]["capacity"] == 1          # per_node cap wins over peer cap
    assert by["b"]["capacity"] == 5          # default_per_node
    # global: 1 live lease + at most 2 suggestions = max_active 3
    assert plan["summary"]["assigned"] == 2
    assert {u["reason"] for u in plan["unassigned"]} == {"global_cap"}


def test_no_healthy_peer_reason_and_over_cap_peer():
    plan = build_plan(queue(pending=["p1"], leased=[("l1", "a"), ("l2", "a")]),
                      [peer("a", 1, age=10_000)], now=NOW)
    assert plan["unassigned"] == [{"job_id": "p1", "reason": "no_healthy_peer"}]
    assert plan["peers"][0]["over_cap"] is True
    assert plan["peers"][0]["headroom"] == 0


def test_corrupt_rows_counted_never_echoed_no_secrets():
    q = queue(pending=["p1"])
    q["jobs"] += [{"id": "bad id!", "state": "pending", "prompt": SECRET},
                  {"id": "p1", "state": "pending"},          # duplicate
                  {"id": "x1", "state": "weird"},
                  "not-a-row", {"state": "pending"},
                  {"id": "l9", "state": "leased", "lease_node": "a",
                   "lease_until": "garbage", "prompt": SECRET}]
    peers = [peer("a", 2), peer("a", 2),                     # duplicate node
             {"node_id": "bad node!", "capacity": 3, "last_ts": NOW},
             {"node_id": "boolcap", "capacity": True, "last_ts": NOW},
             {"node_id": "negcap", "capacity": -1, "last_ts": NOW},
             "junk", {"node_id": "tok", "capacity": 2, "last_ts": NOW,
                      "token": SECRET}]
    plan = build_plan(q, peers, now=NOW)
    blob = json.dumps(plan)
    assert SECRET not in blob and "bad id" not in blob and "bad node" not in blob
    assert plan["summary"]["corrupt_rows"] >= 6
    # unparseable lease expiry: fail safe, still pinned/live
    assert {"job_id": "l9", "node": "a"} in plan["pinned"]
    assert [x["job_id"] for x in plan["assignments"]] == ["p1"]


def test_expired_lease_is_not_live_and_not_pending():
    q = {"jobs": [{"id": "old", "state": "leased", "lease_node": "a",
                   "lease_until": "2020-01-01T00:00:00Z"},
                  {"id": "p1", "state": "pending"}], "caps": {}}
    plan = build_plan(q, [peer("a", 2)], now=NOW)
    assert plan["pinned"] == []
    assert plan["summary"]["expired_leases"] == 1
    assert plan["peers"][0]["leased"] == 0
    # expired job is the queue's to requeue, not ours to assign
    assert [x["job_id"] for x in plan["assignments"]] == ["p1"]


def test_raw_state_shape_and_resources_capacity_shape():
    raw = {"jobs": [{"id": "p1", "state": "pending", "prompt": SECRET},
                    {"id": "l1", "state": "leased",
                     "lease": {"node": "a", "lease_until_ts": NOW + 60}}]}
    peers = [{"node_id": "a", "last_ts": NOW,
              "resources": {"max_workers": 3}}]   # resources.plan() shape
    plan = build_plan(raw, peers, now=NOW)
    assert plan["peers"][0]["capacity"] == 3
    assert plan["pinned"] == [{"job_id": "l1", "node": "a"}]
    assert SECRET not in json.dumps(plan)


def test_inputs_not_mutated_and_deterministic():
    q, peers = queue(pending=["p2", "p1"], leased=[("l1", "a")]), \
        [peer("b", 2), peer("a", 2)]
    q0, p0 = copy.deepcopy(q), copy.deepcopy(peers)
    one, two = build_plan(q, peers, now=NOW), build_plan(q, peers, now=NOW)
    assert one == two and q == q0 and peers == p0
    assert [x["job_id"] for x in one["assignments"]] == ["p2", "p1"]  # FIFO order kept


def test_bad_top_level_inputs_fail_closed():
    for q, peers in [(None, []), ([], []), ({}, None), ({}, "x"),
                     ({"jobs": "x"}, []), ({"jobs": []}, [peer("a", 1)])]:
        plan = build_plan(q, peers, now=NOW)
        assert plan["assignments"] == []
    with pytest.raises(ValueError):
        build_plan({}, [], now=float("nan"))


def test_cli_json_files_and_text(tmp_path, capsys):
    qf, pf = tmp_path / "q.json", tmp_path / "p.json"
    qf.write_text(json.dumps(queue(pending=["p1"], leased=[("l1", "a")])))
    pf.write_text(json.dumps({"peers": [peer("a", 2), peer("b", 2)]}))
    rc = main(["--queue", str(qf), "--peers", str(pf), "--no-local",
               "--now", str(NOW), "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["summary"]["assigned"] == 1 and SECRET not in json.dumps(plan)
    rc = main(["--queue", str(qf), "--peers", str(pf), "--no-local",
               "--now", str(NOW)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "p1" in out and SECRET not in out


def test_cli_rejects_symlink_and_corrupt_json(tmp_path, capsys):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(queue(pending=["p1"])))
    link = tmp_path / "link.json"
    os.symlink(real, link)
    assert main(["--queue", str(link), "--no-local", "--now", str(NOW)]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text('{"jobs": [], "jobs": []}')          # duplicate keys
    assert main(["--queue", str(bad), "--no-local"]) == 2
    bad.write_text('{"x": NaN}')
    assert main(["--queue", str(bad), "--no-local"]) == 2
    assert SECRET not in capsys.readouterr().err


def test_cli_local_capacity_override(tmp_path, capsys):
    qf = tmp_path / "q.json"
    qf.write_text(json.dumps(queue(pending=["p1", "p2"])))
    rc = main(["--queue", str(qf), "--local-node", "rig", "--local-capacity", "1",
               "--now", str(NOW), "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["peers"][0]["node"] == "rig"
    assert plan["summary"] == {**plan["summary"], "assigned": 1, "unassigned": 1}
