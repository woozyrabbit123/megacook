import io
import json
import subprocess
import sys

import pytest

from megacook.work_stealing_flow import WorkStealingError, main, plan

NOW = 1_800_000_000


def peer(node_id, **over):
    base = {"node_id": node_id, "peer_status": "healthy", "capacity": 2,
            "active": 0, "cost": "free", "locality": "remote"}
    base.update(over)
    return base


def job(job_id, owner="rig", **over):
    base = {"id": job_id, "state": "pending", "node": owner,
            "created_ts": NOW - 100}
    base.update(over)
    return base


def snapshot(peers, jobs, **over):
    base = {"now": NOW, "peers": peers, "jobs": jobs}
    base.update(over)
    return base


def test_idle_free_peer_steals_oldest_first_and_balances():
    result = plan(snapshot(
        [peer("rig", active=2), peer("lap")],
        [job("j2", created_ts=NOW - 50), job("j1", created_ts=NOW - 90),
         job("j3", created_ts=NOW - 10)]))
    assert [(s["order"], s["job_id"], s["from"], s["to"])
            for s in result["steals"]] == [
                (1, "j1", "rig", "lap"), (2, "j2", "rig", "lap")]
    # rig load 5 -> 3, lap 0 -> 2: a third move would not reduce imbalance
    # and lap is at capacity anyway.
    assert result["imbalance"]["before"] == {
        "max_load": 5, "min_load": 0, "spread": 5}
    assert result["imbalance"]["after"]["spread"] == 1
    assert result["counts"]["stolen"] == 2
    assert result["counts"]["blocked"]["no_idle_capacity"] == 1


def test_leased_and_unknown_leased_jobs_never_move():
    result = plan(snapshot(
        [peer("rig", active=2), peer("lap", capacity=8)],
        [job("live", state="leased",
             lease={"node": "rig", "lease_until_ts": NOW + 60}),
         job("expired", state="leased",
             lease={"node": "rig", "lease_until_ts": NOW - 60}),
         job("pending-with-lease", lease={"node": "rig"}),
         job("pending-with-lease-node", lease_node="rig"),
         job("pending-with-lease-id", lease_id="l-1"),
         job("pending-empty-lease", lease={}),
         job("mystery", state="frobnicate"),
         job("done", state="done"),
         job("free1"), job("free2"), job("free3")]))
    assert [s["job_id"] for s in result["steals"]] == [
        "free1", "free2", "free3"]
    blocked = result["counts"]["blocked"]
    assert blocked["leased"] == 2
    assert blocked["unknown_lease"] == 4
    assert blocked["unknown_state"] == 1
    assert blocked["terminal"] == 1


def test_paid_unknown_and_unhealthy_peers_get_nothing():
    result = plan(snapshot(
        [peer("rig", active=2),
         peer("paid", cost="paid", capacity=8),
         peer("unknown-cost", cost="unknown", capacity=8),
         peer("no-cost", cost=None, capacity=8),
         peer("contradicted", paid=True, capacity=8),
         peer("down", peer_status="down", capacity=8),
         peer("degraded", peer_status="degraded", capacity=8),
         peer("silent", peer_status=None, capacity=8)],
        [job(f"j{i}", created_ts=NOW - 100 + i) for i in range(6)]))
    assert result["steals"] == []
    reasons = {p["node_id"]: p["reasons"] for p in result["peers"]}
    assert reasons["paid"] == ["paid"]
    assert reasons["contradicted"] == ["paid"]
    assert reasons["unknown-cost"] == ["cost_unknown"]
    assert reasons["no-cost"] == ["cost_unknown"]
    assert reasons["down"] == ["not_healthy"]
    assert reasons["silent"] == ["not_healthy"]


def test_proven_free_flag_and_capacity_aliases():
    result = plan(snapshot(
        [peer("rig", active=2),
         {"node_id": "lap", "status": "healthy", "max_workers": 4,
          "proven_free": True, "local": True}],
        [job("j1"), job("j2"), job("j3")]))
    assert [s["to"] for s in result["steals"]] == ["lap"] * 3


def test_heartbeat_timestamp_shape_fresh_vs_stale_vs_future():
    def hb(node_id, ts, **over):
        entry = {"node_id": node_id, "ts": ts, "seq": 7,
                 "status": {"router": "ok"}, "capacity": 8,
                 "cost": "free", "locality": "remote"}
        entry.update(over)
        return entry

    result = plan(snapshot(
        [peer("rig", active=2), hb("fresh", NOW - 5),
         hb("stale", NOW - 100), hb("future", NOW + 3600),
         hb("lying", NOW - 100, peer_status="healthy")],
        [job(f"j{i}", created_ts=NOW - 100 + i) for i in range(4)]))
    assert {s["to"] for s in result["steals"]} == {"fresh"}
    reasons = {p["node_id"]: p["reasons"] for p in result["peers"]}
    assert reasons["stale"] == ["not_healthy"]
    assert reasons["future"] == ["not_healthy"]
    assert reasons["lying"] == ["not_healthy"]


def test_heartbeat_ts_without_now_is_unverifiable():
    result = plan({"peers": [peer("rig", active=2),
                             {"node_id": "lap", "ts": NOW, "capacity": 8,
                              "cost": "free"}],
                   "jobs": [job("j1"), job("j2"), job("j3")]})
    assert result["steals"] == []


def test_private_jobs_only_to_local_peers():
    result = plan(snapshot(
        [peer("rig", active=2, locality="local"),
         peer("remote", capacity=8),
         peer("local", capacity=8, locality="local")],
        [job("secret", private=True, created_ts=NOW - 90),
         job("open", created_ts=NOW - 80),
         job("ambiguous", private="false", created_ts=NOW - 70),
         job("tagged", privacy="private", created_ts=NOW - 60)]))
    by_id = {s["job_id"]: s["to"] for s in result["steals"]}
    assert by_id["secret"] == "local"
    assert by_id["ambiguous"] == "local"
    assert by_id["tagged"] == "local"
    assert by_id["open"] in ("local", "remote")


def test_private_job_stays_when_no_local_idle_peer():
    result = plan(snapshot(
        [peer("rig", active=2), peer("remote", capacity=8)],
        [job("secret", private=True), job("open1"), job("open2"),
         job("open3")]))
    assert "secret" not in [s["job_id"] for s in result["steals"]]
    assert result["counts"]["blocked"]["private_no_local"] == 1


def test_locality_contradiction_is_not_local():
    result = plan(snapshot(
        [peer("rig", active=2),
         peer("fake-local", capacity=8, locality="local", local=False)],
        [job("secret", private=True), job("o1"), job("o2"), job("o3")]))
    assert "secret" not in [s["job_id"] for s in result["steals"]]


def test_caps_per_node_and_global_max_active():
    result = plan(snapshot(
        [peer("rig", active=2), peer("lap", capacity=8)],
        [job(f"j{i}", created_ts=NOW - 100 + i) for i in range(6)],
        caps={"per_node": {"lap": 1}}))
    assert len(result["steals"]) == 1

    result = plan(snapshot(
        [peer("rig", active=2), peer("lap", capacity=8)],
        [job(f"j{i}", created_ts=NOW - 100 + i) for i in range(6)]
        + [job("running", state="leased", lease={"node": "rig"})],
        caps={"max_active": 3}))
    # 1 leased + 2 stolen reaches the global ceiling.
    assert len(result["steals"]) == 2
    assert result["counts"]["blocked"]["global_cap"] == 4


def test_attempts_exhausted_and_model_matching():
    result = plan(snapshot(
        [peer("rig", active=2),
         peer("lap", capacity=8, accept_models=["free-a"])],
        [job("spent", attempts=3, max_attempts=3),
         job("wrong-model", model="free-b"),
         job("right-model", model="free-a", created_ts=NOW - 90),
         job("no-model", created_ts=NOW - 80)]))
    assert [s["job_id"] for s in result["steals"]] == [
        "right-model", "no-model"]
    assert result["counts"]["blocked"]["attempts_exhausted"] == 1
    assert result["counts"]["blocked"]["model_no_match"] == 1


def test_orphan_and_unassigned_queued_jobs_can_be_stolen():
    result = plan(snapshot(
        [peer("lap", capacity=8)],
        [job("orphan", owner="gone"), job("orphan2", owner="gone"),
         {"id": "loose", "state": "queued", "created_ts": NOW - 10},
         {"id": "loose2", "state": "queued", "created_ts": NOW - 5}]))
    assert len(result["steals"]) == 4
    assert {s["from"] for s in result["steals"]} == {"gone", None}
    loads = {r["node_id"]: r for r in result["imbalance"]["loads"]}
    assert loads["gone"]["load_before"] == 2
    assert loads[None]["load_after"] == 0


def test_balanced_peers_do_not_churn():
    result = plan(snapshot(
        [peer("a", capacity=8), peer("b", capacity=8)],
        [job("j1", owner="a"), job("j2", owner="a"),
         job("j3", owner="b")]))
    # Loads 2 vs 1: moving one job only swaps the imbalance.
    assert result["steals"] == []
    assert result["counts"]["blocked"]["balanced"] == 3


def test_declared_active_understatement_uses_leased_count():
    jobs = [job(f"run{i}", state="leased", lease={"node": "lap"})
            for i in range(2)]
    jobs += [job(f"j{i}", created_ts=NOW - 100 + i) for i in range(4)]
    result = plan(snapshot([peer("rig", active=2), peer("lap", active=0)],
                           jobs))
    assert result["steals"] == []  # lap is really at capacity 2
    lap = next(p for p in result["peers"] if p["node_id"] == "lap")
    assert lap["active_before"] == 2 and lap["reasons"] == ["no_idle_capacity"]


def test_deterministic_regardless_of_input_order():
    peers = [peer("rig", active=2), peer("b-lap", capacity=4),
             peer("a-lap", capacity=4)]
    jobs = [job(f"j{i}", created_ts=NOW - 100 + i) for i in range(6)]
    first = plan(snapshot(peers, jobs))
    second = plan(snapshot(list(reversed(peers)), list(reversed(jobs))))
    assert first == second
    assert first["steals"][0]["to"] == "a-lap"  # tie broken by id


def test_prompt_text_never_echoed():
    result = plan(snapshot(
        [peer("rig", active=2), peer("lap")],
        [job("j1", prompt="TOP SECRET PROMPT", answer="SECRET ANSWER",
             meta={"note": "SECRET NOTE"}),
         job("j2"), job("j3")]))
    assert "SECRET" not in json.dumps(result)


def test_empty_snapshot_is_empty_plan():
    result = plan({})
    assert result["steals"] == []
    assert result["counts"]["peers"] == 0
    assert result["imbalance"]["before"]["spread"] == 0


@pytest.mark.parametrize("payload", [
    [],
    {"peers": {}},
    {"peers": [peer("rig"), peer("rig")]},
    {"jobs": [job("j1"), job("j1")]},
    {"peers": [peer("rig", capacity=True)]},
    {"peers": [peer("rig", capacity=2, max_workers=True)]},
    {"peers": [peer("rig", capacity=10 ** 9)]},
    {"peers": [peer("rig", capacity=-1)]},
    {"peers": [peer("rig", active=1.5)]},
    {"peers": [peer("../evil")]},
    {"peers": [peer("rig", seq=0)]},
    {"jobs": [job("j1", attempts=True)]},
    {"jobs": [job("j1", created_ts=float("nan"))]},
    {"jobs": [job("j1", created_ts=float("inf"))]},
    {"jobs": [job("bad/id")]},
    {"jobs": [{"state": "pending"}]},
    {"now": "soon"},
    {"now": True},
    {"caps": {"max_active": "8"}},
    {"caps": {"per_node": {"rig": True}}},
    {"peers": [peer("rig", capacity=2, slots=3)]},
    {"jobs": [job("j1", owner="rig", assigned_node="lap")]},
    {"heartbeat": {"interval_seconds": 0}},
    {"peers": [peer(f"p{i}") for i in range(257)]},
    {"jobs": [job(f"j{i}") for i in range(10001)]},
])
def test_malformed_snapshots_fail_closed(payload):
    with pytest.raises(WorkStealingError):
        plan(payload)


def run_cli(text, *args):
    out, err = io.StringIO(), io.StringIO()
    code = main(list(args), stdin=io.StringIO(text), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_json_and_human():
    payload = snapshot([peer("rig", active=2), peer("lap")],
                       [job("j1"), job("j2"), job("j3")])
    code, out, _ = run_cli(json.dumps(payload), "--json")
    assert code == 0
    assert json.loads(out)["counts"]["stolen"] == 2
    code, out, _ = run_cli(json.dumps(payload))
    assert code == 0
    assert "j1: rig -> lap" in out


@pytest.mark.parametrize("text", [
    "", "not json", "[]", '{"now": NaN}', '{"now": Infinity}',
    '{"peers": [], "peers": []}', '{"peers": [{"node_id": "x",'
    ' "capacity": true}]}', "[" * 5000 + "]" * 5000,
])
def test_cli_malformed_exits_2(text):
    code, out, err = run_cli(text, "--json")
    assert code == 2
    assert out == "" and err


def test_cli_oversized_input_exits_2():
    code, _, _ = run_cli('{"pad": "' + "x" * (1024 * 1024) + '"}')
    assert code == 2


def test_module_cli_end_to_end():
    payload = snapshot([peer("rig", active=2), peer("lap")],
                       [job("j1"), job("j2"), job("j3")])
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.work_stealing_flow", "--json"],
        input=json.dumps(payload), capture_output=True, text=True,
        timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["steals"][0]["job_id"] == "j1"


def test_router_down_or_disabled_peer_gets_nothing():
    result = plan(snapshot(
        [peer("rig", active=2),
         {"node_id": "routerdown", "ts": NOW - 5, "seq": 3,
          "status": {"router": "down"}, "capacity": 8, "cost": "free"},
         peer("disabled", capacity=8, enabled=False)],
        [job("j1"), job("j2"), job("j3")]))
    assert result["steals"] == []
