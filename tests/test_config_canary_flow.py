import copy
import json
import math

import pytest

from megacook.config_canary_flow import (
    CanaryError,
    diff_config,
    evaluate_stage,
    plan_rollout,
)

SECRET = "sk-live-DO-NOT-ECHO-12345"


def peer(pid, **over):
    base = {"id": pid, "version": "1.2.3", "health": "healthy",
            "quality": 0.95, "samples": 20}
    base.update(over)
    return base


def peers(n=10):
    return [peer(f"node-{i}") for i in range(n)]


def cfg(**over):
    base = {"ranking": {"quality_weight": 0.2},
            "cache": {"ttl_seconds": 300},
            "security": {"kill_switch_path": "/etc/megacook/kill-switch"},
            "nodes": {"join_token": SECRET}}
    base.update(over)
    return base


def plan(**kw):
    return plan_rollout(cfg(), cfg(cache={"ttl_seconds": 60}),
                        peers(), known_versions={"1.2.3"}, **kw)


def test_diff_hashes_only_and_secret_never_echoed():
    changes = diff_config(cfg(), cfg(nodes={"join_token": SECRET + "-rotated"},
                                     cache={"ttl_seconds": 60}))
    blob = json.dumps(changes)
    assert SECRET not in blob
    by_path = {c["path"]: c for c in changes}
    assert by_path["nodes.join_token"]["secret"] is True
    assert by_path["cache.ttl_seconds"]["secret"] is False
    assert by_path["cache.ttl_seconds"]["old_hash"] != \
        by_path["cache.ttl_seconds"]["new_hash"]
    assert all("value" not in c and "old" not in c and "new" not in c
               for c in changes)


def test_staged_plan_canary_first_then_full_coverage():
    p = plan()
    assert p["status"] == "planned"
    assert p["stages"][0]["name"] == "canary"
    assert len(p["stages"][0]["peers"]) == 1  # 10% of 10
    cumulative = [s["cumulative_peers"] for s in p["stages"]]
    assert [len(c) for c in cumulative] == sorted(len(c) for c in cumulative)
    assert set(cumulative[-1]) == {f"node-{i}" for i in range(10)}
    # every peer introduced exactly once, stages carry gates + rollback
    introduced = [x for s in p["stages"] for x in s["peers"]]
    assert sorted(introduced) == sorted(cumulative[-1])
    for s in p["stages"]:
        assert s["gates"]["min_quality"] == pytest.approx(0.8)
        assert s["gates"]["max_quality_drop"] == pytest.approx(0.05)
        assert s["gates"]["require_healthy"] is True
        assert s["rollback_peers"] == list(reversed(s["cumulative_peers"]))
    assert p["rollback"]["restore_hash"] == p["current_hash"]
    assert SECRET not in json.dumps(p)


def test_plan_is_deterministic_regardless_of_peer_order():
    a = plan()
    b = plan_rollout(cfg(), cfg(cache={"ttl_seconds": 60}),
                     list(reversed(peers())), known_versions={"1.2.3"})
    assert a["stages"] == b["stages"]


def test_unknown_version_and_unhealthy_and_thin_quality_ineligible():
    fleet = peers(3) + [
        peer("node-x", version="9.9.9-unknown"),
        peer("node-y", version=None),
        peer("node-z", health="degraded"),
        peer("node-w", health="down"),
        peer("node-v", quality=0.99, samples=1),
        peer("node-u", quality=float("nan")),
        {"version": "1.2.3", "health": "healthy", "quality": 0.9, "samples": 9},
        peer("node-0"),  # duplicate
    ]
    p = plan_rollout(cfg(), cfg(cache={"ttl_seconds": 60}), fleet,
                     known_versions={"1.2.3"})
    assert set(p["eligible_peers"]) == {"node-0", "node-1", "node-2"}
    reasons = {r for e in p["ineligible"] for r in e["reasons"]}
    assert {"unknown_version", "not_healthy", "insufficient_quality_samples",
            "invalid_quality", "invalid_peer_id", "duplicate_peer_id"} <= reasons
    assert "9.9.9-unknown" not in json.dumps(p)


def test_no_eligible_peers_blocks_not_plans():
    p = plan_rollout(cfg(), cfg(cache={"ttl_seconds": 60}),
                     [peer("a", version="???")], known_versions={"1.2.3"})
    assert p["status"] == "blocked_no_eligible_peers"
    assert p["stages"] == []


def test_no_change_is_noop():
    p = plan_rollout(cfg(), cfg(), peers(), known_versions={"1.2.3"})
    assert p["status"] == "no_change" and p["stages"] == [] and p["changes"] == []


@pytest.mark.parametrize("proposed", [
    cfg(security={"kill_switch_path": "/tmp/elsewhere"}),
    cfg(security={"kill_switch_path": "/etc/megacook/kill-switch",
                  "send_tool_policy": "off"}),
    cfg(sendguard={"plus_addressing": "strip"}),
    cfg(heartbeat={"secret_env": "OTHER_SECRET"}),
    cfg(heartbeat={"takeover_command": "rm -rf /"}),
    cfg(nodes={"join_token": "rotated"}),
    cfg(server={"host": "0.0.0.0"}),
    cfg(providers={"groq": {"base_url": "https://evil.example"}}),
    cfg(extra_providers={"evil": "https://evil.example"}),
    cfg(autoscaler={"adapter": {"type": "command", "command": "evil"}}),
    cfg(alert={"hook": "evil"}),
    cfg(prefix_guard={"enabled": False}),
])
def test_safety_gate_changes_refused(proposed):
    with pytest.raises(CanaryError, match="safety-gate"):
        plan_rollout(cfg(), proposed, peers(), known_versions={"1.2.3"})


def test_safety_refusal_does_not_echo_values():
    with pytest.raises(CanaryError) as exc:
        plan_rollout(cfg(), cfg(nodes={"join_token": SECRET + "-new"}),
                     peers(), known_versions={"1.2.3"})
    assert SECRET not in str(exc.value)


def _obs(p, stage=0, **over):
    return {pid: {"health": "healthy", "quality": 0.94, "samples": 20,
                  **over} for pid in p["stages"][stage]["cumulative_peers"]}


def test_evaluate_advance_and_complete():
    p = plan()
    d = evaluate_stage(p, 0, _obs(p))
    assert d["decision"] == "advance" and d["rollback_peers"] == []
    last = len(p["stages"]) - 1
    d = evaluate_stage(p, last, _obs(p, last))
    assert d["decision"] == "complete"


@pytest.mark.parametrize("over,reason", [
    ({"health": "down"}, "not_healthy"),
    ({"health": "degraded"}, "not_healthy"),
    ({"health": "unknown"}, "not_healthy"),
    ({"quality": 0.70}, "quality_below_gate"),
    ({"quality": 0.88}, "quality_regression"),  # baseline .95, drop >.05
    ({"catastrophic": 1}, "catastrophic"),
])
def test_evaluate_regression_halts_and_rolls_back(over, reason):
    p = plan()
    d = evaluate_stage(p, 1, _obs(p, 1, **over))
    assert d["decision"] == "halt_rollback"
    assert d["halt_further_stages"] is True
    assert d["rollback_peers"] == p["stages"][1]["rollback_peers"]
    assert d["restore_hash"] == p["current_hash"]
    assert reason in {r for f in d["failures"] for r in f["reasons"]}


@pytest.mark.parametrize("obs", [
    {},  # missing evidence
    None,
])
def test_evaluate_missing_evidence_holds_not_advances(obs):
    p = plan()
    d = evaluate_stage(p, 0, obs)
    assert d["decision"] == "hold"
    assert d["rollback_peers"] == []


def test_evaluate_thin_or_nan_quality_holds():
    p = plan()
    for over in ({"samples": 1}, {"quality": float("nan")}, {"quality": None}):
        assert evaluate_stage(p, 0, _obs(p, 0, **over))["decision"] == "hold"


def test_evaluate_accepts_list_observations_and_health_dict():
    p = plan()
    obs = [{"peer_id": pid, "health": {"ok": True, "status": "ok"},
            "quality": 0.95, "effective_samples": 10}
           for pid in p["stages"][0]["cumulative_peers"]]
    assert evaluate_stage(p, 0, obs)["decision"] == "advance"


@pytest.mark.parametrize("kw", [
    {"stage_fractions": (0.5, 0.25, 1.0)},
    {"stage_fractions": (0.5,)},
    {"stage_fractions": (0, 1.0)},
    {"stage_fractions": (1.5,)},
    {"min_quality": 1.5},
    {"max_quality_drop": -0.1},
    {"min_samples": 0},
    {"soak_seconds": -1},
])
def test_invalid_gate_parameters_refused(kw):
    with pytest.raises(CanaryError):
        plan(**kw)


def test_malformed_inputs_fail_closed_without_echo():
    with pytest.raises(CanaryError):
        plan_rollout([], cfg(), peers(), known_versions={"1.2.3"})
    with pytest.raises(CanaryError):
        plan_rollout(cfg(), cfg(cache={"ttl_seconds": math.inf}), peers(),
                     known_versions={"1.2.3"})
    with pytest.raises(CanaryError):
        plan_rollout(cfg(), cfg(cache={"ttl_seconds": 60}), peers(),
                     known_versions=set())
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(CanaryError):
        diff_config(cfg(), cyclic)
    with pytest.raises(CanaryError):
        evaluate_stage(plan(), 99, {})
    with pytest.raises(CanaryError):
        evaluate_stage({"stages": []}, 0, {})


def test_inputs_not_mutated():
    current, proposed, fleet = cfg(), cfg(cache={"ttl_seconds": 60}), peers()
    snapshot = copy.deepcopy((current, proposed, fleet))
    plan_rollout(current, proposed, fleet, known_versions={"1.2.3"})
    assert (current, proposed, fleet) == snapshot


def test_custom_fractions_single_stage():
    p = plan(stage_fractions=(1.0,))
    assert len(p["stages"]) == 1
    assert len(p["stages"][0]["cumulative_peers"]) == 10


def test_baseline_below_gate_peer_ineligible():
    p = plan_rollout(cfg(), cfg(cache={"ttl_seconds": 60}),
                     [peer("a", quality=0.5), peer("b")],
                     known_versions={"1.2.3"})
    assert p["eligible_peers"] == ["b"]
    assert "quality_below_gate" in p["ineligible"][0]["reasons"]


def test_type_only_change_is_a_change():
    changes = diff_config({"cache": {"enabled": 1}},
                          {"cache": {"enabled": True}})
    assert [c["path"] for c in changes] == ["cache.enabled"]


def test_evaluate_rejects_tampered_or_vacuous_plan():
    p = plan()
    for mutate in (
            lambda q: q["stages"][0].update(cumulative_peers=[]),
            lambda q: q["stages"][0].update(gates={}),
            lambda q: q["stages"][0].update(baseline_quality={}),
    ):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(CanaryError):
            evaluate_stage(q, 0, _obs(p))


def test_evaluate_duplicate_observation_and_negative_catastrophic():
    p = plan()
    obs = [{"peer_id": pid, "health": "healthy", "quality": 0.95,
            "samples": 20} for pid in p["stages"][0]["cumulative_peers"]]
    with pytest.raises(CanaryError):
        evaluate_stage(p, 0, obs + obs)
    d = evaluate_stage(p, 0, _obs(p, 0, catastrophic=-1))
    assert d["decision"] == "halt_rollback"
