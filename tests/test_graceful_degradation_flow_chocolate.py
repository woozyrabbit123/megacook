"""Graceful-degradation ladder: ordered steps, thresholds, reverse
recovery, private-never-remote, paid-never-a-step, gates never degraded."""
import json
import subprocess
import sys

import pytest

from megacook.graceful_degradation_flow import (
    DegradationError, main, plan_degradation,
)

CANDIDATES = [
    {"name": "big-free", "proven_free": True, "remote": True, "cost": 0,
     "size_b": 70, "quality": 0.9, "latency_ms": 4000, "quota_cost": 4},
    {"name": "small-free", "proven_free": True, "remote": True, "cost": 0,
     "size_b": 8, "quality": 0.75, "latency_ms": 1000, "quota_cost": 1},
    {"name": "tiny-local", "proven_free": True, "remote": False, "cost": 0,
     "size_b": 3, "quality": 0.65, "latency_ms": 500, "quota_cost": 0},
    {"name": "paid-pro", "proven_free": False, "remote": True, "cost": 5,
     "size_b": 8, "quality": 0.99, "latency_ms": 100, "quota_cost": 1},
    {"name": "sneaky-paid", "proven_free": True, "remote": True, "cost": 0.01,
     "size_b": 1, "quality": 0.99, "latency_ms": 100, "quota_cost": 0},
]
CURRENT = {"name": "big-free", "proven_free": True, "remote": True, "cost": 0,
           "size_b": 70, "quality": 0.9, "latency_ms": 4000, "quota_cost": 4}


def snap(pressure=0.0, **over):
    base = {"pressures": {"quota": pressure}, "current_model": CURRENT,
            "candidates": CANDIDATES, "context_tokens": 16384,
            "concurrency": 8}
    base.update(over)
    return base


def kinds(plan):
    return [s["kind"] for s in plan["steps"]]


def test_no_pressure_no_steps():
    plan = plan_degradation(snap(0.49))
    assert plan["level"] == 0 and plan["steps"] == []
    assert plan["direction"] == "hold" and plan["paid_step"] is False


@pytest.mark.parametrize("pressure,level", [
    (0.50, 1), (0.64, 1), (0.65, 2), (0.79, 2), (0.80, 3),
    (0.89, 3), (0.90, 4), (1.0, 4),
])
def test_trigger_thresholds(pressure, level):
    assert plan_degradation(snap(pressure))["level"] == level


def test_ladder_is_ordered_and_cumulative():
    plan = plan_degradation(snap(0.95))
    assert kinds(plan) == ["smaller_proven_free_model", "shorter_context",
                           "lower_concurrency", "defer_low_priority"]
    assert plan["steps"][0]["model"] == "small-free"
    assert plan["steps"][1]["context_tokens"] == 8192
    assert plan["steps"][2]["concurrency"] == 4
    assert plan["steps"][3]["defer_low_priority"] is True


def test_each_pressure_dimension_can_trigger():
    for key in ("routing", "quality", "quota", "resources"):
        plan = plan_degradation(snap(pressures={key: 0.7}))
        assert plan["level"] == 2 and plan["dominant_pressure"] == key


def test_tradeoffs_reported():
    plan = plan_degradation(snap(0.95))
    model = plan["steps"][0]["tradeoff"]
    assert model["quality_delta"] == pytest.approx(-0.15)
    assert model["latency_delta_pct"] == pytest.approx(-75.0)
    assert model["quota_delta_pct"] == pytest.approx(-75.0)
    assert plan["tradeoff_totals"]["quota_delta_pct"] < 0
    assert all(set(s["tradeoff"]) == {"quality_delta", "latency_delta_pct",
                                      "quota_delta_pct"}
               for s in plan["steps"])


def test_paid_and_unproven_never_selected():
    only_bad = [c for c in CANDIDATES if c["name"] in ("paid-pro", "sneaky-paid")]
    plan = plan_degradation(snap(0.95, candidates=only_bad))
    assert plan["steps"][0]["status"] == "unavailable"
    assert "model" not in plan["steps"][0]
    # Other rungs still apply; nothing paid sneaks in anywhere.
    assert kinds(plan)[1:] == ["shorter_context", "lower_concurrency",
                               "defer_low_priority"]
    assert "paid" not in json.dumps(plan["steps"]).replace(
        "smaller_proven_free_model", "")


def test_private_never_remote():
    plan = plan_degradation(snap(0.6, private=True))
    assert plan["steps"][0]["model"] == "tiny-local"
    assert plan["steps"][0]["remote"] is False
    # Unknown remoteness counts as remote for private work.
    unknown = [{"name": "mystery", "proven_free": True, "size_b": 1,
                "quality": 0.9}]
    plan = plan_degradation(snap(0.6, private=True, candidates=unknown))
    assert plan["steps"][0]["status"] == "unavailable"


def test_quality_floor_and_smaller_only():
    weak = [{"name": "weak", "proven_free": True, "remote": True,
             "size_b": 1, "quality": 0.4}]
    assert plan_degradation(snap(0.6, candidates=weak))["steps"][0][
        "status"] == "unavailable"
    bigger = [{"name": "huge", "proven_free": True, "remote": True,
               "size_b": 200, "quality": 0.95}]
    assert plan_degradation(snap(0.6, candidates=bigger))["steps"][0][
        "status"] == "unavailable"
    # Unknown size cannot prove "smaller"; no current model cannot either.
    unknown = [{"name": "unsized", "proven_free": True, "remote": True,
                "quality": 0.95}]
    assert plan_degradation(snap(0.6, candidates=unknown))["steps"][0][
        "status"] == "unavailable"
    no_current = snap(0.6)
    del no_current["current_model"]
    assert plan_degradation(no_current)["steps"][0]["status"] == "unavailable"


def test_defer_only_low_priority():
    assert plan_degradation(snap(0.95, priority="low"))["steps"][3][
        "defer_this_job"] is True
    for prio in ("normal", "high", "critical"):
        assert plan_degradation(snap(0.95, priority=prio))["steps"][3][
            "defer_this_job"] is False


def test_reverse_recovery_one_rung_with_hysteresis():
    # Pressure gone: recover exactly one rung, in reverse order.
    plan = plan_degradation(snap(0.0, current_level=4))
    assert plan["direction"] == "recover" and plan["level"] == 3
    assert plan["recovery_steps"] == [{"kind": "resume_deferred",
                                       "to_level": 3}]
    plan = plan_degradation(snap(0.0, current_level=1))
    assert plan["level"] == 0
    assert plan["recovery_steps"][0]["kind"] == "restore_model"
    # Inside hysteresis band (trigger 0.90 - 0.10 = 0.80): hold, no flap.
    plan = plan_degradation(snap(0.85, current_level=4))
    assert plan["direction"] == "hold" and plan["level"] == 4
    # Below band but still triggering a lower level: step down one only.
    plan = plan_degradation(snap(0.55, current_level=3))
    assert plan["level"] == 2 and plan["triggered_level"] == 1


def test_escalation_may_jump():
    plan = plan_degradation(snap(0.95, current_level=1))
    assert plan["level"] == 4 and plan["direction"] == "escalate"


def test_safety_gates_never_degraded():
    plan = plan_degradation(snap(1.0))
    assert plan["degraded_safety_gates"] == []
    for gate in ("kill_switch", "spend_wall", "sendguard", "leases",
                 "yes_gate", "privacy"):
        assert gate in plan["safety_gates_preserved"]
    for bad in ("degrade_safety_gates", "disable_gates", "allow_paid",
                "paid_fallback", "allow_remote_for_private"):
        with pytest.raises(DegradationError):
            plan_degradation(snap(0.5, **{bad: True}))


@pytest.mark.parametrize("bad", [
    {"pressures": {"quota": True}},               # bool is not a number
    {"pressures": {"quota": float("nan")}},
    {"pressures": {"quota": float("inf")}},
    {"pressures": {"quota": 1.5}},
    {"pressures": {"quota": "high"}},
    {"pressures": {"quota": 10**400}},             # overflow, not a crash
    {"candidates": [{"name": "x", "size_b": 10**400}]},
    {"pressures": {"bogus": 0.5}},
    {"current_level": True},
    {"current_level": 5},
    {"private": 1},
    {"priority": "whenever"},
    {"context_tokens": 10},
    {"context_tokens": 10**9},
    {"concurrency": 0},
    {"concurrency": 2.5},
    {"quality_floor": -0.1},
    {"candidates": [{"name": "x"}] * 65},          # capped
    {"candidates": [{"name": "x"}, {"name": "x"}]},  # duplicate names
    {"candidates": [{"name": "x", "proven_free": 1}]},
    {"candidates": [{"name": "x", "surprise": 1}]},
    {"unknown_top": 1},
    "not-a-dict",
])
def test_invalid_snapshots_rejected(bad):
    with pytest.raises(DegradationError):
        plan_degradation(bad)


def run_cli(stdin_text, args=("--json",)):
    return subprocess.run(
        [sys.executable, "-m", "megacook.graceful_degradation_flow", *args],
        input=stdin_text, capture_output=True, text=True, timeout=30)


def test_cli_json_round_trip():
    proc = run_cli(json.dumps(snap(0.95)))
    assert proc.returncode == 0
    plan = json.loads(proc.stdout)
    assert plan["level"] == 4 and plan["paid_step"] is False


@pytest.mark.parametrize("text", [
    "{not json",
    '{"pressures": {"quota": NaN}}',
    '{"pressures": {"quota": Infinity}}',
    '{"pressures": {"quota": 1e999}}',
    '{"pressures": {"quota": 0.5}, "pressures": {"quota": 0.1}}',  # dup key
    '{"pressures": {"quota": true}}',
    '{"pressures": {"quota": 2}}',
    "[" * 5000 + "]" * 5000,                       # deep nesting, no crash
    "x" * 70_000,                                  # oversized input
    "",
])
def test_cli_invalid_input_exits_2(text):
    proc = run_cli(text)
    assert proc.returncode == 2
    assert "error" in json.loads(proc.stderr)


def test_cli_requires_json_flag():
    assert run_cli("{}", args=()).returncode == 2
    assert run_cli("{}", args=("--json", "extra")).returncode == 2
    assert main(["--nope"]) == 2
