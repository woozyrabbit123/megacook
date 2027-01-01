"""Graceful-degradation ladder planner (pure, offline, £0).

When free capacity gets tight the router should shed load in a predictable,
reversible order instead of failing jobs or -- worst of all -- reaching for a
paid model.  This module turns a pressure snapshot into an ordered plan:

    level 0  normal
    level 1  smaller *proven-free* model      (trigger: max pressure >= 0.50)
    level 2  + shorter context                (trigger: max pressure >= 0.65)
    level 3  + lower concurrency              (trigger: max pressure >= 0.80)
    level 4  + defer low-priority jobs        (trigger: max pressure >= 0.90)

Pressures are routing / quality / quota / resources, each 0..1.  Every step
reports its expected quality / latency / quota tradeoff so callers (and
operators reading logs) can see what was traded away.

Hard invariants, enforced here rather than trusted to the caller:
- A paid model is never a step and never selected: candidates must carry
  ``proven_free is True`` and, if a cost is stated, it must be exactly 0.
- Private work never goes remote: with ``private`` set, only candidates with
  ``remote is False`` are eligible; if none qualify the model step is
  reported ``unavailable`` and the remaining steps still apply.
- Safety gates are never degraded.  The kill switch, £0 spend wall,
  sendguard, leases, yes-gate and privacy gate are echoed back preserved;
  a snapshot asking to degrade/disable them is rejected outright.
- Recovery is the reverse ladder, one level per evaluation, and only once
  pressure falls below the level's trigger minus a hysteresis band -- so the
  system does not flap between levels.  Escalation may jump straight to the
  triggered level (shedding load late is worse than shedding it early).

CLI: ``python -m megacook.graceful_degradation_flow --json`` reads one JSON
snapshot from stdin and writes the plan as JSON.  Invalid input (including
duplicate keys, NaN/Infinity, booleans where numbers belong, oversized or
out-of-range values) exits 2 with a JSON error on stderr.
"""
from __future__ import annotations

import json
import math
import sys

MAX_INPUT_BYTES = 65_536
MAX_MODELS = 64
MAX_NAME_CHARS = 128
MAX_CONTEXT_TOKENS = 2_000_000
MIN_CONTEXT_TOKENS = 256
MAX_CONCURRENCY = 1024
MAX_LATENCY_MS = 600_000

PRESSURE_KEYS = ("routing", "quality", "quota", "resources")
# Trigger per level (index = level). Level 0 is "no degradation".
TRIGGERS = (0.0, 0.50, 0.65, 0.80, 0.90)
HYSTERESIS = 0.10
STEP_KINDS = (
    "smaller_proven_free_model",
    "shorter_context",
    "lower_concurrency",
    "defer_low_priority",
)
RECOVERY_KINDS = (
    "restore_model",
    "restore_context",
    "restore_concurrency",
    "resume_deferred",
)
SAFETY_GATES = (
    "kill_switch", "spend_wall", "sendguard", "leases", "yes_gate", "privacy",
)
PRIORITIES = ("low", "normal", "high", "critical")
DEFAULT_QUALITY_FLOOR = 0.60

_TOP_KEYS = frozenset({
    "pressures", "current_level", "private", "priority", "context_tokens",
    "concurrency", "current_model", "candidates", "quality_floor",
})
_MODEL_KEYS = frozenset({
    "name", "proven_free", "remote", "cost", "size_b", "quality",
    "latency_ms", "quota_cost",
})
_FORBIDDEN_KEYS = frozenset({
    "degrade_safety_gates", "disable_safety_gates", "disable_gates",
    "allow_paid", "paid_fallback", "allow_remote_for_private",
})


class DegradationError(ValueError):
    """Snapshot is invalid or asks for something the ladder never does."""


def _num(value, field, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DegradationError(f"{field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        raise DegradationError(f"{field} must be finite and within [{lo}, {hi}]")
    if not math.isfinite(value) or not lo <= value <= hi:
        raise DegradationError(f"{field} must be finite and within [{lo}, {hi}]")
    return value


def _int(value, field, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int):
        raise DegradationError(f"{field} must be an integer")
    if not lo <= value <= hi:
        raise DegradationError(f"{field} must be within [{lo}, {hi}]")
    return value


def _bool(value, field):
    if not isinstance(value, bool):
        raise DegradationError(f"{field} must be a boolean")
    return value


def _name(value, field):
    if not isinstance(value, str) or not value.strip() \
            or len(value) > MAX_NAME_CHARS:
        raise DegradationError(f"{field} must be a non-empty string "
                               f"of at most {MAX_NAME_CHARS} characters")
    return value


def _validate_model(raw, field):
    if not isinstance(raw, dict):
        raise DegradationError(f"{field} must be an object")
    unknown = set(raw) - _MODEL_KEYS
    if unknown:
        raise DegradationError(f"{field} has unknown keys: {sorted(unknown)}")
    model = {"name": _name(raw.get("name"), f"{field}.name")}
    for key in ("proven_free", "remote"):
        model[key] = _bool(raw[key], f"{field}.{key}") if key in raw else None
    if "cost" in raw:
        model["cost"] = _num(raw["cost"], f"{field}.cost", 0, 1e9)
    if "size_b" in raw:
        model["size_b"] = _num(raw["size_b"], f"{field}.size_b", 0, 10_000)
        if model["size_b"] == 0:
            raise DegradationError(f"{field}.size_b must be positive")
    model["quality"] = _num(raw.get("quality", 0.5), f"{field}.quality", 0, 1)
    model["latency_ms"] = _num(raw.get("latency_ms", 0),
                               f"{field}.latency_ms", 0, MAX_LATENCY_MS)
    model["quota_cost"] = _num(raw.get("quota_cost", 1.0),
                               f"{field}.quota_cost", 0, 1e6)
    return model


def _validate(snapshot):
    if not isinstance(snapshot, dict):
        raise DegradationError("snapshot must be a JSON object")
    forbidden = set(snapshot) & _FORBIDDEN_KEYS
    if forbidden:
        raise DegradationError(
            f"safety gates and the £0 wall are never degraded: "
            f"{sorted(forbidden)} is not an option")
    unknown = set(snapshot) - _TOP_KEYS
    if unknown:
        raise DegradationError(f"unknown keys: {sorted(unknown)}")

    raw_pressures = snapshot.get("pressures", {})
    if not isinstance(raw_pressures, dict):
        raise DegradationError("pressures must be an object")
    unknown_p = set(raw_pressures) - set(PRESSURE_KEYS)
    if unknown_p:
        raise DegradationError(f"unknown pressures: {sorted(unknown_p)}")
    pressures = {k: _num(raw_pressures.get(k, 0.0), f"pressures.{k}", 0, 1)
                 for k in PRESSURE_KEYS}

    priority = snapshot.get("priority", "normal")
    if priority not in PRIORITIES:
        raise DegradationError(f"priority must be one of {list(PRIORITIES)}")

    raw_candidates = snapshot.get("candidates", [])
    if not isinstance(raw_candidates, list) or len(raw_candidates) > MAX_MODELS:
        raise DegradationError(f"candidates must be a list of at most {MAX_MODELS}")
    candidates = [_validate_model(c, f"candidates[{i}]")
                  for i, c in enumerate(raw_candidates)]
    names = [c["name"] for c in candidates]
    if len(set(names)) != len(names):
        raise DegradationError("candidate names must be unique")

    current = None
    if "current_model" in snapshot:
        current = _validate_model(snapshot["current_model"], "current_model")

    return {
        "pressures": pressures,
        "current_level": _int(snapshot.get("current_level", 0),
                              "current_level", 0, 4),
        "private": _bool(snapshot["private"], "private")
                   if "private" in snapshot else False,
        "priority": priority,
        "context_tokens": _int(snapshot.get("context_tokens", 8192),
                               "context_tokens",
                               MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS),
        "concurrency": _int(snapshot.get("concurrency", 4), "concurrency",
                            1, MAX_CONCURRENCY),
        "current_model": current,
        "candidates": candidates,
        "quality_floor": _num(snapshot.get("quality_floor",
                                           DEFAULT_QUALITY_FLOOR),
                              "quality_floor", 0, 1),
    }


def _triggered_level(max_pressure):
    level = 0
    for candidate in range(1, 5):
        if max_pressure >= TRIGGERS[candidate]:
            level = candidate
    return level


def _pick_smaller_model(snap):
    """Best eligible smaller proven-free model, or (None, reason)."""
    current = snap["current_model"]
    eligible = []
    for cand in snap["candidates"]:
        if current and cand["name"] == current["name"]:
            continue
        if cand["proven_free"] is not True:
            continue  # unproven or paid: never a step
        if cand.get("cost", 0) != 0:
            continue  # stated non-zero cost: paid, never a step
        if snap["private"] and cand["remote"] is not False:
            continue  # private work never goes remote (unknown = remote)
        if cand["quality"] < snap["quality_floor"]:
            continue
        if not current or "size_b" not in current or "size_b" not in cand \
                or cand["size_b"] >= current["size_b"]:
            continue  # "smaller" must be proven, not assumed
        eligible.append(cand)
    if not eligible:
        return None, ("no smaller proven-free model meets the quality floor"
                      + (" locally" if snap["private"] else ""))
    # Highest quality, then lowest quota cost, then fastest, then name.
    eligible.sort(key=lambda c: (-c["quality"], c["quota_cost"],
                                 c["latency_ms"], c["name"]))
    return eligible[0], None


def _steps(snap, level):
    steps = []
    if level >= 1:
        pick, reason = _pick_smaller_model(snap)
        current = snap["current_model"]
        if pick is None:
            steps.append({
                "kind": STEP_KINDS[0], "status": "unavailable",
                "reason": reason,
                "tradeoff": {"quality_delta": 0.0, "latency_delta_pct": 0.0,
                             "quota_delta_pct": 0.0},
            })
        else:
            base_q = current["quality"] if current else pick["quality"]
            base_lat = current["latency_ms"] if current else 0
            base_quota = current["quota_cost"] if current else 0
            steps.append({
                "kind": STEP_KINDS[0], "status": "apply",
                "model": pick["name"], "proven_free": True,
                "remote": bool(pick["remote"]),
                "tradeoff": {
                    "quality_delta": round(pick["quality"] - base_q, 4),
                    "latency_delta_pct": round(
                        100.0 * (pick["latency_ms"] - base_lat) / base_lat, 2)
                        if base_lat else 0.0,
                    "quota_delta_pct": round(
                        100.0 * (pick["quota_cost"] - base_quota) / base_quota, 2)
                        if base_quota else 0.0,
                },
            })
    if level >= 2:
        new_context = max(MIN_CONTEXT_TOKENS, snap["context_tokens"] // 2)
        steps.append({
            "kind": STEP_KINDS[1], "status": "apply",
            "context_tokens": new_context,
            "tradeoff": {"quality_delta": -0.03, "latency_delta_pct": -25.0,
                         "quota_delta_pct": -50.0},
        })
    if level >= 3:
        new_concurrency = max(1, math.ceil(snap["concurrency"] / 2))
        steps.append({
            "kind": STEP_KINDS[2], "status": "apply",
            "concurrency": new_concurrency,
            "tradeoff": {"quality_delta": 0.0, "latency_delta_pct": 40.0,
                         "quota_delta_pct": -50.0},
        })
    if level >= 4:
        steps.append({
            "kind": STEP_KINDS[3], "status": "apply",
            "defer_low_priority": True,
            # Only low-priority work is deferred; critical/high/normal run.
            "defer_this_job": snap["priority"] == "low",
            "tradeoff": {"quality_delta": 0.0, "latency_delta_pct": 100.0,
                         "quota_delta_pct": -100.0},
        })
    return steps


def plan_degradation(snapshot):
    """Return the degradation plan for a pressure snapshot (see module doc)."""
    snap = _validate(snapshot)
    pressures = snap["pressures"]
    max_pressure = max(pressures.values())
    dominant = max(PRESSURE_KEYS, key=lambda k: pressures[k])
    triggered = _triggered_level(max_pressure)
    current_level = snap["current_level"]

    if triggered >= current_level:
        level, direction = triggered, ("escalate" if triggered > current_level
                                       else "hold")
        recovery_steps = []
    else:
        # Recover one rung at a time, only below trigger - hysteresis.
        recovery_threshold = TRIGGERS[current_level] - HYSTERESIS
        if max_pressure < recovery_threshold:
            level, direction = current_level - 1, "recover"
            recovery_steps = [{"kind": RECOVERY_KINDS[level],
                               "to_level": level}]
        else:
            level, direction = current_level, "hold"
            recovery_steps = []

    steps = _steps(snap, level)
    # Percentages compound (they cannot sum past -100%); quality deltas add.
    totals = {"quality_delta": round(
        sum(s["tradeoff"]["quality_delta"] for s in steps), 4)}
    for key in ("latency_delta_pct", "quota_delta_pct"):
        factor = 1.0
        for step in steps:
            factor *= 1.0 + step["tradeoff"][key] / 100.0
        totals[key] = round(100.0 * (factor - 1.0), 4)
    return {
        "level": level,
        "previous_level": current_level,
        "triggered_level": triggered,
        "direction": direction,
        "pressures": pressures,
        "max_pressure": max_pressure,
        "dominant_pressure": dominant,
        "triggers": {f"level_{i}": TRIGGERS[i] for i in range(1, 5)},
        "steps": steps,
        "recovery_steps": recovery_steps,
        "tradeoff_totals": totals,
        "private": snap["private"],
        "priority": snap["priority"],
        "paid_step": False,
        "safety_gates_preserved": list(SAFETY_GATES),
        "degraded_safety_gates": [],
    }


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise DegradationError(f"duplicate object key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise DegradationError(f"non-JSON constant {name}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise DegradationError(f"non-finite number {text}")
    return value


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv != ["--json"]:
        print(json.dumps({"error": "usage: graceful_degradation_flow --json "
                                   "(snapshot JSON on stdin)"}),
              file=sys.stderr)
        return 2
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    try:
        if len(raw) > MAX_INPUT_BYTES:
            raise DegradationError(f"input exceeds {MAX_INPUT_BYTES} bytes")
        snapshot = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
        plan = plan_degradation(snapshot)
    except (DegradationError, ValueError, UnicodeDecodeError,
            RecursionError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
