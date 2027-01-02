"""Offline hedged-request planner: single vs hedge-after-delay vs race-two.

Composes three existing shapes as plain dicts, without importing or calling
the live router:

* routing order -- candidates arrive in the order ``routing.order_for_task``
  produced; the first eligible candidate stays primary, so task-class /
  quality preference is never silently overridden by raw speed;
* quality latency/error -- per-model ``p50_ms`` / ``p95_ms`` / ``error_rate``
  observations of the kind the quality/adaptive layers summarise;
* quota headroom -- ``quota_remaining`` requests per candidate.

The planner only *decides*; it sends nothing, opens no socket and reads no
prompt/response text.  Output carries model ids and counts only.

Fail-closed rules (never weakened here):
* only ``proven_free is True`` candidates are eligible -- paid or unproven
  candidates are excluded, never hedged onto;
* ``private`` / ``local_only`` tasks (and any unknown privacy class) may
  only use candidates explicitly marked local;
* unknown or invalid latency, error rate or quota on either leg means
  *no hedge* -- the plan degrades to a single request on the primary;
* a hedge leg must keep a quota reserve (default: never spend a model's
  last remaining request on a speculative duplicate).

CLI: ``python -m megacook.hedged_request_flow`` reads one JSON object
``{"task": {...}, "candidates": [...], "options": {...}}`` from stdin and
writes the plan as JSON to stdout.  Exit 2 on malformed input.
"""
from __future__ import annotations

import json
import math
import sys

MAX_CANDIDATES = 256
MAX_ID_CHARS = 128
MAX_LATENCY_MS = 3_600_000.0
MAX_QUOTA = 1_000_000_000

_MODES = ("none", "single", "hedge_after_delay", "race_two")
_CANCEL_RULE = "first_success_wins_cancel_loser_immediately"
_BOTH_FAIL_RULE = "both_legs_failed_no_third_request"


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value, lo, hi):
    """Return float(value) if a finite number in [lo, hi], else None."""
    if not _is_number(value):
        return None
    out = float(value)
    if not math.isfinite(out) or out < lo or out > hi:
        return None
    return out


def _model_id(candidate):
    for key in ("model", "model_id", "id"):
        value = candidate.get(key)
        if isinstance(value, str) and value.strip():
            value = value.strip()
            if len(value) <= MAX_ID_CHARS and all(
                    ch.isprintable() and not ch.isspace() for ch in value):
                return value
            return None
    return None


def _is_local(candidate) -> bool:
    if candidate.get("local") is True:
        return True
    location = candidate.get("location")
    return isinstance(location, str) and location.strip().lower() == "local"


def _normalise_privacy(task) -> str:
    value = task.get("privacy") or task.get("privacy_class")
    if isinstance(value, str):
        value = value.strip().lower().replace("-", "_").replace(" ", "_")
        if value in ("public", "remote_ok", "standard"):
            return "public"
        if value in ("private", "local_only", "local"):
            return "private"
    # Unknown privacy fails closed to local-only.
    return "private"


def _candidate_view(candidate):
    """Extract planning fields; unknown stats stay None (never guessed)."""
    p50 = _finite(candidate.get("p50_ms"), 0.0, MAX_LATENCY_MS)
    p95 = _finite(candidate.get("p95_ms"), 0.0, MAX_LATENCY_MS)
    if p50 is not None and p50 == 0.0:
        p50 = None
    if p95 is not None and p95 == 0.0:
        p95 = None
    if p50 is not None and p95 is not None and p95 < p50:
        p50 = p95 = None  # contradictory observations: unknown, no hedge
    error = _finite(candidate.get("error_rate"), 0.0, 1.0)
    quota = None
    raw_quota = candidate.get("quota_remaining")
    if _is_number(raw_quota) and math.isfinite(float(raw_quota)) \
            and float(raw_quota) == int(float(raw_quota)) \
            and 0 <= float(raw_quota) <= MAX_QUOTA:
        quota = int(float(raw_quota))
    unlimited = candidate.get("quota_unlimited") is True and _is_local(candidate)
    return {
        "model": _model_id(candidate),
        "local": _is_local(candidate),
        "proven_free": candidate.get("proven_free") is True,
        "p50_ms": p50,
        "p95_ms": p95,
        "error_rate": error,
        "quota_remaining": quota,
        "quota_unlimited": unlimited,
    }


def _stats_known(view) -> bool:
    return (view["p50_ms"] is not None and view["p95_ms"] is not None
            and view["error_rate"] is not None
            and (view["quota_remaining"] is not None or view["quota_unlimited"]))


def _expected_ms(view) -> float:
    """Rough mean latency from two quantiles (planning estimate only)."""
    return 0.65 * view["p50_ms"] + 0.35 * view["p95_ms"]


def _quota_ok_for_hedge(view, reserve: int) -> bool:
    if view["quota_unlimited"]:
        return True
    return view["quota_remaining"] is not None \
        and view["quota_remaining"] > reserve


def _plan(mode, primary, hedge, *, delay_ms=None, expected_ms=None,
          saving_ms=0.0, expected_requests=0.0, max_requests=0,
          excluded=(), eligible_count=0, reasons=()):
    return {
        "mode": mode,
        "primary": primary["model"] if primary else None,
        "hedge": hedge["model"] if hedge else None,
        "hedge_delay_ms": round(delay_ms, 1) if delay_ms is not None else None,
        "cancel_loser_rule": _CANCEL_RULE if hedge else None,
        "both_fail_rule": _BOTH_FAIL_RULE if hedge else None,
        "expected_latency_ms": round(expected_ms, 1)
        if expected_ms is not None else None,
        "expected_latency_saving_ms": round(max(0.0, saving_ms), 1),
        "quota_cost_requests": round(expected_requests, 3),
        "max_quota_cost_requests": max_requests,
        "eligible_count": eligible_count,
        "excluded": list(excluded),
        "reasons": list(reasons),
    }


def plan_hedged_request(task, candidates, options=None) -> dict:
    """Plan one request.  Pure function over plain dicts; sends nothing."""
    task = task if isinstance(task, dict) else {}
    options = options if isinstance(options, dict) else {}
    privacy = _normalise_privacy(task)
    deadline = _finite(task.get("deadline_ms"), 0.0, MAX_LATENCY_MS)
    if deadline == 0.0:
        deadline = None
    priority = task.get("priority")
    priority = priority.strip().lower() if isinstance(priority, str) else "normal"
    if priority not in ("low", "normal", "high"):
        priority = "normal"

    reserve_raw = options.get("quota_reserve", 1)
    reserve = int(reserve_raw) if _is_number(reserve_raw) \
        and math.isfinite(float(reserve_raw)) and 0 <= float(reserve_raw) <= 1000 \
        else 1
    min_saving = _finite(options.get("min_saving_ms", 100.0), 0.0, MAX_LATENCY_MS)
    if min_saving is None:
        min_saving = 100.0

    if not isinstance(candidates, (list, tuple)):
        candidates = []
    excluded = []
    eligible = []
    seen = set()
    for candidate in list(candidates)[:MAX_CANDIDATES]:
        if not isinstance(candidate, dict):
            excluded.append({"model": None, "reason": "not_an_object"})
            continue
        view = _candidate_view(candidate)
        model = view["model"]
        if model is None:
            excluded.append({"model": None, "reason": "invalid_model_id"})
        elif model in seen:
            excluded.append({"model": model, "reason": "duplicate_model"})
        elif not view["proven_free"]:
            excluded.append({"model": model, "reason": "not_proven_free"})
        elif privacy == "private" and not view["local"]:
            excluded.append({"model": model, "reason": "private_task_remote_model"})
        elif view["quota_remaining"] == 0 and not view["quota_unlimited"]:
            excluded.append({"model": model, "reason": "quota_exhausted"})
        else:
            eligible.append(view)
        if model is not None:
            seen.add(model)
    if len(candidates) > MAX_CANDIDATES:
        excluded.append({"model": None, "reason": "candidate_limit_exceeded"})

    if not eligible:
        return _plan("none", None, None, excluded=excluded,
                     reasons=["no_eligible_proven_free_candidate"])

    primary = eligible[0]  # routing order decides the primary leg
    single_expected = _expected_ms(primary) if _stats_known(primary) else None

    def single(reason):
        return _plan("single", primary, None, expected_ms=single_expected,
                     expected_requests=1.0, max_requests=1,
                     excluded=excluded, eligible_count=len(eligible),
                     reasons=[reason])

    if len(eligible) == 1:
        return single("only_one_eligible_candidate")
    if priority == "low":
        return single("low_priority_preserves_quota")
    if not _stats_known(primary):
        return single("primary_latency_error_or_quota_unknown_no_hedge")

    # Best hedge leg: known stats, quota beyond the reserve, error rate not
    # hopeless, fastest expected completion (routing order breaks ties).
    hedge_candidates = [
        v for v in eligible[1:]
        if _stats_known(v) and _quota_ok_for_hedge(v, reserve)
        and v["error_rate"] < 0.9
    ]
    if not hedge_candidates:
        return single("no_hedge_candidate_with_known_stats_and_quota_headroom")
    hedge = min(hedge_candidates,
                key=lambda v: (_expected_ms(v) / max(0.05, 1.0 - v["error_rate"]),
                               eligible.index(v)))

    p_exp, h_exp = _expected_ms(primary), _expected_ms(hedge)
    spread = primary["p95_ms"] - primary["p50_ms"]
    # Fire the hedge once the primary is into its tail (~p75 estimate).
    delay = primary["p50_ms"] + 0.5 * spread
    # P(primary still running at delay), linear between p50 and p95, plus
    # the chance it errors (an early error fires the hedge immediately).
    tail_prob = 0.5 - 0.45 * ((delay - primary["p50_ms"]) / spread) \
        if spread > 0 else 0.05
    fire_prob = min(1.0, tail_prob + primary["error_rate"] * (1.0 - tail_prob))

    # Tail-scenario saving: primary lands at p95 vs hedge started at delay
    # landing at its p50; weighted by how often the hedge actually fires.
    tail_saving = max(0.0, primary["p95_ms"] - (delay + hedge["p50_ms"]))
    hedge_saving = fire_prob * tail_saving
    # Race saving: faster expected leg wins, plus error-avoidance value.
    race_saving = max(0.0, p_exp - min(p_exp, h_exp)) \
        + primary["error_rate"] * (1.0 - hedge["error_rate"]) * p_exp * 0.5

    saving_floor = min_saving if priority == "normal" else min_saving * 0.5
    quota_ample = hedge["quota_unlimited"] or hedge["quota_remaining"] >= 10
    deadline_miss = deadline is not None and primary["p95_ms"] > deadline
    hedge_meets_deadline = deadline is not None \
        and delay + hedge["p95_ms"] <= deadline

    # Racing always spends both requests, so speed alone never justifies
    # it: only primary unreliability, a deadline the delayed hedge would
    # miss, or an explicitly high-priority task with a much faster leg.
    race = quota_ample and race_saving >= saving_floor and (
        primary["error_rate"] >= 0.20
        or (priority == "high" and h_exp <= 0.6 * p_exp)
        or (deadline_miss and hedge["p95_ms"] <= deadline
            and delay + hedge["p50_ms"] > deadline))
    if race:
        expected = min(p_exp, h_exp) * (1.0 - primary["error_rate"]
                                        * hedge["error_rate"])
        return _plan("race_two", primary, hedge, delay_ms=0.0,
                     expected_ms=expected, saving_ms=race_saving,
                     expected_requests=2.0, max_requests=2,
                     excluded=excluded, eligible_count=len(eligible),
                     reasons=["primary_error_or_latency_justifies_racing",
                              "quota_headroom_ample"])

    tail_risky = primary["p95_ms"] >= 1.8 * primary["p50_ms"] \
        or spread >= 500.0 or primary["error_rate"] >= 0.10 \
        or (deadline_miss and hedge_meets_deadline)
    if tail_risky and hedge_saving >= saving_floor:
        expected = p_exp - hedge_saving
        return _plan("hedge_after_delay", primary, hedge, delay_ms=delay,
                     expected_ms=expected, saving_ms=hedge_saving,
                     expected_requests=1.0 + fire_prob, max_requests=2,
                     excluded=excluded, eligible_count=len(eligible),
                     reasons=["primary_tail_latency_or_error_risk",
                              "hedge_quota_above_reserve"])

    return single("expected_saving_below_threshold")


def plan(payload) -> dict:
    """Plan from one payload dict: {task, candidates, options?}."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    return plan_hedged_request(payload.get("task"), payload.get("candidates"),
                               payload.get("options"))


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out


def _reject_constant(name):
    raise ValueError(f"non-finite constant not allowed: {name}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv in (["-h"], ["--help"]):
        print(__doc__.strip().splitlines()[-4])
        print("Reads {task, candidates, options?} JSON from stdin, "
              "writes the plan JSON to stdout.")
        return 0
    if argv:
        print(json.dumps({"error": "usage: no arguments; JSON on stdin"}),
              file=sys.stderr)
        return 2
    try:
        payload = json.loads(sys.stdin.read(),
                             object_pairs_hook=_strict_object,
                             parse_constant=_reject_constant)
        result = plan(payload)
    except (ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
