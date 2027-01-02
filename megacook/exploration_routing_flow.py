"""Offline explore/exploit allocation planner for free-model routing.

Quality-aware ordering (``quality.py``) deliberately gives under-measured
models the neutral prior, so a newly added proven-free model may never earn
enough samples to be trusted.  This planner answers the complementary,
purely offline question: *of the next N jobs, how many may be spent probing
under-measured models, and which ones, without ever breaking the £0 wall?*

It composes three plain-dict shapes callers already have:

- quality scores: ``{"id"/"model", "quality_mean"/"quality", "samples"}``
  (the ``QualityStore.summary`` shape works as-is),
- routing order: an optional ``routing_order`` id list (or a per-row
  ``routing_rank``), used only to break exact ties deterministically,
- quota shapes: per-row ``quota_remaining`` or a ``quotas`` mapping whose
  values are ints or ``{"remaining": int}`` dicts.

Safety invariants (fail closed, mirroring the router's gates):

- Exploration only ever targets models that are *proven free* (explicit
  ``proven_free``/``free`` true, or a free cost class), known, explicitly
  ``private_safe``, under-measured, and with quota remaining.  Paid,
  unknown-cost, unknown, or private-unsafe models receive zero probes;
  paid/unknown-cost models receive no allocation at all.
- Unknown quota means zero allocation, never "unlimited".
- Exploration is hard-capped: ``floor(total_jobs * cap_percent / 100)``,
  further limited by ``exploration_budget_jobs`` when given, by each
  model's probe need, and by its quota.  The cap is never rounded up.
- Deterministic: no randomness, no network, no clock.  Exact ties break by
  routing rank, then model id, so input order cannot change the plan.
- Ids and scores only: unknown row fields (prompts, responses, ...) are
  ignored and never echoed into the plan.

UCB ranking uses a smoothed bonus so zero-sample models stay finite:
``ucb = mean + c * sqrt(ln(total_samples + 2) / (samples + 1))`` where the
mean is the neutral 0.5 prior until a model has at least one sample (a
claimed quality with zero samples is reported but never trusted).  Probes
are dealt round-robin in UCB order for breadth; exploit jobs go greedily
in measured-mean order, each model capped by quota minus its probes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

PRIOR_QUALITY = 0.5
DEFAULT_TOTAL_JOBS = 100
DEFAULT_CAP_PERCENT = 10.0
DEFAULT_CONFIDENCE_SAMPLES = 30
DEFAULT_COEFFICIENT = 1.0

_FREE_WORDS = {"free", "proven_free", "proven-free", "zero_cost", "zero-cost"}
_PAID_WORDS = {"paid", "metered", "billed", "payg", "pay_as_you_go"}
_UNKNOWN_WORDS = {"unknown", "unverified", "unproven"}


class ExplorationError(ValueError):
    """Raised when planner input is invalid (never silently repaired)."""


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _int_field(value, name, *, minimum=0):
    if isinstance(value, bool) or not _is_number(value) \
            or not math.isfinite(value) or int(value) != value:
        raise ExplorationError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ExplorationError(f"{name} must be >= {minimum}")
    return value


def _float_field(value, name, *, minimum=None, maximum=None):
    if not _is_number(value) or not math.isfinite(value):
        raise ExplorationError(f"{name} must be a finite number")
    value = float(value)
    if minimum is not None and value < minimum:
        raise ExplorationError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ExplorationError(f"{name} must be <= {maximum}")
    return value


def _first(row, names):
    for name in names:
        if name in row:
            return True, row[name]
    return False, None


def _model_id(row, index):
    _, value = _first(row, ("id", "model", "model_id"))
    if not isinstance(value, str) or not value or len(value) > 200 \
            or any(ch.isspace() or ord(ch) < 32 for ch in value):
        raise ExplorationError(
            f"models[{index}]: id must be a non-empty string without whitespace")
    return value


def _quota_value(value, where):
    """Quota shape -> int, or None when explicitly unknown."""
    if value is None:
        return None
    if isinstance(value, dict):
        present, inner = _first(
            value, ("remaining", "quota_remaining", "available", "left"))
        if not present:
            raise ExplorationError(f"{where}: quota dict needs a remaining count")
        return _quota_value(inner, where)
    return _int_field(value, where)


def _cost_state(row):
    """(proven_free, paid, unknown) — explicit evidence only, fail closed."""
    words = []
    for name in ("cost_class", "cost", "pricing", "status"):
        value = row.get(name)
        if isinstance(value, str):
            words.append(value.strip().lower())
    paid = row.get("paid") is True or any(w in _PAID_WORDS for w in words)
    price = row.get("price")
    if _is_number(price) and math.isfinite(price):
        if price > 0:
            paid = True
        elif price == 0 and not paid:
            words.append("free")
    proven = not paid and (
        row.get("proven_free") is True
        or row.get("free") is True
        or row.get("is_free") is True
        or any(w in _FREE_WORDS for w in words)
    )
    unknown = row.get("known") is False or any(w in _UNKNOWN_WORDS for w in words)
    return proven, paid, unknown


def _normalise(row, index, quotas, routing_ranks):
    if not isinstance(row, dict):
        raise ExplorationError(f"models[{index}] must be an object")
    mid = _model_id(row, index)

    _, quality = _first(row, ("quality_mean", "quality", "mean", "score"))
    if quality is not None:
        quality = _float_field(quality, f"{mid}: quality_mean",
                               minimum=0.0, maximum=1.0)
    present, samples = _first(row, ("samples", "sample_count", "n"))
    samples = _int_field(samples, f"{mid}: samples") if present else 0

    if quotas is not None and mid in quotas:
        quota = _quota_value(quotas[mid], f"{mid}: quota")
    else:
        present, raw_quota = _first(
            row, ("quota_remaining", "quota", "remaining"))
        quota = _quota_value(raw_quota, f"{mid}: quota") if present else None

    present, rank = _first(row, ("routing_rank", "rank", "order"))
    if present and rank is not None:
        rank = _int_field(rank, f"{mid}: routing_rank")
    elif mid in routing_ranks:
        rank = routing_ranks[mid]
    else:
        rank = None

    proven_free, paid, unknown = _cost_state(row)
    private_safe = any(row.get(name) is True for name in
                       ("private_safe", "privacy_safe", "private_ok"))
    return {
        "id": mid,
        "reported_quality_mean": quality,
        # A claimed mean with zero samples is not evidence: use the prior.
        "quality_mean": quality if (quality is not None and samples > 0)
                        else PRIOR_QUALITY,
        "samples": samples,
        "quota_remaining": quota,
        "routing_rank": rank,
        "proven_free": proven_free,
        "paid": paid,
        "unknown": unknown,
        "private_safe": private_safe,
    }


def _tie_key(row):
    rank = row["routing_rank"]
    return (rank is None, rank if rank is not None else 0, row["id"])


def plan_exploration(models, *, total_jobs=DEFAULT_TOTAL_JOBS,
                     exploration_cap_percent=DEFAULT_CAP_PERCENT,
                     exploration_budget_jobs=None,
                     confidence_samples=DEFAULT_CONFIDENCE_SAMPLES,
                     exploration_coefficient=DEFAULT_COEFFICIENT,
                     routing_order=None, quotas=None,
                     require_private_safe=False):
    """Plan probe (explore) and exploit jobs for the next ``total_jobs``.

    Returns a plain JSON-serialisable dict; see the module docstring for the
    input shapes and safety invariants.  Raises :class:`ExplorationError`
    on hostile input (NaN/Infinity, booleans as numbers, negative or
    fractional counts, duplicate ids, cap outside 0..100).
    """
    total_jobs = _int_field(total_jobs, "total_jobs")
    cap_percent = _float_field(exploration_cap_percent,
                               "exploration_cap_percent",
                               minimum=0.0, maximum=100.0)
    budget_jobs = None if exploration_budget_jobs is None else _int_field(
        exploration_budget_jobs, "exploration_budget_jobs")
    confidence = _int_field(confidence_samples, "confidence_samples", minimum=1)
    coefficient = _float_field(exploration_coefficient,
                               "exploration_coefficient", minimum=0.0)
    if not isinstance(require_private_safe, bool):
        raise ExplorationError("require_private_safe must be a boolean")
    if not isinstance(models, (list, tuple)):
        raise ExplorationError("models must be a list of objects")
    if quotas is not None and not isinstance(quotas, dict):
        raise ExplorationError("quotas must be an object mapping id -> remaining")

    routing_ranks = {}
    if routing_order is not None:
        if not isinstance(routing_order, (list, tuple)):
            raise ExplorationError("routing_order must be a list of model ids")
        for position, mid in enumerate(routing_order):
            if isinstance(mid, str) and mid not in routing_ranks:
                routing_ranks[mid] = position

    rows = [_normalise(row, i, quotas, routing_ranks)
            for i, row in enumerate(models)]
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ExplorationError(f"duplicate model id {row['id']!r}")
        seen.add(row["id"])

    for row in rows:
        blocked = []
        if row["paid"]:
            blocked.append("paid")
        elif not row["proven_free"]:
            blocked.append("not_proven_free")
        if row["unknown"]:
            blocked.append("unknown")
        if not row["private_safe"]:
            blocked.append("not_private_safe")
        if row["quota_remaining"] is None:
            blocked.append("quota_unknown")
        elif row["quota_remaining"] == 0:
            blocked.append("quota_exhausted")
        row["under_measured"] = row["samples"] < confidence
        if not row["under_measured"]:
            blocked.append("sufficiently_measured")
        row["exploration_blocked_reasons"] = blocked
        row["explore_eligible"] = not blocked

        excluded = [r for r in blocked if r in (
            "paid", "not_proven_free", "unknown",
            "quota_unknown", "quota_exhausted")]
        if require_private_safe and not row["private_safe"]:
            excluded.append("not_private_safe")
        row["excluded_reasons"] = excluded
        row["exploit_eligible"] = not excluded
        row["probe_jobs_needed"] = max(0, confidence - row["samples"]) \
            if row["explore_eligible"] else (
                max(0, confidence - row["samples"])
                if row["under_measured"] else 0)

    eligible = [r for r in rows if r["exploit_eligible"] or r["explore_eligible"]]
    total_samples = sum(r["samples"] for r in eligible)
    for row in rows:
        bonus = coefficient * math.sqrt(
            math.log(total_samples + 2) / (row["samples"] + 1))
        row["exploration_bonus"] = round(bonus, 6)
        row["ucb"] = round(row["quality_mean"] + bonus, 6)
        row["probe_jobs_allocated"] = 0
        row["exploit_jobs_allocated"] = 0

    ucb_rows = sorted(eligible, key=lambda r: (-r["ucb"],) + _tie_key(r))
    explore_rows = [r for r in ucb_rows if r["explore_eligible"]]
    exploit_rows = sorted(
        (r for r in rows if r["exploit_eligible"]),
        key=lambda r: (-r["quality_mean"], -r["samples"]) + _tie_key(r))

    # Hard cap: floor, never round up; budget can only lower it.
    cap_jobs = math.floor(total_jobs * cap_percent / 100.0)
    if budget_jobs is not None:
        cap_jobs = min(cap_jobs, budget_jobs)

    # Round-robin probes in UCB order: breadth before depth.
    remaining = cap_jobs
    while remaining > 0:
        progressed = False
        for row in explore_rows:
            if remaining == 0:
                break
            if row["probe_jobs_allocated"] < min(
                    row["probe_jobs_needed"], row["quota_remaining"]):
                row["probe_jobs_allocated"] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    exploration_jobs = cap_jobs - remaining

    exploit_budget = total_jobs - exploration_jobs
    for row in exploit_rows:
        if exploit_budget == 0:
            break
        room = row["quota_remaining"] - row["probe_jobs_allocated"]
        take = min(room, exploit_budget)
        row["exploit_jobs_allocated"] = take
        exploit_budget -= take
    exploit_jobs = total_jobs - exploration_jobs - exploit_budget

    def share(jobs):
        return round(100.0 * jobs / total_jobs, 6) if total_jobs else 0.0

    ordered = ucb_rows + sorted(
        (r for r in rows if r not in eligible), key=_tie_key)
    out_rows = []
    for row in ordered:
        allocated = row["probe_jobs_allocated"] + row["exploit_jobs_allocated"]
        out_rows.append({
            "id": row["id"],
            "quality_mean": row["quality_mean"],
            "reported_quality_mean": row["reported_quality_mean"],
            "samples": row["samples"],
            "quota_remaining": row["quota_remaining"],
            "routing_rank": row["routing_rank"],
            "proven_free": row["proven_free"],
            "private_safe": row["private_safe"],
            "under_measured": row["under_measured"],
            "ucb": row["ucb"],
            "exploration_bonus": row["exploration_bonus"],
            "explore_eligible": row["explore_eligible"],
            "exploit_eligible": row["exploit_eligible"],
            "exploration_blocked_reasons": row["exploration_blocked_reasons"],
            "excluded_reasons": row["excluded_reasons"],
            "probe_jobs_needed": row["probe_jobs_needed"],
            "probe_jobs_allocated": row["probe_jobs_allocated"],
            "exploit_jobs_allocated": row["exploit_jobs_allocated"],
            "total_jobs_allocated": allocated,
            "exploration_share_percent": share(row["probe_jobs_allocated"]),
            "allocation_share_percent": share(allocated),
        })

    return {
        "total_jobs": total_jobs,
        "exploration_cap_percent": cap_percent,
        "exploration_budget_cap_jobs": cap_jobs,
        "exploration_jobs": exploration_jobs,
        "exploration_share_percent": share(exploration_jobs),
        "exploit_jobs": exploit_jobs,
        "unallocated_jobs": total_jobs - exploration_jobs - exploit_jobs,
        "confidence_samples": confidence,
        "exploration_coefficient": coefficient,
        "require_private_safe": require_private_safe,
        "ucb_ranking": [r["id"] for r in ucb_rows],
        "exploration_order": [r["id"] for r in explore_rows],
        "exploit_order": [r["id"] for r in exploit_rows],
        "allocations": {
            r["id"]: {
                "probe_jobs": r["probe_jobs_allocated"],
                "exploit_jobs": r["exploit_jobs_allocated"],
                "total_jobs": r["probe_jobs_allocated"]
                              + r["exploit_jobs_allocated"],
            } for r in out_rows
        },
        "excluded": [
            {"id": r["id"], "reasons": r["excluded_reasons"]}
            for r in out_rows if r["excluded_reasons"]
        ],
        "models": out_rows,
    }


def _reject_constant(value):
    raise ExplorationError(f"non-finite JSON value {value!r} is not allowed")


_INPUT_KEYS = {
    "models", "total_jobs", "exploration_cap_percent", "cap_percent",
    "exploration_budget_jobs", "budget_jobs", "confidence_samples",
    "exploration_coefficient", "coefficient", "routing_order", "quotas",
    "require_private_safe",
}


def _plan_from_payload(payload, overrides):
    if isinstance(payload, list):
        payload = {"models": payload}
    if not isinstance(payload, dict):
        raise ExplorationError("input must be a list of models or an object")
    unknown = set(payload) - _INPUT_KEYS
    if unknown:
        raise ExplorationError(f"unknown input field(s) {sorted(unknown)}")
    if "models" not in payload:
        raise ExplorationError("input object needs a models list")
    kwargs = {}
    aliases = {
        "total_jobs": "total_jobs",
        "exploration_cap_percent": "exploration_cap_percent",
        "cap_percent": "exploration_cap_percent",
        "exploration_budget_jobs": "exploration_budget_jobs",
        "budget_jobs": "exploration_budget_jobs",
        "confidence_samples": "confidence_samples",
        "exploration_coefficient": "exploration_coefficient",
        "coefficient": "exploration_coefficient",
        "routing_order": "routing_order",
        "quotas": "quotas",
        "require_private_safe": "require_private_safe",
    }
    for key, target in aliases.items():
        if key in payload:
            kwargs[target] = payload[key]
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return plan_exploration(payload["models"], **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="exploration_routing_flow",
        description="Offline explore/exploit allocation planner (ids/scores only).")
    parser.add_argument("--input", default="-",
                        help="JSON file (list of models, or object with models/"
                             "routing_order/quotas); '-' reads stdin")
    parser.add_argument("--total-jobs", type=int, default=None)
    parser.add_argument("--cap-percent", type=float, default=None,
                        help="hard exploration cap, percent of total jobs")
    parser.add_argument("--budget-jobs", type=int, default=None,
                        help="hard exploration budget in jobs (lowers the cap)")
    parser.add_argument("--confidence-samples", type=int, default=None)
    parser.add_argument("--coefficient", type=float, default=None,
                        help="UCB exploration coefficient")
    parser.add_argument("--require-private-safe", action="store_true",
                        default=None,
                        help="exclude private-unsafe models from exploit too")
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            text = sys.stdin.read()
        else:
            with open(args.input, encoding="utf-8") as handle:
                text = handle.read()
        payload = json.loads(text, parse_constant=_reject_constant)
        plan = _plan_from_payload(payload, {
            "total_jobs": args.total_jobs,
            "exploration_cap_percent": args.cap_percent,
            "exploration_budget_jobs": args.budget_jobs,
            "confidence_samples": args.confidence_samples,
            "exploration_coefficient": args.coefficient,
            "require_private_safe": args.require_private_safe,
        })
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
