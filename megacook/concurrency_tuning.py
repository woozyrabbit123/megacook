"""Offline concurrency tuning from observed per-level performance.

megacook can size the whole rig (:mod:`megacook.resources`) and order
providers adaptively (:mod:`megacook.routing`, :mod:`megacook.store`), but
nothing answered "how many workers should *this* provider/model run?" from
evidence.  This module composes those APIs over caller-supplied observations
(latency / throughput / errors measured at each concurrency level) and
recommends an optimal worker count per provider/model:

* goodput (throughput discounted by the error rate) is compared across
  levels, and the recommendation is the *knee*: the smallest level within
  ``knee_gain`` of the best goodput, so workers past the point of
  diminishing returns are not recommended;
* levels whose error rate exceeds ``max_error_rate`` (or whose latency
  exceeds an optional budget) are ineligible however fast they look;
* thin evidence (fewer than two adequately-sampled levels) holds the
  current count instead of guessing;
* hard caps always win: the provider's configured ``max_concurrency``
  (zai stays 1, as config validation requires), the rig ceiling from
  ``resources.plan`` allocated across models, routing task exclusions, and
  a demoted/unavailable store state, which may hold or decrease but never
  increase.

It executes nothing: no network, no files, no subprocess, no store writes
(only the read-only ``provider_health``/``status`` hints), and it changes
no configuration.  Applying a recommendation is the caller's decision.
"""
from __future__ import annotations

import math

from . import resources as resources_mod
from .routing import TASK_CLASSES, provider_allows
from .store import model_key

MAX_OBSERVATIONS = 10_000
MAX_WORKERS = 64
_MAX_NAME = 256
_MAX_SAMPLES = 10 ** 9
_MAX_LATENCY = 86_400.0
_MAX_THROUGHPUT = 1e6


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(value, low, high):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high)


def _name(value, *, allow_slash):
    if not isinstance(value, str) or not value or len(value) > _MAX_NAME:
        return None
    if value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        return None
    if not allow_slash and "/" in value:
        return None
    return value


def _parse_row(row):
    """One observation -> normalised dict, or None if malformed."""
    if not isinstance(row, dict):
        return None
    provider = _name(row.get("provider"), allow_slash=False)
    model = _name(row.get("model"), allow_slash=True)
    workers = row.get("concurrency", row.get("workers"))
    samples = row.get("samples", row.get("requests"))
    if provider is None or model is None:
        return None
    if not _is_int(workers) or not 1 <= workers <= MAX_WORKERS:
        return None
    if not _is_int(samples) or not 0 <= samples <= _MAX_SAMPLES:
        return None
    errors = row.get("errors")
    if errors is None and row.get("error_rate") is not None:
        rate = row["error_rate"]
        if not _finite(rate, 0.0, 1.0):
            return None
        errors = round(rate * samples)
    if errors is None:
        errors = 0
    if not _is_int(errors) or not 0 <= errors <= samples:
        return None
    latency = row.get("mean_latency_seconds", row.get("latency_seconds"))
    if latency is not None and not _finite(latency, 1e-9, _MAX_LATENCY):
        return None
    throughput = row.get("throughput_per_second", row.get("throughput"))
    if throughput is not None and not _finite(throughput, 0.0, _MAX_THROUGHPUT):
        return None
    if throughput is None:
        if latency is None:
            return None
        # Little's law: a saturated pool of `workers` finishing a job every
        # `latency` seconds completes workers/latency jobs per second.
        throughput = workers / float(latency)
    return {"provider": provider, "model": model, "workers": workers,
            "samples": samples, "errors": errors,
            "latency": float(latency) if latency is not None else None,
            "throughput": float(throughput)}


def _aggregate(rows):
    """Group parsed rows by (provider, model, workers), sample-weighted."""
    groups = {}
    for row in rows:
        key = (row["provider"], row["model"])
        level = groups.setdefault(key, {}).setdefault(
            row["workers"], {"workers": row["workers"], "samples": 0,
                             "errors": 0, "throughput_weighted": 0.0,
                             "latency_weighted": 0.0, "latency_samples": 0})
        level["samples"] += row["samples"]
        level["errors"] += row["errors"]
        # Weight strictly by samples: a zero-sample row carries no evidence
        # and must not poison a sampled level's throughput/latency.  It is
        # kept only in the unweighted fallback for wholly unsampled levels,
        # which thin-sample rules then hold anyway.
        level["throughput_weighted"] += row["throughput"] * row["samples"]
        level["_throughput_sum"] = level.get("_throughput_sum", 0.0) + row["throughput"]
        level["_rows"] = level.get("_rows", 0) + 1
        if row["latency"] is not None:
            level["latency_weighted"] += row["latency"] * row["samples"]
            level["latency_samples"] += row["samples"]
            level["_latency_sum"] = level.get("_latency_sum", 0.0) + row["latency"]
            level["_latency_rows"] = level.get("_latency_rows", 0) + 1
    return groups


def _levels(raw_levels, *, min_samples, max_error_rate, latency_budget):
    levels = []
    for workers in sorted(raw_levels):
        raw = raw_levels[workers]
        samples, errors = raw["samples"], raw["errors"]
        error_rate = errors / samples if samples else 0.0
        throughput = (raw["throughput_weighted"] / samples if samples
                      else raw["_throughput_sum"] / raw["_rows"])
        if raw["latency_samples"]:
            latency = raw["latency_weighted"] / raw["latency_samples"]
        elif raw.get("_latency_rows"):
            latency = raw["_latency_sum"] / raw["_latency_rows"]
        else:
            latency = None
        goodput = throughput * (1.0 - error_rate)
        eligible = (samples >= min_samples and error_rate <= max_error_rate
                    and (latency_budget is None
                         or (latency is not None and latency <= latency_budget)))
        levels.append({
            "workers": workers, "samples": samples, "errors": errors,
            "error_rate": round(error_rate, 6),
            "mean_latency_seconds": round(latency, 6) if latency is not None else None,
            "throughput_per_second": round(throughput, 6),
            "goodput_per_second": round(goodput, 6),
            "goodput_per_worker": round(goodput / workers, 6),
            "eligible": eligible,
            "_goodput": goodput,
        })
    return levels


def _provider_cap(cfg, provider):
    if provider == "zai":
        return 1  # config validation hard-requires max_concurrency == 1
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    entry = providers.get(provider) if isinstance(providers, dict) else None
    entry = entry or {}
    cap = entry.get("max_concurrency") if isinstance(entry, dict) else None
    if cap is None:
        return None
    if not _is_int(cap) or not 1 <= cap <= 8:
        return 1  # malformed cap fails closed, never widens concurrency
    return cap


def _task_allowed(cfg, provider, task):
    # routing.provider_allows assumes a validated cfg; a malformed one
    # fails closed (excluded) instead of crashing or silently allowing.
    if not isinstance(cfg, dict) or not isinstance(cfg.get("providers"), dict):
        return False
    try:
        return bool(provider_allows(cfg, provider, task))
    except Exception:
        return False


def _current_workers(current, provider, model):
    if not isinstance(current, dict):
        return 1
    for key in ((provider, model), model_key(provider, model)):
        if key in current:
            value = current[key]
            return value if _is_int(value) and 0 <= value <= MAX_WORKERS else 1
    return 1


def _resource_ceiling(resource_facts, resource_plan):
    plan = resource_plan
    if plan is None and resource_facts is not None:
        try:
            plan = resources_mod.plan(resource_facts)
        except Exception:
            return 0  # unusable facts: fail closed, recommend nothing
    if plan is None:
        return None
    ceiling = plan.get("max_workers") if isinstance(plan, dict) else None
    if not _is_int(ceiling) or ceiling < 0:
        return 0  # a malformed ceiling fails closed
    return min(ceiling, MAX_WORKERS)


def _store_holds(store, pairs):
    """Read-only store hints -> {(provider, model): [reason, ...]}.

    A demoted provider or an unavailable model may hold/decrease but never
    increase.  Any read failure fails closed the same way.
    """
    holds = {}
    if store is None:
        return holds
    health = {}
    try:
        health = store.provider_health(sorted({p for p, _ in pairs}))
        if not isinstance(health, dict):
            raise TypeError("provider_health must return a dict")
    except Exception:
        health = {}
        for pair in pairs:
            holds.setdefault(pair, []).append("store_unavailable_hold")
    for provider, model in pairs:
        entry = health.get(provider)
        if isinstance(entry, dict) and entry.get("demoted"):
            holds.setdefault((provider, model), []).append("store_demoted_hold")
        try:
            available = store.status(provider, model).get("available")
        except Exception:
            available = False
        if not available and "store_unavailable_hold" not in holds.get((provider, model), []):
            holds.setdefault((provider, model), []).append("store_unavailable_hold")
    return holds


def _allocate(recommendations, ceiling):
    """Scale recommendations down to the rig ceiling, deterministically."""
    if ceiling is None:
        return
    active = [r for r in recommendations if r["recommended_workers"] > 0]
    total = sum(r["recommended_workers"] for r in active)
    if total <= ceiling:
        return
    if ceiling < len(active):
        ranked = sorted(active, key=lambda r: (-r["_best_goodput_per_worker"], r["key"]))
        keep = {id(r) for r in ranked[:ceiling]}
        for r in active:
            r["recommended_workers"] = 1 if id(r) in keep else 0
            r["reasons"].append("resource_ceiling")
        return
    scaled = []
    for r in active:
        exact = r["recommended_workers"] * ceiling / total
        floor = max(1, int(exact))
        scaled.append([r, floor, exact - int(exact)])
    remainder = ceiling - sum(s[1] for s in scaled)
    for entry in sorted(scaled, key=lambda s: (-s[2], s[0]["key"])):
        if remainder <= 0:
            break
        if entry[1] < entry[0]["recommended_workers"]:
            entry[1] += 1
            remainder -= 1
    # Floors of 1 can overshoot when many models sit just above the ceiling;
    # trim the least efficient first, never below 1.
    while sum(s[1] for s in scaled) > ceiling:
        candidates = [s for s in scaled if s[1] > 1]
        if not candidates:
            break
        victim = min(candidates,
                     key=lambda s: (s[0]["_best_goodput_per_worker"], s[0]["key"]))
        victim[1] -= 1
    for r, value, _frac in scaled:
        if value < r["recommended_workers"]:
            r["reasons"].append("resource_ceiling")
        r["recommended_workers"] = value


def recommend_concurrency(observations, *, current=None, cfg=None, task=None,
                          store=None, resource_facts=None, resource_plan=None,
                          min_samples=20, min_levels=2, max_error_rate=0.05,
                          knee_gain=0.10, latency_budget_seconds=None):
    """Recommend workers per provider/model from observed levels. Pure/offline."""
    if isinstance(observations, (str, bytes, dict)) or observations is None:
        raise ValueError("observations must be an iterable of observation dicts")
    if not _is_int(min_samples) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if not _is_int(min_levels) or min_levels < 1:
        raise ValueError("min_levels must be a positive integer")
    if not _finite(max_error_rate, 0.0, 1.0):
        raise ValueError("max_error_rate must be within [0, 1]")
    if not _finite(knee_gain, 0.0, 1.0):
        raise ValueError("knee_gain must be within [0, 1]")
    if latency_budget_seconds is not None and not _finite(
            latency_budget_seconds, 1e-9, _MAX_LATENCY):
        raise ValueError("latency_budget_seconds must be positive and finite")
    if task is not None and task not in TASK_CLASSES:
        raise ValueError(f"unknown task class {task!r}")

    rows, rejected = [], 0
    for index, row in enumerate(observations):
        if index >= MAX_OBSERVATIONS:
            rejected += 1
            break  # bounded: never drain an unbounded iterable
        parsed = _parse_row(row)
        if parsed is None:
            rejected += 1
        else:
            rows.append(parsed)

    groups = _aggregate(rows)
    pairs = sorted(groups)
    holds = _store_holds(store, pairs)
    ceiling = _resource_ceiling(resource_facts, resource_plan)

    recommendations = []
    for provider, model in pairs:
        levels = _levels(groups[(provider, model)], min_samples=min_samples,
                         max_error_rate=max_error_rate,
                         latency_budget=latency_budget_seconds)
        current_workers = _current_workers(current, provider, model)
        sampled = [l for l in levels if l["samples"] >= min_samples]
        eligible = [l for l in levels if l["eligible"]]
        reasons = []
        knee = None
        best_per_worker = max((l["_goodput"] / l["workers"] for l in eligible),
                              default=0.0)

        if task is not None and cfg is not None and not _task_allowed(cfg, provider, task):
            recommended, confidence = 0, "high"
            reasons.append("excluded_for_task")
        elif len(sampled) < min_levels:
            recommended, confidence = current_workers, "low"
            reasons.append("thin_samples_hold")
        elif not eligible:
            # Every adequately-sampled level fails the error/latency gate:
            # back off to the smallest measured level rather than hold a
            # count that is demonstrably failing.
            recommended = min(l["workers"] for l in sampled)
            confidence = "medium"
            reasons.append("no_eligible_level_backoff")
        else:
            best_goodput = max(l["_goodput"] for l in eligible)
            knee = min(l["workers"] for l in eligible
                       if l["_goodput"] >= (1.0 - knee_gain) * best_goodput)
            recommended = knee
            total_samples = sum(l["samples"] for l in eligible)
            confidence = ("high" if len(eligible) >= 3
                          and total_samples >= 4 * min_samples else "medium")
            if knee < max(l["workers"] for l in eligible):
                reasons.append("diminishing_returns_knee")
            else:
                reasons.append("best_measured_goodput")

        cap = _provider_cap(cfg, provider)
        if cap is not None and recommended > cap:
            recommended = cap
            reasons.append("provider_cap")
        for reason in holds.get((provider, model), []):
            if recommended > current_workers:
                recommended = current_workers
            if reason not in reasons:
                reasons.append(reason)

        recommendations.append({
            "provider": provider, "model": model,
            "key": model_key(provider, model),
            "current_workers": current_workers,
            "recommended_workers": recommended,
            "knee_workers": knee,
            "confidence": confidence,
            "reasons": reasons,
            "provider_cap": cap,
            "levels": levels,
            "_best_goodput_per_worker": best_per_worker,
        })

    _allocate(recommendations, ceiling)
    for r in recommendations:
        del r["_best_goodput_per_worker"]
        for level in r["levels"]:
            del level["_goodput"]
        if "excluded_for_task" in r["reasons"]:
            r["action"] = "exclude"
        elif r["recommended_workers"] > r["current_workers"]:
            r["action"] = "increase"
        elif r["recommended_workers"] < r["current_workers"]:
            r["action"] = "decrease"
        else:
            r["action"] = "hold"

    return {
        "executed": False,
        "recommendations": recommendations,
        "total_recommended_workers": sum(
            r["recommended_workers"] for r in recommendations),
        "resource_ceiling": ceiling,
        "rejected_observations": rejected,
    }
