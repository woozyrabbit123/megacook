"""Offline SLO / error-budget flow with a freeze/allow rollout verdict.

This composes read-only views that already exist -- ``Store.provider_ledger``
(per-provider requests/successes/failures, mean latency and decayed recent
attempts), ``Store.provider_health`` (demotion), ``QualityStore.summary``
and the offline health checks (quota store and autoscaler heartbeat) --
into the question none of them answers alone: *is there error budget left
to roll out a change, or should changes freeze until reliability recovers?*

For a success-rate SLO the error budget is ``(1 - target) * requests``
allowed failures; ``budget_remaining`` is what is left of it and the burn
rate is the observed error rate divided by the allowed error rate (1.0 =
spending budget exactly as fast as the SLO permits, 2.0 = twice as fast).
The decayed recent window from the ledger gives a second, faster burn
signal, so a fresh outage freezes rollout even while the cumulative budget
still looks healthy.  The latency SLO is on mean latency, because that is
what the ledger records; it is not a percentile and is not presented as one.

Everything here is offline and read-only: nothing is executed, sent, probed
over the network (the router health probe is deliberately not used), or
written back.  Reports carry provider/model ids and counts only -- error
text, token counts and timestamps from the source rows are never echoed.
Unknown or corrupt input fails closed: the verdict is ``freeze`` with a
reason code, never an exception and never ``allow`` on unverifiable data.
Thin samples fail closed too: below ``min_samples`` there is no evidence a
rollout is safe, however clean the few observed requests look.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .health import check_autoscaler, check_quota

# Bounds beyond which a value is corrupt state, not a measurement.  The
# provider cap also bounds the work a planted ledger can make us do; over
# the cap we freeze rather than silently truncating providers away.
MAX_PROVIDERS = 1000
MAX_QUALITY_TARGETS = 1000
MAX_COUNT = 10 ** 15
MAX_ID_LENGTH = 128
MAX_LATENCY_SECONDS = 7 * 86400.0  # store.MAX_LATENCY_SECONDS
# provider_ledger rounds decayed recent weights to 4dp, so a rounded
# successes value can exceed the rounded attempts by a hair.
_RECENT_TOLERANCE = 0.001

REASONS = frozenset({
    "invalid_target", "no_ledger_data", "corrupt_ledger",
    "too_many_providers", "latency_unknown", "insufficient_samples",
    "error_budget_exhausted", "error_budget_low", "fast_burn",
    "recent_fast_burn", "recent_burn", "latency_slo_breach",
    "provider_breach", "provider_insufficient_samples", "provider_no_data",
    "provider_demoted", "all_providers_demoted", "provider_health_unknown",
    "health_not_ok", "health_unknown", "quality_unknown",
    "quality_insufficient", "quality_catastrophic", "quality_below_floor",
    "store_unknown", "store_unreadable", "invalid_now", "invalid_report",
})

_HEALTH_PARTS = ("quota", "autoscaler", "router")


@dataclass(frozen=True)
class SloTarget:
    """SLO thresholds.  Invalid values are not rejected here; evaluation
    fails closed with ``invalid_target`` so a bad config freezes rollout
    instead of crashing the caller."""

    success_rate: float = 0.99
    mean_latency_seconds: float = 10.0
    min_samples: int = 100
    provider_min_samples: int = 20
    freeze_burn_rate: float = 2.0
    caution_remaining_fraction: float = 0.25
    quality_floor: float = 0.7


_TARGET_FIELDS = frozenset(SloTarget.__dataclass_fields__)


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # int too large to convert to float
        return False


def _is_count(value):
    return type(value) is int and 0 <= value <= MAX_COUNT


def _is_id(value):
    return (isinstance(value, str) and 1 <= len(value) <= MAX_ID_LENGTH
            and all(ch.isprintable() and not ch.isspace() for ch in value))


def _valid_target(target):
    """Normalised SloTarget, or None if the target is unusable."""
    if target is None:
        target = SloTarget()
    elif isinstance(target, dict):
        if set(target) - _TARGET_FIELDS:
            return None
        try:
            target = SloTarget(**target)
        except TypeError:
            return None
    if not isinstance(target, SloTarget):
        return None
    if not _is_number(target.success_rate) \
            or not 0.0 < float(target.success_rate) < 1.0:
        return None
    if not _is_number(target.mean_latency_seconds) \
            or not 0.0 < float(target.mean_latency_seconds) <= MAX_LATENCY_SECONDS:
        return None
    if not _is_count(target.min_samples) or target.min_samples < 1:
        return None
    if not _is_count(target.provider_min_samples) \
            or not 1 <= target.provider_min_samples <= target.min_samples:
        return None
    if not _is_number(target.freeze_burn_rate) \
            or not 1.0 < float(target.freeze_burn_rate) <= 1000.0:
        return None
    if not _is_number(target.caution_remaining_fraction) \
            or not 0.0 <= float(target.caution_remaining_fraction) <= 1.0:
        return None
    if not _is_number(target.quality_floor) \
            or not 0.0 <= float(target.quality_floor) <= 1.0:
        return None
    return SloTarget(
        success_rate=float(target.success_rate),
        mean_latency_seconds=float(target.mean_latency_seconds),
        min_samples=int(target.min_samples),
        provider_min_samples=int(target.provider_min_samples),
        freeze_burn_rate=float(target.freeze_burn_rate),
        caution_remaining_fraction=float(target.caution_remaining_fraction),
        quality_floor=float(target.quality_floor),
    )


def _target_dict(target):
    return {
        "success_rate": target.success_rate,
        "mean_latency_seconds": target.mean_latency_seconds,
        "min_samples": target.min_samples,
        "provider_min_samples": target.provider_min_samples,
        "freeze_burn_rate": target.freeze_burn_rate,
        "caution_remaining_fraction": target.caution_remaining_fraction,
        "quality_floor": target.quality_floor,
    }


def _empty_aggregate():
    return {
        "providers": 0, "requests": 0, "successes": 0, "failures": 0,
        "success_rate": None, "error_rate": None, "error_budget": None,
        "budget_remaining": None, "budget_remaining_fraction": None,
        "burn_rate": None, "recent_attempts": None, "recent_burn_rate": None,
        "mean_latency_seconds": None, "latency_headroom_ratio": None,
    }


def _report(verdict, reasons, target, aggregate, providers, quality, health):
    return {
        "verdict": verdict,
        "rollout_allowed": verdict != "freeze",
        "reasons": reasons,
        "target": _target_dict(target) if target is not None else None,
        "aggregate": aggregate,
        "providers": providers,
        "quality": quality,
        "health": health,
    }


def _freeze(reasons, target=None):
    return _report("freeze", list(reasons), target, _empty_aggregate(),
                   [], [], None)


def _metrics(requests, successes, failures, latency, recent_attempts,
             recent_successes, target):
    """Budget/burn arithmetic for one provider or the aggregate."""
    allowed_rate = 1.0 - target.success_rate
    if requests:
        success_rate = successes / requests
        error_rate = failures / requests
        budget = allowed_rate * requests
        remaining = budget - failures
        remaining_fraction = remaining / budget
        burn = error_rate / allowed_rate
    else:
        success_rate = error_rate = budget = remaining = None
        remaining_fraction = burn = None
    if recent_attempts >= target.provider_min_samples and recent_attempts > 0:
        recent_error_rate = 1.0 - recent_successes / recent_attempts
        recent_burn = max(0.0, recent_error_rate) / allowed_rate
    else:
        recent_burn = None
    return {
        "success_rate": round(success_rate, 6) if success_rate is not None else None,
        "error_rate": round(error_rate, 6) if error_rate is not None else None,
        "error_budget": round(budget, 4) if budget is not None else None,
        "budget_remaining": round(remaining, 4) if remaining is not None else None,
        "budget_remaining_fraction": (round(remaining_fraction, 6)
                                      if remaining_fraction is not None else None),
        "burn_rate": round(burn, 6) if burn is not None else None,
        "recent_attempts": round(recent_attempts, 4),
        "recent_burn_rate": round(recent_burn, 6) if recent_burn is not None else None,
        "mean_latency_seconds": (round(latency, 6) if latency is not None else None),
        "latency_headroom_ratio": (round(target.mean_latency_seconds / latency, 6)
                                   if latency else None),
        # Unrounded values for verdict comparisons, stripped before return.
        "_remaining": remaining, "_remaining_fraction": remaining_fraction,
        "_burn": burn, "_recent_burn": recent_burn,
    }


def _judge(metrics, requests, latency, target, *, aggregate):
    """(freeze_reasons, caution_reasons) for one metrics block."""
    freeze, caution = [], []
    minimum = target.min_samples if aggregate else target.provider_min_samples
    if requests < minimum:
        if aggregate:
            freeze.append("insufficient_samples")
        return freeze, caution
    if metrics["_remaining"] is not None and metrics["_remaining"] <= 0:
        freeze.append("error_budget_exhausted")
    elif metrics["_remaining_fraction"] is not None \
            and metrics["_remaining_fraction"] < target.caution_remaining_fraction:
        caution.append("error_budget_low")
    if metrics["_burn"] is not None and metrics["_burn"] >= target.freeze_burn_rate:
        freeze.append("fast_burn")
    if metrics["_recent_burn"] is not None:
        if metrics["_recent_burn"] >= target.freeze_burn_rate:
            freeze.append("recent_fast_burn")
        elif metrics["_recent_burn"] >= 1.0:
            caution.append("recent_burn")
    if latency is not None and latency > target.mean_latency_seconds:
        freeze.append("latency_slo_breach")
    return freeze, caution


def _parse_ledger(ledger):
    """Validated provider rows, or a freeze reason string.

    Only the fields the SLO math needs are read; everything else in a row
    (error text, tokens, timestamps) is dropped here and never reported.
    """
    if not isinstance(ledger, dict):
        return "corrupt_ledger"
    if not ledger:
        return "no_ledger_data"
    if len(ledger) > MAX_PROVIDERS:
        return "too_many_providers"
    rows = []
    for provider in sorted(ledger, key=lambda k: k if isinstance(k, str) else ""):
        row = ledger[provider]
        if not _is_id(provider) or not isinstance(row, dict):
            return "corrupt_ledger"
        requests = row.get("requests")
        successes = row.get("successes")
        failures = row.get("failures")
        if not (_is_count(requests) and _is_count(successes)
                and _is_count(failures)):
            return "corrupt_ledger"
        # Store._ledger_touch maintains this invariant on every attempt.
        if successes + failures != requests:
            return "corrupt_ledger"
        latency = row.get("mean_latency_seconds")
        if requests:
            if latency is None:
                return "latency_unknown"
            if not _is_number(latency) \
                    or not 0.0 <= float(latency) <= MAX_LATENCY_SECONDS:
                return "corrupt_ledger"
            latency = float(latency)
        elif latency is not None:
            if not _is_number(latency) \
                    or not 0.0 <= float(latency) <= MAX_LATENCY_SECONDS:
                return "corrupt_ledger"
            latency = float(latency)
        recent = row.get("recent")
        if not isinstance(recent, dict):
            return "corrupt_ledger"
        attempts = recent.get("attempts")
        recent_successes = recent.get("successes")
        if not _is_number(attempts) or not _is_number(recent_successes) \
                or not 0.0 <= float(attempts) <= MAX_COUNT \
                or not 0.0 <= float(recent_successes) <= MAX_COUNT \
                or float(recent_successes) > float(attempts) + _RECENT_TOLERANCE \
                or float(attempts) > requests + _RECENT_TOLERANCE \
                or float(recent_successes) > successes + _RECENT_TOLERANCE:
            # Decayed recent weights can never exceed the cumulative counts
            # they decayed from; a larger recent window is planted dilution
            # that would mask a fast burn.
            return "corrupt_ledger"
        rows.append({
            "provider": provider, "requests": requests,
            "successes": successes, "failures": failures,
            "latency": latency, "recent_attempts": float(attempts),
            "recent_successes": min(float(recent_successes), float(attempts)),
        })
    return rows


def _parse_health(health):
    """({part: ok}, freeze_reason_or_None); status text is never echoed."""
    if not isinstance(health, dict) or not health \
            or set(health) - set(_HEALTH_PARTS):
        return None, "health_unknown"
    out = {}
    for part in _HEALTH_PARTS:
        if part not in health:
            continue
        entry = health[part]
        if not isinstance(entry, dict) or not isinstance(entry.get("ok"), bool) \
                or ("status" in entry
                    and (entry["status"] == "ok") is not entry["ok"]):
            return None, "health_unknown"
        out[part] = entry["ok"]
    if not all(out.values()):
        return out, "health_not_ok"
    return out, None


def _parse_quality(quality, target):
    """(rows, freeze_reasons); malformed summaries report no rows at all."""
    if not isinstance(quality, (list, tuple)) or not quality \
            or len(quality) > MAX_QUALITY_TARGETS:
        return [], ["quality_unknown"]
    rows, seen, reasons = [], set(), []
    for entry in quality:
        if not isinstance(entry, dict):
            return [], ["quality_unknown"]
        model, category = entry.get("model"), entry.get("category")
        score, samples = entry.get("quality"), entry.get("samples")
        effective = entry.get("effective_samples")
        catastrophic = entry.get("catastrophic")
        sufficient = entry.get("sufficient")
        if not _is_id(model) or not _is_id(category) \
                or (model, category) in seen \
                or not _is_number(score) or not 0.0 <= float(score) <= 1.0 \
                or not _is_count(samples) or not _is_count(catastrophic) \
                or catastrophic > samples \
                or not _is_number(effective) \
                or not 0.0 <= float(effective) <= MAX_COUNT \
                or float(effective) > samples + _RECENT_TOLERANCE \
                or not isinstance(sufficient, bool):
            return [], ["quality_unknown"]
        seen.add((model, category))
        rows.append({
            "model": model, "category": category,
            "quality": round(float(score), 6), "samples": samples,
            "effective_samples": round(float(effective), 4),
            "catastrophic": catastrophic, "sufficient": sufficient,
        })
        if not sufficient and "quality_insufficient" not in reasons:
            reasons.append("quality_insufficient")
        if catastrophic and "quality_catastrophic" not in reasons:
            reasons.append("quality_catastrophic")
        if float(score) < target.quality_floor \
                and "quality_below_floor" not in reasons:
            reasons.append("quality_below_floor")
    return rows, reasons


def evaluate_slo(ledger, *, target=None, health=None, provider_health=None,
                 quality=None):
    """Rollout verdict from a ``Store.provider_ledger()`` mapping.

    ``health`` (``{part: {"ok": bool}}``), ``provider_health``
    (``Store.provider_health()`` output) and ``quality`` (a list of
    ``QualityStore.summary()`` dicts) are optional gates: ``None`` means
    "not evaluated", but anything supplied must be complete and well-formed
    or the verdict freezes -- a half-known gate is an unknown gate.
    """
    parsed_target = _valid_target(target)
    if parsed_target is None:
        return _freeze(["invalid_target"])
    target = parsed_target

    rows = _parse_ledger(ledger)
    if isinstance(rows, str):
        return _freeze([rows], target)

    freeze_reasons, caution_reasons = [], []

    def add(bucket, reason):
        if reason not in bucket:
            bucket.append(reason)

    providers = []
    for row in rows:
        metrics = _metrics(row["requests"], row["successes"], row["failures"],
                           row["latency"], row["recent_attempts"],
                           row["recent_successes"], target)
        p_freeze, p_caution = _judge(metrics, row["requests"], row["latency"],
                                     target, aggregate=False)
        if row["requests"] == 0:
            verdict = "insufficient"
            p_freeze, p_caution = [], ["provider_no_data"]
            add(caution_reasons, "provider_no_data")
        elif row["requests"] < target.provider_min_samples:
            verdict = "insufficient"
            p_freeze, p_caution = [], ["provider_insufficient_samples"]
            add(caution_reasons, "provider_insufficient_samples")
        elif p_freeze:
            verdict = "freeze"
            add(freeze_reasons, "provider_breach")
            for reason in p_freeze:
                add(freeze_reasons, reason)
        elif p_caution:
            verdict = "caution"
            for reason in p_caution:
                add(caution_reasons, reason)
        else:
            verdict = "allow"
        providers.append({
            "provider": row["provider"], "verdict": verdict,
            "reasons": p_freeze + p_caution,
            "requests": row["requests"], "successes": row["successes"],
            "failures": row["failures"],
            **{k: v for k, v in metrics.items() if not k.startswith("_")},
        })

    total_requests = sum(r["requests"] for r in rows)
    total_successes = sum(r["successes"] for r in rows)
    total_failures = sum(r["failures"] for r in rows)
    weighted = [r for r in rows if r["requests"]]
    mean_latency = (sum(r["latency"] * r["requests"] for r in weighted)
                    / total_requests) if total_requests else None
    aggregate_metrics = _metrics(
        total_requests, total_successes, total_failures, mean_latency,
        sum(r["recent_attempts"] for r in rows),
        sum(r["recent_successes"] for r in rows), target)
    a_freeze, a_caution = _judge(aggregate_metrics, total_requests,
                                 mean_latency, target, aggregate=True)
    for reason in a_freeze:
        add(freeze_reasons, reason)
    for reason in a_caution:
        add(caution_reasons, reason)
    aggregate = {
        "providers": len(rows), "requests": total_requests,
        "successes": total_successes, "failures": total_failures,
        **{k: v for k, v in aggregate_metrics.items()
           if not k.startswith("_")},
    }

    health_out = None
    if health is not None:
        health_out, health_reason = _parse_health(health)
        if health_reason:
            add(freeze_reasons, health_reason)

    if provider_health is not None:
        names = {r["provider"] for r in rows}
        demoted = None
        if isinstance(provider_health, dict) \
                and set(provider_health) == names:
            demoted = []
            for name in sorted(names):
                entry = provider_health[name]
                if not isinstance(entry, dict) \
                        or not isinstance(entry.get("demoted"), bool) \
                        or ("reasons" in entry and (
                            not isinstance(entry["reasons"], list)
                            or not set(entry["reasons"])
                            <= {"rate_limits", "slow"}
                            or bool(entry["reasons"]) is not entry["demoted"])):
                    demoted = None
                    break
                if entry["demoted"]:
                    demoted.append(name)
        if demoted is None:
            add(freeze_reasons, "provider_health_unknown")
        elif len(demoted) == len(names):
            add(freeze_reasons, "all_providers_demoted")
        elif demoted:
            add(caution_reasons, "provider_demoted")

    quality_rows = []
    if quality is not None:
        quality_rows, quality_reasons = _parse_quality(quality, target)
        for reason in quality_reasons:
            add(freeze_reasons, reason)

    if freeze_reasons:
        verdict = "freeze"
    elif caution_reasons:
        verdict = "caution"
    else:
        verdict = "allow"
    return _report(verdict, freeze_reasons + caution_reasons, target,
                   aggregate, providers, quality_rows, health_out)


def _force_freeze(report, reason):
    if reason not in report["reasons"]:
        report["reasons"] = [reason] + report["reasons"]
    report["verdict"] = "freeze"
    report["rollout_allowed"] = False
    return report


def evaluate_from_store(store, *, cfg=None, target=None, quality_store=None,
                        quality_targets=(), now=None):
    """Compose the live read-only APIs into :func:`evaluate_slo`.

    Reads ``store.provider_ledger()`` and ``store.provider_health(...)``;
    with ``cfg`` also the offline quota/autoscaler health checks (never the
    router probe -- this flow sends nothing).  ``quality_targets`` is an
    iterable of ``(model, category)`` pairs read via
    ``quality_store.summary``.  Any unreadable or mismatched source freezes.
    """
    parsed_target = _valid_target(target)
    if parsed_target is None:
        return _freeze(["invalid_target"])
    if now is not None and (not _is_number(now) or float(now) < 0):
        return _freeze(["invalid_now"], parsed_target)
    if store is None or not callable(getattr(store, "provider_ledger", None)):
        return _freeze(["store_unknown"], parsed_target)
    try:
        ledger = store.provider_ledger()
    except Exception:  # noqa: BLE001 - unverifiable state freezes, detail withheld
        return _freeze(["store_unreadable"], parsed_target)

    extra_reasons = []

    provider_health = None
    if not callable(getattr(store, "provider_health", None)):
        extra_reasons.append("provider_health_unknown")
    elif isinstance(ledger, dict) and all(isinstance(k, str) for k in ledger):
        try:
            provider_health = store.provider_health(sorted(ledger))
        except Exception:  # noqa: BLE001 - as above
            extra_reasons.append("provider_health_unknown")
    # A malformed ledger freezes in evaluate_slo; provider_health stays None.

    health = None
    if cfg is not None:
        try:
            health = {"quota": check_quota(cfg, store),
                      "autoscaler": check_autoscaler(cfg, store, now=now)}
        except Exception:  # noqa: BLE001 - health checks should not raise
            extra_reasons.append("health_unknown")

    quality = None
    targets = quality_targets
    if targets is None or isinstance(targets, (str, bytes, dict)):
        extra_reasons.append("quality_unknown")
        targets = ()
    else:
        try:
            bounded = []
            for entry in targets:
                bounded.append(entry)
                if len(bounded) > MAX_QUALITY_TARGETS:
                    break
            targets = bounded
        except Exception:  # noqa: BLE001 - uniterable targets are unknown
            extra_reasons.append("quality_unknown")
            targets = ()
    if len(targets) > MAX_QUALITY_TARGETS:
        extra_reasons.append("quality_unknown")
        targets = ()
    if targets:
        pairs, seen = [], set()
        for entry in targets:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2 \
                    or not _is_id(entry[0]) or not _is_id(entry[1]) \
                    or (entry[0], entry[1]) in seen:
                pairs = None
                break
            seen.add((entry[0], entry[1]))
            pairs.append((entry[0], entry[1]))
        if pairs is None or quality_store is None \
                or not callable(getattr(quality_store, "summary", None)):
            extra_reasons.append("quality_unknown")
        else:
            quality = []
            for model, category in pairs:
                try:
                    summary = quality_store.summary(model, category, now=now)
                except Exception:  # noqa: BLE001 - as above
                    quality = None
                    extra_reasons.append("quality_unknown")
                    break
                if not isinstance(summary, dict) \
                        or summary.get("model") != model \
                        or summary.get("category") != category:
                    quality = None
                    extra_reasons.append("quality_unknown")
                    break
                quality.append(summary)

    report = evaluate_slo(ledger, target=parsed_target, health=health,
                          provider_health=provider_health, quality=quality)
    for reason in reversed(extra_reasons):
        _force_freeze(report, reason)
    return report


def format_slo_budget(report):
    """One-line ids/counts-only rendering; malformed reports freeze."""
    invalid = "slo verdict=freeze rollout_allowed=false reasons=invalid_report"
    if not isinstance(report, dict):
        return invalid
    verdict = report.get("verdict")
    reasons = report.get("reasons")
    aggregate = report.get("aggregate")
    if verdict not in ("allow", "caution", "freeze") \
            or not isinstance(reasons, list) \
            or any(r not in REASONS for r in reasons) \
            or not isinstance(aggregate, dict) \
            or not _is_count(aggregate.get("providers")) \
            or not _is_count(aggregate.get("requests")) \
            or not _is_count(aggregate.get("failures")) \
            or (verdict == "allow") is not (not reasons):
        return invalid
    burn = aggregate.get("burn_rate")
    remaining = aggregate.get("budget_remaining_fraction")
    if burn is not None and not _is_number(burn):
        return invalid
    if remaining is not None and not _is_number(remaining):
        return invalid
    return (
        f"slo verdict={verdict} "
        f"rollout_allowed={'true' if verdict != 'freeze' else 'false'} "
        f"providers={aggregate['providers']} "
        f"requests={aggregate['requests']} failures={aggregate['failures']} "
        f"burn_rate={'unknown' if burn is None else format(float(burn), '.3f')} "
        f"budget_remaining_fraction="
        f"{'unknown' if remaining is None else format(float(remaining), '.3f')} "
        f"reasons={','.join(reasons) if reasons else 'none'}"
    )
