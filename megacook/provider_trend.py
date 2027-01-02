"""Offline provider health-trend accounting over two history windows.

Existing views are snapshots: ``Store.provider_ledger`` is cumulative /
today / decayed-recent, ``Store.provider_health`` is a decayed demotion
score, and ``Store.ranking`` / ``quality`` decay per-model outcomes. None
of them answers "is this provider getting better or worse than it was?".
This module composes the existing free-only gate (``config.check_free``)
and, optionally, ``Store.provider_health`` with caller-supplied attempt
history, comparing a baseline window ``[now-2w, now-w)`` against the
recent window ``[now-w, now]`` per provider.

Invariants:
- Read-only and offline: no writes, no network, inputs never mutated.
- Free-only: evidence counts only for a configured, enabled model that
  passes ``check_free``. Paid/unconfigured/disabled evidence, and rows
  self-marked paid or priced, are blocked and counted, never echoed.
- Prompt/response/error text is never read into the report.
- Corrupt rows fail closed: they are excluded and counted, never
  repaired into a healthier-looking trend. A bad latency (NaN, inf,
  negative, oversized) drops only that latency sample; the attempt's
  success outcome still counts.
"""
from __future__ import annotations

import math
import time

from .config import ConfigError, check_free
from .store import MAX_LATENCY_SECONDS

MAX_HISTORY_ROWS = 100_000
MAX_WINDOW_SECONDS = 366 * 86400.0
# A trend signal must clear both bars to count: success rate moves at
# least ten points, or mean latency moves at least 20% and 50ms (the
# absolute floor stops a 1ms -> 2ms wobble reading as a doubling).
SUCCESS_MATERIAL = 0.10
LATENCY_MATERIAL_RATIO = 0.20
LATENCY_MATERIAL_SECONDS = 0.05
_EPS = 1e-12
_VERDICT_ORDER = {"degrading": 0, "improving": 1, "stable": 2,
                  "insufficient_data": 3}
_HEALTH_REASONS = frozenset({"rate_limits", "slow"})
_COST_FIELDS = ("cost", "cost_usd", "price", "price_usd")


class ProviderTrendError(ValueError):
    """Raised when the trend request itself is invalid (fail closed)."""


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # int too large to convert to float
        return False


def _free_models(cfg):
    """{provider: {model_id, ...}} for enabled models passing check_free."""
    if not isinstance(cfg, dict):
        raise ProviderTrendError("config must be a table")
    providers = cfg.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise ProviderTrendError("config must declare providers")
    extra = cfg.get("extra_providers")
    allowed = set(providers) | (set(extra) if isinstance(extra, dict)
                                else set())
    out = {}
    for name, spec in providers.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        if spec.get("enabled", True) is not True:
            continue  # disabled (or corrupt) provider: no evidence counts
        models = spec.get("models")
        if not isinstance(models, list):
            continue
        free = set()
        for model in models:
            if not isinstance(model, dict) \
                    or model.get("enabled", True) is not True:
                continue
            try:
                check_free(name, model, extra=allowed)
            except ConfigError:
                continue  # paid/unlisted id: blocked, never admitted
            free.add(model["id"])
        if free:
            out[name] = free
    return out


def _row_identity(row):
    """(provider, model_id) or (None, None) for a structurally bad row."""
    provider = row.get("provider")
    model = None
    for key in ("model", "model_id", "id"):
        if key in row:
            model = row[key]
            break
    if not isinstance(model, str) or not model:
        return None, None
    if provider is None and "/" in model:
        provider, model = model.split("/", 1)
    if not isinstance(provider, str) or not provider or not model:
        return None, None
    prefix = provider + "/"
    if model.startswith(prefix):
        model = model[len(prefix):]
    return (provider, model) if model else (None, None)


def _row_paid(row):
    """True when the row itself carries paid evidence (fail closed)."""
    if "free" in row and row["free"] is not True:
        return True
    if "paid" in row and row["paid"] is not False:
        return True
    for key in _COST_FIELDS:
        if key in row and not (_is_number(row[key]) and row[key] == 0):
            return True
    return False


def _row_success(row):
    for key in ("success", "ok"):
        if key in row:
            value = row[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, int) and value in (0, 1):
                return bool(value)
            return None
    return None


def _row_ts(row):
    for key in ("ts", "timestamp", "at"):
        if key in row:
            return float(row[key]) if _is_number(row[key]) else None
    return None


def _row_latency(row):
    for key in ("latency", "latency_seconds"):
        if key in row:
            value = row[key]
            if _is_number(value) and 0 <= value <= MAX_LATENCY_SECONDS:
                return float(value)
            return None
    return None


def _window():
    return {"samples": 0, "successes": 0, "latency_samples": 0,
            "latency_total": 0.0, "invalid_latency": 0, "models": set()}


def _window_out(win):
    samples = win["samples"]
    lat_n = win["latency_samples"]
    return {
        "samples": samples,
        "successes": win["successes"],
        "failures": samples - win["successes"],
        "success_rate": (round(win["successes"] / samples, 6)
                         if samples else None),
        "latency_samples": lat_n,
        "mean_latency_seconds": (round(win["latency_total"] / lat_n, 6)
                                 if lat_n else None),
        "invalid_latency": win["invalid_latency"],
    }


def _verdict(baseline, recent, min_samples):
    """(verdict, reasons, delta) from the two raw window accumulators."""
    b, r = _window_out(baseline), _window_out(recent)
    delta = {"success_rate": None, "mean_latency_seconds": None,
             "latency_ratio": None}
    if b["success_rate"] is not None and r["success_rate"] is not None:
        delta["success_rate"] = round(
            r["success_rate"] - b["success_rate"], 6)
    if b["mean_latency_seconds"] is not None \
            and r["mean_latency_seconds"] is not None:
        delta["mean_latency_seconds"] = round(
            r["mean_latency_seconds"] - b["mean_latency_seconds"], 6)
        if b["mean_latency_seconds"] > 0:
            delta["latency_ratio"] = round(
                delta["mean_latency_seconds"] / b["mean_latency_seconds"], 6)
    if b["samples"] < min_samples or r["samples"] < min_samples:
        return "insufficient_data", ["insufficient_data"], delta

    votes = 0
    reasons = []
    success_delta = delta["success_rate"]
    if success_delta >= SUCCESS_MATERIAL - _EPS:
        votes += 1
        reasons.append("success_improving")
    elif success_delta <= -SUCCESS_MATERIAL + _EPS:
        votes -= 1
        reasons.append("success_degrading")

    if b["latency_samples"] >= min_samples \
            and r["latency_samples"] >= min_samples:
        lat_delta = delta["mean_latency_seconds"]
        ratio = delta["latency_ratio"]
        material = abs(lat_delta) >= LATENCY_MATERIAL_SECONDS - _EPS and (
            ratio is None or abs(ratio) >= LATENCY_MATERIAL_RATIO - _EPS)
        if material and lat_delta > 0:
            votes -= 1
            reasons.append("latency_degrading")
        elif material and lat_delta < 0:
            votes += 1
            reasons.append("latency_improving")
    else:
        reasons.append("latency_insufficient")

    if votes > 0:
        return "improving", reasons, delta
    if votes < 0:
        return "degrading", reasons, delta
    if len([x for x in reasons if x.endswith(
            ("_improving", "_degrading"))]) >= 2:
        reasons.append("conflicting_signals")
    elif not reasons or reasons == ["latency_insufficient"]:
        reasons.append("no_material_change")
    return "stable", reasons, delta


def _health(store, providers):
    """Sanitised Store.provider_health rows, or {} if unavailable.

    A raising/corrupt store must not crash or poison the trend; health
    is context beside the verdict, never an input to it.
    """
    if store is None or not providers:
        return {}
    try:
        raw = store.provider_health(list(providers))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out = {}
    for name in providers:
        row = raw.get(name)
        if not isinstance(row, dict) or not _is_number(row.get("score")):
            continue
        reasons = row.get("reasons")
        out[name] = {
            "score": round(min(1.0, max(0.0, float(row["score"]))), 6),
            "demoted": row.get("demoted") is True,
            "reasons": sorted({x for x in reasons
                               if x in _HEALTH_REASONS})
            if isinstance(reasons, list) else [],
        }
    return out


def provider_trend(cfg, history, *, now=None, window_seconds=86400.0,
                   min_samples=3, store=None):
    """Per-provider success/latency trend: baseline vs recent window.

    ``history`` is an iterable of attempt rows (dicts with provider,
    model, ts, success, latency; ``model`` may be a combined
    ``provider/model`` key). Only rows for enabled models passing
    ``check_free`` count. Returns plain JSON-able accounting ordered
    degrading-first; configured free providers with too little history
    report ``insufficient_data`` rather than a fabricated verdict.
    """
    if now is None:
        now = time.time()
    if not _is_number(now) or now < 0:
        raise ProviderTrendError("now must be a finite non-negative number")
    if not _is_number(window_seconds) or not 0 < window_seconds \
            <= MAX_WINDOW_SECONDS:
        raise ProviderTrendError(
            "window_seconds must be finite, positive and at most a year")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) \
            or not 1 <= min_samples <= 10_000:
        raise ProviderTrendError("min_samples must be an integer in [1, 10000]")
    if isinstance(history, (str, bytes, dict)) or history is None:
        raise ProviderTrendError("history must be an iterable of attempt rows")
    try:
        iterator = iter(history)
    except TypeError:
        raise ProviderTrendError(
            "history must be an iterable of attempt rows") from None

    free = _free_models(cfg)
    now = float(now)
    window = float(window_seconds)
    recent_start = now - window
    baseline_start = now - 2 * window
    windows = {name: {"baseline": _window(), "recent": _window()}
               for name in free}
    evidence = {"accepted": 0, "blocked": 0, "corrupt": 0,
                "excluded_future": 0, "excluded_old": 0, "total_seen": 0}

    for row in iterator:
        evidence["total_seen"] += 1
        if evidence["total_seen"] > MAX_HISTORY_ROWS:
            raise ProviderTrendError(
                f"history exceeds {MAX_HISTORY_ROWS} rows; refusing to "
                "truncate a trend silently")
        if not isinstance(row, dict):
            evidence["corrupt"] += 1
            continue
        provider, model = _row_identity(row)
        if provider is None:
            evidence["corrupt"] += 1
            continue
        if model not in free.get(provider, ()) or _row_paid(row):
            evidence["blocked"] += 1
            continue
        ts = _row_ts(row)
        success = _row_success(row)
        if ts is None or success is None:
            evidence["corrupt"] += 1
            continue
        if ts > now:
            evidence["excluded_future"] += 1
            continue
        if ts < baseline_start:
            evidence["excluded_old"] += 1
            continue
        win = windows[provider][
            "recent" if ts >= recent_start else "baseline"]
        win["samples"] += 1
        win["successes"] += int(success)
        win["models"].add(model)
        latency = _row_latency(row)
        if latency is None:
            win["invalid_latency"] += 1
        else:
            win["latency_samples"] += 1
            win["latency_total"] += latency
        evidence["accepted"] += 1

    health = _health(store, sorted(free))
    providers = []
    summary = {verdict: 0 for verdict in _VERDICT_ORDER}
    for name in sorted(free):
        baseline = windows[name]["baseline"]
        recent = windows[name]["recent"]
        verdict, reasons, delta = _verdict(baseline, recent, min_samples)
        summary[verdict] += 1
        providers.append({
            "provider": name,
            "verdict": verdict,
            "reasons": reasons,
            "models": sorted(baseline["models"] | recent["models"]),
            "baseline": _window_out(baseline),
            "recent": _window_out(recent),
            "delta": delta,
            "health": health.get(name),
        })
    providers.sort(key=lambda r: (_VERDICT_ORDER[r["verdict"]],
                                  r["provider"]))
    return {
        "free_only": True,
        "generated_at": now,
        "window_seconds": window,
        "baseline_start": baseline_start,
        "recent_start": recent_start,
        "min_samples": min_samples,
        "providers": providers,
        "summary": summary,
        "evidence": evidence,
    }


def _fmt(value, spec="{:.3f}"):
    return spec.format(value) if _is_number(value) else "-"


def format_provider_trend(report):
    """Plain-text trend lines; only fields already in the report."""
    if not isinstance(report, dict) \
            or not isinstance(report.get("providers"), list):
        raise ProviderTrendError("report must come from provider_trend()")
    lines = ["provider trend (baseline -> recent, free-only)"]
    for row in report["providers"]:
        if not isinstance(row, dict) \
                or not isinstance(row.get("provider"), str) \
                or not isinstance(row.get("verdict"), str):
            raise ProviderTrendError("report must come from provider_trend()")
        baseline = row.get("baseline") if isinstance(
            row.get("baseline"), dict) else {}
        recent = row.get("recent") if isinstance(
            row.get("recent"), dict) else {}
        reasons = row.get("reasons")
        suffix = (f" [{', '.join(x for x in reasons if isinstance(x, str))}]"
                  if isinstance(reasons, list) and reasons else "")
        lines.append(
            f"{row['provider']}: {row['verdict']} "
            f"success {_fmt(baseline.get('success_rate'))} -> "
            f"{_fmt(recent.get('success_rate'))} "
            f"latency {_fmt(baseline.get('mean_latency_seconds'))}s -> "
            f"{_fmt(recent.get('mean_latency_seconds'))}s "
            f"(n={baseline.get('samples', '-')}/{recent.get('samples', '-')})"
            f"{suffix}")
    return "\n".join(lines)
