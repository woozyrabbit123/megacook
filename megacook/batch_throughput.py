"""Offline batch throughput flow: rate, ETA, bottleneck, stalled jobs.

Composes two existing histories, read-only:

- a batch checkpoint manifest (``megacook.batch.load_manifest`` /
  ``batch_status`` shape: ``order``, ``results``, ``calls_made``,
  ``created_at``, ``status``, ``pause_reason``), and
- store provider history (``megacook.store.Store.provider_ledger`` shape,
  optionally via a live ``store`` object's ``provider_ledger()`` /
  ``usage_summary()`` / ``rate_limit_summary()``).

``batch_status`` only counts jobs and the ledger is raw per-provider
counters; neither answers "how fast is this batch going, when will the
remaining jobs finish, which provider/model is the bottleneck, and is it
stalled?".  This module does that accounting and nothing else: it executes
no jobs, makes no calls, writes nothing, and never echoes prompts, answers,
error bodies or raw job ids (pending jobs are reported by position in the
batch order).  Corrupt/huge/NaN rows are counted in ``corrupt_rows`` and
excluded, never trusted and never crash the report; with no rate evidence
the ETA is ``None`` (fail closed) rather than invented.
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timezone

from . import batch as _batch

__all__ = ["batch_throughput_report", "format_throughput_report"]

MAX_SCAN = 200_000          # order/results entries scanned per report
MAX_PENDING_POSITIONS = 50
MAX_PROVIDERS = 200
MAX_MODELS = 200
MAX_COUNT = 10 ** 12        # counts above this are corrupt, not trusted
MAX_LATENCY_SECONDS = 86_400.0
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:+]*$")
_PAUSE_REASONS = frozenset(
    {"quota_exhausted", "kill_switch", "call_limit", "cancelled"})
_STATUSES = frozenset({"running", "paused", "complete", "cancelled"})


def _finite(value):
    """A finite real number (not bool/str), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _count(value):
    """A trustworthy non-negative count, else None."""
    num = _finite(value)
    if num is None or num < 0 or num > MAX_COUNT or num != int(num):
        return None
    return int(num)


def _name(value, limit=200):
    if not isinstance(value, str) or not value or len(value) > limit:
        return None
    return value if _NAME.match(value) else None


def _epoch(value):
    """Epoch seconds from a number, ISO-8601 string or datetime, else None."""
    num = _finite(value)
    if num is not None:
        return num if 0 <= num <= 253_402_300_799 else None
    if isinstance(value, datetime):
        try:
            return value.timestamp()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and 0 < len(value) <= 64:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        try:
            return parsed.timestamp()
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _rate(numerator, denominator):
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def _clean_ledger(raw, corrupt):
    """Sanitised provider rows + request-weighted latency evidence."""
    providers = []
    if raw is None:
        return providers, None
    if not isinstance(raw, dict):
        corrupt[0] += 1
        return providers, None
    weighted_latency = weighted_requests = 0.0
    for provider, row in list(raw.items())[:MAX_PROVIDERS]:
        name = _name(provider, limit=100)
        if name is None or not isinstance(row, dict):
            corrupt[0] += 1
            continue
        requests = _count(row.get("requests"))
        successes = _count(row.get("successes"))
        latency = _finite(row.get("mean_latency_seconds"))
        if latency is not None and not 0 <= latency <= MAX_LATENCY_SECONDS:
            corrupt[0] += 1
            latency = None
        success_rate = _finite(row.get("success_rate"))
        if success_rate is None and requests and successes is not None:
            success_rate = successes / requests
        if success_rate is not None and not 0 <= success_rate <= 1:
            corrupt[0] += 1
            success_rate = None
        rl_rate = _finite(row.get("rate_limit_rate"))
        if rl_rate is not None and not 0 <= rl_rate <= 1:
            corrupt[0] += 1
            rl_rate = None
        if requests is None:
            corrupt[0] += 1
        expected = None
        if latency is not None and success_rate:
            expected = latency / success_rate * (1.0 + (rl_rate or 0.0))
        providers.append({
            "provider": name, "requests": requests, "successes": successes,
            "success_rate": success_rate, "rate_limit_rate": rl_rate,
            "mean_latency_seconds": latency,
            "expected_seconds_per_success": expected,
            "last_request_at": _epoch(row.get("last_request_at")),
            "last_success_at": _epoch(row.get("last_success_at")),
        })
        if latency is not None and requests:
            weighted_latency += latency * requests
            weighted_requests += requests
    if len(raw) > MAX_PROVIDERS:
        corrupt[0] += len(raw) - MAX_PROVIDERS
    providers.sort(key=lambda p: (
        p["expected_seconds_per_success"] is None,
        -(p["expected_seconds_per_success"] or 0.0), p["provider"]))
    mean_latency = (weighted_latency / weighted_requests
                    if weighted_requests else None)
    return providers, mean_latency


def _store_history(store, corrupt, source_errors):
    """Best-effort read of a Store-like object; failures are named, not raised."""
    ledger = None
    summary = {}
    if store is None:
        return ledger, summary
    for method in ("provider_ledger", "usage_summary", "rate_limit_summary"):
        fn = getattr(store, method, None)
        if not callable(fn):
            continue
        try:
            value = fn()
        except Exception:  # noqa: BLE001 - report must not crash on history
            source_errors.append(method)
            continue
        if method == "provider_ledger":
            ledger = value
        elif isinstance(value, dict):
            for key in ("requests", "successful", "total_tokens",
                        "tokens_per_success", "total", "today"):
                if key in value:
                    num = _finite(value[key])
                    if num is None or num < 0 or num > MAX_COUNT:
                        corrupt[0] += 1
                    else:
                        summary[key] = num
        else:
            corrupt[0] += 1
    return ledger, summary


def batch_throughput_report(manifest=None, *, state_dir=None, store=None,
                            provider_ledger=None, now=None,
                            stall_after_seconds=900.0, concurrency=1):
    """Throughput/ETA/bottleneck/stall report for one batch.  Read-only.

    Exactly one of ``manifest`` (dict) or ``state_dir`` (loaded via
    ``megacook.batch.load_manifest``) identifies the batch.  Provider
    history comes from ``provider_ledger`` or a ``store`` object.
    Operator parameters are validated strictly (ValueError); corrupt
    history data is counted and excluded instead of raising.
    """
    if (manifest is None) == (state_dir is None):
        raise ValueError("pass exactly one of manifest or state_dir")
    stall = _finite(stall_after_seconds)
    if stall is None or stall < 0:
        raise ValueError("stall_after_seconds must be a finite number >= 0")
    if isinstance(concurrency, bool) or _count(concurrency) is None \
            or not 1 <= concurrency <= _batch.MAX_CONCURRENCY:
        raise ValueError(
            f"concurrency must be an integer in [1, {_batch.MAX_CONCURRENCY}]")
    concurrency = int(concurrency)
    now_epoch = time.time() if now is None else _epoch(now)
    if now_epoch is None:
        raise ValueError("now must be epoch seconds or an ISO-8601 time")
    if state_dir is not None:
        manifest = _batch.load_manifest(state_dir)  # BatchError if absent
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a dict")

    corrupt = [0]
    flags = []
    source_errors = []
    store_ledger, store_summary = _store_history(store, corrupt, source_errors)
    if provider_ledger is None:
        provider_ledger = store_ledger
    providers, mean_latency = _clean_ledger(provider_ledger, corrupt)

    # --- batch jobs: unique valid order ids vs sanitised result rows ---
    order = manifest.get("order")
    if not isinstance(order, list):
        corrupt[0] += 1 if order is not None else 0
        order = []
    results = manifest.get("results")
    if not isinstance(results, dict):
        corrupt[0] += 1 if results is not None else 0
        results = {}
    truncated = len(order) > MAX_SCAN or len(results) > MAX_SCAN
    seen = {}
    duplicates = 0
    for position, job_id in enumerate(order[:MAX_SCAN]):
        if not isinstance(job_id, str) or not job_id \
                or len(job_id) > _batch.MAX_ID_CHARS:
            corrupt[0] += 1
            continue
        if job_id in seen:
            duplicates += 1
            continue
        seen[job_id] = position
    total_jobs = len(seen) + max(0, len(order) - MAX_SCAN)
    completed = errors = corrupt_blocked = 0
    models = {}
    result_keys = set()
    for job_id, row in list(results.items())[:MAX_SCAN]:
        if not isinstance(job_id, str) or job_id not in seen:
            corrupt[0] += 1  # orphan / non-string key: not this batch
            continue
        result_keys.add(job_id)
        if not isinstance(row, dict) or row.get("status") not in ("ok", "error"):
            corrupt[0] += 1
            corrupt_blocked += 1
            continue
        model = _name(row.get("model")) or "unknown"
        if model == "unknown" and row.get("model") is not None:
            corrupt[0] += 1
        entry = models.setdefault(
            model, {"model": model, "completed": 0, "errors": 0})
        if row["status"] == "ok":
            completed += 1
            entry["completed"] += 1
        else:
            errors += 1
            entry["errors"] += 1
    pending_positions = [pos for job_id, pos in seen.items()
                         if job_id not in result_keys]
    pending = len(pending_positions) + max(0, len(order) - MAX_SCAN)
    attempted = completed + errors
    for entry in models.values():
        entry["attempted"] = entry["completed"] + entry["errors"]
        entry["error_rate"] = _rate(entry["errors"], entry["attempted"])
        entry["share_of_attempted"] = _rate(entry["attempted"], attempted)
    model_rows = sorted(models.values(),
                        key=lambda m: (-m["attempted"], m["model"]))[:MAX_MODELS]
    bottleneck_model = max(
        (m for m in model_rows if m["errors"]),
        key=lambda m: (m["errors"], m["error_rate"] or 0.0), default=None)

    # --- timing / throughput / ETA ---
    created = _epoch(manifest.get("created_at"))
    elapsed = None
    if created is not None:
        if created > now_epoch:
            flags.append("clock_anomaly")
            corrupt[0] += 1
        else:
            elapsed = now_epoch - created
    elif manifest.get("created_at") is not None:
        corrupt[0] += 1
        flags.append("bad_created_at")
    hours = elapsed / 3600.0 if elapsed else None
    calls_made = _count(manifest.get("calls_made"))
    if manifest.get("calls_made") is not None and calls_made is None:
        corrupt[0] += 1
    max_calls = _count(manifest.get("max_calls"))
    if manifest.get("max_calls") is not None and max_calls is None:
        corrupt[0] += 1
    calls_remaining = (max(0, max_calls - calls_made)
                       if max_calls is not None and calls_made is not None
                       else None)
    shortfall = (max(0, pending - calls_remaining)
                 if calls_remaining is not None else None)
    if shortfall:
        flags.append("call_budget_shortfall")

    eta_observed = None
    if pending and hours and attempted:
        eta_observed = pending / (attempted / elapsed)
    eta_latency = None
    if pending and mean_latency:
        eta_latency = pending * mean_latency / concurrency
    if not pending and not corrupt_blocked and total_jobs:
        eta, eta_basis = 0.0, "complete"
    elif eta_observed is not None:
        eta, eta_basis = eta_observed, "observed_throughput"
    elif eta_latency is not None:
        eta, eta_basis = eta_latency, "latency_model"
    else:
        eta, eta_basis = None, None
    confidence = ("high" if attempted >= 20 and elapsed
                  else "medium" if attempted >= 3 and elapsed
                  else "low" if eta is not None else None)

    # --- stall / verdict ---
    status = manifest.get("status")
    if status not in _STATUSES:
        if status is not None:
            corrupt[0] += 1
        status = "unknown"
    pause_reason = manifest.get("pause_reason")
    if pause_reason not in _PAUSE_REASONS:
        if pause_reason is not None:
            corrupt[0] += 1
        pause_reason = None
    activity = [p[key] for p in providers
                for key in ("last_request_at", "last_success_at")
                if p[key] is not None and p[key] <= now_epoch]
    updated = _epoch(manifest.get("updated_at"))
    if updated is not None and updated <= now_epoch:
        activity.append(updated)
    last_activity = max(activity) if activity else None
    seconds_since = (now_epoch - last_activity
                     if last_activity is not None else None)
    stalled = False
    if pending and status in ("running", "unknown"):
        if seconds_since is not None and seconds_since > stall:
            stalled = True
            flags.append("no_recent_activity")
        elif last_activity is None and attempted == 0 and elapsed is not None \
                and elapsed > stall:
            stalled = True
            flags.append("no_progress")
    if corrupt_blocked:
        flags.append("corrupt_result_rows")
    if truncated:
        flags.append("truncated_scan")
    if total_jobs == 0:
        verdict = "empty"
    elif not pending and not corrupt_blocked:
        verdict = "complete" if status != "cancelled" else "cancelled"
    elif status == "cancelled":
        verdict = "cancelled"
    elif status == "paused" or corrupt_blocked:
        verdict = "blocked"
    elif stalled:
        verdict = "stalled"
    elif eta is not None:
        verdict = "on_track"
    else:
        verdict = "unknown"

    bottleneck = next(
        (p for p in providers
         if p["expected_seconds_per_success"] is not None), None)
    return {
        "ok": True,
        "executes_nothing": True,
        "read_only": True,
        "kind": _name(manifest.get("kind"), limit=50),
        "status": status,
        "pause_reason": pause_reason,
        "verdict": verdict,
        "stalled": stalled,
        "flags": flags,
        "total_jobs": total_jobs,
        "completed": completed,
        "errors": errors,
        "attempted": attempted,
        "pending": pending,
        "corrupt_blocked": corrupt_blocked,
        "duplicate_order_entries": duplicates,
        "corrupt_rows": corrupt[0],
        "truncated": truncated,
        "progress_fraction": _rate(attempted, total_jobs),
        "success_fraction": _rate(completed, attempted),
        "pending_positions": pending_positions[:MAX_PENDING_POSITIONS],
        "elapsed_seconds": elapsed,
        "completed_per_hour": _rate(completed, hours),
        "attempted_per_hour": _rate(attempted, hours),
        "calls_per_hour": _rate(calls_made, hours),
        "eta_seconds": eta,
        "eta_at": now_epoch + eta if eta is not None else None,
        "eta_basis": eta_basis,
        "eta_confidence": confidence,
        "eta_seconds_observed": eta_observed,
        "eta_seconds_latency_model": eta_latency,
        "mean_latency_seconds": mean_latency,
        "concurrency": concurrency,
        "calls_made": calls_made,
        "max_calls": max_calls,
        "calls_remaining": calls_remaining,
        "call_budget_shortfall": shortfall,
        "last_activity_at": last_activity,
        "seconds_since_activity": seconds_since,
        "stall_after_seconds": stall,
        "bottleneck_provider": bottleneck,
        "bottleneck_model": bottleneck_model,
        "providers": providers,
        "models": model_rows,
        "store": store_summary,
        "source_errors": source_errors,
    }


def format_throughput_report(report):
    """One-screen text summary; codes/counts only, never job content."""
    def num(value, suffix=""):
        return "unknown" if value is None else f"{value:.3g}{suffix}"

    lines = [
        f"batch throughput: {report['verdict']} "
        f"({report['completed']} completed, {report['errors']} errors, "
        f"{report['pending']} pending of {report['total_jobs']})",
        f"rate: {num(report['attempted_per_hour'], ' jobs/hour')} attempted, "
        f"{num(report['completed_per_hour'], ' jobs/hour')} completed",
        f"eta: {num(report['eta_seconds'], 's')} "
        f"(basis={report['eta_basis'] or 'none'}, "
        f"confidence={report['eta_confidence'] or 'none'})",
    ]
    bottleneck = report.get("bottleneck_provider")
    if bottleneck:
        lines.append(
            f"bottleneck provider: {bottleneck['provider']} "
            f"({num(bottleneck['expected_seconds_per_success'], 's')}"
            "/success expected)")
    if report.get("bottleneck_model"):
        model = report["bottleneck_model"]
        lines.append(f"bottleneck model: {model['model']} "
                     f"({model['errors']} errors)")
    if report["flags"]:
        lines.append("flags: " + ", ".join(report["flags"]))
    if report["corrupt_rows"]:
        lines.append(f"corrupt rows excluded: {report['corrupt_rows']}")
    return "\n".join(lines) + "\n"
