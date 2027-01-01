"""Job-demand forecasting and prewarm planning (offline, pure).

Why: the autoscaler reacts to queue depth that already exists, so a
predictable daily surge waits for workers to spin up after it lands.
Nothing in megacook looks at *arrival history* to scale ahead of demand
that has not arrived yet.

This module is a *planner only*: it reads plain dicts shaped like the rest
of megacook (``remote_queue`` job rows via :func:`buckets_from_jobs`,
``router.remaining_capacity`` pools via :func:`capacity_from_remaining`)
and returns a JSON-serialisable plan.  It never claims a lease, starts a
worker, calls a provider, touches the network or disk, or spends
anything.  Executing a plan still goes through the existing autoscaler
ceilings, queue leases, sendguard, kill switch and spend wall.

Forecast model -- a blend of two deliberately simple, auditable methods:

* Holt linear exponential smoothing (level + trend, ``alpha``/``beta``)
  captures growth or decay in the arrival rate.
* Seasonal-naive repeats the last full season (``season_length``
  buckets, e.g. 24 hourly buckets = yesterday's shape) when a full
  season of history exists; otherwise the blend falls back to Holt
  alone and says so (``seasonal_available``).
* The point forecast is ``seasonal_weight`` seasonal-naive plus the
  rest Holt, floored at zero.  Intervals widen with horizon as
  ``1.96 * sigma * sqrt(h)`` where ``sigma`` is the RMS one-step Holt
  residual, widened further when confidence is not high.
* A holdout backtest (train on all but the last buckets, forecast the
  held-out tail) reports MAE/RMSE/bias/sMAPE and interval coverage, so
  the operator can see how wrong this forecaster has lately been
  instead of trusting it blind.

Prewarm plan: per horizon bucket, desired workers cover the carried
backlog plus forecast arrivals at ``tasks_per_worker`` per bucket
(mirroring ``autoscaler.tasks_per_worker``); ``prewarm_lead_buckets``
shifts that demand earlier so workers are up *before* the peak bucket.

Safety rules, all fail-closed:

* Capacity is used only when *proven* free: ``free is True`` and
  ``paid is False``.  Paid, unmarked or unknown-cost capacity is
  excluded and reported, never assumed free (the £0 wall), and even
  ``min_workers`` cannot exceed proven-free slots.
* Thin history (under a season, or almost no non-zero buckets) is
  flagged ``confidence="low"`` and planned conservatively: demand is
  the interval *lower* bound and prewarm ramps by at most one extra
  worker per bucket above current/known-backlog workers.
* History is assumed complete through ``now``: missing buckets are
  zero arrivals, and a still-running partial bucket is excluded from
  training (it would under-count) and reported.
* Malformed input raises :class:`DemandForecastError`: unknown keys,
  duplicate buckets/ids, unaligned or future buckets, booleans where
  numbers belong, and NaN/Infinity anywhere.  Nothing is coerced from
  strings.
* ``kill_switch_active=True`` still forecasts (information is free) but
  plans zero prewarmed workers; the planner can never override it.
"""
from __future__ import annotations

import math

MAX_HISTORY_BUCKETS = 2016       # 12 weeks of hourly buckets
MAX_HORIZON_BUCKETS = 336        # 2 weeks of hourly buckets
MAX_SEASON_LENGTH = 336
MAX_CAPACITY = 1000
MAX_SLOTS = 10000
MAX_WORKERS = 10000
MAX_ARRIVALS = 10 ** 6
MAX_JOBS = 100000
MAX_TEXT = 256
MAX_TS = 1e12

JOB_STATES = ("pending", "leased", "done", "failed")  # remote_queue.JOB_STATES

_BUCKET_KEYS = frozenset({"start_ts", "arrivals", "count", "jobs"})
_CAPACITY_KEYS = frozenset({"id", "provider", "node", "slots", "remaining",
                            "free", "paid", "local", "available"})
# Stored remote_queue job rows (QueueStore.enqueue); only id/created_ts/
# state are read, the rest is tolerated so real rows pass through.
_JOB_KEYS = frozenset({"id", "kind", "prompt", "model", "max_tokens", "meta",
                       "state", "attempts", "max_attempts", "created_at",
                       "created_ts", "lease", "result", "history"})


class DemandForecastError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise DemandForecastError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip():
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    value = float(value)
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min else value < minimum):
        _fail(f"{field} is out of range")
    return value


def _count(value, field, maximum, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        _fail(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _round(value):
    rounded = round(float(value), 6)
    return 0.0 if rounded == 0 else rounded


def _bucket_seconds(value):
    seconds = _number(value, "bucket_seconds", minimum=0.0, maximum=MAX_TS,
                      exclusive_min=True)
    if seconds != int(seconds):
        _fail("bucket_seconds must be a whole number of seconds")
    return int(seconds)


def _parse_history(rows, *, now, bucket_seconds):
    """Return (series, first_start, gaps_filled, partial_excluded).

    ``series`` is arrivals per complete bucket, oldest first, with
    missing buckets (including trailing ones up to ``now``) as zeros.
    """
    parsed = {}
    partial = False
    for row in _rows(rows, "history", MAX_HISTORY_BUCKETS):
        _check_keys(row, _BUCKET_KEYS, "history bucket")
        start = _number(row.get("start_ts"), "bucket start_ts",
                        minimum=0.0, maximum=MAX_TS)
        if start != int(start) or int(start) % bucket_seconds:
            _fail("bucket start_ts must align to the bucket_seconds grid")
        start = int(start)
        aliases = {(type(row[k]), row[k])
                   for k in ("arrivals", "count", "jobs") if k in row}
        if len(aliases) > 1:
            _fail(f"bucket {start}: conflicting arrivals/count/jobs")
        if not aliases:
            _fail(f"bucket {start}: arrivals is required")
        arrivals = _count(aliases.pop()[1], f"bucket {start} arrivals",
                          MAX_ARRIVALS)
        if start in parsed:
            _fail(f"duplicate history bucket {start}")
        if start >= now:
            _fail(f"history bucket {start} is in the future")
        if start + bucket_seconds > now:
            partial = True  # still running: would under-count, exclude
            continue
        parsed[start] = arrivals
    if not parsed:
        return [], None, 0, partial
    first = min(parsed)
    # Last complete bucket before now; trailing silence is zero demand.
    last = int((now - bucket_seconds) // bucket_seconds) * bucket_seconds
    last = max(last, max(parsed))
    span = (last - first) // bucket_seconds + 1
    if span > MAX_HISTORY_BUCKETS:
        _fail(f"history spans {span} buckets, over {MAX_HISTORY_BUCKETS}")
    series = [parsed.get(first + i * bucket_seconds, 0) for i in range(span)]
    return series, first, span - len(parsed), partial


def _parse_capacity(rows):
    proven, excluded, seen = 0, [], set()
    for row in _rows(rows, "capacity", MAX_CAPACITY):
        _check_keys(row, _CAPACITY_KEYS, "capacity")
        cid = _text(row.get("id", row.get("provider", row.get("node"))),
                    "capacity id")
        aliases = {row[k] for k in ("id", "provider", "node") if k in row}
        if len(aliases) > 1:
            _fail(f"capacity {cid}: conflicting id/provider/node")
        if cid in seen:
            _fail(f"duplicate capacity {cid!r}")
        seen.add(cid)
        if "slots" in row and "remaining" in row \
                and row["slots"] != row["remaining"]:
            _fail(f"capacity {cid}: conflicting slots/remaining")
        raw_slots = row.get("slots", row.get("remaining"))
        if raw_slots is None:
            _fail(f"capacity {cid}: slots/remaining is required")
        count = _count(raw_slots, f"capacity {cid} slots", MAX_SLOTS)
        for flag in ("free", "paid", "local", "available"):
            if flag in row and not isinstance(row[flag], bool):
                _fail(f"capacity {cid}: {flag} must be a boolean")
        # Proven-free only: anything paid or of unknown cost is excluded.
        if row.get("paid") is True:
            reason = "paid_capacity"
        elif row.get("free") is not True or row.get("paid") is not False:
            reason = "not_proven_free"
        elif row.get("available", True) is not True:
            reason = "unavailable"
        else:
            reason = None
        if reason:
            excluded.append({"id": cid, "reason": reason, "slots": count})
            continue
        proven += count
        if proven > MAX_SLOTS:
            _fail(f"total proven-free slots exceed {MAX_SLOTS}")
    excluded.sort(key=lambda e: e["id"])
    return proven, excluded


def _confidence(series, season_length):
    nonzero = sum(1 for y in series if y > 0)
    # A long all-zero history is confident evidence of no demand.
    evidenced = nonzero >= 3 or (series and sum(series) == 0)
    if len(series) >= max(12, 2 * season_length) and evidenced:
        return "high"
    if len(series) >= max(6, season_length) and evidenced:
        return "medium"
    return "low"


def _forecast(series, horizon, *, season_length, alpha, beta,
              seasonal_weight):
    """Raw (unrounded) per-bucket forecast dicts for ``series``."""
    n = len(series)
    if n == 0:
        level, trend, residuals = 0.0, 0.0, []
    elif n == 1:
        level, trend, residuals = float(series[0]), 0.0, []
    else:
        level, trend = float(series[0]), float(series[1] - series[0])
        residuals = []
        for y in series[1:]:
            residuals.append(y - (level + trend))
            new_level = alpha * y + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            level = new_level
    if residuals:
        sigma = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    else:
        # No residual evidence: Poisson-scale uncertainty, never zero.
        sigma = math.sqrt(max(sum(series) / n if n else 0.0, 1.0))
    widen = {"high": 1.0, "medium": 1.25, "low": 1.5}[
        _confidence(series, season_length)]
    out = []
    for h in range(1, horizon + 1):
        holt = max(0.0, level + h * trend)
        seasonal = None
        if n >= season_length:
            seasonal = float(series[n - season_length
                                    + (h - 1) % season_length])
        point = holt if seasonal is None else \
            seasonal_weight * seasonal + (1 - seasonal_weight) * holt
        half = 1.96 * sigma * math.sqrt(h) * widen
        out.append({"holt": holt, "seasonal_naive": seasonal,
                    "point": point, "lower": max(0.0, point - half),
                    "upper": point + half})
    return out


def _backtest(series, horizon, **kw):
    n = len(series)
    if n < 8:
        return {"available": False, "reason": "thin_history",
                "holdout_buckets": 0}
    holdout = min(horizon, max(1, n // 4))
    train, actual = series[:-holdout], series[-holdout:]
    predicted = _forecast(train, holdout, **kw)
    errors = [p["point"] - a for p, a in zip(predicted, actual)]
    smape_terms = [0.0 if p["point"] + a == 0
                   else 2 * abs(p["point"] - a) / (p["point"] + a)
                   for p, a in zip(predicted, actual)]
    covered = sum(1 for p, a in zip(predicted, actual)
                  if p["lower"] <= a <= p["upper"])
    return {
        "available": True,
        "holdout_buckets": holdout,
        "mae": _round(sum(abs(e) for e in errors) / holdout),
        "rmse": _round(math.sqrt(sum(e * e for e in errors) / holdout)),
        "bias": _round(sum(errors) / holdout),
        "smape": _round(sum(smape_terms) / holdout),
        "interval_coverage": _round(covered / holdout),
        "forecast_total": _round(sum(p["point"] for p in predicted)),
        "actual_total": sum(actual),
    }


def buckets_from_jobs(jobs, *, bucket_seconds, now, history_buckets):
    """Bucket ``remote_queue`` job rows by ``created_ts`` into history.

    Returns ``history_buckets`` complete buckets ending at the last
    complete bucket before ``now`` (zero-filled).  Jobs older than the
    window or in the still-running partial bucket are not counted;
    future-dated jobs and duplicate ids raise.
    """
    bucket_seconds = _bucket_seconds(bucket_seconds)
    now = _number(now, "now", minimum=0.0, maximum=MAX_TS)
    history_buckets = _count(history_buckets, "history_buckets",
                             MAX_HISTORY_BUCKETS, minimum=1)
    last = int((now - bucket_seconds) // bucket_seconds) * bucket_seconds
    first = last - (history_buckets - 1) * bucket_seconds
    if first < 0:
        _fail("history window starts before the epoch")
    counts = [0] * history_buckets
    seen = set()
    for row in _rows(jobs, "jobs", MAX_JOBS):
        _check_keys(row, _JOB_KEYS, "job")
        jid = _text(row.get("id"), "job id")
        if jid in seen:
            _fail(f"duplicate job {jid!r}")
        seen.add(jid)
        if "state" in row and row["state"] not in JOB_STATES:
            _fail(f"job {jid}: unknown state {row['state']!r}")
        created = _number(row.get("created_ts"), f"job {jid} created_ts",
                          minimum=0.0, maximum=MAX_TS)
        if created > now:
            _fail(f"job {jid}: created_ts is in the future")
        index = int((created - first) // bucket_seconds)
        if 0 <= index < history_buckets:
            counts[index] += 1
            if counts[index] > MAX_ARRIVALS:
                _fail("bucket arrivals exceed the bound")
    return [{"start_ts": first + i * bucket_seconds, "arrivals": counts[i]}
            for i in range(history_buckets)]


def capacity_from_remaining(pools, *, proven_free):
    """Adapt ``router.remaining_capacity`` pools to planner capacity rows.

    A pool is marked proven-free only if its provider is named in
    ``proven_free`` by the caller (who checked the free allowlist);
    every other pool stays unknown-cost and will be excluded.
    """
    if not isinstance(proven_free, (list, tuple, set, frozenset)):
        _fail("proven_free must be a collection of provider names")
    proven = {_text(p, "proven_free provider") for p in proven_free}
    rows, seen = [], set()
    for pool in _rows(pools, "pools", MAX_CAPACITY):
        if not isinstance(pool, dict) or not set(pool) <= {
                "provider", "remaining", "pacing_factor"}:
            _fail("pool must be a remaining_capacity row")
        provider = _text(pool.get("provider"), "pool provider")
        if provider in seen:
            _fail(f"duplicate pool {provider!r}")
        seen.add(provider)
        if "pacing_factor" in pool:
            _number(pool["pacing_factor"], "pool pacing_factor",
                    minimum=0.0, maximum=1.0)
        row = {"id": provider,
               "slots": _count(pool.get("remaining"), "pool remaining",
                               MAX_SLOTS)}
        if provider in proven:
            row.update(free=True, paid=False)
        rows.append(row)
    return rows


def plan_demand_forecast(history, capacity, *, now, bucket_seconds=3600,
                         horizon_buckets=24, season_length=24, alpha=0.3,
                         beta=0.1, seasonal_weight=0.5, current_workers=0,
                         min_workers=0, max_workers=MAX_WORKERS,
                         tasks_per_worker=2, pending_jobs=0,
                         prewarm_lead_buckets=1, kill_switch_active=False):
    """Forecast arrivals and plan prewarm workers.  Pure, deterministic.

    ``history`` is complete arrival buckets (see module docstring;
    :func:`buckets_from_jobs` builds them from queue rows) and
    ``capacity`` is proven-free capacity rows.  ``now`` is epoch
    seconds.  Returns the plan dict described in the module docstring.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    now = _number(now, "now", minimum=0.0, maximum=MAX_TS)
    bucket_seconds = _bucket_seconds(bucket_seconds)
    horizon_buckets = _count(horizon_buckets, "horizon_buckets",
                             MAX_HORIZON_BUCKETS, minimum=1)
    season_length = _count(season_length, "season_length",
                           MAX_SEASON_LENGTH, minimum=1)
    alpha = _number(alpha, "alpha", minimum=0.0, maximum=1.0,
                    exclusive_min=True)
    beta = _number(beta, "beta", minimum=0.0, maximum=1.0)
    seasonal_weight = _number(seasonal_weight, "seasonal_weight",
                              minimum=0.0, maximum=1.0)
    current_workers = _count(current_workers, "current_workers", MAX_WORKERS)
    min_workers = _count(min_workers, "min_workers", MAX_WORKERS)
    max_workers = _count(max_workers, "max_workers", MAX_WORKERS)
    if min_workers > max_workers:
        _fail("min_workers exceeds max_workers")
    tasks_per_worker = _number(tasks_per_worker, "tasks_per_worker",
                               minimum=0.001, maximum=MAX_ARRIVALS)
    pending_jobs = _count(pending_jobs, "pending_jobs", MAX_ARRIVALS)
    prewarm_lead_buckets = _count(prewarm_lead_buckets,
                                  "prewarm_lead_buckets",
                                  MAX_HORIZON_BUCKETS)

    series, first_start, gaps, partial = _parse_history(
        history, now=now, bucket_seconds=bucket_seconds)
    proven_slots, excluded = _parse_capacity(capacity)
    confidence = _confidence(series, season_length)
    model_kw = dict(season_length=season_length, alpha=alpha, beta=beta,
                    seasonal_weight=seasonal_weight)
    raw = _forecast(series, horizon_buckets, **model_kw)
    # First forecast bucket is the first bucket starting at/after now.
    forecast_start = int(math.ceil(now / bucket_seconds)) * bucket_seconds \
        if now % bucket_seconds else int(now)

    forecast = [{
        "bucket": h,
        "start_ts": forecast_start + h * bucket_seconds,
        "point": _round(f["point"]),
        "lower": _round(f["lower"]),
        "upper": _round(f["upper"]),
        "holt": _round(f["holt"]),
        "seasonal_naive": None if f["seasonal_naive"] is None
        else _round(f["seasonal_naive"]),
    } for h, f in enumerate(raw)]

    # Conservative on thin history: plan on the lower bound, ramp slowly.
    planning_basis = "lower_interval" if confidence == "low" else "point"
    planning = [f["lower"] if confidence == "low" else f["point"]
                for f in raw]
    worker_cap = min(max_workers, proven_slots)  # £0 wall beats the floor
    floor = min(min_workers, worker_cap)

    desired, backlog = [], float(pending_jobs)
    for arrivals in planning:
        need = backlog + arrivals
        want = math.ceil(need / tasks_per_worker) if need > 0 else 0
        workers = max(floor, min(worker_cap, want))
        desired.append(workers)
        backlog = max(0.0, need - workers * tasks_per_worker)

    prewarm, backlog = [], float(pending_jobs)
    for h in range(horizon_buckets):
        ahead = max(desired[h:h + prewarm_lead_buckets + 1])
        if kill_switch_active:
            planned = 0
        elif confidence == "low":
            # Ramp limits forecast-driven scale-up only; workers for the
            # already-known pending backlog are not throttled by it.
            known = math.ceil(pending_jobs / tasks_per_worker) \
                if pending_jobs else 0
            baseline = max(current_workers, min(known, worker_cap))
            planned = min(ahead, baseline + h + 1)
        else:
            planned = ahead
        planned = min(planned, worker_cap)
        before = backlog
        backlog = max(0.0, before + planning[h]
                      - planned * tasks_per_worker)
        prewarm.append({
            "bucket": h,
            "start_ts": forecast_start + h * bucket_seconds,
            "planning_arrivals": _round(planning[h]),
            "desired_workers": desired[h],
            "planned_workers": planned,
            "backlog_before": _round(before),
            "backlog_after": _round(backlog),
        })

    peak = max(range(horizon_buckets), key=lambda h: raw[h]["point"])
    scale_ahead = next((s["bucket"] for s in prewarm
                        if s["planned_workers"] > current_workers), None)
    return {
        "forecast": forecast,
        "prewarm": prewarm,
        "confidence": confidence,
        "planning_basis": planning_basis,
        "seasonal_available": len(series) >= season_length,
        "history": {
            "buckets_used": len(series),
            "first_start_ts": first_start,
            "gap_buckets_filled": gaps,
            "partial_bucket_excluded": partial,
            "total_arrivals": sum(series),
        },
        "backtest": _backtest(series, horizon_buckets, **model_kw),
        "capacity": {
            "proven_free_slots": proven_slots,
            "worker_cap": worker_cap,
            "excluded": excluded,
        },
        "current_workers": current_workers,
        "recommended_workers": max(s["planned_workers"] for s in prewarm),
        "scale_ahead_bucket": scale_ahead,
        "peak_bucket": peak,
        "peak_start_ts": forecast_start + peak * bucket_seconds,
        "forecast_total": _round(sum(f["point"] for f in raw)),
        "unmet_jobs": _round(backlog),
        "kill_switch_active": kill_switch_active,
        "spend_gbp": 0.0,
    }
