"""Offline queue backpressure policy: accept / defer / shed-low-priority.

Why: the remote queue happily accepts work faster than the free workers can
drain it, the autoscaler scales workers against queue depth and quota, and
the store tracks quota reserves per priority -- but nothing joins those
signals into an admission decision.  Producers either flood the queue (jobs
age for hours, then expire) or guess.  This module composes the three
existing read APIs into one advisory verdict:

* ``remote_queue.QueueStore.status()`` / ``QueueClient.status()`` -- pending
  depth, oldest pending age, live leases, recently finished jobs.
* the autoscaler decision dict (``Autoscaler.tick()`` return value, also
  persisted via ``Store.set_state("autoscaler", ...)``) -- current/target
  workers, quota cap, brakes.
* ``Store.quota_snapshot()``, ``Store.provider_ledger()`` and
  ``Store.recent_rate_limits()`` -- whether any provider still has quota
  for each priority, and whether 429s are piling up.

The verdict is per priority (``interactive`` / ``normal`` / ``background``,
the store's priorities): a strained queue defers background work, an
overloaded queue sheds background work while interactive work -- which the
quota reserve exists to protect -- is still accepted.

Safety properties, by construction:

* **Advisory only.**  Nothing here enqueues, claims, abandons, finishes,
  scales, consumes quota or writes state.  ``assess_sources`` calls read
  methods only; acting on a verdict is the caller's explicit choice.
* **Live or unknown leases are never shed.**  A job is a shed candidate
  only if it is explicitly ``pending``, explicitly ``background`` priority
  (``priority`` field or ``meta.priority`` -- queue status rows carry no
  priority, so unenriched rows are protected), has no lease markers, is
  not in the active-lease list, has never been attempted, has a unique
  id and a parseable creation time.  Anything ambiguous is protected.
* **Fail closed.**  Malformed or missing signals yield ``defer``, never
  ``shed`` and never a crash; only a non-dict status or invalid thresholds
  (programmer errors) raise.
* **Offline and £0.**  Pure stdlib arithmetic over dicts the caller already
  has; no network, no subprocess, no new dependency, Linux only by virtue
  of having no platform code at all.  Gates (kill switch, spend wall,
  sendguard, leases, yes-gate) are untouched -- this module cannot spend,
  send or bypass anything.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

PRIORITIES = ("interactive", "normal", "background")
VERDICTS = ("accept", "defer", "shed")
# Bound the work one assessment does on a hostile/huge status payload.
MAX_JOBS_EXAMINED = 100_000
_MAX_RETRY_AFTER = 86_400.0


@dataclass(frozen=True)
class Thresholds:
    """Admission thresholds; shed thresholds must exceed defer thresholds."""

    defer_depth: int = 20
    shed_depth: int = 50
    defer_oldest_age_seconds: float = 900.0
    shed_oldest_age_seconds: float = 3600.0
    defer_eta_seconds: float = 1800.0
    shed_eta_seconds: float = 7200.0
    throughput_window_seconds: float = 3600.0
    rate_limit_defer: float = 5.0
    max_shed_per_assessment: int = 100

    def __post_init__(self):
        for name in ("defer_depth", "shed_depth", "max_shed_per_assessment"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("defer_oldest_age_seconds", "shed_oldest_age_seconds",
                     "defer_eta_seconds", "shed_eta_seconds",
                     "throughput_window_seconds", "rate_limit_defer"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be a finite positive number")
        if self.shed_depth <= self.defer_depth:
            raise ValueError("shed_depth must exceed defer_depth")
        if self.shed_oldest_age_seconds <= self.defer_oldest_age_seconds:
            raise ValueError("shed_oldest_age_seconds must exceed defer threshold")
        if self.shed_eta_seconds <= self.defer_eta_seconds:
            raise ValueError("shed_eta_seconds must exceed defer_eta_seconds")


def _number(value):
    """Finite non-negative float, or None for bool/NaN/inf/negative/text."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _count(value):
    number = _number(value)
    return None if number is None else int(number)


def _timestamp(value):
    """Epoch seconds from an epoch number or ISO-8601 text, else None."""
    number = _number(value)
    if number is not None:
        return number
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _priority(row):
    """Explicit priority from the row or its meta; None means unknown."""
    value = row.get("priority")
    if value not in PRIORITIES and isinstance(row.get("meta"), dict):
        value = row["meta"].get("priority")
    return value if value in PRIORITIES else None


def _quota_capacity(snapshot):
    """(any_capacity, background_capacity) or (None, None) if unknown.

    A provider has capacity when every bucket still has remaining quota
    for that priority and no cooldown is recorded for it.  One provider
    with capacity is enough; an empty/malformed snapshot is unknown,
    never "exhausted".
    """
    if not isinstance(snapshot, dict) or not snapshot:
        return None, None
    seen = False
    any_cap = bg_cap = False
    for provider in snapshot.values():
        if not isinstance(provider, dict):
            continue
        buckets = provider.get("buckets")
        if not isinstance(buckets, dict) or not buckets:
            continue
        if provider.get("cooldowns"):
            seen = True
            continue
        inter = bg = True
        valid = True
        for bucket in buckets.values():
            if not isinstance(bucket, dict):
                valid = False
                break
            remaining_inter = _number(bucket.get("remaining_interactive",
                                                 bucket.get("daily_remaining")))
            remaining_bg = _number(bucket.get("remaining_background",
                                              bucket.get("daily_remaining")))
            if remaining_inter is None or remaining_bg is None:
                valid = False
                break
            inter = inter and remaining_inter > 0
            bg = bg and remaining_bg > 0
        if not valid:
            continue
        seen = True
        any_cap = any_cap or inter
        bg_cap = bg_cap or bg
    return (any_cap, bg_cap) if seen else (None, None)


def _ledger_rate_limits(ledger):
    if not isinstance(ledger, dict) or not ledger:
        return None
    total, seen = 0.0, False
    for provider in ledger.values():
        if not isinstance(provider, dict):
            continue
        recent = provider.get("recent")
        value = _number(recent.get("rate_limits")) if isinstance(recent, dict) else None
        if value is not None:
            total += value
            seen = True
    return total if seen else None


def assess(queue_status, *, autoscaler=None, quota_snapshot=None,
           provider_ledger=None, recent_rate_limits=None,
           throughput_per_hour=None, now=None, thresholds=None):
    """Advisory backpressure verdict for one queue status snapshot.

    ``queue_status`` is a ``QueueStore.status()`` / ``QueueClient.status()``
    dict, optionally enriched with a per-job ``priority``.  All other
    inputs are optional dicts/numbers from the autoscaler and store read
    APIs.  Returns a JSON-serialisable dict; executes nothing.
    """
    if not isinstance(queue_status, dict):
        raise ValueError("queue_status must be a dict")
    if thresholds is None:
        thresholds = Thresholds()
    elif not isinstance(thresholds, Thresholds):
        raise ValueError("thresholds must be a Thresholds instance")
    th = thresholds
    reasons = []

    def note(reason):
        if reason not in reasons:
            reasons.append(reason)

    moment = _timestamp(now)
    if now is not None and moment is None:
        note("now_unparseable")
    if moment is None:
        moment = _timestamp(queue_status.get("now"))
    if moment is None:
        moment = time.time()

    raw_jobs = queue_status.get("jobs")
    jobs = [row for row in raw_jobs[:MAX_JOBS_EXAMINED]
            if isinstance(row, dict)] if isinstance(raw_jobs, list) else None
    # Garbage rows / counts could hide leased work: fail closed to defer.
    malformed = (isinstance(raw_jobs, list)
                 and len(jobs) != min(len(raw_jobs), MAX_JOBS_EXAMINED)) or (
        "counts" in queue_status
        and not isinstance(queue_status["counts"], dict))
    if isinstance(raw_jobs, list) and len(raw_jobs) > MAX_JOBS_EXAMINED:
        note("jobs_truncated")
    counts = queue_status.get("counts")
    counts = counts if isinstance(counts, dict) else {}
    counted_pending = _count(counts.get("pending"))
    counted_leased = _count(counts.get("leased"))
    if ("pending" in counts and counted_pending is None) \
            or ("leased" in counts and counted_leased is None):
        malformed = True

    active_ids = set()
    raw_active = queue_status.get("active")
    if isinstance(raw_active, list):
        for entry in raw_active[:MAX_JOBS_EXAMINED]:
            if isinstance(entry, dict) and isinstance(entry.get("job_id"), str):
                active_ids.add(entry["job_id"])

    pending_rows = [r for r in jobs if r.get("state") == "pending"] if jobs else []
    leased_rows = [r for r in jobs if r.get("state") == "leased"] if jobs else []
    if jobs is None and counted_pending is None:
        depth = None
        note("queue_status_incomplete")
    else:
        depth = max(counted_pending or 0, len(pending_rows))
        if counted_pending is not None and jobs is not None \
                and counted_pending != len(pending_rows):
            note("counts_inconsistent")
    leased = max(counted_leased or 0, len(leased_rows), len(active_ids))

    # Oldest pending age; future timestamps are clock skew, clamped to 0.
    ages = []
    for row in pending_rows:
        created = _timestamp(row.get("created_at", row.get("created_ts")))
        if created is None:
            continue
        if created > moment:
            note("clock_skew")
        ages.append(max(0.0, moment - created))
    oldest_age = max(ages) if ages else None

    # Throughput: supplied wins, else finished jobs inside the window.
    throughput = _number(throughput_per_hour)
    throughput_source = "supplied" if throughput is not None else None
    if throughput_per_hour is not None and throughput is None:
        note("throughput_unparseable")
    if throughput is None and jobs:
        finished = 0
        for row in jobs:
            if row.get("state") not in ("done", "failed"):
                continue
            done_at = _timestamp(row.get("finished_at"))
            if done_at is not None and 0 <= moment - done_at <= th.throughput_window_seconds:
                finished += 1
        if finished:
            throughput = finished * 3600.0 / th.throughput_window_seconds
            throughput_source = "finished_jobs"
    eta = None
    if depth is not None and throughput:
        eta = depth * 3600.0 / throughput

    # Autoscaler signals.
    workers = {"current": None, "target": None}
    quota_cap = None
    brakes = []
    if isinstance(autoscaler, dict):
        workers["current"] = _count(autoscaler.get("current_workers"))
        workers["target"] = _count(autoscaler.get("target_workers"))
        quota_cap = _count(autoscaler.get("quota_cap"))
        raw_brakes = autoscaler.get("brakes")
        if isinstance(raw_brakes, list):
            brakes = [b for b in raw_brakes if isinstance(b, str)][:16]
    elif autoscaler is not None:
        note("autoscaler_unparseable")

    any_quota, bg_quota = _quota_capacity(quota_snapshot)
    rl = _number(recent_rate_limits)
    if rl is None:
        rl = _ledger_rate_limits(provider_ledger)

    # Pressure level from depth / age / ETA against the thresholds.
    if depth is None or malformed:
        if malformed:
            note("queue_status_malformed")
        pressure = "unknown"
    else:
        shed_level = (depth >= th.shed_depth
                      or (oldest_age is not None
                          and oldest_age >= th.shed_oldest_age_seconds)
                      or (eta is not None and eta >= th.shed_eta_seconds)
                      or (throughput == 0 and depth >= th.defer_depth))
        defer_level = (depth >= th.defer_depth
                       or (oldest_age is not None
                           and oldest_age >= th.defer_oldest_age_seconds)
                       or (eta is not None and eta >= th.defer_eta_seconds))
        critical = (depth >= 2 * th.shed_depth
                    or (oldest_age is not None
                        and oldest_age >= 2 * th.shed_oldest_age_seconds)
                    or (eta is not None and eta >= 2 * th.shed_eta_seconds))
        pressure = ("critical" if critical else "overloaded" if shed_level
                    else "strained" if defer_level else "normal")
    if depth is not None and depth >= th.defer_depth:
        note("queue_depth")
    if oldest_age is not None and oldest_age >= th.defer_oldest_age_seconds:
        note("oldest_pending_age")
    if eta is not None and eta >= th.defer_eta_seconds:
        note("eta_drain")
    if throughput == 0 and depth:
        note("throughput_zero")
    elif throughput is None and depth:
        note("throughput_unknown")

    # Admission per priority, then capacity overrides.
    if pressure == "normal":
        admission = {name: "accept" for name in PRIORITIES}
    elif pressure == "strained":
        admission = {"interactive": "accept", "normal": "accept",
                     "background": "defer"}
    elif pressure in ("overloaded", "critical"):
        admission = {"interactive": "accept", "normal": "defer",
                     "background": "shed"}
    else:  # unknown: fail closed, but never shed on missing data
        admission = {name: "defer" for name in PRIORITIES}

    no_capacity = any_quota is False or quota_cap == 0
    if any_quota is False:
        note("quota_exhausted")
    if quota_cap == 0:
        note("autoscaler_quota_cap_zero")
    if no_capacity:
        # No provider can run anything: defer all, shed nothing extra --
        # quota resets, so queued work keeps its place.
        admission = {name: ("shed" if admission[name] == "shed" else "defer")
                     for name in PRIORITIES}
    elif bg_quota is False:
        note("quota_reserve")
        if admission["background"] == "accept":
            admission["background"] = "defer"
    if workers["current"] == 0 and depth:
        note("no_workers")
        for name in ("normal", "background"):
            if admission[name] == "accept":
                admission[name] = "defer"
        if pressure == "critical" and admission["interactive"] == "accept":
            admission["interactive"] = "defer"
    if brakes:
        note("autoscaler_brakes")
        if admission["background"] == "accept":
            admission["background"] = "defer"
    if rl is not None and rl >= th.rate_limit_defer:
        note("recent_rate_limits")
        if admission["background"] == "accept":
            admission["background"] = "defer"

    # Shed candidates: pending, explicitly background, never attempted, no
    # lease markers, not active, unique id, parseable creation time.
    protected = {"leased_or_active": 0, "unknown_priority": 0,
                 "non_background_pending": 0, "attempted": 0, "ambiguous": 0}
    candidates = []
    if admission["background"] == "shed" and jobs is not None:
        id_counts = {}
        for row in jobs:
            if isinstance(row.get("id"), str):
                id_counts[row["id"]] = id_counts.get(row["id"], 0) + 1
        for row in pending_rows:
            jid = row.get("id")
            if not isinstance(jid, str) or not jid or id_counts.get(jid, 0) != 1:
                protected["ambiguous"] += 1
                continue
            if jid in active_ids or row.get("lease_until") or row.get("lease_node") \
                    or row.get("lease"):
                protected["leased_or_active"] += 1
                continue
            priority = _priority(row)
            if priority is None:
                protected["unknown_priority"] += 1
                continue
            if priority != "background":
                protected["non_background_pending"] += 1
                continue
            attempts = _count(row.get("attempts"))
            if attempts is None or attempts > 0:
                protected["attempted"] += 1
                continue
            created = _timestamp(row.get("created_at", row.get("created_ts")))
            if created is None:
                protected["ambiguous"] += 1
                continue
            candidates.append((created, jid))
        protected["leased_or_active"] += len(leased_rows)
        # Newest first: work that has waited longest keeps its place.
        candidates.sort(reverse=True)
        if depth is not None and depth > th.defer_depth:
            needed = depth - th.defer_depth
        else:  # shed triggered by age/ETA/zero throughput, not depth
            needed = max(1, len(candidates) // 2)
        candidates = candidates[:min(needed, th.max_shed_per_assessment)]
        if not candidates:
            note("no_sheddable_candidates")
    elif admission["background"] == "shed":
        note("no_sheddable_candidates")
    shed_candidates = [jid for _, jid in candidates]

    verdict = ("shed" if "shed" in admission.values()
               else "defer" if "defer" in admission.values() else "accept")
    if verdict == "accept":
        retry_after = 0.0
    elif throughput and depth is not None and depth > th.defer_depth:
        retry_after = (depth - th.defer_depth) * 3600.0 / throughput
    elif eta is not None:
        retry_after = min(eta, th.defer_eta_seconds)
    else:
        retry_after = 300.0
    retry_after = round(min(max(retry_after, 0.0), _MAX_RETRY_AFTER), 3)

    return {
        "verdict": verdict,
        "admission": admission,
        "pressure": pressure,
        "reasons": reasons,
        "signals": {
            "pending_depth": depth,
            "leased": leased,
            "oldest_pending_age_seconds": (
                round(oldest_age, 3) if oldest_age is not None else None),
            "throughput_per_hour": (
                round(throughput, 4) if throughput is not None else None),
            "throughput_source": throughput_source,
            "eta_drain_seconds": round(eta, 3) if eta is not None else None,
            "workers": workers,
            "autoscaler_quota_cap": quota_cap,
            "autoscaler_brakes": brakes,
            "quota_capacity": any_quota,
            "quota_background_capacity": bg_quota,
            "recent_rate_limits": round(rl, 4) if rl is not None else None,
        },
        "thresholds": asdict(th),
        "shed_candidates": shed_candidates,
        "shed_count": len(shed_candidates),
        "protected": protected,
        "retry_after_seconds": retry_after,
        "advisory_only": True,
        "executes_nothing": True,
    }


def assess_sources(queue=None, store=None, autoscaler_decision=None, **kwargs):
    """Compose the live read APIs, then :func:`assess`.  Reads only.

    ``queue`` needs ``status()`` (QueueStore or QueueClient); ``store``
    needs any of ``quota_snapshot()``, ``provider_ledger()``,
    ``recent_rate_limits(seconds)`` and ``get_state("autoscaler")``.
    A failing source becomes an unknown signal plus a ``source_errors``
    entry naming only the exception type -- never its message, which
    could carry a token -- and the verdict fails closed to ``defer``.
    """
    errors = []
    status = {}
    if queue is not None:
        try:
            status = queue.status()
            if not isinstance(status, dict):
                raise TypeError("status is not a dict")
        except Exception as exc:  # advisory read must not take caller down
            errors.append(f"queue:{type(exc).__name__}")
            status = {}
    snapshot = ledger = rate_limits = None
    if store is not None:
        for name, call in (
                ("quota_snapshot", lambda: store.quota_snapshot()),
                ("provider_ledger", lambda: store.provider_ledger()),
                ("recent_rate_limits", lambda: store.recent_rate_limits(600))):
            try:
                value = call()
            except Exception as exc:
                errors.append(f"store.{name}:{type(exc).__name__}")
                continue
            if name == "quota_snapshot":
                snapshot = value
            elif name == "provider_ledger":
                ledger = value
            else:
                rate_limits = value
        if autoscaler_decision is None:
            try:
                raw = store.get_state("autoscaler")
                if isinstance(raw, str) and raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        autoscaler_decision = parsed
            except Exception as exc:
                errors.append(f"store.get_state:{type(exc).__name__}")
    out = assess(status, autoscaler=autoscaler_decision,
                 quota_snapshot=snapshot, provider_ledger=ledger,
                 recent_rate_limits=rate_limits, **kwargs)
    if errors:
        out["source_errors"] = errors
        if out["verdict"] == "accept":
            out["verdict"] = "defer"
            out["admission"] = {name: ("defer" if v == "accept" else v)
                                for name, v in out["admission"].items()}
            out["retry_after_seconds"] = max(out["retry_after_seconds"], 60.0)
        if "source_unavailable" not in out["reasons"]:
            out["reasons"].append("source_unavailable")
    return out
