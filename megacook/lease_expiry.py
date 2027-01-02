"""Offline lease-expiry forecast for the shared remote queue.

``remote_queue.QueueStore`` only reveals expiry by *acting* on it: every
public method first reaps leases whose time ran out (requeue or fail), so
there is no way to ask, ahead of time and without mutating anything,
"which leases are about to lapse, which already have, and in what order
would it be safe to reclaim them?"  Operators planning a node drain or
diagnosing a stuck rig need exactly that, from a copied state file.

This module is that forecast.  It is pure and offline: it reads a queue
state dict (the ``QueueStore`` state file shape), a bare list of job rows,
or a ``QueueStore.status()`` payload, and classifies every lease as

* ``expired``       -- provably past ``lease_until_ts`` even after allowing
                       ``skew_seconds`` of clock error; the only bucket ever
                       marked ``reclaimable``;
* ``expiring_soon`` -- lapses within ``soon_seconds``, or lapsed so recently
                       that clock skew could still explain it;
* ``live``          -- comfortably inside its lease;
* ``corrupt``       -- the row cannot prove anything (NaN/inf/string/bool
                       timestamps, missing lease, duplicate ids, a lease on
                       a non-leased job, ``lease_until`` before acquisition,
                       acquisition in the future, absurd timestamps).

Safety rules, in order:

* A live, soon, or corrupt lease is **never** reclaimable.  Corrupt fails
  closed: ``QueueStore._expire`` treats a missing timestamp as 0 and reaps,
  but a forecast must not bless reclaiming a lease it cannot read -- the
  worker may be alive and heartbeating against a row we misread.
* Clock skew fails closed.  ``effective_now`` mirrors ``QueueStore._now``'s
  monotonic clamp (``max(now, last_seen_ts)``), but if ``last_seen_ts`` is
  corrupt/non-finite, or ahead of ``now`` by more than ``skew_seconds``
  (the wall clock stepped backwards), the clock is ``suspect`` and nothing
  is marked reclaimable at all.
* Nothing is mutated, no store method is called, and prompt/answer/meta/
  history text is never copied into the output -- only job/node/worker ids
  (bounded strings), attempt counts, and timestamps.
"""
from __future__ import annotations

import calendar
import math
import time

__all__ = ["forecast_lease_expiry", "render_lease_expiry"]

# Same sanity ceiling heartbeat.py uses for peer timestamps (2100-01-01 UTC):
# a finite but absurd lease_until would otherwise pin a job "live" for
# millennia and hide a dead worker forever.
_MAX_TS = 4102444800.0
_MAX_JOBS = 100_000
_MAX_SOON_SECONDS = 7 * 24 * 3600.0
_MAX_SKEW_SECONDS = 3600.0
_MAX_ID_CHARS = 128


def _finite(value):
    """float(value) for a non-bool finite int/float in range, else None.

    Strings are never coerced: ``float("123")`` succeeding on a corrupt row
    is how a planted timestamp would get a live lease reclaimed.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number) or number < 0 or number > _MAX_TS:
        return None
    return number


def _param(value, name, ceiling):
    number = _finite(value)
    if number is None or number > ceiling:
        raise ValueError("%s must be a finite number in [0, %g]" % (name, ceiling))
    return number


def _bounded_text(value):
    if isinstance(value, str) and 0 < len(value) <= _MAX_ID_CHARS:
        return value
    return None


def _attempts(job):
    """(attempts, max_attempts) as sane ints, or (None, None) if unreadable."""
    out = []
    for key in ("attempts", "max_attempts"):
        value = job.get(key)
        if type(value) is int and 0 <= value <= 1000:
            out.append(value)
        else:
            out.append(None)
    return out[0], out[1]


def _parse_iso(value):
    """Strict ``YYYY-MM-DDTHH:MM:SSZ`` (remote_queue.utcnow) -> epoch or None."""
    if not isinstance(value, str) or len(value) != 20:
        return None
    try:
        parts = time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return _finite(float(calendar.timegm(parts)))


def _normalise(source):
    """Return (job_rows, last_seen_raw) from a state/status dict or row list.

    Status payloads carry no ``lease`` dict, only ``lease_until``/``lease_node``
    per job plus worker ids in ``active``; they are reshaped into the raw-row
    form so one classifier serves both.  Note ``status()`` itself reaps, so a
    status forecast mainly shows soon/live; a copied state file is where
    already-expired leases are visible before anyone acts on them.
    """
    if isinstance(source, (list, tuple)):
        return list(source), None
    if not isinstance(source, dict):
        raise ValueError("source must be a queue state/status dict or a list of job rows")
    jobs = source.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("source['jobs'] must be a list")
    if "last_seen_ts" in source or any(
            isinstance(j, dict) and "lease" in j for j in jobs):
        return list(jobs), source.get("last_seen_ts")
    workers = {}
    active = source.get("active")
    if isinstance(active, list):
        for row in active:
            if isinstance(row, dict):
                workers[row.get("job_id")] = row.get("worker_id")
    rows = []
    for job in jobs:
        if not isinstance(job, dict):
            rows.append(job)
            continue
        row = dict(job)
        if job.get("state") == "leased" or job.get("lease_until") is not None:
            row["lease"] = {
                "node": job.get("lease_node"),
                "worker_id": workers.get(job.get("id")),
                "lease_until_ts": _parse_iso(job.get("lease_until")),
            }
        rows.append(row)
    last_seen = _parse_iso(source.get("now")) if "now" in source else None
    return rows, last_seen


def forecast_lease_expiry(source, *, now=None, soon_seconds=300.0,
                          skew_seconds=30.0):
    """Classify every lease in ``source`` without mutating or reaping anything.

    ``now`` defaults to the wall clock; pass it explicitly for reproducible
    forecasts.  Returns a JSON-safe dict with per-lease ``entries`` (sorted
    by expiry, corrupt last), bucket ``counts``, a ``reclaim_order`` of job
    ids that are provably expired (longest-expired first), the next upcoming
    expiry, and clock diagnostics.  Only ``expired`` entries are reclaimable,
    and only when the clock is not suspect.
    """
    soon = _param(soon_seconds, "soon_seconds", _MAX_SOON_SECONDS)
    skew = _param(skew_seconds, "skew_seconds", _MAX_SKEW_SECONDS)
    if now is None:
        now = time.time()
    now = _finite(now)
    if now is None:
        raise ValueError("now must be a finite epoch timestamp")
    rows, last_seen_raw = _normalise(source)
    if len(rows) > _MAX_JOBS:
        raise ValueError("too many job rows (%d > %d)" % (len(rows), _MAX_JOBS))

    # Clock handling mirrors QueueStore._now's monotonic clamp, but a
    # corrupt or far-future last_seen means our notion of "now" cannot be
    # trusted to condemn a lease: fail closed, reclaim nothing.
    suspect = False
    last_seen = None
    if last_seen_raw is not None:
        last_seen = _finite(last_seen_raw)
        if last_seen is None or last_seen > now + skew:
            suspect = True
    effective_now = max(now, last_seen) if last_seen is not None else now

    # Duplicate job ids make identity ambiguous: every copy is corrupt.
    id_counts = {}
    for job in rows:
        if isinstance(job, dict):
            job_id = _bounded_text(job.get("id"))
            if job_id is not None:
                id_counts[job_id] = id_counts.get(job_id, 0) + 1

    entries = []
    counts = {"expired": 0, "expiring_soon": 0, "live": 0, "corrupt": 0,
              "not_leased": 0}
    for job in rows:
        if not isinstance(job, dict):
            counts["corrupt"] += 1
            entries.append(_entry(None, "corrupt", "row_not_an_object"))
            continue
        state = job.get("state")
        lease = job.get("lease")
        if state != "leased":
            if lease:
                counts["corrupt"] += 1
                entries.append(_entry(job, "corrupt", "lease_on_non_leased_job"))
            else:
                counts["not_leased"] += 1
            continue
        job_id = _bounded_text(job.get("id"))
        if job_id is None:
            counts["corrupt"] += 1
            entries.append(_entry(job, "corrupt", "missing_job_id"))
            continue
        if id_counts.get(job_id, 0) > 1:
            counts["corrupt"] += 1
            entries.append(_entry(job, "corrupt", "duplicate_job_id"))
            continue
        if not isinstance(lease, dict) or not lease:
            counts["corrupt"] += 1
            entries.append(_entry(job, "corrupt", "missing_lease"))
            continue
        until = _finite(lease.get("lease_until_ts"))
        if until is None:
            counts["corrupt"] += 1
            entries.append(_entry(job, "corrupt", "bad_lease_until_ts"))
            continue
        acquired_raw = lease.get("acquired_ts")
        if acquired_raw is not None:
            acquired = _finite(acquired_raw)
            if acquired is None:
                counts["corrupt"] += 1
                entries.append(_entry(job, "corrupt", "bad_acquired_ts", until))
                continue
            if acquired > effective_now + skew:
                counts["corrupt"] += 1
                entries.append(_entry(job, "corrupt", "acquired_in_future", until))
                continue
            if until < acquired:
                counts["corrupt"] += 1
                entries.append(_entry(job, "corrupt", "expires_before_acquired", until))
                continue
        remaining = until - effective_now
        if until <= effective_now - skew:
            status, reason = "expired", "lease_until_passed_beyond_skew"
        elif until <= effective_now + soon:
            status = "expiring_soon"
            reason = ("lapsed_within_skew_window" if remaining <= 0
                      else "lapses_within_soon_window")
        else:
            status, reason = "live", "inside_lease"
        counts[status] += 1
        entry = _entry(job, status, reason, until)
        entry["seconds_remaining"] = round(remaining, 3)
        # Reclaimable is the whole point of the guard rails above: provably
        # expired *and* a trustworthy clock.  Everything else, never.
        entry["reclaimable"] = status == "expired" and not suspect
        attempts, max_attempts = _attempts(job)
        if attempts is not None and max_attempts is not None and max_attempts >= 1:
            # QueueStore._expire fails the job once attempts are exhausted,
            # otherwise it goes back to pending for another worker.
            entry["on_reclaim"] = "fail" if attempts >= max_attempts else "requeue"
        entries.append(entry)

    # Expiry order for real leases (reclaim-safe: longest-expired first,
    # job id breaks ties deterministically); corrupt rows last, by id.
    entries.sort(key=lambda e: (e["status"] == "corrupt",
                                e["lease_until_ts"] if e["lease_until_ts"] is not None
                                else math.inf,
                                e["job_id"] or ""))
    reclaim_order = [e["job_id"] for e in entries if e["reclaimable"]]
    upcoming = [e["lease_until_ts"] for e in entries
                if e["status"] in ("live", "expiring_soon")
                and e["lease_until_ts"] is not None
                and e["lease_until_ts"] > effective_now]
    next_expiry = min(upcoming) if upcoming else None
    return {
        "ok": True,
        "now": now,
        "effective_now": effective_now,
        "soon_seconds": soon,
        "skew_seconds": skew,
        "clock": {"last_seen_ts": last_seen, "suspect": suspect},
        "counts": counts,
        "entries": entries,
        "reclaim_order": reclaim_order,
        "next_expiry_ts": next_expiry,
        "seconds_to_next_expiry": (round(next_expiry - effective_now, 3)
                                   if next_expiry is not None else None),
    }


def _entry(job, status, reason, until=None):
    lease = job.get("lease") if isinstance(job, dict) else None
    if not isinstance(lease, dict):
        lease = {}
    attempts, max_attempts = _attempts(job) if isinstance(job, dict) else (None, None)
    return {
        "job_id": _bounded_text(job.get("id")) if isinstance(job, dict) else None,
        "status": status,
        "reason": reason,
        "reclaimable": False,
        "node": _bounded_text(lease.get("node")),
        "worker_id": _bounded_text(lease.get("worker_id")),
        "lease_until_ts": until,
        "seconds_remaining": None,
        "attempts": attempts,
        "max_attempts": max_attempts,
        "on_reclaim": "unknown",
    }


def render_lease_expiry(forecast):
    """One-screen text forecast; ids and timings only, never prompt text."""
    counts = forecast["counts"]
    lines = [
        "lease expiry forecast: expired=%d expiring_soon=%d live=%d "
        "corrupt=%d not_leased=%d" % (counts["expired"], counts["expiring_soon"],
                                      counts["live"], counts["corrupt"],
                                      counts["not_leased"]),
    ]
    if forecast["clock"]["suspect"]:
        lines.append("clock suspect (last_seen_ts=%s): nothing is reclaimable"
                     % forecast["clock"]["last_seen_ts"])
    if forecast["seconds_to_next_expiry"] is not None:
        lines.append("next expiry in %.0fs" % forecast["seconds_to_next_expiry"])
    for entry in forecast["entries"]:
        remaining = entry["seconds_remaining"]
        when = ("%.0fs remaining" % remaining if remaining is not None
                else "expiry unknown")
        lines.append("  %-8s %-13s node=%s worker=%s %s on_reclaim=%s%s" % (
            entry["job_id"] or "?", entry["status"], entry["node"] or "-",
            entry["worker_id"] or "-", when, entry["on_reclaim"],
            " RECLAIMABLE" if entry["reclaimable"] else ""))
    return "\n".join(lines)
