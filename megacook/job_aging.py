"""Offline job-aging / starvation report for the queue and batch lanes.

Why: ``remote_queue`` claims strictly in enqueue order and ``batch`` runs
its manifest order, so neither surface answers "which waiting jobs have
been starved, and in what order should an operator bump them?"  A job can
sit pending behind newer work (model filtering, quota pauses, a dead
node) with nothing flagging its age.

This module is a pure, read-only report over data the caller already has:

* raw ``remote_queue`` job rows (``created_ts`` / ``lease.lease_until_ts``)
  or the ``QueueStore.status()`` / ``GET /queue/status`` shape
  (``created_at`` / ``lease_until`` ISO strings) via
  :func:`rows_from_queue_status`;
* a ``batch`` checkpoint manifest (``order`` minus ``results``, aged from
  the manifest ``created_at`` -- batch records no per-record enqueue time)
  via :func:`rows_from_batch_manifest`.

Safety properties:

* **Read-only** -- inputs are never mutated and nothing is enqueued,
  claimed, reordered or written.  The bump order is a suggestion for an
  operator / future scheduler, not an action.
* **Ids and ages only** -- prompt, answer and result text are never copied
  into the report (adapters whitelist fields; the report builds fresh
  dicts), so the output is safe to log or paste.
* **Live leases are never bumped** -- a ``leased`` job whose lease is
  still live is excluded from waiting/starved/bump lists; an expired
  lease counts as waiting again, matching ``remote_queue`` requeueing.
* **Clock skew fails closed** -- a job apparently created more than
  ``max_clock_skew_seconds`` in the future is counted corrupt and
  excluded, never clamped into a bump suggestion; small future offsets
  within the skew allowance clamp to age 0.
* **Corrupt rows are counted, not crashed on** -- non-dict rows, bad ids,
  unknown states, unparseable/naive timestamps, bad attempt counts,
  duplicates and leased-without-a-lease rows increment ``corrupt_rows``
  and are excluded.  Accounting always holds:
  ``total_rows == waiting + live_leased + terminal + corrupt_rows``.
"""
from __future__ import annotations

import math
import time
from datetime import datetime

__all__ = [
    "aging_report",
    "combined_aging_report",
    "rows_from_batch_manifest",
    "rows_from_queue_status",
    "DEFAULT_BUCKET_EDGES_SECONDS",
    "DEFAULT_MAX_CLOCK_SKEW_SECONDS",
    "DEFAULT_STARVATION_THRESHOLD_SECONDS",
    "MAX_ROWS",
]

DEFAULT_STARVATION_THRESHOLD_SECONDS = 3600.0
DEFAULT_MAX_CLOCK_SKEW_SECONDS = 60.0
DEFAULT_BUCKET_EDGES_SECONDS = (60.0, 300.0, 900.0, 3600.0, 14400.0)
MAX_ROWS = 100_000
_MAX_SECONDS = 365.0 * 24 * 3600
_MAX_ID_CHARS = 512
_MAX_ATTEMPTS = 10_000
_STATES = ("pending", "leased", "done", "failed")
# remote_queue stores created_ts as a float and created_at truncated to the
# second, so the two may legitimately differ by under a second.
_TS_AGREE_SECONDS = 2.0


# ------------------------------------------------------------------ config
def _seconds(value, name, lo, hi, *, lo_inclusive):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError("%s must be a finite number of seconds" % name)
    value = float(value)
    if value > hi or (value < lo if lo_inclusive else value <= lo):
        raise ValueError("%s is out of range" % name)
    return value


def _validate_config(now, threshold, skew, edges):
    now = _seconds(time.time() if now is None else now, "now",
                   0.0, 2.0 ** 33, lo_inclusive=False)  # epoch, to ~2242
    threshold = _seconds(threshold, "starvation_threshold_seconds",
                         0.0, _MAX_SECONDS, lo_inclusive=False)
    skew = _seconds(skew, "max_clock_skew_seconds",
                    0.0, 86400.0, lo_inclusive=True)
    if isinstance(edges, (str, bytes)) or not isinstance(edges, (list, tuple)) \
            or not 1 <= len(edges) <= 32:
        raise ValueError("bucket_edges_seconds must be 1..32 edges")
    edges = tuple(_seconds(e, "bucket edge", 0.0, _MAX_SECONDS,
                           lo_inclusive=False) for e in edges)
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("bucket_edges_seconds must strictly increase")
    return now, threshold, skew, edges


def _label(seconds):
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size and seconds % size == 0:
            return "%d%s" % (seconds // size, unit)
    return "%gs" % seconds


# ------------------------------------------------------------------ parsing
def _parse_ts(value):
    """Epoch seconds from a number or tz-aware ISO string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value > 0 else None
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return None  # naive timestamp: timezone unknown, fail closed
        ts = parsed.timestamp()
        return ts if math.isfinite(ts) and ts > 0 else None
    return None


def _created_ts(row):
    """(ts, ok): reconcile created_ts / created_at when both are present."""
    raw_ts, raw_at = row.get("created_ts"), row.get("created_at")
    ts = _parse_ts(raw_ts) if raw_ts is not None else None
    at = _parse_ts(raw_at) if raw_at is not None else None
    if raw_ts is not None and ts is None:
        return None, False
    if raw_at is not None and at is None:
        return None, False
    if ts is not None and at is not None \
            and abs(ts - at) > _TS_AGREE_SECONDS:
        return None, False
    chosen = ts if ts is not None else at
    return chosen, chosen is not None


def _lease_until_ts(row):
    """(ts, present, ok) from raw lease dict or status-shape fields."""
    lease = row.get("lease")
    candidates = []
    if isinstance(lease, dict):
        candidates += [lease.get("lease_until_ts"), lease.get("lease_until")]
    elif lease is not None:
        return None, True, False
    candidates += [row.get("lease_until_ts"), row.get("lease_until")]
    present = [c for c in candidates if c is not None]
    if not present:
        return None, False, True
    parsed = [_parse_ts(c) for c in present]
    if any(p is None for p in parsed):
        return None, True, False
    if max(parsed) - min(parsed) > _TS_AGREE_SECONDS:
        return None, True, False
    return parsed[0], True, True


def _valid_id(value):
    return isinstance(value, str) and 1 <= len(value) <= _MAX_ID_CHARS \
        and value.strip() == value and bool(value.strip()) \
        and not any(ord(c) < 32 or ord(c) == 127 for c in value)


def _valid_attempts(row):
    attempts = row.get("attempts", 0)
    if isinstance(attempts, bool) or not isinstance(attempts, int) \
            or not 0 <= attempts <= _MAX_ATTEMPTS:
        return None
    return attempts


# ------------------------------------------------------------------ report
def aging_report(rows, *, now=None,
                 starvation_threshold_seconds=DEFAULT_STARVATION_THRESHOLD_SECONDS,
                 max_clock_skew_seconds=DEFAULT_MAX_CLOCK_SKEW_SECONDS,
                 bucket_edges_seconds=DEFAULT_BUCKET_EDGES_SECONDS):
    """Age/starvation report over job rows.  Pure and read-only.

    ``rows`` are dicts in either remote_queue shape (see module docstring).
    Waiting = ``pending``, plus ``leased`` with an expired lease.  Starved
    = waiting with ``age_seconds >= starvation_threshold_seconds``.
    ``priority_bump_order`` lists starved ids oldest first (ties: more
    attempts first, then id), so the order is deterministic.
    """
    now, threshold, skew, edges = _validate_config(
        now, starvation_threshold_seconds, max_clock_skew_seconds,
        bucket_edges_seconds)
    if isinstance(rows, (str, bytes, dict)) or rows is None:
        raise ValueError("rows must be an iterable of job dicts")
    rows = list(rows)
    if len(rows) > MAX_ROWS:
        raise ValueError("too many rows (over %d); refusing" % MAX_ROWS)

    waiting, seen = [], set()
    live_leased = terminal = corrupt = clock_skew = expired_waiting = 0
    for row in rows:
        if not isinstance(row, dict) or not _valid_id(row.get("id")) \
                or row.get("state") not in _STATES \
                or row["id"] in seen or _valid_attempts(row) is None:
            corrupt += 1
            continue
        seen.add(row["id"])
        created, ok = _created_ts(row)
        lease_until, lease_present, lease_ok = _lease_until_ts(row)
        if not lease_ok:
            corrupt += 1
            continue
        if row["state"] in ("done", "failed"):
            # Terminal rows need no age, but a present-but-corrupt
            # timestamp still counts as corrupt rather than vanishing.
            if (row.get("created_ts") is not None
                    or row.get("created_at") is not None) and not ok:
                corrupt += 1
            else:
                terminal += 1
            continue
        if not ok:
            corrupt += 1
            continue
        if row["state"] == "leased" and not lease_present:
            corrupt += 1  # cannot prove the lease is dead: never bump it
            continue
        if row["state"] == "pending" and lease_present \
                and lease_until > now:
            corrupt += 1  # pending yet live-leased: contradictory, exclude
            continue
        if created > now + skew:
            corrupt += 1
            clock_skew += 1
            continue
        if row["state"] == "leased" and lease_until > now:
            live_leased += 1
            continue
        expired = row["state"] == "leased"
        expired_waiting += 1 if expired else 0
        waiting.append({
            "id": row["id"],
            "age_seconds": max(0.0, now - created),
            "attempts": _valid_attempts(row),
            "expired_lease": expired,
        })

    waiting.sort(key=lambda e: (-e["age_seconds"], -e["attempts"], e["id"]))
    starved = [e for e in waiting if e["age_seconds"] >= threshold]

    buckets = []
    bounds = [0.0, *edges, None]
    for lo, hi in zip(bounds, bounds[1:]):
        ids = [e["id"] for e in waiting
               if e["age_seconds"] >= lo and (hi is None or e["age_seconds"] < hi)]
        label = ("<%s" % _label(hi)) if lo == 0.0 else (
            ">=%s" % _label(lo)) if hi is None else (
            "%s-%s" % (_label(lo), _label(hi)))
        buckets.append({"label": label, "min_seconds": lo,
                        "max_seconds": hi, "count": len(ids),
                        "job_ids": ids})

    return {
        "now": now,
        "starvation_threshold_seconds": threshold,
        "max_clock_skew_seconds": skew,
        "total_rows": len(rows),
        "waiting": len(waiting),
        "live_leased": live_leased,
        "expired_lease_waiting": expired_waiting,
        "terminal": terminal,
        "corrupt_rows": corrupt,
        "clock_skew_rows": clock_skew,
        "starved_count": len(starved),
        "oldest_waiting_age_seconds":
            waiting[0]["age_seconds"] if waiting else None,
        "buckets": buckets,
        "waiting_jobs": waiting,
        "starved": starved,
        "priority_bump_order": [e["id"] for e in starved],
    }


# ------------------------------------------------------------------ adapters
def rows_from_queue_status(status):
    """Whitelisted rows from a ``QueueStore.status()`` payload.

    Only id/state/timestamps/attempts survive; prompt/result text in the
    payload (status rows carry none, but a hostile payload might) is
    dropped here, before the report ever sees it.  A live lease named in
    ``active`` fills a missing ``lease_until`` on its job row.
    """
    if not isinstance(status, dict) or not isinstance(status.get("jobs"), list):
        raise ValueError("queue status must be a dict with a jobs list")
    active_until = {}
    active = status.get("active") or []
    if isinstance(active, list):
        for entry in active:
            if isinstance(entry, dict) and _valid_id(entry.get("job_id")):
                active_until[entry["job_id"]] = entry.get("lease_until")
    rows = []
    for job in status["jobs"]:
        if not isinstance(job, dict):
            rows.append(job)  # counted corrupt by aging_report
            continue
        row = {k: job.get(k) for k in
               ("id", "state", "created_ts", "created_at", "attempts",
                "lease_until_ts", "lease_until")
               if job.get(k) is not None}
        if "lease_until" not in row and "lease_until_ts" not in row \
                and active_until.get(job.get("id")) is not None:
            row["lease_until"] = active_until[job["id"]]
        rows.append(row)
    return rows


def rows_from_batch_manifest(manifest):
    """Pending rows from a batch checkpoint manifest.

    Batch records no per-record enqueue time, so pending records
    (``order`` minus ``results``) age from the manifest ``created_at``:
    an upper bound on true waiting time, which is the safe direction for
    a starvation flag.  A complete/cancelled/error manifest has nothing
    waiting and yields no rows; an unknown status fails closed.
    """
    if not isinstance(manifest, dict):
        raise ValueError("batch manifest must be a dict")
    status = manifest.get("status")
    if status in ("complete", "cancelled", "error"):
        return []
    if status not in ("running", "paused"):
        raise ValueError("batch manifest status %r is not recognised"
                         % (status,))
    order, results = manifest.get("order"), manifest.get("results") or {}
    if not isinstance(order, list) or not isinstance(results, dict):
        raise ValueError("batch manifest order/results are corrupt")
    rows = []
    for rid in order:
        try:
            done = rid in results
        except TypeError:
            done = False  # unhashable id: kept, counted corrupt downstream
        if not done:
            rows.append({"id": rid, "state": "pending",
                         "created_at": manifest.get("created_at"),
                         "attempts": 0})
    return rows


def combined_aging_report(*, queue_status=None, batch_manifest=None,
                          rows=None, **kwargs):
    """One report across queue status, batch manifest and/or raw rows.

    Duplicate ids across sources count as corrupt (first source wins:
    raw ``rows``, then queue, then batch), so a job mirrored in two
    lanes is never double-bumped.
    """
    combined = list(rows) if rows is not None else []
    if queue_status is not None:
        combined += rows_from_queue_status(queue_status)
    if batch_manifest is not None:
        combined += rows_from_batch_manifest(batch_manifest)
    return aging_report(combined, **kwargs)
