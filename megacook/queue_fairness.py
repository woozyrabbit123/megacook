"""Queue fairness report: who is waiting, who has been served, who starves.

megacook's queues are first-come-first-served: ``remote_queue`` claims the
oldest pending job and ``batch`` runs records in input order.  That is fair
only if every submitter enqueues at the same rate.  One submitter flooding
the queue (a 1,000-record batch) silently pushes everyone else's handful of
jobs behind all of it, and nothing in the existing status views shows the
skew: ``QueueStore.status()`` and ``batch_status()`` report totals, not
shares.

This module composes those existing views into one advisory report:

* pending / completed / failed counts by submitter and by category
  (remote-queue ``kind`` / batch ``kind``), from remote-queue job records
  (full state rows or a ``{"jobs": [...]}`` status/state dict), batch
  manifests, and id-less ``batch_status()`` dicts;
* each submitter's share of the pending queue versus the fair share
  (``1 / submitters-with-pending-work``) and their share of completed work;
* starved submitters: pending work older than a threshold that has had no
  (or far below fair-share) completed service;
* an advisory rebalance order for the pending job ids that compensates for
  past service -- the submitter with the fewest completed-plus-scheduled
  jobs goes next, FIFO within a submitter;
* store throughput from a ``Store.usage_summary()``-shaped dict, with a
  jobs-per-hour rate and pending ETA only when the caller supplies the
  window the summary covers (no rate is fabricated without one).

Safety properties:

* **Advisory only.**  Nothing is reordered, claimed, leased or written;
  inputs are never mutated.  Applying the suggested order is an operator
  decision elsewhere.
* **Live leases are excluded** from pending shares and from the rebalance
  order -- work a worker already holds is never proposed for reordering.
  A lease with no parseable expiry is treated as live (fail safe); an
  expired lease counts as pending, matching ``QueueStore`` requeueing it.
* **Ids and counts only.**  Prompts, answers, results and arbitrary ``meta``
  values never appear.  Submitter/category labels are bounded, control
  characters fold to ``"unknown"``, and only ids matching the remote-queue
  id shape are echoed (unsafe ids are counted, not emitted).
* **Bounded.**  At most ``MAX_JOBS`` entries are examined, group counts are
  capped, and the rebalance order is capped; truncation is reported, never
  silent.  Unknown submitters are reported as ``"unknown"`` -- including
  when they are the ones starving -- never dropped or invented.
"""
from __future__ import annotations

import heapq
import math
import re
import time
from datetime import datetime, timezone

__all__ = ["queue_fairness_report", "MAX_JOBS", "MAX_GROUPS", "UNKNOWN"]

UNKNOWN = "unknown"
MAX_JOBS = 100_000          # matches batch.MAX_RECORDS; examined-entry cap
MAX_GROUPS = 1_000          # distinct submitters / categories before folding
MAX_LABEL_CHARS = 64
MAX_COUNT = 10 ** 12        # sanitised throughput counters
MAX_AGGREGATE = 100_000     # id-less batch_status counts (one batch's cap)
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SUBMITTER_KEYS = ("submitter", "submitted_by", "owner")
_STATES = ("pending", "leased", "done", "failed")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _label(value):
    """A bounded submitter/category label, or UNKNOWN.  Never echoes junk."""
    if not isinstance(value, str):
        return UNKNOWN
    value = value.strip()
    if not value or len(value) > MAX_LABEL_CHARS:
        return UNKNOWN
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return UNKNOWN
    return value


def _safe_id(value):
    """The id to echo in the rebalance order, or None (counted, not echoed)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str) or ".." in value:
        return None
    return value if _ID_RE.fullmatch(value) else None


def _timestamp(value):
    """Epoch seconds from a number or an ISO-8601 string, else None."""
    number = _finite_number(value)
    if number is not None:
        return number
    if isinstance(value, str) and len(value) <= 64:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _counter(value):
    """A sanitised non-negative count; hostile values become 0."""
    number = _finite_number(value)
    if number is None or number < 0:
        return 0
    return min(int(number), MAX_COUNT)


def _pick(row, keys):
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    meta = row.get("meta")
    if isinstance(meta, dict):
        for key in keys:
            if meta.get(key) is not None:
                return meta[key]
    return None


class _Accumulator:
    def __init__(self):
        self.submitters = {}
        self.categories = {}
        self.totals = {"pending": 0, "completed": 0, "failed": 0,
                       "leased_live_excluded": 0, "expired_lease_pending": 0,
                       "examined": 0, "skipped_invalid": 0, "duplicates": 0,
                       "truncated": False}
        self.pending_with_ids = 0
        self._seq = 0

    def _group(self, table, name, factory):
        if name not in table:
            if len(table) >= MAX_GROUPS and name != UNKNOWN:
                name = UNKNOWN
            if name not in table:
                table[name] = factory()
        return table[name], name

    def submitter(self, name):
        group, name = self._group(self.submitters, name, lambda: {
            "pending": 0, "completed": 0, "failed": 0, "leased_live": 0,
            "oldest_ts": None, "categories": {}, "queue": []})
        return group, name

    def category(self, name):
        group, _name = self._group(self.categories, name, lambda: {
            "pending": 0, "completed": 0, "failed": 0, "leased_live": 0})
        return group

    def add(self, submitter, category, outcome, *, job_id=None, created_ts=None):
        """Record one job.  ``outcome``: pending/completed/failed/leased_live."""
        sub, _name = self.submitter(submitter)
        cat = self.category(category)
        sub[outcome] += 1
        cat[outcome] += 1
        self.totals["leased_live_excluded" if outcome == "leased_live"
                    else outcome] += 1
        if outcome == "pending":
            if created_ts is not None and (sub["oldest_ts"] is None
                                           or created_ts < sub["oldest_ts"]):
                sub["oldest_ts"] = created_ts
            cats = sub["categories"]
            if category not in cats and len(cats) >= MAX_GROUPS:
                category = UNKNOWN
            cats[category] = cats.get(category, 0) + 1
            if job_id is not None:
                self.pending_with_ids += 1
                self._seq += 1
                sub["queue"].append(
                    (created_ts if created_ts is not None else math.inf,
                     self._seq, job_id))

    def add_aggregate(self, submitter, category, pending, completed, failed):
        for outcome, count in (("pending", pending), ("completed", completed),
                               ("failed", failed)):
            sub, _name = self.submitter(submitter)
            cat = self.category(category)
            sub[outcome] += count
            cat[outcome] += count
            self.totals[outcome] += count
        if pending:
            sub, _name = self.submitter(submitter)
            cats = sub["categories"]
            if category not in cats and len(cats) >= MAX_GROUPS:
                category = UNKNOWN
            cats[category] = cats.get(category, 0) + pending


def _budget(acc):
    """True while another entry may be examined; flags truncation past cap."""
    if acc.totals["examined"] >= MAX_JOBS:
        acc.totals["truncated"] = True
        return False
    acc.totals["examined"] += 1
    return True


def _ingest_remote(acc, remote_jobs, now):
    if remote_jobs is None:
        return
    if isinstance(remote_jobs, dict):
        jobs = remote_jobs.get("jobs")
        if not isinstance(jobs, list):
            raise ValueError("remote_jobs dict must carry a 'jobs' list")
        remote_jobs = jobs
    if isinstance(remote_jobs, (str, bytes)):
        raise ValueError("remote_jobs must be an iterable of job dicts")
    try:
        iterator = iter(remote_jobs)
    except TypeError:
        raise ValueError("remote_jobs must be an iterable of job dicts") from None
    seen = set()
    for job in iterator:
        if not _budget(acc):
            break
        if not isinstance(job, dict) or job.get("id") is None \
                or job.get("state") not in _STATES:
            acc.totals["skipped_invalid"] += 1
            continue
        raw_id = job["id"]
        key = raw_id if isinstance(raw_id, (str, int)) else None
        if key is not None:
            if key in seen:
                acc.totals["duplicates"] += 1
                continue
            seen.add(key)
        submitter = _label(_pick(job, _SUBMITTER_KEYS))
        category = _label(_pick(job, ("category", "kind")))
        created = _timestamp(job.get("created_ts"))
        if created is None:
            created = _timestamp(job.get("created_at"))
        state = job["state"]
        if state == "leased":
            lease = job.get("lease") if isinstance(job.get("lease"), dict) else {}
            expiry = _timestamp(lease.get("lease_until_ts"))
            if expiry is None:
                expiry = _timestamp(lease.get("lease_until"))
            if expiry is None:
                expiry = _timestamp(job.get("lease_until"))
            if expiry is None or expiry > now:
                acc.add(submitter, category, "leased_live")
                continue
            acc.totals["expired_lease_pending"] += 1
            state = "pending"
        outcome = {"pending": "pending", "done": "completed",
                   "failed": "failed"}[state]
        acc.add(submitter, category, outcome,
                job_id=_safe_id(raw_id) if outcome == "pending" else None,
                created_ts=created)


def _ingest_batch(acc, batch_manifests):
    if batch_manifests is None:
        return
    if isinstance(batch_manifests, dict):
        batch_manifests = [batch_manifests]
    if isinstance(batch_manifests, (str, bytes)):
        raise ValueError("batch_manifests must be an iterable of manifest dicts")
    try:
        manifests = iter(batch_manifests)
    except TypeError:
        raise ValueError(
            "batch_manifests must be an iterable of manifest dicts") from None
    for index, manifest in enumerate(manifests):
        if not isinstance(manifest, dict):
            if not _budget(acc):
                break
            acc.totals["skipped_invalid"] += 1
            continue
        submitter = _label(_pick(manifest, _SUBMITTER_KEYS))
        category = _label(_pick(manifest, ("category", "kind")))
        order = manifest.get("order")
        if not isinstance(order, list):
            # Id-less batch_status() shape: aggregate counts, no ids invented.
            if not _budget(acc):
                break
            acc.add_aggregate(
                submitter, category,
                min(_counter(manifest.get("pending")), MAX_AGGREGATE),
                min(_counter(manifest.get("completed")), MAX_AGGREGATE),
                min(_counter(manifest.get("errors", manifest.get("failed"))),
                    MAX_AGGREGATE))
            continue
        results = manifest.get("results")
        results = results if isinstance(results, dict) else {}
        namespace = manifest.get("batch_id")
        namespace = namespace if isinstance(namespace, (str, int)) else index
        seen = set()
        for record_id in order:
            if not _budget(acc):
                break
            key = (namespace, record_id) if isinstance(
                record_id, (str, int)) else None
            if key is not None:
                if key in seen:
                    acc.totals["duplicates"] += 1
                    continue
                seen.add(key)
            row = results.get(str(record_id))
            status = row.get("status") if isinstance(row, dict) else None
            if status == "ok":
                acc.add(submitter, category, "completed")
            elif status == "error":
                acc.add(submitter, category, "failed")
            else:
                acc.add(submitter, category, "pending",
                        job_id=_safe_id(record_id))


def _throughput(usage_summary, window_seconds, pending):
    if usage_summary is None:
        return None
    if not isinstance(usage_summary, dict):
        raise ValueError("usage_summary must be a dict or None")
    if window_seconds is None:
        window_seconds = usage_summary.get("window_seconds")
    if window_seconds is not None:
        window = _finite_number(window_seconds)
        if window is None or window <= 0:
            raise ValueError("window_seconds must be a positive number")
        window_seconds = window
    requests = _counter(usage_summary.get("requests"))
    successful = _counter(usage_summary.get(
        "successful", usage_summary.get("completed")))
    jobs_per_hour = eta = None
    if window_seconds is not None:
        jobs_per_hour = round(successful / window_seconds * 3600.0, 4)
        if jobs_per_hour > 0:
            eta = round(pending / jobs_per_hour, 4)
    return {
        "requests": requests,
        "successful": successful,
        "success_rate": (round(min(1.0, successful / requests), 6)
                         if requests else None),
        "window_seconds": window_seconds,
        "jobs_per_hour": jobs_per_hour,
        "eta_hours_for_pending": eta,
    }


def _rebalance(acc, cap):
    """Advisory claim order: fewest completed+scheduled first, FIFO within."""
    heap = []
    pointers = {}
    for name, sub in acc.submitters.items():
        if not sub["queue"]:
            continue
        sub["queue"].sort(key=lambda item: (item[0], item[1]))
        pointers[name] = 0
        heapq.heappush(heap, (sub["completed"], sub["queue"][0][0], name))
    order = []
    scheduled = {name: 0 for name in pointers}
    while heap and len(order) < cap:
        _served, _ts, name = heapq.heappop(heap)
        sub = acc.submitters[name]
        index = pointers[name]
        order.append(sub["queue"][index][2])
        pointers[name] = index + 1
        scheduled[name] += 1
        if pointers[name] < len(sub["queue"]):
            heapq.heappush(heap, (sub["completed"] + scheduled[name],
                                  sub["queue"][pointers[name]][0], name))
    return order


def queue_fairness_report(remote_jobs=None, batch_manifests=None,
                          usage_summary=None, *, now=None,
                          starved_after_seconds=3600.0, window_seconds=None,
                          max_rebalance_ids=10_000):
    """Compose a queue fairness report.  Pure and advisory: see module docs.

    ``remote_jobs``: job dicts, or a ``{"jobs": [...]}`` queue state/status.
    ``batch_manifests``: batch manifest dicts and/or ``batch_status()`` dicts.
    ``usage_summary``: a ``Store.usage_summary()``-shaped dict; pass
    ``window_seconds`` for the period it covers to get a rate and ETA.
    """
    if now is None:
        now = time.time()
    now = _finite_number(now)
    if now is None:
        raise ValueError("now must be a finite number")
    starved_after = _finite_number(starved_after_seconds)
    if starved_after is None or starved_after < 0:
        raise ValueError("starved_after_seconds must be a number >= 0")
    if isinstance(max_rebalance_ids, bool) \
            or not isinstance(max_rebalance_ids, int) \
            or not 1 <= max_rebalance_ids <= MAX_JOBS:
        raise ValueError("max_rebalance_ids must be an int in 1..%d" % MAX_JOBS)

    acc = _Accumulator()
    _ingest_remote(acc, remote_jobs, now)
    _ingest_batch(acc, batch_manifests)

    totals = acc.totals
    pending_total = totals["pending"]
    completed_total = totals["completed"]
    waiting = [name for name, sub in acc.submitters.items() if sub["pending"]]
    fair_share = round(1.0 / len(waiting), 6) if waiting else None

    by_submitter = []
    starved = []
    for name, sub in acc.submitters.items():
        share = round(sub["pending"] / pending_total, 6) if pending_total else 0.0
        served = (round(sub["completed"] / completed_total, 6)
                  if completed_total else None)
        age = (round(max(0.0, now - sub["oldest_ts"]), 3)
               if sub["oldest_ts"] is not None else None)
        reasons = []
        if sub["pending"] and age is not None and age >= starved_after:
            if sub["completed"] == 0:
                reasons.append("no_completed_work")
            if served is not None and fair_share is not None \
                    and served < fair_share / 2:
                reasons.append("served_below_half_fair_share")
        if reasons:
            starved.append((-(age or 0.0), name))
        by_submitter.append({
            "submitter": name,
            "pending": sub["pending"],
            "completed": sub["completed"],
            "failed": sub["failed"],
            "leased_live": sub["leased_live"],
            "share": share,
            "fair_share": fair_share,
            "deviation": (round(share - fair_share, 6)
                          if fair_share is not None else None),
            "served_share": served,
            "oldest_pending_age_seconds": age,
            "starved": bool(reasons),
            "starved_reasons": reasons,
            "categories": dict(sorted(sub["categories"].items())),
        })
    by_submitter.sort(key=lambda row: (-row["pending"], -row["completed"],
                                       row["submitter"]))
    by_category = [{
        "category": name,
        "pending": cat["pending"],
        "completed": cat["completed"],
        "failed": cat["failed"],
        "leased_live": cat["leased_live"],
        "share": round(cat["pending"] / pending_total, 6) if pending_total else 0.0,
    } for name, cat in acc.categories.items()]
    by_category.sort(key=lambda row: (-row["pending"], row["category"]))

    order = _rebalance(acc, max_rebalance_ids)
    return {
        "ok": True,
        "advisory_only": True,
        "totals": totals,
        "submitter_count": len(waiting),
        "fair_share": fair_share,
        "by_submitter": by_submitter,
        "by_category": by_category,
        "starved_submitters": [name for _age, name in sorted(starved)],
        "rebalance_order": order,
        "rebalance_truncated": len(order) < acc.pending_with_ids,
        "rebalance_pending_without_ids": pending_total - acc.pending_with_ids,
        "throughput": _throughput(usage_summary, window_seconds, pending_total),
    }
