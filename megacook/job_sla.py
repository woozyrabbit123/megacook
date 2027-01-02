"""Offline job SLA flow: will each job finish in time, and what to rescue?

Composes three local, already-persisted views of the same work -- no
network, no router call, nothing spent, nothing mutated:

* a **batch manifest** (``megacook.batch`` checkpoint: ``order`` +
  ``results`` + ``created_at`` + ``batch_id``),
* **store timings** (the ``megacook.store`` SQLite db, opened read-only:
  per-task attempt times from ``usage`` -- batch calls carry task ids of
  the form ``batch:<batch_id>:<order-key>`` -- and mean attempt latency
  from ``events``), and
* **queue state** (``megacook.remote_queue`` state file, or its
  ``status()`` shape: per-job state, creation time and lease).

For every job (batch and queue views of one id are merged) it reports
elapsed time, an ETA from observed job durations / store latency and
queue position, a verdict (``met`` / ``on_track`` / ``at_risk`` /
``breached`` / ``unknown``), and a rescue order.  **Live leases are
respected**: a job under an unexpired lease is listed in
``held_by_live_lease`` with action ``wait_for_lease`` and never appears
in ``rescue_order``/``run_order`` -- this tool advises, it never steals
work from a worker.  An expired lease is rescuable (the queue reaps it
on its next transaction).

Ids only: prompt, result, answer and error text from any input is
dropped during normalisation and can never reach the output; node /
worker ids are bounded printable strings or dropped.  Malformed input
fails closed with :class:`SlaError`; unknown times stay unknown (a
finished job with no finish time is ``unknown``, never aged to ``now``).

CLI (exit 0 = nothing breached, 1 = breached present, 2 = bad input)::

    python3 -m megacook.job_sla --manifest <state-dir> --db <sqlite> \
        --queue <queue.json> --sla-seconds 3600 --json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import stat
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

MAX_JOBS = 100_000
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_ID_CHARS = 512
MAX_SLA_SECONDS = 30 * 86400.0
MAX_LATENCY_SECONDS = 7 * 86400.0   # mirrors store.MAX_LATENCY_SECONDS
DEFAULT_SLA_SECONDS = 3600.0
DEFAULT_WARN_FRACTION = 0.8
_QUEUE_STATES = ("pending", "leased", "done", "failed")


class SlaError(RuntimeError):
    """Input cannot be assessed; message carries ids/labels only."""


# ---------------------------------------------------------------- validation

def _number(value, field):
    """A finite real number (never bool/str/NaN/inf), else SlaError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlaError(f"{field} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise SlaError(f"{field} must be a finite number")
    return value


def _optional_ts(value, field):
    return None if value is None else _number(value, field)


def _parse_iso(value, field):
    """ISO-8601 timestamp -> epoch seconds; None stays None."""
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 64:
        raise SlaError(f"{field} must be an ISO-8601 timestamp")
    try:
        when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SlaError(f"{field} must be an ISO-8601 timestamp") from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.timestamp()


def _clean_id(value, field="job id"):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SlaError(f"{field} must be a string or integer id")
    if isinstance(value, str) and (not value or len(value) > MAX_ID_CHARS
                                   or any(ord(c) < 0x20 or ord(c) == 0x7F
                                          for c in value)):
        raise SlaError(f"{field} is empty, too long or has control characters")
    return value


def _clean_label(value):
    """Bounded printable node/worker id, or None (dropped, never echoed raw)."""
    if not isinstance(value, str) or not value or len(value) > 64:
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        return None
    return value


def _attempts(value, field):
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= MAX_JOBS:
        raise SlaError(f"{field} must be a non-negative integer")
    return value


def _round(value):
    return None if value is None else round(float(value), 3)


# --------------------------------------------------------------- normalising
# Internal job record: dict with id/state/start/end/attempts/lease fields.
# Only ids and numbers survive; content fields are never copied across.

def _decode_order_key(key):
    """Batch order keys are JSON-encoded ids for record batches
    (``'"a"'``, ``'1'``) and plain chunk ids for document batches
    (``'doc.md#2'``)."""
    if not isinstance(key, str) or not key or len(key) > MAX_ID_CHARS + 2:
        raise SlaError("manifest order entry is not a valid job id")
    try:
        decoded = json.loads(key)
    except ValueError:
        decoded = key
    if isinstance(decoded, (str, int)) and not isinstance(decoded, bool):
        return _clean_id(decoded, "manifest job id")
    return _clean_id(key, "manifest job id")


def _manifest_jobs(manifest):
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise SlaError("manifest is not a version-1 batch checkpoint")
    order = manifest.get("order")
    results = manifest.get("results") or {}
    if not isinstance(order, list) or not isinstance(results, dict):
        raise SlaError("manifest order/results are malformed")
    if len(order) > MAX_JOBS:
        raise SlaError(f"manifest has too many jobs (over {MAX_JOBS})")
    created = _parse_iso(manifest.get("created_at"), "manifest created_at")
    jobs = []
    for key in order:
        row = results.get(key)
        state = "pending"
        if row is not None:
            if not isinstance(row, dict) \
                    or row.get("status") not in ("ok", "error"):
                raise SlaError("manifest result status is unknown")
            state = "done" if row["status"] == "ok" else "failed"
        jobs.append({"id": _decode_order_key(key), "key": key,
                     "source": "batch", "state": state, "start": created,
                     "end": None, "attempts": 0, "duration": None,
                     "lease_until": None, "lease_node": None,
                     "lease_worker_id": None})
    return jobs


def _queue_jobs(queue):
    if not isinstance(queue, dict) or not isinstance(queue.get("jobs"), list):
        raise SlaError("queue state must be an object with a jobs list")
    raw = queue["jobs"]
    if len(raw) > MAX_JOBS:
        raise SlaError(f"queue has too many jobs (over {MAX_JOBS})")
    # status() shape carries live leases in a separate active list.
    active = {}
    if isinstance(queue.get("active"), list):
        for entry in queue["active"]:
            if isinstance(entry, dict) and isinstance(entry.get("job_id"), str):
                active[entry["job_id"]] = entry
    jobs = []
    for row in raw:
        if not isinstance(row, dict):
            raise SlaError("queue job entry is malformed")
        job_id = _clean_id(row.get("id"), "queue job id")
        state = row.get("state")
        if state not in _QUEUE_STATES:
            raise SlaError("queue job state is unknown")
        start = _optional_ts(row.get("created_ts"), "queue created_ts")
        if start is None:
            start = _parse_iso(row.get("created_at"), "queue created_at")
        result = row.get("result") if isinstance(row.get("result"), dict) else {}
        end = _parse_iso(row.get("finished_at"), "queue finished_at")
        if end is None:
            end = _parse_iso(result.get("finished_at"), "queue finished_at")
        duration = result.get("duration_s")
        if duration is not None:
            duration = _number(duration, "queue duration_s")
            if not 0 < duration <= MAX_LATENCY_SECONDS:
                duration = None     # poison duration: unknown, not trusted
        if end is None and duration is not None and start is not None \
                and state in ("done", "failed"):
            end = start + duration
        lease = row.get("lease") if isinstance(row.get("lease"), dict) else {}
        lease_until = _optional_ts(lease.get("lease_until_ts"),
                                   "lease_until_ts")
        if lease_until is None:
            lease_until = _parse_iso(lease.get("lease_until")
                                     or row.get("lease_until"),
                                     "lease_until")
        holder = active.get(job_id) if isinstance(job_id, str) else None
        if lease_until is None and holder is not None:
            lease_until = _parse_iso(holder.get("lease_until"), "lease_until")
        jobs.append({
            "id": job_id, "key": None, "source": "queue", "state": state,
            "start": start, "end": end,
            "attempts": _attempts(row.get("attempts"), "queue attempts"),
            "duration": duration, "lease_until": lease_until,
            "lease_node": _clean_label(lease.get("node")
                                       or row.get("lease_node")
                                       or (holder or {}).get("node")),
            "lease_worker_id": _clean_label(
                lease.get("worker_id") or (holder or {}).get("worker_id")),
        })
    return jobs


def _timing_rows(timings):
    if timings is None:
        return {}, None
    if not isinstance(timings, dict) \
            or not isinstance(timings.get("per_job") or {}, dict):
        raise SlaError("timings must be an object with a per_job object")
    per_job = {}
    for key, row in (timings.get("per_job") or {}).items():
        if not isinstance(key, str) or not isinstance(row, dict):
            raise SlaError("timings per_job entry is malformed")
        per_job[key] = {
            "first_ts": _optional_ts(row.get("first_ts"), "timing first_ts"),
            "last_ts": _optional_ts(row.get("last_ts"), "timing last_ts"),
            "attempts": _attempts(row.get("attempts"), "timing attempts"),
        }
    mean = timings.get("mean_latency_seconds")
    if mean is not None:
        mean = _number(mean, "mean_latency_seconds")
        if not 0 < mean <= MAX_LATENCY_SECONDS:
            mean = None
    return per_job, mean


def _merge(batch_jobs, queue_jobs, per_job):
    """One record per id; batch order first, queue-only jobs appended."""
    merged, index = [], {}
    for job in batch_jobs + queue_jobs:
        merge_key = str(job["id"])
        existing = index.get(merge_key)
        if existing is None:
            index[merge_key] = job
            merged.append(job)
            continue
        if existing["source"] == job["source"]:
            raise SlaError(f"duplicate job id {merge_key!r} in {job['source']}")
        # Same job seen by batch and queue: earliest start, latest end,
        # queue lease/attempts, terminal state from either view.
        existing["source"] = "batch+queue"
        starts = [s for s in (existing["start"], job["start"]) if s is not None]
        ends = [e for e in (existing["end"], job["end"]) if e is not None]
        existing["start"] = min(starts) if starts else None
        existing["end"] = max(ends) if ends else None
        existing["attempts"] = max(existing["attempts"], job["attempts"])
        existing["duration"] = existing["duration"] or job["duration"]
        for field in ("lease_until", "lease_node", "lease_worker_id", "key"):
            if existing[field] is None:
                existing[field] = job[field]
        if existing["state"] == "pending":
            existing["state"] = job["state"]
        elif job["state"] in ("done", "failed") \
                and existing["state"] == "leased":
            existing["state"] = job["state"]
    for job in merged:
        timing = per_job.get(job["key"]) if job["key"] else None
        if timing is None:
            timing = per_job.get(str(job["id"]))
        if timing is None:
            continue
        job["attempts"] = max(job["attempts"], timing["attempts"])
        if timing["first_ts"] is not None:
            job["start"] = timing["first_ts"] if job["start"] is None \
                else min(job["start"], timing["first_ts"])
        if job["state"] in ("done", "failed") and timing["last_ts"] is not None:
            job["end"] = timing["last_ts"] if job["end"] is None \
                else max(job["end"], timing["last_ts"])
        job["_timing_span"] = None
        if timing["first_ts"] is not None and timing["last_ts"] is not None \
                and timing["last_ts"] > timing["first_ts"]:
            job["_timing_span"] = timing["last_ts"] - timing["first_ts"]
    return merged


def _mean_job_seconds(jobs, mean_latency):
    """Observed completed-job duration (median), floored by store mean
    attempt latency when both exist; either alone; else unknown."""
    durations = sorted(
        d for job in jobs if job["state"] == "done"
        for d in (job["duration"], job.get("_timing_span"))
        if d is not None and 0 < d <= MAX_LATENCY_SECONDS)
    observed = None
    if durations:
        mid = len(durations) // 2
        observed = durations[mid] if len(durations) % 2 \
            else (durations[mid - 1] + durations[mid]) / 2
    if observed is not None and mean_latency is not None:
        return max(observed, mean_latency), "completed_jobs+store_latency"
    if observed is not None:
        return observed, "completed_jobs"
    if mean_latency is not None:
        return mean_latency, "store_latency"
    return None, "none"


# ------------------------------------------------------------------- assess

def assess(manifest=None, queue=None, timings=None, *, now,
           sla_seconds=DEFAULT_SLA_SECONDS,
           warn_fraction=DEFAULT_WARN_FRACTION, concurrency=1):
    """Assess jobs against an SLA.  Pure and offline; see module docstring.

    ``manifest``/``queue`` are the parsed JSON objects (either or both);
    ``timings`` is :func:`load_store_timings` output.  Returns the report
    dict the CLI prints with ``--json``.
    """
    now = _number(now, "now")
    sla = _number(sla_seconds, "sla_seconds")
    if not 0 < sla <= MAX_SLA_SECONDS:
        raise SlaError(f"sla_seconds must be in (0, {MAX_SLA_SECONDS:g}]")
    warn = _number(warn_fraction, "warn_fraction")
    if not 0 < warn <= 1:
        raise SlaError("warn_fraction must be in (0, 1]")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) \
            or not 1 <= concurrency <= 64:
        raise SlaError("concurrency must be an integer in [1, 64]")
    if manifest is None and queue is None:
        raise SlaError("nothing to assess: pass a batch manifest and/or "
                       "queue state")
    per_job, mean_latency = _timing_rows(timings)
    jobs = _merge(_manifest_jobs(manifest) if manifest is not None else [],
                  _queue_jobs(queue) if queue is not None else [], per_job)
    mean_job, mean_source = _mean_job_seconds(jobs, mean_latency)

    # ETA by position among unfinished jobs, in waves of `concurrency`.
    position = 0
    for job in jobs:
        # Unknown lease expiry is held, never assumed expired: advising a
        # rescue of possibly-live work is the one unsafe answer here.
        job["lease_live"] = bool(
            job["state"] == "leased"
            and (job["lease_until"] is None or job["lease_until"] > now))
        if job["state"] == "leased" and not job["lease_live"]:
            job["state"] = "leased_expired"
        job["eta"] = None
        if job["state"] in ("pending", "leased", "leased_expired"):
            if mean_job is not None:
                job["eta"] = (position // concurrency + 1) * mean_job
            position += 1

    out_jobs, rescue, run_order, held = [], [], [], []
    counts = {"total": len(jobs), "met": 0, "breached": 0, "at_risk": 0,
              "on_track": 0, "unknown": 0, "pending": 0, "leased": 0,
              "done": 0, "failed": 0}
    projected = None
    for order, job in enumerate(jobs):
        start, end, eta = job["start"], job["end"], job["eta"]
        skew = bool(start is not None and start > now) or bool(
            start is not None and end is not None and end < start)
        elapsed = deadline = slack = None
        if start is not None:
            deadline = start + sla
            if job["state"] in ("done", "failed"):
                if end is not None:
                    elapsed = max(0.0, end - start)
            else:
                elapsed = max(0.0, now - start)
                slack = deadline - (now + eta) if eta is not None \
                    else deadline - now
        if job["state"] == "done":
            verdict = "unknown" if elapsed is None else \
                ("met" if elapsed <= sla else "breached")
            action = "none"
        elif job["state"] == "failed":
            verdict, action = "breached", "none"   # SLA not met, terminal
        elif elapsed is None:
            verdict, action = "unknown", "run_in_order"
        elif elapsed > sla:
            verdict, action = "breached", "rescue"
        elif elapsed >= warn * sla or (eta is not None
                                       and elapsed + eta > sla):
            verdict, action = "at_risk", "rescue"
        else:
            verdict, action = "on_track", "run_in_order"
        if job["lease_live"]:
            action = "wait_for_lease"
            held.append(job["id"])
        elif job["state"] in ("pending", "leased_expired"):
            # Actionable: rescue = breached/at-risk, run = everything
            # actionable, both most-urgent (least slack) first.
            rank = (slack is None, slack if slack is not None else 0.0, order)
            run_order.append((rank, job["id"]))
            if verdict in ("breached", "at_risk"):
                rescue.append((rank, job["id"]))
        if eta is not None:
            projected = now + eta if projected is None \
                else max(projected, now + eta)
        counts[verdict] += 1
        counts["leased" if job["state"].startswith("leased")
               else job["state"]] += 1
        out_jobs.append({
            "id": job["id"], "source": job["source"], "state": job["state"],
            "verdict": verdict, "action": action,
            "elapsed_seconds": _round(elapsed), "eta_seconds": _round(eta),
            "deadline_ts": _round(deadline), "slack_seconds": _round(slack),
            "attempts": job["attempts"], "lease_live": job["lease_live"],
            "lease_until_ts": _round(job["lease_until"]),
            "lease_node": job["lease_node"],
            "lease_worker_id": job["lease_worker_id"],
            "clock_skew": skew,
        })
    return {
        "ok": counts["breached"] == 0, "now": _round(now),
        "sla_seconds": _round(sla), "warn_fraction": warn,
        "concurrency": concurrency,
        "mean_job_seconds": _round(mean_job), "mean_source": mean_source,
        "counts": counts, "jobs": out_jobs,
        "rescue_order": [jid for _rank, jid in sorted(rescue)],
        "run_order": [jid for _rank, jid in sorted(run_order)],
        "held_by_live_lease": held,
        "projected_finish_ts": _round(projected),
    }


# ------------------------------------------------------------------- loaders

def _read_json_file(path, label):
    path = Path(path)
    try:
        info = os.lstat(path)
    except OSError:
        raise SlaError(f"{label} {path} cannot be read") from None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SlaError(f"{label} {path} is not a regular file; refusing "
                       "to follow a planted link")
    if info.st_size > MAX_FILE_BYTES:
        raise SlaError(f"{label} {path} is too large; refusing")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
    except OSError:
        raise SlaError(f"{label} {path} cannot be read") from None
    if len(raw) > MAX_FILE_BYTES:
        raise SlaError(f"{label} {path} is too large; refusing")

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constants(name):
        raise ValueError(name)

    try:
        data = json.loads(raw.decode("utf-8"),
                          object_pairs_hook=no_duplicates,
                          parse_constant=no_constants)
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise SlaError(f"{label} {path} is not strict JSON") from None
    if not isinstance(data, dict):
        raise SlaError(f"{label} {path} is not a JSON object")
    return data


def load_manifest_input(path):
    """Batch manifest from a state directory or a manifest.json path."""
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        path = path / "manifest.json"
    manifest = _read_json_file(path, "batch manifest")
    if manifest.get("version") != 1:
        raise SlaError("batch manifest has an unknown format")
    return manifest


def load_queue_input(path):
    """Remote-queue state file (or a saved status() payload)."""
    queue = _read_json_file(path, "queue state")
    if not isinstance(queue.get("jobs"), list):
        raise SlaError("queue state has no jobs list")
    return queue


def load_store_timings(db_path, batch_id=None):
    """Per-job attempt times + mean latency from the store db, read-only.

    A missing ``usage``/``events`` table (fresh db) is empty timings, not
    an error; a non-database file fails closed.  With ``batch_id``, only
    that batch's ``batch:<id>:<key>`` task ids are returned, keyed by the
    manifest order key; other task ids are keyed by themselves.
    """
    path = Path(db_path)
    try:
        info = os.lstat(path)
    except OSError:
        raise SlaError(f"store database {path} cannot be read") from None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SlaError(f"store database {path} is not a regular file; "
                       "refusing to follow a planted link")
    uri = "file:" + urllib.parse.quote(str(path.resolve())) + "?mode=ro"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            per_job, mean, samples = {}, None, 0
            if "usage" in tables:
                rows = db.execute(
                    "SELECT task_id, MIN(ts), MAX(ts), COUNT(*), "
                    "COALESCE(SUM(success), 0) FROM usage "
                    "WHERE task_id IS NOT NULL GROUP BY task_id "
                    "LIMIT ?", (MAX_JOBS + 1,)).fetchall()
                if len(rows) > MAX_JOBS:
                    raise SlaError("store usage has too many tasks; refusing")
                prefix = f"batch:{batch_id}:" if batch_id else None
                for task_id, first, last, attempts, successes in rows:
                    if not isinstance(task_id, str) \
                            or len(task_id) > MAX_ID_CHARS + 64:
                        continue
                    if prefix is not None:
                        if not task_id.startswith(prefix):
                            continue
                        key = task_id[len(prefix):]
                    elif task_id.startswith("batch:") \
                            and task_id.count(":") >= 2:
                        key = task_id.split(":", 2)[2]
                    else:
                        key = task_id
                    per_job[key] = {
                        "first_ts": _optional_ts(first, "usage ts"),
                        "last_ts": _optional_ts(last, "usage ts"),
                        "attempts": int(attempts),
                        "successes": int(successes),
                    }
            if "events" in tables:
                mean, samples = db.execute(
                    "SELECT AVG(latency), COUNT(latency) FROM events "
                    "WHERE typeof(latency) IN ('integer', 'real') "
                    "AND latency > 0 AND latency <= ?",
                    (MAX_LATENCY_SECONDS,)).fetchone()
                if mean is not None and not (0 < float(mean)
                                             <= MAX_LATENCY_SECONDS):
                    mean, samples = None, 0
        finally:
            db.close()
    except sqlite3.Error:
        raise SlaError(f"store database {path} is unreadable/corrupt") \
            from None
    return {"per_job": per_job,
            "mean_latency_seconds": _round(mean) if mean is not None else None,
            "samples": int(samples or 0)}


# ----------------------------------------------------------------------- CLI

def _print_human(report):
    counts = report["counts"]
    print(f"job SLA {report['sla_seconds']:g}s: {counts['total']} job(s), "
          f"{counts['breached']} breached, {counts['at_risk']} at risk, "
          f"{counts['on_track']} on track, {counts['met']} met, "
          f"{counts['unknown']} unknown")
    for job in report["jobs"]:
        elapsed = "-" if job["elapsed_seconds"] is None \
            else f"{job['elapsed_seconds']:g}s"
        eta = "-" if job["eta_seconds"] is None \
            else f"{job['eta_seconds']:g}s"
        print(f"  {job['id']} [{job['state']}] {job['verdict']} "
              f"elapsed={elapsed} eta={eta} action={job['action']}")
    if report["rescue_order"]:
        print("rescue order: " + ", ".join(
            str(jid) for jid in report["rescue_order"]))
    if report["held_by_live_lease"]:
        print("held by live lease: " + ", ".join(
            str(jid) for jid in report["held_by_live_lease"]))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.job_sla",
        description="Offline per-job SLA verdicts, ETAs and rescue order "
                    "from a batch manifest, store timings and queue state. "
                    "Ids only; live leases are never put in rescue order.")
    parser.add_argument("--manifest",
                        help="batch state directory or manifest.json")
    parser.add_argument("--queue", help="remote-queue state JSON file")
    parser.add_argument("--db", help="megacook store SQLite db (read-only)")
    parser.add_argument("--sla-seconds", type=float,
                        default=DEFAULT_SLA_SECONDS)
    parser.add_argument("--warn-fraction", type=float,
                        default=DEFAULT_WARN_FRACTION)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds (default: current time)")
    parser.add_argument("--json", action="store_true",
                        help="emit the report as JSON")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest_input(args.manifest) if args.manifest else None
        queue = load_queue_input(args.queue) if args.queue else None
        timings = None
        if args.db:
            batch_id = manifest.get("batch_id") if manifest else None
            timings = load_store_timings(
                args.db, batch_id=batch_id if isinstance(batch_id, str)
                else None)
        report = assess(manifest=manifest, queue=queue, timings=timings,
                        now=args.now if args.now is not None else time.time(),
                        sla_seconds=args.sla_seconds,
                        warn_fraction=args.warn_fraction,
                        concurrency=args.concurrency)
    except SlaError as exc:
        print(f"job_sla: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1,
                         allow_nan=False))
    else:
        _print_human(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
