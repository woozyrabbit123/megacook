"""Offline poison-job detection: quarantine the job, or blame the worker?

Why: a job that fails on one worker may just have found a sick worker;
retrying it elsewhere is right.  A job that fails on *many distinct
workers and models* is itself poison -- every retry burns a free worker
slot and can crash-loop the fleet.  Nothing in the queue/batch lanes
distinguishes the two, so poison jobs retry forever and sick workers
get healthy jobs blamed on them.

This module is a pure, read-only report over attempt records the caller
already has (``job_id`` / ``worker_id`` / ``model_id`` / ``outcome``,
optional ``ts`` / ``attempt_id``) plus optional job rows
(``state`` / ``quarantined`` / lease fields, raw ``remote_queue`` shape
or status shape).  It executes nothing: quarantine/release are ordered
suggestions for an operator or a future scheduler.

Rules (defaults: >=3 failures, >=3 distinct workers, >=2 distinct
models):

* **Poison** -- failures meet all three thresholds and no success
  follows the last failure: quarantine, worst first (most distinct
  workers, then models, then failures, then failure rate, then id).
  ``min_distinct_workers`` may not be set below 2: a single worker can
  never condemn a job.
* **Worker-blamed** -- >= ``min_failures`` failures all on one worker:
  the worker is suspect, the job is not quarantined.  A worker that
  fails >=3 distinct jobs which then succeed on other workers is also
  suspect (``exonerated_job_ids``).
* **Recovered** -- a success after the last failure (or state ``done``)
  exonerates the job however bad its history was.
* **Release** -- an already-quarantined job whose evidence no longer
  condemns it, ordered recovered, then worker-blamed, then
  no-evidence, then below-threshold.
* **Live leases are never touched mid-flight** -- a job with a live
  lease (or ``leased`` with no lease time: fail closed) is deferred,
  never placed in quarantine or release order, with
  ``would_quarantine`` / ``would_release`` saying what awaits lease end.

Safety properties:

* **Ids and counts only** -- prompt/error/result text is never copied
  (fields are whitelisted into fresh dicts), so output is log-safe.
* **Corrupt rows are counted, not crashed on** -- bad ids, unknown
  outcomes/states, naive timestamps, future timestamps beyond the skew
  allowance, duplicate attempt/job ids.  Accounting always holds:
  ``attempt_rows == valid_attempts + corrupt_attempt_rows`` (stale
  attempts, excluded by ``window_seconds``, are a subset of valid).
* **Deterministic** -- every list has a total order; job-row order in
  the input does not affect the report.  Attempt order is input order,
  unless every attempt for a job carries ``ts``, in which case
  timestamps decide which outcome was last.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime

__all__ = ["poison_report", "main", "MAX_ROWS",
           "DEFAULT_MIN_FAILURES", "DEFAULT_MIN_DISTINCT_WORKERS",
           "DEFAULT_MIN_DISTINCT_MODELS", "DEFAULT_MAX_CLOCK_SKEW_SECONDS"]

DEFAULT_MIN_FAILURES = 3
DEFAULT_MIN_DISTINCT_WORKERS = 3
DEFAULT_MIN_DISTINCT_MODELS = 2
DEFAULT_MAX_CLOCK_SKEW_SECONDS = 60.0
MAX_ROWS = 100_000
_MAX_ID_CHARS = 512
_MAX_SECONDS = 365.0 * 24 * 3600
_FAILURES = {"failed", "failure", "error", "timeout", "crashed"}
_SUCCESSES = {"succeeded", "success", "done", "ok"}
_STATES = {"pending", "leased", "done", "failed", "quarantined"}
_EXONERATED_SUSPECT_JOBS = 3
_MAX_INPUT_CHARS = 64 * 1024 * 1024
_RELEASE_PRIORITY = {"succeeded_after_failures": 0, "job_done": 0,
                     "single_worker_failures": 1, "no_failure_evidence": 2,
                     "below_quarantine_threshold": 3}


# ------------------------------------------------------------------ config
def _count(value, name, lo, hi=10_000):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not lo <= value <= hi:
        raise ValueError("%s must be an integer in [%d, %d]" % (name, lo, hi))
    return value


def _seconds(value, name, lo, hi, *, lo_inclusive):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError("%s must be a finite number of seconds" % name)
    value = float(value)
    if value > hi or (value < lo if lo_inclusive else value <= lo):
        raise ValueError("%s is out of range" % name)
    return value


def _validate_config(now, min_failures, min_workers, min_models, window, skew):
    now = _seconds(time.time() if now is None else now, "now",
                   0.0, 2.0 ** 33, lo_inclusive=False)
    # >=2 workers is the core invariant: one worker never condemns a job.
    min_workers = _count(min_workers, "min_distinct_workers", 2)
    min_failures = _count(min_failures, "min_failures", 2)
    min_models = _count(min_models, "min_distinct_models", 1)
    if window is not None:
        window = _seconds(window, "window_seconds", 0.0, _MAX_SECONDS,
                          lo_inclusive=False)
    skew = _seconds(skew, "max_clock_skew_seconds", 0.0, 86400.0,
                    lo_inclusive=True)
    return now, min_failures, min_workers, min_models, window, skew


# ------------------------------------------------------------------ parsing
def _valid_id(value):
    return isinstance(value, str) and 1 <= len(value) <= _MAX_ID_CHARS \
        and value == value.strip() \
        and not any(ord(c) < 0x20 or ord(c) == 0x7f for c in value)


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
            return None  # naive: timezone unknown, fail closed
        ts = parsed.timestamp()
        return ts if math.isfinite(ts) and ts > 0 else None
    return None


def _rows(value, name):
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError("%s must be a list of row dicts" % name)
    if len(value) > MAX_ROWS:
        raise ValueError("%s exceeds %d rows" % (name, MAX_ROWS))
    return list(value)


def _parse_attempts(rows, now, window, skew):
    """Return (per-job evidence, valid, corrupt, stale, worker evidence)."""
    jobs, seen_attempt_ids = {}, set()
    valid = corrupt = stale = 0
    for index, row in enumerate(rows):
        parsed = _parse_attempt(row, seen_attempt_ids, now, skew)
        if parsed is None:
            corrupt += 1
            continue
        valid += 1
        if window is not None and parsed["ts"] is not None \
                and parsed["ts"] < now - window:
            stale += 1
            continue  # stale evidence neither condemns nor exonerates
        parsed["index"] = index
        jobs.setdefault(parsed["job_id"], []).append(parsed)
    return jobs, valid, corrupt, stale


def _parse_attempt(row, seen_attempt_ids, now, skew):
    if not isinstance(row, dict):
        return None
    job_id, worker_id = row.get("job_id"), row.get("worker_id")
    model_id = row.get("model_id")
    outcome = row.get("outcome")
    if not _valid_id(job_id) or not _valid_id(worker_id):
        return None
    if model_id is not None and not _valid_id(model_id):
        return None
    if not isinstance(outcome, str):
        return None
    outcome = outcome.strip().lower()
    if outcome in _FAILURES:
        failed = True
    elif outcome in _SUCCESSES:
        failed = False
    else:
        return None
    ts = None
    if row.get("ts") is not None:
        ts = _parse_ts(row["ts"])
        if ts is None or ts > now + skew:
            return None  # unparseable, or a future success/failure: corrupt
    attempt_id = row.get("attempt_id")
    if attempt_id is not None:
        if not _valid_id(attempt_id) or attempt_id in seen_attempt_ids:
            return None
        seen_attempt_ids.add(attempt_id)
    return {"job_id": job_id, "worker_id": worker_id, "model_id": model_id,
            "failed": failed, "ts": ts}


def _lease_until(row):
    """(lease_until_ts or None, ok) from raw/status/nested lease fields."""
    sources = [row]
    if isinstance(row.get("lease"), dict):
        sources.append(row["lease"])
    found = []
    for source in sources:
        for key in ("lease_until_ts", "lease_until"):
            if source.get(key) is not None:
                ts = _parse_ts(source[key])
                if ts is None:
                    return None, False
                found.append(ts)
    if found and max(found) - min(found) > 2.0:
        return None, False  # sources disagree: corrupt, fail closed
    return (found[0] if found else None), True


def _parse_jobs(rows, now):
    """Return ({job_id: info}, corrupt)."""
    jobs, corrupt = {}, 0
    for row in rows:
        info = _parse_job(row, now)
        if info is None or info["job_id"] in jobs:
            corrupt += 1
            continue
        jobs[info["job_id"]] = info
    return jobs, corrupt


def _parse_job(row, now):
    if not isinstance(row, dict) or not _valid_id(row.get("job_id")):
        return None
    state = row.get("state", "pending")
    if not isinstance(state, str) or state.strip().lower() not in _STATES:
        return None
    state = state.strip().lower()
    quarantined = row.get("quarantined", state == "quarantined")
    if not isinstance(quarantined, bool) \
            or (state == "quarantined" and not quarantined):
        return None  # contradictory quarantine state: corrupt
    lease_until, ok = _lease_until(row)
    if not ok or (row.get("lease") is not None
                  and not isinstance(row["lease"], dict)):
        return None
    # Live lease: a future lease time on a non-terminal job, or `leased`
    # with no lease time at all (unknown expiry fails closed).
    live = state != "done" and (
        (lease_until is not None and lease_until > now)
        or (state == "leased" and lease_until is None))
    return {"job_id": row["job_id"], "state": state,
            "quarantined": quarantined or state == "quarantined",
            "live_lease": live}


# ------------------------------------------------------------------ report
def poison_report(attempts, jobs=None, *, now=None,
                  min_failures=DEFAULT_MIN_FAILURES,
                  min_distinct_workers=DEFAULT_MIN_DISTINCT_WORKERS,
                  min_distinct_models=DEFAULT_MIN_DISTINCT_MODELS,
                  window_seconds=None,
                  max_clock_skew_seconds=DEFAULT_MAX_CLOCK_SKEW_SECONDS):
    """Classify jobs as poison / worker-blamed / watch / recovered.

    Pure and read-only; see module docstring for the rules.  Raises
    ``ValueError`` only for invalid configuration or non-list inputs;
    corrupt rows are counted in the summary, never raised on.
    """
    now, min_failures, min_workers, min_models, window, skew = \
        _validate_config(now, min_failures, min_distinct_workers,
                         min_distinct_models, window_seconds,
                         max_clock_skew_seconds)
    attempt_rows = _rows(attempts, "attempts")
    job_rows = _rows(jobs, "jobs")
    evidence, valid, corrupt_attempts, stale = _parse_attempts(
        attempt_rows, now, window, skew)
    job_info, corrupt_jobs = _parse_jobs(job_rows, now)

    lists = {key: [] for key in (
        "quarantine_order", "already_quarantined", "release_order",
        "deferred_live_lease", "worker_blamed_jobs", "watch", "recovered")}
    healthy = 0
    blamed = {}      # worker_id -> {job_id: failures}
    exonerated = {}  # worker_id -> set(job_id) succeeded on another worker

    for job_id in sorted(set(evidence) | set(job_info)):
        entry, verdict, reason = _classify(
            job_id, evidence.get(job_id, []), job_info.get(job_id),
            min_failures, min_workers, min_models)
        if verdict == "healthy":
            healthy += 1
        elif verdict == "release":
            entry["reason"] = reason
            lists["release_order"].append(entry)
        else:
            lists[verdict].append(entry)
        _worker_evidence(job_id, evidence.get(job_id, []), entry,
                         verdict, blamed, exonerated)

    lists["quarantine_order"].sort(key=_quarantine_key)
    lists["already_quarantined"].sort(key=_quarantine_key)
    lists["release_order"].sort(key=lambda e: (
        _RELEASE_PRIORITY[e["reason"]], e["failures"], e["job_id"]))
    for key in ("deferred_live_lease", "worker_blamed_jobs", "watch",
                "recovered"):
        lists[key].sort(key=lambda e: e["job_id"])
    for key in ("quarantine_order", "release_order"):
        for rank, entry in enumerate(lists[key], 1):
            entry["rank"] = rank
            # rank first for human readers; rebuild in stable key order
            lists[key][rank - 1] = {"rank": rank, **{
                k: v for k, v in entry.items() if k != "rank"}}

    suspect = _suspect_workers(blamed, exonerated)
    summary = {
        "attempt_rows": len(attempt_rows), "valid_attempts": valid,
        "corrupt_attempt_rows": corrupt_attempts, "stale_attempts": stale,
        "job_rows": len(job_rows),
        "valid_jobs": len(job_rows) - corrupt_jobs,
        "corrupt_job_rows": corrupt_jobs,
        "jobs_considered": len(set(evidence) | set(job_info)),
        "quarantine": len(lists["quarantine_order"]),
        "already_quarantined": len(lists["already_quarantined"]),
        "release": len(lists["release_order"]),
        "deferred_live_lease": len(lists["deferred_live_lease"]),
        "worker_blamed": len(lists["worker_blamed_jobs"]),
        "watch": len(lists["watch"]), "recovered": len(lists["recovered"]),
        "healthy": healthy, "suspect_workers": len(suspect),
    }
    return {
        "config": {"now": now, "min_failures": min_failures,
                   "min_distinct_workers": min_workers,
                   "min_distinct_models": min_models,
                   "window_seconds": window,
                   "max_clock_skew_seconds": skew},
        "summary": summary,
        **lists,
        "suspect_workers": suspect,
    }


def _quarantine_key(entry):
    return (-entry["distinct_workers"], -entry["distinct_models"],
            -entry["failures"], -entry["failure_rate"], entry["job_id"])


def _classify(job_id, attempts, info, min_failures, min_workers, min_models):
    failures = [a for a in attempts if a["failed"]]
    successes = [a for a in attempts if not a["failed"]]
    workers = sorted({a["worker_id"] for a in failures})
    models = sorted({a["model_id"] for a in failures
                     if a["model_id"] is not None})
    state = info["state"] if info else "unknown"
    quarantined = bool(info and info["quarantined"])
    live = bool(info and info["live_lease"])
    total = len(failures) + len(successes)
    entry = {
        "job_id": job_id, "state": state, "quarantined": quarantined,
        "failures": len(failures), "successes": len(successes),
        "distinct_workers": len(workers), "distinct_models": len(models),
        "worker_ids": workers, "model_ids": models,
        "failure_rate": round(len(failures) / total, 4) if total else 0.0,
    }
    # Last outcome: timestamps if every attempt has one, else input order.
    if attempts and all(a["ts"] is not None for a in attempts):
        last = max(attempts, key=lambda a: (a["ts"], a["index"]))
    elif attempts:
        last = max(attempts, key=lambda a: a["index"])
    else:
        last = None
    recovered = state == "done" or (last is not None and not last["failed"]
                                    and bool(failures))
    poison = (not recovered and len(failures) >= min_failures
              and len(workers) >= min_workers and len(models) >= min_models)
    single_worker = (not recovered and len(workers) == 1
                     and len(failures) >= min_failures)

    if live and ((poison and not quarantined)
                 or (quarantined and not poison)):
        entry["would_quarantine"] = bool(poison and not quarantined)
        entry["would_release"] = bool(quarantined and not poison)
        return entry, "deferred_live_lease", None
    if poison:
        return entry, ("already_quarantined" if quarantined
                       else "quarantine_order"), None
    if quarantined:
        if recovered:
            reason = ("succeeded_after_failures" if failures
                      else "job_done")
        elif single_worker:
            reason = "single_worker_failures"
        elif not failures:
            reason = "no_failure_evidence"
        else:
            reason = "below_quarantine_threshold"
        return entry, "release", reason
    if single_worker:
        entry["blamed_worker_id"] = workers[0]
        return entry, "worker_blamed_jobs", None
    if recovered:
        # A done job with no failures is simply healthy, not "recovered".
        if failures:
            return entry, "recovered", None
        return entry, "healthy", None
    if len(failures) >= min_failures or len(workers) >= 2:
        return entry, "watch", None
    return entry, "healthy", None


def _worker_evidence(job_id, attempts, entry, verdict, blamed, exonerated):
    if verdict == "worker_blamed_jobs" or (
            verdict == "release"
            and entry.get("reason") == "single_worker_failures"):
        worker = entry["worker_ids"][0]
        blamed.setdefault(worker, {})[job_id] = entry["failures"]
    success_workers = {a["worker_id"] for a in attempts if not a["failed"]}
    if success_workers:
        for worker in {a["worker_id"] for a in attempts if a["failed"]}:
            if success_workers - {worker}:
                exonerated.setdefault(worker, set()).add(job_id)


def _suspect_workers(blamed, exonerated):
    suspect = []
    for worker in sorted(set(blamed) | set(exonerated)):
        blamed_jobs = blamed.get(worker, {})
        exonerated_jobs = sorted(exonerated.get(worker, set()))
        if not blamed_jobs and len(exonerated_jobs) < _EXONERATED_SUSPECT_JOBS:
            continue
        suspect.append({
            "worker_id": worker,
            "blamed_job_ids": sorted(blamed_jobs),
            "blamed_failures": sum(blamed_jobs.values()),
            "exonerated_job_ids": exonerated_jobs,
        })
    suspect.sort(key=lambda w: (
        -len(set(w["blamed_job_ids"]) | set(w["exonerated_job_ids"])),
        -w["blamed_failures"], w["worker_id"]))
    return suspect


# ------------------------------------------------------------------ CLI
def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="poison_job_flow",
        description="Offline poison-job report (executes nothing). "
                    "Input: JSON {attempts: [...], jobs: [...]} or a "
                    "bare attempts list, from a file or stdin.")
    parser.add_argument("path", nargs="?", default="-",
                        help="input JSON file (default: stdin)")
    parser.add_argument("--json", action="store_true",
                        help="emit the full report as JSON")
    parser.add_argument("--now", type=float, default=None)
    parser.add_argument("--min-failures", type=int,
                        default=DEFAULT_MIN_FAILURES)
    parser.add_argument("--min-distinct-workers", type=int,
                        default=DEFAULT_MIN_DISTINCT_WORKERS)
    parser.add_argument("--min-distinct-models", type=int,
                        default=DEFAULT_MIN_DISTINCT_MODELS)
    parser.add_argument("--window-seconds", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        if args.path == "-":
            raw = sys.stdin.read(_MAX_INPUT_CHARS + 1)
        else:
            with open(args.path, encoding="utf-8") as handle:
                raw = handle.read(_MAX_INPUT_CHARS + 1)
        if len(raw) > _MAX_INPUT_CHARS:
            raise ValueError("input too large")
        payload = json.loads(raw)
        if isinstance(payload, list):
            attempts, jobs = payload, None
        elif isinstance(payload, dict):
            attempts, jobs = payload.get("attempts"), payload.get("jobs")
        else:
            raise ValueError("payload must be an object or a list")
        report = poison_report(
            attempts, jobs, now=args.now, min_failures=args.min_failures,
            min_distinct_workers=args.min_distinct_workers,
            min_distinct_models=args.min_distinct_models,
            window_seconds=args.window_seconds)
    except (OSError, ValueError) as exc:
        # Never echo input content (it may carry prompts); type only.
        print("poison_job_flow: invalid input (%s)" % type(exc).__name__,
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=False))
    else:
        s = report["summary"]
        print("jobs=%d quarantine=%d already_quarantined=%d release=%d "
              "deferred_live_lease=%d worker_blamed=%d watch=%d "
              "recovered=%d healthy=%d suspect_workers=%d corrupt=%d"
              % (s["jobs_considered"], s["quarantine"],
                 s["already_quarantined"], s["release"],
                 s["deferred_live_lease"], s["worker_blamed"], s["watch"],
                 s["recovered"], s["healthy"], s["suspect_workers"],
                 s["corrupt_attempt_rows"] + s["corrupt_job_rows"]))
        for key in ("quarantine_order", "release_order",
                    "deferred_live_lease", "worker_blamed_jobs", "watch"):
            for entry in report[key]:
                print("%s %s failures=%d workers=%d models=%d"
                      % (key.replace("_order", ""), entry["job_id"],
                         entry["failures"], entry["distinct_workers"],
                         entry["distinct_models"]))
        for worker in report["suspect_workers"]:
            print("suspect_worker %s blamed_jobs=%d blamed_failures=%d "
                  "exonerated_jobs=%d"
                  % (worker["worker_id"], len(worker["blamed_job_ids"]),
                     worker["blamed_failures"],
                     len(worker["exonerated_job_ids"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
