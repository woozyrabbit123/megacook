"""Offline admission control: accept / defer / reject incoming jobs.

Decides, from a caller-supplied capacity snapshot, whether each incoming
job may start now, should wait, or can never run as specified.  The three
inputs to every decision are capacity (slots, with headroom reserved for
priority work), quota (units remaining until reset) and deadline
feasibility (the estimate must fit, including any wait a deferral would
impose).  Private jobs are only ever admitted ``local-only``.

Pure and offline: nothing is executed, queued, sent or written.  Unknown
or untrustworthy capacity/quota figures fail closed to ``defer`` -- a job
is never admitted against numbers nobody vouched for.

    python3 -m megacook.admission_control_flow --json < plan.json
    python3 -m megacook.admission_control_flow --input plan.json

Input is ``{"snapshot": {...}, "jobs": [...]}``.  Snapshot fields:
``total_slots``, ``busy_slots``, ``reserved_slots`` (headroom only
priority jobs may use), ``quota_remaining``, ``quota_total``,
``quota_reset_in_seconds``, ``local_slots_free``,
``expected_wait_seconds``; any may be null for "unknown".  Job fields:
``id``, ``priority`` (priority|normal|low), ``estimated_seconds``,
``deadline_in_seconds`` (null = none), ``quota_units``, ``slots_needed``,
``private``, ``placement`` (any|local|remote).
"""
from __future__ import annotations

import argparse
import json
import math
import sys

MAX_JOBS = 1000
MAX_INPUT_BYTES = 1024 * 1024
_MAX_ID_CHARS = 128
_MAX_SLOTS = 100_000
_MAX_QUOTA = 10 ** 12
_MAX_ESTIMATE_SECONDS = 7 * 24 * 3600
_MAX_HORIZON_SECONDS = 30 * 24 * 3600

_PRIORITIES = {"priority": 0, "normal": 1, "low": 2}
_PLACEMENTS = {"any", "local", "remote"}
_JOB_KEYS = {"id", "priority", "estimated_seconds", "deadline_in_seconds",
             "quota_units", "slots_needed", "private", "placement"}
_SNAPSHOT_KEYS = {"total_slots", "busy_slots", "reserved_slots",
                  "quota_remaining", "quota_total", "quota_reset_in_seconds",
                  "local_slots_free", "expected_wait_seconds"}


def _int(value, low, high):
    """A trustworthy int in range, else None (bool/float/str all refuse)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def _seconds(value, high, *, allow_zero=True):
    """Finite seconds in range as float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    if value < 0 or (not allow_zero and value == 0) or value > high:
        return None
    return float(value)


def _normalise_job(job):
    """Validated job dict, or None.  Unknown keys refuse: a typo'd
    ``privte`` must not silently admit a private job as public."""
    if not isinstance(job, dict) or set(job) - _JOB_KEYS:
        return None
    job_id = job.get("id")
    if (not isinstance(job_id, str) or not job_id
            or len(job_id) > _MAX_ID_CHARS
            or any(ord(c) < 0x20 or ord(c) == 0x7F for c in job_id)):
        return None
    priority = job.get("priority", "normal")
    if priority not in _PRIORITIES:
        return None
    estimate = _seconds(job.get("estimated_seconds"), _MAX_ESTIMATE_SECONDS,
                        allow_zero=False)
    if estimate is None:
        return None
    deadline = job.get("deadline_in_seconds")
    if deadline is not None:
        deadline = _seconds(deadline, _MAX_HORIZON_SECONDS)
        if deadline is None:
            return None
    quota_units = _int(job.get("quota_units", 0), 0, _MAX_QUOTA)
    slots = _int(job.get("slots_needed", 1), 1, _MAX_SLOTS)
    private = job.get("private", False)
    placement = job.get("placement", "any")
    if quota_units is None or slots is None or not isinstance(private, bool):
        return None
    if placement not in _PLACEMENTS:
        return None
    return {"id": job_id, "priority": priority, "estimated_seconds": estimate,
            "deadline_in_seconds": deadline, "quota_units": quota_units,
            "slots_needed": slots, "private": private, "placement": placement}


def _normalise_snapshot(snapshot):
    """Snapshot figures, each None when unknown/untrustworthy.

    Inconsistent figures (more busy than total, more quota left than the
    quota ever held) are as untrustworthy as missing ones.
    """
    snap = {key: None for key in _SNAPSHOT_KEYS}
    if not isinstance(snapshot, dict) or set(snapshot) - _SNAPSHOT_KEYS:
        return snap
    for key in ("total_slots", "busy_slots", "reserved_slots",
                "local_slots_free"):
        snap[key] = _int(snapshot.get(key), 0, _MAX_SLOTS)
    for key in ("quota_remaining", "quota_total"):
        snap[key] = _int(snapshot.get(key), 0, _MAX_QUOTA)
    for key in ("quota_reset_in_seconds", "expected_wait_seconds"):
        snap[key] = _seconds(snapshot.get(key), _MAX_HORIZON_SECONDS)
    if (snap["total_slots"] is not None and snap["busy_slots"] is not None
            and snap["busy_slots"] > snap["total_slots"]):
        snap["total_slots"] = snap["busy_slots"] = None
    if (snap["total_slots"] is not None and snap["reserved_slots"] is not None
            and snap["reserved_slots"] > snap["total_slots"]):
        snap["reserved_slots"] = None
    if (snap["quota_total"] is not None and snap["quota_remaining"] is not None
            and snap["quota_remaining"] > snap["quota_total"]):
        snap["quota_remaining"] = snap["quota_total"] = None
    return snap


def _decision(job_id, decision, reasons, placement=None, retry=None,
              slots=0, quota=0):
    return {"job_id": job_id, "decision": decision, "reasons": reasons,
            "placement": placement, "retry_after_seconds": retry,
            "consumes": {"slots": slots, "quota_units": quota},
            "executed": False}


def _evaluate(job, snap):
    """Decision for a normalised job against a normalised snapshot."""
    jid = job["id"]
    if job["private"] and job["placement"] == "remote":
        return _decision(jid, "reject", ["private_remote_forbidden"])
    deadline = job["deadline_in_seconds"]
    if deadline is not None and job["estimated_seconds"] > deadline:
        return _decision(jid, "reject", ["deadline_infeasible"])
    if (snap["quota_total"] is not None
            and job["quota_units"] > snap["quota_total"]):
        return _decision(jid, "reject", ["quota_exceeds_total"])

    needs_local = job["private"] or job["placement"] == "local"
    capacity_known = all(snap[k] is not None for k in
                         ("total_slots", "busy_slots", "reserved_slots"))
    defer, hints = [], []
    if not capacity_known or (needs_local and snap["local_slots_free"] is None):
        defer.append("capacity_unknown")
    if job["quota_units"] > 0 and snap["quota_remaining"] is None:
        defer.append("quota_unknown")

    free = usable = None
    if capacity_known:
        free = snap["total_slots"] - snap["busy_slots"]
        usable = free if job["priority"] == "priority" \
            else free - snap["reserved_slots"]
        if usable < job["slots_needed"]:
            defer.append("reserved_headroom" if free >= job["slots_needed"]
                         else "capacity_full")
            hints.append(snap["expected_wait_seconds"])
    if needs_local and snap["local_slots_free"] is not None \
            and snap["local_slots_free"] < job["slots_needed"]:
        defer.append("local_capacity_full")
        hints.append(snap["expected_wait_seconds"])
    if snap["quota_remaining"] is not None \
            and job["quota_units"] > snap["quota_remaining"]:
        defer.append("quota_exhausted")
        hints.append(snap["quota_reset_in_seconds"])

    if defer:
        known = [h for h in hints if h is not None]
        retry = max(known) if known and len(known) == len(hints) else None
        if deadline is not None:
            # Deferring past the deadline is a rejection wearing a costume.
            if known and max(known) + job["estimated_seconds"] > deadline:
                return _decision(jid, "reject",
                                 defer + ["would_miss_deadline_if_deferred"])
            if retry is None:
                defer = defer + ["deadline_at_risk"]
        return _decision(jid, "defer", defer, retry=retry)

    reasons = ["within_capacity_quota_deadline"]
    if job["priority"] == "priority" and free - job["slots_needed"] \
            < snap["reserved_slots"]:
        reasons.append("uses_reserved_headroom")
    placement = "local-only" if job["private"] else job["placement"]
    return _decision(jid, "accept", reasons, placement=placement,
                     slots=job["slots_needed"], quota=job["quota_units"])


def _echo_id(job):
    """A job id safe to echo back, else None (no unbounded/control ids)."""
    jid = job.get("id") if isinstance(job, dict) else None
    if isinstance(jid, str) and 0 < len(jid) <= _MAX_ID_CHARS \
            and all(0x20 <= ord(c) != 0x7F for c in jid):
        return jid
    return None


def evaluate(job, snapshot):
    """Accept/defer/reject one job against a capacity snapshot."""
    normalised = _normalise_job(job)
    if normalised is None:
        return _decision(_echo_id(job), "reject", ["invalid_job"])
    return _evaluate(normalised, _normalise_snapshot(snapshot))


def evaluate_batch(jobs, snapshot):
    """Admit a batch: priority first (stable within a priority), each
    acceptance consuming slots/quota/local capacity for the rest.
    Decisions come back in the caller's order; inputs are not mutated."""
    if not isinstance(jobs, list):
        raise ValueError("jobs must be a list")
    if len(jobs) > MAX_JOBS:
        raise ValueError(f"at most {MAX_JOBS} jobs per batch")
    snap = _normalise_snapshot(snapshot)
    normalised = [_normalise_job(job) for job in jobs]

    seen, duplicate = set(), [False] * len(jobs)
    for i, job in enumerate(normalised):
        if job is not None:
            if job["id"] in seen:
                duplicate[i] = True
            seen.add(job["id"])

    order = sorted(range(len(jobs)),
                   key=lambda i: _PRIORITIES[normalised[i]["priority"]]
                   if normalised[i] else len(_PRIORITIES))
    decisions = [None] * len(jobs)
    for i in order:
        job = normalised[i]
        if job is None:
            decisions[i] = _decision(_echo_id(jobs[i]),
                                     "reject", ["invalid_job"])
            continue
        if duplicate[i]:
            decisions[i] = _decision(job["id"], "reject", ["duplicate_job_id"])
            continue
        decision = _evaluate(job, snap)
        decisions[i] = decision
        if decision["decision"] == "accept":
            snap["busy_slots"] += job["slots_needed"]
            if snap["quota_remaining"] is not None:
                snap["quota_remaining"] -= job["quota_units"]
            if (job["private"] or job["placement"] == "local") \
                    and snap["local_slots_free"] is not None:
                snap["local_slots_free"] -= job["slots_needed"]

    summary = {name: sum(d["decision"] == name for d in decisions)
               for name in ("accept", "defer", "reject")}
    free = None
    if snap["total_slots"] is not None and snap["busy_slots"] is not None:
        free = snap["total_slots"] - snap["busy_slots"]
    return {"decisions": decisions, "summary": summary,
            "remaining": {"free_slots": free,
                          "quota_remaining": snap["quota_remaining"],
                          "local_slots_free": snap["local_slots_free"]},
            "executed": False}


def _strict_json(raw):
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    def no_constants(name):
        raise ValueError(f"non-finite constant {name}")

    return json.loads(raw, object_pairs_hook=no_duplicates,
                      parse_constant=no_constants)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.admission_control_flow",
        description="Offline admission control: accept/defer/reject jobs "
                    "by capacity, quota and deadline. Executes nothing.")
    parser.add_argument("--json", action="store_true",
                        help="emit the full decision report as JSON")
    parser.add_argument("--input", metavar="FILE",
                        help="read {snapshot, jobs} JSON from FILE "
                             "instead of stdin")
    args = parser.parse_args(argv)

    try:
        if args.input:
            with open(args.input, "rb") as handle:
                raw = handle.read(MAX_INPUT_BYTES + 1)
        else:
            raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError(f"input exceeds {MAX_INPUT_BYTES} bytes")
        payload = _strict_json(raw.decode("utf-8"))
        if not isinstance(payload, dict) \
                or set(payload) != {"snapshot", "jobs"} \
                or not isinstance(payload["snapshot"], dict):
            raise ValueError('input must be {"snapshot": {...}, "jobs": [...]}')
        report = evaluate_batch(payload["jobs"], payload["snapshot"])
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"admission_control_flow: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for d in report["decisions"]:
            print(f"{d['job_id'] or '?'}: {d['decision']}"
                  f" placement={d['placement'] or '-'}"
                  f" reasons={','.join(d['reasons'])}")
        s = report["summary"]
        print(f"summary: accept={s['accept']} defer={s['defer']} "
              f"reject={s['reject']} (nothing executed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
