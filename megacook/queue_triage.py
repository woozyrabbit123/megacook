"""Offline, read-only triage of a saved remote-queue state file.

``remote_queue.QueueStore`` can claim, heartbeat and finish jobs, and its
``status()`` lists rows in storage order -- but nothing answers the operator
question "what should run next, what is stuck, and what is corrupt?" without
starting the queue (which mutates state: ``status()`` itself expires leases
and rewrites the file).  This module composes the existing pieces offline:

* job states, id rules and body caps from :mod:`megacook.remote_queue`;
* task classification from :mod:`megacook.routing` (``classify_task``), so
  each runnable job is routed to the same free-model task class the router
  would pick, honouring an explicit ``meta.task`` hint first;
* priority names and ageing (one level per ageing interval waited, FIFO
  within a level) matching the router's in-process priority gate, so a
  starved background job eventually outranks fresh interactive work.

The report is a pure function of the saved state: nothing is written, no
lease is reclaimed and no job is claimed -- ``next_actions`` only *names*
what the operator (or the queue on its next transaction) should do.
Prompt and answer bodies are never copied into the report; only their
byte size and a truncated SHA-256 appear.  Corrupt rows are counted and
excluded, never crashed on, and every emitted list is bounded by ``limit``
while the counts stay exact, so a huge queue still produces a small report.

    python3 -m megacook.queue_triage queue.json [--limit N] [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time

from .remote_queue import (
    DEFAULT_MAX_ATTEMPTS,
    JOB_ID_RE,
    JOB_STATES,
    MAX_ANSWER_BYTES,
    MAX_PROMPT_BYTES,
    utcnow,
)
from .routing import DECISION_CLASSES, TASK_CLASSES, classify_task

# Same names/order as store.PRIORITIES (kept local: importing store would
# drag in sqlite/config for a pure offline report).
PRIORITIES = ("interactive", "normal", "background")
DEFAULT_PRIORITY = "normal"
DEFAULT_LIMIT = 50
MAX_LIMIT = 500
DEFAULT_AGEING_SECONDS = 3600.0
MAX_STATE_BYTES = 32 * 1024 * 1024
# Largest timestamp utcnow()/strftime can render (9999-12-31T23:59:59Z);
# anything beyond it in a saved row is corrupt, not a real queue time.
MAX_TS = 253402300799.0
# remote_queue caps prompt/answer by character length; mirror that exactly.
MAX_PROMPT_CHARS = MAX_PROMPT_BYTES
# finish() truncates answers to MAX_ANSWER_BYTES plus a short suffix.
MAX_ANSWER_CHARS = MAX_ANSWER_BYTES + 64
_SAFE_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
_ANOMALY_KEYS = (
    "invalid_priority", "invalid_lease_expiry", "future_created",
    "stale_lease_on_unleased", "unsafe_label_dropped",
)


def _finite_number(value):
    """Float for a real (non-bool) finite number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_label(value):
    """A bounded, printable label (node/model/kind) or None.

    Anything else -- spaces, control characters, overlong strings -- is
    dropped rather than echoed, so a planted secret in a label field
    cannot ride out through the report.
    """
    if isinstance(value, str) and _SAFE_LABEL_RE.fullmatch(value) \
            and ".." not in value:
        return value
    return None


def _body_fingerprint(text):
    encoded = text.encode("utf-8", "surrogatepass")
    return len(encoded), hashlib.sha256(encoded).hexdigest()[:16]


def _priority_of(job, anomalies):
    meta = job.get("meta") or {}
    raw = job.get("priority", meta.get("priority"))
    if raw is None:
        return DEFAULT_PRIORITY
    if isinstance(raw, str) and raw.strip().lower() in PRIORITIES:
        return raw.strip().lower()
    anomalies["invalid_priority"] += 1
    return DEFAULT_PRIORITY


def _task_hint(job):
    meta = job.get("meta") or {}
    for raw in (meta.get("task"), meta.get("megacook_task"),
                job["raw"].get("kind")):
        if isinstance(raw, str):
            hint = raw.strip().lower().replace("-", "_")
            if hint in TASK_CLASSES:
                return hint
    return ""


def _routing_cfg(cfg):
    """Only the one routing knob classify_task reads, sanitised.

    A hostile or sloppy cfg must not crash triage (classify_task does
    ``int(...)`` on the threshold) or leak into the report.
    """
    routing = cfg.get("routing") if isinstance(cfg, dict) else None
    chars = routing.get("long_context_chars") if isinstance(routing, dict) else None
    if isinstance(chars, bool) or not isinstance(chars, int) \
            or not 1 <= chars <= 10_000_000:
        return {}
    return {"routing": {"long_context_chars": chars}}


def _model_class(job, routing_cfg):
    hint = _task_hint(job)
    body = {"messages": [{"role": "user", "content": job["prompt"]}]}
    if hint:
        body["metadata"] = {"task": hint}
    return classify_task(body, {}, routing_cfg)


def _validate_row(row, seen_ids):
    """Normalised job dict, or None if the row is corrupt.

    A row is corrupt when triage cannot trust its identity, state, age,
    attempt budget or bodies.  Softer damage (bad priority, unprovable
    lease expiry, unsafe labels) is an anomaly on a still-usable row:
    mirroring ``QueueStore._expire``, a leased job whose expiry cannot be
    proven live is reclaimable, not invisible.
    """
    if not isinstance(row, dict):
        return None
    job_id = row.get("id")
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id) \
            or ".." in job_id or job_id in seen_ids:
        return None
    if row.get("state") not in JOB_STATES:
        return None
    created = _finite_number(row.get("created_ts"))
    if created is None or not 0 <= created <= MAX_TS:
        return None
    attempts = row.get("attempts", 0)
    max_attempts = row.get("max_attempts", DEFAULT_MAX_ATTEMPTS)
    if isinstance(attempts, bool) or not isinstance(attempts, int) \
            or not 0 <= attempts <= 1000:
        return None
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) \
            or not 1 <= max_attempts <= 20:
        return None
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt \
            or len(prompt) > MAX_PROMPT_CHARS:
        return None
    meta = row.get("meta", {})
    if meta is not None and not isinstance(meta, dict):
        return None
    result = row.get("result")
    if result is not None:
        if not isinstance(result, dict):
            return None
        answer = result.get("answer")
        if answer is not None and (not isinstance(answer, str)
                                   or len(answer) > MAX_ANSWER_CHARS):
            return None
    seen_ids.add(job_id)
    return {
        "id": job_id, "state": row["state"], "created_ts": created,
        "attempts": attempts, "max_attempts": max_attempts,
        "prompt": prompt, "meta": meta or {}, "raw": row,
    }


def _label(job, field, anomalies, *, from_lease=False):
    source = (job["raw"].get("lease") or {}) if from_lease else job["raw"]
    raw = source.get(field) if isinstance(source, dict) else None
    if raw is None:
        return None
    label = _safe_label(raw)
    if label is None:
        anomalies["unsafe_label_dropped"] += 1
    return label


def _entry(job, *, now, ageing_seconds, routing_cfg, anomalies, action):
    age = max(0.0, now - job["created_ts"])
    if job["created_ts"] > now:
        anomalies["future_created"] += 1
    priority = _priority_of(job["raw"] | {"meta": job["meta"]}, anomalies)
    rank = PRIORITIES.index(priority)
    steps = int(age // ageing_seconds)
    effective = PRIORITIES[max(0, rank - steps)]
    model_class = _model_class(job, routing_cfg)
    prompt_bytes, prompt_sha = _body_fingerprint(job["prompt"])
    entry = {
        "job_id": job["id"], "state": job["state"], "action": action,
        "priority": priority, "effective_priority": effective,
        "age_seconds": round(age, 3), "created_ts": job["created_ts"],
        "attempts": job["attempts"], "max_attempts": job["max_attempts"],
        "attempts_left": max(0, job["max_attempts"] - job["attempts"]),
        "kind": _label(job, "kind", anomalies),
        "pinned_model": _label(job, "model", anomalies),
        "model_class": model_class,
        "decision_class": model_class in DECISION_CLASSES,
        "prompt_bytes": prompt_bytes, "prompt_sha256": prompt_sha,
        "_sort": (PRIORITIES.index(effective), job["created_ts"], job["id"]),
    }
    return entry


def _empty_report(now, *, ok, corrupt_rows):
    return {
        "ok": ok, "now": now, "now_iso": utcnow(now), "clock_clamped": False,
        "counts": {
            "total_rows": corrupt_rows, "valid_rows": 0,
            "corrupt_rows": corrupt_rows,
            "by_state": {name: 0 for name in JOB_STATES},
            "pending": 0, "reclaimable": 0, "expired_exhausted": 0,
            "active_leases": 0,
            "by_priority": {name: 0 for name in PRIORITIES},
            "by_model_class": {},
        },
        "anomalies": {name: 0 for name in _ANOMALY_KEYS},
        "ordered": [], "ordered_total": 0, "ordered_truncated": 0,
        "active_leases": [], "active_leases_total": 0,
        "active_leases_truncated": 0,
        "expired_exhausted": [], "expired_exhausted_total": 0,
        "expired_exhausted_truncated": 0,
        "oldest_runnable_age_seconds": None,
        "next_lease_expiry_ts": None,
        "next_actions": [{"action": "inspect_corrupt_rows",
                          "count": corrupt_rows,
                          "reason": "saved queue state is unreadable"}],
    }


def _check_arguments(now, limit, ageing_seconds):
    if now is None:
        now = time.time()
    now = _finite_number(now)
    if now is None or not 0 <= now <= MAX_TS:
        raise ValueError("now must be a finite, non-negative timestamp")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    limit = max(1, min(limit, MAX_LIMIT))
    ageing = _finite_number(ageing_seconds)
    if ageing is None or ageing <= 0:
        raise ValueError("ageing_seconds must be a finite, positive number")
    # Floor like the router's priority gate; also keeps age // ageing finite.
    return now, limit, max(1.0, ageing)


def triage_queue_state(state, *, now=None, cfg=None,
                       limit=DEFAULT_LIMIT,
                       ageing_seconds=DEFAULT_AGEING_SECONDS):
    """Triage a saved queue ``state`` dict without mutating it.

    Returns a JSON-serialisable report: exact ``counts``, the runnable
    jobs (pending plus reclaimable expired leases) in ``ordered``
    priority/age order, live ``active_leases``, ``expired_exhausted``
    leases that would fail on reclaim, ``anomalies`` and ``next_actions``.
    Each list is capped at ``limit`` entries (1..500) with a matching
    ``*_total`` / ``*_truncated`` pair; counts are never truncated.
    """
    now, limit, ageing = _check_arguments(now, limit, ageing_seconds)
    if not isinstance(state, dict) or not isinstance(state.get("jobs"), list):
        return _empty_report(now, ok=False, corrupt_rows=1)
    # Mirror QueueStore._now: expiry is monotonic in the saved last_seen_ts,
    # so a wall clock that stepped backwards cannot revive a dead lease.
    last_seen = _finite_number(state.get("last_seen_ts"))
    if last_seen is not None and not 0 <= last_seen <= MAX_TS:
        last_seen = None
    clock_clamped = last_seen is not None and last_seen > now
    if clock_clamped:
        now = last_seen
    routing_cfg = _routing_cfg(cfg)
    anomalies = {name: 0 for name in _ANOMALY_KEYS}
    rows = state["jobs"]
    seen_ids = set()
    by_state = {name: 0 for name in JOB_STATES}
    runnable, active, exhausted = [], [], []
    corrupt = 0
    for row in rows:
        job = _validate_row(row, seen_ids)
        if job is None:
            corrupt += 1
            continue
        by_state[job["state"]] += 1
        lease = job["raw"].get("lease")
        if job["state"] == "pending":
            if lease is not None:
                anomalies["stale_lease_on_unleased"] += 1
            runnable.append(_entry(job, now=now, ageing_seconds=ageing,
                                   routing_cfg=routing_cfg,
                                   anomalies=anomalies, action="run"))
        elif job["state"] == "leased":
            until = _finite_number(lease.get("lease_until_ts")) \
                if isinstance(lease, dict) else None
            if until is not None and not 0 <= until <= MAX_TS:
                until = None
            if until is not None and until > now:
                entry = _entry(job, now=now, ageing_seconds=ageing,
                               routing_cfg=routing_cfg, anomalies=anomalies,
                               action="wait_for_lease")
                entry.update({
                    "node": _label(job, "node", anomalies, from_lease=True),
                    "worker_id": _label(job, "worker_id", anomalies,
                                        from_lease=True),
                    "lease_until_ts": until,
                    "seconds_left": round(until - now, 3),
                    "_sort": (until, job["id"]),
                })
                active.append(entry)
            else:
                if until is None:
                    anomalies["invalid_lease_expiry"] += 1
                if job["attempts"] >= job["max_attempts"]:
                    entry = _entry(job, now=now, ageing_seconds=ageing,
                                   routing_cfg=routing_cfg,
                                   anomalies=anomalies,
                                   action="fail_on_reclaim")
                    entry.update({
                        "node": _label(job, "node", anomalies, from_lease=True),
                        "worker_id": _label(job, "worker_id", anomalies,
                                            from_lease=True),
                        "lease_until_ts": until,
                        "overdue_seconds": (round(now - until, 3)
                                            if until is not None else None),
                        "_sort": (job["created_ts"], job["id"]),
                    })
                    exhausted.append(entry)
                else:
                    entry = _entry(job, now=now, ageing_seconds=ageing,
                                   routing_cfg=routing_cfg,
                                   anomalies=anomalies,
                                   action="reclaim_then_run")
                    entry.update({
                        "node": _label(job, "node", anomalies, from_lease=True),
                        "worker_id": _label(job, "worker_id", anomalies,
                                            from_lease=True),
                        "lease_until_ts": until,
                        "overdue_seconds": (round(now - until, 3)
                                            if until is not None else None),
                    })
                    runnable.append(entry)
        elif lease is not None:
            anomalies["stale_lease_on_unleased"] += 1

    runnable.sort(key=lambda e: e["_sort"])
    active.sort(key=lambda e: e["_sort"])
    exhausted.sort(key=lambda e: e["_sort"])
    by_priority = {name: 0 for name in PRIORITIES}
    by_model_class = {}
    for entry in runnable:
        by_priority[entry["priority"]] += 1
        by_model_class[entry["model_class"]] = \
            by_model_class.get(entry["model_class"], 0) + 1
    reclaimable = sum(1 for e in runnable if e["action"] == "reclaim_then_run")

    def bounded(entries, *, positions=False):
        shown = entries[:limit]
        for index, entry in enumerate(shown, 1):
            entry.pop("_sort", None)
            if positions:
                entry["position"] = index
        for entry in entries[limit:]:
            entry.pop("_sort", None)
        return shown, len(entries), len(entries) - len(shown)

    ordered, ordered_total, ordered_truncated = bounded(runnable, positions=True)
    active_shown, active_total, active_truncated = bounded(active)
    exhausted_shown, exhausted_total, exhausted_truncated = bounded(exhausted)

    next_actions = []
    if reclaimable:
        next_actions.append({
            "action": "reclaim_expired_leases", "count": reclaimable,
            "reason": "lease expired or expiry unprovable; queue requeues "
                      "on its next transaction"})
    if ordered:
        next_actions.append({
            "action": "run_next", "job_id": ordered[0]["job_id"],
            "model_class": ordered[0]["model_class"],
            "reason": "highest effective priority, then oldest"})
    if exhausted_total:
        next_actions.append({
            "action": "fail_exhausted_expired_leases", "count": exhausted_total,
            "reason": "attempt budget spent; reclaim would mark failed"})
    if corrupt:
        next_actions.append({
            "action": "inspect_corrupt_rows", "count": corrupt,
            "reason": "rows excluded from triage; inspect the saved state"})
    if active_total and not ordered:
        next_actions.append({
            "action": "wait_for_active_leases", "count": active_total,
            "reason": "all runnable work is under a live lease"})
    if not next_actions:
        next_actions.append({"action": "idle",
                             "reason": "no pending or reclaimable jobs"})

    return {
        "ok": True, "now": now, "now_iso": utcnow(now),
        "clock_clamped": clock_clamped,
        "counts": {
            "total_rows": len(rows), "valid_rows": len(rows) - corrupt,
            "corrupt_rows": corrupt, "by_state": by_state,
            "pending": by_state["pending"], "reclaimable": reclaimable,
            "expired_exhausted": exhausted_total,
            "active_leases": active_total,
            "by_priority": by_priority,
            "by_model_class": dict(sorted(by_model_class.items())),
        },
        "anomalies": anomalies,
        "ordered": ordered, "ordered_total": ordered_total,
        "ordered_truncated": ordered_truncated,
        "active_leases": active_shown, "active_leases_total": active_total,
        "active_leases_truncated": active_truncated,
        "expired_exhausted": exhausted_shown,
        "expired_exhausted_total": exhausted_total,
        "expired_exhausted_truncated": exhausted_truncated,
        "oldest_runnable_age_seconds": (
            max(e["age_seconds"] for e in runnable) if runnable else None),
        "next_lease_expiry_ts": (active[0]["lease_until_ts"] if active else None),
        "next_actions": next_actions,
    }


def triage_queue_file(path, **kwargs):
    """Triage the saved queue state at ``path``; the file is only read.

    A missing/unreadable file raises ``OSError`` (caller error); a file
    over ``MAX_STATE_BYTES`` raises ``ValueError``.  Invalid JSON or a
    non-queue top level returns a corrupt report instead of raising, and
    ``NaN``/``Infinity`` constants inside rows are counted as corrupt rows
    by :func:`triage_queue_state`.
    """
    with open(path, "rb") as handle:
        raw = handle.read(MAX_STATE_BYTES + 1)
    if len(raw) > MAX_STATE_BYTES:
        raise ValueError(
            "queue state file is too large to triage (>%d bytes)"
            % MAX_STATE_BYTES)
    now = kwargs.get("now")
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        checked_now, _, _ = _check_arguments(
            now, kwargs.get("limit", DEFAULT_LIMIT),
            kwargs.get("ageing_seconds", DEFAULT_AGEING_SECONDS))
        return _empty_report(checked_now, ok=False, corrupt_rows=1)
    return triage_queue_state(state, **kwargs)


def format_triage(report):
    """Bounded plain-text summary of a triage report (no bodies, ever)."""
    counts = report["counts"]
    lines = [
        "queue triage at %s: %d rows (%d valid, %d corrupt), "
        "pending=%d reclaimable=%d active_leases=%d expired_exhausted=%d "
        "done=%d failed=%d" % (
            report["now_iso"], counts["total_rows"], counts["valid_rows"],
            counts["corrupt_rows"], counts["pending"], counts["reclaimable"],
            counts["active_leases"], counts["expired_exhausted"],
            counts["by_state"]["done"], counts["by_state"]["failed"]),
    ]
    for entry in report["ordered"]:
        lines.append(
            "%d. %s [%s] priority=%s effective=%s age=%.0fs class=%s "
            "attempts=%d/%d prompt=%dB sha256:%s" % (
                entry["position"], entry["job_id"], entry["action"],
                entry["priority"], entry["effective_priority"],
                entry["age_seconds"], entry["model_class"],
                entry["attempts"], entry["max_attempts"],
                entry["prompt_bytes"], entry["prompt_sha256"]))
    if report["ordered_truncated"]:
        lines.append("... and %d more runnable jobs not shown"
                     % report["ordered_truncated"])
    for entry in report["active_leases"]:
        lines.append("leased: %s node=%s worker=%s seconds_left=%.0f" % (
            entry["job_id"], entry["node"], entry["worker_id"],
            entry["seconds_left"]))
    if report["active_leases_truncated"]:
        lines.append("... and %d more active leases not shown"
                     % report["active_leases_truncated"])
    for entry in report["expired_exhausted"]:
        lines.append("exhausted: %s attempts=%d/%d (fails on reclaim)" % (
            entry["job_id"], entry["attempts"], entry["max_attempts"]))
    if report["expired_exhausted_truncated"]:
        lines.append("... and %d more exhausted leases not shown"
                     % report["expired_exhausted_truncated"])
    for action in report["next_actions"]:
        detail = action.get("job_id") or (
            "count=%d" % action["count"] if "count" in action else "")
        lines.append("next: %s %s- %s" % (action["action"], detail + " " if detail else "",
                                          action["reason"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="queue_triage",
        description="Read-only triage of a saved remote-queue state file.")
    parser.add_argument("state", help="path to the saved queue state JSON")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                        help="max rows per list (1..%d)" % MAX_LIMIT)
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds to triage as-of (default: now)")
    parser.add_argument("--ageing-seconds", type=float,
                        default=DEFAULT_AGEING_SECONDS,
                        help="seconds waited per priority level gained")
    parser.add_argument("--json", action="store_true",
                        help="emit the full report as JSON")
    args = parser.parse_args(argv)
    try:
        report = triage_queue_file(
            args.state, now=args.now, limit=args.limit,
            ageing_seconds=args.ageing_seconds)
    except (OSError, ValueError) as exc:
        print("queue triage: %s" % exc, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        sys.stdout.write(format_triage(report))
    return 0 if report["ok"] and not report["counts"]["corrupt_rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
