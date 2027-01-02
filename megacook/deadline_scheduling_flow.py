"""Offline EDF deadline-scheduling planner over existing megacook shapes.

megacook can queue work (``remote_queue`` leases), order free models for a
task (``routing.order_for_task``) and remember how slow providers have been
(``store`` ranking / provider ledger), but nothing answers the operator's
deadline question: *given the jobs waiting, the leases already running and
the proven-free capacity, in what order should jobs be admitted so deadlines
are met -- and which jobs will miss no matter what?*

This module composes those shapes as plain dicts and plans only.  It
executes nothing, opens no socket, reads no prompt/answer text and never
echoes lease ids, nodes or workers: output is job ids, counts, times and
slack only.

Inputs (one payload dict):

* ``now`` -- epoch seconds (required; the plan is deterministic).
* ``jobs`` -- bare ``remote_queue`` job rows, or ``queue`` -- a
  ``QueueStore.status()`` payload (``jobs`` + ``active`` + ``caps``).
  A job may carry ``deadline_ts`` / ``deadline_in_seconds`` /
  ``deadline_at`` (ISO) and ``estimated_seconds``, at top level or in the
  ``meta`` dict ``enqueue`` already accepts; ``release_ts`` is honoured.
* ``candidates`` (alias ``routing``) -- routing-order candidates
  ``{provider, model, proven_free, concurrency?}``.  Only
  ``proven_free is True`` candidates create capacity or a route for a job
  naming a model: paid/unmarked capacity is never planned onto (£0 wall).
  Without candidates, capacity is ``options.slots`` or the queue caps
  ``max_active`` -- caller-asserted proven-free slots.
* ``timings`` -- store shapes used when a job has no estimate: a
  ``Store.ranking`` list (``p95_latency_seconds`` preferred, then p50) or a
  ``provider_ledger`` / ``provider_health`` dict (recent mean latency
  preferred, then overall mean).

Scheduling: earliest-deadline-first list scheduling on identical parallel
slots (optimal for one slot with all jobs released; a deterministic
admission order otherwise).  Live leases are pinned first and unknown
leases (leased state, missing/corrupt ``lease_until``) are pinned too --
never displaced, never assumed finished.  Every job also gets an
optimistic earliest-possible finish (unknown durations/leases count as
zero), so ``will_miss`` means *proven* to miss even in the best case,
while ``misses_in_plan`` / ``unprovable`` stay honestly weaker.  The
verdict is ``feasible`` only when every deadline is proven met in the
plan, ``infeasible`` when the plan (or a proof) misses one, else
``unknown``.  Unknown durations/deadlines are never guessed.

CLI: ``python -m megacook.deadline_scheduling_flow [--json]`` reads one
JSON payload from stdin; ``--json`` writes the plan as JSON, otherwise a
short ids/counts summary.  Exit 2 on malformed input.
"""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timezone

MAX_JOBS = 5000
MAX_CANDIDATES = 1024
MAX_TIMINGS = 4096
MAX_SLOTS = 256
MAX_DURATION_SECONDS = 30 * 86400.0
MAX_HORIZON_SECONDS = 5 * 366 * 86400.0
MAX_STDIN_BYTES = 4 * 1024 * 1024
_JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value, lo, hi):
    if not _is_number(value):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) and lo <= out <= hi else None


def _bounded_int(value, lo, hi):
    out = _finite(value, lo, hi)
    return int(out) if out is not None and out == int(out) else None


def _round(value):
    return None if value is None or math.isinf(value) else round(value, 3)


def _job_id(row):
    value = row.get("id")
    if isinstance(value, str) and _JOB_ID_RE.fullmatch(value) and ".." not in value:
        return value
    return None


def _parse_iso(value):
    """Epoch seconds from an ISO-8601 string (remote_queue emits ...Z)."""
    if not isinstance(value, str) or len(value) > 64:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _timestamp(value, now):
    """A valid epoch timestamp near ``now``, else None."""
    out = _finite(value, 0.0, now + MAX_HORIZON_SECONDS)
    if out is None and isinstance(value, str):
        out = _finite(_parse_iso(value), 0.0, now + MAX_HORIZON_SECONDS)
    return out


def _field(row, names):
    """First present field among top level then ``meta`` (enqueue shape)."""
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    for name in names:
        if name in row:
            return True, row[name]
        if name in meta:
            return True, meta[name]
    return False, None


def _deadline(row, now):
    """(deadline_ts or None, invalid?) -- absent is not invalid."""
    present, value = _field(row, ("deadline_ts", "deadline_at_ts"))
    if present:
        out = _timestamp(value, now)
        return out, out is None
    present, value = _field(row, ("deadline_at", "deadline"))
    if present:
        out = _timestamp(value, now)
        return out, out is None
    present, value = _field(
        row, ("deadline_in_seconds", "deadline_seconds_from_now"))
    if present:
        delta = _finite(value, -MAX_HORIZON_SECONDS, MAX_HORIZON_SECONDS)
        return (None, True) if delta is None else (now + delta, False)
    return None, False


def _duration(row, timings):
    """(seconds or None, source).  Estimates win; store timings fill gaps."""
    _, value = _field(row, ("remaining_seconds", "estimated_seconds",
                            "estimate_seconds", "duration_seconds"))
    out = _finite(value, 0.0, MAX_DURATION_SECONDS)
    if out:
        return out, "estimate"
    if value is not None and out is not None:
        pass  # explicit zero is not a duration; fall through to timings
    model = row.get("model") if isinstance(row.get("model"), str) else None
    provider = row.get("provider") if isinstance(row.get("provider"), str) else None
    keys = []
    if model and provider and "/" not in model:
        keys.append(provider + "/" + model)
    if model:
        keys.append(model)
        if "/" in model:
            keys.append(model.split("/", 1)[0])
    if provider:
        keys.append(provider)
    for key in keys:
        if key in timings:
            return timings[key]
    return None, "unknown"


def _timing_map(raw):
    """Normalise store ranking/ledger/health shapes to key -> (secs, source)."""
    out = {}

    def put(key, seconds, source):
        secs = _finite(seconds, 0.0, MAX_DURATION_SECONDS)
        if secs and isinstance(key, str) and key and key not in out:
            out[key] = (secs, source)

    if isinstance(raw, dict) and isinstance(raw.get("ranking"), list):
        raw = raw["ranking"]
    if isinstance(raw, list):
        if len(raw) > MAX_TIMINGS:
            raise ValueError("too many timing rows")
        for row in raw:
            if not isinstance(row, dict):
                continue
            keys = [row.get("model")]
            if row.get("provider") and row.get("id"):
                keys.append("%s/%s" % (row["provider"], row["id"]))
            keys.append(row.get("provider"))
            p50 = _finite(row.get("p50_latency_seconds"), 0.0,
                          MAX_DURATION_SECONDS)
            p95 = _finite(row.get("p95_latency_seconds"), 0.0,
                          MAX_DURATION_SECONDS)
            if p50 and p95 and p95 < p50:
                continue  # contradictory observations: unknown, not fast
            for key in keys:
                put(key, row.get("p95_latency_seconds"), "store_p95")
                put(key, row.get("p50_latency_seconds"), "store_p50")
                put(key, row.get("mean_latency_seconds"), "store_mean")
    elif isinstance(raw, dict):
        if len(raw) > MAX_TIMINGS:
            raise ValueError("too many timing rows")
        for key, row in raw.items():
            if not isinstance(row, dict):
                continue
            recent = row.get("recent") if isinstance(row.get("recent"), dict) else {}
            put(key, recent.get("mean_latency_seconds"), "store_recent_mean")
            put(key, row.get("mean_latency_seconds"), "store_mean")
    elif raw is not None:
        raise ValueError("timings must be a ranking list or ledger object")
    return out


def _candidates(raw):
    """(proven-free candidates, excluded count).  £0: unmarked never counts."""
    if raw is None:
        return None, 0
    if not isinstance(raw, list) or len(raw) > MAX_CANDIDATES:
        raise ValueError("candidates must be a list")
    proven, excluded = [], 0
    for row in raw:
        if not isinstance(row, dict) or row.get("proven_free") is not True:
            excluded += 1
            continue
        concurrency = _bounded_int(row.get("concurrency", row.get("slots", 1)),
                                   1, 64)
        if concurrency is None:
            excluded += 1
            continue
        provider = row.get("provider") if isinstance(row.get("provider"), str) else ""
        model = row.get("model") or row.get("id")
        model = model if isinstance(model, str) else ""
        proven.append({"provider": provider, "model": model,
                       "concurrency": concurrency})
    return proven, excluded


def _route_ok(row, proven):
    """A job naming a model needs that exact proven-free route."""
    if proven is None:
        return True
    model = row.get("model") if isinstance(row.get("model"), str) else None
    if not model:
        return bool(proven)
    provider = row.get("provider") if isinstance(row.get("provider"), str) else ""
    for cand in proven:
        full = "%s/%s" % (cand["provider"], cand["model"]) if cand["provider"] else cand["model"]
        if model in (full, cand["model"]) and (
                not provider or not cand["provider"] or provider == cand["provider"]):
            return True
    return False


def _lease_state(row, active, now):
    """'live' | 'expired' | 'unknown' for a leased row; never guessed."""
    lease = row.get("lease") if isinstance(row.get("lease"), dict) else {}
    until = None
    for value in (lease.get("lease_until_ts"), row.get("lease_until_ts"),
                  lease.get("lease_until"), row.get("lease_until"),
                  (active or {}).get("lease_until_ts"),
                  (active or {}).get("lease_until")):
        if value is not None:
            until = _timestamp(value, now)
            break
    if until is None:
        return "unknown"
    return "live" if until > now else "expired"


def _attempts_exhausted(row):
    attempts, maximum = row.get("attempts"), row.get("max_attempts")
    return (_is_number(attempts) and _is_number(maximum)
            and attempts > 0 and attempts >= maximum)


def _status(deadline, deadline_invalid, planned_finish, optimistic_finish):
    if deadline_invalid:
        return "unprovable"
    if deadline is None:
        return "no_deadline"
    if optimistic_finish is not None and optimistic_finish > deadline:
        return "will_miss"
    if planned_finish is None or math.isinf(planned_finish):
        return "unprovable"
    if planned_finish > deadline:
        return "misses_in_plan"
    return "on_time"


def plan_deadline_schedule(payload) -> dict:
    """Plan EDF admission from one payload dict.  Executes nothing."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    now = _finite(payload.get("now"), 1.0, 4102444800.0)
    if now is None:
        raise ValueError("now must be a finite epoch timestamp")
    options = payload.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    if payload.get("queue") is not None \
            and not isinstance(payload.get("queue"), dict):
        raise ValueError("queue must be an object")
    queue = payload.get("queue") or {}
    rows = payload.get("jobs", queue.get("jobs"))
    if isinstance(rows, dict) and isinstance(rows.get("jobs"), list):
        queue, rows = rows, rows["jobs"]
    if rows is None:
        rows = []
    if not isinstance(rows, list) or len(rows) > MAX_JOBS:
        raise ValueError("jobs must be a list of at most %d rows" % MAX_JOBS)
    timings = _timing_map(payload.get("timings", payload.get(
        "store_timings", payload.get("ledger", payload.get("ranking")))))
    proven, candidates_excluded = _candidates(
        payload.get("candidates", payload.get("routing")))

    # Capacity: proven-free candidates, capped by queue caps / options.
    caps = queue.get("caps") if isinstance(queue.get("caps"), dict) else {}
    cap = _finite(caps.get("max_active"), 1, MAX_SLOTS)
    cap = int(cap) if cap is not None and cap == int(cap) else None
    slots = None
    if "slots" in options:
        slots = _bounded_int(options["slots"], 1, MAX_SLOTS)
        if slots is None:
            raise ValueError("options.slots must be an integer 1..%d" % MAX_SLOTS)
    if proven is not None:
        slots = sum(c["concurrency"] for c in proven)
        if "slots" in options:
            slots = min(slots, int(options["slots"]))
    if slots is None:
        slots = cap if cap is not None else 1
    if cap is not None:
        slots = min(slots, cap)
    slots = max(0, min(slots, MAX_SLOTS))

    active_by_id = {}
    if isinstance(queue.get("active"), list):
        for entry in queue["active"]:
            if isinstance(entry, dict) and isinstance(entry.get("job_id"), str):
                active_by_id[entry["job_id"]] = entry

    counts = {"total": len(rows), "admitted": 0, "pinned": 0, "blocked": 0,
              "excluded": 0, "invalid": 0, "duplicate": 0,
              "candidates_proven_free": len(proven) if proven else 0,
              "candidates_excluded": candidates_excluded, "will_miss": 0}
    pinned_rows, pending, blocked, excluded = [], [], [], []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or _job_id(row) is None:
            counts["invalid"] += 1
            continue
        jid = _job_id(row)
        if jid in seen:
            counts["duplicate"] += 1
            blocked.append({"id": jid, "reason": "duplicate_id"})
            continue
        seen.add(jid)
        state = row.get("state")
        deadline, deadline_invalid = _deadline(row, now)
        entry = {"id": jid, "row": row, "deadline": deadline,
                 "deadline_invalid": deadline_invalid}
        if state in ("done", "failed"):
            excluded.append({"id": jid, "reason": "already_" + state})
        elif state == "leased":
            lease = _lease_state(row, active_by_id.get(jid), now)
            entry["lease"] = lease
            if lease == "expired" and _attempts_exhausted(row):
                excluded.append({"id": jid, "reason": "attempts_exhausted"})
            elif lease == "expired" and not _route_ok(row, proven):
                blocked.append({"id": jid, "reason": "no_proven_free_route",
                                "_deadline": deadline,
                                "_deadline_invalid": deadline_invalid})
            elif lease == "expired":
                pending.append(entry)  # queue would requeue it
            else:
                pinned_rows.append(entry)  # live/unknown: never displaced
        elif state == "pending":
            if _attempts_exhausted(row):
                excluded.append({"id": jid, "reason": "attempts_exhausted"})
            elif not _route_ok(row, proven):
                blocked.append({"id": jid, "reason": "no_proven_free_route",
                                "_deadline": deadline,
                                "_deadline_invalid": deadline_invalid})
            else:
                pending.append(entry)
        else:
            blocked.append({"id": jid, "reason": "unknown_state",
                            "_deadline": deadline,
                            "_deadline_invalid": deadline_invalid})
    if slots == 0:
        for entry in pending:
            blocked.append({"id": entry["id"], "reason": "no_proven_free_route",
                            "_deadline": entry["deadline"],
                            "_deadline_invalid": entry["deadline_invalid"]})
        pending = []

    # Slot timelines: planned (inf once an unknown contaminates it) and
    # optimistic (unknowns count as zero) advance together per assignment.
    timelines = [{"planned": now, "optimistic": now}
                 for _ in range(max(slots, 1))]

    def assign(entry, release, release_invalid):
        duration, source = _duration(entry["row"], timings)
        slot = min(timelines, key=lambda s: (s["planned"], s["optimistic"]))
        start = max(now, release or now, slot["planned"])
        opt_start = max(now, release or now, slot["optimistic"])
        if release_invalid:
            start = math.inf  # unknown release: planned start unprovable
        finish = start + duration if duration is not None else math.inf
        opt_finish = opt_start + (duration or 0.0)
        slot["planned"], slot["optimistic"] = finish, opt_finish
        status = _status(entry["deadline"], entry["deadline_invalid"],
                         finish, opt_finish)
        return {
            "id": entry["id"], "status": status,
            "deadline_ts": _round(entry["deadline"]),
            "duration_seconds": _round(duration),
            "duration_source": source,
            "planned_start_ts": _round(start),
            "planned_finish_ts": _round(finish),
            "earliest_possible_finish_ts": _round(opt_finish),
            "slack_seconds": _round(
                entry["deadline"] - finish
                if entry["deadline"] is not None else None),
            "earliest_slack_seconds": _round(
                entry["deadline"] - opt_finish
                if entry["deadline"] is not None else None),
        }

    pinned = []
    for entry in sorted(pinned_rows, key=lambda e: (
            e["deadline"] is None, e["deadline"] or 0.0, e["id"])):
        view = assign(entry, None, False)
        view["lease"] = entry["lease"]
        pinned.append(view)
    # Release times only delay pending admission, never a running lease.
    pending.sort(key=lambda e: (e["deadline"] is None,
                                e["deadline"] or 0.0, e["id"]))
    jobs = []
    for entry in pending:
        present, value = _field(entry["row"], ("release_ts", "not_before_ts"))
        release = _timestamp(value, now) if present else None
        view = assign(entry, release, present and release is None)
        jobs.append(view)

    counts["admitted"] = len(jobs)
    counts["pinned"] = len(pinned)
    counts["blocked"] = len(blocked)
    counts["excluded"] = len(excluded)
    will_miss = [r["id"] for r in pinned + jobs if r["status"] == "will_miss"]
    counts["will_miss"] = len(will_miss)

    verdict = "feasible"
    for view in pinned + jobs:
        if view["status"] in ("will_miss", "misses_in_plan"):
            verdict = "infeasible"
        elif view["status"] == "unprovable" and verdict == "feasible":
            verdict = "unknown"
    for entry in blocked:
        deadline = entry.pop("_deadline", None)
        invalid = entry.pop("_deadline_invalid", False)
        if deadline is not None and deadline < now:
            verdict = "infeasible"  # blocked and already past deadline
        elif (deadline is not None or invalid) and verdict == "feasible":
            verdict = "unknown"

    return {
        "schema": 1, "executes": False, "now": _round(now), "slots": slots,
        "verdict": verdict, "feasible": verdict == "feasible",
        "admission_order": [r["id"] for r in jobs],
        "jobs": jobs, "pinned": pinned, "blocked": blocked,
        "excluded": excluded, "will_miss": will_miss, "counts": counts,
    }


plan = plan_deadline_schedule


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key: %s" % key)
        out[key] = value
    return out


def _reject_constant(name):
    raise ValueError("non-finite constant not allowed: %s" % name)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv in (["-h"], ["--help"]):
        print("usage: python -m megacook.deadline_scheduling_flow [--json]")
        print("Reads one deadline-scheduling payload JSON from stdin.")
        return 0
    if argv not in ([], ["--json"]):
        print(json.dumps({"error": "usage: [--json]; JSON on stdin"}),
              file=sys.stderr)
        return 2
    try:
        raw = sys.stdin.read(MAX_STDIN_BYTES + 1)
        if len(raw) > MAX_STDIN_BYTES:
            raise ValueError("input too large")
        payload = json.loads(raw, object_pairs_hook=_strict_object,
                             parse_constant=_reject_constant)
        result = plan_deadline_schedule(payload)
    except (ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    if argv == ["--json"]:
        print(json.dumps(result, sort_keys=True))
    else:
        counts = result["counts"]
        print("verdict: %s (slots %d, admitted %d, pinned %d, "
              "blocked %d, will_miss %d)" % (
                  result["verdict"], result["slots"], counts["admitted"],
                  counts["pinned"], counts["blocked"], counts["will_miss"]))
        print("admission_order: %s" % ",".join(result["admission_order"]))
        if result["will_miss"]:
            print("will_miss: %s" % ",".join(result["will_miss"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
