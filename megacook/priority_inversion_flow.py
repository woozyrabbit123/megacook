"""Offline priority-inversion detector for the remote queue (advisory only).

Composes plain-dict snapshots shaped like ``remote_queue`` jobs/leases and
``autoscaler`` capacity decisions.  A priority inversion is a low-priority
leased/running job occupying a slot while a higher-priority job has been
queued beyond the wait threshold and no free slot exists for it to claim.

Safety contract (this module never acts, it only reports):

* Live leases are never preempt candidates.  Unknown lease state (missing,
  unparseable, NaN, or conflicting evidence) is treated exactly like live:
  never preempted, never stolen.  The only safe remedy offered for those
  holders is a priority-inheritance boost suggestion.
* A holder is a preempt candidate only when its lease is provably expired
  (``lease_until_ts <= now``) or the caller supplies explicit proof of death
  (``provably_dead``/``worker_dead`` is exactly ``True``) with no live lease
  contradicting it.  Even then the suggestion is advisory: reaping is the
  queue's own expiry path, not a kill issued from here.
* Unknown/missing priorities and unknown/NaN waits never count as evidence:
  such jobs are excluded and counted, never assumed low or long-waiting.
* Output carries ids, priorities, ages and lease state only.  Prompt/answer
  text and every other job field are dropped, never copied through.

Priorities mirror ``store.PRIORITIES`` (interactive > normal > background);
a finite numeric priority is also accepted, higher meaning more urgent.
``remote_queue`` jobs carry no priority field today, so ``priority`` or
``meta.priority`` is read when a producer supplies one.

CLI (offline, reads a JSON snapshot, prints a JSON report)::

    python3 -m megacook.priority_inversion_flow --input snapshot.json \
        [--capacity capacity.json] [--now EPOCH] [--wait-threshold 300]

Snapshot: a job list, or ``{"jobs": [...], "capacity": {...}}`` as in a
remote-queue status/state document plus an autoscaler decision dict.
"""
import argparse
import bisect
import json
import math
import sys
import time
from datetime import datetime, timezone

# Mirrors store.PRIORITIES ordering; duplicated to keep this module import-
# light and offline (no store/router side effects).
PRIORITY_SCORES = {"background": 0.0, "normal": 1.0, "interactive": 2.0}
WAITER_STATES = ("pending", "queued", "waiting")
HOLDER_STATES = ("leased", "running", "active")
MAX_JOBS = 20000
MAX_INPUT_BYTES = 5 * 1024 * 1024
DEFAULT_WAIT_THRESHOLD_SECONDS = 300.0


def _finite_number(value):
    """Float for a real finite number, else None (bool/NaN/inf rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _timestamp(value):
    """Epoch seconds from a number or ISO-8601 string, else None."""
    number = _finite_number(value)
    if number is not None:
        return number
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _clean_id(value, limit=128):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > limit:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    return value


def _priority(job):
    """(score, label) or (None, None) when missing/unknown -- never assumed."""
    raw = job.get("priority")
    if raw is None and isinstance(job.get("meta"), dict):
        raw = job["meta"].get("priority")
    if isinstance(raw, str):
        label = raw.strip().lower()
        if label in PRIORITY_SCORES:
            return PRIORITY_SCORES[label], label
        return None, None
    number = _finite_number(raw)
    if number is None:
        return None, None
    return number, int(number) if number == int(number) else number


def _wait_seconds(job, now):
    """Queued age in seconds, or None when unknown/invalid/future-dated."""
    for key in ("wait_seconds", "age_seconds", "queued_seconds"):
        if key in job:
            wait = _finite_number(job[key])
            return wait if wait is not None and wait >= 0 else None
    for key in ("created_ts", "enqueued_ts", "queued_ts",
                "created_at", "enqueued_at"):
        if key in job:
            created = _timestamp(job[key])
            if created is None or created > now:
                return None
            return now - created
    return None


def _lease_of(job):
    """Normalised lease dict from nested ``lease`` or flat status fields."""
    lease = job.get("lease")
    if isinstance(lease, dict):
        return lease
    flat = {}
    for src, dst in (("lease_until_ts", "lease_until_ts"),
                     ("lease_until", "lease_until"),
                     ("lease_node", "node"), ("node", "node"),
                     ("worker_id", "worker_id"),
                     ("provably_dead", "provably_dead"),
                     ("worker_dead", "worker_dead")):
        if src in job:
            flat[dst] = job[src]
    return flat or None


def classify_lease(lease, now):
    """'live' | 'expired' | 'provably_dead' | 'unknown' for a lease dict.

    Anything short of proof is 'unknown', and unknown is never preemptable.
    A death flag contradicted by a still-valid lease is a conflict, hence
    unknown -- the live lease wins.
    """
    if not isinstance(lease, dict):
        return "unknown"
    until = None
    for key in ("lease_until_ts", "lease_until"):
        if key in lease:
            until = _timestamp(lease[key])
            break
    dead = lease.get("provably_dead") is True or lease.get("worker_dead") is True
    if until is not None and until <= now:
        return "expired"
    if dead and until is None:
        return "provably_dead"
    if until is not None and until > now and not dead:
        return "live"
    return "unknown"


def _count(value):
    number = _finite_number(value)
    if number is None or number < 0 or number != int(number):
        return None
    return int(number)


def _capacity(capacity, holder_count):
    """Slot picture from an autoscaler decision / queue caps dict.

    Returns total/free slots when provable; hostile or missing figures stay
    unknown rather than being read as free capacity.
    """
    result = {"known": False, "total_slots": None, "free_slots": None,
              "current_workers": None, "target_workers": None,
              "capacity_incoming": False, "waiter_can_claim": False}
    if not isinstance(capacity, dict):
        return result
    caps = capacity.get("caps") if isinstance(capacity.get("caps"), dict) else {}
    total = None
    for source in (capacity, caps):
        for key in ("total_slots", "slots", "capacity", "max_active",
                    "current_workers", "workers", "worker_count"):
            if key in source:
                total = _count(source[key])
                break
        if total is not None:
            break
    free = None
    for key in ("free_slots", "idle_slots", "idle_workers", "available_slots"):
        if key in capacity:
            free = _count(capacity[key])
            break
    if free is None and total is not None:
        free = max(0, total - holder_count)
    if total is None and free is not None:
        total = holder_count + free
    result["total_slots"] = total
    result["free_slots"] = free
    result["known"] = free is not None
    result["waiter_can_claim"] = bool(free)
    result["current_workers"] = _count(capacity.get("current_workers"))
    result["target_workers"] = _count(capacity.get("target_workers"))
    if (result["current_workers"] is not None
            and result["target_workers"] is not None):
        result["capacity_incoming"] = (
            result["target_workers"] > result["current_workers"])
    return result


def detect_priority_inversions(jobs, capacity=None, *, now=None,
                               wait_threshold_seconds=
                               DEFAULT_WAIT_THRESHOLD_SECONDS,
                               max_pairs=100):
    """Advisory report of low-priority holders blocking high-priority waiters.

    ``jobs`` is a list of remote-queue-shaped job dicts or a dict carrying
    them under ``"jobs"`` (status/state shape, optionally with ``"capacity"``
    / ``"caps"``).  ``capacity`` is an autoscaler-decision-shaped dict.
    """
    if isinstance(jobs, dict):
        if capacity is None:
            capacity = jobs.get("capacity") or (
                {"caps": jobs["caps"]} if isinstance(jobs.get("caps"), dict)
                else None)
        jobs = jobs.get("jobs")
    if not isinstance(jobs, (list, tuple)):
        raise ValueError("jobs must be a list or a dict with a 'jobs' list")
    if now is None:
        now = time.time()
    now = _finite_number(now)
    if now is None:
        raise ValueError("now must be a finite epoch timestamp")
    threshold = _finite_number(wait_threshold_seconds)
    if threshold is None or threshold < 0:
        raise ValueError("wait_threshold_seconds must be finite and >= 0")
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) \
            or not 1 <= max_pairs <= 1000:
        raise ValueError("max_pairs must be an integer in 1..1000")

    counts = {"jobs_seen": 0, "holders": 0, "waiters": 0,
              "eligible_waiters": 0, "unknown_priority": 0,
              "unknown_wait": 0, "duplicates_skipped": 0,
              "invalid_jobs": 0, "ignored_states": 0, "jobs_truncated": 0}
    holders, waiters, seen_ids = [], [], set()
    leased_slots = 0  # every holder occupies a slot, priority known or not
    for job in jobs:
        counts["jobs_seen"] += 1
        if counts["jobs_seen"] > MAX_JOBS:
            counts["jobs_truncated"] += 1
            continue
        if not isinstance(job, dict):
            counts["invalid_jobs"] += 1
            continue
        job_id = _clean_id(job.get("id", job.get("job_id")))
        state = job.get("state", job.get("status"))
        state = state.strip().lower() if isinstance(state, str) else None
        if job_id is None:
            counts["invalid_jobs"] += 1
            continue
        if state not in WAITER_STATES + HOLDER_STATES:
            counts["ignored_states"] += 1
            continue
        if job_id in seen_ids:
            counts["duplicates_skipped"] += 1
            continue
        seen_ids.add(job_id)
        if state in HOLDER_STATES:
            leased_slots += 1
        score, label = _priority(job)
        if score is None:
            counts["unknown_priority"] += 1
            continue
        if state in HOLDER_STATES:
            lease = _lease_of(job)
            acquired = _timestamp(lease.get("acquired_ts")) \
                if isinstance(lease, dict) else None
            holders.append({
                "id": job_id, "score": score, "label": label,
                "lease_state": classify_lease(lease, now),
                "node": _clean_id(lease.get("node"), 96)
                if isinstance(lease, dict) else None,
                "worker_id": _clean_id(lease.get("worker_id"), 96)
                if isinstance(lease, dict) else None,
                "leased_seconds": (now - acquired)
                if acquired is not None and acquired <= now else None,
            })
        else:
            wait = _wait_seconds(job, now)
            if wait is None:
                counts["unknown_wait"] += 1
                continue
            waiters.append({"id": job_id, "score": score, "label": label,
                            "wait": wait})
    counts["holders"] = len(holders)
    counts["waiters"] = len(waiters)

    cap = _capacity(capacity, leased_slots)
    eligible = sorted((w for w in waiters if w["wait"] > threshold),
                      key=lambda w: (-w["score"], -w["wait"], w["id"]))
    # Waiters who could claim a provably free slot are not blocked; the
    # highest-priority/longest-waiting claim first, the rest stay blocked.
    if cap["free_slots"]:
        eligible = eligible[cap["free_slots"]:]
    counts["eligible_waiters"] = len(eligible)

    holders.sort(key=lambda h: (h["score"], h["id"]))
    holder_scores = [h["score"] for h in holders]
    inversion_count = sum(
        bisect.bisect_left(holder_scores, w["score"]) for w in eligible)

    inversions = []
    for waiter in eligible:
        for holder in holders:
            if holder["score"] >= waiter["score"]:
                break
            if len(inversions) >= max_pairs:
                break
            inversions.append({
                "holder_id": holder["id"],
                "holder_priority": holder["label"],
                "holder_node": holder["node"],
                "holder_worker_id": holder["worker_id"],
                "holder_leased_seconds": holder["leased_seconds"],
                "lease_state": holder["lease_state"],
                "waiter_id": waiter["id"],
                "waiter_priority": waiter["label"],
                "waiter_wait_seconds": waiter["wait"],
                "wait_over_threshold_seconds": waiter["wait"] - threshold,
            })
        if len(inversions) >= max_pairs:
            break

    # Eligible waiters are score-sorted, so a holder's blocked set is a
    # prefix: bisect for its size, prefix-max for its longest wait.  This
    # keeps the report linear instead of holders x waiters.
    neg_scores = [-w["score"] for w in eligible]
    prefix_longest = []
    for waiter in eligible:
        prefix_longest.append(max(waiter["wait"],
                                  prefix_longest[-1] if prefix_longest else 0))
    boosts, preempt = [], []
    for holder in holders:
        blocked_count = bisect.bisect_left(neg_scores, -holder["score"])
        if not blocked_count:
            continue
        blocked = eligible[:blocked_count]
        blocked_ids = [w["id"] for w in blocked[:20]]
        if holder["lease_state"] in ("expired", "provably_dead"):
            preempt.append({
                "holder_id": holder["id"],
                "holder_priority": holder["label"],
                "lease_state": holder["lease_state"],
                "reason": ("lease_expired" if holder["lease_state"] == "expired"
                           else "provably_dead"),
                "suggested_action": "reap_via_queue_lease_expiry",
                "blocked_waiter_ids": blocked_ids,
                "blocked_waiter_count": blocked_count,
            })
        else:
            # Live or unknown lease: inheritance boost is the only remedy
            # offered.  It is a suggestion for the holder's scheduler, not
            # a preemption and not a lease steal.
            top = blocked[0]
            boosts.append({
                "holder_id": holder["id"],
                "holder_priority": holder["label"],
                "lease_state": holder["lease_state"],
                "boost_to_priority": top["label"],
                "suggested_action": "priority_inheritance_boost",
                "blocked_waiter_ids": blocked_ids,
                "blocked_waiter_count": blocked_count,
                "longest_wait_seconds": prefix_longest[blocked_count - 1],
            })

    return {
        "schema": "priority-inversion-flow/1",
        "advisory_only": True,
        "actions_taken": [],
        "now": now,
        "wait_threshold_seconds": threshold,
        "capacity": cap,
        "counts": counts,
        "inversion_count": inversion_count,
        "inversions": inversions,
        "inversions_truncated": inversion_count > len(inversions),
        "inheritance_boosts": boosts,
        "preempt_candidates": preempt,
    }


def _strict_json(text):
    def reject_constant(value):
        raise ValueError(f"non-finite JSON constant {value!r} not allowed")

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    return json.loads(text, parse_constant=reject_constant,
                      object_pairs_hook=no_duplicates)


def _read_snapshot(path):
    if path == "-":
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    else:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError(f"input exceeds {MAX_INPUT_BYTES} bytes")
    return _strict_json(raw.decode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="priority_inversion_flow",
        description="Offline, advisory priority-inversion detector.")
    parser.add_argument("--input", default="-",
                        help="JSON snapshot path, or - for stdin (default)")
    parser.add_argument("--capacity", help="JSON capacity/autoscaler file")
    parser.add_argument("--now", type=float, help="epoch seconds (default: "
                        "snapshot 'now', else current time)")
    parser.add_argument("--wait-threshold", type=float,
                        default=DEFAULT_WAIT_THRESHOLD_SECONDS)
    parser.add_argument("--max-pairs", type=int, default=100)
    parser.add_argument("--fail-on-inversion", action="store_true",
                        help="exit 1 when an inversion is found")
    args = parser.parse_args(argv)
    try:
        snapshot = _read_snapshot(args.input)
        capacity = _read_snapshot(args.capacity) if args.capacity else None
        now = args.now
        if now is None and isinstance(snapshot, dict):
            now = snapshot.get("now")
        if now is None:
            now = datetime.now(timezone.utc).timestamp()
        report = detect_priority_inversions(
            snapshot, capacity, now=now,
            wait_threshold_seconds=args.wait_threshold,
            max_pairs=args.max_pairs)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=1, sort_keys=True))
    if args.fail_on_inversion and report["inversion_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
