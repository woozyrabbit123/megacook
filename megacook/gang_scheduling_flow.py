"""Offline gang-scheduling planner: multi-worker jobs, all-or-nothing.

A *gang* is a job that needs several workers running at the same time
(e.g. a sharded batch or a crew that must rendezvous).  Starting only part
of a gang wastes slots: the started workers idle waiting for peers that
may never arrive, and the slots they hold can deadlock other gangs.  This
planner decides, from plain dicts, which gangs may start whole and where
their workers land across rig peers:

* **all-or-nothing** -- a gang is placed only when *every* worker fits
  (respecting per-peer caps, minimum peer spread and co-location);
  otherwise it waits and consumes/reserves nothing (unless it is starved,
  see below), so a partial gang is never started;
* **placement by free slots** -- ``spread`` balances workers across peers
  by free capacity, ``pack`` fills the emptiest peer first;
* **live leases are never evicted** -- slots under a live lease (the
  remote-queue claim/heartbeat shape) count as occupied and no plan or
  recommendation ever takes them back;
* **partial holds** -- a gang already holding some slots but not started
  must release them before it can be scheduled whole; when such holds
  block every gang and releasing them would unblock one, that is
  reported as a deadlock with a release order (lowest priority first);
* **starvation** -- a gang waiting too long, or bypassed by smaller
  backfilled gangs too often, is aged to the front and reserves the free
  slots it can use, so backfill cannot steal them forever.  A gang that
  can *never* fit total capacity reserves nothing and blocks nobody.

The planner only *decides*: it spawns nothing, opens no socket, reads no
prompt/command text, and its output carries ids and counts only.

CLI: ``python -m megacook.gang_scheduling_flow --json`` reads one JSON
object ``{"jobs": [...], "peers": [...], "options": {...}}`` from stdin
and writes the plan as JSON to stdout.  Without ``--json`` it prints a
short human summary.  Exit 2 on malformed input.
"""
from __future__ import annotations

import json
import math
import sys

MAX_JOBS = 1024
MAX_PEERS = 256
MAX_ID_CHARS = 128
MAX_WORKERS = 4096
MAX_SLOTS_PER_PEER = 100_000
MAX_WAIT_SECONDS = 31_536_000.0  # one year; beyond that the figure is lying

_STRATEGIES = ("spread", "pack")
_OPTION_KEYS = frozenset({
    "strategy", "allow_backfill",
    "starvation_wait_seconds", "starvation_bypass_count",
})
_HEALTHY_STATUSES = frozenset({"healthy", "ok", "up", "online", "ready"})


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _int(value, lo, hi):
    """Strict integer in [lo, hi] (integral floats ok), else None."""
    if not _is_number(value):
        return None
    number = float(value)
    if not math.isfinite(number) or number != int(number):
        return None
    number = int(number)
    return number if lo <= number <= hi else None


def _id(value):
    if isinstance(value, str):
        value = value.strip()
        if value and len(value) <= MAX_ID_CHARS and all(
                ch.isprintable() and not ch.isspace() for ch in value):
            return value
    return None


def _options(raw):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("options must be an object")
    unknown = set(raw) - _OPTION_KEYS
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    strategy = raw.get("strategy", "spread")
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}")
    allow_backfill = raw.get("allow_backfill", True)
    if not isinstance(allow_backfill, bool):
        raise ValueError("allow_backfill must be a boolean")
    wait = raw.get("starvation_wait_seconds", 3600)
    if not _is_number(wait) or not math.isfinite(float(wait)) \
            or not 0 < float(wait) <= MAX_WAIT_SECONDS:
        raise ValueError("starvation_wait_seconds must be a positive number")
    bypass = _int(raw.get("starvation_bypass_count", 5), 1, MAX_JOBS)
    if bypass is None:
        raise ValueError("starvation_bypass_count must be a positive integer")
    return {
        "strategy": strategy,
        "allow_backfill": allow_backfill,
        "starvation_wait_seconds": float(wait),
        "starvation_bypass_count": bypass,
    }


def _peer_view(raw):
    """Normalise one peer; return (view, None) or (None, exclusion)."""
    if not isinstance(raw, dict):
        return None, {"peer_id": None, "reason": "invalid_peer"}
    peer_id = _id(raw.get("peer_id") or raw.get("id"))
    if peer_id is None:
        return None, {"peer_id": None, "reason": "invalid_peer_id"}

    def excluded(reason):
        return None, {"peer_id": peer_id, "reason": reason}

    # £0 wall: only proven-free (or explicitly local) peers may take work.
    if raw.get("proven_free") is not True and raw.get("local") is not True:
        return excluded("not_proven_free")
    if raw.get("healthy") is False:
        return excluded("unhealthy")
    status = raw.get("status")
    if status is not None and not (
            isinstance(status, str)
            and status.strip().lower() in _HEALTHY_STATUSES):
        return excluded("unhealthy")

    total = _int(raw.get("total_slots"), 0, MAX_SLOTS_PER_PEER)
    occupied = _int(raw.get("occupied_slots", 0), 0, MAX_SLOTS_PER_PEER)
    leases = _int(raw.get("live_lease_slots", 0), 0, MAX_SLOTS_PER_PEER)
    if "live_leases" in raw:
        listed = raw["live_leases"]
        if not isinstance(listed, list) or len(listed) > MAX_SLOTS_PER_PEER:
            return excluded("invalid_capacity")
        if "live_lease_slots" in raw and leases != len(listed):
            return excluded("invalid_capacity")
        leases = len(listed)
    if total is None or occupied is None or leases is None \
            or occupied + leases > total:
        return excluded("invalid_capacity")
    free = total - occupied - leases
    if "free_slots" in raw and _int(raw["free_slots"], 0, MAX_SLOTS_PER_PEER) != free:
        return excluded("invalid_capacity")
    return {
        "peer_id": peer_id, "total_slots": total, "occupied_slots": occupied,
        "live_lease_slots": leases, "free_before": free, "free": free,
        "allocated": 0, "reserved": 0,
    }, None


def _job_view(raw):
    """Normalise one gang; return (view, None) or (None, rejection)."""
    if not isinstance(raw, dict):
        return None, {"job_id": None, "reason": "invalid_job"}
    job_id = _id(raw.get("job_id") or raw.get("id"))
    if job_id is None:
        return None, {"job_id": None, "reason": "invalid_job_id"}

    def rejected(reason):
        return None, {"job_id": job_id, "reason": reason}

    workers = _int(raw.get("workers"), 1, MAX_WORKERS)
    if workers is None:
        return rejected("invalid_workers")
    priority = raw.get("priority", 0)
    if not _is_number(priority) or not math.isfinite(float(priority)):
        return rejected("invalid_priority")
    wait = raw.get("wait_seconds", 0)
    if not _is_number(wait) or not math.isfinite(float(wait)) \
            or not 0 <= float(wait) <= MAX_WAIT_SECONDS:
        return rejected("invalid_wait_seconds")
    bypass = _int(raw.get("bypass_count", 0), 0, MAX_JOBS * 1024)
    held = _int(raw.get("held_slots", 0), 0, MAX_WORKERS)
    if bypass is None or held is None or held > workers:
        return rejected("invalid_counts")
    max_per_peer = raw.get("max_per_peer")
    if max_per_peer is not None:
        max_per_peer = _int(max_per_peer, 1, MAX_WORKERS)
        if max_per_peer is None:
            return rejected("invalid_max_per_peer")
    min_peers = _int(raw.get("min_peers", 1), 1, MAX_PEERS)
    if min_peers is None or min_peers > workers:
        return rejected("invalid_min_peers")
    colocate = raw.get("colocate", False)
    if not isinstance(colocate, bool) or (colocate and min_peers > 1):
        return rejected("invalid_colocate")
    return {
        "job_id": job_id, "workers": workers, "priority": float(priority),
        "wait_seconds": float(wait), "bypass_count": bypass,
        "held_slots": held, "max_per_peer": max_per_peer,
        "min_peers": min_peers, "colocate": colocate,
    }, None


def _usable(job, peers, key):
    """Per-peer slots this gang could take, honouring its constraints.

    ``key`` selects the capacity figure: ``"free"`` for what is available
    now (minus any starvation reservation), ``"total_slots"`` for whether
    the gang could ever fit.
    """
    out = {}
    for peer in peers:
        room = peer[key]
        if key == "free":
            room -= peer["reserved"]
        if job["max_per_peer"] is not None:
            room = min(room, job["max_per_peer"])
        out[peer["peer_id"]] = max(0, room)
    return out


def _fits(job, usable):
    if job["colocate"]:
        return bool(usable) and max(usable.values()) >= job["workers"]
    if sum(usable.values()) < job["workers"]:
        return False
    return sum(1 for room in usable.values() if room > 0) >= job["min_peers"]


def _place(job, peers, usable, strategy):
    """Placement {peer_id: slots} summing to exactly workers, or None.

    All-or-nothing lives here: callers only commit a placement that
    covers the whole gang; a short placement is discarded untouched.
    """
    if not _fits(job, usable):
        return None
    workers = job["workers"]
    if job["colocate"]:
        best = min(usable, key=lambda pid: (-usable[pid], pid))
        return {best: workers}
    alloc = {pid: 0 for pid in usable}
    # Seed one worker on each of the emptiest min_peers peers first, so a
    # spread requirement holds even under pack.
    ranked = sorted(usable, key=lambda pid: (-usable[pid], pid))
    seeded = ranked[:job["min_peers"]] if job["min_peers"] > 1 else []
    for pid in seeded:
        alloc[pid] = 1
    remaining = workers - len(seeded)
    room = {pid: usable[pid] - alloc[pid] for pid in usable}
    if strategy == "pack":
        for pid in ranked:
            take = min(room[pid], remaining)
            alloc[pid] += take
            remaining -= take
            if not remaining:
                break
    else:
        # Water-filling: raise every peer to a common level (bounded by
        # its room), then hand the remainder to the peers with most room.
        lo, hi = 0, max(room.values(), default=0)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sum(min(r, mid) for r in room.values()) <= remaining:
                lo = mid
            else:
                hi = mid - 1
        for pid in alloc:
            take = min(room[pid], lo)
            alloc[pid] += take
            remaining -= take
        for pid in ranked:
            if not remaining:
                break
            if alloc[pid] < usable[pid]:
                alloc[pid] += 1
                remaining -= 1
    if remaining or sum(alloc.values()) != workers:
        return None  # never hand back a partial gang
    return {pid: n for pid, n in alloc.items() if n > 0}


def plan_gang_schedule(jobs, peers, options=None):
    """Plan which gangs start whole, and where.  Pure and offline."""
    opts = _options(options)
    if not isinstance(jobs, list) or len(jobs) > MAX_JOBS:
        raise ValueError(f"jobs must be a list of at most {MAX_JOBS}")
    if not isinstance(peers, list) or len(peers) > MAX_PEERS:
        raise ValueError(f"peers must be a list of at most {MAX_PEERS}")

    eligible, excluded_peers, seen_peers = [], [], set()
    for raw in peers:
        view, exclusion = _peer_view(raw)
        if view is not None and view["peer_id"] in seen_peers:
            view, exclusion = None, {
                "peer_id": view["peer_id"], "reason": "duplicate_peer_id"}
        if view is None:
            excluded_peers.append(exclusion)
        else:
            seen_peers.add(view["peer_id"])
            eligible.append(view)
    eligible.sort(key=lambda p: p["peer_id"])
    by_id = {p["peer_id"]: p for p in eligible}

    gangs, rejected_jobs, seen_jobs = [], [], set()
    for raw in jobs:
        view, rejection = _job_view(raw)
        if view is not None and view["job_id"] in seen_jobs:
            view, rejection = None, {
                "job_id": view["job_id"], "reason": "duplicate_job_id"}
        if view is None:
            rejected_jobs.append(rejection)
        else:
            seen_jobs.add(view["job_id"])
            gangs.append(view)

    for gang in gangs:
        # Could this gang ever fit total eligible capacity?  If not it
        # must never reserve slots or block the queue behind it.
        gang["satisfiable"] = _fits(gang, _usable(gang, eligible, "total_slots"))
        gang["starved"] = bool(
            gang["satisfiable"] and not gang["held_slots"] and (
                gang["wait_seconds"] >= opts["starvation_wait_seconds"]
                or gang["bypass_count"] >= opts["starvation_bypass_count"]))
        aging = min(gang["wait_seconds"] / opts["starvation_wait_seconds"], 10.0)
        gang["effective_priority"] = gang["priority"] + aging

    # Starved first, then effective priority, then longest wait, then id:
    # fully deterministic regardless of input order.
    gangs.sort(key=lambda g: (not g["starved"], -g["effective_priority"],
                              -g["wait_seconds"], g["job_id"]))

    scheduled, waiting, reservation = [], [], None
    blocked_behind = False
    for gang in gangs:
        entry = {
            "job_id": gang["job_id"], "workers": gang["workers"],
            "priority": gang["priority"], "wait_seconds": gang["wait_seconds"],
            "starved": gang["starved"], "bypassed_by": 0,
        }
        if gang["held_slots"]:
            # A partially-held gang is never topped up into a start: its
            # holds must be released and the gang scheduled whole.
            waiting.append({**entry, "reason": "partial_hold_must_release_first",
                            "deficit_slots": gang["workers"],
                            "held_slots": gang["held_slots"]})
            continue
        if not gang["satisfiable"]:
            waiting.append({**entry, "reason": "exceeds_total_capacity",
                            "deficit_slots": gang["workers"]})
            continue
        usable = _usable(gang, eligible, "free")
        usable_total = (max(usable.values(), default=0) if gang["colocate"]
                        else sum(usable.values()))
        deficit = max(0, gang["workers"] - usable_total)
        if reservation is not None and not _fits(gang, usable):
            waiting.append({**entry, "reason": "reserved_for_starved_gang",
                            "deficit_slots": deficit})
            continue
        if blocked_behind:
            waiting.append({**entry, "reason": "blocked_behind_waiting_gang",
                            "deficit_slots": deficit})
            continue
        placement = _place(gang, eligible, usable, opts["strategy"])
        if placement is None:
            reason = ("insufficient_peers" if deficit == 0
                      else "insufficient_free_slots")
            waiting.append({**entry, "reason": reason,
                            "deficit_slots": deficit})
            if gang["starved"] and reservation is None:
                # Reserve exactly the slots this gang could use, so
                # backfill may still take slots it cannot (e.g. beyond
                # its per-peer cap) but never the ones it awaits.
                if gang["colocate"]:
                    best = min(usable, key=lambda pid: (-usable[pid], pid),
                               default=None)
                    reserve = {best: usable[best]} if best else {}
                else:
                    reserve = {pid: n for pid, n in usable.items() if n > 0}
                for pid, n in reserve.items():
                    by_id[pid]["reserved"] += n
                reservation = {
                    "job_id": gang["job_id"],
                    "reserved_slots": sum(reserve.values()),
                    "deficit_slots": deficit,
                }
            elif not opts["allow_backfill"]:
                blocked_behind = True
            continue
        for pid, n in placement.items():
            by_id[pid]["free"] -= n
            by_id[pid]["allocated"] += n
        for earlier in waiting:
            # Backfill only bypasses a waiting gang if it took slots that
            # gang awaits; a starved gang's reserved slots are untouchable,
            # so surplus backfill past its reservation is not a bypass.
            if earlier["reason"] == "insufficient_free_slots" and not (
                    reservation and reservation["job_id"] == earlier["job_id"]):
                earlier["bypassed_by"] += 1
        scheduled.append({
            "job_id": gang["job_id"], "workers": gang["workers"],
            "placements": [{"peer_id": pid, "slots": placement[pid]}
                           for pid in sorted(placement)],
            "peers_used": len(placement), "starved": gang["starved"],
        })

    holders = [g for g in gangs if g["held_slots"]]
    releasable = sum(g["held_slots"] for g in holders)
    free_after = sum(p["free"] for p in eligible)
    # Deadlock: nothing could start, gangs sit on partial holds, and
    # releasing those holds would let at least one gang run whole.
    # (If even that is not enough, the queue is waiting on live leases
    # expiring -- not a deadlock, and leases are never evicted.)
    deadlock_detected = bool(
        holders and not scheduled
        and any(g["satisfiable"] and g["workers"] <= free_after + releasable
                for g in gangs)
        and all(w["reason"] in ("partial_hold_must_release_first",
                                "exceeds_total_capacity",
                                "insufficient_free_slots",
                                "insufficient_peers")
                for w in waiting))
    evictions = []
    if deadlock_detected:
        for gang in sorted(holders, key=lambda g: (
                g["priority"], g["wait_seconds"], g["job_id"])):
            evictions.append({
                "job_id": gang["job_id"],
                "action": "release_partial_hold",
                "slots": gang["held_slots"],
            })

    return {
        "strategy": opts["strategy"],
        "scheduled": scheduled,
        "waiting": waiting,
        "rejected_jobs": rejected_jobs,
        "peers": [{
            "peer_id": p["peer_id"], "total_slots": p["total_slots"],
            "occupied_slots": p["occupied_slots"],
            "live_lease_slots": p["live_lease_slots"],
            "free_before": p["free_before"], "allocated_slots": p["allocated"],
            "reserved_slots": p["reserved"], "free_after": p["free"],
        } for p in eligible],
        "excluded_peers": excluded_peers,
        "partial_holds": [{"job_id": g["job_id"], "held_slots": g["held_slots"]}
                          for g in sorted(holders, key=lambda g: g["job_id"])],
        "deadlock": {
            "detected": deadlock_detected,
            "job_ids": [e["job_id"] for e in evictions],
            "releasable_slots": releasable if deadlock_detected else 0,
            "recommendation": (
                "release_partial_holds_lowest_priority_first_"
                "never_evict_live_leases" if deadlock_detected else None),
        },
        "starvation": {
            "starved_job_ids": [g["job_id"] for g in gangs if g["starved"]],
            "reservation": reservation,
        },
        "eviction_recommendations": evictions,
        "totals": {
            "jobs_scheduled": len(scheduled), "jobs_waiting": len(waiting),
            "jobs_rejected": len(rejected_jobs),
            "peers_eligible": len(eligible),
            "peers_excluded": len(excluded_peers),
            "total_slots": sum(p["total_slots"] for p in eligible),
            "occupied_slots": sum(p["occupied_slots"] for p in eligible),
            "live_lease_slots": sum(p["live_lease_slots"] for p in eligible),
            "free_slots": sum(p["free_before"] for p in eligible),
            "allocated_slots": sum(p["allocated"] for p in eligible),
            "reserved_slots": sum(p["reserved"] for p in eligible),
            "free_after_slots": free_after,
        },
        "invariants": {
            "all_or_nothing": True, "partial_gangs_started": 0,
            "live_leases_evicted": 0, "spawns_nothing": True, "cost_gbp": 0,
        },
    }


def plan(payload):
    """Dict form: ``{"jobs": [...], "peers": [...], "options": {...}}``."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    unknown = set(payload) - {"jobs", "peers", "options"}
    if unknown:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    if "jobs" not in payload or "peers" not in payload:
        raise ValueError("payload needs jobs and peers")
    return plan_gang_schedule(payload["jobs"], payload["peers"],
                              payload.get("options"))


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out


def _reject_constant(name):
    raise ValueError(f"non-finite constant not allowed: {name}")


def main(argv=None, stdin=None, stdout=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    if argv in (["-h"], ["--help"]):
        print("usage: python -m megacook.gang_scheduling_flow [--json] < plan.json",
              file=stdout)
        print("Reads {jobs, peers, options?} JSON from stdin; --json writes "
              "the plan as JSON, otherwise a short summary.", file=stdout)
        return 0
    if argv not in ([], ["--json"]):
        print(json.dumps({"error": "usage: [--json]; JSON on stdin"}),
              file=sys.stderr)
        return 2
    try:
        payload = json.loads(stdin.read(), object_pairs_hook=_strict_object,
                             parse_constant=_reject_constant)
        result = plan(payload)
    except (ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    if argv == ["--json"]:
        print(json.dumps(result, sort_keys=True), file=stdout)
    else:
        for entry in result["scheduled"]:
            print(f"scheduled {entry['job_id']} workers={entry['workers']} "
                  f"peers={entry['peers_used']}", file=stdout)
        for entry in result["waiting"]:
            print(f"waiting {entry['job_id']} workers={entry['workers']} "
                  f"reason={entry['reason']} deficit={entry['deficit_slots']}",
                  file=stdout)
        totals = result["totals"]
        print(f"totals scheduled={totals['jobs_scheduled']} "
              f"waiting={totals['jobs_waiting']} "
              f"allocated_slots={totals['allocated_slots']} "
              f"free_after_slots={totals['free_after_slots']} "
              f"deadlock={result['deadlock']['detected']}", file=stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
