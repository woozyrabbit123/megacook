"""Offline workload-balance plan across megacook peers.

Composes three existing, read-only views into one *suggestion*:

* :mod:`megacook.remote_queue` state/status -- pending jobs, live leases
  (pinned: a leased job is never suggested for another peer) and caps
  (``max_active``, ``per_node``, ``default_per_node``);
* :mod:`megacook.resources` capacity -- a peer's worker capacity
  (``capacity`` / ``max_workers``, or a ``resources.plan()`` dict);
* :mod:`megacook.heartbeat` peers -- ``classify_peer`` decides health;
  only ``healthy`` peers are suggested new work.  A peer timestamp ahead
  of ``now`` by more than the allowed skew is ``down``, not healthy.

The plan mutates and dispatches nothing: no queue writes, no claims, no
network, no spend.  Output carries ids and counts only -- prompts, answers,
tokens and any other row fields are never copied through.  Corrupt rows
(bad ids, duplicate ids/nodes, non-integer or negative capacities, unknown
states) are counted in ``corrupt_rows`` and skipped, never echoed; an
unparseable lease expiry fails safe as a still-live (pinned) lease.

Assignment is deterministic: pending jobs keep queue (FIFO) order and each
goes to the healthy peer with the lowest resulting load ratio
``(leased + suggested) / capacity`` (ties: lower total, then node id),
respecting per-peer capacity, queue per-node caps and the global
``max_active`` cap.  Jobs that fit nowhere are listed unassigned with a
reason: ``no_healthy_peer``, ``at_capacity`` or ``global_cap``.

CLI (offline; files are bounded regular files, symlinks refused)::

    python3 -m megacook.workload_balance [--json]
        [--queue status-or-state.json] [--peers peers.json]
        [--local-node ID] [--local-capacity N | --no-local]
        [--now EPOCH] [--interval S] [--miss-threshold N]
        [--down-threshold N] [--max-skew S]

With no ``--local-capacity`` the local peer's capacity comes from
``resources.plan(resources.detect())`` (``max_workers``; key *names* from
that probe are never read here).  Linux only, stdlib only, £0.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone

from .heartbeat import _read_bounded_regular, classify_peer

MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_CAPACITY = 1024
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_NODE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_STATES = ("pending", "leased", "done", "failed")


def _valid_id(value, pattern=_ID_RE):
    return isinstance(value, str) and bool(pattern.match(value)) and ".." not in value


def _count(value):
    """A capacity/count as int, or None if untrustworthy (bool/str/float/
    negative/absurd).  Fail closed: callers treat None as zero capacity."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= MAX_CAPACITY else None


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _lease_expiry(job, lease):
    """Lease expiry epoch, or None when absent/unparseable (fail safe)."""
    for value in (lease.get("lease_until_ts"), job.get("lease_until_ts")):
        number = _finite(value)
        if number is not None:
            return number
    for value in (lease.get("lease_until"), job.get("lease_until")):
        if isinstance(value, str):
            try:
                parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                continue
            return parsed.replace(tzinfo=timezone.utc).timestamp()
    return None


def _peer_capacity(row):
    for value in (row.get("capacity"), row.get("max_workers")):
        if value is not None:
            return _count(value)
    resources = row.get("resources")
    if isinstance(resources, dict):
        return _count(resources.get("max_workers"))
    return None


def build_plan(queue, peers, *, now=None, interval=30.0, miss_threshold=3,
               down_threshold=10, max_skew=60.0):
    """Balance plan for ``queue`` (remote_queue status or raw state dict)
    across ``peers`` (list of heartbeat peer rows).  Pure: inputs are not
    mutated and nothing is dispatched.  Raises ValueError only for a
    non-finite ``now``/timing parameter; corrupt rows are counted."""
    now = time.time() if now is None else _finite(now)
    timing = [_finite(v) for v in (interval, miss_threshold, down_threshold, max_skew)]
    if now is None or any(v is None or v < 0 for v in timing) or timing[0] == 0:
        raise ValueError("now/interval/thresholds/skew must be finite and non-negative")
    interval, miss_threshold, down_threshold, max_skew = timing
    corrupt = 0

    if not isinstance(queue, dict):
        queue, corrupt = {}, corrupt + 1
    caps = queue.get("caps") if isinstance(queue.get("caps"), dict) else {}
    if "caps" in queue and not isinstance(queue.get("caps"), dict):
        corrupt += 1
    max_active = _count(caps["max_active"]) if "max_active" in caps else None
    if "max_active" in caps and max_active is None:
        corrupt += 1
        max_active = 0  # fail closed: a corrupt global cap admits nothing
    per_node = caps.get("per_node") if isinstance(caps.get("per_node"), dict) else {}
    if "per_node" in caps and not isinstance(caps.get("per_node"), dict):
        corrupt += 1
    default_per_node = (_count(caps["default_per_node"])
                        if "default_per_node" in caps else None)
    if "default_per_node" in caps and default_per_node is None:
        corrupt += 1
        default_per_node = 0

    # --- peers -------------------------------------------------------------
    if not isinstance(peers, (list, tuple)):
        peers, corrupt = [], corrupt + 1
    peer_rows = {}
    for row in peers:
        if not isinstance(row, dict):
            corrupt += 1
            continue
        node = row.get("node_id", row.get("node", row.get("id")))
        if not _valid_id(node, _NODE_RE) or node in peer_rows:
            corrupt += 1
            continue
        capacity = _peer_capacity(row)
        if capacity is None:
            corrupt += 1
            capacity = 0
        queue_cap = _count(per_node[node]) if node in per_node else default_per_node
        if node in per_node and queue_cap is None:
            corrupt += 1
            queue_cap = 0
        effective = capacity if queue_cap is None else min(capacity, queue_cap)
        last_ts = _finite(row.get("last_ts", row.get("ts")))
        if last_ts is not None and last_ts - now > max_skew:
            health = "down"  # clock skew: a future peer is not a healthy peer
        else:
            health = classify_peer(last_ts, now, interval,
                                   miss_threshold, down_threshold)
        peer_rows[node] = {"node": node, "health": health, "capacity": effective,
                           "leased": 0, "suggested": 0}

    # --- queue jobs --------------------------------------------------------
    jobs = queue.get("jobs")
    if jobs is None and isinstance(queue.get("active"), list):
        # Status without job rows: leases are known, pending ids are not --
        # never invent ids to assign.
        jobs = [{"id": a.get("job_id"), "state": "leased", "lease_node": a.get("node")}
                if isinstance(a, dict) else a for a in queue["active"]]
    if not isinstance(jobs, (list, tuple)):
        if jobs is not None:
            corrupt += 1
        jobs = []
    pending, pinned, seen = [], [], set()
    expired = done = failed = 0
    for job in jobs:
        if not isinstance(job, dict) or not _valid_id(job.get("id")) \
                or job.get("state") not in _STATES or job["id"] in seen:
            corrupt += 1
            continue
        seen.add(job["id"])
        state = job["state"]
        if state == "pending":
            pending.append(job["id"])
        elif state in ("done", "failed"):
            done += state == "done"
            failed += state == "failed"
        else:  # leased
            lease = job.get("lease") if isinstance(job.get("lease"), dict) else {}
            expiry = _lease_expiry(job, lease)
            if expiry is not None and expiry <= now:
                expired += 1  # the queue's to requeue, not ours to assign
                continue
            if expiry is None:
                corrupt += 1  # unknown expiry: still pinned, fail safe
            node = lease.get("node", job.get("lease_node"))
            node = node if _valid_id(node, _NODE_RE) else None
            if node is None:
                corrupt += 1
            pinned.append({"job_id": job["id"], "node": node})
            if node in peer_rows:
                peer_rows[node]["leased"] += 1
            elif node is not None:
                # Leased to a peer we have no heartbeat row for: show its
                # load, but it is unknown-health so gets nothing new.
                peer_rows[node] = {"node": node, "health": "unknown",
                                   "capacity": 0, "leased": 1, "suggested": 0}

    # --- assignment --------------------------------------------------------
    live = len(pinned)
    global_room = None if max_active is None else max(0, max_active - live)
    eligible = [p for p in peer_rows.values()
                if p["health"] == "healthy" and p["capacity"] > p["leased"]]
    assignments, unassigned = [], []
    for job_id in pending:
        if global_room is not None and len(assignments) >= global_room:
            unassigned.append({"job_id": job_id, "reason": "global_cap"})
            continue
        room = [p for p in eligible
                if p["leased"] + p["suggested"] < p["capacity"]]
        if not room:
            reason = ("at_capacity" if any(p["health"] == "healthy"
                                           for p in peer_rows.values())
                      else "no_healthy_peer")
            unassigned.append({"job_id": job_id, "reason": reason})
            continue
        best = min(room, key=lambda p: ((p["leased"] + p["suggested"] + 1)
                                        / p["capacity"],
                                        p["leased"] + p["suggested"], p["node"]))
        best["suggested"] += 1
        assignments.append({"job_id": job_id, "node": best["node"],
                            "order": len(assignments) + 1})

    peers_out = []
    for node in sorted(peer_rows):
        p = peer_rows[node]
        total = p["leased"] + p["suggested"]
        peers_out.append({
            "node": node, "health": p["health"], "capacity": p["capacity"],
            "leased": p["leased"], "suggested": p["suggested"],
            "headroom": max(0, p["capacity"] - total),
            "load_ratio": round(total / p["capacity"], 4) if p["capacity"] else None,
            "over_cap": p["leased"] > p["capacity"],
        })
    return {
        "ok": True,
        "peers": peers_out,
        "pinned": pinned,
        "assignments": assignments,
        "unassigned": unassigned,
        "summary": {
            "peers": len(peers_out),
            "healthy_peers": sum(p["health"] == "healthy" for p in peers_out),
            "pending": len(pending), "leased": live,
            "assigned": len(assignments), "unassigned": len(unassigned),
            "expired_leases": expired, "done": done, "failed": failed,
            "corrupt_rows": corrupt,
        },
    }


def _strict_loads(raw):
    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constant(_value):
        raise ValueError("non-finite constant")

    return json.loads(raw, object_pairs_hook=no_dupes,
                      parse_constant=no_constant)


def _read_json_file(path):
    """Parsed JSON from a bounded regular file (symlinks refused), or None."""
    raw = _read_bounded_regular(path, MAX_INPUT_BYTES)
    if raw is None:
        return None
    try:
        return _strict_loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None


def _local_capacity():
    from . import resources  # deferred: only the CLI default probes the host
    return int(resources.plan(resources.detect())["max_workers"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.workload_balance",
        description="Offline workload-balance plan (ids/counts only; "
                    "mutates and dispatches nothing)")
    parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    parser.add_argument("--queue", help="remote_queue status/state JSON file")
    parser.add_argument("--peers", help="heartbeat peers JSON file (list or {peers: [...]})")
    parser.add_argument("--local-node", default="local", help="local peer id (default: local)")
    parser.add_argument("--local-capacity", type=int,
                        help="local capacity (default: resources plan max_workers)")
    parser.add_argument("--no-local", action="store_true", help="omit the local peer")
    parser.add_argument("--now", type=float, help="epoch seconds (default: now)")
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--miss-threshold", type=float, default=3)
    parser.add_argument("--down-threshold", type=float, default=10)
    parser.add_argument("--max-skew", type=float, default=60.0)
    args = parser.parse_args(argv)

    queue = {}
    if args.queue:
        queue = _read_json_file(args.queue)
        if not isinstance(queue, dict):
            print("workload_balance: cannot read queue file", file=sys.stderr)
            return 2
    peers = []
    if args.peers:
        loaded = _read_json_file(args.peers)
        peers = loaded.get("peers") if isinstance(loaded, dict) else loaded
        if not isinstance(peers, list):
            print("workload_balance: cannot read peers file", file=sys.stderr)
            return 2
    now = time.time() if args.now is None else args.now
    if not args.no_local and not any(
            isinstance(p, dict)
            and p.get("node_id", p.get("node", p.get("id"))) == args.local_node
            for p in peers):
        capacity = (args.local_capacity if args.local_capacity is not None
                    else _local_capacity())
        peers = [*peers, {"node_id": args.local_node, "capacity": capacity,
                          "last_ts": now}]
    try:
        plan = build_plan(queue, peers, now=now, interval=args.interval,
                          miss_threshold=args.miss_threshold,
                          down_threshold=args.down_threshold,
                          max_skew=args.max_skew)
    except ValueError:
        print("workload_balance: invalid timing arguments", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        s = plan["summary"]
        print(f"peers {s['healthy_peers']}/{s['peers']} healthy, "
              f"pending {s['pending']}, leased {s['leased']}, "
              f"assigned {s['assigned']}, unassigned {s['unassigned']}, "
              f"corrupt_rows {s['corrupt_rows']}")
        for p in plan["peers"]:
            print(f"peer {p['node']}: {p['health']} leased={p['leased']} "
                  f"suggested={p['suggested']} capacity={p['capacity']} "
                  f"headroom={p['headroom']}")
        for a in plan["assignments"]:
            print(f"assign {a['order']}. {a['job_id']} -> {a['node']}")
        for u in plan["unassigned"]:
            print(f"unassigned {u['job_id']}: {u['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
