"""Offline autoscale dry-run: what *would* the pool do, per node?

The live :class:`megacook.autoscaler.Autoscaler` needs a configured adapter
and a store, writes its decision to state, and (outside dry-run) calls
``set_workers``.  There was no way to ask, from a queue depth plus a
peer/resource snapshot, "how many workers do we want, where would they go,
and what is blocking us?" without touching any of that.

This module answers that question purely.  It composes the existing APIs:

* autoscaler demand/RAM-cap semantics (``ceil(depth / tasks_per_worker)``,
  ``current + floor((available - reserve) / worker_mb)`` with the
  swap-pressure extra reserve, and its finite-figure validation);
* :func:`megacook.resources.plan` sizing when a node carries resource
  ``facts`` in the :func:`megacook.resources.detect` shape;
* :func:`megacook.heartbeat.classify_peer` staleness, so degraded, down,
  unknown or clock-skewed peers are excluded instead of sized against.

It spawns nothing, writes nothing, reads no host state and handles no
secrets: every figure is injected and the result is a JSON-serialisable
dict.  Hysteresis (scale up/down cycles) is a live-tick concern and is not
applied here; the verdict is the instantaneous target versus current.

Node snapshot entries are mappings::

    {"node_id": "rig-a", "current_workers": 2, "last_seen_ts": 1717...,
     "max_workers": 8}                      # explicit capacity cap, and/or
    {"node_id": "rig-b", "current_workers": 1, "local": True,
     "facts": {...resources.detect() shape...}}   # sized by resources.plan
    {"node_id": "rig-c", "current_workers": 2, "last_seen_ts": ...,
     "available_mb": 4096, "swap_total_mb": 0, "swap_free_mb": 0,
     "reserve_mb": 2048, "worker_mb": 512}  # autoscaler RAM cap

A node's capacity is the minimum of every cap it carries.  A node with no
cap information cannot grow past its current workers (unknown capacity is
not invented).  Malformed, duplicate or stale nodes are excluded with a
named blocker rather than trusted.  The kill switch refuses outright:
anything other than an exact ``False`` holds the current pool.
"""
from __future__ import annotations

import math
from fractions import Fraction

from . import resources
from .autoscaler import _is_finite_non_negative
from .heartbeat import classify_peer

__all__ = ["plan_autoscale", "format_autoscale_plan",
           "MAX_NODES", "MAX_NODE_WORKERS", "MAX_QUEUE_DEPTH"]

# Sanity bounds: beyond these a snapshot is lying, so fail closed (queue,
# node count) or cap with a blocker (per-node capacity) instead of sizing
# an absurd pool.  1e6 workers on one node is already far past any rig.
MAX_NODES = 256
MAX_NODE_WORKERS = 1_000_000
MAX_QUEUE_DEPTH = 2 ** 63 - 1
_MAX_NODE_ID_CHARS = 128

# Defaults mirror megacook/config.toml ([autoscaler] / [heartbeat]).
_DEFAULT_RESERVE_MB = 2048
_DEFAULT_WORKER_MB = 512
_DEFAULT_SWAP_PRESSURE_FRACTION = 0.90
_DEFAULT_SWAP_EXTRA_RESERVE_MB = 1024


def _count(value, name, maximum=MAX_QUEUE_DEPTH):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer between 0 and {maximum}")
    return value


def _positive_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite positive number") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _node_capacity(entry, current, swap_fraction, swap_extra_reserve):
    """(capacity, blockers) for one node, or (None, blockers) if untrusted."""
    node_id = entry["node_id"]
    caps = []
    blockers = []

    if "max_workers" in entry and entry["max_workers"] is not None:
        cap = entry["max_workers"]
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            return None, [f"invalid_capacity:{node_id}"]
        caps.append(cap)

    plan = None
    if entry.get("facts") is not None:
        if not isinstance(entry["facts"], dict):
            return None, [f"invalid_resource_facts:{node_id}"]
        try:
            plan = resources.plan(entry["facts"])
        except Exception:
            # KeyError/TypeError/ValueError from a malformed snapshot: the
            # node's sizing is untrustworthy, so exclude it, never guess.
            return None, [f"invalid_resource_facts:{node_id}"]
        caps.append(plan["max_workers"])

    if entry.get("available_mb") is not None:
        reserve = entry.get("reserve_mb")
        if reserve is None:
            reserve = plan["reserve_mb"] if plan else _DEFAULT_RESERVE_MB
        worker_mb = entry.get("worker_mb")
        if worker_mb is None:
            worker_mb = plan["worker_mb"] if plan else _DEFAULT_WORKER_MB
        figures = {
            "available_mb": entry["available_mb"],
            "swap_total_mb": entry.get("swap_total_mb", 0),
            "swap_free_mb": entry.get("swap_free_mb", 0),
            "reserve_mb": reserve,
        }
        if any(not _is_finite_non_negative(v) for v in figures.values()) \
                or not _is_finite_non_negative(worker_mb) or worker_mb == 0:
            return None, [f"invalid_memory:{node_id}"]
        swap_total = figures["swap_total_mb"]
        swap_pressure = swap_total > 0 and (
            (swap_total - figures["swap_free_mb"]) / swap_total >= swap_fraction)
        effective_reserve = reserve + (swap_extra_reserve if swap_pressure else 0)
        # Same formula as Autoscaler.tick: MemAvailable already excludes
        # memory used by the node's existing workers.  A quotient that
        # overflows float (huge available / tiny worker_mb) is past the
        # sanity cap by construction; use a sentinel so the cap below
        # applies instead of math.floor(inf) crashing the plan.
        quotient = (figures["available_mb"] - effective_reserve) / worker_mb
        ram_cap = MAX_NODE_WORKERS + 1 if not math.isfinite(quotient) \
            or quotient > MAX_NODE_WORKERS else \
            max(0, current + math.floor(quotient))
        caps.append(ram_cap)

    if not caps:
        blockers.append(f"capacity_unknown:{node_id}")
        caps.append(current)
    capacity = min(caps)
    if capacity > MAX_NODE_WORKERS:
        blockers.append(f"capacity_capped:{node_id}")
        capacity = MAX_NODE_WORKERS
    return capacity, blockers


def _distribute(amount, weights):
    """Split ``amount`` proportionally to ``weights`` (largest remainder).

    Exact integer arithmetic, deterministic tie-break by position (callers
    pass nodes sorted by id).  ``amount`` never exceeds ``sum(weights)`` in
    our uses, so no share exceeds its weight.
    """
    total = sum(weights)
    if amount <= 0 or total <= 0:
        return [0] * len(weights)
    shares = [amount * w // total for w in weights]
    remainders = [amount * w % total for w in weights]
    leftover = amount - sum(shares)
    order = sorted(range(len(weights)), key=lambda i: (-remainders[i], i))
    for i in order[:leftover]:
        shares[i] += 1
    return shares


def _allocate(desired, eligible):
    """Per-node allocation preserving current placement where possible.

    Over-capacity nodes are clamped first; growth is spread by headroom,
    shrinkage trimmed proportionally to current size.
    """
    base = [min(n["current_workers"], n["capacity_workers"]) for n in eligible]
    base_total = sum(base)
    if desired >= base_total:
        headroom = [n["capacity_workers"] - b for n, b in zip(eligible, base)]
        extra = _distribute(desired - base_total, headroom)
        return [b + e for b, e in zip(base, extra)]
    removal = _distribute(base_total - desired, base)
    return [b - r for b, r in zip(base, removal)]


def plan_autoscale(*, queue_depth, nodes, now, kill_switch_on=False,
                   tasks_per_worker=2, min_workers=1, max_workers=None,
                   heartbeat_interval_seconds=15, miss_threshold=3,
                   down_threshold=6, max_skew_seconds=60,
                   swap_pressure_fraction=_DEFAULT_SWAP_PRESSURE_FRACTION,
                   swap_extra_reserve_mb=_DEFAULT_SWAP_EXTRA_RESERVE_MB):
    """Compute the dry-run autoscale plan for a queue + node snapshot.

    Returns a JSON-serialisable dict with ``desired_workers``, a
    ``scale_up`` / ``scale_down`` / ``hold`` verdict, per-node
    ``allocation`` and named ``blockers``.  Raises ``ValueError`` for
    malformed scalar parameters (negative/NaN/huge queue included);
    malformed or stale *nodes* are excluded with blockers instead.
    """
    depth = _count(queue_depth, "queue_depth")
    per_worker = _positive_finite(tasks_per_worker, "tasks_per_worker")
    minimum = _count(min_workers, "min_workers", MAX_NODE_WORKERS * MAX_NODES)
    maximum = None
    if max_workers is not None:
        maximum = _count(max_workers, "max_workers",
                         MAX_NODE_WORKERS * MAX_NODES)
        if maximum < minimum:
            raise ValueError("max_workers must be >= min_workers")
    if not _is_finite_non_negative(now):
        raise ValueError("now must be a finite, non-negative timestamp")
    interval = _positive_finite(heartbeat_interval_seconds,
                                 "heartbeat_interval_seconds")
    for name, value in (("miss_threshold", miss_threshold),
                        ("down_threshold", down_threshold),
                        ("max_skew_seconds", max_skew_seconds),
                        ("swap_extra_reserve_mb", swap_extra_reserve_mb)):
        if not _is_finite_non_negative(value):
            raise ValueError(f"{name} must be finite and non-negative")
    if down_threshold < miss_threshold:
        raise ValueError("down_threshold must be >= miss_threshold")
    if not _is_finite_non_negative(swap_pressure_fraction) \
            or swap_pressure_fraction > 1:
        raise ValueError("swap_pressure_fraction must be between 0 and 1")
    if isinstance(nodes, (str, bytes, dict)) or nodes is None:
        raise ValueError("nodes must be an iterable of node snapshots")
    try:
        entries = list(nodes)
    except TypeError:
        raise ValueError("nodes must be an iterable of node snapshots") from None
    if len(entries) > MAX_NODES:
        raise ValueError(f"at most {MAX_NODES} nodes per plan")

    # Fail closed: only an exact False means the switch is off.  An unknown
    # (None) or stringly-typed state must refuse, never scale.
    killed = kill_switch_on is not False

    allocation = []
    blockers = []
    seen_ids = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            blockers.append(f"invalid_node:{index}")
            continue
        node_id = entry.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip() \
                or len(node_id) > _MAX_NODE_ID_CHARS \
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in node_id):
            blockers.append(f"invalid_node_id:{index}")
            continue
        record = {"node_id": node_id, "status": "excluded", "eligible": False,
                  "current_workers": 0, "capacity_workers": None,
                  "allocated_workers": 0, "blockers": []}

        def exclude(reason):
            record["blockers"].append(reason)
            blockers.append(reason)
            allocation.append(record)

        if node_id in seen_ids:
            current = entry.get("current_workers")
            if isinstance(current, int) and not isinstance(current, bool) \
                    and 0 <= current <= MAX_QUEUE_DEPTH:
                record["current_workers"] = current
            exclude(f"duplicate_node:{node_id}")
            continue
        seen_ids.add(node_id)

        current = entry.get("current_workers")
        if isinstance(current, bool) or not isinstance(current, int) \
                or not 0 <= current <= MAX_QUEUE_DEPTH:
            exclude(f"invalid_current_workers:{node_id}")
            continue
        record["current_workers"] = current

        capacity, cap_blockers = _node_capacity(
            entry, current, swap_pressure_fraction, swap_extra_reserve_mb)
        record["blockers"].extend(cap_blockers)
        blockers.extend(cap_blockers)
        if capacity is None:
            allocation.append(record)
            continue
        record["capacity_workers"] = capacity

        if entry.get("local") is True:
            record["status"] = "local"
            record["eligible"] = True
        else:
            last_seen = entry.get("last_seen_ts")
            if _is_finite_non_negative(last_seen) \
                    and last_seen > now + max_skew_seconds:
                # A future timestamp would pin the peer healthy (heartbeat
                # guards the same way); treat it as untrusted.
                record["status"] = "clock_skew"
                exclude(f"peer_clock_skew:{node_id}")
                continue
            status = classify_peer(last_seen, now, interval,
                                   miss_threshold, down_threshold)
            record["status"] = status
            if status != "healthy":
                exclude(f"peer_{status}:{node_id}")
                continue
            record["eligible"] = True
        allocation.append(record)

    eligible = sorted((r for r in allocation if r["eligible"]),
                      key=lambda r: r["node_id"])
    current_total = sum(r["current_workers"] for r in eligible)
    excluded_current = sum(r["current_workers"] for r in allocation
                           if not r["eligible"])
    capacity_total = sum(r["capacity_workers"] for r in eligible)

    # Exact ceil for int/float tasks_per_worker without float overflow on a
    # huge (but bounded) queue depth.
    ratio = Fraction(per_worker)
    demand = -(-depth * ratio.denominator // ratio.numerator) if depth else 0

    if killed:
        blockers.insert(0, "kill_switch_on")
        desired = current_total
        verdict = "hold"
        for record in eligible:
            record["allocated_workers"] = record["current_workers"]
    else:
        desired = max(minimum, demand if maximum is None
                      else min(maximum, demand))
        if maximum is not None and demand > maximum:
            blockers.append("max_workers_ceiling")
        if demand > capacity_total:
            blockers.append("insufficient_capacity")
        if desired > capacity_total:
            desired = capacity_total
        if desired < minimum:
            blockers.append("min_workers_unreachable")
        if not eligible:
            blockers.append("no_eligible_nodes")
        for record, allocated in zip(eligible, _allocate(desired, eligible)):
            record["allocated_workers"] = allocated
        verdict = ("scale_up" if desired > current_total else
                   "scale_down" if desired < current_total else "hold")

    # De-duplicate blockers, preserving first-seen order (kill switch first).
    unique_blockers = list(dict.fromkeys(blockers))
    return {
        "dry_run": True,
        "applied": False,
        "queue_depth": depth,
        "tasks_per_worker": tasks_per_worker,
        "demand_workers": demand,
        "current_workers": current_total,
        "excluded_current_workers": excluded_current,
        "desired_workers": desired,
        "capacity_workers": capacity_total,
        "verdict": verdict,
        "refused": killed,
        "kill_switch_on": killed,
        "allocation": allocation,
        "blockers": unique_blockers,
    }


def format_autoscale_plan(plan) -> str:
    """Short human summary of a plan from :func:`plan_autoscale`."""
    lines = [
        f"autoscale dry-run: {plan['verdict']} "
        f"(queue {plan['queue_depth']}, demand {plan['demand_workers']}, "
        f"current {plan['current_workers']} -> desired "
        f"{plan['desired_workers']} of capacity {plan['capacity_workers']})",
    ]
    for record in plan["allocation"]:
        capacity = record["capacity_workers"]
        lines.append(
            f"  {record['node_id']}: {record['status']} "
            f"current {record['current_workers']} -> "
            f"allocated {record['allocated_workers']}"
            + (f" (capacity {capacity})" if capacity is not None else ""))
    if plan["blockers"]:
        lines.append("blockers: " + ", ".join(plan["blockers"]))
    return "\n".join(lines) + "\n"
