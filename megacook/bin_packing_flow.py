"""Multidimensional bin-packing placement plan for megacook nodes and jobs.

Advisory only: this module never claims a lease, contacts a node, or spends
anything.  It composes three existing shapes into one placement decision:

* node capacity in the shape of :mod:`megacook.resources` facts
  (``cpu.logical``, ``memory.effective_total_mb``, ``gpu.vram_mb``) or flat
  ``cpu`` / ``ram_mb`` / ``vram_mb`` fields;
* job demands and lease state in the shape of :mod:`megacook.remote_queue`
  status rows (``state``, ``lease_node``, ``lease_until``) plus a demand in
  flat fields, a ``demand`` object, or ``meta``;
* peer liveness in the shape of :mod:`megacook.heartbeat`
  (``healthy`` / ``degraded`` / ``down`` / ``unknown``, or a ``last_ts``
  classified with :func:`megacook.heartbeat.classify_peer`).

Two strategies are run over the same inputs and compared:
first-fit-decreasing (largest dominant-share job first, first node that
fits, nodes in input order) and best-fit (same job order, node leaving the
least normalised leftover).  Each strategy reports placements, unplaceable
jobs with their binding dimension, and per-dimension waste/fragmentation.

Fail-closed rules:

* a node with any unknown capacity dimension, or a job with any unknown
  demand dimension, is excluded and flagged -- never assumed to be zero or
  infinite.  Say ``0`` explicitly for "none" (e.g. no GPU);
* a private / local-only job is only ever placed on a node marked
  ``local: true``; nodes default to not local;
* a remote node whose heartbeat peer status is present and not healthy is
  excluded.  The local node is exempt: it is alive by construction, since
  this plan is being computed on it;
* live leases are pinned: they cannot move and their demand counts against
  node capacity before any new placement.  An expired lease requeues its
  job as pending, mirroring ``remote_queue``.  A lease with no expiry is
  treated as live.

Usage::

    python3 -m megacook.bin_packing_flow --json < plan.json

Input is one JSON object on stdin: ``{"nodes": [...], "jobs": [...]}``
with optional ``peers``, ``leases`` (or ``active``, as in remote_queue
status), ``heartbeat`` thresholds and ``now`` (epoch seconds).  Bad input
exits 2 with the reason on stderr; nothing is written anywhere.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal

from .heartbeat import classify_peer

DIMENSIONS = ("cpu", "ram_mb", "vram_mb")
MAX_INPUT_BYTES = 1024 * 1024
MAX_NODES = 256
MAX_JOBS = 4096
MAX_LEASES = 4096
MAX_PEERS = 256
MAX_ID_CHARS = 128
# Sanity ceilings: beyond these a figure is corrupt, not a big rig.
_MAX_CPU = Decimal(10 ** 6)
_MAX_MB = Decimal(1 << 40)  # 1 EiB expressed in MiB
_DIM_CAPS = {"cpu": _MAX_CPU, "ram_mb": _MAX_MB, "vram_mb": _MAX_MB}
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_TOP_KEYS = {"nodes", "jobs", "peers", "leases", "active", "heartbeat",
             "now", "now_ts"}
_HEALTHY = {"healthy", "ok", "up"}
_PEER_KNOWN = _HEALTHY | {"degraded", "down", "unknown", "disabled"}
# Worst-last ordering when a status string and a last_ts disagree.
_PEER_SEVERITY = {"healthy": 0, "disabled": 0, "unknown": 1,
                  "degraded": 2, "down": 3}
_JOB_STATES = {"pending", "leased", "done", "failed"}
# Heartbeat defaults from megacook.config OPTIONAL_DEFAULTS.
_HB_DEFAULTS = {"interval_seconds": 15.0, "miss_threshold": 3.0,
                "down_threshold": 6.0, "max_skew_seconds": 60.0}


class BinPackingError(ValueError):
    """Input the planner refuses; the CLI answers exit 2."""


def _fail(message):
    raise BinPackingError(message)


def _number(value, field, cap):
    """A finite, non-negative, non-bool figure as Decimal, or fail closed.

    Strings are never coerced and bools never count as 1/0: both are how a
    corrupt queue row would otherwise silently resize a placement.  Decimal
    via ``str`` keeps 0.1 + 0.2 style demand sums exact against capacity.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a finite number >= 0, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        _fail(f"{field} must be a finite number >= 0, got {value!r}")
    if isinstance(value, int) and not -10 ** 18 <= value <= 10 ** 18:
        _fail(f"{field} must be between 0 and {cap}, got a huge integer")
    number = Decimal(str(value))
    if number < 0 or number > cap:
        _fail(f"{field} must be between 0 and {cap}, got {value!r}")
    return number


def _out(number):
    """Decimal -> int when integral, else a rounded float, for JSON."""
    if number is None:
        return None
    if number == number.to_integral_value():
        return int(number)
    return round(float(number), 6)


def _ratio(numerator, denominator):
    if not denominator:
        return 0.0
    return round(float(numerator / denominator), 6)


def _id(value, field):
    if not isinstance(value, str) or not _ID_RE.fullmatch(value) \
            or ".." in value:
        _fail(f"{field} must be 1-{MAX_ID_CHARS} chars of letters, digits, "
              f"'.', '_' or '-', got {value!r}")
    return value


def _flag(entry, names, field):
    """Boolean flag from any of ``names``; present-but-not-bool fails."""
    values = []
    for name in names:
        if name in entry and entry[name] is not None:
            if not isinstance(entry[name], bool):
                _fail(f"{field}.{name} must be true or false, "
                      f"got {entry[name]!r}")
            values.append(entry[name])
    return values


def _collect(candidates, field):
    """One agreed figure from several source shapes, or None if unknown.

    ``candidates`` holds raw values (None = that source does not say).
    Sources that disagree are corrupt input, not a choice to guess at.
    """
    present = [value for value in candidates if value is not None]
    if not present:
        return None
    cap = _DIM_CAPS[field.rsplit(".", 1)[-1]] \
        if field.rsplit(".", 1)[-1] in _DIM_CAPS else _MAX_MB
    numbers = [_number(value, field, cap) for value in present]
    if any(number != numbers[0] for number in numbers[1:]):
        _fail(f"{field} is given conflicting values {present!r}")
    return numbers[0]


def _nested(entry, key):
    value = entry.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(f"{key} must be an object, got {value!r}")
    return value


def _node_capacity(entry, label):
    """Capacity per dimension from flat, ``capacity``, or resources facts."""
    capacity = _nested(entry, "capacity")
    resources = _nested(entry, "resources") or entry
    cpu_obj = resources.get("cpu") if isinstance(resources.get("cpu"), dict) else {}
    mem_obj = resources.get("memory") if isinstance(resources.get("memory"), dict) else {}
    gpu_obj = resources.get("gpu") if isinstance(resources.get("gpu"), dict) else {}
    flat_cpu = entry.get("cpu") if not isinstance(entry.get("cpu"), dict) else None
    # resources facts: logical threads are the schedulable figure and
    # effective (cgroup-capped) RAM is the usable one; physical/total are
    # only fallbacks when the preferred figure is absent, not conflicts.
    facts_cpu = cpu_obj.get("logical")
    if facts_cpu is None:
        facts_cpu = cpu_obj.get("physical")
    facts_ram = mem_obj.get("effective_total_mb")
    if facts_ram is None:
        facts_ram = mem_obj.get("total_mb")
    return {
        "cpu": _collect([flat_cpu, entry.get("cpu_cores"), entry.get("logical"),
                         capacity.get("cpu"), capacity.get("cpu_cores"),
                         resources.get("cpu")
                         if not isinstance(resources.get("cpu"), dict) else None,
                         facts_cpu],
                        f"{label}.cpu"),
        "ram_mb": _collect([entry.get("ram_mb"), entry.get("memory_mb"),
                            capacity.get("ram_mb"), capacity.get("memory_mb"),
                            resources.get("ram_mb"), resources.get("memory_mb"),
                            facts_ram],
                           f"{label}.ram_mb"),
        "vram_mb": _collect([entry.get("vram_mb"), capacity.get("vram_mb"),
                             resources.get("vram_mb"),
                             gpu_obj.get("vram_mb")],
                            f"{label}.vram_mb"),
    }


def _job_demand(entry, label):
    """Demand per dimension from flat, ``demand``, or ``meta`` fields."""
    demand = _nested(entry, "demand") or _nested(entry, "demands") \
        or _nested(entry, "resources")
    meta = _nested(entry, "meta")
    meta_demand = _nested(meta, "demand") if meta else {}
    sources = (entry, demand, meta, meta_demand)
    result = {}
    for dim in DIMENSIONS:
        aliases = (dim, "cpu_cores") if dim == "cpu" else \
            (dim, "memory_mb") if dim == "ram_mb" else (dim,)
        result[dim] = _collect(
            [source.get(alias) for source in sources for alias in aliases
             if not isinstance(source.get(alias), dict)],
            f"{label}.{dim}")
    return result


def _expiry_ts(entry, label):
    """Lease expiry as epoch seconds from ``lease_until_ts``/ISO string."""
    lease = _nested(entry, "lease")
    raw_ts = entry.get("lease_until_ts", lease.get("lease_until_ts"))
    raw_iso = entry.get("lease_until", lease.get("lease_until"))
    parsed = []
    if raw_ts is not None:
        if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) \
                or (isinstance(raw_ts, float) and not math.isfinite(raw_ts)):
            _fail(f"{label}.lease_until_ts must be a finite number, "
                  f"got {raw_ts!r}")
        parsed.append(float(raw_ts))
    if raw_iso is not None:
        if not isinstance(raw_iso, str) or len(raw_iso) > 64:
            _fail(f"{label}.lease_until must be an ISO-8601 string, "
                  f"got {raw_iso!r}")
        text = raw_iso[:-1] + "+00:00" if raw_iso.endswith("Z") else raw_iso
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            _fail(f"{label}.lease_until is not ISO-8601: {raw_iso!r}")
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        parsed.append(moment.timestamp())
    if len(parsed) == 2 and abs(parsed[0] - parsed[1]) > 1.0:
        _fail(f"{label} lease expiry is given conflicting values")
    return parsed[0] if parsed else None


def _peer_status(raw, label):
    if raw is None:
        return None
    if not isinstance(raw, str):
        _fail(f"{label} peer status must be a string, got {raw!r}")
    status = raw.strip().lower()
    if status in _HEALTHY:
        return "healthy"
    return status  # known-bad or unrecognised; both exclude a remote node


class _Planner:
    def __init__(self, payload, now):
        if not isinstance(payload, dict):
            _fail("input must be a JSON object with 'nodes' and 'jobs'")
        unknown = sorted(set(payload) - _TOP_KEYS)
        if unknown:
            _fail(f"unknown top-level keys: {', '.join(unknown)}")
        self.payload = payload
        self.now = now
        self.now_used = now is not None
        self.warnings = []
        self.nodes = []          # every node, input order
        self.node_by_id = {}
        self.jobs = []           # every job, input order
        self.job_by_id = {}
        self.pinned = []         # live leases, demand counted
        self.excluded_jobs = []

    def _effective_now(self):
        if self.now is None:
            self.now = time.time()
            self.now_used = True
        return self.now

    # ------------------------------------------------------------ parsing
    def parse_nodes(self, peers):
        raw_nodes = self.payload.get("nodes")
        if not isinstance(raw_nodes, list):
            _fail("'nodes' must be a list")
        if len(raw_nodes) > MAX_NODES:
            _fail(f"'nodes' has {len(raw_nodes)} entries, cap is {MAX_NODES}")
        for index, entry in enumerate(raw_nodes):
            if not isinstance(entry, dict):
                _fail(f"nodes[{index}] must be an object")
            node_id = _id(entry.get("id", entry.get("node_id",
                                                     entry.get("node",
                                                               entry.get("name")))),
                          f"nodes[{index}].id")
            if node_id in self.node_by_id:
                _fail(f"duplicate node id {node_id!r}")
            local_values = _flag(entry, ("local", "is_local"),
                                 f"node {node_id}")
            if len(set(local_values)) > 1:
                # Ambiguous locality must not grant private work: fail.
                _fail(f"node {node_id} gives conflicting local flags")
            heartbeat = _nested(entry, "heartbeat")
            peer = peers.get(node_id, {})
            statuses = [status for status in (
                _peer_status(entry.get("peer_status"), f"node {node_id}"),
                _peer_status(entry.get("heartbeat_status"), f"node {node_id}"),
                _peer_status(entry.get("status")
                             if isinstance(entry.get("status"), str) else None,
                             f"node {node_id}"),
                _peer_status(heartbeat.get("status"), f"node {node_id}"),
                _peer_status(peer.get("status"), f"node {node_id}"),
            ) if status is not None]
            last_ts = None
            for source in (entry, heartbeat, peer):
                for key in ("last_ts", "peer_ts", "ts"):
                    if source.get(key) is not None:
                        value = source[key]
                        if isinstance(value, bool) \
                                or not isinstance(value, (int, float)) \
                                or (isinstance(value, float)
                                    and not math.isfinite(value)):
                            _fail(f"node {node_id}.{key} must be a finite "
                                  f"number, got {value!r}")
                        last_ts = float(value) if last_ts is None \
                            else max(last_ts, float(value))
            if last_ts is not None:
                thresholds = self._heartbeat_thresholds()
                now = self._effective_now()
                if last_ts > now + thresholds["max_skew_seconds"]:
                    # A future timestamp would pin the peer healthy until
                    # wall time catches up; heartbeat.decode_message
                    # rejects it on skew, so do the same here.
                    statuses.append("unknown")
                else:
                    statuses.append(classify_peer(
                        last_ts, now,
                        thresholds["interval_seconds"],
                        thresholds["miss_threshold"],
                        thresholds["down_threshold"]))
            peer_status = None
            if statuses:
                unrecognised = [s for s in statuses if s not in _PEER_KNOWN]
                if unrecognised:
                    peer_status = f"unrecognised:{unrecognised[0]}"
                else:
                    peer_status = max(statuses,
                                      key=lambda s: _PEER_SEVERITY[s])
            capacity = _node_capacity(entry, f"node {node_id}")
            reasons = [f"unknown_capacity:{dim}" for dim in DIMENSIONS
                       if capacity[dim] is None]
            local = bool(local_values and local_values[0])
            if peer_status is not None and peer_status not in ("healthy",
                                                               "disabled"):
                if local:
                    self.warnings.append(
                        f"node {node_id} is local; peer status "
                        f"{peer_status} ignored for eligibility")
                else:
                    reasons.append(f"peer_{peer_status}")
            node = {"id": node_id, "index": index, "local": local,
                    "peer_status": peer_status, "capacity": capacity,
                    "reasons": reasons, "eligible": not reasons,
                    "pinned_used": {dim: Decimal(0) for dim in DIMENSIONS}}
            self.nodes.append(node)
            self.node_by_id[node_id] = node
        for peer_id in peers:
            if peer_id not in self.node_by_id:
                self.warnings.append(
                    f"peer entry for unknown node {peer_id} ignored")

    def _heartbeat_thresholds(self):
        raw = _nested(self.payload, "heartbeat")
        thresholds = {}
        for key, default in _HB_DEFAULTS.items():
            value = raw.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or (isinstance(value, float)
                        and not math.isfinite(value)) or value < 0 \
                    or (key == "interval_seconds" and value == 0):
                _fail(f"heartbeat.{key} must be a finite number "
                      f"{'> 0' if key == 'interval_seconds' else '>= 0'}, "
                      f"got {value!r}")
            thresholds[key] = float(value)
        return thresholds

    def parse_peers(self):
        raw = self.payload.get("peers")
        peers = {}
        if raw is None:
            return peers
        entries = []
        if isinstance(raw, dict):
            entries = [dict(value, id=key) if isinstance(value, dict)
                       else {"id": key, "status": value}
                       for key, value in raw.items()]
        elif isinstance(raw, list):
            entries = raw
        else:
            _fail("'peers' must be a list or an object keyed by node id")
        if len(entries) > MAX_PEERS:
            _fail(f"'peers' has {len(entries)} entries, cap is {MAX_PEERS}")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                _fail(f"peers[{index}] must be an object")
            peer_id = _id(entry.get("id", entry.get("node_id",
                                                    entry.get("node"))),
                          f"peers[{index}].id")
            if peer_id in peers:
                _fail(f"duplicate peer entry for node {peer_id!r}")
            peers[peer_id] = entry
        return peers

    def parse_jobs(self):
        raw_jobs = self.payload.get("jobs")
        if not isinstance(raw_jobs, list):
            _fail("'jobs' must be a list")
        if len(raw_jobs) > MAX_JOBS:
            _fail(f"'jobs' has {len(raw_jobs)} entries, cap is {MAX_JOBS}")
        for index, entry in enumerate(raw_jobs):
            if not isinstance(entry, dict):
                _fail(f"jobs[{index}] must be an object")
            job_id = _id(entry.get("id", entry.get("job_id")),
                         f"jobs[{index}].id")
            if job_id in self.job_by_id:
                _fail(f"duplicate job id {job_id!r}")
            state = entry.get("state", entry.get("status", "pending"))
            if "state" in entry and "status" in entry \
                    and entry["state"] != entry["status"]:
                _fail(f"job {job_id} gives conflicting state/status")
            if not isinstance(state, str) or state not in _JOB_STATES:
                _fail(f"job {job_id}.state must be one of "
                      f"{sorted(_JOB_STATES)}, got {state!r}")
            meta = _nested(entry, "meta")
            private_values = _flag(entry, ("private", "local_only"),
                                   f"job {job_id}") \
                + _flag(meta, ("private", "local_only"), f"job {job_id}.meta")
            lease = _nested(entry, "lease")
            lease_node = entry.get("lease_node", lease.get("node",
                                                           entry.get("node")))
            if lease_node is not None:
                lease_node = _id(lease_node, f"job {job_id}.lease_node")
            job = {"id": job_id, "index": index, "state": state,
                   "private": any(private_values),
                   "demand": _job_demand(entry, f"job {job_id}"),
                   "lease_node": lease_node,
                   "lease_until_ts": _expiry_ts(entry, f"job {job_id}"),
                   "entry": entry}
            self.jobs.append(job)
            self.job_by_id[job_id] = job

    def parse_leases(self):
        """Top-level lease rows (remote_queue ``active``) merged into jobs."""
        rows = []
        for key in ("leases", "active"):
            raw = self.payload.get(key)
            if raw is None:
                continue
            if not isinstance(raw, list):
                _fail(f"'{key}' must be a list")
            rows.extend(raw)
        if len(rows) > MAX_LEASES:
            _fail(f"lease rows exceed cap of {MAX_LEASES}")
        seen = {}
        for index, entry in enumerate(rows):
            if not isinstance(entry, dict):
                _fail(f"leases[{index}] must be an object")
            job_id = _id(entry.get("job_id", entry.get("id")),
                         f"leases[{index}].job_id")
            node_id = entry.get("node", entry.get("node_id",
                                                   entry.get("lease_node")))
            if node_id is not None:
                node_id = _id(node_id, f"leases[{index}].node")
            expiry = _expiry_ts(entry, f"lease {job_id}")
            if job_id in seen:
                prior_node, prior_expiry = seen[job_id]
                if prior_node != node_id or prior_expiry != expiry:
                    _fail(f"conflicting lease rows for job {job_id!r}")
                continue
            seen[job_id] = (node_id, expiry)
            job = self.job_by_id.get(job_id)
            if job is None:
                # A lease for a job we were not told about: synthesise the
                # job from the lease row so its demand still pins capacity.
                meta = _nested(entry, "meta")
                private_values = _flag(entry, ("private", "local_only"),
                                       f"lease {job_id}") \
                    + _flag(meta, ("private", "local_only"),
                            f"lease {job_id}.meta")
                job = {"id": job_id, "index": len(self.jobs),
                       "state": "leased", "private": any(private_values),
                       "demand": _job_demand(entry, f"lease {job_id}"),
                       "lease_node": node_id, "lease_until_ts": expiry,
                       "entry": entry}
                self.jobs.append(job)
                self.job_by_id[job_id] = job
                continue
            if job["state"] in ("done", "failed"):
                self.warnings.append(
                    f"lease row for {job['state']} job {job_id} ignored")
                continue
            if job["lease_node"] is not None and node_id is not None \
                    and job["lease_node"] != node_id:
                _fail(f"job {job_id} lease node conflicts with lease row")
            if job["lease_until_ts"] is not None and expiry is not None \
                    and abs(job["lease_until_ts"] - expiry) > 1.0:
                _fail(f"job {job_id} lease expiry conflicts with lease row")
            job["lease_node"] = job["lease_node"] or node_id
            if job["lease_until_ts"] is None:
                job["lease_until_ts"] = expiry
            if job["state"] == "pending":
                job["state"] = "leased"
                self.warnings.append(
                    f"job {job_id} is pending but has a lease row; "
                    f"treated as pinned")

    # ---------------------------------------------------------- classify
    def classify_jobs(self):
        """Split jobs into pinned (live lease), placeable, and excluded."""
        placeable = []
        for job in self.jobs:
            unknown = [dim for dim in DIMENSIONS if job["demand"][dim] is None]
            if job["state"] in ("done", "failed"):
                self.excluded_jobs.append(
                    {"id": job["id"], "reasons": [f"state_{job['state']}"]})
                continue
            if job["state"] == "leased":
                expiry = job["lease_until_ts"]
                if expiry is not None and expiry <= self._effective_now():
                    job["state"] = "pending"
                    self.warnings.append(
                        f"job {job['id']} lease expired; requeued as pending")
                else:
                    self._pin(job, unknown)
                    continue
            if unknown:
                self.excluded_jobs.append(
                    {"id": job["id"],
                     "reasons": [f"unknown_demand:{dim}" for dim in unknown]})
                continue
            placeable.append(job)
        return placeable

    def _pin(self, job, unknown):
        node = self.node_by_id.get(job["lease_node"]) \
            if job["lease_node"] else None
        flags = []
        if job["lease_until_ts"] is None:
            flags.append("lease_expiry_unknown_assumed_live")
        if unknown:
            flags.append("unknown_demand:" + ",".join(unknown))
            self.warnings.append(
                f"pinned job {job['id']} has unknown demand "
                f"({', '.join(unknown)}); its capacity use is uncounted")
        if node is None:
            flags.append("pinned_unknown_node")
            self.warnings.append(
                f"pinned job {job['id']} names unknown node "
                f"{job['lease_node']!r}; its capacity use is uncounted")
        elif not node["eligible"]:
            flags.append("pinned_on_excluded_node")
        if job["private"] and node is not None and not node["local"]:
            flags.append("privacy_violation_pinned_on_remote_node")
            self.warnings.append(
                f"private job {job['id']} is pinned on remote node "
                f"{node['id']}; not moved, but flagged")
        counted = node is not None and not unknown
        if counted:
            for dim in DIMENSIONS:
                node["pinned_used"][dim] += job["demand"][dim]
        self.pinned.append({
            "job_id": job["id"],
            "node_id": job["lease_node"],
            "private": job["private"],
            "demand": {dim: _out(job["demand"][dim]) for dim in DIMENSIONS},
            "lease_until_ts": job["lease_until_ts"],
            "counted_against_capacity": counted,
            "flags": flags,
        })

    # ------------------------------------------------------------- pack
    def _order(self, placeable, eligible):
        """Decreasing dominant share, then total share, then id."""
        max_capacity = {}
        for dim in DIMENSIONS:
            capacities = [node["capacity"][dim] for node in eligible]
            max_capacity[dim] = max(capacities) if capacities else Decimal(0)

        def shares(job):
            values = []
            for dim in DIMENSIONS:
                demand = job["demand"][dim]
                ceiling = max_capacity[dim]
                if ceiling > 0:
                    values.append(demand / ceiling)
                elif demand > 0:
                    values.append(Decimal("Infinity"))
                else:
                    values.append(Decimal(0))
            return values

        def key(job):
            values = shares(job)
            return (max(values), sum(values, Decimal(0)))

        # Stable sort by id first so equal shares order deterministically.
        ordered = sorted(placeable, key=lambda job: job["id"])
        ordered.sort(key=key, reverse=True)
        return ordered

    def _run_strategy(self, name, ordered, eligible):
        free = {node["id"]: {dim: node["capacity"][dim]
                              - node["pinned_used"][dim]
                              for dim in DIMENSIONS}
                for node in eligible}
        placed_used = {node["id"]: {dim: Decimal(0) for dim in DIMENSIONS}
                       for node in eligible}
        placements = []
        unplaceable = []
        for job in ordered:
            candidates = [node for node in eligible
                          if not job["private"] or node["local"]]
            fitting = [node for node in candidates
                       if all(job["demand"][dim] <= free[node["id"]][dim]
                              for dim in DIMENSIONS)]
            if not fitting:
                unplaceable.append(self._unplaceable(job, candidates, free))
                continue
            if name == "first_fit_decreasing":
                chosen = fitting[0]
            else:
                def leftover_score(node):
                    score = Decimal(0)
                    for dim in DIMENSIONS:
                        capacity = node["capacity"][dim]
                        if capacity > 0:
                            score += (free[node["id"]][dim]
                                      - job["demand"][dim]) / capacity
                    return (score, node["index"])
                chosen = min(fitting, key=leftover_score)
            for dim in DIMENSIONS:
                free[chosen["id"]][dim] -= job["demand"][dim]
                placed_used[chosen["id"]][dim] += job["demand"][dim]
            placements.append({
                "job_id": job["id"], "node_id": chosen["id"],
                "private": job["private"],
                "demand": {dim: _out(job["demand"][dim])
                           for dim in DIMENSIONS},
            })
        return self._strategy_report(name, eligible, free, placed_used,
                                     placements, unplaceable)

    def _unplaceable(self, job, candidates, free):
        demand = job["demand"]
        base = {"job_id": job["id"], "private": job["private"],
                "demand": {dim: _out(demand[dim]) for dim in DIMENSIONS}}
        if not candidates:
            if job["private"]:
                return {**base, "binding_dimension": "local",
                        "reason": "no_local_node",
                        "closest_node": None, "shortfall": None}
            dominant = max(DIMENSIONS, key=lambda dim: demand[dim])
            return {**base, "binding_dimension": dominant,
                    "reason": "no_eligible_node",
                    "closest_node": None, "shortfall": None}

        def shortfalls(node):
            return {dim: max(Decimal(0), demand[dim] - free[node["id"]][dim])
                    for dim in DIMENSIONS}

        def closeness(node):
            gaps = shortfalls(node)
            relative = []
            for dim in DIMENSIONS:
                if demand[dim] > 0:
                    relative.append(gaps[dim] / demand[dim])
                elif gaps[dim] > 0:
                    relative.append(Decimal("Infinity"))
            return (max(relative) if relative else Decimal(0),
                    sum(relative, Decimal(0)), node["index"])

        closest = min(candidates, key=closeness)
        gaps = shortfalls(closest)
        binding = max(DIMENSIONS,
                      key=lambda dim: (gaps[dim] / demand[dim]
                                       if demand[dim] > 0 else Decimal(0),
                                       gaps[dim]))
        exceeds = all(demand[binding] > node["capacity"][binding]
                      for node in candidates)
        return {
            **base,
            "binding_dimension": binding,
            "reason": "exceeds_every_node_capacity" if exceeds
                      else "fragmented_or_full",
            "closest_node": closest["id"],
            "free_on_closest": {dim: _out(free[closest["id"]][dim])
                                for dim in DIMENSIONS},
            "shortfall": _out(gaps[binding]),
            "max_free_any_node": {
                dim: _out(max(free[node["id"]][dim] for node in candidates))
                for dim in DIMENSIONS},
        }

    def _strategy_report(self, name, eligible, free, placed_used,
                         placements, unplaceable):
        node_reports = []
        for node in eligible:
            used = {dim: node["pinned_used"][dim] + placed_used[node["id"]][dim]
                    for dim in DIMENSIONS}
            node_reports.append({
                "id": node["id"], "local": node["local"],
                "capacity": {dim: _out(node["capacity"][dim])
                             for dim in DIMENSIONS},
                "pinned_used": {dim: _out(node["pinned_used"][dim])
                                for dim in DIMENSIONS},
                "placed_used": {dim: _out(placed_used[node["id"]][dim])
                                for dim in DIMENSIONS},
                "used": {dim: _out(used[dim]) for dim in DIMENSIONS},
                "free": {dim: _out(free[node["id"]][dim])
                         for dim in DIMENSIONS},
                "utilization": {dim: _ratio(used[dim], node["capacity"][dim])
                                for dim in DIMENSIONS},
                "overcommitted": [dim for dim in DIMENSIONS
                                  if free[node["id"]][dim] < 0],
                "jobs": [row["job_id"] for row in placements
                         if row["node_id"] == node["id"]],
            })
        dimensions = {}
        for dim in DIMENSIONS:
            capacity = sum((node["capacity"][dim] for node in eligible),
                           Decimal(0))
            pinned = sum((node["pinned_used"][dim] for node in eligible),
                         Decimal(0))
            placed = sum((placed_used[node["id"]][dim] for node in eligible),
                         Decimal(0))
            free_total = capacity - pinned - placed
            largest_free = max((free[node["id"]][dim] for node in eligible),
                               default=Decimal(0))
            used_nodes = [node for node in eligible
                          if node["pinned_used"][dim] > 0
                          or placed_used[node["id"]][dim] > 0]
            waste_on_used = sum((max(Decimal(0), free[node["id"]][dim])
                                 for node in used_nodes), Decimal(0))
            # Fragmentation: share of free capacity stranded outside the
            # single largest free block.  0 = one clean block (or none).
            fragmentation = 0.0
            if free_total > 0 and largest_free > 0:
                fragmentation = round(
                    float(1 - largest_free / free_total), 6)
            dimensions[dim] = {
                "capacity": _out(capacity),
                "pinned_used": _out(pinned),
                "placed_used": _out(placed),
                "used": _out(pinned + placed),
                "free": _out(free_total),
                "waste": _out(max(Decimal(0), free_total)),
                "waste_ratio": _ratio(max(Decimal(0), free_total), capacity),
                "utilization": _ratio(pinned + placed, capacity),
                "largest_free_block": _out(max(Decimal(0), largest_free)),
                "fragmentation": fragmentation,
                "waste_on_used_nodes": _out(waste_on_used),
                "free_on_unused_nodes": _out(
                    max(Decimal(0), free_total) - waste_on_used),
            }
        return {
            "strategy": name,
            "placements": placements,
            "unplaceable": unplaceable,
            "placed_count": len(placements),
            "unplaced_count": len(unplaceable),
            "nodes_used": sum(1 for row in node_reports if row["jobs"]),
            "nodes": node_reports,
            "dimensions": dimensions,
            "total_waste_ratio": round(
                sum(row["waste_ratio"] for row in dimensions.values()), 6),
            "mean_fragmentation": round(
                sum(row["fragmentation"] for row in dimensions.values())
                / len(DIMENSIONS), 6) if dimensions else 0.0,
        }

    # -------------------------------------------------------------- run
    def run(self):
        if "heartbeat" in self.payload:
            self._heartbeat_thresholds()  # validate even if unused
        peers = self.parse_peers()
        self.parse_nodes(peers)
        self.parse_jobs()
        self.parse_leases()
        placeable = self.classify_jobs()
        eligible = [node for node in self.nodes if node["eligible"]]
        for node in eligible:
            over = [dim for dim in DIMENSIONS
                    if node["pinned_used"][dim] > node["capacity"][dim]]
            if over:
                self.warnings.append(
                    f"node {node['id']} is overcommitted by pinned leases "
                    f"in {', '.join(over)}; it takes no new work there")
        ordered = self._order(placeable, eligible)
        strategies = {
            name: self._run_strategy(name, ordered, eligible)
            for name in ("first_fit_decreasing", "best_fit")
        }
        first = strategies["first_fit_decreasing"]
        best = strategies["best_fit"]

        def rank(report):
            # More placed, then less waste, then fewer nodes touched
            # (consolidation), then less fragmentation.
            return (report["placed_count"], -report["total_waste_ratio"],
                    -report["nodes_used"], -report["mean_fragmentation"])

        if rank(best) > rank(first):
            recommended, reason = "best_fit", (
                "best-fit places more jobs" if best["placed_count"]
                > first["placed_count"] else
                "equal placements; best-fit has lower waste/fragmentation")
        else:
            recommended, reason = "first_fit_decreasing", (
                "first-fit-decreasing places more jobs"
                if first["placed_count"] > best["placed_count"] else
                "tie or lower waste; first-fit-decreasing is the "
                "stable default")
        chosen = strategies[recommended]
        return {
            "ok": True,
            "advisory": True,
            "dimensions": list(DIMENSIONS),
            "now": self.now if self.now_used else None,
            "job_order": [job["id"] for job in ordered],
            "nodes": [{
                "id": node["id"], "local": node["local"],
                "peer_status": node["peer_status"],
                "eligible": node["eligible"],
                "reasons": node["reasons"],
                "capacity": {dim: _out(node["capacity"][dim])
                             for dim in DIMENSIONS},
                "pinned_used": {dim: _out(node["pinned_used"][dim])
                                for dim in DIMENSIONS},
            } for node in self.nodes],
            "excluded_nodes": [{"id": node["id"], "reasons": node["reasons"]}
                               for node in self.nodes if not node["eligible"]],
            "excluded_jobs": self.excluded_jobs,
            "pinned": self.pinned,
            "warnings": self.warnings,
            "strategies": strategies,
            "comparison": {
                "recommended": recommended,
                "reason": reason,
                "placed": {name: report["placed_count"]
                           for name, report in strategies.items()},
                "unplaced": {name: report["unplaced_count"]
                             for name, report in strategies.items()},
                "total_waste_ratio": {
                    name: report["total_waste_ratio"]
                    for name, report in strategies.items()},
                "mean_fragmentation": {
                    name: report["mean_fragmentation"]
                    for name, report in strategies.items()},
                "nodes_used": {name: report["nodes_used"]
                               for name, report in strategies.items()},
            },
            "placements": chosen["placements"],
            "unplaceable": chosen["unplaceable"],
            "summary": {
                "nodes": len(self.nodes),
                "eligible_nodes": len(eligible),
                "excluded_nodes": len(self.nodes) - len(eligible),
                "jobs": len(self.jobs),
                "pending": len(placeable),
                "pinned": len(self.pinned),
                "excluded_jobs": len(self.excluded_jobs),
                "placed": chosen["placed_count"],
                "unplaceable": chosen["unplaced_count"],
            },
        }


def pack(payload, now=None):
    """Placement plan for ``payload`` (see module docstring for the shape).

    ``now`` (epoch seconds) overrides any ``now`` in the payload; when
    neither is given, wall time is read only if a lease expiry or heartbeat
    timestamp actually needs judging, keeping pure capacity plans
    deterministic.
    """
    if now is None and isinstance(payload, dict):
        if payload.get("now") is not None \
                and payload.get("now_ts") is not None \
                and payload["now"] != payload["now_ts"]:
            _fail("'now' and 'now_ts' conflict")
        raw_now = payload.get("now", payload.get("now_ts"))
        if raw_now is not None:
            if isinstance(raw_now, bool) \
                    or not isinstance(raw_now, (int, float)) \
                    or (isinstance(raw_now, float)
                        and not math.isfinite(raw_now)):
                _fail(f"'now' must be a finite number, got {raw_now!r}")
            now = float(raw_now)
    elif now is not None:
        if isinstance(now, bool) or not isinstance(now, (int, float)) \
                or (isinstance(now, float) and not math.isfinite(now)):
            _fail(f"now must be a finite number, got {now!r}")
        now = float(now)
    return _Planner(payload, now).run()


# Descriptive alias for callers that think in plans, not packing.
plan_placement = pack


def _strict_loads(text):
    def reject_constant(value):
        raise BinPackingError(f"non-finite JSON constant {value} is refused")

    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise BinPackingError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(text, parse_constant=reject_constant,
                          object_pairs_hook=no_duplicates)
    except BinPackingError:
        raise
    except (ValueError, RecursionError) as exc:
        raise BinPackingError(f"invalid JSON: {exc}") from None


def _human(report):
    lines = [
        f"recommended: {report['comparison']['recommended']} "
        f"({report['comparison']['reason']})",
        f"placed {report['summary']['placed']}/"
        f"{report['summary']['pending']} pending, "
        f"pinned {report['summary']['pinned']}, "
        f"excluded nodes {report['summary']['excluded_nodes']}, "
        f"excluded jobs {report['summary']['excluded_jobs']}",
    ]
    for row in report["placements"]:
        lines.append(f"  {row['job_id']} -> {row['node_id']}")
    for row in report["unplaceable"]:
        lines.append(f"  {row['job_id']} unplaceable: {row['reason']} "
                     f"(binding: {row['binding_dimension']})")
    for warning in report["warnings"]:
        lines.append(f"  warning: {warning}")
    return "\n".join(lines) + "\n"


def main(argv=None, stdin=None, stdout=None, stderr=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.bin_packing_flow",
        description="Advisory multidimensional bin-packing placement plan "
                    "from one JSON object on stdin")
    parser.add_argument("--json", action="store_true",
                        help="print the full plan as JSON")
    args = parser.parse_args(argv)
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    try:
        stream = getattr(stdin, "buffer", stdin)
        raw = stream.read(MAX_INPUT_BYTES + 1)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if len(raw) > MAX_INPUT_BYTES:
            _fail(f"input exceeds {MAX_INPUT_BYTES} bytes")
        if not raw.strip():
            _fail("empty input: expected one JSON object on stdin")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            _fail("input is not valid UTF-8")
        report = pack(_strict_loads(text))
    except BinPackingError as exc:
        print(f"bin_packing_flow: {exc}", file=stderr)
        return 2
    try:
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True,
                             allow_nan=False), file=stdout)
        else:
            print(_human(report), end="", file=stdout)
        stdout.flush()
    except BrokenPipeError:
        return 0  # downstream closed (e.g. `| head`); not an input error
    return 0


if __name__ == "__main__":
    sys.exit(main())
