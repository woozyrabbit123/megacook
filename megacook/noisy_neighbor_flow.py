"""Noisy-neighbor detection and isolation planning (offline, pure).

Why: megacook co-locates many free workers on a few rigs.  Nothing today
notices when one tenant's worker hogs CPU/RAM/VRAM/IO/quota past its fair
share and slows the workers beside it, and nothing plans a remedy that is
safe for the job in flight.

This module is a *planner only*: it reads plain dicts shaped like the rest
of megacook and returns a JSON-serialisable plan.  It never throttles,
migrates, kills, claims a lease, calls a provider, touches the network or
disk, or spends anything.  Executing a recommendation still goes through
the existing queue leases, sendguard, kill switch and spend wall.

Input shapes (all composed from existing modules):

* ``nodes`` -- ``id``/``node`` plus capacity, either flat / under
  ``capacity`` (``cpu`` cores, ``ram_mb``, ``vram_mb``, ``io`` units/s,
  ``quota`` requests per window) or in :func:`megacook.resources.detect`
  shape (``cpu.logical``, ``memory.effective_total_mb``, ``gpu.vram_mb``;
  see :func:`node_from_detect`).  ``heartbeat_status`` is a
  :func:`megacook.heartbeat.classify_peer` verdict
  (``healthy``/``degraded``/``down``/``unknown``).  A resource whose
  capacity is absent or ``None`` is *unknown*, never zero.
* ``tenants`` -- ``id``/``tenant``, required ``weight`` (no default share),
  and trust: ``private is True`` or ``trust == "private"`` marks a private
  tenant; ``untrusted is True`` or ``trust == "untrusted"`` marks an
  untrusted one.  The two may not be combined.
* ``workers`` -- ``id``/``worker_id``, ``tenant``, ``node``, a ``usage``
  dict over the same resources (a missing resource is *unmeasured*, never
  zero), ``samples`` and ``window_seconds`` describing the evidence, an
  optional ``slowdown_ratio`` (observed latency / solo baseline, so 2.0 is
  twice as slow), an optional ``remote_queue`` lease record
  (``lease_id``/``node``/``worker_id``/``lease_until_ts``) with ``state``,
  and checkpoint proof: ``checkpointed is True`` or a ``checkpoint`` dict
  whose ``status`` is a ``worker_checkpoint`` active/resumable status.

Model:

* Fair share is per node and per resource: a tenant present on a node is
  entitled to ``weight / sum(weights present on that node)`` of the node's
  capacity.  Using more than that while the node is idle is *borrowing*,
  not noise -- a lone tenant can never be a noisy neighbor.
* A tenant is ``noisy`` only with evidence on all three legs: usage at
  least ``over_ratio`` x fair share on some resource, that resource under
  pressure (node utilisation at least ``pressure``), and a co-located
  victim (another tenant slowed by at least ``victim_slowdown``, or held
  under its own fair share on the pressured resource).  Thin evidence --
  fewer than ``min_samples`` samples, a window under
  ``min_window_seconds``, or unmeasured usage on the resource -- is
  ``inconclusive`` and never justifies action.
* Every co-located victim gets an interference score in [0, 1] blending
  the sources' excess over fair share, node pressure and the victim's own
  slowdown/starvation, with the suspected sources named.
* Recommendations, in escalating order: ``throttle`` a noisy tenant's
  workers to their per-worker fair share (moderate evidence);
  ``migrate`` a worker to a proven-fitting healthy node (severe evidence,
  checkpoint proof, trust separation, and headroom on every resource the
  target has -- so the worker's usage must be measured on all of them);
  ``isolate`` in place -- dedicated cgroup/namespace cap at fair share and
  no new co-location -- when migration cannot be proven safe.
* Live leases are never killed or disrupted: no recommendation ever
  terminates a worker, and a live-leased worker is migrated only with
  checkpoint proof, otherwise throttled/isolated in place.  An expired
  lease is not live, mirroring ``remote_queue.QueueStore._expire``.
* A private tenant co-located with an untrusted tenant is a placement
  violation regardless of usage (the placement itself is the evidence):
  the untrusted workers are moved away when that is provably safe, else
  isolated in place.  Migration targets are likewise checked so a plan
  never *creates* such a co-location.
* ``kill_switch_active=True`` reports detection but plans no action; the
  planner can never override the kill switch.
* Malformed input raises :class:`NoisyNeighborError`: unknown keys,
  duplicate ids, unknown tenant/node/state/trust/status, conflicting
  aliases, booleans where numbers belong, and NaN/Infinity anywhere.
  Nothing is coerced from strings.
"""
from __future__ import annotations

import math
from collections import defaultdict

MAX_NODES = 256
MAX_TENANTS = 1000
MAX_WORKERS = 10000
MAX_TEXT = 256
MAX_WEIGHT = 1e6
MAX_FIGURE = 1e12
MAX_SAMPLES = 10 ** 9
MAX_WINDOW = 366 * 24 * 3600.0

RESOURCES = ("cpu", "ram_mb", "vram_mb", "io", "quota")
TRUSTS = ("public", "private", "untrusted")
HEARTBEAT_STATUSES = ("healthy", "degraded", "down", "unknown")
JOB_STATES = ("pending", "leased", "done", "failed")  # remote_queue.JOB_STATES
# worker_checkpoint statuses that prove resumable state exists.
CHECKPOINT_STATUSES = ("claimed", "running", "resumable",
                       "done", "failed")
_MIGRATABLE_CHECKPOINTS = ("claimed", "running", "resumable")

DEFAULT_POLICY = {
    "min_samples": 30,
    "min_window_seconds": 300.0,
    "over_ratio": 1.5,
    "severe_ratio": 2.5,
    "pressure": 0.85,
    "victim_slowdown": 1.25,
    "target_ceiling": 0.85,
}
_POLICY_RANGES = {
    "min_samples": (1, MAX_SAMPLES),
    "min_window_seconds": (0.0, MAX_WINDOW),
    "over_ratio": (1.0, 100.0),
    "severe_ratio": (1.0, 1000.0),
    "pressure": (0.0, 1.0),
    "victim_slowdown": (1.0, 100.0),
    "target_ceiling": (0.0, 1.0),
}

_NODE_KEYS = frozenset({"id", "node", "node_id", "capacity", "cpu", "memory",
                        "gpu", "ram_mb", "vram_mb", "io", "quota",
                        "heartbeat_status", "local"})
_TENANT_KEYS = frozenset({"id", "tenant", "weight", "private", "untrusted",
                          "trust"})
_WORKER_KEYS = frozenset({"id", "worker_id", "tenant", "node", "job_id",
                          "usage", "samples", "window_seconds",
                          "slowdown_ratio", "state", "lease",
                          "checkpointed", "checkpoint"})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts",
                         "lease_until", "heartbeats"})
_CHECKPOINT_KEYS = frozenset({"status", "job_id", "updated_at",
                              "heartbeat_at", "session_id"})


class NoisyNeighborError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise NoisyNeighborError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip() \
            or any(ord(c) < 0x20 or 0xD800 <= ord(c) <= 0xDFFF
                   for c in value):
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _fail(f"{field} must be finite")
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min
                           else value < minimum):
        _fail(f"{field} is out of range")
    return value


def _count(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        _fail(f"{field} must be an integer in [0, {maximum}]")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _round(value):
    return None if value is None else round(float(value), 6)


def _parse_policy(policy):
    if policy is None:
        return dict(DEFAULT_POLICY)
    if not isinstance(policy, dict):
        _fail("policy must be a dict")
    unknown = set(policy) - set(DEFAULT_POLICY)
    if unknown:
        _fail(f"policy has unknown keys: {sorted(map(str, unknown))}")
    merged = dict(DEFAULT_POLICY)
    for key, value in policy.items():
        lo, hi = _POLICY_RANGES[key]
        if key == "min_samples":
            if isinstance(value, bool) or not isinstance(value, int) \
                    or not lo <= value <= hi:
                _fail(f"policy min_samples must be an integer in [{lo}, {hi}]")
            merged[key] = value
        else:
            merged[key] = _number(value, f"policy {key}",
                                  minimum=lo, maximum=hi,
                                  exclusive_min=key in ("pressure",
                                                        "target_ceiling"))
    if merged["severe_ratio"] < merged["over_ratio"]:
        _fail("policy severe_ratio must be >= over_ratio")
    return merged


def _capacity_value(raw, field):
    """A capacity figure, or None when unknown (absent/None is not zero)."""
    if raw is None:
        return None
    value = _number(raw, field, minimum=0.0, maximum=MAX_FIGURE)
    if 0 < value < 1e-6:
        _fail(f"{field} is implausibly small (ratios would overflow)")
    return value


def _parse_nodes(rows):
    nodes = {}
    for row in _rows(rows, "nodes", MAX_NODES):
        _check_keys(row, _NODE_KEYS, "node")
        aliases = {row[k] for k in ("id", "node", "node_id") if k in row}
        if len(aliases) > 1:
            _fail("node has conflicting id/node/node_id")
        nid = _text(next(iter(aliases), None), "node id")
        if nid in nodes:
            _fail(f"duplicate node {nid!r}")
        capacity = {resource: None for resource in RESOURCES}

        def offer(resource, raw, field):
            value = _capacity_value(raw, field)
            if value is None:
                return
            if capacity[resource] is not None and capacity[resource] != value:
                _fail(f"node {nid}: conflicting {resource} capacity")
            capacity[resource] = value

        if "capacity" in row:
            cap = row["capacity"]
            if not isinstance(cap, dict) or set(cap) - set(RESOURCES):
                _fail(f"node {nid}: capacity must be a dict over {RESOURCES}")
            for resource in RESOURCES:
                if resource in cap:
                    offer(resource, cap[resource], f"node {nid} capacity {resource}")
        # resources.detect shape.
        if "cpu" in row:
            cpu = row["cpu"]
            if isinstance(cpu, dict):
                if set(cpu) - {"logical", "physical", "model"}:
                    _fail(f"node {nid}: unknown cpu keys")
                if cpu.get("physical") is not None:
                    _count(cpu["physical"], f"node {nid} cpu.physical",
                           1 << 20)
                if cpu.get("model") is not None:
                    _text(cpu["model"], f"node {nid} cpu.model")
                offer("cpu", cpu.get("logical"), f"node {nid} cpu.logical")
            else:
                offer("cpu", cpu, f"node {nid} cpu")
        if "memory" in row:
            memory = row["memory"]
            if not isinstance(memory, dict) or set(memory) - {
                    "total_mb", "available_mb", "swap_total_mb",
                    "swap_free_mb", "cgroup_limit_mb", "effective_total_mb"}:
                _fail(f"node {nid}: unknown memory keys")
            for key, value in memory.items():
                _capacity_value(value, f"node {nid} memory.{key}")
            offer("ram_mb",
                  memory.get("effective_total_mb", memory.get("total_mb")),
                  f"node {nid} memory")
        if "gpu" in row:
            gpu = row["gpu"]
            if not isinstance(gpu, dict) or set(gpu) - {
                    "vendor", "name", "count", "vram_mb", "vram_source",
                    "devices"}:
                _fail(f"node {nid}: unknown gpu keys")
            if "count" in gpu:
                _count(gpu["count"], f"node {nid} gpu.count", 64)
            for field in ("vendor", "name", "vram_source"):
                if gpu.get(field) is not None:
                    _text(gpu[field], f"node {nid} gpu.{field}")
            if "devices" in gpu and (not isinstance(gpu["devices"], list)
                                     or len(gpu["devices"]) > 64):
                _fail(f"node {nid}: gpu.devices must be a list of <= 64")
            offer("vram_mb", gpu.get("vram_mb"), f"node {nid} gpu.vram_mb")
        for resource in ("ram_mb", "vram_mb", "io", "quota"):
            if resource in row:
                offer(resource, row[resource], f"node {nid} {resource}")
        status = row.get("heartbeat_status", "unknown")
        if status not in HEARTBEAT_STATUSES:
            _fail(f"node {nid}: unknown heartbeat_status {status!r}")
        local = row.get("local", False)
        if not isinstance(local, bool):
            _fail(f"node {nid}: local must be a boolean")
        nodes[nid] = {"id": nid, "capacity": capacity,
                      "heartbeat_status": status, "local": local}
    return nodes


def node_from_detect(node_id, facts, *, io=None, quota=None,
                     heartbeat_status="unknown"):
    """Adapt a ``resources.detect`` facts dict to a planner node row.

    ``io``/``quota`` are not probed by ``detect``; pass them only when the
    caller measured them, otherwise they stay unknown (never assumed).
    """
    _text(node_id, "node id")
    if not isinstance(facts, dict) or set(facts) - {
            "platform", "arch", "flavor", "init", "container", "wsl",
            "cpu", "memory", "gpu", "keys"}:
        _fail("facts must be a resources.detect row")
    row = {"id": node_id, "heartbeat_status": heartbeat_status}
    for key in ("cpu", "memory", "gpu"):
        if key in facts:
            row[key] = facts[key]
    if io is not None:
        row["io"] = _number(io, "io", minimum=0.0, maximum=MAX_FIGURE)
    if quota is not None:
        row["quota"] = _number(quota, "quota", minimum=0.0,
                               maximum=MAX_FIGURE)
    _parse_nodes([row])  # validate now, fail at the adapter boundary
    return row


def _parse_tenants(rows):
    tenants = {}
    for row in _rows(rows, "tenants", MAX_TENANTS):
        _check_keys(row, _TENANT_KEYS, "tenant")
        if "id" in row and "tenant" in row and row["id"] != row["tenant"]:
            _fail("tenant has conflicting id/tenant")
        tid = _text(row.get("id", row.get("tenant")), "tenant id")
        if tid in tenants:
            _fail(f"duplicate tenant {tid!r}")
        if "weight" not in row:
            _fail(f"tenant {tid}: weight is required (no default share)")
        trust = row.get("trust", "public")
        if trust not in TRUSTS:
            _fail(f"tenant {tid}: unknown trust {trust!r}")
        for flag in ("private", "untrusted"):
            if flag in row and not isinstance(row[flag], bool):
                _fail(f"tenant {tid}: {flag} must be a boolean")
        private = row.get("private", False) or trust == "private"
        untrusted = row.get("untrusted", False) or trust == "untrusted"
        if private and untrusted:
            _fail(f"tenant {tid}: private and untrusted conflict")
        if "trust" in row and ((row.get("private") and trust != "private")
                               or (row.get("untrusted")
                                   and trust != "untrusted")):
            _fail(f"tenant {tid}: conflicting trust/flags")
        tenants[tid] = {
            "id": tid,
            "weight": _number(row["weight"], f"tenant {tid} weight",
                              minimum=1e-6, maximum=MAX_WEIGHT),
            "private": private, "untrusted": untrusted,
        }
    return tenants


def _parse_workers(rows, tenants, nodes, now):
    workers, seen, seen_leases, seen_jobs = [], set(), set(), set()
    for row in _rows(rows, "workers", MAX_WORKERS):
        _check_keys(row, _WORKER_KEYS, "worker")
        if "id" in row and "worker_id" in row \
                and row["id"] != row["worker_id"]:
            _fail("worker has conflicting id/worker_id")
        wid = _text(row.get("id", row.get("worker_id")), "worker id")
        if wid in seen:
            _fail(f"duplicate worker {wid!r}")
        seen.add(wid)
        tenant = _text(row.get("tenant"), f"worker {wid} tenant")
        if tenant not in tenants:
            _fail(f"worker {wid}: unknown tenant {tenant!r} (no default weight)")
        node = _text(row.get("node"), f"worker {wid} node")
        if node not in nodes:
            _fail(f"worker {wid}: unknown node {node!r}")
        if "job_id" in row:
            job_id = _text(row["job_id"], f"worker {wid} job_id")
            if job_id in seen_jobs:
                _fail(f"duplicate job {job_id!r} (usage would double-count)")
            seen_jobs.add(job_id)
        usage_raw = row.get("usage")
        if not isinstance(usage_raw, dict) or set(usage_raw) - set(RESOURCES):
            _fail(f"worker {wid}: usage must be a dict over {RESOURCES}")
        usage = {}
        for resource in RESOURCES:
            if resource in usage_raw:
                usage[resource] = _number(
                    usage_raw[resource], f"worker {wid} usage {resource}",
                    minimum=0.0, maximum=MAX_FIGURE)
        if "samples" not in row or "window_seconds" not in row:
            _fail(f"worker {wid}: samples and window_seconds are required "
                  "(evidence is never assumed)")
        samples = _count(row["samples"], f"worker {wid} samples", MAX_SAMPLES)
        window = _number(row["window_seconds"],
                         f"worker {wid} window_seconds",
                         minimum=0.0, maximum=MAX_WINDOW)
        slowdown = None
        if "slowdown_ratio" in row:
            slowdown = _number(row["slowdown_ratio"],
                               f"worker {wid} slowdown_ratio",
                               minimum=0.0, maximum=1e6, exclusive_min=True)
        state = row.get("state", "leased" if row.get("lease") else "pending")
        if state not in JOB_STATES:
            _fail(f"worker {wid}: unknown state {state!r}")
        lease = row.get("lease")
        lease_live = False
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"worker {wid} lease")
            lease_id = _text(lease.get("lease_id"), f"worker {wid} lease_id")
            if lease_id in seen_leases:
                _fail(f"duplicate lease {lease_id!r}")
            seen_leases.add(lease_id)
            if _text(lease.get("node"), f"worker {wid} lease node") != node:
                _fail(f"worker {wid}: lease node does not match worker node")
            if "worker_id" in lease and lease["worker_id"] != wid:
                _fail(f"worker {wid}: lease worker_id does not match")
            if "lease_until" in lease:
                _text(lease["lease_until"], f"worker {wid} lease_until")
            if "heartbeats" in lease:
                _count(lease["heartbeats"], f"worker {wid} heartbeats",
                       MAX_SAMPLES)
            if "lease_until_ts" not in lease:
                _fail(f"worker {wid}: lease_until_ts is required to prove "
                      "liveness")
            until = _number(lease["lease_until_ts"],
                            f"worker {wid} lease_until_ts",
                            minimum=0.0, maximum=MAX_FIGURE)
            if now is None:
                _fail("now is required to prove whether leases are live")
            lease_live = until > now
        if state == "leased" and lease is None:
            _fail(f"worker {wid}: leased without a lease record")
        if state != "leased" and lease is not None:
            _fail(f"worker {wid}: lease record on a {state} worker")
        checkpointed = row.get("checkpointed", False)
        if not isinstance(checkpointed, bool):
            _fail(f"worker {wid}: checkpointed must be a boolean")
        checkpoint = row.get("checkpoint")
        if checkpoint is not None:
            _check_keys(checkpoint, _CHECKPOINT_KEYS,
                        f"worker {wid} checkpoint")
            status = checkpoint.get("status")
            if status not in CHECKPOINT_STATUSES:
                _fail(f"worker {wid}: unknown checkpoint status {status!r}")
            for field in ("job_id", "session_id"):
                if field in checkpoint:
                    _text(checkpoint[field], f"worker {wid} checkpoint {field}")
            if "job_id" in checkpoint and "job_id" in row \
                    and checkpoint["job_id"] != row["job_id"]:
                _fail(f"worker {wid}: checkpoint job_id does not match")
            for field in ("updated_at", "heartbeat_at"):
                if field in checkpoint:
                    _number(checkpoint[field],
                            f"worker {wid} checkpoint {field}",
                            minimum=0.0, maximum=MAX_FIGURE)
            proven = status in _MIGRATABLE_CHECKPOINTS
            if "checkpointed" in row and checkpointed != proven:
                _fail(f"worker {wid}: conflicting checkpointed/checkpoint")
            checkpointed = proven
        workers.append({
            "id": wid, "tenant": tenant, "node": node, "usage": usage,
            "samples": samples, "window_seconds": window,
            "slowdown_ratio": slowdown, "state": state,
            "lease_live": lease_live, "checkpointed": checkpointed,
            "terminal": state in ("done", "failed"),
        })
    return workers


def _score(over_ratio, pressure_util, victim_component):
    over = min(1.0, max(0.0, (over_ratio - 1.0) / 2.0))
    pressure = min(1.0, max(0.0, (pressure_util - 0.7) / 0.3)) \
        if pressure_util is not None else 0.0
    return _round(0.45 * over + 0.30 * pressure
                  + 0.25 * min(1.0, max(0.0, victim_component)))


def plan_noisy_neighbors(nodes, tenants, workers, *, now=None, policy=None,
                         kill_switch_active=False):
    """Plan noisy-neighbor remedies.  Pure: inputs are never mutated.

    ``now`` (epoch seconds) is required iff any worker carries a lease, so
    liveness is proven rather than assumed.  See the module docstring for
    input shapes, evidence thresholds and the safety rules.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    if now is not None:
        now = _number(now, "now", minimum=0.0, maximum=MAX_FIGURE)
    pol = _parse_policy(policy)
    node_map = _parse_nodes(nodes)
    tenant_map = _parse_tenants(tenants)
    parsed = _parse_workers(workers, tenant_map, node_map, now)
    active = [w for w in parsed if not w["terminal"]]
    for worker in active:
        capacity = node_map[worker["node"]]["capacity"]
        for resource, value in worker["usage"].items():
            if capacity[resource] == 0 and value > 0:
                _fail(f"worker {worker['id']}: usage {resource} on a node "
                      "with zero capacity (contradictory measurement)")

    by_node = defaultdict(list)
    for worker in active:
        by_node[worker["node"]].append(worker)

    # Per (node, tenant) aggregates against that node's fair share.
    groups = {}          # (node, tenant) -> aggregate dict
    node_report = {}
    for nid in sorted(node_map):
        node = node_map[nid]
        here = by_node.get(nid, [])
        present = sorted({w["tenant"] for w in here})
        total_weight = sum(tenant_map[t]["weight"] for t in present)
        utilization, complete, evidence_complete = {}, {}, {}
        for resource in RESOURCES:
            cap = node["capacity"][resource]
            measured = [w for w in here if resource in w["usage"]]
            complete[resource] = cap is not None and len(measured) == len(here)
            # Evidence-grade completeness additionally requires every
            # co-located measurement to rest on enough samples: a thin
            # neighbor's average cannot prove who caused the pressure.
            evidence_complete[resource] = complete[resource] and all(
                w["samples"] >= pol["min_samples"]
                and w["window_seconds"] >= pol["min_window_seconds"]
                for w in here)
            utilization[resource] = (
                sum(w["usage"][resource] for w in measured) / cap
                if cap else None)
        node_report[nid] = {
            "id": nid, "heartbeat_status": node["heartbeat_status"],
            "local": node["local"],
            "capacity": {r: _round(node["capacity"][r]) for r in RESOURCES},
            "utilization": {r: _round(utilization[r]) for r in RESOURCES},
            "measurement_complete": complete,
            "tenants": present,
            "workers": sorted(w["id"] for w in here),
            "pressure_resources": sorted(
                r for r in RESOURCES if utilization[r] is not None
                and utilization[r] >= pol["pressure"]),
        }
        for tid in present:
            mine = [w for w in here if w["tenant"] == tid]
            share = tenant_map[tid]["weight"] / total_weight
            usage, fair, ratio = {}, {}, {}
            for resource in RESOURCES:
                cap = node["capacity"][resource]
                fair[resource] = share * cap if cap is not None else None
                usage[resource] = (
                    sum(w["usage"][resource] for w in mine)
                    if all(resource in w["usage"] for w in mine) else None)
                ratio[resource] = (
                    usage[resource] / fair[resource]
                    if usage[resource] is not None and fair[resource]
                    else None)
            groups[(nid, tid)] = {
                "node": nid, "tenant": tid, "workers": mine,
                "weight": tenant_map[tid]["weight"], "share": share,
                "usage": usage, "fair_share": fair, "ratio": ratio,
                "samples": min(w["samples"] for w in mine),
                "window_seconds": min(w["window_seconds"] for w in mine),
                "thin": min(w["samples"] for w in mine) < pol["min_samples"]
                or min(w["window_seconds"] for w in mine)
                < pol["min_window_seconds"],
                "utilization": utilization, "complete": complete,
                "evidence_complete": evidence_complete,
            }

    def victims_of(group):
        """Co-located other-tenant workers hurt on a pressured resource."""
        found = []
        for other in by_node[group["node"]]:
            if other["tenant"] == group["tenant"]:
                continue
            starved = []
            for resource in RESOURCES:
                if group["ratio"][resource] is None \
                        or group["ratio"][resource] < pol["over_ratio"] \
                        or group["utilization"][resource] is None \
                        or group["utilization"][resource] < pol["pressure"]:
                    continue
                rival = groups[(group["node"], other["tenant"])]
                if not rival["thin"] \
                        and other["usage"].get(resource, 0.0) > 0 \
                        and rival["ratio"][resource] is not None \
                        and rival["ratio"][resource] < 1.0:
                    starved.append(resource)
            rival_thin = groups[(group["node"], other["tenant"])]["thin"]
            slowed = not rival_thin and any(other["usage"].values()) \
                and other["samples"] >= pol["min_samples"] \
                and other["window_seconds"] >= pol["min_window_seconds"] \
                and other["slowdown_ratio"] is not None \
                and other["slowdown_ratio"] >= pol["victim_slowdown"]
            if starved or (slowed and any(
                    group["ratio"][r] is not None
                    and group["ratio"][r] >= pol["over_ratio"]
                    and group["utilization"][r] is not None
                    and group["utilization"][r] >= pol["pressure"]
                    for r in RESOURCES)):
                found.append({"worker": other, "starved_resources": starved,
                              "slowdown_ratio": other["slowdown_ratio"]})
        return sorted(found, key=lambda v: v["worker"]["id"])

    # Verdict per (node, tenant).
    for group in groups.values():
        thin = group["thin"]
        measured_ratios = {r: group["ratio"][r] for r in RESOURCES
                           if group["ratio"][r] is not None}
        group["max_ratio"] = max(measured_ratios.values(), default=None)
        group["over_resources"] = sorted(
            r for r, v in measured_ratios.items() if v >= pol["over_ratio"])
        group["unknown_resources"] = sorted(
            r for r in RESOURCES if group["usage"][r]
            and group["fair_share"][r] is None)
        # Actionable resources also need complete co-located measurement:
        # an unmeasured neighbor could be the real source of the pressure.
        group["evidence_resources"] = sorted(
            r for r in group["over_resources"]
            if group["evidence_complete"][r]
            and group["utilization"][r] is not None
            and group["utilization"][r] >= pol["pressure"])
        group["victims"] = victims_of(group) if group["evidence_resources"] \
            else []
        victim_component = 0.0
        for victim in group["victims"]:
            if victim["slowdown_ratio"] is not None:
                victim_component = max(
                    victim_component, victim["slowdown_ratio"] - 1.0)
            if victim["starved_resources"]:
                victim_component = max(victim_component, 0.4)
        pressured = [group["utilization"][r]
                     for r in group["evidence_resources"]]
        group["score"] = _score(group["max_ratio"] or 0.0,
                                max(pressured, default=None),
                                victim_component)
        if not measured_ratios:
            group["verdict"], group["reason"] = \
                "inconclusive", "no_measured_usage_against_known_capacity"
        elif thin and group["over_resources"]:
            group["verdict"], group["reason"] = \
                "inconclusive", "thin_evidence"
        elif group["evidence_resources"] and group["victims"]:
            group["verdict"], group["reason"] = \
                "noisy", "over_fair_share_under_pressure_with_victims"
        elif group["over_resources"] and group["evidence_resources"]:
            group["verdict"], group["reason"] = \
                "watch", "over_fair_share_under_pressure_no_victim_evidence"
        elif group["over_resources"] and any(
                not group["evidence_complete"][r]
                for r in group["over_resources"]):
            # Pressure (or its absence) cannot be proven while a
            # co-located measurement is missing or thin.
            group["verdict"], group["reason"] = \
                "inconclusive", "incomplete_colocated_measurement"
        elif group["unknown_resources"]:
            group["verdict"], group["reason"] = \
                "inconclusive", "unknown_capacity_for_measured_usage"
        elif group["over_resources"]:
            group["verdict"], group["reason"] = \
                "borrowing", "over_fair_share_without_pressure"
        elif thin:
            group["verdict"], group["reason"] = \
                "inconclusive", "thin_evidence"
        else:
            group["verdict"], group["reason"] = "ok", "within_fair_share"
        if group["verdict"] != "noisy":
            group["score"] = 0.0

    # Private/untrusted co-location violations (placement is the evidence).
    violations = []
    conflict_nodes = {}
    for nid in sorted(node_map):
        present = node_report[nid]["tenants"]
        private = [t for t in present if tenant_map[t]["private"]]
        untrusted = [t for t in present if tenant_map[t]["untrusted"]]
        if private and untrusted:
            conflict_nodes[nid] = (private, untrusted)
            violations.append({
                "node": nid, "reason": "private_untrusted_colocation",
                "private_tenants": private, "untrusted_tenants": untrusted,
            })

    # Migration target selection, accounting for already-planned arrivals.
    planned_incoming = {nid: defaultdict(float) for nid in node_map}
    planned_tenants = {nid: set(node_report[nid]["tenants"])
                       for nid in node_map}

    def find_target(worker):
        tenant = tenant_map[worker["tenant"]]
        best = None
        for nid in sorted(node_map):
            if nid == worker["node"]:
                continue
            node = node_map[nid]
            if node["heartbeat_status"] != "healthy":
                continue  # unproven health is not a refuge
            residents = planned_tenants[nid]
            if tenant["private"] and any(
                    tenant_map[t]["untrusted"] for t in residents):
                continue
            if tenant["untrusted"] and any(
                    tenant_map[t]["private"] for t in residents):
                continue
            worst, fits = 0.0, True
            for resource in RESOURCES:
                cap = node["capacity"][resource]
                if not cap:
                    # Zero/unknown capacity only fits proven-zero usage;
                    # unmeasured usage might need exactly that resource.
                    if worker["usage"].get(resource) != 0:
                        fits = False
                    continue
                if resource not in worker["usage"]:
                    fits = False  # cannot prove the worker fits
                    continue
                current = sum(w["usage"].get(resource, 0.0)
                              for w in by_node.get(nid, []))
                if any(resource not in w["usage"]
                       for w in by_node.get(nid, [])):
                    fits = False  # resident load unmeasured
                    continue
                projected = (current + planned_incoming[nid][resource]
                             + worker["usage"][resource]) / cap
                worst = max(worst, projected)
                if projected > pol["target_ceiling"]:
                    fits = False
            if fits and (best is None or (worst, nid) < best):
                best = (worst, nid)
        return best[1] if best else None

    recommendations = []

    def recommend(action, worker, reasons, group=None, target=None,
                  limits=None):
        entry = {
            "action": action, "worker_id": worker["id"],
            "tenant": worker["tenant"], "node": worker["node"],
            "target_node": target, "reasons": sorted(set(reasons)),
            "lease_live": worker["lease_live"],
            "checkpointed": worker["checkpointed"],
            "disrupts_live_lease": False,
        }
        if limits is not None:
            entry["limits"] = {r: _round(limits[r]) for r in RESOURCES
                               if limits.get(r) is not None}
        if group is not None:
            entry["evidence"] = {
                "max_ratio": _round(group["max_ratio"]),
                "interference_score": group["score"],
                "resources": group["evidence_resources"]
                or group["over_resources"],
                "samples": group["samples"],
                "window_seconds": _round(group["window_seconds"]),
                "victims": [v["worker"]["id"] for v in group["victims"]],
            }
        recommendations.append(entry)
        if action == "migrate" and target is not None:
            for resource, value in worker["usage"].items():
                planned_incoming[target][resource] += value
            planned_tenants[target].add(worker["tenant"])
        return entry

    def fair_limits(group, only_over=False):
        """Per-worker cap: tenant fair share split over its node workers.

        Throttling caps only the resources the tenant is over fair share
        on; isolation caps every known resource (a dedicated partition).
        """
        count = len(group["workers"])
        wanted = group["over_resources"] if only_over else RESOURCES
        return {r: (group["fair_share"][r] / count
                    if r in wanted and group["fair_share"][r] is not None
                    else None)
                for r in RESOURCES}

    def move_or_isolate(worker, reasons, group=None):
        """Migrate only when provably safe; else isolate in place.

        A live lease is never disrupted: without checkpoint proof the
        worker stays put under an isolation cap, however severe the noise.
        """
        if kill_switch_active:
            recommend("observe", worker,
                      reasons + ["kill_switch_active"], group)
            return
        if worker["lease_live"] and not worker["checkpointed"]:
            recommend("isolate", worker,
                      reasons + ["live_lease_without_checkpoint"],
                      group, limits=fair_limits(group) if group else None)
            return
        # Remaining cases need no checkpoint: no lease, an expired lease
        # (pending again, as in remote_queue), or checkpoint proof held.
        target = find_target(worker)
        if target is None:
            recommend("isolate", worker,
                      reasons + ["no_proven_migration_target"],
                      group, limits=fair_limits(group) if group else None)
        else:
            recommend("migrate", worker, reasons, group, target=target)

    handled = set()
    # 1. Trust-separation violations first: move the untrusted side away.
    for nid in sorted(conflict_nodes):
        _private, untrusted = conflict_nodes[nid]
        for worker in sorted(by_node[nid], key=lambda w: w["id"]):
            if worker["tenant"] in untrusted:
                move_or_isolate(worker, ["private_untrusted_colocation"],
                                groups[(nid, worker["tenant"])])
                handled.add(worker["id"])

    # 2. Noisy tenants, worst first so migration headroom goes to them.
    noisy = [g for g in groups.values() if g["verdict"] == "noisy"]
    noisy.sort(key=lambda g: (-(g["score"] or 0.0), g["node"], g["tenant"]))
    for group in noisy:
        severe = (group["max_ratio"] or 0.0) >= pol["severe_ratio"] \
            or (group["score"] or 0.0) >= 0.75
        for worker in sorted(group["workers"], key=lambda w: w["id"]):
            if worker["id"] in handled:
                continue
            handled.add(worker["id"])
            if kill_switch_active:
                recommend("observe", worker,
                          ["noisy_neighbor", "kill_switch_active"], group)
            elif severe:
                move_or_isolate(worker, ["noisy_neighbor_severe"], group)
            else:
                recommend("throttle", worker, ["noisy_neighbor"], group,
                          limits=fair_limits(group, only_over=True))

    # Victim interference scores: what each hurt worker is suffering, and
    # which noisy neighbors are suspected of causing it.
    victim_rows = {}
    for group in noisy:
        for victim in group["victims"]:
            worker = victim["worker"]
            row = victim_rows.setdefault(worker["id"], {
                "worker_id": worker["id"], "tenant": worker["tenant"],
                "node": worker["node"],
                "slowdown_ratio": _round(worker["slowdown_ratio"]),
                "starved_resources": set(), "suspected_sources": set(),
                "_component": 0.0, "_ratio": 0.0, "_pressure": None,
            })
            row["starved_resources"].update(victim["starved_resources"])
            row["suspected_sources"].add(group["tenant"])
            component = 0.4 if victim["starved_resources"] else 0.0
            if worker["slowdown_ratio"] is not None:
                component = max(component, worker["slowdown_ratio"] - 1.0)
            row["_component"] = max(row["_component"], component)
            row["_ratio"] = max(row["_ratio"], group["max_ratio"] or 0.0)
            pressured = [group["utilization"][r]
                         for r in group["evidence_resources"]]
            if pressured:
                row["_pressure"] = max(row["_pressure"] or 0.0,
                                       max(pressured))
    victims = []
    for wid in sorted(victim_rows):
        row = victim_rows[wid]
        victims.append({
            "worker_id": wid, "tenant": row["tenant"], "node": row["node"],
            "interference_score": _score(row["_ratio"], row["_pressure"],
                                         row["_component"]),
            "slowdown_ratio": row["slowdown_ratio"],
            "starved_resources": sorted(row["starved_resources"]),
            "suspected_sources": sorted(row["suspected_sources"]),
        })

    tenant_rows = []
    for (nid, tid) in sorted(groups):
        group = groups[(nid, tid)]
        tenant_rows.append({
            "tenant": tid, "node": nid, "weight": _round(group["weight"]),
            "share": _round(group["share"]),
            "private": tenant_map[tid]["private"],
            "untrusted": tenant_map[tid]["untrusted"],
            "workers": sorted(w["id"] for w in group["workers"]),
            "usage": {r: _round(group["usage"][r]) for r in RESOURCES},
            "fair_share": {r: _round(group["fair_share"][r])
                           for r in RESOURCES},
            "ratio": {r: _round(group["ratio"][r]) for r in RESOURCES},
            "max_ratio": _round(group["max_ratio"]),
            "interference_score": group["score"],
            "verdict": group["verdict"], "reason": group["reason"],
            "samples": group["samples"],
            "window_seconds": _round(group["window_seconds"]),
            "victims": [v["worker"]["id"] for v in group["victims"]],
        })

    worker_rows = []
    for worker in sorted(active, key=lambda w: w["id"]):
        group = groups[(worker["node"], worker["tenant"])]
        count = len(group["workers"])
        ratio = {}
        for resource in RESOURCES:
            fair = group["fair_share"][resource]
            ratio[resource] = (
                worker["usage"][resource] / (fair / count)
                if resource in worker["usage"] and fair else None)
        worker_rows.append({
            "worker_id": worker["id"], "tenant": worker["tenant"],
            "node": worker["node"], "state": worker["state"],
            "usage": {r: _round(worker["usage"].get(r)) for r in RESOURCES},
            "ratio_vs_worker_share": {r: _round(ratio[r]) for r in RESOURCES},
            "slowdown_ratio": _round(worker["slowdown_ratio"]),
            "samples": worker["samples"],
            "window_seconds": _round(worker["window_seconds"]),
            "lease_live": worker["lease_live"],
            "checkpointed": worker["checkpointed"],
            "tenant_verdict": group["verdict"],
        })

    recommendations.sort(key=lambda e: (e["node"], e["tenant"],
                                        e["worker_id"], e["action"]))
    counts = defaultdict(int)
    for entry in recommendations:
        counts[entry["action"]] += 1
    verdicts = defaultdict(int)
    for group in groups.values():
        verdicts[group["verdict"]] += 1

    return {
        "nodes": [node_report[nid] for nid in sorted(node_report)],
        "tenants": tenant_rows,
        "workers": worker_rows,
        "victims": victims,
        "violations": violations,
        "recommendations": recommendations,
        "inconclusive": [
            {"tenant": row["tenant"], "node": row["node"],
             "reason": row["reason"]}
            for row in tenant_rows if row["verdict"] == "inconclusive"],
        "summary": {
            "nodes": len(node_map), "tenants": len(tenant_map),
            "workers": len(active),
            "terminal_workers_ignored": len(parsed) - len(active),
            "verdicts": dict(sorted(verdicts.items())),
            "recommendations": dict(sorted(counts.items())),
            "violations": len(violations), "victims": len(victims),
        },
        "policy": {key: _round(pol[key]) if key != "min_samples"
                   else pol[key] for key in sorted(pol)},
        "kill_switch_active": kill_switch_active,
    }
