"""RAM/swap pressure planning per node (offline, pure).

Why: the autoscaler sizes *one* machine's worker pool from
``available_mb``/swap pressure, ``resources`` sizes a fresh install, and
``local_models`` decides which loopback models may be routed to -- but
nothing joins those shapes up per node.  On a multi-node rig running local
models, "admit another job / load another model" needs one answer that
accounts for resident model footprints, a headroom reserve that is never
spent, swap thrashing, and which idle model to unload first when RAM gets
tight, instead of discovering OOM by losing a worker.

This module is a *planner only*: it reads plain dicts shaped like the rest
of megacook (``autoscaler.read_memory`` / ``resources.detect`` memory
figures, ``heartbeat.classify_peer`` statuses, ``remote_queue`` job/lease
rows) and returns a JSON-serialisable plan.  It never loads or unloads a
model, claims a lease, kills a process, touches the network or disk, or
spends anything.  Executing a plan still goes through the existing queue
leases, sendguard, kill switch and spend wall; live leases are pinned and
reported, never killed.

Model of a node:

* Basis RAM is ``min(total, cgroup_limit, effective_total)`` when those
  caps are reported (a container's cgroup, not the host, is what OOMs);
  ``available_mb`` is capped at that basis.  ``used``/``available`` and
  ``swap_used``/``swap_free`` each derive the other when one is missing.
* Headroom = available - reserve - swap extra reserve.  The default
  reserve mirrors ``resources.plan`` (12.5% of RAM, 384..4096 MiB); swap
  pressure (used fraction >= ``swap_pressure_fraction``, default 0.90 as
  in ``config.toml``) adds ``swap_extra_reserve_mb`` exactly like the
  autoscaler.  Admissions and model loads may only spend headroom, never
  the reserve.
* Swap thrashing -- swap mostly used while RAM is nearly exhausted, or
  sustained paging in *and* out -- blocks new admissions outright and
  plans evictions; adding work to a thrashing node makes OOM likelier,
  not throughput higher.
* Eviction/unload order: idle undemanded resident models first (oldest
  ``last_used_at`` / largest ``idle_seconds`` first), then idle demanded
  ones.  Pinned, in-use (including models a live lease is using) and
  unknown-size models are *never* evicted: reclaiming an unknown amount
  cannot be planned against.  Evictions are planned only to restore the
  reserve or to admit a specific load/job that otherwise fits nowhere.
* Verdicts ``ok``/``watch``/``pressure``/``critical``/``unknown`` with a
  matching OOM risk, computed on the projected post-plan headroom.

Safety rules, all fail-closed:

* Unknown memory figures (missing/``None`` total-or-cap, available, or
  swap) admit nothing on that node; an unknown-size job or model load is
  deferred, never admitted on a guess.  A resident model of unknown size
  is retained (it demonstrably fits; ``available_mb`` already excludes
  it) but flagged and never evicted.
* Explicit heartbeat status ``degraded``/``down``/``unknown`` takes no
  new work; an unreported status is reported as such, not invented.
* Malformed input raises :class:`MemoryPressureError`: unknown keys,
  duplicate ids, conflicting aliases, inconsistent figures (available or
  swap-free above their totals), booleans/strings where numbers belong,
  and NaN/Infinity anywhere.  Nothing is coerced from strings.
* ``kill_switch_active=True`` freezes the plan: no admissions, loads or
  evictions are planned (the eviction *order* and pinned leases are
  still reported); the planner can never override the kill switch.
"""
from __future__ import annotations

import math

MAX_NODES = 256
MAX_MODELS = 4096
MAX_JOBS = 10000
MAX_MB = 1 << 22  # 4 TiB sanity bound; beyond it the probe is lying
MAX_TEXT = 256
MAX_TS = 4102444800.0  # 2100-01-01, matching heartbeat's sanity ceiling

JOB_STATES = ("pending", "leased", "done", "failed")  # remote_queue.JOB_STATES
NODE_STATUSES = ("healthy", "degraded", "down", "unknown")  # heartbeat

_MEMORY_KEYS = frozenset({
    "total_mb", "available_mb", "used_mb", "swap_total_mb", "swap_free_mb",
    "swap_used_mb", "cgroup_limit_mb", "effective_total_mb",
    "swap_in_mb_per_sec", "swap_out_mb_per_sec",
})
_NODE_KEYS = _MEMORY_KEYS | {"id", "node", "node_id", "status", "memory"}
_MODEL_KEYS = frozenset({
    "id", "model", "node", "footprint_mb", "size_mb", "ram_mb", "resident",
    "desired", "pinned", "in_use", "active_jobs", "demand", "demanded",
    "last_used_at", "idle_seconds",
})
_JOB_KEYS = frozenset({
    "id", "node", "model", "footprint_mb", "memory_mb", "ram_mb", "state",
    "lease", "priority",
})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts",
                         "lease_until", "heartbeats"})
_POLICY_KEYS = frozenset({
    "reserve_mb", "swap_extra_reserve_mb", "swap_pressure_fraction",
    "ram_brake_fraction", "worker_mb", "thrash_swap_fraction",
    "thrash_available_fraction", "thrash_page_mb_per_sec",
})

# Defaults mirror config.toml [autoscaler] and resources.plan.
_DEFAULT_POLICY = {
    "reserve_mb": None,  # None: dynamic, resources.plan style
    "swap_extra_reserve_mb": 1024.0,
    "swap_pressure_fraction": 0.90,
    "ram_brake_fraction": 0.85,
    "worker_mb": 512.0,
    "thrash_swap_fraction": 0.50,
    "thrash_available_fraction": 0.10,
    "thrash_page_mb_per_sec": 1.0,
}

# When several candidate nodes block an item for different reasons, report
# the most fundamental one.
_BLOCK_PRIORITY = ("node_down", "node_unknown", "node_degraded",
                   "unknown_memory", "unknown_swap", "swap_thrashing")


class MemoryPressureError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise MemoryPressureError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip() \
            or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    try:
        value.encode("utf-8")  # lone surrogates are not strict JSON
    except UnicodeEncodeError:
        _fail(f"{field} must be valid UTF-8 text")
    return value


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _fail(f"{field} is out of range")
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min
                            else value < minimum):
        _fail(f"{field} is out of range")
    return value


def _mb(value, field):
    """A MiB figure, or None for explicitly unknown.  Never coerced."""
    if value is None:
        return None
    return _number(value, field, minimum=0.0, maximum=float(MAX_MB))


def _count(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        _fail(f"{field} must be an integer in [0, {maximum}]")
    return value


def _flag(row, key, what):
    value = row.get(key, False)
    if not isinstance(value, bool):
        _fail(f"{what}: {key} must be a boolean")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _alias(row, keys, what):
    """One value from alias keys; conflicting aliases are malformed."""
    present = [row[k] for k in keys if k in row]
    if present and any(v != present[0] for v in present[1:]):
        _fail(f"{what}: conflicting {'/'.join(keys)}")
    return present[0] if present else None


def _out(value):
    """Deterministic JSON number: integral floats as ints, else 4dp."""
    if value is None:
        return None
    value = round(float(value), 4)
    return int(value) if value.is_integer() else value


def _parse_policy(policy):
    if policy is None:
        policy = {}
    _check_keys(policy, _POLICY_KEYS, "policy")
    out = dict(_DEFAULT_POLICY)
    for key, value in policy.items():
        if key == "reserve_mb" and value is None:
            continue  # explicit dynamic reserve
        if key.endswith("_fraction"):
            out[key] = _number(
                value, f"policy {key}", minimum=0.0, maximum=1.0,
                exclusive_min=key != "thrash_available_fraction")
        elif key == "worker_mb":
            out[key] = _number(value, "policy worker_mb", minimum=0.0,
                               maximum=float(MAX_MB), exclusive_min=True)
        elif key == "thrash_page_mb_per_sec":
            out[key] = _number(value, f"policy {key}", minimum=0.0,
                               maximum=float(MAX_MB))
        else:
            out[key] = _mb(value, f"policy {key}")
            if out[key] is None:
                _fail(f"policy {key} must be a number")
    return out


def _dynamic_reserve(basis_mb):
    """resources.plan reserve: 12.5% of RAM, 384..4096 MiB, 128 MiB steps."""
    blocks, rem = divmod(int(basis_mb), 1024)
    if rem > 512 or (rem == 512 and blocks % 2):
        blocks += 1
    return float(min(4096, max(384, blocks * 128)))


def _parse_memory(row, what):
    """Merge flat + nested ``memory`` figures; validate consistency."""
    figures = {}
    nested = row.get("memory")
    if nested is not None:
        _check_keys(nested, _MEMORY_KEYS, f"{what} memory")
    for key in _MEMORY_KEYS:
        flat = row.get(key)
        inner = nested.get(key) if nested else None
        if key in row and nested and key in nested and flat != inner:
            _fail(f"{what}: conflicting {key} (flat vs memory)")
        value = flat if key in row else inner
        figures[key] = _mb(value, f"{what} {key}") \
            if (key in row or (nested and key in nested)) else None
    total, available, used = (figures["total_mb"], figures["available_mb"],
                              figures["used_mb"])
    if total is not None:
        if available is not None and available > total:
            _fail(f"{what}: available_mb exceeds total_mb")
        if used is not None and used > total:
            _fail(f"{what}: used_mb exceeds total_mb")
        if available is None and used is not None:
            figures["available_mb"] = total - used
    swap_total = figures["swap_total_mb"]
    swap_free, swap_used = figures["swap_free_mb"], figures["swap_used_mb"]
    if swap_total is None and swap_free is not None and swap_used is not None:
        swap_total = figures["swap_total_mb"] = swap_free + swap_used
    if swap_total is not None:
        if swap_free is not None and swap_free > swap_total:
            _fail(f"{what}: swap_free_mb exceeds swap_total_mb")
        if swap_used is not None and swap_used > swap_total:
            _fail(f"{what}: swap_used_mb exceeds swap_total_mb")
        if swap_free is not None and swap_used is not None \
                and swap_free + swap_used > swap_total + 1e-9:
            _fail(f"{what}: swap_free_mb + swap_used_mb exceeds swap_total_mb")
        if swap_free is None and swap_used is not None:
            figures["swap_free_mb"] = swap_total - swap_used
        if swap_used is None and swap_free is not None:
            figures["swap_used_mb"] = swap_total - swap_free
    if figures["effective_total_mb"] is not None and total is not None \
            and figures["effective_total_mb"] > total:
        _fail(f"{what}: effective_total_mb exceeds total_mb")
    if swap_total == 0 and any(
            (figures[k] or 0) > 0
            for k in ("swap_in_mb_per_sec", "swap_out_mb_per_sec")):
        _fail(f"{what}: swap paging rates reported with no swap")
    return figures


def _parse_nodes(rows, policy):
    nodes = {}
    for row in _rows(rows, "nodes", MAX_NODES):
        _check_keys(row, _NODE_KEYS, "node")
        nid = _text(_alias(row, ("id", "node", "node_id"), "node"),
                    "node id")
        if nid in nodes:
            _fail(f"duplicate node {nid!r}")
        status = row.get("status")
        if status is not None and status not in NODE_STATUSES:
            _fail(f"node {nid}: unknown status {status!r}")
        mem = _parse_memory(row, f"node {nid}")
        caps = [v for v in (mem["total_mb"], mem["cgroup_limit_mb"],
                            mem["effective_total_mb"]) if v is not None]
        basis = min(caps) if caps else None
        available = mem["available_mb"]
        if basis is not None and available is not None:
            available = min(available, basis)  # cgroup caps host figures
        used = mem["used_mb"]
        if used is None and basis is not None and available is not None:
            used = basis - available
        swap_total, swap_used = mem["swap_total_mb"], mem["swap_used_mb"]
        swap_known = swap_total is not None and swap_used is not None
        swap_fraction = (swap_used / swap_total
                         if swap_known and swap_total > 0 else None)
        avail_fraction = (available / basis
                          if basis and available is not None else None)
        page_in, page_out = (mem["swap_in_mb_per_sec"],
                             mem["swap_out_mb_per_sec"])
        paging_thrash = (
            page_in is not None and page_out is not None
            and page_in >= policy["thrash_page_mb_per_sec"]
            and page_out >= policy["thrash_page_mb_per_sec"]
            and policy["thrash_page_mb_per_sec"] > 0)
        occupancy_thrash = (
            swap_fraction is not None and avail_fraction is not None
            and swap_fraction >= policy["thrash_swap_fraction"]
            and avail_fraction <= policy["thrash_available_fraction"])
        if not swap_known:
            swap_state = "unknown"
        elif swap_total == 0:
            swap_state = "none"
        elif paging_thrash or occupancy_thrash:
            swap_state = "thrashing"
        elif swap_fraction >= policy["swap_pressure_fraction"]:
            swap_state = "pressure"
        else:
            swap_state = "ok"
        reserve = policy["reserve_mb"]
        if reserve is None and basis is not None:
            reserve = _dynamic_reserve(basis)
        extra = policy["swap_extra_reserve_mb"] \
            if swap_state in ("pressure", "thrashing", "unknown") else 0.0
        headroom = (available - reserve - extra
                    if available is not None and reserve is not None
                    else None)
        if basis is None or available is None:
            block = "unknown_memory"
        elif not swap_known:
            block = "unknown_swap"
        elif status in ("degraded", "down", "unknown"):
            block = f"node_{status}"
        elif swap_state == "thrashing":
            block = "swap_thrashing"
        else:
            block = None
        nodes[nid] = {
            "id": nid, "status": status, "mem": mem, "basis": basis,
            "available": available, "used": used,
            "used_fraction": (min(1.0, used / basis)
                              if basis and used is not None else None),
            "swap_state": swap_state, "swap_fraction": swap_fraction,
            "reserve": reserve, "extra": extra, "headroom": headroom,
            "remaining": headroom, "block": block,
            "evicted": [], "admitted_jobs": [], "admitted_loads": [],
            "admitted_mb": 0.0,
            "pinned_jobs": [],
        }
    return nodes


def _parse_models(rows, nodes):
    models = {}
    for row in _rows(rows, "models", MAX_MODELS):
        _check_keys(row, _MODEL_KEYS, "model")
        mid = _text(_alias(row, ("id", "model"), "model"), "model id")
        if mid in models:
            _fail(f"duplicate model {mid!r}")
        what = f"model {mid}"
        resident = _flag(row, "resident", what) if "resident" in row else True
        node = row.get("node")
        if node is not None:
            node = _text(node, f"{what} node")
            if node not in nodes:
                _fail(f"{what}: unknown node {node!r}")
        elif resident:
            _fail(f"{what}: resident model needs a node")
        footprint = _alias(row, ("footprint_mb", "size_mb", "ram_mb"), what)
        if not any(k in row for k in ("footprint_mb", "size_mb", "ram_mb")):
            footprint = None  # unknown size, fail closed downstream
        last_used = row.get("last_used_at")
        if last_used is not None:
            last_used = _number(last_used, f"{what} last_used_at",
                                minimum=0.0, maximum=MAX_TS)
        idle = row.get("idle_seconds")
        if idle is not None:
            idle = _number(idle, f"{what} idle_seconds", minimum=0.0,
                           maximum=1e9)
        models[mid] = {
            "id": mid, "node": node, "resident": resident,
            "desired": _flag(row, "desired", what),
            "pinned": _flag(row, "pinned", what),
            "in_use": _flag(row, "in_use", what),
            "demanded": _flag(row, "demanded", what),
            "active_jobs": _count(row.get("active_jobs", 0),
                                  f"{what} active_jobs", MAX_JOBS),
            "demand": _count(row.get("demand", 0), f"{what} demand",
                             MAX_JOBS),
            "footprint": _mb(footprint, f"{what} footprint_mb"),
            "last_used_at": last_used, "idle_seconds": idle,
        }
    return models


def _parse_jobs(rows, nodes, models):
    jobs, seen = [], set()
    for index, row in enumerate(_rows(rows, "jobs", MAX_JOBS)):
        _check_keys(row, _JOB_KEYS, "job")
        jid = _text(row.get("id"), "job id")
        if jid in seen:
            _fail(f"duplicate job {jid!r}")
        seen.add(jid)
        what = f"job {jid}"
        state = row.get("state", "pending")
        if state not in JOB_STATES:
            _fail(f"{what}: unknown state {state!r}")
        node = row.get("node")
        if node is not None:
            node = _text(node, f"{what} node")
            if node not in nodes and state != "leased":
                _fail(f"{what}: unknown node {node!r}")
        model = row.get("model")
        if model is not None:
            model = _text(model, f"{what} model")
            if model not in models:
                _fail(f"{what}: unknown model {model!r} "
                      "(list it so its footprint is accounted)")
        footprint = _alias(row, ("footprint_mb", "memory_mb", "ram_mb"), what)
        if not any(k in row for k in ("footprint_mb", "memory_mb", "ram_mb")):
            footprint = None
        lease = row.get("lease")
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"{what} lease")
            _text(lease.get("lease_id"), f"{what} lease_id")
            _text(lease.get("node"), f"{what} lease node")
            if "worker_id" in lease:
                _text(lease["worker_id"], f"{what} lease worker_id")
            if "lease_until" in lease:
                _text(lease["lease_until"], f"{what} lease_until")
            if "heartbeats" in lease:
                _count(lease["heartbeats"], f"{what} heartbeats", MAX_JOBS)
            if "lease_until_ts" not in lease:
                _fail(f"{what}: lease_until_ts is required to prove liveness")
            _number(lease["lease_until_ts"], f"{what} lease_until_ts",
                    minimum=0.0, maximum=MAX_TS)
        if state == "leased" and lease is None:
            _fail(f"{what}: leased without a lease record")
        if state != "leased" and lease is not None:
            _fail(f"{what}: lease record on a {state} job")
        jobs.append({
            "id": jid, "index": index, "state": state, "node": node,
            "model": model, "footprint": _mb(footprint,
                                             f"{what} footprint_mb"),
            "priority": _number(row.get("priority", 0), f"{what} priority",
                                minimum=-1000.0, maximum=1000.0),
            "lease": lease,
        })
    return jobs


def node_from_memory(node_id, memory, *, status=None):
    """Adapt an ``autoscaler.read_memory``/``resources`` memory dict to a node row.

    Figures are carried verbatim (``None`` stays unknown and will fail
    closed in the planner); malformed figures raise immediately.
    """
    nid = _text(node_id, "node id")
    if status is not None and status not in NODE_STATUSES:
        _fail(f"node {nid}: unknown status {status!r}")
    _check_keys(memory, _MEMORY_KEYS, f"node {nid} memory")
    row = {"id": nid}
    if status is not None:
        row["status"] = status
    for key, value in memory.items():
        row[key] = _mb(value, f"node {nid} {key}")
    _parse_memory(row, f"node {nid}")  # consistency, e.g. available > total
    return row


def plan_memory_pressure(nodes, models=(), jobs=(), *, now=None,
                         policy=None, kill_switch_active=False):
    """Plan admissions, model loads and evictions.  Pure; inputs unmutated.

    ``nodes``/``models``/``jobs`` are lists of dicts (see module docstring).
    ``now`` (epoch seconds) is required iff any job is leased, so lease
    liveness is proven rather than assumed.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    if now is not None:
        now = _number(now, "now", minimum=0.0, maximum=MAX_TS)
    policy = _parse_policy(policy)
    node_map = _parse_nodes(nodes, policy)
    model_map = _parse_models(models, node_map)
    parsed_jobs = _parse_jobs(jobs, node_map, model_map)
    for model in model_map.values():
        if now is not None and model["last_used_at"] is not None \
                and model["last_used_at"] > now:
            _fail(f"model {model['id']}: last_used_at is in the future")

    pinned, pending, skipped, violations = [], [], [], []
    live_models, demanded_models = set(), set()
    for job in parsed_jobs:
        if job["state"] in ("done", "failed"):
            skipped.append({"job_id": job["id"],
                            "reason": f"terminal_{job['state']}"})
            continue
        if job["state"] == "leased":
            if job["node"] and job["node"] != job["lease"]["node"]:
                _fail(f"job {job['id']}: node conflicts with lease node")
            if now is None:
                _fail("now is required to prove whether leases are live")
            if float(job["lease"]["lease_until_ts"]) > now:
                node_id = job["lease"]["node"]
                pinned.append({"job_id": job["id"], "node": node_id,
                               "lease_id": job["lease"]["lease_id"],
                               "model": job["model"]})
                if node_id in node_map:
                    node_map[node_id]["pinned_jobs"].append(job["id"])
                else:
                    violations.append({"job_id": job["id"],
                                       "reason": "pinned_on_unknown_node"})
                if job["model"]:
                    live_models.add(job["model"])
                continue
            # Expired lease: pending again, exactly like remote_queue.
        pending.append(job)
        if job["model"]:
            demanded_models.add(job["model"])

    def idle_key(model):
        # Oldest idle first; unknown idle sorts after known within a tier.
        idle = model["idle_seconds"]
        if idle is None and model["last_used_at"] is not None \
                and now is not None:
            idle = now - model["last_used_at"]
        if idle is not None:
            return (0, -idle)
        if model["last_used_at"] is not None:
            return (1, model["last_used_at"])
        return (2, 0.0)

    # Eviction candidates per node, in unload order.  Pinned / in-use /
    # unknown-size residents are never candidates.
    candidates = {nid: [] for nid in node_map}
    resident_on = {}
    for model in model_map.values():
        if not model["resident"]:
            continue
        resident_on[model["id"]] = model["node"]
        if model["pinned"] or model["in_use"] or model["active_jobs"] \
                or model["id"] in live_models or not model["footprint"]:
            continue
        demanded = model["demanded"] or model["demand"] > 0 \
            or model["id"] in demanded_models
        candidates[model["node"]].append((1 if demanded else 0, model))
    for nid, rows in candidates.items():
        rows.sort(key=lambda r: (r[0], idle_key(r[1]),
                                 -r[1]["footprint"], r[1]["id"]))
        candidates[nid] = [m for _tier, m in rows]

    evictions = []

    def evict(node, model, reason):
        node["remaining"] += model["footprint"]
        node["evicted"].append(model["id"])
        resident_on.pop(model["id"], None)
        evictions.append({
            "model_id": model["id"], "node": node["id"],
            "reclaim_mb": _out(model["footprint"]), "reason": reason,
            "order": len(evictions),
        })

    # Phase 1: restore the reserve on nodes already below it.  A down or
    # unknown-status node cannot be asked to unload anything.
    if not kill_switch_active:
        for nid in sorted(node_map):
            node = node_map[nid]
            if node["remaining"] is None or node["remaining"] >= 0 \
                    or node["status"] in ("down", "unknown"):
                continue
            for model in candidates[nid]:
                if node["remaining"] >= 0:
                    break
                evict(node, model, "restore_headroom")

    def try_admit(footprint, candidate_ids, item_id, protect):
        """Best-fit node, else least-eviction node.  Returns node or None."""
        eligible = [node_map[nid] for nid in candidate_ids
                    if node_map[nid]["block"] is None]
        fitting = [n for n in eligible if n["remaining"] >= footprint]
        if fitting:
            return min(fitting,
                       key=lambda n: (n["remaining"] - footprint, n["id"]))
        best = None
        for node in eligible:
            prefix, reclaim = [], 0.0
            for model in candidates[node["id"]]:
                if model["id"] in node["evicted"] or model["id"] in protect:
                    continue
                if node["remaining"] + reclaim >= footprint:
                    break
                prefix.append(model)
                reclaim += model["footprint"]
            if node["remaining"] + reclaim >= footprint and prefix:
                score = (len(prefix), reclaim, node["id"])
                if best is None or score < best[0]:
                    best = (score, node, prefix)
        if best is None:
            return None
        _score, node, prefix = best
        for model in prefix:
            evict(node, model, f"admit:{item_id}")
        return node

    def block_reason(candidate_ids):
        reasons = [node_map[nid]["block"] for nid in candidate_ids
                   if node_map[nid]["block"]]
        if len(reasons) < len(candidate_ids):
            return "insufficient_headroom"  # some node could take work
        for reason in _BLOCK_PRIORITY:
            if reason in reasons:
                return reason
        return "insufficient_headroom"

    # Phase 2: desired model loads, most-demanded first, before jobs so a
    # job needing a freshly loaded model can be admitted behind it.
    loads, deferred_loads = [], []
    desired = sorted(
        (m for m in model_map.values() if m["desired"] and not m["resident"]),
        key=lambda m: (-m["demand"],
                       m["footprint"] is None, m["footprint"] or 0.0,
                       m["id"]))
    for model in desired:
        if kill_switch_active:
            reason = "kill_switch_active"
        elif model["footprint"] is None:
            reason = "unknown_footprint"
        else:
            cands = [model["node"]] if model["node"] else sorted(node_map)
            node = try_admit(model["footprint"], cands, model["id"],
                             demanded_models)
            if node is None:
                reason = block_reason(cands)
            else:
                node["remaining"] -= model["footprint"]
                node["admitted_mb"] += model["footprint"]
                node["admitted_loads"].append(model["id"])
                resident_on[model["id"]] = node["id"]
                loads.append({"model_id": model["id"], "node": node["id"],
                              "footprint_mb": _out(model["footprint"]),
                              "order": len(loads)})
                continue
        deferred_loads.append({"model_id": model["id"], "reason": reason})

    # Phase 3: pending jobs, priority first, FIFO within a priority.
    admissions, deferred = [], []
    for job in sorted(pending, key=lambda j: (-j["priority"], j["index"])):
        if kill_switch_active:
            reason = "kill_switch_active"
        elif job["footprint"] is None:
            reason = "unknown_footprint"
        elif job["model"] and job["model"] not in resident_on:
            reason = "model_not_resident"
        else:
            if job["model"]:
                cands = [resident_on[job["model"]]]
                if job["node"] and job["node"] != cands[0]:
                    cands = None
            elif job["node"]:
                cands = [job["node"]]
            else:
                cands = sorted(node_map)
            if cands is None:
                reason = "model_on_other_node"
            elif not cands:
                reason = "insufficient_headroom"
            else:
                node = try_admit(job["footprint"], cands, job["id"],
                                 demanded_models)
                if node is None:
                    reason = block_reason(cands)
                else:
                    node["remaining"] -= job["footprint"]
                    node["admitted_mb"] += job["footprint"]
                    node["admitted_jobs"].append(job["id"])
                    admissions.append({
                        "job_id": job["id"], "node": node["id"],
                        "model": job["model"],
                        "footprint_mb": _out(job["footprint"]),
                        "order": len(admissions)})
                    continue
        deferred.append({"job_id": job["id"], "reason": reason})

    node_plans = {}
    for nid in sorted(node_map):
        node = node_map[nid]
        residents = [m for m in model_map.values()
                     if m["resident"] and m["node"] == nid]
        unknown_residents = sorted(m["id"] for m in residents
                                   if m["footprint"] is None)
        reclaim = sum(model_map[mid]["footprint"] for mid in node["evicted"])
        projected_available = (node["available"] + reclaim
                               - node["admitted_mb"]
                               if node["available"] is not None else None)
        reasons = []
        if node["basis"] is None or node["available"] is None:
            reasons.append("unknown_memory")
        if node["swap_state"] == "unknown":
            reasons.append("unknown_swap")
        elif node["swap_state"] == "thrashing":
            reasons.append("swap_thrashing")
        elif node["swap_state"] == "pressure":
            reasons.append("swap_pressure")
        if node["status"] in ("degraded", "down", "unknown"):
            reasons.append(f"node_{node['status']}")
        if unknown_residents:
            reasons.append("unknown_resident_footprint")
        remaining = node["remaining"]
        if remaining is not None and remaining < 0:
            reasons.append("below_reserve")
        if node["basis"] is None or node["available"] is None \
                or node["status"] in ("down", "unknown"):
            verdict = "unknown"
        elif remaining is not None and remaining < 0:
            verdict = "critical"
        elif node["swap_state"] in ("thrashing", "pressure") \
                or (node["used_fraction"] is not None
                    and node["used_fraction"] >= policy["ram_brake_fraction"]) \
                or (remaining is not None
                    and remaining < policy["worker_mb"]):
            verdict = "pressure"
        elif node["status"] == "degraded" or node["swap_state"] == "unknown" \
                or unknown_residents \
                or (node["swap_fraction"] is not None
                    and node["swap_fraction"] >= 0.25) \
                or (node["used_fraction"] is not None
                    and node["used_fraction"] >= 0.70) \
                or (remaining is not None
                    and remaining < 2 * policy["worker_mb"]):
            verdict = "watch"
        else:
            verdict = "ok"
        mem = node["mem"]
        node_plans[nid] = {
            "status": node["status"] or "unreported",
            "total_mb": _out(mem["total_mb"]),
            "effective_total_mb": _out(node["basis"]),
            "available_mb": _out(node["available"]),
            "used_mb": _out(node["used"]),
            "used_fraction": _out(node["used_fraction"]),
            "swap": {
                "total_mb": _out(mem["swap_total_mb"]),
                "free_mb": _out(mem["swap_free_mb"]),
                "used_mb": _out(mem["swap_used_mb"]),
                "used_fraction": _out(node["swap_fraction"]),
                "state": node["swap_state"],
            },
            "reserve_mb": _out(node["reserve"]),
            "swap_extra_reserve_mb": _out(node["extra"]),
            "headroom_mb": _out(node["headroom"]),
            "admissible_mb": _out(
                node["headroom"] + reclaim
                if node["headroom"] is not None else None),
            "remaining_mb": _out(remaining),
            "projected_available_mb": _out(projected_available),
            "max_additional_workers": (
                max(0, int((node["headroom"] + reclaim)
                           // policy["worker_mb"]))
                if node["headroom"] is not None and node["block"] is None
                and not kill_switch_active else 0),
            "verdict": verdict,
            "oom_risk": {"ok": "low", "watch": "elevated",
                         "pressure": "high", "critical": "severe",
                         "unknown": "unknown"}[verdict],
            "reasons": reasons,
            "resident_models": sorted(m["id"] for m in residents),
            "resident_footprint_mb": _out(sum(
                m["footprint"] for m in residents
                if m["footprint"] is not None)),
            "unknown_resident_models": unknown_residents,
            "eviction_order": [m["id"] for m in candidates[nid]],
            "evictions": [e for e in evictions if e["node"] == nid],
            "admitted_loads": node["admitted_loads"],
            "admitted_jobs": node["admitted_jobs"],
            "pinned_jobs": node["pinned_jobs"],
        }

    verdicts = [n["verdict"] for n in node_plans.values()]
    return {
        "nodes": node_plans,
        "admissions": admissions,
        "deferred": deferred,
        "loads": loads,
        "deferred_loads": deferred_loads,
        "evictions": evictions,
        "pinned": pinned,
        "skipped": skipped,
        "violations": violations,
        "summary": {
            "nodes": len(node_plans),
            "ok": verdicts.count("ok"),
            "watch": verdicts.count("watch"),
            "pressure": verdicts.count("pressure"),
            "critical": verdicts.count("critical"),
            "unknown": verdicts.count("unknown"),
            "admitted_jobs": len(admissions),
            "deferred_jobs": len(deferred),
            "loads": len(loads),
            "deferred_loads": len(deferred_loads),
            "evictions": len(evictions),
            "reclaim_mb": _out(sum(e["reclaim_mb"] for e in evictions)),
            "pinned_jobs": len(pinned),
        },
        "policy": {k: _out(v) for k, v in policy.items()},
        "kill_switch_active": kill_switch_active,
    }
