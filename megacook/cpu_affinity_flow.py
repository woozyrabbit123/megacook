"""CPU topology/affinity planning for local workers and models (offline, pure).

Why: megacook sizes its worker pool from a logical CPU count
(``resources.detect``) and the autoscaler scales to that number, but nothing
decides *which* CPUs a local worker or local model should run on.  Left to
the scheduler, two CPU-bound workers land on SMT siblings of one physical
core (each getting a fraction of it), a multi-thread local model straddles
NUMA nodes (paying remote-memory latency on half its threads), and workers
compete with the router/system on the housekeeping cores.

This module is a *planner only*: it reads plain dicts shaped like the rest of
megacook (``resources.detect`` facts, ``local_models`` normalised sections,
autoscaler decisions, ``remote_queue`` lease rows, ``lscpu --json`` output)
and returns a JSON-serialisable plan with Linux cpulist strings an executor
could hand to ``sched_setaffinity``/``taskset``.  It never sets affinity,
starts a process, touches the network or disk, or spends anything; executing
a plan still goes through the existing leases, kill switch and spend wall.

Planning model:

* Topology is physical cores grouped by (socket, core), each with its SMT
  sibling logical CPUs and one NUMA node.  A worker asking for ``threads``
  gets that many *whole physical cores*, pinned to one logical CPU per core;
  the sibling logicals are held idle against other workers, so no two
  planned workers ever share a core's execution resources.
* Placement prefers one socket on one NUMA node (best fit, so a large node
  stays free for a large model), honouring a worker's ``numa_node``
  preference; ``strict_numa`` makes the preference a requirement.
  Cross-NUMA placement and SMT-sibling sharing happen only when the caller
  explicitly allows them, and are then flagged in ``warnings``.
* ``reserve_system_cores``/``reserve_router_cores`` physical cores (with
  their siblings) are held back for the OS and the router before any worker
  is placed.
* Oversubscription is a verdict, not a silent squeeze: workers that cannot
  be placed are deferred with a precise reason (``smt_sibling_contention``,
  ``cross_numa_required``, ``insufficient_physical_cores``, ...) and the
  summary reports demand versus usable physical cores.

Safety rules, all fail-closed:

* Unknown topology gives *no pinning advice at all*: counts without a core
  map (all ``resources.detect`` can prove), a missing platform, a non-Linux
  platform, or any CPU whose core/socket/NUMA node is unknown yields
  ``verdict="unknown_topology"`` with empty assignments and reserves.
  Guessing sibling/NUMA layout from a CPU count is how workers end up
  pinned onto each other's siblings.
* Live leases are never re-pinned: a ``leased`` worker whose lease is
  unexpired at ``now`` keeps its ``current_cpus`` exactly, its physical
  cores (and their siblings) are avoided by new placements, and problems
  found in place (reserved-core overlap, SMT sharing, cross-NUMA span,
  shared/offline/unknown CPUs) are reported in ``violations``.  A live
  worker whose current affinity is unknown blocks all new pinning, since
  contention with it cannot be disproven.  An expired lease makes the
  worker plannable again, mirroring ``remote_queue``.
* ``kill_switch_active=True`` plans no new assignments (pinned leases are
  still reported); the planner can never override the kill switch.
* Malformed input raises :class:`CpuAffinityError`: unknown keys, duplicate
  ids, contradictory topology (a core split across NUMA nodes, counts that
  disagree with the CPU list), booleans/strings where numbers belong, and
  NaN/Infinity anywhere.  Cloud-backed local-model ids are refused, as in
  ``local_models``.
"""
from __future__ import annotations

import math

from .local_models import is_cloud_model_id

MAX_CPUS = 4096
MAX_WORKERS = 1000
MAX_THREADS = 1024
MAX_RESERVE = 64
MAX_TEXT = 256
MAX_ID = 1 << 20
MAX_TS = 1e12

WORKER_KINDS = ("worker", "local_model")
WORKER_STATES = ("pending", "leased", "done", "failed")  # remote_queue states

_TOPOLOGY_KEYS = frozenset({"platform", "logical", "physical", "cpus"})
_CPU_KEYS = frozenset({"id", "core", "socket", "numa_node", "online"})
_WORKER_KEYS = frozenset({"id", "kind", "threads", "state", "lease",
                          "current_cpus", "numa_node", "socket",
                          "strict_numa", "node_id", "model", "models",
                          "provider"})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts",
                         "lease_until"})


class CpuAffinityError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise CpuAffinityError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip():
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _int(value, field, *, minimum=0, maximum=MAX_ID):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        _fail(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _fail(f"{field} must be finite")
    if not math.isfinite(value) or not 0.0 <= value <= MAX_TS:
        _fail(f"{field} is out of range")
    return value


def _bool(value, field):
    if not isinstance(value, bool):
        _fail(f"{field} must be a boolean")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _cpulist(cpus):
    """Linux cpulist syntax: [0,1,2,4] -> '0-2,4'."""
    parts, start, prev = [], None, None
    for cpu in sorted(cpus):
        if start is None:
            start = prev = cpu
        elif cpu == prev + 1:
            prev = cpu
        else:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = cpu
    if start is not None:
        parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


# --- topology parsing -------------------------------------------------------
# Returns (cores, info): cores is None when the topology is *unknown*
# (missing facts -> no advice), and raises on malformed/contradictory facts.

def _parse_topology(topology):
    info = {"platform": None, "known": False, "unknown_reason": None}
    if topology is None:
        info["unknown_reason"] = "topology not provided"
        return None, info
    _check_keys(topology, _TOPOLOGY_KEYS, "topology")
    platform = topology.get("platform")
    if platform is not None:
        platform = _text(platform, "topology platform").lower()
        info["platform"] = platform
    for key in ("logical", "physical"):
        if topology.get(key) is not None:
            _int(topology[key], f"topology {key}", maximum=MAX_CPUS)
    if platform != "linux":
        info["unknown_reason"] = (
            "platform unknown" if platform is None
            else f"platform {platform!r} is not linux")
        return None, info
    raw = topology.get("cpus")
    if raw is None:
        info["unknown_reason"] = ("cpu core/socket/numa map unknown "
                                  "(counts alone cannot prove SMT/NUMA layout)")
        return None, info
    rows = _rows(raw, "topology cpus", MAX_CPUS)
    if not rows:
        info["unknown_reason"] = "cpu list is empty"
        return None, info

    seen, cores = set(), {}
    for row in rows:
        _check_keys(row, _CPU_KEYS, "cpu")
        cpu_id = _int(row.get("id"), "cpu id")
        if cpu_id in seen:
            _fail(f"duplicate cpu {cpu_id}")
        seen.add(cpu_id)
        for field in ("core", "socket", "numa_node"):
            if row.get(field) is None:
                info["unknown_reason"] = f"cpu {cpu_id}: {field} unknown"
                return None, info
            _int(row[field], f"cpu {cpu_id} {field}")
        online = _bool(row.get("online", True), f"cpu {cpu_id} online")
        key = (row["socket"], row["core"])
        core = cores.setdefault(key, {"socket": key[0], "core": key[1],
                                      "numa_node": row["numa_node"],
                                      "cpus": [], "offline_cpus": []})
        if core["numa_node"] != row["numa_node"]:
            _fail(f"core socket={key[0]} core={key[1]} split across "
                  f"NUMA nodes {core['numa_node']} and {row['numa_node']}")
        core["cpus" if online else "offline_cpus"].append(cpu_id)
    if topology.get("logical") is not None \
            and topology["logical"] != len(rows):
        _fail("topology logical count disagrees with the cpu list")
    if topology.get("physical") is not None \
            and topology["physical"] != len(cores):
        _fail("topology physical count disagrees with the cpu list")
    for core in cores.values():
        core["cpus"].sort()
        core["offline_cpus"].sort()
    ordered = sorted(cores.values(),
                     key=lambda c: (c["numa_node"], c["socket"], c["core"]))
    info.update(known=True, logical=len(rows), physical=len(ordered),
                sockets=len({c["socket"] for c in ordered}),
                numa_nodes=len({c["numa_node"] for c in ordered}),
                offline_cpus=sum(len(c["offline_cpus"]) for c in ordered))
    return ordered, info


# --- worker parsing ---------------------------------------------------------

def _parse_workers(rows):
    workers, seen = [], set()
    for index, row in enumerate(_rows(rows, "workers", MAX_WORKERS)):
        _check_keys(row, _WORKER_KEYS, "worker")
        wid = _text(row.get("id"), "worker id")
        if wid in seen:
            _fail(f"duplicate worker {wid!r}")
        seen.add(wid)
        kind = row.get("kind", "worker")
        if kind not in WORKER_KINDS:
            _fail(f"worker {wid}: unknown kind {kind!r}")
        state = row.get("state", "pending")
        if state not in WORKER_STATES:
            _fail(f"worker {wid}: unknown state {state!r}")
        models = []
        if row.get("model") is not None:
            models.append(_text(row["model"], f"worker {wid} model"))
        for model in _rows(row.get("models", []), f"worker {wid} models", 64):
            models.append(_text(model, f"worker {wid} model"))
        if len(set(models)) != len(models):
            _fail(f"worker {wid}: duplicate models")
        for model in models:
            if is_cloud_model_id(model):
                _fail(f"worker {wid}: model {model!r} is cloud-backed and "
                      "refused for the local lane")
        for field in ("node_id", "provider"):
            if row.get(field) is not None:
                _text(row[field], f"worker {wid} {field}")
        strict = _bool(row.get("strict_numa", False),
                       f"worker {wid} strict_numa")
        preferred = row.get("numa_node")
        if preferred is not None:
            _int(preferred, f"worker {wid} numa_node")
        elif strict:
            _fail(f"worker {wid}: strict_numa needs a numa_node preference")
        if row.get("socket") is not None:
            _int(row["socket"], f"worker {wid} socket")
        current = row.get("current_cpus")
        if current is not None:
            current = [_int(c, f"worker {wid} current cpu")
                       for c in _rows(current, f"worker {wid} current_cpus",
                                      MAX_CPUS)]
            if len(set(current)) != len(current):
                _fail(f"worker {wid}: duplicate current_cpus")
            current.sort()
        lease = row.get("lease")
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"worker {wid} lease")
            _text(lease.get("lease_id"), f"worker {wid} lease_id")
            _text(lease.get("node"), f"worker {wid} lease node")
            if lease.get("worker_id") is not None \
                    and lease["worker_id"] != wid:
                _fail(f"worker {wid}: lease worker_id mismatch")
            if lease.get("lease_until") is not None:
                _text(lease["lease_until"], f"worker {wid} lease_until")
            if "lease_until_ts" not in lease:
                _fail(f"worker {wid}: lease_until_ts is required to prove "
                      "liveness")
            _number(lease["lease_until_ts"], f"worker {wid} lease_until_ts")
        if state == "leased" and lease is None:
            _fail(f"worker {wid}: leased without a lease record")
        if state != "leased" and lease is not None:
            _fail(f"worker {wid}: lease record on a {state} worker")
        if state != "leased" and current:
            _fail(f"worker {wid}: current_cpus on a {state} worker "
                  "(stale affinity is not advice)")
        workers.append({
            "id": wid, "kind": kind, "index": index, "state": state,
            "threads": _int(row.get("threads", 1), f"worker {wid} threads",
                            minimum=1, maximum=MAX_THREADS),
            "numa_node": preferred, "socket": row.get("socket"),
            "strict_numa": strict, "current_cpus": current or [],
            "lease": lease, "models": models,
        })
    return workers


# --- adapters (existing megacook shapes -> planner rows) --------------------

def topology_from_resources(facts):
    """Adapt ``resources.detect`` facts.  Counts only: the planner will
    (correctly) refuse to pin from this alone."""
    if not isinstance(facts, dict):
        _fail("resources facts must be a dict")
    cpu = facts.get("cpu")
    if not isinstance(cpu, dict):
        _fail("resources facts need a cpu dict")
    platform = facts.get("platform")
    if platform is not None:
        platform = _text(platform, "resources platform").lower()
    out = {"platform": platform, "cpus": None}
    for key in ("logical", "physical"):
        if cpu.get(key) is not None:
            out[key] = _int(cpu[key], f"resources cpu {key}",
                            maximum=MAX_CPUS)
    return out


def _lscpu_int(value, field):
    if value == "-":
        return None
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    return _int(value, field)


def topology_from_lscpu(data):
    """Adapt ``lscpu --json --extended=CPU,CORE,SOCKET,NODE,ONLINE`` output.

    util-linux renders values as strings ("0", "yes") in some versions and
    numbers/booleans in others; both are accepted here, at the parsing edge.
    A missing/null node stays unknown and the planner fails closed on it.
    """
    if not isinstance(data, dict) or set(data) - {"cpus"}:
        _fail("lscpu data must be a dict with a cpus list")
    cpus = []
    for row in _rows(data.get("cpus"), "lscpu cpus", MAX_CPUS):
        _check_keys(row, {"cpu", "core", "socket", "node", "online"},
                    "lscpu cpu")
        online = row.get("online", True)
        if isinstance(online, str):
            if online.lower() not in ("yes", "no"):
                _fail("lscpu online must be yes/no")
            online = online.lower() == "yes"
        cpus.append({
            "id": _int(_lscpu_int(row.get("cpu"), "lscpu cpu"), "lscpu cpu"),
            "core": None if row.get("core") is None
                    else _lscpu_int(row["core"], "lscpu core"),
            "socket": None if row.get("socket") is None
                      else _lscpu_int(row["socket"], "lscpu socket"),
            "numa_node": None if row.get("node") is None
                         else _lscpu_int(row["node"], "lscpu node"),
            "online": _bool(online, "lscpu online"),
        })
    return {"platform": "linux", "logical": len(cpus), "cpus": cpus}


def workers_from_local_models(section, *, threads_per_model):
    """Adapt a normalised ``local_models`` section: one row per endpoint
    process.  Thread count is the caller's explicit choice, never guessed."""
    threads = _int(threads_per_model, "threads_per_model",
                   minimum=1, maximum=MAX_THREADS)
    if not isinstance(section, dict):
        _fail("local_models section must be a dict")
    if not _bool(section.get("enabled", False), "local_models enabled"):
        return []
    rows = []
    for ep in _rows(section.get("endpoints", []), "local_models endpoints",
                    MAX_WORKERS):
        if not isinstance(ep, dict):
            _fail("local_models endpoint must be a dict")
        models = [_text(m, "endpoint model")
                  for m in _rows(ep.get("models", []), "endpoint models", 64)]
        for model in models:
            if is_cloud_model_id(model):
                _fail(f"local model {model!r} is cloud-backed and refused "
                      "for the local lane")
        rows.append({"id": _text(ep.get("provider"), "endpoint provider"),
                     "kind": "local_model", "threads": threads,
                     "provider": ep.get("provider"), "models": models})
    return rows


def workers_from_target(target, *, threads_per_worker=1, prefix="worker"):
    """Adapt an autoscaler decision (or a bare count) to worker rows."""
    if isinstance(target, dict):
        if "target_workers" not in target:
            _fail("autoscaler decision needs target_workers")
        target = target["target_workers"]
    count = _int(target, "target_workers", maximum=MAX_WORKERS)
    threads = _int(threads_per_worker, "threads_per_worker",
                   minimum=1, maximum=MAX_THREADS)
    prefix = _text(prefix, "worker prefix")
    return [{"id": f"{prefix}-{i + 1}", "kind": "worker", "threads": threads}
            for i in range(count)]


# --- planner ------------------------------------------------------------------

def _core_ref(core, cpus, siblings):
    return {"socket": core["socket"], "core": core["core"],
            "numa_node": core["numa_node"], "cpus": cpus,
            "sibling_cpus": siblings}


def _reserve_row(cores):
    cpus = sorted(c["cpus"][0] for c in cores)
    siblings = sorted(cpu for c in cores for cpu in c["cpus"][1:])
    return {"cpus": cpus, "cpulist": _cpulist(cpus), "sibling_cpus": siblings,
            "physical_cores": [_core_ref(c, c["cpus"][:1], c["cpus"][1:])
                               for c in cores],
            "numa_nodes": sorted({c["numa_node"] for c in cores})}


_EMPTY_RESERVE = {"cpus": [], "cpulist": "", "sibling_cpus": [],
                  "physical_cores": [], "numa_nodes": []}


def plan_cpu_affinity(topology, workers, *, now=None, reserve_system_cores=1,
                      reserve_router_cores=1, allow_cross_numa=False,
                      allow_smt_sharing=False, kill_switch_active=False):
    """Plan CPU pinning.  Pure: inputs are never mutated.

    ``now`` (epoch seconds) is required iff any worker is leased, so lease
    liveness is proven rather than assumed.  See the module docstring for
    the model and the fail-closed rules.
    """
    kill = _bool(kill_switch_active, "kill_switch_active")
    cross = _bool(allow_cross_numa, "allow_cross_numa")
    smt = _bool(allow_smt_sharing, "allow_smt_sharing")
    reserve_system = _int(reserve_system_cores, "reserve_system_cores",
                          maximum=MAX_RESERVE)
    reserve_router = _int(reserve_router_cores, "reserve_router_cores",
                          maximum=MAX_RESERVE)
    if now is not None:
        now = _number(now, "now")
    cores, topo_info = _parse_topology(topology)
    parsed = _parse_workers(workers)

    pinned, pending, skipped, violations = [], [], [], []
    live_unknown = False
    for w in parsed:
        if w["state"] in ("done", "failed"):
            skipped.append({"worker_id": w["id"],
                            "reason": f"terminal_{w['state']}"})
        elif w["state"] == "leased":
            if now is None:
                _fail("now is required to prove whether leases are live")
            if float(w["lease"]["lease_until_ts"]) > now:
                pinned.append(w)
            else:
                pending.append(w)  # expired: plannable again
        else:
            pending.append(w)
    # Largest first packs best (a model needing a whole node is placed
    # before single-thread workers fragment it); input order breaks ties.
    pending.sort(key=lambda w: (-w["threads"], w["index"]))

    def deferred_all(reason):
        return [{"worker_id": w["id"], "kind": w["kind"],
                 "threads": w["threads"], "reason": reason}
                for w in pending]

    def finish(verdict, assignments, deferred, reserved, numa_rows, summary):
        return {
            "verdict": verdict,
            "topology": topo_info,
            "assignments": assignments,
            "pinned": [_pinned_row(w, cores) for w in pinned],
            "deferred": deferred,
            "skipped": skipped,
            "violations": list({(v["worker_id"], v["reason"]): v
                                for v in violations}.values()),
            "warnings": [warn for a in assignments for warn in a.pop("_warn")],
            "reserved": reserved,
            "numa": numa_rows,
            "summary": summary,
            "kill_switch_active": kill,
        }

    empty_reserved = {"system": dict(_EMPTY_RESERVE),
                      "router": dict(_EMPTY_RESERVE), "shortfall": 0}
    if cores is None:
        for w in pinned:
            if not w["current_cpus"]:
                violations.append({"worker_id": w["id"],
                                   "reason": "unknown_current_affinity"})
        return finish("unknown_topology", [], deferred_all("unknown_topology"),
                      empty_reserved, [],
                      {"logical_cpus": None, "physical_cores": None,
                       "sockets": None, "numa_nodes": None,
                       "offline_cpus": None, "usable_physical_cores": 0,
                       "demand_physical_cores":
                           sum(w["threads"] for w in pending),
                       "oversubscription_ratio": None})

    by_cpu = {}
    for core in cores:
        for cpu in core["cpus"] + core["offline_cpus"]:
            by_cpu[cpu] = core
    usable = [c for c in cores if c["cpus"]]

    # Live workers: report in place, find violations, mark cores to avoid.
    live_cores, live_cpu_owner = set(), {}
    for w in pinned:
        touched = []
        if not w["current_cpus"]:
            live_unknown = True
            violations.append({"worker_id": w["id"],
                               "reason": "unknown_current_affinity"})
        for cpu in w["current_cpus"]:
            core = by_cpu.get(cpu)
            if core is None:
                live_unknown = True
                violations.append({"worker_id": w["id"],
                                   "reason": "unknown_cpu"})
                continue
            if cpu in core["offline_cpus"]:
                violations.append({"worker_id": w["id"],
                                   "reason": "offline_cpu"})
            if cpu in live_cpu_owner:
                violations.append({"worker_id": w["id"],
                                   "reason": "shared_cpu"})
            live_cpu_owner.setdefault(cpu, w["id"])
            if (core["socket"], core["core"]) not in \
                    {(c["socket"], c["core"]) for c in touched}:
                touched.append(core)
        w["_touched"] = touched
        live_cores.update((c["socket"], c["core"]) for c in touched)
        if len({c["numa_node"] for c in touched}) > 1:
            violations.append({"worker_id": w["id"],
                               "reason": "cross_numa_span"})
    for w in pinned:  # SMT sharing: sibling of another live worker's cpu
        mine = set(w["current_cpus"])
        for core in w["_touched"]:
            siblings = set(core["cpus"] + core["offline_cpus"]) - mine
            if any(cpu in live_cpu_owner and live_cpu_owner[cpu] != w["id"]
                   for cpu in siblings):
                violations.append({"worker_id": w["id"],
                                   "reason": "smt_sibling_sharing"})
                break

    if live_unknown:
        # Contention with a live worker cannot be disproven: no new pinning
        # advice of any kind, reserves included.
        summary = _summary(topo_info, usable, 0, live_cores, pending)
        return finish("live_affinity_unknown", [],
                      deferred_all("live_affinity_unknown"),
                      empty_reserved, _numa_rows(cores, set(), live_cores, {}),
                      summary)

    # Reserves first: system, then router, lowest cores first (housekeeping
    # conventionally sits at the start of the first node).
    system_cores = usable[:reserve_system]
    router_cores = usable[reserve_system:reserve_system + reserve_router]
    shortfall = (reserve_system - len(system_cores)) \
        + (reserve_router - len(router_cores))
    reserved_keys = {(c["socket"], c["core"])
                     for c in system_cores + router_cores}
    for w in pinned:
        if any((c["socket"], c["core"]) in reserved_keys
               for c in w["_touched"]):
            violations.append({"worker_id": w["id"],
                               "reason": "reserved_core_overlap"})
    reserved = {"system": _reserve_row(system_cores),
                "router": _reserve_row(router_cores), "shortfall": shortfall}

    free = [c for c in usable
            if (c["socket"], c["core"]) not in reserved_keys
            and (c["socket"], c["core"]) not in live_cores]
    spare = {}  # (socket, core) -> sibling logicals held by an assignment
    assigned_cores = {}  # (socket, core) -> core, for NUMA accounting
    assignments, deferred = [], []

    def scopes(worker, pool, units):
        """Candidate placements from ``pool``, best first.  ``units`` maps a
        scope's cores to how many threads it can host."""
        pref = worker["numa_node"]
        groups = {}
        for core in pool:
            groups.setdefault((core["numa_node"], core["socket"]),
                              []).append(core)
        by_numa = {}
        for core in pool:
            by_numa.setdefault(core["numa_node"], []).append(core)
        candidates = []
        for (node, _socket), group in groups.items():
            if worker["strict_numa"] and node != pref:
                continue
            candidates.append((node, _socket, False, group))
        for node, group in by_numa.items():
            if worker["strict_numa"] and node != pref:
                continue
            if len({c["socket"] for c in group}) > 1:
                candidates.append((node, None, True, group))
        if cross and not worker["strict_numa"] and len(by_numa) > 1:
            candidates.append((None, None, True, list(pool)))
        ranked = []
        for node, socket, cross_socket, group in candidates:
            capacity = units(group)
            if capacity < worker["threads"]:
                continue
            ranked.append(((pref is not None and node != pref,
                            worker["socket"] is not None
                            and socket != worker["socket"],
                            node is None, cross_socket,
                            capacity - worker["threads"],
                            -1 if node is None else node), group))
        return [group for _key, group in sorted(ranked, key=lambda r: r[0])]

    for w in pending:
        if kill:
            deferred.append({"worker_id": w["id"], "kind": w["kind"],
                             "threads": w["threads"],
                             "reason": "kill_switch_active"})
            continue
        chosen, smt_used = None, []
        for group in scopes(w, free, len):
            chosen = group[:w["threads"]]
            break
        if chosen is None and smt:
            # Second pass: spare SMT siblings of already-assigned cores may
            # host one thread each (never reserved/live cores' siblings).
            free_keys = {(c["socket"], c["core"]) for c in free}
            pool = free + [c for c in usable
                           if spare.get((c["socket"], c["core"]))]

            def units(group):
                return sum(1 for c in group
                           if (c["socket"], c["core"]) in free_keys
                           or spare.get((c["socket"], c["core"])))

            for group in scopes(w, pool, units):
                chosen = [c for c in group
                          if (c["socket"], c["core"]) in free_keys]
                chosen = chosen[:w["threads"]]
                need = w["threads"] - len(chosen)
                for core in group:
                    if not need:
                        break
                    held = spare.get((core["socket"], core["core"]), [])
                    if held:
                        smt_used.append((core, held[0]))
                        need -= 1
                if need:
                    chosen, smt_used = None, []
                    continue
                break
        if chosen is None:
            deferred.append({"worker_id": w["id"], "kind": w["kind"],
                             "threads": w["threads"],
                             "reason": _defer_reason(w, free, spare, cross, smt)})
            continue
        for core in chosen:
            free.remove(core)
            assigned_cores[(core["socket"], core["core"])] = core
            if len(core["cpus"]) > 1:
                spare[(core["socket"], core["core"])] = core["cpus"][1:]
        for core, cpu in smt_used:
            spare[(core["socket"], core["core"])].remove(cpu)
        assignments.append(_assignment_row(w, chosen, smt_used,
                                           len(assignments)))

    consumed = {cpu for a in assignments if a["smt_shared"]
                for cpu in a["cpus"]}
    for a in assignments:
        a["sibling_cpus"] = [c for c in a["sibling_cpus"]
                             if c not in consumed]
        for ref in a["physical_cores"]:
            ref["sibling_cpus"] = [c for c in ref["sibling_cpus"]
                                   if c not in consumed]
    verdict = "kill_switch_active" if kill else (
        "oversubscribed" if deferred or shortfall else "ok")
    summary = _summary(topo_info, usable, len(reserved_keys), live_cores,
                       pending)
    return finish(verdict, assignments, deferred, reserved,
                  _numa_rows(cores, reserved_keys, live_cores, assigned_cores),
                  summary)


def _defer_reason(worker, free, spare, cross, smt):
    threads = worker["threads"]
    if worker["strict_numa"] and len(free) >= threads:
        return "preferred_numa_unavailable"
    if not cross and len(free) >= threads:
        return "cross_numa_required"
    held_siblings = sum(len(v) for v in spare.values())
    if len(free) + held_siblings >= threads:
        # With SMT sharing allowed, only NUMA scoping can still block it.
        return "cross_numa_required" if smt and not cross \
            else "smt_sibling_contention"
    return "insufficient_physical_cores"


def _assignment_row(worker, cores, smt_used, order):
    refs = [_core_ref(c, c["cpus"][:1], c["cpus"][1:]) for c in cores]
    refs += [_core_ref(c, [cpu], []) for c, cpu in smt_used]
    refs.sort(key=lambda r: (r["numa_node"], r["socket"], r["core"]))
    cpus = sorted(cpu for r in refs for cpu in r["cpus"])
    siblings = sorted(cpu for r in refs for cpu in r["sibling_cpus"])
    nodes = sorted({r["numa_node"] for r in refs})
    warnings = []
    if len(nodes) > 1:
        warnings.append({"worker_id": worker["id"], "reason": "cross_numa"})
    if len({r["socket"] for r in refs}) > 1 and len(nodes) == 1:
        warnings.append({"worker_id": worker["id"], "reason": "cross_socket"})
    if smt_used:
        warnings.append({"worker_id": worker["id"], "reason": "smt_shared"})
    preference_met = None
    if worker["numa_node"] is not None:
        preference_met = nodes == [worker["numa_node"]]
        if not preference_met:
            warnings.append({"worker_id": worker["id"],
                             "reason": "numa_preference_not_met"})
    return {
        "worker_id": worker["id"], "kind": worker["kind"],
        "threads": worker["threads"], "order": order,
        "cpus": cpus, "cpulist": _cpulist(cpus), "sibling_cpus": siblings,
        "physical_cores": refs, "numa_nodes": nodes,
        "sockets": sorted({r["socket"] for r in refs}),
        "cross_numa": len(nodes) > 1, "smt_shared": bool(smt_used),
        "preference_met": preference_met, "_warn": warnings,
    }


def _pinned_row(worker, cores):
    touched = worker.get("_touched", [])
    return {
        "worker_id": worker["id"], "kind": worker["kind"],
        "cpus": list(worker["current_cpus"]),
        "cpulist": _cpulist(worker["current_cpus"]),
        "physical_cores": [
            {"socket": c["socket"], "core": c["core"],
             "numa_node": c["numa_node"],
             "cpus": sorted(cpu for cpu in worker["current_cpus"]
                            if cpu in c["cpus"] + c["offline_cpus"])}
            for c in touched],
        "numa_nodes": sorted({c["numa_node"] for c in touched}),
        "lease_id": worker["lease"]["lease_id"],
        "node": worker["lease"]["node"],
    }


def _numa_rows(cores, reserved_keys, live_cores, assigned_cores):
    rows = {}
    for core in cores:
        row = rows.setdefault(core["numa_node"], {
            "numa_node": core["numa_node"], "physical_cores": 0,
            "reserved_physical_cores": 0, "live_physical_cores": 0,
            "assigned_physical_cores": 0, "free_physical_cores": 0})
        if not core["cpus"]:
            continue
        key = (core["socket"], core["core"])
        row["physical_cores"] += 1
        if key in reserved_keys:
            row["reserved_physical_cores"] += 1
        elif key in live_cores:
            row["live_physical_cores"] += 1
        elif key in assigned_cores:
            row["assigned_physical_cores"] += 1
        else:
            row["free_physical_cores"] += 1
    return [rows[node] for node in sorted(rows)]


def _summary(topo_info, usable, reserved_count, live_cores, pending):
    usable_count = len(usable) - reserved_count
    demand = len(live_cores) + sum(w["threads"] for w in pending)
    return {
        "logical_cpus": topo_info["logical"],
        "physical_cores": topo_info["physical"],
        "sockets": topo_info["sockets"],
        "numa_nodes": topo_info["numa_nodes"],
        "offline_cpus": topo_info["offline_cpus"],
        "usable_physical_cores": usable_count,
        "demand_physical_cores": demand,
        "oversubscription_ratio":
            round(demand / usable_count, 4) if usable_count > 0 else None,
    }
