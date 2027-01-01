"""Replica anti-affinity placement: spread replicas so one failure loses few.

Composes shapes megacook already produces, locally and privately (no network,
no files, no spend):

* heartbeat peers      -- nodes carry ``node_id`` / ``peer_status``
                          (healthy/degraded/down/unknown/disabled/local);
* failure domains      -- each node may name a ``failure_domain`` (or
                          ``domain``).  A missing/null domain is *unknown*:
                          every unknown-domain node is treated as sharing
                          one worst-case domain and flagged, never assumed
                          independent;
* remote_queue leases  -- replicas may carry ``lease_status`` /
                          ``lease_until_ts``, or a top-level ``leases`` list
                          in the queue-status ``active`` shape
                          (``job_id``, ``node``, ``worker_id``,
                          ``lease_until``, ``attempt``).  A live lease, and
                          a lease whose liveness cannot be proven (no
                          ``now_ts``, no expiry, explicit ``unknown``), is
                          never moved;
* routing proven-free  -- a node is a placement target only when
                          ``proven_free`` is exactly ``True`` and its peer
                          status is healthy/local.  Anything else is never
                          a target (the GBP0 wall is not weakened here).

Given current replica placement the planner reports, for the current and
the projected placement: the most replicas a single node failure and a
single domain failure can lose (overall and per group), every anti-affinity
violation, and a *provably minimal* set of moves for movable replicas
(expired/no lease) that respects per-group per-node and per-domain limits
and node capacities.  Minimality is exact, not greedy: placement is a
min-cost max-flow over group -> domain -> node, where units that keep a
replica on its current node cost 0 and displaced units cost 1 move
(replicas of one group are interchangeable apart from where they sit, so
the aggregate optimum is realisable replica-by-replica).  The objective
is lexicographic: place as many replicas as possible, then as many
already-running replicas as possible (rescuing one off a bad node beats
placing a brand-new replica), then move as few as possible.  Fixed
live/unknown-lease replicas keep occupying their node/domain/capacity;
if they alone break a limit the residual violation is reported and the
replica is listed as blocked rather than moved.

Input (JSON object)::

    {"now_ts": 1700000000, "max_per_node": 1, "max_per_domain": 1,
     "nodes": [{"node_id": "rig-a", "failure_domain": "house",
                "peer_status": "healthy", "proven_free": true,
                "capacity": 4}],
     "replicas": [{"id": "w1", "group": "workers", "node": "rig-a",
                   "lease_status": "expired"}],
     "leases": [{"job_id": "w2", "node": "rig-a",
                 "lease_until": "2023-11-14T22:20:00Z", "attempt": 1}]}

Output contains ids and counts only -- no prompts, worker/lease ids, or
free text from the input is echoed.  CLI::

    python -m megacook.anti_affinity_flow --json < placement.json

Exit 0 with the report (violations are data, not an error); exit 2 on any
malformed input.  Linux, standard library only.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import sys
from datetime import datetime, timezone

MAX_INPUT_BYTES = 262_144
MAX_NODES = 32
MAX_REPLICAS = 64
MAX_LEASES = 64
MAX_ID_LEN = 128
MAX_COUNT = 64
MAX_TS = 4_102_444_800  # 2100-01-01 UTC, matching heartbeat's sanity cap
_MOVE_COST = 1_000_000  # >> any total secondary (rank/slot) cost: <=64*~96

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_PEER_STATUSES = ("healthy", "degraded", "down", "unknown", "disabled", "local")
_ELIGIBLE_STATUSES = frozenset({"healthy", "local"})
# Lease restrictiveness: live/unknown replicas are never moved.
_LEASE_RANK = {"none": 0, "expired": 1, "unknown": 2, "live": 3}
_LEASE_ALIASES = {
    "live": "live", "leased": "live", "active": "live",
    "expired": "expired", "none": "none", "pending": "none",
    "unknown": "unknown",
}

_TOP_KEYS = {"nodes", "replicas", "leases", "max_per_node", "max_per_domain",
             "now_ts", "now"}
_NODE_KEYS = {"id", "node_id", "domain", "failure_domain", "peer_status",
              "status", "proven_free", "capacity"}
_REPLICA_KEYS = {"id", "replica_id", "group", "service", "node", "node_id",
                 "lease_status", "lease_until_ts", "state"}
_LEASE_KEYS = {"id", "job_id", "replica_id", "node", "node_id", "worker_id",
               "lease_id", "lease_until_ts", "lease_until", "state",
               "lease_status", "attempt"}


class AntiAffinityError(ValueError):
    """Malformed input.  Carries a schema field path, never input values."""

    def __init__(self, field):
        super().__init__(field)
        self.field = field


def _fail(field):
    raise AntiAffinityError(field)


def _check_keys(obj, allowed, field):
    if not isinstance(obj, dict):
        _fail(field)
    for key in obj:
        if not isinstance(key, str) or key not in allowed:
            _fail(field)


def _alias(obj, names, field):
    """Value of the first present alias; conflicting aliases are an error."""
    found = [obj[name] for name in names if name in obj]
    if not found:
        return None, False
    if any(type(value) is not type(found[0]) or value != found[0]
           for value in found[1:]):
        _fail(field)
    return found[0], True


def _id(value, field):
    if not isinstance(value, str) or not _ID_RE.match(value):
        _fail(field)
    return value


def _count(value, field, low, high=MAX_COUNT):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not low <= value <= high:
        _fail(field)
    return value


def _ts(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or not 0 <= value <= MAX_TS:
        _fail(field)
    return float(value)


def _iso_ts(value, field):
    if not isinstance(value, str) or len(value) > 40:
        _fail(field)
    text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        _fail(field)
    if moment.tzinfo is None:
        _fail(field)
    return _ts(moment.astimezone(timezone.utc).timestamp(), field)


def _lease_class(explicit, until, now, field):
    """Most restrictive reading of every lease signal present.

    Fail closed: anything that might still be live is ``live``/``unknown``
    and therefore immovable; only a lease proven expired (or absent) moves.
    """
    rank = 0
    if explicit is not None:
        if not isinstance(explicit, str) or explicit not in _LEASE_ALIASES:
            _fail(field)
        rank = max(rank, _LEASE_RANK[_LEASE_ALIASES[explicit]])
    if until is not None:
        if now is None:
            rank = max(rank, _LEASE_RANK["unknown"])
        elif until > now:
            rank = max(rank, _LEASE_RANK["live"])
        else:
            rank = max(rank, _LEASE_RANK["expired"])
    return next(name for name, value in _LEASE_RANK.items() if value == rank)


def _validate(payload):
    _check_keys(payload, _TOP_KEYS, "$")
    now_raw, has_now = _alias(payload, ("now_ts", "now"), "now_ts")
    now = _ts(now_raw, "now_ts") if has_now else None
    limits = {
        "max_per_node": _count(payload.get("max_per_node", 1), "max_per_node", 1),
        "max_per_domain": _count(payload.get("max_per_domain", 1),
                                 "max_per_domain", 1),
    }
    raw_nodes = payload.get("nodes")
    raw_replicas = payload.get("replicas")
    raw_leases = payload.get("leases", [])
    if not isinstance(raw_nodes, list) or len(raw_nodes) > MAX_NODES:
        _fail("nodes")
    if not isinstance(raw_replicas, list) or len(raw_replicas) > MAX_REPLICAS:
        _fail("replicas")
    if not isinstance(raw_leases, list) or len(raw_leases) > MAX_LEASES:
        _fail("leases")

    nodes = {}
    for i, raw in enumerate(raw_nodes):
        field = f"nodes[{i}]"
        _check_keys(raw, _NODE_KEYS, field)
        node_id, present = _alias(raw, ("id", "node_id"), field + ".id")
        if not present:
            _fail(field + ".id")
        node_id = _id(node_id, field + ".id")
        if node_id in nodes:
            _fail(field + ".id")
        domain, has_domain = _alias(raw, ("failure_domain", "domain"),
                                    field + ".failure_domain")
        if has_domain and domain is not None:
            domain = _id(domain, field + ".failure_domain")
        else:
            domain = None  # unknown: one shared worst-case domain
        status, has_status = _alias(raw, ("peer_status", "status"),
                                    field + ".peer_status")
        if has_status and status not in _PEER_STATUSES:
            _fail(field + ".peer_status")
        proven_free = raw.get("proven_free", False)
        if not isinstance(proven_free, bool):
            _fail(field + ".proven_free")
        capacity = raw.get("capacity")
        if capacity is not None:
            capacity = _count(capacity, field + ".capacity", 0)
        nodes[node_id] = {
            "id": node_id, "domain": domain,
            "status": status if has_status else "unknown",
            "proven_free": proven_free, "capacity": capacity,
        }

    replicas = {}
    for i, raw in enumerate(raw_replicas):
        field = f"replicas[{i}]"
        _check_keys(raw, _REPLICA_KEYS, field)
        replica_id, present = _alias(raw, ("id", "replica_id"), field + ".id")
        if not present:
            _fail(field + ".id")
        replica_id = _id(replica_id, field + ".id")
        if replica_id in replicas:
            _fail(field + ".id")
        group, has_group = _alias(raw, ("group", "service"), field + ".group")
        group = _id(group, field + ".group") if has_group else "default"
        node_id, has_node = _alias(raw, ("node", "node_id"), field + ".node")
        if has_node and node_id is not None:
            node_id = _id(node_id, field + ".node")
        else:
            node_id = None
        until = raw.get("lease_until_ts")
        if until is not None:
            until = _ts(until, field + ".lease_until_ts")
        explicit = raw.get("lease_status")
        state = raw.get("state")
        if state is not None:
            if state == "leased":
                explicit = explicit if explicit is not None else "unknown"
                # A leased job with a proven-past expiry is expired; the
                # timestamp signal below can only raise restrictiveness,
                # so drop the placeholder when expiry is decidable.
                if until is not None and now is not None:
                    explicit = raw.get("lease_status")
            elif state == "pending":
                explicit = explicit if explicit is not None else "none"
            else:  # done/failed/anything else is not a live replica
                _fail(field + ".state")
        replicas[replica_id] = {
            "id": replica_id, "group": group, "node": node_id,
            "lease": _lease_class(explicit, until, now,
                                  field + ".lease_status"),
        }

    for i, raw in enumerate(raw_leases):
        field = f"leases[{i}]"
        _check_keys(raw, _LEASE_KEYS, field)
        replica_id, present = _alias(raw, ("replica_id", "job_id", "id"),
                                     field + ".replica_id")
        if not present:
            _fail(field + ".replica_id")
        replica = replicas.get(_id(replica_id, field + ".replica_id"))
        if replica is None:
            _fail(field + ".replica_id")
        for name in ("worker_id", "lease_id"):
            if raw.get(name) is not None:
                _id(raw[name], f"{field}.{name}")  # validated, never echoed
        if raw.get("attempt") is not None:
            _count(raw["attempt"], field + ".attempt", 0, 10_000)
        node_id, has_node = _alias(raw, ("node", "node_id"), field + ".node")
        if has_node and node_id is not None:
            node_id = _id(node_id, field + ".node")
            if replica["node"] is None:
                replica["node"] = node_id
            elif replica["node"] != node_id:
                _fail(field + ".node")
        until = raw.get("lease_until_ts")
        if until is not None:
            until = _ts(until, field + ".lease_until_ts")
        iso_until, has_iso = _alias(raw, ("lease_until",), field + ".lease_until")
        if has_iso and iso_until is not None:
            iso_ts = _iso_ts(iso_until, field + ".lease_until")
            if until is not None and iso_ts != until:
                _fail(field + ".lease_until")
            until = iso_ts
        explicit = raw.get("lease_status")
        state = raw.get("state")
        if state is not None:
            if state == "leased":
                if explicit is None and not (until is not None and now is not None):
                    explicit = "unknown"
            elif state in ("pending", "done", "failed"):
                explicit = explicit if explicit is not None else "none"
                until = None if state in ("done", "failed") else until
            else:
                _fail(field + ".state")
        lease = _lease_class(explicit, until, now, field + ".lease_status")
        if _LEASE_RANK[lease] > _LEASE_RANK[replica["lease"]]:
            replica["lease"] = lease

    return now, limits, nodes, replicas


# ------------------------------------------------------------------ flow

class _MinCostFlow:
    """Successive shortest augmenting paths: max flow, then min cost."""

    def __init__(self, size):
        self.graph = [[] for _ in range(size)]

    def add_edge(self, src, dst, cap, cost):
        forward = [dst, cap, cost, None]  # to, remaining cap, cost, reverse
        backward = [src, 0, -cost, forward]
        forward[3] = backward
        self.graph[src].append(forward)
        self.graph[dst].append(backward)
        return forward

    def run(self, source, sink):
        size = len(self.graph)
        potential = [0] * size
        flow = 0
        while True:
            dist = [math.inf] * size
            prev = [None] * size
            dist[source] = 0
            queue = [(0, source)]
            while queue:
                d, node = heapq.heappop(queue)
                if d > dist[node]:
                    continue
                for edge in self.graph[node]:
                    if edge[1] <= 0:
                        continue
                    nd = d + edge[2] + potential[node] - potential[edge[0]]
                    if nd < dist[edge[0]]:
                        dist[edge[0]] = nd
                        prev[edge[0]] = (node, edge)
                        heapq.heappush(queue, (nd, edge[0]))
            if prev[sink] is None:
                return flow
            for node in range(size):
                if dist[node] < math.inf:
                    potential[node] += dist[node]
            augment = math.inf
            node = sink
            while node != source:
                node, edge = prev[node]
                augment = min(augment, edge[1])
            node = sink
            while node != source:
                node, edge = prev[node]
                edge[1] -= augment
                edge[3][1] += augment
            flow += augment


def _eligible(node):
    return node["proven_free"] and node["status"] in _ELIGIBLE_STATUSES


def _domain_key(nodes, node_id):
    """Domain bucket for a placement; unknown node/domain share one bucket."""
    node = nodes.get(node_id) if node_id is not None else None
    return node["domain"] if node is not None else None


def _violations(placement, nodes, limits):
    """placement: list of replica dicts with a resolved ``placed_node``."""
    found = []
    per_group_node = {}
    per_group_domain = {}
    per_node = {}
    for replica in placement:
        node_id = replica["placed_node"]
        if node_id is None:
            continue
        per_node[node_id] = per_node.get(node_id, 0) + 1
        key = (replica["group"], node_id)
        per_group_node[key] = per_group_node.get(key, 0) + 1
        key = (replica["group"], _domain_key(nodes, node_id))
        per_group_domain[key] = per_group_domain.get(key, 0) + 1
        node = nodes.get(node_id)
        base = {"replica_id": replica["id"], "group_id": replica["group"],
                "node_id": node_id}
        if node is None:
            found.append({"code": "unknown_node", **base})
            continue
        if not node["proven_free"]:
            found.append({"code": "not_proven_free", **base})
        if node["status"] not in _ELIGIBLE_STATUSES:
            found.append({"code": "node_not_healthy", **base,
                          "peer_status": node["status"]})
        if node["domain"] is None:
            found.append({"code": "unknown_domain", **base,
                          "unknown_domain": True})
    for (group, node_id), count in per_group_node.items():
        if count > limits["max_per_node"]:
            found.append({"code": "node_over_limit", "group_id": group,
                          "node_id": node_id, "count": count,
                          "limit": limits["max_per_node"]})
    for (group, domain), count in per_group_domain.items():
        if count > limits["max_per_domain"]:
            found.append({"code": "domain_over_limit", "group_id": group,
                          "domain_id": domain, "count": count,
                          "limit": limits["max_per_domain"],
                          "unknown_domain": domain is None})
    for node_id, count in per_node.items():
        node = nodes.get(node_id)
        if node is not None and node["capacity"] is not None \
                and count > node["capacity"]:
            found.append({"code": "capacity_exceeded", "node_id": node_id,
                          "count": count, "limit": node["capacity"]})
    found.sort(key=lambda v: (v["code"], v.get("group_id") or "",
                              v.get("node_id") or "",
                              v.get("replica_id") or "",
                              v.get("domain_id") or ""))
    return found


def _max_lost(placement, nodes):
    per_node = {}
    per_domain = {}
    per_group = {}
    placed = 0
    for replica in placement:
        node_id = replica["placed_node"]
        if node_id is None:
            continue
        placed += 1
        domain = _domain_key(nodes, node_id)
        per_node[node_id] = per_node.get(node_id, 0) + 1
        per_domain[domain] = per_domain.get(domain, 0) + 1
        group = per_group.setdefault(replica["group"],
                                     {"replicas": 0, "node": {}, "domain": {}})
        group["replicas"] += 1
        group["node"][node_id] = group["node"].get(node_id, 0) + 1
        group["domain"][domain] = group["domain"].get(domain, 0) + 1

    def worst(counts):
        if not counts:
            return 0, []
        top = max(counts.values())
        return top, sorted((k for k, v in counts.items() if v == top),
                           key=lambda k: (k is None, k or ""))

    node_top, node_ids = worst(per_node)
    domain_top, domain_ids = worst(per_domain)
    return {
        "placed_replicas": placed,
        "nodes_used": len(per_node),
        "known_domains_used": sum(1 for d in per_domain if d is not None),
        "replicas_on_unknown_domain": per_domain.get(None, 0),
        "max_lost_per_node_failure": {"count": node_top, "node_ids": node_ids},
        "max_lost_per_domain_failure": {
            "count": domain_top, "domain_ids": domain_ids,
            "unknown_domain": None in domain_ids,
        },
        "min_survivors_per_domain_failure": placed - domain_top,
        "per_group": [
            {"group_id": group, "replicas": data["replicas"],
             "max_lost_per_node_failure": worst(data["node"])[0],
             "max_lost_per_domain_failure": worst(data["domain"])[0]}
            for group, data in sorted(per_group.items())
        ],
    }


def plan_anti_affinity(payload):
    """Report violations, worst single-failure loss, and minimal moves."""
    _now, limits, nodes, replicas = _validate(payload)
    replica_list = [replicas[key] for key in sorted(replicas)]
    fixed = [r for r in replica_list if _LEASE_RANK[r["lease"]] >= 2]
    movable = [r for r in replica_list if _LEASE_RANK[r["lease"]] < 2]
    eligible_ids = sorted(nid for nid, n in nodes.items() if _eligible(n))

    # Fixed replicas keep occupying node/domain/capacity budget.
    fixed_group_node = {}
    fixed_group_domain = {}
    fixed_node_load = {}
    for replica in fixed:
        if replica["node"] is None:
            continue
        key = (replica["group"], replica["node"])
        fixed_group_node[key] = fixed_group_node.get(key, 0) + 1
        key = (replica["group"], _domain_key(nodes, replica["node"]))
        fixed_group_domain[key] = fixed_group_domain.get(key, 0) + 1
        fixed_node_load[replica["node"]] = \
            fixed_node_load.get(replica["node"], 0) + 1

    def room(limit, used):
        return max(0, limit - used)

    target_ids = [nid for nid in eligible_ids
                  if nodes[nid]["capacity"] is None
                  or room(nodes[nid]["capacity"],
                          fixed_node_load.get(nid, 0)) > 0]
    rank = {nid: i for i, nid in enumerate(target_ids)}
    groups = sorted({r["group"] for r in movable})
    domains = sorted({nodes[nid]["domain"] for nid in target_ids},
                     key=lambda d: (d is None, d or ""))

    # Node indexing for the flow network.
    index = {}

    def idx(key):
        if key not in index:
            index[key] = len(index) + 2  # 0=source, 1=sink
        return index[key]

    for group in groups:
        idx(("group", group))
        for domain in domains:
            idx(("group_domain", group, domain))
        for nid in target_ids:
            idx(("group_node", group, nid))
    for nid in target_ids:
        idx(("node", nid))
    flow = _MinCostFlow(len(index) + 2)
    current_movable = {}
    for replica in movable:
        if replica["node"] in rank:
            key = (replica["group"], replica["node"])
            current_movable[key] = current_movable.get(key, 0) + 1
    movable_per_group = {}
    for replica in movable:
        counts = movable_per_group.setdefault(replica["group"], [0, 0])
        counts[replica["node"] is None] += 1  # [existing, new]
    slot_edges = {}  # (group, node) -> [(edge, initial_cap)]
    for group in groups:
        existing, new = movable_per_group[group]
        # Tiered supply: units beyond the existing count are new replicas
        # and cost one extra move-tier, so at equal placed count the flow
        # prefers rescuing a running replica over placing a new one, and
        # prefers staying over moving.  See module docstring.
        if existing:
            flow.add_edge(0, idx(("group", group)), existing, 0)
        if new:
            flow.add_edge(0, idx(("group", group)), new, _MOVE_COST)
        for domain in domains:
            cap = room(limits["max_per_domain"],
                       fixed_group_domain.get((group, domain), 0))
            if cap:
                flow.add_edge(idx(("group", group)),
                              idx(("group_domain", group, domain)), cap, 0)
        for nid in target_ids:
            domain = nodes[nid]["domain"]
            cap = room(limits["max_per_node"],
                       fixed_group_node.get((group, nid), 0))
            if not cap:
                continue
            flow.add_edge(idx(("group_domain", group, domain)),
                          idx(("group_node", group, nid)), cap, 0)
            stay = min(current_movable.get((group, nid), 0), cap)
            edges = []
            if stay:
                edges.append((flow.add_edge(idx(("group_node", group, nid)),
                                            idx(("node", nid)), stay,
                                            rank[nid]), stay))
            if cap > stay:
                edges.append((flow.add_edge(idx(("group_node", group, nid)),
                                            idx(("node", nid)), cap - stay,
                                            _MOVE_COST + rank[nid]),
                              cap - stay))
            slot_edges[(group, nid)] = edges
    for nid in target_ids:
        capacity = nodes[nid]["capacity"]
        slots = len(movable) if capacity is None else room(
            capacity, fixed_node_load.get(nid, 0))
        base_load = fixed_node_load.get(nid, 0)
        for slot in range(min(slots, len(movable))):
            # Convex slot costs balance load across nodes (secondary only).
            flow.add_edge(idx(("node", nid)), 1, 1, base_load + slot)
    placed_count = flow.run(0, 1) if movable and target_ids else 0

    # Aggregate slots per (group, node), then realise them replica by
    # replica: stayers first, then displaced existing, then new replicas.
    slots_per_group = {}
    for (group, nid), edges in slot_edges.items():
        used = sum(initial - edge[1] for edge, initial in edges)
        if used:
            slots_per_group.setdefault(group, {})[nid] = used
    assigned = {}  # replica_id -> node_id
    for group in groups:
        slots = dict(slots_per_group.get(group, {}))
        members = [r for r in movable if r["group"] == group]
        remaining = []
        for replica in members:
            if replica["node"] in slots and slots[replica["node"]] > 0:
                slots[replica["node"]] -= 1
                assigned[replica["id"]] = replica["node"]
            else:
                remaining.append(replica)
        open_slots = [nid for nid in sorted(slots)
                      for _ in range(slots[nid])]
        # Existing displaced replicas before brand-new ones: a running
        # replica left on a bad node is worse than a new one unplaced.
        remaining.sort(key=lambda r: (r["node"] is None, r["id"]))
        for replica, nid in zip(remaining, open_slots):
            assigned[replica["id"]] = nid

    current_placement = [dict(r, placed_node=r["node"]) for r in replica_list]
    projected_placement = []
    for replica in replica_list:
        if replica["id"] in assigned:
            placed_node = assigned[replica["id"]]
        else:
            placed_node = replica["node"]  # fixed, or unplaced: stays put
        projected_placement.append(dict(replica, placed_node=placed_node))

    moves = []
    placements = []
    for replica in movable:
        target = assigned.get(replica["id"])
        if target is None:
            continue
        kind = "new" if replica["node"] is None else \
            "stay" if target == replica["node"] else "move"
        entry = {"replica_id": replica["id"], "group_id": replica["group"],
                 "from_node_id": replica["node"], "to_node_id": target,
                 "kind": kind}
        placements.append(entry)
        if kind == "move":
            moves.append({k: entry[k] for k in
                          ("replica_id", "group_id", "from_node_id",
                           "to_node_id")})
    unplaced = sorted(r["id"] for r in movable if r["id"] not in assigned)

    projected_violations = _violations(projected_placement, nodes, limits)
    blocked = set()
    for replica in fixed:
        node_id = replica["node"]
        if node_id is None:
            blocked.add(replica["id"])  # live/unknown lease, nowhere to be
            continue
        node = nodes.get(node_id)
        if node is None or not _eligible(node) \
                or (node["capacity"] is not None
                    and fixed_node_load.get(node_id, 0) > node["capacity"]):
            blocked.add(replica["id"])
        elif fixed_group_node.get((replica["group"], node_id), 0) \
                > limits["max_per_node"] \
                or fixed_group_domain.get(
                    (replica["group"], _domain_key(nodes, node_id)), 0) \
                > limits["max_per_domain"]:
            blocked.add(replica["id"])

    unknown_domain_ids = sorted(nid for nid, n in nodes.items()
                                if n["domain"] is None)
    violations = _violations(current_placement, nodes, limits)
    return {
        "ok": True,
        "private_local_only": True,
        "proven_free_targets_only": True,
        "limits": limits,
        "counts": {
            "nodes": len(nodes),
            "eligible_nodes": len(eligible_ids),
            "unknown_domain_nodes": len(unknown_domain_ids),
            "replicas": len(replica_list),
            "movable_replicas": len(movable),
            "fixed_live_or_unknown_lease_replicas": len(fixed),
            "placed_replicas": placed_count,
            "unplaced_replicas": len(unplaced),
            "moves": len(moves),
            "new_placements": sum(1 for p in placements
                                  if p["kind"] == "new"),
            "violations": len(violations),
            "projected_violations": len(projected_violations),
        },
        "eligible_node_ids": eligible_ids,
        "unknown_domain_node_ids": unknown_domain_ids,
        "current": _max_lost(current_placement, nodes),
        "projected": _max_lost(projected_placement, nodes),
        "violations": violations,
        "projected_violations": projected_violations,
        "placements": placements,
        "moves": moves,
        "minimal_moves": len(moves),
        "minimal_moves_proven": True,
        "unplaced_replica_ids": unplaced,
        "blocked_fixed_replica_ids": sorted(blocked),
        "fully_fixable": not projected_violations and not unplaced
        and not blocked,
        "projected_placement": [
            {"replica_id": r["id"], "group_id": r["group"],
             "node_id": r["placed_node"], "lease_class": r["lease"]}
            for r in projected_placement
        ],
    }


# ------------------------------------------------------------------ CLI

def _strict_json(text):
    def reject_constant(value):
        raise ValueError(value)

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(key)
            obj[key] = value
        return obj

    return json.loads(text, parse_constant=reject_constant,
                      object_pairs_hook=no_duplicates)


def main(argv=None, stdin=None, stdout=None, stderr=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    if argv != ["--json"]:
        stderr.write("usage: python -m megacook.anti_affinity_flow --json\n")
        return 2
    stream = stdin if stdin is not None else getattr(sys.stdin, "buffer",
                                                     sys.stdin)
    try:
        raw = stream.read(MAX_INPUT_BYTES + 1)
        if isinstance(raw, str):
            raw = raw.encode("utf-8", "surrogatepass")
        if len(raw) > MAX_INPUT_BYTES:
            raise AntiAffinityError("$")
        payload = _strict_json(raw.decode("utf-8"))
        report = plan_anti_affinity(payload)
    except AntiAffinityError as exc:
        stdout.write(json.dumps({"ok": False, "error": "invalid_input",
                                 "field": exc.field}) + "\n")
        return 2
    except (ValueError, RecursionError, UnicodeDecodeError):
        stdout.write(json.dumps({"ok": False, "error": "invalid_input",
                                 "field": "$"}) + "\n")
        return 2
    stdout.write(json.dumps(report, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
