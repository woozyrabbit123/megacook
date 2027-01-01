"""Weighted fair-share planning over proven-free capacity (offline, pure).

Why: megacook can run many free workers, but nothing divides that capacity
between tenants/projects.  First-come-first-served lets one tenant's flood
starve everyone else; a fixed partition wastes the share of whoever is idle.

This module is a *planner only*: it reads plain dicts shaped like the rest of
megacook (``remote_queue`` job rows, ``router.remaining_capacity`` pools) and
returns a JSON-serialisable plan.  It never claims a lease, calls a provider,
touches the network or disk, or spends anything.  Executing a plan still goes
through the existing queue leases, sendguard, kill switch and spend wall.

Scheduling model -- weighted fair queueing by virtual finish time:

* Each tenant has a ``weight`` and ``served`` (service units already received).
  Its virtual time is ``served / weight``.
* A job's virtual finish is ``virtual_start + cost / weight`` where
  ``virtual_start`` chains from the tenant's previous job, so a tenant's own
  jobs stay FIFO.  Jobs are assigned in ascending virtual-finish order: a
  backlogged tenant is therefore guaranteed ``weight / sum(active weights)``
  of the planned service (up to one job's cost of granularity), and its head
  job waits at most ``max_wait_assignments`` assignments in this plan -- the
  reported starvation bound.
* Idle redistribution: shares are computed over tenants with eligible pending
  work only.  A tenant with no (eligible) jobs lends its whole share to the
  others for this plan; nothing is reserved for it.

Safety rules, all fail-closed:

* Capacity is used only when *proven* free: ``free is True`` and
  ``paid is False``.  Paid, unmarked or unknown-cost capacity is excluded and
  reported, never assumed free (the £0 wall).
* Private jobs (``private is True`` or ``trust == "private"``) are assigned
  only to ``local is True`` capacity, and public jobs may not take a local
  slot that a still-unassigned private job needs.
* Live leases are pinned: a ``leased`` job whose lease is unexpired at
  ``now`` is never reassigned or dropped; it consumes its node's slot when
  that node is in the capacity list.  An expired lease makes the job pending
  again, mirroring ``remote_queue.QueueStore._expire``.  A private job found
  already leased onto non-local/unknown capacity is pinned but reported in
  ``violations`` rather than silently blessed.
* Malformed input raises :class:`FairShareError`: unknown keys, duplicate
  ids, unknown tenant/state/trust, booleans where numbers belong, and
  NaN/Infinity anywhere.  Nothing is coerced from strings.
* ``kill_switch_active=True`` plans no new assignments (pinned leases are
  still reported); the planner can never override the kill switch.
"""
from __future__ import annotations

import math
from collections import Counter, deque

MAX_TENANTS = 1000
MAX_JOBS = 10000
MAX_CAPACITY = 1000
MAX_SLOTS = 10000
MAX_WEIGHT = 1e6
MAX_COST = 1e6
MAX_SERVED = 1e12
MAX_TEXT = 256

JOB_STATES = ("pending", "leased", "done", "failed")  # remote_queue.JOB_STATES
TRUSTS = ("public", "private")

_TENANT_KEYS = frozenset({"id", "tenant", "weight", "served"})
_JOB_KEYS = frozenset({"id", "tenant", "project", "cost", "private", "trust",
                       "state", "lease"})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts",
                         "lease_until"})
_CAPACITY_KEYS = frozenset({"id", "provider", "node", "slots", "remaining",
                            "free", "paid", "local", "available"})


class FairShareError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise FairShareError(message)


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


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    value = float(value)
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min else value < minimum):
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


def _parse_tenants(rows):
    tenants = {}
    for row in _rows(rows, "tenants", MAX_TENANTS):
        _check_keys(row, _TENANT_KEYS, "tenant")
        tid = _text(row.get("id", row.get("tenant")), "tenant id")
        if "id" in row and "tenant" in row and row["id"] != row["tenant"]:
            _fail(f"tenant {tid}: conflicting id/tenant")
        if tid in tenants:
            _fail(f"duplicate tenant {tid!r}")
        if "weight" not in row:
            _fail(f"tenant {tid}: weight is required (no default share)")
        tenants[tid] = {
            "id": tid,
            "weight": _number(row["weight"], f"tenant {tid} weight",
                              minimum=1e-6, maximum=MAX_WEIGHT),
            "served": _number(row.get("served", 0.0), f"tenant {tid} served",
                              minimum=0.0, maximum=MAX_SERVED),
        }
    return tenants


def _parse_capacity(rows):
    slots, excluded, seen = [], [], set()
    for row in _rows(rows, "capacity", MAX_CAPACITY):
        _check_keys(row, _CAPACITY_KEYS, "capacity")
        cid = _text(row.get("id", row.get("provider", row.get("node"))),
                    "capacity id")
        aliases = {row[k] for k in ("id", "provider", "node") if k in row}
        if len(aliases) > 1:
            _fail(f"capacity {cid}: conflicting id/provider/node")
        if cid in seen:
            _fail(f"duplicate capacity {cid!r}")
        seen.add(cid)
        if "slots" in row and "remaining" in row \
                and row["slots"] != row["remaining"]:
            _fail(f"capacity {cid}: conflicting slots/remaining")
        raw_slots = row.get("slots", row.get("remaining"))
        if raw_slots is None:
            _fail(f"capacity {cid}: slots/remaining is required")
        count = _count(raw_slots, f"capacity {cid} slots", MAX_SLOTS)
        for flag in ("free", "paid", "local", "available"):
            if flag in row and not isinstance(row[flag], bool):
                _fail(f"capacity {cid}: {flag} must be a boolean")
        # Proven-free only: anything paid or of unknown cost is excluded.
        if row.get("paid") is True:
            reason = "paid_capacity"
        elif row.get("free") is not True or row.get("paid") is not False:
            reason = "not_proven_free"
        elif row.get("available", True) is not True:
            reason = "unavailable"
        else:
            reason = None
        if reason:
            excluded.append({"id": cid, "reason": reason, "slots": count})
            continue
        if len(slots) + count > MAX_SLOTS:
            _fail(f"total proven-free slots exceed {MAX_SLOTS}")
        slots.extend({"capacity_id": cid, "local": row.get("local", False)}
                     for _ in range(count))
    return slots, excluded


def _parse_jobs(rows, tenants):
    jobs, seen = [], set()
    for index, row in enumerate(_rows(rows, "jobs", MAX_JOBS)):
        _check_keys(row, _JOB_KEYS, "job")
        jid = _text(row.get("id"), "job id")
        if jid in seen:
            _fail(f"duplicate job {jid!r}")
        seen.add(jid)
        if "tenant" in row and "project" in row \
                and row["tenant"] != row["project"]:
            _fail(f"job {jid}: conflicting tenant/project")
        tenant = _text(row.get("tenant", row.get("project")), f"job {jid} tenant")
        if tenant not in tenants:
            _fail(f"job {jid}: unknown tenant {tenant!r} (no default weight)")
        state = row.get("state", "pending")
        if state not in JOB_STATES:
            _fail(f"job {jid}: unknown state {state!r}")
        trust = row.get("trust", "public")
        if trust not in TRUSTS:
            _fail(f"job {jid}: unknown trust {trust!r}")
        private = row.get("private", False)
        if not isinstance(private, bool):
            _fail(f"job {jid}: private must be a boolean")
        if private and trust == "public" and "trust" in row:
            _fail(f"job {jid}: conflicting private/trust")
        lease = row.get("lease")
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"job {jid} lease")
            _text(lease.get("lease_id"), f"job {jid} lease_id")
            _text(lease.get("node"), f"job {jid} lease node")
            if "lease_until" in lease:
                _text(lease["lease_until"], f"job {jid} lease_until")
            if "worker_id" in lease:
                _text(lease["worker_id"], f"job {jid} lease worker_id")
            if "lease_until_ts" not in lease:
                _fail(f"job {jid}: lease_until_ts is required to prove liveness")
            _number(lease["lease_until_ts"], f"job {jid} lease_until_ts",
                    minimum=0.0, maximum=MAX_SERVED)
        if state == "leased" and lease is None:
            _fail(f"job {jid}: leased without a lease record")
        if state != "leased" and lease is not None:
            _fail(f"job {jid}: lease record on a {state} job")
        jobs.append({
            "id": jid, "tenant": tenant, "index": index, "state": state,
            "private": private or trust == "private",
            "cost": _number(row.get("cost", 1.0), f"job {jid} cost",
                            minimum=0.0, maximum=MAX_COST, exclusive_min=True),
            "lease": lease,
        })
    return jobs


def capacity_from_remaining(pools, *, proven_free, local_providers=()):
    """Adapt ``router.remaining_capacity`` pools to planner capacity rows.

    A pool is marked proven-free only if its provider is named in
    ``proven_free`` by the caller (who checked the free allowlist); every
    other pool stays unknown-cost and will be excluded by the planner.
    """
    if not isinstance(proven_free, (list, tuple, set, frozenset)):
        _fail("proven_free must be a collection of provider names")
    proven = {_text(p, "proven_free provider") for p in proven_free}
    if not isinstance(local_providers, (list, tuple, set, frozenset)):
        _fail("local_providers must be a collection of provider names")
    local = {_text(p, "local provider") for p in local_providers}
    rows, seen = [], set()
    for pool in _rows(pools, "pools", MAX_CAPACITY):
        if not isinstance(pool, dict) or not set(pool) <= {
                "provider", "remaining", "pacing_factor"}:
            _fail("pool must be a remaining_capacity row")
        provider = _text(pool.get("provider"), "pool provider")
        if provider in seen:
            _fail(f"duplicate pool {provider!r}")
        seen.add(provider)
        if "pacing_factor" in pool:
            _number(pool["pacing_factor"], "pool pacing_factor",
                    minimum=0.0, maximum=1.0)
        row = {"id": provider,
               "slots": _count(pool.get("remaining"), "pool remaining",
                               MAX_SLOTS),
               "local": provider in local}
        if provider in proven:
            row.update(free=True, paid=False)
        rows.append(row)
    return rows


def plan_fair_share(jobs, capacity, tenants, *, now=None,
                    max_assignments=None, kill_switch_active=False):
    """Plan fair-share assignments.  Pure: inputs are never mutated.

    ``jobs``/``capacity``/``tenants`` are lists of dicts (see module docstring).
    ``now`` (epoch seconds) is required iff any job is leased, so liveness is
    proven rather than assumed.  Returns the plan dict described above.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    if max_assignments is not None:
        max_assignments = _count(max_assignments, "max_assignments", MAX_JOBS)
    if now is not None:
        now = _number(now, "now", minimum=0.0, maximum=MAX_SERVED)

    tenant_map = _parse_tenants(tenants)
    slots, excluded = _parse_capacity(capacity)
    initial_slots = len(slots)
    parsed = _parse_jobs(jobs, tenant_map)

    pinned, pending, skipped, violations = [], [], [], []
    held = Counter()  # slots kept by live leases, per capacity id
    available = Counter(slot["capacity_id"] for slot in slots)
    proven_ids = {s["capacity_id"] for s in slots}
    local_ids = {s["capacity_id"] for s in slots if s["local"]}
    for job in parsed:
        if job["state"] in ("done", "failed"):
            skipped.append({"job_id": job["id"], "tenant": job["tenant"],
                            "reason": f"terminal_{job['state']}"})
            continue
        if job["state"] == "leased":
            if now is None:
                _fail("now is required to prove whether leases are live")
            if float(job["lease"]["lease_until_ts"]) > now:
                node = job["lease"]["node"]
                pinned.append({"job_id": job["id"], "tenant": job["tenant"],
                               "capacity_id": node,
                               "lease_id": job["lease"]["lease_id"],
                               "private": job["private"]})
                if node not in proven_ids:
                    violations.append({
                        "job_id": job["id"],
                        "reason": "pinned_on_unproven_capacity"})
                elif job["private"] and node not in local_ids:
                    violations.append({
                        "job_id": job["id"],
                        "reason": "private_pinned_on_remote_capacity"})
                # A live lease keeps its slot.
                if held[node] < available[node]:
                    held[node] += 1
                elif node in proven_ids:
                    violations.append({"job_id": job["id"],
                                       "reason": "pinned_over_capacity"})
                continue
            # Expired lease: pending again, exactly like remote_queue.
        pending.append(job)

    # Virtual finish times, chaining each tenant's jobs FIFO from its
    # already-served virtual time.  A tenant far behind (low served/weight)
    # goes first until it catches up -- that is the anti-starvation mechanism.
    virtual = {tid: t["served"] / t["weight"]
               for tid, t in tenant_map.items()}
    for job in pending:  # input order is each tenant's FIFO order
        weight = tenant_map[job["tenant"]]["weight"]
        job["virtual_start"] = virtual[job["tenant"]]
        job["virtual_finish"] = job["virtual_start"] + job["cost"] / weight
        virtual[job["tenant"]] = job["virtual_finish"]
    ordered = sorted(pending, key=lambda j: (j["virtual_finish"],
                                             j["tenant"], j["index"]))

    free_slots = []
    for slot in slots:
        if held[slot["capacity_id"]]:
            held[slot["capacity_id"]] -= 1
        else:
            free_slots.append(slot)
    local_slots = deque(s for s in free_slots if s["local"])
    remote_slots = deque(s for s in free_slots if not s["local"])
    private_remaining = sum(1 for j in ordered if j["private"])
    assignments, deferred, reserved = [], [], []

    def assign(job, slot):
        assignments.append({
            "job_id": job["id"], "tenant": job["tenant"],
            "capacity_id": slot["capacity_id"], "local": slot["local"],
            "private": job["private"], "cost": job["cost"],
            "order": len(assignments),
            "virtual_start": job["virtual_start"],
            "virtual_finish": job["virtual_finish"],
        })

    for job in ordered:
        if job["private"]:
            private_remaining -= 1
        reason = None
        slot = None
        if kill_switch_active:
            reason = "kill_switch_active"
        elif max_assignments is not None \
                and len(assignments) >= max_assignments:
            reason = "assignment_cap"
        elif job["private"]:
            if local_slots:
                slot = local_slots.popleft()
            else:
                reason = "private_no_local_capacity"
        elif remote_slots:
            slot = remote_slots.popleft()
        elif local_slots and not private_remaining:
            slot = local_slots.popleft()
        elif local_slots:
            reason = "local_reserved_for_private"
        else:
            reason = "no_proven_free_capacity"
        if slot is None:
            if reason == "local_reserved_for_private":
                reserved.append(job)
            deferred.append({"job_id": job["id"], "tenant": job["tenant"],
                             "reason": reason,
                             "virtual_finish": job["virtual_finish"]})
            continue
        assign(job, slot)

    # Private demand is settled: a public job held back only to reserve a
    # local slot may now take one that is still free (work-conserving).
    for job in reserved:
        if not local_slots or (max_assignments is not None
                               and len(assignments) >= max_assignments):
            break
        assign(job, local_slots.popleft())
        deferred = [d for d in deferred if d["job_id"] != job["id"]]

    # Shares over active tenants only: idle tenants lend their share out.
    eligible = {j["tenant"] for j in pending
                if not j["private"] or local_ids or any(
                    a["tenant"] == j["tenant"] for a in assignments)}
    # A private-only tenant with no local capacity at all is not active for
    # this capacity; its share is redistributed, its jobs deferred above.
    active_weight = sum(tenant_map[t]["weight"] for t in eligible)
    total_planned = sum(a["cost"] for a in assignments)
    head_wait = {}
    for pos, row in enumerate(assignments):
        head_wait.setdefault(row["tenant"], pos)
    for pos, row in enumerate(deferred):
        head_wait.setdefault(row["tenant"], len(assignments) + pos)
    tenant_stats = {}
    for tid, tenant in tenant_map.items():
        mine = [a for a in assignments if a["tenant"] == tid]
        planned = sum(a["cost"] for a in mine)
        share = tenant["weight"] / active_weight \
            if tid in eligible and active_weight else 0.0
        tenant_stats[tid] = {
            "weight": tenant["weight"],
            "active": tid in eligible,
            "guaranteed_share": share,
            "served_before": tenant["served"],
            "planned_jobs": len(mine),
            "planned_cost": planned,
            "virtual_time_after": (tenant["served"] + planned)
            / tenant["weight"],
            # Positive: under-served versus its ideal share of this plan.
            "deficit": share * total_planned - planned,
            "max_wait_assignments": head_wait.get(tid),
        }

    return {
        "assignments": assignments,
        "pinned": pinned,
        "deferred": deferred,
        "skipped": skipped,
        "violations": violations,
        "tenants": tenant_stats,
        "capacity": {
            "proven_free_slots": initial_slots,
            "used_slots": len(assignments),
            "remaining_slots": len(local_slots) + len(remote_slots),
            "excluded": excluded,
        },
        "kill_switch_active": kill_switch_active,
    }
