"""Battery-aware worker scheduling for laptop peers (offline, pure).

Why: megacook peers include laptops.  The autoscaler sizes a pool from RAM
and quota, heartbeat says whether a peer is alive, and ``remote_queue``
leases say who is running what -- but nothing stops new work being admitted
onto a laptop that is about to hit its battery reserve and die mid-job,
losing the lease and the work.  This module is the missing planner: given
worker rows (battery state, slots, trust) and job rows shaped like
``remote_queue`` jobs, it predicts minutes-to-reserve per worker and decides
admit / defer / drain per job class.

Planner only: it reads plain dicts and returns a JSON-serialisable plan.  It
never claims or abandons a lease, kills a worker, touches disk/network, or
spends anything.  Executing a plan still goes through the existing queue
leases, sendguard, kill switch and £0 wall.  Live leases are never killed:
the strongest action this planner can recommend for one is
``checkpoint_before_drain`` (checkpoint via ``worker_checkpoint``, then let
the lease finish or be abandoned cleanly by its owner).

Model:

* Each worker reports ``charge_percent``, ``power_source`` (``ac`` /
  ``battery`` / ``unknown``) and net ``drain_percent_per_hour``.  Predicted
  minutes-to-reserve is ``(charge - reserve) / drain * 60``; on AC with no
  net drain it is unbounded (``None``).  AC with a positive net drain is a
  weak charger and is treated as draining.  Predictions are capped at a
  week so output stays finite and deterministic.
* Job classes ``critical`` < ``interactive`` < ``standard`` < ``background``
  carry a safety buffer (0/10/20/45 minutes): a job is admitted only if its
  estimated minutes plus its class buffer fit before the reserve floor.
  Admitted jobs and live leases consume the same energy budget
  (sequentialised, because the drain rate was measured at current load and
  its scaling with parallelism is unknown -- conservative beats dead).
* At/below the reserve floor, or within ``checkpoint_lead_minutes`` of it,
  a worker *drains*: no new work of any class, live leases checkpoint.
* Unknown battery state fails closed: missing/``None`` charge, source or
  (on battery) drain, a zero drain claim on battery, or a stale/future
  observation (heartbeat freshness) admits no new work and checkpoints live
  leases.  Malformed values (strings, bools, NaN, out of range, unknown
  keys) are different from unknown state: they raise
  :class:`WorkerBatteryError`.
* Private jobs go only to ``local`` or ``trusted`` workers; public jobs
  spare trusted slots.  A private job already leased onto an untrusted
  worker is pinned (never killed) and reported in ``violations``.
* ``kill_switch_active=True`` admits nothing and checkpoints live leases;
  the planner can never override the kill switch.  Paid workers never
  admit (the £0 wall); a down/unknown heartbeat peer admits nothing and a
  degraded peer takes only critical/interactive work.
* Expired leases make a job pending again, mirroring
  ``remote_queue.QueueStore._expire``; ``now`` is required whenever lease
  liveness or battery freshness must be proven rather than assumed.
"""
from __future__ import annotations

import math
import re

MAX_WORKERS = 1000
MAX_JOBS = 10000
MAX_SLOTS_PER_WORKER = 32
MAX_TEXT = 256
MAX_PREDICTED_MINUTES = 10080.0  # one week; predictions cap here
MAX_ESTIMATED_MINUTES = 10080.0
_MAX_TS = 4102444800.0  # 2100-01-01 UTC, as in heartbeat

JOB_STATES = ("pending", "leased", "done", "failed")  # remote_queue.JOB_STATES
JOB_CLASSES = ("critical", "interactive", "standard", "background")
CLASS_BUFFER_MINUTES = {"critical": 0.0, "interactive": 10.0,
                        "standard": 20.0, "background": 45.0}
CLASS_DEFAULT_MINUTES = {"critical": 10.0, "interactive": 15.0,
                         "standard": 30.0, "background": 60.0}
PEER_STATUSES = ("healthy", "degraded", "down", "unknown")  # heartbeat
TRUSTS = ("public", "private")
POWER_SOURCES = ("ac", "battery", "unknown")

_WORKER_KEYS = frozenset({"id", "node", "node_id", "slots", "max_workers",
                          "current_workers", "local", "trusted", "paid",
                          "free", "peer_status", "battery"})
_BATTERY_KEYS = frozenset({"charge_percent", "percent", "power_source",
                           "on_ac", "charging", "drain_percent_per_hour",
                           "net_drain_percent_per_hour", "reserve_percent",
                           "observed_at_ts"})
_JOB_KEYS = frozenset({"id", "job_class", "class", "private", "trust",
                       "state", "estimated_minutes", "lease"})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts",
                         "lease_until", "remaining_minutes"})

# Deferred-reason precedence when different workers refuse for different
# reasons: report the most safety-relevant / actionable one.
_REASON_RANK = {reason: rank for rank, reason in enumerate((
    "kill_switch_active", "private_no_trusted_worker", "paid_worker",
    "not_proven_free", "peer_down", "peer_unknown", "battery_unknown",
    "battery_at_reserve", "battery_draining",
    "insufficient_battery_headroom", "peer_degraded", "no_worker_slots"))}


class WorkerBatteryError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise WorkerBatteryError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip() \
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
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


def _count(value, field, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        _fail(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _bool(row, key, what):
    value = row.get(key, False)
    if not isinstance(value, bool):
        _fail(f"{what}: {key} must be a boolean")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _alias(row, keys, what):
    """The single value among alias keys, failing on conflicting aliases."""
    present = [k for k in keys if k in row]
    values = {row[k] for k in present
              if isinstance(row[k], (str, int, float, bool))}
    if len(present) > 1 and len(values) != 1:
        _fail(f"{what}: conflicting {'/'.join(keys)}")
    return row[present[0]] if present else None


def _parse_battery(raw, wid, *, default_reserve, now, max_age):
    """Normalise a battery dict; unknown state is data, malformed raises."""
    info = {"charge_percent": None, "power_source": "unknown",
            "charging": False, "drain_percent_per_hour": None,
            "reserve_percent": default_reserve, "observed_at_ts": None,
            "unknown_reason": None, "minutes_to_reserve": None,
            "minutes_capped": False}
    if raw is None:
        info["unknown_reason"] = "battery_missing"
        return info
    _check_keys(raw, _BATTERY_KEYS, f"worker {wid} battery")
    if "reserve_percent" in raw and raw["reserve_percent"] is not None:
        info["reserve_percent"] = _number(
            raw["reserve_percent"], f"worker {wid} reserve_percent",
            minimum=0.0, maximum=95.0)
    elif "reserve_percent" in raw:
        _fail(f"worker {wid}: reserve_percent must be a number, not None")
    if "observed_at_ts" in raw and raw["observed_at_ts"] is not None:
        info["observed_at_ts"] = _number(
            raw["observed_at_ts"], f"worker {wid} observed_at_ts",
            minimum=0.0, maximum=_MAX_TS)
        if now is None:
            _fail("now is required to prove battery observation freshness")
    charge = _alias(raw, ("charge_percent", "percent"),
                    f"worker {wid} charge")
    if charge is not None:
        info["charge_percent"] = _number(
            charge, f"worker {wid} charge_percent",
            minimum=0.0, maximum=100.0)
    source = raw.get("power_source")
    if source is not None and source not in POWER_SOURCES:
        _fail(f"worker {wid}: unknown power_source {source!r}")
    if "on_ac" in raw:
        if not isinstance(raw["on_ac"], bool):
            _fail(f"worker {wid}: on_ac must be a boolean")
        implied = "ac" if raw["on_ac"] else "battery"
        if source is not None and source != "unknown" and source != implied:
            _fail(f"worker {wid}: conflicting power_source/on_ac")
        source = implied
    info["power_source"] = source or "unknown"
    if "charging" in raw:
        if not isinstance(raw["charging"], bool):
            _fail(f"worker {wid}: charging must be a boolean")
        info["charging"] = raw["charging"]
    drain = _alias(raw, ("drain_percent_per_hour",
                         "net_drain_percent_per_hour"),
                   f"worker {wid} drain")
    if drain is not None:
        info["drain_percent_per_hour"] = _number(
            drain, f"worker {wid} drain_percent_per_hour",
            minimum=0.0, maximum=100.0)
    if info["charging"] and info["power_source"] == "battery":
        _fail(f"worker {wid}: charging while on battery is contradictory")
    if info["charging"] and (info["drain_percent_per_hour"] or 0.0) > 0:
        _fail(f"worker {wid}: charging with positive net drain is "
              "contradictory")

    # Unknown state, in the order a reader would diagnose it.  Freshness
    # first: a stale reading proves nothing about the present.
    observed = info["observed_at_ts"]
    if observed is not None and observed > now + 60.0:
        info["unknown_reason"] = "battery_timestamp_in_future"
    elif observed is not None and now - observed > max_age:
        info["unknown_reason"] = "battery_stale"
    elif info["charge_percent"] is None:
        info["unknown_reason"] = "charge_unknown"
    elif info["power_source"] == "unknown":
        info["unknown_reason"] = "power_source_unknown"
    elif info["power_source"] == "battery" \
            and not info["drain_percent_per_hour"]:
        # Missing drain, or a zero-drain claim on battery: not credible.
        info["unknown_reason"] = "drain_unknown"
    elif info["power_source"] == "ac" and not info["charging"] \
            and info["drain_percent_per_hour"] is None:
        # Plugged in, not charging, drain unreported: weak charger or
        # charge-limit hold -- unproven either way, so fail closed.
        info["unknown_reason"] = "drain_unknown"
    if info["unknown_reason"]:
        return info
    drain = info["drain_percent_per_hour"] or 0.0
    if drain > 0:
        minutes = max(0.0, info["charge_percent"]
                      - info["reserve_percent"]) / drain * 60.0
        info["minutes_capped"] = minutes > MAX_PREDICTED_MINUTES
        info["minutes_to_reserve"] = round(
            min(minutes, MAX_PREDICTED_MINUTES), 3)
    return info


def _parse_workers(rows, *, default_reserve, now, max_age):
    workers, seen = [], set()
    for index, row in enumerate(_rows(rows, "workers", MAX_WORKERS)):
        _check_keys(row, _WORKER_KEYS, "worker")
        wid = _text(_alias(row, ("id", "node", "node_id"), "worker id"),
                    "worker id")
        if wid in seen:
            _fail(f"duplicate worker {wid!r}")
        seen.add(wid)
        slots = _alias(row, ("slots", "max_workers"), f"worker {wid} slots")
        peer_status = row.get("peer_status")
        if peer_status is not None and peer_status not in PEER_STATUSES:
            _fail(f"worker {wid}: unknown peer_status {peer_status!r}")
        workers.append({
            "id": wid, "index": index,
            "slots": 1 if slots is None else _count(
                slots, f"worker {wid} slots", 1, MAX_SLOTS_PER_WORKER),
            "current_workers": _count(
                row.get("current_workers", 0),
                f"worker {wid} current_workers", 0, MAX_JOBS),
            "local": _bool(row, "local", f"worker {wid}"),
            "trusted": _bool(row, "trusted", f"worker {wid}"),
            "paid": _bool(row, "paid", f"worker {wid}"),
            "free": row.get("free"),
            "peer_status": peer_status,
            "battery": _parse_battery(
                row.get("battery"), wid, default_reserve=default_reserve,
                now=now, max_age=max_age),
            "live_count": 0, "admitted_count": 0, "used_minutes": 0.0,
        })
        if workers[-1]["free"] is not None \
                and not isinstance(workers[-1]["free"], bool):
            _fail(f"worker {wid}: free must be a boolean")
    return workers


def _parse_jobs(rows):
    jobs, seen, lease_ids = [], set(), set()
    for index, row in enumerate(_rows(rows, "jobs", MAX_JOBS)):
        _check_keys(row, _JOB_KEYS, "job")
        jid = _text(row.get("id"), "job id")
        if jid in seen:
            _fail(f"duplicate job {jid!r}")
        seen.add(jid)
        job_class = _alias(row, ("job_class", "class"), f"job {jid} class")
        if job_class is None:
            job_class = "standard"
        if job_class not in JOB_CLASSES:
            _fail(f"job {jid}: unknown job_class {job_class!r}")
        state = row.get("state", "pending")
        if state not in JOB_STATES:
            _fail(f"job {jid}: unknown state {state!r}")
        trust = row.get("trust", "public")
        if trust not in TRUSTS:
            _fail(f"job {jid}: unknown trust {trust!r}")
        private = _bool(row, "private", f"job {jid}")
        if "trust" in row and private != (trust == "private") \
                and "private" in row:
            _fail(f"job {jid}: conflicting private/trust")
        estimated = row.get("estimated_minutes")
        estimated = CLASS_DEFAULT_MINUTES[job_class] if estimated is None \
            else _number(estimated, f"job {jid} estimated_minutes",
                         minimum=0.0, maximum=MAX_ESTIMATED_MINUTES,
                         exclusive_min=True)
        lease = row.get("lease")
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"job {jid} lease")
            lease_id = _text(lease.get("lease_id"), f"job {jid} lease_id")
            if lease_id in lease_ids:
                _fail(f"duplicate lease {lease_id!r}")
            lease_ids.add(lease_id)
            _text(lease.get("node"), f"job {jid} lease node")
            if "worker_id" in lease:
                _text(lease["worker_id"], f"job {jid} lease worker_id")
            if "lease_until" in lease:
                _text(lease["lease_until"], f"job {jid} lease_until")
            if "lease_until_ts" not in lease:
                _fail(f"job {jid}: lease_until_ts is required to prove "
                      "liveness")
            _number(lease["lease_until_ts"], f"job {jid} lease_until_ts",
                    minimum=0.0, maximum=_MAX_TS)
            if lease.get("remaining_minutes") is not None:
                _number(lease["remaining_minutes"],
                        f"job {jid} remaining_minutes", minimum=0.0,
                        maximum=MAX_ESTIMATED_MINUTES, exclusive_min=True)
        if state == "leased" and lease is None:
            _fail(f"job {jid}: leased without a lease record")
        if state != "leased" and lease is not None:
            _fail(f"job {jid}: lease record on a {state} job")
        jobs.append({"id": jid, "index": index, "job_class": job_class,
                     "state": state, "private": private or trust == "private",
                     "estimated_minutes": estimated, "lease": lease})
    return jobs


def _overlay_reason(worker, job_class, kill_switch_active):
    """Refusal that applies regardless of battery headroom, or None."""
    if kill_switch_active:
        return "kill_switch_active"
    if worker["paid"]:
        return "paid_worker"
    if worker["free"] is False:
        return "not_proven_free"
    if worker["peer_status"] == "down":
        return "peer_down"
    if worker["peer_status"] == "unknown":
        return "peer_unknown"
    if worker["peer_status"] == "degraded" \
            and job_class in ("standard", "background"):
        return "peer_degraded"
    return None


def _at_reserve(battery):
    """At/below the reserve floor with no charging recovery under way.

    On AC and charging, a low charge is recovering, not draining; on AC
    but not charging (charge limit, faulty battery) there is no buffer if
    the plug comes out, so the floor still drains.
    """
    if battery["charge_percent"] > battery["reserve_percent"]:
        return False
    return not (battery["power_source"] == "ac" and battery["charging"])


def _class_decision(worker, job_class, *, kill_switch_active, lead):
    battery = worker["battery"]
    required = CLASS_DEFAULT_MINUTES[job_class] \
        + CLASS_BUFFER_MINUTES[job_class]
    overlay = _overlay_reason(worker, job_class, kill_switch_active)
    if overlay:
        decision, reason = "defer", overlay
    elif battery["unknown_reason"]:
        decision, reason = "defer", "battery_unknown"
    elif _at_reserve(battery):
        decision, reason = "drain", "battery_at_reserve"
    elif battery["minutes_to_reserve"] is not None \
            and battery["minutes_to_reserve"] <= lead:
        decision, reason = "drain", "battery_draining"
    elif battery["minutes_to_reserve"] is not None \
            and required > battery["minutes_to_reserve"]:
        decision, reason = "defer", "insufficient_battery_headroom"
    else:
        decision, reason = "admit", "within_battery_budget"
    return {"decision": decision, "reason": reason,
            "required_minutes": required}


def _live_action(job, worker, *, kill_switch_active, lead):
    """(action, reason) for a live lease: continue or checkpoint, never kill."""
    if kill_switch_active:
        return "checkpoint_before_drain", "kill_switch_active"
    if worker is None:
        return "checkpoint_before_drain", "unknown_worker"
    if worker["paid"]:
        return "checkpoint_before_drain", "paid_worker"
    if worker["peer_status"] in ("down", "unknown"):
        return "checkpoint_before_drain", f"peer_{worker['peer_status']}"
    battery = worker["battery"]
    if battery["unknown_reason"]:
        return "checkpoint_before_drain", "battery_unknown"
    if _at_reserve(battery):
        return "checkpoint_before_drain", "battery_at_reserve"
    minutes = battery["minutes_to_reserve"]
    if minutes is not None and minutes <= lead:
        return "checkpoint_before_drain", "battery_draining"
    if minutes is not None and job["remaining_minutes"] > minutes - lead:
        return "checkpoint_before_drain", "lease_outlasts_battery"
    return "continue", "within_battery_budget"


def plan_worker_battery(workers, jobs, *, now=None, kill_switch_active=False,
                        reserve_percent=20.0, checkpoint_lead_minutes=15.0,
                        max_battery_age_seconds=300.0):
    """Plan battery-aware assignments.  Pure: inputs are never mutated.

    ``workers``/``jobs`` are lists of dicts (see module docstring).  ``now``
    (epoch seconds) is required iff any job is leased or any battery
    observation carries ``observed_at_ts``.  Returns the plan dict with
    ``assignments``, ``deferred``, ``live_leases``, ``skipped``,
    ``violations``, per-worker ``workers`` detail (including per-class
    admit/defer/drain decisions) and a ``summary``.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    reserve_percent = _number(reserve_percent, "reserve_percent",
                              minimum=0.0, maximum=95.0)
    lead = _number(checkpoint_lead_minutes, "checkpoint_lead_minutes",
                   minimum=0.0, maximum=1440.0)
    max_age = _number(max_battery_age_seconds, "max_battery_age_seconds",
                      minimum=0.0, maximum=86400.0, exclusive_min=True)
    if now is not None:
        now = _number(now, "now", minimum=0.0, maximum=_MAX_TS)

    parsed_workers = _parse_workers(
        workers, default_reserve=reserve_percent, now=now, max_age=max_age)
    by_id = {w["id"]: w for w in parsed_workers}
    parsed_jobs = _parse_jobs(jobs)

    live_leases, pending, skipped, violations = [], [], [], []
    for job in parsed_jobs:
        if job["state"] in ("done", "failed"):
            skipped.append({"job_id": job["id"], "job_class": job["job_class"],
                            "reason": f"terminal_{job['state']}"})
            continue
        if job["state"] == "leased":
            if now is None:
                _fail("now is required to prove whether leases are live")
            if float(job["lease"]["lease_until_ts"]) > now:
                remaining = job["lease"].get("remaining_minutes")
                job["remaining_minutes"] = job["estimated_minutes"] \
                    if remaining is None else float(remaining)
                worker = by_id.get(job["lease"]["node"])
                action, reason = _live_action(
                    job, worker, kill_switch_active=kill_switch_active,
                    lead=lead)
                live_leases.append({
                    "job_id": job["id"], "job_class": job["job_class"],
                    "worker_id": job["lease"]["node"],
                    "lease_id": job["lease"]["lease_id"],
                    "private": job["private"],
                    "remaining_minutes": job["remaining_minutes"],
                    "action": action, "reason": reason})
                if worker is None:
                    violations.append({"job_id": job["id"],
                                       "reason": "pinned_on_unknown_worker"})
                else:
                    worker["live_count"] += 1
                    worker["used_minutes"] += job["remaining_minutes"]
                    if worker["live_count"] > worker["slots"]:
                        violations.append(
                            {"job_id": job["id"],
                             "reason": "pinned_over_capacity"})
                    if worker["paid"]:
                        violations.append(
                            {"job_id": job["id"],
                             "reason": "pinned_on_paid_worker"})
                if job["private"] and (worker is None or not (
                        worker["local"] or worker["trusted"])):
                    violations.append(
                        {"job_id": job["id"],
                         "reason": "private_pinned_on_untrusted_worker"})
                continue
            # Expired lease: pending again, exactly like remote_queue.
        pending.append(job)

    # Critical work first, private before public within a class (so public
    # work cannot take the last trusted slot a private job needs), FIFO
    # within that.  Fully deterministic.
    ordered = sorted(pending, key=lambda j: (
        JOB_CLASSES.index(j["job_class"]), not j["private"], j["index"]))
    any_trusted = any(w["local"] or w["trusted"] for w in parsed_workers)
    assignments, deferred = [], []

    def occupied(worker):
        return max(worker["live_count"], worker["current_workers"]) \
            + worker["admitted_count"]

    for job in ordered:
        eligible, reasons = [], []
        if job["private"] and not any_trusted:
            reasons.append("private_no_trusted_worker")
        for worker in parsed_workers:
            battery = worker["battery"]
            if job["private"] and not (worker["local"] or worker["trusted"]):
                if not any_trusted:
                    reasons.append("private_no_trusted_worker")
                continue
            overlay = _overlay_reason(worker, job["job_class"],
                                      kill_switch_active)
            if overlay:
                reasons.append(overlay)
            elif battery["unknown_reason"]:
                reasons.append("battery_unknown")
            elif _at_reserve(battery):
                reasons.append("battery_at_reserve")
            elif battery["minutes_to_reserve"] is not None \
                    and battery["minutes_to_reserve"] <= lead:
                reasons.append("battery_draining")
            elif occupied(worker) >= worker["slots"]:
                reasons.append("no_worker_slots")
            elif battery["minutes_to_reserve"] is not None and (
                    worker["used_minutes"] + job["estimated_minutes"]
                    + CLASS_BUFFER_MINUTES[job["job_class"]]
                    > battery["minutes_to_reserve"]):
                reasons.append("insufficient_battery_headroom")
            else:
                eligible.append(worker)
        if not eligible:
            reason = min(reasons, key=_REASON_RANK.__getitem__) \
                if reasons else "no_worker_slots"
            deferred.append({"job_id": job["id"],
                             "job_class": job["job_class"],
                             "private": job["private"], "reason": reason})
            continue

        def rank(worker):
            minutes = worker["battery"]["minutes_to_reserve"]
            minutes = MAX_PREDICTED_MINUTES + 1 if minutes is None else minutes
            spare_trusted = 0 if job["private"] else int(
                worker["local"] or worker["trusted"])
            return (spare_trusted, -minutes,
                    -(worker["slots"] - occupied(worker)), worker["index"])

        worker = min(eligible, key=rank)
        battery = worker["battery"]
        worker["admitted_count"] += 1
        worker["used_minutes"] += job["estimated_minutes"]
        drain = battery["drain_percent_per_hour"] or 0.0
        assignments.append({
            "job_id": job["id"], "worker_id": worker["id"],
            "job_class": job["job_class"], "private": job["private"],
            "estimated_minutes": job["estimated_minutes"],
            "order": len(assignments),
            "predicted_charge_after_percent": round(
                battery["charge_percent"]
                - drain * worker["used_minutes"] / 60.0, 3),
            "predicted_minutes_to_reserve_after": None
            if battery["minutes_to_reserve"] is None else round(max(
                0.0, battery["minutes_to_reserve"]
                - worker["used_minutes"]), 3),
        })

    worker_detail = {}
    for worker in parsed_workers:
        battery = worker["battery"]
        decisions = {cls: _class_decision(
            worker, cls, kill_switch_active=kill_switch_active, lead=lead)
            for cls in JOB_CLASSES}
        if any(d["decision"] == "drain" for d in decisions.values()):
            decision = "drain"
        elif any(d["decision"] == "admit" for d in decisions.values()):
            decision = "admit"
        else:
            decision = "defer"
        if battery["unknown_reason"]:
            state = "unknown"
        elif decision == "drain":
            state = "draining"
        else:
            state = "ready"
        worker_detail[worker["id"]] = {
            "state": state, "decision": decision,
            "charge_percent": battery["charge_percent"],
            "power_source": battery["power_source"],
            "charging": battery["charging"],
            "drain_percent_per_hour": battery["drain_percent_per_hour"],
            "reserve_percent": battery["reserve_percent"],
            "minutes_to_reserve": battery["minutes_to_reserve"],
            "minutes_capped": battery["minutes_capped"],
            "unknown_reason": battery["unknown_reason"],
            "local": worker["local"], "trusted": worker["trusted"],
            "peer_status": worker["peer_status"],
            "slots": worker["slots"],
            "live_leases": worker["live_count"],
            "available_slots": max(0, worker["slots"] - occupied(worker)),
            "class_decisions": decisions,
        }

    return {
        "assignments": assignments,
        "deferred": deferred,
        "live_leases": live_leases,
        "skipped": skipped,
        "violations": violations,
        "workers": worker_detail,
        "summary": {"admitted": len(assignments),
                    "deferred": len(deferred),
                    "live_leases": len(live_leases),
                    "skipped": len(skipped),
                    "violations": len(violations)},
        "kill_switch_active": kill_switch_active,
    }


def worker_from_heartbeat(message, *, slots=1, local=False, trusted=False):
    """Adapt a ``heartbeat`` message to a planner worker row.

    The peer's health ``status`` may carry a ``battery`` dict (and
    ``peer_status``); the message timestamp becomes the battery observation
    time, so staleness is judged against heartbeat freshness.  A status
    without battery yields ``battery=None`` -- unknown, fails closed.
    The MAC is not checked here: pass only messages already verified by
    ``heartbeat.decode_message``.
    """
    _check_keys(message, frozenset({"node_id", "ts", "seq", "status", "mac"}),
                "heartbeat message")
    node_id = _text(message.get("node_id"), "heartbeat node_id")
    ts = _number(message.get("ts"), "heartbeat ts",
                 minimum=0.0, maximum=_MAX_TS)
    if type(message.get("seq")) is not int or message["seq"] < 1:
        _fail("heartbeat seq must be a positive integer")
    status = message.get("status")
    if not isinstance(status, dict):
        _fail("heartbeat status must be a dict")
    if not isinstance(local, bool) or not isinstance(trusted, bool):
        _fail("local/trusted must be booleans")
    battery = status.get("battery")
    if battery is not None:
        _check_keys(battery, _BATTERY_KEYS, "heartbeat battery")
        battery = dict(battery)
        battery.setdefault("observed_at_ts", ts)
    row = {"id": node_id,
           "slots": _count(slots, "slots", 1, MAX_SLOTS_PER_WORKER),
           "local": local, "trusted": trusted, "battery": battery}
    if "peer_status" in status:
        if status["peer_status"] not in PEER_STATUSES:
            _fail(f"heartbeat peer_status {status['peer_status']!r} unknown")
        row["peer_status"] = status["peer_status"]
    return row


_SYSFS_KEYS = frozenset({"capacity", "status", "online", "energy_full",
                         "power_now"})
_SYSFS_STATUSES = ("Charging", "Discharging", "Full", "Not charging",
                   "Unknown")
_INT_RE = re.compile(r"(0|[1-9][0-9]{0,18})\Z")


def _sysfs_int(files, key, *, required=False):
    if key not in files:
        if required:
            _fail(f"power_supply {key} is required")
        return None
    value = files[key]
    if not isinstance(value, str) or len(value) > 64 \
            or not _INT_RE.match(value.strip()):
        _fail(f"power_supply {key} must be a non-negative integer string")
    return int(value.strip())


def parse_linux_power_supply(files):
    """Parse Linux ``/sys/class/power_supply/<bat>/`` file texts to a battery.

    ``files`` maps file names to their text contents (``capacity`` and
    ``status`` required; ``online``, ``energy_full`` and ``power_now``
    optional).  Pure: the caller reads the files.  Net drain is derived as
    ``power_now / energy_full * 100`` percent per hour when both are
    present; without them a discharging battery's drain is ``None``
    (unknown, and the planner will fail closed).  Malformed probe output
    raises :class:`WorkerBatteryError`, never a guess.
    """
    _check_keys(files, _SYSFS_KEYS, "power_supply files")
    capacity = _sysfs_int(files, "capacity", required=True)
    if capacity > 100:
        _fail("power_supply capacity must be <= 100")
    status = files.get("status")
    if not isinstance(status, str) or len(status) > 64 \
            or status.strip() not in _SYSFS_STATUSES:
        _fail(f"power_supply status must be one of {_SYSFS_STATUSES}")
    status = status.strip()
    online = _sysfs_int(files, "online")
    if online is not None and online not in (0, 1):
        _fail("power_supply online must be 0 or 1")
    energy_full = _sysfs_int(files, "energy_full")
    power_now = _sysfs_int(files, "power_now")
    if energy_full is not None and energy_full == 0:
        _fail("power_supply energy_full must be positive")
    drain = None
    if energy_full is not None and power_now is not None:
        drain = power_now / energy_full * 100.0
        if drain > 100.0:
            _fail("power_supply drain exceeds 100%/h; probe is lying")
        drain = round(drain, 6)

    battery = {"charge_percent": float(capacity), "power_source": "unknown",
               "charging": False, "drain_percent_per_hour": drain}
    if status == "Charging":
        if online == 0:
            _fail("power_supply Charging with online=0 is contradictory")
        battery.update(power_source="ac", charging=True,
                       drain_percent_per_hour=0.0)
    elif status == "Full":
        if online == 0:
            battery["power_source"] = "battery"
        else:
            battery.update(power_source="ac", drain_percent_per_hour=0.0)
    elif status == "Discharging":
        # online=1 while discharging is a weak charger: AC, net draining.
        battery["power_source"] = "ac" if online == 1 else "battery"
    elif status == "Not charging":
        if online == 1:
            battery.update(power_source="ac", drain_percent_per_hour=0.0)
        elif online == 0:
            battery["power_source"] = "battery"
    # status == "Unknown": power_source stays unknown and fails closed.
    return battery
