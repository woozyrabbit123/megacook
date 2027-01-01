"""Offline overload load-shedding planner: keep / defer / shed per job.

When demand for *free* capacity exceeds what the rig actually has, something
has to give.  The autoscaler decides how many workers exist and the router
decides where a call goes, but nothing decided *which queued jobs* should be
dropped or postponed under overload, so overload presented as queueing delay
for everything (including the decision/security classes) until deadlines
quietly expired.  This module is that decision, as a pure offline planner:
it reads plain dicts, returns a plain dict plan, and touches no network,
disk, clock (unless ``now`` is omitted), provider or gate.  Applying the plan
(abandoning, requeueing or rejecting jobs) stays with the caller, so the kill
switch, £0 spend wall, sendguard, leases and yes-gate are untouched.

Selection, in order:

1. **Live leases are never shed.**  A job with an unexpired lease
   (``lease_until_ts`` in the future, ``leased=True`` or ``state="leased"``
   with a live lease) is always kept: shedding it would waste the free quota
   already spent on it and break the lease contract in ``remote_queue``.
2. **Paid capacity is never assumed.**  ``paid_units`` in the capacity input
   is validated, reported as ignored, and never counted; a job flagged
   ``requires_paid`` is shed even if it is in a protected class (the £0 wall
   outranks protection).  The one exception is a live lease, which is kept
   and flagged ``paid_conflict`` because the spend, if any, already happened
   and the planner cannot un-spend it.
3. **Protected classes are never shed for overload.**  By default the
   routing decision classes (``routing``, ``approval``, ``review_gate``,
   ``security``).  Protected and leased jobs are kept even when they alone
   exceed capacity; the plan then reports the overcommit honestly instead of
   pretending it fits.
4. Everyone else competes for the remaining free capacity, greedily, by
   priority (higher first), then deadline urgency (slack at or below
   ``urgent_slack_seconds`` first), then value density (``value / cost``),
   then tightest slack, then id -- so the plan is deterministic.  A job that
   does not fit is skipped, not fatal: smaller jobs behind it can still fit.
5. A job that is not kept is **deferred** when it is ``deferrable`` and its
   deadline slack (``deadline_ts - now - duration_seconds``) leaves room to
   run it later, otherwise **shed**.  A job whose deadline already expired is
   shed outright (running it burns free quota for a result nobody can use),
   unless leased or protected.

Anti-flap hysteresis, via the ``previous`` state (the ``state`` dict from the
last plan, or the whole last plan):

* Shedding engages when known demand exceeds ``high_watermark`` of free
  capacity and only disengages at or below ``low_watermark``.  Inside the
  band, a previously shed/deferred job stays shed/deferred even if it would
  now fit, instead of bouncing keep/shed/keep as load wobbles around the
  boundary.  Protected, leased and deadline-urgent jobs override the stick.
* ``hold_seconds`` additionally keeps a shed/defer decision for at least that
  long after it was first made, even if load collapses.
* Previously kept jobs get an ``incumbency_bonus`` multiplier on their value
  density, so a marginal newcomer does not churn out an incumbent for a
  negligible gain.

Fail-closed rules: malformed input (bool/NaN/inf/negative figures, duplicate
or oversized ids, unknown keys, a corrupt ``previous`` state) raises
``ValueError`` rather than producing a plan built on guesses.  *Unknown*
load is different from malformed load and is planned conservatively instead:
``capacity=None`` (or ``free_units=None``), or a job with unknown ``cost``,
means that capacity/job cannot be counted on -- only leased and protected
jobs are kept, everything else is deferred or shed, and the plan says
``unknown_load`` / ``fits=False`` so no caller mistakes it for headroom.
"""
from __future__ import annotations

import math
import threading
import time

from .routing import DECISION_CLASSES

__all__ = [
    "DEFAULT_PROTECTED_CLASSES",
    "LoadSheddingPlanner",
    "plan_load_shedding",
]

DEFAULT_PROTECTED_CLASSES = frozenset(DECISION_CLASSES)

MAX_JOBS = 100_000
MAX_ID_CHARS = 256
MAX_CLASS_CHARS = 128
# Generous sanity bound: a figure past this is a lying probe, not a plan input.
_MAX_FIGURE = 1e15

_ACTIONS = ("keep", "defer", "shed")
_JOB_KEYS = frozenset({
    "id", "cost", "value", "priority", "task_class", "deadline_ts",
    "duration_seconds", "deferrable", "requires_paid", "leased",
    "lease_until_ts", "state",
})
_CAPACITY_KEYS = frozenset({"free_units", "paid_units"})
_STATE_KEYS = frozenset({"shedding_active", "decisions", "since_ts"})


def _figure(name, value, *, minimum, exclusive_minimum=False):
    """A finite real figure, failing closed on bool/NaN/inf/strings/huge."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    if not math.isfinite(number) or abs(number) > _MAX_FIGURE:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if exclusive_minimum and not number > minimum:
        raise ValueError(f"{name} must be > {minimum}, got {value!r}")
    if not exclusive_minimum and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return number


def _flag(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _text(name, value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be a non-empty string of <= {limit} chars")
    return value


def _parse_capacity(capacity):
    """Return (free_units or None when unknown, paid_units_ignored)."""
    if capacity is None:
        return None, 0.0
    if isinstance(capacity, dict):
        unknown = set(capacity) - _CAPACITY_KEYS
        if unknown:
            raise ValueError(f"capacity has unknown keys: {sorted(unknown)}")
        paid = capacity.get("paid_units", 0)
        paid = _figure("capacity.paid_units", paid, minimum=0)
        free = capacity.get("free_units")
        if free is None:
            return None, paid
        return _figure("capacity.free_units", free, minimum=0), paid
    return _figure("capacity", capacity, minimum=0), 0.0


def _parse_job(raw, index, now, protected):
    if not isinstance(raw, dict):
        raise ValueError(f"jobs[{index}] must be a dict, got {raw!r}")
    unknown = set(raw) - _JOB_KEYS
    if unknown:
        raise ValueError(f"jobs[{index}] has unknown keys: {sorted(unknown)}")
    job_id = _text(f"jobs[{index}].id", raw.get("id"), MAX_ID_CHARS)

    cost = raw.get("cost")
    if cost is not None:
        cost = _figure(f"job {job_id}.cost", cost, minimum=0, exclusive_minimum=True)
    value = _figure(f"job {job_id}.value", raw.get("value", 0), minimum=0)
    priority = raw.get("priority", 0)
    if isinstance(priority, bool) or not isinstance(priority, int) \
            or not -1000 <= priority <= 1000:
        raise ValueError(f"job {job_id}.priority must be an int in [-1000, 1000]")
    task_class = raw.get("task_class", "chat")
    task_class = _text(f"job {job_id}.task_class", task_class, MAX_CLASS_CHARS)
    duration = _figure(f"job {job_id}.duration_seconds",
                       raw.get("duration_seconds", 0), minimum=0)
    deadline = raw.get("deadline_ts")
    slack = None
    if deadline is not None:
        deadline = _figure(f"job {job_id}.deadline_ts", deadline, minimum=-_MAX_FIGURE)
        slack = deadline - now - duration
    deferrable = _flag(f"job {job_id}.deferrable", raw.get("deferrable", False))
    requires_paid = _flag(f"job {job_id}.requires_paid",
                          raw.get("requires_paid", False))

    # A live lease is the strongest signal there is.  ``lease_until_ts`` is
    # authoritative when present (an expired lease protects nobody); the
    # boolean/state forms cover callers that only know "it is leased".
    lease_until = raw.get("lease_until_ts")
    if lease_until is not None:
        lease_until = _figure(f"job {job_id}.lease_until_ts", lease_until,
                              minimum=-_MAX_FIGURE)
        leased = lease_until > now
    else:
        leased = _flag(f"job {job_id}.leased", raw.get("leased", False))
        state = raw.get("state")
        if state is not None:
            state = _text(f"job {job_id}.state", state, MAX_CLASS_CHARS)
            if state == "leased":
                leased = True
    return {
        "id": job_id, "cost": cost, "value": value, "priority": priority,
        "task_class": task_class, "slack": slack, "deferrable": deferrable,
        "requires_paid": requires_paid, "leased": leased,
        "protected": task_class in protected,
        "density": (min(value / cost, _MAX_FIGURE) if cost else None),
    }


def _parse_previous(previous):
    """Normalise previous state/plan to {id: (action, since_ts or None)}.

    A corrupt anti-flap state must fail closed: silently dropping it would
    re-admit everything the last cycle shed, which is exactly the flap the
    state exists to prevent.
    """
    if previous is None:
        return False, {}
    if not isinstance(previous, dict):
        raise ValueError("previous must be a plan/state dict or None")
    state = previous.get("state", previous)
    if not isinstance(state, dict):
        raise ValueError("previous.state must be a dict")
    unknown = set(state) - _STATE_KEYS
    if unknown:
        raise ValueError(f"previous state has unknown keys: {sorted(unknown)}")
    active = state.get("shedding_active", False)
    if not isinstance(active, bool):
        raise ValueError("previous.shedding_active must be a boolean")
    decisions = state.get("decisions", {})
    if not isinstance(decisions, dict) or len(decisions) > MAX_JOBS:
        raise ValueError("previous.decisions must be a dict of job decisions")
    parsed = {}
    for job_id, entry in decisions.items():
        _text("previous decision id", job_id, MAX_ID_CHARS)
        if isinstance(entry, str):
            action, since = entry, None
        elif isinstance(entry, dict) and set(entry) <= {"action", "since_ts"}:
            action = entry.get("action")
            since = entry.get("since_ts")
            if since is not None:
                since = _figure("previous.since_ts", since, minimum=-_MAX_FIGURE)
        else:
            raise ValueError(f"previous decision for {job_id!r} is malformed")
        if action not in _ACTIONS:
            raise ValueError(f"previous decision for {job_id!r} has bad action {action!r}")
        parsed[job_id] = (action, since)
    return active, parsed


def _validate_config(high, low, hold, bonus, urgent, defer_min_slack):
    high = _figure("high_watermark", high, minimum=0, exclusive_minimum=True)
    low = _figure("low_watermark", low, minimum=0, exclusive_minimum=True)
    if low > high:
        raise ValueError("low_watermark must be <= high_watermark")
    if high > 10:
        raise ValueError("high_watermark must be <= 10")
    hold = _figure("hold_seconds", hold, minimum=0)
    bonus = _figure("incumbency_bonus", bonus, minimum=1)
    if bonus > 10:
        raise ValueError("incumbency_bonus must be <= 10")
    urgent = _figure("urgent_slack_seconds", urgent, minimum=0)
    defer_min_slack = _figure("defer_min_slack_seconds", defer_min_slack, minimum=0)
    return high, low, hold, bonus, urgent, defer_min_slack


def plan_load_shedding(jobs, capacity, *, now=None, previous=None,
                       protected_classes=None, high_watermark=1.0,
                       low_watermark=0.85, hold_seconds=0.0,
                       incumbency_bonus=1.25, urgent_slack_seconds=300.0,
                       defer_min_slack_seconds=0.0):
    """Plan keep/defer/shed for ``jobs`` against free ``capacity`` units.

    ``jobs`` is an iterable of dicts (see module docstring); ``capacity`` is a
    number of free units, ``{"free_units": n, "paid_units": m}`` (paid is
    ignored), or ``None`` when load/capacity is unknown.  Returns a
    JSON-serialisable plan dict including the ``state`` to pass back as
    ``previous`` next cycle.  Raises ``ValueError`` on malformed input.
    """
    high, low, hold, bonus, urgent, defer_min = _validate_config(
        high_watermark, low_watermark, hold_seconds, incumbency_bonus,
        urgent_slack_seconds, defer_min_slack_seconds)
    if now is None:
        now = time.time()
    now = _figure("now", now, minimum=-_MAX_FIGURE)
    if protected_classes is None:
        protected = DEFAULT_PROTECTED_CLASSES
    else:
        if isinstance(protected_classes, (str, bytes)) \
                or not hasattr(protected_classes, "__iter__"):
            raise ValueError("protected_classes must be an iterable of class names")
        protected = frozenset(
            _text("protected class", name, MAX_CLASS_CHARS)
            for name in protected_classes)
    free, paid_ignored = _parse_capacity(capacity)
    was_active, prev = _parse_previous(previous)

    if isinstance(jobs, (str, bytes, dict)) or not hasattr(jobs, "__iter__"):
        raise ValueError("jobs must be an iterable of job dicts")
    parsed, seen = [], set()
    for index, raw in enumerate(jobs):
        if index >= MAX_JOBS:
            raise ValueError(f"too many jobs (max {MAX_JOBS})")
        job = _parse_job(raw, index, now, protected)
        if job["id"] in seen:
            raise ValueError(f"duplicate job id {job['id']!r}")
        seen.add(job["id"])
        parsed.append(job)

    unknown_load = free is None or any(j["cost"] is None for j in parsed)
    # Demand that could actually consume free capacity: paid jobs never do,
    # and expired unprotected/unleased jobs are shed before competing, so
    # neither may keep shedding latched on.
    demand_known = sum(
        j["cost"] for j in parsed if j["cost"] is not None
        and not (j["requires_paid"] and not j["leased"])
        and not (j["slack"] is not None and j["slack"] < 0
                 and not j["leased"] and not j["protected"]))

    # Hysteresis band: engage above high, disengage at/below low, stick between.
    if free is None:
        shedding_active = True
    elif demand_known > free * high or any(j["cost"] is None for j in parsed):
        shedding_active = True
    elif demand_known <= free * low:
        shedding_active = False
    else:
        shedding_active = was_active

    decisions = {}

    def decide(job, action, reason):
        prev_action, prev_since = prev.get(job["id"], (None, None))
        since = prev_since if (prev_action == action and prev_since is not None) else now
        decisions[job["id"]] = {
            "id": job["id"], "action": action, "reason": reason,
            "task_class": job["task_class"], "priority": job["priority"],
            "cost": job["cost"], "value_density": (
                round(job["density"], 6) if job["density"] is not None else None),
            "slack_seconds": (round(job["slack"], 6)
                              if job["slack"] is not None else None),
            "protected": job["protected"], "leased": job["leased"],
            "paid_conflict": bool(job["leased"] and job["requires_paid"]),
            "_since": since,
        }

    def not_kept(job, reason):
        """Defer when postponement can still meet the deadline, else shed."""
        if job["deferrable"] and (job["slack"] is None or job["slack"] > defer_min):
            decide(job, "defer", reason)
        else:
            decide(job, "shed", reason)

    # 1-3: forced outcomes, before any capacity arithmetic.
    candidates = []
    kept_cost = 0.0
    unknown_cost_kept = 0
    for job in parsed:
        if job["leased"]:
            decide(job, "keep", "live_lease")
        elif job["requires_paid"]:
            decide(job, "shed", "paid_capacity_never_assumed")
        elif job["protected"]:
            decide(job, "keep", "protected_class")
        elif job["slack"] is not None and job["slack"] < 0:
            decide(job, "shed", "deadline_expired")
        elif job["cost"] is None:
            not_kept(job, "unknown_cost")
        elif free is None:
            not_kept(job, "unknown_capacity")
        else:
            candidates.append(job)
            continue
        if decisions[job["id"]]["action"] == "keep":
            if job["cost"] is None:
                unknown_cost_kept += 1
            else:
                kept_cost += job["cost"]

    # 4: greedy competition for what free capacity remains.
    remaining = (free - kept_cost) if free is not None else None

    def rank(job):
        prev_action = prev.get(job["id"], (None, None))[0]
        density = job["density"] * (bonus if prev_action == "keep" else 1.0)
        is_urgent = job["slack"] is not None and job["slack"] <= urgent
        return (-job["priority"], 0 if is_urgent else 1, -density,
                job["slack"] if job["slack"] is not None else math.inf,
                job["id"])

    for job in sorted(candidates, key=rank):
        prev_action, prev_since = prev.get(job["id"], (None, None))
        is_urgent = job["slack"] is not None and job["slack"] <= urgent
        # Stickiness applies inside the hysteresis band only: while demand is
        # still above the high watermark the plan re-optimises (incumbency
        # bonus still damps churn), otherwise a sticky job could leave free
        # capacity idle while lower-ranked newcomers take it.
        in_band = (was_active and shedding_active and free is not None
                   and demand_known <= free * high)
        sticky = prev_action in ("defer", "shed") and not is_urgent and (
            in_band
            or (hold > 0 and prev_since is not None and now - prev_since < hold))
        if sticky:
            # Keep the previous flavour of not-kept where still valid; a job
            # that has become non-deferrable/urgent-deadline sheds instead.
            if prev_action == "defer" and job["deferrable"] and (
                    job["slack"] is None or job["slack"] > defer_min):
                decide(job, "defer", "hysteresis_hold")
            else:
                decide(job, "shed", "hysteresis_hold")
        elif job["cost"] <= remaining + 1e-9:
            decide(job, "keep", "fits_free_capacity")
            kept_cost += job["cost"]
            remaining -= job["cost"]
        else:
            not_kept(job, "overload")

    ordered = [decisions[job_id] for job_id in sorted(decisions)]
    counts = {action: sum(1 for d in ordered if d["action"] == action)
              for action in _ACTIONS}
    overcommitted = (max(0.0, kept_cost - free - 1e-9)
                     if free is not None else None)
    state = {
        "shedding_active": shedding_active,
        "since_ts": now,
        "decisions": {d["id"]: {"action": d["action"], "since_ts": d["_since"]}
                      for d in ordered},
    }
    for d in ordered:
        del d["_since"]
    return {
        "now": now,
        "shedding_active": shedding_active,
        "unknown_load": unknown_load,
        "capacity_free_units": free,
        "paid_units_ignored": paid_ignored,
        "demand_known_units": round(demand_known, 6),
        "kept_cost_units": round(kept_cost, 6),
        "unknown_cost_kept": unknown_cost_kept,
        "remaining_free_units": (round(free - kept_cost, 6)
                                 if free is not None else None),
        "overcommitted_by_units": (round(overcommitted, 6)
                                   if overcommitted is not None else None),
        "fits": bool(free is not None and not unknown_cost_kept
                     and kept_cost <= free + 1e-9),
        "counts": counts,
        "keep": [d["id"] for d in ordered if d["action"] == "keep"],
        "defer": [d["id"] for d in ordered if d["action"] == "defer"],
        "shed": [d["id"] for d in ordered if d["action"] == "shed"],
        "decisions": ordered,
        "state": state,
    }


class LoadSheddingPlanner:
    """Stateful wrapper: carries the anti-flap state between cycles.

    Config kwargs are those of :func:`plan_load_shedding` minus ``now`` /
    ``previous``; they are validated on construction so a bad config fails
    before the first cycle, not during an overload.
    """

    def __init__(self, **config):
        allowed = {"protected_classes", "high_watermark", "low_watermark",
                   "hold_seconds", "incumbency_bonus", "urgent_slack_seconds",
                   "defer_min_slack_seconds"}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"unknown planner config keys: {sorted(unknown)}")
        _validate_config(
            config.get("high_watermark", 1.0), config.get("low_watermark", 0.85),
            config.get("hold_seconds", 0.0), config.get("incumbency_bonus", 1.25),
            config.get("urgent_slack_seconds", 300.0),
            config.get("defer_min_slack_seconds", 0.0))
        self._config = dict(config)
        self._state = None
        self._lock = threading.Lock()

    def plan(self, jobs, capacity, *, now=None):
        with self._lock:
            plan = plan_load_shedding(jobs, capacity, now=now,
                                      previous=self._state, **self._config)
            self._state = plan["state"]
            return plan

    def reset(self):
        with self._lock:
            self._state = None
