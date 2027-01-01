"""Use-it-or-lose-it scheduling for expiring free quota.

Free tiers reset on a clock: headroom still unused at the reset is lost,
while deferrable background jobs sit queued for tomorrow's fresh quota.
This module is the missing planner between the two.  Given a snapshot of
per-provider quota (remaining units + reset time, e.g. from
``Store.quota_snapshot()`` or the persisted rate-limit headers) and a list
of deferrable jobs, it proposes pulling jobs forward into headroom that
would otherwise expire unused.

Safety shape, matching the rest of megacook:

* **Pure and offline.**  No network, no file or store writes, no prompt or
  content fields anywhere in the inputs or outputs -- only ids, unit
  costs, durations and timestamps.  A plan is advisory: the store's
  atomic ``consume_result()`` remains the admission proof, so a stale
  plan can never spend past a bucket.
* **£0 wall.**  A provider is used only when the caller proves it free
  (``free is True``); paid *and unknown* status are excluded.  The hard
  paid deny-list from :mod:`megacook.config` wins over a caller's claim,
  and the flat-subscription lane (``opencode-go``, labelled
  "not zero-cost" in :mod:`megacook.freekeys`) is excluded too.
* **Unknown reset fails closed.**  Without a known future reset time
  there is no evidence the headroom is expiring, so the provider
  contributes nothing.  Malformed numbers (bool, NaN, inf, strings,
  negatives) likewise exclude that provider/job, never widen anything.
* **Reserve for priority arrivals.**  Pull-forward may only spend above
  a reserve floor: the store's interactive+normal reserves, an explicit
  unit/fraction floor, and/or the expected priority arrivals before the
  reset (which naturally shrinks as expiry nears).  The largest floor
  wins; floors are not summed, so wiring several does not double-count.
* **Never exceed quota.**  Unit arithmetic is exact (``Fraction``), job
  finish must land before ``reset_at - safety_margin``, per-minute caps
  are honoured as a token bucket (or, when only the current minute's
  remainder is known, as a hard cap on starts), and concurrency lanes
  bound how many pulled-forward jobs run at once per provider.
* **Private stays local.**  A ``private`` job is only assigned to a
  provider explicitly marked ``locality="local"``; remote and
  unknown-locality providers are refused for it.

Jobs are considered earliest-deadline first, then by value density, and
each is placed on the soonest-expiring provider that fits it (best-fit
on remaining usable units as tie-break), so the quota closest to being
lost is spent first.  Everything is deterministic for a given input set.
"""
from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass
from fractions import Fraction

from .config import PAID_PROVIDERS

# Flat-subscription lane: marginal cost is not per-token, but it is not
# zero-cost either (freekeys labels it so), so expiring-quota pull-forward
# must not treat it as free headroom.
NOT_ZERO_COST_PROVIDERS = frozenset({"opencode-go"})

PRIORITIES = ("interactive", "normal", "background")
LOCALITIES = ("local", "remote", "unknown")

MAX_PROVIDERS = 512
MAX_JOBS = 20_000
MAX_UNITS = 10 ** 15
MAX_DURATION_SECONDS = 31 * 86400
MAX_CONCURRENT = 1024

_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

_PROVIDER_FIELDS = frozenset({
    "provider", "free", "daily_remaining", "reset_at", "daily_limit",
    "minute_remaining", "requests_per_minute", "reserve_interactive",
    "reserve_normal", "priority_reserve_units", "locality",
    "available_at", "max_concurrent",
})
_JOB_FIELDS = frozenset({
    "job_id", "cost_units", "duration_seconds", "priority", "deferrable",
    "private", "providers", "not_before", "deadline", "enqueued_at",
    "value",
})


@dataclass(frozen=True)
class ProviderQuota:
    """One provider's expiring-quota snapshot.  ``free`` must be exactly
    True (proven free) to be usable; ``reset_at`` must be a known future
    epoch second.  ``daily_remaining`` is gross remaining units before
    the reserve floors are subtracted."""

    provider: str
    free: bool | None = None
    daily_remaining: float | None = None
    reset_at: float | None = None
    daily_limit: float | None = None
    minute_remaining: float | None = None
    requests_per_minute: float | None = None
    reserve_interactive: float = 0
    reserve_normal: float = 0
    priority_reserve_units: float | None = None
    locality: str = "unknown"
    available_at: float | None = None
    max_concurrent: int = 1


@dataclass(frozen=True)
class DeferrableJob:
    """A queued job that may be pulled forward.  Carries no content."""

    job_id: str
    cost_units: float
    duration_seconds: float
    priority: str = "background"
    deferrable: bool = True
    private: bool = False
    providers: tuple = ()
    not_before: float | None = None
    deadline: float | None = None
    enqueued_at: float | None = None
    value: float = 1.0


@dataclass(frozen=True)
class Headroom:
    provider: str
    eligible: bool
    reason: str
    remaining_units: float
    reserve_units: float
    usable_units: float
    reset_at: float | None
    seconds_to_reset: float | None

    def to_dict(self):
        return {
            "provider": self.provider, "eligible": self.eligible,
            "reason": self.reason,
            "remaining_units": _num(self.remaining_units),
            "reserve_units": _num(self.reserve_units),
            "usable_units": _num(self.usable_units),
            "reset_at": self.reset_at,
            "seconds_to_reset": self.seconds_to_reset,
        }


@dataclass(frozen=True)
class Assignment:
    job_id: str
    provider: str
    start_at: float
    finish_at: float
    cost_units: float
    reset_at: float

    def to_dict(self):
        return {
            "job_id": self.job_id, "provider": self.provider,
            "start_at": self.start_at, "finish_at": self.finish_at,
            "cost_units": _num(self.cost_units), "reset_at": self.reset_at,
        }


@dataclass(frozen=True)
class Deferred:
    job_id: str
    reason: str

    def to_dict(self):
        return {"job_id": self.job_id, "reason": self.reason}


@dataclass(frozen=True)
class Plan:
    generated_at: float
    headroom: tuple
    assignments: tuple
    deferred: tuple
    total_cost_units: float

    def to_dict(self):
        return {
            "generated_at": self.generated_at,
            "headroom": [h.to_dict() for h in self.headroom],
            "assignments": [a.to_dict() for a in self.assignments],
            "deferred": [d.to_dict() for d in self.deferred],
            "total_cost_units": _num(self.total_cost_units),
        }


# ------------------------------------------------------------------ numbers

def _frac(value):
    """Exact Fraction for a finite non-bool int/float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if abs(value) > MAX_UNITS:
        return None
    # str() round-trips floats, so 0.1 means exactly 1/10 here rather
    # than its binary expansion; sums then never drift past a quota.
    return Fraction(str(value))


def _num(value):
    """JSON-friendly number: int when whole, else float."""
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else float(value)
    if isinstance(value, float) and value.is_integer() and abs(value) <= MAX_UNITS:
        return int(value)
    return value


def _epoch(value):
    """A finite non-negative epoch second as float, else None."""
    frac = _frac(value)
    if frac is None or frac < 0:
        return None
    return float(frac)


def _ceil_frac(value: Fraction) -> Fraction:
    return Fraction(-(-value.numerator // value.denominator))


def _valid_name(value):
    return isinstance(value, str) and _NAME_RE.fullmatch(value) is not None


def _label(value, pattern):
    return value if isinstance(value, str) and pattern.fullmatch(value) \
        else "<invalid>"


# -------------------------------------------------------------- parameters

class _Params:
    def __init__(self, now, horizon_seconds, priority_reserve_units,
                 priority_reserve_fraction,
                 expected_priority_units_per_hour, safety_margin_seconds):
        epoch = _epoch(now)
        if epoch is None:
            raise ValueError("now must be a finite non-negative epoch second")
        self.now = epoch
        if horizon_seconds is None:
            self.horizon = None
        else:
            horizon = _frac(horizon_seconds)
            if horizon is None or horizon <= 0:
                raise ValueError("horizon_seconds must be positive or None")
            self.horizon = float(horizon)
        reserve = _frac(priority_reserve_units)
        if reserve is None or reserve < 0:
            raise ValueError("priority_reserve_units must be >= 0")
        self.reserve_units = reserve
        fraction = _frac(priority_reserve_fraction)
        if fraction is None or not 0 <= fraction <= 1:
            raise ValueError("priority_reserve_fraction must be in [0, 1]")
        self.reserve_fraction = fraction
        rate = _frac(expected_priority_units_per_hour)
        if rate is None or rate < 0:
            raise ValueError("expected_priority_units_per_hour must be >= 0")
        self.expected_rate = rate
        margin = _frac(safety_margin_seconds)
        if margin is None or margin < 0:
            raise ValueError("safety_margin_seconds must be >= 0")
        self.safety_margin = float(margin)


def _collection(value, field, cap):
    if isinstance(value, (str, bytes, dict)) or value is None:
        raise ValueError(f"{field} must be a collection")
    try:
        items = list(value)
    except TypeError:
        raise ValueError(f"{field} must be a collection") from None
    if len(items) > cap:
        raise ValueError(f"{field} has more than {cap} entries")
    return items


# --------------------------------------------------------------- providers

class _ProviderState:
    __slots__ = ("quota", "headroom", "usable_left", "lanes", "tokens",
                 "rpm", "last_refill", "start_cursor", "starts_left")

    def __init__(self, quota, headroom, usable):
        self.quota = quota
        self.headroom = headroom
        self.usable_left = usable
        start = max(headroom.reset_at - headroom.seconds_to_reset,
                    quota.available_at or 0.0)
        self.lanes = [start] * quota.max_concurrent
        heapq.heapify(self.lanes)
        self.tokens = (_frac(quota.minute_remaining)
                       if quota.minute_remaining is not None else None)
        self.rpm = (_frac(quota.requests_per_minute)
                    if quota.requests_per_minute is not None else None)
        self.last_refill = start
        self.start_cursor = start
        # Minute remainder known but refill rate unknown: fail closed to
        # that many starts in total before the reset.
        self.starts_left = None
        if self.tokens is not None and self.rpm is None:
            self.starts_left = int(self.tokens)  # floor for Fraction >= 0


def _coerce_provider(item):
    if isinstance(item, ProviderQuota):
        return item
    if isinstance(item, dict):
        if set(item) <= _PROVIDER_FIELDS:
            try:
                return ProviderQuota(**item)
            except TypeError:
                pass
        # Keep only a well-formed name for the report; unknown keys
        # (which might carry content) are never carried through.
        if _valid_name(item.get("provider")):
            return ProviderQuota(provider=item["provider"])
    return None


def _assess_provider(quota, params, seen):
    """Return (Headroom, usable Fraction).  Ineligible => usable 0."""
    name = _label(getattr(quota, "provider", None), _NAME_RE) \
        if quota is not None else "<invalid>"
    remaining = _frac(quota.daily_remaining) if quota is not None else None
    reset = _epoch(quota.reset_at) if quota is not None else None
    seconds = (reset - params.now) if reset is not None else None

    def head(eligible, reason, reserve=Fraction(0), usable=Fraction(0)):
        return Headroom(
            provider=name, eligible=eligible, reason=reason,
            remaining_units=_num(remaining) if remaining is not None
            and remaining >= 0 else 0,
            reserve_units=_num(reserve), usable_units=_num(usable),
            reset_at=reset,
            seconds_to_reset=(seconds if seconds is not None
                              and seconds > 0 else
                              (0.0 if seconds is not None else None)),
        ), usable

    if quota is None or not _valid_name(quota.provider):
        return head(False, "invalid_provider")
    if quota.provider in seen:
        return head(False, "duplicate_provider")
    seen.add(quota.provider)
    if quota.provider in NOT_ZERO_COST_PROVIDERS:
        return head(False, "not_zero_cost")
    if quota.provider in PAID_PROVIDERS:
        return head(False, "paid_provider")
    if quota.free is not True:
        return head(False, "paid_or_unknown_free_status")
    if remaining is None or remaining < 0:
        return head(False, "invalid_remaining")
    if quota.locality not in LOCALITIES:
        return head(False, "invalid_provider")
    if (not isinstance(quota.max_concurrent, int)
            or isinstance(quota.max_concurrent, bool)
            or not 1 <= quota.max_concurrent <= MAX_CONCURRENT):
        return head(False, "invalid_provider")
    if quota.available_at is not None and _epoch(quota.available_at) is None:
        return head(False, "invalid_provider")
    for value, allow_zero in (
            (quota.daily_limit, True), (quota.minute_remaining, True),
            (quota.requests_per_minute, False),
            (quota.reserve_interactive, True),
            (quota.reserve_normal, True),
            (quota.priority_reserve_units, True)):
        if value is None:
            continue
        frac = _frac(value)
        if frac is None or frac < 0 or (not allow_zero and frac == 0):
            return head(False, "invalid_provider")
    # Minute caps count whole starts; a fractional cap is malformed
    # evidence, not something to round in the caller's favour.
    for value in (quota.minute_remaining, quota.requests_per_minute):
        if value is not None and _frac(value).denominator != 1:
            return head(False, "invalid_provider")
    if quota.daily_limit is not None \
            and remaining > _frac(quota.daily_limit):
        return head(False, "invalid_provider")
    if quota.minute_remaining is not None \
            and quota.requests_per_minute is not None \
            and _frac(quota.minute_remaining) \
            > _frac(quota.requests_per_minute):
        return head(False, "invalid_provider")
    if quota.reset_at is None:
        return head(False, "unknown_reset_time")
    if reset is None:
        return head(False, "invalid_reset_time")
    if seconds <= 0:
        return head(False, "reset_already_passed")
    if params.horizon is not None and seconds > params.horizon:
        return head(False, "reset_beyond_horizon")

    floors = [params.reserve_units,
              _frac(quota.reserve_interactive or 0)
              + _frac(quota.reserve_normal or 0)]
    if quota.priority_reserve_units is not None:
        floors.append(_frac(quota.priority_reserve_units))
    if params.reserve_fraction > 0:
        base = _frac(quota.daily_limit) if quota.daily_limit is not None \
            else remaining
        floors.append(_ceil_frac(params.reserve_fraction * base))
    if params.expected_rate > 0:
        floors.append(_ceil_frac(
            params.expected_rate * Fraction(str(seconds)) / 3600))
    reserve = min(remaining, max(floors))
    usable = remaining - reserve
    return head(True, "ok", reserve=reserve, usable=usable)


def _assess_all(providers, params):
    items = _collection(providers, "providers", MAX_PROVIDERS)
    seen = set()
    states = []
    for item in items:
        quota = _coerce_provider(item)
        headroom, usable = _assess_provider(quota, params, seen)
        states.append(_ProviderState(quota, headroom, usable)
                      if headroom.eligible else
                      _Ineligible(quota, headroom))
    return states


class _Ineligible:
    __slots__ = ("quota", "headroom", "usable_left")

    def __init__(self, quota, headroom):
        self.quota = quota
        self.headroom = headroom
        self.usable_left = Fraction(0)


def expiring_headroom(providers, *, now, horizon_seconds=4 * 3600,
                      priority_reserve_units=0,
                      priority_reserve_fraction=0.0,
                      expected_priority_units_per_hour=0.0):
    """Per-provider expiring headroom, sorted by provider name.

    ``usable_units`` is what pull-forward may spend: gross remaining
    minus the priority-arrival reserve floor, and zero whenever the
    provider is paid/unknown, its reset is unknown/past/beyond the
    horizon, or its snapshot is malformed.
    """
    params = _Params(now, horizon_seconds, priority_reserve_units,
                     priority_reserve_fraction,
                     expected_priority_units_per_hour, 0.0)
    states = _assess_all(providers, params)
    return tuple(sorted((s.headroom for s in states),
                        key=lambda h: h.provider))


# -------------------------------------------------------------------- jobs

def _coerce_job(item):
    if isinstance(item, DeferrableJob):
        return item
    if isinstance(item, dict):
        if set(item) <= _JOB_FIELDS:
            try:
                return DeferrableJob(**item)
            except TypeError:
                pass
        if isinstance(item.get("job_id"), str) \
                and _JOB_ID_RE.fullmatch(item["job_id"]):
            # Id only, for the deferred report; the row itself is refused.
            return DeferrableJob(job_id=item["job_id"], cost_units=0,
                                 duration_seconds=0)
    return None


def _validate_job(job):
    """Return (reason_or_None, cost Fraction, duration float)."""
    if job is None or not isinstance(job.job_id, str) \
            or not _JOB_ID_RE.fullmatch(job.job_id) or ".." in job.job_id:
        return "invalid_job", None, None
    if job.deferrable is not True:
        return "not_deferrable", None, None
    if job.priority not in PRIORITIES:
        return "invalid_job", None, None
    if job.priority == "interactive":
        return "priority_not_deferrable", None, None
    if not isinstance(job.private, bool):
        return "invalid_job", None, None
    cost = _frac(job.cost_units)
    duration = _frac(job.duration_seconds)
    if cost is None or cost <= 0:
        return "invalid_job", None, None
    if duration is None or duration <= 0 \
            or duration > MAX_DURATION_SECONDS:
        return "invalid_job", None, None
    value = _frac(job.value)
    if value is None or value < 0:
        return "invalid_job", None, None
    for stamp in (job.not_before, job.deadline, job.enqueued_at):
        if stamp is not None and _epoch(stamp) is None:
            return "invalid_job", None, None
    providers = job.providers
    if isinstance(providers, (str, bytes, dict)) or providers is None:
        return "invalid_job", None, None
    try:
        providers = list(providers)
    except TypeError:
        return "invalid_job", None, None
    if len(providers) > MAX_PROVIDERS \
            or any(not _valid_name(p) for p in providers):
        return "invalid_job", None, None
    return None, cost, float(duration)


def _candidate_start(state, job, params):
    """Earliest start on this provider, or None if the minute cap is spent.

    Starts are kept non-decreasing per provider so token-bucket
    accounting stays exact even with several concurrency lanes.
    """
    if state.starts_left is not None and state.starts_left <= 0:
        return None
    start = max(state.lanes[0], state.start_cursor, params.now,
                state.quota.available_at or 0.0,
                job.not_before or 0.0)
    if state.tokens is not None and state.rpm is not None:
        elapsed = max(0.0, start - state.last_refill)
        available = min(state.rpm,
                        state.tokens + state.rpm * Fraction(str(elapsed)) / 60)
        if available < 1:
            wait = float((1 - available) * 60 / state.rpm)
            start += wait
    return start


def _commit(state, start, finish, cost):
    heapq.heapreplace(state.lanes, finish)
    state.usable_left -= cost
    state.start_cursor = start
    if state.starts_left is not None:
        state.starts_left -= 1
    if state.tokens is not None and state.rpm is not None:
        elapsed = max(0.0, start - state.last_refill)
        state.tokens = min(
            state.rpm,
            state.tokens + state.rpm * Fraction(str(elapsed)) / 60) - 1
        state.last_refill = start


def plan_pull_forward(providers, jobs, *, now, horizon_seconds=4 * 3600,
                      priority_reserve_units=0,
                      priority_reserve_fraction=0.0,
                      expected_priority_units_per_hour=0.0,
                      safety_margin_seconds=0.0):
    """Plan pulling deferrable jobs into expiring free headroom.

    Returns a :class:`Plan`: per-provider headroom, assignments that fit
    (cost within usable units above the reserve, finish before
    ``reset_at - safety_margin_seconds`` and any job deadline, minute
    caps and concurrency honoured), and every other job deferred with a
    reason.  Advisory only -- admission still goes through the store.
    """
    params = _Params(now, horizon_seconds, priority_reserve_units,
                     priority_reserve_fraction,
                     expected_priority_units_per_hour, safety_margin_seconds)
    states = _assess_all(providers, params)
    eligible = [s for s in states if s.headroom.eligible]
    items = _collection(jobs, "jobs", MAX_JOBS)

    deferred = []
    ready = []
    seen_jobs = set()
    for item in items:
        job = _coerce_job(item)
        label = _label(getattr(job, "job_id", None), _JOB_ID_RE) \
            if job is not None else "<invalid>"
        if job is not None and isinstance(job.job_id, str) \
                and _JOB_ID_RE.fullmatch(job.job_id):
            if job.job_id in seen_jobs:
                deferred.append(Deferred(job.job_id, "duplicate_job"))
                continue
            seen_jobs.add(job.job_id)
        reason, cost, duration = _validate_job(job)
        if reason is not None:
            deferred.append(Deferred(label, reason))
            continue
        if job.deadline is not None and job.deadline <= params.now:
            deferred.append(Deferred(job.job_id, "deadline_passed"))
            continue
        ready.append((job, cost, duration))

    def order(entry):
        job, cost, _duration = entry
        density = _frac(job.value) / cost
        return (job.deadline if job.deadline is not None else math.inf,
                -density,
                job.enqueued_at if job.enqueued_at is not None else math.inf,
                job.job_id)

    ready.sort(key=order)

    assignments = []
    total = Fraction(0)
    for job, cost, duration in ready:
        allow = set(job.providers)
        pool = [s for s in eligible
                if not allow or s.quota.provider in allow]
        if job.private:
            local = [s for s in pool if s.quota.locality == "local"]
            if not local:
                deferred.append(Deferred(
                    job.job_id,
                    "private_requires_local" if pool
                    else "no_eligible_provider"))
                continue
            pool = local
        if not pool:
            deferred.append(Deferred(job.job_id, "no_eligible_provider"))
            continue

        fits = []
        saw_quota = saw_time = saw_deadline_only = False
        for state in pool:
            if cost > state.usable_left:
                continue
            saw_quota = True
            start = _candidate_start(state, job, params)
            if start is None:
                continue
            finish = start + duration
            reset = state.headroom.reset_at
            if finish > reset - params.safety_margin:
                saw_time = True
                continue
            if job.deadline is not None and finish > job.deadline:
                saw_deadline_only = True
                continue
            fits.append((reset, state.usable_left - cost,
                         state.quota.provider, state, start, finish))
        if not fits:
            if saw_deadline_only:
                reason = "misses_deadline"
            elif saw_time:
                reason = "does_not_fit_before_expiry"
            elif saw_quota:
                reason = "minute_cap_reached"
            else:
                reason = "insufficient_expiring_headroom"
            deferred.append(Deferred(job.job_id, reason))
            continue
        _reset, _left, _name, state, start, finish = min(
            fits, key=lambda f: (f[0], f[1], f[2]))
        _commit(state, start, finish, cost)
        total += cost
        assignments.append(Assignment(
            job_id=job.job_id, provider=state.quota.provider,
            start_at=start, finish_at=finish, cost_units=_num(cost),
            reset_at=state.headroom.reset_at))

    headroom = tuple(sorted((s.headroom for s in states),
                            key=lambda h: h.provider))
    deferred.sort(key=lambda d: (d.job_id, d.reason))
    return Plan(generated_at=params.now, headroom=headroom,
                assignments=tuple(assignments),
                deferred=tuple(deferred), total_cost_units=_num(total))


# ---------------------------------------------------------------- adapters

def _free_set(free_providers):
    if isinstance(free_providers, (str, bytes)) or free_providers is None:
        raise ValueError("free_providers must be a collection of names")
    try:
        names = list(free_providers)
    except TypeError:
        raise ValueError(
            "free_providers must be a collection of names") from None
    return {n for n in names if _valid_name(n)}


def _locality_map(localities):
    if localities is None:
        return {}
    if not isinstance(localities, dict):
        raise ValueError("localities must be a mapping or None")
    return {k: v for k, v in localities.items()
            if _valid_name(k) and v in LOCALITIES}


def providers_from_quota_snapshot(snapshot, *, free_providers,
                                  localities=None):
    """Adapt ``Store.quota_snapshot()`` output to ProviderQuota rows.

    The binding (smallest) bucket caps the provider: its
    ``remaining_background`` is already net of the store's priority
    reserves, so reserves are not subtracted twice.  Any bucket with an
    unknown reset makes the provider's reset unknown (fail closed), an
    active cooldown becomes ``available_at``, and providers not named in
    ``free_providers`` keep unknown free status and are excluded.
    """
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be a mapping")
    free = _free_set(free_providers)
    locality = _locality_map(localities)
    rows = []
    for name in sorted(snapshot, key=lambda n: str(n)):
        entry = snapshot[name]
        buckets = entry.get("buckets") if isinstance(entry, dict) else None
        if not isinstance(buckets, dict) or not buckets:
            rows.append(ProviderQuota(provider=name if _valid_name(name)
                                      else "<invalid>",
                                      free=True if name in free else None))
            continue
        binding = None  # (background_remaining Fraction, reset, bucket)
        unknown_reset = False
        minute = rpm = None
        malformed = False
        for key_name, bucket in buckets.items():
            if not isinstance(bucket, dict):
                malformed = True
                continue
            if isinstance(key_name, str) \
                    and key_name.startswith("neurons:"):
                # Neuron units are not request units; mixing them into
                # the binding minimum would be nonsense either way.
                # The store still checks the neuron bucket atomically
                # at admission, as it does every bucket.
                continue
            background = _frac(bucket.get("remaining_background"))
            if background is None:
                gross = _frac(bucket.get("daily_remaining"))
                reserve_i = _frac(bucket.get("reserve_interactive") or 0)
                reserve_n = _frac(bucket.get("reserve_normal") or 0)
                if gross is None or reserve_i is None or reserve_n is None:
                    malformed = True
                    continue
                background = max(Fraction(0), gross - reserve_i - reserve_n)
            if background < 0:
                malformed = True
                continue
            reset = bucket.get("next_daily_reset")
            if _epoch(reset) is None:
                unknown_reset = True
            key = (background, reset if _epoch(reset) is not None
                   else math.inf)
            if binding is None or key < binding[0]:
                binding = (key, background, reset)
            for field in ("minute_remaining", "rpm"):
                value = bucket.get(field)
                if value is None:
                    continue
                frac = _frac(value)
                if frac is None or frac < 0:
                    malformed = True
                    continue
                if field == "minute_remaining":
                    minute = frac if minute is None else min(minute, frac)
                else:
                    rpm = frac if rpm is None else min(rpm, frac)
        cooldowns = entry.get("cooldowns") if isinstance(entry, dict) \
            else None
        available_at = None
        if isinstance(cooldowns, dict):
            untils = [_epoch(c.get("until")) for c in cooldowns.values()
                      if isinstance(c, dict)]
            untils = [u for u in untils if u is not None]
            if untils:
                available_at = max(untils)
        rows.append(ProviderQuota(
            provider=name if _valid_name(name) else "<invalid>",
            free=True if name in free else None,
            daily_remaining=(None if malformed or binding is None
                             else _num(binding[1])),
            reset_at=(None if unknown_reset or binding is None
                      else binding[2]),
            minute_remaining=_num(minute) if minute is not None else None,
            requests_per_minute=_num(rpm) if rpm is not None else None,
            locality=locality.get(name, "unknown"),
            available_at=available_at,
        ))
    return rows


def providers_from_rate_limit_headers(summary, *, free_providers,
                                      localities=None):
    """Adapt ``Store.rate_limit_header_summary()`` output.

    Scopes for one provider (provider-wide and per-model) all constrain
    it: the smallest ``remaining_requests`` binds, and any scope with an
    unknown ``reset_at`` makes the reset unknown (fail closed).  Header
    evidence is advisory, exactly as in the store: local quota remains
    the admission authority.
    """
    if not isinstance(summary, dict):
        raise ValueError("summary must be a mapping")
    free = _free_set(free_providers)
    locality = _locality_map(localities)
    grouped = {}
    for scope in sorted(summary, key=lambda s: str(s)):
        row = summary[scope]
        if not isinstance(row, dict):
            continue
        name = row.get("provider")
        if not _valid_name(name):
            continue
        grouped.setdefault(name, []).append(row)
    rows = []
    for name in sorted(grouped):
        binding = None
        unknown_reset = False
        malformed = False
        for row in grouped[name]:
            remaining = _frac(row.get("remaining_requests"))
            if remaining is None or remaining < 0:
                malformed = True
                continue
            reset = row.get("reset_at")
            if _epoch(reset) is None:
                unknown_reset = True
            key = (remaining, reset if _epoch(reset) is not None
                   else math.inf)
            if binding is None or key < binding[0]:
                binding = (key, remaining, reset,
                           _frac(row.get("limit_requests")))
        rows.append(ProviderQuota(
            provider=name,
            free=True if name in free else None,
            daily_remaining=(None if malformed or binding is None
                             else _num(binding[1])),
            reset_at=(None if unknown_reset or binding is None
                      else binding[2]),
            daily_limit=(_num(binding[3]) if binding is not None
                         and binding[3] is not None else None),
            locality=locality.get(name, "unknown"),
        ))
    return rows
