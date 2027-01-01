"""Per-job queue ETA with a confidence interval, from proven-free service.

Why: megacook can say how deep the queue is (remote_queue status, the
autoscaler's queue_depth) but not the thing an operator actually asks --
"when will *this* job finish, and how sure are you?"  This module answers
that from a plain snapshot, offline, with no I/O and no spend:

* **Position** -- pending jobs are ordered the way the router's priority
  gate admits them: effective priority (interactive > normal > background,
  one level gained per ageing interval waited, FIFO inside a level), except
  that **priority jumps are bounded**: no job is overtaken by more than
  ``max_priority_jumps`` later-enqueued jobs, so a stream of interactive
  work cannot starve a background job indefinitely within one snapshot.
* **Service rate by model class** -- estimated only from samples explicitly
  marked ``proven_free`` (the £0 wall: an unproven sample never makes a
  rate, and never skews one).  A class with fewer than ``min_samples``
  proven-free samples has *no* rate.
* **In-flight remaining** -- a live lease is pinned: it keeps its server
  slot and cannot be jumped, and pending ETAs wait for its estimated
  remaining time (mean service minus elapsed, floored so an overdue lease
  is never assumed finished).  An expired lease is not pinned; the job
  requeues as pending, matching remote_queue's lease-expiry semantics.
* **Unknown, not zero** -- if any work a job must wait for (or the job
  itself) has no proven-free rate, its ETA is ``None`` with
  ``status="unknown"`` and the offending classes named.  A free server slot
  still gives an exact start, and a mean-based upper bound is reported
  when one is computable.  Nothing is ever reported as a fake 0.
* **Confidence interval + deadline breach** -- finish-time variance sums
  the service variance along the server chain the job actually waits on,
  plus the standard error of each class mean it depends on.  The interval
  is a normal approximation at the requested confidence, and
  ``deadline_breach_probability`` is P(finish after deadline) under the
  same approximation, with a flag at a configurable threshold.  A deadline
  already past is a certain breach (probability 1) even when the ETA
  itself is unknown.

Inputs are plain mappings, shaped like ``remote_queue.QueueStore.status()``
job rows (ISO timestamps, ``kind``/``model``) or richer rows carrying
``model_class``, ``priority``, ``enqueued_ts``, ``started_ts``,
``lease_until_ts`` and ``deadline_ts``.  Service samples are mappings with
``model_class``, ``duration_s``, ``proven_free`` and optional
``finished_ts``.  Inputs are never mutated.  This module only estimates:
it does not claim, lease, admit, send or spend anything, and it does not
touch the kill switch, sendguard, leases or the yes-gate.
"""
from __future__ import annotations

import bisect
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import NormalDist

from .store import PRIORITIES

MAX_JOBS = 8192
MAX_SAMPLES = 100_000
MAX_CLASSES = 512
MAX_TEXT = 128
MAX_DURATION_S = 7 * 86400.0
MAX_TIMESTAMP = 4102444800.0  # 2100-01-01 UTC
FUTURE_SKEW_S = 300.0
JOB_STATES = ("pending", "leased", "done", "failed")
_NORMAL = NormalDist()


@dataclass(frozen=True)
class ServiceRate:
    """Proven-free service rate for one model class."""

    model_class: str
    mean_s: float
    sd_s: float
    samples: int

    @property
    def rate_per_s(self) -> float:
        return 1.0 / self.mean_s

    @property
    def rate_per_hour(self) -> float:
        return 3600.0 / self.mean_s

    @property
    def mean_standard_error_s(self) -> float:
        return self.sd_s / math.sqrt(self.samples)


@dataclass(frozen=True)
class QueueEta:
    """ETA for one job.  ``None`` means unknown -- never a fabricated 0."""

    job_id: str
    state: str
    status: str  # "known" | "unknown" | "terminal"
    reason: str
    model_class: str | None
    position: int | None  # 1-based among pending; 0 = leased/pinned
    pending_ahead: int | None
    inflight_count: int
    inflight_remaining_s: float | None  # earliest live-lease remaining
    effective_parallelism: int
    effective_priority: str
    priority_jumps_suffered: int
    mean_service_s: float | None
    service_rate_per_hour: float | None
    samples_used: int
    eta_start_s: float | None
    eta_finish_s: float | None
    eta_finish_upper_bound_s: float | None
    start_ci_low_s: float | None
    start_ci_high_s: float | None
    ci_low_s: float | None  # finish CI
    ci_high_s: float | None
    confidence: float
    deadline_breach_probability: float | None
    deadline_breach_flag: bool | None
    unknown_classes: tuple
    excluded_unproven_samples: int
    excluded_stale_samples: int
    expired_leases_requeued: int

    @property
    def finish_known(self) -> bool:
        return self.eta_finish_s is not None

    def to_dict(self) -> dict:
        out = {name: getattr(self, name) for name in self.__dataclass_fields__}
        out["unknown_classes"] = list(self.unknown_classes)
        out["finish_known"] = self.finish_known
        return out


# ---------------------------------------------------------------- validation

def _finite_number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field} must be finite")
    return out


def _bounded_int(value, field, low, high):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{field} must be {low}..{high}")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ValueError(f"{field} must be non-empty text up to {MAX_TEXT} chars")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    return value.strip()


def _timestamp(value, field):
    """Epoch seconds from a number or an ISO-8601 string (status rows)."""
    if isinstance(value, str):
        if len(value) > 40:
            raise ValueError(f"{field} timestamp too long")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{field} is not a valid timestamp") from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        out = parsed.timestamp()
    else:
        out = _finite_number(value, field)
    if not -MAX_TIMESTAMP <= out <= MAX_TIMESTAMP:
        raise ValueError(f"{field} timestamp out of range")
    return out


def _first_timestamp(row, fields):
    for field in fields:
        value = row.get(field)
        if value is not None:
            return _timestamp(value, field)
    return None


def _check_params(now, parallelism, confidence, min_samples,
                  max_priority_jumps, ageing_seconds, breach_threshold,
                  max_sample_age_s):
    now = _finite_number(now, "now")
    if not -MAX_TIMESTAMP <= now <= MAX_TIMESTAMP:
        raise ValueError("now timestamp out of range")
    parallelism = _bounded_int(parallelism, "parallelism", 1, 256)
    confidence = _finite_number(confidence, "confidence")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1 (exclusive)")
    # A CI needs a variance, so a rate needs at least two proven samples.
    min_samples = _bounded_int(min_samples, "min_samples", 2, 10_000)
    max_priority_jumps = _bounded_int(
        max_priority_jumps, "max_priority_jumps", 0, 10_000)
    ageing_seconds = _finite_number(ageing_seconds, "ageing_seconds")
    if not 0.0 < ageing_seconds <= 7 * 86400.0:
        raise ValueError("ageing_seconds must be positive")
    breach_threshold = _finite_number(breach_threshold, "breach_threshold")
    if not 0.0 < breach_threshold <= 1.0:
        raise ValueError("breach_threshold must be in (0, 1]")
    if max_sample_age_s is not None:
        max_sample_age_s = _finite_number(max_sample_age_s, "max_sample_age_s")
        if max_sample_age_s <= 0:
            raise ValueError("max_sample_age_s must be positive")
    return (now, parallelism, confidence, min_samples, max_priority_jumps,
            ageing_seconds, breach_threshold, max_sample_age_s)


# ------------------------------------------------------------------- samples

class _Rates:
    def __init__(self, samples, *, now, min_samples, max_sample_age_s):
        if not isinstance(samples, (list, tuple)):
            raise ValueError("samples must be a list of mappings")
        if len(samples) > MAX_SAMPLES:
            raise ValueError(f"at most {MAX_SAMPLES} samples")
        durations = {}
        self.proven_counts = {}
        self.excluded_unproven = 0
        self.excluded_stale = 0
        for row in samples:
            if not isinstance(row, dict):
                raise ValueError("each sample must be a mapping")
            cls = _text(row.get("model_class") or row.get("class")
                        or row.get("kind"), "sample model_class")
            duration = _finite_number(row.get("duration_s"), "duration_s")
            if not 0.0 < duration <= MAX_DURATION_S:
                raise ValueError("duration_s must be positive and bounded")
            finished = _first_timestamp(row, ("finished_ts", "finished_at"))
            # £0 wall: only an explicit True proves the sample was free.
            if row.get("proven_free") is not True:
                self.excluded_unproven += 1
                continue
            if finished is not None and (
                    finished > now + FUTURE_SKEW_S
                    or (max_sample_age_s is not None
                        and now - finished > max_sample_age_s)):
                self.excluded_stale += 1
                continue
            durations.setdefault(cls, []).append(duration)
            if len(durations) > MAX_CLASSES:
                raise ValueError(f"at most {MAX_CLASSES} model classes")
        self.by_class = {}
        for cls, values in durations.items():
            self.proven_counts[cls] = len(values)
            if len(values) < min_samples:
                continue
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            self.by_class[cls] = ServiceRate(
                model_class=cls, mean_s=mean, sd_s=math.sqrt(var),
                samples=len(values))
        self.min_samples = min_samples

    def unknown_reason(self, classes):
        parts = []
        for cls in classes:
            have = self.proven_counts.get(cls, 0)
            parts.append(
                f"{cls!r} ({have} proven-free sample(s), "
                f"need {self.min_samples})")
        return "unknown service rate for model class(es): " + ", ".join(parts)


def service_rates(samples, *, now=None, min_samples=3, max_sample_age_s=None):
    """Proven-free service rates by model class (sufficient classes only)."""
    now = time.time() if now is None else now
    now, _, _, min_samples, _, _, _, max_sample_age_s = _check_params(
        now, 1, 0.9, min_samples, 0, 30.0, 0.5, max_sample_age_s)
    return dict(_Rates(samples, now=now, min_samples=min_samples,
                       max_sample_age_s=max_sample_age_s).by_class)


# ---------------------------------------------------------------------- jobs

class _Job:
    __slots__ = ("job_id", "state", "model_class", "seq", "enqueued_ts",
                 "started_ts", "lease_until_ts", "deadline_ts", "finished_ts",
                 "rank", "effective_priority", "expired_lease", "fifo_index")

    def __init__(self, row, seq, now, ageing_seconds):
        if not isinstance(row, dict):
            raise ValueError("each job must be a mapping")
        self.job_id = _text(row.get("id"), "job id")
        state = row.get("state")
        if state not in JOB_STATES:
            raise ValueError(f"job {self.job_id!r} has unknown state {state!r}")
        self.state = state
        cls = row.get("model_class") or row.get("kind") or row.get("model")
        self.model_class = _text(cls, "model_class") if cls else None
        self.seq = seq
        enqueued = _first_timestamp(
            row, ("enqueued_ts", "created_ts", "enqueued_at", "created_at"))
        self.enqueued_ts = now if enqueued is None else enqueued
        lease = row.get("lease") if isinstance(row.get("lease"), dict) else {}
        self.started_ts = _first_timestamp(
            row, ("started_ts", "acquired_ts", "started_at"))
        if self.started_ts is None and lease.get("acquired_ts") is not None:
            self.started_ts = _timestamp(lease["acquired_ts"], "acquired_ts")
        self.lease_until_ts = _first_timestamp(
            row, ("lease_until_ts", "lease_until"))
        if self.lease_until_ts is None and lease.get("lease_until_ts") is not None:
            self.lease_until_ts = _timestamp(
                lease["lease_until_ts"], "lease_until_ts")
        self.deadline_ts = _first_timestamp(row, ("deadline_ts", "deadline_at"))
        self.finished_ts = _first_timestamp(row, ("finished_ts", "finished_at"))
        priority = row.get("priority")
        # Unknown priority fails closed to normal, as in store.consume_result.
        rank = PRIORITIES.index(priority) if priority in PRIORITIES else 1
        waited = max(0.0, now - self.enqueued_ts)
        steps = int(waited // ageing_seconds)
        self.rank = max(0, rank - steps)
        self.effective_priority = PRIORITIES[self.rank]
        self.expired_lease = (
            state == "leased" and self.lease_until_ts is not None
            and self.lease_until_ts <= now)

    @property
    def pending(self):
        return self.state == "pending" or self.expired_lease

    @property
    def leased_live(self):
        return self.state == "leased" and not self.expired_lease


def _effective_order(pending, max_priority_jumps):
    """Priority order with bounded overtaking.

    Returns [(job, jumps_suffered)] in admission order.  A job whose bypass
    count reaches the bound is pinned: the FIFO-earliest pinned job goes
    next, so no job is overtaken more than ``max_priority_jumps`` times and
    its position is at most its FIFO position plus the bound.
    """
    fifo = sorted(pending, key=lambda j: (j.enqueued_ts, j.seq))
    for index, job in enumerate(fifo):
        job.fifo_index = index
    buckets = [deque() for _ in PRIORITIES]
    for job in fifo:
        buckets[job.rank].append(job)
    picked_fifo = []  # sorted fifo indexes already admitted
    order = []
    remaining = len(fifo)
    while remaining:
        heads = [bucket[0] for bucket in buckets if bucket]

        def bypass(job):
            later_picked = len(picked_fifo) - bisect.bisect_right(
                picked_fifo, job.fifo_index)
            return later_picked

        pinned = [job for job in heads if bypass(job) >= max_priority_jumps]
        if pinned:
            chosen = min(pinned, key=lambda j: j.fifo_index)
        else:
            chosen = min(heads, key=lambda j: (j.rank, j.fifo_index))
        buckets[chosen.rank].popleft()
        order.append((chosen, bypass(chosen)))
        bisect.insort(picked_fifo, chosen.fifo_index)
        remaining -= 1
    return order


# ---------------------------------------------------------------- simulation

class _Slot:
    """One server: exact free time, or unknown with a mean-based bound."""

    __slots__ = ("free", "upper_free", "process_var", "counts",
                 "unknown_classes")

    def __init__(self, free, process_var=0.0, counts=None,
                 unknown_classes=frozenset(), upper_free=None):
        self.free = free
        self.upper_free = upper_free
        self.process_var = process_var
        self.counts = counts or {}
        self.unknown_classes = unknown_classes

    def guaranteed_free_by(self):
        return self.free if self.free is not None else self.upper_free

    def sd(self, rates):
        var = self.process_var
        for cls, count in self.counts.items():
            var += (count * rates.by_class[cls].mean_standard_error_s) ** 2
        return math.sqrt(var)


def _remaining(job, rate, now):
    """Estimated seconds left on a live lease; never assumed finished."""
    if job.started_ts is None:
        return rate.mean_s
    elapsed = max(0.0, now - job.started_ts)
    if elapsed < rate.mean_s:
        return rate.mean_s - elapsed
    # Overdue but still leased: never assume it has finished.  The floor
    # is bounded by half the mean so a stuck lease cannot dominate forever.
    return min(0.5 * rate.mean_s, 0.5 * rate.sd_s + 0.1 * rate.mean_s)


def _round(value):
    return None if value is None else round(float(value), 6)


def _breach(deadline_ts, now, eta_finish, sd, threshold):
    if deadline_ts is None:
        return None, None
    budget = deadline_ts - now
    if budget < 0:
        return 1.0, True
    if eta_finish is None:
        return None, None
    if sd == 0.0:
        prob = 1.0 if eta_finish > budget else 0.0
    else:
        prob = 1.0 - _NORMAL.cdf((budget - eta_finish) / sd)
    prob = min(1.0, max(0.0, prob))
    return round(prob, 6), prob >= threshold


def _estimate(jobs, samples, *, now, parallelism, confidence, min_samples,
              max_priority_jumps, ageing_seconds, breach_threshold,
              max_sample_age_s):
    (now, parallelism, confidence, min_samples, max_priority_jumps,
     ageing_seconds, breach_threshold, max_sample_age_s) = _check_params(
        now, parallelism, confidence, min_samples, max_priority_jumps,
        ageing_seconds, breach_threshold, max_sample_age_s)
    if not isinstance(jobs, (list, tuple)):
        raise ValueError("jobs must be a list of mappings")
    if len(jobs) > MAX_JOBS:
        raise ValueError(f"at most {MAX_JOBS} jobs")
    rates = _Rates(samples, now=now, min_samples=min_samples,
                   max_sample_age_s=max_sample_age_s)
    parsed = [_Job(row, seq, now, ageing_seconds)
              for seq, row in enumerate(jobs)]
    ids = [job.job_id for job in parsed]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate job ids")
    leased = [job for job in parsed if job.leased_live]
    pending = [job for job in parsed if job.pending]
    terminal = [job for job in parsed
                if job.state in ("done", "failed") and not job.pending]
    expired = sum(1 for job in parsed if job.expired_lease)
    effective_parallelism = max(parallelism, len(leased))
    z = _NORMAL.inv_cdf((1.0 + confidence) / 2.0)

    def make(job, **fields):
        rate = rates.by_class.get(job.model_class) if job.model_class else None
        base = dict(
            job_id=job.job_id, state=job.state, model_class=job.model_class,
            inflight_count=len(leased),
            effective_parallelism=effective_parallelism,
            effective_priority=job.effective_priority,
            mean_service_s=_round(rate.mean_s) if rate else None,
            service_rate_per_hour=(
                _round(rate.rate_per_hour) if rate else None),
            samples_used=(rates.proven_counts.get(job.model_class, 0)
                          if job.model_class else 0),
            confidence=confidence,
            excluded_unproven_samples=rates.excluded_unproven,
            excluded_stale_samples=rates.excluded_stale,
            expired_leases_requeued=expired,
            inflight_remaining_s=_round(snapshot_inflight_remaining),
        )
        base.update(fields)
        return QueueEta(**base)

    results = {}
    snapshot_inflight_remaining = None

    # Live leases are pinned to their slots first.
    slots = []
    for job in leased:
        rate = rates.by_class.get(job.model_class) if job.model_class else None
        if rate is None:
            unknown = (job.model_class,) if job.model_class else ("<none>",)
            slots.append(_Slot(None, unknown_classes=frozenset(unknown)))
            prob, flag = _breach(job.deadline_ts, now, None, 0.0,
                                 breach_threshold)
            results[job.job_id] = make(
                job, status="unknown", reason=rates.unknown_reason(unknown),
                position=0, pending_ahead=0, priority_jumps_suffered=0,
                inflight_remaining_s=None,
                eta_start_s=0.0, eta_finish_s=None,
                eta_finish_upper_bound_s=None, start_ci_low_s=0.0,
                start_ci_high_s=0.0, ci_low_s=None, ci_high_s=None,
                deadline_breach_probability=prob,
                deadline_breach_flag=flag, unknown_classes=unknown)
        else:
            remaining = _remaining(job, rate, now)
            fraction = min(1.0, remaining / rate.mean_s)
            slot = _Slot(remaining,
                         process_var=(fraction * rate.sd_s) ** 2,
                         counts={job.model_class: fraction})
            slots.append(slot)
            sd = slot.sd(rates)
            prob, flag = _breach(job.deadline_ts, now, remaining, sd,
                                 breach_threshold)
            results[job.job_id] = make(
                job, status="known", reason="live lease pinned; remaining "
                "service estimated from proven-free rate",
                position=0, pending_ahead=0, priority_jumps_suffered=0,
                inflight_remaining_s=_round(remaining),
                eta_start_s=0.0, eta_finish_s=_round(remaining),
                eta_finish_upper_bound_s=None, start_ci_low_s=0.0,
                start_ci_high_s=0.0,
                ci_low_s=_round(max(0.0, remaining - z * sd)),
                ci_high_s=_round(remaining + z * sd),
                deadline_breach_probability=prob,
                deadline_breach_flag=flag, unknown_classes=())
    leased_remaining = [slot.free for slot in slots]
    if not leased:
        snapshot_inflight_remaining = 0.0
    elif all(value is not None for value in leased_remaining):
        snapshot_inflight_remaining = min(leased_remaining)
    else:
        snapshot_inflight_remaining = None
    while len(slots) < effective_parallelism:
        slots.append(_Slot(0.0))

    order = _effective_order(pending, max_priority_jumps)
    for position, (job, jumps) in enumerate(order, start=1):
        rate = rates.by_class.get(job.model_class) if job.model_class else None
        known_slots = [slot for slot in slots if slot.free is not None]
        unknown_slots = [slot for slot in slots if slot.free is None]
        earliest_known = min(known_slots, key=lambda s: s.free, default=None)
        if earliest_known is not None and (
                earliest_known.free == 0.0 or not unknown_slots):
            chosen, start = earliest_known, earliest_known.free
            upper_start = start
        else:
            start = None
            bounded = [slot for slot in slots
                       if slot.guaranteed_free_by() is not None]
            chosen = (min(bounded, key=lambda s: s.guaranteed_free_by())
                      if bounded else slots[0])
            upper_start = chosen.guaranteed_free_by()
        finish = (start + rate.mean_s
                  if start is not None and rate is not None else None)
        upper_finish = None
        if finish is None and upper_start is not None and rate is not None:
            upper_finish = upper_start + rate.mean_s
        unknown = set()
        if start is None:
            for slot in unknown_slots:
                unknown.update(slot.unknown_classes)
        if rate is None:
            unknown.add(job.model_class or "<none>")
        unknown = tuple(sorted(unknown))

        if finish is not None:
            counts = dict(chosen.counts)
            counts[job.model_class] = counts.get(job.model_class, 0.0) + 1.0
            finish_slot = _Slot(
                finish, process_var=chosen.process_var + rate.sd_s ** 2,
                counts=counts)
            sd_start = chosen.sd(rates)
            sd_finish = finish_slot.sd(rates)
            prob, flag = _breach(job.deadline_ts, now, finish, sd_finish,
                                 breach_threshold)
            results[job.job_id] = make(
                job, status="known", reason="proven-free rate for every "
                "job waited on", position=position,
                pending_ahead=position - 1, priority_jumps_suffered=jumps,
                eta_start_s=_round(start), eta_finish_s=_round(finish),
                eta_finish_upper_bound_s=None,
                start_ci_low_s=_round(max(0.0, start - z * sd_start)),
                start_ci_high_s=_round(start + z * sd_start),
                ci_low_s=_round(max(0.0, finish - z * sd_finish)),
                ci_high_s=_round(finish + z * sd_finish),
                deadline_breach_probability=prob,
                deadline_breach_flag=flag, unknown_classes=())
            slots[slots.index(chosen)] = finish_slot
        else:
            prob, flag = _breach(job.deadline_ts, now, None, 0.0,
                                 breach_threshold)
            sd_start = chosen.sd(rates) if start is not None else None
            results[job.job_id] = make(
                job, status="unknown", reason=rates.unknown_reason(unknown),
                position=position, pending_ahead=position - 1,
                priority_jumps_suffered=jumps,
                eta_start_s=_round(start), eta_finish_s=None,
                eta_finish_upper_bound_s=_round(upper_finish),
                start_ci_low_s=(_round(max(0.0, start - z * sd_start))
                                if start is not None else None),
                start_ci_high_s=(_round(start + z * sd_start)
                               if start is not None else None),
                ci_low_s=None, ci_high_s=None,
                deadline_breach_probability=prob,
                deadline_breach_flag=flag, unknown_classes=unknown)
            slots[slots.index(chosen)] = _Slot(
                None, unknown_classes=frozenset(unknown),
                upper_free=upper_finish)

    for job in terminal:
        if job.deadline_ts is not None and job.finished_ts is not None:
            prob = 1.0 if job.finished_ts > job.deadline_ts else 0.0
            flag = prob >= breach_threshold
        elif job.deadline_ts is not None and job.deadline_ts < now:
            prob, flag = None, None  # finished sometime; cannot tell
        else:
            prob, flag = None, None
        results[job.job_id] = make(
            job, status="terminal", reason=f"job already {job.state}",
            position=None, pending_ahead=None, priority_jumps_suffered=0,
            inflight_remaining_s=None,
            eta_start_s=None, eta_finish_s=None,
            eta_finish_upper_bound_s=None, start_ci_low_s=None,
            start_ci_high_s=None, ci_low_s=None, ci_high_s=None,
            deadline_breach_probability=prob, deadline_breach_flag=flag,
            unknown_classes=())

    ordered = [results[job.job_id] for job in leased]
    ordered += [results[job.job_id] for job, _ in order]
    ordered += [results[job.job_id] for job in terminal]
    return ordered, results


def estimate_queue_etas(jobs, samples, *, now=None, parallelism=1,
                        confidence=0.9, min_samples=3, max_priority_jumps=8,
                        ageing_seconds=30.0, breach_threshold=0.5,
                        max_sample_age_s=None):
    """ETAs for every leased (pinned, first) and pending job, in order."""
    ordered, _ = _estimate(
        jobs, samples, now=time.time() if now is None else now,
        parallelism=parallelism, confidence=confidence,
        min_samples=min_samples, max_priority_jumps=max_priority_jumps,
        ageing_seconds=ageing_seconds, breach_threshold=breach_threshold,
        max_sample_age_s=max_sample_age_s)
    return [eta for eta in ordered if eta.status != "terminal"]


def estimate_job_eta(jobs, samples, job_id, *, now=None, parallelism=1,
                     confidence=0.9, min_samples=3, max_priority_jumps=8,
                     ageing_seconds=30.0, breach_threshold=0.5,
                     max_sample_age_s=None):
    """ETA for one job by id (pending, leased or terminal)."""
    _, results = _estimate(
        jobs, samples, now=time.time() if now is None else now,
        parallelism=parallelism, confidence=confidence,
        min_samples=min_samples, max_priority_jumps=max_priority_jumps,
        ageing_seconds=ageing_seconds, breach_threshold=breach_threshold,
        max_sample_age_s=max_sample_age_s)
    if job_id not in results:
        raise KeyError(job_id)
    return results[job_id]
