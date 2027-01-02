"""Offline token-bucket rate smoothing across proven-free providers.

Free tiers are usually rate-limited, not just quota-limited: bursting a
whole queue at one provider earns a 429 even when daily quota remains.
This planner models each provider as a classic token bucket -- a burst
capacity that refills continuously at a fixed rate -- and assigns queued
jobs to whichever provider can serve them soonest, so dispatch is smoothed
and interleaved across providers instead of hammering the first one.

It only *decides*; it sends nothing, opens no socket and reads no
prompt/response text.  Output carries provider/job ids, token counts and
wait offsets only.  One token is one unit of job ``cost`` (default 1).

Fail-closed rules (never weakened here):
* only ``proven_free is True`` providers are eligible -- paid or unknown
  providers are excluded, never assigned work;
* a quota-exhausted provider (``quota_remaining == 0``) gets zero tokens
  regardless of its bucket level, and quota caps the total tokens a
  provider may dispense across the whole plan;
* unknown quota is excluded unless the provider is explicitly local with
  ``quota_unlimited`` -- unknown headroom is never guessed;
* invalid bucket numbers (NaN/inf/bool/negative, zero burst) exclude the
  provider; a zero refill rate is valid but spends only current tokens;
* a job whose cost exceeds a provider's burst capacity can never use that
  provider (the bucket can never hold enough tokens for it).

Fairness: jobs carrying a ``group`` are interleaved round-robin across
groups (first-appearance order, FIFO within a group) before assignment, so
one tenant's backlog cannot monopolise the buckets.  Ungrouped queues keep
their exact order.  Assignment itself is earliest-start-first with ties
broken by provider input order, so the plan is fully deterministic.

CLI: ``python -m megacook.token_bucket_flow [--json]`` reads one JSON
object ``{"providers": [...], "jobs": [...], "options": {...}}`` from
stdin.  ``--json`` writes the plan as JSON; without it, a short human
summary.  Exit 2 on malformed input.
"""
from __future__ import annotations

import json
import math
import sys
from collections import deque

MAX_PROVIDERS = 256
MAX_JOBS = 10_000
MAX_ID_CHARS = 128
MAX_RATE_PER_SEC = 1_000_000_000.0
MAX_BURST = 1_000_000_000.0
MAX_QUOTA = 1_000_000_000_000.0
MAX_COST = 1_000_000_000.0
MAX_WAIT_SECONDS = 31_536_000.0  # one year; beyond that is not a plan
MAX_INPUT_CHARS = 4_000_000


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value, lo, hi):
    """Return float(value) if a finite number in [lo, hi], else None."""
    if not _is_number(value):
        return None
    out = float(value)
    if not math.isfinite(out) or out < lo or out > hi:
        return None
    return out


def _clean_id(value):
    if isinstance(value, str) and value.strip():
        value = value.strip()
        if len(value) <= MAX_ID_CHARS and all(
                ch.isprintable() and not ch.isspace() for ch in value):
            return value
    return None


def _first_id(record, keys):
    for key in keys:
        if key in record:
            return _clean_id(record.get(key))
    return None


def _first_present(record, keys):
    for key in keys:
        if key in record:
            return record.get(key)
    return None


def _is_local(record) -> bool:
    if record.get("local") is True:
        return True
    location = record.get("location")
    return isinstance(location, str) and location.strip().lower() == "local"


class _Bucket:
    """One provider's bucket plus its reservation state.

    ``level`` is the token level at time ``last_t`` after the last
    reservation; refill between reservations is computed analytically, so
    a plan over a huge queue stays O(jobs x providers) with no ticking.
    """

    __slots__ = ("name", "index", "rate", "burst", "tokens_now", "clamped",
                 "quota", "quota_left", "level", "last_t", "assigned_jobs",
                 "assigned_tokens")

    def __init__(self, name, index, rate, burst, tokens, clamped, quota):
        self.name = name
        self.index = index
        self.rate = rate
        self.burst = burst
        self.tokens_now = tokens
        self.clamped = clamped
        self.quota = quota  # None means local-unlimited
        self.quota_left = quota
        self.level = tokens
        self.last_t = 0.0
        self.assigned_jobs = 0
        self.assigned_tokens = 0.0

    @property
    def quota_exhausted(self) -> bool:
        return self.quota is not None and self.quota <= 0.0

    def earliest(self, cost):
        """Earliest dispatch offset for ``cost`` tokens, or None if never."""
        if self.quota_exhausted:
            return None
        if cost > self.burst:
            return None  # bucket can never hold enough tokens
        if self.quota_left is not None and cost > self.quota_left:
            return None
        if self.level >= cost:
            return self.last_t
        if self.rate <= 0.0:
            return None  # spends only what it already holds
        when = self.last_t + (cost - self.level) / self.rate
        # A denormal-tiny rate overflows to inf; a wait beyond the schedule
        # cap is not a usable plan slot either.  Both fail closed.
        if not math.isfinite(when) or when > MAX_WAIT_SECONDS:
            return None
        return when

    def reserve(self, cost, when):
        # Refill (capped at burst) up to the dispatch instant, then spend.
        level = min(self.burst, self.level + self.rate * (when - self.last_t))
        self.level = max(0.0, level - cost)
        self.last_t = when
        if self.quota_left is not None:
            self.quota_left -= cost
        self.assigned_jobs += 1
        self.assigned_tokens += cost

    def wait_for_token(self):
        """Seconds until at least one whole token is available, or None."""
        if self.quota_exhausted or self.burst < 1.0:
            return None
        if self.tokens_now >= 1.0:
            return 0.0
        if self.rate <= 0.0:
            return None
        wait = (1.0 - self.tokens_now) / self.rate
        return wait if math.isfinite(wait) and wait <= MAX_WAIT_SECONDS else None

    def time_to_full(self):
        if self.tokens_now >= self.burst:
            return 0.0
        if self.rate <= 0.0:
            return None
        full = (self.burst - self.tokens_now) / self.rate
        return full if math.isfinite(full) and full <= MAX_WAIT_SECONDS else None

    def report(self):
        wait = self.wait_for_token()
        full = self.time_to_full()
        return {
            "provider": self.name,
            "refill_rate_per_sec": self.rate,
            "burst_capacity": self.burst,
            # Quota-exhausted providers get zero tokens, full stop.
            "tokens_available": 0.0 if self.quota_exhausted else round(self.tokens_now, 6),
            "tokens_clamped": self.clamped,
            "quota_remaining": self.quota,
            "quota_exhausted": self.quota_exhausted,
            "quota_remaining_after": (None if self.quota_left is None
                                      else round(self.quota_left, 6)),
            "wait_for_token_seconds": None if wait is None else round(wait, 6),
            "time_to_full_seconds": None if full is None else round(full, 6),
            "assigned_jobs": self.assigned_jobs,
            "assigned_tokens": round(self.assigned_tokens, 6),
        }


def _parse_providers(providers):
    """Return (buckets, excluded); first record per provider id wins."""
    buckets, excluded, seen = [], [], set()
    if not isinstance(providers, (list, tuple)):
        return buckets, excluded
    for index, record in enumerate(providers):
        if not isinstance(record, dict):
            excluded.append({"provider": None, "reason": "invalid_provider"})
            continue
        name = _first_id(record, ("provider", "model", "model_id", "id", "name"))
        if name is None:
            excluded.append({"provider": None, "reason": "invalid_provider"})
            continue
        if index >= MAX_PROVIDERS:
            excluded.append({"provider": name, "reason": "too_many_providers"})
            continue
        if name in seen:
            excluded.append({"provider": name, "reason": "duplicate_provider"})
            continue
        seen.add(name)
        if record.get("proven_free") is not True:
            excluded.append({"provider": name, "reason": "not_proven_free"})
            continue
        rate = _finite(_first_present(
            record, ("refill_rate_per_sec", "rate_per_sec", "refill_per_sec")),
            0.0, MAX_RATE_PER_SEC)
        burst = _finite(_first_present(
            record, ("burst_capacity", "capacity", "burst")), 0.0, MAX_BURST)
        tokens = _finite(_first_present(
            record, ("tokens_available", "current_tokens", "tokens")),
            0.0, MAX_BURST)
        if rate is None or burst is None or burst <= 0.0 or tokens is None:
            excluded.append({"provider": name, "reason": "invalid_bucket"})
            continue
        if "quota_remaining" in record:
            quota = _finite(record.get("quota_remaining"), 0.0, MAX_QUOTA)
            if quota is None:
                excluded.append({"provider": name, "reason": "invalid_bucket"})
                continue
        elif record.get("quota_unlimited") is True and _is_local(record):
            quota = None
        else:
            excluded.append({"provider": name, "reason": "unknown_quota"})
            continue
        clamped = tokens > burst
        buckets.append(_Bucket(name, index, rate, burst,
                               min(tokens, burst), clamped, quota))
    return buckets, excluded


def _parse_jobs(jobs):
    """Return (parsed, unscheduled); parsed keeps queue order."""
    parsed, unscheduled, seen = [], [], set()
    if not isinstance(jobs, (list, tuple)):
        return parsed, unscheduled
    for index, record in enumerate(jobs):
        if not isinstance(record, dict):
            unscheduled.append({"job": None, "reason": "invalid_job"})
            continue
        name = _first_id(record, ("job", "job_id", "id", "name"))
        if name is None:
            unscheduled.append({"job": None, "reason": "invalid_job"})
            continue
        if index >= MAX_JOBS:
            unscheduled.append({"job": name, "reason": "queue_too_large"})
            continue
        if name in seen:
            unscheduled.append({"job": name, "reason": "duplicate_job"})
            continue
        seen.add(name)
        raw_cost = _first_present(record, ("cost", "cost_tokens", "tokens"))
        cost = 1.0 if raw_cost is None and not any(
            k in record for k in ("cost", "cost_tokens", "tokens")) else \
            _finite(raw_cost, 0.0, MAX_COST)
        if cost is None or cost <= 0.0:
            unscheduled.append({"job": name, "reason": "invalid_cost"})
            continue
        group = _clean_id(record.get("group")) \
            if isinstance(record.get("group"), str) else None
        parsed.append({"job": name, "cost": cost, "group": group})
    return parsed, unscheduled


def _fair_order(parsed):
    """Round-robin across groups; ungrouped queues keep exact order."""
    if not any(job["group"] is not None for job in parsed):
        return list(parsed)
    queues, order = {}, []
    for job in parsed:
        key = job["group"]
        if key not in queues:
            queues[key] = deque()
            order.append(key)
        queues[key].append(job)
    out = []
    while len(out) < len(parsed):
        for key in order:
            if queues[key]:
                out.append(queues[key].popleft())
    return out


def plan_token_bucket(providers, jobs, options=None) -> dict:
    """Plan smoothed dispatch of ``jobs`` across free-provider buckets.

    Pure and deterministic: inputs are not mutated, nothing is sent.
    """
    options = options if isinstance(options, dict) else {}
    horizon = _finite(options.get("max_wait_seconds"), 0.0, MAX_WAIT_SECONDS) \
        if "max_wait_seconds" in options else None
    buckets, excluded = _parse_providers(providers)
    parsed, unscheduled = _parse_jobs(jobs)
    fair = _fair_order(parsed)

    schedule = []
    for sequence, job in enumerate(fair):
        best, best_when = None, None
        for bucket in buckets:  # input order breaks ties
            when = bucket.earliest(job["cost"])
            if when is not None and (best_when is None or when < best_when - 1e-12):
                best, best_when = bucket, when
        if best is None:
            unscheduled.append({"job": job["job"],
                                "reason": "no_provider_can_serve"})
            continue
        if horizon is not None and best_when > horizon:
            # Beyond the horizon: report, do not consume tokens.
            unscheduled.append({"job": job["job"], "reason": "beyond_horizon"})
            continue
        best.reserve(job["cost"], best_when)
        schedule.append({
            "job": job["job"],
            "provider": best.name,
            "group": job["group"],
            "cost_tokens": job["cost"],
            "sequence": sequence,
            "start_offset_seconds": round(best_when, 6),
            "wait_seconds": round(best_when, 6),
        })
    # Interleaving order is dispatch-time order; sequence breaks ties so
    # the fair queue order is preserved among simultaneous dispatches.
    schedule.sort(key=lambda s: (s["start_offset_seconds"], s["sequence"]))

    return {
        "schedule": schedule,
        "fair_order": [job["job"] for job in fair],
        "providers": [bucket.report() for bucket in buckets],
        "excluded": excluded,
        "unscheduled": unscheduled,
        "scheduled_count": len(schedule),
        "unscheduled_count": len(unscheduled),
        "total_tokens": round(sum(s["cost_tokens"] for s in schedule), 6),
        "makespan_seconds": round(
            max((s["start_offset_seconds"] for s in schedule), default=0.0), 6),
        "max_wait_seconds": horizon,
    }


# Short alias matching the other *_flow planners.
plan = plan_token_bucket


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out


def _reject_constant(value):
    raise ValueError(f"non-finite constant: {value}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    if argv:
        print(f"unknown arguments: {' '.join(argv)}", file=sys.stderr)
        return 2
    raw = sys.stdin.read(MAX_INPUT_CHARS + 1)
    try:
        if len(raw) > MAX_INPUT_CHARS:
            raise ValueError("input too large")
        payload = json.loads(raw, object_pairs_hook=_strict_object,
                             parse_constant=_reject_constant)
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        providers = payload.get("providers", [])
        jobs = payload.get("jobs", [])
        options = payload.get("options", {})
        if not isinstance(providers, list) or not isinstance(jobs, list) \
                or not isinstance(options, dict):
            raise ValueError("providers/jobs must be lists, options an object")
    except (ValueError, TypeError) as exc:
        print(f"malformed input: {exc}", file=sys.stderr)
        return 2
    result = plan_token_bucket(providers, jobs, options)
    if as_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"scheduled {result['scheduled_count']} job(s), "
              f"{result['unscheduled_count']} unscheduled, "
              f"makespan {result['makespan_seconds']}s")
        for entry in result["schedule"]:
            print(f"  +{entry['start_offset_seconds']}s {entry['job']} "
                  f"-> {entry['provider']} ({entry['cost_tokens']} tokens)")
        for entry in result["unscheduled"]:
            print(f"  unscheduled {entry['job']}: {entry['reason']}")
        for entry in result["excluded"]:
            print(f"  excluded {entry['provider']}: {entry['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
