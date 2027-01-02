"""Offline quota-aware job scheduler: a deterministic assignment *plan*.

Given free models with daily/monthly caps and a job count (plus a per-job
token estimate), produce which model should take how many jobs in which
quota window, spilling into later day windows up to a horizon, with any
remainder flagged as overflow. Nothing here calls a provider, spends money,
or reserves quota: it is a planning view over the same windows the store
enforces, so an operator (or a batch runner) can see *before* starting
whether a batch fits today's free quota, where it would spill, and what
would not fit at all.

Wiring to the real APIs, deliberately:

- Day windows come from :func:`megacook.store.day_window` in each model's
  ``reset_timezone``/``reset_time`` (the provider reset the store buckets
  use), and monthly windows from :func:`megacook.store.month_window` in UTC
  (the store's monthly bucket is always UTC, whatever the daily reset is).
- The £0 wall is :func:`megacook.config.check_free`: a model that is not
  explicitly ``free = true``, a paid provider, a non-``:free`` OpenRouter id
  or a non-allowlisted id is excluded with a reason, never scheduled. A
  contradictory ``paid = true`` marker also excludes.
- Ordering is quality-first: with a ``quality_store`` it is
  :func:`megacook.quality.explain_order` for the task ``category``;
  otherwise each model's optional ``quality`` score (neutral prior 0.5 when
  absent/invalid, mirroring ``quality.PRIOR_QUALITY``). Ties break on
  ``(provider, id)`` so the plan is identical for any input order.

Caps mirror the store buckets: ``daily``/``monthly`` are request caps for
the model, ``provider_daily``/``provider_monthly`` are the shared provider
buckets (e.g. OpenRouter's pool shared by all its free models) and are not
double-counted across models of one provider. Optional
``daily_token_cap``/``monthly_token_cap`` (and provider variants) bound the
token estimate the same way. ``*_used`` fields describe the *current*
window only; later windows start fresh, and a monthly cap resets when the
spill crosses into a new UTC month.

Fail-closed on hostile numbers, like the store: a cap that is negative,
NaN/inf, a bool, a string, fractional or absurdly huge excludes the model
(it is never read as "unlimited"); only an absent monthly/token cap means
"no such bucket", matching the store. Allocation is aggregated arithmetic
(O(models x horizon)), so a huge job count plans instantly and overflows
honestly instead of looping per job.
"""
from __future__ import annotations

import math
import re
import time

from .config import ConfigError, check_free
from .quality import PRIOR_QUALITY, explain_order
from .store import day_window, month_window

# Bounds in the store's spirit (MAX_USAGE_TOKENS / MAX_COUNTER): generous for
# any real free tier, small enough that poisoned values cannot widen a plan.
MAX_CAP = 10 ** 12
MAX_JOBS = 10 ** 12
MAX_TOKENS_PER_JOB = 10 ** 12
MAX_HORIZON_DAYS = 366

_RESET_RE = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")

# (field, required) request/token caps read from a model entry.
_CAPS = (
    ("daily", True), ("monthly", False),
    ("daily_token_cap", False), ("monthly_token_cap", False),
    ("provider_daily", False), ("provider_monthly", False),
    ("provider_daily_token_cap", False),
    ("provider_monthly_token_cap", False),
)
_USED = (
    "daily_used", "monthly_used", "daily_tokens_used", "monthly_tokens_used",
    "provider_daily_used", "provider_monthly_used",
    "provider_daily_tokens_used", "provider_monthly_tokens_used",
)


def _count(value, field, maximum):
    """A validated non-negative int count, or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        raise ValueError(
            f"{field} must be an integer in [0, {maximum}], got {value!r}")
    return value


def _cap(entry, field, required):
    """One cap from a model entry: int, None (no bucket), or raise ValueError."""
    if field not in entry or entry[field] is None:
        if required:
            raise ValueError(f"missing {field} cap (unknown quota fails closed)")
        return None
    return _count(entry[field], field, MAX_CAP)


def _quality(value):
    """An explicit quality score in [0, 1]; invalid -> the neutral prior."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return PRIOR_QUALITY
    try:
        score = float(value)
    except OverflowError:
        return PRIOR_QUALITY
    if not math.isfinite(score):
        return PRIOR_QUALITY
    return min(1.0, max(0.0, score))


def _validate(entry, extra_providers):
    """Normalise one model entry, or raise ValueError with the reason."""
    if not isinstance(entry, dict):
        raise ValueError("model entry must be an object")
    provider, mid = entry.get("provider"), entry.get("id")
    if entry.get("enabled") is False:
        raise ValueError("disabled")
    if entry.get("paid") is True:
        raise ValueError("paid model refused (£0 wall)")
    # check_free validates provider/id shape, free is True, the paid-provider
    # deny and the exact free-id allowlists in one place.
    try:
        check_free(provider, {"id": mid, "free": entry.get("free")},
                   extra=extra_providers)
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc
    tz = entry.get("reset_timezone", "UTC")
    reset = entry.get("reset_time", "00:00")
    if not isinstance(tz, str) or not tz:
        raise ValueError(f"invalid reset_timezone {tz!r}")
    if not isinstance(reset, str) or not _RESET_RE.fullmatch(reset):
        raise ValueError(f"invalid reset_time {reset!r} (want HH:MM)")
    out = {"provider": provider, "id": mid, "model": f"{provider}/{mid}",
           "reset_timezone": tz, "reset_time": reset,
           "quality": _quality(entry.get("quality"))}
    for field, required in _CAPS:
        out[field] = _cap(entry, field, required)
    for field in _USED:
        out[field] = _count(entry.get(field, 0), field, MAX_CAP) \
            if entry.get(field) is not None else 0
    return out


def _order(models, category, quality_store, cfg, now):
    """Quality-first order with a deterministic (provider, id) tie-break."""
    models.sort(key=lambda m: (m["provider"], m["id"]))
    if quality_store is not None:
        rows = explain_order(
            [(m["provider"], m["id"]) for m in models], category=category,
            quality_store=quality_store, cfg=cfg, now=now)
        by_key = {(m["provider"], m["id"]): m for m in models}
        ordered = []
        for row in rows:
            entry = by_key[(row["provider"], row["id"])]
            entry["quality"] = row["quality"] if row["sufficient"] \
                else PRIOR_QUALITY
            ordered.append(entry)
        return ordered
    return sorted(models,
                  key=lambda m: (-m["quality"], m["provider"], m["id"]))


class _Buckets:
    """Remaining requests/tokens per quota bucket, created lazily.

    Keys carry the window start, so a shared provider bucket is one bucket
    for every model in that window, a monthly bucket persists across the
    day windows inside its month, and a new month/day starts fresh.
    """

    def __init__(self):
        self.remaining = {}  # key -> [requests_left, tokens_left|None]

    def get(self, key, cap, token_cap, used, tokens_used):
        bucket = self.remaining.get(key)
        if bucket is None:
            bucket = [max(0, cap - used) if cap is not None else None,
                      max(0, token_cap - tokens_used)
                      if token_cap is not None else None]
            self.remaining[key] = bucket
        return bucket


def _capacity(buckets, tokens_per_job):
    """Jobs that fit every bucket at once (requests and token estimate)."""
    room = None
    for requests_left, tokens_left in buckets:
        if requests_left is not None:
            room = requests_left if room is None else min(room, requests_left)
        if tokens_left is not None and tokens_per_job:
            by_tokens = tokens_left // tokens_per_job
            room = by_tokens if room is None else min(room, by_tokens)
    return room if room is not None else 0


def plan_quota_schedule(models, job_count, *, tokens_per_job=0, now=None,
                        category="code", quality_store=None, cfg=None,
                        horizon_days=7, extra_providers=()):
    """Plan ``job_count`` jobs over free models' daily/monthly quota windows.

    ``models`` is an iterable of dicts: ``provider``, ``id``, ``free``,
    ``daily`` (required request cap), optional ``monthly``,
    ``daily_token_cap``/``monthly_token_cap``, shared
    ``provider_daily``/``provider_monthly`` (+ token variants),
    ``reset_timezone``/``reset_time``, ``quality``, ``enabled`` and current
    window ``*_used`` counts. See the module docstring for the semantics.

    Returns a JSON-safe dict: ``assignments`` (aggregated per model/window,
    earliest window first, quality order within a window), ``models``
    (per-model summary incl. current-window capacity), ``excluded`` (paid /
    disabled / invalid entries with reasons), ``scheduled_jobs``,
    ``overflow_jobs``, ``fits`` and ``next_reset_at`` (earliest day-window
    end among eligible models, when more daily quota frees up).
    """
    job_count = _count(job_count, "job_count", MAX_JOBS)
    tokens_per_job = _count(tokens_per_job, "tokens_per_job",
                            MAX_TOKENS_PER_JOB)
    horizon_days = _count(horizon_days, "horizon_days", MAX_HORIZON_DAYS)
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1")
    if now is None:
        now = time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(float(now)) or now < 0:
        raise ValueError(f"now must be a finite epoch timestamp, got {now!r}")
    now = float(now)
    try:
        month_window(now, "UTC")
        day_window(now, "UTC", "00:00")
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError(f"now is outside the representable range: {now!r}") \
            from exc
    if models is None or isinstance(models, (str, bytes, dict)):
        raise ValueError("models must be an iterable of model objects")
    if isinstance(extra_providers, (str, bytes)) or not all(
            isinstance(p, str) for p in extra_providers):
        raise ValueError("extra_providers must be an iterable of names")
    extra_providers = tuple(extra_providers)
    if cfg is not None and not extra_providers \
            and isinstance(cfg.get("extra_providers"), dict):
        extra_providers = tuple(cfg["extra_providers"])

    validated, excluded = [], []
    for entry in models:
        label = None
        if isinstance(entry, dict) and isinstance(entry.get("provider"), str) \
                and isinstance(entry.get("id"), str):
            label = f"{entry['provider']}/{entry['id']}"
        try:
            model = _validate(entry, extra_providers)
            # Prove the windows resolve now (bad zone) rather than mid-plan.
            day_window(now, model["reset_timezone"], model["reset_time"])
        except (ValueError, KeyError, OverflowError, OSError) as exc:
            excluded.append({"model": label, "reason": str(exc)})
            continue
        validated.append(model)

    # Duplicates share one store bucket: keep the most restrictive entry
    # (smallest caps; an absent cap is the least restrictive) so the plan
    # is identical for any input order and a duplicate cannot widen quota.
    def _restrictive(m):
        return tuple(MAX_CAP + 1 if m[f] is None else m[f]
                     for f, _ in _CAPS) + (m["reset_timezone"],
                                            m["reset_time"])
    eligible, by_model = [], {}
    for model in validated:
        by_model.setdefault(model["model"], []).append(model)
    for name in sorted(by_model):
        group = sorted(by_model[name], key=_restrictive)
        eligible.append(group[0])
        for _ in group[1:]:
            excluded.append({"model": name,
                             "reason": "duplicate model entry (same quota "
                                       "bucket; most restrictive wins)"})
    # Models of one provider share its buckets and reset window (as in
    # Store.bucket_specs): conflicting provider caps/windows -- including
    # omitting a shared cap another entry declares -- exclude the
    # conflicting entry rather than letting it bypass the shared bucket.
    # The canonical spec is the most restrictive declared, order-free.
    provider_fields = ("provider_daily", "provider_monthly",
                       "provider_daily_token_cap",
                       "provider_monthly_token_cap",
                       "provider_daily_used", "provider_monthly_used",
                       "provider_daily_tokens_used",
                       "provider_monthly_tokens_used")
    canonical = {}
    for model in eligible:
        spec = tuple(model[f] for f in provider_fields) + \
            (model["reset_timezone"], model["reset_time"])
        rank = tuple(MAX_CAP + 1 if v is None else v
                     for v in spec[:4]) + spec[4:]
        current = canonical.get(model["provider"])
        if current is None or rank < current[0]:
            canonical[model["provider"]] = (rank, spec)
    consistent = []
    for model in eligible:
        spec = tuple(model[f] for f in provider_fields) + \
            (model["reset_timezone"], model["reset_time"])
        if spec != canonical[model["provider"]][1]:
            excluded.append({"model": model["model"],
                             "reason": "conflicting provider quota/window "
                                       "for shared provider bucket"})
        else:
            consistent.append(model)
    eligible = consistent

    ordered = _order(eligible, category, quality_store, cfg, now)
    for rank, model in enumerate(ordered):
        model["quality_rank"] = rank
        model["scheduled"] = 0
        # Standalone current-window capacity (before other models draw on
        # shared provider buckets), reported even for a zero-job plan.
        probe = _Buckets()
        model["capacity_current_window"] = _capacity([
            probe.get(("d",), model["daily"], model["daily_token_cap"],
                      model["daily_used"], model["daily_tokens_used"]),
            probe.get(("m",), model["monthly"], model["monthly_token_cap"],
                      model["monthly_used"], model["monthly_tokens_used"]),
            probe.get(("pd",), model["provider_daily"],
                      model["provider_daily_token_cap"],
                      model["provider_daily_used"],
                      model["provider_daily_tokens_used"]),
            probe.get(("pm",), model["provider_monthly"],
                      model["provider_monthly_token_cap"],
                      model["provider_monthly_used"],
                      model["provider_monthly_tokens_used"]),
        ], tokens_per_job)
        # This model's successive day windows: each starts where the last
        # ended, so DST-shortened/lengthened days spill correctly.
        windows, cursor = [], now
        for _ in range(horizon_days):
            start, end = day_window(cursor, model["reset_timezone"],
                                    model["reset_time"])
            windows.append((start, end))
            cursor = end + 0.5  # just past the reset, inside the next window
        model["windows"] = windows

    buckets = _Buckets()
    current_month_start = month_window(now, "UTC")[0]
    assignments, remaining = [], job_count
    for index in range(horizon_days):
        if remaining == 0:
            break
        for model in ordered:
            if remaining == 0:
                break
            start, end = model["windows"][index]
            # Monthly bucket sampled like the store: by the moment of use,
            # in UTC. Current window -> now; later windows -> their start.
            sample = now if index == 0 else start
            m_start, m_end = month_window(sample, "UTC")
            in_current_month = m_start == current_month_start
            mine = [
                buckets.get(
                    ("model-day", model["model"], start), model["daily"],
                    model["daily_token_cap"],
                    model["daily_used"] if index == 0 else 0,
                    model["daily_tokens_used"] if index == 0 else 0),
                buckets.get(
                    ("model-month", model["model"], m_start), model["monthly"],
                    model["monthly_token_cap"],
                    model["monthly_used"] if in_current_month else 0,
                    model["monthly_tokens_used"] if in_current_month else 0),
                buckets.get(
                    ("provider-day", model["provider"], start),
                    model["provider_daily"],
                    model["provider_daily_token_cap"],
                    model["provider_daily_used"] if index == 0 else 0,
                    model["provider_daily_tokens_used"] if index == 0 else 0),
                buckets.get(
                    ("provider-month", model["provider"], m_start),
                    model["provider_monthly"],
                    model["provider_monthly_token_cap"],
                    model["provider_monthly_used"] if in_current_month else 0,
                    model["provider_monthly_tokens_used"]
                    if in_current_month else 0),
            ]
            room = _capacity(mine, tokens_per_job)
            jobs = min(room, remaining)
            if not jobs:
                continue
            for bucket in mine:
                if bucket[0] is not None:
                    bucket[0] -= jobs
                if bucket[1] is not None:
                    bucket[1] -= jobs * tokens_per_job
            remaining -= jobs
            model["scheduled"] += jobs
            assignments.append({
                "model": model["model"], "provider": model["provider"],
                "id": model["id"], "quality": model["quality"],
                "quality_rank": model["quality_rank"],
                "window_index": index, "window_start": start,
                "window_end": end, "month_window_start": m_start,
                "month_window_end": m_end, "jobs": jobs,
                "estimated_tokens": jobs * tokens_per_job,
                "daily_cap": model["daily"],
                "daily_remaining_after": mine[0][0],
                "monthly_cap": model["monthly"],
                "monthly_remaining_after": mine[1][0],
            })

    resets = [m["windows"][0][1] for m in ordered if m["daily"] > 0]
    return {
        "generated_at": now, "category": category,
        "job_count": job_count, "tokens_per_job": tokens_per_job,
        "estimated_tokens": job_count * tokens_per_job,
        "horizon_days": horizon_days,
        "scheduled_jobs": job_count - remaining,
        "overflow_jobs": remaining, "fits": remaining == 0,
        "next_reset_at": min(resets) if resets else None,
        "assignments": assignments,
        "models": [{
            "model": m["model"], "provider": m["provider"], "id": m["id"],
            "quality": m["quality"], "quality_rank": m["quality_rank"],
            "daily_cap": m["daily"], "monthly_cap": m["monthly"],
            "capacity_current_window": m["capacity_current_window"],
            "scheduled_jobs": m["scheduled"],
            "window_start": m["windows"][0][0],
            "window_end": m["windows"][0][1],
        } for m in ordered],
        "excluded": excluded,
    }


def models_from_config(cfg):
    """Flatten a megacook config's providers/models into scheduler entries.

    Provider ``daily``/``monthly`` become the shared provider buckets and
    the provider reset timezone/time carries over, matching
    ``Store.bucket_specs``. Usage is unknown from config alone, so ``*_used``
    defaults to 0; callers with live counters can overlay them. Disabled
    providers keep ``enabled = False`` so the plan reports them excluded
    rather than silently dropping them.
    """
    out = []
    providers = (cfg or {}).get("providers") or {}
    if not isinstance(providers, dict):
        raise ValueError("cfg['providers'] must be a table")
    for name in sorted(providers):
        provider = providers[name]
        if not isinstance(provider, dict):
            continue
        for entry in provider.get("models") or []:
            if not isinstance(entry, dict):
                continue
            model = {
                "provider": name, "id": entry.get("id"),
                "free": entry.get("free"), "daily": entry.get("daily"),
                "enabled": provider.get("enabled", True),
                "reset_timezone": provider.get("reset_timezone", "UTC"),
                "reset_time": provider.get("reset_time", "00:00"),
            }
            if "monthly" in provider:
                model["provider_monthly"] = provider["monthly"]
            if "daily" in provider:
                model["provider_daily"] = provider["daily"]
            if "monthly" in entry:
                model["monthly"] = entry["monthly"]
            out.append(model)
    return out
