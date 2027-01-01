"""Composite provider health score with confidence and routing weights.

``Store.provider_health`` is a demotion hint: a provider with no history
scores 0.8 and is "not demoted", which reads as healthy on zero evidence,
and it ignores quota headroom and heartbeat recency. This module combines
the signals the store already records — decayed recent latency / errors /
rate limits (``provider_ledger``), quota buckets and cooldowns
(``quota_snapshot``), fresh rate-limit headers, the adaptive demotion
hint, and caller-supplied heartbeat timestamps — into one 0..1 score per
provider with an explicit confidence and a routing-weight recommendation.

Invariants (fail closed, £0):
- Thin or missing samples are ``inconclusive``, never healthy: the score
  is shrunk toward neutral by confidence, and the verdict gate requires
  ``min_samples`` *effective* (decayed) attempts.
- Paid and unknown providers are excluded from the free pool with weight
  exactly 0. "Free" is decided by the same allowlist as config validation
  (``config.check_free`` over every enabled model); anything unmarked,
  disabled, unlisted or malformed is unknown, hence excluded. A ``:free``
  name is not proof.
- Stale data is flagged, and decay drops effective samples so an old
  perfect record fades to inconclusive instead of pinning a provider.
- Malformed numbers (bool/NaN/inf/string/huge/negative) never crash and
  never read as healthy; a failing store yields inconclusive rows.
- Pure and offline: no I/O, no network, no spend. Scores only recommend
  routing weights among already-gated free providers; nothing here can
  admit a provider past the kill switch / sendguard / free allowlist.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .config import (OFFICIAL, PAID_PROVIDERS, _extra_providers, check_free,
                     provider_allowed)

# Component weights: errors dominate, then heartbeat recency, then
# latency and quota headroom.
_W_ERROR, _W_LATENCY, _W_QUOTA, _W_HEARTBEAT = 0.35, 0.20, 0.20, 0.25
# Raw-weight ceiling for an inconclusive provider: enough to explore and
# accrue evidence, never enough to outrank a proven healthy provider.
_EXPLORATION_RAW_CAP = 0.05
# Heartbeat clock-skew tolerance, mirroring heartbeat max_skew default.
_HEARTBEAT_SKEW_SECONDS = 60.0
# Rate-limit headers without a future reset go stale after an hour,
# mirroring Store.low_quota_models.
_HEADER_STALE_SECONDS = 3600.0


@dataclass(frozen=True)
class HealthScoreParams:
    min_samples: float = 5.0          # effective attempts for a verdict
    half_life_seconds: float = 3600.0  # decay of an observation snapshot
    stale_after_seconds: float = 3600.0
    heartbeat_half_life_seconds: float = 90.0  # nodes stale_after default
    latency_scale_seconds: float = 10.0        # ranking.latency_scale
    healthy_threshold: float = 0.75
    degraded_threshold: float = 0.45

    def __post_init__(self):
        for name in ("min_samples", "half_life_seconds", "stale_after_seconds",
                     "heartbeat_half_life_seconds", "latency_scale_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        for name in ("healthy_threshold", "degraded_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        if self.degraded_threshold >= self.healthy_threshold:
            raise ValueError("degraded_threshold must be < healthy_threshold")


def _num(value):
    """Finite non-bool number as float, else None. Strings never coerced."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # huge int
        return None
    return number if math.isfinite(number) else None


def _count(value, flags, flag):
    """Non-negative count; malformed/negative becomes 0 and is flagged."""
    number = _num(value)
    if number is None or number < 0:
        if value is not None:
            flags.append(flag)
        return 0.0
    return number


def _clamp01(value):
    return min(1.0, max(0.0, value))


def classify_free_status(cfg, provider) -> str:
    """``free`` | ``paid`` | ``unknown`` for one provider in ``cfg``.

    Free requires: on the hard allowlist (built-in or a declared
    ``[extra_providers]`` entry, never a paid provider), enabled, with at
    least one enabled model, and every enabled model passing
    ``config.check_free`` (explicit ``free = true`` plus the exact-id /
    ``:free`` rules). Everything else is unknown and excluded — the
    caller must not route free-pool weight to it.
    """
    if not isinstance(provider, str) or not provider:
        return "unknown"
    if provider in PAID_PROVIDERS:
        return "paid"
    if not isinstance(cfg, dict):
        return "unknown"
    providers = cfg.get("providers")
    entry = providers.get(provider) if isinstance(providers, dict) else None
    if not isinstance(entry, dict):
        return "unknown"
    if entry.get("paid") is True or entry.get("free") is False:
        return "paid"
    try:
        # Same validation as config load: a malformed/paid extra endpoint
        # in an unvalidated cfg must not become "free" here.
        extra_names = list(_extra_providers(cfg))
    except Exception:
        return "unknown"
    if provider not in OFFICIAL and provider not in extra_names:
        return "unknown"
    if not provider_allowed(provider, extra_names):
        return "unknown"
    if entry.get("enabled", True) is not True:
        return "unknown"
    models = entry.get("models")
    if not isinstance(models, list):
        return "unknown"
    enabled = [m for m in models
               if isinstance(m, dict) and m.get("enabled", True) is True]
    if not enabled:
        return "unknown"
    for model in enabled:
        try:
            check_free(provider, model, extra=extra_names)
        except Exception:  # ConfigError or malformed shape: not proven free
            return "unknown"
    return "free"


def score_provider(provider, observation, *, free_status, now=None,
                   params=None) -> dict:
    """Score one provider from a normalised observation dict.

    Observation keys (all optional): ``attempts``, ``successes``,
    ``rate_limits``, ``mean_latency_seconds``, ``quota_remaining_fraction``,
    ``cooling_until``, ``heartbeat_at``, ``last_activity_at``,
    ``observed_at`` (when the attempt counts were current; older counts
    decay by ``half_life_seconds``), ``demoted``. Missing/malformed values
    degrade confidence and are flagged; they never raise and never make
    the provider healthy.
    """
    params = params or HealthScoreParams()
    now_value = _num(now) if now is not None else time.time()
    if now_value is None:
        now_value = time.time()
    obs = observation if isinstance(observation, dict) else {}
    flags: list[str] = []
    if observation is not None and not isinstance(observation, dict):
        flags.append("malformed_observation")
    name = provider if isinstance(provider, str) and provider else None
    status = free_status if free_status in ("free", "paid", "unknown") \
        else "unknown"
    eligible = name is not None and status == "free"
    if name is None:
        flags.append("invalid_provider")
    elif not eligible:
        flags.append(f"excluded_{status}")

    # --- decayed sample counts -------------------------------------------
    observed_at = _num(obs.get("observed_at"))
    decay = 1.0
    if observed_at is not None:
        age = now_value - observed_at
        if age < -_HEARTBEAT_SKEW_SECONDS:
            flags.append("future_observation")
        elif age > 0:
            decay = 0.5 ** (age / params.half_life_seconds)
    attempts = _count(obs.get("attempts"), flags, "invalid_attempts") * decay
    successes = _count(obs.get("successes"), flags, "invalid_successes") * decay
    rate_limits = _count(obs.get("rate_limits"), flags,
                         "invalid_rate_limits") * decay
    if successes > attempts or rate_limits > attempts:
        flags.append("inconsistent_counts")
        successes = min(successes, attempts)
        rate_limits = min(rate_limits, attempts)
    if attempts <= 0:
        flags.append("no_samples")
    elif attempts < params.min_samples:
        flags.append("thin_sample")
    error_rate = (attempts - successes) / attempts if attempts > 0 else None
    rl_rate = rate_limits / attempts if attempts > 0 else None

    # --- components (each 0..1, neutral 0.5 when unmeasured) -------------
    completeness = 1.0
    if error_rate is None:
        error_component = 0.5
        completeness *= 0.7
    else:
        # Rate limits are already failures; the extra term punishes a
        # provider that keeps 429ing beyond its plain error rate.
        error_component = _clamp01(1.0 - error_rate - 0.5 * (rl_rate or 0.0))

    latency = _num(obs.get("mean_latency_seconds"))
    if latency is None or latency < 0:
        latency_component = 0.5
        completeness *= 0.85
        flags.append("missing_latency")
        latency = None
    else:
        latency_component = params.latency_scale_seconds / (
            params.latency_scale_seconds + latency)

    quota = _num(obs.get("quota_remaining_fraction"))
    cooling_until = _num(obs.get("cooling_until"))
    cooling = cooling_until is not None and cooling_until > now_value
    if cooling:
        flags.append("cooling_down")
        quota_component = 0.0
    elif quota is None:
        quota_component = 0.5
        completeness *= 0.85
        flags.append("missing_quota")
    else:
        quota_component = _clamp01(quota)
        if quota_component <= 0.0:
            flags.append("quota_exhausted")
        elif quota_component < 0.05:
            flags.append("low_quota")

    heartbeat_at = _num(obs.get("heartbeat_at"))
    heartbeat_age = None
    if heartbeat_at is None:
        heartbeat_component = 0.5
        completeness *= 0.85
        flags.append("missing_heartbeat")
    elif heartbeat_at - now_value > _HEARTBEAT_SKEW_SECONDS:
        # A far-future heartbeat would pin the provider fresh forever.
        heartbeat_component = 0.0
        heartbeat_age = heartbeat_at - now_value
        flags.append("future_heartbeat")
    else:
        heartbeat_age = max(0.0, now_value - heartbeat_at)
        heartbeat_component = 0.5 ** (
            heartbeat_age / params.heartbeat_half_life_seconds)
        if heartbeat_age > params.heartbeat_half_life_seconds * 3:
            flags.append("stale_heartbeat")

    # --- staleness ---------------------------------------------------------
    last_activity = _num(obs.get("last_activity_at"))
    activity_age = (max(0.0, now_value - last_activity)
                    if last_activity is not None else None)
    observed_age = (max(0.0, now_value - observed_at)
                    if observed_at is not None else None)
    stale = bool(
        (activity_age is not None and activity_age >= params.stale_after_seconds)
        or (observed_age is not None
            and observed_age >= params.stale_after_seconds))
    if stale:
        flags.append("stale_data")

    # --- confidence + composite -------------------------------------------
    sample_confidence = attempts / (attempts + params.min_samples) \
        if attempts > 0 else 0.0
    freshness = 1.0
    if activity_age is not None:
        freshness = 0.5 ** (activity_age / params.stale_after_seconds)
    confidence = _clamp01(sample_confidence * completeness
                          * (0.5 + 0.5 * freshness))

    raw = (_W_ERROR * error_component + _W_LATENCY * latency_component
           + _W_QUOTA * quota_component + _W_HEARTBEAT * heartbeat_component)
    demoted = obs.get("demoted") is True
    if demoted:
        flags.append("demoted")
        raw *= 0.75
    # Shrink toward neutral by confidence: thin evidence cannot look great
    # (or terrible), it looks unknown.
    score = _clamp01(0.5 + confidence * (raw - 0.5))

    # --- verdict + routing weight ------------------------------------------
    if not eligible:
        verdict = "excluded"
    elif cooling or quota_component <= 0.0 and quota is not None:
        verdict = "unavailable"
    elif attempts < params.min_samples:
        verdict = "inconclusive"
    elif score >= params.healthy_threshold:
        verdict = "healthy"
    elif score >= params.degraded_threshold:
        verdict = "degraded"
    else:
        verdict = "unhealthy"

    if not eligible or verdict == "unavailable":
        weight_raw = 0.0
    elif verdict == "inconclusive":
        weight_raw = min(_EXPLORATION_RAW_CAP, score * score * confidence)
    else:
        weight_raw = score * score * confidence

    return {
        "provider": name,
        "free_status": status,
        "eligible": eligible,
        "verdict": verdict,
        "score": round(score, 6),
        "raw_score": round(raw, 6),
        "confidence": round(confidence, 6),
        "components": {
            "error": round(error_component, 6),
            "latency": round(latency_component, 6),
            "quota": round(quota_component, 6),
            "heartbeat": round(heartbeat_component, 6),
        },
        "effective_attempts": round(attempts, 4),
        "error_rate": round(error_rate, 6) if error_rate is not None else None,
        "rate_limit_rate": round(rl_rate, 6) if rl_rate is not None else None,
        "mean_latency_seconds": latency,
        "quota_remaining_fraction": (round(quota_component, 6)
                                     if quota is not None or cooling else None),
        "heartbeat_age_seconds": (round(heartbeat_age, 3)
                                  if heartbeat_age is not None else None),
        "last_activity_age_seconds": (round(activity_age, 3)
                                      if activity_age is not None else None),
        "stale": stale,
        "demoted": demoted,
        "routing_weight_raw": round(weight_raw, 6),
        "routing_weight": 0.0,  # filled by score_providers normalisation
        "flags": sorted(set(flags)),
    }


def routing_weights(rows) -> dict:
    """Normalised weights over eligible rows only; everyone else 0.0.

    Malformed raw weights (NaN/inf/negative/non-numeric) count as 0, so a
    corrupt row can never capture the pool. If no eligible row has
    positive raw weight, all weights are 0.0 (route nowhere on this
    evidence) rather than an invented uniform split.
    """
    raw = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        name = row.get("provider")
        if not isinstance(name, str) or not name:
            continue
        value = _num(row.get("routing_weight_raw"))
        raw[name] = value if (row.get("eligible") is True
                              and value is not None and value > 0) else 0.0
    total = sum(raw.values())
    if total <= 0:
        return {name: 0.0 for name in raw}
    return {name: value / total for name, value in raw.items()}


def score_providers(cfg, observations, *, now=None, params=None) -> dict:
    """Score every provider in ``cfg`` plus any observed extra provider.

    ``observations`` maps provider -> observation dict (see
    ``score_provider``). Providers seen only in observations are unknown
    (not in config) and excluded. Returns rows sorted eligible-first by
    routing weight, the free pool in routing order, excluded rows, and a
    recommendation: ``route_by_weight`` | ``explore_only`` (free pool
    exists but every member is inconclusive/unavailable) |
    ``no_free_provider``.
    """
    params = params or HealthScoreParams()
    now_value = _num(now) if now is not None else time.time()
    if now_value is None:
        now_value = time.time()
    obs_map = observations if isinstance(observations, dict) else {}
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    names = list(providers) if isinstance(providers, dict) else []
    for name in obs_map:
        if isinstance(name, str) and name not in names:
            names.append(name)
    rows = [score_provider(name, obs_map.get(name),
                           free_status=classify_free_status(cfg, name),
                           now=now_value, params=params)
            for name in names]
    weights = routing_weights(rows)
    for row in rows:
        row["routing_weight"] = round(weights.get(row["provider"], 0.0), 6)
    rows.sort(key=lambda r: (not r["eligible"], -r["routing_weight"],
                             r["provider"] or ""))
    free_pool = [r["provider"] for r in rows if r["eligible"]]
    conclusive = any(r["eligible"] and r["verdict"] in
                     ("healthy", "degraded", "unhealthy") for r in rows)
    if not free_pool:
        recommendation = "no_free_provider"
    elif conclusive:
        recommendation = "route_by_weight"
    else:
        recommendation = "explore_only"
    return {
        "generated_at": now_value,
        "providers": rows,
        "free_pool": free_pool,
        "excluded": [r for r in rows if not r["eligible"]],
        "recommendation": recommendation,
    }


def _quota_fraction(quota_entry, now_value):
    """(remaining fraction | None, cooling_until | None) from a snapshot."""
    if not isinstance(quota_entry, dict):
        return None, None
    fractions = []
    buckets = quota_entry.get("buckets")
    if isinstance(buckets, dict):
        # Shared buckets (provider/monthly/neurons) bound the whole
        # provider; a single exhausted model bucket must not zero a
        # provider whose other models still have quota.
        shared = {k: v for k, v in buckets.items()
                  if not (isinstance(k, str) and k.startswith("model:"))}
        for bucket in (shared or buckets).values():
            if not isinstance(bucket, dict):
                continue
            for remaining_key, limit_key in (
                    ("daily_remaining", "daily_limit"),
                    ("minute_remaining", "rpm")):
                remaining = _num(bucket.get(remaining_key))
                limit = _num(bucket.get(limit_key))
                if remaining is None or limit is None or limit < 0:
                    continue
                fractions.append(0.0 if limit == 0
                                 else _clamp01(remaining / limit))
    cooling_until = None
    cooldowns = quota_entry.get("cooldowns")
    if isinstance(cooldowns, dict):
        for entry in cooldowns.values():
            until = _num(entry.get("until")) if isinstance(entry, dict) else None
            if until is not None and until > now_value:
                cooling_until = until if cooling_until is None \
                    else max(cooling_until, until)
    return (min(fractions) if fractions else None), cooling_until


def _header_fraction(headers, provider, now_value):
    """(fraction | None, flags) from fresh rate-limit header views."""
    if not isinstance(headers, dict):
        return None, []
    per_view, flags = [], []
    for scope, view in headers.items():
        if not isinstance(view, dict):
            continue
        if view.get("provider") != provider and scope != provider \
                and not (isinstance(scope, str)
                         and scope.startswith(provider + "/")):
            continue
        reset_at = _num(view.get("reset_at"))
        updated_at = _num(view.get("updated_at"))
        if reset_at is not None:
            fresh = reset_at > now_value
        else:
            fresh = updated_at is not None \
                and now_value - updated_at <= _HEADER_STALE_SECONDS
        if not fresh:
            flags.append("stale_quota_headers")
            continue
        view_fractions = []
        for remaining_key, limit_key in (
                ("remaining_requests", "limit_requests"),
                ("remaining_tokens", "limit_tokens")):
            remaining = _num(view.get(remaining_key))
            limit = _num(view.get(limit_key))
            if remaining is None:
                continue
            if limit is not None and limit > 0:
                view_fractions.append(_clamp01(remaining / limit))
            elif remaining <= 2:
                view_fractions.append(0.0)
        if view_fractions:
            # Provider-scope view bounds the whole provider; a model
            # view bounds only that model, so it is kept separate.
            per_view.append((scope == provider, min(view_fractions)))
    if not per_view:
        return None, flags
    provider_views = [f for is_provider, f in per_view if is_provider]
    fraction = min(provider_views) if provider_views \
        else max(f for _, f in per_view)
    if fraction < 0.05:
        flags.append("low_quota_headers")
    return fraction, flags


def score_from_store(cfg, store, *, now=None, heartbeats=None,
                     params=None) -> dict:
    """Build observations from a Store-like object and score them.

    Reads ``provider_ledger`` (decayed recent attempts/successes/429s/
    latency — cumulative totals are deliberately ignored so old glory
    cannot pin health), ``provider_health`` (demotion hint),
    ``quota_snapshot`` (buckets + cooldowns) and
    ``rate_limit_header_summary``. Each read is isolated: a raising or
    malformed store degrades that signal to missing (flagged
    ``store_error:<method>``), never crashes, never reads healthy.
    ``heartbeats`` maps provider -> epoch ts (or a dict with
    ``ts``/``last_seen``); providers have no intrinsic heartbeat in the
    store, so none is fabricated from request activity.
    """
    params = params or HealthScoreParams()
    now_value = _num(now) if now is not None else time.time()
    if now_value is None:
        now_value = time.time()
    errors: list[str] = []

    def read(method, *args):
        try:
            value = getattr(store, method)(*args)
        except Exception:
            errors.append(f"store_error:{method}")
            return {}
        return value if isinstance(value, dict) else {}

    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    names = list(providers) if isinstance(providers, dict) else []
    ledger = read("provider_ledger")
    health = read("provider_health", names) if names else read("provider_health")
    quota = read("quota_snapshot")
    headers = read("rate_limit_header_summary")
    beats = heartbeats if isinstance(heartbeats, dict) else {}

    observations = {}
    extra_flags: dict[str, list[str]] = {}
    for name in dict.fromkeys([*names, *ledger]):
        if not isinstance(name, str):
            continue
        row = ledger.get(name) if isinstance(ledger.get(name), dict) else {}
        recent = row.get("recent") if isinstance(row.get("recent"), dict) else {}
        obs = {
            "attempts": recent.get("attempts"),
            "successes": recent.get("successes"),
            "rate_limits": recent.get("rate_limits"),
            "mean_latency_seconds": recent.get("mean_latency_seconds"),
            "last_activity_at": row.get("last_request_at"),
            # Ledger "recent" is already decayed to the store clock;
            # observed_at=now avoids double-decaying it. Staleness is
            # still judged from last_activity_at.
            "observed_at": now_value,
        }
        hint = health.get(name) if isinstance(health.get(name), dict) else {}
        obs["demoted"] = hint.get("demoted") is True
        if obs["attempts"] is None and _num(hint.get("recent_attempts")):
            attempts = _num(hint["recent_attempts"])
            obs["attempts"] = attempts
            success_rate = _num(hint.get("success_rate"))
            rl_rate = _num(hint.get("rate_limit_rate"))
            obs["successes"] = attempts * success_rate \
                if success_rate is not None else None
            obs["rate_limits"] = attempts * rl_rate if rl_rate is not None else None
            obs["mean_latency_seconds"] = hint.get("mean_latency_seconds")
        fraction, cooling_until = _quota_fraction(quota.get(name), now_value)
        header_fraction, header_flags = _header_fraction(headers, name, now_value)
        if header_fraction is not None:
            fraction = header_fraction if fraction is None \
                else min(fraction, header_fraction)
        obs["quota_remaining_fraction"] = fraction
        obs["cooling_until"] = cooling_until
        beat = beats.get(name)
        if isinstance(beat, dict):
            beat = beat.get("ts", beat.get("last_seen"))
        obs["heartbeat_at"] = beat
        observations[name] = obs
        if header_flags:
            extra_flags[name] = header_flags

    out = score_providers(cfg, observations, now=now_value, params=params)
    for row in out["providers"]:
        merged = sorted(set(row["flags"]) | set(extra_flags.get(row["provider"], []))
                        | set(errors))
        row["flags"] = merged
    return out
