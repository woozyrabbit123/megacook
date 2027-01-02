"""Offline per-provider/model retry policy: should this target be retried?

The router has one global ``[retry]`` table (passes + longest wait) and a
fixed transient set (HTTP 429/503, see ``router.RETRYABLE_STATUSES``), while
``store`` accumulates per-provider history (ledger, health, rate-limit
summary, last errors) that nothing turns into a retry decision. This module
is that missing, purely advisory layer: given config plus error-kind history
for one provider/model it recommends

- a verdict: ``retry`` (same target), ``failover`` (next free target), or
  ``give_up`` (abandon this target; do not rotate on its behalf),
- ``max_retries`` for the same target (never above ``retry.max_retries``),
- an adapted backoff base/cap with the jitter bounds ``Store.cool`` uses
  (0.75x-1.25x), and the per-attempt schedule those bounds produce.

Invariants:
- Read-only and offline: nothing here calls a provider, consumes quota,
  cools a target, or writes state. ``policy_for_store`` only reads the
  store's existing summary APIs. Callers still pass every existing gate
  (kill switch, £0 spend wall, sendguard, leases, yes-gate) themselves;
  a ``retry`` verdict admits nothing on its own.
- Auth (401/403) and paid (402, provider code 1113 "no balance", a paid
  provider, or a model not explicitly ``free = true``) are never retried:
  verdict ``give_up``, zero retries, empty schedule.
- Only 429/503 are ever recommended for same-target retry, matching the
  router. Other 5xx, timeouts and connection errors fail over; their
  history still raises the backoff base for a future 429/503.
- Fail closed: malformed or non-finite (NaN/inf) config, history, target
  or last error yields ``give_up`` with zero retries, never a widened
  policy and never an exception escaping into a caller.
- Prompts and secrets are withheld: inputs may carry message/prompt/key
  fields, but the output contains only the validated provider/model,
  fixed reason codes, error-kind counts and numbers.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

from .config import PAID_PROVIDERS, provider_allowed
from .local_models import local_providers

# Defaults mirror megacook/config.toml ([server] backoff, [retry] table).
DEFAULT_BACKOFF_BASE_SECONDS = 2.0
DEFAULT_BACKOFF_CAP_SECONDS = 300.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_WAIT_SECONDS = 8.0
# config.validate bounds retry.max_retries to 0..10; a recommendation may
# never exceed the configured value, and an out-of-range value is malformed.
MAX_CONFIGURED_RETRIES = 10
# Store.cool jitter: base * (0.75 + 0.5 * random_value), random in [0, 1].
JITTER_MIN_FACTOR = 0.75
JITTER_MAX_FACTOR = 1.25
# Adaptive-ordering thresholds (config [adaptive] defaults), reused so the
# retry advice agrees with the demotion the router already applies.
RATE_LIMIT_SHARE_MODERATE = 0.20
RATE_LIMIT_SHARE_SEVERE = 0.50
SERVER_TIMEOUT_SHARE_MODERATE = 0.20
SERVER_TIMEOUT_SHARE_SEVERE = 0.50
STREAK_MODERATE = 2
STREAK_SEVERE = 3
MAX_HISTORY_EVENTS = 10_000
MAX_PROVIDER_CHARS = 64
MAX_MODEL_CHARS = 200

ERROR_KINDS = (
    "rate_limit", "server_error", "timeout", "auth", "paid",
    "client_error", "connection", "unknown",
)
# Same-target retry is only ever advised for these last-error kinds, and
# for server_error only when the status is the router's retryable 503.
_RETRYABLE_KINDS = frozenset({"rate_limit", "server_error"})
_COUNT_ALIASES = {
    "rate_limit": ("rate_limit", "rate_limits", "429"),
    "server_error": ("server_error", "server_errors", "5xx"),
    "timeout": ("timeout", "timeouts"),
    "auth": ("auth", "auth_errors"),
    "paid": ("paid", "paid_errors"),
    "client_error": ("client_error", "client_errors"),
    "connection": ("connection", "connection_errors"),
}
_PROVIDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HTTP_ERROR_RE = re.compile(r"^HTTP (\d{3})\b")


@dataclass(frozen=True)
class RetryPolicy:
    """One advisory recommendation. ``max_retries``/``schedule`` describe
    same-target retries and are 0/empty unless ``verdict == "retry"``."""

    provider: str | None
    model: str | None
    verdict: str  # "retry" | "failover" | "give_up"
    max_retries: int
    backoff_base_seconds: float
    backoff_cap_seconds: float
    max_wait_seconds: float
    error_kind: str
    history: dict = field(default_factory=dict)
    schedule: tuple = ()
    reasons: tuple = ()
    jitter_min_factor: float = JITTER_MIN_FACTOR
    jitter_max_factor: float = JITTER_MAX_FACTOR

    @property
    def retryable(self) -> bool:
        return self.verdict == "retry" and self.max_retries > 0

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "verdict": self.verdict,
            "retryable": self.retryable,
            "max_retries": self.max_retries,
            "backoff_base_seconds": self.backoff_base_seconds,
            "backoff_cap_seconds": self.backoff_cap_seconds,
            "max_wait_seconds": self.max_wait_seconds,
            "jitter_min_factor": self.jitter_min_factor,
            "jitter_max_factor": self.jitter_max_factor,
            "error_kind": self.error_kind,
            "history": dict(self.history),
            "schedule": [dict(step) for step in self.schedule],
            "reasons": list(self.reasons),
        }


def classify_error(status=None, code=None) -> str:
    """Error kind for one upstream failure; ``unknown`` if untrustworthy.

    Mirrors router._failure: z.ai code 1302 is a 429, code 1113 is
    no-balance (paid), 401/402/403 are auth/paid, 408/504 are timeouts.
    A non-integer status (including bool/NaN/str) is never trusted.
    """
    if isinstance(code, str) and code.strip().lower() in ERROR_KINDS:
        return code.strip().lower()
    code_text = "" if code is None else str(code).strip()
    if code_text == "1302":
        return "rate_limit"
    if code_text == "1113":
        return "paid"
    if isinstance(status, bool) or not isinstance(status, int):
        return "unknown"
    if status == 429:
        return "rate_limit"
    if status in (401, 403):
        return "auth"
    if status == 402:
        return "paid"
    if status in (408, 504):
        return "timeout"
    if 500 <= status <= 599:
        return "server_error"
    if 400 <= status <= 499:
        return "client_error"
    if status == 0:
        return "connection"
    return "unknown"


def backoff_bounds(attempt, *, base, cap, retry_after=None):
    """(jitter_min, jitter_max) seconds before retry ``attempt`` (1-based).

    Exponential ``base * 2**(attempt-1)`` capped at ``cap``, with the
    0.75x-1.25x jitter Store.cool applies. A Retry-After floor overrides
    the cap, exactly as Store.cool's ``max(delay, retry_after)`` does.
    Raises ValueError on malformed input (the policy path fails closed
    before ever calling this).
    """
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be a positive int")
    for name, value in (("base", base), ("cap", cap),
                        ("retry_after", retry_after)):
        if value is None and name == "retry_after":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if base <= 0 or cap < base:
        raise ValueError("cap must be >= base > 0")
    delay = min(float(cap), float(base) * (2.0 ** min(attempt - 1, 30)))
    low = min(float(cap), delay * JITTER_MIN_FACTOR)
    high = min(float(cap), delay * JITTER_MAX_FACTOR)
    if retry_after is not None:
        low = max(low, float(retry_after))
        high = max(high, low)
    return (round(low, 6), round(high, 6))


class _Invalid(Exception):
    """Internal fail-closed signal carrying a fixed reason code."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _count(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _Invalid("invalid_history")
    return value


def _number(value, reason) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise _Invalid(reason)
    return float(value)


def _empty_history() -> dict:
    return {"attempts": 0, "successes": 0, "rate_limit_streak": 0,
            **{kind: 0 for kind in ERROR_KINDS if kind != "unknown"}}



def _classify_fields(fields, reason) -> str:
    """Kind from a {status, kind, code} mapping, strictly.

    Every present field must agree: {"status": 401, "kind": "rate_limit"}
    is malformed, never a way to launder an auth error into a retry.
    """
    kinds = set()
    if fields.get("status") is not None:
        kinds.add(classify_error(fields["status"]))
    for key in ("kind", "code"):
        if fields.get(key) is not None:
            kinds.add(classify_error(None, fields[key]))
    if len(kinds) != 1 or "unknown" in kinds:
        raise _Invalid(reason)
    return kinds.pop()


def _parse_history(history):
    """(counts, uncleared_auth_or_paid) from a counts dict or event list.

    Counts are disjoint error-kind counts; ``attempts``/``successes`` are
    optional. Extra keys (prompts, keys, messages) are ignored and never
    echoed. In an event list (oldest first) a success after an auth/paid
    event clears it; in a counts dict there is no ordering, so any
    auth/paid count is treated as uncleared and fails closed.
    """
    counts = _empty_history()
    if history is None:
        return counts, False
    if isinstance(history, dict):
        for kind, aliases in _COUNT_ALIASES.items():
            for alias in aliases:
                if alias in history:
                    counts[kind] = _count(history[alias])
                    break
        for key, aliases in (("attempts", ("attempts", "requests")),
                             ("successes", ("successes",)),
                             ("rate_limit_streak",
                              ("rate_limit_streak", "rl_streak"))):
            for alias in aliases:
                if alias in history:
                    counts[key] = _count(history[alias])
                    break
        explicit_attempts = any(a in history
                                for a in ("attempts", "requests"))
        if explicit_attempts and counts["successes"] > counts["attempts"]:
            raise _Invalid("invalid_history")
        if not counts["attempts"]:
            counts["attempts"] = counts["successes"] + sum(
                counts[k] for k in _COUNT_ALIASES)
        return counts, bool(counts["auth"] or counts["paid"])
    if isinstance(history, (list, tuple)):
        if len(history) > MAX_HISTORY_EVENTS:
            raise _Invalid("invalid_history")
        uncleared = False
        streak = 0
        for event in history:
            if not isinstance(event, dict):
                raise _Invalid("invalid_history")
            if "retry_after" in event and event["retry_after"] is not None:
                if _number(event["retry_after"], "invalid_history") < 0:
                    raise _Invalid("invalid_history")
            counts["attempts"] += 1
            if event.get("success") is True:
                if any(event.get(k) is not None
                       for k in ("status", "kind", "code")):
                    raise _Invalid("invalid_history")
                counts["successes"] += 1
                uncleared = False
                streak = 0
                continue
            kind = _classify_fields(event, "invalid_history")
            counts[kind] += 1
            if kind in ("auth", "paid"):
                uncleared = True
            streak = streak + 1 if kind == "rate_limit" else 0
            counts["rate_limit_streak"] = max(counts["rate_limit_streak"],
                                              streak)
        return counts, uncleared
    raise _Invalid("invalid_history")


def _parse_config(cfg):
    """(enabled, max_retries, max_wait, base, cap) or raise _Invalid."""
    if cfg is None:
        return (True, DEFAULT_MAX_RETRIES, DEFAULT_MAX_WAIT_SECONDS,
                DEFAULT_BACKOFF_BASE_SECONDS, DEFAULT_BACKOFF_CAP_SECONDS)
    if not isinstance(cfg, dict):
        raise _Invalid("invalid_config")
    server = cfg.get("server") or {}
    retry = cfg.get("retry") or {}
    if not isinstance(server, dict) or not isinstance(retry, dict):
        raise _Invalid("invalid_config")
    enabled = retry.get("enabled", True)
    if not isinstance(enabled, bool):
        raise _Invalid("invalid_config")
    max_retries = retry.get("max_retries", DEFAULT_MAX_RETRIES)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) \
            or not 0 <= max_retries <= MAX_CONFIGURED_RETRIES:
        raise _Invalid("invalid_config")
    max_wait = _number(retry.get("max_wait_seconds",
                                 DEFAULT_MAX_WAIT_SECONDS), "invalid_config")
    base = _number(server.get("backoff_base_seconds",
                              DEFAULT_BACKOFF_BASE_SECONDS), "invalid_config")
    cap = _number(server.get("backoff_max_seconds",
                             DEFAULT_BACKOFF_CAP_SECONDS), "invalid_config")
    if max_wait < 0 or base <= 0 or cap < base:
        raise _Invalid("invalid_config")
    return enabled, max_retries, max_wait, base, cap


def _check_target(cfg, provider, model):
    """Fixed reason code if the target may never be retried, else None."""
    if provider in PAID_PROVIDERS:
        return "paid_provider"
    if not isinstance(cfg, dict) or "providers" not in cfg:
        return None
    providers = cfg["providers"]
    if not isinstance(providers, dict):
        raise _Invalid("invalid_config")
    extra = cfg.get("extra_providers") or {}
    if not isinstance(extra, dict):
        raise _Invalid("invalid_config")
    try:
        local = local_providers(cfg)
    except Exception:  # malformed local lane: fail closed below
        local = set()
    if not provider_allowed(provider, extra) and provider not in local:
        return "provider_not_allowlisted"
    entry = providers.get(provider)
    if entry is None:
        return "unknown_target"
    if not isinstance(entry, dict) \
            or not isinstance(entry.get("models"), list):
        raise _Invalid("invalid_config")
    for spec in entry["models"]:
        if not isinstance(spec, dict):
            raise _Invalid("invalid_config")
        if spec.get("id") == model:
            if spec.get("paid") is True or spec.get("free") is not True:
                return "paid_or_unfree_model"
            return None
    return "unknown_target"


def _valid_target(provider, model) -> bool:
    return (
        isinstance(provider, str) and 0 < len(provider) <= MAX_PROVIDER_CHARS
        and _PROVIDER_RE.fullmatch(provider) is not None
        and isinstance(model, str) and 0 < len(model) <= MAX_MODEL_CHARS
        and model == model.strip()
        and not any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace()
                    for c in model)
    )


def _parse_last_error(last_error):
    """(kind, status, retry_after) or (None, None, None); raise _Invalid."""
    if last_error is None:
        return None, None, None
    if not isinstance(last_error, dict):
        raise _Invalid("invalid_last_error")
    retry_after = last_error.get("retry_after")
    if retry_after is not None:
        retry_after = _number(retry_after, "invalid_last_error")
        if retry_after < 0:
            raise _Invalid("invalid_last_error")
    kind = _classify_fields(last_error, "invalid_last_error")
    status = last_error.get("status")
    return kind, status if isinstance(status, int) else None, retry_after


def recommend_retry_policy(cfg, provider, model, history=None,
                           last_error=None) -> RetryPolicy:
    """Advisory retry policy for one provider/model. Never raises for
    malformed input: it fails closed to ``give_up`` with zero retries."""
    base = cap = max_wait = 0.0
    counts = _empty_history()
    shown_provider = provider if _valid_target(provider, model) else None
    shown_model = model if shown_provider is not None else None

    def finish(verdict, retries, kind, reasons, schedule=()):
        return RetryPolicy(
            provider=shown_provider, model=shown_model, verdict=verdict,
            max_retries=retries, backoff_base_seconds=round(base, 6),
            backoff_cap_seconds=round(cap, 6),
            max_wait_seconds=round(max_wait, 6), error_kind=kind or "none",
            history=dict(counts), schedule=tuple(schedule),
            reasons=tuple(dict.fromkeys(reasons)))

    try:
        if shown_provider is None:
            raise _Invalid("invalid_target")
        enabled, configured, max_wait, base, cap = _parse_config(cfg)
        counts, uncleared = _parse_history(history)
        kind, status, retry_after = _parse_last_error(last_error)
        target_reason = _check_target(cfg, provider, model)
    except _Invalid as exc:
        # Report config defaults (not the malformed values) with the
        # fail-closed verdict, so no NaN/inf ever reaches a caller.
        base, cap, max_wait = (DEFAULT_BACKOFF_BASE_SECONDS,
                               DEFAULT_BACKOFF_CAP_SECONDS,
                               DEFAULT_MAX_WAIT_SECONDS)
        counts = _empty_history()
        return finish("give_up", 0, "unknown", (exc.reason,))

    dominant = max(_COUNT_ALIASES, key=lambda k: counts[k])
    shown_kind = kind or (dominant if counts[dominant] else "none")
    reasons = []

    if target_reason is not None:
        return finish("give_up", 0, shown_kind, (target_reason,))
    if kind in ("auth", "paid") or uncleared:
        return finish("give_up", 0, shown_kind,
                      ("auth_or_paid_never_retried",))
    if kind == "client_error":
        return finish("give_up", 0, shown_kind,
                      ("client_error_not_retryable",))

    attempts = max(counts["attempts"], 1)
    rl_share = counts["rate_limit"] / attempts
    st_share = (counts["server_error"] + counts["timeout"]
                + counts["connection"]) / attempts
    streak = counts["rate_limit_streak"]

    # Adapt the backoff base to history; take the largest multiplier, and
    # never let adaptation push the base past the configured cap.
    multiplier = 1.0
    if rl_share >= RATE_LIMIT_SHARE_MODERATE or streak >= STREAK_MODERATE:
        multiplier = max(multiplier, 4.0)
        reasons.append("rate_limit_history")
    if st_share >= SERVER_TIMEOUT_SHARE_MODERATE:
        multiplier = max(multiplier, 2.0)
        reasons.append("server_timeout_history")
    base = min(cap, base * multiplier)

    if not enabled:
        return finish("failover", 0, shown_kind,
                      (*reasons, "retry_disabled"))
    if kind is not None and kind not in _RETRYABLE_KINDS:
        return finish("failover", 0, shown_kind,
                      (*reasons, f"{kind}_fails_over"))
    if kind == "server_error" and status != 503:
        # Router retries 503 only; other 5xx fail over (history above
        # still raised the base for a future retryable error).
        return finish("failover", 0, shown_kind,
                      (*reasons, "server_error_fails_over"))
    if retry_after is not None and retry_after > max_wait:
        return finish("failover", 0, shown_kind,
                      (*reasons, "retry_after_exceeds_max_wait"))
    if streak >= STREAK_SEVERE:
        return finish("failover", 0, shown_kind,
                      (*reasons, "rate_limit_streak"))
    if rl_share >= RATE_LIMIT_SHARE_SEVERE:
        return finish("failover", 0, shown_kind,
                      (*reasons, "rate_limit_share"))
    if st_share >= SERVER_TIMEOUT_SHARE_SEVERE:
        return finish("failover", 0, shown_kind,
                      (*reasons, "server_timeout_share"))
    if counts["attempts"] >= 4 and counts["successes"] / attempts < 0.5 \
            and any(counts[k] for k in _COUNT_ALIASES):
        return finish("failover", 0, shown_kind,
                      (*reasons, "low_success_rate"))

    retries = configured
    if multiplier > 1.0:
        retries = min(retries, 1)
        reasons.append("history_reduced_retries")
    # A retry pass is only waited out when its cooldown fits max_wait
    # (router behaviour); drop attempts whose jitter floor cannot fit.
    while retries > 0:
        low, _ = backoff_bounds(retries, base=base, cap=cap,
                                retry_after=retry_after if retries == 1
                                else None)
        if low <= max_wait:
            break
        retries -= 1
        reasons.append("backoff_exceeds_max_wait")
    if retries <= 0:
        return finish("failover", 0, shown_kind, reasons or ("no_retries",))

    schedule = []
    for attempt in range(1, retries + 1):
        low, high = backoff_bounds(
            attempt, base=base, cap=cap,
            retry_after=retry_after if attempt == 1 else None)
        schedule.append({
            "attempt": attempt,
            "base_delay_seconds": round(
                min(cap, base * (2.0 ** (attempt - 1))), 6),
            "jitter_min_seconds": low,
            "jitter_max_seconds": high,
        })
    return finish("retry", retries, shown_kind, reasons, schedule)


def _last_error_for(errors, provider, model):
    """Last-error dict for this model from store.last_errors rows.

    Only the fixed message shapes router._failure records are parsed;
    the message text itself is never carried into the policy.
    """
    key = f"{provider}/{model}"
    for row in errors or []:
        if not isinstance(row, dict) or row.get("model") != key:
            continue
        message = row.get("error")
        if not isinstance(message, str):
            raise _Invalid("invalid_store_data")
        match = _HTTP_ERROR_RE.match(message)
        if match:
            return {"status": int(match.group(1))}
        if "1113" in message:
            return {"code": "1113"}
        if message.startswith("invalid upstream response"):
            return {"status": 502}
        if message.startswith("upstream connection error"):
            return {"status": 0}
        raise _Invalid("invalid_store_data")
    return None


def policy_for_store(cfg, store, provider, model) -> RetryPolicy:
    """Policy derived from the store's existing read-only summary APIs.

    Reads provider_ledger / provider_health / rate_limit_summary /
    last_errors / get_state / status only — never consume, cool, record
    or any upstream call. Malformed store data fails closed.
    """
    try:
        ledger = store.provider_ledger()
        health = store.provider_health([provider])
        rl_summary = store.rate_limit_summary()
        errors = store.last_errors(20)
        hard_disabled = store.get_state(f"hard_disabled:{provider}") \
            if hasattr(store, "get_state") else None
        status = store.status(provider, model) \
            if hasattr(store, "status") else None
        if not isinstance(ledger, dict) or not isinstance(health, dict) \
                or not isinstance(rl_summary, dict) \
                or not isinstance(errors, list):
            raise _Invalid("invalid_store_data")
        row = ledger.get(provider) or {}
        health_row = health.get(provider) or {}
        by_model = rl_summary.get("by_model") or {}
        if not isinstance(row, dict) or not isinstance(health_row, dict) \
                or not isinstance(by_model, dict):
            raise _Invalid("invalid_store_data")
        model_rl = by_model.get(f"{provider}/{model}") or {}
        if not isinstance(model_rl, dict):
            raise _Invalid("invalid_store_data")
        # Provider-wide ledger 429s and this model's 429s: trust the
        # larger count so history can only make the policy stricter.
        rate_limits = max(_count(row.get("rate_limits", 0)),
                          _count(model_rl.get("count", 0)))
        history = {
            "attempts": row.get("requests", 0),
            "successes": row.get("successes", 0),
            "rate_limit": rate_limits,
            "rate_limit_streak": health_row.get("rate_limit_streak", 0),
        }
        last_error = _last_error_for(errors, provider, model)
    except Exception:  # noqa: BLE001 - advisory only; fail closed, leak nothing
        return recommend_retry_policy(cfg, provider, model,
                                      history={"attempts": "invalid"})
    policy = recommend_retry_policy(cfg, provider, model, history=history,
                                    last_error=last_error)
    if hard_disabled == "1":
        return replace(policy, verdict="give_up", max_retries=0, schedule=(),
                       reasons=(*policy.reasons, "hard_disabled"))
    if isinstance(status, dict) and status.get("available") is False:
        cooling_until = status.get("cooling_until")
        now = store.clock() if hasattr(store, "clock") else None
        if isinstance(cooling_until, (int, float)) \
                and not isinstance(cooling_until, bool) \
                and math.isfinite(cooling_until) \
                and isinstance(now, (int, float)) and cooling_until > now \
                and policy.verdict == "retry":
            return replace(policy, verdict="failover", max_retries=0,
                           schedule=(),
                           reasons=(*policy.reasons, "cooling_down"))
    return policy


__all__ = [
    "ERROR_KINDS", "RetryPolicy", "backoff_bounds", "classify_error",
    "policy_for_store", "recommend_retry_policy",
]
