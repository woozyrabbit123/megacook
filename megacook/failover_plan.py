"""Offline failover chain planner.

Composes three existing, already-gated views into one advisory plan:

* ``health.local_health`` output (quota / router / autoscaler verdicts),
  passed in as data -- this module probes nothing;
* ``routing.order_for_task`` (configured preference, task-class allowlist,
  adaptive demotion of unhealthy providers), driven by an in-memory store
  shim built from the supplied provider-health snapshot;
* ``quality.explain_order`` (measured quality reordering within a health
  tier), driven by a caller-supplied quality store or summary mapping.

Given a config plus component/provider health states it returns an ordered
chain of *free* models, every excluded candidate with a reason
(``down`` / ``degraded`` / ``paid`` / ``disabled`` / ``task_class`` /
``unavailable`` / ``duplicate`` / ``malformed`` / ``chain_limit``), a
verdict (``ready`` / ``degraded`` / ``blocked``) and one ``next_action``.

Invariants:
- Calls nothing: no network, no filesystem, no store writes. It is a plan,
  not a router; the kill switch, £0 spend wall, sendguard, leases and
  yes-gate in the live path are untouched and still decide every request.
- £0: a candidate is admitted only if ``config.check_free`` accepts it
  against the official/extra-provider allowlist. Paid, unlisted or
  not-explicitly-free models are excluded, never promoted as a fallback.
- Degraded (demoted) providers stay in the chain behind healthy ones, as
  in ``routing.adaptive_order`` -- demotion delays, never removes -- unless
  ``allow_degraded=False``, in which case they are excluded as ``degraded``.
- No secrets echoed: only validated provider/model identifiers and fixed
  reason/verdict/action codes are copied to the output. Error strings,
  health ``reasons``, config values and exception messages never are.
- Fail closed on malformed state: structurally malformed config, task or
  component health blocks the whole plan (empty chain); a malformed
  per-provider/per-model entry excludes that candidate. NaN, infinity,
  huge ints, bools-as-numbers and oversized inputs are all rejected
  rather than clamped into a healthier-looking value.
"""
from __future__ import annotations

import math
import re

from .config import check_free
from .quality import PRIOR_QUALITY, explain_order, normalize_category
from .routing import TASK_CLASSES, order_for_task, provider_allows

MAX_PROVIDERS = 64
MAX_MODELS_PER_PROVIDER = 128
MAX_CANDIDATES = 512
MAX_MAPPING_ENTRIES = 1024
MAX_CHAIN = 512

_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# Model ids: no whitespace/control/@/backslash, so a planted credential or
# URL cannot ride through as an "id" and be echoed back in the plan.
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,126}(:[A-Za-z0-9._-]{1,16})?$")

_COMPONENTS = ("quota", "router", "autoscaler", "kill_switch")
_OK_TOKENS = {"ok", "healthy", "up", "disengaged", "off"}
_DEGRADED_TOKENS = {"degraded", "stale", "slow", "rate_limited", "demoted"}
_DOWN_TOKENS = {"down", "unavailable", "error", "missing", "invalid",
                "unmarked", "engaged", "on"}


def _finite_number(value, low, high):
    """float(value) if a real finite number in [low, high], else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number) or not low <= number <= high:
        return None
    return number


def _bounded_mapping(value):
    return isinstance(value, dict) and len(value) <= MAX_MAPPING_ENTRIES


def _component_state(raw):
    """Normalise one health.py component verdict to ok/degraded/down.

    Returns None for malformed shapes (the caller blocks the plan: an
    unverifiable component gate must not read as healthy). Only the fixed
    status token is consulted; ``error`` text is never copied out.
    """
    if isinstance(raw, bool):
        return "ok" if raw else "down"
    if isinstance(raw, str):
        token = raw.strip().lower()
    elif isinstance(raw, dict):
        ok = raw.get("ok")
        status = raw.get("status")
        if ok is not None and not isinstance(ok, bool):
            return None
        if status is not None and not isinstance(status, str):
            return None
        token = status.strip().lower() if isinstance(status, str) else ""
        if not token:
            return None if ok is None else ("ok" if ok else "down")
        if ok is True and token not in _OK_TOKENS:
            return None  # contradictory verdict: fail closed
        if ok is False and token in _OK_TOKENS:
            return None
    else:
        return None
    if token in _OK_TOKENS:
        return "ok"
    if token in _DEGRADED_TOKENS:
        return "degraded"
    if token in _DOWN_TOKENS:
        return "down"
    return None


def _provider_state(raw):
    """Normalise one provider-health entry.

    Accepts the ``store.provider_health`` shape ({score, demoted, ...}) or
    a bare status string. Returns (tier, score) with tier in
    healthy/degraded/down, or None when malformed. ``reasons``/``error``
    fields are ignored entirely so they cannot leak into the plan.
    """
    if isinstance(raw, str):
        state = _component_state(raw)
        if state is None:
            return None
        return {"ok": ("healthy", None), "degraded": ("degraded", None),
                "down": ("down", None)}[state]
    if not isinstance(raw, dict):
        return None
    score = None
    if raw.get("score") is not None:
        score = _finite_number(raw["score"], 0.0, 1.0)
        if score is None:
            return None
    demoted = raw.get("demoted")
    if demoted is not None and not isinstance(demoted, bool):
        return None
    tier = "healthy"
    if raw.get("status") is not None or raw.get("ok") is not None:
        state = _component_state(raw)
        if state is None:
            return None
        tier = {"ok": "healthy", "degraded": "degraded",
                "down": "down"}[state]
    if demoted:
        if tier == "healthy":
            tier = "degraded"
    return tier, score


class _OfflineStore:
    """Store shim for routing.adaptive_order, fed only by the snapshot."""

    def __init__(self, health):
        self._health = health

    def provider_health(self, providers=None):
        names = providers if providers is not None else list(self._health)
        return {name: self._health.get(name, {"score": 0.8, "demoted": False})
                for name in names}

    def status(self, provider, mid):
        # Unavailable candidates were already excluded with a reason; the
        # survivors are available by construction.
        return {"available": True, "cooling_until": None}


class _SanitisedQuality:
    """Quality-store adapter: real store or summary mapping, sanitised.

    Quality only reorders, so a raising store or NaN/huge summary degrades
    to the neutral prior instead of breaking (or bending) the plan.
    """

    def __init__(self, store, summaries):
        self._store = store
        self._summaries = summaries if _bounded_mapping(summaries) else {}

    def summary(self, model, category, now=None, half_life_seconds=None,
                min_samples=3):
        raw = None
        try:
            if self._store is not None:
                raw = self._store.summary(
                    model, category, now=now,
                    half_life_seconds=half_life_seconds,
                    min_samples=min_samples)
            else:
                raw = self._summaries.get(model)
        except Exception:
            raw = None
        neutral = {"model": model, "category": normalize_category(category),
                   "quality": PRIOR_QUALITY, "samples": 0,
                   "effective_samples": 0.0, "catastrophic": 0,
                   "last_at": None, "sufficient": False}
        if not isinstance(raw, dict):
            return neutral
        quality = _finite_number(raw.get("quality"), 0.0, 1.0)
        effective = _finite_number(raw.get("effective_samples"), 0.0, 1e6)
        samples = raw.get("samples")
        if isinstance(samples, bool) or not isinstance(samples, int) \
                or not 0 <= samples <= 10 ** 6:
            samples = int(effective) if effective is not None else 0
        if effective is None:
            effective = float(samples)
        catastrophic = raw.get("catastrophic", 0)
        if isinstance(catastrophic, bool) \
                or not isinstance(catastrophic, int) \
                or not 0 <= catastrophic <= 10 ** 6:
            catastrophic = 0
        gate = _finite_number(min_samples, 0.0, 1e6)
        return {
            "model": model,
            "category": normalize_category(category),
            "quality": round(quality, 6) if quality is not None
                       else PRIOR_QUALITY,
            "samples": samples,
            "effective_samples": round(effective, 4),
            "catastrophic": catastrophic,
            "last_at": None,  # never echo caller-supplied timestamps/text
            "sufficient": bool(quality is not None and gate is not None
                               and effective >= gate),
        }


def _sanitised_cfg(cfg, providers, task, candidate_keys):
    """Minimal config copy for routing/quality: validated fields only.

    The caller's config (which may carry credentials, URLs or malformed
    shapes like a string ``allowed_classes`` that would substring-match)
    is never handed to the composed APIs.
    """
    clean_providers = {}
    for name, spec in providers.items():
        entry = {}
        allowed = spec.get("allowed_classes") if isinstance(spec, dict) \
            else None
        if isinstance(allowed, (list, tuple)) and allowed and all(
                isinstance(item, str) and item in TASK_CLASSES
                for item in allowed):
            entry["allowed_classes"] = list(allowed)
        clean_providers[name] = entry
    prefer = []
    routing = cfg.get("routing")
    if isinstance(routing, dict) and isinstance(routing.get("prefer"), dict):
        raw = routing["prefer"].get(task)
        if isinstance(raw, (list, tuple)) and len(raw) <= MAX_CANDIDATES:
            prefer = [key for key in raw
                      if isinstance(key, str) and key in candidate_keys]
    adaptive = cfg.get("adaptive")
    adaptive_enabled = adaptive.get("enabled") \
        if isinstance(adaptive, dict) else None
    ranking = cfg.get("ranking") if isinstance(cfg.get("ranking"), dict) \
        else {}
    clean_ranking = {}
    for key, low, high in (("quality_weight", 0.0, 1.0),
                           ("quality_min_samples", 0.0, 1000.0),
                           ("quality_half_life_seconds", 1.0, 1e9)):
        value = _finite_number(ranking.get(key), low, high)
        if value is not None:
            clean_ranking[key] = value
    return {
        "providers": clean_providers,
        "routing": {"prefer": {task: prefer}},
        "adaptive": {"enabled": adaptive_enabled
                     if isinstance(adaptive_enabled, bool) else True},
        "ranking": clean_ranking,
    }


def _blocked(errors, task, components):
    return {
        "verdict": "blocked", "next_action": "fix_malformed_state",
        "task": task, "chain": [], "excluded": [],
        "components": components,
        "counts": {"candidates": 0, "chain": 0, "excluded": 0,
                   "healthy_providers": 0},
        "errors": errors,
    }


def plan_failover(cfg, *, component_health=None, provider_health=None,
                  task="chat", quality_store=None, quality_summaries=None,
                  base_scores=None, availability=None, now=None,
                  allow_degraded=True, max_chain=None):
    """Plan an ordered free-model failover chain from health snapshots.

    ``component_health`` is a ``health.local_health``-shaped mapping (or
    None when components were not assessed); ``provider_health`` maps
    provider name to a ``store.provider_health`` entry or status string
    (missing providers are unknown/neutral). ``availability`` maps
    ``"provider/model"`` to a bool. Nothing is called or mutated.
    """
    components = {name: "unknown" for name in _COMPONENTS}
    if not isinstance(task, str) or task not in TASK_CLASSES:
        return _blocked(["invalid_task"], None, components)
    if max_chain is not None and (
            isinstance(max_chain, bool) or not isinstance(max_chain, int)
            or not 1 <= max_chain <= MAX_CHAIN):
        return _blocked(["invalid_max_chain"], task, components)
    if not isinstance(allow_degraded, bool):
        return _blocked(["invalid_allow_degraded"], task, components)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("providers"), dict):
        return _blocked(["invalid_config"], task, components)
    providers = cfg["providers"]
    if len(providers) > MAX_PROVIDERS:
        return _blocked(["too_many_providers"], task, components)
    extra_raw = cfg.get("extra_providers", {})
    if not isinstance(extra_raw, dict) \
            or len(extra_raw) > MAX_PROVIDERS:
        return _blocked(["invalid_config"], task, components)
    extra = {name for name in extra_raw
             if isinstance(name, str) and _PROVIDER_RE.match(name)}
    for label, mapping in (("provider_health", provider_health),
                           ("availability", availability),
                           ("base_scores", base_scores),
                           ("quality_summaries", quality_summaries)):
        if mapping is not None and not _bounded_mapping(mapping):
            return _blocked([f"invalid_{label}"], task, components)

    components_assessed = component_health is not None
    if components_assessed:
        if not _bounded_mapping(component_health):
            return _blocked(["invalid_component_health"], task, components)
        for name in _COMPONENTS:
            if name in component_health:
                state = _component_state(component_health[name])
                if state is None:
                    return _blocked(["invalid_component_health"], task,
                                    components)
                components[name] = state

    health_states = {}
    if provider_health:
        for name, raw in provider_health.items():
            if isinstance(name, str) and _PROVIDER_RE.match(name):
                health_states[name] = _provider_state(raw)  # None = malformed

    excluded = []
    candidates = []          # (provider, model) in config order
    tiers = {}               # pair -> healthy/degraded
    scores = {}              # pair -> health score or None
    seen = set()
    total = 0
    malformed_seen = False

    def exclude(provider, model, reason):
        nonlocal malformed_seen
        if reason == "malformed":
            malformed_seen = True
        excluded.append({"provider": provider, "model": model,
                         "reason": reason})

    for name, spec in providers.items():
        if not isinstance(name, str) or not _PROVIDER_RE.match(name) \
                or not isinstance(spec, dict):
            exclude(name if isinstance(name, str)
                    and _PROVIDER_RE.match(name) else None, None, "malformed")
            continue
        models = spec.get("models", [])
        if not isinstance(models, (list, tuple)):
            exclude(name, None, "malformed")
            continue
        total += len(models)
        if total > MAX_CANDIDATES:
            return _blocked(["too_many_candidates"], task, components)
        if len(models) > MAX_MODELS_PER_PROVIDER:
            exclude(name, None, "malformed")
            continue
        provider_enabled = spec.get("enabled", True)
        allowed = spec.get("allowed_classes")
        allowed_malformed = allowed is not None and not (
            isinstance(allowed, (list, tuple)) and all(
                isinstance(item, str) and item in TASK_CLASSES
                for item in allowed))
        for model in models:
            if not isinstance(model, dict):
                exclude(name, None, "malformed")
                continue
            mid = model.get("id")
            if not isinstance(mid, str) or not _MODEL_RE.match(mid):
                exclude(name, None, "malformed")
                continue
            pair = (name, mid)
            if pair in seen:
                exclude(name, mid, "duplicate")
                continue
            seen.add(pair)
            model_enabled = model.get("enabled", True)
            paid = model.get("paid")
            if not isinstance(provider_enabled, bool) \
                    or not isinstance(model_enabled, bool) \
                    or (paid is not None and not isinstance(paid, bool)) \
                    or allowed_malformed:
                exclude(name, mid, "malformed")
                continue
            if not provider_enabled or not model_enabled:
                exclude(name, mid, "disabled")
                continue
            if paid is True:
                exclude(name, mid, "paid")
                continue
            try:
                check_free(name, model, extra=extra)
            except Exception:
                # Not explicitly free / not on the free allowlist. The
                # exception text names ids; only the fixed reason is kept.
                exclude(name, mid, "paid")
                continue
            if allowed and task not in allowed:
                exclude(name, mid, "task_class")
                continue
            if name in health_states:
                state = health_states[name]
                if state is None:
                    exclude(name, mid, "malformed")
                    continue
                tier, score = state
            else:
                tier, score = "healthy", None
            if tier == "down":
                exclude(name, mid, "down")
                continue
            if availability is not None:
                available = availability.get(f"{name}/{mid}", True)
                if not isinstance(available, bool):
                    exclude(name, mid, "malformed")
                    continue
                if not available:
                    exclude(name, mid, "unavailable")
                    continue
            if tier == "degraded" and not allow_degraded:
                exclude(name, mid, "degraded")
                continue
            candidates.append(pair)
            tiers[pair] = tier
            scores[pair] = score

    candidate_keys = {f"{p}/{m}" for p, m in candidates}
    clean_cfg = _sanitised_cfg(cfg, providers, task, candidate_keys)
    # Cross-check the task-class gate through routing itself on the
    # sanitised config (defence in depth; already filtered above).
    candidates = [pair for pair in candidates
                  if provider_allows(clean_cfg, pair[0], task)]

    explain_health = {}
    for pair in candidates:
        score = scores[pair]
        if score is None:
            score = 0.4 if tiers[pair] == "degraded" else 0.8
        explain_health[pair[0]] = {
            "score": score, "demoted": tiers[pair] == "degraded"}
    ordered = order_for_task(clean_cfg, _OfflineStore(explain_health),
                             candidates, list(candidates), task)
    clean_base = {}
    if base_scores:
        for key, value in base_scores.items():
            number = _finite_number(value, 0.0, 1.0)
            if isinstance(key, str) and key in candidate_keys \
                    and number is not None:
                clean_base[key] = number
    rows = explain_order(
        ordered, category=task,
        quality_store=_SanitisedQuality(quality_store, quality_summaries),
        base_scores=clean_base, health=explain_health,
        availability={key: True for key in candidate_keys},
        cfg=clean_cfg,
        now=_finite_number(now, -1e12, 1e12) if now is not None else None)

    chain = []
    for row in rows:
        pair = (row["provider"], row["id"])
        if max_chain is not None and len(chain) >= max_chain:
            exclude(pair[0], pair[1], "chain_limit")
            continue
        combined = _finite_number(row.get("combined"), 0.0, 1e6)
        chain.append({
            "rank": len(chain) + 1,
            "provider": pair[0], "model": pair[1],
            "key": f"{pair[0]}/{pair[1]}",
            "tier": tiers[pair],
            "health_score": scores[pair],
            "quality": row["quality"] if row["sufficient"] else None,
            "quality_sufficient": bool(row["sufficient"]),
            "combined": round(combined, 6) if combined is not None else 0.0,
        })

    healthy_providers = {row["provider"] for row in chain
                         if row["tier"] == "healthy"}
    reasons = {row["reason"] for row in excluded}
    errors = ["malformed_candidate"] if malformed_seen else []

    if components["kill_switch"] == "down":
        verdict, next_action = "blocked", "respect_kill_switch"
    elif components["router"] == "down":
        verdict, next_action = "blocked", "restore_router"
    elif components["quota"] == "down":
        verdict, next_action = "blocked", "restore_quota_store"
    elif not chain:
        verdict = "blocked"
        if reasons & {"down", "unavailable", "degraded"}:
            next_action = "wait_for_provider_recovery"
        elif reasons & {"disabled", "task_class"}:
            next_action = "enable_free_provider"
        else:
            next_action = "add_free_provider"
    else:
        degraded_reasons = []
        if components_assessed and any(
                components[name] == "unknown"
                for name in ("quota", "router", "autoscaler")):
            degraded_reasons.append("check_component_health")
        if components["autoscaler"] in ("degraded", "down"):
            degraded_reasons.append("restore_autoscaler")
        if components["router"] == "degraded" \
                or components["quota"] == "degraded" \
                or components["kill_switch"] == "degraded":
            degraded_reasons.append("check_component_health")
        if len({row["provider"] for row in chain}) < 2:
            degraded_reasons.append("add_second_provider")
        if any(row["tier"] == "degraded" for row in chain) \
                or reasons & {"down", "unavailable", "degraded",
                              "malformed"}:
            degraded_reasons.append("restore_degraded_providers")
        if degraded_reasons:
            verdict, next_action = "degraded", degraded_reasons[0]
        else:
            verdict, next_action = "ready", "use_chain"

    return {
        "verdict": verdict, "next_action": next_action, "task": task,
        "chain": chain, "excluded": excluded, "components": components,
        "counts": {"candidates": total, "chain": len(chain),
                   "excluded": len(excluded),
                   "healthy_providers": len(healthy_providers)},
        "errors": errors,
    }
