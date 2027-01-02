"""Provider-diversity concentration report: are we one free lane from stuck?

megacook already records per-provider usage (``Store.provider_ledger`` /
``usage_summary``), per-provider quota buckets (``Store.quota_snapshot``) and
a routing order (``routing.order_for_task``), but nothing composes them into
the operator question behind the £0 design: *how concentrated is the work
that actually succeeded, and where could it go instead?* A rig that quietly
runs 90% of its jobs through one free provider has a single point of failure
that no per-provider counter surfaces on its own.

``provider_diversity_report`` answers it read-only:

- **Usage share** per provider over cumulative successful requests (falling
  back to attempts when nothing has succeeded yet, and to ``usage_summary``
  when the ledger is unavailable), plus a token share alongside it.
- **Herfindahl-style concentration**: ``hhi = sum(share ** 2)`` in [0, 1]
  (``hhi_points`` is the antitrust 0-10000 scale), the effective number of
  providers ``1 / hhi``, and a concentration level. No usage means the HHI
  is ``None`` (undefined), never a fabricated "diversified" zero.
- **Single-provider dependency verdict**: the top provider holds >= 80% of
  successful work, or at most one proven-free provider is diversifiable at
  all -- including the zero-usage case where only one free lane exists.
- **Diversification order**: proven-free alternatives to the dominant
  provider, one model per provider, scored by quota headroom discounted by
  current share (``headroom_fraction * (1 - share)``), routing position as
  the tie-break. Headroom is the bottleneck bucket fraction from the quota
  snapshot (shared provider bucket, summed model buckets, monthly and
  Cloudflare-neuron buckets), mirroring ``router.remaining_capacity``.

Invariants (the £0 wall, applied to advice):

- A model is only ever suggested when ``config.check_free`` proves it free
  against the strict allowlist (official providers plus declared
  ``[extra_providers]``), it is enabled, not ``paid = true``, and -- when
  ``env`` is supplied -- its credential is actually present. Paid, unknown
  and unproven lanes are never suggested; they are listed under
  ``excluded_alternatives`` with the reason.
- Usage on paid/unknown providers still counts toward concentration: it is
  where the work went, so hiding it would understate the risk.
- Training-on-data models and Cohere (whose trial terms forbid rotating
  through it, cf. ``Router._fallback_chain``) are never diversification
  targets, however free they are.
- Unknown or exhausted headroom fails closed: no proven headroom, no
  suggestion. Malformed store data (NaN/inf/negative/huge counts, unknown
  providers, broken routing entries) is sanitised or skipped with a warning,
  never a crash and never a widened suggestion.

This module only reports. It routes nothing, spends nothing, and admits no
model; callers keep every existing gate.
"""
from __future__ import annotations

import math
import re

from .config import PAID_PROVIDERS, check_free, provider_allowed

__all__ = ["provider_diversity_report", "DEPENDENCY_SHARE"]

# Top-provider share at/above which the rig is dependent on that provider.
DEPENDENCY_SHARE = 0.8
# Concentration bands on the 0..1 HHI scale (antitrust bands are
# <0.15 / 0.15-0.25 / >0.25; >0.5 is split out as severe because with a
# handful of free lanes it means one provider does most of the work).
_MODERATE_HHI = 0.15
_HIGH_HHI = 0.25
_SEVERE_HHI = 0.5
# Mirrors Store.MAX_COUNTER: cumulative counters are clamped well below
# int64, so anything larger is corrupt/hostile input, not real usage.
_MAX_COUNT = 4_000_000_000_000_000_000
# Typical Cloudflare request cost, as in router.remaining_capacity.
_NEURONS_PER_REQUEST = 150
_MAX_PROVIDER_LEN = 64
_MAX_MODEL_LEN = 256
# Provider names are config identifiers (cf. config.EXTRA_NAME); anything
# else in store/routing data is corrupt and must not echo into a report
# (control characters would be a log-injection vector via reasons).
_PROVIDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _count(value) -> int:
    """A usage counter as int in [0, _MAX_COUNT]; anything else is 0.

    Bool, text, NaN/inf and negatives are not counts. Huge ints clamp
    instead of overflowing float arithmetic downstream.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    if value <= 0:
        return 0
    return min(int(value), _MAX_COUNT)


def _number_or_none(value):
    """A finite non-negative float, or None when the value proves nothing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return min(number, float(_MAX_COUNT))


def _providers(cfg) -> dict:
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    return providers if isinstance(providers, dict) else {}


def _extra_names(cfg) -> set:
    extra = cfg.get("extra_providers") if isinstance(cfg, dict) else None
    return set(extra) if isinstance(extra, dict) else set()


def _model_spec(provider_cfg, mid):
    if not isinstance(provider_cfg, dict):
        return None
    models = provider_cfg.get("models")
    if not isinstance(models, list):
        return None
    for model in models:
        if isinstance(model, dict) and model.get("id") == mid:
            return model
    return None


def _is_free(cfg, name, provider_cfg, model) -> bool:
    """Proven-free under the strict allowlist; anything doubtful is not."""
    if model is None or model.get("paid") is True or name in PAID_PROVIDERS \
            or not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
        return False
    extra = _extra_names(cfg)
    if isinstance(provider_cfg, dict) and provider_cfg.get("local_models") is True:
        extra.add(name)
    if not provider_allowed(name, extra):
        return False
    try:
        check_free(name, model, extra=extra)
    except Exception:  # ConfigError or a malformed model table: not proven
        return False
    return True


def _credential_present(provider_cfg, env) -> bool:
    if not isinstance(provider_cfg, dict):
        return False
    if provider_cfg.get("anonymous") is True:
        return True
    for field in ("api_key_env", "account_id_env"):
        var = provider_cfg.get(field)
        if var is None:
            if field == "api_key_env":
                return False  # neither anonymous nor keyed: unproven
            continue
        if not isinstance(var, str):
            return False
        value = env.get(var) if hasattr(env, "get") else None
        if not isinstance(value, str) or not value.strip() \
                or "\r" in value or "\n" in value:
            return False
    return True


def _free_models(cfg, env):
    """{provider: [model ids]} enabled + proven free (+ credentialed)."""
    out = {}
    for name, provider_cfg in _providers(cfg).items():
        if not isinstance(name, str) or not isinstance(provider_cfg, dict):
            continue
        if not provider_cfg.get("enabled", True):
            continue
        if env is not None and not _credential_present(provider_cfg, env):
            continue
        ids = []
        models = provider_cfg.get("models")
        for model in models if isinstance(models, list) else []:
            if not isinstance(model, dict) or not model.get("enabled", True):
                continue
            mid = model.get("id")
            if isinstance(mid, str) and mid and _is_free(cfg, name, provider_cfg, model):
                ids.append(mid)
        if ids:
            out[name] = ids
    return out


def _parse_ordered(ordered, warnings):
    """Routing entries -> deduped [(provider, model)], malformed skipped."""
    pairs, seen, malformed = [], set(), 0
    if ordered is None:
        return pairs
    if isinstance(ordered, (str, bytes)) or not hasattr(ordered, "__iter__"):
        warnings.append("routing order ignored: not a sequence of models")
        return pairs
    for entry in ordered:
        pair = None
        if isinstance(entry, str) and "/" in entry:
            provider, mid = entry.split("/", 1)
            pair = (provider.strip(), mid.strip())
        elif isinstance(entry, (tuple, list)) and len(entry) == 2 \
                and all(isinstance(part, str) for part in entry):
            pair = (entry[0].strip(), entry[1].strip())
        if not pair or not pair[1] or len(pair[0]) > _MAX_PROVIDER_LEN \
                or len(pair[1]) > _MAX_MODEL_LEN \
                or not _PROVIDER_NAME.fullmatch(pair[0]) \
                or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7f
                       for c in pair[1]):
            malformed += 1
            continue
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    if malformed:
        warnings.append(f"routing order: {malformed} malformed entr"
                        f"{'y' if malformed == 1 else 'ies'} ignored")
    return pairs


def _derive_order(cfg, store, free_models, task, warnings):
    """Routing order from config: task preference + adaptive health."""
    models = [(name, mid) for name, ids in free_models.items() for mid in ids]
    if not models:
        return []
    try:
        from .routing import order_for_task
        ranked = list(models)
        ordered = order_for_task(cfg, store, models, ranked, task)
        pairs = _parse_ordered(ordered, [])
        # order_for_task only reorders known models; trust it only if it
        # kept every model, else fall back to config order.
        if sorted(pairs) == sorted(models):
            return pairs
        warnings.append("routing order fallback: derived order was incomplete")
    except Exception:
        warnings.append("routing order fallback: store health unavailable")
    return models


def _ledger_usage(store, warnings):
    """{provider: counts} from provider_ledger, or None when unavailable."""
    try:
        ledger = store.provider_ledger()
    except Exception:
        warnings.append("usage: provider ledger unavailable")
        return None
    if not isinstance(ledger, dict):
        warnings.append("usage: provider ledger malformed")
        return None
    out = {}
    for name, row in ledger.items():
        if not isinstance(name, str) or len(name) > _MAX_PROVIDER_LEN \
                or not _PROVIDER_NAME.fullmatch(name) or not isinstance(row, dict):
            continue
        today = row.get("today") if isinstance(row.get("today"), dict) else {}
        out[name] = {
            "requests": _count(row.get("requests")),
            "successful": _count(row.get("successes")),
            "today_successful": _count(today.get("successes")),
            "total_tokens": _count(row.get("total_tokens")),
        }
    return out


def _summary_usage(store, warnings):
    """{provider: counts} aggregated from usage_summary by_model, or None."""
    try:
        summary = store.usage_summary()
    except Exception:
        warnings.append("usage: usage summary unavailable")
        return None
    by_model = summary.get("by_model") if isinstance(summary, dict) else None
    if not isinstance(by_model, dict):
        warnings.append("usage: usage summary malformed")
        return None
    out, skipped = {}, 0
    for key, row in by_model.items():
        if not isinstance(key, str) or "/" not in key or not isinstance(row, dict):
            skipped += 1
            continue
        name = key.split("/", 1)[0]
        if len(name) > _MAX_PROVIDER_LEN or not _PROVIDER_NAME.fullmatch(name):
            skipped += 1
            continue
        agg = out.setdefault(name, {"requests": 0, "successful": 0,
                                    "today_successful": 0, "total_tokens": 0})
        agg["requests"] = min(agg["requests"] + _count(row.get("requests")), _MAX_COUNT)
        agg["successful"] = min(agg["successful"] + _count(row.get("successful")),
                                _MAX_COUNT)
        agg["total_tokens"] = min(agg["total_tokens"] + _count(row.get("total_tokens")),
                                  _MAX_COUNT)
    if skipped:
        warnings.append(f"usage: {skipped} malformed usage row(s) ignored")
    return out


def _headroom(cfg, store, free_models, warnings):
    """{provider: (headroom_requests, headroom_fraction, cooling_keys)}.

    Fraction is the bottleneck across quota components; requests is the
    bottleneck remaining. Either is None when the snapshot proves nothing
    (missing/malformed bucket) so callers fail closed.
    """
    try:
        snapshot = store.quota_snapshot()
    except Exception:
        warnings.append("quota: snapshot unavailable, headroom unknown")
        return {}
    if not isinstance(snapshot, dict):
        warnings.append("quota: snapshot malformed, headroom unknown")
        return {}
    out = {}
    for name, provider_cfg in _providers(cfg).items():
        if not isinstance(name, str) or not isinstance(provider_cfg, dict):
            continue
        entry = snapshot.get(name)
        if not isinstance(entry, dict) or not isinstance(entry.get("buckets"), dict):
            continue
        buckets = entry["buckets"]
        cooldowns = entry.get("cooldowns")
        cooling = set(cooldowns) if isinstance(cooldowns, dict) else set()
        components = []  # (remaining, limit) in request units
        malformed = False

        def add(bucket, scale=1.0):
            nonlocal malformed
            if not isinstance(bucket, dict):
                malformed = True
                return
            remaining = _number_or_none(bucket.get("daily_remaining"))
            limit = _number_or_none(bucket.get("daily_limit"))
            if remaining is None or limit is None:
                malformed = True
                return
            components.append((min(remaining, limit) / scale, limit / scale))

        if f"provider:{name}" in buckets:
            add(buckets[f"provider:{name}"])
        model_buckets = [buckets[f"model:{name}/{mid}"]
                         for mid in free_models.get(name, [])
                         if f"model:{name}/{mid}" in buckets]
        if model_buckets:
            # Model pools add up; the shared provider bucket caps the sum.
            rem = lim = 0.0
            for bucket in model_buckets:
                if not isinstance(bucket, dict):
                    malformed = True
                    break
                r = _number_or_none(bucket.get("daily_remaining"))
                l = _number_or_none(bucket.get("daily_limit"))
                if r is None or l is None:
                    malformed = True
                    break
                rem += min(r, l)
                lim += l
            else:
                components.append((rem, lim))
        if f"monthly:{name}" in buckets:
            add(buckets[f"monthly:{name}"])
        if f"neurons:{name}" in buckets:
            add(buckets[f"neurons:{name}"], scale=_NEURONS_PER_REQUEST)
        if malformed or not components:
            out[name] = (None, None, cooling)
            continue
        requests = int(min(remaining for remaining, _ in components))
        fraction = min((remaining / limit if limit > 0 else 0.0)
                       for remaining, limit in components)
        out[name] = (requests, round(min(max(fraction, 0.0), 1.0), 6), cooling)
    return out


def provider_diversity_report(cfg, store, ordered=None, *, task="chat", env=None):
    """Concentration-risk report over store usage, quota and routing order.

    ``ordered`` is the routing order as ``[(provider, model), ...]`` or
    ``["provider/model", ...]`` (e.g. ``Router.resolve("auto")`` output);
    when omitted it is derived from config via ``routing.order_for_task``.
    ``env``, when supplied, is the credential environment: providers whose
    key is absent are never suggested. A caller-supplied ``ordered`` is the
    whole routable universe for this report: free providers absent from it
    are not suggested and do not count as eligible. Headroom is daily-quota
    headroom (per-minute limits and priority reserves remain the router's
    admission concern). Read-only; see module docstring.
    """
    warnings = []
    if not isinstance(task, str) or not task.strip():
        task = "chat"
    task = task.strip().lower()[:64]
    providers = _providers(cfg)
    free_models = _free_models(cfg, env)

    # --- usage share -------------------------------------------------------
    ledger = _ledger_usage(store, warnings)
    summary = _summary_usage(store, warnings)

    def basis_total(usage):
        if not usage:
            return 0
        return sum(r["successful"] for r in usage.values()) or \
            sum(r["requests"] for r in usage.values())

    if ledger is not None and (basis_total(ledger) or not basis_total(summary)):
        usage, usage_source = ledger, "provider_ledger"
    elif summary is not None:
        usage, usage_source = summary, "usage_summary"
    else:
        usage, usage_source = None, None
    # Token share prefers the usage summary (upstream-reported tokens);
    # the ledger total is the fallback when the summary is unavailable.
    token_usage = summary if summary is not None else ledger

    total_requests = sum(r["requests"] for r in usage.values()) if usage else 0
    total_successful = sum(r["successful"] for r in usage.values()) if usage else 0
    total_today = sum(r["today_successful"] for r in usage.values()) if usage else 0
    if usage is None:
        basis, basis_total_value = "none", 0
    elif total_successful:
        basis, basis_total_value = "successful_requests", total_successful
    elif total_requests:
        basis, basis_total_value = "requests", total_requests
    else:
        basis, basis_total_value = "none", 0
    total_tokens = sum(r["total_tokens"] for r in token_usage.values()) \
        if token_usage else 0

    # --- routing order + headroom ------------------------------------------
    pairs = _parse_ordered(ordered, warnings) if ordered is not None else \
        _derive_order(cfg, store, free_models, task, warnings)
    routing_index = {}
    for index, (name, _mid) in enumerate(pairs):
        routing_index.setdefault(name, index)
    headroom = _headroom(cfg, store, free_models, warnings)

    # --- per-provider rows ---------------------------------------------------
    names = []
    for name, provider_cfg in providers.items():
        if not isinstance(name, str):
            continue
        if (isinstance(provider_cfg, dict) and provider_cfg.get("enabled", True)) \
                or name in (usage or {}) or name in routing_index:
            names.append(name)
    for name in (usage or {}):
        if name not in names:
            names.append(name)

    rows = []
    for name in names:
        provider_cfg = providers.get(name)
        extra = _extra_names(cfg)
        if isinstance(provider_cfg, dict) and provider_cfg.get("local_models") is True:
            extra.add(name)
        known = isinstance(provider_cfg, dict) and provider_allowed(name, extra)
        counts = (usage or {}).get(name) or {"requests": 0, "successful": 0,
                                             "today_successful": 0, "total_tokens": 0}
        amount = counts["successful"] if basis == "successful_requests" \
            else counts["requests"] if basis == "requests" else 0
        tokens = (token_usage or {}).get(name, {}).get("total_tokens", 0) \
            if token_usage else 0
        requests_left, fraction, cooling = headroom.get(name, (None, None, set()))
        rows.append({
            "provider": name,
            "known": bool(known),
            "enabled": bool(isinstance(provider_cfg, dict)
                            and provider_cfg.get("enabled", True)),
            "requests": counts["requests"],
            "successful": counts["successful"],
            "share": round(amount / basis_total_value, 6) if basis_total_value else 0.0,
            "today_successful": counts["today_successful"],
            "today_share": round(counts["today_successful"] / total_today, 6)
                           if total_today else None,
            "total_tokens": tokens,
            "token_share": round(tokens / total_tokens, 6) if total_tokens else 0.0,
            "headroom_requests": requests_left,
            "headroom_fraction": fraction,
            "cooling": name in cooling,
            "routing_index": routing_index.get(name),
            "eligible_free_models": [f"{name}/{mid}"
                                     for mid in free_models.get(name, [])],
        })
    rows.sort(key=lambda r: (-r["share"], -r["token_share"], r["provider"]))
    row_by_name = {r["provider"]: r for r in rows}

    # --- concentration -------------------------------------------------------
    if basis_total_value:
        hhi = round(sum(r["share"] ** 2 for r in rows), 6)
        top = rows[0]
        top_provider, top_share = top["provider"], top["share"]
    else:
        hhi, top_provider, top_share = None, None, 0.0
    token_hhi = round(sum(r["token_share"] ** 2 for r in rows), 6) \
        if total_tokens else None
    if hhi is None:
        concentration = "unknown"
    elif hhi > _SEVERE_HHI:
        concentration = "severe"
    elif hhi > _HIGH_HHI:
        concentration = "high"
    elif hhi > _MODERATE_HHI:
        concentration = "moderate"
    else:
        concentration = "low"

    # --- diversification order ------------------------------------------------
    # Gates that make a model diversifiable at all (before headroom/dominant).
    def gate(name, mid):
        provider_cfg = providers.get(name)
        if not isinstance(provider_cfg, dict):
            return "unknown_provider"
        model = _model_spec(provider_cfg, mid)
        if model is None:
            return "unknown_model"
        if not _is_free(cfg, name, provider_cfg, model):
            return "not_free_or_paid"
        if not provider_cfg.get("enabled", True) or not model.get("enabled", True):
            return "disabled"
        if env is not None and not _credential_present(provider_cfg, env):
            return "no_credential"
        if model.get("training") is True:
            return "training_model"
        if name == "cohere":
            return "rotation_excluded"
        return None

    diversifiable = {name for name, mid in pairs if gate(name, mid) is None}
    # A free provider absent from a caller-supplied routing order is not
    # suggested (routing policy may exclude it), but it still counts as a
    # diversifiable lane for the dependency verdict when no order was given
    # the derived order already contains every free model.
    if ordered is None:
        diversifiable |= {name for name, ids in free_models.items()
                          if any(gate(name, mid) is None for mid in ids)}
    eligible_providers = sorted(diversifiable,
                                key=lambda n: (routing_index.get(n, len(pairs)), n))

    # With a single diversifiable lane there is nothing to diversify *to*:
    # that lane is never its own alternative, usage or no usage.
    sole_provider = eligible_providers[0] if len(eligible_providers) == 1 else None
    excluded, candidates = [], {}
    for index, (name, mid) in enumerate(pairs):
        key = f"{name}/{mid}"
        reason = gate(name, mid)
        if reason is None and top_provider is not None and name == top_provider:
            reason = "dominant_provider"
        elif reason is None and sole_provider is not None and name == sole_provider:
            reason = "only_eligible_provider"
        if reason is None:
            _req, fraction, cooling = headroom.get(name, (None, None, set()))
            if name in cooling or key in cooling:
                reason = "cooling_down"
            elif fraction is None:
                reason = "headroom_unknown"
            elif fraction <= 0:
                reason = "no_headroom"
        if reason is not None:
            excluded.append({"provider": name, "model": key, "reason": reason})
            continue
        if name in candidates:
            excluded.append({"provider": name, "model": key,
                             "reason": "duplicate_provider"})
            continue
        row = row_by_name.get(name) or {"share": 0.0}
        requests_left, fraction, _cooling = headroom[name]
        candidates[name] = {
            "provider": name,
            "model": key,
            "id": mid,
            "free": True,
            "share": row["share"],
            "headroom_requests": requests_left,
            "headroom_fraction": fraction,
            "routing_index": index,
            "score": round(fraction * (1.0 - row["share"]), 6),
        }
    diversification = sorted(
        candidates.values(),
        key=lambda e: (-e["score"], e["routing_index"], e["provider"]))

    # --- verdict ---------------------------------------------------------------
    reasons = []
    single_dependency = top_share >= DEPENDENCY_SHARE or len(eligible_providers) <= 1
    if top_provider is not None and top_share >= DEPENDENCY_SHARE:
        reasons.append(f"{top_provider} holds {top_share:.0%} of {basis} "
                       f"(>= {DEPENDENCY_SHARE:.0%} dependency threshold)")
    if len(eligible_providers) == 1:
        reasons.append(f"only one proven-free diversifiable provider "
                       f"({eligible_providers[0]}); losing it stops free routing")
    elif not eligible_providers:
        reasons.append("no proven-free diversifiable provider in the routing order")
    if usage is None:
        verdict = "unknown"
        reasons.append("usage unavailable from both ledger and usage summary")
    elif not eligible_providers:
        verdict = "no_free_alternative"
    elif single_dependency:
        verdict = "single_provider_dependency"
    elif basis == "none":
        verdict = "no_usage"
        reasons.append("no recorded usage yet; concentration is undefined, "
                       "not diversified")
    elif concentration in ("high", "severe") or top_share >= 0.5:
        verdict = "concentrated"
        reasons.append(f"HHI {hhi} ({concentration}) with top provider "
                       f"{top_provider} at {top_share:.0%}")
    elif concentration == "moderate":
        verdict = "moderate_concentration"
    else:
        verdict = "diversified"
    if diversification:
        reasons.append("diversify toward " + ", ".join(
            e["model"] for e in diversification[:3]) +
            " (proven free, headroom-ordered)")
    elif eligible_providers and verdict != "unknown":
        reasons.append("no free alternative currently has proven headroom")

    return {
        "object": "megacook.provider_diversity",
        "free_only": True,
        "paid_suggested": False,
        "task": task,
        "basis": basis,
        "usage_source": usage_source,
        "usage_window": "cumulative retained usage",
        "credential_checked": env is not None,
        "total_requests": total_requests,
        "total_successful": total_successful,
        "total_tokens": total_tokens,
        "hhi": hhi,
        "hhi_points": round(hhi * 10000, 1) if hhi is not None else None,
        "token_hhi": token_hhi,
        "effective_providers": round(1.0 / hhi, 4) if hhi else None,
        "concentration": concentration,
        "top_provider": top_provider,
        "top_share": top_share,
        "single_provider_dependency": bool(single_dependency),
        "verdict": verdict,
        "reasons": reasons,
        "eligible_providers": eligible_providers,
        "routing_order": [f"{name}/{mid}" for name, mid in pairs],
        "providers": rows,
        "diversification_order": diversification,
        "excluded_alternatives": excluded,
        "warnings": warnings,
    }
