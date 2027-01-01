"""Offline privacy-aware route selection: classify, then pick the lane.

Composes the existing gates into one planning flow that never sends
anything anywhere:

- ``privacy`` classifies the raw task (tagged / content / local-only
  signals, denylist). This flow is deliberately stricter than the
  router's mask-then-classify path: any private signal forces the
  literal-loopback local lane only, and every cloud candidate is
  excluded with a reason -- including cloud providers allowlisted in
  ``security.private_providers``. Local candidates must still be in
  ``private_providers``; that gate is respected, never bypassed.
- ``local_models.normalise_section`` proves the local lane: literal
  loopback endpoints and a model allowlist with cloud-backed ids
  refused. A provider merely *named* ``local`` in the providers table
  is treated as cloud unless the local lane synthesised it, and a
  mismatched manual stanza fails closed.
- ``routing.classify_task`` / ``order_for_task`` order the survivors
  (task preference, then caller ranking, then config order; the local
  ``fallback``/``prefer`` policy partitions local vs cloud for public
  work). A ranking hint can reorder eligible candidates but can never
  resurrect an excluded one.
- £0 wall: a model is a candidate only when explicitly ``free = true``,
  not ``paid``, and passing ``config.check_free`` (free allowlist,
  ``:free`` ids, hard paid-provider deny). Training-on-data and
  no-personal-context models keep their existing refusals.
- The kill switch blocks the whole plan. Malformed config, task or
  headers fail closed with a ``blocked`` verdict and no candidates.

The task text is never echoed: the result carries only a redacted
preview hash and sizes. Candidates are config-eligible only -- offline
planning cannot prove a credential is present or a provider healthy,
so the router's live gates still decide at send time. The config is
read, never mutated, and no network or file writes happen (the
denylist file, if configured, is read by the privacy classifier).
"""
from __future__ import annotations

import hashlib
import math
import re

from .config import OFFICIAL, check_free
from .local_models import normalise_section as _normalise_local_models
from .privacy import (
    classify_trust,
    content_private,
    kill_switch_on,
    load_denylist,
    local_only_private,
    no_personal_context_ok,
    outbound_texts,
    redact_patterns,
    redact_text,
    redaction_patterns,
    tagged_private,
    training_data_ok,
)
from .routing import TASK_CLASSES, classify_task, order_for_task, provider_allows

__all__ = ["plan_privacy_route"]

_PROVIDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_INVALID = "<invalid>"


class _OfflineStore:
    """Health-neutral store so routing.order_for_task can run offline.

    Every provider reads healthy/available, so ordering is exactly
    task-preference then ranking; live demotion stays the router's job.
    """

    def provider_health(self, providers=None):
        return {}

    def status(self, provider, mid):
        return {"available": True}


def _preview(blob: str, cfg: dict) -> dict:
    """Hash/size of the redacted text only; the text itself never leaves."""
    sec = cfg.get("security") or {}
    try:
        terms = load_denylist(cfg)
    except Exception:
        terms = []
    try:
        redacted = redact_patterns(
            redact_text(blob, terms),
            redaction_patterns(sec.get("private_patterns")))
    except Exception:
        redacted = "[REDACTED]"
    return {
        "sha256": hashlib.sha256(redacted.encode("utf-8")).hexdigest(),
        "chars": len(blob),
        "bytes": len(blob.encode("utf-8")),
        "redacted_chars": len(redacted),
        "redacted_bytes": len(redacted.encode("utf-8")),
        "redactions": redacted.count("[REDACTED]"),
    }


def _empty_preview() -> dict:
    return _preview("", {})


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _validate_cfg(cfg):
    """Structural validation. Returns (errors, normalised local section).

    Only error codes are returned, never config values, so a malformed
    value cannot echo task or credential text back to the caller.
    """
    if not isinstance(cfg, dict):
        return ["malformed_config"], None
    errors = []
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        errors.append("malformed_config")
        providers = {}
    for section in ("security", "routing", "adaptive", "extra_providers"):
        if cfg.get(section) is not None and not isinstance(cfg.get(section), dict):
            errors.append("malformed_config")
    sec = cfg.get("security") or {}
    if isinstance(sec, dict):
        for key in ("private_providers", "private_markers", "redact_denylist"):
            if sec.get(key) is not None and not _is_str_list(sec.get(key)):
                errors.append("malformed_config")
        patterns = sec.get("private_patterns")
        if patterns is not None:
            if not _is_str_list(patterns):
                errors.append("malformed_config")
            else:
                for pattern in patterns:
                    try:
                        re.compile(pattern)
                    except re.error:
                        errors.append("malformed_config")
                        break
        for key in ("kill_switch_path", "redact_denylist_file"):
            if sec.get(key) is not None and not isinstance(sec.get(key), str):
                errors.append("malformed_config")
    routing = cfg.get("routing") or {}
    if isinstance(routing, dict):
        chars = routing.get("long_context_chars")
        if chars is not None and (isinstance(chars, bool)
                                  or not isinstance(chars, int) or chars < 1):
            errors.append("malformed_config")
        if routing.get("enabled") is not None and \
                not isinstance(routing.get("enabled"), bool):
            errors.append("malformed_config")
        prefer = routing.get("prefer")
        if prefer is not None:
            if not isinstance(prefer, dict) or any(
                    not _is_str_list(keys) for keys in prefer.values()):
                errors.append("malformed_config")
    adaptive = cfg.get("adaptive") or {}
    if isinstance(adaptive, dict) and adaptive.get("enabled") is not None \
            and not isinstance(adaptive.get("enabled"), bool):
        errors.append("malformed_config")
    extra = cfg.get("extra_providers") or {}
    if isinstance(extra, dict) and any(
            not isinstance(v, str) for v in extra.values()):
        errors.append("malformed_config")
    for name, spec in providers.items():
        if not isinstance(spec, dict):
            errors.append("malformed_config")
            continue
        if spec.get("enabled") is not None and \
                not isinstance(spec.get("enabled"), bool):
            errors.append("malformed_config")
        if spec.get("no_personal_context") is not None and \
                not isinstance(spec.get("no_personal_context"), bool):
            errors.append("malformed_config")
        allowed = spec.get("allowed_classes")
        if allowed is not None and (not _is_str_list(allowed)
                                    or not set(allowed) <= set(TASK_CLASSES)):
            # routing.provider_allows would substring-match a bare string;
            # refuse the shape instead of inheriting that reading.
            errors.append("malformed_config")
    local = None
    try:
        local = _normalise_local_models(cfg.get("local_models"))
    except Exception:
        errors.append("malformed_config")
    if local is not None and local["enabled"]:
        # A manual stanza for a synthesised local provider must agree with
        # the loopback endpoint; anything else is a cloud endpoint wearing
        # a local name and the whole plan fails closed.
        for ep in local["endpoints"]:
            spec = providers.get(ep["provider"])
            if spec is None:
                continue
            if not isinstance(spec, dict):
                errors.append("malformed_config")
                continue
            base = spec.get("base_url")
            if not isinstance(base, str) or base.rstrip("/") != ep["url"]:
                errors.append("malformed_config")
            declared = (cfg.get("extra_providers") or {}).get(ep["provider"])
            if declared is not None and declared.rstrip("/") != ep["url"]:
                errors.append("malformed_config")
    return sorted(set(errors)), local


def _max_output(spec) -> int | None:
    value = spec.get("max_output_tokens") if isinstance(spec, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _valid_model_id(mid) -> bool:
    return (isinstance(mid, str) and bool(mid) and mid == mid.strip()
            and len(mid) <= 200
            and not any(c.isspace() or ord(c) < 0x20 for c in mid))


def plan_privacy_route(task, cfg, headers=None, ranked=None) -> dict:
    """Plan where a task may run, offline. See module docstring.

    ``task`` is task text or a chat-request body dict. ``ranked`` is an
    optional ordering hint of ``(provider, model)`` pairs or
    ``"provider/model"`` strings. Always returns a JSON-serialisable
    dict; malformed input yields verdict ``blocked``, never an exception
    and never an echo of the task text.
    """
    errors, local = _validate_cfg(cfg)
    safe_cfg = cfg if isinstance(cfg, dict) else {}

    # --- task shape -----------------------------------------------------
    body = None
    blob = ""
    if isinstance(task, str):
        blob = task
        body = {"messages": [{"role": "user", "content": task}]}
        if not task.strip():
            errors.append("empty_task")
    elif isinstance(task, dict):
        if "messages" in task and not isinstance(task["messages"], list):
            errors.append("malformed_task")
        else:
            body = task
            blob = "\n".join(outbound_texts(task))
            if not blob.strip():
                errors.append("empty_task")
    else:
        errors.append("malformed_task")
    if headers is not None and not isinstance(headers, dict):
        errors.append("malformed_headers")
        headers = None
    errors = sorted(set(errors))

    preview = _preview(blob, safe_cfg) if body is not None else _empty_preview()
    routing = safe_cfg.get("routing") or {}
    long_chars = routing.get("long_context_chars", 12000) \
        if isinstance(routing, dict) else 12000
    if isinstance(long_chars, bool) or not isinstance(long_chars, int) \
            or long_chars < 1:
        long_chars = 12000
    local_lane = {
        "enabled": bool(local and local["enabled"]),
        "policy": local["policy"] if local else "fallback",
        "endpoints": len(local["endpoints"]) if local and local["enabled"] else 0,
        "models": sum(len(ep["models"]) for ep in local["endpoints"])
        if local and local["enabled"] else 0,
        "max_concurrency": local["max_concurrency"] if local else 1,
        "queue_timeout_seconds": local["queue_timeout_seconds"] if local else 5,
        "timeout_seconds": local["timeout_seconds"] if local else 120,
        "candidates": 0,
        "approx_input_tokens": math.ceil(len(blob) / 4) if blob else 0,
        "long_context": len(blob) >= long_chars,
    }
    plan = {
        "verdict": "blocked",
        "trust": "private",
        "task_class": "chat",
        "reasons": [],
        "errors": errors,
        "preview": preview,
        "candidates": [],
        "excluded": [],
        "local_lane": local_lane,
    }
    if errors or body is None:
        plan["reasons"] = ["blocked"]
        return plan

    # --- classify -------------------------------------------------------
    reasons = []
    try:
        if tagged_private(body, headers):
            reasons.append("tagged_private")
        if local_only_private(body, safe_cfg):
            reasons.append("local_only_content")
        if content_private(body, safe_cfg):
            reasons.append("content_private")
        try:
            load_denylist(safe_cfg)
        except Exception:
            reasons.append("denylist_unreadable")
        trust = classify_trust(body, headers, safe_cfg)
        if reasons:
            trust = "private"
        task_class = classify_task(body, headers, safe_cfg)
    except Exception:
        plan["errors"] = ["classification_failed"]
        plan["reasons"] = ["blocked"]
        return plan
    private = trust == "private"
    if not private:
        reasons = ["public_content"]
    plan["trust"] = trust
    plan["task_class"] = task_class
    local_lane["long_context"] = local_lane["long_context"] \
        or task_class == "long_context"

    # --- enumerate candidates ------------------------------------------
    sec = safe_cfg.get("security") or {}
    private_providers = set(sec.get("private_providers") or [])
    providers = safe_cfg.get("providers") or {}
    extra = safe_cfg.get("extra_providers") or {}
    local_names = {ep["provider"] for ep in local["endpoints"]} \
        if local["enabled"] else set()
    eligible = []   # (provider, model, lane, max_output_tokens)
    excluded = []
    seen = set()

    def exclude(provider, model, lane, reason):
        excluded.append({"provider": provider, "model": model,
                         "lane": lane, "reason": reason})

    def gate(provider, model, lane, spec, provider_spec):
        """Shared per-model gates. Returns an exclusion reason or None."""
        if provider_spec.get("enabled", True) is False:
            return "provider_disabled"
        if isinstance(spec, dict):
            if spec.get("enabled", True) is False:
                return "model_disabled"
            if not isinstance(spec.get("enabled", True), bool):
                return "malformed_model"
            if spec.get("paid") is True or spec.get("free") is not True:
                return "not_free"
            if spec.get("training") is not None and \
                    not isinstance(spec.get("training"), bool):
                return "malformed_model"
        if not provider_allows(safe_cfg, provider, task_class):
            return "task_class_not_allowed"
        if provider == "zai" and task_class in ("feedback", "rating"):
            return "task_not_allowed"
        if private and lane == "cloud":
            return "private_local_only"
        if private and lane == "local" and provider not in private_providers:
            return "private_provider_not_allowlisted"
        if provider_spec.get("no_personal_context") is True and \
                not no_personal_context_ok(body, headers, safe_cfg, trust):
            return "personal_context_refused"
        if isinstance(spec, dict) and spec.get("training") is True and \
                not training_data_ok(body, headers, safe_cfg, trust):
            return "training_data_refused"
        return None

    for name, spec in providers.items():
        if name in local_names:
            continue  # enumerated from the proven local lane below
        if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
            exclude(_INVALID, None, "cloud", "malformed_provider")
            continue
        models = spec.get("models")
        if not isinstance(models, list) or not models:
            exclude(name, None, "cloud", "no_models")
            continue
        for model in models:
            if not isinstance(model, dict) or not _valid_model_id(model.get("id")):
                exclude(name, _INVALID, "cloud", "malformed_model")
                continue
            mid = model["id"]
            if (name, mid) in seen:
                exclude(name, mid, "cloud", "duplicate_model")
                continue
            seen.add((name, mid))
            reason = None
            if model.get("paid") is True or model.get("free") is not True:
                reason = "not_free"
            else:
                try:
                    check_free(name, model, extra=set(extra))
                except Exception:
                    reason = "not_free_allowlisted"
            if reason is None:
                base = spec.get("base_url")
                expected = OFFICIAL.get(name, extra.get(name))
                if not isinstance(base, str) or expected is None \
                        or base.rstrip("/") != str(expected).rstrip("/"):
                    reason = "endpoint_mismatch"
            if reason is None:
                reason = gate(name, mid, "cloud", model, spec)
            if reason:
                exclude(name, mid, "cloud", reason)
            else:
                eligible.append((name, mid, "cloud", _max_output(model)))

    if local["enabled"]:
        for ep in local["endpoints"]:
            name = ep["provider"]
            spec = providers.get(name) or {}
            declared = {}
            if isinstance(spec.get("models"), list):
                for model in spec["models"]:
                    if isinstance(model, dict) and _valid_model_id(model.get("id")):
                        declared.setdefault(model["id"], model)
            for mid in ep["models"]:
                if (name, mid) in seen:
                    exclude(name, mid, "local", "duplicate_model")
                    continue
                seen.add((name, mid))
                model = declared.get(mid)
                # A raw (unvalidated) config has no synthesised stanza:
                # the loopback allowlist itself is the free proof. A
                # declared spec must still pass the £0 gates in gate().
                reason = gate(name, mid, "local", model, spec)
                if reason:
                    exclude(name, mid, "local", reason)
                else:
                    eligible.append((name, mid, "local", _max_output(model)))

    # --- order ----------------------------------------------------------
    eligible_pairs = [(p, m) for p, m, _, _ in eligible]
    eligible_set = set(eligible_pairs)
    ranked_pairs = []
    if ranked is not None:
        try:
            entries = list(ranked)
        except TypeError:
            entries = []
        for entry in entries:
            pair = None
            if isinstance(entry, (tuple, list)) and len(entry) == 2 \
                    and all(isinstance(v, str) for v in entry):
                pair = (entry[0], entry[1])
            elif isinstance(entry, str) and "/" in entry:
                pair = tuple(entry.split("/", 1))
            if pair in eligible_set and pair not in ranked_pairs:
                ranked_pairs.append(pair)
    ranked_pairs += [p for p in eligible_pairs if p not in ranked_pairs]
    try:
        ordered = order_for_task(safe_cfg, _OfflineStore(), eligible_pairs,
                                 ranked_pairs, task_class)
    except Exception:
        ordered = list(ranked_pairs)
    ordered = [p for p in ordered if p in eligible_set]
    ordered += [p for p in eligible_pairs if p not in ordered]
    if not private and local_names:
        mine = [p for p in ordered if p[0] in local_names]
        rest = [p for p in ordered if p[0] not in local_names]
        ordered = mine + rest if local["policy"] == "prefer" else rest + mine
    by_pair = {(p, m): (lane, cap) for p, m, lane, cap in eligible}
    candidates = [{
        "rank": i + 1,
        "provider": p,
        "model": m,
        "lane": by_pair[(p, m)][0],
        "max_output_tokens": by_pair[(p, m)][1],
    } for i, (p, m) in enumerate(ordered)]

    # --- kill switch overrides the whole plan ---------------------------
    try:
        killed = kill_switch_on(safe_cfg)
    except Exception:
        killed = True
    if killed:
        for cand in candidates:
            exclude(cand["provider"], cand["model"], cand["lane"],
                    "kill_switch_active")
        candidates = []
        reasons.append("kill_switch_active")

    plan["candidates"] = candidates
    plan["excluded"] = excluded
    local_lane["candidates"] = sum(1 for c in candidates if c["lane"] == "local")
    if not candidates:
        plan["verdict"] = "blocked"
        reasons.append("no_eligible_candidates")
    elif private:
        plan["verdict"] = "local_only"
    else:
        plan["verdict"] = "cloud_or_local"
    plan["reasons"] = reasons
    return plan
