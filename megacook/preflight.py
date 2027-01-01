"""Offline end-to-end request preflight: one verdict, nothing sent.

``preflight_request`` wires the existing main-branch APIs together so a
caller can ask, before anything leaves the machine, what the router would
make of a chat request:

- privacy: ``local_only_private`` on the raw request, then the same
  mask-then-classify order the router uses (``redact_messages`` /
  ``redact_tools`` / ``redact_value`` with ``load_denylist`` +
  ``redaction_patterns``, then ``classify_trust`` on the masked copy), plus
  the kill switch;
- size: ``estimate_request_tokens`` against a declared context window,
  with ``compact_messages`` asked whether history compaction could make
  an over-long request fit (and how much it would drop);
- capabilities: ``required_capabilities`` from the request, checked with
  ``model_lacks`` / ``declared_capabilities`` against an optional model
  spec;
- routing: ``classify_task`` for the task class.

The verdict is a plain JSON-serialisable dict of booleans, counts and
stable codes.  It never echoes request text, header values, denylist
terms or exception messages, so it is safe to log or show to a user even
for a private request.  It performs no network or provider work and does
not mutate the caller's body.

Fail-closed throughout: a malformed body, an unreadable denylist, a
masker/classifier error, an invalid token count or an oversized scan all
produce blockers and a private verdict rather than a clean bill of
health.  Preflight is advisory only — it never weakens or replaces the
router's kill switch, spend wall, sendguard, leases or yes-gate, which
still run on the real send path.
"""
from __future__ import annotations

import json
import math

from .context import (
    MAX_TOKEN_COUNT,
    compact_messages,
    estimate_message_tokens,
    estimate_request_tokens,
)
from .privacy import (
    classify_trust,
    kill_switch_on,
    load_denylist,
    local_only_private,
    non_text_content_private,
    outbound_texts,
    redact_messages,
    redact_tools,
    redact_value,
    redaction_patterns,
)
from .routing import classify_task
from .structured import declared_capabilities, model_lacks, required_capabilities

__all__ = ["preflight_request", "MAX_SCAN_CHARS", "DEFAULT_RESERVED_OUTPUT"]

# Above this many outbound characters the regex privacy scans are skipped
# and the request is reported private + blocked instead: preflight must
# stay cheap and must never wave through what it did not scan.
MAX_SCAN_CHARS = 2_000_000

# Mirrors the router's default output reserve when a model spec declares
# no max_output_tokens and the request asks for none.
DEFAULT_RESERVED_OUTPUT = 2048


def _json_serialisable(body) -> bool:
    try:
        json.dumps(body, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _token_count_or_none(value):
    """Positive int token count clamped to MAX_TOKEN_COUNT, else None.

    Same rule as the router's helper of the same name: bool is not a
    count, and a huge int is clamped rather than trusted unbounded.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return min(value, MAX_TOKEN_COUNT)


def _reserved_output(body, model_spec, explicit, blockers):
    """Output tokens to reserve, mirroring the router's calculation.

    An explicit ``reserved_output`` argument wins and is validated like
    ``context.estimate_request_tokens`` validates it (finite, non-bool,
    non-negative, capped); an invalid explicit value is a blocker and
    yields ``None`` (unknown) rather than a silent guess.  Otherwise the
    reserve is the model cap (default 2048) tightened by any requested
    ``max_tokens`` / ``max_completion_tokens`` and raised to any declared
    ``min_output_tokens`` floor, exactly as the router computes it.
    """
    if explicit is not None:
        if (isinstance(explicit, bool)
                or not isinstance(explicit, (int, float))
                or (isinstance(explicit, float) and not math.isfinite(explicit))
                or explicit < 0 or explicit > MAX_TOKEN_COUNT):
            blockers.append("invalid_reserved_output")
            return None
        return int(explicit)
    spec = model_spec if isinstance(model_spec, dict) else {}
    cap = _token_count_or_none(spec.get("max_output_tokens")) or DEFAULT_RESERVED_OUTPUT
    requested = [n for k in ("max_tokens", "max_completion_tokens")
                 if (n := _token_count_or_none(body.get(k))) is not None]
    output = min([cap] + requested)
    floor = _token_count_or_none(spec.get("min_output_tokens"))
    if floor is not None:
        output = max(output, min(floor, cap))
    return output


def _context_window(model_spec, explicit, blockers):
    """Effective context window in tokens, or None when undeclared.

    An explicit argument must be a positive int (clamped like the
    router); anything else is a blocker.  A model spec's
    ``context_tokens`` follows the router: an unusable declaration is
    simply undeclared, not an error.
    """
    if explicit is not None:
        window = _token_count_or_none(explicit)
        if window is None:
            blockers.append("invalid_context_tokens")
        return window
    if isinstance(model_spec, dict):
        return _token_count_or_none(model_spec.get("context_tokens"))
    return None


def preflight_request(body, headers=None, cfg=None, *, model_spec=None,
                      context_tokens=None, reserved_output=None) -> dict:
    """Return the offline preflight verdict for one chat request.

    ``body`` is the request dict, ``headers`` an optional mapping,
    ``cfg`` the loaded config dict (``None`` = judge with defaults and
    report provider availability as unknown), ``model_spec`` an optional
    candidate model's spec dict (for ``context_tokens``,
    ``max_output_tokens`` / ``min_output_tokens`` and ``capabilities``),
    and ``context_tokens`` / ``reserved_output`` explicit overrides.

    Keys: ``ok`` (ready to send as-is: no blockers and known to fit),
    ``trust`` / ``private`` / ``local_only`` / ``redaction_needed``,
    ``task_class``, ``required_capabilities`` (sorted list),
    ``model_lacks_capabilities`` (None when no spec was given),
    ``estimated_tokens`` / ``reserved_output_tokens`` / ``total_tokens``,
    ``context_tokens``, ``fits`` (None when the window is unknown),
    ``compaction`` (``needed`` / ``possible`` / ``removed_turns`` /
    ``removed_messages``), ``message_count`` / ``tool_count``,
    ``blockers`` and ``warnings`` (stable codes, never request text),
    and ``next_action``.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    cfg_supplied = cfg is not None
    # A malformed config cannot be trusted to carry the denylist or
    # private markers, so privacy fails closed instead of judging the
    # request against empty defaults.
    force_private = False
    if not isinstance(cfg, dict):
        if cfg_supplied:
            blockers.append("malformed_config")
            force_private = True
        cfg = {}

    verdict = {
        "ok": False,
        "trust": "private",
        "private": True,
        "local_only": True,
        "redaction_needed": False,
        "task_class": "chat",
        "required_capabilities": [],
        "model_lacks_capabilities": None,
        "estimated_tokens": None,
        "reserved_output_tokens": None,
        "total_tokens": None,
        "context_tokens": None,
        "fits": None,
        "compaction": {"needed": False, "possible": None,
                       "removed_turns": None, "removed_messages": None},
        "message_count": 0,
        "tool_count": 0,
        "blockers": blockers,
        "warnings": warnings,
        "next_action": "fix_request",
    }

    if not isinstance(body, dict):
        blockers.append("malformed_body")
        return verdict
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        blockers.append("messages_missing_or_empty")
    else:
        verdict["message_count"] = len(messages)
    tools = body.get("tools")
    if isinstance(tools, list):
        verdict["tool_count"] = len(tools)
    elif tools is not None:
        blockers.append("malformed_tools")

    # --- kill switch (reported, never weakened) -------------------------
    try:
        if kill_switch_on(cfg):
            blockers.append("kill_switch_active")
    except Exception:
        blockers.append("kill_switch_unreadable")

    # --- privacy: local-only on raw, then mask-then-classify ------------
    try:
        scan_chars = sum(len(t) for t in outbound_texts(body))
    except Exception:
        scan_chars = MAX_SCAN_CHARS + 1
    if scan_chars > MAX_SCAN_CHARS:
        # Too big to scan cheaply: fail closed, do not guess public.
        blockers.append("request_too_large_to_scan")
    elif not _json_serialisable(body):
        # Cycles, bytes, sets, absurd nesting: not a JSON request body,
        # and the text scans cannot see inside it reliably.
        blockers.append("body_not_json_serialisable")
    else:
        try:
            verdict["local_only"] = bool(local_only_private(body, cfg))
            if non_text_content_private(body):
                warnings.append("non_text_content_local_only")
            try:
                terms = load_denylist(cfg)
                denylist_unreadable = False
            except (FileNotFoundError, OSError):
                terms = []
                denylist_unreadable = True
            if denylist_unreadable:
                blockers.append("denylist_unreadable")
            patterns = redaction_patterns(
                (cfg.get("security") or {}).get("private_patterns")
                if isinstance(cfg.get("security"), dict) else None)
            masked = dict(body)
            if isinstance(messages, list):
                masked["messages"] = redact_messages(messages, terms, patterns)
            if masked.get("tools"):
                masked["tools"] = redact_tools(masked["tools"], terms, patterns)
            for field in ("stop", "response_format", "tool_choice"):
                if masked.get(field) is not None:
                    masked[field] = redact_value(masked[field], terms, patterns)
            verdict["redaction_needed"] = (
                outbound_texts(masked) != outbound_texts(body))
            trust = classify_trust(masked, headers, cfg)
            if verdict["local_only"] or denylist_unreadable or force_private:
                trust = "private"
            verdict["trust"] = trust
            verdict["private"] = trust == "private"
        except Exception:
            # A masker/classifier that fails must refuse, never wave
            # through; the exception text is never echoed.
            blockers.append("privacy_check_failed")
            verdict["trust"] = "private"
            verdict["private"] = True
            verdict["local_only"] = True
    if verdict["redaction_needed"]:
        warnings.append("redaction_will_apply")
    if verdict["private"]:
        if cfg_supplied:
            security = cfg.get("security")
            providers = (security.get("private_providers")
                         if isinstance(security, dict) else None)
            if not (isinstance(providers, list) and providers):
                blockers.append("private_no_allowlisted_provider")
        else:
            warnings.append("private_provider_unknown")

    # --- task class ------------------------------------------------------
    try:
        verdict["task_class"] = classify_task(body, headers, cfg)
    except Exception:
        blockers.append("task_classification_failed")

    # --- capabilities ----------------------------------------------------
    try:
        required = required_capabilities(body)
    except Exception:
        required = set()
        blockers.append("capability_check_failed")
    verdict["required_capabilities"] = sorted(required)
    if model_spec is not None:
        try:
            lacks = bool(model_lacks(model_spec, required))
        except Exception:
            lacks = True
            blockers.append("capability_check_failed")
        verdict["model_lacks_capabilities"] = lacks
        if lacks:
            blockers.append("model_lacks_required_capability")
        elif required and declared_capabilities(model_spec) is None:
            warnings.append("capabilities_undeclared")

    # --- size, fit, compaction -------------------------------------------
    reserved = _reserved_output(body, model_spec, reserved_output, blockers)
    verdict["reserved_output_tokens"] = reserved
    window = _context_window(model_spec, context_tokens, blockers)
    verdict["context_tokens"] = window
    try:
        estimated = estimate_request_tokens(body)
    except Exception:
        estimated = None
        blockers.append("token_estimate_failed")
    verdict["estimated_tokens"] = estimated
    if estimated is not None and reserved is not None:
        verdict["total_tokens"] = estimated + reserved
    if window is None:
        if "invalid_context_tokens" not in blockers:
            warnings.append("context_window_unknown")
    elif verdict["total_tokens"] is not None:
        verdict["fits"] = verdict["total_tokens"] <= window
        if not verdict["fits"]:
            verdict["compaction"]["needed"] = True
            possible = False
            if isinstance(messages, list) and messages:
                try:
                    overhead = estimated - sum(
                        estimate_message_tokens(m) for m in messages
                        if isinstance(m, dict))
                    result = compact_messages(
                        messages, budget_tokens=window,
                        reserved_output=reserved,
                        overhead_tokens=max(0, overhead))
                except Exception:
                    result = None
                if result is not None and result[1]:
                    possible = True
                    verdict["compaction"]["removed_turns"] = result[1]
                    verdict["compaction"]["removed_messages"] = result[2]
            verdict["compaction"]["possible"] = possible
            if possible:
                warnings.append("compaction_needed")
            else:
                blockers.append("context_overflow")

    # --- next action ------------------------------------------------------
    if "kill_switch_active" in blockers or "kill_switch_unreadable" in blockers:
        action = "refuse_kill_switch"
    elif any(b in blockers for b in (
            "malformed_body", "messages_missing_or_empty", "malformed_tools",
            "malformed_config", "invalid_context_tokens",
            "invalid_reserved_output", "request_too_large_to_scan",
            "body_not_json_serialisable")):
        action = "fix_request"
    elif "private_no_allowlisted_provider" in blockers:
        action = "refuse_no_private_provider"
    elif "model_lacks_required_capability" in blockers:
        action = "choose_capable_model"
    elif "context_overflow" in blockers:
        action = "shorten_or_larger_context_model"
    elif blockers:
        action = "refuse"
    elif verdict["compaction"]["needed"]:
        action = "compact_then_proceed"
    elif verdict["private"]:
        action = "proceed_private_lane"
    else:
        action = "proceed"
    verdict["next_action"] = action
    verdict["ok"] = not blockers and verdict["fits"] is not False
    return verdict
