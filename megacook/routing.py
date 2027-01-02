from __future__ import annotations

import argparse
import json
import math
import sys

from .privacy import header_map, message_texts

TASK_CLASSES = (
    "code", "long_context", "reasoning", "chat",
    "drafting", "summarising", "extraction", "second_opinion", "review",
    "routing", "approval", "review_gate", "security", "feedback", "rating",
)

DECISION_CLASSES = frozenset({"routing", "approval", "review_gate", "security"})

CODE_HINTS = ("```", "def ", "class ", "function ", "import ", "SELECT ", "#include", "console.log")
REASON_HINTS = ("step by step", "reason carefully", "prove that", "chain of thought")
DRAFT_HINTS = ("draft ", "write a ", "compose ")
SUMMARY_HINTS = ("summarise", "summarize", "tl;dr", "in brief")
EXTRACT_HINTS = ("extract ", "list the fields", "pull out")
SECOND_HINTS = ("second opinion", "double-check", "sanity check")


def classify_task(body, headers, cfg) -> str:
    hint = task_hint(body, headers)
    if hint in TASK_CLASSES:
        return hint
    data = body if isinstance(body, dict) else {}
    text = "\n".join(message_texts(data.get("messages")))
    lowered = text.lower()
    routing = cfg.get("routing") or {}
    long_chars = int(routing.get("long_context_chars", 12000))
    if len(text) >= long_chars:
        return "long_context"
    if data.get("reasoning_effort") or any(h in lowered for h in REASON_HINTS):
        return "reasoning"
    if data.get("tools") or any(h.lower() in lowered for h in CODE_HINTS):
        return "code"
    if any(h in lowered for h in SECOND_HINTS):
        return "second_opinion"
    if any(h in lowered for h in EXTRACT_HINTS):
        return "extraction"
    if any(h in lowered for h in SUMMARY_HINTS):
        return "summarising"
    if any(h in lowered for h in DRAFT_HINTS):
        return "drafting"
    return "chat"


def task_hint(body, headers) -> str:
    h = header_map(headers)
    value = h.get("x-megacook-task")
    if isinstance(value, str) and value.strip():
        return value.strip().lower().replace("-", "_")
    meta = body.get("metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        task = meta.get("task") or meta.get("megacook_task")
        if isinstance(task, str) and task.strip():
            return task.strip().lower().replace("-", "_")
    return ""


def provider_allows(cfg, provider, task) -> bool:
    p = cfg["providers"].get(provider) or {}
    allowed = p.get("allowed_classes")
    if not allowed:
        return True
    return task in allowed


def _prefer_list(cfg, task):
    return ((cfg.get("routing") or {}).get("prefer") or {}).get(task) or []


def _base_order(cfg, models, ranked, task, routing_enabled=True):
    """Pre-adaptive candidate order plus why everything else is absent.

    This is the single construction ``order_for_task`` and
    ``explain_routing`` share, so the explained order cannot drift from the
    routed order. With routing disabled it mirrors the router's auto path:
    ranked order only (preference ignored), still filtered by allowed
    classes. Returns (ordered, excluded, ignored_preferences, positions)
    where positions maps each selected pair to its source facts.
    """
    models, ranked = list(models), list(ranked)
    prefer = _prefer_list(cfg, task)
    by_key = {f"{p}/{m}": (p, m) for p, m in models}
    ranked_position = {}
    for index, pair in enumerate(ranked):
        ranked_position.setdefault(pair, index + 1)
    ordered, seen, positions = [], set(), {}
    ignored = []
    if routing_enabled:
        prefer_seen = set()
        for index, key in enumerate(prefer):
            if key in prefer_seen:
                ignored.append({"model": key, "reasons": ["duplicate_preference"]})
                continue
            prefer_seen.add(key)
            pair = by_key.get(key)
            if not pair:
                provider, _, mid = key.partition("/") if isinstance(key, str) else ("", "", "")
                known = _model_declaration(cfg, provider, mid)[0] is not None
                ignored.append({"model": key, "reasons": [
                    "not_in_candidate_set" if known else "unknown_model"]})
            elif not provider_allows(cfg, pair[0], task):
                ignored.append({"model": key,
                                "reasons": ["provider_not_allowed_for_task"]})
            elif pair not in seen:
                ordered.append(pair)
                seen.add(pair)
                positions[pair] = {"source": "prefer",
                                   "prefer_position": index + 1}
    else:
        ignored = [{"model": key, "reasons": ["routing_disabled"]}
                   for key in dict.fromkeys(prefer)]
    for pair in ranked:
        if pair not in seen and provider_allows(cfg, pair[0], task):
            ordered.append(pair)
            seen.add(pair)
            positions.setdefault(pair, {"source": "ranked",
                                        "prefer_position": None})
    for pair in ordered:
        positions[pair]["ranked_position"] = ranked_position.get(pair)
        positions[pair].setdefault("prefer_position", None)
    excluded = []
    counted = set()
    for pair in ranked:
        if pair in counted:
            excluded.append({"model": f"{pair[0]}/{pair[1]}",
                             "provider": pair[0], "id": pair[1],
                             "reasons": ["duplicate_candidate"]})
            continue
        counted.add(pair)
        if pair not in seen:
            excluded.append({"model": f"{pair[0]}/{pair[1]}",
                             "provider": pair[0], "id": pair[1],
                             "reasons": ["provider_not_allowed_for_task"]})
    for pair in models:
        if pair in seen or pair in counted:
            continue
        counted.add(pair)
        if not provider_allows(cfg, pair[0], task):
            reason = "provider_not_allowed_for_task"
        elif routing_enabled:
            reason = "not_ranked_and_not_preferred"
        else:
            reason = "not_in_ranked_set"
        excluded.append({"model": f"{pair[0]}/{pair[1]}",
                         "provider": pair[0], "id": pair[1],
                         "reasons": [reason]})
    return ordered, excluded, ignored, positions


def order_for_task(cfg, store, models, ranked, task):
    """Prefer configured models for the class, then the remaining ranked free models."""
    ordered, _, _, _ = _base_order(cfg, models, ranked, task)
    return adaptive_order(cfg, store, ordered)


def _adaptive_inputs(cfg, store, ordered):
    """(adaptive_enabled, health, low_quota_keys, low_quota_failed).

    The exact inputs ``adaptive_order`` reorders on, shared with
    ``explain_routing``. Provider rate-limit header feedback (issue #246):
    a model whose fresh headers say nearly exhausted moves later for auto,
    before a 429. Demote-only, never removed;
    priority.low_quota_fraction = 0 disables. Independent of [adaptive]
    enabled: it has its own opt-out.
    """
    adaptive = (cfg.get("adaptive") or {}).get("enabled", True)
    health = store.provider_health([p for p, _ in ordered]) if adaptive else {}
    low, failed = set(), False
    if hasattr(store, "low_quota_models"):
        try:
            low = store.low_quota_models(ordered)
        except Exception:  # ordering hint only; never fail routing on it
            low, failed = set(), True
    return adaptive, health, low, failed


def _adaptive_key(store, health, low):
    def key(pair):
        provider, mid = pair
        demoted = 1 if (health.get(provider) or {}).get("demoted") else 0
        available = 0 if store.status(provider, mid)["available"] else 1
        nearly_out = 1 if f"{provider}/{mid}" in low else 0
        return (available, demoted, nearly_out)

    return key


def adaptive_order(cfg, store, ordered):
    """Move providers with recent 429s or slow responses behind healthy ones.

    `ordered` is the task-preference / model-ranking list. The reorder is stable:
    among healthy providers the configured preference and the model ranking still
    decide everything. Availability stays a primary key, so failover still starts
    with models the store knows it can call right now, and a demoted provider is
    only delayed — never removed — so it still serves when nothing healthy can.
    """
    if not ordered:
        return list(ordered)
    adaptive, health, low, _ = _adaptive_inputs(cfg, store, ordered)
    if not adaptive and not low:
        return list(ordered)
    return sorted(ordered, key=_adaptive_key(store, health, low))


# -- routing explain -------------------------------------------------------
#
# Routing decisions were opaque: order_for_task silently dropped models a
# provider does not allow for the task class, ignored unknown preferences,
# and adaptive_order demoted providers for health / availability / low
# quota with no record of why. `megacook rank --task` explains quality
# scores only. explain_routing reports the full decision for one task
# class and candidate set: the exact order routing would use, per-candidate
# reasons, and what was excluded or ignored and why. It is a pure read of
# cfg + the store's existing health/status/low-quota inputs (plus optional
# caller-supplied quality rows): no provider calls, no quota spent, and
# output is whitelisted field by field so config secrets (keys, base URLs,
# arbitrary strings) can never leak into a report.

_HEALTH_REASONS = ("rate_limits", "slow")
_HEALTH_NUMBERS = ("score", "success_rate", "rate_limit_rate",
                   "mean_latency_seconds", "recent_attempts")
_QUALITY_NUMBERS = ("quality", "combined", "base_score", "health_score",
                    "effective_samples")
_QUALITY_COUNTS = ("samples", "catastrophic")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return round(value, 6) if math.isfinite(value) else None


def _allowed_classes(cfg, provider):
    allowed = (cfg.get("providers") or {}).get(provider, {})
    allowed = allowed.get("allowed_classes") if isinstance(allowed, dict) else None
    if not allowed:
        return None  # unrestricted, matching provider_allows
    return [c for c in dict.fromkeys(allowed) if c in TASK_CLASSES]


def _model_declaration(cfg, provider, mid):
    """Declared-free / enabled facts from config, or Nones when unknown.

    This is the config declaration only: the hard free allowlist and
    credential gates live in the router (``Router.models``), which is what
    normally supplies the candidate set. Explain never admits a model; it
    flags a candidate that is not declared free so the anomaly is visible.
    """
    spec = (cfg.get("providers") or {}).get(provider)
    if not isinstance(spec, dict):
        return None, None, None, "free_status_unknown"
    provider_enabled = spec.get("enabled", True) is not False
    model = next((m for m in spec.get("models") or []
                  if isinstance(m, dict) and m.get("id") == mid), None)
    if model is None:
        return None, provider_enabled, None, "free_status_unknown"
    model_enabled = model.get("enabled", True) is not False
    if model.get("paid") is True:
        return False, provider_enabled, model_enabled, "declared_paid"
    if model.get("free") is True:
        return True, provider_enabled, model_enabled, "declared_free"
    return False, provider_enabled, model_enabled, "not_declared_free"


def _health_row(raw):
    if not isinstance(raw, dict):
        return None
    row = {"demoted": bool(raw.get("demoted")),
           "reasons": [r for r in raw.get("reasons") or []
                       if r in _HEALTH_REASONS]}
    for field in _HEALTH_NUMBERS:
        value = _number(raw.get(field))
        if value is not None:
            row[field] = value
    streak = raw.get("rate_limit_streak")
    if isinstance(streak, int) and not isinstance(streak, bool):
        row["rate_limit_streak"] = streak
    return row


def _quality_row(raw):
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = _number(raw)
        return {"quality": value} if value is not None else None
    if not isinstance(raw, dict):
        return None
    row = {}
    for field in _QUALITY_NUMBERS:
        value = _number(raw.get(field))
        if value is not None:
            row[field] = value
    for field in _QUALITY_COUNTS:
        value = raw.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            row[field] = value
    if isinstance(raw.get("sufficient"), bool):
        row["sufficient"] = raw["sufficient"]
    return row or None


def explain_routing(cfg, store, models, ranked, task, *, quality=None):
    """Explain the routing order for ``task`` over a candidate set.

    ``models`` / ``ranked`` are the (provider, model) lists routing itself
    takes (configured candidates and their measured ranking); ``store`` may
    be None for an offline config-only explanation (health, availability
    and low-quota then report as unknown and no adaptive reorder is
    applied). ``quality`` optionally maps "provider/model" to a quality
    row or score (as ``quality.explain_order`` produces); it is shown, not
    applied — quality reordering is the router's separate opt-in step.

    The candidate order is exactly ``order_for_task``'s when routing is
    enabled, and the router's routing-disabled order (ranked, allowed
    classes still filtered, adaptive still applied) when it is not.
    Deterministic for identical inputs; inputs are not mutated.
    """
    models, ranked = list(models), list(ranked)
    routing_enabled = (cfg.get("routing") or {}).get("enabled", True) is not False
    base, excluded, ignored, positions = _base_order(
        cfg, models, ranked, task, routing_enabled=routing_enabled)
    adaptive_enabled = (cfg.get("adaptive") or {}).get("enabled", True)
    notes = ["free_is_config_declaration_only"]
    if not routing_enabled:
        notes.append("routing_disabled_preference_ignored")
    if quality is not None:
        notes.append("quality_shown_not_applied_by_routing")
    health, low, tier_keys = {}, set(), {}
    consulted_health = consulted_status = False
    if store is None:
        notes.append("no_store_health_unknown_adaptive_not_applied")
        ordered = list(base)
    elif not base:
        ordered = []
    else:
        adaptive, health, low, low_failed = _adaptive_inputs(cfg, store, base)
        if low_failed:
            notes.append("low_quota_unavailable")
        consulted_health = bool(adaptive)
        consulted_status = bool(adaptive or low)
        if consulted_status:
            # Compute each tier key once: the reported tier is then exactly
            # the key the sort used, with no second status read.
            key_fn = _adaptive_key(store, health, low)
            tier_keys = {pair: key_fn(pair) for pair in base}
            ordered = sorted(base, key=tier_keys.__getitem__)
        else:
            ordered = list(base)
    base_position = {pair: i + 1 for i, pair in enumerate(base)}
    candidates = []
    for rank, (provider, mid) in enumerate(ordered, 1):
        key = f"{provider}/{mid}"
        pos = positions[(provider, mid)]
        free, provider_enabled, model_enabled, free_reason = \
            _model_declaration(cfg, provider, mid)
        reasons = ["preferred_for_task" if pos["source"] == "prefer"
                   else "ranked_candidate", free_reason]
        if provider_enabled is False:
            reasons.append("provider_disabled_in_config")
        if model_enabled is False:
            reasons.append("model_disabled_in_config")
        health_row = _health_row(health.get(provider)) if consulted_health else None
        demoted = available = low_quota = None
        if consulted_health:
            demoted = bool((health.get(provider) or {}).get("demoted"))
            reasons.append("provider_demoted" if demoted else "provider_healthy")
        if store is not None and base:
            low_quota = key in low
            if low_quota:
                reasons.append("low_quota_demoted")
        if consulted_status:
            available = tier_keys[(provider, mid)][0] == 0
            reasons.append("available" if available else "unavailable")
        if not consulted_health:
            reasons.append("health_not_consulted")
        quality_row = _quality_row((quality or {}).get(key)) \
            if quality is not None else None
        if quality_row is not None:
            if quality_row.get("sufficient") is True:
                reasons.append("quality_sufficient")
            elif quality_row.get("sufficient") is False:
                reasons.append("quality_insufficient_samples")
            else:
                reasons.append("quality_supplied")
        candidates.append({
            "rank": rank, "model": key, "provider": provider, "id": mid,
            "source": pos["source"], "preferred": pos["source"] == "prefer",
            "prefer_position": pos["prefer_position"],
            "ranked_position": pos["ranked_position"],
            "base_position": base_position[(provider, mid)],
            "moved_by_adaptive": rank - base_position[(provider, mid)],
            "allowed_classes": _allowed_classes(cfg, provider),
            "free": free, "provider_enabled": provider_enabled,
            "model_enabled": model_enabled,
            "tier": {"available": available, "demoted": demoted,
                     "low_quota": low_quota},
            "available": available, "demoted": demoted,
            "low_quota": low_quota, "health": health_row,
            "quality": quality_row, "reasons": reasons,
        })
    for row in excluded:
        row["allowed_classes"] = _allowed_classes(cfg, row["provider"])
        free, _, _, free_reason = _model_declaration(
            cfg, row["provider"], row["id"])
        row["free"] = free
        if free_reason not in row["reasons"]:
            row["reasons"] = row["reasons"] + [free_reason]
    return {
        "task": task,
        "routing_enabled": routing_enabled,
        "adaptive_enabled": bool(adaptive_enabled),
        "quality_applied": False,
        "candidates": candidates,
        "excluded": excluded,
        "ignored_preferences": ignored,
        "notes": notes,
    }


def format_explanation(report):
    """Human-readable rendering of an ``explain_routing`` report."""
    lines = [f"task: {report['task']}  "
             f"routing={'on' if report['routing_enabled'] else 'off'}  "
             f"adaptive={'on' if report['adaptive_enabled'] else 'off'}",
             "candidates:"]
    if not report["candidates"]:
        lines.append("  (none)")
    for row in report["candidates"]:
        tier = row["tier"]
        lines.append(
            f"  {row['rank']}. {row['model']}  "
            f"tier(available={tier['available']}, demoted={tier['demoted']}, "
            f"low_quota={tier['low_quota']})  free={row['free']}  "
            f"reasons: {', '.join(row['reasons'])}")
    if report["excluded"]:
        lines.append("excluded:")
        lines += [f"  {r['model']}  reasons: {', '.join(r['reasons'])}"
                  for r in report["excluded"]]
    if report["ignored_preferences"]:
        lines.append("ignored preferences:")
        lines += [f"  {r['model']}  reasons: {', '.join(r['reasons'])}"
                  for r in report["ignored_preferences"]]
    if report["notes"]:
        lines.append("notes: " + ", ".join(report["notes"]))
    return "\n".join(lines) + "\n"


class _SnapshotStore:
    """Store stand-in fed from a JSON snapshot (offline CLI inputs)."""

    def __init__(self, health, available, low):
        self._health, self._available, self._low = health, available, set(low)

    def provider_health(self, providers):
        return {p: self._health[p] for p in providers if p in self._health}

    def status(self, provider, mid):
        return {"available": self._available.get(f"{provider}/{mid}", True)}

    def low_quota_models(self, models):
        return set(self._low)


def _parse_pair(text):
    provider, sep, mid = (text or "").partition("/")
    if not sep or not provider or not mid or any(c.isspace() for c in text):
        return None
    return provider, mid


def _config_candidates(cfg):
    """Enabled declared candidates in config order (credentials unchecked)."""
    out = []
    for name, spec in (cfg.get("providers") or {}).items():
        if not isinstance(spec, dict) or spec.get("enabled", True) is False:
            continue
        for model in spec.get("models") or []:
            if (isinstance(model, dict) and model.get("id")
                    and model.get("enabled", True) is not False
                    and model.get("paid") is not True):
                out.append((name, model["id"]))
    return out


def main(argv=None):
    """``python -m megacook.routing explain --task code [--json]``.

    Offline: reads config / candidate flags / an optional inputs snapshot,
    never calls a provider and never opens the quota store, so health is
    unknown unless ``--inputs-json`` supplies it.
    """
    parser = argparse.ArgumentParser(
        prog="python -m megacook.routing",
        description="Explain megacook routing decisions without calling providers")
    sub = parser.add_subparsers(dest="command", required=True)
    explain = sub.add_parser("explain", help="ordered candidates with reasons")
    explain.add_argument("--task", required=True,
                         help="task class, e.g. code, chat, reasoning")
    explain.add_argument("--config", help="config file (default: none; "
                                          "candidates come from --candidate)")
    explain.add_argument("--candidate", action="append", default=[],
                         help="provider/model candidate (repeatable)")
    explain.add_argument("--ranked", action="append", default=[],
                         help="provider/model in measured ranking order "
                              "(repeatable; default: candidate order)")
    explain.add_argument("--prefer", action="append", default=[],
                         help="provider/model task preference, best first "
                              "(repeatable; overrides config preference)")
    explain.add_argument("--inputs-json",
                         help="JSON snapshot: {health, available, low_quota, quality}")
    explain.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    task = args.task.strip().lower().replace("-", "_")
    if task not in TASK_CLASSES:
        print(f"megacook routing: invalid task class {args.task!r} "
              f"(known: {', '.join(TASK_CLASSES)})", file=sys.stderr)
        return 2
    cfg = {"providers": {}, "routing": {"enabled": True, "prefer": {}},
           "adaptive": {"enabled": True}}
    from_config = False
    if args.config:
        from .config import load
        try:
            cfg = load(args.config)
        except Exception as exc:  # ConfigError, OSError, TOML errors
            print(f"megacook routing: cannot load config: {exc}", file=sys.stderr)
            return 2
        from_config = True
    parsed = {}
    for flag, values in (("--candidate", args.candidate),
                         ("--ranked", args.ranked)):
        pairs = [_parse_pair(v) for v in values]
        if any(pair is None for pair in pairs):
            bad = values[pairs.index(None)]
            print(f"megacook routing: invalid {flag} {bad!r} "
                  "(want provider/model)", file=sys.stderr)
            return 2
        parsed[flag] = pairs
    candidates = parsed["--candidate"] or (
        _config_candidates(cfg) if from_config else [])
    if not candidates:
        print("megacook routing: no candidates: pass --candidate "
              "provider/model or a --config with enabled models",
              file=sys.stderr)
        return 2
    for provider, _ in candidates + parsed["--ranked"]:
        cfg.setdefault("providers", {}).setdefault(provider, {})
    if args.prefer:
        if any(_parse_pair(v) is None for v in args.prefer):
            print("megacook routing: invalid --prefer (want provider/model)",
                  file=sys.stderr)
            return 2
        routing = cfg.setdefault("routing", {})
        routing.setdefault("prefer", {})[task] = list(args.prefer)
    store, quality = None, None
    if args.inputs_json:
        try:
            with open(args.inputs_json, encoding="utf-8") as handle:
                inputs = json.load(handle)
            if not isinstance(inputs, dict):
                raise ValueError("inputs must be a JSON object")
        except (OSError, ValueError) as exc:
            print(f"megacook routing: cannot read inputs: {exc}", file=sys.stderr)
            return 2
        health = inputs.get("health") or {}
        available = inputs.get("available") or {}
        low = inputs.get("low_quota") or []
        if not (isinstance(health, dict) and isinstance(available, dict)
                and isinstance(low, list)):
            print("megacook routing: inputs health/available must be objects "
                  "and low_quota a list", file=sys.stderr)
            return 2
        quality = inputs.get("quality")
        if quality is not None and not isinstance(quality, dict):
            print("megacook routing: inputs quality must be an object",
                  file=sys.stderr)
            return 2
        store = _SnapshotStore(health, available, low)
    report = explain_routing(cfg, store, candidates,
                             parsed["--ranked"] or candidates, task,
                             quality=quality)
    if from_config and not args.candidate:
        report["notes"].append("candidates_from_config_credentials_not_checked")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_explanation(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
