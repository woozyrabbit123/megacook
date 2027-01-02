"""Offline dispatch planner: privacy + context + routing + £0 wall in one verdict.

Composes existing main APIs (privacy.local_only_private/content_private,
context.estimate_request_tokens, routing.classify_task/provider_allows,
config.check_free, local_models.local_providers) into a single dry-run plan:
which free model would take this request, which candidates are excluded and
why, and the next action. Sends nothing; prompt text is never echoed
(size/hash only); malformed input fails closed as blocked.
"""
from __future__ import annotations

import hashlib
import json
import math

from .config import ConfigError, check_free
from .context import estimate_request_tokens
from .local_models import local_providers
from .privacy import content_private, kill_switch_on, local_only_private, message_texts
from .routing import classify_task, provider_allows

MAX_CANDIDATES = 200


def _body_text(body) -> str:
    if not isinstance(body, dict):
        return ""
    return "\n".join(message_texts(body.get("messages")))


def dispatch_plan(cfg, body, headers=None) -> dict:
    """Plan one dispatch offline. Never raises; blocked on malformed input."""
    text = _body_text(body)
    plan = {
        "verdict": "blocked",
        "task": "chat",
        "local_only": False,
        "private": False,
        "prompt_bytes": len(text.encode("utf-8", "replace")),
        "prompt_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
        "estimated_tokens": 0,
        "candidates": [],
        "chosen": None,
        "next_action": "fix_config",
    }
    if not isinstance(cfg, dict) or not isinstance(body, dict):
        plan["next_action"] = "fix_request"
        return plan
    try:
        plan["task"] = classify_task(body, headers or {}, cfg)
        plan["estimated_tokens"] = int(estimate_request_tokens(body))
        plan["local_only"] = bool(local_only_private(body, cfg))
        plan["private"] = bool(plan["local_only"] or content_private(body, cfg))
        if kill_switch_on(cfg):
            plan["next_action"] = "kill_switch_on_wait"
            return plan
        private_providers = set((cfg.get("security") or {}).get("private_providers") or [])
        local = set(local_providers(cfg))
        providers = cfg.get("providers") or {}
        if not isinstance(providers, dict):
            return plan
        for name in sorted(providers):
            spec = providers[name]
            if not isinstance(spec, dict):
                continue
            for model in (spec.get("models") or [])[:MAX_CANDIDATES]:
                if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                    continue
                reasons = []
                if not spec.get("enabled", True):
                    reasons.append("disabled")
                free = True
                try:
                    check_free(name, model)
                except (ConfigError, ValueError, TypeError):
                    free = False
                    reasons.append("not_free")
                if plan["private"] and name not in private_providers and name not in local:
                    reasons.append("private_provider_required")
                if not provider_allows(cfg, name, plan["task"]):
                    reasons.append("task_class_not_allowed")
                limit = model.get("context_tokens") or model.get("max_context_tokens")
                if isinstance(limit, (int, float)) and math.isfinite(limit) and limit > 0:
                    if plan["estimated_tokens"] > limit:
                        reasons.append("context_too_small")
                plan["candidates"].append({
                    "provider": name,
                    "model": model["id"],
                    "free": free,
                    "local": name in local,
                    "eligible": not reasons,
                    "reasons": reasons,
                })
                if len(plan["candidates"]) >= MAX_CANDIDATES:
                    break
            if len(plan["candidates"]) >= MAX_CANDIDATES:
                break
    except Exception:
        plan["candidates"] = []
        plan["next_action"] = "fix_config"
        return plan
    eligible = [c for c in plan["candidates"] if c["eligible"]]
    # Prefer local for private work, then config order (sorted, deterministic).
    eligible.sort(key=lambda c: (not c["local"],) if plan["private"] else (False,))
    if eligible:
        chosen = eligible[0]
        plan["chosen"] = f"{chosen['provider']}/{chosen['model']}"
        plan["verdict"] = "ready"
        plan["next_action"] = "dispatch"
    elif plan["private"]:
        plan["next_action"] = "configure_private_provider"
    else:
        plan["next_action"] = "enable_free_provider"
    return plan


def main(argv=None) -> int:  # pragma: no cover - thin CLI shell
    import argparse
    import sys

    from .config import load

    ap = argparse.ArgumentParser(prog="python3 -m megacook.dispatch_plan")
    ap.add_argument("--config", default=None)
    ap.add_argument("text", nargs="?", default="")
    args = ap.parse_args(argv)
    body = {"messages": [{"role": "user", "content": args.text}]}
    plan = dispatch_plan(load(args.config), body)
    print(json.dumps(plan, indent=1, sort_keys=True))
    return 0 if plan["verdict"] == "ready" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
