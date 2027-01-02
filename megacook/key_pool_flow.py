"""Offline free-key pool balancing planner.

Composes the freekeys env-name inventory with caller-supplied quota
headroom and error state (plain dicts, e.g. shaped like the router/store
quota views) into an assignment plan: which key env-var NAME should take
what share of work, in what order, and when the pool will starve.

Names only, never values: entries are identified solely by a validated
env-var name and provider slug.  Any value-like field (``api_key``,
``value``, ``token``, ...) refuses the whole entry, unknown fields are
ignored rather than copied, and no unvalidated string is ever echoed --
so a secret planted anywhere in the input cannot appear in the output.
No network, no environment reads, no spending: this only plans.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time

from .freekeys import ENV_NAME_RE, MAX_ENV_NAME_LEN, PROVIDER_RE, guide

MAX_KEYS = 512
MAX_ROTATION_SLOTS = 1000
LOW_HEADROOM_FRACTION = 0.10
MAX_PROVIDER_LEN = 32  # longer slugs are value-like, never echoed

# Field names that would carry a secret value.  Presence of any of these
# with a non-empty value refuses the entry outright (fail closed).
_VALUE_FIELDS = frozenset({
    "value", "key", "api_key", "apikey", "api-key", "secret", "token",
    "access_token", "auth", "authorization", "password", "credential",
    "credentials", "env_value", "key_value", "private_key", "bearer",
    "secret_key", "client_secret",
})

# Normalised error states; anything unrecognised becomes "unknown" and the
# raw string is never echoed.
_STATE_ALIASES = {
    "ok": "ok", "healthy": "ok", "ready": "ok", "available": "ok", "": "ok",
    "degraded": "degraded", "slow": "degraded", "error": "degraded",
    "rate_limited": "cooldown", "rate-limited": "cooldown",
    "ratelimited": "cooldown", "cooldown": "cooldown", "429": "cooldown",
    "exhausted": "exhausted", "quota_exhausted": "exhausted",
    "quota-exhausted": "exhausted", "out_of_quota": "exhausted",
    "auth_error": "auth_error", "unauthorized": "auth_error",
    "invalid": "auth_error", "invalid_key": "auth_error",
    "disabled": "disabled", "revoked": "disabled",
    "unknown": "unknown",
}


def freekeys_inventory() -> list[dict]:
    """The freekeys guide as pool entries: provider + env-var name only."""
    return [{"env_name": item.env, "provider": item.provider}
            for item in guide()]


def _known_env_map() -> dict[str, str]:
    """Guide env name -> provider (numbered variants handled by caller)."""
    return {item.env: item.provider for item in guide()}


def _known_provider(env_name: str, known: dict[str, str]) -> str | None:
    if env_name in known:
        return known[env_name]
    base, _, suffix = env_name.rpartition("_")
    if suffix.isdigit() and base in known:  # e.g. GROQ_API_KEY_2
        return known[base]
    return None


def _num(value) -> float | None:
    """Finite non-negative number or None; bools/strings/NaN/inf rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) and out >= 0 else None


def _first(entry: dict, names: tuple[str, ...]):
    for name in names:
        if name in entry and entry[name] is not None:
            return entry[name]
    return None


def _clean_number(value: float | None):
    if value is None:
        return None
    return int(value) if float(value).is_integer() else round(value, 4)


def plan_key_pool(keys, *, now=None, demand=None, rotation_slots=20) -> dict:
    """Plan assignment order/shares/rotation for a pool of free keys.

    ``keys`` is an iterable of plain dicts with ``env_name`` (or ``env`` /
    ``name``), ``provider``, ``quota_remaining`` (aliases ``remaining`` /
    ``remaining_requests``), optional ``quota_limit``, ``headroom_fraction``,
    ``reset_at`` (epoch) or ``reset_in_seconds``, and ``error_state``
    (alias ``status`` / ``state``).  ``demand`` is an optional planned
    request count checked against known quota for starvation.
    """
    if isinstance(keys, (str, bytes, dict)) or keys is None:
        raise ValueError("keys must be an iterable of entry dicts")
    try:
        entries = list(keys)
    except TypeError:
        raise ValueError("keys must be an iterable of entry dicts") from None
    if now is None:
        now = time.time()
    if _num(now) is None:
        raise ValueError("now must be a finite epoch number")
    now = float(now)
    if (isinstance(rotation_slots, bool)
            or not isinstance(rotation_slots, int)
            or not 0 <= rotation_slots <= MAX_ROTATION_SLOTS):
        raise ValueError("rotation_slots must be an int within bounds")
    demand_num = _num(demand) if demand is not None else None

    known = _known_env_map()
    warnings: list[dict] = []

    def warn(code, env_name=None, provider=None):
        warnings.append({"code": code, "env_name": env_name,
                         "provider": provider})

    if demand is not None and demand_num is None:
        warn("invalid_demand_ignored")
    if len(entries) > MAX_KEYS:
        warn("pool_truncated")
        entries = entries[:MAX_KEYS]
    if not entries:
        warn("empty_pool")

    seen: set[str] = set()
    records: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            warn("invalid_entry")
            continue
        # Value-like field: refuse the entry, echo nothing from it.
        if any(entry.get(f) not in (None, "") for f in _VALUE_FIELDS
               if f in entry):
            env_raw = _first(entry, ("env_name", "env", "name"))
            safe_env = (env_raw if isinstance(env_raw, str)
                        and len(env_raw) <= MAX_ENV_NAME_LEN
                        and ENV_NAME_RE.fullmatch(env_raw) else None)
            warn("value_field_refused", safe_env)
            if safe_env:
                records.append(_record(safe_env, None, "excluded",
                                       ["value_field_refused"]))
                seen.add(safe_env)
            continue
        env_raw = _first(entry, ("env_name", "env", "name"))
        if (not isinstance(env_raw, str) or len(env_raw) > MAX_ENV_NAME_LEN
                or not ENV_NAME_RE.fullmatch(env_raw)):
            warn("invalid_env_name")  # never echo the offending string
            continue
        env_name = env_raw
        if env_name in seen:
            warn("duplicate_env_name", env_name)
            continue
        seen.add(env_name)

        guide_provider = _known_provider(env_name, known)
        provider_raw = entry.get("provider")
        if (isinstance(provider_raw, str) and len(provider_raw) <= MAX_PROVIDER_LEN
                and PROVIDER_RE.fullmatch(provider_raw)):
            provider = provider_raw
            if guide_provider and provider != guide_provider:
                warn("provider_env_mismatch", env_name, provider)
        elif provider_raw is None and guide_provider:
            provider = guide_provider
        else:
            provider = guide_provider or "unknown"
            warn("missing_or_invalid_provider", env_name, provider)

        state_raw = _first(entry, ("error_state", "status", "state"))
        state = (_STATE_ALIASES.get(state_raw.strip().lower(), "unknown")
                 if isinstance(state_raw, str) else
                 "ok" if state_raw is None else
                 "cooldown" if state_raw == 429 else "unknown")

        reset_at = _num(_first(entry, ("reset_at", "quota_reset_at",
                                        "next_reset", "next_daily_reset")))
        if reset_at is None:
            reset_in = _num(_first(entry, ("reset_in_seconds",
                                            "seconds_until_reset")))
            reset_at = now + reset_in if reset_in is not None else None
        reset_passed = reset_at is not None and reset_at <= now

        remaining_raw = _first(entry, ("quota_remaining", "remaining",
                                        "remaining_requests"))
        remaining = _num(remaining_raw)
        limit = _num(_first(entry, ("quota_limit", "limit", "limit_requests")))
        if limit == 0:
            limit = None
        fraction_raw = _first(entry, ("headroom_fraction", "remaining_fraction"))
        fraction = _num(fraction_raw)
        if fraction is not None and fraction > 1:
            fraction = None
        if remaining is None and fraction is not None and limit is not None:
            remaining = fraction * limit
        if ((remaining_raw is not None and _num(remaining_raw) is None)
                or (fraction_raw is not None and fraction is None
                    and remaining is None)):
            warn("invalid_quota_treated_unknown", env_name, provider)
        if remaining is not None and limit is not None and remaining > limit:
            warn("remaining_exceeds_limit", env_name, provider)
            remaining = limit  # bogus headroom must not inflate the share
        headroom = None
        if remaining is not None and limit is not None:
            headroom = min(1.0, remaining / limit)
        elif fraction is not None:
            headroom = fraction

        # A reset already in the past means the quota view is stale
        # (mirrors store.low_quota_models): exhausted/cooldown revives as
        # unknown-quota reserve rather than trusted or excluded forever.
        if reset_passed and state in ("exhausted", "cooldown"):
            state, remaining, headroom = "ok", None, None
        elif reset_passed and remaining == 0:
            remaining, headroom = None, None

        rec = _record(env_name, provider, "usable", [],
                      quota_remaining=remaining, quota_limit=limit,
                      headroom_fraction=headroom, error_state=state,
                      reset_at=reset_at, now=now,
                      known_env=guide_provider is not None)
        if state in ("auth_error", "disabled"):
            rec["status"], rec["reasons"] = "excluded", [state]
        elif state == "cooldown":
            rec["status"], rec["reasons"] = "excluded", ["cooldown"]
        elif state == "exhausted" or remaining == 0:
            rec["status"], rec["reasons"] = "excluded", ["exhausted"]
            rec["_exhausted"] = True
        elif remaining is None:
            rec["status"], rec["reasons"] = "reserve", ["unknown_quota"]
            warn("unknown_quota", env_name, provider)
        elif state in ("degraded", "unknown"):
            rec["reasons"] = [f"state_{state}"]
        records.append(rec)

    usable = [r for r in records if r["status"] == "usable"]
    reserve = [r for r in records if r["status"] == "reserve"]
    excluded = [r for r in records if r["status"] == "excluded"]

    def sort_key(rec):
        tier = 0 if rec["error_state"] == "ok" else 1
        reset = rec["reset_at"] if rec["reset_at"] is not None else math.inf
        return (tier, -(rec["quota_remaining"] or 0), reset,
                rec["provider"] or "", rec["env_name"])

    usable.sort(key=sort_key)
    reserve.sort(key=lambda r: (r["provider"] or "", r["env_name"]))
    excluded.sort(key=lambda r: r["env_name"])

    # Shares: proportional to known remaining; unknown-quota reserve gets
    # 0 while known keys exist, equal shares when nothing is known.
    total_remaining = sum(r["quota_remaining"] for r in usable)
    if usable and total_remaining > 0:
        for rec in usable:
            rec["share_pct"] = round(100.0 * rec["quota_remaining"]
                                     / total_remaining, 2)
        residual = round(100.0 - sum(r["share_pct"] for r in usable), 2)
        usable[0]["share_pct"] = round(usable[0]["share_pct"] + residual, 2)
    elif reserve:
        share = round(100.0 / len(reserve), 2)
        for rec in reserve:
            rec["status"], rec["share_pct"] = "usable", share
        residual = round(100.0 - share * len(reserve), 2)
        reserve[0]["share_pct"] = round(reserve[0]["share_pct"] + residual, 2)
        usable, reserve = reserve, []

    assignments = usable + reserve
    for rank, rec in enumerate(assignments, 1):
        rec["rank"] = rank
    rotation = _rotation(assignments, rotation_slots)

    total_limit = sum(r["quota_limit"] for r in assignments
                      if r["quota_limit"] is not None) or None
    known_limit_remaining = sum(
        r["quota_remaining"] for r in assignments
        if r["quota_limit"] is not None and r["quota_remaining"] is not None)
    overall_headroom = (known_limit_remaining / total_limit
                        if total_limit else None)

    starvation = False
    if not assignments:
        starvation = True
        warn("no_usable_keys")
        if excluded and all(r.pop("_exhausted", False) or
                            "exhausted" in r["reasons"] for r in excluded):
            warn("all_exhausted")
    if len(assignments) == 1 and assignments[0]["share_pct"] >= 100.0:
        warn("single_key_concentration", assignments[0]["env_name"],
             assignments[0]["provider"])
    if overall_headroom is not None and overall_headroom < LOW_HEADROOM_FRACTION:
        starvation = True
        warn("low_headroom")
    shortfall = 0
    if demand_num is not None and demand_num > total_remaining:
        shortfall = demand_num - total_remaining
        if reserve or any(r["quota_remaining"] is None for r in assignments):
            warn("demand_exceeds_known_quota_reserve_may_cover")
        else:
            starvation = True
            warn("demand_exceeds_known_quota")
    for rec in records:
        rec.pop("_exhausted", None)

    future_resets = [r["reset_at"] for r in excluded
                     if r["reset_at"] is not None and r["reset_at"] > now]
    providers: dict[str, dict] = {}
    for rec in records:
        slot = providers.setdefault(rec["provider"] or "unknown", {
            "keys": 0, "usable": 0, "excluded": 0, "share_pct": 0.0,
            "quota_remaining": 0})
        slot["keys"] += 1
        slot["excluded" if rec["status"] == "excluded" else "usable"] += 1
        slot["share_pct"] = round(slot["share_pct"] + rec["share_pct"], 2)
        slot["quota_remaining"] += rec["quota_remaining"] or 0
    for slot in providers.values():
        slot["quota_remaining"] = _clean_number(slot["quota_remaining"])

    return {
        "assignment_order": [r["env_name"] for r in assignments],
        "rotation_order": rotation,
        "assignments": [_public(r) for r in assignments],
        "excluded": [_public(r) for r in excluded],
        "warnings": warnings,
        "starvation": starvation,
        "demand": _clean_number(demand_num),
        "shortfall": _clean_number(shortfall),
        "next_reset_at": _clean_number(min(future_resets)) if future_resets else None,
        "providers": providers,
        "totals": {
            "keys": len(records),
            "usable": len(usable),
            "reserve": len(reserve),
            "excluded": len(excluded),
            "quota_remaining": _clean_number(total_remaining),
            "quota_limit": _clean_number(total_limit),
            "headroom_fraction": (round(overall_headroom, 4)
                                  if overall_headroom is not None else None),
        },
    }


def _record(env_name, provider, status, reasons, *, quota_remaining=None,
            quota_limit=None, headroom_fraction=None, error_state="unknown",
            reset_at=None, now=None, known_env=False) -> dict:
    return {
        "rank": None, "env_name": env_name, "provider": provider,
        "status": status, "reasons": list(reasons), "share_pct": 0.0,
        "quota_remaining": quota_remaining, "quota_limit": quota_limit,
        "headroom_fraction": (round(headroom_fraction, 4)
                              if headroom_fraction is not None else None),
        "error_state": error_state, "reset_at": reset_at,
        "seconds_until_reset": (max(0, int(reset_at - now))
                                if reset_at is not None and now is not None
                                else None),
        "known_env": known_env,
    }


def _public(rec: dict) -> dict:
    out = dict(rec)
    out["quota_remaining"] = _clean_number(rec["quota_remaining"])
    out["quota_limit"] = _clean_number(rec["quota_limit"])
    out["reset_at"] = _clean_number(rec["reset_at"])
    return out


def _rotation(assignments: list[dict], slots: int) -> list[str]:
    """Smooth weighted round-robin over share-bearing keys."""
    weighted = [r for r in assignments if r["share_pct"] > 0]
    if not weighted or slots == 0:
        return []
    total = sum(r["share_pct"] for r in weighted)
    current = {r["env_name"]: 0.0 for r in weighted}
    order: list[str] = []
    for _ in range(slots):
        best = None
        for rec in weighted:  # assignment order breaks ties deterministically
            current[rec["env_name"]] += rec["share_pct"]
            if best is None or current[rec["env_name"]] > current[best]:
                best = rec["env_name"]
        current[best] -= total
        order.append(best)
    return order


def render_plan(plan: dict) -> str:
    """Plain-text plan: env-var names, providers and shares only."""
    lines = ["Free-key pool plan (env-var names only, no values):"]
    if not plan["assignments"]:
        lines.append("  no usable keys")
    for rec in plan["assignments"]:
        quota = ("unknown quota" if rec["quota_remaining"] is None
                 else f"{rec['quota_remaining']} remaining")
        lines.append(f"  {rec['rank']}. {rec['env_name']} ({rec['provider']})"
                     f"  {rec['share_pct']:.2f}%  {quota}  [{rec['status']}]")
    for rec in plan["excluded"]:
        lines.append(f"  excluded: {rec['env_name']} ({rec['provider']})"
                     f"  {', '.join(rec['reasons'])}")
    if plan["rotation_order"]:
        lines.append("  rotation: " + " -> ".join(plan["rotation_order"]))
    for warning in plan["warnings"]:
        where = f" {warning['env_name']}" if warning["env_name"] else ""
        lines.append(f"  warning: {warning['code']}{where}")
    if plan["starvation"]:
        lines.append("  STARVATION: pool cannot cover planned demand/headroom")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.key_pool_flow",
        description="Offline free-key pool balancing planner (names only).")
    parser.add_argument("path", nargs="?",
                        help="JSON file: list of key entries or {keys,demand,now};"
                             " default stdin")
    parser.add_argument("--inventory", action="store_true",
                        help="plan over the built-in freekeys inventory")
    parser.add_argument("--demand", type=float, default=None)
    parser.add_argument("--now", type=float, default=None)
    parser.add_argument("--rotation-slots", type=int, default=20)
    parser.add_argument("--text", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.inventory:
            payload: object = {"keys": freekeys_inventory()}
        elif args.path:
            with open(args.path, encoding="utf-8") as handle:
                payload = json.load(handle)
        else:
            payload = json.load(sys.stdin)
        if isinstance(payload, list):
            payload = {"keys": payload}
        if not isinstance(payload, dict) or not isinstance(
                payload.get("keys"), list):
            raise ValueError("expected a list or {keys: [...]}")
        plan = plan_key_pool(
            payload["keys"],
            now=args.now if args.now is not None else payload.get("now"),
            demand=(args.demand if args.demand is not None
                    else payload.get("demand")),
            rotation_slots=args.rotation_slots)
    except (ValueError, OSError):
        # Generic on purpose: input may contain a planted secret.
        print("key_pool_flow: invalid input", file=sys.stderr)
        return 2
    print(render_plan(plan) if args.text else json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
