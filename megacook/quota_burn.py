"""Offline quota-burn forecast for the free-provider pool (£0, no network).

Composes two things megacook already has -- the store's usage history
(``usage`` rows: model, timestamp, success, token counts) and the config's
free providers/models (daily limits, reset timezone/time) -- into the answer
an operator actually needs before the pool runs dry:

* burn rate per provider and per model (requests/hour and tokens/hour over a
  lookback window),
* projected exhaustion time versus the next daily reset,
* a throttle order (most urgent first, with the factor to throttle to) and a
  rotate order (safest free model first),
* paid / unknown / disabled rows blocked and flagged, never forecast as
  usable and never placed in the rotate order.

Safety properties, by construction:

* Offline and read-only with respect to providers: no network, no env/keys
  are read, and nothing is sent anywhere. The only I/O is loading the local
  config and reading the local store, exactly like ``megacook usage``.
* No prompts or keys in the output: history rows are reduced to
  model/timestamp/success/token-counts; every other field is dropped, and
  model names are sanitised (secret-looking names are redacted whole).
* Free-only: a model is usable only if ``config.check_free`` accepts it
  (explicit ``free = true``, allowlisted provider/id, hard paid deny) and
  both provider and model are enabled. Everything else is ``blocked``.
* Fail-closed on corrupt history: future/non-finite timestamps and
  negative/non-finite token counts are ignored/sanitised, never crash and
  never inflate or refund the burn rate.

This is a forecast/ordering hint only. It does not consume quota, change
routing, or touch the kill switch, spend wall, sendguard, leases or yes-gate;
the store's buckets remain the authority at request time.

CLI::

    python3 -m megacook.quota_burn [--config PATH] [--lookback-hours H] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time

from .config import PAID_PROVIDERS, ConfigError, check_free, load as _config_load
from .store import Store, day_window, model_key, month_window

MAX_LOOKBACK_HOURS = 720.0  # 30 days; the store retains a bounded history
MAX_HISTORY_ROWS = 50_000   # matches the store's usage retention bound
_WATCH_HEADROOM = 0.20      # <=20% of the daily limit left -> "watch"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._:/@+-]+")
_SECRETISH = re.compile(r"(?i)(sk-|api[_-]?key|bearer|secret|token=|password)")


def _finite(value):
    """value as a finite float, or None (bools/strings/NaN/inf rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _count(value):
    """A non-negative token/attempt count, or 0 for anything corrupt."""
    value = _finite(value)
    if value is None or value < 0:
        return 0
    return int(min(value, 10**12))


def _limit(value):
    """A configured daily/monthly limit as a non-negative int, or None."""
    value = _finite(value)
    if value is None or value < 0:
        return None
    return int(value)


def _safe_name(value):
    """A model/provider name safe to print: bounded, no secrets, no controls."""
    if not isinstance(value, str) or not value.strip():
        return "(unknown)"
    name = value.strip()[:128]
    if _SECRETISH.search(name):
        return "(redacted)"
    return _SAFE_NAME.sub("?", name)


def _validate_lookback(lookback_hours):
    value = _finite(lookback_hours)
    if value is None or value <= 0 or value > MAX_LOOKBACK_HOURS:
        raise ValueError(
            f"lookback_hours must be a finite number in (0, {MAX_LOOKBACK_HOURS:g}]")
    return value


def _catalogue(cfg):
    """Split config into (usable models, blocked entries).

    Usable: enabled provider + enabled model + check_free() accepts it.
    Everything else is blocked with a reason; blocked models are never
    forecast as capacity and never rotated to.
    """
    if not isinstance(cfg, dict) or not isinstance(cfg.get("providers"), dict):
        raise ValueError("config must be a table with a providers table")
    extra = cfg.get("extra_providers")
    extra_names = tuple(extra) if isinstance(extra, dict) else ()
    usable, blocked = [], []
    for provider, spec in sorted(cfg["providers"].items()):
        provider = _safe_name(provider)
        if not isinstance(spec, dict):
            blocked.append({"key": provider, "provider": provider, "model": None,
                            "reason": "provider stanza is not a table",
                            "history_attempts": 0})
            continue
        models = spec.get("models")
        if not isinstance(models, list):
            models = []
        for model in models:
            if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                blocked.append({"key": provider, "provider": provider, "model": None,
                                "reason": "model entry has no valid id",
                                "history_attempts": 0})
                continue
            mid = model["id"]
            key = model_key(provider, _safe_name(mid))
            reason = None
            if _SECRETISH.search(mid) or _SECRETISH.search(provider):
                reason = "model/provider name looks like a secret; refused"
            elif provider in PAID_PROVIDERS:
                reason = "paid provider (hard deny)"
            elif spec.get("enabled", True) is not True:
                reason = "provider disabled"
            elif model.get("enabled", True) is not True:
                reason = "model disabled"
            else:
                try:
                    check_free(provider, model, extra=extra_names)
                except ConfigError as exc:
                    detail = str(exc)
                    reason = ("not a verified free model" if _SECRETISH.search(detail)
                              else f"not a verified free model: {detail}")
            if reason is None and any(u["key"] == key for u in usable):
                reason = "duplicate model after name sanitisation"
            if reason is not None:
                blocked.append({"key": key, "provider": provider,
                                "model": _safe_name(mid), "reason": reason,
                                "history_attempts": 0})
            else:
                usable.append({"provider": provider, "model": mid, "key": key,
                               "raw_key": model_key(provider, mid),
                               "spec": spec, "model_spec": model})
    return usable, blocked


def _bucket(snapshot, provider, bucket_key):
    if not isinstance(snapshot, dict):
        return None
    entry = snapshot.get(provider)
    if not isinstance(entry, dict) or not isinstance(entry.get("buckets"), dict):
        return None
    bucket = entry["buckets"].get(bucket_key)
    return bucket if isinstance(bucket, dict) else None


def _projection(*, attempts, successes, tokens, lookback_hours, daily_limit,
                used_today, remaining, next_reset_at, now, binding_remaining=None):
    """Burn/projection arithmetic shared by model and provider rows.

    ``binding_remaining`` is the tightest cap (daily vs monthly); exhaustion,
    throttle and the exhausted action key off it, while remaining_today and
    headroom stay daily."""
    if binding_remaining is None:
        binding_remaining = remaining
    rph = attempts / lookback_hours
    tph = tokens / lookback_hours
    hours_to_reset = max(0.0, (next_reset_at - now) / 3600.0) \
        if next_reset_at is not None else None
    if binding_remaining is not None and binding_remaining <= 0:
        seconds = 0.0
        exhaustion = now
    elif rph > 0 and binding_remaining is not None:
        seconds = binding_remaining / rph * 3600.0
        exhaustion = now + seconds
    else:
        seconds = None
        exhaustion = None
    will_exhaust = bool(
        exhaustion is not None and next_reset_at is not None
        and exhaustion <= next_reset_at)
    sustainable = None
    if binding_remaining is not None and hours_to_reset:
        sustainable = binding_remaining / hours_to_reset
    if binding_remaining is not None and binding_remaining <= 0:
        throttle = 0.0
    elif rph > 0 and sustainable is not None:
        throttle = min(1.0, sustainable / rph)
    else:
        throttle = 1.0
    headroom = None
    if daily_limit:
        headroom = max(0.0, min(1.0, (remaining or 0) / daily_limit)) \
            if remaining is not None else None
    if binding_remaining is not None and binding_remaining <= 0:
        action = "exhausted"
    elif attempts == 0:
        action = "idle"
    elif will_exhaust:
        action = "throttle"
    elif headroom is not None and headroom <= _WATCH_HEADROOM:
        action = "watch"
    else:
        action = "ok"
    projected_by_reset = None
    if hours_to_reset is not None:
        projected_by_reset = round(used_today + rph * hours_to_reset, 2)
    return {
        "attempts": attempts,
        "successes": successes,
        "tokens": tokens,
        "requests_per_hour": round(rph, 4),
        "tokens_per_hour": round(tph, 2),
        "daily_limit": daily_limit,
        "used_today": used_today,
        "remaining_today": remaining,
        "binding_remaining": binding_remaining,
        "headroom_fraction": round(headroom, 4) if headroom is not None else None,
        "next_reset_at": next_reset_at,
        "hours_to_reset": round(hours_to_reset, 4) if hours_to_reset is not None else None,
        "projected_used_by_reset": projected_by_reset,
        "projected_exhaustion_at": round(exhaustion, 3) if exhaustion is not None else None,
        "seconds_to_exhaustion": round(seconds, 3) if seconds is not None else None,
        "will_exhaust_before_reset": will_exhaust,
        "sustainable_requests_per_hour": round(sustainable, 4)
        if sustainable is not None else None,
        "throttle_factor": round(throttle, 4),
        "action": action,
    }

def _monthly_remaining(snapshot, provider, spec, used_month):
    """Monthly cap headroom: snapshot monthly bucket wins, else limit-used."""
    snap = _bucket(snapshot, provider, f"monthly:{provider}")
    if snap is not None:
        remaining = _finite(snap.get("daily_remaining"))
        if remaining is not None:
            return int(max(0.0, remaining))
    limit = _limit(spec.get("monthly")) if isinstance(spec, dict) else None
    return max(0, limit - used_month) if limit is not None else None


def _binding(remaining, monthly_remaining):
    caps = [c for c in (remaining, monthly_remaining) if c is not None]
    return min(caps) if caps else None


def forecast(cfg, history, *, snapshot=None, now=None, lookback_hours=24.0):
    """Forecast quota burn from config + usage-history rows. Pure/offline.

    ``history`` rows are mappings with ``model`` ("provider/model-id"),
    ``ts``, ``success`` and token counts (``total_tokens`` or
    prompt+completion). Any other fields (prompts, keys, errors) are ignored
    and never copied to the report. ``snapshot`` is an optional
    ``Store.quota_snapshot()`` mapping; when present its bucket
    remaining/reset values win over history-derived ones, because the store
    buckets are the quota authority.
    """
    lookback = _validate_lookback(lookback_hours)
    now_value = _finite(now) if now is not None else time.time()
    if now_value is None:
        raise ValueError("now must be a finite epoch timestamp")
    now = now_value
    usable, blocked = _catalogue(cfg)
    usable_by_key = {entry["raw_key"]: entry for entry in usable}
    blocked_by_key = {}
    for entry in blocked:
        blocked_by_key.setdefault(entry["key"], entry)

    # Per-provider day/month windows (reset tz/time from config, UTC default).
    windows = {}
    for entry in usable:
        provider = entry["provider"]
        if provider in windows:
            continue
        spec = entry["spec"]
        tz = spec.get("reset_timezone") if isinstance(spec.get("reset_timezone"), str) else "UTC"
        reset = spec.get("reset_time") if isinstance(spec.get("reset_time"), str) else "00:00"
        try:
            day_start, day_end = day_window(now, tz, reset)
        except Exception:  # noqa: BLE001 - corrupt tz/reset in a raw cfg: UTC fallback
            day_start, day_end = day_window(now, "UTC", "00:00")
        try:
            month_start, _ = month_window(now, tz)
        except Exception:  # noqa: BLE001
            month_start, _ = month_window(now, "UTC")
        windows[provider] = (day_start, day_end, month_start)

    stats = {entry["key"]: {"attempts": 0, "successes": 0, "tokens": 0,
                            "used_today": 0, "used_month": 0}
             for entry in usable}
    ignored = 0
    since = now - lookback * 3600.0
    rows = history if isinstance(history, (list, tuple)) else []
    for row in rows[:MAX_HISTORY_ROWS]:
        if not isinstance(row, dict):
            ignored += 1
            continue
        raw_model = row.get("model")
        ts = _finite(row.get("ts"))
        if not isinstance(raw_model, str) or ts is None or ts > now:
            ignored += 1
            continue
        # Attribute by exact usable key; model ids contain slashes, so never
        # split naively. Anything else is blocked/unknown history.
        entry = usable_by_key.get(raw_model)
        key = entry["key"] if entry is not None else _safe_name(raw_model)
        if entry is None:
            if ts >= since:
                blocked_entry = blocked_by_key.get(key)
                if blocked_entry is None:
                    provider = key.split("/", 1)[0] if "/" in key else key
                    blocked_entry = {
                        "key": key, "provider": provider,
                        "model": key.split("/", 1)[1] if "/" in key else None,
                        "reason": "history for a model that is not a configured "
                                  "enabled free model (paid/unknown rows are "
                                  "never rotated to)",
                        "history_attempts": 0,
                    }
                    blocked.append(blocked_entry)
                    blocked_by_key[key] = blocked_entry
                blocked_entry["history_attempts"] += 1
            continue
        provider = entry["provider"]
        day_start, _day_end, month_start = windows[provider]
        bucket = stats[key]
        if ts >= day_start:
            bucket["used_today"] += 1
        if ts >= month_start:
            bucket["used_month"] += 1
        if ts < since:
            continue
        bucket["attempts"] += 1
        if row.get("success") in (1, True):
            bucket["successes"] += 1
            total = _count(row.get("total_tokens"))
            if total == 0:
                total = _count(row.get("prompt_tokens")) + _count(row.get("completion_tokens"))
            bucket["tokens"] += total

    used_month_by_provider = {}
    for entry in usable:
        used_month_by_provider[entry["provider"]] = (
            used_month_by_provider.get(entry["provider"], 0)
            + stats[entry["key"]]["used_month"])
    models = []
    for entry in usable:
        provider, mid, key = entry["provider"], entry["model"], entry["key"]
        spec, model_spec = entry["spec"], entry["model_spec"]
        bucket = stats[key]
        _day_start, day_end, _month_start = windows[provider]
        daily_limit = _limit(model_spec.get("daily"))
        used_today, remaining, next_reset = bucket["used_today"], None, day_end
        snap = _bucket(snapshot, provider, f"model:{entry['raw_key']}")
        if snap is not None:
            snap_limit = _limit(snap.get("daily_limit"))
            daily_limit = snap_limit if snap_limit is not None else daily_limit
            snap_used = _finite(snap.get("daily_used"))
            snap_remaining = _finite(snap.get("daily_remaining"))
            snap_reset = _finite(snap.get("next_daily_reset"))
            if snap_used is not None:
                used_today = int(max(0.0, snap_used))
            if snap_remaining is not None:
                remaining = int(max(0.0, snap_remaining))
            if snap_reset is not None and snap_reset > now:
                next_reset = snap_reset
        if remaining is None and daily_limit is not None:
            remaining = max(0, daily_limit - used_today)
        monthly_remaining = _monthly_remaining(
            snapshot, provider, spec, used_month_by_provider[provider])
        row = {"key": key, "provider": provider, "model": _safe_name(mid),
               "rpm": _limit(model_spec.get("rpm")),
               "used_month": bucket["used_month"],
               "monthly_limit": _limit(spec.get("monthly")),
               "monthly_remaining": monthly_remaining}
        row.update(_projection(
            attempts=bucket["attempts"], successes=bucket["successes"],
            tokens=bucket["tokens"], lookback_hours=lookback,
            daily_limit=daily_limit, used_today=used_today,
            remaining=remaining, next_reset_at=next_reset, now=now,
            binding_remaining=_binding(remaining, monthly_remaining)))
        models.append(row)

    providers = []
    for provider in sorted({entry["provider"] for entry in usable}):
        members = [m for m in models if m["provider"] == provider]
        spec = next(e["spec"] for e in usable if e["provider"] == provider)
        _day_start, day_end, _month_start = windows[provider]
        daily_limit = _limit(spec.get("daily"))
        if daily_limit is None:
            member_limits = [m["daily_limit"] for m in members
                             if m["daily_limit"] is not None]
            daily_limit = sum(member_limits) if member_limits else None
        used_today = sum(m["used_today"] for m in members)
        remaining, next_reset = None, day_end
        snap = _bucket(snapshot, provider, f"provider:{provider}")
        if snap is not None:
            snap_limit = _limit(snap.get("daily_limit"))
            daily_limit = snap_limit if snap_limit is not None else daily_limit
            snap_used = _finite(snap.get("daily_used"))
            snap_remaining = _finite(snap.get("daily_remaining"))
            snap_reset = _finite(snap.get("next_daily_reset"))
            if snap_used is not None:
                used_today = int(max(0.0, snap_used))
            if snap_remaining is not None:
                remaining = int(max(0.0, snap_remaining))
            if snap_reset is not None and snap_reset > now:
                next_reset = snap_reset
        if remaining is None and daily_limit is not None:
            remaining = max(0, daily_limit - used_today)
        used_month = sum(m["used_month"] for m in members)
        monthly_remaining = _monthly_remaining(snapshot, provider, spec, used_month)
        row = {"provider": provider, "models": [m["key"] for m in members],
               "rpm": _limit(spec.get("rpm")),
               "used_month": used_month,
               "monthly_limit": _limit(spec.get("monthly")),
               "monthly_remaining": monthly_remaining}
        row.update(_projection(
            attempts=sum(m["attempts"] for m in members),
            successes=sum(m["successes"] for m in members),
            tokens=sum(m["tokens"] for m in members),
            lookback_hours=lookback, daily_limit=daily_limit,
            used_today=used_today, remaining=remaining,
            next_reset_at=next_reset, now=now,
            binding_remaining=_binding(remaining, monthly_remaining)))
        providers.append(row)

    # Throttle: most urgent first (exhausted, then earliest exhaustion).
    def urgency(m):
        exhaustion = m["projected_exhaustion_at"]
        return (0 if m["action"] == "exhausted" else 1,
                exhaustion if exhaustion is not None else math.inf,
                m["key"])

    throttle_order = [m["key"] for m in sorted(
        (m for m in models if m["action"] in ("exhausted", "throttle", "watch")),
        key=urgency)]
    # Rotate: safest first -- not exhausted, survives to reset, most headroom,
    # latest (or no) projected exhaustion. Blocked models never appear.
    def safety(m):
        exhaustion = m["projected_exhaustion_at"]
        return (1 if m["action"] == "exhausted" else 0,
                1 if m["will_exhaust_before_reset"] else 0,
                -(m["headroom_fraction"] if m["headroom_fraction"] is not None else 0.0),
                -(exhaustion if exhaustion is not None else math.inf),
                m["key"])

    rotate_order = [m["key"] for m in sorted(models, key=safety)]
    models.sort(key=urgency)
    blocked.sort(key=lambda b: b["key"])
    return {
        "generated_at": now,
        "lookback_hours": lookback,
        "free_only": True,
        "spend_gbp": 0,
        "offline": True,
        "ignored_rows": ignored,
        "models": models,
        "providers": providers,
        "throttle_order": throttle_order,
        "rotate_order": rotate_order,
        "blocked": blocked,
        "totals": {
            "attempts": sum(m["attempts"] for m in models),
            "successes": sum(m["successes"] for m in models),
            "tokens": sum(m["tokens"] for m in models),
            "requests_per_hour": round(sum(m["requests_per_hour"] for m in models), 4),
            "blocked_history_attempts": sum(b["history_attempts"] for b in blocked),
        },
    }


def _history_rows(store, since, now):
    """Usage-history rows from the store (model/ts/success/tokens only)."""
    with store.tx() as db:
        rows = db.execute(
            "SELECT model, ts, success, prompt_tokens, completion_tokens, "
            "total_tokens FROM usage WHERE ts >= ? AND ts <= ? "
            "ORDER BY ts DESC LIMIT ?",
            (since, now, MAX_HISTORY_ROWS)).fetchall()
    return [dict(row) for row in reversed(rows)]


def from_store(cfg, store, *, now=None, lookback_hours=24.0):
    """Forecast composing a live ``Store``: usage history + quota snapshot."""
    lookback = _validate_lookback(lookback_hours)
    if now is None:
        clock = getattr(store, "clock", None)
        now = clock() if callable(clock) else time.time()
    now_value = _finite(now)
    if now_value is None:
        raise ValueError("now must be a finite epoch timestamp")
    # Cover the lookback plus the current day/month windows forecast() needs
    # for used_today/used_month even when the lookback is shorter.
    since = now_value - max(lookback * 3600.0, 32 * 86400.0)
    history = _history_rows(store, since, now_value)
    try:
        snapshot = store.quota_snapshot()
    except Exception:  # noqa: BLE001 - snapshot is an enhancement, history suffices
        snapshot = None
    return forecast(cfg, history, snapshot=snapshot, now=now_value,
                    lookback_hours=lookback)


def render_text(report):
    lines = [
        f"quota burn forecast (lookback {report['lookback_hours']:g}h, "
        f"free-only, £0, offline)",
        f"{'model':<48} {'req/h':>7} {'tok/h':>9} {'left':>6} "
        f"{'exhausts_in_h':>13}  action",
    ]
    for m in report["models"]:
        seconds = m["seconds_to_exhaustion"]
        exhausts = f"{seconds / 3600.0:.1f}" if seconds is not None else "-"
        left = m["remaining_today"] if m["remaining_today"] is not None else "-"
        lines.append(
            f"{m['key']:<48} {m['requests_per_hour']:>7.2f} "
            f"{m['tokens_per_hour']:>9.0f} {left!s:>6} {exhausts:>13}  {m['action']}")
    if report["throttle_order"]:
        lines.append("throttle first: " + ", ".join(report["throttle_order"]))
    if report["rotate_order"]:
        lines.append("rotate to: " + ", ".join(report["rotate_order"]))
    for b in report["blocked"]:
        lines.append(f"blocked: {b['key']} ({b['reason']}; "
                     f"history attempts {b['history_attempts']})")
    return "\n".join(lines)


def _load_config(path=None):
    return _config_load(path)


def _open_store(cfg):
    return Store(cfg)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.quota_burn",
        description="Offline quota-burn forecast from local usage history "
                    "and the free-provider config. No network, no keys, £0.")
    parser.add_argument("--config", default=None, help="config.toml path")
    parser.add_argument("--lookback-hours", type=float, default=24.0,
                        help=f"burn-rate window in hours (0, {MAX_LOOKBACK_HOURS:g}]")
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    args = parser.parse_args(argv)
    try:
        _validate_lookback(args.lookback_hours)
    except ValueError as exc:
        print(f"quota_burn: {exc}", file=sys.stderr)
        return 2
    try:
        cfg = _load_config(args.config)
        store = _open_store(cfg)
        report = from_store(cfg, store, lookback_hours=args.lookback_hours)
    except Exception as exc:  # noqa: BLE001 - CLI boundary; message only, no secrets
        print(f"quota_burn: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
