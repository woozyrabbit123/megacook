"""megacook quota forecast - which free lane frees next, and when.

``usage``/``stats`` report the past: tokens spent, requests made, buckets as
they stand.  Nothing answered the forward question an operator (or a batch
runner deciding whether to wait) actually asks: *which free lane can take a
request now, and if none can, which one frees first and at what time?*

This module is that forecast.  It is strictly read-only and advisory:

* It never consumes quota, never cools a provider, never sends a request and
  never spends: every lane it reports is re-proved free (``check_free``)
  before it can be called available, and the report carries an explicit
  ``spend_gbp: 0.0`` / ``free_only: true`` verdict.
* It does not admit anything.  The atomic authority stays
  ``Store.consume_result()`` inside its ``BEGIN IMMEDIATE`` transaction; a
  lane forecast "available" can still lose a race, exactly like
  ``Store.status_priority()``.
* Provider rate-limit headers are reported as advisory only.  In the store
  they are a demote-only ordering input, never an admission authority, so a
  header saying "0 remaining" does not block a lane here either.
* Anything malformed fails closed: a bucket with non-finite/negative/bool
  numbers, a missing bucket, a non-free model or an unknown priority makes
  the lane unavailable (with the reason named), never available.

Timing model, per lane (one enabled provider/model pair), from the store's
own snapshot plus a read-only peek at the minute window:

* cooldown: frees at the later of the provider/model cooldown expiries;
* RPM: frees when both the sliding minute window (oldest in-window events
  ageing past 60s) and the token bucket (refill at ``rpm/60`` per second)
  again allow one request;
* daily/monthly/neurons: frees at the bucket's next reset (the provider's
  configured reset timezone/time; monthly buckets reset at month end);
* priority reserve: a lane whose remaining quota is held for a higher
  priority frees at the same reset.

A lane's ``next_available_at`` is the latest of its blockers' free times
(all must clear), or ``None`` when a blocker can never clear on its own
(e.g. ``rpm = 0``) or its timing is unknowable.  ``next_lane`` is the lane
with the earliest ``next_available_at`` (ties: more daily quota left, then
name), which is the lane a waiter should wake for.

Run it directly::

    python -m megacook.quota [--config PATH] [--json]
                             [--priority interactive|normal|background]
                             [--provider NAME]

Exit codes: 0 when at least one free lane is available now, 1 when none is
(the forecast still prints, naming the next lane and time), 2 on a config
or quota-state error.  A missing quota database is an error, never silently
created: forecasting must not reset or invent counters.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from .config import ConfigError, _extra_providers, check_free, load, state_dir
from .store import PRIORITIES, QuotaStateError, Store, model_key

# Bucket key prefixes the store writes (see Store.bucket_specs).  Anything
# else in a snapshot is not a bucket this forecast understands: fail closed.
_BUCKET_KINDS = ("provider", "model", "neurons", "monthly")


def _num(value):
    """A finite, non-negative number, or None.  Bools are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) and f >= 0 else None


def _iso(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def _minute_detail(store, now):
    """Read-only minute-window detail: {bucket: {"events": [...], "tokens": f}}.

    ``quota_snapshot()`` reports how many requests remain this minute but not
    *when* the next one frees; that needs the in-window event times and the
    token-bucket level.  Opened ``mode=ro`` so forecasting can never write,
    create or checkpoint the quota database.  Any failure returns {} and the
    caller falls back to a bounded estimate, flagged as estimated.
    """
    path = getattr(store, "path", None)
    if not isinstance(path, (str, Path)):
        return {}
    try:
        db = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return {}
    try:
        detail = {}
        for bucket, ts in db.execute(
                "SELECT bucket, ts FROM minute_events WHERE ts>? ORDER BY bucket, ts",
                (now - 60,)):
            stamp = _num(ts)
            if isinstance(bucket, str) and stamp is not None:
                detail.setdefault(bucket, {"events": [], "tokens": None})["events"].append(stamp)
        for key, tokens, updated in db.execute("SELECT key, tokens, updated FROM buckets"):
            level, stamp = _num(tokens), _num(updated)
            if isinstance(key, str) and level is not None and stamp is not None:
                entry = detail.setdefault(key, {"events": [], "tokens": None})
                entry["tokens"] = (level, stamp)
        return detail
    except sqlite3.Error:
        return {}
    finally:
        db.close()


def _minute_frees_at(bucket_key, rpm, now, detail):
    """(frees_at, estimated) for an RPM-exhausted bucket; frees_at may be None."""
    if rpm <= 0:
        return None, False  # rpm = 0 never refills; no reset fixes it
    entry = detail.get(bucket_key)
    if entry is None:
        # No window detail: one request is guaranteed within a minute
        # (window ages out, token refill needs at most 60/rpm <= 60s).
        return now + 60.0, True
    frees = now
    events = entry["events"]
    if len(events) >= rpm:
        # Need len-rpm+1 oldest events to age out of (t-60, t].
        frees = max(frees, events[len(events) - int(rpm)] + 60.0)
    if entry["tokens"] is not None:
        level, stamp = entry["tokens"]
        level = min(float(rpm), level + max(0.0, now - stamp) * rpm / 60.0)
        if level < 1.0:
            frees = max(frees, now + (1.0 - level) * 60.0 / rpm)
    if frees <= now:
        # Snapshot said exhausted but the window detail disagrees (clock or
        # a race with a concurrent consume): stay closed, bounded estimate.
        return now + 60.0, True
    return frees, False


def _bucket_blocker(kind, key, bucket, priority, now, detail):
    """One bucket's blocker dict, or None when the bucket allows a request.

    Raises ValueError on malformed bucket data; the caller turns that into a
    fail-closed lane.
    """
    if not isinstance(bucket, dict):
        raise ValueError(f"bucket {key} is not a table")
    daily_limit = _num(bucket.get("daily_limit"))
    daily_used = _num(bucket.get("daily_used"))
    daily_remaining = _num(bucket.get("daily_remaining"))
    reset = _num(bucket.get("next_daily_reset"))
    if None in (daily_limit, daily_used, daily_remaining, reset):
        raise ValueError(f"bucket {key} has malformed quota numbers")
    period = "monthly" if kind == "monthly" else "daily"
    if daily_remaining < 1.0:
        # Neurons are spent per-token, not per-request: a positive balance
        # cannot be judged here, but an empty one certainly blocks.
        reason = f"{kind}_exhausted" if kind == "neurons" else f"{period}_exhausted"
        return {"reason": reason, "bucket": key,
                "frees_at": reset if daily_limit >= 1.0 else None,
                "estimated": False}
    remaining_for = _num(bucket.get(f"remaining_{priority}"))
    if remaining_for is None:
        raise ValueError(f"bucket {key} has no remaining_{priority}")
    if remaining_for < 1.0:
        return {"reason": "priority_reserve", "bucket": key,
                "frees_at": reset, "estimated": False}
    rpm_raw = bucket.get("rpm")
    if rpm_raw is not None:
        rpm = _num(rpm_raw)
        minute_remaining = _num(bucket.get("minute_remaining"))
        if rpm is None or minute_remaining is None:
            raise ValueError(f"bucket {key} has malformed rpm numbers")
        if minute_remaining < 1.0:
            frees, estimated = _minute_frees_at(key, rpm, now, detail)
            return {"reason": "rpm_exhausted", "bucket": key,
                    "frees_at": frees, "estimated": estimated}
    return None


def _lane(cfg, provider, model, snap, headers, priority, now, detail, extra):
    """Forecast one provider/model lane; never raises on bad state."""
    mid = model.get("id") if isinstance(model, dict) else None
    lane = {
        "lane": model_key(provider, mid) if isinstance(mid, str) else f"{provider}/?",
        "provider": provider,
        "model": mid if isinstance(mid, str) else None,
        "available_now": False,
        "next_available_at": None,
        "next_available_iso": None,
        "wait_seconds": None,
        "estimated": False,
        "rpm_limit": None,
        "rpm_remaining": None,
        "daily_limit": None,
        "daily_used": None,
        "daily_remaining": None,
        "daily_reset_at": None,
        "daily_reset_iso": None,
        "cooldown_until": None,
        "cooldown_iso": None,
        "buckets": {},
        "blockers": [],
        "provider_headers": None,
    }
    try:
        # £0 proof first: a lane that is not provably free is never forecast
        # available, whatever the buckets say.
        check_free(provider, model, extra=extra)
        if not isinstance(snap, dict) or not isinstance(snap.get("buckets"), dict):
            raise ValueError(f"no quota snapshot for provider {provider}")
        buckets = snap["buckets"]
        keys = [f"provider:{provider}", f"model:{model_key(provider, mid)}"]
        for optional in (f"neurons:{provider}", f"monthly:{provider}"):
            if optional in buckets:
                keys.append(optional)
        blockers = []
        for key in keys:
            kind = key.split(":", 1)[0]
            if kind not in _BUCKET_KINDS or key not in buckets:
                raise ValueError(f"missing bucket {key}")
            bucket = buckets[key]
            blocker = _bucket_blocker(kind, key, bucket, priority, now, detail)
            if blocker:
                blockers.append(blocker)
            lane["buckets"][key] = {
                "kind": kind,
                "rpm": _num(bucket.get("rpm")),
                "minute_remaining": _num(bucket.get("minute_remaining")),
                "period": "monthly" if kind == "monthly" else "daily",
                "limit": _num(bucket.get("daily_limit")),
                "used": _num(bucket.get("daily_used")),
                "remaining": _num(bucket.get("daily_remaining")),
                "remaining_for_priority": _num(bucket.get(f"remaining_{priority}")),
                "reset_at": _num(bucket.get("next_daily_reset")),
                "reset_iso": _iso(_num(bucket.get("next_daily_reset"))),
            }
        # Headline RPM/daily are the tightest request buckets (provider and
        # model; monthly caps requests too).  Neurons are a token budget,
        # reported in buckets, never mixed into request counts.
        request_buckets = [lane["buckets"][k] for k in keys
                           if not k.startswith("neurons:")]
        rpm_buckets = [b for b in request_buckets if b["rpm"] is not None]
        if rpm_buckets:
            lane["rpm_limit"] = min(b["rpm"] for b in rpm_buckets)
            lane["rpm_remaining"] = min(b["minute_remaining"] for b in rpm_buckets)
        daily_buckets = [b for b in request_buckets if b["period"] == "daily"]
        tightest = min(daily_buckets, key=lambda b: b["remaining"])
        lane["daily_limit"] = tightest["limit"]
        lane["daily_used"] = tightest["used"]
        lane["daily_remaining"] = tightest["remaining"]
        lane["daily_reset_at"] = tightest["reset_at"]
        lane["daily_reset_iso"] = tightest["reset_iso"]
        # Cooldowns: provider-wide and per-model both gate the lane.
        cooldowns = snap.get("cooldowns") or {}
        if not isinstance(cooldowns, dict):
            raise ValueError(f"malformed cooldowns for provider {provider}")
        until = None
        for target in (provider, model_key(provider, mid)):
            row = cooldowns.get(target)
            if row is None:
                continue
            stamp = _num(row.get("until")) if isinstance(row, dict) else None
            if stamp is None:
                raise ValueError(f"malformed cooldown for {target}")
            if stamp > now:
                until = stamp if until is None else max(until, stamp)
        if until is not None:
            lane["cooldown_until"] = until
            lane["cooldown_iso"] = _iso(until)
            blockers.append({"reason": "cooldown", "bucket": None,
                             "frees_at": until, "estimated": False})
        # Provider headers: advisory only, never a blocker (see module docs).
        if isinstance(headers, dict):
            for scope in (model_key(provider, mid), provider):
                if isinstance(headers.get(scope), dict):
                    lane["provider_headers"] = {"scope": scope, **headers[scope]}
                    break
        lane["blockers"] = [
            {**b, "frees_iso": _iso(b["frees_at"]),
             "wait_seconds": (max(0.0, b["frees_at"] - now)
                              if b["frees_at"] is not None else None)}
            for b in blockers
        ]
        if not blockers:
            lane["available_now"] = True
            lane["next_available_at"] = now
            lane["wait_seconds"] = 0.0
        elif all(b["frees_at"] is not None for b in blockers):
            lane["next_available_at"] = max(b["frees_at"] for b in blockers)
            lane["wait_seconds"] = max(0.0, lane["next_available_at"] - now)
            lane["estimated"] = any(b["estimated"] for b in blockers)
        lane["next_available_iso"] = _iso(lane["next_available_at"])
    except (ConfigError, ValueError, TypeError, KeyError) as e:
        lane["blockers"] = [{"reason": "invalid_state", "bucket": None,
                             "frees_at": None, "frees_iso": None,
                             "wait_seconds": None, "estimated": False,
                             "detail": str(e)}]
    return lane


def forecast_from_snapshot(cfg, snapshot, now, priority="normal", headers=None,
                           minute_detail=None, providers=None):
    """Forecast from a ``Store.quota_snapshot()`` dict.  Pure; no I/O."""
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
    now = _num(now)
    if now is None:
        raise ValueError("now must be a finite, non-negative timestamp")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("providers"), dict):
        raise ValueError("config has no providers table")
    if not isinstance(snapshot, dict):
        raise ValueError("quota snapshot is not a table")
    try:
        extra = _extra_providers(cfg)
    except ConfigError:
        extra = ()  # unprovable extras fail closed in check_free
    detail = minute_detail if isinstance(minute_detail, dict) else {}
    lanes, disabled = [], 0
    for provider, p in cfg["providers"].items():
        if providers is not None and provider not in providers:
            continue
        if not isinstance(p, dict) or p.get("enabled", True) is not True:
            disabled += 1
            continue
        for model in p.get("models") or []:
            if isinstance(model, dict) and model.get("enabled", True) is not True:
                disabled += 1
                continue
            lanes.append(_lane(cfg, provider, model, snapshot.get(provider),
                               headers, priority, now, detail, extra))
    lanes.sort(key=lambda l: (l["next_available_at"] is None,
                              l["next_available_at"] or 0.0,
                              -(l["daily_remaining"] or 0.0), l["lane"]))
    available = [l for l in lanes if l["available_now"]]
    next_lane = lanes[0] if lanes and lanes[0]["next_available_at"] is not None else None
    resets = [b["reset_at"] for l in lanes for b in l["buckets"].values()
              if _num(b.get("reset_at")) is not None]
    return {
        "generated_at": now,
        "generated_iso": _iso(now),
        "priority": priority,
        "free_only": True,
        "spend_gbp": 0.0,
        "lanes_total": len(lanes),
        "lanes_available_now": len(available),
        "providers_disabled": disabled,
        "next_lane": ({"lane": next_lane["lane"],
                       "available_now": next_lane["available_now"],
                       "next_available_at": next_lane["next_available_at"],
                       "next_available_iso": next_lane["next_available_iso"],
                       "wait_seconds": next_lane["wait_seconds"],
                       "estimated": next_lane["estimated"]}
                      if next_lane else None),
        "earliest_quota_reset_at": min(resets) if resets else None,
        "earliest_quota_reset_iso": _iso(min(resets)) if resets else None,
        "lanes": lanes,
    }


def forecast(cfg, store, now=None, priority="normal", providers=None):
    """Forecast from live store/config state.  Read-only; sends nothing."""
    if now is None:
        clock = getattr(store, "clock", time.time)
        now = clock()
    headers = None
    summary = getattr(store, "rate_limit_header_summary", None)
    if callable(summary):
        try:
            headers = summary()
        except Exception:  # advisory only; never let it break the forecast
            headers = None
    return forecast_from_snapshot(
        cfg, store.quota_snapshot(), now, priority=priority, headers=headers,
        minute_detail=_minute_detail(store, _num(now) or 0.0), providers=providers)


def _fmt_wait(seconds):
    if seconds is None:
        return "unknown"
    seconds = int(math.ceil(seconds))
    if seconds <= 0:
        return "now"
    if seconds < 90:
        return f"in {seconds}s"
    if seconds < 5400:
        return f"in {seconds // 60}m{seconds % 60:02d}s"
    return f"in {seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def render_text(report):
    """Human forecast: next lane first, then every lane tightest-first."""
    lines = [f"quota forecast ({report['priority']}) at {report['generated_iso']} "
             f"- free only, spend £{report['spend_gbp']:.2f}"]
    nxt = report["next_lane"]
    if nxt is None:
        lines.append("next lane: none (no enabled free lane can free on its own)")
    elif nxt["available_now"]:
        lines.append(f"next lane: {nxt['lane']} - available now "
                     f"({report['lanes_available_now']}/{report['lanes_total']} lanes free)")
    else:
        est = " (estimated)" if nxt["estimated"] else ""
        lines.append(f"next lane: {nxt['lane']} frees {_fmt_wait(nxt['wait_seconds'])} "
                     f"at {nxt['next_available_iso']}{est}")
    if report["earliest_quota_reset_iso"]:
        lines.append(f"earliest quota reset: {report['earliest_quota_reset_iso']}")
    for lane in report["lanes"]:
        rpm = ("rpm n/a" if lane["rpm_limit"] is None else
               f"rpm {lane['rpm_remaining']}/{lane['rpm_limit']} left")
        daily = ("daily n/a" if lane["daily_remaining"] is None else
                 f"daily {lane['daily_remaining']:g}/{lane['daily_limit']:g} left, "
                 f"resets {lane['daily_reset_iso']}")
        if lane["available_now"]:
            state = "available now"
        elif lane["next_available_at"] is not None:
            state = f"frees {_fmt_wait(lane['wait_seconds'])} at {lane['next_available_iso']}"
            if lane["estimated"]:
                state += " (estimated)"
        else:
            state = "blocked, no known free time"
        reasons = ", ".join(b["reason"] for b in lane["blockers"])
        suffix = f" [{reasons}]" if reasons else ""
        cool = f", cooldown until {lane['cooldown_iso']}" if lane["cooldown_until"] else ""
        lines.append(f"  {lane['lane']}: {state}; {rpm}; {daily}{cool}{suffix}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m megacook.quota",
        description="Forecast which free lane frees next and when quota resets. "
                    "Read-only; sends nothing, spends £0.")
    parser.add_argument("--config", help="config file (default: discovered config)")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--priority", choices=PRIORITIES, default="normal",
                        help="priority whose reserve view to forecast (default: normal)")
    parser.add_argument("--provider", help="only forecast this provider")
    args = parser.parse_args(argv)
    try:
        cfg = load(args.config)
        if args.provider and args.provider not in cfg["providers"]:
            raise ConfigError(f"unknown provider {args.provider}")
        db_path = state_dir(cfg) / "megacook.sqlite3"
        if not db_path.is_file() or db_path.stat().st_size <= 0:
            # Never create/invent quota counters just to forecast them.
            raise QuotaStateError(
                f"quota database {db_path} is missing or empty; "
                "start the router once to initialise it")
        report = forecast(cfg, Store(cfg), priority=args.priority,
                          providers={args.provider} if args.provider else None)
    except (ConfigError, QuotaStateError, OSError, ValueError) as e:
        print(f"quota forecast: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True) if args.json
          else render_text(report))
    return 0 if report["lanes_available_now"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
