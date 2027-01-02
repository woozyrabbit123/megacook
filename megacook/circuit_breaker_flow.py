"""Offline provider circuit-breaker planner.

Composes plain-dict snapshots shaped like the existing store error ledger
(``Store.provider_ledger``: requests/successes/failures, ``today`` and decayed
``recent`` windows, ``last_success_at``/``last_failure_at``), store cooldowns
(``{"until": ..., "failures": ...}``), routing fallback order (provider/model
ids in preference order) and heartbeat peer status (healthy/degraded/down/
unknown, see ``heartbeat.classify_peer``) into a per provider/model verdict:

* ``closed``    -- traffic may flow;
* ``open``      -- traffic is shed to fallbacks until ``reopen_at``;
* ``half_open`` -- cooldown elapsed after a trip: exactly one probe, and only
  if the model is proven free (the £0 wall is never weakened here).

This module is a planner only: no network, no I/O beyond the CLI reading a
JSON snapshot, executes nothing, and emits ids/counts/timestamps only (never
error text or any other snapshot field).  Hostile input fails safe: unknown
state is treated as open-for-safety but flagged ``unknown``; thin samples
never open a breaker on statistics alone; NaN/infinite/negative/bool counts
are unusable rather than silently healthy; future timestamps are clamped and
flagged; huge counts/cooldowns are capped.

Snapshot shape (all fields optional except an id)::

    {"providers": [
        {"provider": "groq", "model": "llama", "proven_free": true,
         "fallbacks": ["openrouter/free-model"],
         "ledger": {"requests": 100, "successes": 40, "failures": 60,
                    "last_success_at": 1700000000, "last_failure_at": 1700000100,
                    "recent": {"attempts": 20, "successes": 4}},
         "consecutive_failures": 6,
         "cooldown": {"until": 1700000400, "failures": 2},
         "heartbeat": {"status": "healthy", "ts": 1700000100}}]}

A bare list of entries, or a mapping of id -> entry, is also accepted.
Ledger fields may also be given flat on the entry.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

__all__ = ["plan_circuit_breakers", "main", "DEFAULTS"]

DEFAULTS = {
    "min_samples": 10,                 # below this, statistics never open
    "error_rate_threshold": 0.5,       # recent error rate at/above -> trip
    "consecutive_failure_threshold": 5,
    "stale_success_seconds": 900.0,    # no success for this long + failures
    "cooldown_seconds": 300.0,         # open duration after last failure
    "max_cooldown_seconds": 3600.0,    # cap on any reopen time from now
    "max_fallbacks": 3,                # shed targets listed per entry
}
_MAX_ENTRIES = 1000
_MAX_COUNT = 1e12
_MAX_ID = 128
_HEARTBEAT_STATES = ("healthy", "degraded", "down", "unknown")


def _num(value):
    """Finite non-bool number as float, else None. Counts capped huge-safe."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except (OverflowError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _count(value):
    out = _num(value)
    if out is None or out < 0:
        return None
    return min(out, _MAX_COUNT)


def _clean_id(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > _MAX_ID:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return None
    return text


def _entry_id(entry, key=None):
    if isinstance(entry, dict):
        provider = _clean_id(entry.get("provider"))
        model = _clean_id(entry.get("model")) or _clean_id(entry.get("id"))
        if provider and model:
            joined = f"{provider}/{model}"
            return joined if len(joined) <= _MAX_ID else None
        for field in ("key", "name", "provider", "model", "id"):
            found = _clean_id(entry.get(field))
            if found:
                return found
    return _clean_id(key)


def _proven_free(entry):
    # Exact True only: a truthy string/1 from a hostile snapshot is not proof.
    return any(entry.get(field) is True
               for field in ("proven_free", "free_verified", "zero_cost_proven"))


def _window(ledger):
    """(attempts, failures, source) from recent > today > cumulative."""
    for source, window in (("recent", ledger.get("recent")),
                           ("today", ledger.get("today"))):
        if isinstance(window, dict):
            got = _window_counts(window)
            if got is not None:
                return got[0], got[1], source, got[2]
    got = _window_counts(ledger)
    if got is not None:
        return got[0], got[1], "cumulative", got[2]
    return None, None, None, False


def _window_counts(window):
    attempts = _count(window.get("attempts"))
    if attempts is None:
        attempts = _count(window.get("requests"))
    successes = _count(window.get("successes"))
    failures = _count(window.get("failures"))
    inconsistent = False
    if attempts is None and successes is not None and failures is not None:
        attempts = min(successes + failures, _MAX_COUNT)
    if attempts is None:
        return None
    if failures is None and successes is not None:
        if successes > attempts:
            inconsistent = True
            successes = attempts
        failures = attempts - successes
    if failures is None:
        return None
    if failures > attempts:
        inconsistent = True
        failures = attempts
    return attempts, failures, inconsistent


def _timestamp(value, now, flags):
    ts = _num(value)
    if ts is None or ts < 0:
        return None
    if ts > now:
        flags.add("future_timestamp")
        return now  # clamp: a future stamp proves neither freshness nor age
    return ts


def _validate_config(config):
    cfg = dict(DEFAULTS)
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(map(str, unknown))}")
        cfg.update(config)
    for key, value in cfg.items():
        num = _num(value)
        if num is None:
            raise ValueError(f"config {key} must be a finite number")
        cfg[key] = num
    if cfg["min_samples"] < 1 or cfg["consecutive_failure_threshold"] < 1:
        raise ValueError("sample/failure thresholds must be >= 1")
    if not 0 < cfg["error_rate_threshold"] <= 1:
        raise ValueError("error_rate_threshold must be in (0, 1]")
    for key in ("stale_success_seconds", "cooldown_seconds",
                "max_cooldown_seconds", "max_fallbacks"):
        if cfg[key] < 0:
            raise ValueError(f"config {key} must be >= 0")
    cfg["max_fallbacks"] = int(cfg["max_fallbacks"])
    return cfg


def _entries(snapshot):
    """Normalise snapshot to [(key, entry)] plus a truncated flag."""
    if isinstance(snapshot, dict):
        raw = snapshot.get("providers", snapshot.get("models"))
        if raw is None:
            # Mapping of id -> entry (but not a single entry dict).
            if any(k in snapshot for k in ("provider", "model", "ledger")):
                raw = [snapshot]
            else:
                raw = snapshot
    else:
        raw = snapshot
    if isinstance(raw, dict):
        pairs = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        pairs = [(None, item) for item in raw]
    else:
        return [], False
    return pairs[:_MAX_ENTRIES], len(pairs) > _MAX_ENTRIES


def _assess(key, entry, now, cfg):
    flags = set()
    reasons = []
    if not isinstance(entry, dict):
        entry = {}
        flags.add("unknown")
    ident = _entry_id(entry, key)
    if ident is None:
        flags.add("unknown")
    ledger = entry.get("ledger") if isinstance(entry.get("ledger"), dict) else entry
    attempts, failures, source, inconsistent = _window(ledger)
    if inconsistent:
        flags.add("inconsistent_counts")
    error_rate = (failures / attempts) if attempts else None

    consecutive = None
    for field in ("consecutive_failures", "failure_streak", "consecutive_errors"):
        consecutive = _count(entry.get(field))
        if consecutive is not None:
            break
    rate_limit_streak = _count(entry.get("rate_limit_streak"))

    last_success = _timestamp(
        ledger.get("last_success_at", ledger.get("last_success")), now, flags)
    last_failure = _timestamp(
        ledger.get("last_failure_at", ledger.get("last_failure")), now, flags)
    last_success_age = (now - last_success) if last_success is not None else None

    cooldown_until = None
    cooldown_expired = False
    cooldown = entry.get("cooldown")
    if isinstance(cooldown, dict):
        raw_until = _num(cooldown.get("until"))
    else:
        raw_until = _num(entry.get("cooldown_until"))
    if raw_until is not None and raw_until >= 0:
        cap = now + cfg["max_cooldown_seconds"]
        if raw_until > cap:
            flags.add("cooldown_capped")
        if raw_until > now:
            cooldown_until = min(raw_until, cap)
        elif last_success is None or last_success < raw_until:
            cooldown_expired = True  # no success since: probe before traffic

    heartbeat = entry.get("heartbeat")
    hb_status = None
    if isinstance(heartbeat, dict):
        hb_status = heartbeat.get("status")
        _timestamp(heartbeat.get("ts"), now, flags)
    elif isinstance(heartbeat, str):
        hb_status = heartbeat
    hb_status = hb_status.lower() if isinstance(hb_status, str) else None
    if hb_status not in _HEARTBEAT_STATES:
        hb_status = None

    known = any(v is not None for v in (
        attempts, consecutive, last_success, last_failure, cooldown_until,
        hb_status)) or cooldown_expired
    if not known:
        flags.add("unknown")

    thin = attempts is not None and attempts < cfg["min_samples"]
    if thin:
        flags.add("thin_sample")

    tripped = False
    if not thin and attempts is not None and attempts >= cfg["min_samples"]:
        if error_rate is not None and error_rate >= cfg["error_rate_threshold"]:
            tripped = True
            reasons.append("error_rate")
        streak = max(consecutive or 0, rate_limit_streak or 0)
        if streak >= cfg["consecutive_failure_threshold"]:
            tripped = True
            reasons.append("consecutive_failures")
        stale = (last_failure is not None and last_success is not None
                 and last_success_age >= cfg["stale_success_seconds"]
                 and last_failure > last_success)
        if stale and failures:
            tripped = True
            reasons.append("stale_success")
    if hb_status == "down":
        tripped = True
        reasons.append("heartbeat_down")
    elif hb_status == "degraded":
        flags.add("heartbeat_degraded")
    elif hb_status == "unknown" and attempts is None:
        flags.add("unknown")

    # Reopen time: an active store cooldown is authoritative; otherwise a
    # statistical trip reopens one cooldown after the last failure (or now).
    reopen_at = None
    if cooldown_until is not None:
        reasons.append("cooldown")
        reopen_at = cooldown_until
    elif tripped:
        base = now if "heartbeat_down" in reasons else \
            (last_failure if last_failure is not None else now)
        reopen_at = min(base + cfg["cooldown_seconds"],
                        now + cfg["max_cooldown_seconds"])

    if "unknown" in flags and not tripped and cooldown_until is None:
        state = "open"  # open-for-safety, flagged unknown above
        reasons.append("unknown_state")
        reopen_at = min(now + cfg["cooldown_seconds"],
                        now + cfg["max_cooldown_seconds"])
    elif reopen_at is not None and now < reopen_at:
        state = "open"
    elif tripped or cooldown_until is not None or cooldown_expired or (
            reopen_at is not None and reasons):
        state = "half_open"
        if cooldown_expired and "cooldown" not in reasons:
            reasons.append("cooldown_expired")
        if reopen_at is None:
            reopen_at = min(raw_until, now) if cooldown_expired else now
    else:
        state = "closed"
        reopen_at = None

    proven_free = _proven_free(entry)
    probe_allowed = state == "half_open" and proven_free
    if state == "half_open" and not proven_free:
        flags.add("probe_blocked_not_proven_free")

    fallbacks = entry.get("fallbacks")
    declared = []
    if isinstance(fallbacks, (list, tuple)):
        for item in fallbacks[:_MAX_ENTRIES]:
            fid = _entry_id(item) if isinstance(item, dict) else _clean_id(item)
            if fid and fid != ident and fid not in declared:
                declared.append(fid)

    return {
        "id": ident,
        "state": state,
        "unknown": "unknown" in flags,
        "proven_free": proven_free,
        "reasons": sorted(set(reasons)),
        "flags": sorted(flags),
        "attempts": attempts,
        "failures": failures,
        "error_rate": round(error_rate, 6) if error_rate is not None else None,
        "window": source,
        "consecutive_failures": consecutive,
        "last_success_age_seconds": (
            round(last_success_age, 3) if last_success_age is not None else None),
        "heartbeat": hb_status,
        "reopen_at": round(reopen_at, 3) if reopen_at is not None else None,
        "retry_after_seconds": (
            round(max(0.0, reopen_at - now), 3) if reopen_at is not None else None),
        "probe_allowed": probe_allowed,
        "probe_count": 1 if probe_allowed else 0,
        "shed_to": [],  # filled once every verdict is known
        "_declared_fallbacks": declared,
    }


def plan_circuit_breakers(snapshot, now=None, config=None):
    """Plan breaker verdicts/probes/shed targets from a plain-dict snapshot.

    Executes nothing and touches no network.  Raises ValueError only for an
    unusable ``now``/``config``; hostile snapshot content fails safe instead.
    """
    cfg = _validate_config(config)
    if now is None:
        now = time.time()
    now = _num(now)
    if now is None or now < 0:
        raise ValueError("now must be a finite non-negative timestamp")

    pairs, truncated = _entries(snapshot)
    assessed, seen, duplicates = [], set(), 0
    for key, entry in pairs:
        row = _assess(key, entry, now, cfg)
        if row["id"] is not None:
            if row["id"] in seen:
                duplicates += 1
                continue
            seen.add(row["id"])
        assessed.append(row)

    # Shed targets: declared fallbacks first (routing preference order),
    # else the healthiest closed proven-free entries.  Open/half-open/
    # unknown/unproven entries never receive shed traffic.
    by_id = {row["id"]: row for row in assessed if row["id"] is not None}
    healthy = sorted(
        (r for r in assessed
         if r["state"] == "closed" and r["proven_free"] and r["id"]),
        key=lambda r: (r["error_rate"] if r["error_rate"] is not None else 0.0,
                       r["id"]))
    for row in assessed:
        declared = row.pop("_declared_fallbacks")
        if row["state"] == "closed":
            continue
        targets = [fid for fid in declared
                   if fid in by_id and by_id[fid]["state"] == "closed"
                   and by_id[fid]["proven_free"]]
        if not targets:
            targets = [r["id"] for r in healthy if r["id"] != row["id"]]
        row["shed_to"] = targets[:cfg["max_fallbacks"]]

    # Half-open probe order: earliest reopen first, then lowest error rate,
    # then freshest success.  One probe each, proven-free only.
    probes = sorted(
        (r for r in assessed if r["probe_allowed"]),
        key=lambda r: (r["reopen_at"] or 0.0,
                       r["error_rate"] if r["error_rate"] is not None else 1.0,
                       r["last_success_age_seconds"]
                       if r["last_success_age_seconds"] is not None else math.inf,
                       r["id"] or ""))
    counts = {state: sum(1 for r in assessed if r["state"] == state)
              for state in ("closed", "open", "half_open")}
    counts["unknown"] = sum(1 for r in assessed if r["unknown"])
    counts["total"] = len(assessed)
    if not assessed:
        verdict = "empty"
    elif counts["closed"] == 0:
        verdict = "all_open"
    elif counts["open"] or counts["half_open"]:
        verdict = "degraded"
    else:
        verdict = "ok"
    return {
        "now": round(now, 3),
        "verdict": verdict,
        "counts": counts,
        "duplicates_ignored": duplicates,
        "truncated": truncated,
        "providers": assessed,
        "probe_order": [r["id"] for r in probes],
        "shed_targets": [r["id"] for r in healthy],
    }


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant {value} is not accepted")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="circuit_breaker_flow",
        description="Offline circuit-breaker planner: read a JSON snapshot, "
                    "print verdicts/probe order/shed targets. Executes nothing.")
    parser.add_argument("path", nargs="?", default="-",
                        help="snapshot JSON file, or - for stdin (default)")
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds to plan at (default: current time)")
    for key in DEFAULTS:
        parser.add_argument(f"--{key.replace('_', '-')}", type=float, default=None)
    args = parser.parse_args(argv)
    config = {key: getattr(args, key) for key in DEFAULTS
              if getattr(args, key) is not None}
    try:
        text = sys.stdin.read() if args.path == "-" else \
            open(args.path, encoding="utf-8").read()
        snapshot = json.loads(text, parse_constant=_reject_constant)
        plan = plan_circuit_breakers(snapshot, now=args.now, config=config or None)
    except (OSError, ValueError) as exc:
        print(f"circuit_breaker_flow: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
