"""Offline session-affinity planner: stick or rebalance, execute nothing.

Composes existing signals without touching the network, disk, router or
cache: peer freshness comes from :func:`megacook.heartbeat.classify_peer`,
task eligibility from :func:`megacook.routing.provider_allows`, and cache
warmth is caller-supplied *shared* warm-entry counts per model (the shape a
``ResponseCache.snapshot()``-style count reduces to; private entries must
already be excluded by the caller, mirroring cache-key trust isolation).

Inputs and outputs carry ids and counts only -- never message content,
prompts, cache keys or secrets.  Extra input fields are ignored and never
echoed.  The result is a plan for an operator/caller to apply elsewhere;
this module moves nothing itself.

Decision rules, in order:

* Private sessions (``private=True`` or a non-``public`` ``trust``) are
  pinned: never moved, never assigned elsewhere, warmth never counted.
* A session on a healthy, non-overloaded peer that serves its model stays,
  warm cache or not -- cold alone never causes thrash.
* ``degraded`` peers (missed heartbeats): warm sessions stick (a transient
  miss should not forfeit a warm cache), cold sessions rebalance.
* ``down``/``unknown``/missing peers, a model the peer no longer serves, or
  a provider routing disallows for the task: rebalance.
* Overloaded peers shed only the excess above the overload threshold,
  coldest sessions first, so warm sessions keep their cache where possible.
* Targets must be healthy, serve the model, pass routing, not be
  overloaded, and have capacity for the projected load (planned moves are
  accounted sequentially, so a plan never overfills a target).  Warmest
  shared cache wins, then lowest load ratio, then peer id (deterministic).
* With no eligible target the session holds in place rather than moving
  somewhere stale or overloaded.
"""
from __future__ import annotations

import math

from .heartbeat import classify_peer
from .routing import provider_allows

MAX_SESSIONS = 10_000
MAX_PEERS = 1_000
MAX_ID_LEN = 256


def _id(value, what):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string id")
    if len(value) > MAX_ID_LEN or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{what} is not a valid id")
    return value


def _count(value, what):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{what} must be a non-negative integer count")
    return value


def _finite(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return float(value)


def _parse_peers(peers, now, interval, miss, down, overload_fraction):
    if not isinstance(peers, (list, tuple)) or len(peers) > MAX_PEERS:
        raise ValueError("peers must be a list of at most 1000 entries")
    parsed = {}
    for raw in peers:
        if not isinstance(raw, dict):
            raise ValueError("each peer must be an object")
        peer_id = _id(raw.get("peer_id"), "peer_id")
        if peer_id in parsed:
            raise ValueError(f"duplicate peer_id: {peer_id}")
        capacity = _count(raw.get("capacity"), "capacity")
        if capacity == 0:
            raise ValueError("capacity must be positive")
        load = _count(raw.get("load", 0), "load")
        models_raw = raw.get("models") or []
        if not isinstance(models_raw, (list, tuple)):
            raise ValueError("models must be a list of model ids")
        models = {_id(m, "model") for m in models_raw}
        warm_raw = raw.get("shared_warm_cache_entries_by_model") or {}
        if not isinstance(warm_raw, dict):
            raise ValueError("shared_warm_cache_entries_by_model must be an object")
        warm = {_id(m, "model"): _count(n, "warm cache entries")
                for m, n in warm_raw.items()}
        last = raw.get("last_heartbeat_ts")
        if last is not None:
            last = _finite(last, "last_heartbeat_ts")
        parsed[peer_id] = {
            "peer_id": peer_id, "capacity": capacity, "load": load,
            "models": models, "warm": warm,
            # A far-future timestamp is unverified/skewed: fail closed
            # rather than classify_peer's negative-age "healthy".
            "status": ("down" if last is not None and last > now + interval
                       else classify_peer(last, now, interval, miss, down)),
            "overload_fraction": overload_fraction,
        }
    return parsed


def _overloaded(peer):
    return peer["load"] / peer["capacity"] >= peer["overload_fraction"]


def _parse_sessions(sessions):
    if not isinstance(sessions, (list, tuple)) or len(sessions) > MAX_SESSIONS:
        raise ValueError("sessions must be a list of at most 10000 entries")
    parsed, seen = [], set()
    for raw in sessions:
        if not isinstance(raw, dict):
            raise ValueError("each session must be an object")
        session_id = _id(raw.get("session_id"), "session_id")
        if session_id in seen:
            raise ValueError(f"duplicate session_id: {session_id}")
        seen.add(session_id)
        peer_id = raw.get("peer_id")
        if peer_id is not None:
            peer_id = _id(peer_id, "peer_id")
        private = raw.get("private", False)
        if not isinstance(private, bool):
            raise ValueError("private must be a boolean")
        trust = raw.get("trust", "public")
        if not isinstance(trust, str) or not trust.strip():
            raise ValueError("trust must be a non-empty string")
        # Fail closed: anything not explicitly public is treated private.
        private = private or trust.strip().lower() != "public"
        opt_out = raw.get("cache_opt_out", False)
        if not isinstance(opt_out, bool):
            raise ValueError("cache_opt_out must be a boolean")
        parsed.append({
            "session_id": session_id, "peer_id": peer_id,
            "model": _id(raw.get("model"), "model"),
            "private": private, "cache_opt_out": opt_out,
        })
    return parsed


def _routing_allows(cfg, model, task):
    if cfg is None:
        return True
    provider, sep, _ = model.partition("/")
    if not sep or not provider:
        return False  # cannot prove eligibility for an unqualified model
    try:
        return bool(provider_allows(cfg, provider, task))
    except Exception:
        return False  # malformed cfg fails closed, never open


def _warm(peer, session):
    if peer is None or session["private"] or session["cache_opt_out"]:
        return 0
    return peer["warm"].get(session["model"], 0)


def _best_target(session, peers, cfg, task, exclude):
    candidates = []
    for peer in peers.values():
        if peer["peer_id"] == exclude or peer["status"] != "healthy":
            continue
        if session["model"] not in peer["models"]:
            continue
        if _overloaded(peer) or peer["load"] + 1 > peer["capacity"]:
            continue
        if not _routing_allows(cfg, session["model"], task):
            continue
        candidates.append(peer)
    if not candidates:
        return None
    return min(candidates, key=lambda p: (
        -_warm(p, session), p["load"] / p["capacity"], p["peer_id"]))


def plan_session_affinity(sessions, peers, *, now, heartbeat_interval=30.0,
                          miss_threshold=2, down_threshold=4,
                          overload_fraction=0.9, cfg=None, task="chat"):
    """Return a stick/rebalance plan.  Pure: inputs are not mutated."""
    now = _finite(now, "now")
    interval = _finite(heartbeat_interval, "heartbeat_interval")
    miss = _finite(miss_threshold, "miss_threshold")
    down = _finite(down_threshold, "down_threshold")
    overload = _finite(overload_fraction, "overload_fraction")
    if interval <= 0 or miss < 0 or down < miss:
        raise ValueError("heartbeat thresholds are invalid")
    if not 0 < overload <= 1:
        raise ValueError("overload_fraction must be in (0, 1]")
    if cfg is not None and not isinstance(cfg, dict):
        raise ValueError("cfg must be an object or None")
    task = _id(task, "task")

    peer_map = _parse_peers(peers, now, interval, miss, down, overload)
    parsed = _parse_sessions(sessions)

    # Decide who *wants* to move first; overload shedding is rationed below.
    wants = {}  # session_id -> reason
    for s in parsed:
        if s["private"]:
            continue
        peer = peer_map.get(s["peer_id"]) if s["peer_id"] else None
        if s["peer_id"] is None:
            wants[s["session_id"]] = "unassigned"
        elif peer is None:
            wants[s["session_id"]] = "peer_unknown"
        elif not _routing_allows(cfg, s["model"], task):
            wants[s["session_id"]] = "routing_disallowed"
        elif s["model"] not in peer["models"]:
            wants[s["session_id"]] = "model_unavailable"
        elif peer["status"] in ("down", "unknown"):
            wants[s["session_id"]] = f"peer_{peer['status']}"
        elif peer["status"] == "degraded" and _warm(peer, s) == 0:
            wants[s["session_id"]] = "peer_degraded_cold"
        elif _overloaded(peer):
            wants[s["session_id"]] = "peer_overloaded"

    # Overload: shed only the excess, coldest first.  Sessions that must
    # move for other reasons already reduce the source load when planned.
    shed = set()
    for peer in peer_map.values():
        if not _overloaded(peer):
            continue
        excess = peer["load"] - math.ceil(overload * peer["capacity"]) + 1
        # load/capacity >= overload  =>  shedding `excess` drops below it.
        movers = [s for s in parsed
                  if s["peer_id"] == peer["peer_id"]
                  and wants.get(s["session_id"]) == "peer_overloaded"]
        movers.sort(key=lambda s: (_warm(peer, s), s["session_id"]))
        shed.update(s["session_id"] for s in movers[:max(excess, 0)])

    decisions = []
    # Deterministic allocation: must-move sessions claim target capacity
    # before discretionary overload shedding; ties by session id.
    priority = {"peer_down": 0, "peer_unknown": 0, "model_unavailable": 1,
                "routing_disallowed": 1, "unassigned": 2,
                "peer_degraded_cold": 3, "peer_overloaded": 4}
    ordered = sorted(parsed, key=lambda s: (
        priority.get(wants.get(s["session_id"]), 5), s["session_id"]))
    for s in ordered:
        peer = peer_map.get(s["peer_id"]) if s["peer_id"] else None
        base = {
            "session_id": s["session_id"], "model": s["model"],
            "from_peer": s["peer_id"], "to_peer": s["peer_id"],
            "peer_status": peer["status"] if peer else "unknown",
            "warm_cache_entries": _warm(peer, s),
            "private": s["private"],
        }
        if s["private"]:
            decisions.append({**base, "action": "hold",
                              "reason": "private_pinned"})
            continue
        reason = wants.get(s["session_id"])
        if reason is None:
            stay_reason = ("stick_degraded_warm"
                           if peer and peer["status"] == "degraded"
                           else "stick_warm" if base["warm_cache_entries"]
                           else "stick_healthy")
            decisions.append({**base, "action": "stay", "reason": stay_reason})
            continue
        if reason == "peer_overloaded" and s["session_id"] not in shed:
            decisions.append({**base, "action": "stay",
                              "reason": "stick_overload_shed_enough"})
            continue
        target = _best_target(s, peer_map, cfg, task, exclude=s["peer_id"])
        if target is None:
            decisions.append({**base, "action": "hold",
                              "reason": "no_eligible_peer",
                              "blocked_reason": reason})
            continue
        if peer is not None and peer["load"] > 0:
            peer["load"] -= 1
        target["load"] += 1
        decisions.append({
            **base,
            "action": "assign" if s["peer_id"] is None else "move",
            "to_peer": target["peer_id"], "reason": reason,
            "warm_cache_entries": _warm(target, s),
        })

    decisions.sort(key=lambda d: d["session_id"])
    by_action, by_reason = {}, {}
    for d in decisions:
        by_action[d["action"]] = by_action.get(d["action"], 0) + 1
        by_reason[d["reason"]] = by_reason.get(d["reason"], 0) + 1
    return {
        "decisions": decisions,
        "summary": {
            "total": len(decisions), "by_action": by_action,
            "by_reason": by_reason,
            "private_pinned": by_reason.get("private_pinned", 0),
            "peers": len(peer_map),
        },
        "executes_nothing": True,
    }
