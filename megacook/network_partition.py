"""Offline network-partition verdict from heartbeat, queue and claim snapshots.

megacook already knows three separate things about the other rigs:

* ``heartbeat`` classifies one peer healthy/degraded/down and warns that a
  partition can make both nodes believe the peer is down (split-brain);
* ``remote_queue`` hands out time-boxed leases, so a partitioned peer may
  still be running a job this node thinks is abandoned;
* ``zc`` records who claimed which item, so a partitioned bot may still own
  work this node is about to duplicate.

Nothing composed those into one answer to "are we partitioned, how bad is
the split-brain risk, and what is safe to do next?".  This module is that
composition.  It is a pure function over plain snapshots (dicts/lists as
``Heartbeat`` state, ``QueueStore.status()`` and zc ``claims.jsonl`` rows
already produce them): no I/O, no network, no clock of its own, and it
*observes only* -- it never claims, steals, expires or takes over anything.
``may_takeover`` is therefore always ``False``; the strongest advice it
gives is to pause claiming, hold live leases, and never steal a lease whose
owner or expiry cannot be proved safe.

Fail-closed rules, matching the modules it reads:

* NaN/Infinity/bool/string timestamps are corrupt, never "healthy" (the
  same trap ``heartbeat.classify_peer`` guards against).
* A peer timestamp further in the future than ``max_skew`` is clock skew,
  classified unknown, not reachable.
* Duplicate peer rows collapse to the *oldest* timestamp, and a corrupt
  duplicate poisons the peer to unknown: a fresh replayed copy must not
  mask a peer that has actually gone silent.
* A lease expiring within ``max_skew`` of ``now`` is *uncertain*, not
  expired: the other node's clock may still consider it live.
* The same job leased to two nodes, or the same item open-claimed by two
  bots, is a conflict and high split-brain risk even if every peer is
  reachable.
* Owners that match neither ``self_node`` nor a known peer are unknown
  owners.  Callers should use one id space across heartbeat node ids,
  queue node names and zc bot names; an unmatched id is treated
  conservatively as unknown, never as reachable.
* Oversized or wrongly-typed inputs yield ``verdict="unknown"`` with
  claiming paused, rather than a silently truncated answer.

Defaults mirror the shipped heartbeat config (15s interval, miss at 3,
down at 6, 60s max skew) and zc's 48h claim window.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

# A rig has a handful of peers and at most a few live leases/claims; these
# caps are generous headroom that still stops a corrupt snapshot making the
# verdict quadratic or unbounded.
MAX_PEERS = 1000
MAX_LEASES = 10000
MAX_CLAIMS = 10000
MAX_ID_LEN = 256
# 2100-01-01 UTC, same sanity ceiling heartbeat puts on a peer timestamp.
_MAX_TS = 4102444800.0

DEFAULT_STALE_AFTER = 45.0    # heartbeat interval 15s * miss_threshold 3
DEFAULT_LOST_AFTER = 90.0     # heartbeat interval 15s * down_threshold 6
DEFAULT_MAX_SKEW = 60.0       # heartbeat max_skew_seconds
DEFAULT_CLAIM_WINDOW = 48 * 3600.0  # zc CLAIM_WINDOW_SECONDS


def _finite(value):
    """float(value) for a non-bool finite int/float in range, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _timestamp(value):
    """Epoch seconds from a number or an ISO-8601 string, else None.

    remote_queue and zc emit ``...Z`` strings; an offset-aware ISO string is
    also accepted.  A naive datetime string is refused -- guessing its zone
    is how a lease looks expired hours early.
    """
    number = _finite(value)
    if number is not None:
        return number if 0 <= number <= _MAX_TS else None
    if not isinstance(value, str) or len(value) > 64:
        return None
    text = value.strip()
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
        return parsed.replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    stamp = parsed.timestamp()
    return stamp if 0 <= stamp <= _MAX_TS else None


def _ident(value):
    """A short, printable, surrogate-free identifier string, else None."""
    if not isinstance(value, str) or not value or len(value) > MAX_ID_LEN:
        return None
    if value != value.strip() or any(
            ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF
            for ch in value):
        return None
    return value


def _rows(value, cap):
    """(list, error) -- value must be a list/tuple within the cap."""
    if value is None:
        return [], None
    if not isinstance(value, (list, tuple)):
        return [], "invalid_input"
    if len(value) > cap:
        return [], "input_too_large"
    return list(value), None


def _classify_peers(rows, self_node, now, stale_after, lost_after, max_skew,
                    reasons):
    """node -> reachable|stale|lost|unknown, duplicates resolved safely."""
    seen = {}  # node -> [oldest_valid_ts or None, corrupt_bool, takeover...]
    for row in rows:
        if not isinstance(row, dict):
            reasons.add("corrupt_peer")
            continue
        node = _ident(row.get("node_id") or row.get("peer_id")
                      or row.get("node") or row.get("id"))
        if node is None:
            reasons.add("corrupt_peer")
            continue
        if node == self_node:
            reasons.add("self_peer_ignored")
            continue
        raw_ts = None
        for key in ("last_ts", "last_peer_ts", "ts", "last_seen_ts"):
            if key in row:
                raw_ts = row[key]
                break
        ts = _timestamp(raw_ts)
        entry = seen.setdefault(node, {"ts": None, "corrupt": False,
                                       "primary": False, "enabled": False})
        if ts is None:
            entry["corrupt"] = True
        elif entry["ts"] is None or ts < entry["ts"]:
            entry["ts"] = ts
        # Dual-takeover evidence survives on any copy of the row.
        status = row.get("status") if isinstance(row.get("status"), dict) else {}
        priority = row.get("takeover_priority", status.get("takeover_priority"))
        enabled = row.get("takeover_enabled", status.get("takeover_enabled"))
        if priority == "primary":
            entry["primary"] = True
        if enabled is True:
            entry["enabled"] = True
    peers = {}
    takeover_peers = {"primary": [], "enabled": []}
    for node, entry in seen.items():
        for kind in takeover_peers:
            if entry[kind]:
                takeover_peers[kind].append(node)
        if entry["corrupt"] or entry["ts"] is None:
            peers[node] = "unknown"
            reasons.add("corrupt_peer")
            continue
        age = now - entry["ts"]
        if age < -max_skew:
            peers[node] = "unknown"
            reasons.add("clock_skew")
        elif age <= stale_after:
            peers[node] = "reachable"
        elif age <= lost_after:
            peers[node] = "stale"
        else:
            peers[node] = "lost"
    return peers, takeover_peers


def _classify_leases(rows, now, max_skew, reasons):
    """job_id -> {state: live|uncertain|expired|unknown, owners: set}."""
    leases = {}
    for row in rows:
        if not isinstance(row, dict):
            reasons.add("corrupt_lease")
            continue
        nested = row.get("lease") if isinstance(row.get("lease"), dict) else {}
        # A raw queue job that is not leased carries no lease to judge.
        if "state" in row and row.get("state") != "leased" and not nested:
            continue
        job = _ident(row.get("job_id") or row.get("id"))
        if job is None:
            reasons.add("corrupt_lease")
            continue
        owner = _ident(row.get("node") or nested.get("node")
                       or row.get("lease_node"))
        until = None
        corrupt_until = False
        for source in (row, nested):
            for key in ("lease_until_ts", "lease_until", "until_ts"):
                if key in source:
                    parsed = _timestamp(source[key])
                    if parsed is None:
                        corrupt_until = True
                    elif until is None or parsed < until:
                        until = parsed
        if corrupt_until:
            until = None
        if until is None or owner is None:
            state = "unknown"
            reasons.add("corrupt_lease")
        elif until > now + max_skew:
            state = "live"
        elif until < now - max_skew:
            state = "expired"
        else:
            state = "uncertain"
        entry = leases.setdefault(job, {"states": set(), "owners": set()})
        entry["states"].add(state)
        if owner is not None:
            entry["owners"].add(owner)
    out = {}
    for job, entry in leases.items():
        # Exact duplicates dedupe; disagreeing copies are a conflict, and a
        # conflicted/unknown lease is never treated as expired/stealable.
        if len(entry["owners"]) > 1 or len(entry["states"]) > 1:
            state = "conflicting"
            reasons.add("lease_conflict")
        else:
            state = next(iter(entry["states"]))
        out[job] = {"state": state, "owners": entry["owners"]}
    return out


def _classify_claims(rows, now, max_skew, claim_window, reasons):
    """Open zc claims: latest line per (item, bot), done sticky in window.

    Returns (open: item -> {bots}, corrupt_count).  Mirrors zc._guard_block:
    a ``done`` inside the window closes the item for everyone, and a later
    release by the same bot closes only that bot's claim.
    """
    latest = {}   # (item, bot) -> (ts, status)
    done = set()
    corrupt = 0
    for row in rows:
        if not isinstance(row, dict):
            corrupt += 1
            continue
        bot = _ident(row.get("bot"))
        item = _ident(row.get("item"))
        status = row.get("status")
        ts = _timestamp(row.get("ts"))
        if bot is None or item is None or status not in (
                "claimed", "done", "released") or ts is None \
                or ts > now + max_skew:
            corrupt += 1
            continue
        if now - ts > claim_window:
            continue  # outside zc's 48h window: history, not an open claim
        if status == "done":
            done.add(item)
        key = (item, bot)
        if key not in latest or ts >= latest[key][0]:
            latest[key] = (ts, status)
    open_claims = {}
    for (item, bot), (_ts, status) in latest.items():
        if status == "claimed" and item not in done:
            open_claims.setdefault(item, set()).add(bot)
    if corrupt:
        reasons.add("corrupt_claim")
    return open_claims, corrupt


def partition_verdict(*, self_node, now, peers=(), leases=(), claims=(),
                      stale_after=DEFAULT_STALE_AFTER,
                      lost_after=DEFAULT_LOST_AFTER,
                      max_skew=DEFAULT_MAX_SKEW,
                      claim_window=DEFAULT_CLAIM_WINDOW,
                      self_takeover_priority=None,
                      self_takeover_enabled=False):
    """Compose peer/lease/claim snapshots into one partition verdict.

    Returns a JSON-safe dict (see module docstring).  Never raises on bad
    snapshot data and never mutates its inputs; invalid top-level arguments
    fail closed to ``verdict="unknown"`` with claiming paused.
    """
    reasons = set()
    self_id = _ident(self_node)
    now_value = _timestamp(now)
    stale = _finite(stale_after)
    lost = _finite(lost_after)
    skew = _finite(max_skew)
    window = _finite(claim_window)
    peer_rows, err = _rows(peers, MAX_PEERS)
    lease_rows, err2 = _rows(leases, MAX_LEASES)
    claim_rows, err3 = _rows(claims, MAX_CLAIMS)
    for error in (err, err2, err3):
        if error:
            reasons.add(error)
    valid = (
        self_id is not None and now_value is not None
        and stale is not None and lost is not None and skew is not None
        and window is not None
        and 0 < stale <= lost and skew >= 0 and window > 0
        and not reasons.intersection({"invalid_input", "input_too_large"}))
    if not valid:
        reasons.add("invalid_input" if "input_too_large" not in reasons
                    else "input_too_large")
        return _result("unknown", "unknown", reasons, {}, {}, {}, 0,
                       pause=True)

    peer_state, takeover_peers = _classify_peers(
        peer_rows, self_id, now_value, stale, lost, skew, reasons)
    lease_state = _classify_leases(lease_rows, now_value, skew, reasons)
    open_claims, corrupt_claims = _classify_claims(
        claim_rows, now_value, skew, window, reasons)

    def owner_class(owner):
        if owner == self_id:
            return "self"
        return peer_state.get(owner, "unknown")

    # ---- verdict from peer reachability alone
    states = set(peer_state.values())
    if not peer_state:
        verdict = "unknown"
        reasons.add("no_peers")
    elif states == {"reachable"}:
        verdict = "connected"
    elif states <= {"reachable", "stale"}:
        # Someone is reachable, or everyone was seen recently: degraded,
        # not yet evidence of a partition.
        verdict = "degraded"
    elif states == {"unknown"}:
        verdict = "unknown"
    elif "reachable" in states or "stale" in states:
        # Part of the fleet is (or recently was) visible and part is
        # lost/unknown: the classic partition shape.
        verdict = "partitioned"
    else:
        verdict = "isolated"

    # ---- cross-check leases and claims against reachability
    lease_view = {"live": [], "uncertain": [], "expired": [], "unknown": [],
                  "conflicting": [], "held_by_self": [],
                  "held_by_unreachable": [], "held_by_unknown": []}
    foreign_live = False
    for job, entry in lease_state.items():
        lease_view[entry["state"]].append(job)
        if entry["state"] == "expired":
            continue
        classes = {owner_class(owner) for owner in entry["owners"]}
        if not entry["owners"]:
            classes = {"unknown"}
        if classes == {"self"}:
            lease_view["held_by_self"].append(job)
        else:
            foreign_live = True
            if classes & {"lost", "stale"}:
                lease_view["held_by_unreachable"].append(job)
            if classes & {"unknown"} or entry["state"] in (
                    "unknown", "conflicting"):
                lease_view["held_by_unknown"].append(job)

    claim_view = {"open": sorted(open_claims),
                  "conflicting": sorted(
                      item for item, bots in open_claims.items()
                      if len(bots) > 1),
                  "by_unreachable": [], "by_unknown": [],
                  "corrupt": corrupt_claims}
    foreign_claim = False
    for item, bots in open_claims.items():
        classes = {owner_class(bot) for bot in bots}
        if classes != {"self"}:
            foreign_claim = True
        if classes & {"lost", "stale"}:
            claim_view["by_unreachable"].append(item)
        if "unknown" in classes:
            claim_view["by_unknown"].append(item)
    claim_view["by_unreachable"].sort()
    claim_view["by_unknown"].sort()
    for key in lease_view:
        lease_view[key].sort()

    # Same arbitration as heartbeat._arbitrate_takeover: both primary, or
    # both takeover-enabled.  One side primary + the other merely enabled
    # is the intended configuration, not a conflict.
    dual_takeover = (
        (self_takeover_priority == "primary" and takeover_peers["primary"])
        or (self_takeover_enabled is True and takeover_peers["enabled"]))
    if dual_takeover:
        reasons.add("dual_takeover")
    if lease_view["conflicting"]:
        reasons.add("lease_conflict")
    if claim_view["conflicting"]:
        reasons.add("claim_conflict")

    # ---- split-brain risk
    if dual_takeover or lease_view["conflicting"] \
            or claim_view["conflicting"] \
            or lease_view["held_by_unreachable"] \
            or lease_view["held_by_unknown"] \
            or claim_view["by_unreachable"] \
            or (claim_view["by_unknown"] and verdict != "connected"):
        risk = "high"
    elif verdict in ("partitioned", "isolated") or corrupt_claims \
            or lease_view["unknown"] or lease_view["uncertain"]:
        risk = "medium"
    elif verdict == "degraded":
        risk = "low"
    elif verdict == "unknown":
        risk = "unknown" if (foreign_live or foreign_claim) else "low"
    else:
        risk = "none"

    pause = (
        verdict in ("partitioned", "isolated")
        or risk == "high"
        or corrupt_claims > 0
        or bool(lease_view["unknown"] or lease_view["conflicting"])
        or (verdict == "unknown" and (foreign_live or foreign_claim)))
    return _result(verdict, risk, reasons, peer_state, lease_view,
                   claim_view, corrupt_claims, pause=pause)


def _result(verdict, risk, reasons, peer_state, lease_view, claim_view,
            corrupt_claims, *, pause):
    peers = {"reachable": [], "stale": [], "lost": [], "unknown": []}
    for node, state in peer_state.items():
        peers[state].append(node)
    for key in peers:
        peers[key].sort()
    lease_view = lease_view or {
        "live": [], "uncertain": [], "expired": [], "unknown": [],
        "conflicting": [], "held_by_self": [], "held_by_unreachable": [],
        "held_by_unknown": []}
    claim_view = claim_view or {"open": [], "conflicting": [],
                                "by_unreachable": [], "by_unknown": [],
                                "corrupt": corrupt_claims}
    never_steal = bool(lease_view["unknown"] or lease_view["uncertain"]
                       or lease_view["conflicting"]
                       or lease_view["held_by_unreachable"]
                       or lease_view["held_by_unknown"])
    hold = bool(lease_view["held_by_self"] or lease_view["live"]
                or lease_view["uncertain"])
    actions = []
    if pause:
        actions.append("pause_claiming")
    if hold:
        actions.append("hold_live_leases")
    if never_steal:
        actions.append("never_steal_unknown_leases")
    actions.append("observe_only")
    return {
        "verdict": verdict,
        "split_brain_risk": risk,
        "peers": peers,
        "leases": lease_view,
        "claims": claim_view,
        "safe_actions": {
            "pause_claiming": pause,
            "hold_live_leases": hold,
            "never_steal_unknown_leases": never_steal,
            "may_claim_new_work": not pause,
            # Observes only: this module never authorises a takeover.
            "may_takeover": False,
        },
        "recommended_actions": actions,
        "reasons": sorted(reasons),
        "counts": {
            "peers": len(peer_state),
            "reachable": len(peers["reachable"]),
            "stale": len(peers["stale"]),
            "lost": len(peers["lost"]),
            "unknown_peers": len(peers["unknown"]),
            "live_leases": len(lease_view["live"]),
            "open_claims": len(claim_view["open"]),
        },
        "observes_only": True,
    }


def verdict_from_snapshots(*, self_node, now, heartbeat=None,
                           queue_status=None, claims=(), **kwargs):
    """Adapt the shapes the existing modules already produce.

    ``heartbeat``: a mapping with ``peer_id``/``last_peer_ts`` (Heartbeat
    state) or a list of such peer rows.  ``queue_status``:
    ``QueueStore.status()`` output (its ``active`` rows) or a bare lease
    list.  ``claims``: zc ``claims.jsonl`` rows.  Anything else is passed
    through to :func:`partition_verdict`, which fails closed on it.
    """
    if isinstance(heartbeat, dict):
        peers = [heartbeat] if heartbeat else []
    else:
        peers = heartbeat if heartbeat is not None else []
    if isinstance(queue_status, dict):
        leases = queue_status.get("active", [])
    else:
        leases = queue_status if queue_status is not None else []
    return partition_verdict(self_node=self_node, now=now, peers=peers,
                             leases=leases, claims=claims, **kwargs)
