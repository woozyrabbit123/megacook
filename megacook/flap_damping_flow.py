"""Offline peer flap-damping planner (advisory only).

Composes heartbeat peer history with remote-queue lease shapes, both as
plain dicts, and answers one question per peer: may it claim *new* queue
leases right now, and if not, how long should it be damped before it may?

Nothing here talks to a peer, touches the queue, or revokes anything.
Existing live leases are always reported ``leave_untouched`` -- a flapping
or down peer keeps the leases it already holds until they expire or are
renewed through the normal queue heartbeat; damping only gates new claims.

Input (plain dict)::

    {
      "now": 10000,                       # epoch seconds, required
      "peers": [
        {"peer_id": "rig-a",              # or node_id / node
         "current_state": "healthy",      # heartbeat vocabulary, or up/down
         "transitions": [{"ts": 9000, "state": "up"}, ...],
         "leases": [{"lease_id": "l-1", "node": "rig-a",
                     "lease_until_ts": 10120}]}
      ],
      "jobs": [                           # optional queue shape
        {"id": "job-1", "state": "leased",
         "lease": {"lease_id": "l-2", "node": "rig-a",
                   "lease_until_ts": 10120}}]
    }

Transitions may also be bare timestamps (a toggle whose resulting state
was not recorded).  Repeated same-state entries are one transition, dated
from the first entry of the run.

Model (classic flap damping, stateless): every transition adds
``penalty_per_transition`` to a penalty that decays with
``half_life_seconds``.  The decayed penalty is the flap score.  An up peer
whose score reaches ``suppress_threshold`` is *flapping* and may not claim
new leases; its damping hold is the time for the score to decay to
``reuse_threshold`` (capped at ``max_hold_seconds``, flagged when capped,
meaning "reassess then", not "guaranteed eligible").  An up peer must also
have been continuously up for ``min_up_seconds`` (verdict *stable*,
reason ``stabilising`` while waiting).  A down peer (heartbeat
``degraded`` counts as down) never claims.  Unknown, empty, invalid or
future-dated history, an unknown current state, a last transition that
contradicts the current state, and duplicate peer ids all fail closed:
not eligible, flagged, verdict ``unknown`` (a known-down peer stays
``down``, with the history problem still flagged).

CLI: ``python -m megacook.flap_damping_flow [peers.json|-] [--now TS]``
prints the plan as JSON.  Exit 0 when a plan was produced (ineligible
peers are a finding, not an error), 2 on unreadable/invalid input.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import sys
import time

__all__ = ["FlapDampingError", "plan_flap_damping", "main"]

MAX_TRANSITIONS = 10_000
MAX_INPUT_BYTES = 5 * 1024 * 1024

_DEFAULTS = {
    "half_life_seconds": 300.0,
    "penalty_per_transition": 1.0,
    "suppress_threshold": 3.0,
    "reuse_threshold": 1.5,
    "min_up_seconds": 30.0,
    "max_hold_seconds": 3600.0,
    "window_seconds": 600.0,
    "max_future_skew_seconds": 0.0,
}
# (lower bound exclusive?, upper bound inclusive) per config key.
_BOUNDS = {
    "half_life_seconds": (0.0, 7 * 86400.0),
    "penalty_per_transition": (0.0, 1000.0),
    "suppress_threshold": (0.0, 1000.0),
    "reuse_threshold": (0.0, 1000.0),
    "min_up_seconds": (-1.0, 86400.0),
    "max_hold_seconds": (0.0, 7 * 86400.0),
    "window_seconds": (0.0, 7 * 86400.0),
    "max_future_skew_seconds": (-1.0, 3600.0),
}

_UP = {"up", "healthy", "online", "ok"}
_DOWN = {"down", "offline", "degraded"}


class FlapDampingError(ValueError):
    """Top-level input/config is unusable; no plan can be produced."""


def _finite(value):
    """float(value) for a non-bool finite int/float, else None.

    Strings are never coerced -- same rule as heartbeat._finite_float, so
    a corrupt history cannot install NaN/string timestamps as facts.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _normalise_state(value):
    """'up' / 'down' / 'unknown' from heartbeat or plain vocabulary."""
    if not isinstance(value, str):
        return "unknown"
    state = value.strip().lower()
    if state in _UP:
        return "up"
    if state in _DOWN:
        return "down"
    return "unknown"


def _config(payload):
    raw = {}
    for key in _DEFAULTS:
        if key in payload:
            raw[key] = payload[key]
    nested = payload.get("config")
    if nested is not None:
        if not isinstance(nested, dict):
            raise FlapDampingError("config must be an object")
        unknown = sorted(set(nested) - set(_DEFAULTS))
        if unknown:
            raise FlapDampingError(f"unknown config keys: {', '.join(unknown)}")
        raw.update(nested)
    cfg = {}
    for key, default in _DEFAULTS.items():
        value = _finite(raw[key]) if key in raw else default
        low, high = _BOUNDS[key]
        if value is None or not (low < value <= high):
            raise FlapDampingError(f"{key} must be a finite number in ({low}, {high}]")
        cfg[key] = value
    if cfg["reuse_threshold"] >= cfg["suppress_threshold"]:
        raise FlapDampingError("reuse_threshold must be below suppress_threshold")
    return cfg


def _parse_transitions(raw, now, cfg, flags):
    """Return (kept, valid_count) where kept is [(ts, state|None)] sorted.

    Consecutive same-state entries collapse to the first of the run.
    Any malformed entry poisons the history (flagged, score withheld by
    the caller): partial trust in a corrupt history is how a flapping
    peer would talk its way back into claiming work.
    """
    if raw is None or not isinstance(raw, list) or not raw:
        flags.add("unknown_history")
        return [], 0
    if len(raw) > MAX_TRANSITIONS:
        flags.add("invalid_history")
        flags.add("excessive_history")
        return [], 0
    parsed = []
    for entry in raw:
        state = None
        if isinstance(entry, dict):
            ts_raw = next((entry[k] for k in ("ts", "at", "timestamp")
                           if k in entry), None)
            state_raw = next((entry[k] for k in ("state", "to", "status")
                              if k in entry), None)
            if state_raw is not None:
                state = _normalise_state(state_raw)
                if state == "unknown":
                    flags.add("invalid_history")
                    continue
        else:
            ts_raw = entry
        ts = _finite(ts_raw)
        if ts is None or ts < 0:
            flags.add("invalid_history")
            continue
        if ts > now + cfg["max_future_skew_seconds"]:
            flags.add("invalid_history")
            flags.add("future_transition")
            continue
        if ts > now:
            flags.add("future_within_skew")
            ts = now
        parsed.append((ts, state))
    parsed.sort(key=lambda item: item[0])
    kept = []
    for ts, state in parsed:
        if state is not None and kept and kept[-1][1] == state:
            continue  # same-state repeat: still the original transition
        kept.append((ts, state))
    return kept, len(parsed)


def _lease_entries(raw):
    """Yield lease dicts from a list of leases and/or queue jobs."""
    if not isinstance(raw, list):
        return
    for entry in raw:
        if not isinstance(entry, dict):
            yield None
            continue
        if "lease" in entry:  # queue job shape
            if entry.get("state") != "leased":
                continue
            lease = entry.get("lease")
            yield lease if isinstance(lease, dict) else None
        else:
            yield entry


def _assess_leases(leases, now, flags):
    live, unknown_expiry, expired = [], [], 0
    for lease in leases:
        if lease is None:
            flags.add("invalid_lease")
            unknown_expiry.append({"lease_id": None, "lease_until_ts": None,
                                   "action": "leave_untouched"})
            continue
        lease_id = lease.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id.strip():
            flags.add("invalid_lease")
            lease_id = None
        until = _finite(lease.get("lease_until_ts"))
        if until is None or until < 0:
            flags.add("invalid_lease")
            unknown_expiry.append({"lease_id": lease_id,
                                   "lease_until_ts": None,
                                   "action": "leave_untouched"})
        elif until > now:
            live.append({"lease_id": lease_id, "lease_until_ts": until,
                         "action": "leave_untouched"})
        else:
            expired += 1
    key = lambda item: (item["lease_until_ts"] is None,
                        item["lease_until_ts"] or 0.0, item["lease_id"] or "")
    return sorted(live, key=key), sorted(unknown_expiry, key=key), expired


def plan_flap_damping(payload):
    """Build the advisory plan.  Raises FlapDampingError on unusable
    top-level input; per-peer problems are flagged, never raised."""
    if not isinstance(payload, dict):
        raise FlapDampingError("input must be an object")
    now = _finite(payload.get("now"))
    if now is None or now < 0:
        raise FlapDampingError("now must be a finite, non-negative number")
    peers_raw = payload.get("peers")
    if not isinstance(peers_raw, list):
        raise FlapDampingError("peers must be a list")
    cfg = _config(payload)

    # First pass: identities, so duplicates and lease routing are known.
    ids = []
    for entry in peers_raw:
        pid = None
        if isinstance(entry, dict):
            for key in ("peer_id", "node_id", "node", "id"):
                if key in entry:
                    pid = entry[key]
                    break
        ids.append(pid if isinstance(pid, str) and pid.strip() else None)
    counts = Counter(pid for pid in ids if pid is not None)
    duplicates = {pid for pid, n in counts.items() if n > 1}

    # Route top-level leases/jobs to peers by node; orphans stay visible.
    # Leases naming a duplicated id are ambiguous: orphan, never doubled.
    routed = {pid: [] for pid in ids if pid is not None and pid not in duplicates}
    orphans = []
    for source in (payload.get("leases"), payload.get("jobs")):
        if source is not None and not isinstance(source, list):
            raise FlapDampingError("leases/jobs must be lists")
        for lease in _lease_entries(source):
            node = None
            if isinstance(lease, dict):
                for key in ("node", "node_id", "peer_id"):
                    if isinstance(lease.get(key), str):
                        node = lease[key]
                        break
            if node in routed:
                routed[node].append(lease)
            else:
                orphans.append(lease)

    peers = []
    for entry, pid in zip(peers_raw, ids):
        flags = set()
        if not isinstance(entry, dict):
            entry = {}
            flags.add("invalid_peer")
        if pid is None:
            flags.add("invalid_peer_id")
        if pid in duplicates:
            flags.add("duplicate_peer_id")

        state_raw = next((entry[k] for k in
                          ("current_state", "state", "peer_status", "status")
                          if k in entry), None)
        current = _normalise_state(state_raw)
        if isinstance(state_raw, str) and state_raw.strip().lower() == "degraded":
            flags.add("degraded")
        if current == "unknown":
            flags.add("unknown_state")

        history_raw = next((entry[k] for k in ("transitions", "history", "events")
                            if k in entry), None)
        kept, _valid = _parse_transitions(history_raw, now, cfg, flags)
        history_ok = not ({"unknown_history", "invalid_history"} & flags)

        last_ts = kept[-1][0] if kept else None
        last_state = kept[-1][1] if kept else None
        mismatch = (history_ok and last_state is not None
                    and current != "unknown" and last_state != current)
        if mismatch:
            flags.add("state_mismatch")

        score = None
        in_window = 0
        if history_ok:
            score = sum(
                cfg["penalty_per_transition"]
                * 0.5 ** ((now - ts) / cfg["half_life_seconds"])
                for ts, _state in kept)
            in_window = sum(1 for ts, _s in kept
                            if now - ts <= cfg["window_seconds"])
        flapping_score = score is not None and score >= cfg["suppress_threshold"]
        if flapping_score and current == "down":
            flags.add("flapping_history")

        # Damping hold: decay to the reuse threshold, plus any remaining
        # minimum continuous-up time.  Estimated even for down peers (as
        # "if it came up now") but only up peers get a reeligible_at.
        decay_hold = 0.0
        if score is not None and score > cfg["reuse_threshold"]:
            decay_hold = cfg["half_life_seconds"] * math.log2(
                score / cfg["reuse_threshold"])
        up_since = None
        if current == "up" and kept:
            up_since = last_ts  # last transition (to up, or a bare toggle)
        stabilise_hold = 0.0
        if up_since is not None:
            stabilise_hold = max(0.0, cfg["min_up_seconds"] - (now - up_since))
        raw_hold = max(decay_hold if flapping_score else 0.0, stabilise_hold)
        hold = min(raw_hold, cfg["max_hold_seconds"])
        if raw_hold > cfg["max_hold_seconds"]:
            flags.add("hold_capped")
        estimated_hold = min(decay_hold, cfg["max_hold_seconds"]) \
            if score is not None else None

        if pid is None or pid in duplicates:
            verdict = "unknown"
            reason = "duplicate_peer_id" if pid in duplicates else "invalid_peer_id"
        elif current == "down":
            verdict, reason = "down", "peer_down"
        elif current == "unknown":
            verdict, reason = "unknown", "unknown_state"
        elif not history_ok:
            verdict = "unknown"
            reason = "unknown_history" if "unknown_history" in flags \
                else "invalid_history"
        elif mismatch:
            verdict, reason = "unknown", "state_mismatch"
        elif flapping_score:
            verdict, reason = "flapping", "flapping_damped"
        elif stabilise_hold > 0:
            verdict, reason = "stable", "stabilising"
        else:
            verdict, reason = "stable", "eligible"
        eligible = reason == "eligible"

        if entry.get("leases") is not None and not isinstance(entry.get("leases"), list):
            flags.add("invalid_lease")
        own_leases = list(_lease_entries(entry.get("leases")))
        for lease in own_leases:
            if isinstance(lease, dict):
                node = lease.get("node", lease.get("node_id"))
                if isinstance(node, str) and pid is not None and node != pid:
                    flags.add("lease_node_mismatch")
        live, unknown_expiry, expired = _assess_leases(
            own_leases + (routed.get(pid, []) if pid else []), now, flags)

        peers.append({
            "peer_id": pid,
            "current_state": current,
            "verdict": verdict,
            "claim_eligible": eligible,
            "eligibility_reason": reason,
            "flap_score": round(score, 6) if score is not None else None,
            "flap_score_normalised": round(
                min(1.0, score / cfg["suppress_threshold"]), 6)
                if score is not None else None,
            "transition_count": len(kept),
            "transitions_in_window": in_window if history_ok else None,
            "last_transition_ts": last_ts,
            "seconds_since_last_transition":
                round(now - last_ts, 3) if last_ts is not None else None,
            "damping_hold_seconds":
                round(hold, 3) if verdict in ("stable", "flapping") else None,
            "estimated_hold_if_up_now_seconds":
                round(estimated_hold, 3) if estimated_hold is not None else None,
            "reeligible_at":
                round(now + hold, 3) if verdict in ("stable", "flapping") else None,
            "existing_live_leases": live,
            "leases_with_unknown_expiry": unknown_expiry,
            "expired_lease_count": expired,
            "rejoin_rank": None,
            "flags": sorted(flags),
        })

    # Rejoin order: eligible first (quietest first), then held up peers by
    # when their hold ends.  Down/unknown peers are not rejoin candidates.
    candidates = [p for p in peers if p["verdict"] in ("stable", "flapping")]
    candidates.sort(key=lambda p: (not p["claim_eligible"],
                                   p["reeligible_at"],
                                   p["flap_score"] or 0.0,
                                   p["peer_id"] or ""))
    for rank, peer in enumerate(candidates, start=1):
        peer["rejoin_rank"] = rank

    orphan_flags = set()
    orphan_live, orphan_unknown, _orphan_expired = _assess_leases(
        orphans, now, orphan_flags)

    return {
        "advisory_only": True,
        "now": now,
        "config": cfg,
        "peers": peers,
        "rejoin_order": [p["peer_id"] for p in candidates],
        "orphan_live_leases": orphan_live,
        "orphan_leases_with_unknown_expiry": orphan_unknown,
        "summary": {
            "total_peers": len(peers),
            "stable": sum(p["verdict"] == "stable" for p in peers),
            "flapping": sum(p["verdict"] == "flapping" for p in peers),
            "down": sum(p["verdict"] == "down" for p in peers),
            "unknown": sum(p["verdict"] == "unknown" for p in peers),
            "claim_eligible": sum(p["claim_eligible"] for p in peers),
            "held": sum(p["verdict"] in ("stable", "flapping")
                        and not p["claim_eligible"] for p in peers),
            "live_leases_untouched":
                sum(len(p["existing_live_leases"]) for p in peers)
                + len(orphan_live),
        },
    }


def _strict_json(text):
    def reject_constant(name):
        raise FlapDampingError(f"non-finite JSON constant {name} is not allowed")

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise FlapDampingError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    try:
        return json.loads(text, parse_constant=reject_constant,
                          object_pairs_hook=no_duplicates)
    except FlapDampingError:
        raise
    except (ValueError, RecursionError) as exc:
        raise FlapDampingError(f"invalid JSON: {exc}") from None


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.flap_damping_flow",
        description="Offline advisory flap-damping plan for heartbeat peers.")
    parser.add_argument("input", nargs="?", default="-",
                        help="JSON file of peers/history/leases, or - for stdin")
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds to plan at (default: input's now, "
                             "else current time)")
    parser.add_argument("--indent", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            text = sys.stdin.read(MAX_INPUT_BYTES + 1)
        else:
            with open(args.input, encoding="utf-8") as handle:
                text = handle.read(MAX_INPUT_BYTES + 1)
        if len(text) > MAX_INPUT_BYTES:
            raise FlapDampingError("input exceeds size limit")
        payload = _strict_json(text)
        if not isinstance(payload, dict):
            raise FlapDampingError("input must be an object")
        if args.now is not None:
            payload = {**payload, "now": args.now}
        elif "now" not in payload:
            payload = {**payload, "now": time.time()}
        plan = plan_flap_damping(payload)
    except (FlapDampingError, OSError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    json.dump(plan, sys.stdout, indent=args.indent, sort_keys=True,
              allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
