"""Peer clock-skew report: heartbeat + lease + checkpoint times, composed.

megacook already *rejects* a heartbeat stamped outside ``max_skew_seconds``
(:mod:`megacook.heartbeat`) and treats a far-future node ``last_seen`` as
corrupt (:mod:`megacook.store`), but nothing answers the operator's actual
question when a second rig joins the queue: *how far off is each peer's
clock, is it safe for that peer to claim or steal leases, and in what order
do I fix the clocks?*  A peer running ahead thinks other workers' leases
expired early and can steal live work; a peer running behind thinks its own
lease is still valid after the queue reaped it and keeps working a job that
has already been handed out again.  Both are duplicate-work bugs that look
like flaky workers.

This module composes the three timestamp sources that already exist:

* **heartbeats** -- ``{"node_id", "ts", "observed_at"}`` (the decoded
  heartbeat shape, plus when this rig received it);
* **queue leases** -- remote-queue lease rows / jobs
  (``{"node", "acquired_ts", "lease_until_ts"}``, optionally with a
  peer-stamped ``peer_now_ts``).  Lease expiry itself is stamped by the
  queue server, so it never estimates the peer's offset; it measures the
  *exposure* -- how much lease is left for a skewed peer to overrun;
* **worker checkpoints** -- ``{"owner": {"instance": ...}, "updated_at",
  "observed_at"}`` (the checkpoint shape; ``peer_id``/``node`` also work).

Each peer-stamped time paired with the local time it was observed gives one
offset sample (``peer_ts - observed_at``; positive = peer ahead).  Samples
are reduced per source by median, then across sources by median, so twenty
checkpoints cannot outvote one heartbeat and one wild stamp cannot move
the estimate.  Sources that disagree with each other are reported
``inconsistent`` and unsafe even if their median looks small.

The report is observational only: no I/O, no clock stepping, no lease is
claimed, stolen, renewed or released here, and inputs are never mutated.
Offsets are relative to the observing rig; if every peer is shifted the
same way by a similar amount the summary flags that the observer itself
may be the skewed one.  A peer with no usable sample is ``unknown`` and
must not claim -- absence of evidence is not evidence of a good clock.
"""
from __future__ import annotations

import math
import statistics

MAX_ENTRIES_PER_SOURCE = 10_000
MAX_PEER_ID = 128
# A stamp further than this from its observation is corrupt/stale data, not
# a clock offset anyone should "correct" by stepping a day.
DEFAULT_MAX_OFFSET_SECONDS = 86_400.0
DEFAULT_MAX_SAMPLE_AGE_SECONDS = 3_600.0
DEFAULT_TOLERANCE_SECONDS = 10.0
DEFAULT_LEASE_SECONDS = 120.0  # remote_queue.DEFAULT_LEASE_SECONDS
# Skew may eat at most a quarter of a lease before claiming is unsafe,
# however loose the caller's tolerance is.
LEASE_MARGIN_FRACTION = 0.25

VERDICTS = ("safe", "skewed_ahead", "skewed_behind", "inconsistent", "unknown")


class PeerClockError(ValueError):
    """Invalid report parameters (fail closed, never guess a verdict)."""


def _finite(value):
    """float(value) for a non-bool finite int/float, else None.

    Same rule as heartbeat._finite_float: strings/bools are never coerced
    and huge ints overflow float() into rejection, so a corrupt record can
    never install a NaN/inf offset that compares as "within tolerance".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _peer_id(entry, *fields):
    for field in fields:
        value = entry.get(field)
        if isinstance(value, str) and value and len(value) <= MAX_PEER_ID \
                and value.isprintable():
            return value
    owner = entry.get("owner")
    if isinstance(owner, dict):
        value = owner.get("instance")
        if isinstance(value, str) and value and len(value) <= MAX_PEER_ID \
                and value.isprintable():
            return value
    return None


def _first_number(entry, fields):
    for field in fields:
        if field in entry and entry[field] is not None:
            return _finite(entry[field])
    return None


class _Collector:
    def __init__(self, now, max_age, max_offset):
        self.now = now
        self.max_age = max_age
        self.max_offset = max_offset
        self.peers = {}  # peer_id -> record
        self.invalid = 0
        self.stale = 0
        self.truncated = False

    def record(self, peer_id):
        return self.peers.setdefault(peer_id, {
            "samples": {"heartbeat": [], "lease": [], "checkpoint": []},
            "active_leases": 0, "expired_leases": 0,
            "earliest_lease_until_ts": None, "lease_remaining": [],
        })

    def add_sample(self, peer_id, source, peer_ts, observed_at):
        """One offset sample, or a counted rejection. Never raises."""
        rec = self.record(peer_id)
        if peer_ts is None or peer_ts < 0 or observed_at is None \
                or observed_at < 0:
            self.invalid += 1
            return
        if observed_at > self.now + self.max_offset:
            self.invalid += 1  # observation itself is from the absurd future
            return
        if self.now - observed_at > self.max_age:
            # An old observation cannot distinguish "peer behind" from
            # "record is old"; counting it would fake a behind peer.
            self.stale += 1
            return
        offset = peer_ts - observed_at
        if abs(offset) > self.max_offset:
            self.invalid += 1  # corrupt stamp, not a correctable offset
            return
        rec["samples"][source].append(offset)

    def entries(self, items):
        if items is None:
            return []
        items = list(items)
        if len(items) > MAX_ENTRIES_PER_SOURCE:
            self.truncated = True
            items = items[:MAX_ENTRIES_PER_SOURCE]
        return items


def _collect_heartbeats(coll, heartbeats):
    for entry in coll.entries(heartbeats):
        if not isinstance(entry, dict):
            coll.invalid += 1
            continue
        peer_id = _peer_id(entry, "node_id", "peer_id", "node")
        if peer_id is None:
            coll.invalid += 1
            continue
        observed = _first_number(entry, ("observed_at", "received_at", "seen_at"))
        coll.add_sample(peer_id, "heartbeat",
                        _first_number(entry, ("ts", "timestamp")),
                        coll.now if observed is None and not any(
                            k in entry for k in
                            ("observed_at", "received_at", "seen_at"))
                        else observed)


def _collect_checkpoints(coll, checkpoints):
    for entry in coll.entries(checkpoints):
        if not isinstance(entry, dict):
            coll.invalid += 1
            continue
        peer_id = _peer_id(entry, "peer_id", "node_id", "node")
        if peer_id is None:
            coll.invalid += 1
            continue
        observed = _first_number(entry, ("observed_at", "read_at", "seen_at"))
        coll.add_sample(peer_id, "checkpoint",
                        _first_number(entry, ("updated_at", "heartbeat_at",
                                              "created_at")),
                        coll.now if observed is None and not any(
                            k in entry for k in
                            ("observed_at", "read_at", "seen_at"))
                        else observed)


def _collect_leases(coll, leases):
    for entry in coll.entries(leases):
        if not isinstance(entry, dict):
            coll.invalid += 1
            continue
        lease = entry.get("lease") if isinstance(entry.get("lease"), dict) \
            else entry
        peer_id = _peer_id(lease, "node", "peer_id", "node_id")
        if peer_id is None:
            coll.invalid += 1
            continue
        rec = coll.record(peer_id)
        # Peer-stamped "now" on a lease row is a genuine offset sample;
        # acquired/until are queue-server stamps and are exposure only.
        if any(k in lease for k in ("peer_now_ts", "peer_ts", "reported_at_ts")):
            observed = _first_number(lease, ("observed_at", "received_at"))
            coll.add_sample(peer_id, "lease",
                            _first_number(lease, ("peer_now_ts", "peer_ts",
                                                  "reported_at_ts")),
                            coll.now if observed is None else observed)
        until = _finite(lease.get("lease_until_ts"))
        if until is None or until < 0:
            if "lease_until_ts" in lease:
                coll.invalid += 1
            continue
        if until > coll.now:
            rec["active_leases"] += 1
            rec["lease_remaining"].append(until - coll.now)
            earliest = rec["earliest_lease_until_ts"]
            rec["earliest_lease_until_ts"] = until if earliest is None \
                else min(earliest, until)
        else:
            rec["expired_leases"] += 1


def _verdict(rec, limit):
    """(verdict, offset, confidence, spread, reasons) for one peer."""
    per_source = {src: statistics.median(vals)
                  for src, vals in rec["samples"].items() if vals}
    if not per_source:
        return "unknown", None, "none", None, [
            "no usable heartbeat, lease or checkpoint timestamp; "
            "clock state unknown, must not claim"]
    offset = statistics.median(per_source.values())
    spread = max(per_source.values()) - min(per_source.values())
    total = sum(len(v) for v in rec["samples"].values())
    if len(per_source) >= 2 and spread <= limit:
        confidence = "high"
    elif total >= 2:
        confidence = "medium"
    else:
        confidence = "low"
    if len(per_source) >= 2 and spread > limit:
        return "inconsistent", offset, "low", spread, [
            f"sources disagree by {spread:.1f}s "
            f"({', '.join(f'{s} {v:+.1f}s' for s, v in sorted(per_source.items()))}); "
            "must not claim or steal until they agree"]
    if offset > limit:
        return "skewed_ahead", offset, confidence, spread, [
            f"clock {offset:.1f}s ahead: thinks other leases expire early "
            "and may steal live work; must not claim or steal"]
    if offset < -limit:
        return "skewed_behind", offset, confidence, spread, [
            f"clock {-offset:.1f}s behind: thinks its own lease is valid "
            "after the queue reaps it; must not claim or steal"]
    return "safe", offset, confidence, spread, [
        f"offset {offset:+.1f}s within {limit:.1f}s lease-safety limit"]


def peer_clock_report(*, now, heartbeats=(), leases=(), checkpoints=(),
                      tolerance_seconds=DEFAULT_TOLERANCE_SECONDS,
                      lease_seconds=DEFAULT_LEASE_SECONDS,
                      max_sample_age_seconds=DEFAULT_MAX_SAMPLE_AGE_SECONDS,
                      max_offset_seconds=DEFAULT_MAX_OFFSET_SECONDS) -> dict:
    """Compose heartbeat/lease/checkpoint times into a skew report.

    Observational only.  ``now`` is the observing rig's clock; every offset
    is peer-minus-observer.  Only ``safe`` peers may claim or steal leases.
    """
    now = _finite(now)
    tolerance = _finite(tolerance_seconds)
    lease = _finite(lease_seconds)
    max_age = _finite(max_sample_age_seconds)
    max_offset = _finite(max_offset_seconds)
    if now is None or now < 0:
        raise PeerClockError("now must be a finite non-negative timestamp")
    if tolerance is None or tolerance < 0:
        raise PeerClockError("tolerance_seconds must be finite and >= 0")
    if lease is None or lease <= 0:
        raise PeerClockError("lease_seconds must be finite and > 0")
    if max_age is None or max_age < 0:
        raise PeerClockError("max_sample_age_seconds must be finite and >= 0")
    if max_offset is None or max_offset <= 0:
        raise PeerClockError("max_offset_seconds must be finite and > 0")
    limit = min(tolerance, lease * LEASE_MARGIN_FRACTION)

    coll = _Collector(now, max_age, max_offset)
    _collect_heartbeats(coll, heartbeats)
    _collect_leases(coll, leases)
    _collect_checkpoints(coll, checkpoints)

    peers = []
    for peer_id in sorted(coll.peers):
        rec = coll.peers[peer_id]
        verdict, offset, confidence, spread, reasons = _verdict(rec, limit)
        remaining = rec["lease_remaining"]
        at_risk = 0
        if offset is not None and offset < 0:
            # Behind peer overruns any lease with less time left than its lag.
            at_risk = sum(1 for r in remaining if r <= -offset)
        peers.append({
            "peer_id": peer_id,
            "verdict": verdict,
            "offset_seconds": offset,
            "confidence": confidence,
            "source_spread_seconds": spread,
            "sources": {src: len(vals)
                        for src, vals in rec["samples"].items() if vals},
            "samples": sum(len(v) for v in rec["samples"].values()),
            "may_claim": verdict == "safe",
            "may_steal": verdict == "safe",
            "active_leases": rec["active_leases"],
            "expired_leases": rec["expired_leases"],
            "earliest_lease_until_ts": rec["earliest_lease_until_ts"],
            "min_lease_remaining_seconds": min(remaining) if remaining else None,
            "leases_at_risk": at_risk,
            "reasons": reasons,
        })

    # Correction order: ahead peers first (they can steal live work now),
    # then behind (duplicate work on reaped leases), then inconsistent,
    # then unknown; largest offset first within each class.
    rank_class = {"skewed_ahead": 0, "skewed_behind": 1,
                  "inconsistent": 2, "unknown": 3}
    actions = {"skewed_ahead": "step_clock_back",
               "skewed_behind": "step_clock_forward",
               "inconsistent": "investigate_sources",
               "unknown": "reobserve"}
    unsafe = [p for p in peers if p["verdict"] != "safe"]
    unsafe.sort(key=lambda p: (rank_class[p["verdict"]],
                               -abs(p["offset_seconds"] or 0.0), p["peer_id"]))
    correction_order = [{
        "rank": i + 1,
        "peer_id": p["peer_id"],
        "action": actions[p["verdict"]],
        "adjust_by_seconds": (-p["offset_seconds"]
                              if p["verdict"] in ("skewed_ahead", "skewed_behind")
                              else None),
        "then": "re-observe a fresh heartbeat before resuming claims",
        "reason": p["reasons"][0],
    } for i, p in enumerate(unsafe)]

    offsets = [p["offset_seconds"] for p in peers
               if p["offset_seconds"] is not None]
    observer_may_be_skewed = bool(
        len(offsets) >= 2
        and (all(o > limit for o in offsets)
             or all(o < -limit for o in offsets))
        and max(offsets) - min(offsets) <= max(limit, 30.0))

    return {
        "now": now,
        "reference": "local_observer",
        "observes_only": True,
        "tolerance_seconds": tolerance,
        "lease_seconds": lease,
        "lease_safety_limit_seconds": limit,
        "peers": peers,
        "correction_order": correction_order,
        "summary": {
            "peers": len(peers),
            "safe": sum(1 for p in peers if p["verdict"] == "safe"),
            "unsafe": len(unsafe),
            "unknown": sum(1 for p in peers if p["verdict"] == "unknown"),
            "observer_may_be_skewed": bool(observer_may_be_skewed),
            "invalid_samples": coll.invalid,
            "stale_samples": coll.stale,
            "truncated": coll.truncated,
        },
    }


def may_claim(report, peer_id) -> bool:
    """Fail-closed claim gate from a report: unknown peers may not claim."""
    if not isinstance(report, dict):
        return False
    for peer in report.get("peers") or []:
        if isinstance(peer, dict) and peer.get("peer_id") == peer_id:
            return peer.get("may_claim") is True
    return False


def format_peer_clock_report(report) -> str:
    lines = [f"peer clock report (observer reference, observes only): "
             f"{report['summary']['safe']}/{report['summary']['peers']} safe"]
    for p in report["peers"]:
        offset = ("unknown" if p["offset_seconds"] is None
                  else f"{p['offset_seconds']:+.1f}s")
        lines.append(
            f"  {p['peer_id']}: {p['verdict']} offset={offset} "
            f"confidence={p['confidence']} may_claim={p['may_claim']} "
            f"may_steal={p['may_steal']} active_leases={p['active_leases']} "
            f"leases_at_risk={p['leases_at_risk']}")
    for step in report["correction_order"]:
        lines.append(f"  fix {step['rank']}. {step['peer_id']}: "
                     f"{step['action']} ({step['reason']})")
    if report["summary"]["observer_may_be_skewed"]:
        lines.append("  note: all peers shifted together; "
                     "the observing rig's clock may be the skewed one")
    return "\n".join(lines)
