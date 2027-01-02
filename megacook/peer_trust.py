"""Offline peer trust flow: what work may each peer take?

Composes three existing signals into one per-peer trust level. Nothing
here sends, assigns, or contacts anyone; it only answers questions.

* Liveness -- ``heartbeat.classify_peer`` over the peer's last heartbeat
  timestamp, using the ``[heartbeat]`` interval/thresholds from config.
  Stale, down, unknown, or clock-skewed peers get nothing.
* Claims -- zc claim records (``zc.CLAIM_WINDOW_SECONDS`` recency window).
  Only claims the *local caller* has already signature-verified count.
* Route config -- ``cfg["peer_trust"]["peers"][peer_id]`` is the ceiling:
  ``max_level`` caps the level and optional ``allowed_classes`` narrows
  the work classes. A peer absent from config is untrusted no matter
  what it asserts about itself.
* Secgate -- a ``block`` verdict makes the peer untrusted, ``warn`` caps
  it at working, and ``trusted`` (decision-class work) requires ``pass``.

Levels: ``untrusted`` (no work) < ``observed`` (low-risk public work) <
``working`` (ordinary work) < ``trusted`` (also decision classes from
``routing.DECISION_CLASSES`` and private-sensitivity work).

Evidence records are assembled locally, never taken from the wire:
``heartbeat_verified`` must mean the caller checked the heartbeat MAC
(``heartbeat.decode_message``) and a claim's ``verified`` must mean the
caller checked its zc signature. Feeding raw peer-supplied JSON in
would let a peer assert its own evidence; the config ceiling and the
liveness gate still bound the damage, but don't do it.

Fail closed throughout: corrupt records, corrupt config, a corrupt
clock, duplicate peer ids, and future timestamps beyond the configured
skew all yield ``untrusted``. Reasons are fixed codes; no record values
(tokens, MACs, secrets, free text) are ever echoed in the output.
"""
from __future__ import annotations

import math
import re

from .heartbeat import classify_peer
from .routing import DECISION_CLASSES, TASK_CLASSES
from .secgate import EXIT_CODES as _SECGATE_VERDICTS
from .zc import CLAIM_WINDOW_SECONDS

LEVELS = ("untrusted", "observed", "working", "trusted")
_RANK = {name: i for i, name in enumerate(LEVELS)}

_OBSERVED_WORK = frozenset({"chat", "drafting", "summarising"})
_WORK_BY_LEVEL = {
    "untrusted": frozenset(),
    "observed": _OBSERVED_WORK,
    "working": frozenset(TASK_CLASSES) - DECISION_CLASSES,
    "trusted": frozenset(TASK_CLASSES),
}
assert _OBSERVED_WORK <= _WORK_BY_LEVEL["working"]

_MAX_PEERS = 256
_MAX_CLAIMS = 256
_MAX_ITEM_CHARS = 400  # zc.MAX_TEXT
_PEER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_CLAIM_STATUSES = frozenset({"claimed", "done", "released"})
_SENSITIVITIES = frozenset({"public", "private"})

# config.toml [heartbeat] defaults, used only for absent keys.
_HB_DEFAULTS = {"interval_seconds": 15, "miss_threshold": 3,
                "down_threshold": 6, "max_skew_seconds": 60}


def _finite(value):
    """float(value) for a non-bool finite int/float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _verdict(peer_id, level, liveness, reasons, allowed=None):
    work = _WORK_BY_LEVEL[level] if allowed is None else allowed
    if level == "untrusted":
        work = frozenset()
    return {"peer_id": peer_id, "level": level, "rank": _RANK[level],
            "liveness": liveness, "allowed_work": sorted(work),
            "reasons": reasons}


def _heartbeat_cfg(cfg):
    """(interval, miss, down, skew) or None if present-but-corrupt."""
    hb = cfg.get("heartbeat")
    if hb is None:
        hb = {}
    if not isinstance(hb, dict):
        return None
    values = []
    for key in ("interval_seconds", "miss_threshold",
                "down_threshold", "max_skew_seconds"):
        raw = hb.get(key, _HB_DEFAULTS[key])
        number = _finite(raw)
        if number is None:
            return None
        values.append(number)
    interval, miss, down, skew = values
    if interval <= 0 or miss < 0 or down <= 0 or down < miss or skew < 0:
        return None
    return interval, miss, down, skew


def _route_entry(cfg, peer_id):
    """(max_level, allowed_classes|None, error_reason|None)."""
    section = cfg.get("peer_trust")
    if section is None:
        return None, None, "not_in_route_config"
    if not isinstance(section, dict):
        return None, None, "corrupt_config"
    peers = section.get("peers")
    if peers is None:
        return None, None, "not_in_route_config"
    if not isinstance(peers, dict):
        return None, None, "corrupt_config"
    entry = peers.get(peer_id)
    if entry is None:
        return None, None, "not_in_route_config"
    if not isinstance(entry, dict):
        return None, None, "corrupt_config"
    max_level = entry.get("max_level")
    if max_level not in LEVELS:
        return None, None, "corrupt_config"
    allowed = entry.get("allowed_classes")
    if allowed is not None:
        if not isinstance(allowed, (list, tuple)) or any(
                not isinstance(c, str) or c not in TASK_CLASSES
                for c in allowed):
            return None, None, "corrupt_config"
        allowed = frozenset(allowed)
    return max_level, allowed, None


def _claim_evidence(record, peer_id, now, skew):
    """(any_verified_recent, any_verified_done_recent, corrupt)."""
    claims = record.get("claims")
    if claims is None:
        return False, False, False
    if not isinstance(claims, (list, tuple)) or len(claims) > _MAX_CLAIMS:
        return False, False, True
    any_recent = done_recent = False
    for claim in claims:
        if not isinstance(claim, dict):
            return False, False, True
        item = claim.get("item")
        status = claim.get("status")
        ts = _finite(claim.get("ts"))
        verified = claim.get("verified", False)
        if (claim.get("bot") != peer_id
                or not isinstance(item, str) or not item.strip()
                or len(item) > _MAX_ITEM_CHARS
                or status not in _CLAIM_STATUSES
                or ts is None or ts <= 0
                or not isinstance(verified, bool)):
            return False, False, True
        if not verified or status == "released":
            continue
        # Future-dated beyond skew or older than the zc claim window:
        # not evidence, but not corruption either.
        if ts > now + skew or now - ts > CLAIM_WINDOW_SECONDS:
            continue
        any_recent = True
        if status == "done":
            done_recent = True
    return any_recent, done_recent, False


def assess_peer(record, cfg, now) -> dict:
    """Trust verdict for one locally-assembled peer evidence record."""
    peer_id = record.get("peer_id") if isinstance(record, dict) else None
    if not isinstance(peer_id, str) or not _PEER_ID_RE.match(peer_id):
        return _verdict(None, "untrusted", "unknown", ["corrupt_record"])
    now_value = _finite(now)
    if now_value is None or now_value <= 0 or not isinstance(cfg, dict):
        return _verdict(peer_id, "untrusted", "unknown", ["corrupt_input"])
    hb = _heartbeat_cfg(cfg)
    if hb is None:
        return _verdict(peer_id, "untrusted", "unknown", ["corrupt_config"])
    interval, miss, down, skew = hb
    max_level, allowed_classes, error = _route_entry(cfg, peer_id)
    if error is not None:
        return _verdict(peer_id, "untrusted", "unknown", [error])
    if max_level == "untrusted":
        return _verdict(peer_id, "untrusted", "unknown", ["config_cap"])

    reasons = []
    last_ts_raw = record.get("last_ts")
    if last_ts_raw is None:
        return _verdict(peer_id, "untrusted", "unknown", ["no_liveness"])
    last_ts = _finite(last_ts_raw)
    if last_ts is None or last_ts <= 0:
        return _verdict(peer_id, "untrusted", "unknown", ["corrupt_record"])
    if last_ts > now_value + skew:
        # A future timestamp would pin the peer healthy until real time
        # catches up (classify_peer sees a negative age); fail closed.
        return _verdict(peer_id, "untrusted", "unknown", ["clock_skew"])
    liveness = classify_peer(last_ts, now_value, interval, miss, down)
    if liveness not in ("healthy", "degraded"):
        return _verdict(peer_id, "untrusted", liveness, ["stale_or_down"])

    heartbeat_verified = record.get("heartbeat_verified", False)
    if not isinstance(heartbeat_verified, bool):
        return _verdict(peer_id, "untrusted", liveness, ["corrupt_record"])
    any_claim, done_claim, corrupt = _claim_evidence(
        record, peer_id, now_value, skew)
    if corrupt:
        return _verdict(peer_id, "untrusted", liveness, ["corrupt_record"])

    secgate = record.get("secgate")
    secgate_verdict = None
    if secgate is not None:
        if not isinstance(secgate, dict):
            return _verdict(peer_id, "untrusted", liveness, ["corrupt_record"])
        verdict = secgate.get("verdict")
        if not isinstance(verdict, str) \
                or verdict.strip().lower() not in _SECGATE_VERDICTS:
            return _verdict(peer_id, "untrusted", liveness, ["corrupt_record"])
        secgate_verdict = verdict.strip().lower()
    if secgate_verdict == "block":
        return _verdict(peer_id, "untrusted", liveness, ["secgate_block"])

    # Earn the level from evidence, then apply every cap.
    level = "observed"
    if liveness == "degraded":
        reasons.append("degraded_cap")
    elif not heartbeat_verified:
        reasons.append("heartbeat_unverified")
    elif not any_claim:
        reasons.append("no_verified_claim")
    elif not done_claim:
        level = "working"
        reasons.append("no_verified_done_claim")
    elif secgate_verdict == "warn":
        level = "working"
        reasons.append("secgate_warn")
    elif secgate_verdict != "pass":
        level = "working"
        reasons.append("secgate_missing")
    else:
        level = "trusted"
    if _RANK[level] > _RANK[max_level]:
        level = max_level
        reasons.append("config_cap")

    work = _WORK_BY_LEVEL[level]
    if allowed_classes is not None:
        work = work & allowed_classes
    return _verdict(peer_id, level, liveness, reasons, allowed=work)


def assess_peers(records, cfg, now) -> list:
    """Verdicts for up to 256 records; duplicate ids collapse to untrusted."""
    if not isinstance(records, (list, tuple)):
        return []
    verdicts = {}
    order = []
    for record in records[:_MAX_PEERS]:
        verdict = assess_peer(record, cfg, now)
        peer_id = verdict["peer_id"]
        if peer_id is None:
            order.append(verdict)
            continue
        if peer_id in verdicts:
            # Two records claiming one identity: ambiguous, trust neither.
            verdicts[peer_id] = _verdict(
                peer_id, "untrusted", "unknown", ["duplicate_peer"])
            continue
        verdicts[peer_id] = verdict
        order.append(peer_id)
    return [verdicts[item] if isinstance(item, str) else item
            for item in order]


def may_take(assessment, task, sensitivity="public") -> bool:
    """True if an assess_* verdict permits this work. Assigns nothing."""
    if not isinstance(assessment, dict):
        return False
    level = assessment.get("level")
    allowed = assessment.get("allowed_work")
    if level not in LEVELS or level == "untrusted":
        return False
    if not isinstance(task, str) or task not in TASK_CLASSES:
        return False
    if not isinstance(sensitivity, str) or sensitivity not in _SENSITIVITIES:
        return False
    if sensitivity == "private" and level != "trusted":
        return False
    if not isinstance(allowed, (list, tuple)) \
            or any(not isinstance(c, str) for c in allowed):
        return False
    # The level itself must permit the class, not just the work list, so
    # a hand-built verdict cannot widen its own level.
    return task in allowed and task in _WORK_BY_LEVEL[level]


def eligible_peers(records, cfg, now, task, sensitivity="public") -> list:
    """Peer ids that may take this work, in input order. Assigns nothing."""
    return [v["peer_id"] for v in assess_peers(records, cfg, now)
            if v["peer_id"] is not None and may_take(v, task, sensitivity)]


def trust_report(records, cfg, now) -> dict:
    """Counts by level plus per-peer verdicts; echoes no record values."""
    verdicts = assess_peers(records, cfg, now)
    counts = {level: 0 for level in LEVELS}
    for verdict in verdicts:
        counts[verdict["level"]] += 1
    now_value = _finite(now)
    return {"generated_at": now_value if now_value and now_value > 0 else 0.0,
            "counts": counts, "peers": verdicts}
