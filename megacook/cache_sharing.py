"""Cache shareability plan: what *could* sync to heartbeat peers, syncing nothing.

Composes three existing pieces that never met: cache entries (sha256 keys
from :mod:`megacook.cache`, whose key already embeds trust), privacy
classification (:mod:`megacook.privacy` -- ``classify_trust`` yields only
``"public"``/``"private"``, and local-only content must never leave the
box), and heartbeat peer health (:func:`megacook.heartbeat.classify_peer`).

The result is a pure plan. It performs no I/O, opens no connection and
copies no entry content: the shareable manifest carries hash, size and hit
count only, and withheld entries appear as reason counts only -- not even
their hash, so a plan forwarded to a peer cannot leak that a private entry
exists. Fail closed throughout: only an explicit, uncontradicted
``"public"`` classification is shareable; private, local-only, unknown,
expired and corrupt rows are withheld, and only ``"healthy"`` peers are
eligible to receive anything.
"""
from __future__ import annotations

import math
import re
import time

from .heartbeat import classify_peer

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_ENTRIES = 100_000
_MAX_PEERS = 10_000
_PEER_STATES = frozenset({"healthy", "degraded", "down", "unknown"})
_WITHHELD_REASONS = ("private", "local_only", "unknown", "expired",
                     "corrupt", "over_budget")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _non_negative_int(value):
    """Strict count/size: NaN, inf, bool, fractional and strings are corrupt.

    NaN hit counts are the classic trap -- every comparison is False, so a
    NaN entry would sort unpredictably and could slip past a budget check.
    """
    number = _finite_number(value)
    if number is None or number < 0 or not number.is_integer():
        return None
    return int(number)


def _positive_limit(name, value):
    if value is None:
        return None
    parsed = _non_negative_int(value)
    if parsed is None or parsed < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return parsed


def _classification(row):
    """'public' only when every signal present agrees; worst signal wins."""
    signals = set()
    for field in ("trust", "classification", "privacy"):
        if field not in row:
            continue
        value = row[field]
        if not isinstance(value, str) or not value.strip():
            signals.add("unknown")
            continue
        label = value.strip().lower().replace("-", "_").replace(" ", "_")
        if label in ("local_only", "local"):
            signals.add("local_only")
        elif label in ("public", "private"):
            signals.add(label)
        else:
            signals.add("unknown")
    for flag, signal in (("local_only", "local_only"),
                         ("private", "private")):
        value = row.get(flag, False)
        if not isinstance(value, bool):
            return None  # corrupt flag: cannot trust the row at all
        if value:
            signals.add(signal)
    for reason in ("local_only", "private", "unknown"):
        if reason in signals:
            return reason
    return "public" if signals == {"public"} else "unknown"


def _parse_entry(row, now):
    """Return (hash, size, hits, reason); reason None means shareable."""
    if not isinstance(row, dict):
        return None, None, None, "corrupt"
    raw_hash = next((row[k] for k in ("hash", "key", "cache_key")
                     if k in row), None)
    if not isinstance(raw_hash, str):
        return None, None, None, "corrupt"
    digest = raw_hash.strip().lower()
    if not _HASH_RE.match(digest):
        # Never echo an invalid "hash": it may be prompt text in the field.
        return None, None, None, "corrupt"
    raw_size = next((row[k] for k in ("size_bytes", "bytes", "size")
                     if k in row), None)
    size = _non_negative_int(raw_size)
    hits = _non_negative_int(row.get("hits", row.get("hit_count", 0)))
    if size is None or hits is None:
        return digest, None, None, "corrupt"
    if "expires_at" in row and row["expires_at"] is not None:
        expires = _finite_number(row["expires_at"])
        if expires is None:
            return digest, None, None, "corrupt"
        if expires <= now:
            return digest, size, hits, "expired"
    reason = _classification(row)
    if reason is None:
        return digest, None, None, "corrupt"
    return digest, size, hits, (None if reason == "public" else reason)


def _peer_status(row, now, interval, miss_threshold, down_threshold):
    status = row.get("status", row.get("state"))
    if status is not None:
        if isinstance(status, str) and status.strip().lower() in _PEER_STATES:
            return status.strip().lower()
        return "unknown"
    if "last_ts" in row or "last_seen" in row:
        return classify_peer(row.get("last_ts", row.get("last_seen")), now,
                             interval, miss_threshold, down_threshold)
    return "unknown"


def plan_cache_sharing(entries, peers, *, now=None, max_entries=None,
                       max_bytes=None, self_id=None, peer_interval=30,
                       miss_threshold=3, down_threshold=6):
    """Plan (never perform) cache sharing to healthy heartbeat peers.

    ``entries`` are row dicts: ``hash``/``key`` (sha256 hex), ``size_bytes``,
    ``hits``, a privacy signal (``trust``/``classification`` and/or
    ``local_only``) and optional ``expires_at``. Any content fields are
    ignored and never copied out. ``peers`` are row dicts with ``node_id``
    and either ``status`` or a heartbeat ``last_ts`` classified with
    ``peer_interval``/``miss_threshold``/``down_threshold``.

    Shareable entries are ordered by hit value (hits descending -- each hit
    is a provider call saved -- then smaller size, then hash), and the
    optional entry/byte budget is spent greedily in that order, skipping an
    entry that does not fit so smaller ones still can. Duplicate hashes
    merge (max hits); any private/local-only/unknown/corrupt signal for a
    hash withholds the whole hash. Only healthy peers appear in
    ``sync_order``, each with the same ordered hash manifest. Note a
    ``cache_key`` hash binds agent and trust, so a shared public entry only
    hits on a peer for the same agent -- the plan does not re-key anything.
    """
    for name, value in (("entries", entries), ("peers", peers)):
        if value is None or isinstance(value, (str, bytes, dict)):
            raise ValueError(f"{name} must be an iterable of row dicts")
    try:
        entry_rows = list(entries)
        peer_rows = list(peers)
    except TypeError:
        raise ValueError("entries and peers must be iterables") from None
    if len(entry_rows) > _MAX_ENTRIES or len(peer_rows) > _MAX_PEERS:
        raise ValueError("too many entries or peers to plan")
    if now is None:
        now = time.time()
    now_value = _finite_number(now)
    if now_value is None:
        raise ValueError("now must be a finite number")
    max_entries = _positive_limit("max_entries", max_entries)
    max_bytes = _positive_limit("max_bytes", max_bytes)
    for name, value in (("peer_interval", peer_interval),
                        ("miss_threshold", miss_threshold),
                        ("down_threshold", down_threshold)):
        parsed = _finite_number(value)
        if parsed is None or parsed < 0 or (name == "peer_interval"
                                            and parsed == 0):
            raise ValueError(f"{name} must be a finite number >= 0"
                             + (" and > 0" if name == "peer_interval" else ""))

    withheld = dict.fromkeys(_WITHHELD_REASONS, 0)
    by_hash = {}
    duplicates_merged = 0
    for row in entry_rows:
        digest, size, hits, reason = _parse_entry(row, now_value)
        if digest is None:
            withheld["corrupt"] += 1
            continue
        existing = by_hash.get(digest)
        if existing is None:
            by_hash[digest] = {"size": size, "hits": hits, "reason": reason}
            continue
        duplicates_merged += 1
        # Worst signal wins for the hash; conflicting sizes are corrupt.
        reasons = {existing["reason"], reason}
        for worst in ("local_only", "private", "unknown", "corrupt",
                      "expired"):
            if worst in reasons:
                existing["reason"] = worst
                break
        if size is not None and existing["size"] is not None \
                and size != existing["size"]:
            existing["reason"] = "corrupt"
        if hits is not None:
            existing["hits"] = max(existing["hits"] or 0, hits)
        if existing["size"] is None:
            existing["size"] = size

    candidates = []
    for digest, item in by_hash.items():
        if item["reason"] is not None:
            withheld[item["reason"]] += 1
        else:
            candidates.append({"hash": digest, "size_bytes": item["size"],
                               "hits": item["hits"],
                               "hit_value": item["hits"]})
    candidates.sort(key=lambda e: (-e["hits"], e["size_bytes"], e["hash"]))

    shareable, spent = [], 0
    for candidate in candidates:
        fits = (max_entries is None or len(shareable) < max_entries) and \
            (max_bytes is None
             or spent + candidate["size_bytes"] <= max_bytes)
        if fits:
            shareable.append(candidate)
            spent += candidate["size_bytes"]
        else:
            withheld["over_budget"] += 1

    peer_states, corrupt_peers = {}, 0
    for row in peer_rows:
        node = row.get("node_id", row.get("id")) if isinstance(row, dict) \
            else None
        if not isinstance(node, str) or not node.strip():
            corrupt_peers += 1
            continue
        node = node.strip()
        status = _peer_status(row, now_value, peer_interval, miss_threshold,
                              down_threshold)
        if node in peer_states and peer_states[node] != status:
            peer_states[node] = "conflicting"
        elif node not in peer_states:
            peer_states[node] = status
    eligible, excluded = [], []
    for node in sorted(peer_states):
        status = peer_states[node]
        if self_id is not None and node == self_id:
            excluded.append({"node_id": node, "status": "self"})
        elif status == "healthy":
            eligible.append(node)
        else:
            excluded.append({"node_id": node, "status": status})

    hashes = [e["hash"] for e in shareable]
    return {
        "action": "plan_only",
        "sync_performed": False,
        "shareable": shareable,
        "withheld": withheld,
        "duplicates_merged": duplicates_merged,
        "eligible_peers": eligible,
        "excluded_peers": excluded,
        "corrupt_peers": corrupt_peers,
        "sync_order": [{"peer": node, "hashes": list(hashes),
                        "entries": len(shareable), "total_bytes": spent}
                       for node in eligible],
        "totals": {
            "shareable_entries": len(shareable),
            "shareable_bytes": spent,
            "shareable_hits": sum(e["hits"] for e in shareable),
            "withheld_entries": sum(withheld.values()),
        },
    }
