"""Peer model/data transfer scheduling (offline, pure planner).

Why: megacook rigs hold local models (``local_models``) and data that other
rigs need, but nothing plans moving them peer-to-peer: which source serves
which chunk, what can be resumed instead of re-fetched, how long it takes
under a shared bandwidth cap, and -- critically -- how a private artifact
or a metered link is kept out of the plan.

This module is a *planner only*: plain dicts in, a JSON-serialisable plan
out.  It never opens a socket, reads a file, or spends anything.  Executing
a plan still goes through the existing kill switch, sendguard and spend
wall, and every fetched chunk must still be verified against the manifest
checksum before it is trusted (that verification is what a later plan's
``verified_chunks`` records).

Inputs, shaped like the rest of megacook:

* Artifacts: ``{id, kind: model|data, size_bytes, sha256, chunk_sha256s,
  chunk_size_bytes?, private/trust, weight?, verified_chunks?}``.  The
  whole-artifact checksum, exact size and one checksum per chunk are all
  required: an unknown checksum or size fails closed, never guessed.
  ``verified_chunks`` entries are ``{index, sha256, size_bytes?}`` -- a
  bare index is an unverified claim and is refused.  An entry whose
  checksum/size does not match the manifest is reported in
  ``rejected_resume`` and that chunk is scheduled again: resume trusts
  verified chunks only.  ``kind: model`` ids go through
  ``local_models.validate_model_id``, so a cloud-backed model id (served
  remotely, possibly metered) is refused outright.
* Peers: ``{id/node_id, endpoint/url?, models/artifacts/holdings,
  bandwidth_bytes_per_sec, free, paid, metered, local/trusted/trust,
  status/available}``.  ``models`` is the ``local_models`` endpoint-table
  shape (whole artifacts held); ``holdings`` maps artifact id to the chunk
  indexes held.  ``status`` is a ``heartbeat.classify_peer`` verdict
  (healthy/degraded/down/unknown); degraded peers are derated to half
  their stated bandwidth.  A peer claiming ``local`` with an endpoint must
  prove it with ``local_models.validate_endpoint`` (literal loopback):
  a hostname or remote address contradicts the claim and raises.

Safety rules, all fail-closed:

* £0 wall: a peer is used only when proven free -- ``free is True``,
  ``paid is False`` and ``metered is False``.  Paid or metered links are
  never used, however fast; unproven cost is excluded and reported.
* Unknown bandwidth, a down/unknown heartbeat status, or zero bandwidth
  excludes the peer (reported, not assumed usable).
* Private artifacts (``private is True`` or ``trust == "private"``, the
  ``privacy`` vocabulary) are assigned only to local or trusted peers.
  With no such source they are deferred, never downgraded to untrusted.
* Malformed input raises :class:`TransferSchedulingError`: unknown keys,
  duplicate ids, conflicting aliases/trust fields, booleans where numbers
  belong, NaN/Infinity, non-hex checksums.  Nothing is coerced from
  strings.  Everything is bounded (artifacts, peers, chunks).
* ``kill_switch_active=True`` plans no transfers; verified progress is
  still reported.  The planner can never override the kill switch.

Scheduling model: chunks are assigned greedily (heaviest transfer first,
then artifact id, then chunk index -- so the plan is independent of input
order) to the eligible holder minimising projected finish time
``(assigned + chunk) / (bandwidth * trust_factor)``; trust is a preference
(local 1.0, trusted 0.95, untrusted 0.8), not physical bandwidth, so a
trusted peer wins ties and near-ties.  The global bandwidth cap is then
shared between active transfers by weighted water-filling, each transfer
capped at the source bandwidth actually available to it (a peer's
bandwidth split between the transfers it serves in proportion to assigned
bytes); a transfer that cannot use its share lends the rest to the others.
ETA is ``assigned_bytes / allocated_rate``, raised to the slowest serving
peer's total-load finish time, so it never promises faster than a source
can deliver.  A transfer missing some chunks is ``partial``: available
chunks are planned, completion ETA is ``None`` rather than invented.
"""
from __future__ import annotations

import math
import re

from .local_models import is_cloud_model_id, validate_endpoint, validate_model_id

MAX_ARTIFACTS = 1000
MAX_PEERS = 1000
MAX_CHUNKS_PER_ARTIFACT = 100000
MAX_TOTAL_CHUNKS = 200000
MAX_HOLDINGS_PER_PEER = 10000
MAX_TOTAL_HOLDING_ENTRIES = 1000000
MAX_SIZE_BYTES = 1 << 44          # 16 TiB
MAX_CHUNK_BYTES = 1 << 30         # 1 GiB
MAX_BANDWIDTH = 1e12              # 1 TB/s sanity ceiling
MAX_WEIGHT = 1e6
MAX_TEXT = 256
DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024
DEGRADED_BANDWIDTH_FACTOR = 0.5

KINDS = ("model", "data")
PEER_STATUSES = ("healthy", "degraded", "down", "unknown")
# Preference only (see docstring); physical rates use stated bandwidth.
_TRUST_FACTOR = {"local": 1.0, "trusted": 0.95, "untrusted": 0.8}
_TRUST_RANK = {"local": 0, "trusted": 1, "untrusted": 2}

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_ARTIFACT_KEYS = frozenset({"id", "model", "kind", "size_bytes", "sha256",
                            "chunk_sha256s", "chunk_size_bytes", "private",
                            "trust", "weight", "verified_chunks"})
_VERIFIED_KEYS = frozenset({"index", "sha256", "size_bytes"})
_PEER_KEYS = frozenset({"id", "node_id", "endpoint", "url", "models",
                        "artifacts", "holdings", "bandwidth_bytes_per_sec",
                        "free", "paid", "metered", "local", "trusted",
                        "trust", "status", "available"})


class TransferSchedulingError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise TransferSchedulingError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip() \
            or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _int(value, field, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        _fail(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _fail(f"{field} must be finite")
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min else value < minimum):
        _fail(f"{field} is out of range")
    return value


def _bool(row, key, what):
    value = row.get(key)
    if value is not None and not isinstance(value, bool):
        _fail(f"{what}: {key} must be a boolean")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _checksum(value, field):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _fail(f"{field} must be a 64-hex-digit sha256 (unknown checksum "
              "fails closed)")
    return value.lower()


def _alias(row, keys, what):
    present = [row[k] for k in keys if k in row]
    if len(set(map(repr, present))) > 1:
        _fail(f"{what}: conflicting {'/'.join(keys)}")
    return present[0] if present else None


def _chunk_bounds(size, chunk_size, index):
    offset = index * chunk_size
    return offset, min(chunk_size, size - offset)


def _parse_artifacts(rows, default_chunk):
    artifacts, seen, total_chunks = [], set(), 0
    for row in _rows(rows, "artifacts", MAX_ARTIFACTS):
        _check_keys(row, _ARTIFACT_KEYS, "artifact")
        aid = _text(_alias(row, ("id", "model"), "artifact"), "artifact id")
        if aid in seen:
            _fail(f"duplicate artifact {aid!r}")
        seen.add(aid)
        kind = row.get("kind", "model" if "model" in row else "data")
        if kind not in KINDS:
            _fail(f"artifact {aid}: unknown kind {kind!r}")
        if "model" in row and kind != "model":
            _fail(f"artifact {aid}: model alias with kind {kind!r}")
        if kind == "model":
            try:
                validate_model_id(aid)
            except ValueError as exc:
                _fail(f"artifact {aid}: {exc}")
        if "size_bytes" not in row:
            _fail(f"artifact {aid}: size_bytes is required (unknown size "
                  "fails closed)")
        size = _int(row["size_bytes"], f"artifact {aid} size_bytes",
                    minimum=1, maximum=MAX_SIZE_BYTES)
        if "sha256" not in row:
            _fail(f"artifact {aid}: sha256 is required (unknown checksum "
                  "fails closed)")
        digest = _checksum(row["sha256"], f"artifact {aid} sha256")
        chunk_size = _int(row.get("chunk_size_bytes", default_chunk),
                          f"artifact {aid} chunk_size_bytes",
                          minimum=1, maximum=MAX_CHUNK_BYTES)
        count = -(-size // chunk_size)
        if count > MAX_CHUNKS_PER_ARTIFACT:
            _fail(f"artifact {aid}: {count} chunks exceeds "
                  f"{MAX_CHUNKS_PER_ARTIFACT}")
        total_chunks += count
        if total_chunks > MAX_TOTAL_CHUNKS:
            _fail(f"total chunks exceed {MAX_TOTAL_CHUNKS}")
        manifest = row.get("chunk_sha256s")
        if not isinstance(manifest, (list, tuple)) or len(manifest) != count:
            _fail(f"artifact {aid}: chunk_sha256s must list exactly {count} "
                  "chunk checksums")
        manifest = [_checksum(c, f"artifact {aid} chunk {i} sha256")
                    for i, c in enumerate(manifest)]
        private = _bool(row, "private", f"artifact {aid}")
        trust = row.get("trust")
        if trust is not None and trust not in ("public", "private"):
            _fail(f"artifact {aid}: unknown trust {trust!r}")
        if private is True and trust == "public":
            _fail(f"artifact {aid}: conflicting private/trust")
        if private is False and trust == "private":
            _fail(f"artifact {aid}: conflicting private/trust")
        weight = _number(row.get("weight", 1.0), f"artifact {aid} weight",
                         minimum=0.0, maximum=MAX_WEIGHT, exclusive_min=True)

        verified, rejected, verified_seen = {}, [], set()
        for entry in _rows(row.get("verified_chunks", []),
                           f"artifact {aid} verified_chunks", count):
            _check_keys(entry, _VERIFIED_KEYS,
                        f"artifact {aid} verified chunk")
            index = _int(entry.get("index"),
                         f"artifact {aid} verified chunk index",
                         minimum=0, maximum=count - 1)
            if index in verified_seen:
                _fail(f"artifact {aid}: duplicate verified chunk {index}")
            verified_seen.add(index)
            if "sha256" not in entry:
                _fail(f"artifact {aid} chunk {index}: verified claim without "
                      "a checksum is not proof")
            claimed = _checksum(entry["sha256"],
                                f"artifact {aid} chunk {index} sha256")
            _, chunk_len = _chunk_bounds(size, chunk_size, index)
            if claimed != manifest[index]:
                rejected.append({"index": index, "reason": "checksum_mismatch"})
            elif "size_bytes" in entry and _int(
                    entry["size_bytes"],
                    f"artifact {aid} chunk {index} size_bytes",
                    minimum=0, maximum=MAX_CHUNK_BYTES) != chunk_len:
                rejected.append({"index": index, "reason": "size_mismatch"})
            else:
                verified[index] = chunk_len
        artifacts.append({
            "id": aid, "kind": kind, "size_bytes": size, "sha256": digest,
            "chunk_size_bytes": chunk_size, "chunk_count": count,
            "manifest": manifest,
            "private": bool(private) or trust == "private",
            "weight": weight, "verified": verified,
            "rejected_resume": sorted(rejected, key=lambda r: r["index"]),
            "verified_bytes": sum(verified.values()),
        })
    return artifacts


def _parse_peer_trust(row, pid):
    local = _bool(row, "local", f"peer {pid}")
    trusted = _bool(row, "trusted", f"peer {pid}")
    trust = row.get("trust")
    if trust is not None and trust not in ("local", "trusted", "untrusted",
                                           "public"):
        _fail(f"peer {pid}: unknown trust {trust!r}")
    if trust == "local" and local is False:
        _fail(f"peer {pid}: conflicting trust/local")
    if trust == "trusted" and trusted is False:
        _fail(f"peer {pid}: conflicting trust/trusted")
    if trust in ("untrusted", "public") and (local or trusted):
        _fail(f"peer {pid}: conflicting trust/local/trusted")
    if local or trust == "local":
        return "local"
    if trusted or trust == "trusted":
        return "trusted"
    return "untrusted"


def _parse_peers(rows, artifacts_by_id):
    peers, seen = [], set()
    holding_entries = 0
    for row in _rows(rows, "peers", MAX_PEERS):
        _check_keys(row, _PEER_KEYS, "peer")
        pid = _text(_alias(row, ("id", "node_id"), "peer"), "peer id")
        if pid in seen:
            _fail(f"duplicate peer {pid!r}")
        seen.add(pid)
        trust = _parse_peer_trust(row, pid)
        endpoint = _alias(row, ("endpoint", "url"), f"peer {pid}")
        if endpoint is not None:
            endpoint = _text(endpoint, f"peer {pid} endpoint")
            if trust == "local":
                try:
                    validate_endpoint(endpoint)
                except ValueError as exc:
                    _fail(f"peer {pid} claims local but {exc}")
            else:
                authority = endpoint.split("://", 1)[1].split("/", 1)[0] \
                    if "://" in endpoint else endpoint
                if any(c.isspace() for c in endpoint) or "@" in authority:
                    _fail(f"peer {pid}: endpoint must not carry credentials")

        # Holdings: whole artifacts (models/artifacts) plus per-chunk.
        whole, ignored_cloud, seen_held = set(), set(), set()
        for key in ("models", "artifacts"):
            entries = _rows(row.get(key, []), f"peer {pid} {key}",
                            MAX_HOLDINGS_PER_PEER)
            holding_entries += len(entries)
            if holding_entries > MAX_TOTAL_HOLDING_ENTRIES:
                _fail(f"total holding entries exceed "
                      f"{MAX_TOTAL_HOLDING_ENTRIES}")
            for held in entries:
                held = _text(held, f"peer {pid} {key} entry")
                if held in seen_held:
                    _fail(f"peer {pid}: duplicate holding {held!r}")
                seen_held.add(held)
                if is_cloud_model_id(held):
                    # Served remotely, not held here: never a source.
                    ignored_cloud.add(held)
                else:
                    whole.add(held)
        partial = {}
        holdings = row.get("holdings", {})
        if not isinstance(holdings, dict) \
                or len(holdings) > MAX_HOLDINGS_PER_PEER:
            _fail(f"peer {pid}: holdings must map artifact id to chunk indexes")
        for held_id, indexes in holdings.items():
            held_id = _text(held_id, f"peer {pid} holdings artifact id")
            if is_cloud_model_id(held_id):
                ignored_cloud.add(held_id)
                continue
            if not isinstance(indexes, (list, tuple)):
                _fail(f"peer {pid}: holdings for {held_id!r} must be a list")
            holding_entries += len(indexes)
            if holding_entries > MAX_TOTAL_HOLDING_ENTRIES:
                _fail(f"total holding entries exceed "
                      f"{MAX_TOTAL_HOLDING_ENTRIES}")
            artifact = artifacts_by_id.get(held_id)
            limit = artifact["chunk_count"] - 1 if artifact else MAX_TOTAL_CHUNKS
            parsed = [_int(i, f"peer {pid} holdings chunk index",
                           minimum=0, maximum=limit)
                      for i in _rows(indexes, f"peer {pid} holdings",
                                     MAX_CHUNKS_PER_ARTIFACT)]
            if len(set(parsed)) != len(parsed):
                _fail(f"peer {pid}: duplicate holding chunk for {held_id!r}")
            partial[held_id] = set(parsed)

        status = row.get("status")
        if status is not None and status not in PEER_STATUSES:
            _fail(f"peer {pid}: unknown status {status!r}")
        available = _bool(row, "available", f"peer {pid}")
        if available is not None:
            if available and status in ("down", "unknown"):
                _fail(f"peer {pid}: conflicting status/available")
            if not available and status in ("healthy", "degraded"):
                _fail(f"peer {pid}: conflicting status/available")
            status = status or ("healthy" if available else "down")
        bandwidth = row.get("bandwidth_bytes_per_sec")
        if bandwidth is not None:
            bandwidth = _number(bandwidth,
                                f"peer {pid} bandwidth_bytes_per_sec",
                                minimum=0.0, maximum=MAX_BANDWIDTH)
        free = _bool(row, "free", f"peer {pid}")
        paid = _bool(row, "paid", f"peer {pid}")
        metered = _bool(row, "metered", f"peer {pid}")

        # £0 wall first, then liveness/bandwidth proof.  Excluded peers are
        # reported with the reason, never silently assumed usable.
        if paid is True or metered is True:
            reason = "paid_or_metered_link"
        elif free is not True or paid is not False or metered is not False:
            reason = "not_proven_free"
        elif bandwidth is None:
            reason = "unknown_bandwidth"
        elif bandwidth == 0:
            reason = "zero_bandwidth"
        elif status is None or status == "unknown":
            reason = "peer_unknown_status"
        elif status == "down":
            reason = "peer_down"
        else:
            reason = None
        effective = None
        if bandwidth is not None:
            effective = bandwidth * (DEGRADED_BANDWIDTH_FACTOR
                                     if status == "degraded" else 1.0)
        peers.append({
            "id": pid, "trust": trust, "status": status or "unknown",
            "bandwidth": bandwidth, "effective_bandwidth": effective,
            "eligible": reason is None, "exclusion_reason": reason,
            "whole": whole, "partial": partial,
            "ignored_cloud_models": sorted(ignored_cloud),
            "score_bandwidth": (effective * _TRUST_FACTOR[trust]
                                if effective else None),
            "assigned_bytes": 0, "assigned_chunks": 0, "sequence": 0,
        })
    return peers


def _waterfill(cap, demands):
    """Weighted share of ``cap``; ``demands`` maps id -> (weight, ceiling).

    A transfer whose weighted share exceeds its ceiling takes the ceiling
    and lends the remainder to the others, until the cap is used or every
    transfer is at its ceiling.  Total allocated never exceeds ``cap``.
    """
    rates = {aid: 0.0 for aid in demands}
    remaining, active = cap, dict(demands)
    while active and remaining > 0:
        total_weight = sum(w for w, _ in active.values())
        capped = [aid for aid, (w, ceiling) in active.items()
                  if remaining * w / total_weight >= ceiling]
        if not capped:
            for aid, (w, _) in active.items():
                rates[aid] = remaining * w / total_weight
            break
        for aid in capped:
            rates[aid] = active[aid][1]
            remaining -= active[aid][1]
            del active[aid]
    return rates


def plan_transfer_schedule(artifacts, peers, *,
                           bandwidth_cap_bytes_per_sec,
                           chunk_size_bytes=DEFAULT_CHUNK_BYTES,
                           destination_free_bytes=None,
                           kill_switch_active=False):
    """Plan peer transfers.  Pure: inputs are never mutated.

    ``bandwidth_cap_bytes_per_sec`` is required -- an unknown cap fails
    closed rather than planning unbounded.  ``destination_free_bytes``,
    when given, gates transfers (heaviest first) on the space their
    remaining bytes need.  Returns the plan dict described in the module
    docstring; ordering is deterministic and input-order independent.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    cap = _number(bandwidth_cap_bytes_per_sec,
                  "bandwidth_cap_bytes_per_sec", minimum=0.0,
                  maximum=MAX_BANDWIDTH, exclusive_min=True)
    default_chunk = _int(chunk_size_bytes, "chunk_size_bytes", minimum=1,
                         maximum=MAX_CHUNK_BYTES)
    if destination_free_bytes is not None:
        destination_free_bytes = _int(destination_free_bytes,
                                      "destination_free_bytes", minimum=0,
                                      maximum=MAX_SIZE_BYTES)

    parsed_artifacts = _parse_artifacts(artifacts, default_chunk)
    by_id = {a["id"]: a for a in parsed_artifacts}
    parsed_peers = _parse_peers(peers, by_id)
    eligible_peers = [p for p in parsed_peers if p["eligible"]]

    # Heaviest first, id tie-break: assignment, space gating and output
    # order are all independent of the caller's list order.
    ordered = sorted(parsed_artifacts, key=lambda a: (-a["weight"], a["id"]))
    space_left = destination_free_bytes
    for artifact in ordered:
        remaining = artifact["size_bytes"] - artifact["verified_bytes"]
        artifact["remaining_bytes"] = remaining
        artifact["assigned"] = {}       # chunk index -> peer
        artifact["peer_bytes"] = {}     # peer id -> (peer, bytes)
        artifact["missing"] = []
        artifact["reason"] = None
        if remaining == 0:
            artifact["status"] = "complete"
        elif kill_switch_active:
            artifact["status"], artifact["reason"] = \
                "deferred", "kill_switch_active"
        elif space_left is not None and remaining > space_left:
            artifact["status"], artifact["reason"] = \
                "deferred", "insufficient_destination_space"
        else:
            artifact["status"] = "planned"   # may become partial/deferred
            if space_left is not None:
                space_left -= remaining

    for artifact in ordered:
        if artifact["status"] != "planned":
            continue
        candidates = [p for p in eligible_peers
                      if not artifact["private"]
                      or p["trust"] in ("local", "trusted")]
        whole_holders = [p for p in candidates
                         if artifact["id"] in p["whole"]]
        whole_ids = {p["id"] for p in whole_holders}
        partial_holders = [p for p in candidates
                           if artifact["id"] in p["partial"]
                           and p["id"] not in whole_ids]
        for index in range(artifact["chunk_count"]):
            if index in artifact["verified"]:
                continue
            _, chunk_len = _chunk_bounds(artifact["size_bytes"],
                                         artifact["chunk_size_bytes"], index)
            holders = whole_holders + [
                p for p in partial_holders
                if index in p["partial"][artifact["id"]]]
            if not holders:
                artifact["missing"].append(index)
                continue
            chosen = min(holders, key=lambda p: (
                (p["assigned_bytes"] + chunk_len) / p["score_bandwidth"],
                _TRUST_RANK[p["trust"]], p["id"]))
            artifact["assigned"][index] = chosen
            _, so_far = artifact["peer_bytes"].get(chosen["id"], (chosen, 0))
            artifact["peer_bytes"][chosen["id"]] = (chosen, so_far + chunk_len)
            chosen["assigned_bytes"] += chunk_len
            chosen["assigned_chunks"] += 1
            chosen["sequence"] += 1
            artifact.setdefault("sequence", {})[index] = chosen["sequence"]
        if artifact["missing"] and not artifact["assigned"]:
            artifact["status"] = "deferred"
            artifact["reason"] = "no_eligible_source"
        elif artifact["missing"]:
            artifact["status"] = "partial"
            artifact["reason"] = "missing_chunks"

    # Source ceiling per transfer: each serving peer's effective bandwidth
    # split between the transfers it serves, by assigned bytes.
    assigned_bytes = {}
    for artifact in ordered:
        total = 0
        for index in artifact["assigned"]:
            total += _chunk_bounds(artifact["size_bytes"],
                                   artifact["chunk_size_bytes"], index)[1]
        assigned_bytes[artifact["id"]] = total
    ceilings = {a["id"]: 0.0 for a in ordered}
    for artifact in ordered:
        for peer, mine in artifact["peer_bytes"].values():
            ceilings[artifact["id"]] += peer["effective_bandwidth"] \
                * mine / peer["assigned_bytes"]
    demands = {a["id"]: (a["weight"], ceilings[a["id"]]) for a in ordered
               if assigned_bytes[a["id"]] > 0}
    rates = _waterfill(cap, demands)

    artifact_rows = []
    for artifact in ordered:
        rate = rates.get(artifact["id"], 0.0)
        available_eta = None
        if assigned_bytes[artifact["id"]] > 0 and rate > 0:
            peer_finish = max(
                p["assigned_bytes"] / p["effective_bandwidth"]
                for p, _ in artifact["peer_bytes"].values())
            available_eta = max(assigned_bytes[artifact["id"]] / rate,
                                peer_finish)
        if artifact["status"] == "complete":
            eta = 0.0
        elif artifact["status"] == "planned":
            eta = available_eta
        else:
            eta = None
        chunks = []
        for index in range(artifact["chunk_count"]):
            offset, chunk_len = _chunk_bounds(
                artifact["size_bytes"], artifact["chunk_size_bytes"], index)
            peer = artifact["assigned"].get(index)
            if index in artifact["verified"]:
                state = "verified"
            elif peer is not None:
                state = "assigned"
            elif artifact["status"] == "deferred" and artifact["reason"] \
                    in ("kill_switch_active",
                        "insufficient_destination_space"):
                state = "deferred"
            else:
                state = "missing"
            chunks.append({
                "index": index, "offset": offset, "size_bytes": chunk_len,
                "sha256": artifact["manifest"][index], "state": state,
                "peer_id": peer["id"] if peer else None,
                "peer_sequence": artifact.get("sequence", {}).get(index),
            })
        artifact_rows.append({
            "id": artifact["id"], "kind": artifact["kind"],
            "private": artifact["private"], "weight": artifact["weight"],
            "size_bytes": artifact["size_bytes"], "sha256": artifact["sha256"],
            "chunk_size_bytes": artifact["chunk_size_bytes"],
            "chunk_count": artifact["chunk_count"],
            "status": artifact["status"], "reason": artifact["reason"],
            "verified_bytes": artifact["verified_bytes"],
            "remaining_bytes": artifact["remaining_bytes"],
            "assigned_bytes": assigned_bytes[artifact["id"]],
            "missing_chunks": artifact["missing"],
            "rejected_resume": artifact["rejected_resume"],
            "allocated_bytes_per_sec": rate,
            "eta_seconds": eta,
            "available_eta_seconds": available_eta,
            "chunks": chunks,
        })

    peer_rows = [{
        "peer_id": p["id"], "trust": p["trust"], "status": p["status"],
        "bandwidth_bytes_per_sec": p["bandwidth"],
        "effective_bandwidth_bytes_per_sec": p["effective_bandwidth"],
        "eligible": p["eligible"],
        "exclusion_reason": p["exclusion_reason"],
        "ignored_cloud_models": p["ignored_cloud_models"],
        "assigned_bytes": p["assigned_bytes"],
        "assigned_chunks": p["assigned_chunks"],
        "finish_seconds": (p["assigned_bytes"] / p["effective_bandwidth"]
                           if p["eligible"] and p["assigned_bytes"] else 0.0),
    } for p in sorted(parsed_peers, key=lambda p: p["id"])]

    all_planned = all(a["status"] in ("complete", "planned")
                      for a in artifact_rows)
    return {
        "artifacts": artifact_rows,
        "peers": peer_rows,
        "bandwidth_cap_bytes_per_sec": cap,
        "total_allocated_bytes_per_sec": sum(rates.values()),
        "total_bytes": sum(a["size_bytes"] for a in artifact_rows),
        "verified_bytes": sum(a["verified_bytes"] for a in artifact_rows),
        "remaining_bytes": sum(a["remaining_bytes"] for a in artifact_rows),
        "assigned_bytes": sum(assigned_bytes.values()),
        "makespan_seconds": (max((a["eta_seconds"] for a in artifact_rows),
                                 default=0.0) if all_planned else None),
        "kill_switch_active": kill_switch_active,
    }
