"""Offline shift-handover packet: what the next shift must watch first.

One read-only snapshot composing the three pieces of live state an operator
otherwise has to eyeball separately at handover:

* heartbeat peer liveness (:func:`megacook.heartbeat.classify_peer`),
* open worker checkpoints (``claimed`` / ``running`` / ``resumable`` /
  corrupt, from :mod:`megacook.worker_checkpoint` records), and
* remote-queue jobs by state and lease (:mod:`megacook.remote_queue`).

Why not just call the existing summary APIs?  Because they mutate:
``QueueStore.status()`` expires leases and saves state, and
``CheckpointStore.all_checkpoints()`` / ``summary()`` quarantine (move)
corrupt checkpoint files.  A handover packet must observe, never intervene,
so :func:`handover_from_disk` reads the raw state files itself -- bounded,
``O_NOFOLLOW``, regular files only -- and :func:`build_handover` composes
already-fetched snapshots purely.  Neither mutates, spawns, sends, expires,
quarantines or deletes anything, and neither weakens the kill switch, the
spend wall, sendguard, leases or the yes-gate: live (or unprovably expired)
leases are flagged ``do_not_touch`` and the checklist says so.

The packet carries ids and counts only: no prompts, answers, session ids,
lease ids, error text, filesystem paths or secrets ever leave this module,
whatever the input rows contain.  Corrupt rows are counted and watched,
never crashed on and never silently dropped; duplicate ids merge to the
worst state so a fresh duplicate cannot mask a down peer or a live lease.
"""
from __future__ import annotations

import calendar
import json
import math
import os
import stat
import time
import unicodedata
from pathlib import Path

from .heartbeat import MAX_STATE_BYTES, classify_peer
from .remote_queue import JOB_ID_RE, JOB_STATES
from .worker_checkpoint import (
    ACTIVE_STATUSES,
    KNOWN_STATUSES,
    checkpoint_key,
    owner_alive,
)

VERSION = 1
MAX_ID_CHARS = 128
MAX_CHECKPOINT_BYTES = 256 * 1024
MAX_QUEUE_BYTES = 16 * 1024 * 1024
# A live lease expiring inside one default lease window is watch-worthy:
# the next shift will see it complete or be reaped.
LEASE_WATCH_SECONDS = 120.0
_OVERFLOW_COUNT_CAP = 10_000

_PEER_ORDER = {"corrupt": 0, "down": 1, "unknown": 2, "degraded": 3,
               "healthy": 4}
_CHECKPOINT_ORDER = {"corrupt": 0, "running": 1, "claimed": 2,
                     "resumable": 3, "failed": 4, "done": 5}
_QUEUE_ORDER = {"leased": 0, "pending": 1, "failed": 2, "done": 3}

# Fixed checklist wording (no ids interpolated): render_handover only ever
# echoes these exact strings, so a hand-crafted packet cannot smuggle text
# through the renderer.
_CHECK_PEERS = ("Confirm which nodes are expected on shift and that each "
                "peer is reporting.")
_CHECK_PEER_DOWN = ("Confirm peer liveness before any takeover; a down or "
                    "unknown peer may be a partition, not a dead node.")
_CHECK_LIVE_LEASE = ("Do not touch live leases: do not requeue, finish, "
                     "abandon or delete leased jobs; let leases expire or "
                     "complete.")
_CHECK_EXPIRED_LEASE = ("Expired leases will be reaped on next queue "
                        "access; verify attempt counts before requeueing "
                        "anything by hand.")
_CHECK_CORRUPT = ("Leave corrupt records in place for inspection; do not "
                  "delete or quarantine them as part of handover.")
_CHECK_ORPHAN = ("Verify orphaned or resumable checkpoints against the "
                 "worker pool before resuming; never kill a recorded pid "
                 "from this packet alone.")
_CHECK_PENDING = ("Check pending queue depth and oldest pending age "
                  "before starting new work.")
_CHECK_RERUN = ("Re-run the handover packet after any intervention and "
                "compare counts before signing off.")
_CHECK_READ_ONLY = ("This packet is read-only and ids/counts only; fetch "
                    "prompts or answers through the normal queue/checkpoint "
                    "tools if needed.")
_KNOWN_CHECKLIST = frozenset({
    _CHECK_PEERS, _CHECK_PEER_DOWN, _CHECK_LIVE_LEASE, _CHECK_EXPIRED_LEASE,
    _CHECK_CORRUPT, _CHECK_ORPHAN, _CHECK_PENDING, _CHECK_RERUN,
    _CHECK_READ_ONLY,
})

# Generic watch reasons for the renderer, keyed by kind.  The packet itself
# carries a more specific reason; the renderer never echoes packet text.
_WATCH_REASONS = {
    "peer_down": "peer is down",
    "peer_unknown": "peer has never been seen",
    "peer_corrupt": "peer heartbeat data is corrupt",
    "peer_degraded": "peer is degraded",
    "source_missing": "an expected state source is missing",
    "source_corrupt": "a state source is corrupt or unreadable",
    "input_overflow": "input exceeded the scan cap; counts are partial",
    "checkpoint_corrupt": "corrupt checkpoint record",
    "queue_corrupt": "corrupt queue record",
    "lease_expired": "lease already expired",
    "lease_unknown": "lease expiry cannot be proven",
    "lease_expiring": "live lease expiring soon; do-not-touch",
    "checkpoint_orphan": "active checkpoint owner is not alive",
    "checkpoint_resumable": "checkpoint is resumable",
    "queue_pending": "jobs are pending",
    "jobs_failed": "failed jobs need review",
}


class HandoverError(ValueError):
    """Invalid handover arguments (corrupt *data* is counted, not raised)."""


def _finite(value):
    """float(value) for a non-bool finite int/float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _valid_id(value):
    """A printable, bounded id safe to put in a packet or a log line."""
    if not isinstance(value, str) or not value or len(value) > MAX_ID_CHARS:
        return None
    if value.strip() != value:
        return None
    if any(unicodedata.category(ch).startswith("C") for ch in value):
        return None  # control/format chars: log and terminal spoofing
    return value


def _valid_queue_id(value):
    value = _valid_id(value)
    if value is None or not JOB_ID_RE.fullmatch(value) or ".." in value:
        return None
    return value


def _nonneg_int(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _parse_iso_utc(value):
    """Epoch seconds for a strict ``YYYY-MM-DDTHH:MM:SSZ`` string, else None."""
    if not isinstance(value, str) or len(value) != 20:
        return None
    try:
        parts = time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OverflowError):
        return None
    return float(calendar.timegm(parts))


def _age(now, ts, max_future_skew):
    """Age in seconds, or None when ts is unusable / implausibly future."""
    value = _finite(ts)
    if value is None or value < 0 or value > now + max_future_skew:
        return None
    return max(0.0, now - value)


def _take(rows, name, max_scanned):
    """Materialise at most ``max_scanned`` rows; count (bounded) overflow.

    A dict/str/bytes container is a caller bug, not data: iterating it
    would silently turn keys/characters into corrupt rows.
    """
    if rows is None:
        return [], 0, False
    if isinstance(rows, (str, bytes, dict)):
        raise HandoverError(f"{name} must be an iterable of row objects")
    try:
        iterator = iter(rows)
    except TypeError:
        raise HandoverError(f"{name} must be an iterable of row objects") from None
    taken = []
    for row in iterator:
        if len(taken) < max_scanned:
            taken.append(row)
            continue
        overflow = 1
        capped = False
        for _ in iterator:
            if overflow >= _OVERFLOW_COUNT_CAP:
                capped = True
                break
            overflow += 1
        return taken, overflow, capped
    return taken, 0, False


def _peers_section(rows, now, interval, miss, down, skew):
    counts = {"healthy": 0, "degraded": 0, "down": 0, "unknown": 0,
              "corrupt": 0, "total": 0}
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            counts["corrupt"] += 1
            continue
        node_id = _valid_id(row.get("node_id", row.get("id")))
        if node_id is None:
            counts["corrupt"] += 1
            continue
        raw_ts = row.get("last_ts", row.get("ts", row.get("peer_ts")))
        if raw_ts is None:
            liveness, age, ts_key = "unknown", None, None
        else:
            age = _age(now, raw_ts, skew)
            if age is None:
                liveness, ts_key = "corrupt", None
                counts["corrupt"] += 1
            else:
                ts_key = _finite(raw_ts)
                liveness = classify_peer(ts_key, now, interval, miss, down)
        item = {"node_id": node_id, "liveness": liveness, "age_seconds": age}
        existing = by_id.get(node_id)
        if existing is None:
            by_id[node_id] = (ts_key, item)
            continue
        # Duplicate peer rows are corrupt data; keep the oldest sighting
        # (unknown/corrupt counts as oldest) so a fresh duplicate cannot
        # mask a down peer.
        counts["corrupt"] += 1
        old_key = existing[0]
        if ts_key is not None and (old_key is None or ts_key >= old_key):
            continue
        if ts_key is None and old_key is None:
            # Both unusable: corrupt beats unknown (fail closed).
            if existing[1]["liveness"] == "corrupt" or liveness != "corrupt":
                continue
        by_id[node_id] = (ts_key, item)
    items = [item for _, item in by_id.values()]
    for item in items:
        if item["liveness"] != "corrupt":
            counts[item["liveness"]] += 1
    counts["total"] = len(items)
    items.sort(key=lambda i: (_PEER_ORDER[i["liveness"]],
                              -(i["age_seconds"] or 0.0), i["node_id"]))
    return counts, items


def _owner_state(row, check_owner_alive):
    """True/False owner liveness, or None when it cannot be proven."""
    if not check_owner_alive:
        return None
    owner = row.get("owner")
    if not isinstance(owner, dict):
        return None
    pid = owner.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    start = owner.get("start")
    if start is not None and _nonneg_int(start) is None:
        return None
    try:
        return bool(owner_alive(owner))
    except Exception:  # noqa: BLE001 - liveness probe must never crash handover
        return None


def _checkpoints_section(rows, now, skew, check_owner_alive):
    counts = {status: 0 for status in KNOWN_STATUSES}
    counts["corrupt"] = 0
    by_id = {}
    anonymous_corrupt = 0
    for row in rows:
        if not isinstance(row, dict):
            counts["corrupt"] += 1
            anonymous_corrupt += 1
            continue
        job_id = _valid_id(row.get("job_id", row.get("id")))
        if job_id is None:
            counts["corrupt"] += 1
            anonymous_corrupt += 1
            continue
        status = row.get("status")
        if status not in KNOWN_STATUSES:
            # "corrupt" (synthetic, from all_checkpoints / disk scan) and
            # any unknown status are both corrupt records.
            status = "corrupt"
            counts["corrupt"] += 1
        age = None
        for field in ("updated_at", "heartbeat_at", "created_at"):
            if field in row:
                age = _age(now, row.get(field), skew)
                if age is not None:
                    break
        owner_alive_value = (_owner_state(row, check_owner_alive)
                             if status in ACTIVE_STATUSES else None)
        item = {
            "job_id": job_id,
            "status": status,
            "age_seconds": age,
            "age_unknown": age is None,
            "owner_alive": owner_alive_value,
            "do_not_touch": status == "corrupt" or owner_alive_value is True,
        }
        existing = by_id.get(job_id)
        if existing is None:
            by_id[job_id] = item
            continue
        counts["corrupt"] += 1  # duplicate id: ambiguous, counted corrupt
        if _CHECKPOINT_ORDER[status] < _CHECKPOINT_ORDER[existing["status"]]:
            by_id[job_id] = item
    items = list(by_id.values())
    for item in items:
        if item["status"] != "corrupt":
            counts[item["status"]] += 1
    counts["total"] = len(items) + anonymous_corrupt
    open_items = [i for i in items if i["status"] not in ("done", "failed")]
    open_items.sort(key=lambda i: (
        _CHECKPOINT_ORDER[i["status"]],
        0 if i["age_unknown"] else 1,
        -(i["age_seconds"] or 0.0), i["job_id"]))
    return counts, open_items


def _lease_fields(row):
    """(node, worker_id, expiry_ts) from raw-state or status() job shapes."""
    lease = row.get("lease")
    node = worker = expiry = None
    corrupt_fields = 0
    if isinstance(lease, dict):
        node = _valid_id(lease.get("node"))
        worker = _valid_id(lease.get("worker_id"))
        if lease.get("node") is not None and node is None:
            corrupt_fields += 1
        if lease.get("worker_id") is not None and worker is None:
            corrupt_fields += 1
        expiry = _finite(lease.get("lease_until_ts"))
        if expiry is None:
            expiry = _parse_iso_utc(lease.get("lease_until"))
    elif lease is not None:
        corrupt_fields += 1
    if node is None:
        node = _valid_id(row.get("lease_node"))
    if worker is None:
        worker = _valid_id(row.get("worker_id"))
    if expiry is None:
        expiry = _finite(row.get("lease_until_ts"))
    if expiry is None:
        expiry = _parse_iso_utc(row.get("lease_until"))
    return node, worker, expiry, corrupt_fields


def _queue_section(rows, now, skew):
    counts = {state: 0 for state in JOB_STATES}
    counts["corrupt"] = 0
    leases = {"live": 0, "expired": 0, "unknown": 0}
    by_id = {}
    anonymous_corrupt = 0
    corrupt_fields = 0
    for row in rows:
        if not isinstance(row, dict):
            counts["corrupt"] += 1
            anonymous_corrupt += 1
            continue
        job_id = _valid_queue_id(row.get("id", row.get("job_id")))
        state = row.get("state")
        if job_id is None or state not in JOB_STATES:
            counts["corrupt"] += 1
            anonymous_corrupt += 1
            continue
        created_age = _age(now, row.get("created_ts"), skew)
        if created_age is None:
            created_ts = _parse_iso_utc(row.get("created_at"))
            created_age = _age(now, created_ts, skew) if created_ts else None
        item = {"job_id": job_id, "state": state,
                "attempts": _nonneg_int(row.get("attempts")),
                "created_age_seconds": created_age}
        if state == "leased":
            node, worker, expiry, bad = _lease_fields(row)
            corrupt_fields += bad
            if expiry is None or expiry < 0:
                lease_state, remaining = "unknown", None
            else:
                remaining = expiry - now
                lease_state = "live" if remaining > 0 else "expired"
            item.update({"node": node, "worker_id": worker,
                         "lease_state": lease_state,
                         "seconds_remaining": remaining,
                         # Fail closed: only a provably expired lease may
                         # be touched, and even then only via queue reap.
                         "do_not_touch": lease_state != "expired"})
        existing = by_id.get(job_id)
        if existing is None:
            by_id[job_id] = item
            continue
        counts["corrupt"] += 1
        if _QUEUE_ORDER[state] < _QUEUE_ORDER[existing["state"]]:
            by_id[job_id] = item
    items = list(by_id.values())
    for item in items:
        counts[item["state"]] += 1
        if item["state"] == "leased":
            leases[item["lease_state"]] += 1
    counts["total"] = len(items) + anonymous_corrupt
    leased = [i for i in items if i["state"] == "leased"]
    leased.sort(key=lambda i: (
        {"expired": 0, "unknown": 1, "live": 2}[i["lease_state"]],
        i["seconds_remaining"] if i["seconds_remaining"] is not None else 0.0,
        i["job_id"]))
    pending_ages = [i["created_age_seconds"] for i in items
                    if i["state"] == "pending"
                    and i["created_age_seconds"] is not None]
    section = {
        "counts": counts,
        "leases": leases,
        "leased": leased,
        "oldest_pending_age_seconds": max(pending_ages) if pending_ages else None,
        "corrupt_fields": corrupt_fields,
    }
    return section, items


def build_handover(now, peers=None, checkpoints=None, queue_jobs=None, *,
                   interval_seconds=15.0, miss_threshold=3, down_threshold=6,
                   max_future_skew_seconds=60.0, max_listed=50,
                   max_scanned=20_000, check_owner_alive=True,
                   source_states=None):
    """Compose a shift-handover packet from snapshots.  Pure and read-only.

    ``peers`` rows: ``{node_id, last_ts}`` (``last_ts=None`` = never seen).
    ``checkpoints`` rows: worker-checkpoint records (``job_id``, ``status``,
    timestamps, ``owner``).  ``queue_jobs`` rows: raw queue-state jobs or
    ``QueueStore.status()["jobs"]`` rows.  Extra fields in any row (prompts,
    answers, secrets) are ignored and never copied into the packet.

    Invalid arguments raise :class:`HandoverError`; corrupt data rows are
    counted in the packet and surfaced in ``watch_first``.
    """
    now_value = _finite(now)
    if now_value is None or now_value < 0:
        raise HandoverError("now must be a finite non-negative number")
    interval = _finite(interval_seconds)
    miss = _finite(miss_threshold)
    down = _finite(down_threshold)
    skew = _finite(max_future_skew_seconds)
    # Caps matter: interval*threshold overflowing to inf inside
    # classify_peer would classify every peer healthy.
    if interval is None or not 0 < interval <= 86_400:
        raise HandoverError("interval_seconds must be in (0, 86400]")
    if miss is None or down is None or not 0 <= miss <= down <= 10_000:
        raise HandoverError("thresholds must satisfy 0 <= miss <= down <= 10000")
    if skew is None or not 0 <= skew <= 86_400:
        raise HandoverError("max_future_skew_seconds must be in [0, 86400]")
    if _nonneg_int(max_listed) is None or not 1 <= max_listed <= 10_000:
        raise HandoverError("max_listed must be an int in [1, 10000]")
    if _nonneg_int(max_scanned) is None or not 1 <= max_scanned <= 1_000_000:
        raise HandoverError("max_scanned must be an int in [1, 1000000]")

    peer_rows, peer_overflow, peer_capped = _take(peers, "peers", max_scanned)
    cp_rows, cp_overflow, cp_capped = _take(
        checkpoints, "checkpoints", max_scanned)
    queue_rows, queue_overflow, queue_capped = _take(
        queue_jobs, "queue_jobs", max_scanned)

    peer_counts, peer_items = _peers_section(
        peer_rows, now_value, interval, miss, down, skew)
    cp_counts, cp_open = _checkpoints_section(
        cp_rows, now_value, skew, check_owner_alive)
    queue, _queue_items = _queue_section(queue_rows, now_value, skew)

    sources = {"heartbeat": "not_requested", "checkpoints": "not_requested",
               "queue": "not_requested"}
    if source_states is not None:
        if not isinstance(source_states, dict):
            raise HandoverError("source_states must be an object")
        for key, value in source_states.items():
            if key in sources and value in ("ok", "missing", "corrupt",
                                            "not_requested"):
                sources[key] = value
            elif key in sources:
                sources[key] = "corrupt"

    watch = []

    def add(priority, kind, ident, reason):
        watch.append({"priority": priority, "kind": kind, "id": ident,
                      "reason": reason})

    for item in peer_items:
        if item["liveness"] == "down":
            add(10, "peer_down", item["node_id"],
                f"peer {item['node_id']} down, last seen "
                f"{item['age_seconds']:.0f}s ago; confirm partition vs dead "
                "node before any takeover")
        elif item["liveness"] == "unknown":
            add(10, "peer_unknown", item["node_id"],
                f"peer {item['node_id']} has never been seen")
        elif item["liveness"] == "corrupt":
            add(10, "peer_corrupt", item["node_id"],
                f"peer {item['node_id']} heartbeat timestamp is corrupt")
        elif item["liveness"] == "degraded":
            add(60, "peer_degraded", item["node_id"],
                f"peer {item['node_id']} degraded, last seen "
                f"{item['age_seconds']:.0f}s ago")
    for name, state in sources.items():
        if state == "missing":
            add(15, "source_missing", name,
                f"{name} state source is missing; counts may be empty "
                "because the path is wrong, not because work is done")
        elif state == "corrupt":
            add(15, "source_corrupt", name,
                f"{name} state source is corrupt or unreadable; its "
                "counts cannot be trusted as complete")
    for name, overflow, capped in (
            ("peers", peer_overflow, peer_capped),
            ("checkpoints", cp_overflow, cp_capped),
            ("queue", queue_overflow, queue_capped)):
        if overflow:
            add(20, "input_overflow", name,
                f"{name} input exceeded the scan cap by "
                f"{overflow}{'+' if capped else ''} rows; counts are partial")
    if cp_counts["corrupt"]:
        add(20, "checkpoint_corrupt", None,
            f"{cp_counts['corrupt']} corrupt or duplicate checkpoint "
            "record(s); leave them in place for inspection")
    if queue["counts"]["corrupt"] or queue["corrupt_fields"]:
        add(20, "queue_corrupt", None,
            f"{queue['counts']['corrupt']} corrupt or duplicate queue "
            f"record(s), {queue['corrupt_fields']} corrupt lease field(s)")
    for item in queue["leased"]:
        if item["lease_state"] == "expired":
            add(30, "lease_expired", item["job_id"],
                f"job {item['job_id']} lease expired "
                f"{-item['seconds_remaining']:.0f}s ago; it will be reaped "
                "or failed on next queue access")
        elif item["lease_state"] == "unknown":
            add(30, "lease_unknown", item["job_id"],
                f"job {item['job_id']} lease expiry cannot be proven; "
                "treat as live, do-not-touch")
        elif item["seconds_remaining"] <= LEASE_WATCH_SECONDS:
            add(65, "lease_expiring", item["job_id"],
                f"job {item['job_id']} live lease expires in "
                f"{item['seconds_remaining']:.0f}s; do-not-touch")
    for item in cp_open:
        if item["status"] in ACTIVE_STATUSES and item["owner_alive"] is False:
            add(40, "checkpoint_orphan", item["job_id"],
                f"checkpoint {item['job_id']} is {item['status']} but its "
                "recorded owner is not alive; verify before resuming")
        elif item["status"] == "resumable":
            add(50, "checkpoint_resumable", item["job_id"],
                f"checkpoint {item['job_id']} is resumable")
    if queue["counts"]["pending"]:
        oldest = queue["oldest_pending_age_seconds"]
        age_text = (f", oldest {oldest:.0f}s old" if oldest is not None
                    else ", oldest age unknown")
        add(70, "queue_pending", None,
            f"{queue['counts']['pending']} job(s) pending{age_text}")
    failed = queue["counts"]["failed"] + cp_counts["failed"]
    if failed:
        add(80, "jobs_failed", None,
            f"{failed} failed job/checkpoint record(s) to review")
    watch.sort(key=lambda w: (w["priority"], w["kind"], w["id"] or ""))

    checklist = [_CHECK_PEERS]
    if any(i["liveness"] in ("down", "unknown", "corrupt")
           for i in peer_items):
        checklist.append(_CHECK_PEER_DOWN)
    if queue["leases"]["live"] or queue["leases"]["unknown"]:
        checklist.append(_CHECK_LIVE_LEASE)
    if queue["leases"]["expired"]:
        checklist.append(_CHECK_EXPIRED_LEASE)
    if (cp_counts["corrupt"] or queue["counts"]["corrupt"]
            or "corrupt" in sources.values()):
        checklist.append(_CHECK_CORRUPT)
    if any(i["status"] == "resumable"
           or (i["status"] in ACTIVE_STATUSES and i["owner_alive"] is False)
           for i in cp_open):
        checklist.append(_CHECK_ORPHAN)
    if queue["counts"]["pending"]:
        checklist.append(_CHECK_PENDING)
    checklist.extend([_CHECK_RERUN, _CHECK_READ_ONLY])

    leased_listed = queue["leased"][:max_listed]
    return {
        "version": VERSION,
        "kind": "shift_handover",
        "read_only": True,
        "generated_at": now_value,
        "verdict": "attention" if watch else "clear",
        "sources": {name: {"state": state} for name, state in sources.items()},
        "peers": {
            "counts": peer_counts,
            "items": peer_items[:max_listed],
            "items_truncated": max(0, len(peer_items) - max_listed),
            "overflow": peer_overflow,
        },
        "checkpoints": {
            "counts": cp_counts,
            "open": cp_open[:max_listed],
            "open_truncated": max(0, len(cp_open) - max_listed),
            "overflow": cp_overflow,
        },
        "queue": {
            "counts": queue["counts"],
            "leases": queue["leases"],
            "leased": leased_listed,
            "leased_truncated": max(0, len(queue["leased"]) - max_listed),
            "oldest_pending_age_seconds": queue["oldest_pending_age_seconds"],
            "corrupt_fields": queue["corrupt_fields"],
            "overflow": queue_overflow,
        },
        "watch_first": watch[:max_listed],
        "watch_truncated": max(0, len(watch) - max_listed),
        "checklist": checklist,
    }


def _read_bounded_regular(path, limit):
    """(bytes, "ok") | (None, "missing") | (None, "corrupt").

    O_NOFOLLOW + O_NONBLOCK + fstat regular-file check: a symlink, FIFO or
    device planted at a state path is corrupt, never followed or blocked
    on.  Oversized is corrupt, never truncated into a plausible snapshot.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) \
        | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "corrupt"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "corrupt"
        chunks = []
        total = 0
        while total <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > limit:
            return None, "corrupt"
        return b"".join(chunks), "ok"
    except OSError:
        return None, "corrupt"
    finally:
        os.close(fd)


def _parse_json_object(raw):
    """Strict-ish JSON object: duplicate keys are corrupt (ambiguous ids).

    NaN/Infinity literals parse (as in the checkpoint store) but every
    numeric field is finite-checked before use, so they surface as
    age-unknown / lease-unknown / corrupt-peer, never as fresh data.
    """
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    try:
        data = json.loads(raw.decode("utf-8"),
                          object_pairs_hook=no_duplicates)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _disk_checkpoints(directory, max_scanned):
    """(rows, source_state, files_seen) reading a checkpoint dir read-only.

    Only ``<checkpoint_key>.json`` files are read; ``.job.json`` specs
    (which hold prompts) are never opened.  A file whose job_id does not
    match its key filename is corrupt, mirroring
    ``CheckpointStore.all_checkpoints`` -- but unlike that API, nothing is
    quarantined or moved.
    """
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        return [], "missing", 0
    except OSError:
        return [], "corrupt", 0
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        return [], "corrupt", 0
    try:
        names = []
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.endswith(".json") \
                        and not entry.name.endswith(".job.json"):
                    names.append(entry.name)
                    if len(names) > max_scanned + _OVERFLOW_COUNT_CAP:
                        break
    except OSError:
        return [], "corrupt", 0
    names.sort()
    rows = []
    for name in names[:max_scanned]:
        stem = name[:-len(".json")]
        raw, state = _read_bounded_regular(
            os.path.join(str(directory), name), MAX_CHECKPOINT_BYTES)
        data = _parse_json_object(raw) if state == "ok" else None
        if data is None or checkpoint_key(str(data.get("job_id"))) + ".json" != name:
            placeholder = {"status": "corrupt"}
            if _valid_id(stem) is not None:
                placeholder["job_id"] = stem
            rows.append(placeholder)
        else:
            rows.append(data)
    overflow_rows = [{"status": "corrupt"}] * max(
        0, min(len(names) - max_scanned, _OVERFLOW_COUNT_CAP))
    return rows + overflow_rows, "ok", len(names)


def handover_from_disk(now, *, checkpoint_dir=None, queue_state_path=None,
                       heartbeat_state_path=None, peer_id="peer", **kwargs):
    """Build a handover packet from on-disk state, mutating nothing.

    Each source is optional; an explicitly given but missing/corrupt source
    is an attention item, never silently an empty-and-clear section.  The
    final path component is never followed if it is a symlink (parent
    components are the operator's explicit choice).  No filesystem path is
    copied into the packet.  Extra keyword arguments are passed to
    :func:`build_handover`.
    """
    if _valid_id(peer_id) is None:
        raise HandoverError("peer_id must be a bounded printable id")
    max_scanned = kwargs.get("max_scanned", 20_000)
    if _nonneg_int(max_scanned) is None or not 1 <= max_scanned <= 1_000_000:
        raise HandoverError("max_scanned must be an int in [1, 1000000]")
    source_states = {}
    peers = checkpoints = queue_jobs = None

    if heartbeat_state_path is not None:
        raw, state = _read_bounded_regular(
            heartbeat_state_path, MAX_STATE_BYTES)
        data = _parse_json_object(raw) if state == "ok" else None
        if state == "missing":
            source_states["heartbeat"] = "missing"
            peers = [{"node_id": peer_id, "last_ts": None}]
        elif data is None:
            source_states["heartbeat"] = "corrupt"
            peers = [{"node_id": peer_id, "last_ts": "corrupt"}]
        else:
            source_states["heartbeat"] = "ok"
            peers = [{"node_id": peer_id, "last_ts": data.get("peer_ts")}]

    if checkpoint_dir is not None:
        checkpoints, state, _seen = _disk_checkpoints(
            Path(checkpoint_dir).expanduser(), max_scanned)
        source_states["checkpoints"] = state

    if queue_state_path is not None:
        raw, state = _read_bounded_regular(
            Path(queue_state_path).expanduser(), MAX_QUEUE_BYTES)
        data = _parse_json_object(raw) if state == "ok" else None
        if state == "missing":
            source_states["queue"] = "missing"
            queue_jobs = []
        elif data is None or not isinstance(data.get("jobs"), list):
            source_states["queue"] = "corrupt"
            queue_jobs = []
        else:
            source_states["queue"] = "ok"
            queue_jobs = data["jobs"]

    return build_handover(now, peers=peers, checkpoints=checkpoints,
                          queue_jobs=queue_jobs,
                          source_states=source_states, **kwargs)


def _count(value):
    return value if _nonneg_int(value) is not None else 0


def render_handover(packet):
    """Deterministic plain-text rendering; ids/counts only.

    Only known fields, enums and fixed wording are rendered, so even a
    hand-crafted packet cannot smuggle prompts or secrets through here.
    """
    if not isinstance(packet, dict) or packet.get("version") != VERSION \
            or packet.get("kind") != "shift_handover" \
            or packet.get("verdict") not in ("clear", "attention"):
        raise HandoverError("not a shift-handover packet")
    lines = [f"shift handover: {packet['verdict']}"]
    peers = packet.get("peers") if isinstance(packet.get("peers"), dict) else {}
    counts = peers.get("counts") if isinstance(peers.get("counts"), dict) else {}
    lines.append(
        "peers: " + " ".join(
            f"{name}={_count(counts.get(name))}"
            for name in ("healthy", "degraded", "down", "unknown",
                         "corrupt", "total")))
    for item in peers.get("items") or []:
        if isinstance(item, dict) and _valid_id(item.get("node_id")) \
                and item.get("liveness") in _PEER_ORDER:
            lines.append(f"  peer {item['node_id']}: {item['liveness']}")
    cps = packet.get("checkpoints") \
        if isinstance(packet.get("checkpoints"), dict) else {}
    counts = cps.get("counts") if isinstance(cps.get("counts"), dict) else {}
    lines.append(
        "checkpoints: " + " ".join(
            f"{name}={_count(counts.get(name))}"
            for name in (*KNOWN_STATUSES, "corrupt", "total")))
    for item in cps.get("open") or []:
        if isinstance(item, dict) and _valid_id(item.get("job_id")) \
                and item.get("status") in _CHECKPOINT_ORDER:
            touch = " do-not-touch" if item.get("do_not_touch") is True else ""
            lines.append(f"  checkpoint {item['job_id']}: {item['status']}{touch}")
    queue = packet.get("queue") if isinstance(packet.get("queue"), dict) else {}
    counts = queue.get("counts") if isinstance(queue.get("counts"), dict) else {}
    leases = queue.get("leases") if isinstance(queue.get("leases"), dict) else {}
    lines.append(
        "queue: " + " ".join(
            f"{name}={_count(counts.get(name))}"
            for name in (*JOB_STATES, "corrupt", "total"))
        + " leases " + " ".join(
            f"{name}={_count(leases.get(name))}"
            for name in ("live", "expired", "unknown")))
    for item in queue.get("leased") or []:
        if isinstance(item, dict) and _valid_queue_id(item.get("job_id")) \
                and item.get("lease_state") in ("live", "expired", "unknown"):
            touch = " do-not-touch" if item.get("do_not_touch") is True else ""
            lines.append(
                f"  leased {item['job_id']}: {item['lease_state']}{touch}")
    lines.append("watch first:")
    watch = packet.get("watch_first")
    if isinstance(watch, list) and watch:
        for item in watch:
            if isinstance(item, dict) and item.get("kind") in _WATCH_REASONS:
                ident = _valid_id(item.get("id"))
                suffix = f" {ident}" if ident else ""
                lines.append(f"  - {item['kind']}{suffix}: "
                             f"{_WATCH_REASONS[item['kind']]}")
    else:
        lines.append("  - nothing")
    lines.append("checklist:")
    checklist = packet.get("checklist")
    if isinstance(checklist, list):
        for step in checklist:
            if step in _KNOWN_CHECKLIST:
                lines.append(f"  - {step}")
    return "\n".join(lines) + "\n"
