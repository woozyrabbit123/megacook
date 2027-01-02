"""Offline node-drain plan: heartbeat peer + queue leases + checkpoints.

Before stopping or rebooting one rig, the operator needs one answer that
today requires eyeballing three subsystems at once: is the peer alive to
take over (:mod:`megacook.heartbeat`), which remote-queue jobs does this
node still hold under lease (:mod:`megacook.remote_queue`), and could
each of those jobs resume from its worker checkpoint
(:mod:`megacook.worker_checkpoint`) if it had to move?

:func:`plan_node_drain` composes *snapshots* of those three into a plan:

* live leases on this node are ``finish`` -- never requeue early, however
  ready the checkpoint looks; the earliest requeue moment is lease expiry
  plus the clock-skew guard, because the queue server's clock may lag the
  local one and still see the lease live;
* leases already expired beyond the skew guard are
  ``requeue_after_lease_expiry`` (or ``will_fail_on_lease_expiry`` when
  the attempt budget is spent, mirroring ``QueueStore._expire``);
* ``safe_to_stop`` is true only when no live (or possibly-live) lease and
  no orphan active checkpoint remains.  Peer health gates
  ``handover_ready`` separately: with no live lease, stopping is safe
  even if the peer is down -- pending jobs simply wait in the queue.

The plan executes nothing.  It takes plain snapshots (a
``QueueStore.status()`` dict or raw queue-state rows, this node's checkpoint rows as
from ``CheckpointStore.all_checkpoints()``, and peer state as a dict or a
``Heartbeat``-shaped object) precisely because the live accessors mutate:
``status()`` reaps expired leases and ``all_checkpoints()`` quarantines
corrupt files.  Nothing here reads or writes files, probes processes, or
mutates its inputs, and prompts, answers, lease ids (a capability: whoever
holds one can finish/abandon the job) and checkpoint session ids are
withheld from the output.

Corrupt rows fail closed: a leased row whose expiry, node or id cannot be
trusted is treated as a live lease and blocks the stop verdict, because
the alternative -- requeueing a job another worker still holds -- is the
one outcome leases exist to prevent.
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timezone

from .heartbeat import classify_peer
from .remote_queue import JOB_ID_RE, JOB_STATES
from .worker_checkpoint import (
    ACTIVE_STATUSES,
    KNOWN_STATUSES,
    RESUMABLE_STATUSES,
    TERMINAL_STATUSES,
)

MAX_ROWS = 10_000
# Same sanity ceiling heartbeat applies to peer timestamps (2100-01-01 UTC):
# a lease expiring after that is corrupt, not a reason to wait millennia --
# but it still blocks, because its real expiry is unknown.
_MAX_TS = 4102444800.0
_PEER_STATUSES = ("healthy", "degraded", "down", "unknown", "disabled")
_SEVERITY = {"healthy": 0, "degraded": 1, "unknown": 2, "down": 3}
_ISO_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})")


def _finite(value):
    """float(value) for a non-bool finite int/float, else None (no coercion)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _clean_text(value, limit):
    """value if it is a short printable string, else None."""
    if not isinstance(value, str) or not value or len(value) > limit:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        return None
    return value


def _parse_iso_ts(value):
    """Epoch seconds for a strict ISO-8601 timestamp with zone, else None."""
    if not isinstance(value, str) or len(value) > 32 \
            or not _ISO_RE.fullmatch(value):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc).timestamp()


def _lease_expiry(lease):
    """(expiry_ts, corrupt_reason) from a lease dict or status-row fields."""
    numeric = lease.get("lease_until_ts")
    iso = lease.get("lease_until")
    ts = None
    if numeric is not None:
        ts = _finite(numeric)
        if ts is None:
            return None, "lease_until_ts is not a finite number"
    if iso is not None:
        iso_ts = _parse_iso_ts(iso)
        if iso_ts is None:
            return None, "lease_until is not a valid timestamp"
        if ts is not None and abs(ts - iso_ts) > 2.0:
            return None, "lease_until and lease_until_ts disagree"
        ts = iso_ts if ts is None else ts
    if ts is None:
        return None, "lease expiry is missing"
    if ts < 0 or ts > _MAX_TS:
        return None, "lease expiry is outside the sane range"
    return ts, None


def _peer_snapshot(peer, node_id, now, skew, warnings):
    """Normalise peer state; returns (peer_dict, handover_ready)."""
    if peer is None:
        return {"peer_id": None, "status": "unknown",
                "last_peer_ts": None, "age_seconds": None}, False
    if isinstance(peer, dict):
        get = peer.get
        h = {}
    else:  # Heartbeat-shaped object: attributes plus its config section.
        get = lambda key, default=None: getattr(peer, key, default)  # noqa: E731
        h = getattr(peer, "h", None) or {}
        if not isinstance(h, dict):
            h = {}
    peer_id = _clean_text(get("peer_id") or get("node_id") or h.get("peer_id"), 64)
    claimed = get("peer_status")
    status_field = get("status")
    router = None
    if claimed is None and isinstance(status_field, str):
        claimed = status_field
    if isinstance(status_field, dict):  # heartbeat message: status is a role dict
        router = status_field.get("router")
    if claimed is not None and claimed not in _PEER_STATUSES:
        warnings.append("peer status %r is not recognised; treating as unknown"
                        % (claimed if isinstance(claimed, str) else type(claimed).__name__,))
        claimed = "unknown"
    raw_ts = get("last_peer_ts")
    if raw_ts is None:
        raw_ts = get("ts")
    last_ts = _finite(raw_ts) if raw_ts is not None else None
    if raw_ts is not None and (last_ts is None or last_ts < 0 or last_ts > _MAX_TS):
        warnings.append("peer timestamp is corrupt; treating peer as unknown")
        last_ts = None
        claimed = "unknown" if claimed != "disabled" else claimed
    status = claimed or "unknown"
    if last_ts is not None and status != "disabled":
        if last_ts > now + skew:
            warnings.append(
                "peer timestamp is %.0fs ahead of the local clock, beyond the "
                "%.0fs skew guard; treating peer as unknown"
                % (last_ts - now, skew))
            status = "unknown"
        else:
            def threshold(key, default):
                raw = get(key)
                if raw is None:
                    raw = h.get(key)
                if raw is None:
                    return default
                value = _finite(raw)
                # Present but corrupt: -1 makes classify_peer fail closed
                # (down) instead of silently using a healthy default.
                return value if value is not None else -1.0
            classified = classify_peer(
                last_ts, now, threshold("interval_seconds", 15.0),
                threshold("miss_threshold", 3.0),
                threshold("down_threshold", 6.0))
            # A stale timestamp overrides a healthy claim, and a down claim
            # is never upgraded by a fresh timestamp: take the worse.
            if _SEVERITY[classified] > _SEVERITY[status]:
                status = classified
    age = None if last_ts is None else max(0.0, now - last_ts)
    ready = status == "healthy"
    if peer_id is None:
        warnings.append("peer identity is missing; handover is unverified")
        ready = False
    elif peer_id == node_id:
        warnings.append("peer id equals this node id; handover is unverified")
        ready = False
    if router is not None and router != "ok":
        warnings.append("peer router reports %r; handover is not ready"
                        % (router if isinstance(router, str) else "not ok",))
        ready = False
    return {"peer_id": peer_id, "status": status, "last_peer_ts": last_ts,
            "age_seconds": age}, ready


def _checkpoint_readiness(cp, duplicate, now, skew, max_age):
    """(ready, reason, status_label, has_session) for one checkpoint row."""
    if cp is None:
        return False, "no checkpoint snapshot for this job", "missing", False
    status = cp.get("status")
    has_session = bool(_clean_text(cp.get("session_id"), 256))
    if duplicate:
        return False, "duplicate checkpoint rows; readiness is ambiguous", \
            status if status in KNOWN_STATUSES else "corrupt", has_session
    if status == "corrupt" or status not in KNOWN_STATUSES:
        return False, "checkpoint is corrupt or has an unknown status", \
            "corrupt", has_session
    if status in TERMINAL_STATUSES:
        return True, "checkpoint is terminal; nothing to resume", status, has_session
    if status in RESUMABLE_STATUSES:
        return True, "checkpoint is resumable", status, has_session
    steps = cp.get("steps", 0)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        return False, "checkpoint steps field is corrupt", status, has_session
    if status == "claimed" and steps == 0:
        return True, "claimed but not started; nothing to lose", status, has_session
    if steps > 0 and not has_session:
        return False, "progress recorded but no session to resume from", \
            status, has_session
    stamps = [_finite(cp.get(field)) for field in ("updated_at", "heartbeat_at")]
    stamps = [s for s in stamps if s is not None and 0 <= s <= _MAX_TS]
    if not stamps:
        if steps == 0 and not has_session:
            return True, "no progress recorded; nothing to lose", status, has_session
        return False, "checkpoint freshness cannot be verified", status, has_session
    freshest = max(stamps)
    if freshest > now + skew:
        return False, "checkpoint timestamp is ahead of the local clock " \
                      "beyond the skew guard", status, has_session
    if max_age is not None and now - freshest > max_age:
        return False, "checkpoint is stale (%.0fs old)" % (now - freshest), \
            status, has_session
    return True, "fresh checkpoint with a resumable session", status, has_session


def plan_node_drain(node_id, *, now, peer=None, queue, checkpoints=(),
                    max_skew_seconds=60.0, checkpoint_max_age_seconds=900.0):
    """Build an offline drain plan for ``node_id`` from snapshots.

    ``queue`` is a ``QueueStore.status()`` dict, a raw ``{"jobs": [...]}``
    state dict, or a list of job rows.  ``checkpoints`` is a list of
    checkpoint rows or a ``{job_id: row}`` mapping.  ``peer`` is a dict
    (``peer_id``/``peer_status``/``last_peer_ts`` plus optional heartbeat
    thresholds, or a decoded heartbeat message) or a ``Heartbeat``-shaped
    object.  Returns a JSON-ready dict; executes and mutates nothing.
    """
    if _clean_text(node_id, 64) is None:
        raise ValueError("node_id must be a short printable string")
    now_value = _finite(now)
    if now_value is None or now_value < 0 or now_value > _MAX_TS:
        raise ValueError("now must be a finite epoch timestamp")
    now = now_value
    skew = _finite(max_skew_seconds)
    if skew is None or skew < 0 or skew > 3600:
        raise ValueError("max_skew_seconds must be between 0 and 3600")
    if checkpoint_max_age_seconds is not None:
        max_age = _finite(checkpoint_max_age_seconds)
        if max_age is None or max_age < 0:
            raise ValueError("checkpoint_max_age_seconds must be non-negative or None")
    else:
        max_age = None
    if isinstance(queue, dict):
        jobs = queue.get("jobs")
        active = queue.get("active")
        queue_max_attempts = queue.get("max_attempts")
    elif isinstance(queue, (list, tuple)):
        jobs, active, queue_max_attempts = list(queue), None, None
    else:
        jobs = None
    if not isinstance(jobs, (list, tuple)):
        raise ValueError("queue must be a status/state dict with a jobs list, "
                         "or a list of job rows")
    if isinstance(checkpoints, dict):
        checkpoint_rows = []
        for key, row in checkpoints.items():
            if isinstance(row, dict) and "job_id" not in row:
                row = {**row, "job_id": key}
            checkpoint_rows.append(row)
    elif isinstance(checkpoints, (list, tuple)):
        checkpoint_rows = list(checkpoints)
    else:
        raise ValueError("checkpoints must be a list of rows or a job_id mapping")

    warnings, blockers = [], []
    peer_info, handover_ready = _peer_snapshot(peer, node_id, now, skew, warnings)
    counts = {"total": len(jobs), "pending": 0, "leased_here": 0,
              "other_node_leases": 0, "terminal": 0, "corrupt_rows": 0}

    def result(entries, verdict, safe, earliest):
        lists = {name: list(dict.fromkeys(
                     e["job_id"] for e in entries if e["action"] == action))
                 for name, action in (
                     ("finish_job_ids", "finish"),
                     ("wait_job_ids", "wait_lease_expiry"),
                     ("requeue_job_ids", "requeue_after_lease_expiry"),
                     ("will_fail_job_ids", "will_fail_on_lease_expiry"),
                     ("blocked_job_ids", "blocked"))}
        actions = ["stop claiming new work on %s" % node_id]
        if lists["finish_job_ids"] or lists["wait_job_ids"]:
            actions.append(
                "let live leases finish; do not requeue or abandon them "
                "before lease expiry plus the %.0fs skew guard" % skew)
        if lists["requeue_job_ids"]:
            actions.append("expired leases may be requeued by the queue "
                           "for the peer to claim")
        if lists["will_fail_job_ids"]:
            actions.append("expired leases with no attempts left will be "
                           "marked failed by the queue, not requeued")
        if blockers:
            actions.append("resolve the blockers below before stopping; "
                           "the plan cannot prove the node is idle")
        elif safe:
            actions.append("%s is safe to stop" % node_id)
        if not handover_ready:
            actions.append("peer is not ready to receive work (%s); "
                           "requeued jobs will wait in the queue"
                           % peer_info["status"])
        return {
            "node_id": node_id, "generated_at": now,
            "generated_at_iso": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "verdict": verdict, "safe_to_stop": safe,
            "handover_ready": handover_ready, "peer": peer_info,
            "earliest_safe_stop_at": earliest,
            "wait_seconds": None if earliest is None
                            else max(0.0, earliest - now),
            "max_skew_seconds": skew, "counts": counts, "jobs": entries,
            **lists, "blockers": blockers, "warnings": warnings,
            "next_actions": actions, "executes_nothing": True,
        }

    if len(jobs) > MAX_ROWS or len(checkpoint_rows) > MAX_ROWS:
        blockers.append("snapshot exceeds %d rows; refusing to plan from a "
                        "truncated view that could hide a live lease" % MAX_ROWS)
        return result([], "blocked", False, None)

    # ---- checkpoints, indexed by job id --------------------------------
    cp_by_job, cp_duplicates = {}, set()
    for index, row in enumerate(checkpoint_rows):
        if not isinstance(row, dict) \
                or _clean_text(row.get("job_id"), 256) is None:
            blockers.append("checkpoint row %d is corrupt and may be active "
                            "work on this node" % index)
            continue
        job_id = row["job_id"]
        if job_id in cp_by_job:
            cp_duplicates.add(job_id)
        else:
            cp_by_job[job_id] = row
    for job_id in sorted(cp_duplicates):
        warnings.append("duplicate checkpoint rows for job %s" % job_id)

    # ---- queue rows ------------------------------------------------------
    seen_ids, duplicate_ids = set(), set()
    for row in jobs:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            if row["id"] in seen_ids:
                duplicate_ids.add(row["id"])
            seen_ids.add(row["id"])

    entries, leased_here_ids = [], set()
    earliest = now
    for index, row in enumerate(jobs):
        if not isinstance(row, dict):
            counts["corrupt_rows"] += 1
            blockers.append("queue row %d is not an object; it may hide a "
                            "live lease" % index)
            continue
        job_id = row.get("id")
        state = row.get("state")
        lease = row.get("lease") if isinstance(row.get("lease"), dict) else None
        # status() rows flatten the lease; raw state rows nest it.
        flat = {"node": row.get("lease_node"), "worker_id": row.get("worker_id"),
                "lease_until": row.get("lease_until"),
                "lease_until_ts": row.get("lease_until_ts")}
        lease_view = lease if lease is not None else (
            flat if any(v is not None for v in flat.values()) else None)
        lease_node = _clean_text(lease_view.get("node"), 64) if lease_view else None
        if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id) \
                or ".." in job_id:
            counts["corrupt_rows"] += 1
            blockers.append("queue row %d has an invalid job id; it may hide "
                            "a live lease" % index)
            continue
        if state not in JOB_STATES:
            counts["corrupt_rows"] += 1
            blockers.append("job %s has an unknown state; treating it as "
                            "possibly leased here" % job_id)
            entries.append(_entry(job_id, "blocked", True, None, None, row,
                                  cp_by_job, cp_duplicates, now, skew, max_age))
            leased_here_ids.add(job_id)
            continue
        if lease is not None and flat["node"] is not None \
                and flat["node"] != lease.get("node"):
            counts["corrupt_rows"] += 1
            blockers.append("job %s has contradictory lease nodes; treating "
                            "it as possibly leased here" % job_id)
            leased_here_ids.add(job_id)
            if state == "leased":
                entries.append(_entry(job_id, "blocked", True, None, lease,
                                      row, cp_by_job, cp_duplicates, now,
                                      skew, max_age))
            continue
        if state == "pending":
            counts["pending"] += 1
        elif state in ("done", "failed"):
            counts["terminal"] += 1
        if state != "leased":
            # A pending/terminal row still carrying this node's unexpired
            # lease is inconsistent: work may still be running here.
            if lease_view is not None and lease_node == node_id:
                expiry, corrupt = _lease_expiry(lease_view)
                if corrupt or expiry + skew > now:
                    blockers.append(
                        "job %s is %s but still carries this node's lease; "
                        "treating it as possibly running" % (job_id, state))
                    leased_here_ids.add(job_id)
            continue
        # leased
        if lease_view is None or lease_node is None:
            counts["corrupt_rows"] += 1
            blockers.append("job %s is leased but its lease node is missing "
                            "or corrupt; it may be held here" % job_id)
            entries.append(_entry(job_id, "blocked", True, None, lease_view,
                                  row, cp_by_job, cp_duplicates, now, skew,
                                  max_age))
            leased_here_ids.add(job_id)
            continue
        if lease_node != node_id:
            counts["other_node_leases"] += 1
            continue
        counts["leased_here"] += 1
        leased_here_ids.add(job_id)
        expiry, corrupt = _lease_expiry(lease_view)
        if corrupt:
            counts["corrupt_rows"] += 1
            blockers.append("job %s lease is corrupt (%s); treating it as "
                            "live" % (job_id, corrupt))
            entries.append(_entry(job_id, "blocked", True, None, lease_view,
                                  row, cp_by_job, cp_duplicates, now, skew,
                                  max_age))
            continue
        if job_id in duplicate_ids:
            blockers.append("duplicate queue rows for leased job %s; which "
                            "lease is real is ambiguous" % job_id)
            entries.append(_entry(job_id, "blocked", True, expiry, lease_view,
                                  row, cp_by_job, cp_duplicates, now, skew,
                                  max_age))
            continue
        requeue_not_before = expiry + skew
        attempts, max_attempts = _attempts(row, queue_max_attempts)
        if expiry > now:
            action, live = "finish", True
        elif now <= requeue_not_before:
            # Past nominal expiry but inside the skew guard: the queue
            # server may still see this lease live.
            action, live = "wait_lease_expiry", True
        elif attempts is None or max_attempts is None:
            action, live = "requeue_or_fail_after_lease_expiry", False
            warnings.append("job %s attempt counts are missing or corrupt; "
                            "whether expiry requeues or fails it is unknown"
                            % job_id)
        elif attempts >= max_attempts:
            action, live = "will_fail_on_lease_expiry", False
        else:
            action, live = "requeue_after_lease_expiry", False
        if live:
            earliest = max(earliest, requeue_not_before)
        entry = _entry(job_id, action, live, expiry, lease_view, row,
                       cp_by_job, cp_duplicates, now, skew, max_age)
        entry["requeue_not_before"] = requeue_not_before
        entry["wait_seconds"] = max(0.0, requeue_not_before - now) if live else 0.0
        entry["attempts"], entry["max_attempts"] = attempts, max_attempts
        if not entry["checkpoint_ready"] and action != "finish":
            warnings.append("job %s checkpoint is not ready: %s"
                            % (job_id, entry["checkpoint_reason"]))
        entries.append(entry)

    for job_id in sorted(duplicate_ids):
        if job_id not in leased_here_ids:
            warnings.append("duplicate queue rows for job %s" % job_id)

    # ---- status() "active" cross-check: a lease the jobs list hides ----
    if active is not None:
        if not isinstance(active, (list, tuple)):
            blockers.append("queue active list is corrupt; it may hide a "
                            "live lease")
        else:
            for index, row in enumerate(active):
                if not isinstance(row, dict):
                    blockers.append("queue active row %d is corrupt" % index)
                    continue
                active_id = row.get("job_id") or row.get("id")
                active_node = _clean_text(row.get("node"), 64)
                if active_node is None:
                    blockers.append("queue active row %d has no valid node; "
                                    "it may be a lease here" % index)
                elif active_node == node_id and active_id not in leased_here_ids:
                    blockers.append(
                        "job %s is actively leased here but has no leased "
                        "queue row; treating it as a hidden live lease"
                        % (active_id if isinstance(active_id, str)
                           and JOB_ID_RE.fullmatch(active_id) else index,))

    # ---- orphan checkpoints: local work the queue does not account for --
    for job_id, row in sorted(cp_by_job.items()):
        if job_id in leased_here_ids:
            continue
        status = row.get("status")
        if status in ACTIVE_STATUSES or status not in KNOWN_STATUSES:
            blockers.append(
                "checkpoint for job %s is %s but the job holds no lease "
                "here; local work may still be running"
                % (job_id, status if _clean_text(status, 32) else "corrupt"))
        elif status in RESUMABLE_STATUSES and job_id not in seen_ids:
            warnings.append("resumable checkpoint for job %s has no queue "
                            "row to requeue into" % job_id)

    entries.sort(key=lambda e: e["job_id"])
    if blockers:
        return result(entries, "blocked", False, None)
    if any(e["lease_live"] for e in entries):
        return result(entries, "wait_for_leases", False, earliest)
    return result(entries, "safe_to_stop", True, now)


def _attempts(row, queue_max_attempts):
    attempts = row.get("attempts")
    max_attempts = row.get("max_attempts", queue_max_attempts)
    if isinstance(attempts, bool) or not isinstance(attempts, int) \
            or attempts < 0:
        attempts = None
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) \
            or not 1 <= max_attempts <= 20:
        max_attempts = None
    return attempts, max_attempts


def _entry(job_id, action, live, expiry, lease_view, row, cp_by_job,
           cp_duplicates, now, skew, max_age):
    ready, reason, cp_status, has_session = _checkpoint_readiness(
        cp_by_job.get(job_id), job_id in cp_duplicates, now, skew, max_age)
    worker_id = _clean_text((lease_view or {}).get("worker_id"), 96)
    return {
        "job_id": job_id, "action": action, "lease_live": live,
        "lease_until_ts": expiry,
        "lease_until_iso": None if expiry is None else time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(expiry)),
        "requeue_not_before": None, "wait_seconds": None,
        "worker_id": worker_id,
        "attempts": row.get("attempts") if isinstance(row.get("attempts"), int)
                    and not isinstance(row.get("attempts"), bool) else None,
        "max_attempts": None,
        "checkpoint_status": cp_status, "checkpoint_ready": ready,
        "checkpoint_reason": reason, "has_session": has_session,
    }
