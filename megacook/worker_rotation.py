"""Offline worker-rotation plan: keep / rotate / retire, executing nothing.

Three existing views of the worker fleet each answer only part of "should
this worker stay, be replaced, or go away?":

* :meth:`megacook.opencode_workers.WorkerPool.summary` -- pool status
  (desired/running/queue depth, provider backoff, per-model outcomes);
* :mod:`megacook.heartbeat` -- peer-node liveness
  (:func:`megacook.heartbeat.classify_peer`);
* :class:`megacook.worker_checkpoint.CheckpointStore` inventory
  (``all_checkpoints()``) -- per-job claimed/running/resumable/terminal
  records with their owner process identity.

This module composes snapshots of all three into one deterministic,
strict-JSON-safe plan, one entry per worker with machine-readable reasons.
It is a pure function of its inputs: it opens no files, touches no network,
starts/kills/restarts nothing, and never mutates its arguments.  Acting on
the plan (or not) is entirely the caller's decision.

Typical use::

    plan = plan_worker_rotation(
        pool_status=pool.summary(),
        heartbeat={"peer_id": hb.h["peer_id"], "peer_status": hb.peer_status,
                   "last_peer_ts": hb.last_peer_ts},
        checkpoints=pool.checkpoints.all_checkpoints(),
    )

Workers may also be listed explicitly (``workers=[{"worker_id": ...,
"heartbeat_at": ..., "started_at": ..., "model": ...,
"lease_until_ts": ...}, ...]``); checkpoints are matched to them by owner
instance/pid or job id, and any checkpoint that matches no listed worker is
surfaced as its own derived worker rather than silently dropped.  With no
explicit list, workers are derived by grouping checkpoints by owner.

Safety rules (fail closed, in priority order):

* A worker holding a live lease -- an unexpired ``lease_until_ts``, or an
  active (claimed/running) checkpoint whose owner or recorded child process
  is still the same live process -- is **never** rotated or retired,
  whatever its heartbeat, age or failure stats say.
* Unverifiable evidence (a lease with no parseable expiry, a corrupt
  checkpoint, a future/corrupt heartbeat timestamp, an active checkpoint
  with no identifiable owner) keeps the worker and marks it ``blocked``:
  the plan never destroys work it cannot prove is finished.
* Only then do liveness (degraded -> rotate, down -> retire/rotate),
  resumable work, age, model health and surplus-over-desired apply.

Output never echoes prompts, answers, errors, session ids, paths or any
other free-form input field: only sanitised ids/models, counts, ages and
fixed reason codes.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone

from .heartbeat import classify_peer
from .worker_checkpoint import (
    ACTIVE_STATUSES,
    RESUMABLE_STATUSES,
    TERMINAL_STATUSES,
    owner_alive,
    same_process_alive,
)

__all__ = ["plan_worker_rotation", "MAX_WORKERS", "MAX_CHECKPOINTS"]

MAX_WORKERS = 10_000
MAX_CHECKPOINTS = 100_000
# A lease expiring further out than this is corrupt evidence, not a live
# lease pinning the worker forever (real leases are minutes-to-hours).
MAX_LEASE_HORIZON_SECONDS = 7 * 86400.0
_MAX_TEXT = 128
_MAX_JOB_IDS = 20
_MAX_MODELS = 50
_KNOWN_CP_STATUSES = ACTIVE_STATUSES + RESUMABLE_STATUSES + TERMINAL_STATUSES + ("corrupt",)
_DEAD_WORKER_STATUSES = ("dead", "failed", "retired", "stopped")


def _num(value):
    """Finite non-bool number as float, else None (never coerced)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _count(value):
    number = _num(value)
    if number is None or number < 0 or number != int(number):
        return None
    return int(number)


def _text(value):
    """Short printable identifier, else None. Control chars never survive."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > _MAX_TEXT:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return None
    return text


def _parse_ts(value):
    """Epoch seconds from a number or an ISO-8601 string, else None."""
    number = _num(value)
    if number is not None:
        return number
    if isinstance(value, str) and len(value) <= 64:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        try:
            return parsed.timestamp()
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _round(value):
    return None if value is None else round(float(value), 3)


class _Worker:
    __slots__ = ("worker_id", "explicit", "model", "status", "heartbeat_ts",
                 "heartbeat_corrupt", "started_ts", "started_corrupt",
                 "lease_until", "lease_live", "lease_unverifiable",
                 "checkpoints", "job_ids", "corrupt", "active_live",
                 "active_dead", "active_unverifiable", "resumable")

    def __init__(self, worker_id, explicit=False):
        self.worker_id = worker_id
        self.explicit = explicit
        self.model = None
        self.status = None
        self.heartbeat_ts = None
        self.heartbeat_corrupt = False
        self.started_ts = None
        self.started_corrupt = False
        self.lease_until = None
        self.lease_live = False
        self.lease_unverifiable = False
        self.checkpoints = []
        self.job_ids = []
        self.corrupt = False
        self.active_live = False
        self.active_dead = False
        self.active_unverifiable = False
        self.resumable = False


def _absorb_lease(worker, source, now):
    """Fold any lease evidence in ``source`` into ``worker`` (fail closed)."""
    lease = source.get("lease")
    until = None
    present = False
    if lease is not None:
        present = True
        if isinstance(lease, dict):
            owner = _text(lease.get("worker_id"))
            if owner is not None and owner != worker.worker_id:
                worker.lease_unverifiable = True
                return
            until = _parse_ts(lease.get("lease_until_ts", lease.get("lease_until")))
        else:
            worker.lease_unverifiable = True
            return
    for key in ("lease_until_ts", "lease_until"):
        if source.get(key) is not None:
            present = True
            parsed = _parse_ts(source.get(key))
            if parsed is None:
                worker.lease_unverifiable = True
                return
            until = parsed if until is None else max(until, parsed)
    if source.get("leased") is True or source.get("lease_live") is True:
        present = True
        if until is None:
            worker.lease_unverifiable = True
            return
    if not present:
        return
    if until is None:
        worker.lease_unverifiable = True
        return
    if until > now + MAX_LEASE_HORIZON_SECONDS:
        worker.lease_unverifiable = True
        return
    if worker.lease_until is None or until > worker.lease_until:
        worker.lease_until = until
    if until > now:  # at expiry the lease is already lost (remote_queue)
        worker.lease_live = True


def _absorb_timestamp(worker, value, now, max_skew, *, heartbeat):
    """Record a heartbeat/start timestamp; future or corrupt fails closed."""
    if value is None:
        return
    ts = _parse_ts(value)
    if ts is None or ts > now + max_skew:
        if heartbeat:
            worker.heartbeat_corrupt = True
        else:
            worker.started_corrupt = True
        return
    if heartbeat:
        if worker.heartbeat_ts is None or ts > worker.heartbeat_ts:
            worker.heartbeat_ts = ts
    elif worker.started_ts is None or ts < worker.started_ts:
        worker.started_ts = ts


def _checkpoint_worker_id(cp, index):
    owner = cp.get("owner") if isinstance(cp, dict) else None
    if isinstance(owner, dict):
        instance = _text(owner.get("instance"))
        if instance is not None:
            return instance
        pid = _count(owner.get("pid"))
        if pid:
            return f"pid-{pid}"
    job_id = _text(cp.get("job_id")) if isinstance(cp, dict) else None
    if job_id is not None:
        return f"checkpoint-{job_id}"[:_MAX_TEXT]
    return f"checkpoint-unknown-{index}"


def _absorb_checkpoint(worker, cp, now, max_skew):
    worker.checkpoints.append(cp)
    if not isinstance(cp, dict):
        worker.corrupt = True
        return
    job_id = _text(cp.get("job_id"))
    status = cp.get("status")
    if job_id is None or status not in _KNOWN_CP_STATUSES or status == "corrupt":
        worker.corrupt = True
    if job_id is not None and job_id not in worker.job_ids:
        worker.job_ids.append(job_id)
    for field in ("created_at", "updated_at", "heartbeat_at"):
        if field in cp and cp[field] is not None and _num(cp[field]) is None:
            worker.corrupt = True
    _absorb_lease(worker, cp, now)
    created = _num(cp.get("created_at"))
    if created is not None:
        _absorb_timestamp(worker, created, now, max_skew, heartbeat=False)
    if status in RESUMABLE_STATUSES:
        worker.resumable = True
        _absorb_timestamp(worker, cp.get("heartbeat_at"), now, max_skew, heartbeat=True)
    elif status in ACTIVE_STATUSES:
        _absorb_timestamp(worker, cp.get("heartbeat_at"), now, max_skew, heartbeat=True)
        owner = cp.get("owner")
        child_pid, child_start = cp.get("child_pid"), cp.get("child_start")
        owner_identifiable = isinstance(owner, dict) and bool(_count(owner.get("pid"))) \
            and (owner.get("start") is None or _count(owner.get("start")) is not None)
        child_identifiable = child_pid is None or (
            bool(_count(child_pid)) and _count(child_start) is not None)
        if cp.get("owner_alive") is True or (
                isinstance(owner, dict) and owner and owner_alive(owner)):
            worker.active_live = True
        elif child_pid is not None and child_start is not None \
                and same_process_alive(child_pid, child_start):
            worker.active_live = True
        elif owner_identifiable and child_identifiable:
            # Identifiable owner (and child, if any), provably not live.
            worker.active_dead = True
        else:
            # Active work with nobody identifiable holding it: never guess.
            worker.active_unverifiable = True
    model = _text(cp.get("model"))
    if model is not None:
        if worker.model is None:
            worker.model = model
        elif worker.model != model and not worker.explicit:
            worker.model = None  # mixed-model owner: no single model to judge


def plan_worker_rotation(pool_status=None, heartbeat=None, checkpoints=(),
                         workers=None, *, now=None, heartbeat_interval=None,
                         miss_threshold=None, down_threshold=None,
                         max_skew_seconds=60.0, rotate_after_seconds=3600.0,
                         retire_after_seconds=86400.0):
    """Build the offline keep/rotate/retire plan described in the module doc.

    ``pool_status`` is a ``WorkerPool.summary()``-shaped mapping (or None),
    ``heartbeat`` a mapping with ``peer_id``/``peer_status``/``last_peer_ts``
    (or a bare status string, or None), ``checkpoints`` an iterable of
    checkpoint mappings, and ``workers`` an optional explicit worker list.
    Raises ``ValueError`` for invalid clocks/thresholds or oversized input.
    """
    now_value = time.time() if now is None else _num(now)
    if now_value is None:
        raise ValueError("now must be a finite number")
    now = now_value

    hb = heartbeat if isinstance(heartbeat, dict) else {}
    interval = _num(heartbeat_interval if heartbeat_interval is not None
                    else hb.get("interval_seconds", 15))
    miss = _num(miss_threshold if miss_threshold is not None
                else hb.get("miss_threshold", 3))
    down = _num(down_threshold if down_threshold is not None
                else hb.get("down_threshold", 6))
    max_skew = _num(max_skew_seconds)
    rotate_after = _num(rotate_after_seconds)
    retire_after = _num(retire_after_seconds)
    if interval is None or interval <= 0:
        raise ValueError("heartbeat_interval must be positive")
    if miss is None or down is None or miss < 0 or down < miss:
        raise ValueError("thresholds must satisfy 0 <= miss <= down")
    if max_skew is None or max_skew < 0:
        raise ValueError("max_skew_seconds must be non-negative")
    if rotate_after is None or retire_after is None \
            or rotate_after < 0 or retire_after < rotate_after:
        raise ValueError("ages must satisfy 0 <= rotate_after <= retire_after")

    pool = pool_status if isinstance(pool_status, dict) else {}
    if pool_status is not None and not isinstance(pool_status, dict):
        raise ValueError("pool_status must be a mapping or None")
    if heartbeat is not None and not isinstance(heartbeat, (dict, str)):
        raise ValueError("heartbeat must be a mapping, a status string or None")
    checkpoint_list = list(checkpoints or ())
    if len(checkpoint_list) > MAX_CHECKPOINTS:
        raise ValueError(f"too many checkpoints (>{MAX_CHECKPOINTS})")
    worker_list = list(workers) if workers is not None else None
    if worker_list is not None and len(worker_list) > MAX_WORKERS:
        raise ValueError(f"too many workers (>{MAX_WORKERS})")

    # -- peer heartbeat context -------------------------------------------
    peer_id = _text(hb.get("peer_id") or hb.get("node_id"))
    peer_ts = _parse_ts(hb.get("last_peer_ts", hb.get("last_ts", hb.get("ts"))))
    peer_status = heartbeat if isinstance(heartbeat, str) else _text(
        hb.get("peer_status") or hb.get("status") or hb.get("liveness"))
    peer_corrupt = peer_ts is not None and peer_ts > now + max_skew
    if peer_corrupt:
        peer_liveness = "unknown"
    elif peer_ts is not None:
        peer_liveness = classify_peer(peer_ts, now, interval, miss, down)
    elif peer_status in ("healthy", "degraded", "down", "unknown", "disabled"):
        peer_liveness = peer_status
    else:
        peer_liveness = "unknown"

    # -- collect workers ----------------------------------------------------
    collected: dict[str, _Worker] = {}
    order: list[str] = []

    def get_worker(worker_id, explicit=False):
        worker = collected.get(worker_id)
        if worker is None:
            worker = collected[worker_id] = _Worker(worker_id, explicit)
            order.append(worker_id)
        elif explicit:
            worker.explicit = True
        return worker

    if worker_list is not None:
        for entry in worker_list:
            if not isinstance(entry, dict):
                raise ValueError("each worker must be a mapping")
            worker_id = _text(entry.get("worker_id") or entry.get("id"))
            if worker_id is None:
                raise ValueError("each worker needs a valid worker_id")
            worker = get_worker(worker_id, explicit=True)  # duplicates merge
            model = _text(entry.get("model"))
            if model is not None:
                worker.model = model
            status = _text(entry.get("status"))
            if status is not None:
                worker.status = status.lower()
            for key in ("heartbeat_at", "last_heartbeat_ts", "last_seen_ts"):
                _absorb_timestamp(worker, entry.get(key), now, max_skew, heartbeat=True)
            for key in ("started_at", "first_seen_ts", "created_at"):
                _absorb_timestamp(worker, entry.get(key), now, max_skew, heartbeat=False)
            _absorb_lease(worker, entry, now)

    # Match checkpoints: owner instance, then owner pid, then job id; any
    # checkpoint matching no explicit worker becomes a derived worker.
    by_job = {}
    if worker_list is not None:
        for entry in worker_list:
            worker_id = _text(entry.get("worker_id") or entry.get("id"))
            job_ids = entry.get("job_ids")
            if isinstance(job_ids, (list, tuple)):
                for job_id in job_ids[:MAX_CHECKPOINTS]:
                    if _text(job_id) is not None:
                        by_job.setdefault(job_id, worker_id)
            lease = entry.get("lease")
            if isinstance(lease, dict) and _text(lease.get("job_id")) is not None:
                by_job.setdefault(lease["job_id"], worker_id)
    seen_jobs: dict[str, object] = {}
    for index, cp in enumerate(checkpoint_list):
        derived_id = _checkpoint_worker_id(cp, index)
        target_id = derived_id
        if worker_list is not None and derived_id not in collected:
            job_id = _text(cp.get("job_id")) if isinstance(cp, dict) else None
            target_id = by_job.get(job_id, derived_id)
        worker = get_worker(target_id)
        job_id = _text(cp.get("job_id")) if isinstance(cp, dict) else None
        if job_id is not None and job_id in seen_jobs:
            if seen_jobs[job_id] == cp:
                continue  # exact duplicate inventory row: count it once
            worker.corrupt = True  # same job, conflicting records
        elif job_id is not None:
            seen_jobs[job_id] = cp
        _absorb_checkpoint(worker, cp, now, max_skew)
    if len(collected) > MAX_WORKERS:
        raise ValueError(f"too many workers (>{MAX_WORKERS})")

    # -- pool context -------------------------------------------------------
    desired = _count(pool.get("desired"))
    running = _count(pool.get("running"))
    queue_depth = _count(pool.get("queue_depth"))
    backoff = _num(pool.get("backoff_remaining"))
    backoff_active = backoff is not None and backoff > 0
    pool_models = []
    if isinstance(pool.get("models"), (list, tuple)):
        for model in pool["models"][:_MAX_MODELS]:
            if _text(model) is not None and model not in pool_models:
                pool_models.append(model)
    by_model = pool.get("by_model") if isinstance(pool.get("by_model"), dict) else {}
    cp_counts_pool = pool.get("checkpoints") if isinstance(pool.get("checkpoints"), dict) else {}
    warnings = []
    if backoff_active:
        warnings.append("pool_backoff_active")
    if desired == 0 and queue_depth:
        warnings.append("desired_zero_with_queue")
    active_total = sum(1 for cp in checkpoint_list
                       if isinstance(cp, dict) and cp.get("status") in ACTIVE_STATUSES)
    if running is not None and checkpoint_list and running != active_total:
        warnings.append("pool_running_mismatch_active_checkpoints")
    recoverable = cp_counts_pool.get("recoverable")
    if isinstance(recoverable, (list, tuple)) and recoverable:
        warnings.append("checkpoint_recoverable_present")

    # -- decide -------------------------------------------------------------
    entries = []
    for worker_id in order:
        worker = collected[worker_id]
        if peer_id is not None and worker_id == peer_id:
            if peer_corrupt:
                worker.heartbeat_corrupt = True
            elif peer_ts is not None:
                _absorb_timestamp(worker, peer_ts, now, max_skew, heartbeat=True)
        if worker.heartbeat_corrupt:
            liveness, heartbeat_age = "unknown", None
        elif worker.heartbeat_ts is not None:
            liveness = classify_peer(worker.heartbeat_ts, now, interval, miss, down)
            heartbeat_age = max(0.0, now - worker.heartbeat_ts)
        elif peer_id is not None and worker_id == peer_id:
            liveness, heartbeat_age = peer_liveness, None
        else:
            liveness, heartbeat_age = "unknown", None
        age = None if worker.started_ts is None else max(0.0, now - worker.started_ts)
        lease_live = worker.lease_live or worker.active_live

        counts = {status: 0 for status in _KNOWN_CP_STATUSES}
        for cp in worker.checkpoints:
            status = cp.get("status") if isinstance(cp, dict) else None
            counts[status if status in counts else "corrupt"] += 1
        terminal_only = bool(worker.checkpoints) and not (
            counts["claimed"] or counts["running"] or counts["resumable"]
            or counts["corrupt"])

        model_reasons = []
        stats = by_model.get(worker.model) if worker.model else None
        if isinstance(stats, dict):
            ok, failed = _count(stats.get("ok")), _count(stats.get("failed"))
            rate_limited = _count(stats.get("rate_limited"))
            if failed is not None and failed >= 3 and (ok is None or failed > ok):
                model_reasons.append("model_failure_rate")
            if rate_limited is not None and rate_limited >= 3:
                model_reasons.append("model_rate_limited")
        if worker.model and pool_models and worker.model not in pool_models:
            model_reasons.append("model_not_in_pool")

        blocked = deferred = False
        if lease_live:
            action, reasons = "keep", ["live_lease"]
            if liveness in ("degraded", "down") or model_reasons \
                    or (age is not None and age >= rotate_after):
                reasons.append("lease_overrides_rotation")
        elif worker.corrupt or counts["corrupt"]:
            action, reasons, blocked = "keep", ["corrupt_checkpoint"], True
        elif worker.lease_unverifiable:
            action, reasons, blocked = "keep", ["lease_unverifiable"], True
        elif worker.active_unverifiable:
            action, reasons, blocked = "keep", ["active_checkpoint_owner_unverifiable"], True
        elif worker.heartbeat_corrupt or worker.started_corrupt:
            action, reasons, blocked = "keep", ["heartbeat_unverifiable"], True
        elif worker.active_dead or worker.resumable:
            action = "rotate"
            reasons = (["active_checkpoint_owner_dead"] if worker.active_dead else []) \
                + (["resumable_checkpoint"] if worker.resumable else [])
        elif worker.status in _DEAD_WORKER_STATUSES:
            action, reasons = "retire", ["worker_status_terminal"]
        elif liveness == "down":
            if terminal_only or not worker.checkpoints:
                if age is not None and age < retire_after and not terminal_only:
                    action, reasons = "rotate", ["heartbeat_down"]
                else:
                    action, reasons = "retire", ["heartbeat_down"]
            else:
                action, reasons = "rotate", ["heartbeat_down"]
        elif liveness == "degraded":
            action, reasons = "rotate", ["heartbeat_degraded"]
        elif age is not None and age >= rotate_after:
            action, reasons = "rotate", ["worker_age"] + model_reasons
        elif model_reasons:
            action, reasons = "rotate", model_reasons
        elif liveness == "healthy":
            action, reasons = "keep", ["healthy"]
        else:
            action, reasons = "keep", ["no_evidence_to_rotate"]

        if action == "rotate" and backoff_active:
            action, deferred = "keep", True
            reasons = reasons + ["pool_backoff_active"]

        entries.append({
            "worker_id": worker_id,
            "action": action,
            "reasons": reasons,
            "blocked": blocked,
            "deferred": deferred,
            "model": worker.model,
            "liveness": liveness,
            "heartbeat_age_seconds": _round(heartbeat_age),
            "age_seconds": _round(age),
            "lease_live": lease_live,
            "lease_until": _round(worker.lease_until),
            "checkpoint_counts": counts,
            "job_ids": worker.job_ids[:_MAX_JOB_IDS],
            "job_count": len(worker.job_ids),
            "_age_sort": age if age is not None else -1.0,
            "_surplus_ok": liveness == "healthy" or terminal_only,
        })

    # Surplus over desired concurrency: retire oldest idle keepers only.
    if desired is not None and len(entries) > desired:
        excess = len(entries) - desired
        candidates = [e for e in entries if e["action"] == "keep"
                      and not e["lease_live"] and not e["blocked"]
                      and not e["deferred"] and e["_surplus_ok"]]
        candidates.sort(key=lambda e: (-e["_age_sort"], e["worker_id"]))
        for entry in candidates[:excess]:
            entry["action"] = "retire"
            entry["reasons"] = ["surplus_over_desired"]
    for entry in entries:
        del entry["_age_sort"], entry["_surplus_ok"]

    summary = {"keep": 0, "rotate": 0, "retire": 0, "blocked": 0,
               "total": len(entries)}
    for entry in entries:
        summary[entry["action"]] += 1
        summary["blocked"] += 1 if entry["blocked"] else 0

    return {
        "generated_at": now,
        "executes": False,
        "dry_run": True,
        "summary": summary,
        "warnings": warnings,
        "pool": {
            "desired": desired,
            "running": running,
            "queue_depth": queue_depth,
            "backoff_remaining": _round(backoff),
            "max_concurrency": _count(pool.get("max_concurrency")),
            "models": pool_models,
            "checkpoint_counts": {
                key: _count(cp_counts_pool.get(key))
                for key in ("claimed", "running", "resumable", "done",
                            "failed", "total")
            },
            "recoverable_count": len(recoverable)
            if isinstance(recoverable, (list, tuple)) else None,
        },
        "heartbeat": {
            "peer_id": peer_id,
            "liveness": peer_liveness,
            "age_seconds": _round(max(0.0, now - peer_ts))
            if peer_ts is not None and not peer_corrupt else None,
        },
        "workers": entries,
    }
