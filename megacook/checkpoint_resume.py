"""Offline checkpoint-resume planner: resume, restart, or skip, per worker.

After a crash or a stopped pool, three separate records describe the same
jobs and nobody joins them up before acting:

* :mod:`megacook.worker_checkpoint` -- per-job checkpoints (``claimed`` /
  ``running`` / ``resumable`` / ``done`` / ``failed``, plus the synthetic
  ``corrupt`` entries ``all_checkpoints()`` emits for unreadable files);
* :mod:`megacook.crashlog` -- bounded crash records keyed by unit (it has a
  writer, :func:`~megacook.crashlog.record_crash`, but no reader);
* :mod:`megacook.remote_queue` -- the shared lease queue, whose
  ``QueueStore.status()`` snapshot says which jobs are pending, leased
  (and until when), or terminal.

``opencode_workers.WorkerPool.recover()`` acts on the first of these
immediately, and ``backup.py`` restores whole snapshots; neither answers
"for each worker/job, is it safe to resume, must it restart fresh, or must
it be left alone -- and in what order?"  That is this module.  It is a
pure planner over snapshots the caller already holds:

* it writes nothing, resumes nothing, kills nothing, and never breaks a
  lease -- a live (or unverifiable) lease always means ``skip`` here, so
  the job is never resumed elsewhere while another worker holds it;
* corrupt checkpoints plan a ``restart`` (never a resume), gated behind
  quarantine + operator confirmation, because re-running a prompt whose
  side effects are unknown can double-apply them;
* payload bodies are withheld: prompts, answers, errors, session ids,
  workdirs and crash log lines never appear in the plan, only ids,
  statuses, counts, reason codes and ordered step actions.

Inputs are snapshots, deliberately: ``all_checkpoints()`` quarantines
unreadable files and ``QueueStore.status()`` reaps expired leases, so
calling either from here would write.  Take those snapshots first, then
plan.  Unknown queue state fails closed (``skip``) unless the caller
explicitly passes ``allow_unknown_queue=True``, because without the queue
there is no proof some other rig does not hold a live lease.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from itertools import islice

from . import crashlog as _crashlog
from .remote_queue import DEFAULT_MAX_ATTEMPTS, JOB_STATES
from .worker_checkpoint import (
    ACTIVE_STATUSES,
    KNOWN_STATUSES,
    TERMINAL_STATUSES,
    VERSION,
    owner_alive,
    same_process_alive,
)

__all__ = ["count_crashes", "format_resume_plan", "plan_checkpoint_resume"]

MAX_CHECKPOINTS = 10_000
MAX_QUEUE_JOBS = 10_000
MAX_CRASH_RECORDS = 100_000
_FUTURE_SKEW_S = 3600.0
_DEFAULT_STALE_AFTER_S = 86_400.0
_DEFAULT_OWNER_GRACE_S = 120.0


# --------------------------------------------------------------------------
# small validators (hostile-input safe: bools are not ints, NaN is not a time)

def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_ts(value):
    """A finite, non-negative epoch float, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _clean_id(value, limit=128):
    """An id safe to echo in a plan, or None (controls/oversize withheld)."""
    if not isinstance(value, str) or not value or len(value) > limit:
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        return None
    return value


def _parse_iso_ts(value):
    """Epoch seconds for an ISO-8601 stamp (remote_queue ``utcnow`` shape)."""
    if not isinstance(value, str) or len(value) > 64:
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return _finite_ts(parsed.timestamp())
    except (OverflowError, OSError, ValueError):
        return None


def _bounded_list(items, limit, field):
    if items is None:
        return []
    if isinstance(items, (str, bytes, dict)):
        raise ValueError(f"{field} must be an iterable of records")
    try:
        out = list(islice(iter(items), limit + 1))
    except TypeError:
        raise ValueError(f"{field} must be an iterable of records") from None
    if len(out) > limit:
        raise ValueError(f"{field} exceeds {limit} records; refusing to plan "
                         "on a truncated inventory")
    return out


# --------------------------------------------------------------------------
# crashlog composition: count records by unit, log lines never surface

def count_crashes(records) -> dict:
    """Crash counts by unit from crashlog-shaped records.

    ``record_crash`` writes ``{"unit", "timestamp", "result", ...,
    "log_lines"}``; only the unit is read here, so log bodies (which can
    carry anything a unit printed) cannot leak into a plan.  Malformed
    records are ignored rather than crashing the planner.
    """
    counts: dict = {}
    for record in _bounded_list(records, MAX_CRASH_RECORDS, "crash_records"):
        if not isinstance(record, dict):
            continue
        unit = _clean_id(record.get("unit"),
                         limit=_crashlog.MAX_FIELD_CHARS)
        if unit is None or not unit.strip():
            continue
        counts[unit] = counts.get(unit, 0) + 1
    return counts


def _merge_crash_counts(explicit, records):
    """(counts, invalid_keys): explicit mapping merged with record counts.

    The same crashes described both ways must not double-count, so a key
    present in both takes the max.  A malformed explicit count marks the
    key invalid: its crash-loop risk is unknown and must fail closed.
    """
    counts = count_crashes(records) if records is not None else {}
    invalid = set()
    if explicit is None:
        return counts, invalid
    if not isinstance(explicit, dict):
        raise ValueError("crash_counts must be a mapping of id -> count")
    for key, value in explicit.items():
        clean = _clean_id(key, limit=_crashlog.MAX_FIELD_CHARS)
        if clean is None:
            continue
        if _is_int(value) and value >= 0:
            counts[clean] = max(counts.get(clean, 0), value)
        elif (isinstance(value, float) and math.isfinite(value)
              and value >= 0 and value.is_integer()):
            counts[clean] = max(counts.get(clean, 0), int(value))
        else:
            invalid.add(clean)
    return counts, invalid


# --------------------------------------------------------------------------
# remote_queue composition: normalise status()/raw job rows, read-only

def _lease_until(row, lease):
    """(until_ts, known): expiry from numeric ts or ISO stamp."""
    for source in (lease, row):
        if isinstance(source, dict):
            ts = _finite_ts(source.get("lease_until_ts"))
            if ts is not None:
                return ts, True
    for source in (lease, row):
        if isinstance(source, dict):
            ts = _parse_iso_ts(source.get("lease_until"))
            if ts is not None:
                return ts, True
    return None, False


def _parse_queue(queue_state, now):
    """Normalise a queue snapshot; malformed shapes fail closed.

    Accepts ``QueueStore.status()`` output (``jobs`` + ``active`` +
    ``caps``), raw state rows (``jobs`` with nested ``lease``), or a bare
    list of job rows.  Returns a dict with per-job rows, duplicate ids,
    live-lease job ids, and whether the snapshot was trustworthy at all.
    """
    parsed = {"known": False, "jobs": {}, "duplicates": set(),
              "live": {}, "max_active": None,
              "max_attempts": DEFAULT_MAX_ATTEMPTS}
    if queue_state is None:
        return parsed
    if isinstance(queue_state, (list, tuple)):
        jobs, active, caps = list(queue_state), [], {}
    elif isinstance(queue_state, dict):
        jobs = queue_state.get("jobs")
        active = queue_state.get("active") or []
        caps = queue_state.get("caps") or {}
        if _is_int(queue_state.get("max_attempts")) \
                and queue_state["max_attempts"] >= 1:
            parsed["max_attempts"] = queue_state["max_attempts"]
    else:
        return parsed
    if not isinstance(jobs, list) or not isinstance(active, list) \
            or not isinstance(caps, dict) \
            or len(jobs) > MAX_QUEUE_JOBS or len(active) > MAX_QUEUE_JOBS:
        return parsed
    if _is_int(caps.get("max_active")) and caps["max_active"] >= 1:
        parsed["max_active"] = caps["max_active"]

    def note_lease(job_id, node, worker, until, known):
        # A lease whose expiry cannot be verified is assumed live: the
        # alternative (resuming elsewhere) is the double-run this planner
        # exists to prevent.
        live = (not known) or until > now
        existing = parsed["live"].get(job_id)
        if live and (existing is None or not existing["live"]):
            parsed["live"][job_id] = {
                "live": True, "until": until if known else None,
                "known": known, "node": _clean_id(node, 96),
                "worker_id": _clean_id(worker, 96)}
        elif existing is None:
            parsed["live"][job_id] = {
                "live": False, "until": until, "known": known,
                "node": _clean_id(node, 96),
                "worker_id": _clean_id(worker, 96)}

    for row in jobs:
        if not isinstance(row, dict):
            return {**parsed, "known": False}
        job_id = _clean_id(row.get("id"))
        if job_id is None:
            return {**parsed, "known": False}
        if job_id in parsed["jobs"]:
            parsed["duplicates"].add(job_id)
            continue
        parsed["jobs"][job_id] = row
        lease = row.get("lease") if isinstance(row.get("lease"), dict) else {}
        if row.get("state") == "leased" or lease:
            until, known = _lease_until(row, lease)
            note_lease(job_id, lease.get("node") or row.get("lease_node"),
                       lease.get("worker_id"), until, known)
    for entry in active:
        if not isinstance(entry, dict):
            return {**parsed, "known": False}
        job_id = _clean_id(entry.get("job_id") or entry.get("id"))
        if job_id is None:
            return {**parsed, "known": False}
        until, known = _lease_until(entry, entry)
        note_lease(job_id, entry.get("node"), entry.get("worker_id"),
                   until, known)
    parsed["known"] = True
    return parsed


# --------------------------------------------------------------------------
# worker_checkpoint composition: validate one checkpoint, payload withheld

def _inspect_checkpoint(cp, now):
    """(info, corrupt): schema-checked fields only, never payload bodies."""
    info = {"job_id": None, "status": None, "worker": None,
            "has_session": False, "steps": None, "resume_count": None,
            "created_at": None, "heartbeat_age_s": None,
            "owner": None, "child": None, "has_history": False}
    if not isinstance(cp, dict):
        return info, True
    corrupt = False
    info["job_id"] = _clean_id(cp.get("job_id"), limit=256)
    if info["job_id"] is None:
        corrupt = True
    status = cp.get("status")
    if status in KNOWN_STATUSES or status == "corrupt":
        info["status"] = status
        corrupt = corrupt or status == "corrupt"
    else:
        info["status"] = "unknown"
        corrupt = True
    if type(cp.get("version")) is not int or cp.get("version") != VERSION:
        corrupt = True
    for field in ("created_at", "updated_at", "heartbeat_at"):
        if field not in cp or cp[field] is None:
            continue
        ts = _finite_ts(cp[field])
        if ts is None or ts > now + _FUTURE_SKEW_S:
            corrupt = True  # NaN/inf/negative/far-future: not a real stamp
        elif field == "created_at":
            info["created_at"] = ts
        elif field == "heartbeat_at":
            info["heartbeat_age_s"] = max(0.0, now - ts)
    for field, key in (("steps", "steps"), ("resume_count", "resume_count"),
                       ("attempt_index", None)):
        if field not in cp or cp[field] is None:
            continue
        if _is_int(cp[field]) and cp[field] >= 0:
            if key:
                info[key] = cp[field]
        else:
            corrupt = True
    session = cp.get("session_id")
    if session is not None and not isinstance(session, str):
        corrupt = True
    info["has_session"] = bool(isinstance(session, str) and session)
    attempts = cp.get("attempts")
    if attempts is not None and not (
            isinstance(attempts, list)
            and all(isinstance(a, dict) for a in attempts)):
        corrupt = True
    if "resumed" in cp and not isinstance(cp["resumed"], bool):
        corrupt = True
    owner = cp.get("owner")
    if owner is not None:
        if not isinstance(owner, dict):
            corrupt = True
        else:
            pid, start = owner.get("pid"), owner.get("start")
            if pid is not None and not (_is_int(pid) and pid > 0):
                corrupt = True
            elif start is not None and not (_is_int(start) and start >= 0):
                corrupt = True
            elif owner.get("instance") is not None and not isinstance(
                    owner.get("instance"), str):
                corrupt = True
            else:
                info["owner"] = owner
                info["worker"] = _clean_id(owner.get("instance"), 96)
    child_pid, child_start = cp.get("child_pid"), cp.get("child_start")
    if child_pid is not None or child_start is not None:
        if _is_int(child_pid) and child_pid > 0 \
                and _is_int(child_start) and child_start >= 0:
            info["child"] = (child_pid, child_start)
        elif child_pid is not None and not (_is_int(child_pid)
                                            and child_pid > 0):
            corrupt = True
        elif child_start is not None and not (_is_int(child_start)
                                              and child_start >= 0):
            corrupt = True
    if info["worker"] is None:
        info["worker"] = _clean_id(cp.get("worker_id"), 96)
    info["has_history"] = bool(
        info["has_session"] or (info["steps"] or 0) > 0
        or (isinstance(attempts, list) and attempts)
        or cp.get("resumed") is True)
    return info, corrupt


# --------------------------------------------------------------------------
# the planner

_STEP_DETAILS = {
    "wait_for_capacity": "queue is at its active-lease cap; wait for a "
                         "lease to finish before claiming",
    "recheck_no_live_lease": "re-read the queue and checkpoint immediately "
                             "before acting; abort if a lease or live "
                             "owner has appeared since this plan",
    "let_queue_expire_lease": "the recorded lease has expired; let the "
                              "queue reap/requeue it -- never force-break it",
    "quarantine_checkpoint": "move the corrupt checkpoint aside for "
                             "inspection; do not resume from it",
    "inspect_for_side_effects": "check whether the original run already "
                                "applied side effects before re-running",
    "operator_confirm_restart": "an operator confirms the fresh restart",
    "discard_session": "start without the old session/history",
    "requeue_job": "job is absent from the queue; enqueue it first",
    "claim_job": "claim the job through the queue so a fresh lease is "
                 "recorded before any work runs",
    "resume_session": "resume the recorded session from the checkpoint",
    "start_fresh": "run the job from the beginning as a new attempt",
    "heartbeat_lease": "heartbeat the new lease while the job runs",
}


def _steps(actions):
    return [{"order": i + 1, "action": action,
             "detail": _STEP_DETAILS[action]}
            for i, action in enumerate(actions)]


def _actionable_steps(decision, *, corrupt, queue_missing, expired_lease,
                      at_cap, has_session):
    actions = []
    if at_cap:
        actions.append("wait_for_capacity")
    actions.append("recheck_no_live_lease")
    if expired_lease:
        actions.append("let_queue_expire_lease")
    if corrupt:
        actions += ["quarantine_checkpoint", "inspect_for_side_effects",
                    "operator_confirm_restart"]
    if decision == "restart" and has_session:
        actions.append("discard_session")
    if queue_missing:
        actions.append("requeue_job")
    actions.append("claim_job")
    actions.append("resume_session" if decision == "resume" else "start_fresh")
    actions.append("heartbeat_lease")
    return _steps(actions)


def plan_checkpoint_resume(checkpoints, *, queue_state=None,
                           crash_counts=None, crash_records=None, now=None,
                           crash_restart_threshold=3,
                           crash_skip_threshold=None, max_resume_count=5,
                           stale_after_s=_DEFAULT_STALE_AFTER_S,
                           owner_grace_s=_DEFAULT_OWNER_GRACE_S,
                           allow_unknown_queue=False,
                           owner_alive_fn=None, child_alive_fn=None) -> dict:
    """Plan resume/restart/skip per checkpoint.  Pure: writes nothing.

    ``checkpoints`` is an inventory like ``CheckpointStore.all_checkpoints()``
    (synthetic ``status="corrupt"`` entries included); ``queue_state`` is a
    ``QueueStore.status()`` snapshot (or raw job rows); crashes come from
    ``crash_counts`` (id/unit -> count) and/or ``crash_records``
    (crashlog-shaped dicts, counted by unit).  A crash count matches a job
    by job id, owner instance, or queue worker id, taking the max of the
    matches so one crash described two ways is not counted twice.

    Decisions, in precedence order: live/unverifiable lease, duplicate or
    malformed identity, unknown queue, terminal queue/checkpoint, exhausted
    attempts, live owner/orphan child, severe crash loop -> ``skip``;
    corrupt checkpoint, crash threshold, exhausted resume budget, or no
    recorded progress -> ``restart``; otherwise ``resume``.
    """
    now_ts = _finite_ts(time.time() if now is None else now)
    if now_ts is None:
        raise ValueError("now must be a finite, non-negative epoch time")
    for name, value, minimum in (
            ("crash_restart_threshold", crash_restart_threshold, 1),
            ("max_resume_count", max_resume_count, 0)):
        if not _is_int(value) or value < minimum:
            raise ValueError(f"{name} must be an int >= {minimum}")
    if crash_skip_threshold is None:
        crash_skip_threshold = 2 * crash_restart_threshold
    if not _is_int(crash_skip_threshold) \
            or crash_skip_threshold <= crash_restart_threshold:
        raise ValueError("crash_skip_threshold must be an int greater than "
                         "crash_restart_threshold")
    for name, value in (("stale_after_s", stale_after_s),
                        ("owner_grace_s", owner_grace_s)):
        if _finite_ts(value) is None:
            raise ValueError(f"{name} must be a finite, non-negative number")
    owner_alive_fn = owner_alive if owner_alive_fn is None else owner_alive_fn
    child_alive_fn = (same_process_alive if child_alive_fn is None
                      else child_alive_fn)

    inventory = _bounded_list(checkpoints, MAX_CHECKPOINTS, "checkpoints")
    queue = _parse_queue(queue_state, now_ts)
    counts, invalid_counts = _merge_crash_counts(crash_counts, crash_records)
    live_ids = {jid for jid, lease in queue["live"].items() if lease["live"]}
    at_cap = queue["max_active"] is not None \
        and len(live_ids) >= queue["max_active"]

    inspected = [_inspect_checkpoint(cp, now_ts) for cp in inventory]
    id_counts: dict = {}
    for info, _ in inspected:
        if info["job_id"] is not None:
            id_counts[info["job_id"]] = id_counts.get(info["job_id"], 0) + 1

    decisions = []
    for info, corrupt in inspected:
        job_id = info["job_id"]
        row = queue["jobs"].get(job_id) if job_id else None
        lease = queue["live"].get(job_id) if job_id else None
        queue_status = row.get("state") if row else None
        if queue_status is not None and queue_status not in JOB_STATES:
            queue_status = "unknown"
        worker = info["worker"] or (lease or {}).get("worker_id")
        match_keys = {k for k in (job_id, info["worker"], worker) if k}
        crash_count = max((counts.get(k, 0) for k in match_keys), default=0)
        reasons, warnings, blockers = [], [], []
        decision = None
        requires_confirmation = False

        def block(code, detail, wait_until=None):
            entry = {"code": code, "detail": detail}
            if wait_until is not None:
                entry["wait_until"] = wait_until
            blockers.append(entry)

        if corrupt:
            reasons.append("corrupt_checkpoint")
        # 1. Identity and live-lease safety outrank everything else.
        if job_id is None:
            decision = "skip"
            block("invalid_checkpoint",
                  "checkpoint has no usable job id; inspect it manually")
        elif id_counts.get(job_id, 0) > 1:
            decision = "skip"
            block("duplicate_checkpoint",
                  "inventory holds this job more than once; refusing to "
                  "guess which record is authoritative")
        elif lease is not None and lease["live"]:
            decision = "skip"
            if lease["known"]:
                reasons.append("live_lease")
                block("live_lease",
                      "another worker holds a live lease; do not resume "
                      "this job elsewhere", wait_until=lease["until"])
            else:
                reasons.append("lease_expiry_unknown")
                block("lease_expiry_unknown",
                      "job is leased but the expiry cannot be verified; "
                      "assumed live -- do not resume elsewhere")
        elif job_id in queue["duplicates"]:
            decision = "skip"
            block("duplicate_queue_job",
                  "queue holds this job more than once; state is ambiguous")
        elif not queue["known"] and not allow_unknown_queue \
                and info["status"] not in TERMINAL_STATUSES:
            decision = "skip"
            block("queue_state_unknown",
                  "no trustworthy queue snapshot, so a live lease on "
                  "another rig cannot be ruled out")
        elif queue_status == "unknown":
            decision = "skip"
            block("unknown_queue_state",
                  "queue row has an unrecognised state; inspect manually")
        # 2. Terminal work is never re-run.
        if decision is None and queue_status in ("done", "failed"):
            decision = "skip"
            reasons.append("queue_terminal")
        if decision is None and info["status"] in TERMINAL_STATUSES:
            decision = "skip"
            reasons.append("checkpoint_terminal")
        # 3. Attempt budget (queue-owned; planner never extends it).
        if decision is None and row is not None:
            attempts = row.get("attempts", 0)
            max_attempts = row.get("max_attempts")
            if not (_is_int(max_attempts) and max_attempts >= 1):
                max_attempts = queue["max_attempts"]
            if not (_is_int(attempts) and attempts >= 0):
                decision = "skip"
                block("queue_attempts_unknown",
                      "queue attempt count is malformed; budget unverifiable")
            elif attempts >= max_attempts:
                decision = "skip"
                reasons.append("attempts_exhausted")
                block("attempts_exhausted",
                      "queue attempt budget is exhausted; a deliberate "
                      "requeue with a new budget is an operator decision")
        # 4. A live local owner / orphan child owns the workdir.
        if decision is None and info["owner"] is not None:
            try:
                alive = bool(owner_alive_fn(info["owner"]))
            except Exception:  # noqa: BLE001 - unverifiable means hands off
                alive = None
            if alive is None:
                decision = "skip"
                block("owner_liveness_unknown",
                      "could not verify whether the recorded owner is "
                      "alive; assuming it is")
            elif alive:
                decision = "skip"
                reasons.append("owner_alive")
                block("owner_alive",
                      "the recorded owner process is still alive")
        if decision is None and info["child"] is not None:
            try:
                child_alive = bool(child_alive_fn(*info["child"]))
            except Exception:  # noqa: BLE001
                child_alive = None
            if child_alive is None:
                decision = "skip"
                block("child_liveness_unknown",
                      "could not verify whether the recorded worker child "
                      "is alive; assuming it is")
            elif child_alive:
                decision = "skip"
                reasons.append("orphan_child_alive")
                block("orphan_child_alive",
                      "the recorded worker child is still running; let "
                      "the pool reap it before anyone resumes this job")
        if decision is None and info["status"] in ACTIVE_STATUSES \
                and info["owner"] is None \
                and info["heartbeat_age_s"] is not None \
                and info["heartbeat_age_s"] < float(owner_grace_s):
            decision = "skip"
            block("owner_missing_recent_heartbeat",
                  "active checkpoint with no owner but a fresh heartbeat; "
                  "another pool may be mid-claim")
        # 5. Crash history.
        if decision is None and match_keys & invalid_counts:
            decision = "skip"
            block("crash_count_unknown",
                  "crash count for this job/worker is malformed; "
                  "crash-loop risk is unverifiable")
        if decision is None and crash_count >= crash_skip_threshold:
            decision = "skip"
            reasons.append("crash_loop")
            block("crash_loop",
                  f"{crash_count} recorded crashes; stop auto-retrying "
                  "and inspect before any further run")
        # 6. Restart vs resume.
        if decision is None:
            if corrupt:
                decision = "restart"
                requires_confirmation = True
            elif crash_count >= crash_restart_threshold:
                decision = "restart"
                reasons.append("crash_threshold_reached")
            elif (info["resume_count"] or 0) >= max_resume_count:
                decision = "restart"
                reasons.append("resume_budget_exhausted")
            elif not info["has_history"]:
                decision = "restart"
                reasons.append("no_progress_recorded")
            else:
                decision = "resume"
                reasons.append("checkpoint_resumable")

        if not queue["known"] and allow_unknown_queue \
                and decision in ("resume", "restart"):
            warnings.append("queue_state_unknown")
        queue_missing = bool(queue["known"] and job_id is not None
                             and row is None)
        if queue_missing and decision in ("resume", "restart"):
            warnings.append("queue_job_missing")
        expired_lease = bool(lease is not None and not lease["live"])
        if expired_lease and decision in ("resume", "restart"):
            warnings.append("lease_expired")
        if at_cap and decision in ("resume", "restart"):
            warnings.append("queue_at_cap")
        if info["heartbeat_age_s"] is not None \
                and info["heartbeat_age_s"] > float(stale_after_s) \
                and decision == "resume":
            warnings.append("stale_checkpoint")

        steps = []
        if decision in ("resume", "restart"):
            steps = _actionable_steps(
                decision, corrupt=corrupt, queue_missing=queue_missing,
                expired_lease=expired_lease, at_cap=at_cap,
                has_session=info["has_session"])
        decisions.append({
            "job_id": job_id,
            "worker": worker,
            "checkpoint_status": info["status"],
            "queue_state": queue_status,
            "decision": decision,
            "reasons": reasons,
            "warnings": warnings,
            "blockers": blockers,
            "steps": steps,
            "requires_confirmation": requires_confirmation,
            "crash_count": crash_count,
            "resume_count": info["resume_count"],
            "steps_recorded": info["steps"],
            "has_session": info["has_session"],
            "heartbeat_age_s": info["heartbeat_age_s"],
            "lease": ({"live": lease["live"], "until": lease["until"],
                       "node": lease["node"],
                       "worker_id": lease["worker_id"]}
                      if lease is not None else None),
            "_created_at": info["created_at"],
        })

    actionable = [d for d in decisions if d["decision"] in ("resume", "restart")]
    # Resumes first (cheapest, progress preserved), oldest first within a
    # kind; job id breaks ties so the order is deterministic.
    actionable.sort(key=lambda d: (
        0 if d["decision"] == "resume" else 1,
        d["_created_at"] if d["_created_at"] is not None else math.inf,
        d["job_id"] or ""))
    flat_steps = []
    for entry in actionable:
        for step in entry["steps"]:
            flat_steps.append({"order": len(flat_steps) + 1,
                               "job_id": entry["job_id"],
                               "action": step["action"],
                               "detail": step["detail"]})
    for entry in decisions:
        del entry["_created_at"]
    summary = {"total": len(decisions),
               "resume": sum(d["decision"] == "resume" for d in decisions),
               "restart": sum(d["decision"] == "restart" for d in decisions),
               "skip": sum(d["decision"] == "skip" for d in decisions),
               "blocked": sum(bool(d["blockers"]) for d in decisions)}
    return {"generated_at": now_ts, "dry_run": True, "writes": False,
            "summary": summary, "decisions": decisions,
            "resume_order": [d["job_id"] for d in actionable],
            "steps": flat_steps}


def format_resume_plan(plan) -> str:
    """Plain-text rendering of a plan; ids/codes only, no payload bodies."""
    if not isinstance(plan, dict):
        raise ValueError("plan must be a dict from plan_checkpoint_resume")
    summary = plan.get("summary") or {}
    lines = [
        "checkpoint resume plan (dry-run; nothing written or resumed): "
        f"{summary.get('resume', 0)} resume, {summary.get('restart', 0)} "
        f"restart, {summary.get('skip', 0)} skip "
        f"({summary.get('blocked', 0)} blocked) of "
        f"{summary.get('total', 0)} checkpoint(s)",
    ]
    decisions = [d for d in plan.get("decisions") or []
                 if isinstance(d, dict)]
    order = {job_id: i for i, job_id in
             enumerate(plan.get("resume_order") or [])}
    decisions.sort(key=lambda d: (order.get(d.get("job_id"), len(order)),))
    for entry in decisions:
        job_id = _clean_id(entry.get("job_id"), limit=256) or "<invalid>"
        line = f"- {job_id}: {entry.get('decision')}"
        if entry.get("worker"):
            line += f" (worker {_clean_id(entry['worker'], 96) or '?'})"
        if entry.get("reasons"):
            line += " [" + ", ".join(str(r) for r in entry["reasons"]) + "]"
        if entry.get("requires_confirmation"):
            line += " (operator confirmation required)"
        lines.append(line)
        for blocker in entry.get("blockers") or []:
            if isinstance(blocker, dict):
                lines.append(f"    blocked: {blocker.get('code')}")
        for step in entry.get("steps") or []:
            if isinstance(step, dict):
                lines.append(f"    {step.get('order')}. {step.get('action')}")
    return "\n".join(lines) + "\n"
