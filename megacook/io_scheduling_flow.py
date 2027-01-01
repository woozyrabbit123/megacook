"""Disk I/O contention scheduling planner (offline, pure).

Why: megacook's writers all share one disk -- worker checkpoints
(:mod:`megacook.worker_checkpoint`, rewritten as events arrive), backups
(:mod:`megacook.backup`, sqlite snapshot + manifest), local model loads,
the response cache's on-disk persistence (:mod:`megacook.cache`) and the
quota store (:mod:`megacook.store`).  Nothing stops a multi-GB backup, a
model load and a cache flush starting in the same second and starving the
checkpoint writes of live jobs, whose loss is the one that costs work.

This module is a *planner only*: it reads plain dicts shaped like the rest
of megacook and returns a JSON-serialisable plan of staggered start times.
It never writes, fsyncs, claims a lease, touches the network or spends
anything; executing a plan still goes through the existing writers, queue
leases, sendguard, kill switch and spend wall.

Scheduling model -- fixed-rate list scheduling per device:

* A device has a proven budget: ``bytes_per_sec`` and ``iops``, minus any
  ``reserved_*`` headroom kept for unscheduled live load.  ``resources``
  probes CPU/RAM/GPU but no disk figures, so a device whose budget is
  missing, ``None`` or zero is *unknown* and fails closed: its jobs are
  deferred ``unknown_device_budget``, never scheduled on a guessed budget.
* A job declares total ``bytes``/``ops`` and the rate it wants,
  ``bytes_per_sec``/``iops``.  It is allocated that rate, clamped to the
  device's effective budget (``throttled`` when clamped), for
  ``max(bytes/rate, ops/rate)`` seconds.  Jobs are placed in priority
  order at the earliest start where the summed allocated rates of
  overlapping jobs stay within budget -- so contending jobs stagger
  instead of piling up, and a job that wants the whole device serialises.
* Priority tiers: 0 = checkpoint of a live job (``live`` or a
  ``claimed``/``running`` checkpoint status, mirroring
  ``worker_checkpoint.ACTIVE_STATUSES``); 1 = other checkpoints and
  ``interactive`` work (``store.PRIORITIES``); 2 = model loads, normal
  store/cache/backup work; 3 = deferrable bulk I/O.  Backups, cache
  flushes and ``background`` store work are deferrable by default.
* Deferrable jobs run only inside a declared idle window (global or
  per-device) and must fit wholly within one window; with no fitting
  window they are deferred, never squeezed into busy time.
* Live leases are pinned: a ``running``/``leased`` job whose lease is
  unexpired at ``now`` is never rescheduled or dropped; it keeps its
  demanded rate from ``now`` for its remaining work and everyone else
  schedules around it.  An expired lease makes the job pending again.
* Corrupt/partial writes are never counted complete.  A ``done`` job is
  ``completed`` only with positive verification evidence (``integrity``
  ``"verified"`` or ``checksum_ok is True``, as in backup's SHA256SUMS
  manifest) and no contrary evidence (partial/corrupt/unverified
  integrity, failed checksum, short or over-long ``bytes_written``).
  Anything else is reported in ``incomplete`` and replanned as a full
  rewrite -- a partial write is never trusted as a head start.
* Malformed input raises :class:`IoSchedulingError`: unknown keys,
  duplicate ids, unknown kind/state/priority, booleans where numbers
  belong, NaN/Infinity anywhere.  Nothing is coerced from strings.
* ``kill_switch_active=True`` plans no new starts (pinned leases are
  still reported); the planner can never override the kill switch.

All arithmetic is exact (``Fraction``); reported times/rates are rounded
to 6 decimal places, so the plan is deterministic JSON.
"""
from __future__ import annotations

import math
from fractions import Fraction

MAX_DEVICES = 128
MAX_JOBS = 2000
MAX_WINDOWS = 512
MAX_TEXT = 256
MAX_BYTES = 1 << 62
MAX_OPS = 1 << 62
MAX_RATE = 10 ** 15
MAX_TIME = 10 ** 12
MAX_HORIZON = 7 * 86400

KINDS = ("checkpoint", "backup", "model_load", "cache", "store")
_KIND_ALIASES = {
    "checkpoint": "checkpoint", "backup": "backup",
    "model_load": "model_load", "model-load": "model_load",
    "cache": "cache", "cache_flush": "cache", "cache-flush": "cache",
    "store": "store", "store_write": "store", "store-write": "store",
}
STATES = ("pending", "running", "leased", "done", "failed",
          "partial", "corrupt")
PRIORITIES = ("interactive", "normal", "background")  # store.PRIORITIES
CHECKPOINT_STATUSES = ("claimed", "running", "resumable", "done", "failed")
ACTIVE_CHECKPOINT_STATUSES = ("claimed", "running")  # worker_checkpoint
INTEGRITIES = ("verified", "unverified", "partial", "corrupt")
_DEFERRABLE_BY_DEFAULT = frozenset({"backup", "cache"})

_DEVICE_KEYS = frozenset({
    "id", "device", "bytes_per_sec", "bandwidth_bytes_per_sec", "iops",
    "iops_budget", "reserved_bytes_per_sec", "reserved_iops", "available"})
_JOB_KEYS = frozenset({
    "id", "kind", "device", "device_id", "bytes", "size_bytes", "ops",
    "bytes_per_sec", "iops", "state", "live", "deferrable", "priority",
    "checkpoint_status", "earliest_start", "deadline", "lease",
    "integrity", "checksum_ok", "bytes_written", "remaining_bytes",
    "remaining_ops"})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts"})
_WINDOW_KEYS = frozenset({"device", "device_id", "start", "end"})


class IoSchedulingError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise IoSchedulingError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip():
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _fraction(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        _fail(f"{field} must be finite")
    result = Fraction(value) if isinstance(value, int) \
        else Fraction(str(value))
    if result > maximum or (result <= minimum if exclusive_min
                             else result < minimum):
        _fail(f"{field} is out of range")
    return result


def _count(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        _fail(f"{field} must be an integer in [0, {maximum}]")
    return value


def _bool(row, key, default, what):
    value = row.get(key, default)
    if not isinstance(value, bool):
        _fail(f"{what}: {key} must be a boolean")
    return value


def _alias(row, keys, what):
    present = [row[k] for k in keys if k in row]
    if len(set(map(repr, present))) > 1:
        _fail(f"{what}: conflicting {'/'.join(keys)}")
    return present[0] if present else None


def _round6(value):
    return float(round(value, 6))


def _parse_devices(rows):
    devices = {}
    for row in _rows(rows, "devices", MAX_DEVICES):
        _check_keys(row, _DEVICE_KEYS, "device")
        did = _text(_alias(row, ("id", "device"), "device"), "device id")
        if did in devices:
            _fail(f"duplicate device {did!r}")
        available = _bool(row, "available", True, f"device {did}")
        raw_bw = _alias(row, ("bytes_per_sec", "bandwidth_bytes_per_sec"),
                        f"device {did}")
        raw_iops = _alias(row, ("iops", "iops_budget"), f"device {did}")
        budget = {}
        for name, raw in (("bytes_per_sec", raw_bw), ("iops", raw_iops)):
            # Missing/None/zero budget is unknown, not malformed: the
            # device is excluded and its jobs deferred (fail closed).
            budget[name] = None if raw is None else _fraction(
                raw, f"device {did} {name}", minimum=0, maximum=MAX_RATE)
            if budget[name] == 0:
                budget[name] = None
        reserved = {}
        for name in ("reserved_bytes_per_sec", "reserved_iops"):
            reserved[name] = _fraction(
                row.get(name, 0), f"device {did} {name}",
                minimum=0, maximum=MAX_RATE)
        known = budget["bytes_per_sec"] is not None \
            and budget["iops"] is not None
        devices[did] = {
            "id": did, "available": available, "known": known,
            "budget_bw": budget["bytes_per_sec"],
            "budget_iops": budget["iops"],
            "effective_bw": budget["bytes_per_sec"]
                - reserved["reserved_bytes_per_sec"] if known else None,
            "effective_iops": budget["iops"]
                - reserved["reserved_iops"] if known else None,
            "intervals": [], "byte_seconds": Fraction(0),
        }
    return devices


def _parse_windows(rows, devices):
    per_device = {did: [] for did in devices}
    global_windows = []
    for row in _rows(rows, "idle_windows", MAX_WINDOWS):
        _check_keys(row, _WINDOW_KEYS, "idle window")
        start = _fraction(row.get("start"), "idle window start",
                          minimum=0, maximum=MAX_TIME)
        end = _fraction(row.get("end"), "idle window end",
                        minimum=0, maximum=MAX_TIME)
        if end <= start or end - start > MAX_HORIZON:
            _fail("idle window must satisfy start < end within one horizon")
        did = _alias(row, ("device", "device_id"), "idle window")
        if did is None:
            global_windows.append((start, end))
        else:
            did = _text(did, "idle window device")
            if did not in devices:
                _fail(f"idle window for unknown device {did!r}")
            per_device[did].append((start, end))
    merged = {}
    for did, windows in per_device.items():
        ordered = sorted(windows + global_windows)
        out = []
        for start, end in ordered:
            if out and start <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((start, end))
        merged[did] = out
    return merged


def _incomplete_reason(job):
    """Why a claimed/observed write is not complete, or None if proven."""
    if job["integrity"] in ("partial", "corrupt"):
        return f"{job['integrity']}_write"
    if job["checksum_ok"] is False:
        return "corrupt_write"
    written = job["bytes_written"]
    if written is not None and written > job["bytes"]:
        return "corrupt_write"
    if written is not None and written < job["bytes"]:
        return "partial_write"
    if job["integrity"] == "unverified":
        return "unverified_write"
    if job["integrity"] == "verified" or job["checksum_ok"] is True:
        return None
    return "unverified_write"


def _parse_jobs(rows):
    jobs, seen = [], set()
    for index, row in enumerate(_rows(rows, "jobs", MAX_JOBS)):
        _check_keys(row, _JOB_KEYS, "job")
        jid = _text(row.get("id"), "job id")
        if jid in seen:
            _fail(f"duplicate job {jid!r}")
        seen.add(jid)
        kind = _KIND_ALIASES.get(row.get("kind"))
        if kind is None:
            _fail(f"job {jid}: unknown kind {row.get('kind')!r}")
        device = _text(_alias(row, ("device", "device_id"), f"job {jid}"),
                       f"job {jid} device")
        raw_bytes = _alias(row, ("bytes", "size_bytes"), f"job {jid}")
        if raw_bytes is None:
            _fail(f"job {jid}: bytes is required (no default size)")
        nbytes = _count(raw_bytes, f"job {jid} bytes", MAX_BYTES)
        ops = _count(row.get("ops", 0), f"job {jid} ops", MAX_OPS)
        if nbytes == 0 and ops == 0:
            _fail(f"job {jid}: bytes and ops are both zero; nothing to do")
        rates = {}
        for name, total in (("bytes_per_sec", nbytes), ("iops", ops)):
            if name in row and row[name] is not None:
                rates[name] = _fraction(
                    row[name], f"job {jid} {name}", minimum=0,
                    maximum=MAX_RATE, exclusive_min=True)
            elif total > 0:
                _fail(f"job {jid}: {name} demand is required "
                      f"(no default rate)")
            else:
                rates[name] = Fraction(0)
        state = row.get("state", "pending")
        if state not in STATES:
            _fail(f"job {jid}: unknown state {state!r}")
        integrity = row.get("integrity")
        if integrity is not None and integrity not in INTEGRITIES:
            _fail(f"job {jid}: unknown integrity {integrity!r}")
        if state in ("partial", "corrupt"):
            if integrity is not None and integrity != state:
                _fail(f"job {jid}: conflicting state/integrity")
            integrity, state = state, "pending"
        checksum_ok = row.get("checksum_ok")
        if checksum_ok is not None and not isinstance(checksum_ok, bool):
            _fail(f"job {jid}: checksum_ok must be a boolean")
        bytes_written = row.get("bytes_written")
        if bytes_written is not None:
            bytes_written = _count(bytes_written,
                                   f"job {jid} bytes_written", MAX_BYTES)
        priority = row.get("priority", "normal")
        if priority not in PRIORITIES:
            _fail(f"job {jid}: unknown priority {priority!r}")
        checkpoint_status = row.get("checkpoint_status")
        if checkpoint_status is not None:
            if kind != "checkpoint":
                _fail(f"job {jid}: checkpoint_status on a {kind} job")
            if checkpoint_status not in CHECKPOINT_STATUSES:
                _fail(f"job {jid}: unknown checkpoint_status "
                      f"{checkpoint_status!r}")
        if checkpoint_status in ("done", "failed") \
                and state != checkpoint_status:
            _fail(f"job {jid}: checkpoint is {checkpoint_status}; "
                  f"no write to schedule")
        live = _bool(row, "live", False, f"job {jid}")
        if live and kind != "checkpoint":
            _fail(f"job {jid}: live is only meaningful for checkpoints")
        if checkpoint_status in ACTIVE_CHECKPOINT_STATUSES:
            live = True
        if "deferrable" in row:
            deferrable = _bool(row, "deferrable", False, f"job {jid}")
        else:
            deferrable = kind in _DEFERRABLE_BY_DEFAULT \
                or priority == "background"
        if live and deferrable:
            _fail(f"job {jid}: a live checkpoint cannot be deferrable")
        earliest = row.get("earliest_start")
        deadline = row.get("deadline")
        earliest = None if earliest is None else _fraction(
            earliest, f"job {jid} earliest_start",
            minimum=0, maximum=MAX_TIME)
        deadline = None if deadline is None else _fraction(
            deadline, f"job {jid} deadline", minimum=0, maximum=MAX_TIME)
        if earliest is not None and deadline is not None \
                and deadline < earliest:
            _fail(f"job {jid}: deadline precedes earliest_start")
        remaining = {}
        for name, total, cap in (("remaining_bytes", nbytes, MAX_BYTES),
                                 ("remaining_ops", ops, MAX_OPS)):
            value = row.get(name)
            if value is not None:
                value = _count(value, f"job {jid} {name}", cap)
                if value > total:
                    _fail(f"job {jid}: {name} exceeds the job total")
            remaining[name] = value
        lease = row.get("lease")
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"job {jid} lease")
            _text(lease.get("lease_id"), f"job {jid} lease_id")
            for key in ("node", "worker_id"):
                if key in lease:
                    _text(lease[key], f"job {jid} lease {key}")
            if "lease_until_ts" not in lease:
                _fail(f"job {jid}: lease_until_ts is required to prove "
                      f"liveness")
            lease = {"lease_id": lease["lease_id"],
                     "lease_until_ts": _fraction(
                         lease["lease_until_ts"],
                         f"job {jid} lease_until_ts",
                         minimum=0, maximum=MAX_TIME)}
        if state in ("running", "leased") and lease is None:
            _fail(f"job {jid}: {state} without a lease record; refusing "
                  f"to double-schedule live work")
        if state not in ("running", "leased") and lease is not None:
            _fail(f"job {jid}: lease record on a {state} job")
        if state == "failed" and integrity == "verified":
            _fail(f"job {jid}: conflicting failed/verified")
        if state == "pending" and integrity == "verified":
            _fail(f"job {jid}: pending but integrity verified; "
                  f"state it as done so it can be counted")
        if live:
            tier = 0
        elif deferrable:
            tier = 3
        elif kind == "checkpoint" or priority == "interactive":
            tier = 1
        else:
            tier = 2
        jobs.append({
            "id": jid, "kind": kind, "device": device, "index": index,
            "bytes": nbytes, "ops": ops,
            "rate_bw": rates["bytes_per_sec"], "rate_iops": rates["iops"],
            "state": state, "live": live, "deferrable": deferrable,
            "priority": priority, "tier": tier,
            "earliest": earliest, "deadline": deadline, "lease": lease,
            "integrity": integrity, "checksum_ok": checksum_ok,
            "bytes_written": bytes_written,
            "remaining_bytes": remaining["remaining_bytes"],
            "remaining_ops": remaining["remaining_ops"],
        })
    return jobs


def _duration(nbytes, ops, rate_bw, rate_iops):
    parts = []
    if nbytes:
        parts.append(Fraction(nbytes) / rate_bw)
    if ops:
        parts.append(Fraction(ops) / rate_iops)
    return max(parts) if parts else Fraction(0)


def _earliest_fit(intervals, alloc_bw, alloc_iops, eff_bw, eff_iops,
                  duration, start_at, window_ranges):
    """Earliest start >= start_at with budget headroom for the whole job.

    Segments where existing usage plus this job would exceed budget are
    "bad"; a start is feasible iff [start, start+duration) meets no bad
    segment and (for deferrable jobs) lies in an idle-window range.
    Both constraints only push the start forward to a boundary, so a
    monotone sweep finds the exact earliest fit in O(n log n).
    """
    events = {}
    for start, finish, bw, iops in intervals:
        for when, sign in ((start, 1), (finish, -1)):
            slot = events.setdefault(when, [Fraction(0), Fraction(0)])
            slot[0] += sign * bw
            slot[1] += sign * iops
    times = sorted(events)
    forbidden = []  # open intervals (lo, hi) of infeasible starts
    usage_bw = usage_iops = Fraction(0)
    for pos, when in enumerate(times):
        usage_bw += events[when][0]
        usage_iops += events[when][1]
        if pos + 1 >= len(times):
            break
        seg_end = times[pos + 1]
        if usage_bw + alloc_bw > eff_bw or usage_iops + alloc_iops > eff_iops:
            lo, hi = when - duration, seg_end
            if forbidden and lo < forbidden[-1][1]:
                forbidden[-1] = (forbidden[-1][0], max(forbidden[-1][1], hi))
            else:
                forbidden.append((lo, hi))
    start = start_at
    fi = wi = 0
    while True:
        while fi < len(forbidden) and forbidden[fi][1] <= start:
            fi += 1
        if fi < len(forbidden) and forbidden[fi][0] < start < forbidden[fi][1]:
            start = forbidden[fi][1]
            continue
        if window_ranges is not None:
            while wi < len(window_ranges) and window_ranges[wi][1] < start:
                wi += 1
            if wi >= len(window_ranges):
                return None, None
            if start < window_ranges[wi][0]:
                start = window_ranges[wi][0]
                continue
            return start, window_ranges[wi][2]
        return start, None


def checkpoint_job(checkpoint, *, device, bytes, ops=0,
                   bytes_per_sec=None, iops=None):
    """Adapt a ``worker_checkpoint`` record to a checkpoint-write job.

    ``claimed``/``running`` checkpoints belong to live jobs and get tier 0.
    A terminal checkpoint has no write left to schedule and is refused.
    """
    if not isinstance(checkpoint, dict):
        _fail("checkpoint must be a dict")
    status = checkpoint.get("status")
    if status not in CHECKPOINT_STATUSES:
        _fail(f"unknown checkpoint status {status!r}")
    if status in ("done", "failed"):
        _fail(f"checkpoint is {status}; no write to schedule")
    row = {"id": _text(checkpoint.get("job_id"), "checkpoint job_id"),
           "kind": "checkpoint", "device": device, "bytes": bytes,
           "ops": ops, "checkpoint_status": status, "deferrable": False}
    if bytes_per_sec is not None:
        row["bytes_per_sec"] = bytes_per_sec
    if iops is not None:
        row["iops"] = iops
    return row


def backup_job(verify_result, *, job_id, device, bytes, ops=0,
               bytes_per_sec=None, iops=None):
    """Adapt a ``backup.verify`` result to a backup job.

    Only ``ok is True`` with ``integrity == "ok"`` counts as a verified
    complete backup; anything else becomes an incomplete write the
    planner replans, mirroring backup's manifest/integrity checks.
    """
    if not isinstance(verify_result, dict):
        _fail("verify_result must be a dict")
    verified = verify_result.get("ok") is True \
        and verify_result.get("integrity") == "ok"
    row = {"id": job_id, "kind": "backup", "device": device,
           "bytes": bytes, "ops": ops, "state": "done",
           "integrity": "verified" if verified else "unverified"}
    if bytes_per_sec is not None:
        row["bytes_per_sec"] = bytes_per_sec
    if iops is not None:
        row["iops"] = iops
    return row


def cache_job(snapshot, *, job_id, device, bytes_per_sec=None, iops=None,
              ops=None):
    """Adapt a ``ResponseCache.snapshot`` to a cache-flush job.

    The snapshot's ``bytes`` are what persistence would write and its
    ``entries`` the file operations; an empty cache has nothing to flush.
    """
    if not isinstance(snapshot, dict):
        _fail("snapshot must be a dict")
    nbytes = _count(snapshot.get("bytes"), "snapshot bytes", MAX_BYTES)
    entries = _count(snapshot.get("entries"), "snapshot entries", MAX_OPS)
    if nbytes == 0:
        _fail("cache snapshot is empty; nothing to flush")
    row = {"id": job_id, "kind": "cache", "device": device,
           "bytes": nbytes, "ops": entries if ops is None else ops}
    if bytes_per_sec is not None:
        row["bytes_per_sec"] = bytes_per_sec
    if iops is not None:
        row["iops"] = iops
    return row


def plan_io_scheduling(devices, jobs, *, now, idle_windows=(),
                       horizon_seconds=86400, kill_switch_active=False,
                       max_scheduled=None):
    """Plan staggered I/O starts.  Pure: inputs are never mutated.

    ``now`` (epoch seconds) is required so lease liveness, idle windows
    and the horizon are proven rather than assumed.  Returns the plan
    dict described in the module docstring.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    now = _fraction(now, "now", minimum=0, maximum=MAX_TIME)
    horizon = _fraction(horizon_seconds, "horizon_seconds", minimum=0,
                        maximum=MAX_HORIZON, exclusive_min=True)
    if max_scheduled is not None:
        max_scheduled = _count(max_scheduled, "max_scheduled", MAX_JOBS)
    horizon_end = now + horizon

    device_map = _parse_devices(devices)
    windows = _parse_windows(idle_windows, device_map)
    parsed = _parse_jobs(jobs)

    pinned, pending, completed, incomplete, skipped, violations = \
        [], [], [], [], [], []
    for job in parsed:
        state = job["state"]
        if state == "failed":
            skipped.append({"job_id": job["id"], "kind": job["kind"],
                            "reason": "terminal_failed"})
            continue
        if state in ("running", "leased") \
                and job["lease"]["lease_until_ts"] > now:
            # Live lease: pinned at its demanded rate, never rescheduled.
            device = device_map.get(job["device"])
            remaining_b = job["bytes"] if job["remaining_bytes"] is None \
                else job["remaining_bytes"]
            remaining_o = job["ops"] if job["remaining_ops"] is None \
                else job["remaining_ops"]
            duration = _duration(remaining_b, remaining_o,
                                 job["rate_bw"], job["rate_iops"])
            finish = now + duration
            pinned.append({
                "job_id": job["id"], "kind": job["kind"],
                "device_id": job["device"],
                "lease_id": job["lease"]["lease_id"],
                "start": _round6(now), "finish": _round6(finish),
                "duration_seconds": _round6(duration),
                "remaining_bytes": remaining_b, "remaining_ops": remaining_o,
                "allocated_bytes_per_sec": _round6(job["rate_bw"]),
                "allocated_iops": _round6(job["rate_iops"]),
            })
            if device is None or not device["known"]:
                violations.append({"job_id": job["id"],
                                   "reason": "pinned_on_unknown_budget"})
            else:
                if not device["available"]:
                    violations.append({"job_id": job["id"],
                                       "reason": "pinned_on_unavailable_device"})
                if job["rate_bw"] > device["effective_bw"] \
                        or job["rate_iops"] > device["effective_iops"]:
                    violations.append({"job_id": job["id"],
                                       "reason": "pinned_over_budget"})
                if duration > 0:
                    device["intervals"].append(
                        (now, finish, job["rate_bw"], job["rate_iops"]))
            reason = _incomplete_reason(job) \
                if job["integrity"] in ("partial", "corrupt") \
                or job["checksum_ok"] is False else None
            if reason:
                violations.append({"job_id": job["id"],
                                   "reason": "pinned_corrupt_write"})
            continue
        if state in ("running", "leased"):
            job["expired_lease"] = True  # pending again, like the queue
        if state == "done" or job["integrity"] is not None \
                or job["checksum_ok"] is not None \
                or job["bytes_written"] is not None:
            reason = _incomplete_reason(job)
            if reason is None and state != "done":
                _fail(f"job {job['id']}: {state} but write proven "
                      f"complete; state it as done so it can be counted")
            if reason is None:
                completed.append({"job_id": job["id"], "kind": job["kind"],
                                  "device_id": job["device"],
                                  "verified": True})
                continue
            incomplete.append({"job_id": job["id"], "kind": job["kind"],
                               "device_id": job["device"], "reason": reason,
                               "counted_complete": False,
                               "rescheduled": False})
            job["rewrite"] = True
        pending.append(job)

    ordered = sorted(pending, key=lambda j: (
        j["tier"],
        j["deadline"] if j["deadline"] is not None else Fraction(MAX_TIME),
        j["earliest"] if j["earliest"] is not None else now,
        j["index"]))
    scheduled, deferred = [], []
    incomplete_by_id = {row["job_id"]: row for row in incomplete}

    def defer(job, reason):
        deferred.append({"job_id": job["id"], "kind": job["kind"],
                         "device_id": job["device"], "tier": job["tier"],
                         "deferrable": job["deferrable"], "reason": reason})
        if job["live"]:
            violations.append({"job_id": job["id"],
                               "reason": "live_checkpoint_deferred"})

    for job in ordered:
        if kill_switch_active:
            defer(job, "kill_switch_active")
            continue
        device = device_map.get(job["device"])
        if device is None or not device["known"]:
            defer(job, "unknown_device_budget")
            continue
        if not device["available"]:
            defer(job, "device_unavailable")
            continue
        eff_bw, eff_iops = device["effective_bw"], device["effective_iops"]
        if (job["bytes"] and eff_bw <= 0) or (job["ops"] and eff_iops <= 0):
            defer(job, "no_headroom")
            continue
        if max_scheduled is not None and len(scheduled) >= max_scheduled:
            defer(job, "schedule_cap")
            continue
        alloc_bw = min(job["rate_bw"], eff_bw) if job["bytes"] else Fraction(0)
        alloc_iops = min(job["rate_iops"], eff_iops) \
            if job["ops"] else Fraction(0)
        duration = _duration(job["bytes"], job["ops"], alloc_bw, alloc_iops)
        start_at = max(now, job["earliest"]) \
            if job["earliest"] is not None else now
        ranges = None
        if job["deferrable"]:
            ranges = [(max(w_start, start_at), w_end - duration,
                       (w_start, w_end))
                      for w_start, w_end in windows[job["device"]]
                      if w_end - duration >= max(w_start, start_at)]
            if not ranges:
                defer(job, "no_idle_window")
                continue
        start, window = _earliest_fit(
            device["intervals"], alloc_bw, alloc_iops, eff_bw, eff_iops,
            duration, start_at, ranges)
        if start is None:
            defer(job, "no_idle_window")
            continue
        finish = start + duration
        if job["deadline"] is not None and finish > job["deadline"]:
            defer(job, "deadline_missed")
            continue
        if finish > horizon_end:
            defer(job, "beyond_horizon")
            continue
        device["intervals"].append((start, finish, alloc_bw, alloc_iops))
        device["byte_seconds"] += alloc_bw * duration
        if job["id"] in incomplete_by_id:
            incomplete_by_id[job["id"]]["rescheduled"] = True
        scheduled.append({
            "job_id": job["id"], "kind": job["kind"],
            "device_id": job["device"], "tier": job["tier"],
            "deferrable": job["deferrable"], "live": job["live"],
            "start": _round6(start), "finish": _round6(finish),
            "duration_seconds": _round6(duration),
            "bytes": job["bytes"], "ops": job["ops"],
            "allocated_bytes_per_sec": _round6(alloc_bw),
            "allocated_iops": _round6(alloc_iops),
            "throttled": alloc_bw < job["rate_bw"]
                or alloc_iops < job["rate_iops"],
            "idle_window": None if window is None else {
                "start": _round6(window[0]), "end": _round6(window[1])},
            "rewrite_of_incomplete": bool(job.get("rewrite")),
            "expired_lease": bool(job.get("expired_lease")),
            "order": len(scheduled),
            "_start_exact": start,
        })

    scheduled.sort(key=lambda r: (r["_start_exact"], r["tier"], r["order"]))
    for row in scheduled:
        del row["_start_exact"]

    device_stats = {}
    for did in sorted(device_map):
        device = device_map[did]
        intervals = device["intervals"]
        events = {}
        for start, finish, bw, iops in intervals:
            for when, sign in ((start, 1), (finish, -1)):
                slot = events.setdefault(when, [Fraction(0), Fraction(0)])
                slot[0] += sign * bw
                slot[1] += sign * iops
        peak_bw = peak_iops = usage_bw = usage_iops = Fraction(0)
        for when in sorted(events):
            usage_bw += events[when][0]
            usage_iops += events[when][1]
            peak_bw, peak_iops = max(peak_bw, usage_bw), \
                max(peak_iops, usage_iops)
        if device["known"] and (
                peak_bw > device["effective_bw"]
                or peak_iops > device["effective_iops"]):
            # Only pinned work can exceed budget; scheduled work cannot.
            pinned_here = {r["job_id"] for r in pinned
                           if r["device_id"] == did}
            if not any(v["reason"] == "pinned_over_budget"
                       and v.get("job_id") in pinned_here
                       for v in violations):
                violations.append({"device_id": did,
                                   "reason": "pinned_over_budget"})
        mine = [r for r in scheduled if r["device_id"] == did]
        byte_seconds = device["byte_seconds"]
        device_stats[did] = {
            "known_budget": device["known"],
            "available": device["available"],
            "excluded_reason": None if device["known"]
                else "unknown_device_budget",
            "budget_bytes_per_sec": None if device["budget_bw"] is None
                else _round6(device["budget_bw"]),
            "budget_iops": None if device["budget_iops"] is None
                else _round6(device["budget_iops"]),
            "effective_bytes_per_sec": None if not device["known"]
                else _round6(device["effective_bw"]),
            "effective_iops": None if not device["known"]
                else _round6(device["effective_iops"]),
            "scheduled_jobs": len(mine),
            "pinned_jobs": sum(1 for r in pinned if r["device_id"] == did),
            "peak_bytes_per_sec": _round6(peak_bw),
            "peak_iops": _round6(peak_iops),
            "scheduled_byte_utilization": None if not device["known"]
                or device["effective_bw"] <= 0 else _round6(
                    byte_seconds / (device["effective_bw"] * horizon)),
        }

    return {
        "scheduled": scheduled,
        "pinned": pinned,
        "deferred": deferred,
        "completed": completed,
        "incomplete": incomplete,
        "skipped": skipped,
        "violations": violations,
        "devices": device_stats,
        "now": _round6(now),
        "horizon_end": _round6(horizon_end),
        "kill_switch_active": kill_switch_active,
    }
