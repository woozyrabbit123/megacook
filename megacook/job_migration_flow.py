"""Stay-vs-migrate planner for jobs running/queued on more than one rig.

megacook can already checkpoint a long worker job
(:mod:`megacook.worker_checkpoint`: ``claimed``/``running``/``resumable``),
lease queued work to a peer (:mod:`megacook.remote_queue`:
``lease.lease_until_ts``), tell whether a peer is alive
(:mod:`megacook.heartbeat`: ``healthy``/``degraded``/``down``/``unknown``)
and size a machine (:mod:`megacook.resources`).  What it could not do is
decide whether moving a job to a peer is *worth it*: a checkpoint shipped
over a slow link to a barely-faster rig, landing on capacity that was free
ten minutes ago, loses more time than it saves -- and moving a job whose
lease is live, without a checkpoint, loses the work outright.

This module is that decision, and only the decision.  It is a pure,
offline planner: no I/O, no network, no clock of its own (``now`` is an
argument), nothing spent and nothing sent.  A caller feeds it normalised
dicts (aliases for the checkpoint/queue/heartbeat shapes above are
accepted) and acts on the returned :class:`MigrationDecision` itself,
through the existing lease/checkpoint machinery and its safety gates,
which this module never touches.

The economics are stop-and-copy and deliberately conservative::

    transfer   = checkpoint_bytes / bandwidth_bytes_per_sec
    downtime   = checkpoint_seconds + transfer + restore_seconds
    stay       = source_queue_wait + remaining
    migrate    = target_queue_wait + downtime + remaining / target_speedup
    saving     = stay - migrate
    break-even remaining = downtime / (1 - 1/target_speedup)   (speedup > 1)

A job migrates only when the saving clears both policy floors, or as a
rescue: the source is down/draining, or staying misses a deadline that
migrating meets.  Migrating into missing a deadline that staying would
meet is always refused.  If both miss, a break-even-clearing migration
still goes: finishing late-but-earlier beats finishing later.

Fail-closed rules (any one keeps the job where it is):

* a live lease is never migrated without a checkpoint, and never when
  the lease would expire during the downtime (another worker could claim
  the job mid-move and run it twice) unless the caller states the lease
  stays renewable during the move;
* unknown checkpoint/spec size, unknown bandwidth (for a non-empty
  transfer), unknown pause/restore downtime, unknown remaining work or
  unknown checkpoint age all block -- estimates are never invented;
* the target must *prove* free capacity: a healthy peer heartbeat and a
  fresh capacity observation, with memory/slot headroom left over after
  placing the job.  Stale, future-dated or missing proof blocks;
* a private/local-only job never leaves the host, rescue or not;
* malformed values (NaN, infinities, bools or strings where numbers
  belong, negatives, absurd magnitudes) block with ``invalid_*`` reasons
  instead of raising, so one corrupt row cannot kill a batch plan.
  Only caller errors (non-dict job/target, a bad ``now`` or policy)
  raise :class:`MigrationError`.

One exception to the stale-checkpoint rule: if the source is down and
the lease has expired, a stale checkpoint is still better than the
nothing the job would otherwise resume from, so it may migrate with the
checkpoint age charged as rework on top of the remaining work.

:func:`plan_migrations` plans a batch against several peers, allocating
earliest-deadline-first and reserving each migrated job's memory/slots
against its target, so a batch can never oversubscribe the capacity one
peer proved free.  Duplicate job ids never migrate (the same job must
not be sent twice) and duplicate target ids are excluded as ambiguous.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

__all__ = ["MigrationError", "MigrationPolicy", "MigrationDecision",
           "plan_migration", "plan_migrations"]

_MAX_TS = 4102444800.0            # 2100-01-01 UTC, as in heartbeat.py
_MAX_SECONDS = 366 * 86400.0      # any single duration over a year is corrupt
_MAX_BYTES = 2 ** 50
_MAX_BANDWIDTH = 1e15
_MAX_SPEEDUP = 1000.0
_MAX_MEMORY_MB = 2 ** 40
_MAX_SLOTS = 100_000
_MAX_BATCH_PAIRS = 200_000

_QUEUED = ("queued", "pending")
_RUNNING = ("running", "leased", "claimed")
_TERMINAL = ("done", "failed", "cancelled", "canceled")
_PRIVATE = ("private", "local_only", "local-only", "confidential")
_PUBLIC = ("public", "shared", "normal")
_SOURCE_STATES = ("healthy", "degraded", "down", "draining", "unknown")
_INVALID = object()


class MigrationError(ValueError):
    """Caller error: non-dict input, bad ``now``, or an invalid policy."""


@dataclass(frozen=True)
class MigrationPolicy:
    """Thresholds for the stay/migrate decision; all validated eagerly."""

    min_saving_seconds: float = 30.0
    min_saving_fraction: float = 0.05
    max_downtime_seconds: float | None = None
    max_checkpoint_age_seconds: float = 300.0
    max_capacity_age_seconds: float = 120.0
    memory_headroom_fraction: float = 0.15
    reserve_slots: int = 0
    lease_safety_margin_seconds: float = 10.0
    clock_skew_seconds: float = 5.0
    allow_degraded_target: bool = False

    def __post_init__(self):
        def number(name, value, low, high, *, allow_none=False):
            if value is None and allow_none:
                return
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not low <= value <= high):
                raise MigrationError(
                    f"policy {name} must be a finite number in [{low}, {high}]")

        number("min_saving_seconds", self.min_saving_seconds, 0, _MAX_SECONDS)
        number("min_saving_fraction", self.min_saving_fraction, 0, 1)
        number("max_downtime_seconds", self.max_downtime_seconds, 0,
               _MAX_SECONDS, allow_none=True)
        number("max_checkpoint_age_seconds",
               self.max_checkpoint_age_seconds, 0, _MAX_SECONDS)
        number("max_capacity_age_seconds",
               self.max_capacity_age_seconds, 0, _MAX_SECONDS)
        number("memory_headroom_fraction",
               self.memory_headroom_fraction, 0, 0.999)
        number("lease_safety_margin_seconds",
               self.lease_safety_margin_seconds, 0, _MAX_SECONDS)
        number("clock_skew_seconds", self.clock_skew_seconds, 0, 3600)
        if (isinstance(self.reserve_slots, bool)
                or not isinstance(self.reserve_slots, int)
                or not 0 <= self.reserve_slots <= _MAX_SLOTS):
            raise MigrationError("policy reserve_slots must be a non-negative int")
        if not isinstance(self.allow_degraded_target, bool):
            raise MigrationError("policy allow_degraded_target must be a bool")


@dataclass(frozen=True)
class MigrationDecision:
    """One job's verdict.  ``action`` is ``"migrate"`` or ``"stay"``;
    ``reasons`` carries machine-readable codes (the migrate reason, or
    every blocker that kept the job put).  Metrics are ``None`` when the
    inputs needed to compute them were unknown or invalid."""

    action: str
    reasons: tuple
    job_id: str | None = None
    source_node: str | None = None
    target_node: str | None = None
    transfer_seconds: float | None = None
    downtime_seconds: float | None = None
    stay_finish_seconds: float | None = None
    migrate_finish_seconds: float | None = None
    saving_seconds: float | None = None
    break_even_remaining_seconds: float | None = None
    rework_seconds: float = 0.0
    deadline_slack_stay_seconds: float | None = None
    deadline_slack_migrate_seconds: float | None = None
    checkpoint_bytes: int | None = None
    memory_mb: float | None = None
    slots: int | None = None
    target_memory_headroom_mb: float | None = None
    target_slots_headroom: int | None = None

    def to_dict(self) -> dict:
        """JSON-safe dict (no NaN/Infinity; reasons as a list)."""
        payload = asdict(self)
        payload["reasons"] = list(self.reasons)
        return payload


# ------------------------------------------------------------------ parsing

def _number(value, low, high):
    """float(value) for a finite non-bool number in range, else _INVALID.

    Strings are never coerced: ``float("3600")`` succeeding on a corrupt
    row is exactly how a planner talks itself into a bad move.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _INVALID
    try:
        number = float(value)
    except OverflowError:
        return _INVALID
    if not math.isfinite(number) or not low <= number <= high:
        return _INVALID
    return number


def _integer(value, low, high):
    number = _number(value, low, high)
    if number is _INVALID or number != int(number):
        return _INVALID
    return int(number)


def _text(value):
    if (not isinstance(value, str) or not value or len(value) > 128
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)):
        return _INVALID
    return value


def _first(mapping, *keys):
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _flag(mapping, *keys):
    """True/False for an explicit bool flag, None if absent, _INVALID else."""
    for key in keys:
        if key in mapping:
            return mapping[key] if isinstance(mapping[key], bool) else _INVALID
    return None


class _Job:
    """Parsed job fields plus the blockers found while parsing them."""

    def __init__(self, job, now):
        self.raw = job
        self.blockers = []
        bad = self.blockers.append

        job_id = _text(_first(job, "job_id", "id"))
        self.job_id = None if job_id is _INVALID else job_id
        if job_id is _INVALID:
            bad("invalid_job_id")

        status = job.get("status", job.get("state"))
        self.status = status.lower() if isinstance(status, str) else None
        if self.status not in _QUEUED + _RUNNING + _TERMINAL + ("resumable",):
            bad("invalid_status")
            self.status = None
        self.queued = self.status in _QUEUED
        self.needs_checkpoint = self.status in _RUNNING + ("resumable",)

        lease = job.get("lease")
        if lease is not None and not isinstance(lease, dict):
            bad("invalid_lease")
            lease = None
        source = _first(job, "source_node", "node")
        if source is None and lease:
            source = lease.get("node")
        source = _text(source) if source is not None else None
        self.source_node = None if source in (None, _INVALID) else source
        if source is _INVALID:
            bad("invalid_source_node")

        lease_until = _first(job, "lease_until_ts")
        if lease_until is None and lease:
            lease_until = lease.get("lease_until_ts")
        self.lease_until = None
        if lease_until is not None:
            parsed = _number(lease_until, 0, _MAX_TS)
            if parsed is _INVALID:
                bad("invalid_lease_until_ts")
            else:
                self.lease_until = parsed
        elif lease:
            # A lease record with no expiry: assume it is live forever
            # rather than risk running the job in two places.
            bad("unknown_lease_expiry")
            self.lease_until = _MAX_TS
        self.lease_live = (self.lease_until is not None
                           and self.lease_until > now)
        renewable = _flag(job, "lease_renewable_during_migration")
        if renewable is _INVALID:
            bad("invalid_lease_renewable_during_migration")
        self.lease_renewable = renewable is True

        remaining = job.get("remaining_seconds")
        self.remaining = None
        if remaining is None:
            if self.status not in _TERMINAL:
                bad("unknown_remaining_work")
        else:
            parsed = _number(remaining, 0, _MAX_SECONDS)
            if parsed is _INVALID:
                bad("invalid_remaining_seconds")
            else:
                self.remaining = parsed

        speedup = job.get("target_speedup", 1.0)
        self.speedup = None
        if speedup is None:
            bad("unknown_target_speedup")
        else:
            parsed = _number(speedup, 0, _MAX_SPEEDUP)
            if parsed is _INVALID or parsed == 0:
                bad("invalid_target_speedup")
            else:
                self.speedup = parsed

        self.queue_waits = {}
        for name in ("source_queue_wait_seconds", "target_queue_wait_seconds"):
            parsed = _number(job.get(name, 0.0), 0, _MAX_SECONDS)
            if parsed is _INVALID:
                bad(f"invalid_{name}")
                parsed = None
            self.queue_waits[name] = parsed

        # Transfer size: checkpoint for work in progress, spec for queued.
        size = (job.get("checkpoint_bytes") if self.needs_checkpoint
                else _first(job, "spec_bytes", "checkpoint_bytes"))
        self.transfer_bytes = None
        if size is None:
            if self.status not in _TERMINAL:
                bad("unknown_transfer_size")
        else:
            parsed = _integer(size, 0, _MAX_BYTES)
            if parsed is _INVALID:
                bad("invalid_checkpoint_bytes")
            else:
                self.transfer_bytes = parsed

        has_checkpoint = _flag(job, "has_checkpoint")
        if has_checkpoint is _INVALID:
            bad("invalid_has_checkpoint")
            has_checkpoint = None
        checkpoint_at = _first(job, "checkpoint_at", "heartbeat_at")
        if has_checkpoint is None:
            has_checkpoint = bool(
                (self.transfer_bytes or 0) > 0 or checkpoint_at is not None)
        elif not has_checkpoint and (self.transfer_bytes or 0) > 0 \
                and self.needs_checkpoint:
            bad("invalid_checkpoint_state")
        self.has_checkpoint = has_checkpoint

        self.checkpoint_age = None
        age = job.get("checkpoint_age_seconds")
        if age is not None:
            parsed = _number(age, 0, _MAX_SECONDS)
            if parsed is _INVALID:
                bad("invalid_checkpoint_age_seconds")
            else:
                self.checkpoint_age = parsed
        elif checkpoint_at is not None:
            parsed = _number(checkpoint_at, 0, _MAX_TS)
            if parsed is _INVALID:
                bad("invalid_checkpoint_at")
            else:
                self.checkpoint_age = now - parsed  # may be <0: skew-checked later

        self.pause_restore = {}
        for name in ("checkpoint_seconds", "restore_seconds"):
            if name not in job or job[name] is None:
                if self.needs_checkpoint:
                    bad("unknown_downtime")
                self.pause_restore[name] = None if self.needs_checkpoint else 0.0
            else:
                parsed = _number(job[name], 0, _MAX_SECONDS)
                if parsed is _INVALID:
                    bad(f"invalid_{name}")
                    parsed = None
                self.pause_restore[name] = parsed

        deadline = job.get("deadline_ts")
        if deadline is None and job.get("deadline_seconds_from_now") is not None:
            offset = _number(job["deadline_seconds_from_now"],
                             -_MAX_SECONDS, _MAX_SECONDS)
            deadline = None if offset is _INVALID else now + offset
            if offset is _INVALID:
                bad("invalid_deadline_ts")
        self.deadline = None
        if deadline is not None:
            parsed = _number(deadline, 0, _MAX_TS)
            if parsed is _INVALID:
                bad("invalid_deadline_ts")
            else:
                self.deadline = parsed

        memory = job.get("memory_mb")
        self.memory_mb = None
        if memory is None:
            if self.status not in _TERMINAL:
                bad("unknown_memory_need")
        else:
            parsed = _number(memory, 0, _MAX_MEMORY_MB)
            if parsed is _INVALID:
                bad("invalid_memory_mb")
            else:
                self.memory_mb = parsed
        slots = _integer(job.get("slots", 1), 1, _MAX_SLOTS)
        self.slots = None if slots is _INVALID else slots
        if slots is _INVALID:
            bad("invalid_slots")

        private = _flag(job, "private", "local_only")
        if private is _INVALID:
            bad("invalid_privacy")
            private = None
        privacy = job.get("privacy")
        if privacy is not None:
            if not isinstance(privacy, str) or \
                    privacy.lower() not in _PRIVATE + _PUBLIC:
                bad("invalid_privacy")
            elif privacy.lower() in _PRIVATE:
                private = True
        self.private = private is True

        source_status = job.get("source_status", "healthy")
        if not isinstance(source_status, str) or \
                source_status.lower() not in _SOURCE_STATES:
            bad("invalid_source_status")
            source_status = "unknown"
        self.source_status = source_status.lower()
        self.source_unavailable = self.source_status in ("down", "draining")


class _Target:
    def __init__(self, target):
        self.raw = target
        self.blockers = []
        bad = self.blockers.append

        node = _text(_first(target, "node_id", "id", "name"))
        self.node_id = None if node is _INVALID else node
        if node is _INVALID:
            bad("invalid_target_node")

        status = _first(target, "peer_status", "status", "health")
        self.peer_status = status.lower() if isinstance(status, str) else None
        if status is not None and not isinstance(status, str):
            bad("invalid_peer_status")

        memory = _first(target, "free_memory_mb", "memory_available_mb",
                        "free_mb")
        self.free_memory_mb = None
        if memory is None:
            bad("unknown_target_capacity")
        else:
            parsed = _number(memory, 0, _MAX_MEMORY_MB)
            if parsed is _INVALID:
                bad("invalid_free_memory_mb")
            else:
                self.free_memory_mb = parsed
        slots = _first(target, "free_slots", "free_worker_slots")
        self.free_slots = None
        if slots is None:
            if "unknown_target_capacity" not in self.blockers:
                bad("unknown_target_capacity")
        else:
            parsed = _integer(slots, 0, _MAX_SLOTS)
            if parsed is _INVALID:
                bad("invalid_free_slots")
            else:
                self.free_slots = parsed

        observed = _first(target, "capacity_observed_at", "observed_at")
        self.observed_at = None
        if observed is not None:
            parsed = _number(observed, 0, _MAX_TS)
            if parsed is _INVALID:
                bad("invalid_capacity_observed_at")
            else:
                self.observed_at = parsed

        local = _flag(target, "is_local", "same_host")
        if local is _INVALID:
            bad("invalid_is_local")
        self.is_local = local is True


def _bandwidth(job, target, blockers):
    raw = _first(job, "bandwidth_bytes_per_sec", "link_bandwidth_bytes_per_sec")
    if raw is None:
        raw = _first(target, "bandwidth_bytes_per_sec",
                     "link_bandwidth_bytes_per_sec")
    if raw is None:
        return None
    parsed = _number(raw, 0, _MAX_BANDWIDTH)
    if parsed is _INVALID or parsed == 0:
        blockers.append("invalid_bandwidth_bytes_per_sec")
        return None
    return parsed


# ------------------------------------------------------------------- planner

def _check_caller(job, target, now, policy):
    if not isinstance(job, dict):
        raise MigrationError("job must be a dict")
    if target is not None and not isinstance(target, dict):
        raise MigrationError("target must be a dict")
    if _number(now, 0, _MAX_TS) is _INVALID:
        raise MigrationError("now must be a finite epoch timestamp")
    if policy is not None and not isinstance(policy, MigrationPolicy):
        raise MigrationError("policy must be a MigrationPolicy")


def plan_migration(job, target, *, now, policy=None) -> MigrationDecision:
    """Decide stay vs migrate for one job onto one peer.  Pure/offline."""
    _check_caller(job, target, now, policy)
    policy = policy or MigrationPolicy()
    now = float(now)
    j, t = _Job(job, now), _Target(target)
    blockers = list(dict.fromkeys(j.blockers + t.blockers))

    def block(reason):
        if reason not in blockers:
            blockers.append(reason)

    if j.status in _TERMINAL:
        block("terminal")
    if j.source_node is not None and j.source_node == t.node_id:
        block("already_on_target")
    if j.private and not t.is_local and "already_on_target" not in blockers:
        block("private_local_only")

    # Target must prove it is alive with fresh, sufficient free capacity.
    healthy = t.peer_status == "healthy" or (
        policy.allow_degraded_target and t.peer_status == "degraded")
    if not healthy:
        block("target_not_healthy")
    if t.observed_at is None or \
            now - t.observed_at > policy.max_capacity_age_seconds or \
            t.observed_at - now > policy.clock_skew_seconds:
        block("capacity_not_proven_fresh")
    memory_headroom = slots_headroom = None
    if t.free_memory_mb is not None and j.memory_mb is not None:
        memory_headroom = t.free_memory_mb - j.memory_mb
        if j.memory_mb > t.free_memory_mb * (1 - policy.memory_headroom_fraction):
            block("insufficient_target_memory")
    if t.free_slots is not None and j.slots is not None:
        slots_headroom = t.free_slots - j.slots
        if j.slots > t.free_slots - policy.reserve_slots:
            block("insufficient_target_slots")

    # Checkpoint / lease safety.
    rework = 0.0
    if not j.has_checkpoint and (j.needs_checkpoint or j.lease_live):
        # A live lease blocks even on a nominally-queued row: the lease,
        # not the status label, is what says someone owns this job.
        block("live_lease_without_checkpoint" if j.lease_live
              else "no_checkpoint")
    if j.needs_checkpoint and j.has_checkpoint:
        if j.checkpoint_age is None:
            if not any(r.startswith("invalid_checkpoint") for r in blockers):
                block("unknown_checkpoint_age")
        elif j.checkpoint_age < -policy.clock_skew_seconds:
            block("invalid_checkpoint_at")
        elif j.checkpoint_age > policy.max_checkpoint_age_seconds:
            if j.source_status == "down" and not j.lease_live:
                rework = min(j.checkpoint_age, _MAX_SECONDS)
            else:
                block("stale_checkpoint")

    # Economics, where the inputs allow computing them.
    bandwidth = _bandwidth(job, target, blockers)
    transfer = None
    if j.transfer_bytes is not None:
        if j.transfer_bytes == 0:
            transfer = 0.0
        elif bandwidth is None:
            if "invalid_bandwidth_bytes_per_sec" not in blockers:
                block("unknown_bandwidth")
        else:
            transfer = j.transfer_bytes / bandwidth
    pause, restore = (j.pause_restore["checkpoint_seconds"],
                      j.pause_restore["restore_seconds"])
    downtime = None
    if transfer is not None and pause is not None and restore is not None:
        downtime = pause + transfer + restore
        if downtime > _MAX_SECONDS:
            block("invalid_downtime")
            downtime = None
    stay = migrate = saving = break_even = None
    if j.remaining is not None and j.queue_waits["source_queue_wait_seconds"] is not None:
        stay = j.queue_waits["source_queue_wait_seconds"] + j.remaining
    if (downtime is not None and j.remaining is not None
            and j.speedup is not None
            and j.queue_waits["target_queue_wait_seconds"] is not None):
        migrate = (j.queue_waits["target_queue_wait_seconds"] + downtime
                   + (j.remaining + rework) / j.speedup)
        if j.speedup > 1:
            break_even = downtime / (1 - 1 / j.speedup)
    if stay is not None and migrate is not None:
        saving = stay - migrate

    if j.lease_live and not j.lease_renewable and downtime is not None \
            and j.lease_until - now <= downtime + policy.lease_safety_margin_seconds:
        block("lease_expires_during_migration")
    if policy.max_downtime_seconds is not None and downtime is not None \
            and downtime > policy.max_downtime_seconds \
            and not j.source_unavailable:
        block("downtime_over_limit")

    slack_stay = slack_migrate = None
    if j.deadline is not None:
        if stay is not None:
            slack_stay = j.deadline - now - stay
        if migrate is not None:
            slack_migrate = j.deadline - now - migrate
        if slack_stay is not None and slack_migrate is not None \
                and slack_stay >= 0 > slack_migrate:
            block("deadline_missed_by_migration")

    metrics = dict(
        job_id=j.job_id, source_node=j.source_node, target_node=t.node_id,
        transfer_seconds=transfer, downtime_seconds=downtime,
        stay_finish_seconds=stay, migrate_finish_seconds=migrate,
        saving_seconds=saving, break_even_remaining_seconds=break_even,
        rework_seconds=rework, deadline_slack_stay_seconds=slack_stay,
        deadline_slack_migrate_seconds=slack_migrate,
        checkpoint_bytes=j.transfer_bytes, memory_mb=j.memory_mb,
        slots=j.slots, target_memory_headroom_mb=memory_headroom,
        target_slots_headroom=slots_headroom)
    if blockers:
        return MigrationDecision("stay", tuple(blockers), **metrics)
    # No blockers implies every metric above was computable.
    if slack_stay is not None and slack_stay < 0 <= slack_migrate:
        return MigrationDecision("migrate", ("deadline_rescue",), **metrics)
    if j.source_unavailable:
        return MigrationDecision("migrate", ("source_unavailable",), **metrics)
    if saving >= policy.min_saving_seconds and \
            saving >= policy.min_saving_fraction * stay:
        return MigrationDecision("migrate", ("break_even_met",), **metrics)
    return MigrationDecision("stay", ("below_break_even",), **metrics)


def plan_migrations(jobs, targets, *, now, policy=None) -> list:
    """Plan a batch: best peer per job, earliest deadline allocated first,
    migrated jobs' memory/slots reserved so peers are never oversubscribed.
    Decisions come back in input order."""
    if not isinstance(jobs, (list, tuple)) or \
            not isinstance(targets, (list, tuple)):
        raise MigrationError("jobs and targets must be lists")
    if len(jobs) * max(len(targets), 1) > _MAX_BATCH_PAIRS:
        raise MigrationError("batch too large to plan")
    _check_caller({}, None, now, policy)
    policy = policy or MigrationPolicy()
    now = float(now)

    usable, seen_targets = [], {}
    for target in targets:
        if not isinstance(target, dict):
            continue
        node = _text(_first(target, "node_id", "id", "name"))
        if node is _INVALID:
            continue
        seen_targets[node] = seen_targets.get(node, 0) + 1
        usable.append((node, target))
    usable = [(node, dict(t)) for node, t in usable if seen_targets[node] == 1]

    parsed = [_Job(job, now) if isinstance(job, dict) else None
              for job in jobs]
    id_counts = {}
    for entry in parsed:
        if entry is not None and entry.job_id is not None:
            id_counts[entry.job_id] = id_counts.get(entry.job_id, 0) + 1

    def allocation_key(index):
        entry = parsed[index]
        deadline = entry.deadline if entry else None
        return (deadline is None, deadline or 0.0,
                (entry.job_id if entry else None) or "", index)

    decisions = [None] * len(jobs)
    for index in sorted(range(len(jobs)), key=allocation_key):
        job, entry = jobs[index], parsed[index]
        if entry is None:
            decisions[index] = MigrationDecision("stay", ("invalid_job",))
            continue
        if entry.job_id is not None and id_counts[entry.job_id] > 1:
            decisions[index] = MigrationDecision(
                "stay", ("duplicate_job_id",), job_id=entry.job_id,
                source_node=entry.source_node)
            continue
        if not targets:
            decisions[index] = MigrationDecision(
                "stay", ("no_target",), job_id=entry.job_id,
                source_node=entry.source_node)
            continue
        if not usable:
            decisions[index] = MigrationDecision(
                "stay", ("no_usable_target",), job_id=entry.job_id,
                source_node=entry.source_node)
            continue
        candidates = [plan_migration(job, target, now=now, policy=policy)
                      for _, target in usable]
        migrating = [d for d in candidates if d.action == "migrate"]
        if migrating:
            best = min(migrating,
                       key=lambda d: (d.migrate_finish_seconds, d.target_node))
            for node, target in usable:
                if node == best.target_node:
                    # Reserve what this job will occupy; later jobs plan
                    # against what is genuinely left.
                    if _number(_first(target, "free_memory_mb",
                                      "memory_available_mb", "free_mb"),
                               0, _MAX_MEMORY_MB) is not _INVALID:
                        key = next(k for k in ("free_memory_mb",
                                               "memory_available_mb", "free_mb")
                                   if k in target)
                        target[key] = target[key] - (best.memory_mb or 0)
                    if _integer(_first(target, "free_slots",
                                       "free_worker_slots"),
                                0, _MAX_SLOTS) is not _INVALID:
                        key = next(k for k in ("free_slots",
                                               "free_worker_slots")
                                   if k in target)
                        target[key] = target[key] - (best.slots or 0)
            decisions[index] = best
        else:
            decisions[index] = min(
                candidates, key=lambda d: (len(d.reasons), d.target_node or ""))
    return decisions
