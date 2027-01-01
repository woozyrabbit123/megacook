"""Shared lease-based job queue for megacook workers on more than one rig.

Why: megacook's opencode pool drains a JSONL queue that only exists on the
machine that runs the router.  When a second machine (Sentinel's laptop) or a
standby box (the Oracle micro) has free capacity, there is no way for it to
claim the same work.  This module is the smallest shared queue that fixes
that: one tiny stdlib HTTP service owns the queue state, and workers on any
rig claim, heartbeat and finish jobs over it.

Design:

* **Claim / lease** - a worker claims one pending job and gets a time-boxed
  lease.  The lease is renewed by heartbeat; if the worker dies the lease
  expires and the job is handed out again (up to ``max_attempts``).
* **No zombie leases** - a heartbeat thread alone cannot keep a lease alive
  forever.  Renewal is progress-gated: it succeeds only if the job reported
  progress (a state change, growing ``output_bytes``, or a growing ``step``
  counter) since the last progress, or the job is still inside its
  ``max_quiet`` window (seconds; store default, or a longer window declared
  per job at enqueue time for legitimate long builds).  Once ``max_quiet``
  is exceeded with no progress the renewal is refused (409) and the lease
  expires.  Independently, ``max_lease_age`` (seconds, store-configured)
  caps the total age of any lease: past it the lease must be re-claimed,
  however much progress was reported.
* **Cap-aware** - the queue refuses claims past a global active-lease cap, a
  per-node cap (how many jobs a rig may run at once) and a per-worker cap
  (how many the worker asked to run concurrently).  A cap refusal is an
  ordinary answer (``job: null, reason: at_cap``), never an error.
* **Stdlib only, Python 3.10+** - the same single file can be copied to a
  minimal box and imported into an existing HTTP front door (the standby
  gateway) or served standalone with ``python3 remote_queue.py serve``.
* **Plumbing, not an agent** - the queue never names a persona.  Rows and
  logs only carry node / worker ids (``laptop``, ``oracle-micro``, ...).

HTTP API (JSON; optional ``Authorization: Bearer <token>``):

    GET  /queue/status                        counts, active leases, caps
    GET  /queue/job?id=<job-id>               full record incl. answer
    POST /queue/enqueue  {prompt, ...}        add a job -> {job: {...}}
    POST /queue/claim    {node, worker_id}    lease the next pending job
    POST /queue/heartbeat {lease_id, progress: {state, output_bytes, step}}
                                              extend the lease (progress-gated)
    POST /queue/finish   {lease_id, outcome, answer, ...}
    POST /queue/abandon  {lease_id, reason}   give the lease back (requeue)

Standalone use::

    python3 remote_queue.py serve --enable-listener --state queue.json --port 8789 --token-file tok
    python3 remote_queue.py submit --url http://127.0.0.1:8789 --token-file tok "do X"
    python3 remote_queue.py status --url http://127.0.0.1:8789 --token-file tok
    python3 remote_queue.py work --url http://127.0.0.1:8789 --token-file tok \
        --node laptop --worker-id laptop-1 --llm-url http://127.0.0.1:8787/v1 \
        --model auto --once

The HTTP listener is **off by default**: ``serve`` refuses to bind until
``--enable-listener`` is passed, and exposing a listener needs the explicit
approval of the operator (Zenith).  Likewise ``work`` only posts prompt text to
a loopback ``--llm-url`` unless ``--allow-remote-llm`` is passed after that
approval.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hmac
import http.client
import http.server
import json
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

PREFIX = "/queue"
DEFAULT_LEASE_SECONDS = 120.0
# Hard cap on total lease age: past this a lease must be re-claimed even if
# heartbeats keep reporting progress.  One hour is far beyond a single LLM
# call (the in-repo worker's default timeout is 180s) while bounding how
# long a stuck-but-heartbeating (or progress-faking) job can hold a slot.
DEFAULT_MAX_LEASE_AGE = 3600.0
# Default progress-free grace window.  A blocking LLM call cannot report
# output growth, so the default must cover the worker's 180s call timeout;
# 300s does, and a zombie with a live heartbeat thread still loses its
# lease five minutes after its last progress.  Long builds declare a
# longer per-job max_quiet at enqueue; max_quiet=0 means every renewal
# must carry progress.
DEFAULT_MAX_QUIET = 300.0
MAX_MAX_QUIET = 86400.0       # declared quiet windows are capped at 24h
MAX_MAX_LEASE_AGE = 604800.0  # configured lease-age caps are capped at 7d
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_ACTIVE = 4
DEFAULT_PER_NODE = 2
DEFAULT_PER_WORKER = 1
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
MAX_PROMPT_BYTES = 32 * 1024
MAX_ANSWER_BYTES = 64 * 1024
MAX_BODY_BYTES = 256 * 1024
# Client-side reply caps.  Legitimate queue replies are one job record
# (32 KiB prompt + 64 KiB answer) or a status list of small rows, and LLM
# answers are truncated to MAX_ANSWER_BYTES downstream, so 8 MiB is generous
# headroom that still stops a broken/hostile endpoint OOMing the client with
# an endless or Content-Length-lying body.  Error bodies only ever surface a
# short message, so they get a much smaller cap.
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_ERROR_BYTES = 64 * 1024
MAX_TEXT_FIELD = 256
HISTORY_LIMIT = 24
JOB_STATES = ("pending", "leased", "done", "failed")
OUTCOMES = ("done", "failed")
JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class QueueError(RuntimeError):
    """A request the queue refuses; carries the HTTP status to answer with."""

    def __init__(self, code, message, http_status=400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


def utcnow(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _text(value, field, limit=MAX_TEXT_FIELD, allow_empty=False):
    if value is None:
        if allow_empty:
            return ""
        raise QueueError("bad_request", "%s is required" % field)
    if not isinstance(value, str):
        raise QueueError("bad_request", "%s must be a string" % field)
    if len(value) > limit:
        raise QueueError("bad_request", "%s is longer than %d characters" % (field, limit))
    if not value and not allow_empty:
        raise QueueError("bad_request", "%s must not be empty" % field)
    return value


def _job_id(value):
    """A job id is one safe path component: no separators or '..' traversal."""
    value = _text(value, "id", limit=128)
    if not JOB_ID_RE.fullmatch(value) or ".." in value:
        raise QueueError(
            "bad_request",
            "id must be 1-128 chars of letters, digits, '.', '_' or '-' and "
            "must not contain path separators or '..'")
    return value


def _seconds(value, field, *, allow_zero=False, maximum=None):
    """Validate a duration in seconds; returns float. Raises QueueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QueueError("bad_request", "%s must be a number of seconds" % field)
    try:
        value = float(value)
    except OverflowError:  # huge JSON int, e.g. 10**400
        raise QueueError("bad_request", "%s is out of range" % field) from None
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise QueueError("bad_request", "%s must be %s seconds"
                         % (field, ">= 0" if allow_zero else "> 0"))
    if maximum is not None and value > maximum:
        raise QueueError("bad_request", "%s must be <= %g seconds" % (field, maximum))
    return value


def _timestamp(value, default=0.0):
    """Stored timestamp as float, or ``default`` if corrupt/non-finite.

    Callers choose fail-closed defaults (0.0 = long past, so a corrupt
    ``lease_until_ts``/``acquired_ts`` expires the lease for re-claim
    instead of raising OverflowError or granting immortality).
    Stored values are JSON numbers written by this module; a bool or
    string is corrupt even when ``float()`` could parse it
    (``float(True) == 1.0``; a numeric string can name a future time).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        value = float(value)
    except OverflowError:  # huge JSON int, e.g. 10**400
        return default
    return value if math.isfinite(value) else default


def _count(value, default=0):
    """Stored counter as int, or ``default`` if corrupt.

    Bare ``int()`` on a corrupt row (``attempts="many"``) raised inside
    ``_expire_job`` after the lease was already cleared in memory, and
    ``_transaction``'s finally-save persisted that half-mutation: the
    job stayed ``leased`` with no lease, wedged forever.  Never raise.
    """
    if isinstance(value, bool) or not value:
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _stored_counter(value):
    """Stored progress/heartbeat counter as int, or 0 if corrupt.

    Stored counters are written by this module as non-negative ints;
    anything else (string, bool, float, negative, inf/NaN, container)
    is corrupt state.  Coerce to 0 -- the same repair as a corrupt
    stored ``max_quiet``/``max_lease_age`` -- instead of letting a bare
    ``int()`` raise ValueError/TypeError/OverflowError out of
    ``heartbeat()`` (HTTP 500), and instead of a negative stored value
    making a report of 0 count as progress.  Renewal stays bounded by
    ``max_quiet``/``max_lease_age`` either way.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _progress(progress, state, output_bytes, step):
    """Normalise a heartbeat progress report to a dict (possibly empty).

    Accepts a ``progress`` mapping and/or flat fields (flat wins).  Only
    ``state`` (short string), ``output_bytes`` and ``step`` (non-negative
    ints) are progress signals; anything else is a bad request, so a
    caller cannot smuggle an always-changing junk field past the gate.
    """
    report = {}
    if progress is not None:
        if not isinstance(progress, dict):
            raise QueueError("bad_request", "progress must be an object")
        unknown = set(progress) - {"state", "output_bytes", "step"}
        if unknown:
            raise QueueError("bad_request",
                             "progress has unknown fields: %s" % sorted(unknown))
        report.update(progress)
    for key, value in (("state", state), ("output_bytes", output_bytes),
                       ("step", step)):
        if value is not None:
            report[key] = value
    if "state" in report:
        # Strip padding so whitespace variants of one state cannot toggle
        # their way past the progress gate; whitespace-only is no state.
        report["state"] = _text(report["state"], "progress.state",
                                limit=64).strip()
        if not report["state"]:
            raise QueueError("bad_request",
                             "progress.state must not be empty")
    for key in ("output_bytes", "step"):
        if key in report:
            value = report[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise QueueError("bad_request",
                                 "progress.%s must be an integer >= 0" % key)
    return report


def _open_dir_anchored(path):
    """Open an absolute directory path by walking from / with O_NOFOLLOW.

    Refuses if any component was swapped for a symlink after realpath(), so
    the returned directory fd is the trusted directory writes are anchored to.
    """
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.split(os.sep):
            if not part:
                continue
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                          dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


class QueueStore:
    """File-backed queue state, safe across threads and processes on one host."""

    def __init__(self, path, *, caps=None, lease_seconds=None, max_attempts=None,
                 max_lease_age=None, max_quiet=None, clock=time.time):
        self.path = str(path)
        self.caps = dict(caps or {})
        self.lease_seconds = float(lease_seconds or self.caps.get("lease_seconds")
                                   or DEFAULT_LEASE_SECONDS)
        self.max_attempts = int(max_attempts or self.caps.get("max_attempts")
                                or DEFAULT_MAX_ATTEMPTS)
        # max_lease_age is a store-level hard cap (a job cannot declare its
        # way past it); max_quiet here is only the default window, which a
        # job may extend by declaring its own at enqueue time.
        if max_lease_age is None:
            max_lease_age = self.caps.get("max_lease_age", DEFAULT_MAX_LEASE_AGE)
        if max_quiet is None:
            max_quiet = self.caps.get("max_quiet", DEFAULT_MAX_QUIET)
        try:
            self.max_lease_age = _seconds(max_lease_age, "max_lease_age",
                                          maximum=MAX_MAX_LEASE_AGE)
            self.max_quiet = _seconds(max_quiet, "max_quiet", allow_zero=True,
                                      maximum=MAX_MAX_QUIET)
        except QueueError as exc:
            raise ValueError(exc.message) from None
        self.clock = clock
        self._lock = threading.Lock()

    # ------------------------------------------------------------- storage
    @contextlib.contextmanager
    def _transaction(self):
        with self._lock:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            lock_fd = os.open(self.path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
            with os.fdopen(lock_fd, "a+") as lock_file:
                os.fchmod(lock_file.fileno(), 0o600)
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                try:
                    state = self._load()
                    try:
                        yield state
                    finally:
                        self._save(state)
                finally:
                    fcntl.flock(lock_file, fcntl.LOCK_UN)

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
            if not isinstance(state, dict) or not isinstance(state.get("jobs"), list):
                raise ValueError("not a queue state file")
            return state
        except FileNotFoundError:
            return {"jobs": []}

    def _save(self, state):
        # The state holds prompt and answer text: create the temp file 0600 so
        # os.replace makes the final state file 0600 too (no 0664 window).
        tmp = "%s.tmp.%d" % (self.path, os.getpid())
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            json.dump(state, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.path)
        # Durability for the rename itself: without this a power loss can
        # resurrect the pre-finish/pre-claim state (duplicate execution)
        # or leave a zero-length state file (queue wedged on _load).
        try:
            dir_fd = os.open(os.path.dirname(os.path.abspath(self.path)),
                             os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    def _now(self, state):
        """Current time clamped to the last seen timestamp (never move backwards).

        Wall-clock steps backwards would otherwise make an expired lease look
        live again; the stored ``last_seen_ts`` keeps expiry monotonic.
        """
        raw = float(self.clock())
        if "last_seen_ts" not in state:
            now = raw  # fresh / pre-monotonic state: nothing to clamp to
        else:
            last_seen = _timestamp(state.get("last_seen_ts"), float("nan"))
            if math.isnan(last_seen) or last_seen > raw + MAX_MAX_LEASE_AGE:
                # Present but corrupt (non-number / non-finite / null) or
                # implausibly future.  Trusting it poisons every
                # transaction (utcnow(1e18) OverflowError, persisted by
                # the finally-save); defaulting to the raw clock lets a
                # wall-clock step back revive expired leases.  Fail
                # closed: reap every live lease (re-claimable, old
                # worker fenced 409) and repair the anchor to raw.
                for job in state["jobs"]:
                    if isinstance(job, dict) and job.get("state") == "leased":
                        self._expire_job(job, raw, "corrupt_last_seen")
                now = raw
            else:
                now = max(raw, last_seen)  # ordinary step back: clamp
        state["last_seen_ts"] = now
        state["last_seen"] = utcnow(now)
        return now

    # -------------------------------------------------------------- helpers
    def _lease_deadline(self, lease, now=None):
        """Absolute time past which this lease may not live (max age cap)."""
        if "acquired_ts" not in lease:
            return None  # legacy lease: _normalize_legacy stamps it first
        # Present-but-null/corrupt acquired_ts is not legacy (no shipped
        # writer omits or nulls it): _timestamp below fails closed.
        # Present but corrupt (incl. huge int): fail closed with a
        # deadline in the past, never "no max-age deadline".
        acquired = _timestamp(lease.get("acquired_ts"), float("-inf"))
        if now is not None and acquired > now:
            # Acquired in the future (clock skew / corrupt row): the
            # deadline would sit that far out and max_lease_age would
            # never fire.  Fail closed.
            return float("-inf")
        try:
            max_age = _seconds(lease.get("max_lease_age", self.max_lease_age),
                               "max_lease_age", maximum=MAX_MAX_LEASE_AGE)
        except QueueError:
            max_age = self.max_lease_age
        # max_lease_age is a store-level hard cap: a lease row may carry
        # a smaller claim-time cap, never a larger one than the store's.
        max_age = min(max_age, self.max_lease_age)
        return acquired + max_age

    def _normalize_legacy(self, lease, now):
        """Stamp a pre-upgrade lease so the age/quiet caps can fire.

        HIGH bug at 6e47c7b0: a legacy lease (no ``acquired_ts``) got
        ``_lease_deadline() is None`` and heartbeat defaulted
        ``last_progress_ts = now`` on every beat without ever stamping
        either field, so neither ``max_lease_age`` nor ``max_quiet``
        could ever expire it -- a zombie heartbeat thread held the job
        forever.  Stamp acquisition inferred from ``lease_until_ts``
        (the last renewal was at most ``lease_seconds`` before it) and
        cap ``lease_until_ts`` at the resulting deadline.  Returns
        False for an implausible row (``lease_until_ts`` further out
        than any lease this store could have granted): fail closed,
        the caller expires it instead of granting a fresh age budget
        measured from first sight.
        """
        if "acquired_ts" in lease:
            return True  # present (even null/corrupt): deadline fences it
        until_ts = _timestamp(lease.get("lease_until_ts") or 0)
        if until_ts > now + self.max_lease_age:
            return False
        inferred = min(now, until_ts - self.lease_seconds) \
            if until_ts > 0 else now
        lease["acquired_ts"] = inferred
        lease.setdefault("acquired_at", utcnow(inferred))
        if "last_progress_ts" not in lease:
            lease["last_progress_ts"] = inferred
            lease.setdefault("last_progress_at", utcnow(inferred))
        deadline = inferred + self.max_lease_age
        lease["max_lease_age"] = self.max_lease_age
        lease["lease_deadline_ts"] = deadline
        lease["lease_deadline"] = utcnow(deadline)
        if until_ts > deadline:
            lease["lease_until_ts"] = deadline
            lease["lease_until"] = utcnow(deadline)
        return True

    def _expire_job(self, job, now, reason="lease_expired"):
        """Requeue (or fail) one leased job whose lease has ended."""
        lease = job.get("lease")
        if not isinstance(lease, dict):
            lease = {}
        job["lease"] = None
        job["last_error"] = "lease_expired"
        self._history(job, {"at": utcnow(now), "event": "lease_expired",
                            "reason": reason,
                            "node": lease.get("node"),
                            "worker_id": lease.get("worker_id")})
        attempts = _count(job.get("attempts"))
        if attempts >= _count(job.get("max_attempts"), self.max_attempts):
            job["state"] = "failed"
            job["finished_at"] = utcnow(now)
            job["result"] = {"outcome": "failed", "error": "lease_expired",
                             "finished_at": utcnow(now), "lease_seconds": None}
        else:
            job["state"] = "pending"

    def _expire(self, state, now):
        """Requeue (or fail) leases whose time ran out. Returns how many were reaped.

        A lease ends at ``lease_until_ts`` or at its ``max_lease_age``
        deadline, whichever comes first.  Quiet (no-progress) expiry is
        enforced at heartbeat time, not here: a progress-carrying
        heartbeat or a finish that arrives before ``lease_until_ts`` is
        proof of life and must not be pre-empted by a status/claim sweep.
        """
        reaped = 0
        for job in state["jobs"]:
            if job.get("state") != "leased":
                continue
            lease = job.get("lease")
            if not isinstance(lease, dict):
                lease = {}
                job["lease"] = lease
            if self._normalize_legacy(lease, now):
                deadline = self._lease_deadline(lease, now)
            else:
                deadline = float("-inf")  # implausible legacy row: reap
            until_ts = _timestamp(lease.get("lease_until_ts") or 0)
            if until_ts > now and (deadline is None or deadline > now):
                continue
            # lease_until_ts is clamped <= deadline, so "ran to the
            # deadline" is until_ts >= deadline (until_ts > now would
            # be unreachable once deadline <= now).
            reason = ("max_lease_age" if deadline is not None and deadline <= now
                      and until_ts >= deadline
                      else "lease_expired")
            self._expire_job(job, now, reason)
            reaped += 1
        return reaped

    @staticmethod
    def _history(job, event):
        events = job.setdefault("history", [])
        events.append(event)
        if len(events) > HISTORY_LIMIT:
            del events[:-HISTORY_LIMIT]

    @staticmethod
    def _find(state, job_id):
        for job in state["jobs"]:
            if job.get("id") == job_id:
                return job
        return None

    @staticmethod
    def _find_lease(state, lease_id):
        for job in state["jobs"]:
            lease = job.get("lease") or {}
            if lease.get("lease_id") == lease_id:
                return job
        return None

    @staticmethod
    def _view(job):
        """Public job fields for submit/claim answers (no answer text)."""
        lease = job.get("lease") or {}
        return {
            "id": job["id"], "kind": job.get("kind"), "model": job.get("model"),
            "state": job["state"], "attempts": job.get("attempts", 0),
            "max_attempts": job.get("max_attempts"), "created_at": job.get("created_at"),
            "lease_until": lease.get("lease_until"),
            "max_quiet": job.get("max_quiet"),
            "result": (job.get("result") or {}).get("outcome") if job.get("result") else None,
        }

    def _node_cap(self, node):
        per_node = self.caps.get("per_node") or {}
        return int(per_node.get(node, self.caps.get("default_per_node", DEFAULT_PER_NODE)))

    # ---------------------------------------------------------------- public
    def enqueue(self, prompt, *, job_id=None, kind="prompt", model=None,
                max_attempts=None, max_tokens=None, meta=None, max_quiet=None):
        """Add a job. A caller-supplied ``job_id`` must be one safe path
        component (1-128 chars: letters, digits, '.', '_', '-'; no path
        separators and no '..'), because workers use it as a record filename.
        """
        prompt = _text(prompt, "prompt", limit=MAX_PROMPT_BYTES)
        kind = _text(kind or "prompt", "kind", limit=64)
        if model is not None:
            model = _text(model, "model", limit=128)
        if job_id is not None:
            job_id = _job_id(job_id)
        if meta is not None and not isinstance(meta, dict):
            raise QueueError("bad_request", "meta must be an object")
        attempts = int(max_attempts) if max_attempts is not None else self.max_attempts
        if attempts < 1 or attempts > 20:
            raise QueueError("bad_request", "max_attempts must be 1..20")
        if max_tokens is not None:
            max_tokens = int(max_tokens)
            if max_tokens < 1 or max_tokens > 100000:
                raise QueueError("bad_request", "max_tokens must be 1..100000")
        if max_quiet is not None:
            # A job may declare a long quiet window for a legitimate long
            # build (or 0: progress required at every renewal).  It cannot
            # declare past max_lease_age; that cap is store-level only.
            max_quiet = _seconds(max_quiet, "max_quiet", allow_zero=True,
                                 maximum=MAX_MAX_QUIET)
        with self._transaction() as state:
            now = self._now(state)
            self._expire(state, now)
            if job_id:
                existing = self._find(state, job_id)
                if existing is not None:
                    return {"job": self._view(existing), "duplicate": True}
            job = {
                "id": job_id or "j-" + uuid.uuid4().hex[:12],
                "kind": kind, "prompt": prompt, "model": model,
                "max_tokens": max_tokens, "meta": meta or {},
                "state": "pending", "attempts": 0, "max_attempts": attempts,
                "max_quiet": max_quiet,
                "created_at": utcnow(now), "created_ts": now,
                "lease": None, "result": None, "history": [],
            }
            self._history(job, {"at": utcnow(now), "event": "enqueued"})
            state["jobs"].append(job)
            return {"job": self._view(job), "duplicate": False}

    def claim(self, node, worker_id, cap=1, accept_models=None):
        node = _text(node, "node", limit=64)
        worker_id = _text(worker_id, "worker_id", limit=96)
        try:
            cap = int(cap or 1)
        except (TypeError, ValueError):
            raise QueueError("bad_request", "cap must be an integer")
        cap = max(1, min(cap, 16))
        accept = None
        if accept_models is not None:
            if not isinstance(accept_models, (list, tuple)):
                raise QueueError("bad_request", "accept_models must be a list of model ids")
            accept = {str(item) for item in accept_models}
        allowed = self.caps.get("allowed_nodes")
        if allowed and node not in allowed:
            raise QueueError("unknown_node", "node %r is not in allowed_nodes" % node, 403)
        with self._transaction() as state:
            now = self._now(state)
            self._expire(state, now)
            active = [job for job in state["jobs"] if job.get("state") == "leased"]
            max_active = int(self.caps.get("max_active", DEFAULT_MAX_ACTIVE))
            if len(active) >= max_active:
                return {"job": None, "reason": "at_cap", "scope": "global",
                        "retry_after": 2.0}
            node_active = sum(1 for job in active
                              if (job.get("lease") or {}).get("node") == node)
            if node_active >= self._node_cap(node):
                return {"job": None, "reason": "at_cap", "scope": "node",
                        "retry_after": 2.0}
            worker_cap = min(cap, int(self.caps.get("per_worker", DEFAULT_PER_WORKER)))
            here = sum(1 for job in active
                       if (job.get("lease") or {}).get("node") == node
                       and (job.get("lease") or {}).get("worker_id") == worker_id)
            if here >= worker_cap:
                return {"job": None, "reason": "at_cap", "scope": "worker",
                        "retry_after": 2.0}
            pending = next((job for job in state["jobs"]
                            if job.get("state") == "pending"
                            and (accept is None or not job.get("model")
                                 or job.get("model") in accept)), None)
            if pending is None:
                any_pending = any(job.get("state") == "pending" for job in state["jobs"])
                return {"job": None,
                        "reason": "no_matching_job" if any_pending else "empty",
                        "retry_after": 2.0}
            lease_id = "l-" + uuid.uuid4().hex[:16]
            # The lease may never run past its max-age deadline, however
            # often it is renewed.
            deadline = now + self.max_lease_age
            until = min(now + self.lease_seconds, deadline)
            quiet = pending.get("max_quiet")
            try:
                quiet = self.max_quiet if quiet is None else _seconds(
                    quiet, "max_quiet", allow_zero=True, maximum=MAX_MAX_QUIET)
            except QueueError:  # corrupt stored value: store default
                quiet = self.max_quiet
            pending["state"] = "leased"
            pending["attempts"] = _count(pending.get("attempts")) + 1
            pending["lease"] = {
                "lease_id": lease_id, "node": node, "worker_id": worker_id,
                "acquired_at": utcnow(now), "acquired_ts": now,
                "lease_until": utcnow(until), "lease_until_ts": until, "heartbeats": 0,
                "max_lease_age": self.max_lease_age, "max_quiet": quiet,
                "lease_deadline": utcnow(deadline), "lease_deadline_ts": deadline,
                "last_progress_at": utcnow(now), "last_progress_ts": now,
                "progress": {"state": None, "output_bytes": 0, "step": 0},
            }
            self._history(pending, {"at": utcnow(now), "event": "claimed",
                                    "node": node, "worker_id": worker_id,
                                    "attempt": pending["attempts"]})
            payload = {
                "id": pending["id"], "kind": pending.get("kind"), "prompt": pending["prompt"],
                "model": pending.get("model"), "max_tokens": pending.get("max_tokens"),
                "meta": pending.get("meta") or {}, "attempts": pending["attempts"],
                "max_attempts": pending.get("max_attempts"),
                "lease_id": lease_id, "lease_until": utcnow(until),
                "lease_seconds": self.lease_seconds,
                "max_lease_age": self.max_lease_age, "max_quiet": quiet,
                "lease_deadline": utcnow(deadline),
            }
            counts = _counts(state)
            return {"job": payload, "queue": counts}

    def _active_lease(self, state, lease_id, now, action=""):
        """Return (job, lease) for a live lease, else expire it and raise 409.

        ``action`` is "" for heartbeat, " before finish" / " before abandon"
        so refusal messages keep their existing wording.
        """
        job = self._find_lease(state, lease_id)
        if job is None:
            raise QueueError("lease_lost", "unknown lease", 409)
        lease = job.get("lease") or {}
        if job.get("state") != "leased" or lease.get("lease_id") != lease_id:
            raise QueueError("lease_lost", "lease is not active", 409)
        if not self._normalize_legacy(lease, now):
            self._expire_job(job, now, "lease_expired")
            raise QueueError("lease_lost", "lease expired" + action, 409)
        deadline = self._lease_deadline(lease, now)
        until_ts = _timestamp(lease.get("lease_until_ts") or 0)
        # Only blame max age if the lease ran to its deadline (or, with
        # corrupt state breaking the clamp, is still nominally live
        # past it -- fail closed); one that died unrenewed earlier
        # is plain lease_expired.
        if deadline is not None and deadline <= now \
                and (until_ts >= deadline or until_ts > now):
            self._expire_job(job, now, "max_lease_age")
            raise QueueError(
                "lease_lost",
                "lease exceeded max_lease_age%s; it must be re-claimed" % action,
                409)
        if until_ts <= now:
            self._expire(state, now)
            raise QueueError("lease_lost", "lease expired" + action, 409)
        return job, lease

    def heartbeat(self, lease_id, progress=None, *, state=None,
                  output_bytes=None, step=None):
        """Renew a lease, gated on progress and capped by max lease age.

        Renewal succeeds only if the report shows progress since the last
        progress (state changed, ``output_bytes`` grew, or ``step`` grew)
        or the job is still within its ``max_quiet`` window since the last
        progress.  A progress-free renewal past ``max_quiet`` is refused
        with 409 and the lease expires immediately, so the job can be
        re-claimed at once; the same applies past ``max_lease_age``.
        """
        lease_id = _text(lease_id, "lease_id", limit=96)
        report = _progress(progress, state, output_bytes, step)
        with self._transaction() as state:
            now = self._now(state)
            job, lease = self._active_lease(state, lease_id, now)
            stored = lease.get("progress")
            if not isinstance(stored, dict):
                stored = {}
            beats = _stored_counter(lease.get("heartbeats"))
            stored_state = stored.get("state")
            last = {"state": stored_state
                    if isinstance(stored_state, str)
                    and len(stored_state) <= 64 else None,
                    "output_bytes": _stored_counter(
                        stored.get("output_bytes")),
                    "step": _stored_counter(stored.get("step"))}
            progressed = (
                ("state" in report and report["state"] != last["state"])
                or report.get("output_bytes", 0) > last["output_bytes"]
                or report.get("step", 0) > last["step"])
            if "last_progress_ts" in lease:
                # Present but corrupt: fail closed (quiet long expired);
                # a genuine progress report above still renews.
                last_progress_ts = _timestamp(lease.get("last_progress_ts"))
            elif "acquired_ts" in lease:
                # Lease written before progress tracking: its quiet
                # window runs from acquisition.
                last_progress_ts = _timestamp(lease.get("acquired_ts"))
            else:
                last_progress_ts = now  # legacy lease, no timestamps
            quiet = lease.get("max_quiet")
            if last_progress_ts > now:
                # Progress timestamp in the future: quiet would not
                # fire until that far out.  Corrupt: fail closed like
                # any other corrupt last_progress_ts (genuine progress
                # in this report still renews, above).
                last_progress_ts = 0.0
            if quiet is None:
                quiet = job.get("max_quiet")
            try:
                quiet = self.max_quiet if quiet is None else _seconds(
                    quiet, "max_quiet", allow_zero=True, maximum=MAX_MAX_QUIET)
            except QueueError:  # corrupt stored value: store default
                quiet = self.max_quiet
            if progressed:
                if "state" in report:
                    last["state"] = report["state"]
                last["output_bytes"] = max(last["output_bytes"],
                                           report.get("output_bytes", 0))
                last["step"] = max(last["step"], report.get("step", 0))
                lease["progress"] = last
                lease["last_progress_ts"] = now
                lease["last_progress_at"] = utcnow(now)
            elif quiet == 0 or now - last_progress_ts > quiet:
                self._expire_job(job, now, "no_progress")
                raise QueueError(
                    "lease_lost",
                    "lease lost: no progress within max_quiet (%gs)" % quiet,
                    409)
            lease["progress"] = last  # persist the sanitised counters
            deadline = self._lease_deadline(lease, now)
            deadline_text = lease.get("lease_deadline")
            until = now + self.lease_seconds
            if deadline is not None:
                until = min(until, deadline)
                # Persist/return the computed (clamped) deadline, not a
                # stale stored one: an inflated stored max_lease_age or
                # deadline field must not be reported back or left on
                # disk to mislead the next reader.
                try:
                    stored_age = _seconds(
                        lease.get("max_lease_age", self.max_lease_age),
                        "max_lease_age", maximum=MAX_MAX_LEASE_AGE)
                except QueueError:
                    stored_age = self.max_lease_age
                lease["max_lease_age"] = min(stored_age, self.max_lease_age)
                lease["lease_deadline_ts"] = deadline
                try:
                    deadline_text = utcnow(deadline)
                except (OverflowError, OSError, ValueError):
                    deadline_text = None
                lease["lease_deadline"] = deadline_text
            lease["lease_until_ts"] = until
            lease["lease_until"] = utcnow(until)
            lease["heartbeats"] = beats + 1
            return {"ok": True, "lease_until": lease["lease_until"],
                    "lease_seconds": self.lease_seconds,
                    "heartbeats": lease["heartbeats"],
                    "progress": lease["progress"],
                    "last_progress_at": lease.get("last_progress_at"),
                    "max_quiet": quiet,
                    "lease_deadline": deadline_text}

    def finish(self, lease_id, outcome="done", answer=None, model=None, provider=None,
               tokens_in=0, tokens_out=0, duration_s=0, error=None, meta=None):
        lease_id = _text(lease_id, "lease_id", limit=96)
        outcome = _text(outcome, "outcome", limit=16)
        if outcome not in OUTCOMES:
            raise QueueError("bad_request", "outcome must be one of %s" % (OUTCOMES,))
        answer = answer if answer is None else str(answer)
        if answer and len(answer) > MAX_ANSWER_BYTES:
            answer = answer[:MAX_ANSWER_BYTES] + "\n[truncated by remote queue]"
        try:
            # Validate before mutating the job: int("x") raised inside
            # the result dict after state="done"/lease=None were set,
            # and the finally-save persisted a done job with no result
            # (answer lost, never reclaimed).
            if any(isinstance(v, (bool, list, dict)) for v in
                   (tokens_in, tokens_out, duration_s)):
                raise ValueError("not an integer")
            tokens_in = int(tokens_in or 0)
            tokens_out = int(tokens_out or 0)
            duration_s = int(duration_s or 0)
        except (TypeError, ValueError, OverflowError):
            raise QueueError(
                "bad_request",
                "tokens_in/tokens_out/duration_s must be integers") from None
        with self._transaction() as state:
            now = self._now(state)
            job, lease = self._active_lease(state, lease_id, now,
                                            " before finish")
            job["state"] = "done" if outcome == "done" else "failed"
            job["lease"] = None
            job["finished_at"] = utcnow(now)
            job["result"] = {
                "outcome": outcome, "answer": answer or "",
                "model": model, "provider": provider,
                "tokens_in": tokens_in, "tokens_out": tokens_out,
                "duration_s": duration_s,
                "error": error, "meta": meta or {},
                "node": lease.get("node"), "worker_id": lease.get("worker_id"),
                "attempt": job.get("attempts"), "lease_id": lease_id,
                "finished_at": utcnow(now),
            }
            self._history(job, {"at": utcnow(now), "event": "finished",
                                "node": lease.get("node"), "outcome": outcome,
                                "lease_id": lease_id})
            return {"ok": True, "id": job["id"], "state": job["state"]}

    def abandon(self, lease_id, reason="abandoned"):
        lease_id = _text(lease_id, "lease_id", limit=96)
        reason = _text(reason, "reason", limit=512, allow_empty=True)
        with self._transaction() as state:
            now = self._now(state)
            job, lease = self._active_lease(state, lease_id, now,
                                            " before abandon")
            job["lease"] = None
            job["last_error"] = reason or "abandoned"
            attempts = _count(job.get("attempts"))
            requeued = attempts < _count(job.get("max_attempts"),
                                         self.max_attempts)
            if requeued:
                job["state"] = "pending"
            else:
                job["state"] = "failed"
                job["finished_at"] = utcnow(now)
                job["result"] = {"outcome": "failed", "error": reason or "abandoned",
                                 "finished_at": utcnow(now),
                                 "node": lease.get("node"), "worker_id": lease.get("worker_id"),
                                 "attempt": attempts, "lease_id": lease_id}
            self._history(job, {"at": utcnow(now), "event": "abandoned",
                                "node": lease.get("node"), "reason": reason,
                                "requeued": requeued})
            return {"ok": True, "id": job["id"], "requeued": requeued,
                    "state": job["state"]}

    def status(self):
        with self._transaction() as state:
            now = self._now(state)
            self._expire(state, now)
            active = [job for job in state["jobs"] if job.get("state") == "leased"]
            jobs = []
            for job in state["jobs"]:
                lease = job.get("lease") or {}
                result = job.get("result") or {}
                jobs.append({
                    "id": job["id"], "kind": job.get("kind"), "state": job["state"],
                    "attempts": job.get("attempts", 0), "model": job.get("model"),
                    "created_at": job.get("created_at"),
                    "finished_at": job.get("finished_at"),
                    "lease_node": lease.get("node"), "lease_until": lease.get("lease_until"),
                    "outcome": result.get("outcome"), "result_model": result.get("model"),
                    "provider": result.get("provider"),
                    "tokens_in": result.get("tokens_in"),
                    "tokens_out": result.get("tokens_out"),
                    "duration_s": result.get("duration_s"),
                    "last_error": job.get("last_error"),
                })
            return {
                "ok": True, "now": utcnow(now), "counts": _counts(state),
                "active": [{"job_id": job["id"],
                            "node": (job.get("lease") or {}).get("node"),
                            "worker_id": (job.get("lease") or {}).get("worker_id"),
                            "lease_until": (job.get("lease") or {}).get("lease_until"),
                            "attempt": job.get("attempts")} for job in active],
                "caps": {"max_active": int(self.caps.get("max_active", DEFAULT_MAX_ACTIVE)),
                         "per_node": dict(self.caps.get("per_node") or {}),
                         "default_per_node": self._node_cap("__default__"),
                         "per_worker": int(self.caps.get("per_worker", DEFAULT_PER_WORKER))},
                "lease_seconds": self.lease_seconds, "max_attempts": self.max_attempts,
                "max_lease_age": self.max_lease_age, "max_quiet": self.max_quiet,
                "jobs": jobs,
            }

    def job(self, job_id):
        job_id = _text(job_id, "id", limit=128)
        with self._transaction() as state:
            self._expire(state, self._now(state))
            job = self._find(state, job_id)
            if job is None:
                raise QueueError("not_found", "no job with id %r" % job_id, 404)
            return {"ok": True, "job": job}


def _counts(state):
    counts = {name: 0 for name in JOB_STATES}
    for job in state["jobs"]:
        if job.get("state") in counts:
            counts[job["state"]] += 1
    counts["total"] = len(state["jobs"])
    return counts


# ------------------------------------------------------------------ HTTP layer
def handle_store_request(store, method, path, body=None):
    """Dispatch a /queue/... request to a QueueStore. Returns (status, payload).

    Shared by the standalone server and any existing HTTP front door (the
    standby gateway imports it and calls this for ``/queue/*``).
    """
    split = urllib.parse.urlsplit(path or "/")
    sub = split.path
    if sub == PREFIX:
        sub = "/"
    elif sub.startswith(PREFIX + "/"):
        sub = sub[len(PREFIX):]
    if not sub.startswith("/"):
        sub = "/" + sub
    query = urllib.parse.parse_qs(split.query)
    try:
        if method == "GET":
            if sub == "/status":
                return 200, store.status()
            if sub == "/job":
                job_id = (query.get("id") or [""])[0]
                return 200, store.job(job_id)
            raise QueueError("not_found", "GET %s not allowed" % sub, 404)
        if method != "POST":
            raise QueueError("method_not_allowed", "method %s not allowed" % method, 405)
        if not isinstance(body, dict):
            raise QueueError("bad_request", "body must be a JSON object")
        if sub == "/enqueue":
            result = store.enqueue(
                body.get("prompt"), job_id=body.get("id"), kind=body.get("kind", "prompt"),
                model=body.get("model"), max_attempts=body.get("max_attempts"),
                max_tokens=body.get("max_tokens"), meta=body.get("meta"),
                max_quiet=body.get("max_quiet"))
            return 201, {"ok": True, **result}
        if sub == "/claim":
            return 200, store.claim(body.get("node"), body.get("worker_id"),
                                    cap=body.get("cap", 1),
                                    accept_models=body.get("accept_models"))
        if sub == "/heartbeat":
            return 200, store.heartbeat(
                body.get("lease_id"), progress=body.get("progress"),
                state=body.get("state"), output_bytes=body.get("output_bytes"),
                step=body.get("step"))
        if sub == "/finish":
            return 200, store.finish(
                body.get("lease_id"), outcome=body.get("outcome", "done"),
                answer=body.get("answer"), model=body.get("model"),
                provider=body.get("provider"), tokens_in=body.get("tokens_in", 0),
                tokens_out=body.get("tokens_out", 0), duration_s=body.get("duration_s", 0),
                error=body.get("error"), meta=body.get("meta"))
        if sub == "/abandon":
            return 200, store.abandon(body.get("lease_id"), body.get("reason", "abandoned"))
        raise QueueError("not_found", "POST %s not allowed" % sub, 404)
    except QueueError as exc:
        return exc.http_status, {"ok": False, "error": exc.code, "message": exc.message}
    except Exception as exc:  # noqa: BLE001 - answer JSON 500, never drop the connection
        return 500, {"ok": False, "error": "internal_error",
                     "message": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


class _StandaloneHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "megacook-remote-queue/1"

    def log_message(self, format, *args):  # noqa: A002 - stdlib parameter name
        pass

    def _send(self, code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _handle(self, method):
        token = self.server.token or ""
        if token:
            auth = self.headers.get("Authorization", "")
            supplied = auth[7:].strip() if auth.startswith("Bearer ") else ""
            if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
                return self._send(401, {"ok": False, "error": "unauthorized",
                                        "message": "bad queue token"})
        body = None
        if method == "POST":
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                return self._send(400, {"ok": False, "error": "bad_request",
                                        "message": "bad Content-Length"})
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self._send(400, {"ok": False, "error": "bad_request",
                                        "message": "body is not JSON"})
        code, payload = handle_store_request(self.server.store, method, self.path, body)
        return self._send(code, payload)

    def do_GET(self):
        return self._handle("GET")

    def do_POST(self):
        return self._handle("POST")


class QueueHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, store, token=""):
        host = str(address[0] or "").strip().lower()
        if host not in LOOPBACK_HOSTS and not (token or "").strip():
            raise ValueError(
                "refusing non-loopback queue listener without a bearer token")
        self.store = store
        self.token = token or ""
        super().__init__(address, _StandaloneHandler)


# --------------------------------------------------------------------- client
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib copies the Authorization header to the
    redirect target, so following one would hand the queue/LLM bearer token
    (and, on a re-POST, the prompt) to whatever host the 30x names.
    Returning None makes urllib raise HTTPError for the 30x instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validate_http_url(url, field):
    """Return (url, parsed) for a usable http(s) base URL, else ValueError.

    The default urllib opener also speaks file:/ftp:/data:, so without this
    a mistyped or planted base URL reads local files as queue replies.
    Userinfo is refused (it would be echoed in errors/logs and is never
    needed: auth is the bearer token), as are query/fragment (paths are
    appended to the base).  The URL itself is never echoed in the error.
    Plain http to a non-loopback host stays allowed: the standalone queue
    is a multi-rig service with no TLS of its own, and the operator chose
    that URL explicitly.
    """
    if not isinstance(url, str) or not url or url != url.strip() \
            or any(ord(c) <= 32 or ord(c) == 127 for c in url) or "\\" in url:
        raise ValueError("%s must be an http(s) URL" % field)
    url = url.rstrip("/")
    try:
        parsed = urllib.parse.urlsplit(url)
        parsed.port  # raises ValueError for a bad/out-of-range port
    except ValueError:
        raise ValueError("%s must be an http(s) URL" % field) from None
    if parsed.scheme not in ("http", "https") or not parsed.hostname \
            or parsed.username is not None or parsed.password is not None \
            or parsed.query or parsed.fragment:
        raise ValueError(
            "%s must be an http(s) URL with a host and no credentials, "
            "query or fragment" % field)
    return url, parsed


def _validate_token(token, field):
    """Bearer tokens go in a header verbatim: whitespace/control/non-ASCII
    would be header injection, and http.client's rejection echoes the token
    into its error message.  Refuse early, without echoing it."""
    token = token or ""
    if not isinstance(token, str) \
            or any(not 33 <= ord(c) <= 126 for c in token):
        raise ValueError(
            "%s must be printable ASCII without whitespace" % field)
    return token


def _declared_length(resp):
    """The single Content-Length a reply declares, or None if it declares
    none.  Raises ValueError on duplicate/conflicting/non-numeric values.
    Needed because resp.read(n) silently returns a short body when the
    peer closes early, so a Content-Length lie must be checked by hand."""
    headers = getattr(resp, "headers", None)
    values = headers.get_all("Content-Length") if headers is not None else None
    if not values:
        return None
    cleaned = {str(v).strip() for v in values}
    if len(cleaned) != 1:
        raise ValueError("conflicting Content-Length headers")
    value = cleaned.pop()
    if not value.isdigit():
        raise ValueError("invalid Content-Length header")
    return int(value)


def _validate_seconds(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(
            "%s must be a finite number of seconds between 0 and %g"
            % (field, maximum))
    return float(value)


class QueueClientError(RuntimeError):
    def __init__(self, status, message, payload=None):
        super().__init__(message)
        self.status = status
        self.payload = payload or {}


class QueueClient:
    """Talks to the shared queue over HTTP (/queue/* below the given base URL)."""

    def __init__(self, base_url, token="", timeout=15.0):
        self.base_url, _ = _validate_http_url(base_url, "queue url")
        self.token = _validate_token(token, "queue token")
        self.timeout = _validate_seconds(timeout, "queue timeout", 3600)
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect())

    def request(self, method, path, body=None, timeout=None):
        if timeout is not None:
            timeout = _validate_seconds(timeout, "queue timeout", 3600)
        if not isinstance(path, str) or not path.startswith("/") \
                or any(ord(c) <= 32 or ord(c) == 127 for c in path) \
                or "\\" in path:
            raise ValueError("queue request path must be a plain /path")
        url = self.base_url + PREFIX + path
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(
                    req, timeout=self.timeout if timeout is None else timeout) as resp:
                declared = _declared_length(resp)
                if declared is not None and declared > MAX_RESPONSE_BYTES:
                    raise QueueClientError(0, "queue response too large")
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
                if declared is not None and len(raw) != declared:
                    raise QueueClientError(0, "queue response truncated")
        except urllib.error.HTTPError as exc:
            # Includes refused redirects: the target is never contacted and
            # the token never leaves for it.  Error bodies are capped too,
            # and only a short message is ever surfaced.
            try:
                raw = exc.read(MAX_ERROR_BYTES + 1)
            except (OSError, http.client.HTTPException):
                raw = b""
            payload = {}
            if len(raw) <= MAX_ERROR_BYTES:
                try:
                    parsed = json.loads(raw or b"{}")
                except (ValueError, RecursionError):
                    parsed = {"message": raw[:200].decode("utf-8", "replace")}
                if isinstance(parsed, dict):
                    payload = parsed
            message = payload.get("message") or payload.get("error") \
                or "HTTP %d" % exc.code
            if not isinstance(message, str):
                message = "HTTP %d" % exc.code
            payload = {k: (v[:500] if isinstance(v, str) else v)
                       for k, v in payload.items()}
            raise QueueClientError(exc.code, message[:500], payload) from None
        except (urllib.error.URLError, OSError, ValueError,
                http.client.HTTPException) as exc:
            # Truncated/Content-Length-lying bodies and garbage status lines
            # surface as http.client errors, not OSError: fail closed as a
            # queue error instead of crashing the caller raw.
            raise QueueClientError(
                0, "queue unreachable: %s" % str(exc)[:500]) from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise QueueClientError(0, "queue response too large")
        try:
            data = json.loads(raw or b"{}")
        except (ValueError, RecursionError):
            raise QueueClientError(0, "queue response is not valid JSON") from None
        if not isinstance(data, dict):
            raise QueueClientError(0, "queue response is not a JSON object")
        return data

    def status(self):
        return self.request("GET", "/status")

    def job(self, job_id):
        return self.request("GET", "/job?id=" + urllib.parse.quote(str(job_id), safe=""))

    def enqueue(self, prompt, idempotency_key=None, **fields):
        # A stable idempotency key (task-derived) becomes the job id: the
        # store deduplicates on it, so a retried enqueue returns the existing
        # job instead of dispatching the prompt twice. Without a key/id each
        # call is a new job, by design (identical prompts may be intentional).
        if idempotency_key is not None:
            if fields.get("id") not in (None, idempotency_key):
                raise ValueError("id and idempotency_key disagree")
            fields["id"] = idempotency_key
        return self.request("POST", "/enqueue", {"prompt": prompt, **fields})

    def claim(self, node, worker_id, cap=1, accept_models=None):
        body = {"node": node, "worker_id": worker_id, "cap": int(cap)}
        if accept_models is not None:
            body["accept_models"] = list(accept_models)
        return self.request("POST", "/claim", body)

    def heartbeat(self, lease_id, progress=None, *, state=None,
                  output_bytes=None, step=None):
        # Explicit flat fields: a misspelled kwarg (steps=2) is a
        # TypeError here, not a silently dropped progress report.
        body = {"lease_id": lease_id}
        if progress is not None:
            body["progress"] = progress
        for key, value in (("state", state), ("output_bytes", output_bytes),
                           ("step", step)):
            if value is not None:
                body[key] = value
        return self.request("POST", "/heartbeat", body)

    def finish(self, lease_id, **fields):
        return self.request("POST", "/finish", {"lease_id": lease_id, **fields})

    def abandon(self, lease_id, reason="abandoned"):
        return self.request("POST", "/abandon", {"lease_id": lease_id, "reason": reason})


# --------------------------------------------------------------------- worker
class LlmWallClockTimeout(QueueError):
    """The entire LLM request + response read exceeded the wall-clock budget."""

    def __init__(self, seconds):
        super().__init__(
            "llm_timeout",
            "llm call exceeded %.2fs wall-clock timeout" % seconds,
            http_status=504)
        self.seconds = float(seconds)


class RemoteQueueWorker:
    """Claims jobs from the shared queue and runs each with one LLM call.

    The job prompt is sent to an OpenAI-compatible ``/chat/completions``
    endpoint (the rig's megacook router, the standby gateway, ...).  The
    answer, the reported model and token usage go back to the queue as the
    finish payload.  A daemon thread heartbeats the lease while the call is
    in flight; if the lease is lost the worker does not report a result.
    """

    def __init__(self, client, *, node, worker_id, llm_url, llm_token="", model="auto",
                 cap=1, accept_models=None, llm_timeout=180.0, poll_seconds=2.0,
                 out_dir=None, log=None, allow_remote_llm=False):
        self.client = client
        self.node = node
        self.worker_id = worker_id
        self.llm_url, parsed = _validate_http_url(llm_url, "llm_url")
        # Job prompts are untrusted text: do not send them off-box unless the
        # operator explicitly opted in (--allow-remote-llm).
        if not allow_remote_llm and parsed.hostname.lower() not in LOOPBACK_HOSTS:
            raise ValueError(
                "llm_url is not loopback; posting prompt text off-box needs "
                "explicit operator approval (pass --allow-remote-llm)")
        self.allow_remote_llm = bool(allow_remote_llm)
        self.llm_token = _validate_token(llm_token, "llm token")
        self.model = model or "auto"
        self.cap = max(1, int(cap))
        self.accept_models = list(accept_models) if accept_models else None
        self.llm_timeout = _validate_seconds(llm_timeout, "llm_timeout", 86400)
        self.poll_seconds = _validate_seconds(poll_seconds, "poll_seconds", 3600)
        self.out_dir = out_dir
        self.log = log
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect())

    def _say(self, event, **fields):
        if self.log:
            record = {"at": utcnow(), "event": event, **fields}
            self.log(json.dumps(record))

    @staticmethod
    def _deadline_opener(sockets):
        """Build a no-proxy opener that publishes each live connection socket.

        urllib's ``timeout`` is a per-socket idle timeout, not a wall-clock
        deadline.  Recording the live socket lets ``_chat`` cap every read to
        the *remaining* budget and interrupt a stalled header/body read when
        the deadline expires.
        """
        def connection_class(base):
            class _DeadlineConnection(base):
                def getresponse(self):
                    resp = super().getresponse()
                    if self.sock is not None and self.sock not in sockets:
                        sockets.append(self.sock)
                    return resp
            return _DeadlineConnection

        http_conn = connection_class(http.client.HTTPConnection)
        https_conn = connection_class(http.client.HTTPSConnection)

        class _HTTPHandler(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(http_conn, req)

        class _HTTPSHandler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(https_conn, req)

        return urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect(),
            _HTTPHandler(), _HTTPSHandler())

    def _chat(self, job):
        model = job.get("model") or self.model
        body = {"model": model, "messages": [{"role": "user", "content": job["prompt"]}]}
        if job.get("max_tokens"):
            body["max_tokens"] = int(job["max_tokens"])
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.llm_token:
            headers["Authorization"] = "Bearer " + self.llm_token
        req = urllib.request.Request(
            self.llm_url + "/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers=headers, method="POST")

        deadline = time.monotonic() + self.llm_timeout
        sockets = []
        opener = self._deadline_opener(sockets)
        expired = threading.Event()

        def _expire():
            expired.set()
            for sock in list(sockets):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def _timeout():
            return LlmWallClockTimeout(self.llm_timeout)

        def _remaining():
            if expired.is_set() or time.monotonic() >= deadline:
                raise _timeout()
            return deadline - time.monotonic()

        def _read_bounded(resp):
            # Bounded in bytes as well as time: a fast endpoint must not be
            # able to OOM the worker inside the deadline.
            declared = _declared_length(resp)
            if declared is not None and declared > MAX_RESPONSE_BYTES:
                raise RuntimeError("llm response too large")
            chunks = []
            total = 0
            while True:
                left = _remaining()
                for sock in list(sockets):
                    try:
                        sock.settimeout(left)
                    except OSError:
                        pass
                # read1 performs at most one underlying socket read, so the
                # deadline is re-checked even on a trickling response.
                chunk = resp.read1(65536)
                if not chunk:
                    # A shutdown socket can surface as clean EOF before the
                    # declared body length; if the wall-clock budget has
                    # expired, report the deadline (not a short-body error).
                    if expired.is_set() or time.monotonic() >= deadline:
                        raise _timeout()
                    if declared is not None and total != declared:
                        raise RuntimeError("llm response truncated")
                    return b"".join(chunks)
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise RuntimeError("llm response too large")
                chunks.append(chunk)

        timer = threading.Timer(self.llm_timeout, _expire)
        timer.daemon = True
        timer.start()
        try:
            with opener.open(req, timeout=self.llm_timeout) as resp:
                data = json.loads(_read_bounded(resp) or b"{}")
        except urllib.error.HTTPError as exc:
            # Includes refused redirects.  Only a short prefix of the error
            # body is read/surfaced, never the whole (unbounded) body.
            try:
                raw = exc.read(4096)[:300].decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                raw = ""
            raise RuntimeError("llm HTTP %d: %s" % (exc.code, raw)) from None
        except (LlmWallClockTimeout, RuntimeError):
            raise
        except (urllib.error.URLError, OSError, ValueError, RecursionError,
                http.client.HTTPException) as exc:
            if expired.is_set() or time.monotonic() >= deadline:
                raise _timeout() from exc
            raise RuntimeError(
                "llm call failed: %s" % str(exc)[:500]) from None
        finally:
            timer.cancel()
        if not isinstance(data, dict):
            raise RuntimeError("llm response has no choices[0].message.content")
        try:
            answer = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(
                "llm response has no choices[0].message.content") from None
        if not isinstance(answer, str):
            answer = json.dumps(answer)
        usage = data.get("usage") or {}
        if not isinstance(usage, dict):
            raise RuntimeError("llm response usage is not an object")

        def _count(value):
            if value is None:
                return 0
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0 <= value < 2 ** 63:
                raise RuntimeError("llm response usage count is invalid")
            return int(value)

        reported_model = data.get("model")
        if not isinstance(reported_model, str) or not reported_model:
            reported_model = model
        provider = data.get("provider")
        if not isinstance(provider, str) or not provider:
            provider = reported_model.split("/", 1)[0] \
                if "/" in reported_model else "unknown"
        return {"answer": answer, "model": reported_model, "provider": provider,
                "tokens_in": _count(usage.get("prompt_tokens")),
                "tokens_out": _count(usage.get("completion_tokens"))}

    def _heartbeat_loop(self, lease_id, interval, stop, state):
        while not stop.wait(interval):
            try:
                # No progress report: this worker has no honest progress
                # signal during its one blocking LLM call, and claiming
                # state="running" would reset the quiet clock at the
                # first renewal even for a hung job.  The max_quiet
                # window runs from claim; run_once refuses jobs whose
                # max_quiet/max_lease_age cannot cover llm_timeout, so
                # this loop
                # only beats inside a window that covers the call.
                self.client.heartbeat(lease_id)
                state["beats"] = state.get("beats", 0) + 1
            except Exception as exc:  # noqa: BLE001 - any beat failure = lost
                # Catching only QueueClientError let any other error kill
                # this thread silently with hb_state clean: the worker
                # kept running a job whose lease then expired and was
                # re-claimed (duplicate execution).
                state["lost"] = True
                if isinstance(exc, QueueClientError):
                    state["error"] = "heartbeat: %s" % exc
                else:
                    state["error"] = "heartbeat: %s: %s" % (
                        type(exc).__name__, str(exc)[:300])
                self._say("lease_lost", lease_id=lease_id,
                          error=state["error"])
                return

    def _join_heartbeat(self, hb_thread):
        """Wait for the heartbeat thread to settle; True if it did.

        The old ``join(timeout=2.0)`` raced the queue client's 15s
        timeout: ``run_once`` could check ``lost`` and call ``finish()``
        while a beat was still in flight and about to learn the lease
        was lost/reclaimed.  Wait out the client's own timeout plus a
        grace period instead.  A beat still in flight after that is
        stuck (the socket timeout is per-read, so a dripping response
        can outlive it); the caller must then fail closed and discard
        rather than finish, without hanging the worker forever.
        """
        raw_timeout = getattr(self.client, "timeout", 15.0)
        try:
            timeout = float(raw_timeout)
        except (TypeError, ValueError, OverflowError):
            timeout = 15.0
        if (isinstance(raw_timeout, bool) or not math.isfinite(timeout)
                or timeout <= 0):
            timeout = 15.0
        hb_thread.join(timeout=min(timeout, 3600.0) + 5.0)
        return not hb_thread.is_alive()

    def _write_record(self, record):
        if not self.out_dir:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        out_root = os.path.realpath(self.out_dir)
        job_id = str(record["job_id"])
        if not JOB_ID_RE.fullmatch(job_id) or ".." in job_id:
            raise ValueError("refusing to write record with unsafe job id %r" % job_id)
        name = "%s.json" % job_id
        resolved = os.path.realpath(os.path.join(out_root, name))
        if os.path.dirname(resolved) != out_root:
            raise ValueError("refusing to write record outside out_dir: %r" % resolved)
        # Records hold prompt/answer text: write atomically via a 0600 temp file
        # in out_dir so the final file is 0600 and never world-readable. All
        # operations are anchored to an open directory fd so swapping a path
        # component cannot redirect the write.
        tmp_name = ".%s.json.tmp.%d.%s" % (job_id, os.getpid(), uuid.uuid4().hex[:8])
        dir_fd = _open_dir_anchored(out_root)
        try:
            fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600,
                         dir_fd=dir_fd)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    os.fchmod(handle.fileno(), 0o600)
                    json.dump(record, handle, indent=1)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            except BaseException:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
                raise
            try:
                # Best-effort durability for the rename; records are outputs.
                os.fsync(dir_fd)
            except OSError:
                pass
        finally:
            os.close(dir_fd)

    def _record_write(self, record):
        """Write the local record; a write failure must never kill the worker."""
        try:
            self._write_record(record)
        except Exception as exc:  # noqa: BLE001 - keep the worker loop alive
            self._say("record_failed", job_id=record.get("job_id"),
                      error="%s: %s" % (type(exc).__name__, str(exc)[:200]))

    def _incompatible_lease(self, job):
        """Why this worker must not run ``job``, or None if it may.

        The worker reports no progress during its one blocking LLM call,
        so a lease whose max_quiet (or max_lease_age) cannot cover a
        worst-case call (llm_timeout) would expire mid-call, requeue,
        and repeat the paid call up to max_attempts.  Refuse before the
        LLM instead; such jobs need a progress-reporting worker.  A
        claim response without these fields (older server, no progress
        gate) is accepted; a corrupt value fails closed.
        """
        for field in ("max_quiet", "max_lease_age"):
            if field not in job or job[field] is None:
                continue
            value = job[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return ("%s in claim response is not a number of seconds; "
                        "refusing to run without a known lease budget"
                        % field)
            try:
                value = float(value)
            except OverflowError:
                return ("%s in claim response is out of range; refusing "
                        "to run without a known lease budget" % field)
            if not math.isfinite(value) or value < 0:
                return ("%s in claim response is not a valid duration; "
                        "refusing to run without a known lease budget"
                        % field)
            if value <= self.llm_timeout:
                return ("%s (%gs) does not cover llm_timeout (%gs) and "
                        "this worker cannot report progress; job needs a "
                        "progress-reporting worker"
                        % (field, value, self.llm_timeout))
        return None

    def run_once(self):
        """Claim and run at most one job. Returns a record (claimed=False if none)."""
        claim = self.client.claim(self.node, self.worker_id, cap=self.cap,
                                  accept_models=self.accept_models)
        job = claim.get("job")
        if not job:
            return {"claimed": False, "reason": claim.get("reason", "empty"),
                    "scope": claim.get("scope")}
        lease_id = job["lease_id"]
        raw_lease_seconds = job.get("lease_seconds")
        try:
            lease_seconds = float(raw_lease_seconds)
        except (TypeError, ValueError, OverflowError):
            lease_seconds = DEFAULT_LEASE_SECONDS
        if isinstance(raw_lease_seconds, bool) \
                or not math.isfinite(lease_seconds) or lease_seconds <= 0:
            lease_seconds = DEFAULT_LEASE_SECONDS
        lease_seconds = min(lease_seconds, MAX_MAX_LEASE_AGE)
        started = time.time()
        record = {"claimed": True, "job_id": job["id"], "node": self.node,
                  "worker_id": self.worker_id, "lease_id": lease_id,
                  "attempt": job.get("attempts"), "started_at": utcnow(started),
                  "outcome": "failed"}
        incompatible = self._incompatible_lease(job)
        if incompatible is not None:
            # Never invoke the LLM: abandon so the job can be claimed by
            # a progress-reporting worker (attempts still bound retries).
            record["outcome"] = "incompatible_lease"
            record["error"] = incompatible
            record["end_at"] = utcnow()
            record["heartbeat_beats"] = 0
            self._say("incompatible_lease", job_id=job["id"],
                      lease_id=lease_id, error=incompatible)
            try:
                self.client.abandon(lease_id,
                                    reason="worker: " + incompatible[:300])
            except QueueClientError as exc:
                record["error"] += " | abandon: %s" % exc
            self._record_write(record)
            return record
        stop = threading.Event()
        hb_state = {"beats": 0, "lost": False}
        hb_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(lease_id, max(1.0, lease_seconds / 3.0), stop, hb_state), daemon=True)
        hb_thread.start()
        self._say("claimed", job_id=job["id"], lease_id=lease_id)
        try:
            result = self._chat(job)
            duration = max(1, int(round(time.time() - started)))
            stop.set()
            settled = self._join_heartbeat(hb_thread)
            record.update(result)
            record["duration_s"] = duration
            record["end_at"] = utcnow()
            record["heartbeat_beats"] = hb_state["beats"]
            if hb_state["lost"] or not settled:
                # Never finish while a beat is in flight or after one
                # failed: the lease may already be reclaimed.
                record["outcome"] = "lease_lost"
                record["error"] = hb_state.get("error") or (
                    "heartbeat: still in flight after client timeout; "
                    "discarding result")
                self._say("discarded", job_id=job["id"], reason="lease_lost")
                self._record_write(record)
                return record
            try:
                self.client.finish(lease_id, outcome="done", answer=result["answer"],
                                   model=result["model"], provider=result["provider"],
                                   tokens_in=result["tokens_in"],
                                   tokens_out=result["tokens_out"], duration_s=duration)
            except QueueClientError as exc:
                record["outcome"] = "lease_lost" if exc.status == 409 else "finish_failed"
                record["error"] = "finish: %s" % exc
                self._say("finish_failed", job_id=job["id"], error=str(exc))
                self._record_write(record)
                return record
            record["outcome"] = "done"
            self._say("finished", job_id=job["id"], duration_s=duration,
                      tokens_in=result["tokens_in"], tokens_out=result["tokens_out"])
            self._record_write(record)
            return record
        except Exception as exc:  # noqa: BLE001 - the worker must not die on one bad job
            stop.set()
            # Settle the heartbeat before abandoning so a late beat
            # cannot race the abandon; if it never settles, abandon
            # anyway -- server-side lease fencing rejects the late beat.
            self._join_heartbeat(hb_thread)
            duration = max(1, int(round(time.time() - started)))
            record["duration_s"] = duration
            record["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
            self._say("failed", job_id=job["id"], error=record["error"])
            try:
                self.client.abandon(lease_id, reason="worker: " + record["error"][:300])
            except QueueClientError as qexc:
                record["error"] += " | abandon: %s" % qexc
            self._record_write(record)
            return record

    def run(self, *, once=False, drain=False, max_jobs=None):
        """Claim until: one attempt (once), the queue is empty (drain) or max_jobs."""
        records = []
        finished = 0
        while True:
            record = self.run_once()
            records.append(record)
            if record.get("claimed"):
                finished += 1
                if once or (max_jobs and finished >= max_jobs):
                    break
                continue
            if once or drain or (max_jobs and finished >= max_jobs):
                break
            time.sleep(self.poll_seconds)
        return records


# ------------------------------------------------------------------------ CLI
def _read_token(token_file=None, token=None):
    if token:
        return token
    if token_file:
        with open(token_file, "r", encoding="utf-8") as handle:
            return handle.read().strip()
    return os.environ.get("MEGACOOK_QUEUE_TOKEN", "")


def _cmd_serve(args):
    if not args.enable_listener:
        sys.stderr.write(
            "remote-queue serve: the HTTP listener is OFF by default; it needs the "
            "explicit approval of the operator (Zenith) before it may be exposed.\n"
            "Re-run with --enable-listener only after that approval is given.\n")
        return 2
    caps = {}
    if args.max_active:
        caps["max_active"] = args.max_active
    per_node = {}
    for item in args.per_node or []:
        if "=" not in item:
            raise SystemExit("--per-node wants NODE=COUNT, got %r" % item)
        node, _, count = item.partition("=")
        per_node[node] = int(count)
    if per_node:
        caps["per_node"] = per_node
    if args.default_per_node:
        caps["default_per_node"] = args.default_per_node
    if args.per_worker:
        caps["per_worker"] = args.per_worker
    if args.allowed_node:
        caps["allowed_nodes"] = list(args.allowed_node)
    store = QueueStore(args.state, caps=caps, lease_seconds=args.lease_seconds,
                       max_attempts=args.max_attempts,
                       max_lease_age=args.max_lease_age, max_quiet=args.max_quiet)
    bearer = _read_token(args.token_file, args.token)
    host = (args.host or "").strip()
    if host.lower() not in LOOPBACK_HOSTS and not bearer.strip():
        sys.stderr.write(
            "remote-queue serve: refusing non-loopback host %r without auth\n" % host)
        return 2
    server = QueueHTTPServer((host, args.port), store, bearer)
    sys.stderr.write("megacook remote queue on %s:%d; state=%s; caps=%s\n" % (
        args.host, args.port, args.state, json.dumps(store.caps, sort_keys=True)))
    sys.stderr.flush()
    server.serve_forever()
    return 0


def _cmd_submit(args):
    client = QueueClient(args.url, _read_token(args.token_file, args.token))
    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as handle:
            prompt = handle.read()
    if not prompt:
        raise SystemExit("submit needs a prompt or --prompt-file")
    fields = {}
    for key in ("id", "kind", "model", "max_attempts", "max_tokens", "max_quiet",
                "idempotency_key"):
        value = getattr(args, key, None)
        if value is not None:
            fields[key] = value
    answer = client.enqueue(prompt, **fields)
    if args.json:
        print(json.dumps(answer, indent=2))
    else:
        print(answer["job"]["id"])
    return 0


def _cmd_status(args):
    client = QueueClient(args.url, _read_token(args.token_file, args.token))
    data = client.status()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    counts = data["counts"]
    print("queue %s pending=%d leased=%d done=%d failed=%d total=%d" % (
        data["now"], counts["pending"], counts["leased"], counts["done"],
        counts["failed"], counts["total"]))
    caps = data["caps"]
    print("caps global=%s per_node=%s per_worker=%s lease=%ss attempts=%s" % (
        caps["max_active"], caps["per_node"], caps["per_worker"],
        data["lease_seconds"], data["max_attempts"]))
    for job in data["jobs"]:
        if job["state"] in ("pending", "leased"):
            print("  %s %-8s attempts=%s lease_node=%s lease_until=%s last_error=%s" % (
                job["id"], job["state"], job["attempts"], job["lease_node"],
                job["lease_until"], job["last_error"]))
    return 0


def _cmd_job(args):
    client = QueueClient(args.url, _read_token(args.token_file, args.token))
    print(json.dumps(client.job(args.id), indent=2))
    return 0


def _cmd_work(args):
    client = QueueClient(args.url, _read_token(args.token_file, args.token))
    llm_token = _read_token(args.llm_token_file, args.llm_token)
    worker = RemoteQueueWorker(
        client, node=args.node, worker_id=args.worker_id or (args.node + "-1"),
        llm_url=args.llm_url, llm_token=llm_token, model=args.model, cap=args.cap,
        accept_models=args.accept_model or None,
        llm_timeout=args.llm_timeout, poll_seconds=args.poll_seconds,
        out_dir=args.out_dir, log=lambda line: sys.stderr.write(line + "\n"),
        allow_remote_llm=args.allow_remote_llm)
    records = worker.run(once=args.once, drain=args.drain, max_jobs=args.max_jobs)
    if args.json:
        print(json.dumps(records, indent=2))
    else:
        for record in records:
            if record.get("claimed"):
                print("%s outcome=%s duration=%ss tokens=%s/%s" % (
                    record["job_id"], record.get("outcome"), record.get("duration_s"),
                    record.get("tokens_in"), record.get("tokens_out")))
            else:
                print("no job (%s)" % record.get("reason"))
    return 0 if all(r.get("outcome") in (None, "done") for r in records) else 1



# ------------------------------------------------------------------ offline local view
MAX_LOCAL_STATE_BYTES = 16 * 1024 * 1024
_LOCAL_FIELDS = ("id", "kind", "model", "state", "attempts", "max_attempts",
                 "created_at", "finished_at", "last_error")

def _clean_field(value, limit=256):
    if value is None or isinstance(value, (int, float, bool)):
        return value
    text = "".join(c if 32 <= ord(c) != 127 else "?" for c in str(value))
    return text[:limit]

def _read_local_state(path):
    """Parse a queue state file read-only; never creates, locks or mutates it.

    Missing file = empty queue. A symlinked/non-regular/oversized file is
    refused (the state holds prompt/answer text), corrupt JSON raises.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return {"jobs": []}
    try:
        import stat as _stat
        info = os.fstat(fd)
        if not _stat.S_ISREG(info.st_mode):
            raise QueueError("bad_state", "queue state is not a regular file")
        if info.st_size > MAX_LOCAL_STATE_BYTES:
            raise QueueError("bad_state", "queue state file too large")
        raw = os.read(fd, MAX_LOCAL_STATE_BYTES + 1)
    finally:
        os.close(fd)
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise QueueError("bad_state", "queue state is not valid JSON") from exc
    if not isinstance(state, dict) or not isinstance(state.get("jobs"), list):
        raise QueueError("bad_state", "not a queue state file")
    return state

def _lease_ts(lease):
    try:
        return float(lease.get("lease_until_ts") or 0)
    except (TypeError, ValueError, OverflowError):
        return 0.0  # planted non-numeric ts: treat lease as expired

def _local_view(job, now):
    lease = job.get("lease") if isinstance(job.get("lease"), dict) else {}
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    view = {k: _clean_field(job.get(k)) for k in _LOCAL_FIELDS}
    view.update({
        "lease_node": _clean_field(lease.get("node")),
        "lease_worker": _clean_field(lease.get("worker_id")),
        "lease_until": _clean_field(lease.get("lease_until")),
        "lease_expired": bool(job.get("state") == "leased" and lease
                              and _lease_ts(lease) <= now),
        "outcome": _clean_field(result.get("outcome")),
        "tokens_in": result.get("tokens_in"), "tokens_out": result.get("tokens_out"),
    })
    return view

def local_jobs(path, *, state=None, limit=50, now=None):
    """Offline list of jobs in a state file: no server, token or mutation.

    Prompt/answer text is never included. Corrupt rows are skipped and
    counted, never presented as jobs.
    """
    if state is not None and state not in JOB_STATES:
        raise QueueError("bad_request", "state must be one of %s" % (JOB_STATES,))
    limit = max(1, min(int(limit), 500))
    now = time.time() if now is None else float(now)
    rows, corrupt, counts = [], 0, {name: 0 for name in JOB_STATES}
    for job in _read_local_state(path)["jobs"]:
        if not isinstance(job, dict) or not isinstance(job.get("id"), str) \
                or job.get("state") not in JOB_STATES:
            corrupt += 1
            continue
        counts[job["state"]] += 1
        if state is None or job["state"] == state:
            rows.append(_local_view(job, now))
    counts["total"] = sum(counts.values())
    return {"counts": counts, "corrupt_rows": corrupt,
            "jobs": rows[-limit:], "shown": min(len(rows), limit),
            "matched": len(rows)}

def local_job(path, job_id, *, include_text=False, now=None):
    """Offline show of one job; prompt/answer only with include_text=True."""
    now = time.time() if now is None else float(now)
    for job in _read_local_state(path)["jobs"]:
        if isinstance(job, dict) and job.get("id") == job_id \
                and job.get("state") in JOB_STATES:
            view = _local_view(job, now)
            if include_text:
                view["prompt"] = _clean_field(job.get("prompt"), MAX_PROMPT_BYTES)
                result = job.get("result") if isinstance(job.get("result"), dict) else {}
                view["answer"] = _clean_field(result.get("answer"), MAX_ANSWER_BYTES)
            history = job.get("history") if isinstance(job.get("history"), list) else []
            view["history_events"] = len(history)
            return view
    raise QueueError("not_found", "no job with id %r" % (job_id,), 404)

def _cmd_list(args):
    data = local_jobs(args.state, state=args.state_filter, limit=args.limit)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        c = data["counts"]
        print("pending=%d leased=%d done=%d failed=%d total=%d corrupt=%d"
              % (c["pending"], c["leased"], c["done"], c["failed"], c["total"],
                 data["corrupt_rows"]))
        for job in data["jobs"]:
            print("  %s %-8s attempts=%s lease_node=%s%s last_error=%s" % (
                job["id"], job["state"], job["attempts"], job["lease_node"],
                " EXPIRED" if job["lease_expired"] else "", job["last_error"]))
    return 0

def _cmd_show(args):
    data = local_job(args.state, args.id, include_text=args.full)
    print(json.dumps(data, indent=2))
    return 0

def build_parser():
    parser = argparse.ArgumentParser(
        prog="megacook remote-queue",
        description="Shared lease-based megacook job queue (claim/lease, heartbeat, caps)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_conn(p, url_required=True):
        p.add_argument("--url", required=url_required, help="queue base URL, e.g. http://127.0.0.1:8789")
        p.add_argument("--token-file", help="file holding the queue bearer token")
        p.add_argument("--token", help="queue bearer token (prefer --token-file)")

    serve = sub.add_parser("serve", help="run the shared queue HTTP service")
    serve.add_argument("--state", required=True, help="queue state JSON file")
    serve.add_argument("--enable-listener", action="store_true",
                       help="required opt-in: the HTTP listener is off by default "
                            "until the operator explicitly approves exposing it")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8789)
    serve.add_argument("--token-file")
    serve.add_argument("--token")
    serve.add_argument("--lease-seconds", type=float)
    serve.add_argument("--max-lease-age", type=float,
                       help="hard cap in seconds on total lease age before "
                            "re-claim (default %g)" % DEFAULT_MAX_LEASE_AGE)
    serve.add_argument("--max-quiet", type=float,
                       help="default progress-free heartbeat window in "
                            "seconds (default %g; jobs may declare longer "
                            "at submit time)" % DEFAULT_MAX_QUIET)
    serve.add_argument("--max-attempts", type=int)
    serve.add_argument("--max-active", type=int, help="global active lease cap")
    serve.add_argument("--per-node", action="append", metavar="NODE=COUNT")
    serve.add_argument("--default-per-node", type=int)
    serve.add_argument("--per-worker", type=int)
    serve.add_argument("--allowed-node", action="append", metavar="NODE")
    serve.set_defaults(func=_cmd_serve)

    submit = sub.add_parser("submit", help="add one job to the shared queue")
    add_conn(submit)
    submit.add_argument("prompt", nargs="?", default="")
    submit.add_argument("--prompt-file")
    submit.add_argument("--id", help="job id (1-128 chars: letters, digits, '.', "
                                     "'_', '-'; no path separators or '..')")
    submit.add_argument("--idempotency-key", dest="idempotency_key",
                        help="stable task-derived key; a retried submit with the "
                             "same key returns the existing job instead of a duplicate")
    submit.add_argument("--kind", default="prompt")
    submit.add_argument("--model")
    submit.add_argument("--max-attempts", type=int)
    submit.add_argument("--max-tokens", type=int)
    submit.add_argument("--max-quiet", type=float,
                        help="declare a progress-free window in seconds for "
                             "a legitimate long build (0 = progress "
                             "required at every heartbeat)")
    submit.add_argument("--json", action="store_true")
    submit.set_defaults(func=_cmd_submit)

    status = sub.add_parser("status", help="queue counts, active leases and jobs")
    add_conn(status)
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=_cmd_status)

    job = sub.add_parser("job", help="show one full job record (incl. answer)")
    add_conn(job)
    job.add_argument("id")
    job.set_defaults(func=_cmd_job)

    lst = sub.add_parser("list", help="offline list jobs in a state file (no server)")
    lst.add_argument("--state", required=True, help="queue state JSON file")
    lst.add_argument("--state-filter", dest="state_filter", choices=JOB_STATES)
    lst.add_argument("--limit", type=int, default=50)
    lst.add_argument("--json", action="store_true")
    lst.set_defaults(func=_cmd_list)
    show = sub.add_parser("show", help="offline show one job from a state file")
    show.add_argument("--state", required=True, help="queue state JSON file")
    show.add_argument("id")
    show.add_argument("--full", action="store_true",
                      help="include prompt/answer text (private)")
    show.set_defaults(func=_cmd_show)
    work = sub.add_parser("work", help="claim jobs from the queue and run them")
    add_conn(work)
    work.add_argument("--node", required=True, help="this rig's queue node id")
    work.add_argument("--worker-id", help="worker instance id (default NODE-1)")
    work.add_argument("--llm-url", required=True, help="OpenAI-compatible base URL (loopback by default)")
    work.add_argument("--allow-remote-llm", action="store_true",
                      help="allow posting prompt text to a non-loopback --llm-url "
                           "(needs explicit operator approval)")
    work.add_argument("--llm-token-file")
    work.add_argument("--llm-token")
    work.add_argument("--model", default="auto")
    work.add_argument("--accept-model", action="append", metavar="MODEL",
                      help="only claim jobs whose model hint is empty or in this list (repeatable)")
    work.add_argument("--cap", type=int, default=1, help="max concurrent jobs this worker wants")
    work.add_argument("--llm-timeout", type=float, default=180.0,
                      help="total wall-clock budget in seconds for the whole LLM "
                           "request and response read (default: 180.0)")
    work.add_argument("--poll-seconds", type=float, default=2.0)
    work.add_argument("--out-dir", help="write <job_id>.json records here")
    work.add_argument("--once", action="store_true", help="one claim attempt then exit")
    work.add_argument("--drain", action="store_true", help="exit when the queue is empty")
    work.add_argument("--max-jobs", type=int)
    work.add_argument("--json", action="store_true")
    work.set_defaults(func=_cmd_work)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except QueueClientError as exc:
        if exc.status:
            print("remote-queue: HTTP %d: %s" % (exc.status, exc), file=sys.stderr)
        else:
            print("remote-queue: %s" % exc, file=sys.stderr)
        if exc.payload:
            print(json.dumps(exc.payload), file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print("remote-queue: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
