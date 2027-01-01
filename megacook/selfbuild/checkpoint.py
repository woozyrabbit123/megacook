"""Durable checkpoint store for the self-build service.

The checkpoint is the source of truth for a job.  A job is one plain request
being turned into a branch and (when configured) a draft pull request.  Every
stage transition is written atomically to ``<state>/jobs/<id>.json``
*before* the next stage starts, so a service killed mid-build (reboot, crash,
systemd stop) resumes at that stage instead of repeating finished work or
opening a second pull request.

Layout::

    <state>/
        jobs/<id>.json          the checkpoint (atomic replace, fsynced)
        jobs/<id>.pr.md         the pull-request body that was/will be opened
        jobs/<id>.diff          the diff handed to the security gate
        worktrees/<id>/         the git worktree the worker edits
        inbox/*.request         requests waiting for the service
        active/<id>.request     the request of a job in progress
        done/<id>.request       requests whose job finished
        parked/<id>.request     requests whose job stopped and needs a human
        service.lock            flock guarding against two services

Nothing here touches the network, a model or git: it is plain JSON files.

Fail-closed rules: job ids match a strict safe pattern (no separators or
dots, so an id can never traverse out of ``jobs/``); ``save`` validates
stage/status/field types and serialises with ``allow_nan=False`` before
touching disk; reads are bounded, regular-file, no-follow and strict JSON
(duplicate keys and NaN/Infinity constants refused); ``create`` refuses
an existing id whose request differs (a hash collision is loud, never
adoption of another job). The minted id length is unchanged so existing
checkpoints keep resuming; the collision check is what makes the short
id safe.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path

from ..private_fs import atomic_write_text

# Stages a job moves through, in order.  A resumed job continues from the stage
# it was last saved in.
STAGES = ("queued", "prepared", "built", "gated", "committed", "pushed", "done")

# Statuses that mean "no further work will happen on this job".
TERMINAL_STATUSES = ("done", "parked", "failed", "dry-run")

MAX_EVENTS = 400

# Every status a checkpoint may carry: "active" plus the terminal set.
STATUSES = ("active",) + TERMINAL_STATUSES

# Minted ids are "sb-" + 10 hex chars; the accepted pattern is a safe
# superset so legacy/hand-named checkpoints stay loadable, while
# separators, dots, NUL and overlong ids (traversal) are impossible.
JOB_ID_RE = re.compile(r"sb-[A-Za-z0-9_-]{1,64}\Z")

MAX_CHECKPOINT_BYTES = 8 * 1024 * 1024
MAX_JOBS = 10000


class CheckpointError(RuntimeError):
    """The checkpoint is missing, unreadable or in a state we cannot use."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalise_request(request: str) -> str:
    text = " ".join(str(request or "").split()).strip()
    if not text:
        raise CheckpointError("request is empty")
    return text


def job_id_for(request: str) -> str:
    """Stable job id for a request: the same request text is the same job."""
    norm = normalise_request(request)
    return "sb-" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:10]


def job_title(request: str, limit: int = 68) -> str:
    """One-line PR title from the request."""
    first = normalise_request(request).split(". ")[0].strip().rstrip(".")
    if len(first) > limit:
        first = first[: limit - 1].rstrip() + "…"
    return first or "self-build change"


def _serialise(job: dict) -> str:
    """Strict JSON for a checkpoint, or CheckpointError before any write."""
    try:
        text = json.dumps(job, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError, RecursionError) as e:
        raise CheckpointError(f"checkpoint is not strict JSON: {e}") from e
    if len(text.encode("utf-8")) > MAX_CHECKPOINT_BYTES:
        raise CheckpointError("checkpoint is too large to save")
    return text


def _atomic_write(path: Path, data: dict) -> None:
    """Write JSON so a crash leaves either the old file or the new one."""
    atomic_write_text(path, _serialise(data))


def _check_job_id(job_id) -> str:
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        raise CheckpointError(f"invalid job id {job_id!r}")
    return job_id


def _validate_job(job, *, strict=True) -> dict:
    """Shape every persisted/loaded checkpoint must have; fail closed.

    ``strict=False`` is the listing level used by ``all()``: id/stage/status
    and the types of fields that are present, tolerating minimal legacy
    checkpoints (no request, odd created_at) in listings while ``load``
    and ``save`` still refuse them.
    """
    if not isinstance(job, dict):
        raise CheckpointError("checkpoint is not a job object")
    _check_job_id(job.get("id"))
    if job.get("stage") not in STAGES:
        raise CheckpointError(f"checkpoint has unknown stage {job.get('stage')!r}")
    if job.get("status") not in STATUSES:
        raise CheckpointError(f"checkpoint has unknown status {job.get('status')!r}")
    request = job.get("request")
    if strict and (not isinstance(request, str) or not request.strip()):
        raise CheckpointError("checkpoint request is missing or empty")
    if request is not None and not isinstance(request, str):
        raise CheckpointError("checkpoint request is not a string")
    for field in ("rounds", "max_rounds"):
        value = job.get(field)
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, int) or value < 0):
            raise CheckpointError(f"checkpoint {field} is not a non-negative integer")
    events = job.get("events", [])
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        raise CheckpointError("checkpoint events are not a list of objects")
    if "pushed" in job and not isinstance(job["pushed"], bool):
        raise CheckpointError("checkpoint pushed is not a boolean")
    if strict:
        for field in ("title", "branch", "repo", "base", "base_branch", "worktree",
                      "base_commit", "commit", "pr_url", "parked_reason",
                      "request_file", "created_at", "updated_at", "last_signature"):
            value = job.get(field)
            if value is not None and not isinstance(value, str):
                raise CheckpointError(f"checkpoint {field} is not a string")
    return job


def _check_keys(node, depth=0) -> None:
    """All dict keys must be strings (json.dumps would coerce int keys,
    changing the checkpoint's meaning on reload); depth is bounded."""
    if depth > 100:
        raise CheckpointError("checkpoint is nested too deep")
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                raise CheckpointError("checkpoint has a non-string key")
            _check_keys(value, depth + 1)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _check_keys(value, depth + 1)


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


def _read_checkpoint(path: Path) -> dict:
    """Bounded, regular-file, no-follow, strict-JSON read."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as e:
        raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise CheckpointError(f"cannot read checkpoint {path}: not a private regular file")
        if info.st_size > MAX_CHECKPOINT_BYTES:
            raise CheckpointError(f"cannot read checkpoint {path}: too large")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_CHECKPOINT_BYTES:
                raise CheckpointError(f"cannot read checkpoint {path}: too large")
            chunks.append(chunk)
    except CheckpointError:
        raise
    except OSError as e:
        raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
    finally:
        os.close(fd)
    try:
        data = json.loads(b"".join(chunks).decode("utf-8"),
                          object_pairs_hook=_strict_object,
                          parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError, RecursionError) as e:
        raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
    return data


def new_job(request: str, *, repo=None, base=None, base_branch=None, branch=None,
            now=None) -> dict:
    """A fresh checkpoint for one request."""
    text = normalise_request(request)
    jid = job_id_for(text)
    ts = now or utc_now()
    return {
        "id": jid,
        "title": job_title(text),
        "request": text,
        "status": "active",
        "stage": "queued",
        "created_at": ts,
        "updated_at": ts,
        "repo": str(repo) if repo else None,
        "base": base,
        "base_branch": base_branch,
        "branch": branch or f"selfbuild/{jid}",
        "worktree": None,
        "base_commit": None,
        "rounds": 0,
        "max_rounds": None,
        "attempts": [],
        "last_signature": None,
        "changed_files": [],
        "tests": {},
        "gates": {},
        "commit": None,
        "pushed": False,
        "pr_url": None,
        "parked_reason": None,
        "result": None,
        "request_file": None,
        "events": [],
    }


class JobStore:
    """Checkpoint files on disk under ``<root>/jobs``."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        self.jobs_dir = self.root / "jobs"
        # The root is operator-chosen (a symlink there is their call), but
        # a symlinked jobs/ inside it would redirect every checkpoint.
        if self.jobs_dir.is_symlink():
            raise CheckpointError(f"jobs directory {self.jobs_dir} is a symlink")
        self.jobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.jobs_dir.is_dir() or self.jobs_dir.is_symlink():
            raise CheckpointError(f"jobs directory {self.jobs_dir} is not a directory")

    # -- paths -----------------------------------------------------------
    def path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{_check_job_id(job_id)}.json"

    def work_root(self) -> Path:
        return self.root / "worktrees"

    # -- read ------------------------------------------------------------
    def load(self, job_id: str) -> dict | None:
        path = self.path(job_id)
        if not os.path.lexists(path):
            return None
        data = _read_checkpoint(path)
        if not isinstance(data, dict) or data.get("id") != job_id:
            raise CheckpointError(f"checkpoint {path} is not a job for {job_id}")
        return _validate_job(data)

    def require(self, job_id: str) -> dict:
        job = self.load(job_id)
        if job is None:
            raise CheckpointError(f"no checkpoint for job {job_id}")
        return job

    def all(self) -> list[dict]:
        """Every readable job, oldest first; skips corrupt JSON and non-job files.

        A job is a dict passing the same validation ``load`` requires
        (safe id matching its filename, known stage/status, strict JSON,
        regular no-follow file), so stray, planted or corrupt files in
        ``jobs/`` cannot crash the sort or leak into listings.
        """
        paths = sorted(self.jobs_dir.glob("*.json"))
        if len(paths) > MAX_JOBS:
            raise CheckpointError(f"too many checkpoints in {self.jobs_dir}")
        jobs = []
        for path in paths:
            if not JOB_ID_RE.match(path.stem):
                continue
            try:
                data = _validate_job(_read_checkpoint(path), strict=False)
            except CheckpointError:
                continue
            if data["id"] == path.stem:
                jobs.append(data)
        jobs.sort(key=lambda j: (str(j.get("created_at") or ""), j.get("id") or ""))
        return jobs

    def find_by_request(self, request: str) -> dict | None:
        return self.load(job_id_for(request))

    # -- write -----------------------------------------------------------
    def save(self, job: dict, *, now=None) -> dict:
        _validate_job(job)
        _check_keys(job)
        events = job.get("events")
        if isinstance(events, list) and len(events) > MAX_EVENTS:
            job["events"] = events[-MAX_EVENTS:]
        job["updated_at"] = now or utc_now()
        # Serialise (strict, bounded) before touching disk: a poisoned job
        # leaves the previous checkpoint byte-identical.
        atomic_write_text(self.path(job["id"]), _serialise(job))
        return job

    def create(self, request: str, *, repo=None, base=None, base_branch=None,
               branch=None, now=None) -> dict:
        """Create and save a new job, or return the existing one for this request."""
        jid = job_id_for(request)
        existing = self.load(jid)
        if existing is not None:
            if normalise_request(existing["request"]) != normalise_request(request):
                raise CheckpointError(
                    f"job id {jid} already belongs to a different request; "
                    "refusing to adopt it")
            return existing
        job = new_job(request, repo=repo, base=base, base_branch=base_branch,
                      branch=branch, now=now)
        return self.save(job, now=now)

    def update(self, job: dict, **fields) -> dict:
        if "id" in fields and fields["id"] != job.get("id"):
            raise CheckpointError("a checkpoint id cannot be changed")
        job.update(fields)
        return self.save(job)

    def event(self, job: dict, kind: str, **data) -> dict:
        """Append an event to the checkpoint and persist immediately."""
        if not isinstance(kind, str) or not kind.strip() or len(kind) > 128:
            raise CheckpointError(f"invalid event kind {kind!r}")
        if "ts" in data or "kind" in data:
            raise CheckpointError("event data cannot forge ts/kind")
        events = job.get("events", [])
        if not isinstance(events, list):
            raise CheckpointError("checkpoint events are not a list")
        row = {"ts": utc_now(), "kind": kind}
        row.update(data)
        events.append(row)
        job["events"] = events
        try:
            return self.save(job)
        except CheckpointError:
            events.pop()  # a refused event is not left queued for the next save
            raise

    def active(self) -> list[dict]:
        return [j for j in self.all() if j.get("status") == "active"]
