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
"""
from __future__ import annotations

import hashlib
import json
import math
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

# Bounds for report(): rows returned per list, and directory entries scanned
# before the inventory declares itself truncated instead of walking (and
# parsing) an unbounded jobs/ directory.
MAX_REPORT_LIMIT = 1000
MAX_REPORT_SCAN = 10_000

# Why a checkpoint file could not be inventoried.  Reasons are a fixed enum,
# never exception text: a corrupt file's contents (duplicate key names, an
# invented stage, request text) must not ride out through the report.
REPORT_UNREADABLE_REASONS = ("corrupt", "oversized", "not_regular_file", "vanished")

_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

# A checkpoint is a small JSON record (400 events at most, no diff -- that
# lives in a sibling file).  Anything larger is not something this store
# wrote, so reads and writes are capped instead of loading unbounded input
# into memory or persisting a file the next load would refuse.
MAX_CHECKPOINT_BYTES = 4 * 1024 * 1024

STATUSES = ("active",) + TERMINAL_STATUSES

# Real ids are "sb-" + 10 hex chars (job_id_for).  The shape accepted here
# is a little wider so legacy/hand-written sb-* checkpoints keep loading,
# but it is always one safe path component: no separators, dots, NUL or
# leading punctuation can escape jobs/.
_JOB_ID_RE = re.compile(r"sb-[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

# Bounds for the JSON walk on both load and save, so deeply nested or
# node-flooded values fail closed instead of exhausting the stack/memory.
_MAX_JSON_DEPTH = 100
_MAX_JSON_NODES = 200_000


class CheckpointError(RuntimeError):
    """The checkpoint is missing, unreadable or in a state we cannot use."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_timestamp(value):
    """A strict ``utc_now()`` timestamp as an aware datetime, else None.

    Anything else (free text, offsets, fractional seconds) is refused rather
    than echoed: report() only ever emits timestamps in this exact shape, so
    a planted string in created_at/updated_at cannot leak through it.
    """
    if not isinstance(value, str) or not _TIMESTAMP_RE.fullmatch(value):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc)
    except ValueError:
        return None


def _report_now(now):
    """The report's clock: None, a strict timestamp, or an aware datetime."""
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        if now.tzinfo is None:
            raise CheckpointError("report now must be timezone-aware")
        return now.astimezone(timezone.utc)
    parsed = _parse_timestamp(now)
    if parsed is None:
        raise CheckpointError("report now is not a UTC timestamp")
    return parsed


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


def _validate_job_id(job_id) -> str:
    if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
        raise CheckpointError(f"invalid job id {job_id!r}")
    return job_id


def _validate_json_value(root) -> None:
    """Refuse anything that would not round-trip through strict JSON.

    Iterative (no recursion limit to blow), cycle-aware, and bounded in
    depth and node count.  Non-string dict keys, tuples, sets, bytes,
    non-finite floats and arbitrary objects are all refused rather than
    silently coerced by json.dumps into a different checkpoint.
    """
    stack = [(root, 0, False)]
    on_path = set()
    nodes = 0
    while stack:
        value, depth, exiting = stack.pop()
        if exiting:
            on_path.discard(id(value))
            continue
        nodes += 1
        if nodes > _MAX_JSON_NODES:
            raise CheckpointError("checkpoint has too many JSON values")
        if depth > _MAX_JSON_DEPTH:
            raise CheckpointError("checkpoint JSON is nested too deeply")
        if value is None or isinstance(value, (str, bool, int)):
            continue
        if isinstance(value, float):
            if not math.isfinite(value):
                raise CheckpointError("checkpoint contains a non-finite number")
            continue
        if isinstance(value, dict):
            if id(value) in on_path:
                raise CheckpointError("checkpoint contains a circular reference")
            for key in value:
                if not isinstance(key, str):
                    raise CheckpointError("checkpoint contains a non-string key")
            on_path.add(id(value))
            stack.append((value, depth, True))
            stack.extend((v, depth + 1, False) for v in value.values())
            continue
        if isinstance(value, list):
            if id(value) in on_path:
                raise CheckpointError("checkpoint contains a circular reference")
            on_path.add(id(value))
            stack.append((value, depth, True))
            stack.extend((v, depth + 1, False) for v in value)
            continue
        raise CheckpointError(
            f"checkpoint value of type {type(value).__name__} is not JSON")


def _validate_job_shape(job) -> str:
    """The shape load() requires, checked before save() persists anything."""
    if not isinstance(job, dict):
        raise CheckpointError("checkpoint job is not an object")
    job_id = _validate_job_id(job.get("id"))
    if job.get("stage") not in STAGES:
        raise CheckpointError(f"checkpoint has unknown stage {job.get('stage')!r}")
    if "status" in job and job["status"] not in STATUSES:
        raise CheckpointError(f"checkpoint has unknown status {job['status']!r}")
    if "events" in job:
        events = job["events"]
        if not isinstance(events, list) or not all(
                isinstance(row, dict) for row in events):
            raise CheckpointError("checkpoint events is not a list of objects")
    return job_id


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r} in checkpoint")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant {name} in checkpoint")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text} in checkpoint")
    return value


def _atomic_write(path: Path, data: dict) -> None:
    """Write JSON so a crash leaves either the old file or the new one.

    Serialisation is strict and size-capped before anything touches disk,
    so a refused save leaves the previous checkpoint byte-identical.
    """
    try:
        text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError, RecursionError) as e:
        raise CheckpointError(f"checkpoint is not serialisable JSON: {e}") from e
    if len(text.encode("utf-8")) > MAX_CHECKPOINT_BYTES:
        raise CheckpointError(
            f"checkpoint exceeds the {MAX_CHECKPOINT_BYTES}-byte cap")
    atomic_write_text(path, text)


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
        self._ensure_jobs_dir()

    def _ensure_jobs_dir(self) -> None:
        """Create jobs/ if needed; refuse a planted link or non-directory.

        mkdir(exist_ok=True) alone would happily follow a symlink planted
        at jobs/ and read/write checkpoints through its target.
        """
        try:
            info = os.lstat(self.jobs_dir)
        except FileNotFoundError:
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            info = os.lstat(self.jobs_dir)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise CheckpointError(f"{self.jobs_dir} is not a real directory")

    def _check_jobs_dir(self) -> None:
        try:
            info = os.lstat(self.jobs_dir)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise CheckpointError(f"{self.jobs_dir} is not a real directory")

    # -- paths -----------------------------------------------------------
    def path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{_validate_job_id(job_id)}.json"

    def work_root(self) -> Path:
        return self.root / "worktrees"

    # -- read ------------------------------------------------------------
    def _read_checkpoint(self, path, dir_fd=None):
        """Parse one checkpoint file without trusting what is planted there.

        O_NOFOLLOW refuses symlinks, O_NONBLOCK keeps a planted FIFO from
        blocking the service, fstat requires a private regular file within
        the size cap, the read itself is bounded, and the JSON is strict:
        duplicate keys, NaN/Infinity (including overflow like 1e999) and
        pathologically nested values are refused, not coerced or crashed on.
        """
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
        except FileNotFoundError:
            raise
        except OSError as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise CheckpointError(
                    f"cannot read checkpoint {path}: not a private regular file")
            if info.st_size > MAX_CHECKPOINT_BYTES:
                raise CheckpointError(
                    f"cannot read checkpoint {path}: exceeds the "
                    f"{MAX_CHECKPOINT_BYTES}-byte cap")
            chunks, total = [], 0
            while total <= MAX_CHECKPOINT_BYTES:
                chunk = os.read(fd, min(65536, MAX_CHECKPOINT_BYTES + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > MAX_CHECKPOINT_BYTES:
                raise CheckpointError(
                    f"cannot read checkpoint {path}: exceeds the "
                    f"{MAX_CHECKPOINT_BYTES}-byte cap")
            raw = b"".join(chunks)
        except CheckpointError:
            raise
        except OSError as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
        finally:
            os.close(fd)
        try:
            data = json.loads(raw.decode("utf-8"),
                              object_pairs_hook=_strict_object,
                              parse_constant=_reject_constant,
                              parse_float=_finite_float)
            _validate_json_value(data)
        except CheckpointError as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
        return data

    def _validated(self, data, job_id: str, path: Path) -> dict:
        if not isinstance(data, dict) or data.get("id") != job_id:
            raise CheckpointError(f"checkpoint {path} is not a job for {job_id}")
        if data.get("stage") not in STAGES:
            raise CheckpointError(
                f"checkpoint {path} has unknown stage {data.get('stage')!r}")
        if "status" in data and data["status"] not in STATUSES:
            raise CheckpointError(
                f"checkpoint {path} has unknown status {data['status']!r}")
        if "events" in data:
            events = data["events"]
            if not isinstance(events, list) or not all(
                    isinstance(row, dict) for row in events):
                raise CheckpointError(
                    f"checkpoint {path} events is not a list of objects")
        return data

    def load(self, job_id: str) -> dict | None:
        path = self.path(job_id)
        self._check_jobs_dir()
        try:
            data = self._read_checkpoint(path)
        except FileNotFoundError:
            return None
        return self._validated(data, job_id, path)

    def require(self, job_id: str) -> dict:
        job = self.load(job_id)
        if job is None:
            raise CheckpointError(f"no checkpoint for job {job_id}")
        return job

    def all(self) -> list[dict]:
        """Every readable job, oldest first; skips anything untrustworthy.

        Planted links/FIFOs, oversized or strict-JSON-violating files, and
        dicts whose id/stage/status/events shape load() would reject are
        skipped rather than crashing or hanging the listing.
        """
        self._check_jobs_dir()
        jobs = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            if not _JOB_ID_RE.fullmatch(path.stem):
                continue
            try:
                data = self._read_checkpoint(path)
                jobs.append(self._validated(data, path.stem, path))
            except (CheckpointError, FileNotFoundError):
                continue
        jobs.sort(key=lambda j: (str(j.get("created_at") or ""), j.get("id") or ""))
        return jobs

    def find_by_request(self, request: str) -> dict | None:
        return self.load(job_id_for(request))

    # -- write -----------------------------------------------------------
    def save(self, job: dict, *, now=None) -> dict:
        """Persist a job, refusing anything load() would reject.

        Validation and serialisation happen before the atomic replace, so
        a refused save leaves both the previous file and the in-memory job
        unchanged instead of persisting an unloadable checkpoint.
        """
        job_id = _validate_job_shape(job)
        if now is not None and not isinstance(now, str):
            raise CheckpointError("checkpoint updated_at is not a string")
        payload = dict(job)
        payload["updated_at"] = now or utc_now()
        events = payload.get("events")
        if isinstance(events, list) and len(events) > MAX_EVENTS:
            payload["events"] = events[-MAX_EVENTS:]
        _validate_json_value(payload)
        self._ensure_jobs_dir()
        _atomic_write(self.path(job_id), payload)
        job["updated_at"] = payload["updated_at"]
        if "events" in payload:
            job["events"] = payload["events"]
        return job

    def create(self, request: str, *, repo=None, base=None, base_branch=None,
               branch=None, now=None) -> dict:
        """Create and save a new job, or return the existing one for this request."""
        jid = job_id_for(request)
        existing = self.load(jid)
        if existing is not None:
            return existing
        job = new_job(request, repo=repo, base=base, base_branch=base_branch,
                      branch=branch, now=now)
        return self.save(job, now=now)

    def update(self, job: dict, **fields) -> dict:
        if not isinstance(job, dict):
            raise CheckpointError("checkpoint job is not an object")
        candidate = dict(job)
        candidate.update(fields)
        self.save(candidate)
        job.clear()
        job.update(candidate)
        return job

    def event(self, job: dict, kind: str, **data) -> dict:
        """Append an event to the checkpoint and persist immediately."""
        if not isinstance(job, dict):
            raise CheckpointError("checkpoint job is not an object")
        if not isinstance(kind, str) or not kind:
            raise CheckpointError("checkpoint event kind is not a string")
        row = {"ts": utc_now(), "kind": kind}
        row.update(data)
        candidate = dict(job)
        events = job.get("events", [])
        candidate["events"] = list(events) + [row] if isinstance(events, list) else events
        self.save(candidate)
        job.clear()
        job.update(candidate)
        return job

    def active(self) -> list[dict]:
        return [j for j in self.all() if j.get("status") == "active"]

    # -- report ----------------------------------------------------------
    @staticmethod
    def _count_field(job, name, issues):
        """len() of a list field, or None (absent, or present-but-not-a-list)."""
        if name not in job:
            return None
        value = job[name]
        if not isinstance(value, list):
            issues.append(f"bad_{name}")
            return None
        return len(value)

    def _report_row(self, job: dict, now: datetime) -> dict:
        """One payload-free inventory row for a validated checkpoint.

        Only enums, strict timestamps, counts and booleans leave this
        function: request/title/branch/repo/commit/pr_url/parked_reason/
        result/tests/gates/event and changed-file contents are never copied,
        so a secret or prompt planted in any of them cannot be echoed by an
        operator report.  Fields the runner always writes but a legacy or
        hand-edited checkpoint may lack/corrupt become None plus a fixed
        issue code instead of being trusted.
        """
        issues = []
        status = job.get("status")
        if status is None:
            issues.append("missing_status")
        stage = job["stage"]  # _validated: always a STAGES member
        if status == "active" and stage == "done":
            # run_job() falls through every stage and returns the job still
            # active, so the service would resume it forever.
            issues.append("active_at_done_stage")
        if status == "done" and stage != "done":
            issues.append("done_status_before_done_stage")
        stamps = {}
        for name in ("created_at", "updated_at"):
            parsed = _parse_timestamp(job.get(name))
            if parsed is None:
                issues.append(f"bad_{name}")
            stamps[name] = parsed
        rounds = job.get("rounds")
        if "rounds" in job and (not isinstance(rounds, int)
                                or isinstance(rounds, bool)
                                or not 0 <= rounds <= 1_000_000):
            issues.append("bad_rounds")
            rounds = None
        pushed = job.get("pushed")
        if "pushed" in job and not isinstance(pushed, bool):
            issues.append("bad_pushed")
        pushed = pushed is True
        has_commit = isinstance(job.get("commit"), str) and bool(
            job["commit"].strip())
        has_pr = isinstance(job.get("pr_url"), str) and bool(
            job["pr_url"].strip())
        if pushed and not has_commit:
            issues.append("pushed_without_commit")
        if has_pr and not pushed:
            issues.append("pr_without_push")
        updated = stamps["updated_at"]
        return {
            "id": job["id"],
            "status": status,
            "stage": stage,
            "resumable": status == "active" and stage != "done",
            "terminal": status in TERMINAL_STATUSES,
            "created_at": (job["created_at"] if stamps["created_at"] else None),
            "updated_at": (job["updated_at"] if updated else None),
            "updated_age_seconds": (
                int((now - updated).total_seconds()) if updated else None),
            "rounds": rounds,
            "attempts": self._count_field(job, "attempts", issues),
            "events": len(job["events"]) if isinstance(
                job.get("events"), list) else 0,
            "changed_files": self._count_field(job, "changed_files", issues),
            "has_commit": has_commit,
            "pushed": pushed,
            "has_pr": has_pr,
            "artifacts": {},
            "issues": issues,
        }

    @staticmethod
    def _artifact_state(dir_fd, name: str) -> dict:
        """Presence of a sibling artifact, from lstat only -- never opened.

        A symlink/FIFO/hardlink/non-regular file is "refused", not followed
        or blocked on, and its target's size is not reported.
        """
        try:
            info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            return {"state": "missing", "bytes": None}
        except OSError:
            return {"state": "refused", "bytes": None}
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return {"state": "refused", "bytes": None}
        return {"state": "present", "bytes": info.st_size}

    def report(self, *, limit: int = 200, now=None) -> dict:
        """Read-only inventory of the checkpoint store; writes nothing.

        Unlike all() (which silently skips untrustworthy files) and the
        status summary (which echoes title/parked_reason/pr_url), this
        surfaces every ``sb-*.json`` checkpoint: readable rows with counts
        by status/stage, resumable vs terminal, artifact presence and
        consistency issues, plus unreadable files by id and a generic
        reason.  No payload field is ever echoed (see _report_row).

        Bounded: at most MAX_REPORT_SCAN directory entries are examined and
        at most ``limit`` rows per list are returned; counts cover everything
        scanned, ``omitted`` says how many rows the limit held back, and
        ``truncated`` is set when either bound bites.  A missing jobs/ is an
        empty inventory (never recreated); a symlinked/non-directory jobs/
        fails closed.  The directory is held open with O_NOFOLLOW and every
        file is opened relative to it, so swapping jobs/ mid-scan cannot
        redirect the inventory at another directory.
        """
        if (not isinstance(limit, int) or isinstance(limit, bool)
                or not 1 <= limit <= MAX_REPORT_LIMIT):
            raise CheckpointError(
                f"report limit must be an integer in 1..{MAX_REPORT_LIMIT}")
        moment = _report_now(now)
        counts = {
            "scanned": 0, "checkpoints": 0, "readable": 0, "unreadable": 0,
            "ignored": 0, "resumable": 0, "terminal": 0, "inconsistent": 0,
            "by_status": {name: 0 for name in STATUSES + ("missing",)},
            "by_stage": {name: 0 for name in STAGES},
            "unreadable_by_reason": {name: 0
                                     for name in REPORT_UNREADABLE_REASONS},
        }
        rows, unreadable, scan_truncated = [], [], False
        try:
            dir_fd = os.open(self.jobs_dir,
                             os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_DIRECTORY", 0))
        except FileNotFoundError:
            dir_fd = None
        except OSError as e:
            raise CheckpointError(
                f"{self.jobs_dir} is not a real directory") from e
        if dir_fd is not None:
            try:
                scan_fd = os.dup(dir_fd)
                try:
                    with os.scandir(scan_fd) as entries:
                        for entry in entries:
                            if counts["scanned"] >= MAX_REPORT_SCAN:
                                scan_truncated = True
                                break
                            counts["scanned"] += 1
                            name = entry.name
                            stem = name[:-5] if name.endswith(".json") else ""
                            if not _JOB_ID_RE.fullmatch(stem):
                                counts["ignored"] += 1
                                continue
                            counts["checkpoints"] += 1
                            reason = None
                            try:
                                info = os.stat(name, dir_fd=dir_fd,
                                               follow_symlinks=False)
                            except FileNotFoundError:
                                reason = "vanished"
                            except OSError:
                                reason = "not_regular_file"
                            else:
                                if (not stat.S_ISREG(info.st_mode)
                                        or info.st_nlink != 1):
                                    reason = "not_regular_file"
                                elif info.st_size > MAX_CHECKPOINT_BYTES:
                                    reason = "oversized"
                            if reason is None:
                                try:
                                    data = self._read_checkpoint(
                                        name, dir_fd=dir_fd)
                                    job = self._validated(
                                        data, stem, self.jobs_dir / name)
                                except FileNotFoundError:
                                    reason = "vanished"
                                except CheckpointError:
                                    reason = "corrupt"
                            if reason is not None:
                                counts["unreadable"] += 1
                                counts["unreadable_by_reason"][reason] += 1
                                unreadable.append({"id": stem, "reason": reason})
                                continue
                            row = self._report_row(job, moment)
                            counts["readable"] += 1
                            counts["by_status"][row["status"] or "missing"] += 1
                            counts["by_stage"][row["stage"]] += 1
                            counts["resumable"] += row["resumable"]
                            counts["terminal"] += row["terminal"]
                            counts["inconsistent"] += bool(row["issues"])
                            rows.append(row)
                finally:
                    os.close(scan_fd)
                rows.sort(key=lambda r: (r["created_at"] or "", r["id"]))
                unreadable.sort(key=lambda r: r["id"])
                for row in rows[:limit]:
                    row["artifacts"] = {
                        "diff": self._artifact_state(
                            dir_fd, f"{row['id']}.diff"),
                        "pr_body": self._artifact_state(
                            dir_fd, f"{row['id']}.pr.md"),
                    }
            finally:
                os.close(dir_fd)
        omitted = {"jobs": max(0, len(rows) - limit),
                   "unreadable": max(0, len(unreadable) - limit)}
        return {
            "generated_at": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": limit,
            "truncated": scan_truncated or bool(omitted["jobs"]
                                                or omitted["unreadable"]),
            "counts": counts,
            "jobs": rows[:limit],
            "unreadable": unreadable[:limit],
            "omitted": omitted,
        }
