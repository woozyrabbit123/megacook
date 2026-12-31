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
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Stages a job moves through, in order.  A resumed job continues from the stage
# it was last saved in.
STAGES = ("queued", "prepared", "built", "gated", "committed", "pushed", "done")

# Statuses that mean "no further work will happen on this job".
TERMINAL_STATUSES = ("done", "parked", "failed", "dry-run")

MAX_EVENTS = 400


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


def _atomic_write(path: Path, data: dict) -> None:
    """Write JSON so a crash leaves either the old file or the new one."""
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:  # make the rename itself durable where the platform allows it
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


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
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    # -- paths -----------------------------------------------------------
    def path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def work_root(self) -> Path:
        return self.root / "worktrees"

    # -- read ------------------------------------------------------------
    def load(self, job_id: str) -> dict | None:
        path = self.path(job_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
        if not isinstance(data, dict) or data.get("id") != job_id:
            raise CheckpointError(f"checkpoint {path} is not a job for {job_id}")
        if data.get("stage") not in STAGES:
            raise CheckpointError(f"checkpoint {path} has unknown stage {data.get('stage')!r}")
        return data

    def require(self, job_id: str) -> dict:
        job = self.load(job_id)
        if job is None:
            raise CheckpointError(f"no checkpoint for job {job_id}")
        return job

    def all(self) -> list[dict]:
        """Every readable job, oldest first; skips corrupt JSON and non-job files.

        A job is a dict whose string ``id`` matches its filename and whose
        ``stage`` is in ``STAGES`` (the same shape ``load`` requires), so stray
        lists/scalars or partial dicts in ``jobs/`` cannot crash the sort or
        leak into listings.
        """
        jobs = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (isinstance(data, dict) and isinstance(data.get("id"), str)
                    and data["id"] == path.stem and data.get("stage") in STAGES):
                jobs.append(data)
        jobs.sort(key=lambda j: (str(j.get("created_at") or ""), j.get("id") or ""))
        return jobs

    def find_by_request(self, request: str) -> dict | None:
        return self.load(job_id_for(request))

    # -- write -----------------------------------------------------------
    def save(self, job: dict, *, now=None) -> dict:
        job["updated_at"] = now or utc_now()
        events = job.get("events")
        if isinstance(events, list) and len(events) > MAX_EVENTS:
            job["events"] = events[-MAX_EVENTS:]
        _atomic_write(self.path(job["id"]), job)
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
        job.update(fields)
        return self.save(job)

    def event(self, job: dict, kind: str, **data) -> dict:
        """Append an event to the checkpoint and persist immediately."""
        row = {"ts": utc_now(), "kind": kind}
        row.update(data)
        job.setdefault("events", []).append(row)
        return self.save(job)

    def active(self) -> list[dict]:
        return [j for j in self.all() if j.get("status") == "active"]
