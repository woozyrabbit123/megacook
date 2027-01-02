"""Mid-task checkpoints for long worker jobs.

Edge Engine's ladder and staged-runner keep their state on disk so a restarted
process resumes from the point it reached instead of starting over
(``~/bigz-work/edge-engine/staged_run.py`` / ``ladder.py``).  The self-build
service does the same at build-stage granularity.  This module applies that
model one level lower, to a single long worker job (``opencode run`` in the
worker pool, :mod:`megacook.opencode_workers`):

* while a job runs, its checkpoint records the opencode ``sessionID``, the
  steps and tokens seen so far, the attempt list and the child pid, rewritten
  atomically (temp file + flush + ``os.replace``) as events arrive, so a reader
  sees either the old or the new file and never a half-written one.  Those
  event-level rewrites are NOT fsynced; fsync (data + parent directory) is
  reserved for terminal records and the few writes that must survive a power
  cut -- see :func:`_atomic_write`;
* every stdout line the worker emitted is appended to an event journal, so
  what the model already saw and did survives the process that watched it;
* the owner process is recorded with its ``/proc/<pid>/stat`` start time, so a
  pid recycled by an unrelated process is never mistaken for the owner and a
  dead owner is detected exactly.

Layout under ``<state_dir>/opencode-checkpoints/`` (or an explicit
``opencode_workers.checkpoint_dir``)::

    <key>.json          live checkpoint (status, session_id, steps, owner, ...)
    <key>.job.json      immutable job spec + resolved prompt (written once)
    <key>.events.jsonl  raw worker event stream, flushed line by line

Statuses: ``claimed`` (popped from the queue, not started), ``running``
(worker executing), ``resumable`` (owner died and the job was put back on the
queue), ``done`` / ``failed`` (terminal).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import signal
import stat as stat_mod
import sys
import tempfile
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

CHECKPOINT_DIR = "opencode-checkpoints"
QUARANTINE_DIR = "quarantine"
VERSION = 1
ACTIVE_STATUSES = ("claimed", "running")
RESUMABLE_STATUSES = ("resumable",)
TERMINAL_STATUSES = ("done", "failed")
ZERO_TOKENS = {"total": 0, "input": 0, "output": 0, "reasoning": 0,
               "cache_read": 0, "cache_write": 0}

# Job specs are persisted next to checkpoints for crash resume.  Callers may
# attach credentials to a job dict (env, headers, tokens...); those must never
# be written to disk with the spec.
_DROP_JOB_KEYS = {
    "env", "environment", "environ", "secret", "secrets", "token", "tokens",
    "password", "passwd", "api_key", "apikey", "authorization", "credential",
    "credentials", "private_key", "cookie", "cookies", "header", "headers",
}
_SENSITIVE_KEY_RE = re.compile(
    r"(^|_)(secret|secrets|token|tokens|password|passwd|api_?key|apikey|"
    r"credential|credentials|private_?key|authorization|cookie|cookies|"
    r"header|headers)($|_)", re.IGNORECASE)


class CheckpointError(RuntimeError):
    """A checkpoint file is unreadable, malformed or has an unknown version."""


def _sensitive_job_key(key) -> bool:
    # Normalise camelCase/acronym and dotted spellings to snake_case first:
    # lowercasing alone turned "accessToken" into "accesstoken", which the
    # boundary-anchored regex below cannot match, so the credential was
    # persisted in the on-disk job spec.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])",
                    "_", str(key).strip())
    k = re.sub(r"[^A-Za-z0-9]+", "_", spaced).strip("_").lower()
    return k in _DROP_JOB_KEYS or bool(_SENSITIVE_KEY_RE.search(k))


def sanitize_job_spec(job):
    """Copy a job spec with environment/secret-bearing keys removed."""
    if isinstance(job, dict):
        return {k: sanitize_job_spec(v) for k, v in job.items()
                if not _sensitive_job_key(k)}
    if isinstance(job, list):
        return [sanitize_job_spec(v) for v in job]
    if isinstance(job, tuple):
        return [sanitize_job_spec(v) for v in job]
    return job


KNOWN_STATUSES = ACTIVE_STATUSES + RESUMABLE_STATUSES + TERMINAL_STATUSES


def _is_finite_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_nonneg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_checkpoint(data, path, expected_job_id=None) -> dict:
    """Strict schema check; any violation is corrupt (quarantine), never a
    raw ValueError/TypeError escaping into recovery/summary/prune.

    Fields written by every checkpoint producer are validated when present;
    optional fields may be absent (minimal records) but never malformed.
    Unknown extra fields are tolerated for forward compatibility within v1.
    """
    def corrupt(reason):
        raise CheckpointError(f"corrupt checkpoint {path}: {reason}")

    if not isinstance(data, dict):
        corrupt("not an object")
    version = data.get("version")
    if type(version) is not int or version != VERSION:
        raise CheckpointError(
            f"unsupported checkpoint version {version!r} in {path} "
            f"(expected {VERSION}); refusing to resume")
    job_id = data.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        corrupt("missing job_id")
    if expected_job_id is not None and job_id != expected_job_id:
        corrupt(f"job_id {job_id!r} does not match {expected_job_id!r}")
    if data.get("status") not in KNOWN_STATUSES:
        corrupt(f"unknown status {data.get('status')!r}")
    for field in ("created_at", "updated_at", "heartbeat_at"):
        if field in data and not (_is_finite_number(data[field])
                                  and data[field] >= 0):
            corrupt(f"{field} is not a finite non-negative number")
    for field in ("steps", "attempt_index", "resume_count"):
        if field in data and not _is_nonneg_int(data[field]):
            corrupt(f"{field} is not a non-negative int")
    if "attempts" in data:
        if not isinstance(data["attempts"], list) or not all(
                isinstance(a, dict) for a in data["attempts"]):
            corrupt("attempts is not a list of objects")
    if "tokens" in data:
        tokens = data["tokens"]
        if not isinstance(tokens, dict) or not all(
                _is_finite_number(v) and v >= 0 for v in tokens.values()):
            corrupt("tokens is not an object of finite non-negative numbers")
    owner = data.get("owner")
    if owner is not None:
        if not isinstance(owner, dict):
            corrupt("owner is not an object")
        pid = owner.get("pid")
        if pid is not None and not (_is_nonneg_int(pid) and pid > 0):
            corrupt("owner pid is not a positive int")
        start = owner.get("start")
        if start is not None and not _is_nonneg_int(start):
            corrupt("owner start is not a non-negative int")
        instance = owner.get("instance")
        if instance is not None and not isinstance(instance, str):
            corrupt("owner instance is not a string")
    child_pid = data.get("child_pid")
    if child_pid is not None and not (_is_nonneg_int(child_pid) and child_pid > 0):
        corrupt("child_pid is not a positive int")
    child_start = data.get("child_start")
    if child_start is not None and not _is_nonneg_int(child_start):
        corrupt("child_start is not a non-negative int")
    for field in ("prompt_sha256", "model", "workdir", "session_id",
                  "answer", "error", "run_id"):
        value = data.get(field)
        if value is not None and not isinstance(value, str):
            corrupt(f"{field} is not a string")
    if "resumed" in data and not isinstance(data["resumed"], bool):
        corrupt("resumed is not a bool")
    record = data.get("record")
    if record is not None and not isinstance(record, dict):
        corrupt("record is not an object")
    return data


def _safe_id(job_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job_id))[:48].strip("._-")
    return cleaned or "job"


def checkpoint_key(job_id: str) -> str:
    """Filesystem-safe, collision-free key for one job id."""
    digest = hashlib.sha256(str(job_id).encode("utf-8")).hexdigest()[:10]
    return f"{_safe_id(job_id)}-{digest}"


def _proc_stat(pid: int) -> tuple[str, int] | None:
    """``(state, starttime)`` from ``/proc/<pid>/stat``, or None if gone."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        fields = raw.rsplit(")", 1)[1].split()
        # fields[0] is field 3 (state); field 22 (starttime) is fields[19].
        return fields[0], int(fields[19])
    except (IndexError, ValueError):
        return None


def proc_start_time(pid: int) -> int | None:
    """Field 22 (starttime) from ``/proc/<pid>/stat``, or None if unavailable."""
    stat = _proc_stat(pid)
    return stat[1] if stat is not None else None


def owner_alive(owner) -> bool:
    """True only if the recorded owner process is still the same process.

    ``/proc/<pid>/stat`` start time defeats pid reuse; without ``/proc``
    (non-Linux) fall back to ``kill(pid, 0)``.
    """
    if not isinstance(owner, dict):
        return False
    pid = owner.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    stat = _proc_stat(pid)
    if stat is not None:
        state, start = stat
        if state in ("Z", "X", "x"):  # zombie/dead: killed, not yet reaped
            return False
        recorded = owner.get("start")
        if not isinstance(recorded, int) or isinstance(recorded, bool):
            return False if recorded is not None else True
        return start == recorded
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def same_process_alive(pid, start) -> bool:
    """True if ``pid`` is alive, not a zombie, and has the recorded start time."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if not isinstance(start, int) or isinstance(start, bool):
        return False
    stat = _proc_stat(pid)
    if stat is None:
        return False
    state, current = stat
    return state not in ("Z", "X", "x") and current == start


def kill_recorded_process(pid, start, sig=signal.SIGKILL) -> bool:
    """Kill a worker child recorded in a checkpoint, iff it is the same process.

    Worker children start as their own session/process-group leaders, so a
    group kill also reaches anything they spawned; the start time guards
    against pid reuse.  Used by the pool before resuming an orphaned job.
    """
    if not same_process_alive(pid, start):
        return False
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            return False
    return True


def current_owner(instance_id: str) -> dict:
    pid = os.getpid()
    return {"pid": pid, "start": proc_start_time(pid), "instance": str(instance_id)}


def _atomic_write(path: Path, text: str, *, durable: bool = False) -> None:
    """Write ``text`` so readers see either the old or the new file, never half.

    Flush + ``os.replace`` is enough to survive a killed process (the page
    cache outlives it); ``durable=True`` adds fsync for terminal checkpoints,
    the claim checkpoint and the job spec — anything that must survive a power
    cut.  Event-level rewrites skip fsync so checkpointing never slows the
    worker itself down.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)  # checkpoints hold worker output: owner-only
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            if durable:
                os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    if durable:
        try:  # make the rename durable too (best effort; directory fsync)
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass


class CheckpointStore:
    """One directory of per-job checkpoints; safe to share between threads."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)  # tighten pre-existing 0775 dirs
        except OSError:  # pragma: no cover - best effort
            pass
        self._lock = threading.RLock()

    # -- paths -------------------------------------------------------------

    def checkpoint_path(self, job_id: str) -> Path:
        return self.root / (checkpoint_key(job_id) + ".json")

    def job_path(self, job_id: str) -> Path:
        return self.root / (checkpoint_key(job_id) + ".job.json")

    def events_path(self, job_id: str) -> Path:
        return self.root / (checkpoint_key(job_id) + ".events.jsonl")

    # -- read / write ------------------------------------------------------

    def load(self, job_id: str) -> dict | None:
        path = self.checkpoint_path(job_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from e
        try:
            data = json.loads(raw)
        except ValueError as e:
            raise CheckpointError(f"corrupt checkpoint {path}: {e}") from e
        return _validate_checkpoint(data, path, expected_job_id=job_id)

    def _quarantine_path(self, path: Path, *, reason: str = "corrupt") -> Path | None:
        """Move one unreadable checkpoint aside (0600) and return its new path."""
        qdir = self.root / QUARANTINE_DIR
        try:
            qdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(qdir, 0o700)
            dest = qdir / f"{path.stem}.{reason}.{time.time_ns()}{path.suffix}"
            os.replace(path, dest)
            try:
                os.chmod(dest, 0o600)
            except OSError:  # pragma: no cover - best effort
                pass
            return dest
        except OSError:
            log.error("could not quarantine checkpoint %s", path, exc_info=True)
            return None

    def quarantine(self, job_id: str, *, reason: str = "corrupt") -> Path | None:
        """Move a corrupt/unsupported checkpoint for ``job_id`` into quarantine."""
        with self._lock:
            path = self.checkpoint_path(job_id)
            if not path.exists():
                return None
            return self._quarantine_path(path, reason=reason)

    def load_or_none(self, job_id: str) -> dict | None:
        """Load a checkpoint; a corrupt/unknown-version one is quarantined and
        raises :class:`CheckpointError` instead of being treated as fresh."""
        try:
            return self.load(job_id)
        except CheckpointError as e:
            dest = self.quarantine(job_id, reason="corrupt")
            log.error("quarantined corrupt checkpoint for %s -> %s: %s",
                      job_id, dest, e)
            raise CheckpointError(f"{e} (quarantined to {dest})") from e

    def save(self, cp: dict, *, touch: bool = True, durable: bool | None = None) -> dict:
        record = dict(cp)
        record["version"] = VERSION
        if touch:
            record["updated_at"] = time.time()
        if durable is None:
            durable = record.get("status") in TERMINAL_STATUSES
        with self._lock:
            _atomic_write(self.checkpoint_path(str(record["job_id"])),
                          json.dumps(record, indent=1, sort_keys=True), durable=bool(durable))
        return record

    def save_job(self, job_id: str, job: dict, prompt: str | None = None,
                 *, durable: bool = True) -> dict:
        """Store the immutable job spec (and resolved prompt) for a crash resume.

        Durable by default: the spec is what ``recover()`` re-queues after a
        crash, so it has to be on disk before the claim it belongs to.
        """
        existing = self.load_job(job_id) or {}
        payload = {
            "job_id": job_id,
            "job": sanitize_job_spec(dict(job)),
            "prompt": prompt if prompt is not None else existing.get("prompt"),
        }
        with self._lock:
            _atomic_write(self.job_path(job_id), json.dumps(payload, indent=1),
                          durable=durable)
        return payload

    def load_job(self, job_id: str) -> dict | None:
        """Job spec, or None only when no spec exists.

        A present-but-corrupt spec raises CheckpointError instead of looking
        missing, so save_job/claim never silently overwrite it (losing the
        resolved prompt); the corrupt file is left in place for inspection.
        """
        path = self.job_path(job_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as e:
            raise CheckpointError(f"cannot read job spec {path}: {e}") from e
        try:
            data = json.loads(raw)
        except ValueError as e:
            raise CheckpointError(f"corrupt job spec {path}: {e}") from e
        if not isinstance(data, dict):
            raise CheckpointError(f"corrupt job spec {path}: not an object")
        spec_job_id = data.get("job_id")
        if spec_job_id is not None and spec_job_id != job_id:
            raise CheckpointError(
                f"corrupt job spec {path}: job_id {spec_job_id!r} does not "
                f"match {job_id!r}")
        return data

    def claim(self, job: dict, owner: dict, *, now: float | None = None,
              fresh: bool = False) -> dict:
        """Record a claimed job before it leaves the queue.

        Called under the queue lock, *before* the queue line is rewritten, and
        written durably: the dequeue that follows is fsynced too, so a
        non-durable claim would let a power cut after the dequeue leave neither
        a queue line nor a checkpoint on disk (the job would vanish).  An
        existing active/resumable checkpoint (a ``_resume`` delivery) keeps its
        session and attempt history; a terminal, missing or ``fresh`` one (a
        retry delivery: a new generation) starts a fresh attempt budget.
        """
        job_id = str(job.get("id"))
        now = time.time() if now is None else now
        with self._lock:
            try:
                cp = self.load(job_id)
            except CheckpointError as e:
                dest = self.quarantine(job_id, reason="corrupt")
                log.error("quarantined unreadable checkpoint for %s -> %s: %s",
                          job_id, dest, e)
                raise CheckpointError(f"{e} (quarantined to {dest})") from e
            self.load_job(job_id)  # corrupt spec fails loudly, never overwritten
            if fresh or cp is None or cp.get("status") in TERMINAL_STATUSES:
                cp = {
                    "version": VERSION, "job_id": job_id, "status": "claimed",
                    "prompt_sha256": None, "model": None, "workdir": None,
                    "session_id": None, "steps": 0, "tokens": dict(ZERO_TOKENS),
                    "attempt_index": 0, "attempts": [], "resume_count": 0,
                    "resumed": False, "owner": dict(owner), "child_pid": None,
                    "child_start": None, "created_at": now, "updated_at": now,
                    "heartbeat_at": now, "answer": None, "record": None, "error": None,
                }
                self.save_job(job_id, {k: v for k, v in job.items() if k != "_resume"})
            else:
                cp = dict(cp)
                cp["owner"] = dict(owner)
                cp["heartbeat_at"] = now
                if cp.get("status") in RESUMABLE_STATUSES:
                    cp["status"] = "claimed"
            cp["updated_at"] = now
            _atomic_write(self.checkpoint_path(job_id),
                          json.dumps(cp, indent=1, sort_keys=True), durable=True)
            return cp

    def _job_id_from_spec(self, checkpoint_path: Path) -> str | None:
        spec_path = self.root / (checkpoint_path.stem + ".job.json")
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(spec, dict):
            job_id = spec.get("job_id")
            if not isinstance(job_id, str) and isinstance(spec.get("job"), dict):
                job_id = spec["job"].get("id")
            if isinstance(job_id, str) and job_id:
                return job_id
        return None

    def all_checkpoints(self) -> list[dict]:
        """Every readable checkpoint, oldest first.

        Unreadable or unknown-version files are moved to ``quarantine/`` and
        logged as errors; when the job spec is known the returned list carries
        a synthetic ``status="corrupt"`` entry so recovery fails that job
        loudly instead of silently treating it as fresh.
        """
        items: list[dict] = []
        for path in self.root.glob("*.json"):
            if path.name.endswith(".job.json"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                _validate_checkpoint(data, path)
                if checkpoint_key(data["job_id"]) + ".json" != path.name:
                    raise CheckpointError(
                        f"corrupt checkpoint {path}: job_id "
                        f"{data['job_id']!r} does not match its file")
            except (OSError, ValueError, CheckpointError) as e:
                job_id = self._job_id_from_spec(path)
                dest = self._quarantine_path(path, reason="corrupt")
                log.error("quarantined unreadable checkpoint %s -> %s: %s", path, dest, e)
                if job_id is not None:
                    items.append({
                        "version": VERSION, "job_id": job_id, "status": "corrupt",
                        "created_at": 0, "error": f"{e} (quarantined to {dest})",
                        "corrupt_path": str(dest) if dest is not None else None,
                    })
                continue
            items.append(data)
        items.sort(key=lambda c: (float(c.get("created_at") or 0), c["job_id"]))
        return items

    def summary(self) -> dict:
        counts = {"claimed": 0, "running": 0, "resumable": 0, "done": 0, "failed": 0}
        for cp in self.all_checkpoints():
            status = cp.get("status")
            if status in counts:
                counts[status] += 1
        counts["total"] = sum(counts.values())
        return counts

    def prune(self, keep_terminal: int = 500) -> int:
        """Drop the oldest terminal checkpoints beyond ``keep_terminal``."""
        if not _is_nonneg_int(keep_terminal):
            raise ValueError(
                f"keep_terminal must be a non-negative int, got {keep_terminal!r}")
        terminal = [cp for cp in self.all_checkpoints() if cp.get("status") in TERMINAL_STATUSES]
        excess = len(terminal) - keep_terminal
        if excess <= 0:
            return 0
        removed = 0
        for cp in terminal[:excess]:
            job_id = cp["job_id"]
            for path in (self.checkpoint_path(job_id), self.job_path(job_id),
                         self.events_path(job_id)):
                try:
                    path.unlink()
                except OSError:
                    pass
            removed += 1
        return removed


# -- read-only inventory ---------------------------------------------------
#
# ``all_checkpoints``/``summary`` above are recovery machinery: they move
# corrupt files into quarantine, and ``CheckpointStore.__init__`` creates and
# chmods the directory.  Merely *looking* at checkpoint state therefore
# mutated it, and there was no way to ask "what is resumable, how old is it,
# what is corrupt?"  The inventory below is strictly read-only: it never
# creates, chmods, moves or deletes anything, reads are bounded, and every
# doubt (symlink, non-regular file, oversized, bad schema, filename/content
# mismatch, missing/corrupt job spec, live or unknown owner) fails closed --
# such an entry is never presented as resumable.

MAX_CHECKPOINT_BYTES = 4 * 1024 * 1024
MAX_SCAN_ENTRIES = 10_000
MAX_INVENTORY_BYTES = 64 * 1024 * 1024  # cumulative read budget per list
DEFAULT_LIMIT = 50
MAX_LIMIT = 500


def _open_root(root) -> int | None:
    """Open the checkpoint dir O_NOFOLLOW; None if it does not exist.

    A symlinked root fails closed: the operator can pass the real path.
    Holding the fd pins the directory, so entries are opened relative to it
    (``dir_fd``) and a swapped path cannot redirect the reads.
    """
    path = Path(root).expanduser()
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise CheckpointError(f"cannot open checkpoint directory {path}: {e}") from e


def _read_bounded(dir_fd: int, name: str, cap: int, budget=None):
    """``(bytes, None, lstat)`` or ``(None, reason, lstat|None)``.

    Symlinks are never followed and non-regular files (fifo, socket, dir)
    are never opened, so a planted entry cannot block or redirect the read.
    """
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None, "missing", None
    except OSError as e:
        return None, f"cannot stat: {e.strerror or e}", None
    if stat_mod.S_ISLNK(st.st_mode):
        return None, "symlink (not followed)", st
    if not stat_mod.S_ISREG(st.st_mode):
        return None, "not a regular file", st
    if st.st_size > cap:
        return None, f"too large ({st.st_size} bytes > {cap})", st
    if budget is not None and st.st_size > budget[0]:
        return None, "inventory byte budget exceeded (not read)", st
    if budget is not None:
        budget[0] -= st.st_size
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=dir_fd)
    except OSError as e:
        return None, f"cannot open: {e.strerror or e}", st
    try:
        fst = os.fstat(fd)
        if not stat_mod.S_ISREG(fst.st_mode):
            return None, "not a regular file", st
        chunks, total = [], 0
        while total <= cap:
            chunk = os.read(fd, min(65536, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > cap:
            return None, f"too large (>{cap} bytes)", st
        return b"".join(chunks), None, st
    except OSError as e:
        return None, f"cannot read: {e.strerror or e}", st
    finally:
        os.close(fd)


def _spec_state(dir_fd: int, key: str, job_id: str | None, budget=None):
    """``(has_spec, spec_job_id, problem)`` for ``<key>.job.json``.

    The spec is what recovery re-queues, so a non-terminal checkpoint whose
    spec is missing/corrupt/symlinked is not resumable however healthy the
    checkpoint itself looks.  Spec contents are never returned.
    """
    raw, reason, _st = _read_bounded(dir_fd, key + ".job.json",
                                     MAX_CHECKPOINT_BYTES, budget)
    if raw is None:
        return False, None, ("job spec missing" if reason == "missing"
                             else f"job spec {reason}")
    try:
        spec = json.loads(raw)
    except ValueError:
        return True, None, "job spec corrupt (invalid JSON)"
    if not isinstance(spec, dict):
        return True, None, "job spec corrupt (not an object)"
    spec_id = spec.get("job_id")
    if not isinstance(spec_id, str) and isinstance(spec.get("job"), dict):
        spec_id = spec["job"].get("id")
    if not isinstance(spec_id, str) or not spec_id:
        return True, None, "job spec corrupt (no job_id)"
    if job_id is not None and spec_id != job_id:
        return True, spec_id, "job spec job_id does not match checkpoint"
    if checkpoint_key(spec_id) != key:
        return True, None, "job spec job_id does not match its file"
    return True, spec_id, None


def _events_state(dir_fd: int, key: str):
    """``(has_events, events_bytes, problem)``; contents are never read."""
    try:
        st = os.stat(key + ".events.jsonl", dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False, 0, None
    except OSError as e:
        return False, 0, f"events journal cannot stat: {e.strerror or e}"
    if stat_mod.S_ISLNK(st.st_mode):
        return True, 0, "events journal is a symlink (not followed)"
    if not stat_mod.S_ISREG(st.st_mode):
        return True, 0, "events journal is not a regular file"
    return True, st.st_size, None


def _entry(dir_fd: int, key: str, now: float, budget=None) -> dict:
    """One inventory entry for ``<key>.json``; never raises for bad content."""
    entry = {
        "key": key, "job_id": None, "status": "corrupt", "verdict": "corrupt",
        "resumable": False, "reason": None, "age_seconds": None,
        "created_at": None, "updated_at": None, "heartbeat_at": None,
        "steps": None, "attempt_index": None, "resume_count": None,
        "model": None, "session_id": None, "tokens_total": None,
        "owner_pid": None, "owner_alive": False, "child_pid": None,
        "error": None, "has_job_spec": False, "has_events": False,
        "events_bytes": 0, "_sort": 0.0,
    }
    has_events, events_bytes, events_problem = _events_state(dir_fd, key)
    entry["has_events"], entry["events_bytes"] = has_events, events_bytes
    raw, reason, st = _read_bounded(dir_fd, key + ".json", MAX_CHECKPOINT_BYTES, budget)
    if st is not None:
        entry["_sort"] = st.st_mtime
        entry["age_seconds"] = max(0.0, now - st.st_mtime)
    if raw is None:
        has_spec, spec_id, _ = _spec_state(dir_fd, key, None, budget)
        entry["has_job_spec"], entry["job_id"] = has_spec, spec_id
        entry["status"] = ("missing" if reason == "missing" else
                           "unread" if "budget" in reason else "corrupt")
        entry["verdict"] = entry["status"]
        entry["reason"] = ("checkpoint file missing" if reason == "missing"
                           else f"checkpoint {reason}")
        return entry
    try:
        data = json.loads(raw)
        _validate_checkpoint(data, key + ".json")
        if checkpoint_key(data["job_id"]) + ".json" != key + ".json":
            raise CheckpointError("job_id does not match its file")
    except (ValueError, CheckpointError) as e:
        has_spec, spec_id, _ = _spec_state(dir_fd, key, None, budget)
        entry["has_job_spec"], entry["job_id"] = has_spec, spec_id
        # CheckpointError text embeds the (bounded, operator-local) detail;
        # keep it short and single-line for both JSON and terminal output.
        entry["reason"] = " ".join(str(e).split())[:200]
        return entry

    job_id = data["job_id"]
    status = data["status"]
    entry.update(job_id=job_id, status=status)
    for field in ("created_at", "updated_at", "heartbeat_at", "steps",
                  "attempt_index", "resume_count", "model", "session_id",
                  "child_pid"):
        if data.get(field) is not None:
            entry[field] = data[field]
    tokens = data.get("tokens")
    if isinstance(tokens, dict) and _is_finite_number(tokens.get("total")):
        entry["tokens_total"] = tokens["total"]
    if isinstance(data.get("error"), str):
        entry["error"] = data["error"][:500]
    stamp = data.get("updated_at") or data.get("created_at")
    if _is_finite_number(stamp):
        entry["_sort"] = float(stamp)
        entry["age_seconds"] = max(0.0, now - float(stamp))
    owner = data.get("owner")
    owner_known = (isinstance(owner, dict)
                   and isinstance(owner.get("pid"), int)
                   and not isinstance(owner.get("pid"), bool)
                   and owner["pid"] > 0)
    if owner_known:
        entry["owner_pid"] = owner["pid"]
        entry["owner_alive"] = owner_alive(owner)
    has_spec, _spec_id, spec_problem = _spec_state(dir_fd, key, job_id, budget)
    entry["has_job_spec"] = has_spec

    if status in TERMINAL_STATUSES:
        entry["verdict"] = "terminal"
        entry["reason"] = events_problem
    elif spec_problem or events_problem:
        entry["reason"] = spec_problem or events_problem
        entry["verdict"] = "unread" if "budget" in entry["reason"] else "corrupt"
    elif entry["owner_alive"]:
        # Never present a live owner's job as resumable: that invites a
        # double run of the same job.
        entry["verdict"] = "active"
        entry["reason"] = "owner process is alive"
    elif not owner_known:
        entry["verdict"] = "unknown-owner"
        entry["reason"] = "no owner recorded; cannot prove it is dead"
    elif status in RESUMABLE_STATUSES:
        entry["verdict"] = "resumable"
        entry["resumable"] = True
    else:  # claimed/running with a provably dead owner
        entry["verdict"] = "orphaned"
        entry["resumable"] = True
        entry["reason"] = "owner process is dead"
    return entry


def inventory(root, *, limit: int = DEFAULT_LIMIT, now: float | None = None) -> dict:
    """Read-only inventory of every checkpoint under ``root``, newest first.

    Bounded three ways: at most ``MAX_SCAN_ENTRIES`` directory entries are
    scanned, each file read is capped at ``MAX_CHECKPOINT_BYTES``, and at
    most ``limit`` entries are returned (``total``/``counts`` still cover
    the whole scan; ``truncated`` says whether anything was held back).
    A missing directory is an empty inventory, and is not created.
    """
    if not _is_nonneg_int(limit) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be an int in 1..{MAX_LIMIT}, got {limit!r}")
    now = time.time() if now is None else now
    result = {"dir": str(Path(root).expanduser()), "exists": False,
              "total": 0, "shown": 0, "truncated": False,
              "counts": {}, "verdict_counts": {}, "orphan_job_specs": 0,
              "checkpoints": []}
    dir_fd = _open_root(root)
    if dir_fd is None:
        return result
    result["exists"] = True
    try:
        keys, spec_keys, scanned, scan_truncated = [], set(), 0, False
        # dup: closing the scandir iterator must not close our pinned fd.
        with os.scandir(os.dup(dir_fd)) as it:
            for dent in it:
                scanned += 1
                if scanned > MAX_SCAN_ENTRIES:
                    scan_truncated = True
                    break
                name = dent.name
                if name.startswith("."):
                    continue
                if name.endswith(".job.json"):
                    spec_keys.add(name[:-len(".job.json")])
                elif name.endswith(".json"):
                    keys.append(name[:-len(".json")])
        budget = [MAX_INVENTORY_BYTES]
        entries = [_entry(dir_fd, key, now, budget) for key in keys]
    finally:
        os.close(dir_fd)
    entries.sort(key=lambda e: (-e["_sort"], e["key"]))
    for e in entries:
        result["counts"][e["status"]] = result["counts"].get(e["status"], 0) + 1
        result["verdict_counts"][e["verdict"]] = (
            result["verdict_counts"].get(e["verdict"], 0) + 1)
        del e["_sort"]
    result["total"] = len(entries)
    result["orphan_job_specs"] = len(spec_keys - set(keys))
    result["checkpoints"] = entries[:limit]
    result["shown"] = len(result["checkpoints"])
    result["truncated"] = scan_truncated or len(entries) > limit
    return result


def show_checkpoint(root, job_id: str, *, now: float | None = None) -> dict | None:
    """One checkpoint's inventory entry, or None if no trace of the job.

    ``job_id`` is only ever hashed into a filename (``checkpoint_key``), so
    a hostile id cannot traverse out of the checkpoint directory.  A job
    spec with no checkpoint returns a ``missing`` entry rather than None:
    the job existed and its state is gone, which is not "not found".
    Prompt/answer/spec contents are never included.
    """
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("job_id must be a non-empty string")
    now = time.time() if now is None else now
    dir_fd = _open_root(root)
    if dir_fd is None:
        return None
    try:
        entry = _entry(dir_fd, checkpoint_key(job_id), now)
    finally:
        os.close(dir_fd)
    del entry["_sort"]
    if entry["status"] == "missing" and not entry["has_job_spec"]:
        return None
    if entry["job_id"] is None:
        entry["job_id"] = job_id
    return entry


def resolve_checkpoint_dir(dir_arg=None, config_arg=None, env=None) -> Path:
    """Where the worker pool keeps checkpoints, without creating anything.

    Precedence: ``--dir``, ``MEGACOOK_CHECKPOINT_DIR``, the configured
    ``opencode_workers.checkpoint_dir`` / ``server.state_dir`` (only when a
    config was explicitly named or one is actually installed -- the bundled
    template is not a config), ``MEGACOOK_STATE_DIR``, then the standard
    ``~/.local/state/megacook/opencode-checkpoints``.  A named-but-broken
    config is an error, never a silent guess at a different directory.
    """
    env = os.environ if env is None else env
    if dir_arg:
        return Path(dir_arg).expanduser()
    if env.get("MEGACOOK_CHECKPOINT_DIR"):
        return Path(env["MEGACOOK_CHECKPOINT_DIR"]).expanduser()
    from . import config as _config  # lazy: config must not import us back

    named = config_arg or env.get("MEGACOOK_CONFIG")
    cfg_path = _config.config_path(config_arg, env=env)
    if named or (cfg_path != _config.DEFAULT_TEMPLATE and cfg_path.exists()):
        try:
            cfg = _config.load(cfg_path)
        except Exception as e:
            raise CheckpointError(f"cannot load config {cfg_path}: {e}") from e
        oc = cfg.get("opencode_workers") or {}
        if oc.get("checkpoint_dir"):
            return Path(oc["checkpoint_dir"]).expanduser()
        return _config.state_dir(cfg) / CHECKPOINT_DIR
    if env.get("MEGACOOK_STATE_DIR"):
        return Path(env["MEGACOOK_STATE_DIR"]).expanduser() / CHECKPOINT_DIR
    return Path("~/.local/state/megacook").expanduser() / CHECKPOINT_DIR


def _clean(value) -> str:
    """One terminal-safe line: checkpoint fields are model/worker output and
    must not smuggle escape sequences or forged records into the listing."""
    text = " ".join(str(value).split())
    return "".join(c if c.isprintable() else "?" for c in text)


def _age_text(age) -> str:
    if age is None:
        return "-"
    age = int(age)
    if age < 60:
        return f"{age}s"
    if age < 3600:
        return f"{age // 60}m"
    if age < 86400:
        return f"{age // 3600}h"
    return f"{age // 86400}d"


def main(argv=None) -> int:
    """``list``/``show`` CLI.  Exit: 0 ok, 1 show not found, 2 usage or
    directory/config error, 3 show found a corrupt/missing checkpoint."""
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.worker_checkpoint",
        description="Read-only inventory of worker checkpoints "
                    "(never creates, moves or deletes anything)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="list checkpoints, newest first")
    p_list.add_argument("--json", action="store_true", help="print JSON")
    p_list.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                        help=f"max entries shown (1..{MAX_LIMIT}, "
                             f"default {DEFAULT_LIMIT})")
    p_list.add_argument("--dir", help="checkpoint directory "
                        "(default: MEGACOOK_CHECKPOINT_DIR, config, or "
                        "~/.local/state/megacook/opencode-checkpoints)")
    p_list.add_argument("--config", help="config file to resolve --dir from")
    p_show = sub.add_parser("show", help="show one job's checkpoint verdict")
    p_show.add_argument("job", help="job id")
    p_show.add_argument("--json", action="store_true", help="print JSON")
    p_show.add_argument("--dir", help="checkpoint directory (see list)")
    p_show.add_argument("--config", help="config file to resolve --dir from")
    args = parser.parse_args(argv)
    try:
        root = resolve_checkpoint_dir(args.dir, args.config)
        if args.cmd == "list":
            inv = inventory(root, limit=args.limit)
        else:
            entry = show_checkpoint(root, args.job)
    except (CheckpointError, ValueError) as e:
        print(f"error: {_clean(e)}", file=sys.stderr)
        return 2
    if args.cmd == "list":
        if args.json:
            print(json.dumps(inv, indent=2, sort_keys=True))
            return 0
        counts = " ".join(f"{k}={v}" for k, v in sorted(inv["counts"].items()))
        print(f"{_clean(inv['dir'])}: {inv['total']} checkpoint(s)"
              + (f" ({counts})" if counts else "")
              + (f", {inv['orphan_job_specs']} orphan job spec(s)"
                 if inv["orphan_job_specs"] else "")
              + (f", showing {inv['shown']} (truncated)"
                 if inv["truncated"] else ""))
        for e in inv["checkpoints"]:
            print(f"{_clean(e['job_id'] or e['key']):<32} "
                  f"{e['status']:<10} {e['verdict']:<14} "
                  f"age={_age_text(e['age_seconds']):<5} "
                  f"resumable={'yes' if e['resumable'] else 'no'}"
                  + (f"  {_clean(e['reason'])}" if e["reason"] else ""))
        return 0
    if entry is None:
        print(f"no checkpoint for job {_clean(args.job)} in {_clean(root)}",
              file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(entry, indent=2, sort_keys=True))
    else:
        for field in ("job_id", "key", "status", "verdict", "resumable",
                      "reason", "age_seconds", "steps", "attempt_index",
                      "resume_count", "model", "session_id", "tokens_total",
                      "owner_pid", "owner_alive", "child_pid",
                      "has_job_spec", "has_events", "events_bytes", "error"):
            value = entry[field]
            if field == "age_seconds" and value is not None:
                value = f"{int(value)} ({_age_text(value)})"
            print(f"{field}: {_clean(value) if value is not None else '-'}")
    return 3 if entry["verdict"] in ("corrupt", "missing") else 0


if __name__ == "__main__":
    sys.exit(main())
