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

import hashlib
import json
import logging
import math
import os
import re
import signal
import stat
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

# A checkpoint/spec is a small JSON record (answer/record/prompt included);
# 16 MiB matches the router's own upstream body cap. Anything larger is
# corrupt or planted, and reading it unbounded would let it OOM recovery.
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
# Job specs are small dicts; bound sanitize recursion so a deep/cyclic/wide
# spec fails closed instead of crashing claim() with RecursionError.
_MAX_SPEC_DEPTH = 100
_MAX_SPEC_NODES = 10_000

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
    """Copy a job spec with environment/secret-bearing keys removed.

    Depth, total nodes and cycles are bounded: a malformed spec raises
    :class:`CheckpointError` (fail closed at claim time) instead of a raw
    ``RecursionError`` or an unbounded copy. Shared non-cyclic sub-objects
    are fine; only a container reachable from itself is a cycle.
    """
    counter = [0]

    def walk(value, depth, seen):
        counter[0] += 1
        if counter[0] > _MAX_SPEC_NODES:
            raise CheckpointError(
                f"job spec exceeds {_MAX_SPEC_NODES} nodes; refusing to persist")
        if isinstance(value, float) and not math.isfinite(value):
            raise CheckpointError(
                "job spec contains a non-finite number; refusing to persist")
        if isinstance(value, int) and not isinstance(value, bool) \
                and abs(value) >= 10 ** 64:
            raise CheckpointError(
                "job spec contains an integer with too many digits; "
                "refusing to persist")
        if isinstance(value, (dict, list, tuple)):
            # Payload wrapper (root + "job") adds 2 reader depth levels.
            if depth > _MAX_SPEC_DEPTH - 2:
                raise CheckpointError(
                    f"job spec nested deeper than {_MAX_SPEC_DEPTH}; "
                    "refusing to persist")
            if id(value) in seen:
                raise CheckpointError("job spec is cyclic; refusing to persist")
            seen.add(id(value))
            try:
                if isinstance(value, dict):
                    return {k: walk(v, depth + 1, seen)
                            for k, v in value.items()
                            if not _sensitive_job_key(k)}
                return [walk(v, depth + 1, seen) for v in value]
            finally:
                seen.discard(id(value))
        return value

    return walk(job, 0, set())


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


def _no_duplicates(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise CheckpointError("duplicate key")  # never echo planted key
        data[key] = value
    return data


def _reject_constant(name):
    raise CheckpointError(f"non-finite constant {name}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise CheckpointError("non-finite number")  # never echo planted text
    return value


def _bounded_int(text):
    if len(text.lstrip("-")) > 64:
        raise CheckpointError("integer with too many digits")
    return int(text)



def _check_json_depth(raw: bytes, path: Path, what: str) -> None:
    """Reject absurdly nested JSON before the parser recurses on it."""
    depth = 0
    in_string = False
    escaped = False
    for byte in raw:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # quote
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
        elif byte in (0x7B, 0x5B):  # { [
            depth += 1
            if depth > _MAX_SPEC_DEPTH:
                raise CheckpointError(
                    f"corrupt {what} {path}: nested deeper than "
                    f"{_MAX_SPEC_DEPTH}")
        elif byte in (0x7D, 0x5D):  # } ]
            depth -= 1


def _read_json_file(path: Path, what: str):
    """Bounded, no-follow, strict-JSON read of a checkpoint/spec file.

    Symlinks are refused (``O_NOFOLLOW``), hardlinks and non-regular files
    (FIFO/device/dir -- opened ``O_NONBLOCK`` so a FIFO can never stall
    recovery) are refused via ``fstat`` on the same descriptor, the body is
    capped at :data:`MAX_CHECKPOINT_BYTES`, and duplicate keys /
    NaN/Infinity / non-finite floats / non-UTF-8 bytes are corrupt.
    ``FileNotFoundError`` propagates so callers can treat absence as None;
    everything else untrustworthy raises :class:`CheckpointError`.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0)
                     | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        raise
    except OSError as e:
        raise CheckpointError(f"cannot read {what} {path}: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise CheckpointError(
                f"cannot read {what} {path}: not a private regular file")
        if info.st_size > MAX_CHECKPOINT_BYTES:
            raise CheckpointError(
                f"{what} {path} is {info.st_size} bytes, over the "
                f"{MAX_CHECKPOINT_BYTES}-byte cap")
        chunks = []
        remaining = MAX_CHECKPOINT_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except CheckpointError:
        raise
    except OSError as e:
        raise CheckpointError(f"cannot read {what} {path}: {e}") from e
    finally:
        os.close(fd)
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise CheckpointError(
            f"{what} {path} exceeds the {MAX_CHECKPOINT_BYTES}-byte cap")
    _check_json_depth(raw, path, what)
    try:
        return json.loads(raw.decode("utf-8"),
                          object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant,
                          parse_float=_finite_float,
                          parse_int=_bounded_int)
    except CheckpointError as e:
        raise CheckpointError(f"corrupt {what} {path}: {e}") from e
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise CheckpointError(f"corrupt {what} {path}: {e}") from e


def _validate_persistable(value, depth=0) -> None:
    """Refuse values the strict reader would reject, before writing.

    Writing NaN/Infinity/a >64-digit int/a too-deep record wedges the
    job: every later load raises and save_job cannot repair it.
    """
    if isinstance(value, float) and not math.isfinite(value):
        raise CheckpointError("refusing to persist a non-finite number")
    if isinstance(value, int) and not isinstance(value, bool) \
            and abs(value) >= 10 ** 64:
        raise CheckpointError(
            "refusing to persist an integer with too many digits")
    if isinstance(value, (dict, list, tuple)):
        if depth >= _MAX_SPEC_DEPTH:
            raise CheckpointError(
                f"refusing to persist nesting deeper than {_MAX_SPEC_DEPTH}")
        items = value.values() if isinstance(value, dict) else value
        for item in items:
            _validate_persistable(item, depth + 1)


def _dumps_strict(record, **kwargs) -> str:
    _validate_persistable(record)
    try:
        return json.dumps(record, allow_nan=False, **kwargs)
    except (ValueError, RecursionError) as e:
        raise CheckpointError(f"refusing to persist unserialisable record: {e}") from e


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
            data = _read_json_file(path, "checkpoint")
        except FileNotFoundError:
            return None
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
                          _dumps_strict(record, indent=1, sort_keys=True), durable=bool(durable))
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
            _atomic_write(self.job_path(job_id), _dumps_strict(payload, indent=1),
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
            data = _read_json_file(path, "job spec")
        except FileNotFoundError:
            return None
        if not isinstance(data, dict):
            raise CheckpointError(f"corrupt job spec {path}: not an object")
        # save_job always writes job_id/job/prompt; a present spec missing
        # any of them (or naming another job) is corrupt, never a spec for
        # a different job that recovery would silently re-queue.
        if data.get("job_id") != job_id:
            raise CheckpointError(
                f"corrupt job spec {path}: job_id does not match")
        if not isinstance(data.get("job"), dict):
            raise CheckpointError(f"corrupt job spec {path}: job is not an object")
        prompt = data.get("prompt")
        if prompt is not None and not isinstance(prompt, str):
            raise CheckpointError(f"corrupt job spec {path}: prompt is not a string")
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
                          _dumps_strict(cp, indent=1, sort_keys=True), durable=True)
            return cp

    def _job_id_from_spec(self, checkpoint_path: Path) -> str | None:
        spec_path = self.root / (checkpoint_path.stem + ".job.json")
        try:
            spec = _read_json_file(spec_path, "job spec")
        except (OSError, CheckpointError):
            return None
        if isinstance(spec, dict):
            job_id = spec.get("job_id")
            if not isinstance(job_id, str) and isinstance(spec.get("job"), dict):
                job_id = spec["job"].get("id")
            # Only trust a spec that actually belongs to this checkpoint
            # file; a planted spec naming another job must not make
            # recovery fail/resume that other job.
            if isinstance(job_id, str) and job_id \
                    and checkpoint_key(job_id) == checkpoint_path.stem:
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
                data = _read_json_file(path, "checkpoint")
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
