"""OpenCode CLI worker adapter — Zen free models as megacook workers.

The ``opencode/*`` models (DeepSeek V4.1 Flash Free, Big Pickle, Flint 1.1
Free, Iceman Free, Hy4.1 Flash Free, Nemotron 3.5 Lightning / Super VL, MiMo,
Muse Ember) are free only through the OpenCode client/CLI; the raw Zen API
answers 403 FreeTierError for them.  So megacook cannot route them through
``/v1/chat/completions`` — it runs them as ``opencode run`` worker processes
instead.  That is what this module is:

* :func:`run_worker` runs one prompt on one model as
  ``opencode run --format json --model opencode/<id>`` in a work directory and
  parses the JSON event stream for the answer, the session id, the token
  counts and the cost (0 on the free tier).
* :class:`WorkerPool` drains a JSONL job queue with up to
  ``max_concurrency`` workers at once, rotates across the Zen free models,
  backs the whole pool off on a rate limit (the free tier is a per-IP limit
  shared by every worker on the rig, not a per-model limit), retries a failed
  attempt on the next model, and records every attempt as a usage row in the
  router's own :class:`~megacook.store.Store` so ``megacook usage`` and
  ``/stats`` count the opencode workers alongside router calls.
* Each job is checkpointed mid-task (:mod:`megacook.worker_checkpoint`): the
  opencode session id, steps and tokens are written as events stream in, and a
  crash or killed worker is resumed with ``opencode run --session <id>`` in the
  same conversation instead of restarting the task.
* :class:`OpenCodeWorkerAdapter` implements the autoscaler's WorkerAdapter
  protocol (``queue_depth`` / ``current_workers`` / ``set_workers``) as an
  autoscaler plugin::

      [autoscaler.adapter]
      type = "plugin"
      plugin = "megacook.opencode_workers:OpenCodeWorkerAdapter"

  The pool reads the desired concurrency the adapter writes, so the autoscaler
  can grow and shrink the opencode swarm like any other worker fleet.

Queue format (one JSON object per line in ``opencode_workers.queue_file``,
default ``<state_dir>/opencode_queue.jsonl``)::

    {"id": "job-1", "prompt": "Reply with exactly: OK"}
    {"id": "job-2", "prompt_file": "prompts/task.md", "workdir": "/tmp/w"}
    {"id": "job-3", "prompt": "...", "model": "opencode/big-pickle", "out": "/tmp/a.md"}

``prompt_file`` is resolved relative to the queue file; ``workdir`` defaults to
``<state_dir>/opencode-jobs/<job-id>``; the answer is written to
``<workdir>/opencode-answer.md`` (and to ``out`` if given).

Dead-letter policy: a job whose run fails is re-queued (with ``_retries``
incremented and, after the first failure, a ``_not_before`` time so it is not
re-claimed before ``retry_backoff_seconds * 2**(retry-1)``, capped at
``backoff_max_seconds``) up to ``max_retries`` times.  The failure after the
last retry — or any permanent failure such as an unparseable queue line — is
*parked*: appended with its reason and attempt summary to
``dead_letter_file`` (default ``<state_dir>/opencode_dead_letter.jsonl``), never
dropped.  ``read_dead_letter()`` exposes the parked list (no prompts) on the
router's ``GET /v1/status``; a corrupt or unreadable dead-letter file is
reported as a :class:`DeadLetterError` (the status endpoint surfaces it under
``dead_letter.error``) instead of looking like an empty queue.
``requeue_dead_letter(job_id)`` moves one parked job back onto the queue with
its retry state reset.
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .privacy import kill_switch_any
from .private_fs import atomic_write_text
from .store import Store
from .worker_checkpoint import (
    CheckpointError, CheckpointStore, VERSION, ZERO_TOKENS, current_owner,
    kill_recorded_process, owner_alive, proc_start_time, same_process_alive,
)

log = logging.getLogger(__name__)

PROVIDER = "opencode"


class _ReentrantFileLock:
    """Exclusive lock on a lock file: reentrant in a thread, flock across processes.

    Queue mutations and the checkpoint transitions that decide claimability
    (claim, recover, retry handoff, terminal save) all serialise on the queue
    lock.  Holding the queue lock and then calling a helper that takes it
    again (e.g. recover() -> _prepend_job()) must not self-deadlock: flock on
    a second descriptor in the same process would block forever, so the
    outermost acquisition owns the flock and inner ones just bump a depth.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._rlock = threading.RLock()
        self._depth = 0
        self._fh = None

    def __enter__(self):
        self._rlock.acquire()
        try:
            if self._depth == 0:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fh = open(self.path, "a+")
                try:
                    os.chmod(self.path, 0o600)
                    fcntl.flock(fh, fcntl.LOCK_EX)
                except BaseException:
                    fh.close()
                    raise
                self._fh = fh
            self._depth += 1
        except BaseException:
            self._rlock.release()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self._depth -= 1
            if self._depth == 0 and self._fh is not None:
                fh, self._fh = self._fh, None
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                finally:
                    fh.close()
        finally:
            # A failed unlock or close must not leave the RLock held: other
            # threads waiting on this lock would hang forever.
            self._rlock.release()
        return False


_FILE_LOCKS: dict[str, _ReentrantFileLock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _file_lock(path) -> _ReentrantFileLock:
    """The process-wide lock for one lock file (shared by every pool/store)."""
    key = str(Path(path).expanduser().resolve())
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = _ReentrantFileLock(Path(key))
            _FILE_LOCKS[key] = lock
        return lock
LOCAL_PREFIX = "opencode/"

# The named free families first (Jarvis Calls 30 Dec: "DeepSeek Flash Free,
# Big Pickle, Flint, Iceman, Hy4.1, Nemotron"), then the rest of the live
# Zen free list in `opencode models`.  Slugs are verified against the live
# list at startup; this is a priority order, never a hardcoded allowlist.
DEFAULT_MODEL_PRIORITY = (
    "deepseek-v4.1-flash-free",
    "big-pickle",
    "flint-v1.1-free",
    "iceman-free",
    "hy4-flash-free",
    "nemotron-3.5-lightning-free",
    "nemotron-3.5-super-vl-free",
    "mimo-v2.6-flash-free",
    "muse-ember-1.1-free",
)

# A rate limit anywhere in the run (stdout events or stderr) means the shared
# per-IP Zen free bucket is exhausted: every model, not just this one, waits.
RATE_LIMIT_RE = re.compile(
    r"(?i)(\b429\b|rate[\s_-]?limit|too many requests|free[\s_-]?tier|quota exceeded|"
    r"usage limit|limit reached|try again later)"
)
# Terminal refusal text: opencode logs it and can then hang forever.  Only
# this text aborts a worker; transient lines like "ERROR 429 rate limit;
# retrying" are left to opencode's own retry loop (bounded by job timeout).
TERMINAL_QUOTA_RE = re.compile(
    r"(?i)(free[\s_-]?usage\s+limit|free[\s_-]?tier|quota\s+exceeded|usage\s+limit\s+reached|limit\s+reached)"
)
RETRY_AFTER_RE = re.compile(r"(?i)retry[\s_-]?after[:\s=]+(\d+)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Hard ceilings for every retry/backoff quantity in this module.  A provider
# ``Retry-After`` is parsed from worker stderr, the persisted backoff comes
# from a state file, and the config values can be set by hand: none of them
# may stall the pool forever (unbounded/infinite delay, persisted across
# restarts) or disable backoff entirely (negative/NaN delay hammering a
# rate-limited free tier).  24h is the longest single wait; a still-limited
# pool simply backs off again, so liveness is preserved.
MAX_BACKOFF_SECONDS = 86400.0
MAX_RETRY_COUNT = 32
# Ceiling for persisted job/token counters: large enough for any real
# lifetime total, small enough that a poisoned state file (negative or
# thousands-of-digits values) can neither corrupt the counters nor crash
# the JSON state snapshot on write.
MAX_STATE_COUNT = 2 ** 63 - 1


def _bounded_seconds(value, default: float, *, maximum: float = MAX_BACKOFF_SECONDS,
                     allow_zero: bool = False) -> float:
    """Sanitise a config duration: finite, non-negative, at most ``maximum``.

    Invalid values (bool, string, NaN, negative) fall back to ``default``
    rather than disabling the wait; ``+inf``/huge values clamp to
    ``maximum``.  Zero means "use the default" unless ``allow_zero`` (the
    historical semantics for ``retry_backoff_seconds``).
    """
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return default
    try:
        seconds = float(value)
    except OverflowError:
        # A huge int overflows float(); clamp a positive one to the
        # ceiling like +inf, and treat a negative one as invalid.
        return maximum if isinstance(value, int) and value > 0 else default
    except (TypeError, ValueError):
        return default
    if math.isnan(seconds) or seconds < 0:
        return default
    if seconds == 0:
        return 0.0 if allow_zero else default
    return min(seconds, maximum)


def _bounded_count(value, default: int, *, minimum: int,
                   allow_zero: bool = False) -> int:
    """Sanitise a retry/attempt count: an int in ``[minimum, MAX_RETRY_COUNT]``.

    Invalid values (bool, string, NaN, inf, negative) fall back to
    ``default`` rather than clamping to the minimum (a negative
    ``max_retries`` must not silently become 0); huge values clamp instead
    of unbounding the retry loop.  Zero means "use the default" unless
    ``allow_zero`` (``max_retries = 0`` parks immediately).
    """
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return default
    try:
        number = float(value)
    except OverflowError:
        # A huge int overflows float(); a positive one is still a count,
        # just clamp it, and a negative one is invalid like any negative.
        if isinstance(value, int) and value > 0:
            return MAX_RETRY_COUNT
        return default
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number) or number < 0:
        return default
    count = int(number)
    if count == 0 and not allow_zero:
        return default
    return max(minimum, min(count, MAX_RETRY_COUNT))


def _sanitised_retry_after(value) -> float | None:
    """A provider ``Retry-After`` as finite seconds in ``(0, MAX_BACKOFF_SECONDS]``.

    Anything else (None, bool, string, NaN, inf, non-positive) is ``None`` so
    the caller falls back to its exponential delay instead of waiting
    forever or not at all.  A huge positive int clamps to the ceiling
    instead of overflowing ``float()`` into the fallback.
    """
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return MAX_BACKOFF_SECONDS if isinstance(value, int) and value > 0 else None
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(seconds, MAX_BACKOFF_SECONDS)


def _parse_retry_after(text: str) -> float | None:
    """Extract a bounded ``retry-after: <seconds>`` from worker output.

    The digit run is provider-controlled and unbounded: converting it with
    ``float()`` yields ``inf`` past ~309 digits (and ``int()`` raises past
    the interpreter digit limit), so anything with more digits than the
    ceiling needs is the ceiling.
    """
    match = RETRY_AFTER_RE.search(text)
    if not match:
        return None
    digits = match.group(1).lstrip("0")
    if not digits:
        return None
    if len(digits) > len(str(int(MAX_BACKOFF_SECONDS))):
        return MAX_BACKOFF_SECONDS
    return min(float(digits), MAX_BACKOFF_SECONDS)


SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")

# Sent with ``--session <id>`` after a crash/restart or a killed worker:
# opencode keeps the whole conversation in the session, so the continuation
# only needs to say what happened and that the task is not finished.
CONTINUE_PROMPT = (
    "Your previous turn on this task was interrupted mid-run by a crash or restart. "
    "The conversation and every file you already changed are intact. "
    "Continue the task from where you stopped; do not start over or repeat steps "
    "that already succeeded. When the task is finished, give your final answer."
)

ANSWER_FILE = "opencode-answer.md"
JOBS_FILE = "opencode_jobs.jsonl"
STATE_FILE = "opencode_workers.json"
DESIRED_FILE = "opencode_workers.desired"
DEFAULT_QUEUE_FILE = "opencode_queue.jsonl"
DEFAULT_DEAD_LETTER_FILE = "opencode_dead_letter.jsonl"
DEAD_LETTER_REASON_CHARS = 300


class DeadLetterError(RuntimeError):
    """The dead-letter file cannot be read, is corrupt, or a settle/requeue failed."""


def dead_letter_path(cfg: dict) -> Path:
    """Resolve the dead-letter JSONL path from the config (same default as the pool)."""
    oc = cfg.get("opencode_workers") or {}
    raw = oc.get("dead_letter_file")
    if isinstance(raw, str) and raw.strip():
        return Path(raw.strip()).expanduser()
    state_dir = (cfg.get("server") or {}).get("state_dir") or "~/.local/state/megacook"
    return Path(state_dir).expanduser() / DEFAULT_DEAD_LETTER_FILE


def public_dead_letter_item(entry: dict) -> dict:
    """Dashboard-safe view of one parked job: no prompt, no job payload."""
    raw_attempts = entry.get("attempts")
    attempts: list = raw_attempts if isinstance(raw_attempts, list) else []
    models = []
    for attempt in attempts:
        if isinstance(attempt, dict) and isinstance(attempt.get("model"), str):
            models.append(attempt["model"])
    retries = entry.get("retries")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        retries = 0
    failed_at = entry.get("failed_at")
    if isinstance(failed_at, bool) or not isinstance(failed_at, (int, float)):
        failed_at = None
    return {
        "job_id": str(entry.get("job_id") or ""),
        "retries": retries,
        "reason": str(entry.get("reason") or "")[:DEAD_LETTER_REASON_CHARS],
        "failed_at": failed_at,
        "attempts": len(attempts),
        "models": models[:20],
    }


def _read_dead_letter_entries(path: Path) -> list[dict]:
    """Parse every entry in the dead-letter JSONL, raising on any unreadable/corrupt line.

    A missing file is an empty dead-letter queue; any other I/O error or a line
    that is not a JSON object raises :class:`DeadLetterError` so an unreadable
    dead-letter file is never mistaken for an empty one.  Bytes that are not
    valid UTF-8 are decoded with replacement so they surface as corrupt JSON
    rather than a bare ``UnicodeDecodeError``.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = list(fh)
    except FileNotFoundError:
        return []
    except OSError as e:
        raise DeadLetterError(f"cannot read dead-letter file {path}: {e}") from e
    entries: list[dict] = []
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as e:
            raise DeadLetterError(
                f"dead-letter file {path} is corrupt at line {lineno}: invalid JSON") from e
        if not isinstance(entry, dict):
            raise DeadLetterError(
                f"dead-letter file {path} is corrupt at line {lineno}: expected a JSON object")
        entries.append(entry)
    return entries


def read_dead_letter(cfg: dict, limit: int = 20) -> dict:
    """Read-only dead-letter summary for the status endpoint, newest first.

    A missing file is reported as an empty summary; an unreadable or corrupt
    file raises :class:`DeadLetterError` instead of masquerading as empty.  The
    count is the number of entries and the items are capped at ``limit``.
    """
    path = dead_letter_path(cfg)
    entries = _read_dead_letter_entries(path)
    recent = entries[-max(0, int(limit)):] if limit else []
    items = [public_dead_letter_item(e) for e in reversed(recent)]
    return {"file": str(path), "count": len(entries), "items": items}


# Worker output can be large; keep the per-job event journal bounded by
# rotating it to <name>.1 once it exceeds this size (owner-only 0600).
EVENT_LOG_MAX_BYTES = 8 * 1024 * 1024


class OpenCodeWorkerError(ValueError):
    """Configuration or environment problem with the opencode worker adapter."""


@dataclass
class WorkerResult:
    model: str
    success: bool
    rc: int | None
    seconds: float
    text: str = ""
    tokens: dict = field(default_factory=dict)
    cost: float = 0.0
    session_id: str | None = None
    error: str | None = None
    rate_limited: bool = False
    retry_after: float | None = None
    timed_out: bool = False
    started: float = 0.0
    steps: int = 0
    resumed: bool = False

    def to_dict(self) -> dict:
        return {
            "model": self.model, "success": self.success, "rc": self.rc,
            "seconds": self.seconds, "text": self.text, "tokens": self.tokens,
            "cost": self.cost, "session_id": self.session_id, "error": self.error,
            "rate_limited": self.rate_limited, "retry_after": self.retry_after,
            "timed_out": self.timed_out, "started": self.started,
            "steps": self.steps, "resumed": self.resumed,
        }


# --------------------------------------------------------------------------- models

def discover_models(opencode_bin: str = "opencode", *, timeout: float = 30.0,
                    env: dict | None = None) -> list[str]:
    """Return the live ``opencode/<id>`` (Zen free) model slugs, without prefix."""
    try:
        proc = subprocess.run(
            [opencode_bin, "models"], capture_output=True, text=True, timeout=timeout,
            env=_clean_env(env),
        )
    except FileNotFoundError as e:
        raise OpenCodeWorkerError(f"opencode binary not found: {opencode_bin!r}") from e
    except (OSError, subprocess.TimeoutExpired) as e:
        raise OpenCodeWorkerError(f"cannot run `{opencode_bin} models`: {e}") from e
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:300]
        raise OpenCodeWorkerError(f"`{opencode_bin} models` exited {proc.returncode}: {detail}")
    slugs: list[str] = []
    for raw in proc.stdout.splitlines():
        line = ANSI_RE.sub("", raw).strip()
        if line.startswith(LOCAL_PREFIX) and len(line) > len(LOCAL_PREFIX):
            slug = line[len(LOCAL_PREFIX):].strip()
            if slug and slug not in slugs:
                slugs.append(slug)
    return slugs


def resolve_models(configured=(), discovered: list[str] | None = None,
                   opencode_bin: str = "opencode") -> list[str]:
    """Resolve the Zen free model list.

    ``configured`` (``[opencode_workers] models``) must name only live
    ``opencode/*`` models that ``opencode models`` actually lists.  Anything
    else — including an ``opencode-go/*`` id, which is metered against the
    subscription — is refused: this adapter runs the Zen free tier only.
    """
    if discovered is None:
        discovered = discover_models(opencode_bin)
    if not discovered:
        raise OpenCodeWorkerError(
            "`opencode models` listed no opencode/* (Zen free) models; refusing to start workers")
    if configured:
        picked: list[str] = []
        for raw in configured:
            if not isinstance(raw, str) or not raw.startswith(LOCAL_PREFIX) \
                    or len(raw) <= len(LOCAL_PREFIX) or "/" in raw[len(LOCAL_PREFIX):]:
                raise OpenCodeWorkerError(
                    f"model {raw!r} must be an 'opencode/<id>' Zen free model id "
                    "(this adapter never runs metered opencode-go models)")
            slug = raw[len(LOCAL_PREFIX):]
            if slug not in discovered:
                raise OpenCodeWorkerError(
                    f"model {raw!r} is not in the live `opencode models` Zen free list "
                    f"({', '.join(discovered[:12])})")
            if raw not in picked:
                picked.append(raw)
        return picked
    ordered = [LOCAL_PREFIX + s for s in DEFAULT_MODEL_PRIORITY if s in discovered]
    ordered += [LOCAL_PREFIX + s for s in discovered if LOCAL_PREFIX + s not in ordered]
    return ordered


# --------------------------------------------------------------------------- one run

def _clean_env(env: dict | None = None) -> dict:
    base = dict(os.environ if env is None else env)
    # The Hermes agent shell exports a PYTHONPATH that breaks venvs and is not
    # needed by the CLI; never hand it (or router provider secrets) to a worker.
    base.pop("PYTHONPATH", None)
    for name in list(base):
        if name.startswith(("MEGACOOK_", "HERMES_", "BIGZ_", "GH_", "GITHUB_", "ZENITH_")) \
                or name == "OPENCODE_GO_API_KEY":
            base.pop(name, None)
    return base


def parse_events(stdout: str) -> dict:
    """Parse ``opencode run --format json`` output into answer/tokens/cost."""
    parts: list[str] = []
    tokens = {"total": 0, "input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0
    session = None
    errors: list[str] = []
    steps = 0
    for raw in (stdout or "").splitlines():
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):  # pragma: no cover - defensive
            continue
        kind = event.get("type")
        part_raw = event.get("part")
        part: dict = part_raw if isinstance(part_raw, dict) else {}
        if kind == "text":
            text = part.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        elif kind == "step_finish":
            steps += 1
            tok_raw = part.get("tokens")
            tok: dict = tok_raw if isinstance(tok_raw, dict) else {}
            for key in ("total", "input", "output", "reasoning"):
                value = tok.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    tokens[key] += int(value)
            cache_raw = tok.get("cache")
            cache: dict = cache_raw if isinstance(cache_raw, dict) else {}
            for key in ("read", "write"):
                value = cache.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    tokens[f"cache_{key}"] += int(value)
            value = part.get("cost")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cost += float(value)
        elif kind == "error":
            err_raw = event.get("error")
            if isinstance(err_raw, dict):
                data = err_raw.get("data") if isinstance(err_raw.get("data"), dict) else {}
                err = err_raw.get("message") or data.get("message") \
                    or err_raw.get("name") or json.dumps(err_raw)[:200]
            else:
                err = err_raw
            errors.append(str(err)[:400])
        if session is None and event.get("sessionID"):
            session = str(event["sessionID"])
    if tokens["total"] == 0 and (tokens["input"] or tokens["output"]):
        tokens["total"] = tokens["input"] + tokens["output"]
    return {"text": "\n".join(parts).strip(), "tokens": tokens, "cost": cost,
            "session_id": session, "errors": errors, "steps": steps}


def _rate_limit_line(line: str) -> str | None:
    """Return the error text if one streamed output line reports a rate limit.

    ``opencode run --format json`` emits one JSON event per stdout line; only
    ``error`` events are inspected there, because a successful answer may
    legitimately mention "usage limit" in its text and must not be aborted.
    Non-JSON lines (opencode's stderr log lines, plain CLI errors) are matched
    directly.
    """
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            event = json.loads(stripped)
        except ValueError:
            event = None
        if isinstance(event, dict):
            if event.get("type") != "error":
                return None
            blob = json.dumps(event)
            return blob[:400] if RATE_LIMIT_RE.search(blob) else None
    return stripped[:400] if RATE_LIMIT_RE.search(stripped) else None


def _is_terminal_quota(text: str) -> bool:
    """True for a terminal quota refusal that warrants aborting the worker.

    Transient retry-in-progress lines (``429 rate limit; retrying``) and bare
    ``429`` errors are NOT terminal: opencode backs off and finishes on its
    own, so killing the worker then would discard a valid answer.
    """
    return bool(TERMINAL_QUOTA_RE.search(text))


def _has_rate_limit(out: str, err: str) -> bool:
    """True if any completed stream line (or stderr) reports a rate limit."""
    for chunk in (out, err):
        for line in (chunk or "").splitlines():
            if _rate_limit_line(line) is not None:
                return True
    return False


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL a worker process and every child in its process group."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except OSError:  # pragma: no cover - already gone
            pass


def sandbox_argv(opencode_bin: str, inner: list[str], workdir, *, home=None,
                 auth_file=None, bwrap: str = "bwrap", env: dict | None = None) -> list[str]:
    """Wrap a worker command in the bubblewrap sandbox used by selfbuild workers.

    The worker is an LLM agent with tool access, so it must not run same-UID
    with the rig's home directory visible: ``$HOME`` is masked by a tmpfs
    (no ``~/.hermes/.env``, ``~/.ssh``, ``~/.config/megacook/env``), ``/run``
    is masked (no user D-Bus), the environment is cleared, and only the job
    workdir is writable.  The worker binary, its ``auth.json`` and any explicit
    ``env`` values are rebound after the masks because the model call needs them.
    """
    from .selfbuild.sandbox import (
        SandboxError, bwrap_argv, default_auth_file, opencode_realpath,
        resolve_home, sandbox_available, validate_workdir,
    )

    home_path = resolve_home(home)
    try:
        work = validate_workdir(workdir, home=home_path)
    except SandboxError as e:
        raise OpenCodeWorkerError(str(e)) from e
    if not sandbox_available(bwrap):
        raise OpenCodeWorkerError(
            "bwrap is not installed; refusing to run an unsandboxed opencode worker "
            "(pass sandbox=False to override)")
    try:
        binary = opencode_realpath(opencode_bin)
    except SandboxError as e:  # binary missing: let the caller report it
        raise OpenCodeWorkerError(str(e)) from e
    auth = Path(auth_file).expanduser() if auth_file else default_auth_file(home_path)
    ro_files = [(str(binary), str(binary))]
    if auth.exists():
        ro_files.append((str(auth), str(auth)))
    # Only an explicit caller-supplied mapping is forwarded (via --setenv); with
    # env=None the child sees just PATH/HOME/TMPDIR/LANG, never the host env.
    forwarded = {str(k): str(v) for k, v in (env or {}).items()
                 if k not in ("PATH", "HOME", "TMPDIR", "LANG")}
    return bwrap_argv([str(binary)] + list(inner[1:]), workdir=str(work), home=str(home_path),
                      ro_files=ro_files, bwrap=bwrap, env=forwarded)


def _parse_event_line(line: str) -> dict | None:
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        event = json.loads(text)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


class _EventJournal:
    """Owner-only, bounded event journal for one running worker.

    The journal holds full worker output, so it is created/opened 0600 (and an
    existing loose file is tightened).  When it would exceed ``max_bytes`` it
    rotates to ``<path>.1`` (one generation kept), keeping disk use bounded.
    """

    def __init__(self, path, max_bytes: int | None = None):
        self.path = Path(path)
        self.max_bytes = int(max_bytes or EVENT_LOG_MAX_BYTES)
        self._lock = threading.Lock()
        self._fh = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._open()

    def _open(self) -> None:
        fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except OSError:  # pragma: no cover - best effort
            pass
        self._fh = os.fdopen(fd, "a", encoding="utf-8")

    def write(self, line: str) -> None:
        with self._lock:
            try:
                fh = self._fh
                if fh is None:
                    return
                size = os.fstat(fh.fileno()).st_size
                if self.max_bytes > 0 and size > 0 \
                        and size + len(line.encode("utf-8")) > self.max_bytes:
                    try:
                        fh.close()
                    finally:
                        self._fh = None
                    rotated = self.path.with_name(self.path.name + ".1")
                    try:
                        os.replace(self.path, rotated)
                    except OSError:
                        pass
                    self._open()
                    fh = self._fh
                    if fh is None:  # pragma: no cover - defensive
                        return
                fh.write(line)
                fh.flush()
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None


def run_worker(model: str, prompt: str, workdir, *, opencode_bin: str = "opencode",
               timeout: float = 900.0, env: dict | None = None, cfg: dict | None = None,
               answer_file: str | None = None, clock=time.time, sandbox: bool = True,
               home=None, auth_file=None, bwrap: str = "bwrap",
               session_id: str | None = None, continue_prompt: str | None = None,
               event_log: str | None = None, event_log_max_bytes: int | None = None,
               on_event=None, on_spawn=None) -> WorkerResult:
    """Run one prompt as one ``opencode run`` worker process.

    ``session_id`` resumes an existing opencode session with ``--session <id>``
    (the continuation message is ``continue_prompt`` when given, else
    ``prompt``) instead of starting a new conversation; the worker pool passes
    the session recorded in a job checkpoint so a killed worker continues its
    own task.

    ``event_log`` receives every stdout line appended and flushed as it
    arrives (0600, rotated at ``event_log_max_bytes``); ``on_event(event,
    line)`` is called for each JSON event line while the worker runs (the pool
    checkpoints the session id and step count from these); ``on_spawn(pid)``
    is called once right after the child starts.

    ``sandbox`` (default on) runs the worker inside bubblewrap with a masked
    ``$HOME`` and a cleared environment; if bwrap is unavailable the job fails
    closed instead of running with the host home directory readable.
    """
    if cfg is None:
        # Lazy-load so a direct caller still honours the configured
        # security.kill_switch_path.  No config at the default path is benign
        # (defaults only); any other load failure fails closed rather than running
        # without knowing the operator's custom path.
        try:
            from . import config as _config
            cfg = _config.load_optional()
        except Exception as e:
            return WorkerResult(
                model=model, success=False, rc=None, seconds=0.0,
                error=f"kill switch check failed: cannot load config ({e}); "
                      f"refusing to run a worker",
                started=time.time())
    if kill_switch_any(cfg):
        return WorkerResult(model=model, success=False, rc=None, seconds=0.0,
                            error="kill switch is active: refusing to run a worker",
                            started=time.time())
    if not model.startswith(LOCAL_PREFIX) or "/" in model[len(LOCAL_PREFIX):]:
        raise OpenCodeWorkerError(f"model {model!r} is not an 'opencode/<id>' Zen free model id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise OpenCodeWorkerError("prompt must be a non-empty string")
    if len(prompt) > 100_000:
        raise OpenCodeWorkerError(f"prompt is {len(prompt)} chars; argv limit is 100000")
    if session_id is not None:
        if not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
            raise OpenCodeWorkerError(f"invalid opencode session id {session_id!r}")
    message = continue_prompt if (session_id and isinstance(continue_prompt, str)
                                  and continue_prompt.strip()) else prompt
    if len(message) > 100_000:
        raise OpenCodeWorkerError(f"prompt is {len(message)} chars; argv limit is 100000")
    workdir = Path(workdir).expanduser()
    started = clock()
    t0 = time.monotonic()
    if sandbox:
        try:
            from .selfbuild.sandbox import SandboxError, validate_workdir
            workdir = validate_workdir(workdir, home=home)
        except SandboxError as e:
            return WorkerResult(model=model, success=False, rc=None,
                                seconds=round(time.monotonic() - t0, 3), error=str(e),
                                started=started)
    workdir.mkdir(parents=True, exist_ok=True)
    child_env = _clean_env(env)
    args = [opencode_bin, "run", "--format", "json", "--model", model]
    if session_id:
        args += ["--session", session_id]
    args.append(message)
    if sandbox:
        try:
            # env=None means "no explicit mapping": forward NOTHING via
            # --setenv.  Forwarding child_env (a copy of the host environment)
            # would undo bwrap's --clearenv and leak every host secret.
            forwarded = None if env is None else _clean_env(env)
            args = sandbox_argv(opencode_bin, args, workdir, home=home, auth_file=auth_file,
                                bwrap=bwrap, env=forwarded)
        except OpenCodeWorkerError as e:
            return WorkerResult(model=model, success=False, rc=None,
                                seconds=round(time.monotonic() - t0, 3), error=str(e),
                                started=started)
        # bwrap itself needs no host environment; keep its own env minimal too.
        child_env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")}
    try:
        proc = subprocess.Popen(
            args, cwd=str(workdir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, env=child_env, start_new_session=True,
        )
    except FileNotFoundError as e:
        return WorkerResult(model=model, success=False, rc=None,
                            seconds=round(time.monotonic() - t0, 3),
                            error=f"opencode binary not found: {opencode_bin!r}", started=started)
    except OSError as e:  # pragma: no cover - defensive
        return WorkerResult(model=model, success=False, rc=None,
                            seconds=round(time.monotonic() - t0, 3),
                            error=f"cannot start opencode: {e}", started=started)
    if on_spawn is not None:
        try:
            on_spawn(proc.pid)
        except Exception:  # noqa: BLE001 - a progress callback must not orphan the worker
            log.warning("opencode on_spawn callback failed", exc_info=True)

    # Stream both pipes while the worker runs: every line is journaled and
    # every JSON event is handed to ``on_event`` immediately, so a crash of the
    # pool (or a kill of this worker) leaves an accurate checkpoint behind.
    out_lines: list[str] = []
    err_lines: list[str] = []
    journal = None
    if event_log:
        try:
            journal = _EventJournal(event_log, event_log_max_bytes)
        except OSError:
            log.warning("cannot open event log %s", event_log, exc_info=True)
            journal = None

    timed_out = False
    rate_limit_abort = False
    abort_state: dict[str, str | None] = {"error": None}
    watch = threading.Event()

    def _pump(stream, sink, callback):
        try:
            for line in iter(stream.readline, ""):
                sink.append(line)
                if journal is not None:
                    journal.write(line)
                if callback is not None:
                    event = _parse_event_line(line)
                    if event is not None:
                        try:
                            callback(event, line)
                        except Exception:  # noqa: BLE001 - callback errors never kill the worker
                            log.warning("opencode event callback failed", exc_info=True)
                if not watch.is_set():
                    hit = _rate_limit_line(line)
                    if (hit is not None and _is_terminal_quota(hit)
                            and abort_state["error"] is None):
                        abort_state["error"] = hit
                        watch.set()
        except (OSError, ValueError):  # stream closed during shutdown
            pass
        finally:
            try:
                stream.close()
            except OSError:  # pragma: no cover - defensive
                pass

    # Pipeline stdout/stderr live instead of waiting for process exit: on a
    # "Free usage limit reached" refusal opencode logs the error (stderr) and
    # emits an error event (stdout), then can hang forever.  The pool must see
    # the rate limit immediately to cool down, not after job_timeout_seconds.
    readers = [
        threading.Thread(target=_pump, args=(proc.stdout, out_lines, on_event),
                         name="opencode-stdout", daemon=True),
        threading.Thread(target=_pump, args=(proc.stderr, err_lines, None),
                         name="opencode-stderr", daemon=True),
    ]
    for reader in readers:
        reader.start()
    deadline = time.monotonic() + max(0.0, timeout)
    rc: int | None = None
    try:
        while True:
            # Poll first: a child that already exited produced a completed
            # result, even if it logged a transient "429 rate limit; retrying"
            # line along the way.  Killing it would discard the answer.
            rc = proc.poll()
            if rc is not None:
                break
            if watch.is_set():
                # A terminal quota refusal was logged; opencode may hang after
                # it, so give the child a brief moment to exit cleanly before
                # killing it.  Transient "429 ... retrying" lines never set
                # watch: the child is left alone to finish its retry backoff
                # (bounded by job timeout).
                grace_until = min(deadline, time.monotonic() + 0.25)
                while rc is None and time.monotonic() < grace_until:
                    time.sleep(0.01)
                    rc = proc.poll()
                if rc is not None:
                    break
                _kill_group(proc)
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                    rc = -9
                # Only a child that did not finish successfully is aborted;
                # one that exited 0 in the race window keeps its success.
                if rc != 0:
                    rate_limit_abort = True
                    rc = -9
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                _kill_group(proc)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                    pass
                rc = -9
                break
            # short wait so a streamed error aborts the child promptly
            watch.wait(min(remaining, 0.05))
    finally:
        join_deadline = time.monotonic() + 5.0
        for reader in readers:
            reader.join(timeout=max(0.0, join_deadline - time.monotonic()))
        if journal is not None:
            journal.close()
    out = "".join(out_lines)
    err = "".join(err_lines)
    seconds = round(time.monotonic() - t0, 3)
    parsed = parse_events(out)
    text = parsed["text"]
    combined = f"{out or ''}\n{err or ''}"
    success = (rc == 0 and not timed_out and bool(text))
    # A completed, successful job is never rate-limited for pool purposes: the
    # retry log line it emitted is historical, and cooling the provider would
    # stall the queue over a job that already succeeded.
    rate_limited = bool(not success and (rate_limit_abort or _has_rate_limit(out, err)))
    retry_after = _parse_retry_after(combined)
    error = parsed["errors"][0] if parsed["errors"] else None
    if rate_limit_abort and not error:
        error = abort_state["error"]
    if timed_out:
        error = f"timeout after {timeout:g}s"
    elif rc != 0 and not error:
        error = ((err or "").strip() or (out or "").strip() or f"exit {rc}")[-400:]
    elif rc == 0 and not text and not error:
        error = "empty answer"
    if answer_file:
        path = Path(answer_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_private(path, text if success else (error or ""))
    return WorkerResult(
        model=model, success=success, rc=rc, seconds=seconds, text=text[:20000],
        tokens=parsed["tokens"], cost=parsed["cost"], session_id=parsed["session_id"],
        error=None if success and not parsed["errors"] else (error or (parsed["errors"][0] if parsed["errors"] else None)),
        rate_limited=rate_limited, retry_after=retry_after, timed_out=timed_out,
        started=started, steps=parsed["steps"], resumed=bool(session_id),
    )


def atomic_write_private(path: Path, text: str) -> None:
    """Backward-compatible alias for :func:`megacook.private_fs.atomic_write_text`."""
    atomic_write_text(path, text, mkdir=True)


# --------------------------------------------------------------------------- pool

class WorkerPool:
    """Drain a JSONL job queue with ``opencode run`` workers on Zen free models.

    ``runner``, ``sleep`` and ``clock`` are injectable so the tests can prove
    rotation, backoff and concurrency without touching the network.
    """

    def __init__(self, cfg: dict | None = None, store: Store | None = None, *,
                 runner=None, discover=discover_models, sleep=time.sleep,
                 clock=time.time, env: dict | None = None):
        if not cfg:
            # Direct construction without a config must not run ungated:
            # adopt the on-disk config (incl. security.kill_switch_path),
            # and refuse if there is none or it cannot be loaded.
            try:
                from . import config as _config
                cfg = _config.load_optional()
            except Exception as e:
                raise OpenCodeWorkerError(
                    f"kill switch check failed: cannot load config ({e}); "
                    f"refusing to start a worker pool") from e
            if not cfg:
                raise OpenCodeWorkerError(
                    "WorkerPool needs a config: none was passed and no "
                    "config file is installed")
        self.cfg = cfg
        self.store = store
        self.oc = cfg.get("opencode_workers") or {}
        self.state_dir = Path(cfg["server"]["state_dir"]).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.queue_file = Path(self.oc.get("queue_file") or self.state_dir / DEFAULT_QUEUE_FILE).expanduser()
        self.dead_letter_file = dead_letter_path(cfg)
        self.jobs_file = self.state_dir / JOBS_FILE
        self.state_file = self.state_dir / STATE_FILE
        self.desired_file = self.state_dir / DESIRED_FILE
        self.bin = self.oc.get("bin") or "opencode"
        self.max_concurrency = int(self.oc.get("max_concurrency") or 8)
        self.job_timeout = float(self.oc.get("job_timeout_seconds") or 900)
        self.max_attempts = _bounded_count(self.oc.get("max_attempts"), 2, minimum=1)
        self.max_retries = _bounded_count(self.oc.get("max_retries", 3), 3,
                                          minimum=0, allow_zero=True)
        self.retry_backoff = _bounded_seconds(
            self.oc.get("retry_backoff_seconds", 30), 30.0, allow_zero=True)
        self.events_max_bytes = int(self.oc.get("events_max_bytes") or EVENT_LOG_MAX_BYTES)
        self.checkpoint_dir = Path(
            self.oc.get("checkpoint_dir") or self.state_dir / "opencode-checkpoints"
        ).expanduser()
        self.checkpoints = CheckpointStore(self.checkpoint_dir)
        self.instance_id = uuid.uuid4().hex
        self._owner_info = current_owner(self.instance_id)
        self.backoff_base = _bounded_seconds(self.oc.get("backoff_base_seconds"), 30.0)
        self.backoff_max = _bounded_seconds(self.oc.get("backoff_max_seconds"), 600.0)
        self.poll_seconds = _bounded_seconds(self.oc.get("poll_seconds"), 2.0,
                                             maximum=3600.0)
        # How often the in-flight wait loop rewrites the state snapshot so its
        # `updated` timestamp never goes stale during a long job (the adapter
        # treats a snapshot older than 180 s as zero live workers).
        self.state_refresh = _bounded_seconds(
            self.oc.get("state_refresh_seconds"), 5.0, maximum=3600.0)
        self.retry_delay = _bounded_seconds(self.oc.get("retry_delay_seconds"), 1.0,
                                            maximum=3600.0)
        self._runner = runner or (lambda model, prompt, workdir, **kw: run_worker(
            model, prompt, workdir, opencode_bin=self.bin, timeout=self.job_timeout,
            env=env, cfg=self.cfg, **kw))
        self._discover = discover
        self._sleep = sleep
        self._clock = clock
        self.env = env
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()  # serialises snapshot/jobs file writes across worker threads
        self._models: list[str] | None = None
        self._rr = 0
        self._backoff_until = 0.0
        self._rate_limit_streak = 0
        self._inflight: dict[str, dict] = {}
        self._tokens = {"prompt": 0, "completion": 0, "total": 0, "reasoning": 0, "cached": 0}
        self._jobs = {"done": 0, "failed": 0}
        self._model_stats: dict[str, dict] = {}
        self._loaded_state = False

    # -- state files -------------------------------------------------------

    @property
    def models(self) -> list[str]:
        if self._models is None:
            with self._lock:
                if self._models is None:
                    discovered = self._discover(self.bin)
                    self._models = resolve_models(self.oc.get("models") or (), discovered)
        return self._models

    def _load_state(self) -> None:
        if self._loaded_state:
            return
        self._loaded_state = True
        try:
            state = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(state, dict):
            return

        def state_int(value) -> int:
            # Persisted counters are non-negative by construction; a
            # poisoned negative or huge value clamps into
            # [0, MAX_STATE_COUNT] instead of corrupting the counters or
            # crashing a later state-snapshot write.  Comparisons happen
            # before any float()/int() conversion, so huge ints are safe.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return 0
            if isinstance(value, float) and not math.isfinite(value):
                return 0
            if value <= 0:
                return 0
            if value >= MAX_STATE_COUNT:
                return MAX_STATE_COUNT
            return int(value)

        # The persisted backoff is trusted across restarts, so clamp it to
        # at most one backoff_max window from now: a poisoned or stale
        # far-future (or infinite) value must not stall the pool forever,
        # and a malformed one must not crash the load.  The lower bound
        # matters too: a huge negative int survives min() unchanged and
        # then raises OverflowError in float(), persistently preventing
        # pool startup until the state file is deleted by hand.
        raw_until = state.get("backoff_until")
        if isinstance(raw_until, bool) or not isinstance(raw_until, (int, float)) \
                or (isinstance(raw_until, float) and math.isnan(raw_until)):
            self._backoff_until = 0.0
        else:
            # min()/max() against float bounds also tame huge ints and
            # +/-inf without converting them to float first.
            self._backoff_until = float(max(0.0, min(
                raw_until, self._clock() + self.backoff_max)))
        self._rate_limit_streak = max(0, min(state_int(state.get("rate_limit_streak")),
                                             MAX_RETRY_COUNT))
        jobs = state.get("jobs") if isinstance(state.get("jobs"), dict) else {}
        self._jobs = {"done": state_int(jobs.get("done")),
                      "failed": state_int(jobs.get("failed"))}
        tokens = state.get("tokens") if isinstance(state.get("tokens"), dict) else {}
        self._tokens = {**self._tokens,
                        **{k: state_int(v) for k, v in tokens.items()
                           if k in self._tokens}}
        by_model = state.get("by_model")
        # Only well-shaped per-model counters survive: a poisoned entry
        # (non-dict value, missing/non-int counters) must not crash the
        # summary/state-snapshot dict() copies or the _finish increments.
        self._model_stats = {
            model: {key: state_int(stats.get(key))
                    for key in ("ok", "failed", "rate_limited", "tokens")}
            for model, stats in by_model.items()
            if isinstance(model, str) and isinstance(stats, dict)
        } if isinstance(by_model, dict) else {}

    def _desired(self) -> int:
        """Desired concurrency: the adapter's desired file if fresh, else the config."""
        try:
            raw = json.loads(self.desired_file.read_text())
            value = raw.get("desired") if isinstance(raw, dict) else raw
            if isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and not (isinstance(value, float) and not math.isfinite(value)):
                ts = raw.get("ts", self._clock()) if isinstance(raw, dict) else self._clock()
                # Clamp before converting: a poisoned huge-int/inf ts or
                # desired value must not raise OverflowError on the drain
                # path.  An invalid ts means the file is not trusted.
                if isinstance(ts, (int, float)) and not isinstance(ts, bool) \
                        and not (isinstance(ts, float) and not math.isfinite(ts)):
                    now = self._clock()
                    fresh = float(max(now - 3601.0,
                                      min(ts, now + 3600.0))) >= now - 3600
                    if fresh:
                        return int(max(0, min(value, self.max_concurrency)))
        except (OSError, ValueError, TypeError, OverflowError):
            pass
        return self.max_concurrency

    def _write_state(self) -> None:
        with self._lock:
            snapshot = {
                "updated": self._clock(),
                "pid": os.getpid(),
                "desired": self._desired(),
                "running": len(self._inflight),
                "in_flight": sorted(self._inflight.keys()),
                "queue_depth": self.queue_depth(),
                "dead_letter_file": str(self.dead_letter_file),
                "backoff_until": self._backoff_until,
                "rate_limit_streak": self._rate_limit_streak,
                "jobs": dict(self._jobs),
                "tokens": dict(self._tokens),
                "by_model": {k: dict(v) for k, v in self._model_stats.items()},
                "models": list(self._models or []),
            }
        with self._state_lock:
            atomic_write_private(self.state_file, json.dumps(snapshot, indent=1))

    # -- queue -------------------------------------------------------------

    @staticmethod
    def _open_private_append(path: Path):
        """Open a JSONL file for append with 0600 permissions (prompts/errors are private)."""
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.chmod(path, 0o600)  # tighten a pre-existing file too
        except OSError:
            os.close(fd)
            raise
        return os.fdopen(fd, "a", encoding="utf-8")

    @staticmethod
    def _atomic_write_private(path: Path, text: str) -> None:
        """Backward-compatible alias for :func:`atomic_write_private`."""
        atomic_write_private(path, text)

    def _queue_lock(self) -> _ReentrantFileLock:
        """The queue lock every claim/recover/retry/terminal transition serialises on."""
        return _file_lock(self.queue_file.with_suffix(self.queue_file.suffix + ".lock"))

    @staticmethod
    def _is_retry_delivery(job: dict) -> bool:
        """True for a re-queued retry line (``settle_failure``), not a recovery.

        A retry is a fresh generation: it gets its own full attempt budget and
        must never inherit the failed attempt's checkpoint (attempts already
        at ``max_attempts`` would make the retry loop execute zero attempts
        and settle straight to dead-letter).
        """
        if not isinstance(job, dict) or job.get("_resume"):
            return False
        retries = job.get("_retries")
        return isinstance(retries, int) and not isinstance(retries, bool) and retries > 0

    @staticmethod
    def _append_jsonl(path: Path, obj: dict) -> None:
        """Append one JSON line under an exclusive flock (shared by queue and dead-letter)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_suffix(path.suffix + ".lock")
        with _file_lock(lock_path):
            with WorkerPool._open_private_append(path) as fh:
                fh.write(json.dumps(obj) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def enqueue(self, job: dict) -> dict:
        """Append one job to the queue file (the pool's only writer)."""
        if not isinstance(job, dict):
            raise OpenCodeWorkerError("job must be a JSON object")
        job = dict(job)
        job.setdefault("id", uuid.uuid4().hex[:12])
        self._append_jsonl(self.queue_file, job)
        return job

    def queue_depth(self) -> int:
        try:
            with open(self.queue_file, encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        except OSError:
            return 0

    def _due(self, job) -> bool:
        """A re-queued job carries ``_not_before``; skip it until that time."""
        if not isinstance(job, dict):
            return True
        not_before = job.get("_not_before")
        if isinstance(not_before, bool) or not isinstance(not_before, (int, float)):
            return True
        return float(not_before) <= self._clock()

    def claim_job(self) -> dict | None:
        """Pop the first due job (atomically, across threads and processes).

        Jobs waiting out their retry delay stay queued; an unparseable line is
        claimed so it can be parked with its reason instead of wedging the
        queue.  The claim checkpoint is written *before* the queue line is
        removed, under the same queue lock: a crash between the two leaves both
        a queue line and a ``claimed`` checkpoint, and :meth:`recover` dedupes
        them.
        """
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        job: dict | None = None
        before: dict | None = None
        claim_id = ""
        claimed_checkpoint = False
        with self._queue_lock():
            try:
                lines = self.queue_file.read_text(encoding="utf-8").splitlines(keepends=True)
            except FileNotFoundError:
                return None
            index = None
            raw = ""
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    candidate = json.loads(line)
                except ValueError:
                    index, raw = i, line
                    break
                if self._due(candidate):
                    index, raw = i, line
                    break
            if index is None:
                return None
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                job = parsed
                if parsed.get("id") is not None and not parsed.get("_checkpoint_error"):
                    try:
                        before = self.checkpoints.load_or_none(str(parsed["id"]))
                        if before is not None:
                            before = self._reconcile_queued_claim(
                                str(parsed["id"]), before)
                        # A retry delivery always starts a fresh generation; only
                        # a recovered (_resume) job carries its old checkpoint.
                        retry_delivery = self._is_retry_delivery(parsed)
                        self.checkpoints.claim(parsed, self._owner(), fresh=retry_delivery)
                        claim_id, claimed_checkpoint = str(parsed["id"]), True
                        if (before is not None and before.get("status") == "resumable"
                                and not retry_delivery):
                            # Recovered job whose queue line predates recovery:
                            # flag it so run_job continues the recorded session.
                            job["_resume"] = True
                    except CheckpointError as e:
                        # Corrupt/unsupported checkpoint: already quarantined.
                        # Fail the job loudly in run_job instead of silently
                        # treating it as fresh and re-running the prompt.
                        log.error("checkpoint for %s is unreadable; failing job: %s",
                                  parsed.get("id"), e)
                        job = {**parsed, "_checkpoint_error": str(e)}
                    except Exception:  # noqa: BLE001 - never lose a claim to checkpoint I/O
                        log.warning("could not write claim checkpoint for %s",
                                    parsed.get("id"), exc_info=True)
            removed = lines.pop(index)
            original_text = "".join(lines[:index]) + removed + "".join(lines[index:])
            try:
                # fsync the temp file before the replace and fsync the parent
                # directory afterwards (private_fs): a hand-rolled write here
                # could leave the whole pending queue truncated after a power
                # cut while the claim checkpoint already said "claimed".
                atomic_write_private(self.queue_file, "".join(lines))
            except BaseException:
                if claimed_checkpoint:
                    self._rollback_failed_claim(claim_id, before, original_text)
                raise
        if job is not None:
            return job
        return {"id": uuid.uuid4().hex[:12], "_invalid": raw[:200]}

    def _restore_claim_checkpoint(self, job_id: str, before: dict | None) -> None:
        """Undo a just-written claim checkpoint after the queue rewrite failed.

        ``claim()`` flips a resumable checkpoint to ``claimed`` before
        ``os.replace`` tries to rewrite the queue.  If that replace raises
        (ENOSPC/EIO) the job line survives, so restoring the previous
        checkpoint keeps its ``resumable`` status and session id for the next
        claim instead of silently dropping ``_resume`` and restarting the
        prompt from scratch.
        """
        try:
            self._write_restored_checkpoint(job_id, before)
        except Exception:  # noqa: BLE001 - a failed rollback must not mask the queue error
            log.warning("could not roll back claim checkpoint for %s", job_id, exc_info=True)

    def _write_restored_checkpoint(self, job_id: str, before: dict | None) -> None:
        """Durably restore ``before`` (or remove the fresh claim checkpoint)."""
        if before is not None:
            # The restore must be as durable as the claim it undoes: a
            # resumable checkpoint is not terminal, so save()'s default
            # would skip fsync and a power cut could keep the claimed copy.
            self.checkpoints.save(before, touch=False, durable=True)
        else:
            self._delete_claim_checkpoint(job_id)

    def _delete_claim_checkpoint(self, job_id: str) -> None:
        path = self.checkpoints.checkpoint_path(job_id)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        # Unlink is a directory change too; without the dir fsync a
        # power cut could bring the fresh claim checkpoint back.
        self._fsync_dir(path.parent)

    @staticmethod
    def _checkpoint_has_history(cp: dict) -> bool:
        return bool(cp.get("session_id") or cp.get("steps") or cp.get("attempts")
                    or cp.get("resumed"))

    def _reconcile_queued_claim(self, job_id: str, cp: dict) -> dict | None:
        """Drop a stale ``claimed`` checkpoint whose job is still queued.

        ``checkpoints.claim()`` writes ``claimed`` before the queue line is
        removed.  If a failure or crash prevented the rollback, the job would
        be both queued and claimed; that state is never valid while the line
        is still queued (a live claim owns a popped line).  Demote it to
        ``resumable`` when it has session history, or delete a fresh claim
        that never ran, so the queued job runs once and resumes cleanly.
        Called with the queue lock held on the selected job before claiming.
        """
        if cp.get("status") != "claimed":
            return cp
        if self._checkpoint_has_history(cp):
            return self.checkpoints.save(
                {**cp, "status": "resumable", "owner": None,
                 "heartbeat_at": time.time()}, durable=True)
        self._delete_claim_checkpoint(job_id)
        return None

    def _job_is_queued(self, job_id: str) -> bool | None:
        """Best-effort queued check for cleanup; None if the queue is unreadable."""
        try:
            return job_id in self._queued_job_ids()
        except BaseException:
            log.warning("could not probe queue for %s; reading it directly",
                        job_id, exc_info=True)
        try:
            text = self.queue_file.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return False
        except BaseException:
            return None
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and str(obj.get("id")) == job_id:
                return True
        return False

    def _queue_presence_durable(self, job_id: str) -> bool | None:
        """True only if the job line is queued and its rename is fsynced."""
        present = self._job_is_queued(job_id)
        if present is not True:
            return present
        try:
            self._fsync_dir(self.queue_file.parent)
        except BaseException:
            log.warning("could not fsync queue directory before trusting %s; "
                        "keeping claimed checkpoint", job_id, exc_info=True)
            return None
        return True

    def _rollback_failed_claim(self, claim_id: str, before: dict | None,
                               original_text: str) -> None:
        """Restore queue/checkpoint without letting cleanup errors escape.

        Never raises: the original queue error must surface, and one failing
        probe or restore inside cleanup must not leave the job both queued and
        claimed.  A queue line is only trusted after its directory is fsynced,
        so a crash cannot lose a line whose checkpoint was rolled back.
        """
        state = self._queue_presence_durable(claim_id)
        if state is True:
            self._restore_checkpoint_guarded(claim_id, before)
            return
        if state is None:
            log.warning("queue state for %s unknown after failed claim write; "
                        "keeping claimed checkpoint", claim_id)
            return
        try:
            atomic_write_private(self.queue_file, original_text)
        except BaseException:
            if self._queue_presence_durable(claim_id) is True:
                self._restore_checkpoint_guarded(claim_id, before)
            else:
                log.warning(
                    "queue write raised after replace and re-queue failed for %s; "
                    "keeping claimed checkpoint", claim_id, exc_info=True)
            return
        # The re-queue returned; still verify its presence is durable before
        # rolling back the claimed checkpoint.
        if self._queue_presence_durable(claim_id) is True:
            self._restore_checkpoint_guarded(claim_id, before)

    def _restore_checkpoint_guarded(self, job_id: str, before: dict | None) -> None:
        try:
            self._restore_claim_checkpoint(job_id, before)
            return
        except BaseException:
            log.warning("claim checkpoint restore raised for %s; retrying",
                        job_id, exc_info=True)
        try:
            self._write_restored_checkpoint(job_id, before)
        except BaseException:
            log.warning("claim checkpoint restore failed for %s; dropping queued "
                        "line instead to avoid queued+claimed", job_id, exc_info=True)
            self._drop_queued_job(job_id)

    def _drop_queued_job(self, job_id: str) -> None:
        """Remove one queued line under the held queue lock (last-resort cleanup)."""
        try:
            lines = self.queue_file.read_text(encoding="utf-8").splitlines(keepends=True)
        except BaseException:
            return
        kept: list[str] = []
        removed = False
        for line in lines:
            try:
                obj = json.loads(line)
            except ValueError:
                kept.append(line)
                continue
            if (isinstance(obj, dict) and str(obj.get("id")) == job_id
                    and not removed):
                removed = True
                continue
            kept.append(line)
        if not removed:
            return
        try:
            atomic_write_private(self.queue_file, "".join(kept))
        except BaseException:
            log.warning("could not drop queued line %s after failed rollback",
                        job_id, exc_info=True)

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    # -- dead-letter -------------------------------------------------------

    def dead_letter_count(self) -> int:
        """Number of parked jobs; raises DeadLetterError if the file is unreadable/corrupt."""
        return len(_read_dead_letter_entries(self.dead_letter_file))

    @staticmethod
    def _queued_ids(path: Path) -> set[str]:
        """Job ids currently present in the queue file (best-effort, skips bad lines)."""
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return set()
        ids: set[str] = set()
        for line in lines:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                ids.add(item["id"])
        return ids

    def requeue_dead_letter(self, job_id: str) -> dict | None:
        """Move one parked job back onto the queue with its retry state reset.

        Removes the matching dead-letter entry (under the dead-letter flock so
        two workers racing on the same job only one wins) and appends the job
        to the queue without ``_retries`` / ``_not_before`` / ``_last_error``.
        If the id is already queued (e.g. a crash between the queue append and
        the dead-letter replace, then a retry), the stale parked entry is dropped
        without appending the job a second time.  Returns the requeued job, or
        ``None`` when no parked entry has that id.
        """
        if not isinstance(job_id, str) or not job_id:
            raise OpenCodeWorkerError("job_id must be a non-empty string")
        path = self.dead_letter_file
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_suffix(path.suffix + ".lock")
        # Lock order is always queue lock -> dead-letter lock (settle_failure
        # parks while holding the queue lock), so requeue takes them the same
        # way to avoid a cross-process deadlock.
        with self._queue_lock():
            with _file_lock(lock_path):
                if not path.exists():
                    return None
                entries = _read_dead_letter_entries(path)
                matches = [e for e in entries if str(e.get("job_id") or "") == job_id]
                if not matches:
                    return None
                entry = matches[-1]
                raw_job = entry.get("job")
                if not isinstance(raw_job, dict):
                    raise DeadLetterError(
                        f"dead-letter entry for {job_id!r} has no job payload to requeue")
                job = {k: v for k, v in raw_job.items()
                       if k not in ("_retries", "_not_before", "_last_error")}
                job["id"] = job_id
                remaining = [e for e in entries
                             if str(e.get("job_id") or "") != job_id]
                tmp = path.with_name(
                    f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.chmod(tmp, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fd = -1
                        fh.write("".join(json.dumps(e) + "\n" for e in remaining))
                        fh.flush()
                        os.fsync(fh.fileno())
                    # Append to the queue before dropping the parked entry: a
                    # crash leaves a duplicate, never a lost job.  Re-running
                    # requeue is idempotent: an id already in the queue is not
                    # appended again, the stale parked entry is just dropped.
                    if job_id not in self._queued_ids(self.queue_file):
                        self._append_jsonl(self.queue_file, job)
                    os.replace(tmp, path)
                except Exception:
                    if fd >= 0:
                        os.close(fd)
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
                return job

    def _park(self, job: dict, record: dict, job_id: str, reason: str, retries: int) -> None:
        attempts = []
        for attempt in record.get("attempts") or []:
            if not isinstance(attempt, dict):
                continue
            attempts.append({
                "model": attempt.get("model"),
                "success": attempt.get("success"),
                "rc": attempt.get("rc"),
                "error": None if attempt.get("error") is None
                else str(attempt["error"])[:DEAD_LETTER_REASON_CHARS],
                "rate_limited": attempt.get("rate_limited"),
            })
        entry = {
            "job_id": job_id,
            "failed_at": self._clock(),
            "retries": retries,
            "reason": reason,
            "attempts": attempts,
            "job": {k: v for k, v in job.items() if k != "_not_before"},
        }
        self._append_jsonl(self.dead_letter_file, entry)
        record["retries"] = retries
        record["parked"] = True
        record["dead_letter_file"] = str(self.dead_letter_file)
        log.warning("opencode job %s parked in dead-letter after %d retries: %s",
                    job_id, retries, reason)

    def settle_failure(self, job: dict, record: dict) -> dict:
        """Re-queue a failed job up to ``max_retries`` times, then park it.

        The failure reason is carried in ``record["error"]``; a permanent failure
        (``record["retryable"] is False``) is parked without retrying.
        """
        job_id = str(record.get("job_id") or job.get("id") or "")
        reason = str(record.get("error") or "opencode worker failed")[:DEAD_LETTER_REASON_CHARS]
        retries = job.get("_retries")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            retries = 0
        retryable = record.get("retryable") is not False
        if retryable and retries < self.max_retries:
            retry_no = retries + 1
            retry_job = {k: v for k, v in job.items() if k != "_not_before"}
            retry_job["_retries"] = retry_no
            retry_job["_last_error"] = reason
            delay = 0.0
            if self.retry_backoff > 0:
                delay = min(self.backoff_max, self.retry_backoff * (2 ** (retry_no - 1)))
            if delay > 0:
                retry_job["_not_before"] = self._clock() + delay
            with self._queue_lock():
                # run_job terminalises the failed attempt's checkpoint before
                # calling this, under the same queue lock: no claim can see the
                # retry line while the old checkpoint still says running.
                self._append_jsonl(self.queue_file, retry_job)
            record["retries"] = retry_no
            record["requeued"] = True
            if delay > 0:
                record["next_attempt_at"] = retry_job["_not_before"]
            log.warning("opencode job %s failed (%s); re-queued for retry %d/%d",
                        job_id, reason, retry_no, self.max_retries)
            return record
        self._park(job, record, job_id, reason, retries)
        return record

    def _settle_and_finish(self, job: dict, record: dict, tokens: dict) -> None:
        """Settle a popped job's failure, then write its result record.

        Settling runs after the job has been popped from the queue, so a failed
        append (read-only dir, full disk) must not be swallowed: the failed
        record is still written to ``opencode_jobs.jsonl`` when possible and a
        :class:`DeadLetterError` propagates loudly to the pool caller.
        """
        job_id = str(record.get("job_id") or job.get("id") or "")
        try:
            self.settle_failure(job, record)
        except Exception as e:  # noqa: BLE001 - re-raised as DeadLetterError below
            try:
                self._finish(record, tokens)
            except Exception:  # noqa: BLE001 - keep the original settle failure loud
                log.error("could not record unsettled opencode job %s", job_id, exc_info=True)
            log.error("opencode dead-letter settle failed for job %s", job_id, exc_info=True)
            raise DeadLetterError(
                f"cannot settle failed opencode job {job_id}: {e}") from e
        self._finish(record, tokens)

    def _run_claimed(self, job: dict) -> dict:
        """Run a job claimed from the queue and settle any failure."""
        try:
            return self.run_job(job, settle=True)
        except DeadLetterError:
            raise
        except Exception as e:  # noqa: BLE001 - a worker crash is a failed job
            log.warning("opencode worker crashed", exc_info=True)
            record = {"job_id": str(job.get("id") or ""), "success": False,
                      "seconds": 0.0, "error": f"worker crashed: {e}", "attempts": []}
            self._settle_and_finish(job, record, {})
            return record

    # -- backoff -----------------------------------------------------------

    def _backoff_remaining(self) -> float:
        # Clamp to one backoff_max window: a poisoned far-future/infinite
        # deadline must not turn into an unbounded (or raising) sleep.
        return min(self.backoff_max,
                   max(0.0, self._backoff_until - self._clock()))

    def _apply_backoff(self, retry_after: float | None = None) -> float:
        with self._lock:
            self._rate_limit_streak += 1
            delay = min(self.backoff_max, self.backoff_base * (2 ** min(self._rate_limit_streak - 1, 10)))
            honoured = _sanitised_retry_after(retry_after)
            if honoured is not None:
                # Honour the provider's Retry-After, but never past the
                # operator's backoff_max cap: it is provider-controlled
                # text, and the resulting deadline is persisted.
                delay = min(self.backoff_max, max(delay, honoured))
            now = self._clock()
            existing = self._backoff_until
            if isinstance(existing, float) and math.isnan(existing):
                existing = 0.0
            self._backoff_until = min(max(existing, now + delay),
                                      now + self.backoff_max)
            remaining = self._backoff_until - now
        log.warning("opencode free tier rate limited; backing off %.1fs", remaining)
        return remaining

    def _next_model(self) -> str:
        with self._lock:
            model = self.models[self._rr % len(self.models)]
            self._rr += 1
        return model

    # -- checkpoints -------------------------------------------------------

    def _owner(self) -> dict:
        owner = dict(self._owner_info)
        owner["start"] = proc_start_time(owner.get("pid") or os.getpid())
        return owner

    def _queued_job_ids(self) -> set[str]:
        try:
            lines = self.queue_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return set()
        ids: set[str] = set()
        for line in lines:
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("id") is not None:
                ids.add(str(obj["id"]))
        return ids

    def _prepend_job(self, job: dict) -> bool:
        """Put one job at the head of the queue (never duplicate a job id)."""
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        with self._queue_lock():
            try:
                lines = [line for line in
                         self.queue_file.read_text(encoding="utf-8").splitlines(keepends=True)
                         if line.strip()]
            except FileNotFoundError:
                lines = []
            for line in lines:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and str(obj.get("id")) == str(job.get("id")):
                    return False
            lines.insert(0, json.dumps(job) + "\n")
            self._atomic_write_private(self.queue_file, "".join(lines))
            return True

    def _replace_queued_job(self, job_id: str, replacement: dict) -> bool:
        """Replace an already-queued job line (same id) with ``replacement``."""
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        with self._queue_lock():
            try:
                lines = self.queue_file.read_text(encoding="utf-8").splitlines(keepends=True)
            except FileNotFoundError:
                return False
            found = False
            for i, line in enumerate(lines):
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and str(obj.get("id")) == str(job_id):
                    lines[i] = json.dumps(replacement) + "\n"
                    found = True
                    break
            if not found:
                return False
            self._atomic_write_private(self.queue_file, "".join(lines))
            return True

    def recover(self) -> list[dict]:
        """Re-queue jobs left mid-run by a pool process that is no longer alive.

        The checkpoint on disk is the source of truth (the Edge Engine restart
        model): a ``claimed``/``running`` checkpoint whose recorded owner
        process no longer exists is a crashed or stopped pool.  Its job spec
        goes back at the head of the queue flagged ``_resume`` so the next
        claim continues the same opencode session from the checkpoint instead
        of starting the task again.  Idempotent: only ``claimed``/``running``
        checkpoints are acted on and a job already queued is never duplicated.

        The checkpoint is re-read under the queue lock before anything is
        written: a claim landing after the directory snapshot has already
        written its own checkpoint and popped the queue line, and acting on
        the stale snapshot would re-prepend the spec and overwrite the live
        claim's checkpoint (``status=resumable``, ``owner=dead``) so a third
        pool claims and runs the same job alongside it.
        """
        recovered: list[dict] = []
        try:
            checkpoints = self.checkpoints.all_checkpoints()
        except OSError:  # pragma: no cover - defensive
            return recovered
        for snapshot in checkpoints:
            if snapshot.get("status") == "corrupt":
                job_id = str(snapshot.get("job_id") or "")
                if not job_id:
                    continue
                error = (f"checkpoint corrupt/unsupported ({snapshot.get('error')}); "
                         "quarantined and refusing to re-run the prompt")
                with self._queue_lock():
                    spec = self.checkpoints.load_job(job_id)
                    if not spec or not isinstance(spec.get("job"), dict):
                        log.error("corrupt checkpoint for %s has no job spec; cannot fail it loudly",
                                  job_id)
                        continue
                    job = dict(spec["job"])
                    job["id"] = job_id
                    job["_checkpoint_error"] = error
                    if job_id in self._queued_job_ids():
                        self._replace_queued_job(job_id, job)
                    else:
                        self._prepend_job(job)
                recovered.append(snapshot)
                continue
            if snapshot.get("status") not in ("claimed", "running"):
                continue
            job_id = str(snapshot.get("job_id") or "")
            if not job_id:
                continue
            owner = snapshot.get("owner")
            if job_id in self._inflight and isinstance(owner, dict) \
                    and owner.get("instance") == self.instance_id:
                continue  # this pool is running it right now
            if owner_alive(owner):
                continue  # another live pool process owns it
            # The pool that owned this job is gone; if its worker child is
            # somehow still running (non-sandbox mode), stop it before another
            # worker resumes the same job in the same workdir.  Done before
            # taking the queue lock: waiting for the reaper must not block claims.
            if kill_recorded_process(snapshot.get("child_pid"), snapshot.get("child_start")):
                log.warning("killed orphaned worker child %s of job %s",
                            snapshot.get("child_pid"), job_id)
                try:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and same_process_alive(
                            snapshot.get("child_pid"), snapshot.get("child_start")):
                        time.sleep(0.05)
                except Exception:  # noqa: BLE001 - best effort wait for the reaper
                    pass
            with self._queue_lock():
                # Re-read the checkpoint under the queue lock: the snapshot
                # above is only a cheap pre-filter.  A claim that landed in
                # between is live and must not be clobbered.
                try:
                    cp = self.checkpoints.load_or_none(job_id)
                except CheckpointError as e:
                    log.error("checkpoint for %s became unreadable during recovery: %s",
                              job_id, e)
                    continue
                if cp is None or cp.get("status") not in ("claimed", "running"):
                    continue  # claimed, recovered or terminal since the snapshot
                owner = cp.get("owner")
                if job_id in self._inflight and isinstance(owner, dict) \
                        and owner.get("instance") == self.instance_id:
                    continue
                if owner_alive(owner):
                    continue  # a live pool claimed it after the snapshot
                if job_id in self._queued_job_ids():
                    if cp.get("status") == "claimed" and not self._checkpoint_has_history(cp):
                        # Fresh claim whose queue line is still present: drop
                        # the stale claim, leave the job queued.
                        self._delete_claim_checkpoint(job_id)
                        continue
                    recovered.append(self.checkpoints.save(
                        {**cp, "status": "resumable", "heartbeat_at": time.time()}))
                    continue
                spec = self.checkpoints.load_job(job_id)
                if not spec or not isinstance(spec.get("job"), dict):
                    log.warning("checkpoint for %s has no job spec; cannot resume it", job_id)
                    self.checkpoints.save({**cp, "status": "failed", "owner": None,
                                           "error": "checkpoint job spec missing"})
                    continue
                job = dict(spec["job"])
                job["id"] = job_id
                job["_resume"] = True
                self._prepend_job(job)
                recovered.append(self.checkpoints.save(
                    {**cp, "status": "resumable", "heartbeat_at": time.time()}))
        if recovered:
            log.info("opencode pool recovered %d checkpointed job(s): %s",
                     len(recovered), ", ".join(str(c.get("job_id")) for c in recovered))
        return recovered

    def _finalize_checkpoint_for_run(self, cp: dict, run_id: str, status: str) -> bool:
        """Compare-and-set this run's terminal checkpoint (done/failed).

        Writes only when the checkpoint on disk still carries ``run_id``: a
        failed attempt hands its retry to the queue before this runs, and a
        pool that claimed the retry may already own the checkpoint (fresh
        generation, new run_id/owner).  A blind save from the stale snapshot
        would mark the live retry ``failed``/``owner=None``; if that worker
        then crashed, recover() would skip the terminal checkpoint and the job
        would be stranded with an empty queue.
        """
        job_id = str(cp.get("job_id") or "")
        if not job_id:
            return False
        with self._queue_lock():
            try:
                current = self.checkpoints.load_or_none(job_id)
            except CheckpointError:
                return False
            if current is None or current.get("run_id") != run_id:
                return False
            self.checkpoints.save({**cp, "status": status, "owner": None,
                                   "child_pid": None, "child_start": None,
                                   "heartbeat_at": time.time()})
            return True

    def _fail_checkpoint(self, job_id: str, error: str | None, *,
                         run_id: str | None = None) -> None:
        try:
            try:
                cp = self.checkpoints.load_or_none(job_id)
            except CheckpointError as e:
                log.error("checkpoint for %s is unreadable while failing job: %s",
                          job_id, e)
                cp = None
            if run_id is not None and cp is not None and cp.get("run_id") != run_id:
                return  # a retry claimant owns the checkpoint now
            if cp is not None and cp.get("status") not in ("done", "failed"):
                self.checkpoints.save({**cp, "status": "failed", "error": error,
                                       "owner": None, "child_pid": None, "child_start": None})
        except Exception:  # noqa: BLE001 - a failed job must not fail on audit writes
            log.warning("could not finalize checkpoint for %s", job_id, exc_info=True)

    def _recorded(self, job_id: str) -> bool:
        """True if the jobs file already holds a record for this job id."""
        try:
            lines = self.jobs_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return False
        for line in reversed(lines):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and str(obj.get("job_id")) == str(job_id):
                return True
        return False

    # -- one job -----------------------------------------------------------

    def _job_prompt(self, job: dict) -> str:
        prompt = job.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            return prompt
        prompt_file = job.get("prompt_file")
        if isinstance(prompt_file, str) and prompt_file:
            path = Path(prompt_file).expanduser()
            if not path.is_absolute():
                path = self.queue_file.parent / path
            return path.read_text(encoding="utf-8")
        raise OpenCodeWorkerError("job has neither prompt nor prompt_file")

    def _record_attempt(self, result: WorkerResult, job_id: str) -> None:
        if self.store is None:
            return
        tok = result.tokens or {}
        usage = None
        if any(tok.get(k) for k in ("input", "output", "total", "reasoning", "cache_read")):
            usage = {
                "prompt_tokens": tok.get("input"),
                "completion_tokens": tok.get("output"),
                "total_tokens": tok.get("total"),
                "reasoning_tokens": tok.get("reasoning"),
                "cached_tokens": tok.get("cache_read"),
            }
        error = None
        if not result.success:
            error = (result.error or "opencode worker failed")[:400]
        try:
            self.store.record(
                PROVIDER, result.model[len(LOCAL_PREFIX):], result.success, result.seconds,
                error=error, usage=usage, task_id=job_id, role="opencode-worker",
            )
            if result.rate_limited and not result.success:
                self.store.record_rate_limit(PROVIDER, result.model[len(LOCAL_PREFIX):],
                                             result.retry_after)
                self.store.cool(PROVIDER, retry_after=result.retry_after)
        except Exception:  # noqa: BLE001 - accounting must never fail a completed job
            log.warning("opencode usage record failed", exc_info=True)

    def _fail_unresumable(self, job: dict, base: dict, error: str, cp: dict | None,
                          *, settle: bool = False) -> dict:
        """Fail a resume that cannot be continued safely, never re-running it."""
        job_id = str(base.get("job_id") or job.get("id") or "")
        attempts = list((cp or {}).get("attempts") or [])
        record = {
            **base, "job_id": job_id, "success": False, "retryable": False,
            "seconds": round(max(0.0, self._clock() - float(base.get("started") or self._clock())), 3),
            "error": error, "attempts": attempts, "resumed": False,
            "recovered_from_checkpoint": True,
            "resume_count": int((cp or {}).get("resume_count") or 0),
            "session_id": (cp or {}).get("session_id"),
            "checkpoint": str(self.checkpoints.checkpoint_path(job_id)),
            "checkpoint_events": str(self.checkpoints.events_path(job_id)),
        }
        now = time.time()
        try:
            if cp is not None and cp.get("status") not in ("done", "failed"):
                self.checkpoints.save({
                    **cp, "status": "failed", "error": error, "owner": None,
                    "child_pid": None, "child_start": None, "record": record,
                    "heartbeat_at": now, "updated_at": now,
                }, durable=True)
            elif cp is None:
                self.checkpoints.save({
                    "version": VERSION, "job_id": job_id, "status": "failed",
                    "prompt_sha256": None, "model": None, "workdir": None,
                    "session_id": None, "steps": 0, "tokens": dict(ZERO_TOKENS),
                    "attempt_index": 0, "attempts": [], "resume_count": 0,
                    "resumed": False, "owner": None, "child_pid": None, "child_start": None,
                    "created_at": now, "updated_at": now, "heartbeat_at": now,
                    "answer": None, "record": record, "error": error,
                }, touch=True, durable=True)
        except Exception:  # noqa: BLE001 - audit write must not hide the failure
            log.warning("could not save failed checkpoint for %s", job_id, exc_info=True)
        if settle:
            self._settle_and_finish(job, record, {})
        else:
            self._finish(record, {})
        return record

    def run_job(self, job: dict, *, settle: bool = False) -> dict:
        """Run one claimed job to a result record, resuming from its checkpoint.

        Every job gets a checkpoint (``status=running``) before the worker
        starts; the opencode session id, step count, tokens and child pid are
        updated as events arrive.  A job flagged ``_resume`` by :meth:`recover`
        -- or a retry after the worker child was killed mid-task -- continues
        the same opencode session (``--session <id>``) with the continuation
        prompt instead of starting the task over.  A resume with a corrupt or
        unknown-version checkpoint, or one recorded before any session id
        existed, fails loudly instead of silently re-running the prompt.

        ``settle=True`` (the queue drain path) also re-queues or parks a failed
        job via :meth:`settle_failure` before the record is written to the jobs
        log.  A direct one-shot run (the CLI) leaves that to its caller.
        """
        self._load_state()
        self.models  # resolve before any process starts
        job_id = str(job.get("id") or uuid.uuid4().hex[:12])
        started = self._clock()
        base = {"job_id": job_id, "started": started}
        resume = bool(job.get("_resume"))
        if job.get("_invalid") is not None:
            record = {**base, "success": False, "seconds": 0.0, "retryable": False,
                      "error": "invalid queue line (not a JSON object)", "attempts": []}
            if settle:
                self._settle_and_finish(job, record, {})
            else:
                self._finish(record, {})
            return record
        if job.get("_checkpoint_error"):
            error = (f"checkpoint unreadable ({job['_checkpoint_error']}); "
                     "quarantined and refusing to re-run the prompt")
            log.error("job %s: %s", job_id, error)
            return self._fail_unresumable(job, base, error, None, settle=settle)
        pinned = job.get("model")
        if pinned is not None:
            if pinned not in self.models:
                record = {**base, "success": False, "seconds": 0.0, "attempts": [],
                          "retryable": False,
                          "error": f"pinned model {pinned!r} is not in the resolved Zen free list"}
                self._fail_checkpoint(job_id, record["error"])
                if settle:
                    self._settle_and_finish(job, record, {})
                else:
                    self._finish(record, {})
                return record
            models = [pinned]
            total_attempts = 1
        else:
            models = [None] * self.max_attempts
            total_attempts = self.max_attempts
        raw_workdir = Path(job.get("workdir") or (self.state_dir / "opencode-jobs" / job_id)).expanduser()
        try:
            from .selfbuild.sandbox import SandboxError, validate_workdir
            workdir = validate_workdir(raw_workdir)
        except SandboxError as e:
            record = {**base, "success": False, "seconds": 0.0, "attempts": [],
                      "retryable": False, "error": f"invalid job workdir: {e}"}
            self._fail_checkpoint(job_id, record["error"])
            if settle:
                self._settle_and_finish(job, record, {})
            else:
                self._finish(record, {})
            return record
        try:
            prompt = self._job_prompt(job)
        except (OpenCodeWorkerError, OSError) as e:
            record = {**base, "success": False, "seconds": 0.0, "attempts": [],
                      "retryable": False, "error": f"cannot read job prompt: {e}"}
            self._fail_checkpoint(job_id, record["error"])
            if settle:
                self._settle_and_finish(job, record, {})
            else:
                self._finish(record, {})
            return record
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

        try:
            cp = self.checkpoints.load_or_none(job_id)
        except CheckpointError as e:
            error = (f"corrupt/unsupported checkpoint ({e}); quarantined and "
                     "refusing to re-run the prompt")
            log.error("job %s: %s", job_id, error)
            return self._fail_unresumable(job, base, error, None, settle=settle)
        same_generation = bool(
            cp is not None
            and cp.get("prompt_sha256") == prompt_sha
            and cp.get("status") not in ("done", "failed")
        )
        if resume and cp is not None and isinstance(cp.get("record"), dict) \
                and cp.get("prompt_sha256") == prompt_sha:
            # The crashed run had already finished and saved its result; replay
            # it once (never twice) instead of running the task again.
            saved = dict(cp["record"])
            saved["resumed"] = True
            saved["recovered_from_checkpoint"] = True
            if not self._recorded(job_id):
                self._finish(saved, (saved.get("attempts") or [{}])[-1].get("tokens") or {})
            self.checkpoints.save({**cp, "status": "done", "owner": None,
                                   "child_pid": None, "child_start": None})
            return saved
        if resume:
            if not same_generation:
                error = ("cannot resume job: checkpoint is missing, terminal, or "
                         "belongs to a different prompt; refusing to re-run the "
                         "full prompt and risk double-applying side effects")
                log.error("job %s: %s", job_id, error)
                return self._fail_unresumable(job, base, error, cp, settle=settle)
            if not cp.get("session_id"):
                # Crash before opencode reported any sessionID: replaying the
                # whole prompt could re-apply side effects (the model-advised
                # CONTINUE_PROMPT only works with an existing session).
                error = ("cannot resume job: crash happened before any opencode "
                         "session id was recorded; refusing to re-run the full "
                         "prompt (double-apply risk); quarantine/inspect the "
                         "checkpoint before retrying deliberately")
                log.error("job %s: %s", job_id, error)
                return self._fail_unresumable(job, base, error, cp, settle=settle)
            resume_session = str(cp["session_id"])
        else:
            resume_session = None
        if same_generation:
            prior_attempts = list(cp.get("attempts") or [])
            resume_count = int(cp.get("resume_count") or 0)
            prior_model = cp.get("model") or (
                prior_attempts[-1].get("model") if prior_attempts else None)
            cp = {**cp, "prompt_sha256": prompt_sha, "workdir": str(workdir)}
            if resume_session:
                resume_count += 1
        else:
            prior_attempts = []
            resume_count = 0
            prior_model = None
            now = time.time()
            cp = {
                "version": VERSION, "job_id": job_id, "status": "claimed",
                "prompt_sha256": prompt_sha, "model": None, "workdir": str(workdir),
                "session_id": None, "steps": 0, "tokens": dict(ZERO_TOKENS),
                "attempt_index": 0, "attempts": [], "resume_count": 0,
                "resumed": False, "owner": None, "child_pid": None, "child_start": None,
                "created_at": now, "updated_at": now, "heartbeat_at": now,
                "answer": None, "record": None, "error": None,
            }
        self.checkpoints.save_job(job_id, {k: v for k, v in job.items() if k != "_resume"},
                                  prompt=prompt)
        # This run's identity: every terminal checkpoint write is a compare-and-
        # swap on it, so a run that handed its retry to the queue can never
        # overwrite the checkpoint of the pool that claimed the retry.
        run_id = uuid.uuid4().hex
        cp = {**cp, "status": "running", "owner": self._owner(), "run_id": run_id,
              "resume_count": resume_count,
              "attempts": prior_attempts, "resumed": bool(resume_session),
              "heartbeat_at": time.time(), "error": None, "child_pid": None,
              "child_start": None}
        with self._queue_lock():
            self.checkpoints.save(cp)

        attempts: list[dict] = prior_attempts
        answer: str | None = None
        last_error = None
        chosen: str | None = prior_model if resume_session else None
        event_log = str(self.checkpoints.events_path(job_id))
        cp_lock = threading.RLock()

        def _run(model: str, session: str | None) -> WorkerResult:
            nonlocal cp

            def on_spawn(pid: int) -> None:
                nonlocal cp
                with cp_lock:
                    cp = {**cp, "child_pid": int(pid),
                          "child_start": proc_start_time(int(pid)),
                          "heartbeat_at": time.time()}
                    self.checkpoints.save(cp)

            def on_event(event: dict, _raw: str) -> None:
                nonlocal cp
                with cp_lock:
                    update: dict = {}
                    sid = event.get("sessionID") or event.get("session_id")
                    if isinstance(sid, str) and sid and sid != cp.get("session_id"):
                        update["session_id"] = sid
                    if event.get("type") == "step_finish":
                        part_raw = event.get("part")
                        part: dict = part_raw if isinstance(part_raw, dict) else {}
                        tok_raw = part.get("tokens")
                        tok: dict = tok_raw if isinstance(tok_raw, dict) else {}
                        tokens = dict(cp.get("tokens") or ZERO_TOKENS)
                        for key in ("total", "input", "output", "reasoning"):
                            value = tok.get(key)
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                tokens[key] = int(tokens.get(key) or 0) + int(value)
                        cache_raw = tok.get("cache")
                        cache: dict = cache_raw if isinstance(cache_raw, dict) else {}
                        for key in ("read", "write"):
                            value = cache.get(key)
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                tokens[f"cache_{key}"] = int(tokens.get(f"cache_{key}") or 0) + int(value)
                        update["tokens"] = tokens
                        update["steps"] = int(cp.get("steps") or 0) + 1
                    if update:
                        update["heartbeat_at"] = time.time()
                        cp = {**cp, **update}
                        self.checkpoints.save(cp)

            return self._runner(
                model, prompt, str(workdir),
                session_id=session,
                continue_prompt=CONTINUE_PROMPT if session else None,
                event_log=event_log, event_log_max_bytes=self.events_max_bytes,
                on_event=on_event, on_spawn=on_spawn,
            )

        with self._lock:
            self._inflight[job_id] = {"started": started}
        self._write_state()
        try:
            next_call: dict | None = None
            if resume_session:
                preferred = prior_model if prior_model in self.models else None
                next_call = {"session_id": resume_session,
                             "model": preferred or self._next_model()}
            while len(attempts) < total_attempts:
                attempt_index = len(attempts)
                if attempt_index:
                    self._sleep(self.retry_delay)
                wait = self._backoff_remaining()
                if wait > 0:
                    self._sleep(wait)
                if next_call is not None:
                    model = next_call["model"]
                    session = next_call["session_id"]
                    next_call = None
                    is_resumed = True
                else:
                    wanted = models[attempt_index] if attempt_index < len(models) else None
                    session = None
                    is_resumed = False
                    if wanted:
                        model = wanted
                    else:
                        model = self._next_model()
                        if attempts and model == attempts[-1].get("model") and len(self.models) > 1:
                            model = self._next_model()
                cp = {**cp, "model": model, "status": "running", "attempt_index": attempt_index,
                      "owner": self._owner(), "child_pid": None, "child_start": None,
                      "heartbeat_at": time.time()}
                if session:
                    cp["session_id"] = session
                self.checkpoints.save(cp)
                chosen = model
                result: WorkerResult = _run(model, session)
                self._record_attempt(result, job_id)
                attempts.append({
                    "model": model, "success": result.success, "rc": result.rc,
                    "seconds": result.seconds, "tokens": result.tokens,
                    "cost": result.cost, "session_id": result.session_id,
                    "error": result.error, "rate_limited": result.rate_limited,
                    "resumed": is_resumed, "steps": result.steps,
                })
                if result.success:
                    answer = result.text
                    last_error = None
                    with self._lock:
                        self._rate_limit_streak = 0
                    if result.session_id:
                        cp = {**cp, "session_id": result.session_id}
                    break
                last_error = result.error or "opencode worker failed"
                if result.rate_limited:
                    self._apply_backoff(result.retry_after)
                    next_call = None
                else:
                    known_session = result.session_id or cp.get("session_id")
                    progress_seen = bool(result.steps) or int(cp.get("steps") or 0) > 0
                    if known_session and (progress_seen or session is not None):
                        # The worker died with progress already in its opencode
                        # session (e.g. the child was killed mid-task): the
                        # retry continues that session instead of starting over.
                        next_call = {"session_id": str(known_session), "model": model}
                    else:
                        next_call = None
                cp = {**cp, "attempts": list(attempts)}
                self.checkpoints.save(cp)
        except BaseException as e:
            self._fail_checkpoint(job_id, f"worker crashed: {e}", run_id=run_id)
            raise
        finally:
            with self._lock:
                self._inflight.pop(job_id, None)

        success = answer is not None
        if success:
            workdir.mkdir(parents=True, exist_ok=True)
            atomic_write_private(workdir / ANSWER_FILE, answer)
            out = job.get("out")
            if isinstance(out, str) and out:
                out_path = Path(out).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_private(out_path, answer)
        record = {
            **base, "job_id": job_id, "model": chosen, "success": success,
            "seconds": round(self._clock() - started, 3), "error": last_error,
            "answer_file": str(workdir / ANSWER_FILE) if success else None,
            "prompt_sha256": prompt_sha,
            "attempts": attempts,
            "resumed": bool(resume_session or any(a.get("resumed") for a in attempts)),
            "recovered_from_checkpoint": bool(resume),
            "resume_count": int(cp.get("resume_count") or 0),
            "session_id": cp.get("session_id"),
            "checkpoint": str(self.checkpoints.checkpoint_path(job_id)),
            "checkpoint_events": str(self.checkpoints.events_path(job_id)),
        }
        tokens = attempts[-1]["tokens"] if attempts else {}
        cp = {**cp, "attempts": list(attempts), "owner": self._owner(),
              "child_pid": None, "child_start": None}
        if success:
            cp = {**cp, "answer": answer, "record": record, "status": "running"}
        else:
            cp = {**cp, "error": last_error, "status": "running", "record": record}
        with self._queue_lock():
            self.checkpoints.save(cp)
        finalized = False
        try:
            if not success and settle:
                # Terminalise the failed attempt and hand the retry to the queue
                # inside one queue-lock critical section.  claim_job() takes the
                # same lock, so a pool claiming the retry always sees a terminal
                # checkpoint and starts a fresh generation (attempts=0) instead
                # of inheriting attempts == max_attempts and dead-lettering the
                # retry without executing a single attempt.
                with self._queue_lock():
                    self._finalize_checkpoint_for_run(cp, run_id, "failed")
                    finalized = True
                    self._settle_and_finish(job, record, tokens)
            else:
                self._finish(record, tokens)
                self._finalize_checkpoint_for_run(cp, run_id, "done" if success else "failed")
                finalized = True
        finally:
            if not finalized:
                # Only write the terminal checkpoint if it still belongs to this
                # run: after a retry handoff another pool may already own it.
                self._finalize_checkpoint_for_run(cp, run_id, "done" if success else "failed")
        return record

    def _finish(self, record: dict, tokens: dict) -> None:
        with self._lock:
            if record.get("success"):
                self._jobs["done"] += 1
            else:
                self._jobs["failed"] += 1
            if tokens:
                for src, dst in (("input", "prompt"), ("output", "completion"), ("total", "total"),
                                 ("reasoning", "reasoning"), ("cache_read", "cached")):
                    value = tokens.get(src)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        self._tokens[dst] += int(value)
            for attempt in record.get("attempts") or []:
                stats = self._model_stats.setdefault(
                    attempt["model"], {"ok": 0, "failed": 0, "rate_limited": 0, "tokens": 0})
                if attempt["success"]:
                    stats["ok"] += 1
                else:
                    stats["failed"] += 1
                if attempt.get("rate_limited"):
                    stats["rate_limited"] += 1
                stats["tokens"] += int((attempt.get("tokens") or {}).get("total") or 0)
        self.jobs_file.parent.mkdir(parents=True, exist_ok=True)
        with self._state_lock:
            with self._open_private_append(self.jobs_file) as fh:
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        self._write_state()

    # -- drain loops -------------------------------------------------------

    def run_once(self, max_jobs: int | None = None, desired: int | None = None) -> dict:
        """Drain what the queue holds right now with up to ``desired`` workers.

        Stops early when a rate-limit backoff is active and nothing is in
        flight; remaining jobs stay in the queue for the next tick.
        """
        blocked = "kill switch is active" if kill_switch_any(self.cfg) else None
        if blocked is None and not (
                (self.cfg.get("security") or {}).get("kill_switch_path")):
            # Constructed directly with a cfg that carries no configured
            # switch path: union in the on-disk config's path rather than
            # silently dropping it.  A load failure blocks (fail closed);
            # no config at the default path is benign.
            try:
                from . import config as _config
                loaded = _config.load_optional()
            except Exception as e:
                blocked = (f"kill switch check failed: cannot load config "
                           f"({e}); refusing to run workers")
            else:
                if loaded and kill_switch_any(loaded):
                    blocked = "kill switch is active"
        if blocked is not None:
            self._load_state()
            summary = self.summary()
            summary.update(ran=0, succeeded=0, requeued=0, parked=0, recovered=0,
                           blocked=blocked)
            return summary
        self._load_state()
        self.models
        recovered = self.recover()
        limit = self._desired() if desired is None else max(0, min(int(desired), self.max_concurrency))
        limit = max(1, limit)  # a run_once() call always makes progress on at least one job
        results: list[dict] = []
        pending: list[concurrent.futures.Future] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.max_concurrency)) as pool:
            while True:
                while len(pending) < limit and (max_jobs is None or len(results) + len(pending) < max_jobs):
                    if self._backoff_remaining() > 0:
                        break
                    job = self.claim_job()
                    if job is None:
                        break
                    pending.append(pool.submit(self._run_claimed, job))
                if not pending:
                    break
                done, _ = concurrent.futures.wait(
                    pending, timeout=self.state_refresh,
                    return_when=concurrent.futures.FIRST_COMPLETED)
                if not done:
                    # Heartbeat: refresh the state snapshot while jobs are in
                    # flight so `updated` never freezes and the autoscaler /
                    # /v1/status keep seeing the live workers past 180 s.
                    self._write_state()
                    continue
                for future in done:
                    pending.remove(future)
                    try:
                        results.append(future.result())
                    except DeadLetterError:
                        raise
                    except Exception as e:  # noqa: BLE001 - a worker crash is a failed job
                        log.warning("opencode worker crashed", exc_info=True)
                        results.append({"success": False, "error": f"worker crashed: {e}"})
        summary = self.summary()
        summary["ran"] = len(results)
        summary["succeeded"] = sum(1 for r in results if r.get("success"))
        summary["requeued"] = sum(1 for r in results if r.get("requeued"))
        summary["parked"] = sum(1 for r in results if r.get("parked"))
        summary["recovered"] = len(recovered)
        return summary

    def run_forever(self, max_jobs: int | None = None) -> None:  # pragma: no cover - service loop
        self._load_state()
        self.models
        ran = 0
        while True:
            # Re-queue anything a dead pool process left mid-run before
            # deciding there is nothing to do (Edge Engine restart model).
            self.recover()
            desired = self._desired()
            if desired <= 0:
                self._write_state()
                self._sleep(self.poll_seconds)
                continue
            if self._backoff_remaining() > 0 or self.queue_depth() == 0:
                self._write_state()
                self._sleep(self.poll_seconds)
                continue
            remaining = None if max_jobs is None else max(0, max_jobs - ran)
            if remaining == 0:
                return
            summary = self.run_once(max_jobs=remaining, desired=desired)
            ran += summary.get("ran", 0)
            if summary.get("ran", 0) == 0 and self.queue_depth() > 0:
                self._sleep(self.poll_seconds)

    # -- inspection --------------------------------------------------------

    def summary(self) -> dict:
        self._load_state()
        counts = self.checkpoints.summary()
        counts["recoverable"] = [
            cp["job_id"] for cp in self.checkpoints.all_checkpoints()
            if cp.get("status") == "resumable"
            or (cp.get("status") in ("claimed", "running")
                and not owner_alive(cp.get("owner")))
        ]
        with self._lock:
            return {
                "queue_file": str(self.queue_file),
                "queue_depth": self.queue_depth(),
                "dead_letter_file": str(self.dead_letter_file),
                "dead_letter_count": self.dead_letter_count(),
                "desired": self._desired(),
                "running": len(self._inflight),
                "backoff_remaining": round(self._backoff_remaining(), 1),
                "jobs": dict(self._jobs),
                "tokens": dict(self._tokens),
                "by_model": {k: dict(v) for k, v in self._model_stats.items()},
                "models": list(self._models or []),
                "max_concurrency": self.max_concurrency,
                "max_retries": self.max_retries,
                "checkpoint_dir": str(self.checkpoint_dir),
                "checkpoints": counts,
            }


# --------------------------------------------------------------------------- adapter

class OpenCodeWorkerAdapter:
    """Autoscaler plugin adapter for the opencode CLI worker pool.

    The autoscaler instantiates plugins as ``Cls(cfg["autoscaler"])``, so this
    reads the state directory from ``autoscaler.state_dir`` if set, else
    ``MEGACOOK_STATE_DIR``, else the standard ``~/.local/state/megacook``.
    The pool service (:class:`WorkerPool`) writes the state snapshot and reads
    the desired-concurrency file this adapter writes.
    """

    def __init__(self, autoscaler_cfg: dict | None = None, *, clock=time.time):
        self._clock = clock
        a = autoscaler_cfg or {}
        base = (a.get("state_dir") or os.environ.get("MEGACOOK_STATE_DIR")
                or "~/.local/state/megacook")
        self.state_dir = Path(base).expanduser()
        self.queue_file = Path(a.get("opencode_queue_file") or self.state_dir / DEFAULT_QUEUE_FILE).expanduser()
        self.desired_file = self.state_dir / DESIRED_FILE
        self.state_file = self.state_dir / STATE_FILE
        self.max_workers = int(a.get("max_workers") or 8)
        self.stale_seconds = 180.0

    def queue_depth(self) -> int:
        try:
            with open(self.queue_file, encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        except OSError:
            return 0

    def current_workers(self) -> int:
        try:
            state = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return 0
        if not isinstance(state, dict):
            return 0
        if self._clock() - float(state.get("updated") or 0) > self.stale_seconds:
            return 0
        try:
            return max(0, int(state.get("running") or 0))
        except (TypeError, ValueError):
            return 0

    def set_workers(self, n: int) -> None:
        n = max(0, min(int(n), self.max_workers))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_private(
            self.desired_file,
            json.dumps({"desired": n, "ts": self._clock(), "pid": os.getpid()}),
        )


# ------------------------------------------------------------------ offline status list
MAX_STATE_BYTES = 4 * 1024 * 1024

def _safe_num(value, default=0):
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if num != num or num in (float("inf"), float("-inf")):
        return default
    return int(num) if num == int(num) else num

def worker_status(state_dir, *, now=None, stale_seconds=180.0) -> dict:
    """Read-only pool status from the state snapshot; starts nothing.

    Constructing WorkerPool creates directories; this does not. Missing
    snapshot = never ran; corrupt/symlinked snapshot is reported as
    invalid, never as an idle pool. Only known fields are returned, lists
    capped, so planted fields cannot leak into the report.
    """
    import stat as _stat
    now = time.time() if now is None else float(now)
    path = Path(state_dir).expanduser() / STATE_FILE
    base = {"present": False, "valid": False, "stale": True,
            "age_seconds": None, "running": 0, "in_flight": [],
            "queue_depth": 0, "desired": 0, "models": [], "jobs": {},
            "tokens": {}, "by_model": {}, "backoff_until": 0,
            "rate_limit_streak": 0, "error": None}
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return base
    except OSError as exc:
        return {**base, "present": True, "error": type(exc).__name__}
    try:
        info = os.fstat(fd)
        if not _stat.S_ISREG(info.st_mode) or info.st_size > MAX_STATE_BYTES:
            return {**base, "present": True, "error": "not a bounded regular file"}
        raw = os.read(fd, MAX_STATE_BYTES + 1)
    finally:
        os.close(fd)
    try:
        state = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {**base, "present": True, "error": "corrupt JSON"}
    if not isinstance(state, dict):
        return {**base, "present": True, "error": "state is not an object"}
    updated = _safe_num(state.get("updated"), 0)
    # A future timestamp (beyond small clock skew) is untrustworthy: it
    # would otherwise report a dead pool as fresh forever. Fail closed.
    age = (max(0.0, now - updated)
           if updated and updated <= now + 5.0 else None)
    def _clean(text, cap):
        # State strings are echoed to operator terminals; strip control
        # chars / surrogates so a planted snapshot cannot inject escapes.
        return "".join(c for c in str(text)[:cap]
                       if 0x20 <= ord(c) != 0x7F
                       and not 0xD800 <= ord(c) <= 0xDFFF)
    def _str_list(value, cap=64):
        if not isinstance(value, list):
            return []
        return [_clean(v, 128) for v in value[:cap] if isinstance(v, str)]
    def _num_map(value):
        if not isinstance(value, dict):
            return {}
        return {_clean(k, 64): _safe_num(v)
                for k, v in list(value.items())[:32]}
    by_model = {}
    if isinstance(state.get("by_model"), dict):
        for name, stats in list(state["by_model"].items())[:32]:
            by_model[_clean(name, 128)] = _num_map(stats)
    return {
        "present": True, "valid": True,
        "stale": age is None or age > stale_seconds,
        "age_seconds": age,
        "running": max(0, _safe_num(state.get("running"))),
        "in_flight": _str_list(state.get("in_flight")),
        "queue_depth": max(0, _safe_num(state.get("queue_depth"))),
        "desired": max(0, _safe_num(state.get("desired"))),
        "models": _str_list(state.get("models")),
        "jobs": _num_map(state.get("jobs")),
        "tokens": _num_map(state.get("tokens")),
        "by_model": by_model,
        "backoff_until": _safe_num(state.get("backoff_until")),
        "rate_limit_streak": max(0, _safe_num(state.get("rate_limit_streak"))),
        "error": None,
    }

def main(argv=None) -> int:
    """python3 -m megacook.opencode_workers status --state-dir DIR [--json]"""
    import argparse
    import sys
    parser = argparse.ArgumentParser(prog="megacook opencode-workers",
        description="Offline worker-pool status (starts nothing)")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="list pool status from the state snapshot")
    st.add_argument("--state-dir", required=True)
    st.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = worker_status(args.state_dir)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("present=%s valid=%s stale=%s running=%s queue_depth=%s "
              "desired=%s models=%s error=%s" % (
                  result["present"], result["valid"], result["stale"],
                  result["running"], result["queue_depth"], result["desired"],
                  ",".join(result["models"]) or "-", result["error"]))
        for job_id in result["in_flight"]:
            print("  in_flight %s" % job_id)
    return 0 if result["valid"] or not result["present"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
