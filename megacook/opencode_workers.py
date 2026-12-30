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
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .store import Store

log = logging.getLogger(__name__)

PROVIDER = "opencode"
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
RETRY_AFTER_RE = re.compile(r"(?i)retry[\s_-]?after[:\s=]+(\d+)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

ANSWER_FILE = "opencode-answer.md"
JOBS_FILE = "opencode_jobs.jsonl"
STATE_FILE = "opencode_workers.json"
DESIRED_FILE = "opencode_workers.desired"
DEFAULT_QUEUE_FILE = "opencode_queue.jsonl"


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

    def to_dict(self) -> dict:
        return {
            "model": self.model, "success": self.success, "rc": self.rc,
            "seconds": self.seconds, "text": self.text, "tokens": self.tokens,
            "cost": self.cost, "session_id": self.session_id, "error": self.error,
            "rate_limited": self.rate_limited, "retry_after": self.retry_after,
            "timed_out": self.timed_out, "started": self.started,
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
            err = event.get("error")
            if isinstance(err, dict):
                err = err.get("message") or err.get("name") or json.dumps(err)[:200]
            errors.append(str(err)[:400])
        if session is None and event.get("sessionID"):
            session = str(event["sessionID"])
    if tokens["total"] == 0 and (tokens["input"] or tokens["output"]):
        tokens["total"] = tokens["input"] + tokens["output"]
    return {"text": "\n".join(parts).strip(), "tokens": tokens, "cost": cost,
            "session_id": session, "errors": errors, "steps": steps}


def run_worker(model: str, prompt: str, workdir, *, opencode_bin: str = "opencode",
               timeout: float = 900.0, env: dict | None = None,
               answer_file: str | None = None, clock=time.time) -> WorkerResult:
    """Run one prompt as one ``opencode run`` worker process."""
    if not model.startswith(LOCAL_PREFIX) or "/" in model[len(LOCAL_PREFIX):]:
        raise OpenCodeWorkerError(f"model {model!r} is not an 'opencode/<id>' Zen free model id")
    if not isinstance(prompt, str) or not prompt.strip():
        raise OpenCodeWorkerError("prompt must be a non-empty string")
    if len(prompt) > 100_000:
        raise OpenCodeWorkerError(f"prompt is {len(prompt)} chars; argv limit is 100000")
    workdir = Path(workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    started = clock()
    t0 = time.monotonic()
    args = [opencode_bin, "run", "--format", "json", "--model", model, prompt]
    try:
        proc = subprocess.Popen(
            args, cwd=str(workdir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, env=_clean_env(env), start_new_session=True,
        )
    except FileNotFoundError as e:
        return WorkerResult(model=model, success=False, rc=None,
                            seconds=round(time.monotonic() - t0, 3),
                            error=f"opencode binary not found: {opencode_bin!r}", started=started)
    except OSError as e:  # pragma: no cover - defensive
        return WorkerResult(model=model, success=False, rc=None,
                            seconds=round(time.monotonic() - t0, 3),
                            error=f"cannot start opencode: {e}", started=started)
    timed_out = False
    out = err = ""
    try:
        out, err = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # pragma: no cover - defensive
            proc.kill()
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            out, err = "", ""
        rc = -9
    seconds = round(time.monotonic() - t0, 3)
    parsed = parse_events(out)
    text = parsed["text"]
    combined = f"{out or ''}\n{err or ''}"
    rate_limited = bool(RATE_LIMIT_RE.search(combined))
    match = RETRY_AFTER_RE.search(combined)
    retry_after = float(match.group(1)) if match else None
    error = parsed["errors"][0] if parsed["errors"] else None
    if timed_out:
        error = f"timeout after {timeout:g}s"
    elif rc != 0 and not error:
        error = ((err or "").strip() or (out or "").strip() or f"exit {rc}")[-400:]
    elif rc == 0 and not text and not error:
        error = "empty answer"
    success = (rc == 0 and not timed_out and bool(text))
    if answer_file:
        path = Path(answer_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text if success else (error or ""), encoding="utf-8")
    return WorkerResult(
        model=model, success=success, rc=rc, seconds=seconds, text=text[:20000],
        tokens=parsed["tokens"], cost=parsed["cost"], session_id=parsed["session_id"],
        error=None if success and not parsed["errors"] else (error or (parsed["errors"][0] if parsed["errors"] else None)),
        rate_limited=rate_limited, retry_after=retry_after, timed_out=timed_out,
        started=started,
    )


# --------------------------------------------------------------------------- pool

class WorkerPool:
    """Drain a JSONL job queue with ``opencode run`` workers on Zen free models.

    ``runner``, ``sleep`` and ``clock`` are injectable so the tests can prove
    rotation, backoff and concurrency without touching the network.
    """

    def __init__(self, cfg: dict, store: Store | None = None, *, runner=None,
                 discover=discover_models, sleep=time.sleep, clock=time.time,
                 env: dict | None = None):
        self.cfg = cfg
        self.store = store
        self.oc = cfg.get("opencode_workers") or {}
        self.state_dir = Path(cfg["server"]["state_dir"]).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.queue_file = Path(self.oc.get("queue_file") or self.state_dir / DEFAULT_QUEUE_FILE).expanduser()
        self.jobs_file = self.state_dir / JOBS_FILE
        self.state_file = self.state_dir / STATE_FILE
        self.desired_file = self.state_dir / DESIRED_FILE
        self.bin = self.oc.get("bin") or "opencode"
        self.max_concurrency = int(self.oc.get("max_concurrency") or 8)
        self.job_timeout = float(self.oc.get("job_timeout_seconds") or 900)
        self.max_attempts = max(1, int(self.oc.get("max_attempts") or 2))
        self.backoff_base = float(self.oc.get("backoff_base_seconds") or 30)
        self.backoff_max = float(self.oc.get("backoff_max_seconds") or 600)
        self.poll_seconds = float(self.oc.get("poll_seconds") or 2)
        self.retry_delay = float(self.oc.get("retry_delay_seconds") or 1)
        self._runner = runner or (lambda model, prompt, workdir, **kw: run_worker(
            model, prompt, workdir, opencode_bin=self.bin, timeout=self.job_timeout,
            env=env, **kw))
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
        self._backoff_until = float(state.get("backoff_until") or 0)
        self._rate_limit_streak = int(state.get("rate_limit_streak") or 0)
        self._jobs = {"done": int((state.get("jobs") or {}).get("done") or 0),
                      "failed": int((state.get("jobs") or {}).get("failed") or 0)}
        self._tokens = {k: int(v) for k, v in (state.get("tokens") or {}).items()
                        if k in self._tokens and isinstance(v, (int, float))}
        self._model_stats = dict(state.get("by_model") or {})

    def _desired(self) -> int:
        """Desired concurrency: the adapter's desired file if fresh, else the config."""
        try:
            raw = json.loads(self.desired_file.read_text())
            value = raw.get("desired") if isinstance(raw, dict) else raw
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                ts = raw.get("ts", self._clock()) if isinstance(raw, dict) else self._clock()
                if self._clock() - float(ts) <= 3600:
                    return max(0, min(int(value), self.max_concurrency))
        except (OSError, ValueError, TypeError):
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
                "backoff_until": self._backoff_until,
                "rate_limit_streak": self._rate_limit_streak,
                "jobs": dict(self._jobs),
                "tokens": dict(self._tokens),
                "by_model": {k: dict(v) for k, v in self._model_stats.items()},
                "models": list(self._models or []),
            }
        tmp = self.state_file.with_name(
            f".{STATE_FILE}.{os.getpid()}.{threading.get_ident()}.tmp")
        with self._state_lock:
            tmp.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_file)

    # -- queue -------------------------------------------------------------

    def enqueue(self, job: dict) -> dict:
        """Append one job to the queue file (the pool's only writer)."""
        if not isinstance(job, dict):
            raise OpenCodeWorkerError("job must be a JSON object")
        job = dict(job)
        job.setdefault("id", uuid.uuid4().hex[:12])
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.queue_file.with_suffix(self.queue_file.suffix + ".lock")
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with open(self.queue_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(job) + "\n")
            fcntl.flock(lock, fcntl.LOCK_UN)
        return job

    def queue_depth(self) -> int:
        try:
            with open(self.queue_file, encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        except OSError:
            return 0

    def claim_job(self) -> dict | None:
        """Pop the first job (atomically, across threads and processes)."""
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.queue_file.with_suffix(self.queue_file.suffix + ".lock")
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                try:
                    lines = self.queue_file.read_text(encoding="utf-8").splitlines(keepends=True)
                except FileNotFoundError:
                    return None
                index = next((i for i, line in enumerate(lines) if line.strip()), None)
                if index is None:
                    return None
                raw = lines.pop(index)
                tmp = self.queue_file.with_name(
                    f".{self.queue_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text("".join(lines), encoding="utf-8")
                os.replace(tmp, self.queue_file)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        try:
            job = json.loads(raw)
        except ValueError:
            return {"id": uuid.uuid4().hex[:12], "_invalid": raw[:200]}
        if not isinstance(job, dict):
            return {"id": uuid.uuid4().hex[:12], "_invalid": raw[:200]}
        return job

    # -- backoff -----------------------------------------------------------

    def _backoff_remaining(self) -> float:
        return max(0.0, self._backoff_until - self._clock())

    def _apply_backoff(self, retry_after: float | None = None) -> float:
        with self._lock:
            self._rate_limit_streak += 1
            delay = min(self.backoff_max, self.backoff_base * (2 ** min(self._rate_limit_streak - 1, 10)))
            if retry_after:
                delay = max(delay, float(retry_after))
            self._backoff_until = max(self._backoff_until, self._clock() + delay)
            remaining = self._backoff_until - self._clock()
        log.warning("opencode free tier rate limited; backing off %.1fs", remaining)
        return remaining

    def _next_model(self) -> str:
        with self._lock:
            model = self.models[self._rr % len(self.models)]
            self._rr += 1
        return model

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
            if result.rate_limited:
                self.store.record_rate_limit(PROVIDER, result.model[len(LOCAL_PREFIX):],
                                             result.retry_after)
                self.store.cool(PROVIDER, retry_after=result.retry_after)
        except Exception:  # noqa: BLE001 - accounting must never fail a completed job
            log.warning("opencode usage record failed", exc_info=True)

    def run_job(self, job: dict) -> dict:
        """Run one claimed job to a result record (with retry on another model)."""
        self._load_state()
        self.models  # resolve before any process starts
        job_id = str(job.get("id") or uuid.uuid4().hex[:12])
        started = self._clock()
        base = {"job_id": job_id, "started": started}
        if job.get("_invalid") is not None:
            record = {**base, "success": False, "seconds": 0.0,
                      "error": "invalid queue line (not a JSON object)", "attempts": []}
            self._finish(record, {})
            return record
        pinned = job.get("model")
        if pinned is not None:
            if pinned not in self.models:
                record = {**base, "success": False, "seconds": 0.0, "attempts": [],
                          "error": f"pinned model {pinned!r} is not in the resolved Zen free list"}
                self._finish(record, {})
                return record
            models = [pinned]
        else:
            models = [None] * self.max_attempts
        workdir = Path(job.get("workdir") or (self.state_dir / "opencode-jobs" / job_id)).expanduser()
        try:
            prompt = self._job_prompt(job)
        except (OpenCodeWorkerError, OSError) as e:
            record = {**base, "success": False, "seconds": 0.0, "attempts": [],
                      "error": f"cannot read job prompt: {e}"}
            self._finish(record, {})
            return record
        attempts: list[dict] = []
        answer: str | None = None
        last_error = None
        chosen: str | None = None
        with self._lock:
            self._inflight[job_id] = {"started": started}
        self._write_state()
        try:
            for attempt_index, wanted in enumerate(models):
                if attempt_index:
                    self._sleep(self.retry_delay)
                wait = self._backoff_remaining()
                if wait > 0:
                    self._sleep(wait)
                model = wanted or self._next_model()
                result: WorkerResult = self._runner(model, prompt, str(workdir))
                chosen = model
                self._record_attempt(result, job_id)
                attempts.append({
                    "model": model, "success": result.success, "rc": result.rc,
                    "seconds": result.seconds, "tokens": result.tokens,
                    "cost": result.cost, "session_id": result.session_id,
                    "error": result.error, "rate_limited": result.rate_limited,
                })
                if result.success:
                    answer = result.text
                    last_error = None
                    with self._lock:
                        self._rate_limit_streak = 0
                    break
                last_error = result.error or "opencode worker failed"
                if result.rate_limited:
                    self._apply_backoff(result.retry_after)
        finally:
            with self._lock:
                self._inflight.pop(job_id, None)

        success = answer is not None
        if success:
            workdir.mkdir(parents=True, exist_ok=True)
            (workdir / ANSWER_FILE).write_text(answer, encoding="utf-8")
            out = job.get("out")
            if isinstance(out, str) and out:
                out_path = Path(out).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(answer, encoding="utf-8")
        record = {
            **base, "job_id": job_id, "model": chosen, "success": success,
            "seconds": round(self._clock() - started, 3), "error": last_error,
            "answer_file": str(workdir / ANSWER_FILE) if success else None,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
            "attempts": attempts,
        }
        self._finish(record, attempts[-1]["tokens"] if attempts else {})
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
            with open(self.jobs_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        self._write_state()

    # -- drain loops -------------------------------------------------------

    def run_once(self, max_jobs: int | None = None, desired: int | None = None) -> dict:
        """Drain what the queue holds right now with up to ``desired`` workers.

        Stops early when a rate-limit backoff is active and nothing is in
        flight; remaining jobs stay in the queue for the next tick.
        """
        self._load_state()
        self.models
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
                    pending.append(pool.submit(self.run_job, job))
                if not pending:
                    break
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    pending.remove(future)
                    try:
                        results.append(future.result())
                    except Exception as e:  # noqa: BLE001 - a worker crash is a failed job
                        log.warning("opencode worker crashed", exc_info=True)
                        results.append({"success": False, "error": f"worker crashed: {e}"})
        summary = self.summary()
        summary["ran"] = len(results)
        summary["succeeded"] = sum(1 for r in results if r.get("success"))
        return summary

    def run_forever(self, max_jobs: int | None = None) -> None:  # pragma: no cover - service loop
        self._load_state()
        self.models
        ran = 0
        while True:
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
        with self._lock:
            return {
                "queue_file": str(self.queue_file),
                "queue_depth": self.queue_depth(),
                "desired": self._desired(),
                "running": len(self._inflight),
                "backoff_remaining": round(self._backoff_remaining(), 1),
                "jobs": dict(self._jobs),
                "tokens": dict(self._tokens),
                "by_model": {k: dict(v) for k, v in self._model_stats.items()},
                "models": list(self._models or []),
                "max_concurrency": self.max_concurrency,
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

    def __init__(self, autoscaler_cfg: dict | None = None):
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
        if time.time() - float(state.get("updated") or 0) > self.stale_seconds:
            return 0
        try:
            return max(0, int(state.get("running") or 0))
        except (TypeError, ValueError):
            return 0

    def set_workers(self, n: int) -> None:
        n = max(0, min(int(n), self.max_workers))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.desired_file.with_suffix(".desired.tmp")
        tmp.write_text(json.dumps({"desired": n, "ts": time.time(), "pid": os.getpid()}),
                       encoding="utf-8")
        os.replace(tmp, self.desired_file)
