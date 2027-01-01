"""Code worker: runs one prompt against the job worktree and reports what happened.

The default worker is ``opencode run --format json --model opencode/<id>`` on
the Zen free models — the same free worker family the megacook opencode adapter
already uses (``megacook.opencode_workers``), wrapped here in the bwrap sandbox
(see ``.sandbox``).  The worker edits files in its working directory; it never
commits, pushes or opens a pull request — the runner does that after the tests
and gates pass.

A ``CommandWorker`` runs any ``--worker-cmd`` executable with the prompt as its
last argument (sandboxed the same way).  Tests and other harnesses use it as a
scripted worker.
"""
from __future__ import annotations

import inspect
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..privacy import kill_switch_any_paths
from ..opencode_workers import (
    DEFAULT_MODEL_PRIORITY,
    RATE_LIMIT_RE,
    RETRY_AFTER_RE,
    parse_events,
)
from .sandbox import (
    SandboxError,
    bwrap_argv,
    default_auth_file,
    opencode_realpath,
    sandbox_available,
)

# Priority order over the live ``opencode models`` free list.  A model that is
# not in the live list simply fails over to the next one.
DEFAULT_MODELS = tuple("opencode/" + slug for slug in DEFAULT_MODEL_PRIORITY)

MAX_PROMPT_CHARS = 100_000
ANSWER_CHARS = 20_000


class WorkerError(RuntimeError):
    """The worker could not be started (missing binary, bad model id, ...)."""


@dataclass
class WorkerResult:
    model: str
    ok: bool
    rc: int | None
    seconds: float
    answer: str = ""
    error: str | None = None
    tokens: dict = field(default_factory=dict)
    cost: float = 0.0
    rate_limited: bool = False
    retry_after: float | None = None
    timed_out: bool = False
    sandboxed: bool = True

    def to_dict(self) -> dict:
        return {
            "model": self.model, "ok": self.ok, "rc": self.rc, "seconds": self.seconds,
            "error": self.error, "tokens": self.tokens, "cost": self.cost,
            "rate_limited": self.rate_limited, "retry_after": self.retry_after,
            "timed_out": self.timed_out, "sandboxed": self.sandboxed,
        }


def _kill_switch_refusal(model: str, path=None) -> WorkerResult | None:
    """A refusal result when the kill switch is on, else None.

    ``path`` is a configured kill-switch path or tuple of paths; every one
    is ORed with the env/user/system base checks (empty/None included).
    """
    if not kill_switch_any_paths(path):
        return None
    return WorkerResult(model=model, ok=False, rc=None, seconds=0.0,
                        error="kill switch is active: refusing to run a worker")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _wait(proc: subprocess.Popen, timeout: float):
    """Return ``(rc, stdout, stderr, timed_out, seconds)`` for a started worker."""
    t0 = time.monotonic()
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err, False, round(time.monotonic() - t0, 3)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            out, err = "", ""
        return -9, out, err, True, round(time.monotonic() - t0, 3)


class OpencodeCodeWorker:
    """``opencode run`` on Zen free models, sandboxed to the job worktree."""

    def __init__(self, *, models=None, binary: str = "opencode", timeout: float = 900.0,
                 sandbox: bool = True, home=None, auth_file=None, bwrap: str = "bwrap",
                 kill_switch_path: str | tuple[str, ...] | None = None):
        self.models = list(models or DEFAULT_MODELS)
        if not self.models:
            raise WorkerError("no worker models configured")
        for model in self.models:
            if not isinstance(model, str) or not model.startswith("opencode/") \
                    or "/" in model[len("opencode/"):] or len(model) <= len("opencode/"):
                raise WorkerError(
                    f"model {model!r} must be an opencode/<id> Zen free model id")
        self.binary = binary
        self.timeout = float(timeout)
        self.sandbox = bool(sandbox)
        self.home = Path(home) if home else Path.home()
        self.auth_file = Path(auth_file) if auth_file else default_auth_file(self.home)
        self.bwrap = bwrap
        self.kill_switch_path = kill_switch_path
        self._resolved: Path | None = None

    # -- command ---------------------------------------------------------
    def resolved_binary(self) -> Path:
        if self._resolved is None:
            try:
                self._resolved = opencode_realpath(self.binary)
            except SandboxError as e:
                raise WorkerError(str(e)) from e
        return self._resolved

    def argv(self, model: str, prompt: str, *, workdir) -> list[str]:
        inner = [str(self.resolved_binary()), "run", "--format", "json", "--auto",
                 "--model", model, prompt]
        if not self.sandbox:
            return inner
        ro_files = [(self.resolved_binary(), str(self.resolved_binary()))]
        if self.auth_file.exists():
            ro_files.append((self.auth_file, self.auth_file))
        return bwrap_argv(inner, workdir=workdir, home=self.home, ro_files=ro_files,
                          bwrap=self.bwrap)

    def env(self) -> dict:
        # The sandbox sets its own clean environment; outside the sandbox we
        # still never hand the worker router/provider secrets or PYTHONPATH.
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        for name in list(env):
            if name.startswith(("MEGACOOK_", "HERMES_", "BIGZ_", "GH_", "GITHUB_", "ZENITH_")):
                env.pop(name, None)
        if not self.sandbox:
            env.pop("OPENCODE_GO_API_KEY", None)
        return env

    # -- one run ---------------------------------------------------------
    def run(self, prompt: str, *, workdir, model: str | None = None,
            kill_switch_path=None) -> WorkerResult:
        model = model or self.models[0]
        refusal = _kill_switch_refusal(
            model, (self.kill_switch_path, kill_switch_path))
        if refusal is not None:
            return refusal
        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkerError("prompt must be a non-empty string")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise WorkerError(f"prompt is {len(prompt)} chars; limit is {MAX_PROMPT_CHARS}")
        work = Path(workdir).expanduser()
        if not work.is_dir():
            raise WorkerError(f"workdir does not exist: {work}")
        if self.sandbox and not sandbox_available(self.bwrap):
            raise WorkerError("bwrap is not installed; refusing to run an unsandboxed worker "
                              "(pass --no-sandbox to override)")
        argv = self.argv(model, prompt, workdir=work)
        try:
            proc = subprocess.Popen(
                argv, cwd=str(work), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL, text=True, env=self.env(), start_new_session=True,
            )
        except FileNotFoundError as e:
            raise WorkerError(f"worker binary not found: {e}") from e
        except OSError as e:
            raise WorkerError(f"cannot start worker: {e}") from e
        rc, out, err, timed_out, seconds = _wait(proc, self.timeout)
        parsed = parse_events(out or "")
        answer = parsed["text"]
        combined = f"{out or ''}\n{err or ''}"
        match = RETRY_AFTER_RE.search(combined)
        error = parsed["errors"][0] if parsed["errors"] else None
        if timed_out:
            error = f"timeout after {self.timeout:g}s"
        elif rc != 0 and not error:
            error = ((err or "").strip() or (out or "").strip() or f"exit {rc}")[-400:]
        elif rc == 0 and not answer and not error:
            error = "empty answer"
        ok = bool(rc == 0 and not timed_out and answer)
        return WorkerResult(
            model=model, ok=ok, rc=rc, seconds=seconds, answer=answer[:ANSWER_CHARS],
            error=None if ok and not parsed["errors"] else (error or (parsed["errors"][0] if parsed["errors"] else None)),
            tokens=parsed["tokens"], cost=parsed["cost"],
            rate_limited=bool(RATE_LIMIT_RE.search(combined)),
            retry_after=float(match.group(1)) if match else None,
            timed_out=timed_out, sandboxed=self.sandbox,
        )

    def run_with_failover(self, prompt: str, *, workdir, rotate: int = 0,
                          kill_switch_path=None) -> WorkerResult:
        """Try the models in order (starting at ``rotate``) until one answers.

        The Zen free tier is a per-IP bucket shared by every model on the rig,
        so a rate limit stops the rotation instead of burning the rest.
        """
        last: WorkerResult | None = None
        total_seconds = 0.0
        tokens: dict = {}
        refusal = _kill_switch_refusal(
            self.models[0], (self.kill_switch_path, kill_switch_path))
        if refusal is not None:
            return refusal
        for i in range(len(self.models)):
            model = self.models[(rotate + i) % len(self.models)]
            # Tolerate monkeypatched/legacy run() without the parameter;
            # the refusal check above already ORed the per-job path.
            if "kill_switch_path" in inspect.signature(self.run).parameters:
                res = self.run(prompt, workdir=workdir, model=model,
                               kill_switch_path=kill_switch_path)
            else:
                res = self.run(prompt, workdir=workdir, model=model)
            total_seconds += res.seconds
            if res.ok:
                res.seconds = round(total_seconds, 3)
                return res
            for key, value in (res.tokens or {}).items():
                if isinstance(value, int):
                    tokens[key] = tokens.get(key, 0) + value
            last = res
            if res.rate_limited:
                break
        assert last is not None
        last.seconds = round(total_seconds, 3)
        last.tokens = tokens
        errors = [a for a in [last.error] if a]
        last.error = "; ".join(errors)[:400] or "no worker model answered"
        return last


class CommandWorker:
    """Run ``<worker_cmd> <prompt>`` in the worktree — a scripted or alternative worker."""

    def __init__(self, worker_cmd, *, timeout: float = 900.0, sandbox: bool = True,
                 home=None, extra_args=(), bwrap: str = "bwrap",
                 kill_switch_path: str | tuple[str, ...] | None = None):
        if isinstance(worker_cmd, str):
            worker_cmd = [worker_cmd]
        self.worker_cmd = [str(p) for p in worker_cmd]
        if not self.worker_cmd:
            raise WorkerError("worker_cmd is empty")
        self.models = ["cmd:" + Path(self.worker_cmd[0]).name]
        self.timeout = float(timeout)
        self.sandbox = bool(sandbox)
        self.home = Path(home) if home else Path.home()
        self.extra_args = [str(a) for a in extra_args]
        self.bwrap = bwrap
        self.kill_switch_path = kill_switch_path

    def argv(self, prompt: str, *, workdir) -> list[str]:
        inner = [*self.worker_cmd, *self.extra_args, prompt]
        if not self.sandbox:
            return inner
        binary = Path(self.worker_cmd[0]).expanduser().resolve()
        ro_files = [(binary, str(binary))]
        return bwrap_argv(inner, workdir=workdir, home=self.home, ro_files=ro_files,
                          bwrap=self.bwrap)

    def run_with_failover(self, prompt: str, *, workdir, rotate: int = 0,
                          kill_switch_path=None) -> WorkerResult:
        refusal = _kill_switch_refusal(
            self.models[0], (self.kill_switch_path, kill_switch_path))
        if refusal is not None:
            return refusal
        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkerError("prompt must be a non-empty string")
        work = Path(workdir).expanduser()
        if not work.is_dir():
            raise WorkerError(f"workdir does not exist: {work}")
        if self.sandbox and not sandbox_available(self.bwrap):
            raise WorkerError("bwrap is not installed; refusing to run an unsandboxed worker "
                              "(pass --no-sandbox to override)")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        try:
            proc = subprocess.Popen(
                self.argv(prompt, workdir=work), cwd=str(work), stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, env=env,
                start_new_session=True,
            )
        except FileNotFoundError as e:
            raise WorkerError(f"worker command not found: {e}") from e
        rc, out, err, timed_out, seconds = _wait(proc, self.timeout)
        text = (out or "").strip()
        error = None
        if timed_out:
            error = f"timeout after {self.timeout:g}s"
        elif rc != 0:
            error = ((err or "").strip() or text or f"exit {rc}")[-400:]
        ok = bool(rc == 0 and not timed_out)
        return WorkerResult(model=self.models[0], ok=ok, rc=rc, seconds=seconds,
                            answer=text[:ANSWER_CHARS], error=error, timed_out=timed_out,
                            sandboxed=self.sandbox)


def worker_from_command(worker_cmd, *, timeout: float = 900.0, sandbox: bool = True,
                        home=None) -> CommandWorker:
    return CommandWorker(worker_cmd, timeout=timeout, sandbox=sandbox, home=home)
