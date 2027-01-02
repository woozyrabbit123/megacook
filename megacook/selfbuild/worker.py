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

import itertools
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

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
# A worker run longer than a week is a configuration error, not a plan; the
# cap also keeps inf/huge timeouts away from subprocess.communicate().
MAX_TIMEOUT_SECONDS = 7 * 24 * 3600.0
MAX_MODELS = 64
_MODEL_RE = re.compile(r"^opencode/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_LIKE_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)")
_SANDBOX_FLAGS = ["--ro-bind / /", "--tmpfs $HOME", "--tmpfs /run",
                  "--tmpfs /tmp", "--bind <workdir> <workdir>",
                  "--ro-bind <workdir>/.git", "--dev /dev", "--proc /proc",
                  "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                  "--die-with-parent", "--new-session", "--clearenv"]
_SANDBOX_ENV_NAMES = ["HOME", "LANG", "PATH", "TMPDIR"]


class WorkerError(RuntimeError):
    """The worker could not be started (missing binary, bad model id, ...)."""


def _validate_timeout(timeout) -> float:
    """Finite, positive, sane timeout; rejects bool/str/inf/nan/huge."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise WorkerError("timeout must be a number of seconds")
    try:
        value = float(timeout)
    except OverflowError:
        raise WorkerError("timeout is too large") from None
    if not math.isfinite(value) or value <= 0 or value > MAX_TIMEOUT_SECONDS:
        raise WorkerError(
            f"timeout must be finite, > 0 and <= {MAX_TIMEOUT_SECONDS:g}s")
    return value


def _validate_models(models) -> list:
    """Strict opencode/<id> free-model list; never echoes a bad entry.

    A malformed entry may carry a pasted secret, so errors describe the
    shape required, not the value received.  Duplicates are refused: a
    repeated model is not failover, it just burns the same bucket twice.
    """
    if isinstance(models, (str, bytes, dict, set, frozenset)):
        raise WorkerError("models must be a list of opencode/<id> model ids")
    try:
        # Bounded materialisation: a hostile/infinite iterable cannot hang us.
        models = list(itertools.islice(iter(models), MAX_MODELS + 1))
    except TypeError:
        raise WorkerError("models must be a list of opencode/<id> model ids") from None
    if not models:
        raise WorkerError("no worker models configured")
    if len(models) > MAX_MODELS:
        raise WorkerError(f"too many worker models (limit {MAX_MODELS})")
    out = []
    for model in models:
        if not isinstance(model, str) or not _MODEL_RE.match(model):
            raise WorkerError(
                "every model must be an opencode/<id> Zen free model id")
        if model in out:
            raise WorkerError("worker models must not contain duplicates")
        out.append(model)
    return out


def _validate_sandbox(sandbox) -> bool:
    if not isinstance(sandbox, bool):
        raise WorkerError("sandbox must be True or False")
    return sandbox


def _validate_name(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip() \
            or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise WorkerError(f"{what} must be a non-empty string without control characters")
    return value


def _validate_rotate(rotate, count: int) -> int:
    if isinstance(rotate, bool) or not isinstance(rotate, int):
        raise WorkerError("rotate must be an integer")
    return rotate % count


def _binary_info(configured: str) -> dict:
    """Resolved presence of a binary, without spawning it."""
    if "/" in configured:
        try:
            path = Path(configured).expanduser()
        except (RuntimeError, ValueError):
            return {"configured": configured, "resolved": None,
                    "present": False, "executable": False}
        present = path.is_file()
        resolved = str(path.resolve()) if present else None
        executable = bool(present and os.access(path, os.X_OK))
    else:
        found = shutil.which(configured)
        present = bool(found) and Path(found).is_file()
        resolved = str(Path(found).resolve()) if present else None
        executable = bool(present and os.access(found, os.X_OK))
    return {"configured": configured, "resolved": resolved,
            "present": present, "executable": executable}


def _env_name_report(env: dict) -> tuple[list, int, list]:
    """(valid sorted names, invalid-name count, secret-like names).

    Values are never returned, and a malformed name (which could itself
    embed a secret) is counted, not echoed.
    """
    names, invalid = [], 0
    for name in env:
        if isinstance(name, str) and _ENV_NAME_RE.match(name):
            names.append(name)
        else:
            invalid += 1
    names.sort()
    secret_like = [n for n in names if _SECRET_LIKE_RE.search(n)]
    return names, invalid, secret_like


def _workdir_info(workdir) -> dict:
    if workdir is None:
        return {"given": False, "present": None}
    if not isinstance(workdir, (str, os.PathLike)):
        raise WorkerError("workdir must be a path")
    try:
        present = Path(workdir).expanduser().is_dir()
    except (RuntimeError, ValueError, OSError):
        present = False
    return {"given": True, "present": present}


def _finish_plan(plan: dict) -> dict:
    plan["ready"] = not plan["problems"]
    return plan


def _explain_plan(plan: dict) -> str:
    lines = [
        f"worker plan ({plan['kind']}, dry-run: spawns nothing)",
        f"ready: {plan['ready']}",
        f"binary: {plan['binary']['resolved'] or plan['binary']['configured']}"
        f" (present={plan['binary']['present']},"
        f" executable={plan['binary']['executable']})",
        "failover order: " + " -> ".join(plan["rotation"]["order"]),
        "argv: " + shlex.join(plan["argv_template"]),
        "prompt: last argument, withheld from this plan",
        "env names (values withheld): " + ", ".join(plan["env_names"]),
        f"timeout: {plan['timeout_seconds']:g}s per run",
        f"sandbox: {'bwrap ' + ' '.join(plan['sandbox']['flags']) if plan['sandbox']['enabled'] else 'DISABLED'}",
    ]
    if plan["secret_like_env_names"]:
        lines.append("secret-like env names reaching the worker: "
                     + ", ".join(plan["secret_like_env_names"]))
    for problem in plan["problems"]:
        lines.append("problem: " + problem)
    for warning in plan["warnings"]:
        lines.append("warning: " + warning)
    return "\n".join(lines)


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
                 sandbox: bool = True, home=None, auth_file=None, bwrap: str = "bwrap"):
        # None / [] means "the free-model priority list", not "no models".
        self.models = _validate_models(
            list(DEFAULT_MODELS)
            if models is None or (isinstance(models, (list, tuple)) and not models)
            else models)
        self.binary = _validate_name(binary, "binary")
        self.timeout = _validate_timeout(timeout)
        self.sandbox = _validate_sandbox(sandbox)
        bwrap = _validate_name(bwrap, "bwrap")
        self.home = Path(home) if home else Path.home()
        self.auth_file = Path(auth_file) if auth_file else default_auth_file(self.home)
        self.bwrap = bwrap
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

    def plan(self, *, rotate: int = 0, workdir=None) -> dict:
        """Dry-run explanation of the next failover run. Spawns nothing.

        Takes no prompt, so the prompt cannot leak into the plan; env is
        reported as names only.  Malformed (possibly mutated) config fails
        closed with WorkerError; a merely missing binary/bwrap/workdir is
        reported in ``problems`` with ``ready=False`` instead of raising.
        """
        models = _validate_models(self.models)
        timeout = _validate_timeout(self.timeout)
        sandbox = _validate_sandbox(self.sandbox)
        binary = _validate_name(self.binary, "binary")
        bwrap = _validate_name(self.bwrap, "bwrap")
        start = _validate_rotate(rotate, len(models))
        order = [models[(start + i) % len(models)] for i in range(len(models))]
        info = _binary_info(binary)
        host_names, invalid, _ = _env_name_report(self.env())
        if sandbox:
            env_names, secret_like = list(_SANDBOX_ENV_NAMES), []
        else:
            env_names = host_names
            secret_like = [n for n in env_names if _SECRET_LIKE_RE.search(n)]
        bwrap_present = sandbox_available(bwrap) if sandbox else None
        try:
            auth_present = bool(self.auth_file.exists())
        except (OSError, AttributeError):
            auth_present = False
        wd = _workdir_info(workdir)
        problems, warnings = [], []
        if not info["present"]:
            problems.append("worker binary not found")
        elif not info["executable"]:
            problems.append("worker binary is not executable")
        if sandbox and not bwrap_present:
            problems.append("bwrap not found; sandboxed run would be refused")
        if wd["given"] and not wd["present"]:
            problems.append("workdir does not exist")
        if not sandbox:
            warnings.append("sandbox disabled: worker runs with host HOME/env filtering only")
        if not auth_present:
            warnings.append("opencode auth file not present")
        if secret_like:
            warnings.append("secret-like env names reach the unsandboxed worker (values withheld)")
        return _finish_plan({
            "kind": "opencode", "dry_run": True, "spawns": False,
            "binary": info, "models": models,
            "rotation": {"rotate": start, "order": order,
                         "rate_limit_stops_rotation": True},
            "argv_template": [info["resolved"] or binary, "run", "--format",
                              "json", "--auto", "--model", order[0], "<prompt>"],
            "prompt": {"position": "last", "withheld": True},
            "env_names": env_names, "host_env_names": host_names,
            "env_values_withheld": True, "invalid_env_name_count": invalid,
            "secret_like_env_names": secret_like,
            "timeout_seconds": timeout,
            "sandbox": {"enabled": sandbox, "bwrap": bwrap,
                        "bwrap_present": bwrap_present,
                        "flags": list(_SANDBOX_FLAGS) if sandbox else []},
            "auth_file_present": auth_present, "workdir": wd,
            "problems": problems, "warnings": warnings,
        })

    def explain(self, *, rotate: int = 0, workdir=None) -> str:
        """Human-readable :meth:`plan`; same no-prompt/no-env-value rules."""
        return _explain_plan(self.plan(rotate=rotate, workdir=workdir))

    # -- one run ---------------------------------------------------------
    def run(self, prompt: str, *, workdir, model: str | None = None) -> WorkerResult:
        _validate_timeout(self.timeout)
        _validate_sandbox(self.sandbox)
        model = _validate_models([model or _validate_models(self.models)[0]])[0]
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

    def run_with_failover(self, prompt: str, *, workdir, rotate: int = 0) -> WorkerResult:
        """Try the models in order (starting at ``rotate``) until one answers.

        The Zen free tier is a per-IP bucket shared by every model on the rig,
        so a rate limit stops the rotation instead of burning the rest.
        """
        _validate_rotate(rotate, len(_validate_models(self.models)))
        last: WorkerResult | None = None
        total_seconds = 0.0
        tokens: dict = {}
        for i in range(len(self.models)):
            model = self.models[(rotate + i) % len(self.models)]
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


def _validate_worker_cmd(worker_cmd) -> list:
    if isinstance(worker_cmd, str):
        worker_cmd = [worker_cmd]
    if isinstance(worker_cmd, (list, tuple)) and not worker_cmd:
        raise WorkerError("worker_cmd is empty")
    if not isinstance(worker_cmd, (list, tuple)):
        raise WorkerError("worker_cmd must be a non-empty command list")
    cmd = []
    for part in worker_cmd:
        if not isinstance(part, str):
            raise WorkerError("worker_cmd entries must be strings")
        cmd.append(part)
    _validate_name(cmd[0], "worker_cmd[0]")
    return cmd


def _validate_extra_args(extra_args) -> list:
    if isinstance(extra_args, (str, bytes)) \
            or not isinstance(extra_args, (list, tuple)):
        raise WorkerError("extra_args must be a list of strings")
    if any(not isinstance(a, str) for a in extra_args):
        raise WorkerError("extra_args entries must be strings")
    return list(extra_args)


class CommandWorker:
    """Run ``<worker_cmd> <prompt>`` in the worktree — a scripted or alternative worker."""

    def __init__(self, worker_cmd, *, timeout: float = 900.0, sandbox: bool = True,
                 home=None, extra_args=(), bwrap: str = "bwrap"):
        self.worker_cmd = _validate_worker_cmd(worker_cmd)
        self.models = ["cmd:" + Path(self.worker_cmd[0]).name]
        self.timeout = _validate_timeout(timeout)
        self.sandbox = _validate_sandbox(sandbox)
        self.home = Path(home) if home else Path.home()
        self.extra_args = _validate_extra_args(extra_args)
        self.bwrap = _validate_name(bwrap, "bwrap")

    def argv(self, prompt: str, *, workdir) -> list[str]:
        inner = [*self.worker_cmd, *self.extra_args, prompt]
        if not self.sandbox:
            return inner
        binary = Path(self.worker_cmd[0]).expanduser().resolve()
        ro_files = [(binary, str(binary))]
        return bwrap_argv(inner, workdir=workdir, home=self.home, ro_files=ro_files,
                          bwrap=self.bwrap)

    def env(self) -> dict:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        return env

    def plan(self, *, rotate: int = 0, workdir=None) -> dict:
        """Dry-run explanation; spawns nothing, withholds prompt/args/env values.

        Command/extra arguments are reported as ``<arg>`` placeholders with
        counts only: unlike the fixed opencode argv, they are operator text
        that may embed a key, so the plan never echoes them.
        """
        cmd = _validate_worker_cmd(self.worker_cmd)
        extra = _validate_extra_args(self.extra_args)
        timeout = _validate_timeout(self.timeout)
        sandbox = _validate_sandbox(self.sandbox)
        bwrap = _validate_name(self.bwrap, "bwrap")
        _validate_rotate(rotate, 1)
        info = _binary_info(cmd[0])
        host_names, invalid, host_secret = _env_name_report(self.env())
        if sandbox:
            env_names, secret_like = list(_SANDBOX_ENV_NAMES), []
        else:
            env_names, secret_like = host_names, host_secret
        bwrap_present = sandbox_available(bwrap) if sandbox else None
        wd = _workdir_info(workdir)
        problems, warnings = [], []
        if not info["present"]:
            problems.append("worker binary not found")
        elif not info["executable"]:
            problems.append("worker binary is not executable")
        if sandbox and not bwrap_present:
            problems.append("bwrap not found; sandboxed run would be refused")
        if wd["given"] and not wd["present"]:
            problems.append("workdir does not exist")
        if not sandbox:
            warnings.append("sandbox disabled: worker runs with host HOME/env filtering only")
        if secret_like:
            warnings.append("secret-like env names reach the unsandboxed worker (values withheld)")
        model = "cmd:" + Path(cmd[0]).name
        return _finish_plan({
            "kind": "command", "dry_run": True, "spawns": False,
            "binary": info, "models": [model],
            "rotation": {"rotate": 0, "order": [model],
                         "rate_limit_stops_rotation": False},
            "argv_template": [cmd[0]] + ["<arg>"] * (len(cmd) - 1 + len(extra))
                             + ["<prompt>"],
            "command_arg_count": len(cmd) - 1 + len(extra),
            "extra_arg_count": len(extra),
            "prompt": {"position": "last", "withheld": True},
            "env_names": env_names, "host_env_names": host_names,
            "env_values_withheld": True, "invalid_env_name_count": invalid,
            "secret_like_env_names": secret_like,
            "timeout_seconds": timeout,
            "sandbox": {"enabled": sandbox, "bwrap": bwrap,
                        "bwrap_present": bwrap_present,
                        "flags": list(_SANDBOX_FLAGS) if sandbox else []},
            "workdir": wd, "problems": problems, "warnings": warnings,
        })

    def explain(self, *, rotate: int = 0, workdir=None) -> str:
        """Human-readable :meth:`plan`; same withholding rules."""
        return _explain_plan(self.plan(rotate=rotate, workdir=workdir))

    def run_with_failover(self, prompt: str, *, workdir, rotate: int = 0) -> WorkerResult:
        _validate_timeout(self.timeout)
        _validate_sandbox(self.sandbox)
        _validate_worker_cmd(self.worker_cmd)
        _validate_extra_args(self.extra_args)
        _validate_rotate(rotate, 1)
        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkerError("prompt must be a non-empty string")
        work = Path(workdir).expanduser()
        if not work.is_dir():
            raise WorkerError(f"workdir does not exist: {work}")
        if self.sandbox and not sandbox_available(self.bwrap):
            raise WorkerError("bwrap is not installed; refusing to run an unsandboxed worker "
                              "(pass --no-sandbox to override)")
        try:
            proc = subprocess.Popen(
                self.argv(prompt, workdir=work), cwd=str(work), stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, env=self.env(),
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


def worker_plan(worker, *, rotate: int = 0, workdir=None) -> dict:
    """Plan for either worker type; spawns nothing, leaks no prompt/env values."""
    if not isinstance(worker, (OpencodeCodeWorker, CommandWorker)):
        raise WorkerError("worker_plan needs an OpencodeCodeWorker or CommandWorker")
    return worker.plan(rotate=rotate, workdir=workdir)


def worker_explain(worker, *, rotate: int = 0, workdir=None) -> str:
    """Human-readable :func:`worker_plan`."""
    return _explain_plan(worker_plan(worker, rotate=rotate, workdir=workdir))
