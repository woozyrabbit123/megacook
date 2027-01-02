"""Built-in Hermes worker adapter for the autoscaler (plugin protocol).

INSTALL.md section 6 used to be a TODO: the generic ``command`` adapter runs
shell strings, ignores ``dry_run`` itself (only the autoscaler loop gates
it), and the ``plugin`` path in :func:`megacook.autoscaler.make_adapter`
strips no secrets from child processes. This module is the Hermes-specific
adapter users can select instead::

    [autoscaler.adapter]
    type = "plugin"
    plugin = "megacook.hermes_adapter:HermesAdapter"

    [autoscaler.adapter.queue_depth]
    command = ["your-hermes-command", "queue-depth"]      # argv array only

    [autoscaler.adapter.current_workers]
    command = ["your-hermes-command", "workers", "get"]

    [autoscaler.adapter.set_workers]
    command = ["your-hermes-command", "workers", "set", "{n}"]

No Hermes command is assumed: the exact Hermes kanban CLI/API differs by
version, so the three commands must be the operator's verified commands for
their Hermes. Everything around them has a safe default:

* **Dry-run is respected by the adapter itself.** ``dry_run`` defaults to
  true; while it is not exactly ``false``, :meth:`HermesAdapter.set_workers`
  validates and records the desired count but spawns nothing. Read commands
  still run so the autoscaler can log the decision it would have taken.
* **No shell, ever.** Commands must be argument arrays. A shell string is
  refused at construction, ``{n}`` is substituted only with a validated
  integer (also exported as ``MEGACOOK_WORKERS``), and every other argument
  reaches the child as one literal argv entry.
* **Fail closed.** Missing/placeholder commands, malformed config, a
  missing binary, a non-zero exit, a timeout, oversized or non-UTF-8
  output, and any read output that is not a plain non-negative integer (or
  JSON selected by ``json_path``) raise instead of guessing a count. A
  not-configured adapter raises :class:`HermesAdapterNotConfigured`, an
  :class:`~megacook.autoscaler.AdapterNotConfigured`, so the autoscaler
  logs it in dry-run and exits rather than silently doing nothing live.
* **Secrets and code-injection environment are stripped** from children:
  names that look like credentials (``*_API_KEY``, ``*_TOKEN``,
  ``*_SECRET``, ...), the heartbeat secret, and loader/interpreter hooks
  (``LD_PRELOAD``, ``PYTHONPATH``, ``BASH_ENV``, ...). An operator whose
  Hermes command genuinely needs one variable names it in
  ``pass_env = ["HERMES_TOKEN"]``; the heartbeat secret and the loader
  hooks can never be passed through. ``hide_env`` strips extra names and wins over ``pass_env``.
* **Bounded.** ``set_workers`` accepts only ``0..max_workers`` (itself
  validated to 1..32), each command has a validated timeout, output is
  capped while it is read (a flooding child is killed, not buffered), and
  a timed-out child's whole process group is reaped.

Linux only, standard library only. This adapter never makes a network
request, never spends, and never sends anything: it runs only the three
local commands the operator configured.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import select
import subprocess
import sys
import time

from .autoscaler import AdapterNotConfigured
from .hooks import kill_and_reap

if sys.platform != "linux":  # pragma: no cover - Linux-only package
    raise ImportError("megacook.hermes_adapter is Linux-only")

log = logging.getLogger("megacook")

__all__ = ["HermesAdapter", "HermesWorkerAdapter", "HermesAdapterError",
           "HermesAdapterNotConfigured"]

_OPERATIONS = ("queue_depth", "current_workers", "set_workers")
# Keys the shipped config template already puts in each sub-table. url /
# token_env must be empty: a configured HTTP endpoint must never be silently
# ignored by an adapter that runs local commands instead.
_SPEC_KEYS = frozenset({"command", "json_path", "timeout_seconds", "url",
                        "method", "token_env", "body_field"})
_ADAPTER_KEYS = frozenset({"type", "plugin", "pass_env", "hide_env",
                           "verify_set_workers"} | set(_OPERATIONS))

MAX_OUTPUT_BYTES = 64 * 1024
MAX_COUNT = 1_000_000_000
MAX_TIMEOUT_SECONDS = 300.0
DEFAULT_TIMEOUT_SECONDS = 15.0
_REAP_TIMEOUT_SECONDS = 5.0

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_JSON_PATH_PART = re.compile(r"[A-Za-z0-9_-]+\Z")
_SECRET_MARKERS = ("API_KEY", "ACCESS_KEY", "ACCOUNT_ID", "SECRET",
                   "TOKEN", "PASSWORD", "PASSWD", "PRIVATE_KEY",
                   "CREDENTIAL", "AUTH", "BEARER", "SESSION", "COOKIE")
# Environment that changes what code a child process loads. Passing any of
# these through would let the autoscaler's own environment inject code into
# the Hermes command, so they are stripped and cannot be re-added.
_NEVER_PASS = frozenset({
    "MEGACOOK_HEARTBEAT_SECRET", "LD_PRELOAD", "LD_LIBRARY_PATH",
    "LD_AUDIT", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "BASH_ENV",
    "ENV", "SHELLOPTS", "BASHOPTS", "IFS",
})


class HermesAdapterError(RuntimeError):
    """A Hermes command failed or returned something unusable."""


class HermesAdapterNotConfigured(HermesAdapterError, AdapterNotConfigured):
    """The Hermes commands are not (fully) configured; nothing may scale."""


def _is_secret_name(name: str) -> bool:
    upper = name.upper()
    return upper in _NEVER_PASS or upper.endswith("_KEY") or any(
        marker in upper for marker in _SECRET_MARKERS)


def _env_name_list(value, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"autoscaler.adapter.{where} must be an array of "
                         f"environment variable names")
    names = []
    for name in value:
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
            raise ValueError(f"autoscaler.adapter.{where} entry {name!r} is "
                             f"not an environment variable name")
        if name not in names:
            names.append(name)
    return names


def _valid_timeout(value, where: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 < value <= MAX_TIMEOUT_SECONDS
            or not math.isfinite(value)):
        raise ValueError(f"{where} must be a finite number in "
                         f"(0, {MAX_TIMEOUT_SECONDS:g}] seconds, got {value!r}")
    return float(value)


class HermesAdapter:
    """Autoscaler plugin adapter driving Hermes via configured commands.

    ``make_adapter`` instantiates plugins as ``Cls(cfg["autoscaler"])``;
    a full config dict with an ``autoscaler`` table is also accepted for
    direct use. Construction validates the whole configuration eagerly so
    a typo fails at startup, not mid-cycle.
    """

    def __init__(self, autoscaler_cfg: dict | None = None):
        cfg = autoscaler_cfg or {}
        if not isinstance(cfg, dict):
            raise ValueError("HermesAdapter config must be the autoscaler "
                             "config table (a dict)")
        if "adapter" not in cfg and isinstance(cfg.get("autoscaler"), dict):
            cfg = cfg["autoscaler"]
        self.cfg = cfg

        dry_run = cfg.get("dry_run", True)
        if not isinstance(dry_run, bool):
            raise ValueError("autoscaler.dry_run must be true or false, "
                             f"got {dry_run!r}")
        self.dry_run = dry_run

        max_workers = cfg.get("max_workers", 8)
        if (isinstance(max_workers, bool) or not isinstance(max_workers, int)
                or not 1 <= max_workers <= 32):
            raise ValueError("autoscaler.max_workers must be an integer "
                             f"between 1 and 32, got {max_workers!r}")
        self.max_workers = max_workers

        self.timeout = _valid_timeout(
            cfg.get("adapter_timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
            "autoscaler.adapter_timeout_seconds")

        adapter = cfg.get("adapter")
        if not isinstance(adapter, dict):
            raise HermesAdapterNotConfigured(
                "configure autoscaler.adapter for Hermes: set type = "
                "\"plugin\" and plugin = "
                "\"megacook.hermes_adapter:HermesAdapter\" plus the three "
                "verified Hermes commands (INSTALL.md section 6)")
        unknown = sorted(set(adapter) - _ADAPTER_KEYS)
        if unknown:
            raise ValueError("unknown autoscaler.adapter keys for the Hermes "
                             "adapter: " + ", ".join(unknown))
        if adapter.get("type", "plugin") != "plugin":
            raise ValueError("autoscaler.adapter.type must be \"plugin\" for "
                             "the Hermes adapter, got "
                             f"{adapter.get('type')!r}; the generic "
                             "command/http adapters do not apply its "
                             "dry-run, no-shell and secret-stripping rules")
        plugin = adapter.get("plugin", "megacook.hermes_adapter:HermesAdapter")
        if plugin != "megacook.hermes_adapter:HermesAdapter":
            raise ValueError("autoscaler.adapter.plugin must be "
                             "\"megacook.hermes_adapter:HermesAdapter\" for "
                             f"this adapter, got {plugin!r}")

        verify = adapter.get("verify_set_workers", False)
        if not isinstance(verify, bool):
            raise ValueError("autoscaler.adapter.verify_set_workers must be "
                             f"true or false, got {verify!r}")
        self.verify_set_workers = verify

        self.pass_env = _env_name_list(adapter.get("pass_env"), "pass_env")
        refused = [name for name in self.pass_env if name in _NEVER_PASS]
        if refused:
            raise ValueError("autoscaler.adapter.pass_env may not pass "
                             + ", ".join(sorted(refused))
                             + " to Hermes commands")
        self.hide_env = _env_name_list(adapter.get("hide_env"), "hide_env")

        self._specs = {name: self._validate_spec(name, adapter.get(name))
                       for name in _OPERATIONS}
        # Last count set_workers was asked for, applied or (dry-run) not.
        self.last_desired_workers: int | None = None

    # ------------------------------------------------------------ config

    def _validate_spec(self, name: str, spec) -> dict:
        where = f"autoscaler.adapter.{name}"
        if not isinstance(spec, dict):
            raise HermesAdapterNotConfigured(
                f"configure {where}.command with the verified Hermes "
                f"command for {name} (INSTALL.md section 6)")
        unknown = sorted(set(spec) - _SPEC_KEYS)
        if unknown:
            raise ValueError(f"unknown {where} keys for the Hermes adapter: "
                             + ", ".join(unknown))
        for http_key in ("url", "token_env"):
            if spec.get(http_key):
                raise ValueError(
                    f"{where}.{http_key} is set but the Hermes adapter runs "
                    "local commands, not HTTP; clear it or use type = "
                    "\"http\" with the generic adapter")
        # method/body_field are shipped-template HTTP leftovers: tolerate
        # only their template defaults, never silently ignore a real
        # HTTP configuration the operator may think is in effect.
        template_method = "POST" if name == "set_workers" else "GET"
        if spec.get("method") not in (None, "", template_method):
            raise ValueError(
                f"{where}.method is {spec.get('method')!r} but the Hermes "
                "adapter runs local commands, not HTTP; clear it or use "
                "type = \"http\" with the generic adapter")
        if spec.get("body_field") not in (None, "", "workers"):
            raise ValueError(
                f"{where}.body_field is set but the Hermes adapter runs "
                "local commands, not HTTP; clear it or use type = "
                "\"http\" with the generic adapter")

        command = spec.get("command")
        if command in (None, "", []):
            raise HermesAdapterNotConfigured(
                f"configure {where}.command with the verified Hermes "
                f"command for {name} (INSTALL.md section 6)")
        if isinstance(command, str):
            raise ValueError(
                f"{where}.command must be an argument array, not a shell "
                "string; the Hermes adapter never runs a shell, e.g. "
                'command = ["your-hermes-command", "queue-depth"]')
        if (not isinstance(command, (list, tuple)) or not command
                or not all(isinstance(arg, str) for arg in command)):
            raise ValueError(f"{where}.command must be a non-empty argument "
                             "array of strings")
        command = list(command)
        for arg in command:
            if "\x00" in arg or "\n" in arg or "\r" in arg:
                raise ValueError(f"{where}.command arguments may not contain "
                                 "NUL or newline characters")
            if "TODO" in arg:
                raise HermesAdapterNotConfigured(
                    f"{where}.command is still a TODO placeholder; set the "
                    "verified Hermes command (INSTALL.md section 6)")
            braces = arg.replace("{n}", "")
            if "{" in braces or "}" in braces:
                raise ValueError(f"{where}.command argument {arg!r} contains "
                                 "an unsupported placeholder; only {n} is "
                                 "substituted")
            if name != "set_workers" and "{n}" in arg:
                raise ValueError(f"{where}.command may not contain {{n}}; "
                                 "only set_workers receives a worker count")
        program = command[0]
        if not program or program != program.strip():
            raise ValueError(f"{where}.command[0] must name the Hermes "
                             "program without surrounding whitespace")
        if "/" in program and not program.startswith("/"):
            raise ValueError(f"{where}.command[0] {program!r} is a relative "
                             "path; use a bare program name (found on PATH) "
                             "or an absolute path so the command does not "
                             "depend on the working directory")

        json_path = spec.get("json_path", "") or ""
        if not isinstance(json_path, str):
            raise ValueError(f"{where}.json_path must be a string")
        if json_path:
            if name == "set_workers":
                raise ValueError(f"{where}.json_path is meaningless for "
                                 "set_workers, whose output is ignored")
            if not all(_JSON_PATH_PART.fullmatch(part)
                       for part in json_path.split(".")):
                raise ValueError(f"{where}.json_path {json_path!r} must be "
                                 "dotted names or list indexes, e.g. "
                                 "\"data.count\"")

        timeout = self.timeout
        if "timeout_seconds" in spec:
            timeout = _valid_timeout(spec["timeout_seconds"],
                                     f"{where}.timeout_seconds")
        return {"command": command, "json_path": json_path,
                "timeout": timeout}

    def validate(self) -> None:
        """Re-check the configuration (construction already validated it)."""
        adapter = self.cfg.get("adapter")
        if not isinstance(adapter, dict):
            raise HermesAdapterNotConfigured(
                "configure autoscaler.adapter for Hermes (INSTALL.md "
                "section 6)")
        self._specs = {name: self._validate_spec(name, adapter.get(name))
                       for name in _OPERATIONS}

    # ------------------------------------------------------------ running

    def _child_env(self, n: int | None) -> dict:
        env = {key: value for key, value in os.environ.items()
               if not _is_secret_name(key) and key not in self.hide_env}
        for name in self.pass_env:
            if name in os.environ and name not in self.hide_env:
                env[name] = os.environ[name]
        env.pop("MEGACOOK_WORKERS", None)
        if n is not None:
            env["MEGACOOK_WORKERS"] = str(n)
        return env

    def _run(self, name: str, n: int | None = None) -> str:
        spec = self._specs[name]
        args = [arg.replace("{n}", str(n)) if n is not None else arg
                for arg in spec["command"]]
        try:
            proc = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=self._child_env(n),
                start_new_session=True, close_fds=True)
        except OSError as exc:
            raise HermesAdapterError(
                f"Hermes {name} command could not be started "
                f"({exc.strerror or type(exc).__name__}); check the "
                "configured program exists and is executable") from None
        try:
            output = self._read_bounded(proc, name, spec["timeout"])
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        if proc.returncode:
            raise HermesAdapterError(
                f"Hermes {name} command exited with status "
                f"{proc.returncode}; no count was guessed and no workers "
                "were changed by this call")
        try:
            return output.decode("utf-8")
        except UnicodeDecodeError:
            raise HermesAdapterError(
                f"Hermes {name} command printed non-UTF-8 output") from None

    def _read_bounded(self, proc, name: str, timeout: float) -> bytes:
        """Read stdout up to the cap, killing the group on timeout/flood.

        ``communicate()`` would buffer a flooding child's whole output in
        memory before any cap could apply, so read incrementally against a
        deadline instead. Linux pipes are selectable; that is the only
        platform megacook supports.
        """
        deadline = time.monotonic() + timeout
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)
        chunks = bytearray()
        eof = False
        while not eof:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
                raise HermesAdapterError(
                    f"Hermes {name} command timed out after "
                    f"{timeout:g} seconds")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except OSError:
                chunk = b""
            if not chunk:
                eof = True
                break
            chunks += chunk
            if len(chunks) > MAX_OUTPUT_BYTES:
                kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
                raise HermesAdapterError(
                    f"Hermes {name} command printed more than "
                    f"{MAX_OUTPUT_BYTES} bytes; refusing to buffer it")
        # Stdout is closed; the child itself must still finish in time.
        remaining = deadline - time.monotonic()
        try:
            proc.wait(timeout=max(remaining, 0.0))
        except subprocess.TimeoutExpired:
            kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
            raise HermesAdapterError(
                f"Hermes {name} command timed out after "
                f"{timeout:g} seconds") from None
        return bytes(chunks)

    def _read_count(self, name: str) -> int:
        raw = self._run(name)
        text = raw.strip()
        json_path = self._specs[name]["json_path"]
        try:
            value = json.loads(text)
            if json_path:
                for part in json_path.split("."):
                    value = value[int(part)] if isinstance(value, list) \
                        else value[part]
        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
            raise HermesAdapterError(
                f"Hermes {name} command must print a non-negative integer"
                + (f" as JSON at {json_path!r}" if json_path else "")
                + "; its output was not usable and no count was guessed"
            ) from None
        if (isinstance(value, bool) or not isinstance(value, int)
                or not 0 <= value <= MAX_COUNT):
            raise HermesAdapterError(
                f"Hermes {name} command must print a non-negative integer "
                f"no larger than {MAX_COUNT}; no count was guessed")
        return value

    # ------------------------------------------------------- protocol API

    def queue_depth(self) -> int:
        """Runnable Hermes tasks (waiting + running, as configured)."""
        return self._read_count("queue_depth")

    def current_workers(self) -> int:
        """The current Hermes worker cap, as reported by Hermes."""
        return self._read_count("current_workers")

    def set_workers(self, n: int) -> None:
        if isinstance(n, bool) or not isinstance(n, int) \
                or not 0 <= n <= self.max_workers:
            raise ValueError("worker count must be an integer between 0 "
                             f"and {self.max_workers}, got {n!r}")
        self.last_desired_workers = n
        if self.dry_run:
            log.info("hermes adapter dry-run: would set workers to %d "
                     "(no command run)", n)
            return
        self._run("set_workers", n)
        if self.verify_set_workers:
            reported = self.current_workers()
            if reported != n:
                raise HermesAdapterError(
                    f"Hermes set_workers({n}) ran but current_workers "
                    f"reports {reported}; treating the change as failed")


# Descriptive alias matching the protocol's vocabulary.
HermesWorkerAdapter = HermesAdapter
