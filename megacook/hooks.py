from __future__ import annotations

import math
import os
import signal
import subprocess

# Grace for reaping a SIGKILLed command.  Bounded on purpose: communicate()
# waits for pipe EOF, and a grandchild that escaped the process group
# (setsid/daemon) while inheriting stdout/stderr would otherwise hold the
# "timed out" call open until it exits -- forever for a daemon.
_REAP_TIMEOUT_SECONDS = 5.0

# A hook is an alert/heartbeat send script (defaults are 15s).  Anything
# longer than an hour is a config error, not a hook: without a cap a huge
# finite timeout overflows communicate() *after* the child is spawned,
# orphaning an unsupervised external send.
MAX_HOOK_TIMEOUT_SECONDS = 3600.0

# Pre-spawn payload bounds.  Linux caps a single argv/env string at
# MAX_ARG_STRLEN (128KiB incl. NUL) and argv+env together at ARG_MAX;
# without our own caps an oversized command/env reached Popen and raised
# raw OSError (E2BIG) -- or, for merely-large payloads, did unbounded
# copying work -- instead of failing closed with ValueError before spawn.
# Caps sit below the kernel limits with generous headroom for real hooks
# (alert messages, paths, tokens are orders of magnitude smaller).
MAX_HOOK_ARGV_ITEMS = 4096
MAX_HOOK_ENV_ITEMS = 4096
MAX_HOOK_STRING_BYTES = 120_000
MAX_HOOK_PAYLOAD_BYTES = 1_048_576
_MAX_ENV_NAME_BYTES = 1024


def _valid_timeout(timeout) -> bool:
    # Bounds first: math.isfinite(10**400) raises OverflowError, while the
    # comparison short-circuits huge ints, NaN and infinities safely.
    return (not isinstance(timeout, bool)
            and isinstance(timeout, (int, float))
            and 0 < timeout <= MAX_HOOK_TIMEOUT_SECONDS
            and math.isfinite(timeout))


def kill_and_reap(proc, reap_timeout=None) -> None:
    """SIGKILL proc's process group and reap it, in bounded time.

    Tolerates the group already being gone (falls back to killing the
    direct child).  If an escaped orphan still holds the pipes after the
    grace period, close our ends and bounded-wait for the direct child so
    it does not linger as a zombie; the orphan itself is out of reach.
    An invalid reap timeout falls back to the bounded default: it must
    never skip the kill/reap or raise raw from communicate().
    """
    if not _valid_timeout(reap_timeout):
        reap_timeout = _REAP_TIMEOUT_SECONDS
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.communicate(timeout=reap_timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=reap_timeout)
    except subprocess.TimeoutExpired:
        pass


def _plain_text(value, where: str) -> str:
    """Return value as a plain str, or raise ValueError.

    Rejects non-str, NUL, lone surrogates (non-UTF-8) and oversized
    strings before spawn, and normalises str subclasses so a hostile
    subclass cannot smuggle behaviour into Popen/env handling.
    """
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError(f"invalid {where}: {value!r}")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"invalid {where}: not valid UTF-8") from None
    if len(encoded) > MAX_HOOK_STRING_BYTES:
        raise ValueError(
            f"invalid {where}: {len(encoded)} bytes exceeds "
            f"{MAX_HOOK_STRING_BYTES}-byte hook limit")
    return encoded.decode("utf-8")


def _secret_name(value, where: str) -> str:
    if not isinstance(value, str) or not value or "=" in value or "\x00" in value:
        raise ValueError(f"invalid secret env name in {where}: {value!r}")
    try:
        name = _plain_text(value, f"secret env name in {where}")
    except ValueError:
        raise ValueError(
            f"invalid secret env name in {where}: {value!r}") from None
    if len(name.encode("utf-8")) > _MAX_ENV_NAME_BYTES:
        raise ValueError(f"invalid secret env name in {where}: {value!r}")
    return name


def secret_names(cfg) -> list[str]:
    """Env names that must be stripped from hook children.

    Fails closed with ValueError on malformed config shapes: silently
    returning an incomplete list would leak a provider/heartbeat secret
    into an external-send hook, and a raw AttributeError/TypeError gives
    the operator nothing actionable.
    """
    if not isinstance(cfg, dict):
        raise ValueError(f"invalid secret config: {cfg!r}")
    names = set()
    heartbeat = cfg.get("heartbeat")
    if heartbeat is None:
        heartbeat = {}
    if not isinstance(heartbeat, dict):
        raise ValueError(f"invalid secret config heartbeat: {heartbeat!r}")
    if heartbeat.get("secret_env"):
        names.add(_secret_name(heartbeat["secret_env"], "heartbeat.secret_env"))
    providers = cfg.get("providers")
    if providers is None:
        providers = {}
    if not isinstance(providers, dict):
        raise ValueError(f"invalid secret config providers: {providers!r}")
    for provider_name, provider in providers.items():
        if not isinstance(provider, dict):
            raise ValueError(
                f"invalid secret config provider {provider_name!r}: {provider!r}")
        for key in ("api_key_env", "account_id_env"):
            if key in provider:
                names.add(_secret_name(provider[key], f"providers.{provider_name}.{key}"))
    return sorted(names)


def _env_name(value, where: str) -> str:
    if not isinstance(value, str) or not value or "=" in value or "\x00" in value:
        raise ValueError(f"invalid {where} env name: {value!r}")
    name = _plain_text(value, f"{where} env name")
    if len(name.encode("utf-8")) > _MAX_ENV_NAME_BYTES:
        raise ValueError(f"invalid {where} env name: {value!r}")
    return name


def _extra_text(key, value) -> str:
    """Coerce an extra env value fail-closed.

    Only str and bounded int are accepted (the shapes real callers use:
    MEGACOOK_* strings, counts).  Bare str(value) silently stringified
    None/NaN/bytes, invoked hostile __str__, and raised raw on huge
    ints; all of those now raise ValueError before spawn.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(
            f"invalid extra env value for {key!r}: "
            f"must be str or int, got {type(value).__name__}")
    if isinstance(value, int):
        if value.bit_length() > 63:
            raise ValueError(f"invalid extra env value for {key!r}: int too large")
        return str(value)
    return _plain_text(value, f"extra env value for {key!r}")


def _command_args(command) -> list[str]:
    if isinstance(command, str):
        return ["/bin/sh", "-c",
                _plain_text(command, "hook command")]
    if isinstance(command, list) and command and all(
            isinstance(x, str) for x in command):
        if len(command) > MAX_HOOK_ARGV_ITEMS:
            raise ValueError(
                f"invalid hook command: {len(command)} argv items exceeds "
                f"{MAX_HOOK_ARGV_ITEMS}-item hook limit")
        args = [_plain_text(x, "hook command argv") for x in command]
        if not args[0]:
            raise ValueError("invalid hook command: argv[0] is empty")
        return args
    raise ValueError("hook command must be a shell string or an argument array")


def run_command(command, timeout, env=None, extra=None, hide=None):
    """Run a local hook. Secrets listed in hide are stripped from the child environment.

    Hook output is discarded by design, so all three standard streams go
    to DEVNULL: buffering discarded output in the parent let a flooding
    hook OOM the alert/heartbeat process.  Timeout, hide, env, extra and
    command shapes/sizes are validated before spawn, so a bad value can
    neither orphan a running hook nor leak a secret into it (a
    bare-string ``hide`` was previously iterated per-character, leaving
    the secret in place).  ``hide`` is stripped last, after env+extra,
    so a colliding extra key can never re-add a hidden secret name.
    """
    if command is None or (isinstance(command, str) and not command) or (
            isinstance(command, list) and not command):
        return None
    if not _valid_timeout(timeout):
        raise ValueError(
            f"hook timeout must be a finite number in (0, "
            f"{MAX_HOOK_TIMEOUT_SECONDS:g}] seconds, got {timeout!r}")
    args = _command_args(command)
    if hide is None:
        hide_names = []
    elif isinstance(hide, (str, bytes)) or not hasattr(hide, "__iter__"):
        raise ValueError(f"hide must be a collection of env names, got {hide!r}")
    else:
        hide_names = []
        for name in hide:
            if len(hide_names) >= MAX_HOOK_ENV_ITEMS:
                raise ValueError(
                    f"hide exceeds {MAX_HOOK_ENV_ITEMS}-name hook limit")
            hide_names.append(_env_name(name, "hide"))
    if env is not None and not isinstance(env, dict):
        raise ValueError(f"hook env must be a dict, got {env!r}")
    if env is not None and len(env) > MAX_HOOK_ENV_ITEMS:
        raise ValueError(f"hook env exceeds {MAX_HOOK_ENV_ITEMS}-item hook limit")
    child = os.environ.copy() if env is None else {}
    for key, value in (env or {}).items():
        name = _env_name(key, "env")
        child[name] = _plain_text(value, f"env value for {name!r}")
    if extra is not None and not isinstance(extra, dict):
        raise ValueError(f"hook extra env must be a dict, got {extra!r}")
    if extra is not None and len(extra) > MAX_HOOK_ENV_ITEMS:
        raise ValueError(
            f"hook extra env exceeds {MAX_HOOK_ENV_ITEMS}-item hook limit")
    for key, value in (extra or {}).items():
        name = _env_name(key, "extra")
        child[name] = _extra_text(name, value)
    # Hide wins: strip last so neither env nor a colliding extra key can
    # re-add a hidden secret name to the external-send hook's env.
    for name in hide_names:
        child.pop(name, None)
    payload = sum(len(arg.encode("utf-8")) + 1 for arg in args)
    payload += sum(len(k.encode("utf-8", "surrogateescape"))
                   + len(v.encode("utf-8", "surrogateescape")) + 2
                   for k, v in child.items())
    if payload > MAX_HOOK_PAYLOAD_BYTES:
        raise ValueError(
            f"hook command+env payload {payload} bytes exceeds "
            f"{MAX_HOOK_PAYLOAD_BYTES}-byte hook limit")
    proc = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=child, start_new_session=True)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
        raise RuntimeError("hook timed out") from None
    except BaseException:
        # Interrupt (KeyboardInterrupt/SystemExit/...) during the wait
        # must not orphan the hook: it is an external send running in
        # its own session, unsupervised once we propagate.
        kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
        raise
    if proc.returncode:
        raise RuntimeError(f"hook exited with status {proc.returncode}")
    return proc.returncode
