from __future__ import annotations

import math
import os
import signal
import subprocess
import time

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


def valid_hook_timeout(timeout) -> bool:
    """True iff run_command will accept timeout (checked pre-spawn).

    Callers that take a sendguard reservation before running a hook must
    check this first, so a config-valid-but-over-cap timeout cannot burn
    the incident's one external send on a validation error.
    """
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
    if not valid_hook_timeout(reap_timeout):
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


def _secret_name(value, where: str) -> str:
    if not isinstance(value, str) or not value or "=" in value or "\x00" in value:
        raise ValueError(f"invalid secret env name in {where}: {value!r}")
    return value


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
    return value


def _group_alive(pgid) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    # A killed/finished grandchild can linger as a zombie (reparented to
    # an init that has not reaped it); it holds no send open, so it must
    # not pin supervision until the timeout.  Linux-only /proc scan,
    # falling back to the killpg result if /proc is unavailable.
    try:
        entries = os.listdir("/proc")
    except OSError:
        return True
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as fh:
                fields = fh.read().rsplit(b")", 1)[1].split()
        except (OSError, IndexError):
            continue
        # fields: state, ppid, pgrp, ...
        if len(fields) >= 3 and fields[0] != b"Z" and fields[2] == str(pgid).encode():
            return True
    return False


def run_command(command, timeout, env=None, extra=None, hide=None):
    """Run a local hook. Secrets listed in hide are stripped from the child environment.

    Hook output is discarded by design, so all three standard streams go
    to DEVNULL: buffering discarded output in the parent let a flooding
    hook OOM the alert/heartbeat process.  The whole process group is
    supervised until it empties or the timeout expires, so a leader
    that backgrounds its send cannot orphan it.  Timeout, hide and env shapes
    are validated before spawn, so a bad value can neither orphan a
    running hook nor leak a secret into it (a bare-string ``hide`` was
    previously iterated per-character, leaving the secret in place).
    """
    if command in ("", None, []):
        return None
    if not valid_hook_timeout(timeout):
        raise ValueError(
            f"hook timeout must be a finite number in (0, "
            f"{MAX_HOOK_TIMEOUT_SECONDS:g}] seconds, got {timeout!r}")
    if hide is None:
        hide_names = []
    elif isinstance(hide, (str, bytes)) or not hasattr(hide, "__iter__"):
        raise ValueError(f"hide must be a collection of env names, got {hide!r}")
    else:
        hide_names = [_env_name(name, "hide") for name in hide]
    if env is not None and not isinstance(env, dict):
        raise ValueError(f"hook env must be a dict, got {env!r}")
    child = os.environ.copy() if env is None else {}
    for key, value in (env or {}).items():
        _env_name(key, "env")
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError(f"invalid env value for {key!r}: {value!r}")
        child[key] = value
    for name in hide_names:
        child.pop(name, None)
    if extra is not None and not isinstance(extra, dict):
        raise ValueError(f"hook extra env must be a dict, got {extra!r}")
    for key, value in (extra or {}).items():
        _env_name(key, "extra")
        text = str(value)
        if "\x00" in text:
            raise ValueError(f"invalid extra env value for {key!r}")
        child[key] = text
    if isinstance(command, str):
        args = ["/bin/sh", "-c", command]
    elif isinstance(command, list) and command and all(isinstance(x, str) for x in command):
        args = list(command)
    else:
        raise ValueError("hook command must be a shell string or an argument array")
    proc = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=child, start_new_session=True)
    deadline = time.monotonic() + timeout
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
        raise RuntimeError("hook timed out") from None
    # DEVNULL removed the pipe-EOF supervision the old PIPE version had:
    # the leader can exit while a backgrounded child in its own process
    # group (e.g. `curl ... &`) is still sending.  Returning then would
    # report success, consume the sendguard reservation and mark
    # takeover done while the send runs unsupervised past the timeout.
    # Keep supervising the group until it empties or the same deadline
    # expires, then kill it like any other timeout.  A child that
    # escapes the group (setsid/daemon) remains out of reach, as before.
    while _group_alive(proc.pid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
            raise RuntimeError("hook timed out") from None
        time.sleep(min(0.02, remaining))
    if proc.returncode:
        raise RuntimeError(f"hook exited with status {proc.returncode}")
    return proc.returncode


def plan_command(command, timeout, env=None, extra=None, hide=None) -> dict:
    """Dry-run of run_command: validate exactly as it would, spawn nothing.

    Returns the argv/shell form, timeout and env *names* only -- env and
    extra values (which may carry secrets) are never included.
    """
    if command in ("", None, []):
        return {"would_run": False, "reason": "empty command", "argv": None,
                "shell": None, "timeout": timeout, "env_names": [],
                "extra_names": [], "hidden_names": []}
    if not valid_hook_timeout(timeout):
        raise ValueError(
            f"hook timeout must be a finite number in (0, "
            f"{MAX_HOOK_TIMEOUT_SECONDS:g}] seconds, got {timeout!r}")
    if hide is None:
        hide_names = []
    elif isinstance(hide, (str, bytes)) or not hasattr(hide, "__iter__"):
        raise ValueError(f"hide must be a collection of env names, got {hide!r}")
    else:
        hide_names = [_env_name(name, "hide") for name in hide]
    if env is not None and not isinstance(env, dict):
        raise ValueError(f"hook env must be a dict, got {env!r}")
    env_names = []
    for key, value in (env or {}).items():
        _env_name(key, "env")
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError(f"invalid env value for {key!r}")
        env_names.append(key)
    if extra is not None and not isinstance(extra, dict):
        raise ValueError(f"hook extra env must be a dict, got {extra!r}")
    extra_names = []
    for key, value in (extra or {}).items():
        _env_name(key, "extra")
        if "\x00" in str(value):
            raise ValueError(f"invalid extra env value for {key!r}")
        extra_names.append(key)
    # Popen rejects embedded NULs (and an empty argv[0]) only at spawn;
    # a dry-run that calls those would_run=True is not validating.
    if isinstance(command, str) and "\x00" not in command:
        argv, shell = ["/bin/sh", "-c", command], command
    elif isinstance(command, list) and command and command[0] and all(
            isinstance(x, str) and "\x00" not in x for x in command):
        argv, shell = list(command), None
    else:
        raise ValueError("hook command must be a shell string or an argument array")
    return {"would_run": True, "argv": argv, "shell": shell,
            "timeout": float(timeout), "env_names": sorted(env_names),
            "extra_names": sorted(extra_names),
            "hidden_names": sorted(hide_names)}

def main(argv=None) -> int:
    """python3 -m megacook.hooks [--timeout N] [--hide NAME]... [--json] -- CMD...

    Dry-run only: prints the plan, runs nothing.
    """
    import argparse
    import json
    import sys
    parser = argparse.ArgumentParser(prog="megacook hooks",
        description="Dry-run a hook command (runs nothing)")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--hide", action="append", default=[])
    parser.add_argument("--shell", help="shell command string instead of argv")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("command", nargs="*")
    args = parser.parse_args(argv)
    if args.shell is not None and args.command:
        print("hooks: give --shell or a command, not both", file=sys.stderr)
        return 2
    command = args.shell if args.shell is not None else args.command
    try:
        plan = plan_command(command, args.timeout, hide=args.hide)
        # Empty command skips timeout validation (mirroring run_command),
        # so refuse to emit non-standard JSON for e.g. --timeout inf.
        rendered = json.dumps(plan, indent=2, allow_nan=False) if args.json else None
    except ValueError as exc:
        print("hooks: %s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(rendered)
    else:
        print("would_run=%s timeout=%s argv=%r hidden=%s" % (
            plan["would_run"], plan["timeout"], plan["argv"],
            ",".join(plan["hidden_names"]) or "-"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
