from __future__ import annotations

import os
import signal
import subprocess

# Grace for reaping a SIGKILLed command.  Bounded on purpose: communicate()
# waits for pipe EOF, and a grandchild that escaped the process group
# (setsid/daemon) while inheriting stdout/stderr would otherwise hold the
# "timed out" call open until it exits -- forever for a daemon.
_REAP_TIMEOUT_SECONDS = 5.0


def kill_and_reap(proc, reap_timeout=None) -> None:
    """SIGKILL proc's process group and reap it, in bounded time.

    Tolerates the group already being gone (falls back to killing the
    direct child).  If an escaped orphan still holds the pipes after the
    grace period, close our ends and bounded-wait for the direct child so
    it does not linger as a zombie; the orphan itself is out of reach.
    """
    if reap_timeout is None:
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


def secret_names(cfg) -> list[str]:
    names = set()
    heartbeat = cfg.get("heartbeat") or {}
    if heartbeat.get("secret_env"):
        names.add(heartbeat["secret_env"])
    for provider in cfg.get("providers", {}).values():
        names.update(provider[k] for k in ("api_key_env", "account_id_env") if k in provider)
    return sorted(names)


def run_command(command, timeout, env=None, extra=None, hide=None):
    """Run a local hook. Secrets listed in hide are stripped from the child environment."""
    if command in ("", None, []):
        return None
    child = os.environ.copy() if env is None else dict(env)
    for name in hide or ():
        child.pop(name, None)
    if extra:
        child.update({k: str(v) for k, v in extra.items()})
    if isinstance(command, str):
        args = ["/bin/sh", "-c", command]
    elif isinstance(command, list) and command and all(isinstance(x, str) for x in command):
        args = list(command)
    else:
        raise ValueError("hook command must be a shell string or an argument array")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=child, start_new_session=True)
    try:
        proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
        raise RuntimeError("hook timed out") from None
    if proc.returncode:
        raise RuntimeError(f"hook exited with status {proc.returncode}")
    return proc.returncode
