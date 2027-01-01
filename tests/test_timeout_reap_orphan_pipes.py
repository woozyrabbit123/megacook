"""Timeout cleanup must stay bounded when a grandchild escapes the group.

Both ``hooks.run_command`` and the autoscaler command adapter SIGKILL the
process group on timeout and then reaped with an unbounded
``proc.communicate()``.  ``communicate()`` waits for pipe EOF, so a
grandchild that escaped via ``setsid`` while inheriting stdout/stderr held
the call open until it exited -- forever for a daemon -- despite the
configured timeout.

Every call here runs in a daemon thread joined with a deadline, so a
regression fails the test instead of hanging the suite.
"""
import copy
import os
import signal
import threading
import time

import pytest

from megacook import autoscaler as autoscaler_mod
from megacook import hooks as hooks_mod
from megacook.autoscaler import GenericAdapter
from megacook.hooks import run_command

# Leader sleeps in the killed group; the setsid grandchild escapes it and
# keeps the inherited stdout pipe open for 30s unless the test kills it.
ORPHAN_SCRIPT = (
    'setsid sh -c \'echo $$ > "$PIDFILE"; sleep 30\' & sleep 30'
)
DEADLINE = 10.0


def _call_bounded(fn):
    """Run fn() in a daemon thread; return (elapsed, exception-or-None)."""
    box = {}

    def target():
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - asserted by caller
            box["exc"] = exc

    start = time.monotonic()
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(DEADLINE)
    elapsed = time.monotonic() - start
    assert not thread.is_alive(), (
        f"call still hung after {DEADLINE}s despite a 0.3s timeout")
    return elapsed, box.get("exc")


def _kill_orphan(pidfile):
    try:
        pid = int(pidfile.read_text().strip())
    except (OSError, ValueError):
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def test_hook_timeout_bounded_when_escaped_grandchild_holds_stdout(
        tmp_path, monkeypatch):
    monkeypatch.setattr(hooks_mod, "_REAP_TIMEOUT_SECONDS", 0.5,
                        raising=False)
    pidfile = tmp_path / "orphan.pid"
    env = {"PIDFILE": str(pidfile),
           "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    try:
        elapsed, exc = _call_bounded(
            lambda: run_command(["/bin/sh", "-c", ORPHAN_SCRIPT], 0.3,
                                env=env))
    finally:
        _kill_orphan(pidfile)
    assert isinstance(exc, RuntimeError) and "hook timed out" in str(exc)
    assert elapsed < 5.0


def test_hook_timeout_survives_killpg_failure(monkeypatch):
    monkeypatch.setattr(hooks_mod, "_REAP_TIMEOUT_SECONDS", 0.5,
                        raising=False)

    def no_such_group(pid, sig):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(hooks_mod.os, "killpg", no_such_group)
    elapsed, exc = _call_bounded(
        lambda: run_command(["/bin/sh", "-c", "sleep 5"], 0.3))
    assert isinstance(exc, RuntimeError) and "hook timed out" in str(exc)
    assert elapsed < 5.0


def test_adapter_timeout_bounded_when_escaped_grandchild_holds_stdout(
        cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(autoscaler_mod, "_REAP_TIMEOUT_SECONDS", 0.5,
                        raising=False)
    pidfile = tmp_path / "orphan.pid"
    monkeypatch.setenv("PIDFILE", str(pidfile))
    c = copy.deepcopy(cfg)
    ad = c["autoscaler"]["adapter"]
    ad["type"] = "command"
    ad["queue_depth"]["command"] = ["/bin/sh", "-c", ORPHAN_SCRIPT]
    ad["current_workers"]["command"] = ["printf", "1"]
    ad["set_workers"]["command"] = "true"
    c["autoscaler"]["adapter_timeout_seconds"] = 0.3
    adapter = GenericAdapter(c["autoscaler"])
    try:
        elapsed, exc = _call_bounded(adapter.queue_depth)
    finally:
        _kill_orphan(pidfile)
    assert isinstance(exc, RuntimeError) and "timed out" in str(exc)
    assert elapsed < 5.0


def test_adapter_timeout_survives_killpg_failure(cfg, monkeypatch):
    monkeypatch.setattr(autoscaler_mod, "_REAP_TIMEOUT_SECONDS", 0.5,
                        raising=False)

    def no_such_group(pid, sig):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(autoscaler_mod.os, "killpg", no_such_group)
    c = copy.deepcopy(cfg)
    ad = c["autoscaler"]["adapter"]
    ad["type"] = "command"
    ad["queue_depth"]["command"] = ["/bin/sh", "-c", "sleep 5"]
    ad["current_workers"]["command"] = ["printf", "1"]
    ad["set_workers"]["command"] = "true"
    c["autoscaler"]["adapter_timeout_seconds"] = 0.3
    adapter = GenericAdapter(c["autoscaler"])
    elapsed, exc = _call_bounded(adapter.queue_depth)
    assert isinstance(exc, RuntimeError) and "timed out" in str(exc)
    assert elapsed < 5.0
