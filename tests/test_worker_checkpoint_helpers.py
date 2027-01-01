"""Focused unit tests for worker_checkpoint process/secret helpers.

Covers the three previously unreferenced public helpers:

* ``sanitize_job_spec`` -- recursive removal of credential-bearing job keys
* ``same_process_alive`` -- pid/start-time liveness including invalid inputs
  and zombie processes
* ``kill_recorded_process`` -- guarded process-group kill and fallback paths
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from megacook import worker_checkpoint as wc
from megacook.worker_checkpoint import (
    kill_recorded_process,
    proc_start_time,
    same_process_alive,
    sanitize_job_spec,
)


def _require_proc_start():
    if proc_start_time(os.getpid()) is None:
        pytest.skip("no /proc start times on this platform: process guards are Linux-only")


# --------------------------------------------------------------- sanitize_job_spec

def test_sanitize_job_spec_drops_all_known_secret_keys_and_keeps_the_rest():
    secret_keys = [
        "env", "environment", "environ", "secret", "secrets", "token", "tokens",
        "password", "passwd", "api_key", "apikey", "authorization", "credential",
        "credentials", "private_key", "cookie", "cookies", "header", "headers",
    ]
    job = {
        "id": "job-1", "prompt": "do the thing", "workdir": "/tmp/w",
        "model": "opencode/big-pickle", "max_steps": 8, "keep": True,
    }
    job.update({k: f"value-for-{k}" for k in secret_keys})

    cleaned = sanitize_job_spec(job)

    for key in secret_keys:
        assert key not in cleaned, f"{key} should have been removed"
    assert cleaned == {
        "id": "job-1", "prompt": "do the thing", "workdir": "/tmp/w",
        "model": "opencode/big-pickle", "max_steps": 8, "keep": True,
    }
    # The input is not mutated.
    assert all(key in job for key in secret_keys)


@pytest.mark.parametrize("key", [
    "API_KEY",
    "  Authorization  ",
    "x-api-key",
    "Client-Secret",
    "auth_token",
    "session_cookie",
    "request_headers",
    "private-key",
    "user_credentials",
    "access-token",
])
def test_sanitize_job_spec_matches_sensitive_key_variants(key):
    cleaned = sanitize_job_spec({"safe": 1, key: "LEAK"})
    assert cleaned == {"safe": 1}


@pytest.mark.parametrize("key", [
    "prompt", "model", "workdir", "temperature", "metadata", "body",
    "secretary", "monkey", "approved",
])
def test_sanitize_job_spec_does_not_drop_benign_key_lookalikes(key):
    cleaned = sanitize_job_spec({key: "keep-me"})
    assert cleaned == {key: "keep-me"}


def test_sanitize_job_spec_recurses_through_nested_containers():
    nested = {"token": "tok", "safe": "ok"}
    job = {
        "id": "nested",
        "config": {"headers": {"Authorization": "Bearer x"}, "timeout": 30},
        "steps": [{"password": "pw", "name": "step1"}, {"name": "step2"}],
        "pairs": ({"cookie": "c", "keep": 1}, {"apikey": "k"}),
        "empty": {},
    }

    cleaned = sanitize_job_spec(job)

    assert cleaned == {
        "id": "nested",
        "config": {"timeout": 30},
        "steps": [{"name": "step1"}, {"name": "step2"}],
        "pairs": [{"keep": 1}, {}],
        "empty": {},
    }
    # Tuples become JSON-friendly lists, matching the helper's contract.
    assert isinstance(cleaned["pairs"], list)
    # Returned containers are fresh copies: mutating the result cannot touch input.
    assert cleaned["config"] is not job["config"]
    cleaned["config"]["timeout"] = 99
    assert job["config"]["timeout"] == 30
    assert "token" in nested and job["steps"][0]["password"] == "pw"


def test_sanitize_job_spec_handles_list_and_tuple_inputs():
    assert sanitize_job_spec([{"secret": "s", "name": "a"}, {"name": "b"}]) == [
        {"name": "a"}, {"name": "b"},
    ]
    assert sanitize_job_spec(({"headers": "h", "name": "a"},)) == [{"name": "a"}]
    assert isinstance(sanitize_job_spec((1, 2)), list)


@pytest.mark.parametrize("value", [None, True, False, 0, 42, 3.5, "plain text"])
def test_sanitize_job_spec_returns_scalars_unchanged(value):
    assert sanitize_job_spec(value) == value


def test_sanitize_job_spec_preserves_non_string_dict_keys():
    assert sanitize_job_spec({1: "one", "token": "drop"}) == {1: "one"}


# --------------------------------------------------------------- same_process_alive

@pytest.mark.parametrize("pid", [0, -1, -99, True, False, None, "123", 1.0])
def test_same_process_alive_rejects_invalid_pids(pid):
    assert same_process_alive(pid, 1) is False


@pytest.mark.parametrize("start", [None, True, False, "1", 1.0, -1])
def test_same_process_alive_rejects_invalid_start_times(start):
    assert same_process_alive(os.getpid(), start) is False


def test_same_process_alive_requires_exact_start_time(monkeypatch):
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: ("S", 500))
    assert same_process_alive(1234, 500) is True
    assert same_process_alive(1234, 499) is False
    assert same_process_alive(1234, 501) is False


@pytest.mark.parametrize("state", ["Z", "X", "x"])
def test_same_process_alive_rejects_zombie_and_dead_states(monkeypatch, state):
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: (state, 500))
    assert same_process_alive(1234, 500) is False


def test_same_process_alive_false_when_pid_is_gone(monkeypatch):
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: None)
    assert same_process_alive(1234, 500) is False


def test_same_process_alive_accepts_live_current_process():
    _require_proc_start()
    start = proc_start_time(os.getpid())
    assert same_process_alive(os.getpid(), start) is True
    assert same_process_alive(os.getpid(), start + 1) is False


def test_same_process_alive_rejects_dead_reaped_child():
    _require_proc_start()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        start = proc_start_time(child.pid)
        assert start is not None
        assert same_process_alive(child.pid, start) is True
        child.kill()
        child.wait(timeout=10)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
    assert same_process_alive(child.pid, start) is False


def test_same_process_alive_rejects_unreaped_zombie_child():
    _require_proc_start()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        start = proc_start_time(child.pid)
        assert start is not None
        child.kill()
        deadline = time.time() + 10
        stat = None
        while time.time() < deadline:
            stat = wc._proc_stat(child.pid)
            if stat is None or stat[0] == "Z":
                break
            time.sleep(0.01)
        # Do not reap yet: the child is a zombie and must not count as alive.
        assert same_process_alive(child.pid, start) is False
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)


# --------------------------------------------------------------- kill_recorded_process

def test_kill_recorded_process_noops_when_target_is_not_same_process(monkeypatch):
    calls = []
    monkeypatch.setattr(wc, "same_process_alive", lambda pid, start: False)
    monkeypatch.setattr(wc.os, "killpg", lambda *a: calls.append(("killpg", a)))
    monkeypatch.setattr(wc.os, "kill", lambda *a: calls.append(("kill", a)))

    assert kill_recorded_process(1234, 500) is False
    assert kill_recorded_process(0, 500) is False
    assert calls == []


@pytest.mark.parametrize("params,expected_sig", [
    ((1234, 500), signal.SIGKILL),
    ((1234, 500, signal.SIGTERM), signal.SIGTERM),
])
def test_kill_recorded_process_kills_group_and_returns_true(
        monkeypatch, params, expected_sig):
    calls = []
    monkeypatch.setattr(wc, "same_process_alive", lambda pid, start: True)
    monkeypatch.setattr(wc.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    monkeypatch.setattr(wc.os, "kill",
                        lambda *a: pytest.fail("os.kill should not be used when killpg works"))

    assert kill_recorded_process(*params) is True
    assert calls == [(1234, expected_sig)]


@pytest.mark.parametrize("killpg_error", [
    ProcessLookupError, PermissionError, OSError,
])
def test_kill_recorded_process_falls_back_to_single_pid(monkeypatch, killpg_error):
    calls = []

    def fail_killpg(pid, sig):
        raise killpg_error("group kill failed")

    def fake_kill(pid, sig):
        calls.append((pid, sig))

    monkeypatch.setattr(wc, "same_process_alive", lambda pid, start: True)
    monkeypatch.setattr(wc.os, "killpg", fail_killpg)
    monkeypatch.setattr(wc.os, "kill", fake_kill)

    assert kill_recorded_process(4321, 99, signal.SIGTERM) is True
    assert calls == [(4321, signal.SIGTERM)]


@pytest.mark.parametrize("killpg_error", [
    ProcessLookupError, PermissionError, OSError,
])
def test_kill_recorded_process_returns_false_when_both_kills_fail(
        monkeypatch, killpg_error):
    def fail(pid, sig):
        raise killpg_error("kill failed")

    monkeypatch.setattr(wc, "same_process_alive", lambda pid, start: True)
    monkeypatch.setattr(wc.os, "killpg", fail)
    monkeypatch.setattr(wc.os, "kill", fail)

    assert kill_recorded_process(4321, 99) is False


def test_kill_recorded_process_does_not_signal_a_zombie(monkeypatch):
    calls = []
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: ("Z", 500))
    monkeypatch.setattr(wc.os, "killpg", lambda *a: calls.append(a))
    monkeypatch.setattr(wc.os, "kill", lambda *a: calls.append(a))

    assert kill_recorded_process(1234, 500) is False
    assert calls == []


def test_kill_recorded_process_kills_real_process_group():
    _require_proc_start()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)
    try:
        start = proc_start_time(child.pid)
        assert start is not None
        assert same_process_alive(child.pid, start) is True

        assert kill_recorded_process(child.pid, start) is True
        assert child.wait(timeout=10) == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def test_kill_recorded_process_wrong_start_leaves_real_process_alive():
    _require_proc_start()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)
    try:
        start = proc_start_time(child.pid)
        assert start is not None
        wrong_start = start + 1

        assert kill_recorded_process(child.pid, wrong_start) is False
        assert child.poll() is None, "recycled-pid guard must not kill the live process"
        assert same_process_alive(child.pid, start) is True
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
