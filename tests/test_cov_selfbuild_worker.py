"""Behavioural coverage tests for megacook.selfbuild.worker edge paths.

Covers process-group kill fallbacks, Popen start failures, the empty-answer
result and string worker commands.
"""
from __future__ import annotations

import sys

import pytest

from megacook.selfbuild import worker as worker_mod
from megacook.selfbuild.worker import CommandWorker, OpencodeCodeWorker, WorkerError


def _script(tmp_path, name, body):
    path = tmp_path / name
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_kill_group_falls_back_to_proc_kill_when_killpg_fails(monkeypatch):
    calls = []

    class FakeProc:
        pid = 4321

        def kill(self):
            calls.append("kill")

    def failing_killpg(pgid, sig):
        raise PermissionError("no group")

    monkeypatch.setattr(worker_mod.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(worker_mod.os, "killpg", failing_killpg)
    worker_mod._kill_group(FakeProc())
    assert calls == ["kill"]


def test_kill_group_swallows_kill_failure(monkeypatch):
    class FakeProc:
        pid = 4321

        def kill(self):
            raise OSError("already gone")

    def failing_killpg(pgid, sig):
        raise ProcessLookupError("gone")

    monkeypatch.setattr(worker_mod.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(worker_mod.os, "killpg", failing_killpg)
    worker_mod._kill_group(FakeProc())  # must not raise


def test_run_wraps_popen_start_failures_as_worker_error(tmp_path, monkeypatch):
    work = tmp_path / "wt"
    work.mkdir()
    worker = OpencodeCodeWorker(binary=sys.executable, models=["opencode/x"],
                                sandbox=False)

    def raise_fnf(*args, **kwargs):
        raise FileNotFoundError("missing binary")

    monkeypatch.setattr(worker_mod.subprocess, "Popen", raise_fnf)
    with pytest.raises(WorkerError, match="worker binary not found"):
        worker.run("hello", workdir=work)

    def raise_os(*args, **kwargs):
        raise OSError("exec format error")

    monkeypatch.setattr(worker_mod.subprocess, "Popen", raise_os)
    with pytest.raises(WorkerError, match="cannot start worker"):
        worker.run("hello", workdir=work)


def test_run_reports_empty_answer_on_zero_exit(tmp_path):
    binary = _script(tmp_path, "silent", "import sys\nsys.exit(0)\n")
    work = tmp_path / "wt"
    work.mkdir()
    worker = OpencodeCodeWorker(binary=str(binary), models=["opencode/x"],
                                sandbox=False, timeout=20)
    result = worker.run("hello", workdir=work)
    assert result.ok is False
    assert result.rc == 0
    assert result.error == "empty answer"
    assert result.answer == ""


def test_command_worker_accepts_string_command_and_runs_it(tmp_path):
    script = _script(tmp_path, "echo-worker",
                     "import sys\nprint('reply:' + sys.argv[-1])\n")
    work = tmp_path / "wt"
    work.mkdir()
    worker = CommandWorker(str(script), sandbox=False, timeout=20)
    assert worker.worker_cmd == [str(script)]
    assert worker.models == ["cmd:echo-worker"]
    result = worker.run_with_failover("hello", workdir=work)
    assert result.ok is True
    assert result.answer == "reply:hello"
    assert result.rc == 0
    assert result.error is None
    assert result.sandboxed is False
