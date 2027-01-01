"""Behavioural coverage tests for megacook.selfbuild.sandbox edge paths.

Covers the systemd-resolved rebind, bare ro_files paths, reserved-environment
filtering, run_sandboxed argument plumbing and probe without bwrap.
"""
from __future__ import annotations

import subprocess

from megacook.selfbuild import sandbox as sandbox_mod
from megacook.selfbuild.sandbox import bwrap_argv, probe, run_sandboxed


def test_bwrap_argv_mounts_worktree_git_read_only(tmp_path):
    """The sandbox must not be able to plant git config/hooks in .git: the
    host runner then runs git and gh against this worktree with the real HOME."""
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    (work / ".git").mkdir(parents=True)
    argv = bwrap_argv(["true"], workdir=work, home=home)
    git_path = str(work / ".git")
    i = argv.index(git_path)
    assert argv[i - 1:i + 1] == ["--ro-bind", git_path]


def test_bwrap_argv_rebinds_resolver_dir_when_resolv_conf_lives_in_run(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    real_path = sandbox_mod.Path
    resolver_dir = "/run/systemd/resolve"

    class FakeResolv:
        parent = real_path(resolver_dir)

        def resolve(self):
            return self

        def is_relative_to(self, other):
            return True

        def exists(self):
            return True

    class FakePath:
        def __new__(cls, value):
            if str(value) == "/etc/resolv.conf":
                return FakeResolv()
            return real_path(value)

    monkeypatch.setattr(sandbox_mod, "Path", FakePath)
    argv = bwrap_argv(["echo", "hi"], workdir=work, home=home)
    idx = argv.index(resolver_dir)
    assert argv[idx - 1:idx + 2] == ["--ro-bind", resolver_dir, resolver_dir]


def test_bwrap_argv_ignores_resolv_conf_resolution_errors(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    real_path = sandbox_mod.Path

    class BrokenResolv:
        def resolve(self):
            raise OSError("cannot resolve")

    class FakePath:
        def __new__(cls, value):
            if str(value) == "/etc/resolv.conf":
                return BrokenResolv()
            return real_path(value)

    monkeypatch.setattr(sandbox_mod, "Path", FakePath)
    argv = bwrap_argv(["echo", "hi"], workdir=work, home=home)
    assert argv[0] == "bwrap"
    assert argv[-3:] == ["--", "echo", "hi"]
    assert "/run/systemd/resolve" not in argv


def test_bwrap_argv_accepts_bare_ro_file_and_filters_reserved_env(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    binary = tmp_path / "worker"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    argv = bwrap_argv(
        ["echo", "hi"], workdir=work, home=home, ro_files=[binary],
        env={"PATH": "/evil", "HOME": "/evil", "TMPDIR": "/evil",
             "LANG": "xx", "FOO": "bar", "EXTRA": 7},
    )
    idx = argv.index(str(binary))
    assert argv[idx - 1:idx + 2] == ["--ro-bind", str(binary), str(binary)]
    path_positions = [n for n, v in enumerate(argv)
                      if v == "--setenv" and argv[n + 1] == "PATH"]
    assert len(path_positions) == 1
    assert argv[path_positions[0] + 2] == sandbox_mod.SANDBOX_PATH
    assert argv[argv.index("FOO") - 1] == "--setenv"
    assert argv[argv.index("FOO") + 1] == "bar"
    assert argv[argv.index("EXTRA") + 1] == "7"
    assert "/evil" not in argv
    assert argv[-3:] == ["--", "echo", "hi"]


def test_run_sandboxed_builds_argv_and_passes_timeout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="done", stderr="")

    monkeypatch.setattr(sandbox_mod, "run_capped", fake_run)
    proc = run_sandboxed(
        ["echo", "hi"], workdir=work, home=home,
        ro_files=[("/bin/echo", "/bin/echo")], bwrap="bwrap", timeout=7.5,
    )
    assert proc.returncode == 0 and proc.stdout == "done"
    argv, kwargs = calls[0]
    assert argv[0] == "bwrap"
    assert argv[-3:] == ["--", "echo", "hi"]
    # Bounded capture via run_capped, minimal env for the bwrap process.
    assert kwargs["timeout"] == 7.5
    assert set(kwargs["env"]) == {"PATH", "LANG"}


def test_probe_reports_missing_bwrap(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_mod, "sandbox_available", lambda bwrap="bwrap": False)
    assert probe(workdir=tmp_path, home=tmp_path) == {
        "ok": False, "error": "bwrap not installed"}
