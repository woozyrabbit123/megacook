"""Offline sandbox plan/explain: preview mounts/env-names/limits, run nothing.

The plan is derived from the real ``bwrap_argv`` so it cannot drift from (or
weaken) the sandbox, but it must never carry env values or command arguments
(a worker command line routinely contains the prompt).
"""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from megacook.selfbuild import sandbox as sandbox_mod
from megacook.selfbuild.sandbox import (
    SandboxError,
    bwrap_argv,
    format_sandbox_plan,
    sandbox_plan,
)

SECRET = "sk-live-DO-NOT-LEAK-12345"
PROMPT = "PROMPT-DO-NOT-LEAK fix the thing"


def _home_work(tmp_path, *, git=True):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    if git:
        (work / ".git").mkdir()
    return home, work


def test_plan_describes_mounts_namespaces_and_limits(tmp_path):
    home, work = _home_work(tmp_path)
    auth = home / "auth.json"
    auth.write_text("{}", encoding="utf-8")
    plan = sandbox_plan(
        ["/usr/bin/opencode", "run", PROMPT], workdir=work, home=home,
        ro_files=[(auth, auth)], env={"EXTRA_FLAG": "1"},
        timeout_seconds=120,
    )
    assert plan["dry_run"] is True and plan["runs_command"] is False
    assert plan["workdir"] == str(work.resolve())
    assert plan["workdir_exists"] is True
    assert plan["program"] == "opencode"
    assert plan["command_argc"] == 3
    assert plan["root_read_only"] is True
    assert plan["git_read_only"] is True
    assert plan["clearenv"] is True
    assert plan["die_with_parent"] is True
    assert plan["new_session"] is True
    assert plan["namespaces_unshared"] == ["ipc", "pid", "uts"]
    # Honest limits: bwrap argv unshares no net namespace and sets no
    # cpu/memory cap; the timeout is the caller's intended bound only.
    assert plan["network"] == "shared"
    assert plan["limits"] == {
        "cpu": None, "memory_bytes": None, "timeout_seconds": 120}
    assert any("network" in w for w in plan["warnings"])
    assert any("no cpu/memory" in w for w in plan["warnings"])
    masked = plan["masked_paths"]
    assert str(home.resolve()) in masked and "/run" in masked
    assert plan["read_write_paths"] == [str(work.resolve())]
    assert str(work.resolve() / ".git") in plan["read_only_paths"]
    assert "/" in plan["read_only_paths"]
    kinds = {(m["kind"], m["destination"]) for m in plan["mounts"]}
    assert ("tmpfs", "/run") in kinds
    assert ("read_write_bind", str(work.resolve())) in kinds
    assert ("dev", "/dev") in kinds and ("proc", "/proc") in kinds
    # ro_files detail: existence only, never contents.
    assert plan["ro_files"] == [{
        "source": str(auth), "resolved_source": str(auth.resolve()),
        "destination": str(auth), "exists": True, "is_dir": False}]
    assert any("credential" in w for w in plan["warnings"])
    json.dumps(plan)  # fully JSON-serialisable for a future CLI


def test_plan_never_leaks_env_values_or_command_args(tmp_path):
    home, work = _home_work(tmp_path)
    plan = sandbox_plan(
        ["opencode", "run", PROMPT, SECRET], workdir=work, home=home,
        env={"MY_API_KEY": SECRET, "PLAIN": SECRET},
    )
    blob = json.dumps(plan) + format_sandbox_plan(plan)
    assert SECRET not in blob and PROMPT not in blob
    # Env *names* only, in setenv order, reserved names not duplicated.
    assert plan["env_names"] == [
        "PATH", "HOME", "TMPDIR", "LANG", "MY_API_KEY", "PLAIN"]
    assert any("MY_API_KEY" in w and "secret" in w for w in plan["warnings"])
    # Even a hostile host LANG must not leak through the plan.
    assert os.environ.get("LANG", "") not in plan["env_names"]


def test_plan_matches_real_argv_mounts(tmp_path):
    home, work = _home_work(tmp_path)
    argv = bwrap_argv(["true"], workdir=work, home=home)
    plan = sandbox_plan(["true"], workdir=work, home=home)
    argv_tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    argv_rw = [argv[i + 2] for i, a in enumerate(argv) if a == "--bind"]
    argv_ro = [argv[i + 2] for i, a in enumerate(argv) if a == "--ro-bind"]
    assert plan["masked_paths"] == argv_tmpfs
    assert plan["read_write_paths"] == argv_rw
    assert plan["read_only_paths"] == argv_ro


def test_plan_runs_nothing_and_writes_nothing(tmp_path, monkeypatch):
    home, work = _home_work(tmp_path)
    before = sorted(p.name for p in work.iterdir())

    def boom(*a, **k):
        raise AssertionError("plan must not execute anything")

    monkeypatch.setattr(sandbox_mod.subprocess, "run", boom)
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", boom)
    plan = sandbox_plan(["true"], workdir=work, home=home)
    assert plan["ok"] is True
    assert sorted(p.name for p in work.iterdir()) == before
    assert not (work / ".sb-write-probe").exists()


def test_plan_without_git_and_missing_workdir_warns_not_fails(tmp_path):
    home, _ = _home_work(tmp_path, git=False)
    missing = tmp_path / "not-created-yet"
    plan = sandbox_plan(["true"], workdir=missing, home=home)
    assert plan["git_read_only"] is False
    assert plan["workdir_exists"] is False
    assert any("does not exist" in w for w in plan["warnings"])
    assert any(".git" in w for w in plan["warnings"])


def test_plan_refuses_workdir_that_would_undo_masks(tmp_path):
    home, _ = _home_work(tmp_path)
    with pytest.raises(SandboxError):
        sandbox_plan(["true"], workdir=home, home=home)
    with pytest.raises(SandboxError):
        sandbox_plan(["true"], workdir="/", home=home)


def test_plan_refuses_fifo_and_file_workdir_and_ro_file(tmp_path):
    home, work = _home_work(tmp_path)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(SandboxError):
        sandbox_plan(["true"], workdir=fifo, home=home)
    plain = tmp_path / "file"
    plain.write_text("x", encoding="utf-8")
    with pytest.raises(SandboxError):
        sandbox_plan(["true"], workdir=plain, home=home)
    with pytest.raises(SandboxError):
        sandbox_plan(["true"], workdir=work, home=home, ro_files=[fifo])


def test_plan_rejects_unbounded_or_malformed_input(tmp_path):
    home, work = _home_work(tmp_path)
    bad_calls = [
        lambda: sandbox_plan("true", workdir=work, home=home),
        lambda: sandbox_plan([], workdir=work, home=home),
        lambda: sandbox_plan(["true"] * 2000, workdir=work, home=home),
        lambda: sandbox_plan([b"true"], workdir=work, home=home),
        lambda: sandbox_plan(["true\x00x"], workdir=work, home=home),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             env={"BAD-NAME": "v"}),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             env={f"K{i}": "v" for i in range(300)}),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             env=["not-a-mapping"]),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             ro_files="/etc/passwd"),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             ro_files=[("/a", "/b", "/c")]),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             timeout_seconds=0),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             timeout_seconds=float("inf")),
        lambda: sandbox_plan(["true"], workdir=work, home=home,
                             timeout_seconds="60"),
    ]
    for call in bad_calls:
        with pytest.raises(SandboxError):
            call()


def test_plan_sanitises_hostile_program_name(tmp_path):
    home, work = _home_work(tmp_path)
    plan = sandbox_plan(["/bin/evil\nFAKE-LOG-LINE " + SECRET],
                        workdir=work, home=home)
    assert "\n" not in plan["program"] and SECRET not in plan["program"]
    assert "\nFAKE" not in format_sandbox_plan(plan)


def test_format_plan_is_bounded_escaped_and_fail_closed(tmp_path):
    home, work = _home_work(tmp_path)
    plan = sandbox_plan(["opencode", PROMPT], workdir=work, home=home,
                        env={"MY_TOKEN": SECRET})
    text = format_sandbox_plan(plan)
    assert "dry-run" in text and "opencode" in text
    assert "MY_TOKEN" in text and SECRET not in text and PROMPT not in text
    assert "read-write" in text and str(work.resolve()) in text
    for corrupt in (None, [], {}, {"mounts": "x"},
                    {**plan, "mounts": [{"kind": "tmpfs"}]},
                    {**plan, "env_names": [SECRET] * 10000},
                    {**plan, "limits": {"cpu": "x" * 10000}}):
        with pytest.raises(SandboxError):
            format_sandbox_plan(corrupt)


def test_plan_reports_bwrap_availability_without_running_it(tmp_path, monkeypatch):
    home, work = _home_work(tmp_path)
    monkeypatch.setattr(sandbox_mod.shutil, "which", lambda name: None)
    plan = sandbox_plan(["true"], workdir=work, home=home)
    assert plan["bwrap_available"] is False
    assert any("bwrap" in w and "not found" in w for w in plan["warnings"])
    # Planning still succeeds offline: it is a preview, not a launch.
    assert plan["ok"] is True
    assert isinstance(subprocess.CompletedProcess, type)  # sanity, unused


def test_plan_resolves_ro_file_symlink_to_credential(tmp_path):
    home, work = _home_work(tmp_path)
    auth = home / "auth.json"
    auth.write_text("{}", encoding="utf-8")
    link = tmp_path / "innocent-name"
    link.symlink_to(auth)
    plan = sandbox_plan(["true"], workdir=work, home=home,
                        ro_files=[(link, tmp_path / "dest")])
    assert plan["ro_files"][0]["resolved_source"] == str(auth.resolve())
    assert any("credential" in w for w in plan["warnings"])
    # Env values that look like flags must not confuse the argv parser.
    plan = sandbox_plan(["true", "--", PROMPT], workdir=work, home=home,
                        env={"PLAIN": "--"})
    assert plan["command_argc"] == 3 and "PLAIN" in plan["env_names"]
