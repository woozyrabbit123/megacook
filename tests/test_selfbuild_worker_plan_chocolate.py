"""Worker plan/explain: dry-run introspection that spawns nothing and leaks
neither the prompt nor environment values."""
from __future__ import annotations

import json
import math
import os
import sys

import pytest

from megacook.selfbuild import worker as worker_mod
from megacook.selfbuild.worker import (
    CommandWorker,
    OpencodeCodeWorker,
    WorkerError,
    worker_explain,
    worker_plan,
)

SECRET = "sk-live-DO-NOT-LEAK-12345"
PROMPT = "TOP-SECRET-PROMPT-TEXT"


def _no_spawn(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("plan/explain must not spawn a process")
    monkeypatch.setattr(worker_mod.subprocess, "Popen", boom)
    monkeypatch.setattr(worker_mod.subprocess, "run", boom)


def test_opencode_plan_rotation_argv_env_and_flags(tmp_path, monkeypatch):
    _no_spawn(monkeypatch)
    monkeypatch.setenv("SOME_API_KEY", SECRET)
    monkeypatch.setenv("MEGACOOK_TOKEN", SECRET)
    monkeypatch.setenv("OPENCODE_GO_API_KEY", SECRET)
    work = tmp_path / "wt"
    work.mkdir()
    w = OpencodeCodeWorker(
        models=["opencode/a", "opencode/b", "opencode/c"],
        binary=sys.executable, sandbox=True, timeout=42, home=tmp_path,
        auth_file=tmp_path / "auth.json")
    plan = w.plan(rotate=1, workdir=work)
    json.dumps(plan)  # JSON-serialisable
    assert plan["kind"] == "opencode"
    assert plan["spawns"] is False and plan["dry_run"] is True
    assert plan["binary"]["present"] is True
    assert plan["binary"]["executable"] is True
    assert plan["binary"]["resolved"] == os.path.realpath(sys.executable)
    assert plan["models"] == ["opencode/a", "opencode/b", "opencode/c"]
    assert plan["rotation"]["rotate"] == 1
    assert plan["rotation"]["order"] == ["opencode/b", "opencode/c", "opencode/a"]
    assert plan["rotation"]["rate_limit_stops_rotation"] is True
    assert plan["argv_template"][-1] == "<prompt>"
    assert plan["argv_template"][-2:] == ["opencode/b", "<prompt>"]
    assert "--auto" in plan["argv_template"]
    assert "--format" in plan["argv_template"] and "json" in plan["argv_template"]
    assert plan["prompt"] == {"position": "last", "withheld": True}
    # Sandboxed: effective env is the bwrap clean set, names only.
    assert plan["env_names"] == ["HOME", "LANG", "PATH", "TMPDIR"]
    assert "MEGACOOK_TOKEN" not in plan["host_env_names"]
    assert plan["timeout_seconds"] == 42.0
    assert plan["sandbox"]["enabled"] is True
    assert "--clearenv" in plan["sandbox"]["flags"]
    assert "--die-with-parent" in plan["sandbox"]["flags"]
    assert plan["auth_file_present"] is False
    assert plan["workdir"] == {"given": True, "present": True}
    blob = json.dumps(plan) + w.explain(rotate=1, workdir=work)
    assert SECRET not in blob and PROMPT not in blob
    assert "opencode/b -> opencode/c -> opencode/a" in w.explain(rotate=1)


def test_opencode_plan_unsandboxed_env_names_only_and_secret_warning(monkeypatch):
    _no_spawn(monkeypatch)
    monkeypatch.setenv("SOME_API_KEY", SECRET)
    monkeypatch.setenv("OPENCODE_GO_API_KEY", SECRET)
    monkeypatch.setenv("HERMES_TOKEN", SECRET)
    w = OpencodeCodeWorker(models=["opencode/a"], binary=sys.executable,
                           sandbox=False, timeout=10)
    plan = worker_plan(w)
    assert "SOME_API_KEY" in plan["env_names"]
    assert "OPENCODE_GO_API_KEY" not in plan["env_names"]
    assert "HERMES_TOKEN" not in plan["env_names"]
    assert plan["secret_like_env_names"] == ["SOME_API_KEY"]
    assert any("sandbox" in s for s in plan["warnings"])
    assert SECRET not in json.dumps(plan)
    assert SECRET not in worker_explain(w)


def test_plan_missing_binary_and_bwrap_are_problems_not_exceptions(tmp_path, monkeypatch):
    _no_spawn(monkeypatch)
    w = OpencodeCodeWorker(models=["opencode/a"], binary=str(tmp_path / "nope"),
                           sandbox=True, bwrap="bwrap-definitely-missing-xyz")
    plan = w.plan()
    assert plan["ready"] is False
    assert plan["binary"]["present"] is False
    assert plan["binary"]["resolved"] is None
    assert plan["sandbox"]["bwrap_present"] is False
    assert any("binary" in p for p in plan["problems"])
    assert any("bwrap" in p for p in plan["problems"])
    # argv shape still explainable without the binary
    assert plan["argv_template"][-1] == "<prompt>"


def test_command_plan_withholds_args_and_env_values(tmp_path, monkeypatch):
    _no_spawn(monkeypatch)
    monkeypatch.setenv("MY_TOKEN", SECRET)
    script = tmp_path / "w.py"
    script.write_text("print('x')\n")
    w = CommandWorker([sys.executable, str(script), "--key", SECRET],
                      extra_args=[PROMPT], sandbox=False, timeout=7)
    plan = w.plan()
    assert plan["kind"] == "command"
    assert plan["binary"]["present"] is True
    assert plan["models"] == ["cmd:" + os.path.basename(sys.executable)]
    assert plan["rotation"]["order"] == plan["models"]
    assert plan["argv_template"][0] == sys.executable
    assert plan["argv_template"][-1] == "<prompt>"
    assert plan["argv_template"][1:-1] == ["<arg>"] * 4
    assert plan["command_arg_count"] == 4
    assert plan["extra_arg_count"] == 1
    assert "MY_TOKEN" in plan["env_names"]
    assert plan["secret_like_env_names"] == ["MY_TOKEN"]
    blob = json.dumps(plan) + w.explain()
    assert SECRET not in blob and PROMPT not in blob and str(script) not in blob


def test_plan_rotate_normalised_and_validated():
    w = OpencodeCodeWorker(models=["opencode/a", "opencode/b"],
                           binary=sys.executable, sandbox=False)
    assert w.plan(rotate=-1)["rotation"]["order"] == ["opencode/b", "opencode/a"]
    assert w.plan(rotate=5)["rotation"]["rotate"] == 1
    for bad in (True, 1.5, "1", None):
        with pytest.raises(WorkerError):
            w.plan(rotate=bad)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, 0, -1, True,
                                 "900", None, 10**9, 10**400])
def test_timeout_malformed_rejected_at_construction_and_in_plan(bad):
    with pytest.raises(WorkerError):
        OpencodeCodeWorker(models=["opencode/a"], timeout=bad)
    with pytest.raises(WorkerError):
        CommandWorker([sys.executable], timeout=bad)
    w = OpencodeCodeWorker(models=["opencode/a"], binary=sys.executable,
                           sandbox=False)
    w.timeout = bad  # mutated after construction: plan must fail closed
    with pytest.raises(WorkerError) as exc:
        w.plan()
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize("bad_models", [
    "opencode/a", "", 0, False,        # bare string / falsy non-list
    ["opencode-go/paid"],               # metered route
    ["opencode/"], ["opencode/a/b"], ["opencode/a b"], ["opencode/a\nb"],
    ["opencode/" + SECRET + " x"],      # malformed + secret-shaped
    ["opencode/a", "opencode/a"],       # duplicate failover entry
    [123], [None], ["opencode/" + "x" * 500],
    ["opencode/a"] * 100,
])
def test_models_malformed_rejected_without_echoing(bad_models):
    with pytest.raises(WorkerError) as exc:
        OpencodeCodeWorker(models=bad_models)
    assert SECRET not in str(exc.value)
    w = OpencodeCodeWorker(models=["opencode/a"], binary=sys.executable,
                           sandbox=False)
    w.models = bad_models
    with pytest.raises(WorkerError) as exc2:
        w.plan()
    assert SECRET not in str(exc2.value)


def test_run_rejects_metered_model_override(tmp_path):
    work = tmp_path / "wt"
    work.mkdir()
    w = OpencodeCodeWorker(models=["opencode/a"], binary=sys.executable,
                           sandbox=False)
    with pytest.raises(WorkerError):
        w.run("hello", workdir=work, model="opencode-go/paid")


def test_invalid_env_names_counted_not_echoed(monkeypatch):
    _no_spawn(monkeypatch)
    w = CommandWorker([sys.executable], sandbox=False)
    # os.environ itself refuses such a name; feed env() directly.
    monkeypatch.setattr(w, "env", lambda: {"BAD\nNAME=" + SECRET: SECRET,
                                           "PATH": "/usr/bin"})
    plan = w.plan()
    assert plan["invalid_env_name_count"] >= 1
    assert SECRET not in json.dumps(plan)


def test_sandbox_flag_must_be_bool():
    with pytest.raises(WorkerError):
        OpencodeCodeWorker(models=["opencode/a"], sandbox="no")
    with pytest.raises(WorkerError):
        CommandWorker([sys.executable], sandbox=0)
    w = CommandWorker([sys.executable], sandbox=False)
    w.sandbox = "yes"
    with pytest.raises(WorkerError):
        w.plan()


def test_command_cmd_malformed_rejected():
    for bad in ([], "", [""], [123], [sys.executable, 42], "a\nb"):
        with pytest.raises(WorkerError):
            CommandWorker(bad)


def test_worker_plan_rejects_unknown_worker():
    with pytest.raises(WorkerError):
        worker_plan(object())
