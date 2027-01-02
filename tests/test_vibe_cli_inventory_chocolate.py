"""Vibe command inventory: pinned table verified against real dispatch/parser.

The inventory itself must run no command: no handler, config load, router
client, worker, network or filesystem write.  Because the argparse tree is
built inside ``megacook.cli.main()`` (not importable on its own), the table
in ``megacook.vibe.cli`` is pinned rather than derived; these tests are the
drift guard, checking every pinned name/required-arg against the real
``vibe_command`` dispatch and the real ``megacook vibe ...`` parser.
"""
from __future__ import annotations

import argparse
import json

import pytest

from megacook import config as config_module
from megacook.vibe import cli as vibe_cli


def _by_name():
    inv = vibe_cli.vibe_command_inventory()
    return inv, {c["name"]: c for c in inv["commands"]}


def _args(command, **kw):
    base = {"vibe_command": command}
    base.update(kw)
    return argparse.Namespace(**base)


def test_inventory_lists_exactly_the_four_vibe_commands_in_order():
    inv, by_name = _by_name()
    assert [c["name"] for c in inv["commands"]] == [
        "check", "plan", "status", "build"]
    assert set(by_name) == {"check", "plan", "status", "build"}
    assert inv["command"] == "vibe"


def test_inventory_is_honest_about_pinned_provenance_and_running_nothing():
    inv, _ = _by_name()
    # Not derived from argparse: the parser lives inside megacook.cli.main().
    assert inv["source"] == "pinned"
    assert inv["derived_from_parser"] is False
    assert inv["dispatch"] == "megacook.vibe.cli.vibe_command"
    assert inv["runs_command"] is False


def test_required_and_optional_args_match_the_real_parser_surface():
    _, by_name = _by_name()
    assert by_name["check"]["required_args"] == ["dir"]
    assert by_name["check"]["optional_args"] == []
    assert by_name["plan"]["required_args"] == ["request"]
    assert by_name["plan"]["optional_args"] == ["--out", "--run-id"]
    assert by_name["status"]["required_args"] == ["dir"]
    assert by_name["status"]["optional_args"] == ["--json"]
    assert by_name["build"]["required_args"] == ["dir", "--repo"]
    assert by_name["build"]["optional_args"] == [
        "--branch", "--max-parallel", "--retries", "--worker-cmd",
        "--model", "--timeout", "--test-timeout", "--work-root",
        "--kill-switch-path", "--json",
    ]


def test_side_effect_classes_separate_read_only_from_writing_and_executing():
    _, by_name = _by_name()
    assert by_name["check"]["side_effect"] == "read_only"
    assert by_name["status"]["side_effect"] == "read_only"
    assert by_name["plan"]["side_effect"] == "network_and_write"
    assert by_name["build"]["side_effect"] == "executes_workers_and_git"

    for name in ("check", "status"):
        entry = by_name[name]
        assert entry["writes"] == []
        assert entry["network"] is False
        assert entry["executes"] is False

    plan = by_name["plan"]
    assert plan["network"] is True          # loopback router only
    assert plan["executes"] is False
    assert plan["writes"]                    # run directory artifacts
    assert plan["uses_config"] is True

    build = by_name["build"]
    assert build["executes"] is True         # sandboxed workers + tests + git
    assert build["network"] is True          # default worker reaches free models
    assert build["writes"]                   # worktrees/branch/report/state
    assert build["uses_config"] is True      # kill-switch path fallback
    assert build["honours_kill_switch"] is True

    assert by_name["check"]["uses_config"] is False
    assert by_name["status"]["uses_config"] is False
    for name in ("check", "plan", "status"):
        assert by_name[name]["honours_kill_switch"] is False


def test_handlers_and_exit_codes_match_dispatch_branches():
    _, by_name = _by_name()
    assert by_name["check"]["handler"] == "check_run_dir"
    assert by_name["check"]["exit_codes"] == [0, 1]
    assert by_name["plan"]["handler"] == "plan_request"
    assert by_name["plan"]["exit_codes"] == [0, 2, 3]
    assert by_name["status"]["handler"] == "build_status"
    assert by_name["status"]["exit_codes"] == [0, 2]
    assert by_name["build"]["handler"] == "build_plan"
    assert by_name["build"]["exit_codes"] == [0, 1, 2]
    for entry in by_name.values():
        assert entry["summary"]


def test_inventory_is_json_serialisable_and_mutation_isolated():
    inv, _ = _by_name()
    assert json.loads(json.dumps(inv)) == inv
    inv["commands"][0]["required_args"].append("--bogus")
    inv["commands"].clear()
    fresh, by_name = _by_name()
    assert len(fresh["commands"]) == 4
    assert by_name["check"]["required_args"] == ["dir"]


def test_inventory_runs_no_command(monkeypatch, capsys):
    def boom(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("inventory must not run any command")

    for name in ("check_run_dir", "plan_request", "build_status",
                 "build_plan", "RouterClient"):
        monkeypatch.setattr(vibe_cli, name, boom)
    monkeypatch.setattr(config_module, "load", boom)
    inv = vibe_cli.vibe_command_inventory()
    assert [c["name"] for c in inv["commands"]] == [
        "check", "plan", "status", "build"]
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_every_inventoried_name_is_a_real_dispatch_branch(monkeypatch, capsys):
    _, by_name = _by_name()
    monkeypatch.setattr(vibe_cli, "check_run_dir", lambda path: [])
    monkeypatch.setattr(
        vibe_cli, "build_status",
        lambda path: {"plan_dir": path, "status": "not-started",
                      "branch": None, "tasks": {}})
    monkeypatch.setattr(config_module, "load",
                        lambda path: {"server": {"port": 8787}})
    monkeypatch.setattr(
        vibe_cli, "plan_request",
        lambda request, client, *, cfg, out_root=None, run_id=None: {
            "run_id": "r1", "status": "planned"})
    monkeypatch.setattr(
        vibe_cli, "build_plan",
        lambda *a, **k: {"status": "passed", "branch": "b",
                         "integration_commit": "0" * 40, "tasks": {},
                         "acceptance": {}})

    calls = {
        "check": _args("check", dir="/tmp/plan"),
        "plan": _args("plan", request="todo app", out=None, run_id=None,
                      config=None),
        "status": _args("status", dir="/tmp/plan", json=False),
        "build": _args("build", dir="/tmp/plan", repo="/tmp/repo",
                       branch=None, max_parallel=1, retries=0,
                       worker_cmd="true", model=None, timeout=10.0,
                       test_timeout=10.0, work_root=None,
                       kill_switch_path="/tmp/kill", config=None, json=False),
    }
    assert set(calls) == set(by_name)
    for name, args in calls.items():
        assert vibe_cli.vibe_command(args) == 0, name
    assert "unknown command" not in capsys.readouterr().err


def test_unknown_command_is_not_inventoried_and_dispatch_rejects_it(capsys):
    _, by_name = _by_name()
    assert "frobnicate" not in by_name
    assert vibe_cli.vibe_command(_args("frobnicate")) == 2
    assert "unknown command" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["vibe", "check"],                       # missing dir
    ["vibe", "plan"],                        # missing request
    ["vibe", "status"],                      # missing dir
    ["vibe", "build"],                       # missing dir and --repo
    ["vibe", "build", "/tmp/plan"],          # missing required --repo
    ["vibe", "frobnicate"],                  # not a real subcommand
])
def test_real_parser_rejects_missing_required_args(argv, capsys):
    from megacook import cli as main_cli

    with pytest.raises(SystemExit) as excinfo:
        main_cli.main(argv)
    assert excinfo.value.code == 2
    capsys.readouterr()


def test_real_parser_accepts_every_inventoried_optional_arg(monkeypatch, capsys):
    """Full optional-arg surface parses and reaches the real dispatch."""
    from megacook import cli as main_cli

    _, by_name = _by_name()
    seen = {}
    monkeypatch.setattr(vibe_cli, "check_run_dir", lambda path: [])
    monkeypatch.setattr(
        vibe_cli, "build_status",
        lambda path: {"plan_dir": path, "status": "not-started",
                      "branch": None, "tasks": {}})
    monkeypatch.setattr(config_module, "load",
                        lambda path: {"server": {"port": 8787}})

    def fake_plan(request, client, *, cfg, out_root=None, run_id=None):
        seen["plan"] = (request, out_root, run_id)
        return {"run_id": run_id, "status": "planned"}

    def fake_build(plan_dir, repo, worker, **kw):
        seen["build"] = (plan_dir, repo, kw)
        return {"status": "passed", "branch": kw["branch"],
                "integration_commit": "0" * 40, "tasks": {}, "acceptance": {}}

    monkeypatch.setattr(vibe_cli, "plan_request", fake_plan)
    monkeypatch.setattr(vibe_cli, "build_plan", fake_build)

    assert main_cli.main(["vibe", "check", "/tmp/plan"]) == 0
    assert main_cli.main(["vibe", "status", "/tmp/plan", "--json"]) == 0
    assert main_cli.main(["vibe", "plan", "todo app", "--out", "/tmp/out",
                          "--run-id", "run-1"]) == 0
    assert seen["plan"] == ("todo app", "/tmp/out", "run-1")
    assert main_cli.main([
        "vibe", "build", "/tmp/plan", "--repo", "/tmp/repo",
        "--branch", "vibe-build/x", "--max-parallel", "2", "--retries", "3",
        "--worker-cmd", "true", "--model", "opencode/free-1",
        "--timeout", "60", "--test-timeout", "30",
        "--work-root", "/tmp/work", "--kill-switch-path", "/tmp/kill",
        "--json"]) == 0
    plan_dir, repo, kw = seen["build"]
    assert (plan_dir, repo) == ("/tmp/plan", "/tmp/repo")
    assert kw["branch"] == "vibe-build/x"
    assert kw["max_parallel"] == 2 and kw["retries"] == 3
    assert kw["work_root"] == "/tmp/work"
    assert kw["kill_switch_path"] == "/tmp/kill"
    # Every optional flag exercised above is exactly the pinned list.
    assert by_name["build"]["optional_args"] == [
        "--branch", "--max-parallel", "--retries", "--worker-cmd",
        "--model", "--timeout", "--test-timeout", "--work-root",
        "--kill-switch-path", "--json"]
    capsys.readouterr()
