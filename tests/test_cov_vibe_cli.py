"""Behavioural coverage for `megacook vibe` CLI handlers (no network, no LLM)."""
from __future__ import annotations

import argparse
import json

from megacook import config as config_module
from megacook.vibe import cli as vibe_cli
from megacook.vibe.client import VibeError


def _args(command, **kw):
    base = {"vibe_command": command}
    base.update(kw)
    return argparse.Namespace(**base)


def test_check_ok_prints_success_and_returns_zero(tmp_path, capsys, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    seen = []
    monkeypatch.setattr(vibe_cli, "check_run_dir",
                        lambda path: seen.append(path) or [])
    res = vibe_cli.vibe_command(_args("check", dir=str(run_dir)))
    assert seen == [str(run_dir)]
    out = capsys.readouterr()
    assert res == 0
    assert out.out.startswith(f"OK: {run_dir}: acceptance checks all map to tests")
    assert "no file conflicts" in out.out
    assert out.err == ""


def test_check_errors_printed_and_returns_one(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        vibe_cli, "check_run_dir",
        lambda path: ["spec.md missing", "acceptance check AC1 has no tests"],
    )
    res = vibe_cli.vibe_command(_args("check", dir=str(tmp_path)))
    out = capsys.readouterr()
    assert res == 1
    assert out.out.splitlines() == [
        "FAIL: spec.md missing",
        "FAIL: acceptance check AC1 has no tests",
    ]


def test_plan_invalid_run_id_rejected_before_config_or_network(capsys, monkeypatch):
    called = []

    def boom(*a, **k):  # pragma: no cover - must never be reached
        called.append(True)
        raise AssertionError("config load must not run for a bad run id")

    monkeypatch.setattr(config_module, "load", boom)
    res = vibe_cli.vibe_command(_args("plan", request="add a page", out=None,
                                      run_id="../escape", config=None))
    out = capsys.readouterr()
    assert res == 2
    assert called == []
    assert "megacook vibe: run_id must be" in out.err
    assert out.out == ""


def test_plan_config_load_failure_returns_two(capsys, monkeypatch):
    def bad_load(path):
        raise ValueError("bad toml")

    monkeypatch.setattr(config_module, "load", bad_load)
    res = vibe_cli.vibe_command(_args("plan", request="add a page", out=None,
                                      run_id=None, config="missing.toml"))
    out = capsys.readouterr()
    assert res == 2
    assert "megacook: cannot load config: bad toml" in out.err


def test_plan_vibe_error_from_plan_request_returns_two(tmp_path, capsys, monkeypatch):
    out_dir = tmp_path / "out"
    monkeypatch.setattr(config_module, "load", lambda path: {"server": {"port": 9999}})

    def fake_plan(request, client, *, cfg, out_root=None, run_id=None):
        assert request == "build a thing"
        assert client.base_url == "http://127.0.0.1:9999"
        assert cfg == {"server": {"port": 9999}}
        assert out_root == str(out_dir)
        assert run_id == "run-1"
        raise VibeError("router HTTP 502 for intake")

    monkeypatch.setattr(vibe_cli, "plan_request", fake_plan)
    res = vibe_cli.vibe_command(_args("plan", request="build a thing", out=str(out_dir),
                                      run_id="run-1", config=None))
    out = capsys.readouterr()
    assert res == 2
    assert "megacook vibe: router HTTP 502 for intake" in out.err


def test_plan_success_prints_selected_summary_and_returns_zero(tmp_path, capsys, monkeypatch):
    out_dir = str(tmp_path / "run-ok")
    monkeypatch.setattr(config_module, "load", lambda path: {"server": {"port": 8787}})
    result = {
        "run_id": "run-ok",
        "status": "planned",
        "out_dir": out_dir,
        "title": "Todo app",
        "acceptance_checks": 3,
        "mapped_tests": 4,
        "tasks": 5,
        "waves": [["a"], ["b"]],
        "models": {"intake": "m1"},
        "calls": [{"stage": "intake"}],  # must be filtered out of printed summary
        "artifacts": ["state.json"],
    }
    monkeypatch.setattr(vibe_cli, "plan_request",
                        lambda request, client, *, cfg, out_root=None, run_id=None: result)
    res = vibe_cli.vibe_command(_args("plan", request="todo app", out=None,
                                      run_id=None, config=None))
    out = capsys.readouterr()
    assert res == 0
    summary = json.loads(out.out)
    assert summary == {k: result[k] for k in (
        "run_id", "status", "out_dir", "title", "acceptance_checks",
        "mapped_tests", "tasks", "waves", "models")}
    assert "calls" not in summary and "artifacts" not in summary
    assert "questions" not in summary
    assert out.err == ""


def test_plan_needs_input_prints_questions_to_stderr_and_returns_three(tmp_path, capsys, monkeypatch):
    out_dir = str(tmp_path / "run-q")
    monkeypatch.setattr(config_module, "load", lambda path: {"server": {"port": 8787}})
    result = {
        "run_id": "run-q",
        "status": "needs_input",
        "out_dir": out_dir,
        "summary": "ambiguous request",
        "assumptions": [],
        "questions": [
            {"id": "q1", "question": "Which database?", "why": "changes build"},
            {"question": "Need login?", "why": "scope"},
        ],
    }
    monkeypatch.setattr(vibe_cli, "plan_request",
                        lambda request, client, *, cfg, out_root=None, run_id=None: result)
    res = vibe_cli.vibe_command(_args("plan", request="make an app", out=None,
                                      run_id=None, config=None))
    out = capsys.readouterr()
    assert res == 3
    summary = json.loads(out.out)
    assert summary["status"] == "needs_input"
    assert summary["questions"] == result["questions"]
    assert "QUESTION q1: Which database? (changes build)" in out.err
    assert "QUESTION : Need login? (scope)" in out.err


def test_unknown_subcommand_returns_two(capsys):
    res = vibe_cli.vibe_command(_args("frobnicate"))
    out = capsys.readouterr()
    assert res == 2
    assert "megacook vibe: unknown command" in out.err
    assert out.out == ""


def test_main_cli_dispatches_vibe_check(tmp_path, capsys, monkeypatch):
    from megacook import cli as main_cli

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(vibe_cli, "check_run_dir", lambda path: [])
    rc = main_cli.main(["vibe", "check", str(run_dir)])
    out = capsys.readouterr()
    assert rc == 0
    assert f"OK: {run_dir}" in out.out
