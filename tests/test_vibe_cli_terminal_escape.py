"""Vibe CLI text output must not emit live terminal escapes.

Question/why text is raw model output (``vibe/intake.py`` only checks it is
a non-empty string), task ids/status/errors and branch names come from
plan/build state files, and error text can carry provider/subprocess
detail.  Printed raw, an ESC/OSC sequence attacks the operator's
terminal, a newline forges a ``QUESTION``/status line, bidi controls
reorder what is read, and a lone surrogate crashes ``print``.  The text
output must escape all of it (reusing ``logfmt``); the JSON output keeps
the original values.
"""
from __future__ import annotations

import argparse
import json

from megacook import config as config_module
from megacook.vibe import cli as vibe_cli
from megacook.vibe.client import VibeError

EVIL = ("Which DB?\x1b[2J\x1b[H\x1b]8;;https://evil.example\x07click"
        "\x1b]8;;\x07\nQUESTION Q-9: forged \u202ePASS\u2066\x00\x7f")


def _args(command, **kw):
    return argparse.Namespace(vibe_command=command, **kw)


def _assert_inert(text):
    for bad in ("\x1b", "\x07", "\x00", "\x7f", "\u202e", "\u2066", "\r"):
        assert bad not in text
    assert "\nQUESTION Q-9" not in text


def _plan(monkeypatch, result):
    monkeypatch.setattr(config_module, "load",
                        lambda path: {"server": {"port": 8787}})
    monkeypatch.setattr(
        vibe_cli, "plan_request",
        lambda request, client, *, cfg, out_root=None, run_id=None: result)
    return vibe_cli.vibe_command(_args(
        "plan", request="make an app", out=None, run_id=None, config=None))


def test_plan_question_model_text_is_escaped(capsys, monkeypatch):
    result = {"status": "needs_input", "questions": [
        {"id": "Q-1\x1b[31m", "question": EVIL, "why": "x\x07y\u202e"}]}
    assert _plan(monkeypatch, result) == 3
    out = capsys.readouterr()
    _assert_inert(out.err)
    assert out.err.count("\n") == 1  # one physical line, no forged QUESTION
    assert "\\x1b[2J" in out.err and "\\u202e" in out.err
    assert "QUESTION Q-1\\x1b[31m: Which DB?" in out.err
    # JSON summary still carries the original values, safely encoded.
    assert json.loads(out.out)["questions"] == result["questions"]
    assert "\x1b" not in out.out


def test_plan_question_lone_surrogate_does_not_crash(capsys, monkeypatch):
    result = {"status": "needs_input", "questions": [
        {"id": "Q-1", "question": "bad\ud800text", "why": "w\udfff"}]}
    assert _plan(monkeypatch, result) == 3
    err = capsys.readouterr().err
    assert "\\ud800" in err and "\\udfff" in err


def test_plan_huge_question_is_bounded(capsys, monkeypatch):
    result = {"status": "needs_input", "questions": [
        {"id": "Q-1", "question": "x" * 100_000, "why": "y"}]}
    assert _plan(monkeypatch, result) == 3
    err = capsys.readouterr().err
    assert len(err) < 5000 and "[truncated]" in err


def test_plan_ordinary_question_unchanged(capsys, monkeypatch):
    result = {"status": "needs_input", "questions": [
        {"id": "Q-1", "question": "Which database? café ☃", "why": "scope"}]}
    assert _plan(monkeypatch, result) == 3
    assert capsys.readouterr().err == \
        "QUESTION Q-1: Which database? café ☃ (scope)\n"


def test_check_fail_and_ok_lines_are_escaped(capsys, monkeypatch):
    monkeypatch.setattr(vibe_cli, "check_run_dir", lambda path: [EVIL])
    assert vibe_cli.vibe_command(_args("check", dir="/tmp/x")) == 1
    out = capsys.readouterr().out
    _assert_inert(out)
    assert out.count("\n") == 1 and out.startswith("FAIL: Which DB?\\x1b[2J")
    monkeypatch.setattr(vibe_cli, "check_run_dir", lambda path: [])
    assert vibe_cli.vibe_command(_args("check", dir="/tmp/\x1b[2Jrun")) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "OK: /tmp/\\x1b[2Jrun:" in out


def test_status_state_file_fields_are_escaped(capsys, monkeypatch):
    status = {"plan_dir": "/tmp/\x1b[2Jplan", "status": "run\u202ening",
              "branch": "feat\x07x\nvibe build passed",
              "tasks": {"t\x1b[31m1": {"status": "fail\x00ed",
                                        "attempts": "1\nforged",
                                        "error": EVIL}}}
    monkeypatch.setattr(vibe_cli, "build_status", lambda path: status)
    assert vibe_cli.vibe_command(_args("status", dir="/tmp/x", json=False)) == 0
    out = capsys.readouterr().out
    _assert_inert(out)
    assert out.count("\n") == 2
    assert "\\x1b[2Jplan" in out and "branch=feat\\x07x\\nvibe build passed" in out


def test_build_report_fields_are_escaped(capsys, monkeypatch):
    import megacook.selfbuild.worker as worker_module
    monkeypatch.setattr(worker_module, "CommandWorker",
                        lambda *a, **k: object())
    report = {"status": "passed\x1b[2J", "branch": "b\u202eranch",
              "integration_commit": "abc\x07def0123456789",
              "tasks": {"t1": {"status": "done", "attempts": 1,
                               "error": EVIL}},
              "acceptance": {"AC\x1b[31m1": {"ok": True}}}
    monkeypatch.setattr(vibe_cli, "build_plan", lambda *a, **k: report)
    rc = vibe_cli.vibe_command(_args(
        "build", dir="/tmp/\x07run", repo="/tmp/repo", branch=None,
        max_parallel=None, retries=None, work_root=None, test_timeout=None,
        kill_switch_path="/tmp/ks", worker_cmd="true", timeout=1, model=None,
        config=None, json=False))
    assert rc == 1  # status is not exactly "passed"; escaping must not alter it
    out = capsys.readouterr().out
    _assert_inert(out)
    assert "vibe build passed\\x1b[2J: branch b\\u202eranch" in out
    assert "report: /tmp/\\x07run/build-report.json" in out


def test_error_text_is_escaped(capsys, monkeypatch):
    def bad_load(path):
        raise ValueError(EVIL)
    monkeypatch.setattr(config_module, "load", bad_load)
    rc = vibe_cli.vibe_command(_args(
        "plan", request="app", out=None, run_id=None, config="x.toml"))
    assert rc == 2
    err = capsys.readouterr().err
    _assert_inert(err)
    assert err.count("\n") == 1
    assert err.startswith("megacook: cannot load config: Which DB?\\x1b[2J")

    monkeypatch.setattr(config_module, "load",
                        lambda path: {"server": {"port": 8787}})

    def boom(*a, **k):
        raise VibeError(EVIL)
    monkeypatch.setattr(vibe_cli, "plan_request", boom)
    rc = vibe_cli.vibe_command(_args(
        "plan", request="app", out=None, run_id=None, config=None))
    assert rc == 2
    err = capsys.readouterr().err
    _assert_inert(err)
    assert err.startswith("megacook vibe: Which DB?\\x1b[2J")
