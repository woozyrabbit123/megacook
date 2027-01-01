"""Crash records carry journal lines, so they must be private from creation.

Regression tests: record_crash used to append/write through whatever was
already at crash.log / crash-latest.json (following symlinks and writing
into pre-existing world-readable files, chmodding only afterwards), and
crash-latest.json was rewritten in place, so a crash mid-write left it
corrupt.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from megacook.crashlog import record_crash


def _record(cfg):
    return record_crash(
        cfg, "megacook-router.service",
        result="exit-code", exit_code="exited", exit_status="1",
        log_lines=["router failed to bind"],
        clock=lambda: 1_700_000_000.0,
    )


def _state_dir(cfg) -> Path:
    return Path(cfg["server"]["state_dir"])


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_record_crash_creates_private_files(cfg):
    path = _record(cfg)
    assert _mode(path) == 0o600
    latest = _state_dir(cfg) / "crash-latest.json"
    assert _mode(latest) == 0o600
    assert json.loads(latest.read_text())["unit"] == "megacook-router.service"


def test_record_crash_tightens_preexisting_permissive_files(cfg):
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "crash.log"
    log.write_text("earlier record\n")
    os.chmod(log, 0o644)
    latest = directory / "crash-latest.json"
    latest.write_text("{}\n")
    os.chmod(latest, 0o644)

    _record(cfg)

    assert _mode(log) == 0o600
    assert log.read_text().startswith("earlier record\n")
    assert "megacook-router.service" in log.read_text()
    assert _mode(latest) == 0o600
    assert json.loads(latest.read_text())["exit_status"] == "1"


def test_record_crash_refuses_symlinked_crash_log(cfg, tmp_path):
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "victim.log"
    target.write_text("do not touch\n")
    os.chmod(target, 0o644)
    (directory / "crash.log").symlink_to(target)

    with pytest.raises(OSError):
        _record(cfg)

    assert target.read_text() == "do not touch\n"
    assert _mode(target) == 0o644


def test_record_crash_replaces_symlinked_latest_without_following_it(cfg, tmp_path):
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "victim.json"
    target.write_text("do not touch\n")
    latest = directory / "crash-latest.json"
    latest.symlink_to(target)

    _record(cfg)

    assert target.read_text() == "do not touch\n"
    assert not latest.is_symlink()
    assert _mode(latest) == 0o600
    assert json.loads(latest.read_text())["unit"] == "megacook-router.service"
