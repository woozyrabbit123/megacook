"""Crash log growth/record bounds (#275).

A unit in a crash loop is exactly when crashlog matters, and exactly when
an unbounded append-only crash.log fills the disk. Records, fields and
the file itself are bounded; malformed clock/journal inputs fail cleanly
instead of masking the crash being recorded.
"""
from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path

import pytest

from megacook import crashlog
from megacook.crashlog import record_crash


def _state(cfg) -> Path:
    return Path(cfg["server"]["state_dir"])


def _record(cfg, **kw):
    kw.setdefault("result", "exit-code")
    kw.setdefault("exit_code", "exited")
    kw.setdefault("exit_status", "1")
    kw.setdefault("log_lines", ["boom"])
    kw.setdefault("clock", lambda: 1_700_000_000.0)
    return record_crash(cfg, "megacook-router.service", **kw)


def _lines(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_log_stays_within_cap_and_keeps_newest_record(cfg):
    directory = _state(cfg)
    directory.mkdir(parents=True)
    log = directory / "crash.log"
    old = json.dumps({"unit": "old.service", "pad": "x" * 500}) + "\n"
    repeats = crashlog.MAX_CRASH_LOG_BYTES // len(old) + 10
    log.write_text(old * repeats)
    assert log.stat().st_size > crashlog.MAX_CRASH_LOG_BYTES

    path = _record(cfg)

    assert path.stat().st_size <= crashlog.MAX_CRASH_LOG_BYTES
    records = _lines(path)
    assert records[-1]["unit"] == "megacook-router.service"
    assert records[-1]["log_lines"] == ["boom"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_repeated_crashes_never_exceed_cap(cfg):
    for i in range(50):
        path = _record(cfg, log_lines=[f"crash {i} " + "y" * 5000])
        assert path.stat().st_size <= crashlog.MAX_CRASH_LOG_BYTES
    records = _lines(path)
    assert "crash 49" in records[-1]["log_lines"][0]


def test_huge_many_and_nonstring_log_lines_are_bounded(cfg):
    path = _record(cfg, log_lines=[b"bytes line", {"k": "v"}, 42, None]
                   + ["z" * 100_000] + [f"line {i}" for i in range(500)])
    record = _lines(path)[-1]
    assert len(record["log_lines"]) <= crashlog.MAX_LOG_LINES
    assert all(isinstance(line, str) for line in record["log_lines"])
    assert all(len(line) <= crashlog.MAX_LINE_CHARS for line in record["log_lines"])
    assert any("truncated" in line for line in record["log_lines"])
    assert record["log_lines"][-1] == "line 499"
    latest = json.loads((_state(cfg) / "crash-latest.json").read_text())
    assert latest == record


def test_log_lines_scalar_and_string_forms_do_not_crash(cfg):
    assert _lines(_record(cfg, log_lines="single line"))[-1]["log_lines"] == ["single line"]
    assert _lines(_record(cfg, log_lines=123))[-1]["log_lines"] == ["123"]
    # log_lines=None keeps its existing meaning: fetch from the journal.


def test_oversized_fields_are_capped_with_marker(cfg):
    path = record_crash(
        cfg, "u" * 10_000, result="r" * 10_000, exit_code=7,
        exit_status={"code": 1}, log_lines=[], clock=lambda: 1_700_000_000.0)
    record = _lines(path)[-1]
    for field in ("unit", "result", "exit_code", "exit_status"):
        assert isinstance(record[field], str)
        assert len(record[field]) <= crashlog.MAX_FIELD_CHARS
    assert "truncated" in record["unit"]


@pytest.mark.parametrize("bad_clock", [
    lambda: math.nan, lambda: math.inf, lambda: -math.inf,
    lambda: 10**30, lambda: "now", lambda: True,
    lambda: (_ for _ in ()).throw(RuntimeError("clock broke")),
])
def test_bad_clock_falls_back_without_raising(cfg, bad_clock):
    path = _record(cfg, clock=bad_clock)
    record = _lines(path)[-1]
    # Fallback stamp is a real, parseable UTC timestamp, never raw garbage.
    assert record["timestamp"].endswith("Z")
    assert len(record["timestamp"]) == len("2023-11-14T22:13:20Z")


@pytest.mark.parametrize("bad_limit", [0, -1, True, 1.5, "30", math.nan, None])
def test_journal_lines_rejects_bad_limit(bad_limit):
    with pytest.raises(ValueError):
        crashlog._journal_lines("megacook-router.service", limit=bad_limit)


def test_journal_lines_bad_unit_returns_empty(monkeypatch):
    def explode(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("journalctl must not run for a bad unit")
    monkeypatch.setattr(crashlog.subprocess, "Popen", explode)
    assert crashlog._journal_lines("") == []
    assert crashlog._journal_lines(None) == []
    assert crashlog._journal_lines("bad\nunit") == []


def test_append_after_unterminated_line_stays_parseable(cfg):
    directory = _state(cfg)
    directory.mkdir(parents=True)
    (directory / "crash.log").write_text('{"unit": "old.service"}')  # no newline
    records = _lines(_record(cfg))
    assert records[0]["unit"] == "old.service"
    assert records[-1]["unit"] == "megacook-router.service"


def test_symlinked_log_still_refused_when_over_cap(cfg, tmp_path):
    directory = _state(cfg)
    directory.mkdir(parents=True)
    target = tmp_path / "victim.log"
    target.write_text("x" * (crashlog.MAX_CRASH_LOG_BYTES + 1))
    os.chmod(target, 0o644)
    (directory / "crash.log").symlink_to(target)
    with pytest.raises(OSError):
        _record(cfg)
    assert target.stat().st_size == crashlog.MAX_CRASH_LOG_BYTES + 1
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
