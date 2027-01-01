"""Journal capture bounds for crashlog (#364).

``_journal_lines`` used ``capture_output=True, text=True``: invalid UTF-8
from a unit that printed binary raised ``UnicodeDecodeError`` out of
``record_crash`` (masking the crash being recorded), and stdout+stderr were
buffered without any byte bound before the record-level caps ever ran, so
30 megabyte-long journal lines were held whole in memory in the failure
path. Capture must decode with replacement and stream with per-line,
total-byte and wall-time bounds.
"""
from __future__ import annotations

import json
import os
import stat
import textwrap
from pathlib import Path

from megacook import crashlog
from megacook.crashlog import record_crash


def _fake_journalctl(tmp_path, monkeypatch, body: str) -> Path:
    """Install a fake ``journalctl`` first on PATH running ``body``."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    script = bindir / "journalctl"
    script.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return script


def test_non_utf8_journal_output_does_not_crash_recorder(cfg, tmp_path, monkeypatch):
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys
        sys.stdout.buffer.write(b"ok line\\nbad \\xff\\xfe bytes\\nlast\\n")
        sys.stdout.buffer.flush()
        """)
    lines = crashlog._journal_lines("megacook-router.service")
    assert lines[0] == "ok line"
    assert lines[-1] == "last"
    assert "bad" in lines[1] and "bytes" in lines[1]
    assert "\ufffd" in lines[1]  # replacement char, not a raised decode error

    # End to end: record_crash with log_lines=None fetches from the journal
    # and must still write a parseable, private record.
    path = record_crash(cfg, "megacook-router.service", result="exit-code",
                        exit_code="exited", exit_status="1",
                        clock=lambda: 1_700_000_000.0)
    record = json.loads(path.read_text().splitlines()[-1])
    assert record["log_lines"][0] == "ok line"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_huge_journal_line_is_capped_and_later_lines_survive(tmp_path, monkeypatch):
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys
        sys.stdout.buffer.write(b"x" * (2 * 1024 * 1024) + b"\\nafter the flood\\n")
        sys.stdout.buffer.flush()
        """)
    lines = crashlog._journal_lines("megacook-router.service")
    assert len(lines) == 2
    assert len(lines[0]) <= crashlog.MAX_LINE_CHARS
    assert "truncated" in lines[0]
    assert lines[1] == "after the flood"


def test_total_capture_is_bounded_and_child_reaped(tmp_path, monkeypatch):
    # Far more output than the capture budget: capture must stop at the
    # documented total-byte bound instead of buffering it all, so the
    # final line (past the budget) is never reached, yet the bounded
    # lines already gathered are kept.
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys
        line = b"y" * 1023 + b"\\n"
        for _ in range(16 * 1024):
            sys.stdout.buffer.write(line)
        sys.stdout.buffer.write(b"final line past the budget\\n")
        sys.stdout.buffer.flush()
        """)
    lines = crashlog._journal_lines("megacook-router.service")
    assert lines
    assert len(lines) <= crashlog.MAX_LOG_LINES
    assert all(len(line) <= crashlog.MAX_LINE_CHARS for line in lines)
    assert "final line past the budget" not in lines


def test_hanging_journalctl_times_out_with_lines_gathered(tmp_path, monkeypatch):
    monkeypatch.setattr(crashlog, "_JOURNAL_TIMEOUT_SECONDS", 0.5, raising=False)
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys, time
        sys.stdout.buffer.write(b"before hang\\n")
        sys.stdout.buffer.flush()
        time.sleep(30)
        """)
    assert crashlog._journal_lines("megacook-router.service") == ["before hang"]


def test_journalctl_failure_and_missing_binary_return_empty(tmp_path, monkeypatch):
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys
        sys.stdout.buffer.write(b"partial\\n")
        sys.stdout.buffer.flush()
        sys.exit(3)
        """)
    assert crashlog._journal_lines("megacook-router.service") == []

    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    assert crashlog._journal_lines("megacook-router.service") == []


def test_many_lines_keep_newest_within_limit(tmp_path, monkeypatch):
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys
        for i in range(500):
            sys.stdout.buffer.write(f"line {i}\\n".encode())
        sys.stdout.buffer.flush()
        """)
    lines = crashlog._journal_lines("megacook-router.service", limit=5)
    assert lines == [f"line {i}" for i in range(495, 500)]


def test_huge_stderr_is_not_buffered_into_result(tmp_path, monkeypatch):
    _fake_journalctl(tmp_path, monkeypatch, """
        import sys
        sys.stderr.buffer.write(b"e" * (4 * 1024 * 1024))
        sys.stderr.buffer.flush()
        sys.stdout.buffer.write(b"real line\\n")
        sys.stdout.buffer.flush()
        """)
    assert crashlog._journal_lines("megacook-router.service") == ["real line"]
