"""Read view for crash records: list/show, newest first, fail-closed.

record_crash writes crash.log but nothing could read it back; an operator
in a crash loop had to cat private JSONL by hand. These tests pin the
reader: bounded tail scan, corrupt/partial lines skipped and counted
(never a crash, never silently presented as a record), planted
symlink/non-regular logs refused like the writer refuses them, and
terminal-escape payloads in fields neutralised in human output.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from megacook import crashlog
from megacook.crashlog import list_crashes, record_crash, show_crash


def _state_dir(cfg) -> Path:
    return Path(cfg["server"]["state_dir"])


def _record(cfg, unit, when, **kw):
    kw.setdefault("result", "exit-code")
    kw.setdefault("exit_code", "exited")
    kw.setdefault("exit_status", "1")
    kw.setdefault("log_lines", [f"{unit} died"])
    return record_crash(cfg, unit, clock=lambda: when, **kw)


def _plant(cfg, text: str) -> Path:
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "crash.log"
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def _valid(unit="u.service", **over):
    record = {
        "timestamp": "2027-01-01T00:00:00Z",
        "unit": unit,
        "result": "exit-code",
        "exit_code": "exited",
        "exit_status": "1",
        "log_lines": ["boom"],
    }
    record.update(over)
    return record


# --- empty / missing -------------------------------------------------------

def test_missing_log_lists_empty_and_shows_none(cfg):
    assert list_crashes(cfg) == []
    assert show_crash(cfg) is None
    assert show_crash(cfg, 3) is None


def test_cli_list_empty_human_and_json(cfg, capsys):
    state = str(_state_dir(cfg))
    assert crashlog.main(["list", "--state-dir", state]) == 0
    assert "no crash records" in capsys.readouterr().out
    assert crashlog.main(["list", "--json", "--state-dir", state]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"crashes": [], "corrupt_skipped": 0}


def test_cli_show_empty_exits_1(cfg, capsys):
    assert crashlog.main(["show", "--state-dir", str(_state_dir(cfg))]) == 1
    assert "no crash" in capsys.readouterr().err


# --- ordering, limit, show -------------------------------------------------

def test_newest_first_limit_and_show(cfg):
    _record(cfg, "a.service", 1_700_000_000.0)
    _record(cfg, "b.service", 1_700_000_100.0)
    _record(cfg, "c.service", 1_700_000_200.0)

    records = list_crashes(cfg)
    assert [r["unit"] for r in records] == ["c.service", "b.service", "a.service"]
    assert records[0]["log_lines"] == ["c.service died"]

    assert [r["unit"] for r in list_crashes(cfg, limit=2)] == ["c.service", "b.service"]
    assert show_crash(cfg)["unit"] == "c.service"
    assert show_crash(cfg, 1)["unit"] == "b.service"
    assert show_crash(cfg, 9) is None


def test_limit_and_index_validation(cfg):
    _record(cfg, "a.service", 1_700_000_000.0)
    for bad in (0, -1, True, "2", 1.5, None):
        with pytest.raises(ValueError):
            list_crashes(cfg, limit=bad)
    for bad in (-1, True, "0", 1.5, crashlog.MAX_LIST_LIMIT):
        with pytest.raises(ValueError):
            show_crash(cfg, bad)
    # Over-large limit clamps to the bound instead of scanning unbounded.
    assert len(list_crashes(cfg, limit=10**9)) == 1


def test_cli_list_and_show_human_and_json(cfg, capsys):
    _record(cfg, "a.service", 1_700_000_000.0)
    _record(cfg, "b.service", 1_700_000_100.0, log_lines=["line one", "line two"])
    state = str(_state_dir(cfg))

    assert crashlog.main(["list", "--limit", "1", "--state-dir", state]) == 0
    out = capsys.readouterr().out
    assert "b.service" in out and "a.service" not in out

    assert crashlog.main(["list", "--json", "--state-dir", state]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [r["unit"] for r in payload["crashes"]] == ["b.service", "a.service"]
    assert payload["corrupt_skipped"] == 0

    assert crashlog.main(["show", "--state-dir", state]) == 0
    out = capsys.readouterr().out
    assert "b.service" in out and "line one" in out and "line two" in out

    assert crashlog.main(["show", "1", "--json", "--state-dir", state]) == 0
    assert json.loads(capsys.readouterr().out)["unit"] == "a.service"


def test_cli_rejects_bad_limit(cfg):
    with pytest.raises(SystemExit) as exc:
        crashlog.main(["list", "--limit", "0", "--state-dir", str(_state_dir(cfg))])
    assert exc.value.code == 2


def test_module_entry_point(cfg):
    _record(cfg, "a.service", 1_700_000_000.0)
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.crashlog", "list", "--json",
         "--state-dir", str(_state_dir(cfg))],
        capture_output=True, text=True, timeout=30,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert [r["unit"] for r in payload["crashes"]] == ["a.service"]


# --- corrupt / partial / foreign records: skip + count, never crash --------

def test_corrupt_lines_skipped_and_counted(cfg, capsys):
    lines = [
        json.dumps(_valid("old.service")),
        "",                                        # blank: ignored, not corrupt
        "not json at all",
        '{"unit": "partial.service", "timestamp":',  # torn append
        json.dumps(["a", "list"]),                 # not an object
        json.dumps({"unit": "missing-fields.service"}),
        json.dumps(_valid("bad-type.service", exit_status=1)),
        json.dumps(_valid("bad-lines.service", log_lines="boom")),
        json.dumps(_valid("bad-line-item.service", log_lines=[42])),
        json.dumps(_valid("new.service")),
    ]
    _plant(cfg, "\n".join(lines) + "\n")

    assert [r["unit"] for r in list_crashes(cfg)] == ["new.service", "old.service"]
    assert show_crash(cfg)["unit"] == "new.service"

    assert crashlog.main(["list", "--json", "--state-dir", str(_state_dir(cfg))]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["corrupt_skipped"] == 7

    assert crashlog.main(["list", "--state-dir", str(_state_dir(cfg))]) == 0
    captured = capsys.readouterr()
    assert "7 corrupt" in captured.err
    assert "partial.service" not in captured.out


def test_partial_tail_without_newline(cfg):
    # Torn after the closing brace: a complete record, accepted.
    _plant(cfg, json.dumps(_valid("a.service")) + "\n" + json.dumps(_valid("b.service")))
    assert [r["unit"] for r in list_crashes(cfg)] == ["b.service", "a.service"]
    # Torn mid-record at EOF: skipped, older record still readable.
    _plant(cfg, json.dumps(_valid("a.service")) + "\n" + '{"unit": "b.ser')
    assert [r["unit"] for r in list_crashes(cfg)] == ["a.service"]


def test_invalid_utf8_line_skipped(cfg):
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "crash.log"
    path.write_bytes(
        json.dumps(_valid("a.service")).encode() + b"\n\xff\xfe garbage\n"
        + json.dumps(_valid("b.service")).encode() + b"\n"
    )
    os.chmod(path, 0o600)
    assert [r["unit"] for r in list_crashes(cfg)] == ["b.service", "a.service"]


def test_foreign_record_bounded_and_extra_keys_dropped(cfg):
    planted = _valid(
        "x.service",
        result="r" * 5000,
        log_lines=["y" * 5000] * 100,
        secret_extra={"nested": "z" * 5000},
    )
    _plant(cfg, json.dumps(planted) + "\n")
    (record,) = list_crashes(cfg)
    assert set(record) == {
        "timestamp", "unit", "result", "exit_code", "exit_status", "log_lines",
    }
    assert len(record["result"]) <= crashlog.MAX_FIELD_CHARS
    assert len(record["log_lines"]) <= crashlog.MAX_LOG_LINES
    assert all(len(line) <= crashlog.MAX_LINE_CHARS for line in record["log_lines"])


def test_oversized_file_reads_only_tail(cfg):
    old = json.dumps(_valid("ancient.service")) + "\n"
    padding = ("garbage line\n" * 200_000)  # ~2.6 MiB, over the 1 MiB cap
    new = json.dumps(_valid("recent.service")) + "\n"
    path = _plant(cfg, old + padding + new)
    assert path.stat().st_size > crashlog.MAX_CRASH_LOG_BYTES
    assert [r["unit"] for r in list_crashes(cfg)] == ["recent.service"]


def test_single_huge_line_is_corrupt_not_a_record(cfg, capsys):
    huge = json.dumps(_valid("huge.service", log_lines=["y" * 600_000]))
    _plant(cfg, json.dumps(_valid("a.service")) + "\n" + huge + "\n")
    assert [r["unit"] for r in list_crashes(cfg)] == ["a.service"]
    assert crashlog.main(["list", "--json", "--state-dir", str(_state_dir(cfg))]) == 0
    assert json.loads(capsys.readouterr().out)["corrupt_skipped"] == 1


# --- planted log: fail closed like the writer ------------------------------

def test_symlinked_log_refused(cfg, tmp_path, capsys):
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "victim.log"
    target.write_text(json.dumps(_valid("victim.service")) + "\n")
    (directory / "crash.log").symlink_to(target)

    with pytest.raises(OSError):
        list_crashes(cfg)
    assert crashlog.main(["list", "--state-dir", str(directory)]) == 2
    assert "victim.service" not in capsys.readouterr().out


def test_directory_at_log_path_refused(cfg):
    directory = _state_dir(cfg)
    (directory / "crash.log").mkdir(parents=True)
    with pytest.raises(OSError):
        list_crashes(cfg)


# --- terminal safety --------------------------------------------------------

def test_control_chars_neutralised_in_human_output(cfg, capsys):
    _plant(cfg, json.dumps(_valid(
        "evil\x1b[31m.service", result="x\x1b]8;;http://bad\x07link",
        log_lines=["\x1b[2Jcleared"],
    )) + "\n")
    state = str(_state_dir(cfg))
    assert crashlog.main(["list", "--state-dir", state]) == 0
    assert "\x1b" not in capsys.readouterr().out
    assert crashlog.main(["show", "--state-dir", state]) == 0
    assert "\x1b" not in capsys.readouterr().out
    # JSON mode stays machine-readable and round-trips.
    assert crashlog.main(["list", "--json", "--state-dir", state]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["crashes"][0]["unit"].startswith("evil")


def test_fifo_at_log_path_refused_without_blocking(cfg):
    directory = _state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    os.mkfifo(directory / "crash.log")
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.crashlog", "list",
         "--state-dir", str(directory)],
        capture_output=True, text=True, timeout=10,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 2
    assert "not a private regular file" in proc.stderr


def test_lone_surrogate_field_does_not_crash_human_output(cfg, capsys):
    _plant(cfg, '{"timestamp": "t", "unit": "bad\\ud800unit", "result": "r",'
                ' "exit_code": "e", "exit_status": "1", "log_lines": []}\n')
    assert crashlog.main(["show", "--state-dir", str(_state_dir(cfg))]) == 0
    assert "bad?unit" in capsys.readouterr().out


def test_show_warns_about_skipped_corrupt_newest(cfg, capsys):
    _plant(cfg, json.dumps(_valid("a.service")) + "\n" + '{"unit": "torn')
    assert crashlog.main(["show", "--state-dir", str(_state_dir(cfg))]) == 0
    captured = capsys.readouterr()
    assert "a.service" in captured.out
    assert "1 corrupt" in captured.err
