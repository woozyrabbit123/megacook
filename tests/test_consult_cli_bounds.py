"""Numeric bounds at the jarvis-consult CLI edge (no browser, no network, no sends)."""
import json
import os
import threading

import pytest

from megacook.consult import MAX_PACK_CHARS, cli, ledger
from megacook.consult.errors import UsageError


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_CONSULT_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("JARVIS_CONSULT_LEDGER", str(tmp_path / "env-ledger.jsonl"))


def _parse(argv):
    return cli.build_parser().parse_args(argv)


@pytest.mark.parametrize("flag,value", [
    ("--max-chars", "999999999"), ("--max-chars", str(MAX_PACK_CHARS + 1)),
    ("--max-chars", "0"), ("--max-chars", "-1"),
    ("--answer-timeout", "inf"), ("--answer-timeout", "-inf"),
    ("--answer-timeout", "nan"), ("--answer-timeout", "0"),
    ("--answer-timeout", "-5"), ("--answer-timeout", "86400"),
    ("--poll", "-1"), ("--poll", "0"), ("--poll", "nan"),
    ("--poll", "inf"), ("--poll", "0.001"), ("--poll", "3600"),
    ("--rounds", "-2"), ("--rounds", "0"), ("--rounds", "100"),
])
def test_run_numeric_flags_are_bounded(flag, value, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _parse(["run", "--question", "why?", flag, value])
    assert excinfo.value.code == 2
    assert flag in capsys.readouterr().err


def test_run_defaults_and_sane_values_parse_unchanged():
    args = _parse(["run", "--question", "why?"])
    assert (args.max_chars, args.answer_timeout, args.poll, args.rounds) == \
        (MAX_PACK_CHARS, 150.0, 2.0, 1)
    args = _parse(["run", "--question", "why?", "--max-chars", "500",
                   "--answer-timeout", "9", "--poll", "0.5", "--rounds", "2"])
    assert (args.max_chars, args.answer_timeout, args.poll, args.rounds) == \
        (500, 9.0, 0.5, 2)
    args = _parse(["run", "--question", "why?", "--max-chars", str(MAX_PACK_CHARS)])
    assert args.max_chars == MAX_PACK_CHARS


@pytest.mark.parametrize("value", ["-1", "0"])
def test_check_max_chars_must_be_positive(value, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _parse(["check", "some.py", "--max-chars", value])
    assert excinfo.value.code == 2
    assert "--max-chars" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-3"])
def test_log_tail_n_must_be_positive(value, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _parse(["log", "tail", "-n", value])
    assert excinfo.value.code == 2
    assert "-n" in capsys.readouterr().err


def test_log_tail_returns_exactly_last_n(tmp_path, capsys):
    home = tmp_path / "home"
    home.mkdir()
    for cid in ("c1", "c2", "c3"):
        ledger.append_row({"id": cid, "question": f"q-{cid}", "result": "unresolved",
                           "surfaces": [{"name": "grok", "role": "propose"}]},
                          path=home / "jarvis-consult.jsonl")
    rc = cli.main(["--home", str(home), "log", "tail", "-n", "2"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()
             if line.strip()]
    assert rc == 0 and [r["id"] for r in lines] == ["c2", "c3"]


def test_read_text_rejects_oversized_file(tmp_path):
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * 2_000_000)
    with pytest.raises(UsageError, match="too large"):
        cli._read_text(str(big), label="question file")


def test_read_text_rejects_non_utf8_and_directory(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(UsageError, match="not valid UTF-8"):
        cli._read_text(str(bad), label="question file")
    with pytest.raises(UsageError):
        cli._read_text(str(tmp_path), label="question file")


def test_read_text_rejects_fifo_without_blocking(tmp_path):
    fifo = tmp_path / "q.fifo"
    os.mkfifo(fifo)
    outcome = {}

    def read():
        try:
            outcome["text"] = cli._read_text(str(fifo), label="question file")
        except BaseException as exc:  # noqa: BLE001 - asserted below
            outcome["error"] = exc

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "_read_text blocked on a FIFO"
    assert isinstance(outcome.get("error"), UsageError)


def test_read_text_normal_file_unchanged(tmp_path):
    path = tmp_path / "q.txt"
    path.write_text("héllo\n", encoding="utf-8")
    assert cli._read_text(str(path), label="question file") == "héllo\n"


@pytest.mark.parametrize("payload", [b"\xff\xfe not utf-8", b"x" * 2_000_000])
def test_bad_question_file_is_usage_error_and_sends_nothing(
        tmp_path, capsys, monkeypatch, payload):
    calls = []
    monkeypatch.setattr(cli, "run_consult",
                        lambda **kw: calls.append(kw) or {})
    path = tmp_path / "q.txt"
    path.write_bytes(payload)
    rc = cli.main(["--home", str(tmp_path), "run", "--question-file", str(path),
                   "--dry-run"])
    assert rc == 2
    assert "question file" in capsys.readouterr().err
    assert calls == []
