"""Central log formatter: untrusted values must not forge log lines.

Every service logs through the one ``basicConfig`` in ``megacook.cli`` and
several logged values are model/client/queue-file controlled (send-tool
names, session scope, job ids, exception text).  The formatter installed
there must escape control characters, bound each record, keep tracebacks
readable but unable to forge a column-0 record, and never raise.
"""
from __future__ import annotations

import logging

import pytest

from megacook import cli


def _formatter():
    return cli.SafeLogFormatter()


def _record(msg, args=(), level=logging.WARNING, exc_info=None):
    return logging.LogRecord(
        "megacook", level, __file__, 1, msg, args, exc_info)


def _render(msg, args=(), **kwargs):
    return _formatter().format(_record(msg, args, **kwargs))


def test_ordinary_message_renders_unchanged():
    out = _render("megacook listening on http://127.0.0.1:%d/v1", (8765,),
                  level=logging.INFO)
    # Same shape as the old "%(asctime)s %(levelname)s %(message)s".
    assert out.endswith(
        " INFO megacook listening on http://127.0.0.1:8765/v1")
    assert "\n" not in out


def test_unicode_text_is_preserved():
    out = _render("peer caf\u00e9 \u2603 down")
    assert out.endswith(" WARNING peer caf\u00e9 \u2603 down")


@pytest.mark.parametrize("payload,escaped", [
    ("evil\n2027-01-01 INFO forged", "evil\\n2027-01-01 INFO forged"),
    ("evil\r2027-01-01 INFO forged", "evil\\r2027-01-01 INFO forged"),
    ("evil\r\nforged", "evil\\r\\nforged"),
    ("tab\there", "tab\\there"),
    ("esc\x1b[2J\x1b[H", "esc\\x1b[2J\\x1b[H"),
    ("bell\x07 null\x00 del\x7f", "bell\\x07 null\\x00 del\\x7f"),
    ("c1\x85\x9b", "c1\\x85\\x9b"),
    ("bidi\u202e\u2066x\u2069", "bidi\\u202e\\u2066x\\u2069"),
    ("sep\u2028\u2029", "sep\\u2028\\u2029"),
    ("lone\ud800surrogate\udfff", "lone\\ud800surrogate\\udfff"),
])
def test_control_characters_are_escaped_on_one_line(payload, escaped):
    out = _render("send-tool refused (%s): reason", (payload,))
    assert "\n" not in out and "\r" not in out and "\x1b" not in out
    assert out.endswith(f" WARNING send-tool refused ({escaped}): reason")
    out.encode("utf-8")  # lone surrogates must not survive to the handler


def test_huge_message_is_capped_with_marker():
    out = _render("job %s: %s", ("j1", "x" * 100_000))
    assert len(out) <= cli.SafeLogFormatter.MAX_MESSAGE_CHARS + 64
    assert "[truncated" in out
    assert "x" * 1000 in out  # the head is kept for diagnosis


def test_message_at_cap_is_not_truncated():
    cap = cli.SafeLogFormatter.MAX_MESSAGE_CHARS
    # asctime + level prefix is outside the message cap.
    out = _render("y" * cap)
    assert out.endswith("y" * cap)
    assert "[truncated" not in out


def test_escaping_cannot_expand_past_the_cap():
    # Each ESC escapes to 4 chars; the cap applies to the rendered output.
    out = _render("\x1b" * 100_000)
    assert len(out) <= cli.SafeLogFormatter.MAX_MESSAGE_CHARS + 64
    assert "\x1b" not in out


def test_traceback_kept_but_cannot_forge_a_record():
    try:
        raise ValueError(
            "bad\n2027-01-01 00:00:00 INFO forged\x1b[2J")
    except ValueError:
        import sys
        out = _render("job failed", exc_info=sys.exc_info())
    lines = out.split("\n")
    assert lines[0].endswith(" WARNING job failed")
    assert any("Traceback (most recent call last):" in line
               for line in lines)
    assert any("ValueError: bad" in line for line in lines)
    # No continuation line may start at column 0 looking like a new record,
    # and no live escape may survive.
    assert all(line.startswith("  ") for line in lines[1:] if line)
    assert "\x1b" not in out
    assert not any(line.startswith("2027-01-01") for line in lines[1:])


def test_huge_exception_text_is_bounded_and_tail_kept():
    try:
        raise RuntimeError("z" * 100_000 + " TAIL-MARKER")
    except RuntimeError:
        import sys
        out = _render("worker crashed", exc_info=sys.exc_info())
    assert len(out) <= (cli.SafeLogFormatter.MAX_MESSAGE_CHARS
                        + cli.SafeLogFormatter.MAX_EXC_CHARS + 128)
    assert "[truncated" in out
    assert "TAIL-MARKER" in out  # exception line is at the tail; keep it


def test_hostile_argument_str_does_not_raise():
    class Hostile:
        def __str__(self):
            raise RuntimeError("nope\nforged")

    out = _render("value %s", (Hostile(),))
    assert "\n" not in out
    assert "RuntimeError" in out
    assert "forged" not in out


def test_bad_format_args_do_not_raise():
    out = _render("value %s %s", ("only-one",))
    assert "\n" not in out
    assert "TypeError" in out


def test_non_string_message_and_args_render():
    out = _render(12345)
    assert out.endswith(" WARNING 12345")
    out = _render("count %s", (None,))
    assert out.endswith(" WARNING count None")


def test_bad_record_timestamp_does_not_raise():
    record = _record("still logged")
    record.created = float("nan")
    record.msecs = float("nan")
    out = _formatter().format(record)
    assert out.endswith(" WARNING still logged")
    assert "\n" not in out


def test_cli_installs_the_safe_formatter():
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        root.handlers = []
        cli._configure_logging()
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter,
                          cli.SafeLogFormatter)
        assert root.level == logging.INFO
    finally:
        root.handlers, root.level = saved_handlers, saved_level
