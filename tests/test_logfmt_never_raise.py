"""SafeLogFormatter must never raise, whatever a record carries.

The formatter's contract (megacook/logfmt.py) is that a hostile value
degrades to a placeholder instead of crashing the handler, which would
dump an unbounded ``handleError`` traceback to stderr.  The message path
honoured that, but the other record fields did not: a hostile
``levelname``/``stack_info`` ``__str__``, a non-tuple ``exc_info``, a
str subclass with a hostile ``__iter__`` returned from ``__str__``, or a
timestamp rendering containing controls all escaped or forged lines.
Astral-plane control/format characters were also escaped as the
ambiguous ``\\ue0001`` instead of ``\\U000e0001``.
"""
from __future__ import annotations

import logging

import pytest

from megacook.logfmt import SafeLogFormatter


def _record(msg="hi", **fields):
    record = logging.LogRecord(
        "megacook", logging.WARNING, __file__, 1, msg, (), None)
    for key, value in fields.items():
        setattr(record, key, value)
    return record


def _format(record):
    return SafeLogFormatter().format(record)


class _HostileStr:
    def __str__(self):
        raise RuntimeError("boom\n2027-01-01 INFO forged\x1b[2J")


class _HostileIterStr(str):
    def __iter__(self):
        raise RuntimeError("iter boom\nforged")


class _ReturnsHostileIter:
    def __str__(self):
        return _HostileIterStr("sneaky\nforged")


def test_hostile_levelname_degrades_to_placeholder():
    out = _format(_record(levelname=_HostileStr()))
    assert "\n" not in out and "\x1b" not in out
    assert "forged" not in out
    assert "RuntimeError" in out
    assert out.endswith(" hi")


def test_levelname_returning_hostile_str_subclass():
    out = _format(_record(levelname=_ReturnsHostileIter()))
    assert "\n" not in out
    assert out.endswith(" hi")


def test_huge_levelname_is_bounded():
    out = _format(_record(levelname="W" * 100_000))
    assert len(out) <= 128
    assert out.endswith(" hi")


def test_hostile_stack_info_degrades_to_placeholder():
    out = _format(_record(stack_info=_HostileStr()))
    assert "\x1b" not in out
    assert "forged" not in out
    assert "RuntimeError" in out
    assert out.split("\n")[0].endswith(" WARNING hi")
    assert all(line.startswith("  ") for line in out.split("\n")[1:] if line)


def test_stack_info_returning_hostile_str_subclass():
    out = _format(_record(stack_info=_ReturnsHostileIter()))
    assert out.split("\n")[0].endswith(" WARNING hi")
    assert all(line.startswith("  ") for line in out.split("\n")[1:] if line)


@pytest.mark.parametrize("exc_info", [
    123,
    "abc",
    (ValueError,),
    (ValueError, ValueError("x")),
    [ValueError, ValueError("x"), None, "extra"],
    {"type": ValueError},
])
def test_malformed_exc_info_never_raises(exc_info):
    out = _format(_record(exc_info=exc_info))
    assert out.split("\n")[0].endswith(" WARNING hi")
    assert "\x1b" not in out
    assert all(line.startswith("  ") for line in out.split("\n")[1:] if line)


def test_well_formed_exc_info_still_rendered():
    try:
        raise ValueError("real failure")
    except ValueError:
        import sys
        out = _format(_record(exc_info=sys.exc_info()))
    assert "ValueError: real failure" in out


def test_timestamp_with_controls_is_escaped_and_bounded():
    formatter = SafeLogFormatter()
    formatter.formatTime = lambda record, datefmt=None: (
        "2027\n2027-01-01 INFO forged\x1b[2J" + "x" * 10_000)
    out = formatter.format(_record())
    assert "\n" not in out and "\x1b" not in out
    assert "\\n" in out and "\\x1b" in out
    assert len(out) <= 256


def test_timestamp_returning_hostile_str_subclass():
    formatter = SafeLogFormatter()
    formatter.formatTime = lambda record, datefmt=None: _HostileIterStr("t")
    out = formatter.format(_record())
    assert out.endswith(" WARNING hi")


def test_timestamp_raising_degrades():
    formatter = SafeLogFormatter()

    def boom(record, datefmt=None):
        raise RuntimeError("clock\nforged")

    formatter.formatTime = boom
    out = formatter.format(_record())
    assert "\n" not in out and "forged" not in out
    assert out.endswith(" WARNING hi")


def test_message_returning_hostile_str_subclass():
    record = _record(msg=_ReturnsHostileIter())
    out = _format(record)
    assert "\n" not in out
    assert "WARNING" in out


def test_astral_format_characters_use_capital_u_escape():
    out = _format(_record(msg="tag\U000e0041 end\U000e0001"))
    assert "tag\\U000e0041 end\\U000e0001" in out
    assert "\\ue0041" not in out


def test_invisible_fillers_are_escaped():
    out = _format(_record(msg="a\u034fb\u115fc\u1160d\u2800e\uffa0f\ufffcg"))
    assert "\u034f" not in out and "\u115f" not in out
    assert "\u1160" not in out and "\u2800" not in out
    assert "\uffa0" not in out and "\ufffc" not in out
    assert "\\u034f" in out and "\\u115f" in out and "\\ufffc" in out


def test_missing_record_fields_never_raise():
    record = _record()
    del record.levelname
    del record.exc_info
    del record.stack_info
    out = _format(record)
    assert isinstance(out, str) and out
    assert "\n" not in out and "\x1b" not in out


def test_ordinary_record_unchanged():
    out = _format(_record(msg="peer caf\u00e9 \u2603 down"))
    assert out.endswith(" WARNING peer caf\u00e9 \u2603 down")
    assert "\n" not in out


class _HostileBool:
    def __bool__(self):
        raise RuntimeError("bool boom\nforged")


def test_hostile_bool_stack_and_exc_info_never_raise():
    out = _format(_record(stack_info=_HostileBool()))
    assert out.split("\n")[0].endswith(" WARNING hi")
    assert "forged" not in out
    out = _format(_record(exc_info=_HostileBool()))
    assert out.split("\n")[0].endswith(" WARNING hi")
    assert "forged" not in out


def test_none_level_and_timestamp_degrade():
    out = _format(_record(levelname=None))
    assert " None " not in out
    assert out.endswith(" hi")
    formatter = SafeLogFormatter()
    formatter.formatTime = lambda record, datefmt=None: None
    out = formatter.format(_record())
    assert out.startswith("unknown-time WARNING hi")
