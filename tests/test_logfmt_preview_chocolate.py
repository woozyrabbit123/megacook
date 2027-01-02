"""Log format preview/explain: see SafeLogFormatter output without logging.

Operators had no way to check what an untrusted value would look like in
the journal -- whether it would be escaped, truncated, or forge a second
record -- short of emitting it through the real handler.  The preview
renders sample records through the same formatter, explains the
escaping/bounding applied, and writes nothing anywhere.
"""
from __future__ import annotations

import json
import logging
import math

import pytest

from megacook.logfmt import (
    SafeLogFormatter,
    explain_log_format,
    preview_log_format,
)


def _one(sample, **kwargs):
    preview = preview_log_format([sample], **kwargs)
    assert preview["sample_count"] == 1
    assert preview["omitted"] is False
    return preview["samples"][0]


def test_default_preview_shows_ordinary_escaped_huge_and_exception():
    preview = preview_log_format()
    assert preview["format"] == "%(asctime)s %(levelname)s %(message)s"
    assert preview["max_message_chars"] == SafeLogFormatter.MAX_MESSAGE_CHARS
    assert preview["max_exc_chars"] == SafeLogFormatter.MAX_EXC_CHARS
    assert preview["sample_count"] == len(preview["samples"]) >= 4
    rendered = [s["rendered"] for s in preview["samples"]]
    assert any(" INFO " in line for line in rendered)
    # The forged-record sample is escaped onto one physical line.
    forged = [s for s in preview["samples"] if "\\n" in s["rendered"]]
    assert forged and all("\x1b" not in s["rendered"] for s in forged)
    assert any(s["escaped"] for s in preview["samples"])
    assert any(s["truncated"] for s in preview["samples"])
    assert any("Traceback" in s["rendered"] for s in preview["samples"])
    for sample in preview["samples"]:
        assert sample["rendered_chars"] == len(sample["rendered"])
        assert sample["lines"] == sample["rendered"].count("\n") + 1
        assert sample["notes"]
    json.dumps(preview)  # structured preview is serialisable as-is


def test_explain_describes_format_caps_and_no_writes():
    text = explain_log_format(["peer down"])
    assert "%(asctime)s %(levelname)s %(message)s" in text
    assert str(SafeLogFormatter.MAX_MESSAGE_CHARS) in text
    assert str(SafeLogFormatter.MAX_EXC_CHARS) in text
    assert "nothing is written" in text
    assert "peer down" in text
    assert "\x1b" not in text


def test_plain_and_unicode_samples_render_unchanged():
    sample = _one({"message": "peer caf\u00e9 \u2603 down", "level": "INFO"})
    assert sample["rendered"].endswith(" INFO peer caf\u00e9 \u2603 down")
    assert sample["level"] == "INFO"
    assert sample["escaped"] is False
    assert sample["truncated"] is False
    assert sample["message_chars"] == len("peer caf\u00e9 \u2603 down")
    assert any("unchanged" in note for note in sample["notes"])


def test_single_sample_forms_are_not_iterated():
    # A bare string is one sample, not one sample per character; a bare
    # mapping is one sample, not one per key.
    assert preview_log_format("hello")["sample_count"] == 1
    assert preview_log_format({"message": "hello"})["sample_count"] == 1
    record = logging.LogRecord(
        "megacook", logging.WARNING, __file__, 1, "hello", (), None)
    assert preview_log_format(record)["sample_count"] == 1


@pytest.mark.parametrize("payload", [
    "evil\n2027-01-01 INFO forged",
    "evil\r\nforged\x1b[2J\x07\x00",
    "bidi\u202e\u2066x\u2069 sep\u2028\u2029",
    "lone\ud800surrogate\udfff",
    "invisible\u034f\u2800\ufffc",
])
def test_control_characters_escaped_and_explained(payload):
    sample = _one(payload)
    assert "\n" not in sample["rendered"]
    assert "\r" not in sample["rendered"]
    assert "\x1b" not in sample["rendered"]
    sample["rendered"].encode("utf-8")
    assert sample["escaped"] is True
    assert any("escaped" in note for note in sample["notes"])


def test_huge_message_bounded_and_explained():
    sample = _one("x" * 100_000)
    assert sample["truncated"] is True
    assert sample["message_chars"] == 100_000
    assert len(sample["rendered"]) <= (
        SafeLogFormatter.MAX_MESSAGE_CHARS + 64)
    assert "[truncated" in sample["rendered"]
    assert any("truncated" in note for note in sample["notes"])


def test_huge_escaping_cannot_expand_past_cap():
    sample = _one("\x1b" * 100_000)
    assert sample["escaped"] is True
    assert sample["truncated"] is True
    assert "\x1b" not in sample["rendered"]
    assert len(sample["rendered"]) <= (
        SafeLogFormatter.MAX_MESSAGE_CHARS + 64)


def test_literal_truncation_marker_is_not_reported_as_truncation():
    sample = _one("note ...[truncated] in the text itself")
    assert sample["truncated"] is False


@pytest.mark.parametrize("value,rendered", [
    (float("nan"), "nan"),
    (float("inf"), "inf"),
    (float("-inf"), "-inf"),
    (None, "None"),
    (12345, "12345"),
])
def test_non_string_samples_render(value, rendered):
    sample = _one(value)
    assert sample["rendered"].endswith(f" WARNING {rendered}")
    json.dumps(sample)


def test_args_and_nan_argument_render():
    sample = _one({"message": "ratio %s of %s",
                   "args": (float("nan"), 3), "level": logging.ERROR})
    assert sample["rendered"].endswith(" ERROR ratio nan of 3")
    assert sample["level"] == "ERROR"


@pytest.mark.parametrize("level", [
    float("nan"), float("inf"), None, True, 10 ** 100, "chatty\nforged\x1b",
    object(),
])
def test_hostile_levels_never_raise_or_forge(level):
    sample = _one({"message": "still previewed", "level": level})
    assert sample["rendered"].endswith(" still previewed")
    assert "\n" not in sample["rendered"]
    assert "\x1b" not in sample["rendered"]
    assert len(sample["level"]) <= 64
    json.dumps(sample)


def test_exception_sample_renders_indented_traceback():
    try:
        raise ValueError("bad\n2027-01-01 INFO forged\x1b[2J")
    except ValueError as exc:
        sample = _one(exc)
    lines = sample["rendered"].split("\n")
    assert " ERROR " in lines[0]
    assert any("Traceback (most recent call last):" in line
               for line in lines)
    assert any("ValueError: bad" in line for line in lines)
    assert all(line.startswith("  ") for line in lines[1:] if line)
    assert "\x1b" not in sample["rendered"]
    assert sample["escaped"] is True
    assert any("traceback" in note for note in sample["notes"])


def test_huge_exception_bounded_with_tail_kept():
    try:
        raise RuntimeError("z" * 100_000 + " TAIL-MARKER")
    except RuntimeError as exc:
        sample = _one({"message": "worker crashed", "exception": exc})
    assert sample["truncated"] is True
    assert "TAIL-MARKER" in sample["rendered"]
    assert len(sample["rendered"]) <= (
        SafeLogFormatter.MAX_MESSAGE_CHARS
        + SafeLogFormatter.MAX_EXC_CHARS + 128)


def test_mapping_exc_info_and_stack_info():
    try:
        raise KeyError("missing\nforged")
    except KeyError:
        import sys
        sample = _one({"message": "lookup failed",
                       "exc_info": sys.exc_info(),
                       "stack_info": "Stack (most recent call last):\n"
                                     "  File \"x\", line 1"})
    assert "KeyError" in sample["rendered"]
    assert "Stack (most recent call last):" in sample["rendered"]
    assert all(line.startswith("  ")
               for line in sample["rendered"].split("\n")[1:] if line)


def test_hostile_str_and_bad_args_degrade_to_placeholder():
    class Hostile:
        def __str__(self):
            raise RuntimeError("nope\nforged\x1b[2J")

    for sample_in in (Hostile(),
                      {"message": "value %s", "args": (Hostile(),)},
                      {"message": "value %s %s", "args": ("only-one",)}):
        sample = _one(sample_in)
        assert "\n" not in sample["rendered"]
        assert "\x1b" not in sample["rendered"]
        assert "forged" not in sample["rendered"]
        assert "unformattable" in sample["rendered"]


def test_log_record_sample_is_copied_not_mutated():
    record = logging.LogRecord(
        "megacook", logging.WARNING, __file__, 1,
        "job %s failed\nforged", ("j1",), None)
    record.stack_info = "stack\nforged"
    before = dict(record.__dict__)
    sample = _one(record)
    assert record.__dict__ == before
    assert "\\nforged" in sample["rendered"].split("\n")[0]
    # The preview matches what the real formatter would emit for it.
    assert sample["rendered"] == SafeLogFormatter().format(record)


def test_record_with_nan_timestamp_degrades_and_is_explained():
    record = logging.LogRecord(
        "megacook", logging.WARNING, __file__, 1, "still logged", (), None)
    record.created = float("nan")
    record.msecs = float("nan")
    sample = _one(record)
    assert sample["rendered"].startswith("unknown-time WARNING still logged")
    assert any("timestamp" in note for note in sample["notes"])


def test_preview_writes_nothing_and_touches_no_handler():
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(record)

    root = logging.getLogger()
    handler = Capture()
    root.addHandler(handler)
    try:
        handlers_before = list(root.handlers)
        preview_log_format(["hello\nforged", ValueError("boom")])
        explain_log_format()
        assert seen == []
        assert root.handlers == handlers_before
    finally:
        root.removeHandler(handler)


def test_sample_limit_bounds_work_and_reports_omitted():
    preview = preview_log_format(["m%d" % i for i in range(50)], limit=3)
    assert preview["sample_count"] == 3
    assert preview["omitted"] is True
    assert [s["index"] for s in preview["samples"]] == [0, 1, 2]


def test_infinite_generator_is_not_consumed_past_the_limit():
    consumed = []

    def gen():
        while True:
            consumed.append(1)
            yield "again"

    preview = preview_log_format(gen(), limit=5)
    assert preview["sample_count"] == 5
    assert preview["omitted"] is True
    assert len(consumed) <= 6  # limit + one lookahead, never the stream


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"),
                                   "lots", None, True, 10 ** 100])
def test_hostile_limit_is_clamped_never_raises(limit):
    preview = preview_log_format(["a", "b"], limit=limit)
    assert 1 <= preview["sample_count"] <= 2


def test_huge_limit_is_capped():
    preview = preview_log_format(["x"] * 500, limit=10 ** 9)
    assert preview["sample_count"] <= 100
    assert preview["omitted"] is True


def test_hostile_iterable_and_raising_generator_degrade():
    class HostileIterable:
        def __iter__(self):
            raise RuntimeError("iter boom\nforged")

    preview = preview_log_format(HostileIterable())
    assert preview["sample_count"] == 1
    assert "forged" not in preview["samples"][0]["rendered"]
    assert "\n" not in preview["samples"][0]["rendered"]

    def gen():
        yield "first"
        raise RuntimeError("gen boom\nforged")

    preview = preview_log_format(gen())
    assert preview["samples"][0]["rendered"].endswith(" WARNING first")
    assert "forged" not in preview["samples"][-1]["rendered"]


def test_hostile_mapping_degrades():
    class HostileMapping(dict):
        def get(self, key, default=None):
            raise RuntimeError("get boom\nforged")

    sample = _one(HostileMapping(message="hi"))
    assert "\n" not in sample["rendered"]
    assert "forged" not in sample["rendered"]


def test_explain_output_itself_is_bounded_and_safe():
    text = explain_log_format(["\x1b" * 50_000] * 50, limit=50)
    assert "\x1b" not in text
    assert len(text) <= 40_000
    assert "[truncated" in text


def test_explain_of_exception_keeps_continuation_indented():
    text = explain_log_format([ValueError("bad\nforged")])
    assert "\nforged" not in text
    assert "\\nforged" in text


def test_preview_is_deterministic_apart_from_timestamp():
    first = preview_log_format(["a\nb", "x" * 5000])
    second = preview_log_format(["a\nb", "x" * 5000])
    strip = lambda p: [  # noqa: E731 - drop the asctime prefix
        s["rendered"].split(" ", 2)[-1] for s in p["samples"]]
    assert strip(first) == strip(second)
    assert [s["notes"] for s in first["samples"]] == [
        s["notes"] for s in second["samples"]]
    assert math.isnan(float("nan"))  # nan samples covered above
