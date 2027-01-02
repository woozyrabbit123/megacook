"""Safe formatting for the one central log handler.

Every megacook service enters through ``megacook.cli:main``, which installs
a single root handler.  Several logged values are not fully trusted --
model-controlled send-tool names, client session/task scope, queue-file job
ids, peer ids and exception text -- so the stock formatter is a log
injection and journal-flooding hole: a value containing a newline forges a
second record, ESC sequences attack whoever views the journal in a
terminal, and a huge value writes an unbounded record.

``SafeLogFormatter`` keeps the historical
``%(asctime)s %(levelname)s %(message)s`` shape for ordinary lines, but:

- escapes control/format characters (CR, LF, TAB, ESC and other C0/C1,
  bidi and other format characters, line/paragraph separators and lone
  surrogates) so one record is always one physical, UTF-8-encodable line
  with no live terminal escapes;
- caps the rendered message at ``MAX_MESSAGE_CHARS`` with an explicit
  truncation marker, stopping early so escaping a huge value cannot expand
  without bound;
- keeps tracebacks readable but bounded at ``MAX_EXC_CHARS`` (head and
  tail, so the exception line survives), escapes their control characters,
  and indents every continuation line so exception text cannot forge a
  column-0 record;
- never raises: a hostile ``__str__`` (message, level name, stack info
  or a str subclass with a hostile ``__iter__``), bad ``%`` arguments, a
  malformed ``exc_info`` or a malformed record timestamp degrade to a
  fixed placeholder naming only the exception type, instead of crashing
  the handler (which would dump an unbounded ``handleError`` traceback
  to stderr).  The timestamp and level name are escaped and bounded
  like the message, so no record field can forge a line.

``preview_log_format`` / ``explain_log_format`` render sample records
through the same formatter and explain the escaping/bounding applied,
so an operator can see what an untrusted value would look like in the
journal without emitting it: previewing writes nothing to any log,
handler or file, never mutates the samples, and never raises.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping

__all__ = [
    "MAX_EXPLAIN_CHARS",
    "MAX_PREVIEW_SAMPLES",
    "SafeLogFormatter",
    "explain_log_format",
    "preview_log_format",
]

_TRUNCATED = "...[truncated]"
# A truncation cut can land inside an escape token ("\x1", "\u202"); drop
# the partial token rather than emitting a misleading half-escape.
_PARTIAL_ESCAPE = re.compile(
    r"\\(?:x[0-9a-f]?|u[0-9a-f]{0,3}|U[0-9a-f]{0,7})?$")
# Printable per str.isprintable() yet invisible: combining grapheme
# joiner, Hangul fillers, braille blank, halfwidth filler and the object
# replacement character.  Left live they let a value hide or pad text
# invisibly in the journal, so escape them like format characters.
_INVISIBLE = frozenset("\u034f\u115f\u1160\u2800\uffa0\ufffc")


def _token(char: str, keep_newlines: bool) -> str:
    if char == "\n":
        return "\n" if keep_newlines else "\\n"
    if char == "\r":
        return "\\r"
    if char == "\t":
        return "\\t"
    code = ord(char)
    if 0x20 <= code <= 0x7E:
        return char
    if code > 0xA0 and char not in _INVISIBLE and char.isprintable():
        return char
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _escape_bounded(text: str, max_chars: int,
                    keep_newlines: bool = False) -> tuple[str, bool]:
    """Escape ``text``, stopping as soon as the output would exceed the cap.

    Returns ``(rendered, truncated)`` with ``len(rendered) <= max_chars``;
    a truncated rendering ends with the truncation marker.
    """
    parts: list[str] = []
    size = 0
    for char in text:
        token = _token(char, keep_newlines)
        if size + len(token) > max_chars:
            joined = "".join(parts)[:max_chars - len(_TRUNCATED)]
            joined = _PARTIAL_ESCAPE.sub("", joined)
            return joined + _TRUNCATED, True
        parts.append(token)
        size += len(token)
    return "".join(parts), False


def _plain_str(value) -> str:
    """``str(value)`` as an exact ``str``, bypassing hostile overrides.

    A str subclass may override ``__iter__``/``__getitem__`` to raise or
    yield non-characters when the escaper walks it, and ``__str__`` may
    return such a subclass.  Round-tripping through the unbound
    ``str.encode`` (surrogatepass keeps lone surrogates for the escaper
    to render) yields a plain str whose contents are exactly the
    subclass's characters.
    """
    if type(value) is str:
        return value
    if isinstance(value, str):
        return str.encode(value, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass")
    result = str(value)
    if type(result) is not str:
        result = str.encode(result, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass")
    return result


def _safe_str(value, what: str) -> str:
    """Plain-str rendering of ``value``; placeholder if it fights back."""
    try:
        return _plain_str(value)
    except Exception as e:  # hostile __str__ must not crash the handler
        return f"<unformattable {what}: {type(e).__name__}>"


def _field(record, name: str):
    """Record field or a placeholder; missing/hostile attrs never raise."""
    try:
        return getattr(record, name)
    except AttributeError:
        return None
    except Exception as e:
        return f"<unformattable {name}: {type(e).__name__}>"


class SafeLogFormatter(logging.Formatter):
    """One bounded, escape-free physical line per record (plus traceback)."""

    MAX_MESSAGE_CHARS = 4096
    MAX_EXC_CHARS = 8192

    def _bounded_exception(self, text: str) -> str:
        rendered, truncated = _escape_bounded(
            text, self.MAX_EXC_CHARS, keep_newlines=True)
        if not truncated:
            return rendered
        # Keep head and tail: the traceback frames are at the head and the
        # exception line itself is at the tail.  Each slice is short enough
        # that even 6-char escapes cannot blow its half of the budget, and
        # _escape_bounded enforces the budget regardless.
        budget = (self.MAX_EXC_CHARS - len(_TRUNCATED) - 2) // 2
        slice_chars = max(1, self.MAX_EXC_CHARS // 12)
        head, _ = _escape_bounded(text[:slice_chars], budget,
                                  keep_newlines=True)
        tail, _ = _escape_bounded(text[-slice_chars:], budget,
                                  keep_newlines=True)
        return f"{head}\n{_TRUNCATED}\n{tail}"

    def format(self, record: logging.LogRecord) -> str:
        try:
            return self._format(record)
        except Exception as e:  # last resort: the handler must not crash
            rendered, _ = _escape_bounded(
                f"unknown-time ERROR <unformattable log record: "
                f"{type(e).__name__}>", 128)
            return rendered

    def _format(self, record: logging.LogRecord) -> str:
        try:
            raw_stamp = self.formatTime(record)
        except Exception:  # malformed record timestamp must not lose the line
            raw_stamp = "unknown-time"
        # The stamp is record-derived too (converter/datefmt/tzname):
        # escape and bound it like every other field.
        if raw_stamp is None:
            raw_stamp = "unknown-time"
        stamp, _ = _escape_bounded(_safe_str(raw_stamp, "timestamp"), 64)
        raw_level = _field(record, "levelname")
        if raw_level is None:
            raw_level = "?"
        level, _ = _escape_bounded(_safe_str(raw_level, "level"), 64)
        try:
            message = record.getMessage()
        except Exception as e:  # hostile __str__ / bad % args
            message = f"<unformattable log message: {type(e).__name__}>"
        rendered, _ = _escape_bounded(
            _safe_str(message, "log message"), self.MAX_MESSAGE_CHARS)
        line = f"{stamp} {level} {rendered}"
        blocks = []
        exc_info = _field(record, "exc_info")
        if exc_info is not None:
            # logging's contract is a 3-tuple (type, value, tb); anything
            # else is malformed input, not a traceback to guess at.
            try:
                well_formed = (
                    isinstance(exc_info, (tuple, list))
                    and len(exc_info) == 3)
                if isinstance(exc_info, (tuple, list)) and not exc_info:
                    pass  # empty means "no exception", like None
                elif well_formed and exc_info[0] is not None:
                    blocks.append(self.formatException(tuple(exc_info)))
                elif not well_formed:
                    blocks.append(
                        f"<unformattable traceback: "
                        f"{type(exc_info).__name__}>")
            except Exception as e:
                blocks.append(
                    f"<unformattable traceback: {type(e).__name__}>")
        stack_info = _field(record, "stack_info")
        if stack_info is not None:
            # Render first, then test emptiness: a hostile __bool__ on
            # the raw value must not get a vote.
            stack_text = _safe_str(stack_info, "stack info")
            if stack_text:
                blocks.append(stack_text)
        for block in blocks:
            bounded = self._bounded_exception(
                _safe_str(block, "traceback"))
            # Indent every continuation line: exception/stack text can
            # contain newlines, and none of them may look like a fresh
            # column-0 log record.
            indented = "\n".join(
                f"  {part}" if part else part
                for part in bounded.split("\n"))
            line = f"{line}\n{indented}"
        return line


# --- Preview / explain ---------------------------------------------------
#
# Rendering a sample through SafeLogFormatter is only half the answer an
# operator needs: they also need to know *whether* the value was escaped
# or truncated, and by how much.  The helpers below analyse exactly the
# text the formatter will render (the message is computed once, then
# handed to the formatter as a plain string, so a hostile ``__str__``
# cannot change its story between analysis and rendering) while keeping
# every scan bounded by the same caps the formatter enforces.

#: Hard cap on samples rendered by one preview, however large ``limit`` is.
MAX_PREVIEW_SAMPLES = 100
#: Hard cap on the human-readable explain text.
MAX_EXPLAIN_CHARS = 32768
_DEFAULT_PREVIEW_LIMIT = 20
_LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
_MISSING = object()


class _PlaceholderSample:
    """A sample that could not even be collected (hostile iterable)."""

    __slots__ = ("message", "note")

    def __init__(self, message: str, note: str):
        self.message = message
        self.note = note


def _type_name(value) -> str:
    """Bounded, escaped type name, safe to interpolate into a note."""
    try:
        name = type(value).__name__
    except Exception:
        name = "unknown"
    rendered, _ = _escape_bounded(_safe_str(name, "type name"), 64)
    return rendered


def _analyse(text: str, max_chars: int,
             keep_newlines: bool = False) -> tuple[int, bool]:
    """``(escaped_count, truncated)`` for ``text`` under the render cap.

    Scans only until the rendered output would exceed ``max_chars``, so
    analysing a huge value costs O(cap), never O(len(text)).  Characters
    past the truncation point are not rendered, so they are not counted.
    ``text`` must be a plain ``str`` (see ``_plain_str``).
    """
    escaped = 0
    size = 0
    for char in text:
        token = _token(char, keep_newlines)
        if size + len(token) > max_chars:
            return escaped, True
        if token != char:
            escaped += 1
        size += len(token)
    return escaped, False


def _field_or_missing(record, name: str):
    try:
        return getattr(record, name)
    except AttributeError:
        return _MISSING
    except Exception as e:
        return f"<unformattable {name}: {type(e).__name__}>"


def _compute_message(msg, args, notes: list) -> tuple[str, int | None]:
    """The message text logging would produce, as a plain str.

    Computed once through a throwaway record so ``%``-args, non-string
    messages (``nan``, ``None``, numbers) and hostile ``__str__`` behave
    exactly as they do in the real handler.  Returns ``(text, chars)``;
    ``chars`` is None when the value fought back and a placeholder is
    previewed instead.
    """
    try:
        probe = logging.LogRecord(
            "megacook.preview", logging.WARNING, __file__, 1,
            msg, args, None)
        text = _plain_str(probe.getMessage())
    except Exception as e:
        notes.append(
            f"message could not be formatted ({type(e).__name__}); "
            f"a placeholder is previewed, as the handler would emit")
        return f"<unformattable log message: {type(e).__name__}>", None
    return text, len(text)


def _level_names() -> dict:
    getter = getattr(logging, "getLevelNamesMapping", None)
    if getter is not None:
        try:
            return getter()
        except Exception:
            pass
    return dict(getattr(logging, "_nameToLevel", {}))


def _resolve_level(value, notes: list) -> tuple[int, str]:
    """``(levelno, levelname)`` for a sample-supplied level; never raises.

    Known names/numbers resolve canonically.  An unknown *string* is
    previewed as the level name itself, so its escaping/bounding is
    visible.  Anything else (``nan``, ``inf``, ``None``, bool, a huge
    int, an arbitrary object) previews at WARNING with a note.
    """
    if value is _MISSING:
        return logging.WARNING, "WARNING"
    if isinstance(value, str):
        name = _safe_str(value, "level")
        known = _level_names()
        if name in known:
            return known[name], name
        notes.append(
            "unknown level name rendered as supplied (escaped and "
            "bounded like any record field)")
        return logging.WARNING, name
    number = None
    if isinstance(value, bool):
        number = None
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) \
            and value == int(value):
        number = int(value)
    if number is not None and -10000 <= number <= 10000:
        return number, _safe_str(logging.getLevelName(number), "level")
    notes.append(
        f"invalid level ({_type_name(value)}); previewing at WARNING")
    return logging.WARNING, "WARNING"


def _exception_info(exc, notes: list):
    """``exc_info`` triple for an exception sample; never raises."""
    try:
        return (type(exc), exc, exc.__traceback__)
    except Exception as e:
        notes.append(
            f"exception traceback unavailable ({type(e).__name__}); "
            f"previewing the exception line only")
        return (type(exc), exc, None)


def _extract_sample(sample, notes: list) -> dict:
    """Normalise one sample into record fields; never raises.

    Accepted forms: a ``LogRecord`` (copied, never mutated), a mapping
    with ``message``/``msg``, ``level``/``levelname``, ``args``,
    ``exc_info``, ``exception``/``exc`` and ``stack_info`` keys, an
    exception instance, or any other value previewed as the message.
    """
    fields = {
        "levelno": logging.WARNING,
        "levelname": "WARNING",
        "exc_info": None,
        "stack_info": None,
        "created": _MISSING,
        "msecs": _MISSING,
    }
    if isinstance(sample, _PlaceholderSample):
        notes.append(sample.note)
        fields["message"], fields["message_chars"] = sample.message, None
        return fields
    if isinstance(sample, logging.LogRecord):
        msg = _field_or_missing(sample, "msg")
        args = _field_or_missing(sample, "args")
        if msg is _MISSING:
            notes.append("record has no message; a placeholder is "
                         "previewed, as the handler would emit")
            fields["message"] = "<unformattable log message: AttributeError>"
            fields["message_chars"] = None
        else:
            fields["message"], fields["message_chars"] = _compute_message(
                msg, () if args is _MISSING else args, notes)
        levelname = _field_or_missing(sample, "levelname")
        if levelname is _MISSING or levelname is None:
            fields["levelname"] = "?"
        else:
            fields["levelname"] = _safe_str(levelname, "level")
        levelno = _field_or_missing(sample, "levelno")
        if isinstance(levelno, int) and not isinstance(levelno, bool) \
                and -10000 <= levelno <= 10000:
            fields["levelno"] = levelno
        for name in ("exc_info", "stack_info", "created", "msecs"):
            value = _field_or_missing(sample, name)
            if value is not _MISSING:
                fields[name] = value
        return fields
    if isinstance(sample, Mapping):
        try:
            get = sample.get
            msg = get("message", _MISSING)
            if msg is _MISSING:
                msg = get("msg", _MISSING)
            args = get("args", ())
            level = get("level", _MISSING)
            if level is _MISSING:
                level = get("levelname", _MISSING)
            exc_info = get("exc_info", None)
            exc = get("exception", _MISSING)
            if exc is _MISSING:
                exc = get("exc", _MISSING)
            stack_info = get("stack_info", None)
        except Exception as e:
            notes.append(
                f"sample mapping could not be read "
                f"({type(e).__name__}); a placeholder is previewed")
            fields["message"] = (
                f"<unformattable log sample: {type(e).__name__}>")
            fields["message_chars"] = None
            return fields
        fields["levelno"], fields["levelname"] = _resolve_level(
            level, notes)
        fields["stack_info"] = stack_info
        if exc_info is not None:
            fields["exc_info"] = exc_info
            if exc is not _MISSING and exc is not None:
                notes.append("both exc_info and exception supplied; "
                             "exc_info is previewed")
        elif isinstance(exc, BaseException):
            fields["exc_info"] = _exception_info(exc, notes)
            if msg is _MISSING:
                msg = f"{_type_name(exc)}: {_safe_str(exc, 'exception')}"
                args = ()
        elif exc is not _MISSING and exc is not None:
            # Not an exception: hand it to the formatter as exc_info so
            # the malformed-traceback placeholder is what gets previewed.
            fields["exc_info"] = exc
        if msg is _MISSING:
            notes.append("no message supplied; previewing an empty message")
            fields["message"], fields["message_chars"] = "", 0
        else:
            fields["message"], fields["message_chars"] = _compute_message(
                msg, args, notes)
        return fields
    if isinstance(sample, BaseException):
        fields["levelno"], fields["levelname"] = logging.ERROR, "ERROR"
        fields["exc_info"] = _exception_info(sample, notes)
        message = f"{_type_name(sample)}: {_safe_str(sample, 'exception')}"
        fields["message"], fields["message_chars"] = message, len(message)
        return fields
    fields["message"], fields["message_chars"] = _compute_message(
        sample, (), notes)
    return fields


def _preview_sample(sample, index: int, formatter: SafeLogFormatter) -> dict:
    notes: list[str] = []
    try:
        fields = _extract_sample(sample, notes)
    except Exception as e:  # extraction is guarded; this is belt and braces
        fields = {
            "levelno": logging.WARNING, "levelname": "WARNING",
            "exc_info": None, "stack_info": None,
            "created": _MISSING, "msecs": _MISSING,
            "message": f"<unformattable log sample: {type(e).__name__}>",
            "message_chars": None,
        }
        notes.append("sample could not be read; a placeholder is previewed")

    escaped = False
    truncated = False

    level_escaped, level_truncated = _analyse(fields["levelname"], 64)
    if level_escaped:
        escaped = True
        notes.append(
            f"{level_escaped} control/format character(s) escaped in "
            f"the level name")
    if level_truncated:
        truncated = True
        notes.append("level name truncated to 64 rendered chars")

    msg_escaped, msg_truncated = _analyse(
        fields["message"], SafeLogFormatter.MAX_MESSAGE_CHARS)
    if msg_escaped:
        escaped = True
        notes.append(
            f"{msg_escaped} control/format character(s) escaped in the "
            f"message (shown as \\n, \\r, \\t, \\x1b, \\u202e-style "
            f"tokens) so the record stays on one physical line")
    if msg_truncated:
        truncated = True
        notes.append(
            f"message truncated to "
            f"{SafeLogFormatter.MAX_MESSAGE_CHARS} rendered chars "
            f"(original {fields['message_chars']} chars)")

    exc_info = fields["exc_info"]
    if exc_info is not None and not (
            isinstance(exc_info, (tuple, list)) and not exc_info):
        well_formed = isinstance(exc_info, (tuple, list)) \
            and len(exc_info) == 3 and exc_info[0] is not None
        if well_formed:
            try:
                exc_text = _safe_str(
                    formatter.formatException(tuple(exc_info)), "traceback")
            except Exception as e:
                exc_text = f"<unformattable traceback: {type(e).__name__}>"
            exc_escaped, exc_truncated = _analyse(
                exc_text, SafeLogFormatter.MAX_EXC_CHARS,
                keep_newlines=True)
            if exc_escaped:
                escaped = True
            if exc_truncated:
                truncated = True
            note = (
                f"traceback rendered indented and bounded at "
                f"{SafeLogFormatter.MAX_EXC_CHARS} chars, so it cannot "
                f"forge a column-0 record")
            if exc_escaped:
                note += f"; {exc_escaped} control/format character(s) escaped"
            if exc_truncated:
                note += "; truncated with head and tail kept"
            notes.append(note)
        else:
            notes.append(
                "malformed exc_info rendered as an unformattable-"
                "traceback placeholder")

    stack_info = fields["stack_info"]
    if stack_info is not None:
        stack_text = _safe_str(stack_info, "stack info")
        if stack_text:
            stack_escaped, stack_truncated = _analyse(
                stack_text, SafeLogFormatter.MAX_EXC_CHARS,
                keep_newlines=True)
            if stack_escaped:
                escaped = True
            if stack_truncated:
                truncated = True
            note = (
                f"stack info rendered indented and bounded at "
                f"{SafeLogFormatter.MAX_EXC_CHARS} chars")
            if stack_escaped:
                note += (
                    f"; {stack_escaped} control/format character(s) escaped")
            if stack_truncated:
                note += "; truncated with head and tail kept"
            notes.append(note)

    record = logging.LogRecord(
        "megacook.preview", fields["levelno"], __file__, 1,
        fields["message"], (), exc_info)
    record.levelname = fields["levelname"]
    record.stack_info = stack_info
    if fields["created"] is not _MISSING:
        record.created = fields["created"]
    if fields["msecs"] is not _MISSING:
        record.msecs = fields["msecs"]
    rendered = formatter.format(record)
    if rendered.startswith("unknown-time "):
        notes.append(
            "timestamp could not be rendered (for example nan); the "
            "formatter falls back to unknown-time and keeps the line")
    if not notes:
        notes.append(
            "rendered unchanged apart from the timestamp/level prefix")

    level_rendered, _ = _escape_bounded(fields["levelname"], 64)
    return {
        "index": index,
        "level": level_rendered,
        "rendered": rendered,
        "rendered_chars": len(rendered),
        "lines": rendered.count("\n") + 1,
        "message_chars": fields["message_chars"],
        "escaped": escaped,
        "truncated": truncated,
        "notes": notes,
    }


def _default_samples() -> list:
    try:
        raise ValueError("bad\n2027-01-01 00:00:00 INFO forged\x1b[2J")
    except ValueError as exc:
        exception = exc
    return [
        {"message": "megacook listening on http://127.0.0.1:%d/v1",
         "args": (8765,), "level": "INFO"},
        {"message": "send-tool refused (%s): reason",
         "args": ("evil\n2027-01-01 INFO forged\x1b[2J",)},
        {"message": "job j1: %s", "args": ("x" * 10000,)},
        {"message": "ratio %s", "args": (float("nan"),)},
        exception,
    ]


def _resolve_limit(limit) -> int:
    try:
        if isinstance(limit, bool):
            raise TypeError("bool is not a limit")
        value = int(limit)
    except Exception:
        return _DEFAULT_PREVIEW_LIMIT
    return max(1, min(value, MAX_PREVIEW_SAMPLES))


def _collect_samples(samples, limit: int) -> tuple[list, bool]:
    """Up to ``limit`` samples plus whether more were omitted.

    A bare string/mapping/record/exception (or any non-iterable) is one
    sample.  An iterable is consumed at most ``limit + 1`` items, so an
    infinite or hostile stream cannot hang or flood the preview.
    """
    if samples is None:
        samples = _default_samples()
    if isinstance(samples, (str, bytes, Mapping, logging.LogRecord,
                            BaseException)):
        return [samples], False
    try:
        iterator = iter(samples)
    except TypeError:
        return [samples], False
    except Exception as e:
        return [_PlaceholderSample(
            f"<unformattable log sample: {type(e).__name__}>",
            "sample iterable could not be read; a placeholder is "
            "previewed")], False
    collected: list = []
    while len(collected) < limit:
        try:
            collected.append(next(iterator))
        except StopIteration:
            return collected, False
        except Exception as e:
            collected.append(_PlaceholderSample(
                f"<unformattable log sample: {type(e).__name__}>",
                "sample iterable failed part-way; a placeholder is "
                "previewed for the remainder"))
            return collected, False
    try:
        next(iterator)
    except StopIteration:
        return collected, False
    except Exception:
        return collected, False
    return collected, True


def preview_log_format(samples=None, *, limit=_DEFAULT_PREVIEW_LIMIT) -> dict:
    """Preview how samples render through ``SafeLogFormatter``.

    ``samples`` is one sample or an iterable of them (see
    ``_extract_sample`` for the accepted forms); ``None`` previews a
    built-in set covering an ordinary line, a forged-record attempt, a
    huge value, ``nan`` and an exception.  At most ``limit`` samples
    are rendered (clamped to ``MAX_PREVIEW_SAMPLES``; a hostile limit
    falls back to the default), and ``omitted`` reports whether more
    were supplied.

    Returns a JSON-serialisable dict with the format, the caps, and one
    entry per sample: the exact rendered text, its size/line count,
    the original message size, whether escaping or truncation applied,
    and notes explaining each.  Nothing is written to any log, handler
    or file, samples are never mutated, and this never raises.
    """
    resolved = _resolve_limit(limit)
    collected, omitted = _collect_samples(samples, resolved)
    formatter = SafeLogFormatter()
    previews = [
        _preview_sample(sample, index, formatter)
        for index, sample in enumerate(collected)
    ]
    return {
        "format": _LOG_FORMAT,
        "max_message_chars": SafeLogFormatter.MAX_MESSAGE_CHARS,
        "max_exc_chars": SafeLogFormatter.MAX_EXC_CHARS,
        "sample_count": len(previews),
        "omitted": omitted,
        "samples": previews,
    }


def explain_log_format(samples=None, *, limit=_DEFAULT_PREVIEW_LIMIT) -> str:
    """Human-readable version of ``preview_log_format``; writes nothing.

    The text itself is bounded at ``MAX_EXPLAIN_CHARS`` and contains no
    live control characters: rendered samples are already escaped by
    the formatter, and every note is plain text.
    """
    preview = preview_log_format(samples, limit=limit)
    lines = [
        f"log format: {_LOG_FORMAT}",
        f"message cap: {preview['max_message_chars']} rendered chars; "
        f"traceback/stack cap: {preview['max_exc_chars']} chars each",
        "control/format characters are escaped (\\n, \\r, \\t, \\x1b, "
        "\\u202e-style tokens) so one record cannot forge another; "
        "traceback and stack continuation lines are indented",
        "preview only: nothing is written to any log, handler or file",
        f"samples: {preview['sample_count']}"
        + (" (more omitted: preview limit reached)"
           if preview["omitted"] else ""),
    ]
    if not preview["samples"]:
        lines.append("(no samples)")
    for sample in preview["samples"]:
        lines.append(f"[{sample['index'] + 1}] {sample['rendered']}")
        for note in sample["notes"]:
            lines.append(f"    note: {note}")
    text = "\n".join(lines)
    if len(text) > MAX_EXPLAIN_CHARS:
        marker = (
            f"\n...[truncated: explain output capped at "
            f"{MAX_EXPLAIN_CHARS} chars]")
        text = _PARTIAL_ESCAPE.sub(
            "", text[:MAX_EXPLAIN_CHARS - len(marker)]) + marker
    return text
