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
"""
from __future__ import annotations

import logging
import re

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


def escape_terminal(value, max_chars: int = 4096) -> str:
    """Render an untrusted value as one bounded, escape-free terminal line.

    The CLI counterpart of ``SafeLogFormatter``: control/format characters
    (ESC/OSC sequences, CR/LF, bidi and other Cf, lone surrogates) are
    escaped rather than emitted live, output is capped at ``max_chars``
    with a truncation marker, and a hostile ``__str__`` (or str subclass
    with a hostile ``__iter__``) degrades to a fixed placeholder naming
    only the exception type, via the same ``_safe_str`` the formatter
    uses.  Ordinary printable text is returned unchanged.
    """
    rendered, _ = _escape_bounded(_safe_str(value, "value"),
                                  max(64, int(max_chars)))
    return rendered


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
