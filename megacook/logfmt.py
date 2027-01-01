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
- never raises: a hostile ``__str__``, bad ``%`` arguments or a malformed
  record timestamp degrade to a fixed placeholder naming only the
  exception type, instead of crashing the handler (which would dump an
  unbounded ``handleError`` traceback to stderr).
"""
from __future__ import annotations

import logging
import re

_TRUNCATED = "...[truncated]"
# A truncation cut can land inside an escape token ("\x1", "\u202"); drop
# the partial token rather than emitting a misleading half-escape.
_PARTIAL_ESCAPE = re.compile(r"\\(?:x[0-9a-f]?|u[0-9a-f]{0,3})?$")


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
    if code > 0xA0 and char.isprintable():
        return char
    if code <= 0xFF:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}"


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
            stamp = self.formatTime(record)
        except Exception:  # malformed record timestamp must not lose the line
            stamp = "unknown-time"
        level, _ = _escape_bounded(str(record.levelname), 32)
        try:
            message = record.getMessage()
        except Exception as e:  # hostile __str__ / bad % args
            message = f"<unformattable log message: {type(e).__name__}>"
        if not isinstance(message, str):
            message = str(message)
        rendered, _ = _escape_bounded(message, self.MAX_MESSAGE_CHARS)
        line = f"{stamp} {level} {rendered}"
        blocks = []
        if record.exc_info and record.exc_info[0] is not None:
            try:
                blocks.append(self.formatException(record.exc_info))
            except Exception as e:
                blocks.append(
                    f"<unformattable traceback: {type(e).__name__}>")
        if record.stack_info:
            blocks.append(str(record.stack_info))
        for block in blocks:
            bounded = self._bounded_exception(block)
            # Indent every continuation line: exception/stack text can
            # contain newlines, and none of them may look like a fresh
            # column-0 log record.
            indented = "\n".join(
                f"  {part}" if part else part
                for part in bounded.split("\n"))
            line = f"{line}\n{indented}"
        return line
