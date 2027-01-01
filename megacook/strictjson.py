"""Strict JSON parsing for untrusted / model-controlled payloads.

Bare ``json.loads`` is a lenient reader: duplicate object keys resolve
last-wins, ``1e999`` overflows to ``inf`` and the non-JSON constants
``NaN``/``Infinity`` are accepted, and pathologically nested input raises
``RecursionError`` from the C scanner.  Where megacook parses bytes it
then forwards verbatim (or acts on as a safety decision), that leniency
lets the checked view differ from what a downstream parser sees, or
crashes instead of failing closed.

``loads_strict`` refuses all four: duplicate keys, non-finite numbers
and constants, and nesting deeper than ``MAX_DEPTH``.  Every refusal is
a ``ValueError`` (``json.JSONDecodeError`` included), so existing
``except ValueError`` fail-closed handlers keep working.
"""

from __future__ import annotations

import json
import math

# Legitimate tool arguments / SSE events nest a handful of levels; 100 is
# generous headroom while staying far from any recursion limit.  Matches
# batch.MAX_RECORD_DEPTH.
MAX_DEPTH = 100


def _no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON object key {key!r}")
        obj[key] = value
    return obj


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):  # e.g. 1e999 overflows to inf
        raise ValueError("non-finite JSON number")
    return value


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def _too_deep(text: str, max_depth: int) -> bool:
    """String-aware nesting scan, so brackets inside strings don't count."""
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > max_depth:
                return True
        elif char in "]}":
            depth -= 1
    return False


def loads_strict(raw, *, max_depth: int = MAX_DEPTH):
    """Parse JSON strictly, raising ``ValueError`` on any forgery above."""
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8")  # UnicodeDecodeError is a ValueError
    if not isinstance(raw, str):
        raise ValueError("JSON input must be text or bytes")
    if _too_deep(raw, max_depth):
        raise ValueError(f"JSON nested too deeply (over {max_depth} levels)")
    try:
        return json.loads(raw,
                          object_pairs_hook=_no_duplicates,
                          parse_float=_finite_float,
                          parse_constant=_reject_constant)
    except RecursionError:  # belt and braces if limits ever move
        raise ValueError("JSON nested too deeply") from None
