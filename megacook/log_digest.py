"""Offline log digest: what kept failing, without leaking the logs.

megacook already *produces* three failure records -- ``SafeLogFormatter``
lines (``logfmt``), JSON crash records (``crashlog``) and the store's
``last_errors`` history -- but nothing summarises them.  Answering "what
broke overnight?" meant grepping raw logs, and pasting that into a bug
report pastes whatever secrets the messages happened to carry (store
errors are returned raw, up to 300 chars, today).

``build_log_digest`` composes the three sources into one JSON-serialisable
summary: counts by source/level/component/error-kind, first/last seen,
and the top recurring failures grouped by a normalised fingerprint
(digits, ids and redacted spans folded, so the same failure with a
different job id or a rotated key still groups together).

Safety properties, since a digest is made to be shared:

- Message bodies are never echoed raw when secret-like.  Exemplars pass
  through ``privacy``'s credential/private patterns plus key=value,
  URL-userinfo, bearer and long-token redaction; a secret split by
  invisible characters drops the whole exemplar.  Component/unit/model
  names that are not plain safe tokens are hashed, never echoed.
- Bounded on hostile input: at most ``max_lines`` items per source are
  consumed (a lazy iterable is not drained past the cap), each line is
  scanned to ``MAX_LINE_CHARS``, distinct components/groups are capped
  with overflow counted, and malformed/non-UTF8 input is counted, never
  raised on.
- Writes nothing, opens nothing, no network: pure function of its inputs.

Timestamps without an offset are treated as UTC for ordering; that only
affects first/last-seen when sources mix naive and aware stamps.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone

from .logfmt import _escape_bounded
from .privacy import (CREDENTIAL_PATTERNS, DEFAULT_PRIVATE_PATTERNS,
                      redact_patterns, strip_invisible_nfkc)

MAX_LINES = 20_000
MAX_LINE_CHARS = 8192
MAX_COMPONENTS = 200
MAX_GROUPS = 1000
MAX_TOP = 50
EXEMPLAR_CHARS = 160
_MAX_TIMESTAMP = 253402300799  # 9999-12-31T23:59:59Z, as in crashlog

_LEVELS = {"DEBUG": "DEBUG", "INFO": "INFO", "WARNING": "WARNING",
           "WARN": "WARNING", "ERROR": "ERROR", "CRITICAL": "CRITICAL",
           "FATAL": "CRITICAL"}
_FAILURE_LEVELS = frozenset({"WARNING", "ERROR", "CRITICAL"})
# First-word components: the module names that actually log, so an
# arbitrary (possibly secret) first word is never echoed as a component.
_KNOWN_COMPONENTS = frozenset({
    "alert", "autoscaler", "backup", "batch", "cache", "cli", "config",
    "crashlog", "doctor", "evalset", "freekeys", "freewatch", "health",
    "heartbeat", "hooks", "logfmt", "peer", "privacy", "queue", "router",
    "routing", "secgate", "sendguard", "sendtools", "server", "store",
    "structured", "upstream", "watchdog", "worker", "workers",
})
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$")
_LOG_LINE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})[ T](?P<time>\d{2}:\d{2}:\d{2})"
    r"(?:[,.](?P<frac>\d{1,6}))?(?P<tz>Z|[+-]\d{2}:?\d{2})?\s+"
    r"(?P<level>[A-Za-z?]{1,16})\s+(?P<message>.*)$")
_UNKNOWN_TIME = re.compile(
    r"^unknown-time\s+(?P<level>[A-Za-z?]{1,16})\s+(?P<message>.*)$")
_BRACKET = re.compile(r"^\[([A-Za-z0-9][A-Za-z0-9_.@-]{0,63})\]\s*")
_COLON = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]{0,63}):\s")
_FIRST_WORD = re.compile(r"^([A-Za-z][A-Za-z0-9_-]{0,63})\b")

# Extra redaction beyond privacy's credential/private shapes.
_EXTRA_PATTERNS = (
    # key=value / key: value for secret-ish keys (value may be quoted).
    r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
    r"token|secret|client[_-]?secret|password|passwd|passphrase|private[_-]?key|"
    r"authorization|cookie|session(?:[_-]?id)?|credential\w*)\b\s*[:=]\s*"
    r"(?:\"[^\"]*\"|'[^']*'|\S+)",
    r"(?i)\bbearer\s+\S+",
    # URL userinfo: scheme://user:pass@host
    r"(?i)\b[a-z][a-z0-9+.-]*://[^\s/@:]+:[^\s/@]+@",
    # Long opaque tokens / hex digests (keys, hashes, session ids).
    r"\b[A-Za-z0-9_+/=-]{32,}\b",
    r"\b[0-9a-fA-F]{32,}\b",
)
_ALL_PATTERNS = tuple(CREDENTIAL_PATTERNS) + tuple(DEFAULT_PRIVATE_PATTERNS) \
    + _EXTRA_PATTERNS
_SECRET_HINT = re.compile(
    r"(?i)api[_-]?key|token|secret|password|passwd|bearer|authorization|"
    r"private[_-]?key|sk-|gh[pousr]_|AKIA|eyJ")

# Ordered: first match wins, so specific kinds beat generic status classes.
_KIND_RULES = (
    ("rate_limit", r"rate[ _-]?limit|too many requests|\b429\b|throttl"),
    ("auth", r"unauthori[sz]ed|forbidden|auth\w* (?:fail|error|refused)|"
             r"invalid (?:api[ _-]?key|token|credential)|permission denied|"
             r"\b401\b|\b403\b"),
    ("timeout", r"time[ _-]?out|timed out|deadline exceeded|\b408\b|\b504\b"),
    ("quota", r"quota|insufficient (?:credit|balance|funds)|billing|"
              r"payment required|\b402\b"),
    ("connection", r"connection (?:refused|reset|closed|error)|"
                   r"connect\w* (?:refused|failed)|unreachable|dns|"
                   r"name resolution|broken pipe|econn\w+|\b502\b|\b503\b"),
    ("contention", r"database is locked|deadlock|lock (?:refused|timeout)|"
                   r"resource busy|already running"),
    ("not_found", r"not found|no such (?:file|host|model)|\b404\b"),
    ("validation", r"invalid|malformed|validation|schema|parse error|"
                   r"bad request|\b400\b|\b422\b"),
    ("crash", r"segfault|core dumped|killed|signal|exit(?:ed)? (?:code|status)|"
              r"traceback|panic"),
    ("server", r"\b5\d\d\b|internal server error|upstream error"),
    ("client", r"\b4\d\d\b"),
)
_KIND_RES = tuple((kind, re.compile(pat, re.I)) for kind, pat in _KIND_RULES)


def _hash(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _safe_name(value, fallback="unknown") -> str:
    """A component/unit/model name safe to echo, else its hash."""
    if not isinstance(value, str):
        return fallback
    name = value.strip()[:128]
    if _SAFE_NAME.match(name) and not _SECRET_HINT.search(name) \
            and len(name) < 32:
        return name
    if not name:
        return fallback
    return f"hashed:{_hash(name)}"


def _component(message: str) -> str:
    m = _BRACKET.match(message) or _COLON.match(message)
    if m:
        return _safe_name(m.group(1).lower())
    m = _FIRST_WORD.match(message)
    if m and m.group(1).lower() in _KNOWN_COMPONENTS:
        return m.group(1).lower()
    return "unknown"


def _redact(text: str) -> str:
    """Redacted text; whole-string drop if a secret hides behind invisibles."""
    folded = strip_invisible_nfkc(text)
    if folded != text and _SECRET_HINT.search(folded):
        return "[REDACTED]"
    out = redact_patterns(text, _ALL_PATTERNS)
    if out == "[REDACTED]":
        return out
    for pattern in _EXTRA_PATTERNS:
        out = re.sub(pattern, "[REDACTED]", out)
    return out


def _exemplar(message: str) -> str:
    rendered, _ = _escape_bounded(_redact(message), EXEMPLAR_CHARS)
    return rendered


def _fingerprint(message: str) -> str:
    """Group key: redacted, lowercased, ids/numbers/quoted spans folded."""
    text = _redact(message).lower()
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'#'", text)
    text = re.sub(r"\b[0-9a-f]{8,}\b", "#", text)
    text = re.sub(r"\d+(?:\.\d+)?", "#", text)
    text = re.sub(r"\s+", " ", text).strip()[:512]
    return _hash(text)


def _kind(text: str) -> str:
    for kind, pattern in _KIND_RES:
        if pattern.search(text):
            return kind
    return "other"


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _parse_stamp(date: str, time_: str, frac, tz):
    try:
        dt = datetime.strptime(f"{date} {time_}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    micros = int((frac or "0").ljust(6, "0"))
    dt = dt.replace(microsecond=micros, tzinfo=timezone.utc)
    if tz and tz != "Z":
        sign = 1 if tz[0] == "+" else -1
        digits = tz[1:].replace(":", "")
        offset = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
        if offset > timedelta(hours=23, minutes=59):
            return None
        dt -= sign * offset
    return dt.timestamp()


def _epoch(value):
    """Epoch seconds from a store/crash timestamp value, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if math.isfinite(value) and 0 <= value <= _MAX_TIMESTAMP:
            return float(value)
        return None
    if isinstance(value, str):
        m = _LOG_LINE.match(value.strip() + " INFO x")
        if m:
            return _parse_stamp(m.group("date"), m.group("time"),
                                m.group("frac"), m.group("tz"))
    return None


def parse_log_line(line):
    """Parse one ``SafeLogFormatter`` line, or return None if it isn't one.

    Returns ``{timestamp, level, component, message}`` with timestamp as
    epoch seconds (naive stamps read as UTC) or None for a bad clock.
    The message is the caller's own text, unredacted; ``build_log_digest``
    is the sharing-safe surface.
    """
    if isinstance(line, (bytes, bytearray)):
        line = bytes(line).decode("utf-8", "replace")
    if not isinstance(line, str):
        return None
    line = line.rstrip("\r\n")[:MAX_LINE_CHARS]
    m = _LOG_LINE.match(line)
    if m:
        stamp = _parse_stamp(m.group("date"), m.group("time"),
                             m.group("frac"), m.group("tz"))
        message = m.group("message")
        level = m.group("level")
    else:
        m = _UNKNOWN_TIME.match(line)
        if not m:
            return None
        stamp, message, level = None, m.group("message"), m.group("level")
    return {"timestamp": stamp,
            "level": _LEVELS.get(level.upper(), "UNKNOWN"),
            "component": _component(message),
            "message": message}


def _bounded_items(items, cap, stats):
    """Yield at most ``cap`` items; a str/bytes blob is split lazily."""
    if items is None:
        return
    if isinstance(items, (str, bytes, bytearray)):
        items = _split_lines(items)
    try:
        iterator = iter(items)
    except TypeError:
        stats["malformed_records"] += 1
        return
    count = 0
    for item in iterator:
        if count >= cap:
            stats["truncated_input"] = True
            return
        count += 1
        yield item


def _split_lines(blob):
    start, n = 0, len(blob)
    newline = b"\n" if isinstance(blob, (bytes, bytearray)) else "\n"
    while start < n:
        idx = blob.find(newline, start)
        if idx < 0:
            yield blob[start:]
            return
        yield blob[start:idx]
        start = idx + 1


def _check_cap(name, value, ceiling):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return min(value, ceiling)


def build_log_digest(log_lines=None, crash_records=None, store_errors=None,
                     *, max_lines=MAX_LINES, top=10,
                     max_components=MAX_COMPONENTS, max_groups=MAX_GROUPS):
    """Summarise log lines + crash records + store errors.  Writes nothing.

    ``log_lines``: iterable (or one blob) of ``SafeLogFormatter`` lines,
    str or bytes.  ``crash_records``: iterable of crashlog dicts or JSON
    lines.  ``store_errors``: iterable of ``Store.last_errors`` dicts
    (``model``/``at``/``error``).  Malformed items are counted, not raised.
    """
    max_lines = _check_cap("max_lines", max_lines, MAX_LINES)
    max_components = _check_cap("max_components", max_components,
                                MAX_COMPONENTS)
    max_groups = _check_cap("max_groups", max_groups, MAX_GROUPS)
    if isinstance(top, bool) or not isinstance(top, int):
        raise ValueError("top must be an integer")
    top = max(1, min(top, MAX_TOP))

    stats = {"truncated_input": False, "malformed_records": 0}
    by_source, by_level, by_component, by_kind = (Counter(), Counter(),
                                                  Counter(), Counter())
    groups: dict[str, dict] = {}
    seen_components: set[str] = set()
    first = last = None
    total = unparsed = blank = continuation = non_utf8 = 0
    component_overflow = group_overflow = 0

    def record(source, level, component, message, stamp):
        nonlocal first, last, total, component_overflow, group_overflow
        total += 1
        by_source[source] += 1
        by_level[level] += 1
        if component not in seen_components:
            if len(seen_components) >= max_components:
                component_overflow += 1
                component = "__other__"
            else:
                seen_components.add(component)
        by_component[component] += 1
        if stamp is not None:
            first = stamp if first is None else min(first, stamp)
            last = stamp if last is None else max(last, stamp)
        if level not in _FAILURE_LEVELS:
            return
        kind = _kind(message[:MAX_LINE_CHARS])
        by_kind[kind] += 1
        fingerprint = _fingerprint(message)
        group = groups.get(fingerprint)
        if group is None:
            if len(groups) >= max_groups:
                group_overflow += 1
                return
            group = groups[fingerprint] = {
                "fingerprint": fingerprint, "count": 0, "source": source,
                "level": level, "component": component, "error_kind": kind,
                "first_seen": stamp, "last_seen": stamp,
                "exemplar": _exemplar(message),
            }
        group["count"] += 1
        if stamp is not None:
            lo, hi = group["first_seen"], group["last_seen"]
            group["first_seen"] = stamp if lo is None else min(lo, stamp)
            group["last_seen"] = stamp if hi is None else max(hi, stamp)

    for item in _bounded_items(log_lines, max_lines, stats):
        if isinstance(item, (bytes, bytearray)):
            raw = bytes(item)[:MAX_LINE_CHARS]
            try:
                item = raw.decode("utf-8")
            except UnicodeDecodeError:
                non_utf8 += 1
                item = raw.decode("utf-8", "replace")
        if not isinstance(item, str):
            stats["malformed_records"] += 1
            continue
        if not item.strip():
            blank += 1
            continue
        if item[:1] in (" ", "\t"):  # indented traceback continuation
            continuation += 1
            continue
        parsed = parse_log_line(item)
        if parsed is None:
            unparsed += 1
            continue
        record("log", parsed["level"], parsed["component"],
               parsed["message"], parsed["timestamp"])

    for item in _bounded_items(crash_records, max_lines, stats):
        if isinstance(item, (bytes, bytearray)):
            item = bytes(item)[:MAX_LINE_CHARS].decode("utf-8", "replace")
        if isinstance(item, str):
            try:
                item = json.loads(item[:MAX_LINE_CHARS])
            except ValueError:
                stats["malformed_records"] += 1
                continue
        if not isinstance(item, dict):
            stats["malformed_records"] += 1
            continue
        lines = item.get("log_lines")
        tail = ""
        if isinstance(lines, list):
            tail = " ".join(str(x)[:512] for x in lines[-5:])
        message = " ".join(str(item.get(k) or "")[:128] for k in
                           ("result", "exit_code", "exit_status")) + " " + tail
        record("crash", "ERROR", _safe_name(item.get("unit")),
               message.strip(), _epoch(item.get("timestamp")))

    for item in _bounded_items(store_errors, max_lines, stats):
        if not isinstance(item, dict):
            stats["malformed_records"] += 1
            continue
        model = item.get("model")
        provider = model.split("/", 1)[0] if isinstance(model, str) else None
        error = item.get("error")
        record("store", "ERROR", _safe_name(provider),
               error[:MAX_LINE_CHARS] if isinstance(error, str) else "",
               _epoch(item.get("at")))

    ranked = sorted(
        groups.values(),
        key=lambda g: (-g["count"],
                       g["first_seen"] if g["first_seen"] is not None
                       else float("inf"),
                       g["fingerprint"]))[:top]
    for group in ranked:
        for key in ("first_seen", "last_seen"):
            group[key] = _iso(group[key]) if group[key] is not None else None

    def ordered(counter):
        return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))

    return {
        "total_events": total,
        "by_source": ordered(by_source),
        "by_level": ordered(by_level),
        "by_component": ordered(by_component),
        "by_error_kind": ordered(by_kind),
        "first_seen": _iso(first) if first is not None else None,
        "last_seen": _iso(last) if last is not None else None,
        "top_failures": ranked,
        "unparsed_lines": unparsed,
        "blank_lines": blank,
        "continuation_lines": continuation,
        "non_utf8_lines": non_utf8,
        "malformed_records": stats["malformed_records"],
        "truncated_input": stats["truncated_input"],
        "component_overflow": component_overflow,
        "group_overflow": group_overflow,
    }
