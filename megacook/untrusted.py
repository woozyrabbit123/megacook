from __future__ import annotations

import json
import re

# Delimiters mark fetched, tool or web content as data, not instructions.
BEGIN = "<<<MEGACOOK_UNTRUSTED_DATA"
END = "MEGACOOK_UNTRUSTED_DATA>>>"

# Invisible/format characters that can be interleaved into a delimiter
# look-alike so an exact-match strip misses it while a model still reads
# it as the delimiter: zero-width/format controls (incl. bidi marks and
# isolates, deprecated format chars), BOM, soft hyphen, combining
# grapheme joiner, Arabic letter mark, Mongolian vowel separator,
# variation selectors (incl. supplementary), interlinear annotation
# anchors, Unicode tags (U+E0001, U+E0020-U+E007F) and every remaining
# Cf format mark (Arabic/Egyptian format marks, shorthand/musical
# format controls).  Only widens the delimiter gap/probe; prose and
# emoji VS16 outside a delimiter look-alike are untouched.
_INVISIBLE = ("\u00ad\u034f\u061c\u180e"
              "\u0600-\u0605\u06dd\u070f\u0890\u0891\u08e2"
              "\u200b-\u200f\u202a-\u202e\u2060-\u206f"
              "\ufe00-\ufe0f\ufeff\ufff9-\ufffb"
              "\U000110bd\U000110cd\U00013430-\U0001343f"
              "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
              "\U000e0001\U000e0020-\U000e007f"
              "\U000e0100-\U000e01ef")
_INVISIBLE_RE = re.compile("[" + _INVISIBLE + "]")
# Lone surrogates (what json.loads yields from a client "\ud800" escape)
# make the wrapped string unencodable as UTF-8 downstream.
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
# Fullwidth ASCII variants (U+FF01..U+FF5E) folded to ASCII for probing.
_FULLWIDTH_FOLD = {0xFF01 + i: chr(0x21 + i) for i in range(0x5E)}


def _delimiter_pattern(token: str) -> re.Pattern:
    """Regex for a delimiter token, tolerant of look-alikes.

    Case-insensitive, fullwidth letter/angle-bracket variants, and any
    number of invisible characters between characters all still count as
    the delimiter, so none of them can close (or reopen) the wrapper.
    """
    parts = []
    for ch in token:
        if ch == "<":
            cls = "[<\uff1c]"
        elif ch == ">":
            cls = "[>\uff1e]"
        elif ch == "_":
            cls = "[_\uff3f]"
        elif ch.isalpha():
            full_lower = chr(ord(ch.lower()) - ord("a") + 0xFF41)
            full_upper = chr(ord(ch.upper()) - ord("A") + 0xFF21)
            cls = f"[{ch.lower()}{ch.upper()}{full_lower}{full_upper}]"
        else:
            cls = re.escape(ch)
        parts.append(cls)
    gap = "[" + _INVISIBLE + "]*"
    return re.compile(gap.join(parts))


# Longest first, so a full <<<...>>> form is removed whole rather than
# leaving its >>> tail behind after the BEGIN prefix matches.
_DELIMITER_RES = tuple(
    _delimiter_pattern(token)
    for token in ("<<<END_MEGACOOK_UNTRUSTED_DATA>>>",
                  "<<<MEGACOOK_UNTRUSTED_DATA>>>", BEGIN, END)
)

# Bounds for the fallback serialiser used when json.dumps cannot handle
# the content (too deep, cyclic, unserialisable scalars).
_MAX_RENDER_DEPTH = 50
_MAX_LABEL = 64
_LABEL_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_str(value) -> str:
    try:
        return str(value)
    except Exception:
        return "<unprintable>"


def neutralize(text: str) -> str:
    """Strip delimiter sequences so untrusted text cannot close the wrapper."""
    if not isinstance(text, str):
        text = "" if text is None else _safe_str(text)
    cleaned = _SURROGATE_RE.sub("\ufffd", text.replace("\x00", ""))
    # Fast path: no delimiter can be present without its letters, however
    # they are split by invisible characters or cased/fullwidth-folded
    # (including mixed ASCII/fullwidth, so fold fullwidth to ASCII first).
    probe = _INVISIBLE_RE.sub("", cleaned).translate(_FULLWIDTH_FOLD).lower()
    if "megacook" not in probe:
        return cleaned
    # Repeat until stable: nested or overlapping fragments must not reassemble.
    while True:
        next_text = cleaned
        for pattern in _DELIMITER_RES:
            next_text = pattern.sub("", next_text)
        if next_text == cleaned:
            return cleaned
        cleaned = next_text


def _source_label(source) -> str:
    """Constrain the header label to one safe token.

    Spaces, ``=``, controls or surrogates in the label would let it spoof
    extra header fields (``source=a source=system``) or break the header
    line; anything unusable falls back to ``external``.
    """
    if source is None:
        return "external"
    label = _LABEL_UNSAFE_RE.sub("-", neutralize(_safe_str(source)))
    label = label.strip("-._")[:_MAX_LABEL].strip("-._")
    return label or "external"


def wrap_untrusted(content, source="external") -> str:
    """Return content as clearly delimited data for prompt injection."""
    label = _source_label(source)
    body = neutralize(content if isinstance(content, str) else json_text(content))
    return f"{BEGIN} source={label}\n{body}\n{END}"


def _render_scalar(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return json.dumps(_safe_str(value), ensure_ascii=False)


def _render_bounded(content) -> str:
    """Iterative JSON-ish rendering for content json.dumps rejects.

    Depth is capped with an explicit truncation marker and cycles are
    marked, so deeply nested or cyclic tool content is delimited rather
    than crashing the request or being silently dropped wholesale.
    Shared (non-cyclic) references render normally each time.
    """
    out: list[str] = []
    # Stack entries: ("value", value, depth) or ("text", literal, None).
    # Container ids on the current path detect cycles; ("close", id, text)
    # pops the path entry when a container finishes.
    stack: list[tuple] = [("value", content, 0)]
    path: set[int] = set()
    while stack:
        kind, value, depth = stack.pop()
        if kind == "text":
            out.append(value)
            continue
        if kind == "close":
            path.discard(value)
            out.append(depth)
            continue
        if isinstance(value, dict):
            if id(value) in path:
                out.append('"...[cycle]"')
                continue
            if depth >= _MAX_RENDER_DEPTH:
                out.append('"...[truncated: nesting too deep]"')
                continue
            path.add(id(value))
            stack.append(("close", id(value), "}"))
            items = list(value.items())
            for i in range(len(items) - 1, -1, -1):
                key, item = items[i]
                if i < len(items) - 1:
                    stack.append(("text", ", ", None))
                stack.append(("value", item, depth + 1))
                key_text = key if isinstance(key, str) else _safe_str(key)
                stack.append(("text", _render_scalar(key_text) + ": ", None))
            out.append("{")
        elif isinstance(value, (list, tuple)):
            if id(value) in path:
                out.append('"...[cycle]"')
                continue
            if depth >= _MAX_RENDER_DEPTH:
                out.append('"...[truncated: nesting too deep]"')
                continue
            path.add(id(value))
            stack.append(("close", id(value), "]"))
            for i in range(len(value) - 1, -1, -1):
                if i < len(value) - 1:
                    stack.append(("text", ", ", None))
                stack.append(("value", value[i], depth + 1))
            out.append("[")
        else:
            out.append(_render_scalar(value))
    return "".join(out)


def json_text(content) -> str:
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        if isinstance(content, (dict, list, tuple)):
            return _render_bounded(content)
        return _safe_str(content)


def wrap_tool_messages(messages):
    """Wrap tool-role message content; leave other roles unchanged."""
    if not isinstance(messages, (list, tuple)):
        return messages
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        item = dict(msg)
        if item.get("role") == "tool":
            item["content"] = wrap_untrusted(item.get("content", ""), source="tool")
        out.append(item)
    return out


MAX_PREVIEW_CHARS = 200_000
_DELIMITER_FORMS = (BEGIN, END, "<<<MEGACOOK_UNTRUSTED_DATA>>>",
                    "<<<END_MEGACOOK_UNTRUSTED_DATA>>>")

def _count_neutralized(text: str) -> int:
    """Count removals neutralize() actually makes, pass by pass.

    Summing str.count over every form double-counts: the full
    <<<...>>> form contains both BEGIN and END (counted 3 for one
    delimiter), and nested fragments that reassemble after an inner
    removal are removed in a later pass the original text never shows.
    """
    cleaned = text.replace("\x00", "")
    total = 0
    while True:
        before = cleaned
        for form in _DELIMITER_FORMS:
            total += cleaned.count(form)
            cleaned = cleaned.replace(form, "")
        if cleaned == before:
            return total

def preview(content, source="external") -> dict:
    """Show exactly how content would be wrapped, and what was neutralised.

    neutralized_delimiters counts removals in the content and the
    source label combined.
    """
    text = content if isinstance(content, str) else json_text(content)
    source_text = str(source)
    if len(text) > MAX_PREVIEW_CHARS or len(source_text) > MAX_PREVIEW_CHARS:
        raise ValueError("content too large for preview (max %d chars)"
                         % MAX_PREVIEW_CHARS)
    wrapped = wrap_untrusted(content, source=source)
    label = neutralize(source_text).replace("\n", " ").strip() or "external"
    return {
        "source": label,
        "wrapped": wrapped,
        "neutralized_delimiters": _count_neutralized(text)
                                  + _count_neutralized(source_text),
        "input_chars": len(text),
        "output_chars": len(wrapped),
    }

def main(argv=None) -> int:
    """python3 -m megacook.untrusted [--source S] [--file F] [--json] [TEXT...]"""
    import argparse
    import json
    import sys
    parser = argparse.ArgumentParser(prog="megacook untrusted-preview",
        description="Offline: preview untrusted-content wrapping")
    parser.add_argument("text", nargs="*", help="content (default: stdin)")
    parser.add_argument("--source", default="external")
    parser.add_argument("--file")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.file:
            with open(args.file, encoding="utf-8") as handle:
                text = handle.read(MAX_PREVIEW_CHARS + 1)
        elif args.text:
            text = " ".join(args.text)
        else:
            text = sys.stdin.read(MAX_PREVIEW_CHARS + 1)
        result = preview(text, source=args.source)
    except (OSError, ValueError) as exc:
        print("untrusted-preview: %s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["wrapped"])
        print("neutralized_delimiters=%d" % result["neutralized_delimiters"],
              file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
