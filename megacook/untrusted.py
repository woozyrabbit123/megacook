from __future__ import annotations

# Delimiters mark fetched, tool or web content as data, not instructions.
BEGIN = "<<<MEGACOOK_UNTRUSTED_DATA"
END = "MEGACOOK_UNTRUSTED_DATA>>>"


def neutralize(text: str) -> str:
    """Strip delimiter sequences so untrusted text cannot close the wrapper."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    cleaned = text.replace("\x00", "")
    # Repeat until stable: nested or overlapping fragments must not reassemble.
    while True:
        next_text = cleaned.replace(BEGIN, "").replace(END, "")
        next_text = next_text.replace("<<<MEGACOOK_UNTRUSTED_DATA>>>", "")
        next_text = next_text.replace("<<<END_MEGACOOK_UNTRUSTED_DATA>>>", "")
        if next_text == cleaned:
            return cleaned
        cleaned = next_text


def wrap_untrusted(content, source="external") -> str:
    """Return content as clearly delimited data for prompt injection."""
    label = neutralize(str(source)).replace("\n", " ").strip() or "external"
    body = neutralize(content if isinstance(content, str) else json_text(content))
    return f"{BEGIN} source={label}\n{body}\n{END}"


def json_text(content) -> str:
    import json
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(content)


def wrap_tool_messages(messages):
    """Wrap tool-role message content; leave other roles unchanged."""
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
