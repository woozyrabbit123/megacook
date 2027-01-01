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
