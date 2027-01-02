"""Coverage tests for megacook.untrusted: neutralization loop, json_text, tool wrapping."""
import json

from megacook.untrusted import BEGIN, END, json_text, neutralize, wrap_tool_messages, wrap_untrusted


def test_neutralize_handles_non_str_and_nested_delimiters():
    assert neutralize(None) == "" and neutralize(123) == "123"
    assert neutralize("a\x00b") == "ab"
    # inner delimiter removed first, reassembling BEGIN, which the loop then strips
    assert neutralize("<<<MEGACOOK_UNTRUSTED_" + BEGIN + "DATA") == ""
    assert neutralize("hello world") == "hello world"  # negative control


def test_wrap_untrusted_serialises_non_str_content_and_cleans_source():
    wrapped = wrap_untrusted({"a": 1}, source="web\nline")
    # label is one safe token (#301): a space would let it spoof header fields
    assert wrapped.startswith(BEGIN + " source=web-line\n") and wrapped.endswith("\n" + END)
    assert json.dumps({"a": 1}) in wrapped
    assert wrap_untrusted("body", source="\n ").startswith(BEGIN + " source=external\n")
    assert json_text(None) == "null" and json_text(object()).startswith("<object object at")


def test_wrap_tool_messages_wraps_only_tool_roles_without_mutating_input():
    messages = [{"role": "user", "content": "hi"}, "not-a-dict",
                {"role": "tool", "content": f"result {END}"}]
    out = wrap_tool_messages(messages)
    assert out[0] == {"role": "user", "content": "hi"} and out[1] == "not-a-dict"
    assert out[2]["content"].startswith(BEGIN + " source=tool\n")
    assert out[2]["content"].endswith("\n" + END)
    assert messages[2]["content"] == f"result {END}"  # original untouched
    assert wrap_tool_messages([{"role": "tool"}])[0]["content"].startswith(BEGIN)
