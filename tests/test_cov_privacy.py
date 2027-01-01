"""Behavioural coverage for megacook.privacy helpers and redaction paths."""
from __future__ import annotations

import json

import pytest

from megacook import privacy
from megacook.privacy import (
    agent_identity,
    content_private,
    content_source_label,
    load_denylist,
    message_texts,
    no_personal_context_ok,
    outbound_texts,
    personal_source_markers,
    redact_messages,
    redact_patterns,
    redact_text,
    redact_tools,
    tagged_private,
    tools_text,
    training_data_ok,
)


def test_load_denylist_reads_file_skipping_comments_and_blanks(cfg, tmp_path):
    denylist = tmp_path / "deny.txt"
    denylist.write_text("# ignore me\n\nalpha\n  longer-term  \n")
    cfg["security"]["redact_denylist"] = ["beta"]
    cfg["security"]["redact_denylist_file"] = str(denylist)

    terms = load_denylist(cfg)

    # Longest first so overlapping terms redact completely.
    assert terms == ["longer-term", "alpha", "beta"]
    assert "# ignore me" not in terms
    body = {"messages": [{"role": "user", "content": "please keep LONGER-TERM private"}]}
    assert content_private(body, cfg) is True
    assert content_private({"messages": [{"role": "user", "content": "public text"}]}, cfg) is False


def test_message_texts_reads_function_call_name_and_arguments():
    messages = [
        {"function_call": {"name": "lookup", "arguments": '{"q": "x"}'}},
        {"function_call": {"name": 42, "arguments": None}},
    ]
    assert message_texts(messages) == ["lookup", '{"q": "x"}']


def test_tools_text_falls_back_to_str_for_unserialisable_tools():
    tools = [{"type": "function", "default": {1, 2}}]
    emoji = tools_text([{"type": "function", "description": "caf\u00e9"}])
    assert '"description": "caf\u00e9"' in emoji
    assert tools_text(tools) == str(tools)


@pytest.mark.parametrize(
    "body",
    [
        {"metadata": {"classification": "private"}},
        {"metadata": {"trust": "internal"}},
        {"metadata": {"private": True}},
    ],
)
def test_tagged_private_honours_private_body_metadata(body):
    assert tagged_private(body, None) is True


def test_tagged_private_ignores_public_metadata():
    body = {"metadata": {"trust": "public", "classification": "public", "private": False}}
    assert tagged_private(body, None) is False
    assert tagged_private({"metadata": {"trust": "public"}}, {"X-Megacook-Trust": "public"}) is False


def test_content_private_rejects_configured_private_markers(cfg):
    cfg["security"]["private_markers"] = ["Red Alert"]
    private_body = {"messages": [{"role": "user", "content": "this is RED ALERT material"}]}
    public_body = {"messages": [{"role": "user", "content": "ordinary helper prompt"}]}
    assert content_private(private_body, cfg) is True
    assert content_private(public_body, cfg) is False


def test_content_source_label_reads_header_and_metadata_fallbacks():
    assert content_source_label(
        {"metadata": {"content_source": "Public-Doc"}}, None
    ) == "public_doc"
    assert content_source_label(
        {"metadata": {"source_label": "Code"}}, None
    ) == "code"
    assert content_source_label(
        {"metadata": {"content_source": "ignored"}},
        {"X-Megacook-Content-Source": "Technical"},
    ) == "technical"
    assert content_source_label({}, None) == ""


def test_personal_source_markers_reads_metadata_strings_lists_and_memory():
    body = {
        "metadata": {
            "source_markers": "Email, Personal-Data, ",
            "sources": ["memory-derived", "web"],
            "content_markers": " Chat ",
            "memory_derived": True,
        }
    }
    found = personal_source_markers(body, {"X-Megacook-Sources": "Tool, Public-Doc"})
    assert found == {
        "email",
        "personal_data",
        "memory_derived",
        "web",
        "chat",
        "memory",
        "tool",
        "public_doc",
    }


def test_no_personal_context_ok_rejects_unknown_source_markers(cfg):
    headers = {"X-Megacook-Content-Source": "code"}
    unknown = {
        "messages": [{"role": "user", "content": "def f(): return 1"}],
        "metadata": {"source_markers": "mystery"},
    }
    allowed = {
        "messages": [{"role": "user", "content": "def f(): return 1"}],
        "metadata": {"source_markers": "code"},
    }
    assert no_personal_context_ok(unknown, headers, cfg, "public") is False
    assert no_personal_context_ok(allowed, headers, cfg, "public") is True


def test_outbound_value_text_falls_back_to_str_for_unserialisable_values():
    value = {1, 2}
    assert privacy._outbound_value_text(value) == str(value)
    assert privacy._outbound_value_text(None) == ""
    assert privacy._outbound_value_text("text") == "text"
    texts = outbound_texts({
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"weird": {1, 2}},
    })
    assert any("weird" in text for text in texts)


def test_outbound_texts_handles_non_dict_body_and_mixed_messages():
    assert outbound_texts(None) == []
    assert outbound_texts("plain prompt") == ["plain prompt"]
    assert "raw-entry" in outbound_texts({"messages": [{"role": "user", "content": "hi"}, "raw-entry"]})
    mapping = outbound_texts({"messages": {"role": "user", "content": "mapping-text"}})
    assert any("mapping-text" in text for text in mapping)


def test_training_data_ok_scans_non_dict_messages(cfg):
    headers = {"X-Megacook-Content-Source": "code"}
    assert training_data_ok({"messages": ["print hello"]}, headers, cfg, "public") is True
    bearer_text = "Bea" + "rer " + "A" * 24
    blocked = training_data_ok(
        {"messages": [bearer_text]}, headers, cfg, "public"
    )
    assert blocked is False


def test_training_data_ok_allows_body_with_no_messages_but_refuses_empty_content(cfg):
    headers = {"X-Megacook-Content-Source": "code"}
    assert training_data_ok({}, headers, cfg, "public") is True
    empty = {"messages": [{"role": "user", "content": None}]}
    assert training_data_ok(empty, headers, cfg, "public") is False


def test_agent_identity_prefers_header_then_metadata_then_anonymous():
    assert agent_identity({}, {"X-Megacook-Agent": "  sentinel  "}) == "sentinel"
    assert agent_identity({"metadata": {"agent": "meta-agent"}}, None) == "meta-agent"
    assert agent_identity({"metadata": {"agent_id": "  id-bot "}}, None) == "id-bot"
    assert agent_identity({"metadata": {}}, None) == "anonymous"
    assert agent_identity({}, None) == "anonymous"


def test_redact_text_ignores_empty_terms_and_patterns_ignores_non_string_text():
    assert redact_text("a secret b", ["", "secret"]) == "a [REDACTED] b"
    assert redact_patterns(123, ["x"]) == 123


def test_redact_messages_and_tools_apply_regex_patterns():
    patterns = [r"REF-\d{4}"]
    messages = [{"role": "user", "content": "ticket REF-1234 open"}]
    out = redact_messages(messages, [], patterns)
    assert out[0]["content"] == "ticket [REDACTED] open"
    assert messages[0]["content"] == "ticket REF-1234 open"
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "ticket REF-1234",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "see REF-1234"}
                },
            },
        },
    }]
    out_tools = redact_tools(tools, [], patterns)
    fn = out_tools[0]["function"]
    assert fn["name"] == "lookup"
    assert fn["description"] == "ticket [REDACTED]"
    assert fn["parameters"]["properties"]["note"]["description"] == "see [REDACTED]"


def test_redact_messages_returns_input_when_no_terms_or_patterns():
    messages = [{"role": "user", "content": "secret"}]
    assert redact_messages(messages, [], None) is messages


def test_redact_messages_redacts_structured_content_tool_calls_and_function_call():
    messages = [
        "raw entry",
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "secret token", "cache": True},
                "plain secret",
                7,
            ],
            "tool_calls": [
                {"id": "1", "function": {"name": "lookup", "arguments": '{"q":"secret"}'}},
                "non-dict-call",
            ],
            "function_call": {"name": "legacy", "arguments": "arg secret"},
        },
        {"role": "user", "content": "plain secret"},
    ]
    out = redact_messages(messages, ["secret"], None)

    assert out[0] == "raw entry"
    content = out[1]["content"]
    assert content[0] == {"type": "text", "text": "[REDACTED] token", "cache": True}
    assert content[1] == "plain [REDACTED]"
    assert content[2] == 7
    assert out[1]["tool_calls"][0]["function"]["name"] == "lookup"
    assert out[1]["tool_calls"][0]["function"]["arguments"] == '{"q":"[REDACTED]"}'
    assert out[1]["tool_calls"][1] == "non-dict-call"
    assert out[1]["function_call"] == {"name": "legacy", "arguments": "arg [REDACTED]"}
    assert out[2]["content"] == "plain [REDACTED]"
    # Original input is not mutated.
    assert messages[1]["content"][0]["text"] == "secret token"


def test_redact_tools_redacts_content_but_preserves_dispatch_keys_and_non_strings():
    tools = [{
        "type": "function",
        "function": {
            "name": "secret_tool",
            "description": "lookup secret record",
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {
                        "type": "string",
                        "description": "secret query",
                        "default": "secret",
                        "maxLength": 10,
                    }
                },
                "required": ["q"],
            },
        },
    }]
    out = redact_tools(tools, ["secret"], None)
    fn = out[0]["function"]
    assert fn["name"] == "secret_tool"
    assert fn["description"] == "lookup [REDACTED] record"
    assert fn["parameters"]["type"] == "object"
    prop = fn["parameters"]["properties"]["q"]
    assert prop["type"] == "string"
    assert prop["description"] == "[REDACTED] query"
    assert prop["default"] == "[REDACTED]"
    assert prop["maxLength"] == 10
    assert fn["parameters"]["required"] == ["q"]
    assert redact_tools("schema", ["secret"]) == "schema"
    assert json.dumps(out) == json.dumps(redact_tools(tools, ["secret"], None))
