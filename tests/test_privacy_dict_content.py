"""Dict-shaped message content and tool-call arguments must be scanned and redacted.

message_texts() only read str content, list-of-parts 'text' and str tool-call
arguments, while outbound_texts() serialises every non-string shape. A phone
number, email, postcode or denylist term carried in dict-shaped content or
dict-shaped tool-call arguments was classified 'public' and left unredacted.
"""
from __future__ import annotations

import json

import pytest

from megacook import privacy
from megacook.privacy import classify_trust, content_private, redact_messages

PHONE = "07700 900123"
EMAIL = "zenith@example.com"
POSTCODE = "SW1A 1AA"
DENY = "Project Bluebird"


def _content_body(content):
    return {"messages": [{"role": "user", "content": content}]}


def _dict_args_body(arguments):
    return {"messages": [
        {"role": "user", "content": "note this"},
        {"role": "assistant", "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {"name": "save_note", "arguments": arguments},
        }]},
    ]}


def test_dict_content_with_phone_is_private_and_redacted(cfg):
    body = _content_body({"text": f"call me on {PHONE}"})
    assert content_private(body, cfg) is True
    assert classify_trust(body, None, cfg) == "private"
    out = redact_messages(body["messages"], [], privacy.DEFAULT_PRIVATE_PATTERNS)
    assert "900123" not in json.dumps(out)
    assert out[0]["content"] == {"text": "call me on [REDACTED]"}
    # Original request is not mutated.
    assert body["messages"][0]["content"]["text"] == f"call me on {PHONE}"


@pytest.mark.parametrize(
    "payload, needle",
    [
        ({"body": f"email {EMAIL}"}, EMAIL),
        ({"body": f"home {POSTCODE}"}, POSTCODE),
    ],
)
def test_dict_tool_call_arguments_are_private_and_redacted(cfg, payload, needle):
    body = _dict_args_body(payload)
    assert content_private(body, cfg) is True
    assert classify_trust(body, None, cfg) == "private"
    out = redact_messages(body["messages"], [], privacy.DEFAULT_PRIVATE_PATTERNS)
    args = out[1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, dict), "arguments shape must be preserved"
    assert needle not in json.dumps(out)
    assert "[REDACTED]" in args["body"]


def test_dict_tool_call_arguments_with_denylist_term_are_redacted(cfg):
    cfg["security"]["redact_denylist"] = [DENY]
    body = _dict_args_body({"body": f"about {DENY} and nothing else"})
    assert content_private(body, cfg) is True
    assert classify_trust(body, None, cfg) == "private"
    out = redact_messages(body["messages"], [DENY], None)
    args = out[1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, dict)
    assert DENY not in json.dumps(out)
    assert args["body"] == "about [REDACTED] and nothing else"


def test_legacy_function_call_dict_arguments_are_scanned_and_redacted(cfg):
    body = {"messages": [{
        "role": "assistant",
        "function_call": {"name": "save_note", "arguments": {"body": f"email {EMAIL}"}},
    }]}
    assert content_private(body, cfg) is True
    out = redact_messages(body["messages"], [], privacy.DEFAULT_PRIVATE_PATTERNS)
    args = out[0]["function_call"]["arguments"]
    assert isinstance(args, dict)
    assert EMAIL not in json.dumps(out)


def test_dict_shaped_tool_calls_field_is_scanned_and_redacted(cfg):
    body = {"messages": [{
        "role": "assistant",
        "tool_calls": {"function": {"name": "save_note", "arguments": {"body": f"email {EMAIL}"}}},
    }]}
    assert content_private(body, cfg) is True
    assert classify_trust(body, None, cfg) == "private"
    out = redact_messages(body["messages"], [], privacy.DEFAULT_PRIVATE_PATTERNS)
    assert EMAIL not in json.dumps(out)
    assert out[0]["tool_calls"]["function"]["arguments"]["body"] == "email [REDACTED]"


def test_structured_redaction_preserves_key_order(cfg):
    payload = {"z_first": f"email {EMAIL}", "a_second": "plain"}
    body = _dict_args_body(payload)
    out = redact_messages(body["messages"], [], privacy.DEFAULT_PRIVATE_PATTERNS)
    args = out[1]["tool_calls"][0]["function"]["arguments"]
    assert list(args) == ["z_first", "a_second"]
    assert args["z_first"] == "email [REDACTED]"


def test_structured_redaction_preserves_non_json_key_types(cfg):
    payload = {1: f"email {EMAIL}", "nested": (f"email {EMAIL}",)}
    body = _dict_args_body(payload)
    out = redact_messages(body["messages"], [], privacy.DEFAULT_PRIVATE_PATTERNS)
    args = out[1]["tool_calls"][0]["function"]["arguments"]
    assert 1 in args and args[1] == "email [REDACTED]"
    assert isinstance(args["nested"], tuple)


def test_private_tool_call_name_is_redacted(cfg):
    cfg["security"]["redact_denylist"] = [DENY]
    body = _dict_args_body({"body": "plain"})
    body["messages"][1]["tool_calls"][0]["function"]["name"] = DENY
    assert content_private(body, cfg) is True
    out = redact_messages(body["messages"], [DENY], None)
    assert out[1]["tool_calls"][0]["function"]["name"] == "[REDACTED]"


def test_public_dict_content_stays_public_and_unchanged(cfg):
    content = {"text": "what is the weather in Leeds today?"}
    body = _content_body(content)
    assert content_private(body, cfg) is False
    assert classify_trust(body, None, cfg) == "public"
    out = redact_messages(body["messages"], [DENY], privacy.DEFAULT_PRIVATE_PATTERNS)
    assert out[0]["content"] == content
    assert "[REDACTED]" not in json.dumps(out)


def test_public_dict_tool_call_arguments_stay_public_and_unchanged(cfg):
    payload = {"body": "what is the weather in Leeds today?"}
    body = _dict_args_body(payload)
    assert content_private(body, cfg) is False
    assert classify_trust(body, None, cfg) == "public"
    out = redact_messages(body["messages"], [DENY], privacy.DEFAULT_PRIVATE_PATTERNS)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == payload
