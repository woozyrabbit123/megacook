import json

import pytest

from megacook.privacy import content_private
from megacook.sendtools import event_has_tool_calls, extract_recipients, is_send_tool

OR = "recursive/flint-v1.1:free"


def req(model="auto", messages=None, **kw):
    return {"model": model, "messages": messages or [{"role": "user", "content": "hi"}], **kw}


@pytest.mark.parametrize("name", [
    "slack_send_message", "telegram_send_message", "discord_send_message",
    "mcp__slack__send_message", "slack_post_message", "Gmail_Send_Email",
])
def test_namespaced_send_tool_names_are_caught(name):
    assert is_send_tool(name)


@pytest.mark.parametrize("name", ["read_message", "list_messages", "search_files", "get_email"])
def test_ordinary_tool_names_still_pass(name):
    assert not is_send_tool(name)


def test_sse_guard_decodes_escaped_keys():
    ev = b'data: {"choices": [{"index": 0, "delta": {"\\u0074ool_calls": [{"index": 0}]}}]}\n\n'
    assert event_has_tool_calls(ev)


def test_sse_guard_ignores_plain_content_mentioning_tool_calls():
    ev = b'data: {"choices": [{"index": 0, "delta": {"content": "the tool_calls field"}}]}\n\n'
    assert not event_has_tool_calls(ev)


def test_privacy_scans_tool_call_arguments(cfg):
    cfg["security"]["private_patterns"] = [r"secret-term"]
    body = req(messages=[{"role": "assistant", "tool_calls": [{
        "id": "c1", "type": "function",
        "function": {"name": "note", "arguments": json.dumps({"text": "my secret-term"})},
    }]}])
    assert content_private(body, cfg)


def test_privacy_scans_client_tool_schema(cfg):
    cfg["security"]["private_patterns"] = [r"secret-term"]
    body = req(tools=[{"type": "function", "function": {
        "name": "lookup", "description": "finds secret-term", "parameters": {"type": "object"},
    }}])
    assert content_private(body, cfg)


def test_recipient_paths_walk_lists(cfg):
    cfg["security"]["send_recipient_paths"] = {"*": ["recipients.email"]}
    args = {"recipients": [{"email": "owner@example.invalid"}, {"email": "outsider@example.invalid"}]}
    assert extract_recipients("send_message", args, cfg) == [
        "owner@example.invalid", "outsider@example.invalid"]


def test_cache_not_shared_across_roles(cfg, router, upstream, env):
    cfg["cache"]["enabled"] = True
    headers = {"X-Megacook-Agent": "tester"}
    router.complete(req("openrouter/" + OR), headers=headers, role="code")
    router.complete(req("openrouter/" + OR), headers=headers, role="research")
    assert len(upstream.calls) == 2
