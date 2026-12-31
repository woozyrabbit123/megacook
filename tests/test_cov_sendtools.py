"""Behavioural coverage for megacook.sendtools (outbound send-tool guard helpers)."""
from __future__ import annotations

import json
import logging

import pytest

from megacook import sendtools
from megacook.sendguard import SendGuardError

OWNER = "owner@example.invalid"


def base_cfg(tmp_path, **security):
    sec = {"kill_switch_path": str(tmp_path / "kill-switch")}
    sec.update(security)
    return {"security": sec, "sendguard": {"owner_email": OWNER}}


# ------------------------------------------------------------ name matching


def test_is_send_tool_rejects_empty_non_string_and_ignores_bad_patterns():
    for bad in ("", "   ", None, 42, ["gmail_send"]):
        assert sendtools.is_send_tool(bad) is False
    # non-string entries in a configured pattern list are skipped, not fatal
    assert sendtools.is_send_tool("send_mail", configured=[None, 7, "send_*"]) is True
    assert sendtools.is_send_tool("read_file", configured=[None, 7]) is False
    # namespaced send tools are caught through the tail
    assert sendtools.is_send_tool("mcp__slack__send_message") is True
    assert sendtools.is_send_tool("mcp__slack__read_history") is False


def test_tool_name_and_tool_names_from_message_shapes():
    assert sendtools.tool_name("not-a-dict") == ""
    assert sendtools.tool_name({"name": "flat_name"}) == "flat_name"
    assert sendtools.tool_name({"function": {"name": "wrapped"}}) == "wrapped"
    assert sendtools.tool_name({"function": "not-a-dict", "name": 5}) == ""

    assert sendtools.tool_names_from_message("nope") == []
    names = sendtools.tool_names_from_message({
        "tool_calls": [
            {"function": {"name": "gmail_send"}},
            "bad-call",
            {"name": "flat_call"},
        ],
        "function_call": {"name": "send_mail"},
    })
    assert names == ["gmail_send", "flat_call", "send_mail"]


def test_find_send_tools_walks_message_and_delta_and_skips_bad_choices():
    assert sendtools.find_send_tools("not-a-dict") == []
    assert sendtools.find_send_tools({"choices": ["bad-choice"]}) == []
    body = {"choices": [
        {"message": {"tool_calls": [
            {"function": {"name": "gmail_send"}},
            {"function": {"name": "read_file"}},
        ]}},
        {"delta": {"tool_calls": [{"function": {"name": "slack_send_message"}}]}},
        {"delta": {"content": "plain text"}},
    ]}
    found = sendtools.find_send_tools(body)
    assert found == ["gmail_send", "slack_send_message"]


def test_request_has_send_tools_handles_bad_bodies_and_non_send_tools():
    assert sendtools.request_has_send_tools("not-a-dict", None) is False
    assert sendtools.request_has_send_tools({"tools": "not-a-list"}, None) is False
    assert sendtools.request_has_send_tools({"tools": ["bad", {"name": "read_file"}]}, None) is False
    assert sendtools.request_has_send_tools(
        {"tools": [{"function": {"name": "read_file"}}]}, None) is False
    assert sendtools.request_has_send_tools(
        {"tools": [{"function": {"name": "gmail_send"}}]}, None) is True
    assert sendtools.request_has_send_tools(
        {"tools": [{"name": "publish_post"}]}, None) is True


# -------------------------------------------------------------- recipients


def test_recipient_paths_for_filters_invalid_paths_and_falls_back_to_defaults(tmp_path):
    cfg = base_cfg(tmp_path, send_recipient_paths={
        "gmail_*": ["to", "", 42, "cc"],
        "*": ["recipient", None, "email"],
    })
    assert sendtools.recipient_paths_for("gmail_send", cfg) == ["to", "cc"]
    assert sendtools.recipient_paths_for("other_tool", cfg) == ["recipient", "email"]

    # no table at all -> defaults; empty star list -> defaults too
    assert sendtools.recipient_paths_for("x", {}) == list(sendtools.DEFAULT_RECIPIENT_PATHS)
    assert sendtools.recipient_paths_for(
        "x", {"security": {"send_recipient_paths": {"*": []}}}
    ) == list(sendtools.DEFAULT_RECIPIENT_PATHS)
    # a non-dict table is ignored, defaults apply
    assert sendtools.recipient_paths_for(
        "x", {"security": {"send_recipient_paths": ["to"]}}
    ) == list(sendtools.DEFAULT_RECIPIENT_PATHS)


def test_extract_recipients_reads_strings_nested_lists_and_reports_errors(tmp_path):
    cfg = base_cfg(tmp_path)
    # single string value
    assert sendtools.extract_recipients("gmail_send", {"to": OWNER}, cfg) == [OWNER]
    # JSON-encoded string arguments, nested list/tuple values
    args = json.dumps({"to": [OWNER, ["second@example.invalid"]], "cc": None})
    assert sendtools.extract_recipients("gmail_send", args, cfg) == [
        OWNER, "second@example.invalid"]

    with pytest.raises(SendGuardError, match="recipient field must be a string or list"):
        sendtools.extract_recipients("gmail_send", {"to": 42}, cfg)
    # _values flattens nested list/tuple containers recursively
    assert sendtools._values(["a", ("b", ["c"])]) == ["a", "b", "c"]
    assert sendtools._values(None) == [] and sendtools._values("") == []
    with pytest.raises(SendGuardError, match="string or list"):
        sendtools._values(42)
    with pytest.raises(SendGuardError, match="not valid JSON"):
        sendtools.extract_recipients("gmail_send", "{broken", cfg)
    with pytest.raises(SendGuardError, match="must be a JSON object"):
        sendtools.extract_recipients("gmail_send", ["not", "an", "object"], cfg)
    with pytest.raises(SendGuardError, match="no recognisable recipient field"):
        sendtools.extract_recipients("gmail_send", {"subject": "hi"}, cfg)
    # an explicitly empty recipient counts as "field seen but no addresses"
    with pytest.raises(SendGuardError, match="no recognisable recipient field"):
        sendtools.extract_recipients("gmail_send", {"to": ""}, cfg)


def test_owner_address_env_overrides_config_and_falls_back_when_blank(tmp_path):
    cfg = base_cfg(tmp_path)
    assert sendtools.owner_address(cfg, {"MEGACOOK_OWNER_EMAIL": " env@example.invalid "}) == \
        "env@example.invalid"
    assert sendtools.owner_address(cfg, {"MEGACOOK_OWNER_EMAIL": "   "}) == OWNER
    assert sendtools.owner_address(cfg, None) == OWNER
    cfg2 = {"sendguard": {"owner_email_env": "CUSTOM_OWNER"}}
    assert sendtools.owner_address(cfg2, {"CUSTOM_OWNER": "c@example.invalid"}) == \
        "c@example.invalid"
    assert sendtools.owner_address({"sendguard": {}}, {}) == ""


def test_check_send_call_kill_switch_missing_owner_owner_and_outsider(tmp_path):
    cfg = base_cfg(tmp_path)
    args = {"to": OWNER, "subject": "hi"}
    assert sendtools.check_send_call("gmail_send", args, cfg, {}) is None
    # plus-addressing policy "strip" lets owner+tag through, "exact" refuses
    cfg_strip = base_cfg(tmp_path, **{}) | {"sendguard": {
        "owner_email": OWNER, "plus_addressing": "strip"}}
    assert sendtools.check_send_call(
        "gmail_send", {"to": "owner+tag@example.invalid"}, cfg_strip, {}) is None
    assert sendtools.check_send_call(
        "gmail_send", {"to": "owner+tag@example.invalid"}, cfg, {}) == \
        "recipient is not the configured owner"

    outsider = sendtools.check_send_call(
        "gmail_send", {"to": "someone@else.invalid"}, cfg, {})
    assert outsider == "recipient is not the configured owner"

    no_owner = sendtools.check_send_call(
        "gmail_send", args, {"security": {"kill_switch_path": str(tmp_path / "ks")}}, {})
    assert no_owner == "owner address is not configured"

    # malformed recipient returns the guard error text
    bad = sendtools.check_send_call("gmail_send", {"to": 42}, cfg, {})
    assert "string or list" in bad

    # kill switch file blocks before any recipient inspection
    ks = tmp_path / "kill"
    ks.write_text("", encoding="utf-8")
    killed = sendtools.check_send_call("gmail_send", args, {
        "security": {"kill_switch_path": str(ks)},
        "sendguard": {"owner_email": OWNER},
    }, {})
    assert killed == "kill switch blocks send-type tool calls"


# --------------------------------------------------------- completion guard


def test_enforce_completion_skips_inapplicable_objects_and_policies(tmp_path):
    cfg = base_cfg(tmp_path)
    assert sendtools.enforce_completion("not-a-dict", cfg, {}, set()) == "not-a-dict"
    obj_no_choices = {"id": "x"}
    assert sendtools.enforce_completion(obj_no_choices, cfg, {}, set()) is obj_no_choices
    obj_bad_choices = {"choices": "nope"}
    assert sendtools.enforce_completion(obj_bad_choices, cfg, {}, set()) is obj_bad_choices

    off_cfg = base_cfg(tmp_path, send_tool_policy="off")
    body = {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "gmail_send", "arguments": '{"to": "outside@evil.invalid"}'}}]}}]}
    assert sendtools.enforce_completion(body, off_cfg, {}, set()) is body

    # non-dict choice and non-dict message are passed over untouched
    mixed = {"choices": ["bad-choice", {"message": "not-a-dict"}]}
    out = sendtools.enforce_completion(mixed, cfg, {}, set())
    assert out["choices"][0] == "bad-choice"
    assert out["choices"][1]["message"] == "not-a-dict"


def test_enforce_completion_keeps_non_send_calls_and_sets_refusal_content(tmp_path):
    cfg = base_cfg(tmp_path)
    alerts = set()
    body = {"choices": [{"index": 0, "message": {"tool_calls": [
        {"function": {"name": "read_file", "arguments": "{}"}},
        {"function": {"name": "gmail_send",
                      "arguments": '{"to": "outside@evil.invalid"}'}},
    ]}}]}
    out = sendtools.enforce_completion(body, cfg, {}, alerts)
    choice = out["choices"][0]
    kept = choice["message"]["tool_calls"]
    assert [c["function"]["name"] for c in kept] == ["read_file"]
    # content was empty: refusal text is inserted, finish_reason left alone
    assert choice["message"]["content"] == sendtools.REFUSAL
    assert "finish_reason" not in choice
    assert len(alerts) == 1

    # a kept tool call plus existing text: refusal is alerted but content and
    # finish_reason are not replaced
    alerts2 = set()
    body2 = {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "content": "here is my answer",
        "tool_calls": [
            {"function": {"name": "gmail_send",
                          "arguments": '{"to": "outside@evil.invalid"}'}},
            {"function": {"name": "read_file", "arguments": "{}"}},
        ],
    }}]}
    out2 = sendtools.enforce_completion(body2, cfg, {}, alerts2)
    msg2 = out2["choices"][0]["message"]
    assert [c["function"]["name"] for c in msg2["tool_calls"]] == ["read_file"]
    assert msg2["content"] == "here is my answer"
    assert out2["choices"][0]["finish_reason"] == "tool_calls"
    assert len(alerts2) == 1


def test_enforce_completion_refuses_function_call_and_allows_owner_send(tmp_path):
    cfg = base_cfg(tmp_path)
    alerts = set()
    body = {"choices": [{"index": 0, "message": {
        "function_call": {"name": "send_mail",
                          "arguments": '{"to": "outside@evil.invalid"}'}}}]}
    out = sendtools.enforce_completion(body, cfg, {}, alerts)
    choice = out["choices"][0]
    assert "function_call" not in choice["message"]
    assert choice["message"]["content"] == sendtools.REFUSAL
    assert choice["finish_reason"] == "stop"

    # owner-addressed call is kept untouched
    alerts2 = set()
    good = {"choices": [{"index": 0, "message": {"tool_calls": [
        {"function": {"name": "gmail_send",
                      "arguments": json.dumps({"to": OWNER})}}]}}]}
    out2 = sendtools.enforce_completion(good, cfg, {}, alerts2)
    assert out2 is good
    assert alerts2 == set()


def test_alert_deduplicates_by_normalized_name_and_reason(caplog):
    alerts = set()
    with caplog.at_level(logging.WARNING, logger="megacook"):
        sendtools.alert(alerts, "Gmail-Send", "recipient is not the configured owner")
        sendtools.alert(alerts, "gmail_send", "recipient is not the configured owner")
        sendtools.alert(alerts, "gmail_send", "different reason")
    assert len(alerts) == 2
    assert sum("send-tool refused" in r.message for r in caplog.records) == 2


# ---------------------------------------------------------- stream handling


def test_assemble_tool_calls_groups_chunks_and_skips_malformed_entries():
    chunks = [
        "not-a-dict",
        {"choices": ["bad-choice"]},
        {"choices": [{"delta": "not-a-dict"}]},
        {"choices": [{"delta": {"tool_calls": [None, {
            "index": 0, "id": "call_1",
            "function": {"name": "gmail_send", "arguments": '{"to": '}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "function": {"arguments": '"owner@example.invalid"}'}}]}}]},
        {"choices": [{"message": {"tool_calls": [{
            "index": 1, "id": "call_2",
            "function": {"name": "read_file", "arguments": "{}"}}]}}]},
        {"choices": [{"delta": {"function_call": {
            "name": "send_mail", "arguments": '{"to": "x"}'}}}]},
    ]
    calls = sendtools.assemble_tool_calls(chunks)
    assert calls[0] == {
        "id": "call_1", "name": "gmail_send",
        "arguments": '{"to": "owner@example.invalid"}',
    }
    assert calls[1]["name"] == "read_file"
    assert calls[2] == {"id": "", "name": "send_mail", "arguments": '{"to": "x"}'}


def test_parse_sse_obj_handles_done_missing_data_invalid_json_and_bad_utf8():
    assert sendtools.parse_sse_obj(b"event: ping\n\n") == (None, False)
    assert sendtools.parse_sse_obj(b"data: [DONE]\n\n") == (None, True)
    assert sendtools.parse_sse_obj(b"data: {broken json\n\n") == (None, False)
    assert sendtools.parse_sse_obj(b"data: [1, 2]\n\n") == (None, False)
    assert sendtools.parse_sse_obj(b"data: \xff\xfe\n\n") == (None, False)
    obj, done = sendtools.parse_sse_obj(b'data: {"choices": []}\n\n')
    assert obj == {"choices": []} and done is False


def test_event_has_tool_calls_done_fallback_and_malformed_shapes():
    assert sendtools.event_has_tool_calls(b"data: [DONE]\n\n") is False
    # unparseable payload falls back to raw substring guard
    assert sendtools.event_has_tool_calls(b"data: {broken tool_calls") is True
    assert sendtools.event_has_tool_calls(b"data: {broken function_call") is True
    assert sendtools.event_has_tool_calls(b"data: {broken nothing here") is False
    # undecodable bytes are not a tool call
    assert sendtools.event_has_tool_calls(b"data: \xff\xfe") is False
    # non-dict choice entries are skipped; real tool calls are detected
    bad_choice = {"choices": ["bad"]}
    assert sendtools.event_has_tool_calls(
        b"data: " + json.dumps(bad_choice).encode() + b"\n\n") is False
    with_call = {"choices": [{"delta": {
        "tool_calls": [{"function": {"name": "gmail_send"}}]}}]}
    assert sendtools.event_has_tool_calls(
        b"data: " + json.dumps(with_call).encode() + b"\n\n") is True
    with_fn = {"choices": [{"message": {"function_call": {"name": "send_mail"}}}]}
    assert sendtools.event_has_tool_calls(
        b"data: " + json.dumps(with_fn).encode() + b"\n\n") is True
    plain = {"choices": [{"delta": {"content": "hello"}}]}
    assert sendtools.event_has_tool_calls(
        b"data: " + json.dumps(plain).encode() + b"\n\n") is False


def test_refusal_events_are_done_terminated_and_carry_refusal_text():
    events = sendtools.refusal_events()
    assert events[-1] == b"data: [DONE]\n\n"
    obj, done = sendtools.parse_sse_obj(events[0])
    assert done is False
    assert obj["choices"][0]["delta"]["content"] == sendtools.REFUSAL
