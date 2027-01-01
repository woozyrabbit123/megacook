"""Structured-output validation, repair and failover (issue #244)."""

import json

import pytest

from megacook import structured
from megacook.config import ConfigError, validate
from megacook.router import RequestError

GROQ = "groq/openai/gpt-oss-20b"
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 20},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "kind": {"enum": ["person", "org"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    },
    "required": ["name"],
    "additionalProperties": False,
}
HEADERS = {"x-megacook-content-source": "code"}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names
        p["models"] = p["models"][:1]
    cfg["routing"]["enabled"] = False
    cfg["retry"] = {"enabled": False}
    cfg["structured"] = {"strict": True}


def completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"id": "x", "model": "m", "choices": [
        {"index": 0, "message": message, "finish_reason": "stop"}]}


def call(name, arguments):
    return {"id": "c1", "type": "function",
            "function": {"name": name, "arguments": arguments}}


def schema_body(model=GROQ, **kw):
    return {"model": model, "messages": [{"role": "user", "content": "who?"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "who", "schema": SCHEMA}}, **kw}


def tool_body(model=GROQ, **kw):
    return {"model": model, "messages": [{"role": "user", "content": "read it"}],
            "tools": [{"type": "function", "function": {
                "name": "read_file",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string"}},
                               "required": ["path"], "additionalProperties": False}}}], **kw}


def providers_called(upstream):
    return [c["provider"] for c in upstream.calls]


# -- validator unit behaviour ------------------------------------------------

def test_validate_schema_documented_subset():
    assert structured.validate_schema(
        {"name": "Ada", "age": 36, "kind": "person", "tags": ["a"], "score": None},
        SCHEMA) == []
    errors = structured.validate_schema(
        {"age": -1, "kind": "alien", "tags": [1], "extra": True}, SCHEMA)
    text = " ".join(errors)
    assert "name" in text and "age" in text and "kind" in text
    assert "tags" in text and "extra" in text
    assert structured.validate_schema(True, {"type": "integer"})
    assert structured.validate_schema("x" * 21, SCHEMA["properties"]["name"])
    assert structured.validate_schema(151, SCHEMA["properties"]["age"])
    assert structured.validate_schema([], {"type": "object"})
    # Unknown keywords are outside the documented subset and ignored.
    assert structured.validate_schema("a", {"type": "string", "pattern": "^z"}) == []


def test_strip_single_fence_only():
    assert structured.strip_single_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert structured.strip_single_fence('{"a": 1}') is None
    assert structured.strip_single_fence('```\n```json\n{"a": 1}\n```\n```') is None
    assert structured.strip_single_fence('prose ```json\n{"a": 1}\n```') is None


def test_capabilities_required_and_declared():
    assert structured.required_capabilities(schema_body()) == {"json_schema"}
    assert structured.required_capabilities(tool_body()) == {"tools"}
    assert structured.required_capabilities(
        {"response_format": {"type": "json_object"}}) == {"json_object"}
    assert structured.model_lacks({}, {"tools"}) is False  # undeclared: current behaviour
    assert structured.model_lacks({"capabilities": ["tools"]}, {"json_schema"}) is True
    assert structured.model_lacks(
        {"capabilities": {"tools": True, "json_schema": False}}, {"tools"}) is False
    assert structured.model_lacks(
        {"capabilities": {"tools": True, "json_schema": False}}, {"json_schema"}) is True


def test_validate_completion_tool_calls():
    body = tool_body()
    assert structured.validate_completion(
        completion(tool_calls=[call("read_file", '{"path": "a.txt"}')]), body)[0] == []
    assert structured.validate_completion(
        completion(tool_calls=[call("delete_file", "{}")]), body)[0]
    assert structured.validate_completion(
        completion(tool_calls=[call("read_file", "{not json")]), body)[0]
    assert structured.validate_completion(
        completion(tool_calls=[call("read_file", '["a"]')]), body)[0]
    assert structured.validate_completion(
        completion(tool_calls=[call("read_file", "{}")]), body)[0]


# -- router behaviour ---------------------------------------------------------

def test_valid_and_fenced_json_schema(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [{"body": completion('{"name": "Ada", "age": 36}')}]
    _, obj = router.complete(schema_body(), headers=HEADERS)
    assert json.loads(obj["choices"][0]["message"]["content"])["name"] == "Ada"

    upstream.responses["groq"] = [{"body": completion('```json\n{"name": "Ada"}\n```')}]
    _, obj = router.complete(schema_body(), headers=HEADERS)
    assert obj["choices"][0]["message"]["content"] == '{"name": "Ada"}'
    assert len(upstream.calls) == 2  # fence normalisation needs no repair call


def test_missing_field_repaired_once_on_same_model(cfg, router, upstream, store):
    only(cfg, "groq", "gemini")
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('{"name": "Ada", "age": 36}')}]
    _, obj = router.complete(schema_body(), headers=HEADERS, task_id="t-repair")
    assert json.loads(obj["choices"][0]["message"]["content"])["name"] == "Ada"
    assert providers_called(upstream) == ["groq", "groq"]
    repair_messages = upstream.calls[1]["body"]["messages"]
    assert any("name" in str(m.get("content")) for m in repair_messages)
    # The invalid attempt was recorded as a failed task attempt (quota reserved).
    assert store.task_attempts("t-repair") == 1


def test_repair_failure_fails_over_to_other_free_model(cfg, router, upstream):
    only(cfg, "groq", "gemini")
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('still not json')}]
    upstream.responses["gemini"] = [{"body": completion('{"name": "Ada"}')}]
    selected, obj = router.complete(schema_body(), headers=HEADERS)
    assert selected.startswith("gemini/")
    assert providers_called(upstream) == ["groq", "groq", "gemini"]


def test_all_invalid_is_502_and_not_cached(cfg, router, upstream):
    only(cfg, "groq")
    cfg["cache"]["enabled"] = True
    headers = {**HEADERS, "x-megacook-agent": "strict-agent"}
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('{"age": 37}')}]
    with pytest.raises(RequestError) as exc:
        router.complete(schema_body(), headers=headers)
    assert exc.value.status == 502 and exc.value.code == "invalid_model_output"
    # Invalid answer was not cached: an identical request calls upstream again.
    upstream.responses["groq"] = [{"body": completion('{"name": "Ada"}')}]
    _, obj = router.complete(schema_body(), headers=headers)
    assert json.loads(obj["choices"][0]["message"]["content"])["name"] == "Ada"
    assert len(upstream.calls) == 3


def test_non_strict_keeps_current_behaviour(cfg, router, upstream):
    only(cfg, "groq")
    cfg["structured"] = {"strict": False}
    upstream.responses["groq"] = [{"body": completion('{"age": 36}')}]
    _, obj = router.complete(schema_body(), headers=HEADERS)
    assert obj["choices"][0]["message"]["content"] == '{"age": 36}'
    assert len(upstream.calls) == 1
    # Per-request header can turn strict on, and off again.
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('{"name": "Ada"}')}]
    router.complete(schema_body(),
                    headers={**HEADERS, "x-megacook-strict-output": "true"})
    assert len(upstream.calls) == 3
    cfg["structured"] = {"strict": True}
    upstream.responses["groq"] = [{"body": completion('{"age": 36}')}]
    router.complete(schema_body(),
                    headers={**HEADERS, "x-megacook-strict-output": "false"})
    assert len(upstream.calls) == 4
    with pytest.raises(RequestError) as exc:
        router.complete(schema_body(),
                        headers={**HEADERS, "x-megacook-strict-output": "maybe"})
    assert exc.value.status == 400


def test_auto_skips_models_declared_lacking_capability(cfg, router, upstream):
    only(cfg, "groq", "gemini")
    cfg["providers"]["groq"]["models"][0]["capabilities"] = ["tools"]
    upstream.responses["gemini"] = [{"body": completion('{"name": "Ada"}')}]
    selected, _ = router.complete(schema_body(model="auto"), headers=HEADERS)
    assert selected.startswith("gemini/")
    assert providers_called(upstream) == ["gemini"]


def test_tool_call_validation_and_repair(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [
        {"body": completion(tool_calls=[call("read_file", "{broken")])},
        {"body": completion(tool_calls=[call("read_file", '{"path": "a.txt"}')])}]
    _, obj = router.complete(tool_body(), headers=HEADERS)
    assert obj["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert len(upstream.calls) == 2


def test_unknown_tool_name_is_invalid(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [
        {"body": completion(tool_calls=[call("delete_file", "{}")])},
        {"body": completion(tool_calls=[call("delete_file", "{}")])}]
    with pytest.raises(RequestError) as exc:
        router.complete(tool_body(), headers=HEADERS)
    assert exc.value.code == "invalid_model_output"


def test_cohere_never_structured_failover_target(cfg, router, upstream):
    only(cfg, "groq", "cohere")
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('{"age": 37}')}]
    upstream.responses["cohere"] = [{"body": completion('{"name": "Ada"}')}]
    with pytest.raises(RequestError) as exc:
        router.complete(schema_body(model="auto"), headers=HEADERS)
    assert exc.value.code == "invalid_model_output"
    assert "cohere" not in providers_called(upstream)


def test_refused_send_tool_stays_refused_without_repair(cfg, router, upstream):
    only(cfg, "groq", "gemini")
    send = call("send_email", json.dumps(
        {"to": "stranger@example.invalid", "subject": "hi", "body": "x"}))
    upstream.responses["groq"] = [{"body": completion(tool_calls=[send])}]
    body = tool_body()
    body["tools"].append({"type": "function", "function": {
        "name": "send_email",
        "parameters": {"type": "object",
                       "properties": {"to": {"type": "string"}},
                       "required": ["to"]}}})
    _, obj = router.complete(body, headers=HEADERS)
    message = obj["choices"][0]["message"]
    assert not message.get("tool_calls")
    assert "refused" in message["content"].lower()
    assert len(upstream.calls) == 1  # no repair/failover resurrects a refused send


def test_max_attempts_bounds_repair_and_failover(cfg, router, upstream):
    only(cfg, "groq", "gemini")
    cfg["limits"]["max_attempts_per_task"] = 2
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('{"age": 37}')}]
    upstream.responses["gemini"] = [{"body": completion('{"name": "Ada"}')}]
    with pytest.raises(RequestError) as exc:
        router.complete(schema_body(), headers=HEADERS, task_id="t-cap")
    assert exc.value.code == "invalid_model_output"
    assert providers_called(upstream) == ["groq", "groq"]


def test_stats_counts_and_auto_ordering_influence(cfg, router, upstream, store):
    only(cfg, "groq", "gemini")
    for _ in range(3):
        store.record_structured("groq", "openai/gpt-oss-20b", False)
    store.record_structured("gemini", "gemini-3.5-flash-lite", True)
    upstream.responses["gemini"] = [{"body": completion('{"name": "Ada"}')}]
    selected, _ = router.complete(schema_body(model="auto"), headers=HEADERS)
    assert selected.startswith("gemini/")
    assert providers_called(upstream) == ["gemini"]
    stats = router.stats()
    rows = {r["provider"]: r for r in stats["models"]}
    assert rows["groq"]["structured_invalid"] == 3
    assert rows["gemini"]["structured_valid"] == 2  # seeded + this valid answer
    assert stats["structured"]["by_model"]["groq/openai/gpt-oss-20b"]["invalid"] == 3


def _events(*chunks):
    return [{"id": "s", "model": "m", "choices": [
        {"index": 0, "delta": delta, "finish_reason": finish}]}
        for delta, finish in chunks] + ["[DONE]"]


def test_strict_stream_is_buffered_validated_and_repaired(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [
        {"events": _events(({"content": '{"age": 36}'}, None), ({}, "stop"))},
        {"events": _events(({"content": '{"name": "Ada"}'}, None), ({}, "stop"))}]
    _, stream = router.complete(schema_body(stream=True), headers=HEADERS)
    data = b"".join(stream)
    assert b'\\"name\\": \\"Ada\\"' in data  # JSON content, escaped inside SSE
    assert b'"age"' not in data  # invalid buffered stream never emitted
    assert len(upstream.calls) == 2


def test_strict_stream_tool_call_not_emitted_before_validation(cfg, router, upstream):
    only(cfg, "groq")
    bad = {"tool_calls": [{"index": 0, "id": "c1", "function": {
        "name": "delete_file", "arguments": "{}"}}]}
    good = {"tool_calls": [{"index": 0, "id": "c2", "function": {
        "name": "read_file", "arguments": '{"path": "a.txt"}'}}]}
    upstream.responses["groq"] = [
        {"events": _events((bad, None), ({}, "tool_calls"))},
        {"events": _events((good, None), ({}, "tool_calls"))}]
    _, stream = router.complete(tool_body(stream=True), headers=HEADERS)
    data = b"".join(stream)
    assert b"delete_file" not in data
    assert b"read_file" in data


def test_non_strict_stream_unchanged(cfg, router, upstream):
    only(cfg, "groq")
    cfg["structured"] = {"strict": False}
    upstream.responses["groq"] = [
        {"events": _events(({"content": '{"age": 36}'}, None), ({}, "stop"))}]
    _, stream = router.complete(schema_body(stream=True), headers=HEADERS)
    assert b'\\"age\\": 36' in b"".join(stream)
    assert len(upstream.calls) == 1


def test_config_validation_for_structured_and_capabilities(cfg):
    import copy
    good = copy.deepcopy(cfg)
    good["structured"] = {"strict": True}
    good["providers"]["groq"]["models"][0]["capabilities"] = ["tools", "json_schema"]
    validate(good)
    bad = copy.deepcopy(cfg)
    bad["structured"] = {"strict": "yes"}
    with pytest.raises(ConfigError):
        validate(bad)
    bad2 = copy.deepcopy(cfg)
    bad2["providers"]["groq"]["models"][0]["capabilities"] = ["telepathy"]
    with pytest.raises(ConfigError):
        validate(bad2)
    bad3 = copy.deepcopy(cfg)
    bad3["providers"]["groq"]["models"][0]["capabilities"] = {"tools": "yes"}
    with pytest.raises(ConfigError):
        validate(bad3)


def test_json_object_and_tool_choice_required(cfg, router, upstream):
    only(cfg, "groq")
    body = {"model": GROQ, "messages": [{"role": "user", "content": "x"}],
            "response_format": {"type": "json_object"}}
    upstream.responses["groq"] = [
        {"body": completion('[1, 2]')},
        {"body": completion('{"ok": true}')}]
    _, obj = router.complete(body, headers=HEADERS)
    assert json.loads(obj["choices"][0]["message"]["content"]) == {"ok": True}
    upstream.responses["groq"] = [
        {"body": completion("no tool call here")},
        {"body": completion(tool_calls=[call("read_file", '{"path": "a"}')])}]
    _, obj = router.complete(tool_body(tool_choice="required"), headers=HEADERS)
    assert obj["choices"][0]["message"]["tool_calls"]


def test_strict_stream_fenced_json_normalised(cfg, router, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [
        {"events": _events(({"content": '```json\n{"name": "Ada"}\n```'}, None),
                            ({}, "stop"))}]
    _, stream = router.complete(schema_body(stream=True), headers=HEADERS)
    data = b"".join(stream)
    assert b"```" not in data
    assert b'\\"name\\": \\"Ada\\"' in data or b'"name": "Ada"' in data
    assert len(upstream.calls) == 1


def test_strict_stream_refused_send_tool_not_repaired(cfg, router, upstream):
    only(cfg, "groq", "gemini")
    send = {"tool_calls": [{"index": 0, "id": "c1", "function": {
        "name": "send_email",
        "arguments": json.dumps({"to": "stranger@example.invalid"})}}]}
    upstream.responses["groq"] = [{"events": _events((send, None), ({}, "tool_calls"))}]
    body = tool_body(stream=True)
    body["tools"].append({"type": "function", "function": {
        "name": "send_email",
        "parameters": {"type": "object",
                       "properties": {"to": {"type": "string"}},
                       "required": ["to"]}}})
    _, stream = router.complete(body, headers=HEADERS)
    data = b"".join(stream)
    assert b"send_email" not in data and b"refused" in data.lower()
    assert len(upstream.calls) == 1


def test_cache_never_replays_nonstrict_answer_to_strict(cfg, router, upstream):
    only(cfg, "groq")
    cfg["cache"]["enabled"] = True
    cfg["structured"] = {"strict": False}
    headers = {**HEADERS, "x-megacook-agent": "cache-agent"}
    upstream.responses["groq"] = [{"body": completion('{"age": 36}')}]
    router.complete(schema_body(), headers=headers)  # cached, unvalidated
    upstream.responses["groq"] = [{"body": completion('{"name": "Ada"}')}]
    _, obj = router.complete(
        schema_body(), headers={**headers, "x-megacook-strict-output": "true"})
    assert json.loads(obj["choices"][0]["message"]["content"])["name"] == "Ada"
    assert len(upstream.calls) == 2


def test_every_structured_attempt_reserves_quota(cfg, router, upstream, store):
    only(cfg, "groq", "gemini")
    upstream.responses["groq"] = [
        {"body": completion('{"age": 36}')},
        {"body": completion('still bad')}]
    upstream.responses["gemini"] = [{"body": completion('{"name": "Ada"}')}]
    router.complete(schema_body(), headers=HEADERS)
    snap = store.quota_snapshot()
    assert snap["groq"]["buckets"]["provider:groq"]["daily_used"] == 2
    assert snap["gemini"]["buckets"]["provider:gemini"]["daily_used"] == 1


def test_vibe_extract_json_reuses_fence_stripping():
    from megacook.vibe.client import extract_json
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('prose {"a": 1} tail') == {"a": 1}
