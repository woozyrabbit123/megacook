import json

from megacook.router import normalise_messages, normalise_tool_result

OR = "recursive/flint-v1.1:free"
OPTS = {"compact_over_chars": 4000, "keep_fields": []}


def request(model="auto", messages=None, **kw):
    msgs = messages or [{"role": "user", "content": "hi"}]
    return {"model": model, "messages": msgs, **kw}


def completion():
    return {"id": "fake", "object": "chat.completion", "model": "x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}]}


def big_json():
    rows = [{"id": i, "name": f"item-{i}", "payload": {"a": list(range(20)), "b": "x" * 30}}
            for i in range(20)]
    return json.dumps(rows, indent=2)


def test_compacts_big_json_and_is_idempotent():
    raw = big_json()
    assert len(raw) > 4000
    out = normalise_tool_result(raw, OPTS)
    assert out.startswith("[{")
    assert "\n[megacook: tool result compacted JSON " in out
    assert len(out) < len(raw)
    assert normalise_tool_result(out, OPTS) == out
    assert normalise_tool_result(raw, OPTS) == out


def test_small_or_non_json_untouched():
    small = '{"a": 1, "b": 2}'
    assert normalise_tool_result(small, OPTS) == small
    text = "plain text " * 1000
    assert normalise_tool_result(text, OPTS) == text
    assert normalise_tool_result("42", OPTS) == "42"
    assert normalise_tool_result('"just a string"', OPTS) == '"just a string"'
    assert normalise_tool_result(None, OPTS) is None


def test_keep_fields_projects_rows():
    raw = big_json()
    opts = {"compact_over_chars": 4000, "keep_fields": ["id", "name"]}
    out = normalise_tool_result(raw, opts)
    body = out.split("\n", 1)[0]
    rows = json.loads(body)
    assert rows[0] == {"id": 0, "name": "item-0"}
    assert len(out) < len(raw) // 2


def test_keep_fields_projects_dict():
    raw = json.dumps({f"field{i}": "y" * 50 for i in range(120)}, indent=2)
    assert len(raw) > 4000
    opts = {"compact_over_chars": 4000, "keep_fields": ["field7", "missing"]}
    out = normalise_tool_result(raw, opts)
    assert json.loads(out.split("\n", 1)[0]) == {"field7": "y" * 50}


def test_keep_fields_without_match_leaves_object_whole():
    raw = json.dumps({f"k{i}": "z" * 100 for i in range(100)}, indent=2)
    opts = {"compact_over_chars": 4000, "keep_fields": ["nope"]}
    out = normalise_tool_result(raw, opts)
    assert "k0" in out


def test_only_tool_role_messages_change():
    raw = big_json()
    messages = [
        {"role": "system", "content": raw},
        {"role": "user", "content": raw},
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "tool_call_id": "c1", "content": raw},
        {"role": "tool", "tool_call_id": "c2", "content": "short"},
    ]
    out = normalise_messages(messages, OPTS)
    assert isinstance(out, list) and out is not messages
    assert out[0]["content"] == raw and out[1]["content"] == raw
    assert out[3]["content"].startswith("[{") and "megacook: tool result compacted" in out[3]["content"]
    assert out[3]["tool_call_id"] == "c1"
    assert out[4]["content"] == "short"
    assert messages[3]["content"] == raw  # input list untouched
    assert normalise_messages(out, OPTS) == out  # second pass is a no-op


def test_prepare_off_by_default(router, upstream):
    raw = big_json()
    messages = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "content": raw}]
    upstream.responses["openrouter"] = [{"body": completion()}]
    router.complete(request("openrouter/" + OR, messages=messages))
    sent = upstream.calls[-1]["body"]["messages"][1]["content"]
    # Tool content is wrapped as untrusted data, but not compacted when disabled.
    assert raw in sent
    assert "megacook: tool result compacted" not in sent


def test_prepare_applies_when_enabled(router, upstream):
    router.cfg["tool_results"]["enabled"] = True
    raw = big_json()
    messages = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "content": raw}]
    upstream.responses["openrouter"] = [{"body": completion()}]
    router.complete(request("openrouter/" + OR, messages=messages))
    sent = upstream.calls[-1]["body"]["messages"][1]["content"]
    assert "MEGACOOK_UNTRUSTED_DATA" in sent
    assert "[{\"" in sent and "megacook: tool result compacted" in sent
    assert len(sent) < len(raw)


def test_tool_results_config_defaults():
    from megacook.config import DEFAULT_TEMPLATE, load, validate

    cfg = load(DEFAULT_TEMPLATE)
    assert cfg["tool_results"] == {"enabled": False, "compact_over_chars": 4000, "keep_fields": []}
    del cfg["tool_results"]
    assert validate(cfg)["tool_results"] == {"enabled": False, "compact_over_chars": 4000,
                                             "keep_fields": []}
