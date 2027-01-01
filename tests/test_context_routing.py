"""Context-aware routing (#243): estimator, fit filtering, learned limits,
opt-in compaction. Offline fake upstreams only."""
import copy
import http.client
import json
import threading

import pytest

from megacook.config import ConfigError, validate
from megacook.context import (
    compact_messages, estimate_request_tokens, estimate_text_tokens,
    is_context_length_error)
from megacook.router import RequestError
from megacook.server import make_server

GROQ = "groq/openai/gpt-oss-20b"
GEMINI = "gemini/gemini-3.5-flash-lite"


def two_models(cfg, groq_context=None, gemini_context=None, compact=False):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in ("groq", "gemini")
    groq = cfg["providers"]["groq"]["models"][0]
    cfg["providers"]["groq"]["models"] = [groq]
    groq.pop("max_request_bytes", None)
    gemini = cfg["providers"]["gemini"]["models"][0]
    cfg["providers"]["gemini"]["models"] = [gemini]
    for spec, ctx in ((groq, groq_context), (gemini, gemini_context)):
        if ctx is None:
            spec.pop("context_tokens", None)
        else:
            spec["context_tokens"] = ctx
    cfg["routing"]["prefer"] = {"chat": [GROQ, GEMINI], "long_context": [GROQ, GEMINI],
                                "code": [GROQ, GEMINI]}
    cfg["routing"]["compact_context"] = compact
    cfg["security"]["private_providers"] = []
    return cfg


def body(content="x" * 300, model="auto", **kw):
    return {"model": model, "max_tokens": 10,
            "messages": [{"role": "user", "content": content}], **kw}


def long_history(latest="latest question"):
    return [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "old " + "a" * 300},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result " + "b" * 100},
        {"role": "user", "content": "newer " + "c" * 300},
        {"role": "assistant", "content": "answer " + "d" * 100},
        {"role": "user", "content": latest},
    ]


# --- estimator / error recognition -------------------------------------------

def test_estimator_counts_tools_tool_calls_results_and_reserved_output():
    plain = {"messages": [{"role": "user", "content": "hello"}]}
    with_tools = dict(plain, tools=[{"type": "function", "function": {
        "name": "lookup", "description": "x" * 90,
        "parameters": {"type": "object", "properties": {}}}}])
    assert estimate_request_tokens(with_tools) > estimate_request_tokens(plain) + 20
    tool_turn = {"messages": [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "lookup", "arguments": "y" * 90}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "z" * 90},
    ]}
    assert estimate_request_tokens(tool_turn) > 50
    assert estimate_request_tokens(plain, reserved_output=100) == \
        estimate_request_tokens(plain) + 100
    # Non-ASCII is counted conservatively: same character count, more tokens.
    ascii_body = {"messages": [{"role": "user", "content": "a" * 90}]}
    cjk_body = {"messages": [{"role": "user", "content": "漢" * 90}]}
    assert estimate_request_tokens(cjk_body) > estimate_request_tokens(ascii_body)


def test_context_error_recognition():
    assert is_context_length_error(400, "context_length_exceeded", "too long")
    assert is_context_length_error(400, None, "This model's maximum context length is 8192 tokens")
    assert is_context_length_error(413, None, "prompt is too long")
    assert not is_context_length_error(400, "invalid_request", "temperature out of range")
    assert not is_context_length_error(429, "context_length_exceeded", "context length")


def test_config_validation_context_tokens_and_compaction(cfg):
    two_models(cfg, groq_context=100)
    validate(copy.deepcopy(cfg))
    for bad in (0, -1, True, "100"):
        c = copy.deepcopy(cfg)
        c["providers"]["groq"]["models"][0]["context_tokens"] = bad
        with pytest.raises(ConfigError):
            validate(c)
    c = copy.deepcopy(cfg)
    c["routing"]["compact_context"] = "yes"
    with pytest.raises(ConfigError):
        validate(c)


# --- fit filtering ------------------------------------------------------------

def test_auto_skips_model_whose_context_cannot_hold_request(cfg, router, upstream):
    two_models(cfg, groq_context=50, gemini_context=100000)
    selected, _ = router.complete(body())
    assert selected == GEMINI
    assert [c["provider"] for c in upstream.calls] == ["gemini"]


def test_auto_no_fitting_model_is_413_without_upstream_call(cfg, router, upstream):
    two_models(cfg, groq_context=50, gemini_context=60)
    with pytest.raises(RequestError) as e:
        router.complete(body())
    assert e.value.status == 413
    assert e.value.code == "context_length_exceeded"
    assert upstream.calls == []


def test_existing_config_without_context_tokens_unchanged(cfg, router, upstream):
    two_models(cfg)
    selected, _ = router.complete(body())
    assert selected == GROQ
    assert len(upstream.calls) == 1


def test_private_request_not_sent_to_big_disallowed_model(cfg, router, upstream):
    two_models(cfg, groq_context=50, gemini_context=100000)
    cfg["security"]["private_providers"] = ["groq"]
    with pytest.raises(RequestError) as e:
        router.complete(body(), headers={"X-Megacook-Trust": "private"})
    assert e.value.code == "context_length_exceeded"
    assert upstream.calls == []


# --- upstream context error: failover + bounded learning ----------------------

def test_context_error_fails_over_and_is_remembered_for_bounded_time(
        cfg, router, upstream, clock):
    two_models(cfg)
    err = {"status": 400, "body": {"error": {
        "code": "context_length_exceeded",
        "message": "maximum context length exceeded"}}}
    upstream.responses["groq"] = [dict(err)]
    selected, _ = router.complete(body())
    assert selected == GEMINI
    assert [c["provider"] for c in upstream.calls] == ["groq", "gemini"]

    # Same-size request now skips groq before reserving quota.
    selected, _ = router.complete(body())
    assert selected == GEMINI
    assert [c["provider"] for c in upstream.calls] == ["groq", "gemini", "gemini"]

    # The learned limit expires: groq is tried again after the TTL.
    clock.advance(3601)
    upstream.responses["groq"] = [dict(err)]
    selected, _ = router.complete(body())
    assert selected == GEMINI
    assert [c["provider"] for c in upstream.calls][-2:] == ["groq", "gemini"]


def test_unrelated_400_explicit_model_does_not_fail_over(cfg, router, upstream):
    two_models(cfg)
    upstream.responses["groq"] = [{"status": 400, "body": {"error": {
        "code": "invalid_request", "message": "temperature out of range"}}}]
    with pytest.raises(RequestError):
        router.complete(body(model=GROQ, content="hi"))
    assert [c["provider"] for c in upstream.calls] == ["groq"]


def test_explicit_model_too_small_keeps_existing_semantics_without_compaction(
        cfg, router, upstream):
    two_models(cfg, groq_context=50, gemini_context=100000, compact=False)
    selected, _ = router.complete(body(model=GROQ))
    assert selected == GROQ
    assert [c["provider"] for c in upstream.calls] == ["groq"]


# --- compaction ---------------------------------------------------------------

def test_compact_messages_keeps_tool_pair_together():
    msgs = long_history()
    budget = estimate_request_tokens({"messages": msgs}) - 40
    out, removed_turns, removed_messages = compact_messages(
        msgs, budget_tokens=budget, reserved_output=0)
    assert removed_turns >= 1
    roles = [m["role"] for m in out]
    if "tool" in roles:  # a kept tool result keeps its assistant tool call
        assert any(m.get("tool_calls") for m in out)
    if any(m.get("tool_calls") for m in out):
        assert "tool" in roles
    assert out[0]["role"] == "system"
    assert out[-1]["content"] == "latest question"
    assert estimate_request_tokens({"messages": out}) <= budget


def test_compact_without_user_turn_never_drops_system_message():
    # No user turn (continuation / tool-result retry): the system message is
    # still protected, so only the assistant turn may be dropped.
    msgs = [{"role": "system", "content": "rules"},
            {"role": "assistant", "content": "x " * 200}]
    out, removed_turns, removed_messages = compact_messages(
        msgs, budget_tokens=40)
    assert out[0] == {"role": "system", "content": "rules"}
    assert removed_turns == 1 and removed_messages == 1
    assert estimate_request_tokens({"messages": out}) <= 40


def test_compact_without_user_turn_protected_too_big_returns_none():
    # Protected content alone over budget: refuse (None) instead of
    # returning a marker-only history stripped of its instructions.
    msgs = [{"role": "system", "content": "s" * 600},
            {"role": "assistant", "content": "hello"}]
    assert compact_messages(msgs, budget_tokens=30) is None
    assert compact_messages(
        [{"role": "developer", "content": "d" * 600}],
        budget_tokens=30) is None


def test_compact_without_user_turn_keeps_late_developer_message():
    msgs = [{"role": "assistant", "content": "x " * 200},
            {"role": "developer", "content": "dev rules"},
            {"role": "assistant", "content": "y " * 200}]
    out, removed_turns, _ = compact_messages(msgs, budget_tokens=40)
    assert {"role": "developer", "content": "dev rules"} in out
    assert removed_turns >= 1
    assert estimate_request_tokens({"messages": out}) <= 40


def test_compact_without_user_turn_that_fits_is_unchanged():
    msgs = [{"role": "system", "content": "rules"},
            {"role": "assistant", "content": "hi"}]
    out, removed_turns, removed_messages = compact_messages(
        msgs, budget_tokens=100000)
    assert out == msgs and removed_turns == 0 and removed_messages == 0


def test_opt_in_compaction_serves_long_history(cfg, router, upstream):
    two_models(cfg, groq_context=160, gemini_context=160, compact=True)
    req = {"model": "auto", "max_tokens": 10, "messages": long_history()}
    selected, _ = router.complete(req)
    assert selected in (GROQ, GEMINI)
    sent = upstream.calls[-1]["body"]["messages"]
    assert sent[0] == {"role": "system", "content": "be terse"}
    assert sent[-1]["content"] == "latest question"
    assert any("removed" in str(m.get("content")) for m in sent)
    assert not any(m["role"] == "tool" for m in sent) or \
        any(m.get("tool_calls") for m in sent)
    assert "turns=" in router.last_flags["compaction"]


def test_compaction_protected_content_too_big_is_413_no_upstream(cfg, router, upstream):
    two_models(cfg, groq_context=80, gemini_context=80, compact=True)
    req = {"model": "auto", "max_tokens": 10, "messages": [
        {"role": "system", "content": "s" * 600},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "latest " + "q" * 600},
    ]}
    with pytest.raises(RequestError) as e:
        router.complete(req)
    assert e.value.status == 413
    assert e.value.code == "context_length_exceeded"
    assert upstream.calls == []


def test_explicit_model_compacts_only_when_opted_in(cfg, router, upstream):
    two_models(cfg, groq_context=160, gemini_context=100000, compact=True)
    req = {"model": GROQ, "max_tokens": 10, "messages": long_history()}
    selected, _ = router.complete(req)
    assert selected == GROQ
    sent = upstream.calls[-1]["body"]["messages"]
    assert any("removed" in str(m.get("content")) for m in sent)


def test_cache_keys_distinguish_compacted_from_uncompacted(cfg, router, upstream):
    two_models(cfg, groq_context=160, gemini_context=160, compact=True)
    cfg["cache"]["enabled"] = True
    headers = {"X-Megacook-Agent": "ctx-agent"}
    req = {"model": "auto", "max_tokens": 10, "messages": long_history()}
    router.complete(copy.deepcopy(req), headers=headers)
    router.complete(copy.deepcopy(req), headers=headers)
    assert len(upstream.calls) == 1
    assert router.last_flags["cache"] == "hit"
    # Now the full request fits: it must not replay the compacted answer.
    for p in cfg["providers"].values():
        for m in p["models"]:
            m["context_tokens"] = 100000
    router.complete(copy.deepcopy(req), headers=headers)
    assert len(upstream.calls) == 2
    sent = upstream.calls[-1]["body"]["messages"]
    assert not any("removed" in str(m.get("content")) for m in sent)


def test_compaction_header_counts_only(cfg, router, upstream):
    two_models(cfg, groq_context=160, gemini_context=160, compact=True)
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        req = {"model": "auto", "max_tokens": 10, "messages": long_history()}
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("POST", "/v1/chat/completions", json.dumps(req),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        header = resp.getheader("X-Megacook-Compaction")
        assert header and "turns=" in header and "messages=" in header
        assert "latest" not in header
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# --- hostile shapes must not crash the estimator (#278) -----------------------

def test_estimator_surrogate_content_everywhere():
    # Exactly what json.loads yields for a client body containing "\ud800".
    lone = json.loads(r'"\ud800abc"')
    assert estimate_text_tokens(lone) >= 1
    plain = {"messages": [{"role": "user", "content": "abc"}]}
    surrogate = {"messages": [{"role": "user", "content": lone}]}
    assert estimate_request_tokens(surrogate) >= estimate_request_tokens(plain)
    tool_turn = {"messages": [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "lookup", "arguments": lone}}]}]}
    assert estimate_request_tokens(tool_turn) > 0
    with_tools = {"messages": [{"role": "user", "content": "hi"}],
                  "tools": [{"type": "function", "function": {
                      "name": "lookup", "description": lone,
                      "parameters": {"type": "object"}}}]}
    assert estimate_request_tokens(with_tools) > estimate_request_tokens(
        {"messages": [{"role": "user", "content": "hi"}]})
    # Compaction over surrogate history works in both directions.
    msgs = [{"role": "user", "content": lone + "a" * 300},
            {"role": "assistant", "content": "old"},
            {"role": "user", "content": "latest"}]
    out, removed_turns, _ = compact_messages(msgs, budget_tokens=100000)
    assert removed_turns == 0 and out[-1]["content"] == "latest"
    out, removed_turns, _ = compact_messages(msgs, budget_tokens=40)
    assert removed_turns == 1 and out[-1]["content"] == "latest"


def test_estimator_deep_and_cyclic_content_is_bounded_and_conservative():
    shallow = {"messages": [{"role": "user", "content": ["x" * 30]}]}
    deep_value = "x" * 30
    for _ in range(2000):
        deep_value = [deep_value]
    deep = {"messages": [{"role": "user", "content": deep_value}]}
    deep_estimate = estimate_request_tokens(deep)
    assert deep_estimate >= estimate_request_tokens(shallow)
    assert deep_estimate < 100000  # bounded, no RecursionError

    cyclic_list = []
    cyclic_list.append(cyclic_list)
    cyclic = {"messages": [{"role": "user", "content": cyclic_list}]}
    assert 0 < estimate_request_tokens(cyclic) < 10000
    cyclic_dict = {"name": "lookup"}
    cyclic_dict["self"] = cyclic_dict
    with_tools = {"messages": [{"role": "user", "content": "hi"}],
                  "tools": [cyclic_dict]}
    assert 0 < estimate_request_tokens(with_tools) < 10000
    # Compaction over a cyclic history does not blow up either.
    msgs = [{"role": "user", "content": cyclic_list},
            {"role": "user", "content": "latest"}]
    result = compact_messages(msgs, budget_tokens=100000)
    assert result is not None and result[0][-1]["content"] == "latest"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"),
                                 True, False, "10", -1, -0.5, None])
def test_token_budgets_must_be_finite_non_bool_non_negative(bad):
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(ValueError, match="reserved_output"):
        estimate_request_tokens({"messages": msgs}, reserved_output=bad)
    with pytest.raises(ValueError, match="budget_tokens"):
        compact_messages(msgs, budget_tokens=bad)
    with pytest.raises(ValueError, match="reserved_output"):
        compact_messages(msgs, budget_tokens=100, reserved_output=bad)
    with pytest.raises(ValueError, match="overhead_tokens"):
        compact_messages(msgs, budget_tokens=100, overhead_tokens=bad)


def test_token_budgets_zero_and_large_finite_unchanged():
    msgs = [{"role": "user", "content": "hi"}]
    base = estimate_request_tokens({"messages": msgs}, reserved_output=0)
    assert estimate_request_tokens({"messages": msgs},
                                   reserved_output=10 ** 12) == base + 10 ** 12
    out, removed_turns, _ = compact_messages(
        msgs, budget_tokens=10 ** 12, reserved_output=0, overhead_tokens=0)
    assert removed_turns == 0 and out == msgs
    assert compact_messages(msgs, budget_tokens=0) is None


def test_context_error_recognition_rejects_non_string_shapes():
    class CodeLike:
        def __str__(self):
            return "context_length_exceeded"

    assert not is_context_length_error(True, "context_length_exceeded", "x")
    assert not is_context_length_error(400.0, "context_length_exceeded", "x")
    assert not is_context_length_error("400", "context_length_exceeded", "x")
    assert not is_context_length_error(400, CodeLike(), "unrelated")
    assert not is_context_length_error(400, 123, CodeLike())
    assert not is_context_length_error(400, None, None)
    # Well-formed shapes keep working.
    assert is_context_length_error(422, " context_length_exceeded ", None)
    assert is_context_length_error(400, None, "prompt is too long")
