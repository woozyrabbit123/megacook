"""SSE assembly must fail closed on malformed upstream events.

events_to_completion decides whether a streamed answer is complete
enough to cache and replay later, so a malformed event must make the
whole stream uncacheable (None), never crash the caller, silently drop
or truncate part of the answer, or assemble a body with coerced types
(bool/float/string indices, non-string role/finish_reason, NaN usage)
that then replays as if the provider had sent it.
"""
import json

import pytest

from megacook.cache import completion_to_events, events_to_completion

DONE = b"data: [DONE]\n\n"


def ev(obj):
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def chunk(delta=None, **choice):
    return ev({"choices": [{"index": 0, "delta": delta or {}, **choice}]})


GOOD = chunk({"role": "assistant", "content": "hello"}, finish_reason="stop")


@pytest.mark.parametrize("events", [
    # Non-string tool/function fragments crashed assembly with TypeError,
    # or were silently dropped, caching a truncated tool call.
    [chunk({"tool_calls": [{"index": 0, "function": {"name": 123}}]}), DONE],
    [chunk({"tool_calls": [{"index": 0, "function": {"arguments": 123}}]}), DONE],
    [chunk({"function_call": {"name": 123, "arguments": "{}"}}), DONE],
    [chunk({"function_call": {"name": "f", "arguments": 123}}), DONE],
    [chunk({"tool_calls": [{"index": 0, "id": 123}]}), DONE],
    [chunk({"tool_calls": [{"index": 0, "type": 123}]}), DONE],
    # Indices must be plain non-negative ints, not bool/float/str/negative
    # (True silently collided with choice 1).
    [ev({"choices": [{"index": True, "delta": {"content": "x"}}]}), DONE],
    [ev({"choices": [{"index": 1.5, "delta": {"content": "x"}}]}), DONE],
    [ev({"choices": [{"index": "0", "delta": {"content": "x"}}]}), DONE],
    [ev({"choices": [{"index": -1, "delta": {"content": "x"}}]}), DONE],
    [chunk({"tool_calls": [{"index": True, "function": {"name": "f"}}]}), DONE],
    [chunk({"tool_calls": [{"index": -1, "function": {"name": "f"}}]}), DONE],
    # Wrong container types were silently ignored, caching a partial body.
    [ev({"choices": {"index": 0}}), DONE],
    [ev({"choices": "abc"}), DONE],
    [GOOD, ev({"choices": "abc"}), DONE],
    [chunk({"tool_calls": {"index": 0}}), DONE],
    [chunk({"tool_calls": ["nope"]}), DONE],
    [chunk({"function_call": "nope"}), DONE],
    [ev({"choices": [{"index": 0, "delta": "nope"}]}), DONE],
    [ev({"choices": ["nope"]}), DONE],
    # Coerced scalar fields would replay with the wrong types.
    [chunk({"role": 123, "content": "x"}), DONE],
    [chunk({"content": "x"}, finish_reason=123), DONE],
    [ev({"id": 123, "choices": [{"index": 0, "delta": {"content": "x"}}]}), DONE],
    [ev({"model": 123, "choices": [{"index": 0, "delta": {"content": "x"}}]}), DONE],
    [ev({"created": "now",
         "choices": [{"index": 0, "delta": {"content": "x"}}]}), DONE],
    [ev({"created": True,
         "choices": [{"index": 0, "delta": {"content": "x"}}]}), DONE],
    [GOOD, ev({"usage": "lots"}), DONE],
    # Strict JSON: duplicate keys and non-finite constants are not a
    # provider answer (NaN usage assembled into a body cache.put rejects).
    [b'data: {"choices":[{"index":0,"delta":{"content":"x"}}],'
     b'"choices":[]}\n\n', DONE],
    [b'data: {"choices":[{"index":0,"delta":{"content":"x"}}],'
     b'"usage":{"total_tokens":NaN}}\n\n', DONE],
    [b'data: {"choices":[{"index":0,"delta":{"content":"x"}}],'
     b'"usage":{"total_tokens":Infinity}}\n\n', DONE],
    # Anything after [DONE] means the stream was not what it claimed.
    [GOOD, DONE, chunk({"content": "more"})],
    [GOOD, DONE, ev({"usage": {"total_tokens": 1}})],
    # Mixing content shapes corrupted the message (list + str) or
    # silently dropped the later fragment.
    [chunk({"content": [{"type": "text", "text": "a"}]}),
     chunk({"content": "b"}), DONE],
    [chunk({"content": "a"}),
     chunk({"content": [{"type": "text", "text": "b"}]}), DONE],
    [chunk({"content": 123}), DONE],
])
def test_malformed_stream_is_not_cacheable(events):
    assert events_to_completion(events) is None


def test_valid_stream_unchanged():
    body = events_to_completion([
        ev({"id": "chatcmpl-1", "created": 1700000000, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant",
                                               "content": "hel"},
                         "finish_reason": None}]}),
        chunk({"content": "lo"}, finish_reason="stop"),
        ev({"choices": [], "usage": {"prompt_tokens": 3, "total_tokens": 5}}),
        DONE,
    ])
    assert body == {
        "id": "chatcmpl-1", "created": 1700000000, "model": "m",
        "object": "chat.completion",
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": "hello"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "total_tokens": 5},
    }


def test_valid_tool_and_list_content_unchanged():
    body = events_to_completion([
        chunk({"content": [{"type": "text", "text": "a"}]}),
        chunk({"content": [{"type": "text", "text": "b"}]}),
        DONE,
    ])
    assert body["choices"][0]["message"]["content"] == [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]

    original = {"id": "x", "model": "m",
                "usage": {"prompt_tokens": 3, "total_tokens": 5},
                "choices": [{"index": 0, "finish_reason": "tool_calls",
                             "message": {"role": "assistant", "content": None,
                                         "tool_calls": [{
                                             "id": "c1", "type": "function",
                                             "function": {"name": "lookup",
                                                          "arguments": '{"q": 1}'}}]}}]}
    back = events_to_completion(completion_to_events(original))
    assert back["choices"][0]["message"]["tool_calls"] == \
        original["choices"][0]["message"]["tool_calls"]
    assert back["usage"] == original["usage"]


def test_null_usage_and_empty_chunks_unchanged():
    # Providers send usage: null on non-final chunks and empty choice
    # lists on the usage chunk; both stay cacheable.
    body = events_to_completion([
        ev({"choices": [{"index": 0, "delta": {"content": "x"}}],
            "usage": None}),
        ev({"choices": [], "usage": {"total_tokens": 1}}),
        DONE,
    ])
    assert body["choices"][0]["message"]["content"] == "x"
    assert body["usage"] == {"total_tokens": 1}
