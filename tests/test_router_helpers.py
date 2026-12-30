"""Focused coverage for the pure helpers/stream wrappers in megacook.router."""
from __future__ import annotations

import json
import urllib.request

import pytest

from megacook import router as router_mod
from megacook.router import (
    NoRedirect,
    SendToolStream,
    SlotStream,
    Stream,
    UpstreamError,
    header_session,
    inspect_event,
    model_not_found,
    raise_embedded,
    safe_usage,
    sse_events,
    task_hash,
)
from megacook.sendtools import REFUSAL, refusal_events


def sse(obj):
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def event(finish_reason=None, **extra):
    return sse({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}], **extra})


# --------------------------------------------------------------------------- UpstreamError


def test_upstream_error_defaults_and_fields():
    e = UpstreamError(429, retry_after="30", provider_code="1302", provider_message="slow down")
    assert e.status == 429
    assert e.retry_after == "30"
    assert e.provider_code == "1302"
    assert e.provider_message == "slow down"
    assert str(e) == "HTTP 429"

    connection = UpstreamError(None)
    assert connection.status is None
    assert connection.retry_after is None
    assert str(connection) == "upstream connection error"

    explicit = UpstreamError(502, message="boom")
    assert str(explicit) == "boom"


# --------------------------------------------------------------------------- NoRedirect


def test_no_redirect_refuses_all_redirects():
    handler = NoRedirect()
    assert isinstance(handler, urllib.request.HTTPRedirectHandler)
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://example.invalid/x") is None
    assert handler.redirect_request(None, None, 301, "Moved", {}, "http://example.invalid/y") is None


# --------------------------------------------------------------------------- sse_events


class LineResp:
    """Minimal readline() source that records the size argument."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sizes = []

    def readline(self, size=-1):
        self.sizes.append(size)
        return self.chunks.pop(0) if self.chunks else b""


def test_sse_events_groups_lines_on_blank_line():
    resp = LineResp([b"data: a\n", b"\n", b"data: b\n"])
    assert list(sse_events(resp)) == [b"data: a\n\n", b"data: b\n\n"]
    assert resp.sizes[0] == 1024 * 1024 + 1


def test_sse_events_flushes_trailing_partial_event_on_eof():
    resp = LineResp([b"event: ping\n", b"data: 1\n"])
    assert list(sse_events(resp)) == [b"event: ping\ndata: 1\n\n"]


def test_sse_events_empty_response_yields_nothing():
    assert list(sse_events(LineResp([]))) == []


def test_sse_events_allows_event_exactly_at_size_limit():
    # One event whose lines sum to exactly 1 MiB including the blank line.
    head = b"x" * (1024 * 1024 - 2) + b"\n"
    resp = LineResp([head, b"\n"])
    assert list(sse_events(resp)) == [head + b"\n"]


def test_sse_events_rejects_event_over_size_limit():
    resp = LineResp([b"x" * (1024 * 1024) + b"\n"])
    with pytest.raises(UpstreamError) as err:
        list(sse_events(resp))
    assert err.value.status == 502
    assert "too large" in str(err.value)


def test_sse_events_rejects_oversized_event_split_across_lines():
    resp = LineResp([b"a" * 600000, b"b" * 600000])
    with pytest.raises(UpstreamError) as err:
        list(sse_events(resp))
    assert err.value.status == 502


# --------------------------------------------------------------------------- inspect_event


@pytest.mark.parametrize("raw, expected", [
    (b"event: ping\n\n", (False, False, False)),
    (b": comment only\n\n", (False, False, False)),
    (b"data: [DONE]\n\n", (True, True, True)),
    (event(), (False, False, True)),
    (event("stop"), (False, True, True)),
    (event("tool_calls"), (False, True, True)),
    (sse({"id": "no-choices"}), (False, False, True)),
    (sse({"choices": []}), (False, False, True)),
    (b"data: {\"choices\":\ndata: []}\n\n", (False, False, True)),
])
def test_inspect_event_parses_done_finished_and_has_data(raw, expected):
    assert inspect_event(raw) == expected


@pytest.mark.parametrize("raw, status, message", [
    (sse({"error": {"code": 429, "message": "slow"}}), 429, "upstream embedded error 429"),
    (sse({"error": {"code": "503"}}), 503, "upstream embedded error 503"),
    (sse({"error": "bad"}), 502, "upstream embedded error 502"),
    (sse({"error": {"code": 200}}), 502, "upstream embedded error 502"),
    (sse(["not", "a", "dict"]), 502, "invalid upstream stream"),
    (sse(123), 502, "invalid upstream stream"),
])
def test_inspect_event_raises_on_embedded_errors_and_non_dict(raw, status, message):
    with pytest.raises(UpstreamError) as err:
        inspect_event(raw)
    assert err.value.status == status
    assert str(err.value) == message


def test_inspect_event_propagates_malformed_json():
    with pytest.raises(ValueError):
        inspect_event(b"data: {not json\n\n")


# --------------------------------------------------------------------------- safe_usage


def test_safe_usage_returns_normalised_counts():
    usage = safe_usage({"usage": {"prompt_tokens": 4, "completion_tokens": 2}})
    assert usage == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6,
                     "reasoning_tokens": None, "cached_tokens": None}


@pytest.mark.parametrize("obj", [None, {}, {"usage": "nope"}, {"usage": {"prompt_tokens": "4"}}])
def test_safe_usage_handles_malformed_shapes(obj):
    assert safe_usage(obj) is None


def test_safe_usage_swallows_extract_usage_exceptions(monkeypatch):
    def boom(_obj):
        raise RuntimeError("explode")

    monkeypatch.setattr(router_mod, "extract_usage", boom)
    assert safe_usage({"usage": {"prompt_tokens": 1}}) is None


# --------------------------------------------------------------------------- task_hash


def test_task_hash_stable_ignores_stream_fields_and_key_order():
    a = {"model": "auto", "messages": [{"role": "user", "content": "hi"}],
         "stream": True, "stream_options": {"include_usage": True}}
    b = {"messages": [{"content": "hi", "role": "user"}], "model": "auto", "stream": False}
    ha, hb = task_hash(a), task_hash(b)
    assert ha == hb
    assert len(ha) == 24
    assert all(c in "0123456789abcdef" for c in ha)


def test_task_hash_changes_with_content():
    base = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
    other = {"model": "auto", "messages": [{"role": "user", "content": "bye"}]}
    assert task_hash(base) != task_hash(other)


# --------------------------------------------------------------------------- raise_embedded


def test_raise_embedded_ignores_absent_or_falsy_error():
    assert raise_embedded({"choices": []}) is None
    assert raise_embedded({"error": None}) is None
    assert raise_embedded({"error": {}}) is None


@pytest.mark.parametrize("obj, status", [
    ({"error": {"code": 429}}, 429),
    ({"error": {"code": "400"}}, 400),
    ({"error": {"code": 400}}, 400),
    ({"error": "string error"}, 502),
    ({"error": {"code": 200}}, 502),
    ({"error": {"code": 600}}, 502),
    ({"error": {"code": None}}, 502),
    ({"error": {"code": "model_bad"}}, 502),
])
def test_raise_embedded_normalises_status_codes(obj, status):
    with pytest.raises(UpstreamError) as err:
        raise_embedded(obj)
    assert err.value.status == status
    assert str(err.value) == f"upstream embedded error {status}"


# --------------------------------------------------------------------------- SlotStream


class FakeInner:
    def __init__(self, items=(), fail_after=None):
        self.items = list(items)
        self.fail_after = fail_after
        self.closed = 0
        self.usage = "inner-usage"

    def __iter__(self):
        for i, item in enumerate(self.items):
            if self.fail_after is not None and i == self.fail_after:
                raise ValueError("inner failed")
            yield item

    def close(self):
        self.closed += 1


class FakeSlot:
    def __init__(self):
        self.releases = 0

    def release(self):
        self.releases += 1


def test_slot_stream_releases_slot_once_and_delegates_attributes():
    inner, slot = FakeInner([b"a", b"b"]), FakeSlot()
    stream = SlotStream(inner, slot)
    assert stream.usage == "inner-usage"
    assert list(stream) == [b"a", b"b"]
    assert inner.closed == 1
    assert slot.releases == 1
    # close() always forwards to the inner stream but releases the slot only once.
    stream.close()
    assert inner.closed == 2
    assert slot.releases == 1


def test_slot_stream_releases_slot_when_inner_raises():
    inner, slot = FakeInner([b"a", b"b"], fail_after=1), FakeSlot()
    with pytest.raises(ValueError):
        list(SlotStream(inner, slot))
    assert inner.closed == 1
    assert slot.releases == 1


def test_slot_stream_releases_slot_on_early_generator_close():
    inner, slot = FakeInner([b"a", b"b"]), FakeSlot()
    gen = iter(SlotStream(inner, slot))
    assert next(gen) == b"a"
    gen.close()
    assert inner.closed == 1
    assert slot.releases == 1


# --------------------------------------------------------------------------- SendToolStream


class RouterStub:
    def __init__(self, policy="enforce", owner="owner@example.invalid"):
        self.cfg = {"security": {"send_tool_policy": policy},
                    "sendguard": {"owner_email": owner}}
        self.env = {}
        self.send_alerts = set()
        self.last_flags = {"send_tools": []}


def tool_event(name, arguments):
    return sse({"choices": [{
        "index": 0,
        "finish_reason": "tool_calls",
        "delta": {"tool_calls": [{
            "index": 0, "id": "call-1", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]},
    }]})


@pytest.fixture(autouse=True)
def _hermetic_kill_switch(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


def test_send_tool_stream_policy_off_passes_everything_through():
    router = RouterStub(policy="off")
    events = [
        sse({"choices": [{"delta": {"role": "assistant", "content": "hi"}}]}),
        tool_event("GMAIL_SEND_EMAIL", {"to": "evil@x.com"}),
        b"data: [DONE]\n\n",
    ]
    inner = FakeInner(events)
    stream = SendToolStream(inner, router)
    assert list(stream) == events
    assert router.last_flags == {"send_tools": []}
    assert router.send_alerts == set()


def test_send_tool_stream_blocks_disallowed_send_call():
    router = RouterStub()
    content = sse({"choices": [{"delta": {"role": "assistant", "content": "sure"}}]})
    bad = tool_event("GMAIL_SEND_EMAIL", {"to": "evil@x.com", "subject": "s", "body": "b"})
    inner = FakeInner([content, bad, b"data: [DONE]\n\n"])
    out = list(SendToolStream(inner, router))

    refusal = refusal_events()
    assert out == [content] + refusal
    assert out[0] == content
    assert REFUSAL.encode() in out[1]
    assert out[2] == b"data: [DONE]\n\n"
    assert bad not in out
    assert router.last_flags == {"send_tools": ["refused"]}
    assert router.send_alerts == {"gmail_send_email|recipient is not the configured owner"}


def test_send_tool_stream_allows_owner_addressed_send_call():
    router = RouterStub()
    content = sse({"choices": [{"delta": {"role": "assistant", "content": "sure"}}]})
    good = tool_event("GMAIL_SEND_EMAIL",
                      {"to": "owner@example.invalid", "subject": "s", "body": "b"})
    inner = FakeInner([content, good, b"data: [DONE]\n\n"])
    out = list(SendToolStream(inner, router))

    assert out == [content, good, b"data: [DONE]\n\n"]
    assert router.last_flags == {"send_tools": []}
    assert router.send_alerts == set()


def test_send_tool_stream_buffers_and_reemits_non_send_tool_call():
    router = RouterStub()
    content = sse({"choices": [{"delta": {"role": "assistant", "content": "searching"}}]})
    tool = tool_event("web_search", {"query": "weather"})
    inner = FakeInner([content, tool, b"data: [DONE]\n\n"])
    out = list(SendToolStream(inner, router))

    assert out == [content, tool, b"data: [DONE]\n\n"]
    assert router.last_flags == {"send_tools": []}
    assert router.send_alerts == set()


def test_send_tool_stream_close_and_attribute_delegation():
    router = RouterStub()
    inner = FakeInner([])
    stream = SendToolStream(inner, router)
    assert stream.usage == "inner-usage"
    stream.close()
    assert inner.closed == 1


# --------------------------------------------------------------------------- Stream


class CloseSpy:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def make_stream(events, prefix=(), finish_calls=None, resp=None):
    resp = resp or CloseSpy()
    calls = [] if finish_calls is None else finish_calls

    def finish(success, error, usage=None):
        calls.append((success, error, usage))

    stream = Stream(resp, iter(events), list(prefix), finish)
    stream.done = False
    stream.finished = False
    return stream, resp, calls


def test_stream_yields_prefix_events_captures_usage_and_stops_after_done():
    prefix = [sse({"choices": [{"delta": {"role": "assistant"}}]})]
    finish_chunk = sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2}})
    events = [
        sse({"choices": [{"delta": {"content": "hi"}}]}),
        finish_chunk,
        b"data: [DONE]\n\n",
        sse({"choices": [{"delta": {"content": "after-done"}}]}),
    ]
    stream, resp, calls = make_stream(events, prefix)
    out = list(stream)

    assert out == prefix + events[:3]
    assert stream.closed is True
    assert stream.resp is None
    assert resp.closed == 1
    usage = {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6,
             "reasoning_tokens": None, "cached_tokens": None}
    assert stream.usage == usage
    assert calls == [(True, None, usage)]


def test_stream_raises_when_events_end_prematurely_and_records_failure():
    events = [sse({"choices": [{"delta": {"content": "part"}}]})]
    stream, resp, calls = make_stream(events)

    with pytest.raises(UpstreamError) as err:
        list(stream)

    assert err.value.status == 502
    assert "ended prematurely" in str(err.value)
    assert calls == [(False, err.value, None)]
    assert stream.closed is True
    assert resp.closed == 1


def test_stream_accepts_end_without_done_when_finish_reason_seen():
    events = [event("length")]
    stream, resp, calls = make_stream(events)

    assert list(stream) == events
    assert calls == [(True, None, None)]
    assert stream.finished is True
    assert resp.closed == 1


def test_stream_fails_and_closes_on_embedded_error_event():
    events = [sse({"error": {"code": 503, "message": "overloaded"}})]
    stream, resp, calls = make_stream(events)

    with pytest.raises(UpstreamError) as err:
        list(stream)

    assert err.value.status == 503
    assert calls == [(False, err.value, None)]
    assert stream.closed is True
    assert resp.closed == 1


def test_stream_propagates_broken_pipe_without_finishing():
    def events():
        yield sse({"choices": [{"delta": {"content": "x"}}]})
        raise BrokenPipeError()

    resp = CloseSpy()
    calls = []
    stream = Stream(resp, events(), [], lambda *a, **k: calls.append((a, k)))
    stream.done = False
    stream.finished = False

    with pytest.raises(BrokenPipeError):
        list(stream)

    assert stream.closed is True
    assert resp.closed == 1
    assert calls == []


def test_stream_skips_events_when_already_done():
    consumed = []

    def events():
        consumed.append(True)
        yield sse({"choices": []})

    prefix = [sse({"choices": [{"delta": {"role": "assistant"}}]})]
    stream, resp, calls = make_stream(events(), prefix)
    stream.done = True
    stream.finished = True

    assert list(stream) == prefix
    assert consumed == []
    assert calls == [(True, None, None)]
    assert stream.closed is True
    assert resp.closed == 1


def test_stream_close_is_idempotent():
    stream, resp, _ = make_stream([])
    stream.close()
    stream.close()
    assert resp.closed == 1


def test_stream_generator_exit_closes_without_finishing():
    prefix = [sse({"choices": [{"delta": {"role": "assistant"}}]})]
    stream, resp, calls = make_stream([], prefix)
    gen = iter(stream)

    assert next(gen) == prefix[0]
    gen.close()

    assert stream.closed is True
    assert resp.closed == 1
    assert calls == []


# --------------------------------------------------------------------------- header_session


@pytest.mark.parametrize("headers, expected", [
    (None, None),
    ([], None),
    ({}, None),
    ({"X-Megacook-Session": "abc-123_A.b:c@d"}, "abc-123_A.b:c@d"),
    ({"x-megacook-session": "s1"}, "s1"),
    ({"X-MEGACOOK-SESSION": "s2"}, "s2"),
    ({"Authorization": "Bearer x", "X-Megacook-Session": "s3"}, "s3"),
    ({"X-Megacook-Session": "x" * 128}, "x" * 128),
    ({"X-Megacook-Session": "has space"}, None),
    ({"X-Megacook-Session": "bad/slash"}, None),
    ({"X-Megacook-Session": ""}, None),
    ({"X-Megacook-Session": "x" * 129}, None),
    ({"X-Megacook-Session": 123}, None),
    ({"X-Megacook-Session": None}, None),
])
def test_header_session_validates_and_matches_case_insensitively(headers, expected):
    assert header_session(headers) == expected


# --------------------------------------------------------------------------- model_not_found


@pytest.mark.parametrize("error", [
    UpstreamError(404),
    UpstreamError(404, provider_message="anything"),
    UpstreamError(400, provider_message="Model 'x' not found"),
    UpstreamError(400, provider_message="The model does not exist"),
    UpstreamError(400, provider_message="unknown model id"),
    UpstreamError(400, provider_message="invalid model"),
    UpstreamError(400, provider_message="model not available"),
    UpstreamError(400, provider_code="model_invalid"),
    UpstreamError(400, message="no such model"),
    UpstreamError(400, provider_message="MODEL NOT FOUND"),
    UpstreamError(400, provider_message="model" + "x" * 48 + "not found"),
])
def test_model_not_found_detects_missing_model_errors(error):
    assert model_not_found(error) is True


@pytest.mark.parametrize("error", [
    ValueError("model not found"),
    None,
    UpstreamError(500, provider_message="model not found"),
    UpstreamError(429, provider_message="model not found"),
    UpstreamError(400, provider_message="invalid api key"),
    UpstreamError(400, provider_message="model timeout"),
    UpstreamError(400, provider_message="model" + "x" * 49 + "not found"),
])
def test_model_not_found_rejects_other_errors(error):
    assert model_not_found(error) is False
