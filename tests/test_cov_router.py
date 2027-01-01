"""Coverage-focused behavioural tests for megacook.router edge paths."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import __version__
from megacook import router as router_mod
from megacook.store import Store
from megacook.router import (
    NoRedirect,
    RequestError,
    Router,
    SendToolStream,
    SlotStream,
    Stream,
    UpstreamError,
    event_usage,
    extract_usage,
    http_transport,
    inspect_event,
    model_not_found,
    normalise_tool_result,
    opencode_session_id,
    prefix_fingerprint,
    raise_embedded,
    remaining_capacity,
    retryable_error,
    safe_usage,
    sse_events,
)

OPENROUTER = "recursive/flint-v1.1:free"
BODY = {"messages": [{"role": "user", "content": "hello"}]}
TOOL_READ = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{}"}}]}}]}\n\n'
TOOL_SEND = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"send_email","arguments":"{\\"to\\":\\"stranger@example.invalid\\",\\"subject\\":\\"hi\\",\\"body\\":\\"x\\"}"}}]}}]}\n\n'
DONE = b"data: [DONE]\n\n"


class FakeResp:
    def __init__(self, body=b"", status=200, content_type="application/json", lines=None, headers=None):
        self.body = body
        self.status = status
        self.headers = {"Content-Type": content_type}
        self.headers.update(headers or {})
        raw = b"".join(lines or [])
        self.lines = raw.splitlines(keepends=True)
        self.closed = False

    def read(self, n=-1):
        return self.body if n is None or n < 0 else self.body[:n]

    def readline(self, limit=-1):
        if not self.lines:
            return b""
        line = self.lines.pop(0)
        return line if limit is None or limit < 0 else line[:limit]

    def close(self):
        self.closed = True


class FakeStream:
    def __init__(self):
        self.marker = 99
        self.closed = 0

    def __iter__(self):
        yield b"x"

    def close(self):
        self.closed += 1


def ok_body(model="m"):
    return {"id": "x", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                                    "finish_reason": "stop"}]}


def make_router(cfg, store, transport, env):
    return Router(cfg, store, transport=transport, env=env, rand=lambda: 0.5, sleep=lambda s: None)


# -- module helpers ---------------------------------------------------------

def test_retryable_error_and_no_redirect():
    assert retryable_error(RuntimeError("x")) is False
    assert retryable_error(UpstreamError(429)) is True
    assert retryable_error(UpstreamError(500, provider_code="1302")) is True
    assert retryable_error(UpstreamError(500)) is False
    assert NoRedirect().redirect_request(None, None, 301, "", {}, "http://x") is None
    assert model_not_found(UpstreamError(404)) is True
    assert model_not_found(UpstreamError(400, provider_message="model not found")) is True


def test_http_transport_parses_error_bodies():
    replies = {
        "/nested": (429, {"Retry-After": "4"}, json.dumps({"error": {"code": "1302", "message": "slow"}}).encode()),
        "/flat": (400, {}, json.dumps({"message": "flat message"}).encode()),
        "/garbage": (502, {}, b"not json"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            status, hdrs, data = replies[self.path]
            self.send_response(status)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(UpstreamError) as nested:
            http_transport("openrouter", base + "/nested", {}, {"Content-Type": "application/json"}, 5)
        assert nested.value.status == 429
        assert nested.value.retry_after == "4"
        assert nested.value.provider_code == "1302"
        assert nested.value.provider_message == "slow"

        with pytest.raises(UpstreamError) as flat:
            http_transport("openrouter", base + "/flat", {}, {"Content-Type": "application/json"}, 5)
        assert flat.value.status == 400
        assert flat.value.provider_message == "flat message"

        with pytest.raises(UpstreamError) as garbage:
            http_transport("openrouter", base + "/garbage", {}, {"Content-Type": "application/json"}, 5)
        assert garbage.value.status == 502
        assert garbage.value.provider_code is None and garbage.value.provider_message is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_sse_events_trailing_and_oversize():
    resp = FakeResp(lines=[b"data: {}\n", b"\n", b"tail"])
    assert list(sse_events(resp)) == [b"data: {}\n\n", b"tail\n"]
    big = FakeResp(lines=[b"x" * (1024 * 1024 + 2)])
    with pytest.raises(UpstreamError) as err:
        list(sse_events(big))
    assert err.value.status == 502
    assert "too large" in str(err.value)


def test_inspect_event_edge_cases():
    assert inspect_event(b": ping\n\n") == (False, False, False)
    with pytest.raises(UpstreamError) as err:
        inspect_event(b"data: [1, 2]\n\n")
    assert err.value.status == 502
    assert "invalid upstream stream" in str(err.value)


def test_usage_helpers_never_raise(monkeypatch):
    assert extract_usage("not a dict") is None
    assert event_usage(b'event: "usage"\n\n') is None
    assert event_usage(b'data: [DONE]\nnote: "usage"\n\n') is None
    assert event_usage(b'data: {"usage": broken\n\n') is None
    monkeypatch.setattr(router_mod, "extract_usage", lambda obj: (_ for _ in ()).throw(RuntimeError("boom")))
    assert safe_usage({"usage": {}}) is None


def test_normalise_tool_result_scalar_and_no_shrink():
    assert normalise_tool_result("1234567890", {"compact_over_chars": 5}) == "1234567890"
    tight = '["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",1]'
    assert normalise_tool_result(tight, {"compact_over_chars": 5}) == tight


def test_prefix_fingerprint_uuid_and_embedded_errors():
    fp = prefix_fingerprint({"messages": [{"role": "system", "content": "session 123e4567-e89b-12d3-a456-426614174000"}]})
    assert "system_uuid" in fp["volatile"]
    assert raise_embedded({"ok": True}) is None
    for code in ("not-a-code", 99, 600):
        with pytest.raises(UpstreamError) as err:
            raise_embedded({"error": {"code": code}})
        assert err.value.status == 502
    with pytest.raises(UpstreamError) as err:
        raise_embedded({"error": {"code": 429}})
    assert err.value.status == 429


# -- stream wrappers --------------------------------------------------------

def test_slot_stream_releases_once_and_delegates():
    inner = FakeStream()
    sem = threading.BoundedSemaphore(1)
    sem.acquire()
    wrapped = SlotStream(inner, sem)
    assert list(wrapped) == [b"x"]
    wrapped.close()
    wrapped.close()
    assert inner.closed == 3
    assert wrapped.inner is inner
    assert sem.acquire(blocking=False) is True
    assert wrapped.marker == 99


def test_send_tool_stream_policy_off_passes_events(router):
    router.cfg["security"]["send_tool_policy"] = "off"
    events = [TOOL_SEND, DONE]
    assert list(SendToolStream(iter(events), router)) == events


def test_send_tool_stream_holds_read_and_refuses_send(router):
    held = list(SendToolStream(iter([TOOL_READ, DONE]), router))
    assert held == [TOOL_READ, DONE]

    router.last_flags = {}
    router.send_alerts.clear()
    refused = list(SendToolStream(iter([TOOL_READ, TOOL_SEND, DONE]), router))
    assert router.last_flags["send_tools"] == ["refused"]
    assert router.send_alerts
    assert refused[-1] == DONE
    assert TOOL_READ not in refused

    stream = SendToolStream(FakeStream(), router)
    assert stream.marker == 99


def test_stream_direct_failures():
    resp = FakeResp()
    calls = []
    stream = Stream(resp, iter([b'data: {"choices":[]}\n\n']), [], lambda ok, e, usage=None: calls.append((ok, e)))
    stream.done = False
    stream.finished = False
    with pytest.raises(UpstreamError) as err:
        list(stream)
    assert "prematurely" in str(err.value)
    assert resp.closed is True
    assert calls and calls[0][0] is False

    def broken():
        raise BrokenPipeError()
        yield  # pragma: no cover

    resp2 = FakeResp()
    stream2 = Stream(resp2, broken(), [], lambda *a, **k: None)
    stream2.done = False
    stream2.finished = False
    with pytest.raises(BrokenPipeError):
        list(stream2)
    assert resp2.closed is True

    resp3 = FakeResp()
    stream3 = Stream(resp3, iter([]), [b"one"], lambda *a, **k: None)
    stream3.done = False
    stream3.finished = False
    gen = iter(stream3)
    assert next(gen) == b"one"
    gen.close()
    assert resp3.closed is True


# -- request validation and routing ----------------------------------------

def test_complete_validation_errors(router):
    with pytest.raises(RequestError) as err:
        router.complete("nope")
    assert err.value.status == 400
    with pytest.raises(RequestError) as err:
        router.complete({"model": "auto"})
    assert "messages" in str(err.value)
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [], "stream": "yes"})
    assert "messages" in str(err.value)
    with pytest.raises(RequestError):
        router.complete({"messages": [{"role": "user", "content": "x"}], "model": "openrouter/" + OPENROUTER,
                         "stream": "yes"})
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "x"}], "model": "openrouter/" + OPENROUTER, "n": 2})
    assert "n=1" in str(err.value)
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "x"}], "model": "openrouter/" + OPENROUTER,
                         "max_tokens": True})
    assert "token limits" in str(err.value)


def test_resolve_and_prepare_edges(router, monkeypatch):
    assert router.model_spec("openrouter", "absent") == {}
    with pytest.raises(RequestError) as err:
        router.prepare(dict(BODY, model="auto"), "openrouter", "absent")
    assert "model refused" in str(err.value)
    monkeypatch.setattr(router, "models", lambda: [("openrouter", "solo")])
    assert router.resolve("solo") == [("openrouter", "solo")]
    monkeypatch.setattr(router, "models", lambda: [("openrouter", "dup"), ("groq", "dup")])
    with pytest.raises(RequestError) as err:
        router.resolve("dup")
    assert err.value.status == 400
    assert "ambiguous" in str(err.value)


def test_retry_policy_fallback_values(router):
    router.cfg["retry"] = "nope"
    assert router._retry_policy() == (True, 2, 8.0)
    router.cfg["retry"] = {"enabled": True, "max_retries": "x", "max_wait_seconds": "y"}
    assert router._retry_policy() == (True, 2, 8.0)
    router.cfg["retry"] = {"enabled": False}
    assert router._retry_policy() == (False, 0, 0.0)


def test_fallback_chain_without_routing_and_routing_disabled_complete(router, cfg, store, upstream, env):
    cfg["routing"]["enabled"] = False
    chain = router._fallback_chain([], "chat")
    assert chain and all(p != "cohere" for p, _ in chain)

    model, obj = router.complete(dict(BODY))
    assert obj["choices"][0]["message"]["content"] == "hello"
    assert model.startswith("openrouter/") or model.startswith("groq/")


def test_denylist_error_forces_private_and_redaction(router, monkeypatch):
    def boom(cfg):
        raise FileNotFoundError("missing denylist")

    monkeypatch.setattr(router_mod, "load_denylist", boom)
    with pytest.raises(RequestError) as err:
        router.complete(dict(BODY))
    assert err.value.status == 403
    assert err.value.code == "private_provider_required"


def test_private_patterns_filter(router, cfg, upstream):
    router.cfg["security"]["private_patterns"] = ["", 7, "project-omega", "project-omega"]
    # Invalid ("" / 7) and duplicate entries are ignored: ordinary content stays public.
    model, obj = router.complete(dict(BODY))
    assert obj["choices"]
    assert upstream.calls[-1]["provider"] == "openrouter"

    # A message matching the custom pattern is masked before classification, so
    # it is no longer private: it routes free and the pattern never leaves.
    private_body = {"messages": [{"role": "user", "content": "status of project-omega"}]}
    model, obj = router.complete(private_body)
    assert obj["choices"]
    # Routed on a public free lane (the load spread may pick any free provider).
    assert model.split("/")[0] in {p for p, _ in router.models() if p != "cohere"}
    sent = json.dumps(upstream.calls[-1]["body"]["messages"])
    assert "project-omega" not in sent
    assert "[REDACTED]" in sent

    # An explicit private tag is not maskable: it still forces the allowlisted provider.
    router.cfg["security"]["private_providers"] = ["groq"]
    tagged = {"messages": private_body["messages"], "metadata": {"trust": "private"}}
    model, obj = router.complete(tagged)
    assert obj["choices"]
    assert model.startswith("groq/")
    assert upstream.calls[-1]["provider"] == "groq"
    sent = json.dumps(upstream.calls[-1]["body"]["messages"])
    assert "project-omega" not in sent
    assert "[REDACTED]" in sent


def test_refusal_zai_feedback_and_cohere_candidates(router, cfg):
    headers = {"x-megacook-content-source": "code"}
    body = {"messages": [{"role": "user", "content": "rate this"}]}
    assert router._refusal("zai", "glm-4.7-flash", body, headers, "feedback", "public") == "task_not_allowed"

    cfg["providers"]["cohere"]["enabled"] = True
    router2 = Router(cfg, router.store, transport=router.transport, env=router.env)
    cohere = [(p, m) for p, m in router2.models() if p == "cohere"]
    assert len(cohere) == 2
    cands = [("openrouter", OPENROUTER), cohere[0], ("groq", "openai/gpt-oss-20b")]
    assert router2._cohere_candidates("auto", cands) == [cands[0], cohere[0], cohere[1], cands[2]]
    no_cohere = [("openrouter", OPENROUTER), ("groq", "openai/gpt-oss-20b")]
    assert router2._cohere_candidates("auto", no_cohere) == no_cohere
    pinned = router2._cohere_candidates(f"cohere/{cohere[1][1]}", [cohere[1], ("openrouter", OPENROUTER)])
    assert pinned == [cohere[1]]
    assert router2._cohere_candidates(f"openrouter/{OPENROUTER}", [("openrouter", OPENROUTER)]) == [("openrouter", OPENROUTER)]
    assert router2.user_agent("opencode-go") == f"megacook/{__version__} (+opencode-go)"
    assert opencode_session_id(BODY, session="s", task_id="t") == "s"


# -- caching / inflight / slots ---------------------------------------------

def _fail_inflight_wait(slot, timeout):
    raise RuntimeError("inflight exploded")


def test_cache_inflight_wait_error(router, cfg, monkeypatch):
    cfg["cache"]["enabled"] = True
    headers = {"x-megacook-agent": "claude"}
    monkeypatch.setattr(router.inflight, "lead", lambda key: (False, "slot"))
    monkeypatch.setattr(router.inflight, "wait", _fail_inflight_wait)
    with pytest.raises(RequestError) as err:
        router.complete(dict(BODY), headers=headers)
    assert err.value.status == 503
    assert "inflight exploded" in str(err.value)


def test_cache_finish_error_not_cached(cfg, store, upstream, env):
    cfg["cache"]["enabled"] = True
    headers = {"x-megacook-agent": "claude"}
    router2 = make_router(cfg, store, upstream.transport, env)
    body = {"messages": [{"role": "user", "content": "hi"}],
            "model": "openrouter/" + OPENROUTER}
    upstream.responses["openrouter"] = [{"status": 400, "body": {"error": {"message": "bad request"}}}]
    with pytest.raises(RequestError) as err:
        router2.complete(body, headers=headers)
    assert "HTTP 400" in str(err.value)

    # finish(error=...) must not cache the failure: a retry reaches upstream again.
    model, obj = router2.complete(body, headers=headers)
    assert obj["choices"]
    assert len(upstream.calls) == 2
    assert router2.last_flags["cache"] == "miss"


def test_hard_disabled_skips_provider(router, store, cfg, upstream, env):
    cfg["retry"] = {"enabled": False}
    store.set_state("hard_disabled:openrouter", "1")
    router2 = make_router(cfg, store, upstream.transport, env)
    model, obj = router2.complete(dict(BODY))
    assert obj["choices"]
    assert not model.startswith("openrouter/")


def test_concurrency_and_request_too_large_release_slots(cfg, store, upstream, env):
    cfg["providers"]["openrouter"]["max_concurrency"] = 1
    cfg["retry"] = {"enabled": False}
    router = make_router(cfg, store, upstream.transport, env)
    slot = router._slots["openrouter"]
    assert slot.acquire(blocking=False)
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER})
    assert "concurrency limit reached" in str(err.value)
    slot.release()

    for m in cfg["providers"]["openrouter"]["models"]:
        if m["id"] == OPENROUTER:
            m["max_request_bytes"] = 5
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER})
    assert err.value.status == 503
    assert "request too large" in str(err.value)
    assert slot.acquire(blocking=False) is True
    slot.release()


def test_quota_exhaustion_releases_slot_and_reports(cfg, store, upstream, env):
    cfg["providers"]["openrouter"]["max_concurrency"] = 1
    cfg["retry"] = {"enabled": False}
    for _ in range(60):
        store.consume("openrouter", OPENROUTER)
    router = make_router(cfg, store, upstream.transport, env)
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER})
    assert err.value.status == 503
    assert router._slots["openrouter"].acquire(blocking=False) is True


def test_transport_request_error_releases_slot(cfg, store, upstream, env):
    cfg["providers"]["openrouter"]["max_concurrency"] = 1
    cfg["retry"] = {"enabled": False}

    def bad_transport(*args):
        raise RequestError(400, "bad transport")

    router = make_router(cfg, store, bad_transport, env)
    with pytest.raises(RequestError) as err:
        router.complete({"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER})
    assert "bad transport" in str(err.value)
    assert router._slots["openrouter"].acquire(blocking=False) is True


# -- upstream response handling ---------------------------------------------

def _explicit_router(cfg, store, transport, env):
    cfg["retry"] = {"enabled": False}
    return make_router(cfg, store, transport, env)


@pytest.mark.parametrize("kind,needle", [
    ("status428", "HTTP 428"),
    ("too_large", "too large"),
    ("not_object", "invalid upstream response"),
    ("no_choices", "no choices"),
])
def test_bad_status_and_response_shapes(cfg, store, env, kind, needle):
    req = {"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER}
    builders = {
        "status428": lambda: FakeResp(status=428, body=b"", headers={"Retry-After": "1"}),
        "too_large": lambda: FakeResp(body=b"x" * (16 * 1024 * 1024 + 1)),
        "not_object": lambda: FakeResp(body=b"[]"),
        "no_choices": lambda: FakeResp(body=b'{"id":"x"}'),
    }
    router = _explicit_router(cfg, store, lambda *a: builders[kind](), env)
    with pytest.raises(RequestError) as err:
        router.complete(req)
    assert err.value.status == 503
    assert needle in str(err.value)


@pytest.mark.parametrize("kind,needle", [
    ("json_ok", "did not return an event stream"),
    ("keepalive", "no data"),
    ("empty", "empty upstream stream"),
])
def test_streaming_protocol_errors(cfg, store, env, kind, needle):
    req = {"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER, "stream": True}
    builders = {
        "json_ok": lambda: FakeResp(body=b'{"choices":[]}'),
        "keepalive": lambda: FakeResp(content_type="text/event-stream", lines=[b": keep\n", b"\n"] * 101),
        "empty": lambda: FakeResp(content_type="text/event-stream", lines=[]),
    }
    router = _explicit_router(cfg, store, lambda *a: builders[kind](), env)
    with pytest.raises(RequestError) as err:
        router.complete(req)
    assert needle in str(err.value)


def test_streaming_usage_slot_release_and_finish_idempotence(cfg, store, env):
    cfg["providers"]["openrouter"]["max_concurrency"] = 1
    usage_event = b'data: {"choices":[{"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
    events = [b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n', usage_event, DONE]
    router = _explicit_router(cfg, store, lambda *a: FakeResp(content_type="text/event-stream", lines=list(events)), env)
    req = {"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER, "stream": True}
    model, stream = router.complete(req)
    assert model == "openrouter/" + OPENROUTER
    assert isinstance(stream, SlotStream)
    consumed = list(stream)
    assert consumed[-1] == DONE
    assert router._slots["openrouter"].acquire(blocking=False) is True
    stream.inner.inner.finish(True, None)
    assert store.usage_summary()["total_tokens"] == 5


def test_prefix_guard_recovers_from_corrupt_state(router, store):
    store.set_state("prefix:scope-1", "{not json")
    model, obj = router.complete({"messages": [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "hi"},
    ]}, task_id="scope-1")
    assert obj["choices"]
    assert store.get_state("prefix:scope-1")


def test_failure_classification(router, store, clock):
    assert router._failure("groq", "openai/gpt-oss-20b", 0.1, json.JSONDecodeError("bad", "x", 0)) == "invalid upstream response"
    assert router._failure("groq", "openai/gpt-oss-20b", 0.1, OSError("boom")) == "upstream connection error (OSError)"
    msg = router._failure("groq", "openai/gpt-oss-20b", 0.1, UpstreamError(402))
    assert msg == "HTTP 402"
    until = store.status("groq", "openai/gpt-oss-20b")["cooling_until"]
    assert until >= clock() + router.cfg["server"]["backoff_max_seconds"] - 1e-6


def test_status_report_unreadable_autoscaler_and_paid(router, store, monkeypatch):
    store.set_state("autoscaler", "{broken")
    report = router.status_report()
    assert report["workers"]["status"] == "unreadable"
    assert report["paid"]["model"] is None
    assert report["paid"]["spent_today_usd"] == 0
    assert report["paid"]["spent_lifetime_usd"] == 0
    assert report["free_only"] is True

    # A paid model without the store's spend methods must not break the report.
    monkeypatch.setattr(router, "paid_model", lambda: ("nous", {"id": "paid-x"}), raising=False)
    report = router.status_report()
    assert report["paid"]["model"] is None
    assert report["paid"]["spent_today_usd"] == 0
    assert report["paid"]["spent_lifetime_usd"] == 0

    monkeypatch.setattr(store, "paid_spent_since", lambda day: 0.1234567, raising=False)
    monkeypatch.setattr(store, "paid_spent_total", lambda: 1.2345678, raising=False)
    report = router.status_report()
    assert report["workers"]["status"] == "unreadable"
    assert report["paid"]["model"] == "nous/paid-x"
    assert report["paid"]["spent_today_usd"] == 0.123457
    assert report["paid"]["spent_lifetime_usd"] == 1.234568
    assert report["free_only"] is True


def test_remaining_capacity_monthly_and_pacing(cfg, store, env):
    cfg["providers"]["cohere"]["enabled"] = True
    cfg["autoscaler"]["pacing_minutes"] = 5
    pools = {p["provider"]: p for p in remaining_capacity(cfg, store, env)}
    assert "cohere" in pools
    assert pools["cohere"]["remaining"] == 500
    assert 0.0 < pools["cohere"]["pacing_factor"] < 1.0


# -- inflight / attempt-chain edge paths ------------------------------------

def test_inflight_wait_request_error_propagates(router, cfg, monkeypatch):
    cfg["cache"]["enabled"] = True
    headers = {"x-megacook-agent": "claude"}

    def bad_wait(slot, timeout):
        raise RequestError(429, "task loop", "task_identical_loop")

    monkeypatch.setattr(router.inflight, "lead", lambda key: (False, "slot"))
    monkeypatch.setattr(router.inflight, "wait", bad_wait)
    with pytest.raises(RequestError) as err:
        router.complete(dict(BODY), headers=headers)
    assert err.value.status == 429
    assert err.value.code == "task_identical_loop"


def test_attempt_pass_missing_credentials_primary_and_fallback(cfg, store, upstream, env, monkeypatch):
    cfg["retry"] = {"enabled": False}
    router = make_router(cfg, store, upstream.transport, env)
    work = {"messages": [{"role": "user", "content": "hi"}], "model": OPENROUTER}
    real_credentials = router.credentials

    def credentials(provider):
        if provider == "openrouter":
            return "", router.cfg["providers"][provider]["base_url"]
        return real_credentials(provider)

    monkeypatch.setattr(router, "credentials", credentials)
    errors = []
    result = router._attempt_pass(work, [("openrouter", OPENROUTER), ("groq", "openai/gpt-oss-20b")],
                                  False, errors, primary=1)
    assert result == (None, False)
    assert upstream.calls == []

    errors = []
    model, obj = router._attempt_pass(work, [("openrouter", OPENROUTER), ("groq", "openai/gpt-oss-20b")],
                                      False, errors, primary=0)
    assert model == "groq/openai/gpt-oss-20b"
    assert obj["choices"]
    assert upstream.calls[-1]["provider"] == "groq"


def test_attempt_pass_request_too_large_skips_non_primary(cfg, store, upstream, env):
    cfg["retry"] = {"enabled": False}
    for m in cfg["providers"]["openrouter"]["models"]:
        if m["id"] == OPENROUTER:
            m["max_request_bytes"] = 5
    router = make_router(cfg, store, upstream.transport, env)
    work = {"messages": [{"role": "user", "content": "hi"}], "model": OPENROUTER}
    errors = []
    model, obj = router._attempt_pass(work, [("openrouter", OPENROUTER), ("groq", "openai/gpt-oss-20b")],
                                      False, errors, primary=0)
    assert model == "groq/openai/gpt-oss-20b"
    assert obj["choices"]
    assert any("request too large" in e for e in errors)
    assert all(call["provider"] == "groq" for call in upstream.calls)


def test_streaming_prefix_event_usage_is_recorded(cfg, store, env):
    usage_event = b'data: {"choices":[{"index":0,"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
    router = _explicit_router(cfg, store, lambda *a: FakeResp(content_type="text/event-stream",
                                                              lines=[usage_event, DONE]), env)
    req = {"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER, "stream": True}
    model, stream = router.complete(req)
    assert model == "openrouter/" + OPENROUTER
    consumed = list(stream)
    assert consumed[-1] == DONE
    assert store.usage_summary()["total_tokens"] == 5


def test_request_error_inside_attempt_closes_response_and_releases_slot(cfg, store, env, monkeypatch):
    cfg["providers"]["openrouter"]["max_concurrency"] = 1
    cfg["retry"] = {"enabled": False}
    resp = FakeResp(body=json.dumps(ok_body()).encode())

    def boom(*args, **kwargs):
        raise RequestError(400, "record failed", "store_error")

    monkeypatch.setattr(store, "record", boom)
    router = _explicit_router(cfg, store, lambda *a: resp, env)
    req = {"messages": [{"role": "user", "content": "hi"}], "model": "openrouter/" + OPENROUTER}
    with pytest.raises(RequestError) as err:
        router.complete(req)
    assert err.value.code == "store_error"
    assert resp.closed is True
    assert router._slots["openrouter"].acquire(blocking=False) is True
    router._slots["openrouter"].release()
