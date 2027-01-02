"""Lone surrogates in JSON payloads must not crash encoding (#337).

``json.loads`` yields a lone surrogate for a ``\\ud800`` escape in a client
request or an upstream reply.  Serialising such a value with
``ensure_ascii=False`` and encoding to UTF-8 raises ``UnicodeEncodeError``,
which turned a well-formed JSON request/reply into a 500 (or a dead stream)
at every hash, cache-key, payload-size and response-encoding site on the
chat path.  The fix keeps byte-identical UTF-8 output for well-formed text
and falls back to ASCII-escaped JSON only when a lone surrogate is present,
so the exact code points round-trip through ``json.loads``.
"""
import hashlib
import http.client
import json
import threading

from megacook.cache import cache_key, completion_to_events
from megacook.router import opencode_session_id, prefix_fingerprint, task_hash
from megacook.server import make_server

LONE = "bad\ud800text"
OTHER = "bad\udffftext"


def _body(content):
    return {"model": "groq/openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": content}]}


def test_cache_key_surrogate_request_is_stable_and_distinct():
    key = cache_key(_body(LONE), "agent", "public", "gate")
    assert key == cache_key(_body(LONE), "agent", "public", "gate")
    assert key != cache_key(_body(OTHER), "agent", "public", "gate")
    # Well-formed input keeps the historical hash (no cache invalidation).
    payload = {"agent": "agent", "trust": "public", "gate": "gate",
               "request": {"model": "groq/openai/gpt-oss-20b",
                           "messages": [{"role": "user", "content": "héllo"}]}}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False)
    assert cache_key(_body("héllo"), "agent", "public", "gate") == \
        hashlib.sha256(raw.encode()).hexdigest()


def test_completion_to_events_surrogate_round_trips():
    body = {"id": "x", "created": 1, "model": "m",
            "choices": [{"message": {"role": "assistant", "content": LONE,
                                     "tool_calls": [{"id": "c1", "type": "function",
                                                     "function": {"name": "f",
                                                                  "arguments": OTHER}}]},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1}}
    events = completion_to_events(body)
    assert events[-1] == b"data: [DONE]\n\n"
    frames = [json.loads(e.decode("utf-8").removeprefix("data: "))
              for e in events[:-1]]
    delta = frames[0]["choices"][0]["delta"]
    assert delta["content"] == LONE
    assert delta["tool_calls"][0]["function"]["arguments"] == OTHER
    # Well-formed non-ASCII stays raw UTF-8 on the wire, as before.
    clean = completion_to_events(
        {"choices": [{"message": {"content": "héllo"}, "finish_reason": "stop"}]})
    assert "héllo".encode("utf-8") in clean[0]


def test_task_hash_surrogate_request():
    assert task_hash(_body(LONE)) == task_hash(_body(LONE))
    assert task_hash(_body(LONE)) != task_hash(_body(OTHER))


def test_prefix_fingerprint_surrogate_system_and_tools():
    body = {"messages": [{"role": "system", "content": LONE},
                         {"role": "user", "content": "hi"}],
            "tools": [{"type": "function",
                       "function": {"name": "f", "description": OTHER}}]}
    fp = prefix_fingerprint(body)
    assert fp == prefix_fingerprint(body)
    changed = {"messages": [{"role": "system", "content": OTHER},
                            {"role": "user", "content": "hi"}],
               "tools": body["tools"]}
    assert fp["hash"] != prefix_fingerprint(changed)["hash"]


def test_opencode_session_id_surrogate_first_message():
    sid = opencode_session_id(_body(LONE))
    assert sid.startswith("megacook-")
    assert sid == opencode_session_id(_body(LONE))
    assert sid != opencode_session_id(_body(OTHER))


def test_prepare_surrogate_payload(router):
    prepared = router.prepare(_body(LONE), "groq", "openai/gpt-oss-20b")
    assert prepared is not None
    payload, _neurons = prepared
    assert payload["messages"][0]["content"] == LONE


def test_http_surrogate_request_and_reply_round_trip(cfg, router, upstream):
    cfg["cache"]["enabled"] = True
    router.cfg = cfg
    upstream.responses["groq"] = [{"body": {
        "id": "fake", "object": "chat.completion",
        "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": LONE},
                     "finish_reason": "stop"}],
    }}]
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        raw = json.dumps(_body(LONE)).encode("ascii")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=raw, headers={
            "Content-Type": "application/json",
            "X-Megacook-Agent": "surrogate-agent",
            "X-Megacook-Task-Id": "surrogate-task",
        })
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert resp.status == 200
    assert json.loads(data.decode("utf-8"))["choices"][0]["message"]["content"] == LONE
    # The upstream received the exact code points, not a replacement char.
    assert upstream.calls[0]["body"]["messages"][0]["content"] == LONE
