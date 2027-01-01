import threading

import pytest

from megacook.router import prefix_fingerprint
from megacook.server import make_server


@pytest.fixture
def local_server(router):
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join()


OR = "recursive/flint-v1.1:free"


def body_with(system="You are a helpful agent.", tools=None, **kw):
    b = {"model": "openrouter/" + OR,
         "messages": [{"role": "system", "content": system},
                      {"role": "user", "content": "hi"}]}
    if tools is not None:
        b["tools"] = tools
    b.update(kw)
    return b


TOOL_A = {"type": "function", "function": {"name": "read_file", "description": "read",
                                           "parameters": {"type": "object"}}}
TOOL_B = {"type": "function", "function": {"name": "write_file", "description": "write",
                                           "parameters": {"type": "object"}}}


def test_first_request_records_nothing_and_repeat_is_stable(router):
    router.complete(body_with(tools=[TOOL_A]), session="s1")
    assert router.stats()["prefix"]["changes"] == 0
    router.complete(body_with(tools=[TOOL_A]), session="s1")
    assert router.stats()["prefix"]["changes"] == 0


def test_system_prompt_timestamp_change_is_reported(router):
    router.complete(body_with(system="Now: 2026-12-29T08:00:00Z. Be helpful."), session="s2")
    router.complete(body_with(system="Now: 2026-12-29T09:11:22Z. Be helpful."), session="s2")
    p = router.stats()["prefix"]
    assert p["changes"] == 1
    reasons = p["recent"][0]["reasons"]
    assert "system_changed" in reasons and "system_timestamp" in reasons
    assert p["by_reason"]["system_timestamp"] == 1


def test_tool_order_change(router):
    router.complete(body_with(tools=[TOOL_A, TOOL_B]), session="s3")
    router.complete(body_with(tools=[TOOL_B, TOOL_A]), session="s3")
    p = router.stats()["prefix"]
    assert p["changes"] == 1
    assert p["recent"][0]["reasons"] == ["tool_order_change"]


def test_tools_changed(router):
    router.complete(body_with(tools=[TOOL_A]), session="s4")
    router.complete(body_with(tools=[TOOL_A, TOOL_B]), session="s4")
    assert router.stats()["prefix"]["recent"][0]["reasons"] == ["tools_changed"]


def test_whitespace_or_key_order_change(router):
    msg_a = {"role": "system", "content": "same"}
    msg_b = {"content": "same", "role": "system"}  # same data, different key order
    body_a = {"model": "openrouter/" + OR, "messages": [msg_a]}
    body_b = {"model": "openrouter/" + OR, "messages": [msg_b]}
    assert prefix_fingerprint(body_a)["canonical"] == prefix_fingerprint(body_b)["canonical"]
    assert prefix_fingerprint(body_a)["hash"] != prefix_fingerprint(body_b)["hash"]
    router.complete(body_a, session="s5")
    router.complete(body_b, session="s5")
    assert router.stats()["prefix"]["recent"][0]["reasons"] == ["whitespace_or_key_order"]


def test_sessions_are_independent(router):
    router.complete(body_with(system="A"), session="s6")
    router.complete(body_with(system="B"), session="s7")
    assert router.stats()["prefix"]["changes"] == 0


def test_unscoped_requests_do_not_share_a_default_bucket(router):
    router.complete(body_with(tools=[TOOL_A]))
    router.complete(body_with(tools=[TOOL_A, TOOL_B]))
    assert router.stats()["prefix"]["changes"] == 0


def test_prefix_change_via_http_header(local_server, router):
    import json
    import urllib.request

    def post(body, headers):
        data = json.dumps(body).encode()
        h = {"Content-Type": "application/json", **headers}
        req = urllib.request.Request(local_server + "/v1/chat/completions", data=data, headers=h)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as r:
            return r.status

    assert post(body_with(tools=[TOOL_A]), {"X-Megacook-Session": "http-1"}) == 200
    assert post(body_with(tools=[TOOL_A, TOOL_B]), {"X-Megacook-Session": "http-1"}) == 200
    p = router.stats()["prefix"]
    assert p["changes"] == 1
    assert p["recent"][0]["scope"] == "http-1"
    assert p["recent"][0]["reasons"] == ["tools_changed"]


def test_prefix_guard_config_defaults():
    from megacook.config import DEFAULT_TEMPLATE, load, validate

    cfg = load(DEFAULT_TEMPLATE)
    assert cfg["prefix_guard"] == {"enabled": True}
    del cfg["prefix_guard"]
    assert validate(cfg)["prefix_guard"] == {"enabled": True}
