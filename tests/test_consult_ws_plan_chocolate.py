"""Offline websocket/CDP connection plan: explains, redacts, connects to nothing."""
from __future__ import annotations

import json
import math

import pytest

from megacook.consult import ws as ws_module
from megacook.consult.ws import connection_plan, explain_connection

SECRET = "s3cr3t-value-xyz"


def test_websocket_loopback_plan_shows_endpoint_and_limits():
    plan = connection_plan("ws://127.0.0.1:9222/devtools/page/t1", timeout=12)
    assert plan["ok"] is True
    assert plan["offline"] is True and plan["connects"] is False
    assert plan["kind"] == "websocket"
    assert plan["scheme"] == "ws"
    assert plan["host"] == "127.0.0.1"
    assert plan["port"] == 9222 and plan["port_explicit"] is True
    assert plan["path"] == "/devtools/page/t1"
    assert plan["loopback"] is True
    assert plan["redacted_url"] == "ws://127.0.0.1:9222/devtools/page/t1"
    assert plan["timeout"] == 12.0
    assert plan["reasons"] == []
    assert plan["limits"] == {
        "max_frame_payload": ws_module.MAX_FRAME_PAYLOAD,
        "max_message_size": ws_module.MAX_MESSAGE_SIZE,
        "max_http_body_size": ws_module.MAX_HTTP_BODY_SIZE,
        "max_control_payload": 125,
        "max_handshake_header": 65536,
        "max_timeout": ws_module.MAX_TIMEOUT,
    }
    json.dumps(plan)  # plain JSON-serialisable data only


@pytest.mark.parametrize("url,host,port,path", [
    ("ws://localhost/devtools/browser/abc", "localhost", 80, "/devtools/browser/abc"),
    ("ws://LOCALHOST:9222/", "localhost", 9222, "/"),
    ("ws://[::1]:9222/x", "::1", 9222, "/x"),
    ("ws://127.0.0.1", "127.0.0.1", 80, "/"),
])
def test_loopback_spellings_and_defaults(url, host, port, path):
    plan = connection_plan(url)
    assert plan["ok"] is True and plan["loopback"] is True
    assert (plan["host"], plan["port"], plan["path"]) == (host, port, path)
    if ":9222" not in url:
        assert plan["port_explicit"] is False


def test_cdp_http_plan():
    plan = connection_plan("http://127.0.0.1:9222", timeout=10)
    assert plan["ok"] is True
    assert plan["kind"] == "cdp_http"
    assert plan["path"] == "/"
    assert plan["redacted_url"] == "http://127.0.0.1:9222/"
    text = explain_connection("http://127.0.0.1:9222", timeout=10)
    assert "OK" in text and "cdp_http" in text
    assert "connects to nothing" in text
    assert str(ws_module.MAX_HTTP_BODY_SIZE) in text


@pytest.mark.parametrize("url", [
    "ws://10.0.0.5:9222/x",
    "ws://192.168.1.20:9222/x",
    "ws://example.com:9222/x",
    "ws://127.0.0.2:9222/x",          # loopback range, but loopback_only refuses it
    "ws://0.0.0.0:9222/x",
    "ws://2130706433:9222/x",          # integer spelling of 127.0.0.1
    "ws://0x7f.0.0.1:9222/x",
    "ws://0177.0.0.1:9222/x",
    "ws://localhost.:9222/x",          # trailing dot: refused by loopback_only
    "ws://evil.localhost:9222/x",
    "ws://[::ffff:127.0.0.1]:9222/x",
    "ws://[::1%25eth0]:9222/x",        # zone id
    "http://[fe80::1]:9222/",
])
def test_non_loopback_refused_mirroring_loopback_only(url):
    plan = connection_plan(url)
    assert plan["ok"] is False
    assert plan["loopback"] is False
    assert any("loopback" in r for r in plan["reasons"])


def test_credentials_and_query_secrets_never_echoed():
    url = f"ws://user:{SECRET}@127.0.0.1:9222/devtools/page/t1?token={SECRET}&x=1#{SECRET}"
    plan = connection_plan(url)
    assert plan["ok"] is False  # embedded credentials are never blessed
    assert plan["has_credentials"] is True
    assert plan["has_query"] is True and plan["query_param_count"] == 2
    assert plan["has_fragment"] is True
    assert plan["redacted_url"] == "ws://127.0.0.1:9222/devtools/page/t1"
    blob = json.dumps(plan) + explain_connection(url)
    assert SECRET not in blob and "user" not in blob and "token" not in blob


def test_query_only_websocket_ok_but_omitted_and_noted():
    plan = connection_plan(f"ws://127.0.0.1:9222/x?token={SECRET}")
    assert plan["ok"] is True
    assert plan["has_query"] is True and plan["query_param_count"] == 1
    assert SECRET not in json.dumps(plan)
    assert any("query" in n and "omitted" in n for n in plan["notes"])


@pytest.mark.parametrize("url", [
    f"http://127.0.0.1:9222/?token={SECRET}",   # query breaks CDP /json/* paths
    f"http://127.0.0.1:9222/#{SECRET}",
    f"http://user:{SECRET}@127.0.0.1:9222/",
])
def test_cdp_http_query_fragment_credentials_refused_without_leak(url):
    plan = connection_plan(url)
    assert plan["ok"] is False
    assert SECRET not in json.dumps(plan) + explain_connection(url)


@pytest.mark.parametrize("url", [
    "",
    "   ",
    "127.0.0.1:9222/x",                 # no scheme
    "/devtools/page/t1",                # relative
    "wss://127.0.0.1:9222/x",           # client only speaks ws://
    "https://127.0.0.1:9222/",          # CDP discovery here is http://
    "ftp://127.0.0.1:9222/x",
    "ws:///devtools/page/t1",           # missing host (Tab refuses; no silent default)
    "ws://:9222/x",
    "ws://127.0.0.1:0/x",
    "ws://127.0.0.1:65536/x",
    "ws://127.0.0.1:99999999999999999999/x",
    "ws://127.0.0.1:notaport/x",
    "ws://127.0.0.1:-1/x",
    "ws://127.0.0.1:9222/has space",
    "ws://127.0.0.1:9222/x\r\nInjected: 1",
    "ws://127.0.0.1:9222\\@evil.example/x",
    "ws://127.0.0.1:9222/ünïcode",
    "ws://[::1:9222/x",                 # malformed IPv6
    None,
    9222,
    b"ws://127.0.0.1:9222/x",
    ["ws://127.0.0.1:9222/x"],
])
def test_malformed_refused_without_raising(url):
    plan = connection_plan(url)
    assert plan["ok"] is False
    assert plan["reasons"]
    assert plan["connects"] is False
    json.dumps(plan)


def test_huge_input_refused_bounded_and_not_echoed():
    url = "ws://127.0.0.1:9222/" + SECRET + "x" * 100_000
    plan = connection_plan(url)
    assert plan["ok"] is False
    assert any("too long" in r for r in plan["reasons"])
    assert SECRET not in json.dumps(plan)
    assert len(json.dumps(plan)) < 2000
    assert len(explain_connection(url)) < 2000


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1, True, "30", 10**400, 86401, None])
def test_bad_timeout_is_a_reason_not_a_crash_or_leak(bad):
    plan = connection_plan("ws://127.0.0.1:9222/x", timeout=bad)
    assert plan["ok"] is False
    assert plan["timeout"] is None
    assert any("timeout" in r for r in plan["reasons"])
    assert len(json.dumps(plan)) < 2000


def test_zero_and_max_timeout_ok():
    assert connection_plan("ws://127.0.0.1/x", timeout=0)["ok"] is True
    assert connection_plan("ws://127.0.0.1/x", timeout=86400)["timeout"] == 86400.0


def test_plan_connects_to_nothing_and_creates_nothing(monkeypatch, tmp_path):
    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("plan must not touch the network")

    monkeypatch.setattr(ws_module.socket, "create_connection", boom)
    monkeypatch.setattr(ws_module, "urlopen", boom)
    monkeypatch.chdir(tmp_path)
    for url in ("ws://127.0.0.1:9222/x", "http://localhost:9222",
                "ws://example.com/x", "not a url"):
        assert connection_plan(url)["connects"] is False
        assert "connects to nothing" in explain_connection(url)
    assert list(tmp_path.iterdir()) == []


def test_explain_refused_is_clear_and_redacted():
    text = explain_connection(f"ws://user:{SECRET}@example.com:9222/x?token={SECRET}")
    assert "REFUSED" in text
    assert "loopback" in text
    assert SECRET not in text and "user" not in text
    assert "example.com" in text  # host itself is not a secret; user supplied it
