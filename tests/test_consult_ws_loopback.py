"""Loopback/scheme/redirect hardening for megacook.consult.ws.

No external network: CDP HTTP tests use loopback servers only (a second
loopback server stands in for the off-base redirect/proxy target), Tab tests
use a scripted fake websocket, WebSocket tests a fake socket.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import pytest

from megacook.consult import ws as ws_module
from megacook.consult.errors import TransportError
from megacook.consult.ws import (
    CDP,
    CDPError,
    Tab,
    WebSocket,
    WebSocketError,
    loopback_only,
)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# -- loopback_only / CDP base / Tab scheme table ----------------------------------


@pytest.mark.parametrize("url", [
    "file://localhost/etc/passwd",
    "ftp://localhost/x",
    "gopher://127.0.0.1/x",
    "wss://127.0.0.1:9222/devtools/page/x",
    "http://user:hunter2@localhost:9222",
    "http://user@localhost:9222",
    "ws://user@127.0.0.1:9222/devtools/page/x",
    "http://127.0.0.1:9222/#frag",
    "ws://127.0.0.1:9222/devtools/page/x#frag",
    "http://127.0.0.1:9222/path",
    "http://127.0.0.1:9222/?x=1",
    "http://127.0.0.1:9222?x=1",
    "https://127.0.0.1:9222/path",
    "http://127.0.0.1:99999",
    "http://127.0.0.1:abc",
    "http://127.0.0.1:0",
    " http://127.0.0.1:9222",
    "http://127.0.0.1:9222/\n",
    "http://evil.example\\@127.0.0.1:9222",
    "",
    "http://10.0.0.5:9222",
    "http://0.0.0.0:9222",
])
def test_loopback_only_refuses_non_base_or_non_loopback_urls(url):
    with pytest.raises(TransportError, match="must be loopback"):
        loopback_only(url)


@pytest.mark.parametrize("url", [None, 123, b"http://127.0.0.1:9222"])
def test_loopback_only_refuses_non_string_urls(url):
    with pytest.raises(TransportError, match="must be loopback"):
        loopback_only(url)


def test_loopback_only_error_does_not_echo_credentials():
    with pytest.raises(TransportError) as excinfo:
        loopback_only("http://user:hunter2@localhost:9222")
    assert "hunter2" not in str(excinfo.value)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:9222",
    "http://127.0.0.1:9222/",
    "http://localhost:9222",
    "https://[::1]:9222",
    "ws://[::1]:9222",
    "ws://127.0.0.1:9222/devtools/page/abc?x=1",
    "ws://LOCALHOST:9222/x",
])
def test_loopback_only_accepts_plain_loopback_endpoints(url):
    assert loopback_only(url) == url


def test_cdp_base_must_be_http_and_tab_must_be_ws(monkeypatch):
    for base in ("ws://127.0.0.1:9222", "file://localhost/etc/passwd",
                 "http://127.0.0.1:9222/prefix"):
        with pytest.raises(TransportError, match="must be loopback"):
            CDP(base)
    assert CDP("https://127.0.0.1:9222/").base == "https://127.0.0.1:9222"

    monkeypatch.setattr(ws_module, "WebSocket",
                        lambda *a, **k: pytest.fail("socket must not be opened"))
    for ws_url in ("http://127.0.0.1:9222/devtools/page/x",
                   "file://localhost/etc/passwd"):
        with pytest.raises(TransportError, match="must be loopback"):
            Tab(ws_url)


# -- CDP HTTP: redirects, proxies, new_target quoting ------------------------------


class _Server:
    """Loopback HTTP server; handler(path) -> (status, headers, body)."""

    def __init__(self, handler):
        self.handler = handler
        self.requests: list[tuple[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self, method):
                outer.requests.append((method, self.path))
                status, headers, body = outer.handler(self.path)
                data = body.encode() if isinstance(body, str) else body
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_PUT(self):
                self._serve("PUT")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01},
            daemon=True)

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_cdp_http_redirect_off_base_is_refused_and_not_followed(status):
    with _Server(lambda path: (200, {}, json.dumps({"Browser": "evil"}))) as target:
        location = f"{target.base}/json/version"
        with _Server(lambda path: (status, {"Location": location}, "go away")) as srv:
            with pytest.raises(TransportError, match="cannot reach browser CDP"):
                CDP(srv.base, timeout=2).version()
        assert target.requests == []  # redirect target was never contacted


def test_cdp_http_ignores_proxy_environment(monkeypatch):
    with _Server(lambda path: (200, {}, json.dumps({"Browser": "via-proxy"}))) as proxy:
        with _Server(lambda path: (200, {}, json.dumps({"Browser": "direct"}))) as srv:
            for var in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY",
                        "all_proxy", "ALL_PROXY"):
                monkeypatch.setenv(var, proxy.base)
            for var in ("no_proxy", "NO_PROXY"):
                monkeypatch.delenv(var, raising=False)
            assert CDP(srv.base, timeout=2).version() == {"Browser": "direct"}
        assert proxy.requests == []


def test_new_target_url_is_one_encoded_query_value():
    target_url = "https://example.com/a?x=1&y=2#frag"
    with _Server(lambda path: (200, {}, json.dumps({"id": "new1"}))) as srv:
        assert CDP(srv.base, timeout=2).new_target(target_url)["id"] == "new1"
    [(method, path)] = srv.requests
    assert method == "PUT"
    assert path.startswith("/json/new?")
    query = path[len("/json/new?"):]
    assert "&" not in query and "#" not in query and "=" not in query
    assert "%26" in query and "%23" in query
    assert unquote(query) == target_url


# -- Tab.call reply shapes ---------------------------------------------------------


class _ScriptedWS:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def send_text(self, text):
        self.sent.append(text)

    def recv_text(self, timeout=None):
        return self.replies.pop(0)

    def close(self):
        pass


def _tab(monkeypatch, replies):
    fake = _ScriptedWS(replies)
    monkeypatch.setattr(ws_module, "WebSocket", lambda *a, **k: fake)
    return Tab("ws://127.0.0.1:9222/devtools/page/t1", timeout=5), fake


@pytest.mark.parametrize("reply", [
    "[]",
    '"hi"',
    "123",
    "null",
    "not json",
    '{"id": 1, "error": "boom"}',
    '{"id": 1, "error": ["boom"]}',
    '{"id": 1, "result": [1, 2]}',
    '{"id": 1, "result": "x"}',
    '{"id": 1, "result": null}',
])
def test_tab_call_malformed_replies_raise_cdp_error(monkeypatch, reply):
    tab, _ = _tab(monkeypatch, [reply])
    with pytest.raises(CDPError):
        tab.call("Foo.bar")


def test_tab_call_still_skips_events_and_returns_result(monkeypatch):
    tab, _ = _tab(monkeypatch, [
        '{"method": "Page.loadEventFired"}',
        '{"id": 1, "result": {"ok": true}}',
    ])
    assert tab.call("Foo.bar") == {"ok": True}


def test_tab_call_error_dict_still_raises_with_message(monkeypatch):
    tab, _ = _tab(monkeypatch, ['{"id": 1, "error": {"message": "boom"}}'])
    with pytest.raises(CDPError, match="Foo.bar: boom"):
        tab.call("Foo.bar")


# -- WebSocket URL parsing (fake socket, no network) -------------------------------


class _FakeSocket:
    def __init__(self):
        self.incoming = bytearray()
        self.sent: list[bytes] = []
        self.closed = False

    def settimeout(self, timeout):
        pass

    def sendall(self, data: bytes):
        self.sent.append(data)
        if data.startswith(b"GET "):
            key = ""
            for line in data.decode("latin-1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(
                hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
            self.incoming.extend((
                "HTTP/1.1 101 Switching Protocols\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())

    def recv(self, n: int) -> bytes:
        out = bytes(self.incoming[:n])
        del self.incoming[:n]
        return out

    def close(self):
        self.closed = True


@pytest.mark.parametrize("url", [
    "ws://user@127.0.0.1:9222/devtools/page/x",
    "ws://127.0.0.1:9222/devtools/page/x#frag",
    "ws://127.0.0.1:99999/devtools/page/x",
    "ws://127.0.0.1:9222/a b",
])
def test_websocket_refuses_malformed_urls_before_socket_use(url):
    fake = _FakeSocket()
    with pytest.raises(WebSocketError):
        WebSocket(url, _socket=fake)
    assert fake.sent == []


def test_websocket_ipv6_host_header_is_bracketed():
    fake = _FakeSocket()
    ws = WebSocket("ws://[::1]:9222/devtools/page/x", _socket=fake)
    head = fake.sent[0].decode("latin-1")
    assert "Host: [::1]:9222\r\n" in head
    ws.close()
