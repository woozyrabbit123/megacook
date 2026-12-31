"""Behavioural tests for megacook.consult.ws (RFC 6455 client and CDP helper).

A loopback-only mini WebSocket server and a tiny loopback HTTP server exercise
the real handshake, framing, fragmentation and JSON-RPC code paths — no network
outside 127.0.0.1 and no mocking of the module's own methods.
"""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from megacook.consult.errors import TransportError
from megacook.consult.ws import (
    CDP,
    CDPError,
    Tab,
    WebSocket,
    WebSocketError,
    host_of,
    loopback_only,
    surface_of,
)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def make_frame(payload: bytes, opcode: int = 1, fin: bool = True, mask: bool = False) -> bytes:
    b0 = (0x80 if fin else 0) | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        hdr = bytes([b0, (0x80 if mask else 0) | n])
    elif n < 65536:
        hdr = bytes([b0, (0x80 if mask else 0) | 126]) + struct.pack(">H", n)
    else:
        hdr = bytes([b0, (0x80 if mask else 0) | 127]) + struct.pack(">Q", n)
    if mask:
        key = b"\x01\x02\x03\x04"
        hdr += key
        payload = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
    return hdr + payload


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("client closed")
        buf += chunk
    return buf


def read_client_frame(conn: socket.socket):
    b0, b1 = _recv_exact(conn, 2)
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    if length == 126:
        (length,) = struct.unpack(">H", _recv_exact(conn, 2))
    elif length == 127:
        (length,) = struct.unpack(">Q", _recv_exact(conn, 8))
    key = _recv_exact(conn, 4) if masked else None
    payload = _recv_exact(conn, length)
    if key:
        payload = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
    return fin, opcode, payload, masked


class WsServer:
    """One-connection loopback WebSocket server with scriptable handshake/handler."""

    def __init__(self, handler=None, handshake=None):
        self.handler = handler
        self.handshake = handshake
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.port = self.listener.getsockname()[1]
        self.request_line = ""
        self.request_head = ""
        self.errors: list[BaseException] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.thread.join(5)
        try:
            self.listener.close()
        except OSError:
            pass
        if self.errors and exc[0] is None:
            raise self.errors[0]

    def _run(self):
        conn = None
        try:
            conn, _ = self.listener.accept()
            conn.settimeout(5)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            head, _rest = buf.split(b"\r\n\r\n", 1)
            self.request_head = head.decode("latin-1")
            self.request_line = self.request_head.split("\r\n")[0]
            key = ""
            for line in self.request_head.split("\r\n")[1:]:
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            if self.handshake is not None:
                conn.sendall(self.handshake(key))
            else:
                accept = base64.b64encode(
                    hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
                conn.sendall((
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode())
            if self.handler is not None:
                self.handler(conn)
        except BaseException as exc:  # surfaced by __exit__ unless a test failed
            self.errors.append(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass


# -- loopback guard / URL helpers ------------------------------------------------


def test_loopback_only_allows_loopback_and_refuses_remote():
    for url in ("http://127.0.0.1:9222", "http://localhost:9222",
                "http://[::1]:9222", "ws://LOCALHOST:9222/x"):
        assert loopback_only(url) == url
    for url in ("http://10.0.0.5:9222", "https://example.com:9222", "ws:///nohost"):
        with pytest.raises(TransportError, match="must be loopback"):
            loopback_only(url)


def test_host_of_and_surface_longest_suffix():
    assert host_of("") == ""
    assert host_of("about:blank") == ""
    assert host_of("HTTPS://Example.COM:8443/x") == "example.com"
    surfaces = {
        "example": SimpleNamespace(hosts=("example.com",)),
        "sub": SimpleNamespace(hosts=("SUB.example.com", "other.test")),
    }
    assert surface_of("https://x.sub.example.com/chat", surfaces) == "sub"
    assert surface_of("https://example.com/", surfaces) == "example"
    assert surface_of("https://notexample.com/", surfaces) is None
    assert surface_of("about:blank", surfaces) is None


# -- WebSocket handshake ---------------------------------------------------------


def test_websocket_scheme_must_be_ws():
    with pytest.raises(WebSocketError, match="only ws://"):
        WebSocket("http://127.0.0.1:9222/x")
    with pytest.raises(WebSocketError, match="only ws://"):
        WebSocket("wss://127.0.0.1:9222/x")


def test_handshake_sends_path_query_and_masked_text():
    seen = {}

    def handler(conn):
        _, opcode, payload, masked = read_client_frame(conn)
        seen.update(opcode=opcode, payload=payload, masked=masked)
        conn.sendall(make_frame(b"world"))

    with WsServer(handler) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/foo?x=1")
        assert srv.request_line == "GET /foo?x=1 HTTP/1.1"
        assert f"Host: 127.0.0.1:{srv.port}" in srv.request_head
        ws.send_text("hello")
        assert ws.recv_text(timeout=2) == "world"
        ws.close()
    assert seen == {"opcode": 1, "payload": b"hello", "masked": True}


def test_handshake_defaults_to_root_path_with_query():
    with WsServer(lambda conn: None) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}?token=1")
        assert srv.request_line == "GET /?token=1 HTTP/1.1"
        ws.close()


def test_handshake_failure_paths():
    with WsServer(handshake=lambda key: b"HTTP/1.1 403 Forbidden\r\n\r\n") as srv:
        with pytest.raises(WebSocketError, match="handshake failed"):
            WebSocket(f"ws://127.0.0.1:{srv.port}/")

    bad = (b"HTTP/1.1 101 Switching Protocols\r\n"
           b"Sec-WebSocket-Accept: wrong\r\n\r\n")
    with WsServer(handshake=lambda key: bad) as srv:
        with pytest.raises(WebSocketError, match="accept mismatch"):
            WebSocket(f"ws://127.0.0.1:{srv.port}/")

    with WsServer(handshake=lambda key: b"") as srv:
        with pytest.raises(WebSocketError, match="closed during handshake"):
            WebSocket(f"ws://127.0.0.1:{srv.port}/")

    with WsServer(handshake=lambda key: b"A" * 70000) as srv:
        with pytest.raises(WebSocketError, match="header too large"):
            WebSocket(f"ws://127.0.0.1:{srv.port}/")


# -- framing / recv_text ---------------------------------------------------------


def test_send_text_uses_16_and_64_bit_lengths():
    lengths = []

    def handler(conn):
        for _ in range(2):
            fin, opcode, payload, masked = read_client_frame(conn)
            lengths.append((fin, opcode, len(payload), masked))
        conn.sendall(make_frame(b"ok"))

    with WsServer(handler) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        ws.send_text("x" * 200)
        ws.send_text("y" * 70000)
        assert ws.recv_text(timeout=5) == "ok"
        ws.close()
    assert lengths == [(True, 1, 200, True), (True, 1, 70000, True)]


def test_recv_skips_pong_and_accepts_extended_frames_and_fragments():
    def handler(conn):
        conn.sendall(make_frame(b"", opcode=0xA))
        conn.sendall(make_frame(b"A" * 130))                      # unmasked, 16-bit len
        conn.sendall(make_frame(b"hel", fin=False))
        conn.sendall(make_frame(b"lo ", opcode=0, fin=False))
        conn.sendall(make_frame(b"world", opcode=0, fin=True))
        conn.sendall(make_frame(b"\xff\xfe", opcode=2))          # binary, bad utf-8
        conn.sendall(make_frame(b"z" * 66000))                   # 64-bit len

    with WsServer(handler) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        assert ws.recv_text(timeout=5) == "A" * 130
        assert ws.recv_text(timeout=5) == "hello world"
        assert ws.recv_text(timeout=5) == "\ufffd\ufffd"
        assert ws.recv_text(timeout=5) == "z" * 66000
        ws.close()


def test_masked_server_frame_is_rejected():
    # RFC 6455 §5.1: a client MUST fail the connection on a masked server frame
    def handler(conn):
        conn.sendall(make_frame(b"nope", mask=True))

    with WsServer(handler) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        with pytest.raises(WebSocketError, match="masked"):
            ws.recv_text(timeout=5)
        assert ws.closed is True
        ws.close()


def test_ping_is_answered_with_pong_and_reply_returned():
    seen = {}

    def handler(conn):
        conn.sendall(make_frame(b"pingdata", opcode=0x9))
        _, opcode, payload, masked = read_client_frame(conn)
        seen.update(opcode=opcode, payload=payload, masked=masked)
        conn.sendall(make_frame(b"after"))

    with WsServer(handler) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        assert ws.recv_text(timeout=2) == "after"
        ws.close()
    assert seen == {"opcode": 0xA, "payload": b"pingdata", "masked": True}


def test_peer_close_is_echoed_and_marks_socket_closed():
    seen = {}

    def handler(conn):
        conn.sendall(make_frame(b"bye", opcode=0x8))
        _, opcode, payload, _ = read_client_frame(conn)
        seen.update(opcode=opcode, payload=payload)

    with WsServer(handler) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        with pytest.raises(WebSocketError, match="closed by peer"):
            ws.recv_text(timeout=2)
        assert ws.closed is True
        with pytest.raises(WebSocketError, match="socket is closed"):
            ws.send_text("nope")
        ws.close()  # idempotent after peer close
    assert seen == {"opcode": 8, "payload": b"bye"}


def test_unexpected_opcode_and_truncated_frame():
    def bad_opcode(conn):
        conn.sendall(make_frame(b"x", opcode=0x3))

    with WsServer(bad_opcode) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        with pytest.raises(WebSocketError, match="unexpected websocket opcode 3"):
            ws.recv_text(timeout=2)
        ws.close()

    def truncated(conn):
        conn.sendall(b"\x81")

    with WsServer(truncated) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        with pytest.raises(WebSocketError, match="connection closed"):
            ws.recv_text(timeout=2)
        ws.close()


def test_recv_text_timeout_and_close_sends_close_frame():
    def silent(conn):
        time.sleep(0.3)

    with WsServer(silent) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        with pytest.raises(TimeoutError):
            ws.recv_text(timeout=0.02)
        with pytest.raises(TimeoutError, match="websocket recv timed out"):
            ws.recv_text(timeout=0)
        ws.close()

    seen = {}

    def expect_close(conn):
        _, opcode, payload, masked = read_client_frame(conn)
        seen.update(opcode=opcode, payload=payload, masked=masked)

    with WsServer(expect_close) as srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        ws.close()
        ws.close()
        assert ws.closed is True
    assert seen == {"opcode": 8, "payload": b"", "masked": True}


# -- HTTP CDP endpoint -----------------------------------------------------------


class CDPHttp:
    def __init__(self, routes):
        self.routes = routes
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self, method):
                outer.requests.append((method, self.path))
                route = outer.routes.get(self.path.split("?", 1)[0]) if self.path.startswith("/json/close/") else outer.routes.get(self.path)
                if route is None and self.path.startswith("/json/new?"):
                    route = outer.routes.get("/json/new")
                if route is None:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"not found")
                    return
                status, body = route(self.path) if callable(route) else route
                data = body if isinstance(body, bytes) else str(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_PUT(self):
                self._serve("PUT")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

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


def test_cdp_version_and_targets_and_default_endpoint(monkeypatch):
    pages = [{"type": "page", "id": "t1"}, {"type": "service_worker", "id": "s1"}, "junk"]
    with CDPHttp({
        "/json/version": (200, json.dumps({"Browser": "Chrome/1"})),
        "/json/list": (200, json.dumps(pages)),
    }) as srv:
        monkeypatch.setenv("JARVIS_CONSULT_CDP", srv.base + "/")
        cdp = CDP()
        assert cdp.base == srv.base
        assert cdp.version() == {"Browser": "Chrome/1"}
        assert cdp.targets() == [{"type": "page", "id": "t1"}]
        assert CDP(srv.base).version() == {"Browser": "Chrome/1"}


def test_cdp_version_and_targets_reject_wrong_shapes_and_raw_body():
    with CDPHttp({
        "/json/version": (200, "[]"),
        "/json/list": (200, '{"type":"page"}'),
    }) as srv:
        cdp = CDP(srv.base)
        with pytest.raises(TransportError, match="unexpected CDP /json/version"):
            cdp.version()
        with pytest.raises(TransportError, match="unexpected CDP /json/list"):
            cdp.targets()

    with CDPHttp({"/json/version": (200, "not json"), "/json/list": (200, "[]")}) as srv:
        cdp = CDP(srv.base)
        with pytest.raises(TransportError, match="unexpected CDP /json/version"):
            cdp.version()
        assert cdp.targets() == []

    with CDPHttp({"/json/version": (200, "")}) as srv:
        assert CDP(srv.base).version() == {}  # empty body maps to {}


def test_cdp_new_target_and_close_target():
    with CDPHttp({
        "/json/new": lambda path: (200, json.dumps({"id": "new1", "url": "about:blank"})),
        "/json/close/t1": (200, "Target is closing"),
    }) as srv:
        cdp = CDP(srv.base)
        out = cdp.new_target("https://example.com/a b")
        assert out["id"] == "new1"
        assert ("PUT", "/json/new?https://example.com/a%20b") in srv.requests
        cdp.close_target("t1")
        assert ("GET", "/json/close/t1") in srv.requests

    with CDPHttp({"/json/new": (200, json.dumps({"url": "x"}))}) as srv:
        with pytest.raises(TransportError, match="refused to open a tab"):
            CDP(srv.base).new_target()


def test_cdp_transport_errors_and_close_target_swallows_them():
    with CDPHttp({"/other": (200, "{}")}) as srv:
        cdp = CDP(srv.base)
        with pytest.raises(TransportError, match="cannot reach browser CDP"):
            cdp.version()  # 404 is not a route -> HTTPError -> TransportError
        cdp.close_target("missing")  # transport failure is swallowed

    # A port with nothing listening is refused quickly.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()
    cdp = CDP(f"http://127.0.0.1:{dead_port}", timeout=0.5)
    with pytest.raises(TransportError, match="cannot reach browser CDP"):
        cdp.version()
    cdp.close_target("anything")

    with pytest.raises(TransportError, match="must be loopback"):
        CDP("http://192.168.1.20:9222")


# -- Tab (JSON-RPC over the websocket) ------------------------------------------


def rpc_recorder():
    calls = []

    def handler(conn):
        while True:
            try:
                _, opcode, payload, _ = read_client_frame(conn)
            except (EOFError, OSError):
                return
            if opcode == 8:
                return
            msg = json.loads(payload.decode())
            calls.append(msg)
            reply = {"id": msg["id"], "result": {"ok": True, "params": msg.get("params")}}
            conn.sendall(make_frame(json.dumps(reply).encode()))

    return handler, calls


def test_tab_simple_methods_send_expected_params():
    handler, calls = rpc_recorder()
    with WsServer(handler) as srv:
        tab = Tab(f"ws://127.0.0.1:{srv.port}/devtools/page/t1")
        tab.navigate("https://example.com")
        tab.insert_text("hello")
        tab.press_enter()
        tab.click_xy(10, 20)
        assert tab.call("Foo.bar") == {"ok": True, "params": {}}
        tab.close()
    methods = [c["method"] for c in calls]
    assert methods == [
        "Page.navigate",
        "Input.insertText",
        "Input.dispatchKeyEvent", "Input.dispatchKeyEvent",
        "Input.dispatchMouseEvent", "Input.dispatchMouseEvent", "Input.dispatchMouseEvent",
        "Foo.bar",
    ]
    assert calls[0]["params"] == {"url": "https://example.com"}
    assert calls[1]["params"] == {"text": "hello"}
    down, up = calls[2]["params"], calls[3]["params"]
    assert down["type"] == "keyDown" and down["text"] == "\r" and down["key"] == "Enter"
    assert up["type"] == "keyUp" and "text" not in up
    moved, pressed, released = (c["params"] for c in calls[4:7])
    assert moved == {"type": "mouseMoved", "x": 10, "y": 20}
    assert pressed["button"] == "left" and pressed["clickCount"] == 1
    assert released["button"] == "left" and released["clickCount"] == 1
    # ids are sequential, starting at 1
    assert [c["id"] for c in calls] == list(range(1, 9))


def test_tab_call_skips_events_and_increments_id():
    sent = []

    def handler(conn):
        for _ in range(2):
            _, _, payload, _ = read_client_frame(conn)
            msg = json.loads(payload.decode())
            sent.append(msg)
            conn.sendall(make_frame(json.dumps({"method": "Page.loadEventFired"}).encode()))
            conn.sendall(make_frame(json.dumps({"id": msg["id"], "result": {"v": msg["id"]}}).encode()))

    with WsServer(handler) as srv:
        tab = Tab(f"ws://127.0.0.1:{srv.port}/")
        assert tab.call("A.one") == {"v": 1}
        assert tab.call("A.two") == {"v": 2}
        tab.close()
    assert [m["id"] for m in sent] == [1, 2]


def test_tab_call_errors_and_timeout():
    def handler(conn):
        for payload in (b"", b"", b""):
            _, _, raw, _ = read_client_frame(conn)
            msg = json.loads(raw.decode())
            method = msg["method"]
            if method == "Err.message":
                reply = {"id": msg["id"], "error": {"message": "boom"}}
            elif method == "Err.dict":
                reply = {"id": msg["id"], "error": {"code": 9}}
            else:
                reply = {"id": msg["id"], "result": {}}
            conn.sendall(make_frame(json.dumps(reply).encode()))

    with WsServer(handler) as srv:
        tab = Tab(f"ws://127.0.0.1:{srv.port}/")
        with pytest.raises(CDPError, match="Err.message: boom"):
            tab.call("Err.message")
        with pytest.raises(CDPError, match="Err.dict"):
            tab.call("Err.dict")
        with pytest.raises(TimeoutError, match="CDP Slow.call timed out"):
            tab.call("Slow.call", timeout=0)
        tab.close()


def test_tab_eval_results_and_exceptions():
    def handler(conn):
        while True:
            try:
                _, opcode, payload, _ = read_client_frame(conn)
            except (EOFError, OSError):
                return
            if opcode == 8:
                return
            msg = json.loads(payload.decode())
            expr = msg["params"]["expression"]
            if expr == "ok":
                result = {"result": {"value": 42}}
            elif expr == "throw":
                result = {"exceptionDetails": {"exception": {"description": "TypeError: x"}}}
            elif expr == "text":
                result = {"exceptionDetails": {"text": "Uncaught"}}
            elif expr == "plain":
                result = {"exceptionDetails": {}}
            else:
                result = {"result": {}}
            conn.sendall(make_frame(json.dumps({"id": msg["id"], "result": result}).encode()))

    with WsServer(handler) as srv:
        tab = Tab(f"ws://127.0.0.1:{srv.port}/")
        assert tab.eval("ok") == 42
        assert tab.eval("none") is None
        with pytest.raises(CDPError, match="TypeError: x"):
            tab.eval("throw")
        with pytest.raises(CDPError, match="Runtime.evaluate failed: Uncaught"):
            tab.eval("text")
        with pytest.raises(CDPError, match="JS exception"):
            tab.eval("plain")
        tab.close()


def test_tab_eval_await_promise_flag_is_sent():
    seen = {}

    def handler(conn):
        _, _, payload, _ = read_client_frame(conn)
        msg = json.loads(payload.decode())
        seen.update(msg["params"])
        conn.sendall(make_frame(json.dumps({"id": msg["id"], "result": {"result": {"value": 1}}}).encode()))
        read_client_frame(conn)  # close frame

    with WsServer(handler) as srv:
        tab = Tab(f"ws://127.0.0.1:{srv.port}/")
        assert tab.eval("1", await_promise=False) == 1
        tab.close()
    assert seen == {"expression": "1", "returnByValue": True, "awaitPromise": False}


def test_tab_screenshot_returns_bytes_and_refuses_empty_data():
    png = b"\x89PNG\r\n\x1a\nfake"
    encoded = base64.b64encode(png).decode()

    # screenshot_png uses Page.captureScreenshot, not Runtime.evaluate; route on call order
    def shot_handler(conn):
        count = 0
        while True:
            try:
                _, opcode, payload, _ = read_client_frame(conn)
            except (EOFError, OSError):
                return
            if opcode == 8:
                return
            msg = json.loads(payload.decode())
            count += 1
            if count == 1:
                result = {"data": encoded}
            else:
                result = {}
            conn.sendall(make_frame(json.dumps({"id": msg["id"], "result": result}).encode()))

    with WsServer(shot_handler) as srv:
        tab = Tab(f"ws://127.0.0.1:{srv.port}/")
        assert tab.screenshot_png() == png
        with pytest.raises(CDPError, match="returned no data"):
            tab.screenshot_png()
        tab.close()


def test_tab_refuses_non_loopback_websocket():
    with pytest.raises(TransportError, match="must be loopback"):
        Tab("ws://10.0.0.5:9222/devtools/page/x")
