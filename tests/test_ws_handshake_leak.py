"""Regression test: a failed WebSocket handshake must close its TCP socket.

``WebSocket.__init__`` creates the socket before the HTTP upgrade.  When the
handshake fails it raises ``WebSocketError`` and the caller never gets the
object, so the socket must be closed inside ``__init__``.  Otherwise the only
thing closing it is CPython's refcount collector, and the traceback on the
raised exception pins the half-built object's frame (and its socket) open for
as long as the caller holds or logs the error — one fd leaked per failed
connect.  Each test keeps the raised exception alive while a loopback server
watches for EOF on its end; without the fix the server's ``recv`` times out.
"""
from __future__ import annotations

import base64
import hashlib
import socket
import threading

import pytest

from megacook.consult.ws import WebSocket, WebSocketError


class HandshakeFailureServer:
    """Loopback server that drains the upgrade, replies, then watches for EOF."""

    def __init__(self, reply: bytes | None):
        self.reply = reply
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.port = self.listener.getsockname()[1]
        self.peer_closed: bool | None = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.thread.join(5)
        try:
            self.listener.close()
        except OSError:
            pass

    def _serve(self):
        conn = None
        try:
            conn, _ = self.listener.accept()
            conn.settimeout(2.0)
            # Drain the client's upgrade request so the EOF probe below cannot
            # mistake leftover request bytes for a live connection.
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    self.peer_closed = True
                    return
                buf += chunk
            if self.reply is not None:
                conn.sendall(self.reply)
            try:
                self.peer_closed = conn.recv(16) == b""
            except socket.timeout:
                self.peer_closed = False
        except Exception as exc:  # pragma: no cover - surfaced via the assertions
            self.error = repr(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass


def _connect_keep_error(url: str, timeout: float = 30.0):
    """Attempt a connect; return the raised exception (kept alive by the caller)."""
    try:
        WebSocket(url, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - the test asserts the exact type
        return exc
    raise AssertionError("expected handshake to fail")


def test_non_101_status_closes_socket():
    with HandshakeFailureServer(
            b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n") as srv:
        caught = _connect_keep_error(f"ws://127.0.0.1:{srv.port}/")
    assert isinstance(caught, WebSocketError)
    assert "handshake failed" in str(caught)
    assert srv.error is None
    assert srv.peer_closed is True, "client socket leaked open after failed handshake"


def test_bad_accept_closes_socket():
    bad = (b"HTTP/1.1 101 Switching Protocols\r\n"
           b"Sec-WebSocket-Accept: wrong\r\n\r\n")
    with HandshakeFailureServer(bad) as srv:
        caught = _connect_keep_error(f"ws://127.0.0.1:{srv.port}/")
    assert isinstance(caught, WebSocketError)
    assert "accept mismatch" in str(caught)
    assert srv.error is None
    assert srv.peer_closed is True, "client socket leaked open after accept mismatch"


def test_handshake_timeout_closes_socket():
    # Server accepts and stays silent; the client times out waiting for the header.
    with HandshakeFailureServer(None) as srv:
        caught = _connect_keep_error(f"ws://127.0.0.1:{srv.port}/", timeout=0.2)
    assert isinstance(caught, (TimeoutError, OSError))
    assert srv.error is None
    assert srv.peer_closed is True, "client socket leaked open after handshake timeout"


def test_successful_handshake_leaves_socket_open():
    # Positive control for the EOF probe: a live connection does NOT look closed
    # to the server until the client explicitly closes it.
    accept_key = {}

    def serve_ok(srv):
        conn, _ = srv.listener.accept()
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return
            buf += chunk
        for line in buf.decode("latin-1").split("\r\n")[1:]:
            if line.lower().startswith("sec-websocket-key:"):
                accept_key["key"] = line.split(":", 1)[1].strip()
        accept = base64.b64encode(hashlib.sha1(
            (accept_key["key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
        ).digest()).decode()
        conn.sendall((
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode())
        conn.settimeout(2.0)
        closed = False
        try:
            # Drain the close frame (if any) until the client end really closes.
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    closed = True
                    break
        except socket.timeout:
            pass
        finally:
            srv.peer_closed = closed
            conn.close()

    srv = HandshakeFailureServer(b"")
    srv.thread = threading.Thread(target=serve_ok, args=(srv,), daemon=True)
    with srv:
        ws = WebSocket(f"ws://127.0.0.1:{srv.port}/")
        assert ws.closed is False
        ws.close()
    assert srv.peer_closed is True  # server saw the explicit close, not a leak
