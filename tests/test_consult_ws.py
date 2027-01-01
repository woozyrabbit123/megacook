"""Protocol-limit tests for megacook.consult.ws using a fake socket (no network)."""
from __future__ import annotations

import base64
import hashlib
import math
import struct

import pytest

from megacook.consult import ws as ws_module
from megacook.consult.errors import TransportError
from megacook.consult.ws import CDP, Tab, WebSocket, WebSocketError

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
BAD_TIMEOUTS = [math.nan, math.inf, -math.inf, True, False, -1, -0.5, "1",
                10**400, 1e308, 10**18, 86401, None]  # None last: [:-1] drops it


def frame(payload: bytes, opcode: int = 1, fin: bool = True, rsv: int = 0) -> bytes:
    b0 = (0x80 if fin else 0) | (rsv & 0x70) | (opcode & 0x0F)
    n = len(payload)
    if n < 126:
        hdr = bytes([b0, n])
    elif n < 65536:
        hdr = bytes([b0, 126]) + struct.pack(">H", n)
    else:
        hdr = bytes([b0, 127]) + struct.pack(">Q", n)
    return hdr + payload


class FakeSocket:
    def __init__(self):
        self.incoming = bytearray()
        self.sent: list[bytes] = []
        self.recv_sizes: list[int] = []
        self.timeouts: list = []
        self.closed = False

    def settimeout(self, timeout):
        self.timeouts.append(timeout)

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
        self.recv_sizes.append(n)
        out = bytes(self.incoming[:n])
        del self.incoming[:n]
        return out

    def close(self):
        self.closed = True


def connected(*frames: bytes):
    fake = FakeSocket()
    ws = WebSocket("ws://127.0.0.1:9222/devtools/page/t1", _socket=fake)
    for f in frames:
        fake.incoming.extend(f)
    fake.recv_sizes.clear()
    fake.sent.clear()
    return ws, fake


# -- size caps --------------------------------------------------------------------


def test_over_cap_64bit_length_refused_from_header_without_reading_payload():
    header = bytes([0x81, 127]) + struct.pack(">Q", ws_module.MAX_FRAME_PAYLOAD + 1)
    ws, fake = connected(header)  # no payload follows
    with pytest.raises(WebSocketError, match="too large"):
        ws.recv_text(timeout=1)
    assert ws.closed is True
    assert fake.closed is True
    # Payload was never read: no recv ever asked for the advertised size.
    assert fake.recv_sizes and max(fake.recv_sizes) <= 65536


def test_fragmented_message_over_total_cap_refused(monkeypatch):
    monkeypatch.setattr(ws_module, "MAX_MESSAGE_SIZE", 10)
    ws, fake = connected(frame(b"123456", fin=False),
                         frame(b"78901", opcode=0, fin=True))
    with pytest.raises(WebSocketError, match="too large"):
        ws.recv_text(timeout=1)
    assert ws.closed is True
    assert fake.closed is True


def test_fragment_header_over_remaining_budget_refused_without_payload(monkeypatch):
    # Second frame is header only: advertised length (5) exceeds the
    # remaining budget (10 - 6 = 4), so refusal must come from the header.
    # If the payload were read first, the empty fake socket would instead
    # raise "connection closed".
    monkeypatch.setattr(ws_module, "MAX_MESSAGE_SIZE", 10)
    header_only = bytes([0x80, 5])  # FIN continuation, length 5, no payload
    ws, fake = connected(frame(b"123456", fin=False), header_only)
    with pytest.raises(WebSocketError, match="too large"):
        ws.recv_text(timeout=1)
    assert ws.closed is True
    assert fake.closed is True


def test_data_frame_header_over_message_budget_refused_without_payload(monkeypatch):
    monkeypatch.setattr(ws_module, "MAX_MESSAGE_SIZE", 4)
    header_only = bytes([0x81, 5])  # FIN text, length 5, no payload
    ws, fake = connected(header_only)
    with pytest.raises(WebSocketError, match="too large"):
        ws.recv_text(timeout=1)
    assert ws.closed is True
    assert fake.closed is True


def test_ping_mid_fragment_does_not_consume_message_budget(monkeypatch):
    monkeypatch.setattr(ws_module, "MAX_MESSAGE_SIZE", 5)
    ws, fake = connected(frame(b"hel", fin=False),
                         frame(b"pp", opcode=0x9),
                         frame(b"lo", opcode=0, fin=True))
    assert ws.recv_text(timeout=1) == "hello"  # exactly at cap; ping not counted
    assert fake.sent  # pong was sent
    ws.close()


def test_single_frame_over_message_cap_refused(monkeypatch):
    monkeypatch.setattr(ws_module, "MAX_MESSAGE_SIZE", 4)
    ws, fake = connected(frame(b"12345"))
    with pytest.raises(WebSocketError, match="too large"):
        ws.recv_text(timeout=1)
    assert fake.closed is True


def test_fragmented_message_under_cap_and_ping_mid_fragment_still_work():
    ws, fake = connected(frame(b"hel", fin=False),
                         frame(b"p", opcode=0x9),
                         frame(b"lo", opcode=0, fin=True))
    assert ws.recv_text(timeout=1) == "hello"
    assert fake.sent  # pong was sent
    ws.close()


# -- framing rules ----------------------------------------------------------------


@pytest.mark.parametrize("bad", [
    frame(b"x", rsv=0x40),                       # RSV1 set
    frame(b"x", rsv=0x10),                       # RSV3 set
    frame(b"p", opcode=0x9, fin=False),          # fragmented ping
    frame(b"x" * 126, opcode=0x9),               # oversized ping
    frame(b"x" * 126, opcode=0x8),               # oversized close
    frame(b"orphan", opcode=0),                  # stray continuation
    frame(b"x", opcode=0x3),                     # reserved opcode
])
def test_framing_violations_refused_and_socket_closed(bad):
    ws, fake = connected(bad)
    with pytest.raises(WebSocketError):
        ws.recv_text(timeout=1)
    assert ws.closed is True
    assert fake.closed is True


def test_data_frame_mid_fragment_refused():
    ws, fake = connected(frame(b"hel", fin=False), frame(b"new"))
    with pytest.raises(WebSocketError, match="fragment"):
        ws.recv_text(timeout=1)
    assert ws.closed is True
    assert fake.closed is True


def test_normal_ping_pong_close_still_work():
    ws, fake = connected(frame(b"", opcode=0xA), frame(b"hi"))
    assert ws.recv_text(timeout=1) == "hi"
    ws.close()
    assert fake.closed is True


# -- timeout validation -----------------------------------------------------------


@pytest.mark.parametrize("bad", BAD_TIMEOUTS)
def test_websocket_constructor_rejects_bad_timeout(bad):
    fake = FakeSocket()
    with pytest.raises(ValueError, match="timeout"):
        WebSocket("ws://127.0.0.1:9222/x", timeout=bad, _socket=fake)
    assert fake.sent == []  # refused before any socket use


@pytest.mark.parametrize("bad", BAD_TIMEOUTS[:-1])  # None = no deadline, allowed
def test_recv_text_rejects_bad_timeout_and_stays_usable(bad):
    ws, fake = connected(frame(b"ok"))
    with pytest.raises(ValueError, match="timeout"):
        ws.recv_text(timeout=bad)
    assert ws.closed is False
    assert ws.recv_text(timeout=1) == "ok"
    ws.close()


@pytest.mark.parametrize("bad", BAD_TIMEOUTS)
def test_cdp_constructor_rejects_bad_timeout(bad):
    with pytest.raises(ValueError, match="timeout"):
        CDP("http://127.0.0.1:9222", timeout=bad)


@pytest.mark.parametrize("bad", BAD_TIMEOUTS)
def test_tab_constructor_rejects_bad_timeout(bad, monkeypatch):
    monkeypatch.setattr(ws_module, "WebSocket",
                        lambda *a, **k: pytest.fail("socket must not be opened"))
    with pytest.raises(ValueError, match="timeout"):
        Tab("ws://127.0.0.1:9222/devtools/page/t1", timeout=bad)


@pytest.mark.parametrize("bad", BAD_TIMEOUTS[:-1])  # None = Tab default, allowed
def test_tab_call_rejects_bad_timeout_before_sending(bad, monkeypatch):
    sent = []

    class DummyWS:
        def send_text(self, text):
            sent.append(text)

        def recv_text(self, timeout=None):  # pragma: no cover - must not run
            raise AssertionError("recv must not run")

        def close(self):
            pass

    monkeypatch.setattr(ws_module, "WebSocket", lambda *a, **k: DummyWS())
    tab = Tab("ws://127.0.0.1:9222/devtools/page/t1", timeout=5)
    with pytest.raises(ValueError, match="timeout"):
        tab.call("Foo.bar", timeout=bad)
    assert sent == []


def test_zero_timeout_is_allowed():
    fake = FakeSocket()
    ws = WebSocket("ws://127.0.0.1:9222/x", timeout=0, _socket=fake)
    ws.close()
    assert CDP("http://127.0.0.1:9222", timeout=0).timeout == 0


def test_max_timeout_is_allowed():
    assert ws_module.MAX_TIMEOUT == 86400.0
    fake = FakeSocket()
    ws = WebSocket("ws://127.0.0.1:9222/x", timeout=86400, _socket=fake)
    ws.close()
    assert CDP("http://127.0.0.1:9222", timeout=86400.0).timeout == 86400.0


# -- CDP HTTP body cap ------------------------------------------------------------


def test_cdp_http_body_over_cap_refused(monkeypatch):
    monkeypatch.setattr(ws_module, "MAX_HTTP_BODY_SIZE", 8)
    reads = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, n=-1):
            reads.append(n)
            return b"x" * (100 if n < 0 else min(n, 100))

    class Opener:
        def open(self, req, timeout=None):
            return Resp()

    monkeypatch.setattr(ws_module, "build_opener", lambda *a: Opener())
    with pytest.raises(TransportError, match="too large"):
        CDP("http://127.0.0.1:9222").version()
    assert reads == [9]  # capped read: cap + 1, never unbounded
