"""Minimal WebSocket client + Chrome DevTools Protocol helper (stdlib only).

megacook has no runtime dependencies, so this module carries a small RFC 6455 client
(handshake, masked client frames, fragmentation, ping/pong, close) good enough to talk
CDP to a localhost browser.  CDP endpoints are only ever loopback (see ``loopback_only``).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import socket
import struct
import time
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import cdp_url
from .errors import TransportError

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Bounds against a broken/hostile loopback peer (issue #266). 64 MiB is far
# above any CDP reply we expect (screenshots included) while keeping a single
# frame/message from buffering unbounded memory. The HTTP discovery replies
# (/json/*) are small JSON, so they get a tighter cap.
MAX_FRAME_PAYLOAD = 64 * 1024 * 1024
MAX_MESSAGE_SIZE = 64 * 1024 * 1024
MAX_HTTP_BODY_SIZE = 16 * 1024 * 1024
_MAX_CONTROL_PAYLOAD = 125  # RFC 6455 §5.5
# 1 day: far above the 10s/30s defaults here, far below the magnitudes where
# socket.settimeout / deadline maths overflow (issue #306).
MAX_TIMEOUT = 86400.0


def _validate_timeout(timeout, *, allow_none: bool = False):
    """Refuse timeouts that would corrupt deadline maths or socket calls.

    Finite, non-bool numbers in [0, MAX_TIMEOUT] only; ``None`` keeps its
    meaning (no deadline / caller default) only where ``allow_none`` is set.
    """
    if timeout is None and allow_none:
        return timeout
    # Compare ints without converting to float: math.isfinite(10**400)
    # raises OverflowError, and int/float comparison is exact, so the
    # magnitude cap below rejects huge ints cleanly as ValueError.
    if (isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or (isinstance(timeout, float) and not math.isfinite(timeout))
            or timeout < 0
            or timeout > MAX_TIMEOUT):
        shown = repr(timeout)
        if len(shown) > 40:
            shown = shown[:37] + "..."
        raise ValueError(
            f"timeout must be a finite number between 0 and "
            f"{MAX_TIMEOUT:g} seconds, got {shown}")
    return timeout


class WebSocketError(Exception):
    pass


def loopback_only(url: str, schemes=("http", "https", "ws", "wss")) -> str:
    """Refuse any CDP endpoint that is not loopback (hard limit: CDP on localhost only).

    The hostname alone is not enough: ``file://127.0.0.1/etc/passwd`` has a
    loopback host but urllib would read a local file, and embedded userinfo
    or a malformed port must fail closed here rather than downstream.
    """
    if not isinstance(url, str) or not url or url != url.strip() \
            or any(ord(c) < 0x21 or ord(c) == 0x7f for c in url) or "\\" in url:
        raise TransportError(f"refused: CDP endpoint must be loopback, got {url!r}")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        # Malformed IPv6 / NFKC-hostile netloc / bad port: refuse cleanly
        # as TransportError, never leak urlsplit's ValueError to callers
        # that only handle transport failures.
        raise TransportError(
            f"refused: CDP endpoint must be loopback, got {url!r}") from None
    if parts.scheme.lower() not in schemes or host not in _LOOPBACK_HOSTS \
            or parts.username is not None or parts.password is not None \
            or port == -1 or (port is not None and not 1 <= port <= 65535):
        raise TransportError(f"refused: CDP endpoint must be loopback, got {url!r}")
    return url


class _NoRedirect(HTTPRedirectHandler):
    """Refuse redirects: a squatter on the CDP port must not bounce the
    discovery request (GET /json/*, PUT /json/new) off loopback to an
    arbitrary host. Returning None makes urllib raise HTTPError."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _mask(payload: bytes, key: bytes) -> bytes:
    return bytes(b ^ key[i % 4] for i, b in enumerate(payload))


class WebSocket:
    def __init__(self, url: str, timeout: float = 30.0, *, _socket=None):
        _validate_timeout(timeout)
        parts = urlsplit(url)
        if parts.scheme != "ws":
            raise WebSocketError(f"only ws:// is supported, got {url!r}")
        host = parts.hostname or "127.0.0.1"
        port = parts.port or 80
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        self._sock = _socket or socket.create_connection((host, port), timeout=timeout)
        self.closed = False
        try:
            self._sock.settimeout(timeout)
            self._buf = bytearray()
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            request = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            )
            self._sock.sendall(request.encode("latin-1"))
            head = self._read_until(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            if not lines or not lines[0].startswith("HTTP/1.1 101"):
                raise WebSocketError(f"websocket handshake failed: {lines[:1]!r}")
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            expect = base64.b64encode(
                hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
            if headers.get("sec-websocket-accept") != expect:
                raise WebSocketError("websocket handshake accept mismatch")
        except BaseException:
            # The caller never receives this object when the handshake fails, so
            # nobody could close the socket for us: close it here before raising.
            self.closed = True
            sock, self._sock = self._sock, None
            try:
                sock.close()
            except OSError:
                pass
            raise

    # -- byte plumbing ---------------------------------------------------------------
    def _read_until(self, marker: bytes) -> bytes:
        while True:
            idx = self._buf.find(marker)
            if idx >= 0:
                end = idx + len(marker)
                out = bytes(self._buf[:end])
                del self._buf[:end]
                return out
            if len(self._buf) > 65536:
                raise WebSocketError("handshake header too large")
            chunk = self._sock.recv(4096)
            if not chunk:
                raise WebSocketError("connection closed during handshake")
            self._buf.extend(chunk)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(min(max(4096, n - len(self._buf)), 1024 * 1024))
            if not chunk:
                raise WebSocketError("connection closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    # -- frames ----------------------------------------------------------------------
    def _send_frame(self, payload: bytes, opcode: int) -> None:
        if self.closed:
            raise WebSocketError("socket is closed")
        key = os.urandom(4)
        header = bytearray([0x80 | (opcode & 0x0F)])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", n))
        header.extend(key)
        self._sock.sendall(bytes(header) + _mask(payload, key))

    def _fail(self, message: str):
        """Fail the connection (close + WebSocketError) on a protocol violation."""
        self.close()
        raise WebSocketError(message)

    def _read_frame(self, max_data_payload: int | None = None
                    ) -> tuple[bool, int, bytes]:
        """Read one frame.

        ``max_data_payload`` is the caller's remaining message budget: a
        data/continuation frame advertising more than that is refused from
        its header, before its payload is read (issue #306). Control frames
        keep their 125-byte cap and never consume message budget.
        """
        b0, b1 = self._read_exact(2)
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        if b0 & 0x70:
            # No extensions are negotiated, so RSV1-3 must be zero (§5.2).
            self._fail("server sent a frame with RSV bits set")
        if opcode not in (0x0, 0x1, 0x2, 0x8, 0x9, 0xA):
            self._fail(f"unexpected websocket opcode {opcode}")
        if b1 & 0x80:
            # RFC 6455 §5.1: a client MUST close the connection if it receives
            # a masked frame from the server.
            self._fail("server sent a masked frame")
        length = b1 & 0x7F
        if length == 126:
            (length,) = struct.unpack(">H", self._read_exact(2))
        elif length == 127:
            (length,) = struct.unpack(">Q", self._read_exact(8))
        # Enforce caps from the header, before reading/allocating the payload.
        if opcode >= 0x8 and (not fin or length > _MAX_CONTROL_PAYLOAD):
            self._fail("server sent a fragmented or oversized control frame")
        if length > MAX_FRAME_PAYLOAD:
            self._fail(
                f"websocket frame too large: {length} bytes "
                f"(max {MAX_FRAME_PAYLOAD})")
        if (opcode < 0x8 and max_data_payload is not None
                and length > max_data_payload):
            self._fail(
                f"websocket message too large: frame of {length} bytes "
                f"exceeds remaining budget {max_data_payload} "
                f"(max {MAX_MESSAGE_SIZE})")
        payload = self._read_exact(length)
        return fin, opcode, payload

    def recv_text(self, timeout: float | None = None) -> str:
        _validate_timeout(timeout, allow_none=True)
        deadline = None if timeout is None else time.monotonic() + timeout
        chunks: list[bytes] = []
        total = 0
        in_fragment = False
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("websocket recv timed out")
                self._sock.settimeout(remaining)
            fin, opcode, payload = self._read_frame(
                max_data_payload=MAX_MESSAGE_SIZE - total)
            if opcode == 0x9:  # ping (may arrive mid-fragment)
                self._send_frame(payload, 0xA)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                try:
                    self._send_frame(payload, 0x8)
                except OSError:
                    pass
                self.closed = True
                raise WebSocketError("websocket closed by peer")
            if opcode in (0x1, 0x2):
                if in_fragment:
                    self._fail("server sent a data frame inside a "
                               "fragmented message")
            elif opcode == 0x0:
                if not in_fragment:
                    self._fail("server sent a continuation frame with no "
                               "fragmented message in progress")
            else:  # pragma: no cover - _read_frame rejects other opcodes
                self._fail(f"unexpected websocket opcode {opcode}")
            total += len(payload)
            if total > MAX_MESSAGE_SIZE:
                self._fail(
                    f"websocket message too large: over {MAX_MESSAGE_SIZE} "
                    "bytes")
            chunks.append(payload)
            if fin:
                return b"".join(chunks).decode("utf-8", errors="replace")
            in_fragment = True

    def send_text(self, text: str) -> None:
        self._send_frame(text.encode("utf-8"), 0x1)

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._send_frame(b"", 0x8)
        except Exception:  # noqa: BLE001
            pass
        self.closed = True
        try:
            self._sock.close()
        except OSError:
            pass


class CDPError(Exception):
    pass


class CDP:
    """Browser-level CDP over the localhost HTTP endpoint."""

    def __init__(self, base_url: str | None = None, timeout: float = 10.0):
        _validate_timeout(timeout)
        self.base = loopback_only(base_url or cdp_url(),
                                   schemes=("http", "https")).rstrip("/")
        self.timeout = timeout

    def _http(self, method: str, path: str):
        _validate_timeout(self.timeout)
        req = Request(self.base + path, method=method)
        # ProxyHandler({}): ambient http_proxy/https_proxy must never route
        # loopback CDP discovery through a proxy (which could forge replies).
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                body = resp.read(MAX_HTTP_BODY_SIZE + 1)
        except (URLError, OSError) as exc:
            raise TransportError(
                f"cannot reach browser CDP at {self.base}: {exc}") from None
        if len(body) > MAX_HTTP_BODY_SIZE:
            raise TransportError(
                f"CDP reply from {self.base} too large: over "
                f"{MAX_HTTP_BODY_SIZE} bytes")
        raw = body.decode("utf-8", errors="replace")
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except ValueError:
            return raw

    def version(self) -> dict:
        out = self._http("GET", "/json/version")
        if not isinstance(out, dict):
            raise TransportError(f"unexpected CDP /json/version reply from {self.base}")
        return out

    def targets(self) -> list[dict]:
        out = self._http("GET", "/json/list")
        if not isinstance(out, list):
            raise TransportError(f"unexpected CDP /json/list reply from {self.base}")
        return [t for t in out if isinstance(t, dict) and t.get("type") == "page"]

    def new_target(self, url: str = "about:blank") -> dict:
        out = self._http("PUT", "/json/new?" + quote(url, safe=":/?=&%"))
        if not isinstance(out, dict) or not out.get("id"):
            raise TransportError("browser refused to open a tab (CDP /json/new)")
        return out

    def close_target(self, target_id: str) -> None:
        try:
            self._http("GET", "/json/close/" + quote(target_id, safe=""))
        except TransportError:
            pass


def host_of(url: str) -> str:
    return (urlsplit(url or "").hostname or "").lower()


def surface_of(url: str, surfaces) -> str | None:
    """Map a tab URL to a surface key (longest host suffix wins)."""
    host = host_of(url)
    if not host:
        return None
    best = None
    best_len = -1
    for key, surf in surfaces.items():
        for h in surf.hosts:
            h = h.lower()
            if host == h or host.endswith("." + h):
                if len(h) > best_len:
                    best, best_len = key, len(h)
    return best


class Tab:
    """One page target: JSON-RPC over the tab's websocket."""

    def __init__(self, ws_url: str, timeout: float = 30.0):
        _validate_timeout(timeout)
        self.ws = WebSocket(loopback_only(ws_url), timeout=timeout)
        self._id = 0
        self.timeout = timeout
        self.target_id = ""

    def call(self, method: str, params: dict | None = None,
             timeout: float | None = None) -> dict:
        _validate_timeout(timeout, allow_none=True)
        _validate_timeout(self.timeout)
        self._id += 1
        mid = self._id
        self.ws.send_text(json.dumps({"id": mid, "method": method,
                                      "params": params or {}}))
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"CDP {method} timed out")
            msg = json.loads(self.ws.recv_text(timeout=remaining))
            if msg.get("id") != mid:
                continue  # browser event
            if "error" in msg:
                err = msg["error"]
                raise CDPError(f"{method}: {err.get('message', err)}")
            return msg.get("result", {})

    def eval(self, expression: str, timeout: float | None = None,
             await_promise: bool = True):
        res = self.call("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": await_promise,
        }, timeout=timeout)
        if "exceptionDetails" in res:
            details = res["exceptionDetails"]
            desc = (details.get("exception") or {}).get("description") or details.get("text", "JS exception")
            raise CDPError(f"Runtime.evaluate failed: {desc}")
        return res.get("result", {}).get("value")

    def navigate(self, url: str, timeout: float | None = None) -> None:
        self.call("Page.navigate", {"url": url}, timeout=timeout)

    def insert_text(self, text: str) -> None:
        self.call("Input.insertText", {"text": text})

    def press_enter(self) -> None:
        for typ in ("keyDown", "keyUp"):
            params = {"type": typ, "key": "Enter", "code": "Enter",
                      "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13}
            if typ == "keyDown":
                params["text"] = "\r"
            self.call("Input.dispatchKeyEvent", params)

    def click_xy(self, x: float, y: float) -> None:
        for typ in ("mouseMoved", "mousePressed", "mouseReleased"):
            params = {"type": typ, "x": x, "y": y}
            if typ != "mouseMoved":
                params.update({"button": "left", "clickCount": 1})
            self.call("Input.dispatchMouseEvent", params)

    def screenshot_png(self, timeout: float | None = None) -> bytes:
        res = self.call("Page.captureScreenshot", {"format": "png"}, timeout=timeout)
        data = res.get("data")
        if not data:
            raise CDPError("Page.captureScreenshot returned no data")
        return base64.b64decode(data)

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass
