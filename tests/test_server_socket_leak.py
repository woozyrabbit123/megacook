"""Regression tests for client-socket lifecycle in megacook.server."""
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler

import pytest

from megacook import server as server_mod
from megacook.server import Server


class FakeRequest:
    def __init__(self):
        self.timeout = None
        self.sent = []
        self.shutdown_calls = []
        self.closed = False

    def settimeout(self, value):
        self.timeout = value

    def sendall(self, data):
        self.sent.append(data)

    def shutdown(self, how):
        self.shutdown_calls.append(how)

    def recv(self, size):
        return b""

    def close(self):
        self.closed = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_process_request_closes_socket_when_thread_start_fails(monkeypatch):
    server = Server(("127.0.0.1", 0), Handler)
    try:
        def boom(self):
            raise RuntimeError("cannot start thread")
        monkeypatch.setattr(threading.Thread, "start", boom)
        fake = FakeRequest()
        with pytest.raises(RuntimeError, match="cannot start thread"):
            server.process_request(fake, ("127.0.0.1", 1234))
        assert fake.closed is True
        assert fake.shutdown_calls == [socket.SHUT_WR]
        assert fake.sent == []
        # The slot reserved for the failed request was released.
        acquired = 0
        while server.slots.acquire(blocking=False):
            acquired += 1
        try:
            assert acquired == server_mod.MAX_CONNECTIONS
        finally:
            for _ in range(acquired):
                server.slots.release()
    finally:
        server.server_close()


def test_process_request_normal_path_serves_request_and_releases_slot():
    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                         b"Connection: close\r\n\r\n")
            chunks = []
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
        raw = b"".join(chunks)
        assert raw.startswith(b"HTTP/")
        assert raw.split(b" ", 2)[1] == b"200"
        assert raw.endswith(b'{"status":"ok"}')

        deadline = time.monotonic() + 2
        acquired = []
        while time.monotonic() < deadline:
            while server.slots.acquire(blocking=False):
                acquired.append(True)
            if len(acquired) == server_mod.MAX_CONNECTIONS:
                break
            for _ in acquired:
                server.slots.release()
            acquired = []
            time.sleep(0.01)
        try:
            assert len(acquired) == server_mod.MAX_CONNECTIONS
        finally:
            for _ in acquired:
                server.slots.release()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert not thread.is_alive()
