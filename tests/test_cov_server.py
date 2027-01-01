"""Behavioural coverage for megacook/server.py (loopback only, no external network)."""
import io
import json
import os
import signal
import socket
import threading
import time
from email.message import Message

import pytest

from megacook import server as server_mod
from megacook.router import RequestError
from megacook.server import ConfigWatcher, make_server


def raw_http(port, method, path, headers=None, body=b""):
    """Send one request and return (status, body_bytes, headers). status 0 means no response."""
    hdrs = {"Host": f"127.0.0.1:{port}", "Connection": "close"}
    hdrs.update(headers or {})
    lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()]
    raw_request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body
    chunks = []
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_request)
        while True:
            try:
                data = sock.recv(65536)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    if not raw:
        return 0, b"", {}
    head, _, rest = raw.partition(b"\r\n\r\n")
    status_line, *header_lines = head.split(b"\r\n")
    status = int(status_line.split(b" ", 2)[1])
    parsed = {}
    for line in header_lines:
        if b":" in line:
            name, value = line.split(b":", 1)
            parsed[name.decode().strip().lower()] = value.decode().strip()
    return status, rest, parsed


def post_json(port, path, obj, headers=None):
    data = json.dumps(obj).encode()
    h = {"Content-Type": "application/json", "Content-Length": str(len(data))}
    h.update(headers or {})
    return raw_http(port, "POST", path, headers=h, body=data)


@pytest.fixture
def live_server(router):
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01},
                              daemon=True)
    thread.start()
    try:
        yield server, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert not thread.is_alive()


class FakeRequest:
    def __init__(self, fail_send=False):
        self.fail_send = fail_send
        self.timeout = None
        self.sent = []
        self.shutdown_how = None
        self.closed = False

    def settimeout(self, value):
        self.timeout = value

    def sendall(self, data):
        if self.fail_send:
            raise OSError("client gone")
        self.sent.append(data)

    def shutdown(self, how):
        self.shutdown_how = how
        if self.fail_send and how == socket.SHUT_WR:
            raise OSError("already closed")

    def recv(self, size):
        return b""

    def close(self):
        self.closed = True


def test_server_busy_returns_503_when_all_slots_held(router, live_server):
    server, port = live_server
    held = 0
    while server.slots.acquire(blocking=False):
        held += 1
    assert held == server_mod.MAX_CONNECTIONS
    try:
        status, body, headers = raw_http(port, "GET", "/health")
        assert status == 503
        assert headers.get("content-type") == "application/json"
        assert headers.get("connection") == "close"
        error = json.loads(body)["error"]
        assert error == {"message": "too many concurrent requests",
                         "type": "megacook_error", "code": "busy"}
        # A second excess connection also gets the busy response, not a reset.
        assert raw_http(port, "GET", "/health")[0] == 503
    finally:
        for _ in range(held):
            server.slots.release()

    status, body, _ = raw_http(port, "GET", "/health")
    assert status == 200 and json.loads(body)["status"] == "ok"


def test_server_busy_send_failure_is_swallowed_and_request_closed(router):
    server = make_server(router, port=0)
    held = 0
    while server.slots.acquire(blocking=False):
        held += 1
    try:
        fake = FakeRequest(fail_send=True)
        server.process_request(fake, ("127.0.0.1", 1234))
        assert fake.timeout == 2
        assert fake.closed is True
    finally:
        for _ in range(held):
            server.slots.release()
        server.server_close()


def test_server_releases_slot_when_thread_start_fails(router, monkeypatch):
    server = make_server(router, port=0)
    assert server.slots.acquire(blocking=False) is True  # hold one slot so a leak is visible
    try:
        def boom(self):
            raise RuntimeError("cannot start thread")
        monkeypatch.setattr(threading.Thread, "start", boom)
        fake = FakeRequest()
        with pytest.raises(RuntimeError, match="cannot start thread"):
            server.process_request(fake, ("127.0.0.1", 1234))
        # The slot taken for this request was released; only our held slot is gone.
        available = 0
        while server.slots.acquire(blocking=False):
            available += 1
        try:
            assert available == server_mod.MAX_CONNECTIONS - 1
        finally:
            for _ in range(available):
                server.slots.release()
    finally:
        server.slots.release()
        server.server_close()


def test_config_watcher_missing_reappearing_and_failed_reload(tmp_path):
    class DummyRouter:
        def __init__(self):
            self.cfg_error = None
            self.reloads = []
            self.reload_result = True

        def reload_config(self, path):
            self.reloads.append(path)
            return self.reload_result

    path = tmp_path / "config.toml"
    dr = DummyRouter()
    watcher = ConfigWatcher(dr, str(path), interval=0.01)
    assert watcher.signature is None

    path.write_text("a = 1\n", encoding="utf-8")
    watcher.check_once()
    assert dr.reloads == [str(path)]
    assert watcher.signature is not None
    assert dr.cfg_error is None

    watcher.check_once()
    assert len(dr.reloads) == 1  # unchanged file does not reload again

    path.unlink()
    watcher.check_once()
    assert watcher.signature is None
    assert dr.cfg_error == f"config file missing: {path}"

    # A transient failed reload must not latch the new signature.
    path.write_text("b = 2\n", encoding="utf-8")
    dr.reload_result = False
    watcher.check_once()
    assert len(dr.reloads) == 2
    assert watcher.signature is None
    assert dr.cfg_error is not None

    dr.reload_result = True
    watcher.check_once()
    assert len(dr.reloads) == 3
    assert watcher.signature is not None


def test_config_watcher_ignores_timestamp_only_changes(tmp_path):
    """Metadata/timestamp churn must not reload an unchanged config.

    A chmod to the mode the file already has (as permission/ACL sync tools
    do) bumps ctime, and a touch bumps mtime+ctime, without changing the
    bytes or the mode the reload trust check cares about. Fingerprinting
    those timestamps made the unchanged-file poll reload again whenever
    such churn landed between polls (the flaky
    test_config_watcher_missing_reappearing_and_failed_reload).
    """
    class DummyRouter:
        def __init__(self):
            self.cfg_error = None
            self.reloads = []

        def reload_config(self, path):
            self.reloads.append(path)
            return True

    path = tmp_path / "config.toml"
    dr = DummyRouter()
    watcher = ConfigWatcher(dr, str(path), interval=0.01)
    path.write_text("a = 1\n", encoding="utf-8")
    watcher.check_once()
    assert len(dr.reloads) == 1

    # ctime-only change: chmod to the existing mode until ctime moves
    # (coarse-timestamp filesystems may need a tick to pass).
    before = os.stat(path)
    for _ in range(200):
        os.chmod(path, before.st_mode & 0o7777)
        if os.stat(path).st_ctime_ns != before.st_ctime_ns:
            break
        time.sleep(0.01)
    after = os.stat(path)
    assert after.st_ctime_ns != before.st_ctime_ns
    assert after.st_mode == before.st_mode
    assert after.st_mtime_ns == before.st_mtime_ns
    watcher.check_once()
    assert len(dr.reloads) == 1  # unchanged bytes+mode: no reload

    # mtime+ctime change only: touch with identical content.
    os.utime(path, ns=(after.st_atime_ns, after.st_mtime_ns + 2_000_000_000))
    assert os.stat(path).st_mtime_ns != after.st_mtime_ns
    watcher.check_once()
    assert len(dr.reloads) == 1

    # A real mode change still reloads: mode is part of the trust check
    # (a writable config must be refused, a locked-down one accepted).
    os.chmod(path, 0o440)
    watcher.check_once()
    assert len(dr.reloads) == 2

    # A same-size content change still reloads via the digest.
    os.chmod(path, 0o640)
    watcher.check_once()
    assert len(dr.reloads) == 3  # mode change back
    path.write_text("b = 2\n", encoding="utf-8")
    watcher.check_once()
    assert len(dr.reloads) == 4


def test_config_watcher_thread_survives_check_exception(tmp_path):
    class DummyRouter:
        cfg_error = None

        def reload_config(self, path):
            return True

    path = tmp_path / "config.toml"
    path.write_text("a = 1\n", encoding="utf-8")
    watcher = ConfigWatcher(DummyRouter(), str(path), interval=0.01)
    calls = []
    done = threading.Event()

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient watcher failure")
        done.set()
        watcher.stop_event.set()

    watcher.check_once = flaky
    watcher.start()
    try:
        assert done.wait(2), "watcher thread died after check_once raised"
        watcher.join(timeout=2)
        assert not watcher.is_alive()
    finally:
        watcher.stop_event.set()
        watcher.join(timeout=2)
    assert len(calls) == 2


def test_get_headers_dashboard_missing_and_error_paths(router, live_server, monkeypatch):
    server, port = live_server
    monkeypatch.setattr(type(router), "last_flags", property(
        lambda self: {"send_tools": ["refused"], "trust": "trusted", "cache": "hit"},
        lambda self, value: None))
    status, body, headers = raw_http(port, "GET", "/stats")
    assert status == 200 and isinstance(json.loads(body), dict)
    assert headers["x-megacook-send-tool"] == "flagged"
    assert headers["x-megacook-trust"] == "trusted"
    assert headers["x-megacook-cache"] == "hit"
    assert headers["cache-control"] == "no-store"

    status, body, _ = raw_http(port, "GET", "/does-not-exist")
    assert status == 404
    err = json.loads(body)["error"]
    assert err["message"] == "not found" and err["code"] == "not_found"

    status, body, headers = raw_http(port, "GET", "/dashboard")
    assert status == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["content-security-policy"] == server_mod.DASHBOARD_CSP
    assert headers["x-content-type-options"] == "nosniff"
    assert b"<html" in body.lower()

    monkeypatch.setattr(server_mod, "DASHBOARD_FILE",
                        "/definitely/not/here/missing-dashboard.html")
    status, body, _ = raw_http(port, "GET", "/dashboard")
    assert status == 404
    assert json.loads(body)["error"]["message"] == "dashboard page not installed"

    def boom():
        raise RuntimeError("status exploded")

    monkeypatch.setattr(router, "status_report", boom)
    status, body, _ = raw_http(port, "GET", "/v1/status")
    assert status == 500
    assert json.loads(body)["error"] == {"message": "internal error",
                                         "type": "megacook_error", "code": "internal_error"}


def test_get_broken_pipe_sends_nothing_and_generic_error_is_500(router, live_server, monkeypatch):
    server, port = live_server

    def broken(provider):
        raise BrokenPipeError("gone")

    monkeypatch.setattr(router, "credentials", broken)
    status, body, _ = raw_http(port, "GET", "/health")
    assert status == 0 and body == b""

    def boom(provider):
        raise RuntimeError("credentials exploded")

    monkeypatch.setattr(router, "credentials", boom)
    status, body, _ = raw_http(port, "GET", "/health")
    assert status == 500
    assert json.loads(body)["error"]["code"] == "internal_error"


def test_post_body_validation_and_task_outcome(router, live_server):
    server, port = live_server

    status, body, _ = raw_http(port, "POST", "/unknown", headers={"Content-Length": "0"})
    assert status == 404 and json.loads(body)["error"]["code"] == "not_found"

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Transfer-Encoding": "chunked"})
    assert status == 400 and json.loads(body)["error"]["message"] == "transfer encoding is not supported"

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "text/plain", "Content-Length": "0"})
    assert status == 415
    assert json.loads(body)["error"]["message"] == "Content-Type must be application/json"

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "application/json"})
    assert status == 411 and json.loads(body)["error"]["message"] == "Content-Length required"

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "application/json", "Content-Length": "abc"})
    assert status == 411 and json.loads(body)["error"]["message"] == "Content-Length required"

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "application/json", "Content-Length": "0"})
    assert status == 400 and json.loads(body)["error"]["message"] == "empty request body"

    router.cfg["server"]["max_body_bytes"] = 8
    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "application/json", "Content-Length": "9"})
    assert status == 413 and json.loads(body)["error"]["message"] == "request body too large"
    router.cfg["server"]["max_body_bytes"] = 1024

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "application/json", "Content-Length": "4"}, body=b"{bad")
    assert status == 400 and json.loads(body)["error"]["message"] == "invalid JSON"

    status, body, _ = raw_http(port, "POST", "/v1/chat/completions", headers={
        "Content-Type": "application/json", "Content-Length": "2"}, body=b"\xff\xfe")
    assert status == 400 and json.loads(body)["error"]["message"] == "invalid JSON"

    status, body, _ = post_json(port, "/v1/megacook/task", [1, 2])
    assert status == 400
    assert json.loads(body)["error"]["message"] == "request body must be a JSON object"

    status, body, _ = post_json(port, "/v1/megacook/task", {"task_id": "bad id!", "success": True})
    assert status == 400 and "task_id must match" in json.loads(body)["error"]["message"]

    status, body, _ = post_json(port, "/v1/megacook/task", {"task_id": "t1", "success": "yes"})
    assert status == 400 and json.loads(body)["error"]["message"] == "success must be boolean"

    status, body, _ = post_json(port, "/v1/megacook/task",
                                {"task_id": "t1", "success": True, "role": "bad role!"})
    assert status == 400 and "role must match" in json.loads(body)["error"]["message"]

    status, body, _ = post_json(port, "/v1/megacook/task",
                                {"task_id": "t1", "success": True, "role": "propose"})
    assert status == 200 and json.loads(body) == {"ok": True, "task_id": "t1", "success": True}


def test_post_stream_request_error_after_started_writes_sse_error(router, live_server, monkeypatch):
    server, port = live_server

    class FailingStream:
        def __init__(self):
            self.events = [b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            if self.events:
                return self.events.pop(0)
            raise RequestError(502, "upstream failed", "upstream_error")

        def close(self):
            self.closed = True

    stream = FailingStream()

    def fake_complete(body, headers=None, task_id=None, role=None, session=None, client_gone=None):
        return "fake/model", stream

    monkeypatch.setattr(router, "complete", fake_complete)
    monkeypatch.setattr(type(router), "last_flags", property(
        lambda self: {"trust": "trusted"}, lambda self, value: None))
    status, body, headers = post_json(port, "/v1/chat/completions",
                                      {"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    assert headers["content-type"] == "text/event-stream"
    assert headers["x-megacook-model"] == "fake/model"
    assert headers["x-megacook-trust"] == "trusted"
    assert b"partial" in body
    assert b'"code": "upstream_error"' in body and b"upstream failed" in body
    assert stream.closed is True

    def bad_model(body, headers=None, task_id=None, role=None, session=None, client_gone=None):
        raise RequestError(400, "bad model requested", "bad_request")

    monkeypatch.setattr(router, "complete", bad_model)
    status, body, _ = post_json(port, "/v1/chat/completions",
                                {"model": "nope", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 400
    assert json.loads(body)["error"] == {"message": "bad model requested",
                                         "type": "megacook_error", "code": "bad_request"}


def test_post_broken_pipe_and_generic_error_before_stream(router, live_server, monkeypatch):
    server, port = live_server

    def broken(body, headers=None, task_id=None, role=None, session=None, client_gone=None):
        raise BrokenPipeError("client went away")

    monkeypatch.setattr(router, "complete", broken)
    status, body, _ = post_json(port, "/v1/chat/completions",
                                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 0 and body == b""

    def boom(body, headers=None, task_id=None, role=None, session=None, client_gone=None):
        raise RuntimeError("router exploded")

    monkeypatch.setattr(router, "complete", boom)
    status, body, _ = post_json(port, "/v1/chat/completions",
                                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 500
    assert json.loads(body)["error"] == {"message": "internal error",
                                         "type": "megacook_error", "code": "internal_error"}


def test_post_stream_error_write_failure_is_swallowed(router, monkeypatch):
    captured = {}
    original_server = server_mod.Server

    class CaptureServer(original_server):
        def __init__(self, server_address, RequestHandlerClass, *args, **kwargs):
            captured["handler"] = RequestHandlerClass
            super().__init__(server_address, RequestHandlerClass, *args, **kwargs)

    monkeypatch.setattr(server_mod, "Server", CaptureServer)
    srv = make_server(router, port=0)
    try:
        Handler = captured["handler"]

        class FakeWFile:
            def __init__(self):
                self.writes = []
                self.error_attempts = 0

            def write(self, data):
                if b"stream_error" in data or b"upstream_error" in data:
                    self.error_attempts += 1
                    raise OSError("client gone")
                self.writes.append(data)

            def flush(self):
                pass

        class FailingStream:
            def __init__(self, failure):
                self.failure = failure
                self.sent = False
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                if not self.sent:
                    self.sent = True
                    return b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                raise self.failure

            def close(self):
                self.closed = True

        def run_case(failure):
            body = json.dumps({"model": "auto",
                               "messages": [{"role": "user", "content": "hi"}]}).encode()
            stream = FailingStream(failure)

            def fake_complete(body_arg, headers=None, task_id=None, role=None, session=None, client_gone=None):
                return "fake/model", stream

            monkeypatch.setattr(router, "complete", fake_complete)
            headers = Message()
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
            headers["Host"] = f"127.0.0.1:{srv.server_address[1]}"
            wfile = FakeWFile()
            handler = Handler.__new__(Handler)
            handler.server = srv
            handler.path = "/v1/chat/completions"
            handler.command = "POST"
            handler.request_version = "HTTP/1.1"
            handler.requestline = "POST /v1/chat/completions HTTP/1.1"
            handler.client_address = ("127.0.0.1", 0)
            handler.headers = headers
            handler.rfile = io.BytesIO(body)
            handler.wfile = wfile
            handler.close_connection = False

            handler.do_POST()  # must not raise even though the error write fails
            return stream, wfile

        # RequestError after headers: the SSE error write fails with OSError.
        stream, wfile = run_case(RequestError(502, "upstream failed", "upstream_error"))
        written = b"".join(wfile.writes)
        assert b"X-Megacook-Model: fake/model" in written
        assert b"partial" in written
        assert wfile.error_attempts == 1
        assert stream.closed is True

        # Unexpected exception after headers: same failed SSE error write path.
        stream, wfile = run_case(RuntimeError("upstream exploded"))
        written = b"".join(wfile.writes)
        assert b"partial" in written
        assert wfile.error_attempts == 1
        assert stream.closed is True
    finally:
        srv.server_close()


def test_serve_registers_signals_watcher_and_closes(router, tmp_path, monkeypatch):
    handlers = {}
    monkeypatch.setattr(server_mod.signal, "signal",
                        lambda sig, fn: handlers.__setitem__(sig, fn))
    created = []

    class FakeServer:
        def __init__(self):
            self.events = []
            self._stopped = threading.Event()
            self.server_address = ("127.0.0.1", 12345)

        def serve_forever(self):
            handlers[signal.SIGTERM](None, None)
            assert self._stopped.wait(2), "stop handler did not shut the server down"

        def shutdown(self):
            self.events.append("shutdown")
            self._stopped.set()

        def server_close(self):
            self.events.append("closed")

    def fake_make_server(router_arg):
        s = FakeServer()
        created.append(s)
        return s

    watchers = []

    class FakeWatcher:
        def __init__(self, router_arg, path):
            self.router = router_arg
            self.path = path
            self.stop_event = threading.Event()
            self.started = False
            watchers.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(server_mod, "make_server", fake_make_server)
    monkeypatch.setattr(server_mod, "ConfigWatcher", FakeWatcher)

    router.config_path = None
    server_mod.serve(router)
    assert set(handlers) == {signal.SIGTERM, signal.SIGINT}
    assert created[0].events == ["shutdown", "closed"]
    assert watchers == []

    config_path = str(tmp_path / "config.toml")
    router.config_path = config_path
    server_mod.serve(router)
    assert len(created) == 2 and created[1].events == ["shutdown", "closed"]
    assert len(watchers) == 1
    watcher = watchers[0]
    assert watcher.started is True and watcher.stop_event.is_set() is True
    assert watcher.path == config_path


class EndlessRequest(FakeRequest):
    """Excess client that never stops sending (flood or slow drip)."""

    def __init__(self, chunk=b"x" * 65536, on_recv=None):
        super().__init__()
        self.chunk = chunk
        self.on_recv = on_recv
        self.recv_calls = 0

    def recv(self, size):
        self.recv_calls += 1
        if self.recv_calls > 1000:
            raise RuntimeError("busy drain still running after 1000 recvs")
        if self.on_recv is not None:
            self.on_recv()
        return self.chunk[:size]


def _hold_all_slots(server):
    held = 0
    while server.slots.acquire(blocking=False):
        held += 1
    assert held == server_mod.MAX_CONNECTIONS
    return held


def test_server_busy_drain_is_byte_bounded(router):
    server = make_server(router, port=0)
    held = _hold_all_slots(server)
    try:
        fake = EndlessRequest()
        server.process_request(fake, ("127.0.0.1", 1234))
        assert fake.closed is True
        assert fake.sent and b"503" in fake.sent[0]
        # Bounded: at most the drain cap worth of full chunks, never endless.
        assert fake.recv_calls * 65536 <= (
            server_mod.MAX_BUSY_DRAIN_BYTES + 65536)
    finally:
        for _ in range(held):
            server.slots.release()
        server.server_close()


def test_server_busy_drain_is_time_bounded_for_slow_drip(router, monkeypatch):
    server = make_server(router, port=0)
    held = _hold_all_slots(server)
    clock = [1000.0]
    # raising=False so this fails behaviourally (unbounded drain), not on a
    # missing symbol, when run against pre-fix main.
    monkeypatch.setattr(server_mod, "monotonic", lambda: clock[0], raising=False)
    try:
        # 1 byte per recv, each recv taking 0.75s of wall time: every recv is
        # inside a 2s per-recv timeout, but the total drain must still stop.
        fake = EndlessRequest(chunk=b"x",
                              on_recv=lambda: clock.__setitem__(0, clock[0] + 0.75))
        server.process_request(fake, ("127.0.0.1", 1234))
        assert fake.closed is True
        assert fake.recv_calls <= 4
        assert clock[0] - 1000.0 <= server_mod.BUSY_DRAIN_SECONDS + 0.75
    finally:
        for _ in range(held):
            server.slots.release()
        server.server_close()
