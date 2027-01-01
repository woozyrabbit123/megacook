"""Request-framing strictness for megacook/server.py (issue #381).

Raw-socket tests: duplicate singleton headers, non-HTTP Content-Length
grammar, DELETE framing, slowloris total read deadline, header budget,
Expect: 100-continue, and malformed-Authorization fallback must all fail
closed instead of silently first-winning / proceeding / stalling.
"""
import json
import socket
import threading
import time

import pytest

from megacook.server import make_server


class _StubStore:
    def register_node(self, node_id, name, token, addr, caps):
        return {"node_id": node_id, "name": name}


class _StubRouter:
    cfg_error = None
    last_flags = {}

    def __init__(self):
        self.cfg = {"server": {"port": 0, "max_body_bytes": 1048576},
                    "nodes": {"join_token": "secret-join"}, "providers": {}}
        self.store = _StubStore()

    def credentials(self, provider):
        return (None, None)



@pytest.fixture
def framing_server():
    server = make_server(_StubRouter(), port=0)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def deadline_server():
    server = make_server(_StubRouter(), port=0, request_deadline_seconds=0.6)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def raw(port, request, timeout=5.0):
    """Send raw bytes, read to close, return (status, parsed_json_or_None)."""
    chunks = []
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(request)
        sock.settimeout(timeout)
        try:
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
        except OSError:
            pass
    data = b"".join(chunks)
    if not data:
        return 0, None
    head, _, body = data.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    try:
        return status, json.loads(body)
    except ValueError:
        return status, None


def host(port):
    return f"Host: 127.0.0.1:{port}\r\n".encode()


REGISTER_BODY = json.dumps({"name": "n1", "token": "secret-join"}).encode()


def post_register(port, extra_headers=b"", body=REGISTER_BODY):
    return raw(port, b"POST /v1/nodes/register HTTP/1.1\r\n" + host(port)
               + b"Content-Type: application/json\r\n" + extra_headers
               + b"\r\n" + body)


# --- duplicate singleton headers -------------------------------------------

def test_duplicate_content_length_refused(framing_server):
    port = framing_server
    status, _ = post_register(
        port, f"Content-Length: {len(REGISTER_BODY)}\r\n"
              f"Content-Length: 9999\r\n".encode())
    assert status == 400


def test_duplicate_content_length_identical_refused(framing_server):
    port = framing_server
    status, _ = post_register(
        port, f"Content-Length: {len(REGISTER_BODY)}\r\n"
              f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 400


@pytest.mark.parametrize("headers", [
    b"Host: evil.example:80\r\n",   # evil second
    None,                           # evil first (built below)
])
def test_duplicate_host_refused_either_order(framing_server, headers):
    port = framing_server
    if headers is None:
        req = b"GET /health HTTP/1.1\r\nHost: evil.example:80\r\n" + host(port) + b"\r\n"
    else:
        req = b"GET /health HTTP/1.1\r\n" + host(port) + headers + b"\r\n"
    status, _ = raw(port, req)
    assert status == 403


def test_empty_then_chunked_transfer_encoding_refused(framing_server):
    port = framing_server
    status, _ = post_register(
        port, b"Transfer-Encoding:\r\nTransfer-Encoding: chunked\r\n"
        + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 400


def test_single_empty_transfer_encoding_refused(framing_server):
    port = framing_server
    status, _ = post_register(
        port, b"Transfer-Encoding:\r\n"
        + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 400


def test_duplicate_authorization_refused(framing_server):
    port = framing_server
    status, _ = post_register(
        port, b"Authorization: Bearer secret-join\r\n"
              b"Authorization: Bearer wrong\r\n"
        + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 400


def test_duplicate_content_type_refused(framing_server):
    port = framing_server
    status, _ = raw(port, b"POST /v1/nodes/register HTTP/1.1\r\n" + host(port)
                    + b"Content-Type: application/json\r\n"
                      b"Content-Type: text/plain\r\n"
                    + f"Content-Length: {len(REGISTER_BODY)}\r\n\r\n".encode()
                    + REGISTER_BODY)
    assert status == 400


def test_duplicate_origin_refused(framing_server):
    port = framing_server
    status, _ = raw(port, b"GET /health HTTP/1.1\r\n" + host(port)
                    + b"Origin: http://a.example\r\n"
                      b"Origin: http://b.example\r\n\r\n")
    assert status == 403


def test_duplicate_expect_refused(framing_server):
    port = framing_server
    status, _ = post_register(
        port, b"Expect: 100-continue\r\nExpect: 100-continue\r\n"
        + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 400


# --- Content-Length grammar -------------------------------------------------

@pytest.mark.parametrize("value", [b"+5", b"1_0", b"-5", b"5 5", b"0x10",
                                   b"5,5", "٥".encode()])
def test_non_http_content_length_refused_post(framing_server, value):
    port = framing_server
    status, _ = post_register(port, b"Content-Length: " + value + b"\r\n",
                              body=b"0123456789")
    assert status == 411


def test_content_length_ows_and_leading_zeros_accepted(framing_server):
    port = framing_server
    status, body = post_register(
        port, f"Content-Length:  0{len(REGISTER_BODY)} \r\n".encode())
    assert status == 200 and body["ok"] is True


def test_delete_negative_content_length_refused(framing_server):
    port = framing_server
    status, body = raw(port, b"DELETE /v1/nodes/abc HTTP/1.1\r\n" + host(port)
                       + b"Authorization: Bearer secret-join\r\n"
                         b"Content-Length: -5\r\n\r\n")
    assert status == 400
    assert body["error"]["message"] == "bad Content-Length"


def test_delete_transfer_encoding_refused(framing_server):
    port = framing_server
    status, _ = raw(port, b"DELETE /v1/nodes/abc HTTP/1.1\r\n" + host(port)
                    + b"Authorization: Bearer secret-join\r\n"
                      b"Transfer-Encoding: chunked\r\n\r\n")
    assert status == 400


def test_delete_underscore_content_length_refused(framing_server):
    port = framing_server
    status, body = raw(port, b"DELETE /v1/nodes/abc HTTP/1.1\r\n" + host(port)
                       + b"Authorization: Bearer secret-join\r\n"
                         b"Content-Length: 1_0\r\n\r\n")
    assert status == 400
    assert body["error"]["message"] == "bad Content-Length"


# --- malformed Authorization must not fall back to body token ---------------

@pytest.mark.parametrize("auth", [b"Basic xyz", b"Bearer", b"Bearer ",
                                  b"secret-join"])
def test_malformed_authorization_no_body_token_fallback(framing_server, auth):
    port = framing_server
    status, _ = post_register(
        port, b"Authorization: " + auth + b"\r\n"
        + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 403


def test_valid_bearer_and_body_token_only_still_work(framing_server):
    port = framing_server
    no_token = json.dumps({"name": "n2"}).encode()
    status, body = post_register(
        port, b"Authorization: Bearer secret-join\r\n"
        + f"Content-Length: {len(no_token)}\r\n".encode(), body=no_token)
    assert status == 200 and body["ok"] is True
    status, body = post_register(
        port, f"Content-Length: {len(REGISTER_BODY)}\r\n".encode())
    assert status == 200 and body["ok"] is True


# --- header budget ------------------------------------------------------------

def test_header_block_over_budget_refused(framing_server):
    port = framing_server
    pad = b"".join(b"X-Pad-%d: %s\r\n" % (i, b"a" * 1000) for i in range(90))
    status, _ = raw(port, b"GET /health HTTP/1.1\r\n" + host(port) + pad + b"\r\n")
    assert status == 431


def test_header_block_under_budget_accepted(framing_server):
    port = framing_server
    pad = b"".join(b"X-Pad-%d: %s\r\n" % (i, b"a" * 1000) for i in range(40))
    status, body = raw(port, b"GET /health HTTP/1.1\r\n" + host(port) + pad + b"\r\n")
    assert status == 200 and body["status"] == "ok"


# --- Expect: 100-continue -----------------------------------------------------

def test_expect_100_answered_after_guard_before_body(framing_server):
    port = framing_server
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"POST /v1/nodes/register HTTP/1.1\r\n" + host(port)
                     + b"Content-Type: application/json\r\n"
                     + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode()
                     + b"Expect: 100-continue\r\n\r\n")
        sock.settimeout(3)
        first = sock.recv(4096)  # must arrive before we send the body
        assert b" 100 " in first.split(b"\r\n", 1)[0] + b" "
        sock.sendall(REGISTER_BODY)
        chunks = []
        try:
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
        except OSError:
            pass
    assert b" 200 " in b"".join(chunks).split(b"\r\n", 1)[0] + b" "


def test_expect_100_bad_host_gets_403_no_100(framing_server):
    port = framing_server
    status, _ = raw(port, b"POST /v1/nodes/register HTTP/1.1\r\n"
                    b"Host: evil.example:80\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(REGISTER_BODY)}\r\n".encode()
                    + b"Expect: 100-continue\r\n\r\n")
    assert status == 403


# --- slowloris total read deadline ---------------------------------------------

def _assert_closed_while_dripping(port, initial, drip=b"x", interval=0.15,
                                  budget=5.0):
    started = time.monotonic()
    closed = False
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(initial)
        sock.settimeout(0.2)
        while time.monotonic() - started < budget:
            try:
                sock.sendall(drip)
            except OSError:
                closed = True
                break
            try:
                data = sock.recv(4096)
                if data == b"":
                    closed = True
                    break
            except socket.timeout:
                pass
            except OSError:
                closed = True
                break
            time.sleep(interval)
    assert closed, "server kept drip connection open past the read deadline"
    assert time.monotonic() - started < budget


def test_slowloris_headers_disconnected_at_deadline(deadline_server):
    port = deadline_server
    _assert_closed_while_dripping(
        port, b"GET /health HTTP/1.1\r\nHost: 127.0.0.1", drip=b"a")
    status, body = raw(port, b"GET /health HTTP/1.1\r\n" + host(port) + b"\r\n")
    assert status == 200 and body["status"] == "ok"


def test_slowloris_body_disconnected_at_deadline(deadline_server):
    port = deadline_server
    _assert_closed_while_dripping(
        port, b"POST /v1/nodes/register HTTP/1.1\r\n" + host(port)
        + b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(REGISTER_BODY)}\r\n\r\n".encode()
        + REGISTER_BODY[:5], drip=b"a")
    status, body = raw(port, b"GET /health HTTP/1.1\r\n" + host(port) + b"\r\n")
    assert status == 200 and body["status"] == "ok"


def test_slow_but_within_deadline_request_succeeds():
    server = make_server(_StubRouter(), port=0, request_deadline_seconds=5.0)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(b"POST /v1/nodes/register HTTP/1.1\r\n" + host(port))
            time.sleep(0.3)
            sock.sendall(b"Content-Type: application/json\r\n"
                         + f"Content-Length: {len(REGISTER_BODY)}\r\n\r\n".encode())
            time.sleep(0.3)
            sock.sendall(REGISTER_BODY)
            chunks = []
            sock.settimeout(5)
            try:
                while True:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
            except OSError:
                pass
        assert b" 200 " in b"".join(chunks).split(b"\r\n", 1)[0] + b" "
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_deadline_disarms_once_body_read():
    """A slow upstream completion must not be killed by the read deadline."""
    router = _StubRouter()

    def slow_complete(body, **kwargs):
        time.sleep(1.2)
        return "model-x", {"ok": True}

    router.complete = slow_complete
    server = make_server(router, port=0, request_deadline_seconds=0.6)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, payload = raw(
            port, b"POST /v1/chat/completions HTTP/1.1\r\n" + host(port)
            + b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode() + body,
            timeout=10)
        assert status == 200 and payload == {"ok": True}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
