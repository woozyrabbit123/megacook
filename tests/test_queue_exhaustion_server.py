"""Over HTTP: the free-lane exhaustion queue's response contract.

- a request that had to wait for a cooling free lane comes back 200 with
  ``X-Megacook-Queued-Seconds`` set to the seconds it waited;
- a cooldown longer than the queue bound is refused at once with 503,
  code ``free_lanes_exhausted_queued``, a ``Retry-After`` header and the same
  number in the JSON body.
"""
import json
import socket
import threading

import pytest

from megacook.server import make_server

OR = "recursive/flint-v1.1:free"


def raw_http(port, method, path, headers=None, body=b""):
    hdrs = {"Host": f"127.0.0.1:{port}", "Connection": "close"}
    hdrs.update(headers or {})
    lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()]
    raw_request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body
    chunks = []
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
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


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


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


BODY = {"model": "auto", "messages": [{"role": "user", "content": "print(1)"}]}


def test_queued_request_returns_queued_seconds_header(cfg, router, store, upstream, live_server):
    only(cfg, "openrouter")
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    store.cool("openrouter", retry_after=12)
    upstream.responses["openrouter"] = [{"status": 200}]
    _, port = live_server
    status, body, headers = post_json(port, "/v1/chat/completions", BODY)
    assert status == 200, body
    assert float(headers["x-megacook-queued-seconds"]) == pytest.approx(12, abs=0.5)
    assert headers.get("x-megacook-model", "").startswith("openrouter/")


def test_bound_exceeded_returns_retry_after_header(cfg, router, store, upstream, live_server):
    only(cfg, "openrouter")
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 2
    store.cool("openrouter", retry_after=45)
    upstream.responses["openrouter"] = [{"status": 200}]
    _, port = live_server
    status, body, headers = post_json(port, "/v1/chat/completions", BODY)
    assert status == 503
    assert headers.get("retry-after") == "45"
    payload = json.loads(body)
    assert payload["error"]["code"] == "free_lanes_exhausted_queued"
    assert payload["retry_after"] == 45
