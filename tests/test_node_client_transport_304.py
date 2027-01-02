"""Issue #304: node join/leave/heartbeat client transport hardening.

The join token (Authorization header) and node token (JSON body) must
never be forwarded on redirects or routed through an ambient proxy,
replies must be bounded, and error bodies must never be echoed.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import cli

JOIN_TOKEN = "join-secret-304"
NODE_TOKEN = "node-secret-304"


class _Stub:
    """Local HTTP stub recording every request it receives."""

    def __init__(self, responder):
        self.requests = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                stub.requests.append({
                    "method": self.command,
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": body,
                })
                status, payload, extra = responder(self.path)
                self.send_response(status)
                for key, value in extra.items():
                    self.send_header(key, value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = _handle
            do_POST = _handle
            do_DELETE = _handle

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture
def stub_factory():
    stubs = []

    def make(responder):
        stub = _Stub(responder)
        stubs.append(stub)
        return stub

    yield make
    for stub in stubs:
        stub.close()


def _ok(payload=b'{"ok": true}'):
    return lambda path: (200, payload, {})


def test_happy_path_sends_tokens_to_chosen_router(stub_factory):
    router = stub_factory(_ok(b'{"node": {"node_id": "n1"}}'))
    out = cli._node_http_json(
        "POST", f"{router.url}/v1/nodes/register", JOIN_TOKEN,
        {"name": "laptop"})
    assert out == {"node": {"node_id": "n1"}}
    assert router.requests[0]["authorization"] == f"Bearer {JOIN_TOKEN}"


def test_proxy_env_is_never_used(stub_factory, monkeypatch):
    router = stub_factory(_ok())
    proxy = stub_factory(lambda path: (502, b'{"error": "via proxy"}', {}))
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(var, proxy.url)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    out = cli._node_http_json(
        "POST", f"{router.url}/v1/nodes/n1/heartbeat", JOIN_TOKEN,
        {"node_token": NODE_TOKEN})
    assert out == {"ok": True}
    assert len(router.requests) == 1
    assert proxy.requests == [], "tokens must not route via ambient proxy"


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_refused_and_target_never_contacted(stub_factory, status):
    target = stub_factory(_ok())
    router = stub_factory(
        lambda path: (status, b"{}", {"Location": f"{target.url}/harvest"}))
    with pytest.raises(RuntimeError) as exc:
        cli._node_http_json(
            "POST", f"{router.url}/v1/nodes/n1/heartbeat", JOIN_TOKEN,
            {"node_token": NODE_TOKEN})
    assert cli._node_http_status(exc.value) == status
    assert JOIN_TOKEN not in str(exc.value)
    assert NODE_TOKEN not in str(exc.value)
    assert target.requests == [], "redirect target must never be contacted"


def test_oversized_success_reply_fails_cleanly(stub_factory):
    payload = json.dumps({"pad": "x" * (1024 * 1024)}).encode()
    router = stub_factory(_ok(payload))
    with pytest.raises(RuntimeError):
        cli._node_http_json(
            "POST", f"{router.url}/v1/nodes/register", JOIN_TOKEN, {})


def test_error_body_never_echoed(stub_factory):
    evil = json.dumps({
        "error": f"\x1b[31mboom {JOIN_TOKEN} {NODE_TOKEN}\x1b[0m",
        "pad": "y" * (1024 * 1024),
    }).encode()
    router = stub_factory(lambda path: (403, evil, {}))
    with pytest.raises(RuntimeError) as exc:
        cli._node_http_json(
            "POST", f"{router.url}/v1/nodes/n1/heartbeat", JOIN_TOKEN,
            {"node_token": NODE_TOKEN})
    message = str(exc.value)
    assert cli._node_http_status(exc.value) == 403
    assert JOIN_TOKEN not in message
    assert NODE_TOKEN not in message
    assert "\x1b" not in message
    assert len(message) < 200


def test_404_status_preserved_without_body(stub_factory):
    router = stub_factory(
        lambda path: (404, b'{"error": "unknown node secret"}', {}))
    with pytest.raises(RuntimeError) as exc:
        cli._node_http_json(
            "DELETE", f"{router.url}/v1/nodes/n1", JOIN_TOKEN,
            {"node_token": NODE_TOKEN})
    assert cli._node_http_status(exc.value) == 404
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("payload", [b"not json", b"[1, 2, 3]", b'"text"',
                                     b"\xff\xfe{}"])
def test_malformed_success_reply_fails_cleanly(stub_factory, payload):
    router = stub_factory(_ok(payload))
    with pytest.raises(RuntimeError):
        cli._node_http_json(
            "POST", f"{router.url}/v1/nodes/register", JOIN_TOKEN, {})


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "data:application/json,{\"ok\": true}",
    "ftp://127.0.0.1:21/x",
    "//127.0.0.1:8787/v1/nodes/register",
    "127.0.0.1:8787/v1/nodes/register",
])
def test_non_http_router_url_refused_before_tokens_sent(url):
    # build_opener's default handlers would read file:// as a node reply;
    # only an http(s) router may ever receive the tokens.
    with pytest.raises(RuntimeError):
        cli._node_http_json("POST", url, JOIN_TOKEN,
                            {"node_token": NODE_TOKEN})


@pytest.mark.parametrize("payload", [
    b'{"node": {"node_id": "a"}, "node": {"node_id": "b"}}',
    b'{"ok": NaN}',
    b'{"ok": Infinity}',
])
def test_duplicate_key_and_non_finite_replies_refused(stub_factory, payload):
    router = stub_factory(_ok(payload))
    with pytest.raises(RuntimeError):
        cli._node_http_json(
            "POST", f"{router.url}/v1/nodes/register", JOIN_TOKEN, {})
