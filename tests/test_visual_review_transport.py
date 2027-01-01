"""Transport hardening for vibe visual_review._post_chat (issue #302).

The direct-Gemini target carries an Authorization key and every target
carries spec/screenshot messages, so the client must ignore ambient proxy
environment variables, never follow redirects (urllib forwards the
Authorization header to the redirect target), and bound the reply size.
No test talks to an external network; the redirect test uses a loopback
stub server only.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.vibe import visual_review as vr
from megacook.vibe.visual_review import ReviewError

TARGET = {"name": "stub", "model": "m1",
          "url": "http://127.0.0.1:9/v1/chat/completions",
          "headers": {"Authorization": "Bearer test-key-not-real"}}


def _chat_body(content):
    return json.dumps(
        {"choices": [{"message": {"content": content}}]}).encode("utf-8")


class FakeResponse:
    def __init__(self, body, headers=None):
        self.body = body
        self.headers = headers or {}
        self.read_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        self.read_sizes.append(size)
        if size is None or size < 0:
            return self.body
        return self.body[:size]

    def close(self):
        return None


class FakeOpener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append((req, timeout))
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


def _install_fake_opener(monkeypatch, response):
    captured = {}

    def fake_build_opener(*handlers):
        captured["handlers"] = handlers
        captured["opener"] = FakeOpener(response)
        return captured["opener"]

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    return captured


def test_post_chat_ignores_proxy_env_and_refuses_redirects(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    captured = _install_fake_opener(monkeypatch, FakeResponse(_chat_body("ok")))

    content, _used = vr._post_chat(TARGET, [], 1.0, 10)

    assert content == "ok"
    handlers = captured.get("handlers")
    assert handlers, "_post_chat must build its own opener, not default urlopen"
    proxy_handlers = [h for h in handlers
                      if isinstance(h, urllib.request.ProxyHandler)]
    assert proxy_handlers, "opener must carry an explicit ProxyHandler"
    for handler in proxy_handlers:
        assert handler.proxies == {}, "ambient proxy env must not be honoured"
    redirect_handlers = [h for h in handlers
                         if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert redirect_handlers, "opener must carry a no-redirect handler"
    for handler in redirect_handlers:
        req = urllib.request.Request(
            TARGET["url"], data=b"{}", method="POST",
            headers={"Authorization": "Bearer test-key-not-real"})
        # Returning None makes urllib raise HTTPError for the redirect
        # status instead of re-sending the request (and key) elsewhere.
        assert handler.redirect_request(
            req, None, 307, "Temporary Redirect", {},
            "http://127.0.0.1:9/collect") is None


def test_post_chat_redirect_is_refused_and_key_never_forwarded():
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            hits.append((self.path, self.headers.get("Authorization")))
            if self.path == "/v1/chat/completions":
                self.send_response(307)
                self.send_header("Location", "/collect")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                body = _chat_body("collected")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        target = dict(TARGET, url=f"http://127.0.0.1:{port}/v1/chat/completions")
        with pytest.raises(ReviewError, match="HTTP 307"):
            vr._post_chat(target, [{"role": "user", "content": "hi"}], 5.0, 10)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert [path for path, _auth in hits] == ["/v1/chat/completions"], (
        "redirect target must never be contacted")


def test_post_chat_bounds_reply_size(monkeypatch):
    cap = getattr(vr, "MAX_REPLY_BYTES", 4 * 1024 * 1024)
    response = FakeResponse(_chat_body("x" * (cap + 1024)))
    _install_fake_opener(monkeypatch, response)

    with pytest.raises(ReviewError, match="reply too large"):
        vr._post_chat(TARGET, [], 1.0, 10)

    assert response.read_sizes, "reply must be read"
    assert all(0 < size <= cap + 1 for size in response.read_sizes), (
        "reply read must be bounded by the cap, never unbounded")


def test_post_chat_normal_reply_still_works_via_opener(monkeypatch):
    response = FakeResponse(_chat_body("verdict"), {"X-Megacook-Model": "served"})
    captured = _install_fake_opener(monkeypatch, response)

    content, used = vr._post_chat(
        TARGET, [{"role": "user", "content": "hi"}], 12.5, 99)

    assert (content, used) == ("verdict", "served")
    req, timeout = captured["opener"].requests[0]
    assert req.full_url == TARGET["url"] and req.get_method() == "POST"
    assert timeout == 12.5
    assert json.loads(req.data.decode("utf-8")) == {
        "model": "m1", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 99, "temperature": 0}


def test_post_chat_http_error_never_echoes_body_via_opener(monkeypatch):
    error = urllib.error.HTTPError(
        TARGET["url"], 503, "Unavailable", {},
        FakeResponse(b'{"secret":"do-not-echo"}'))
    _install_fake_opener(monkeypatch, error)

    with pytest.raises(ReviewError, match="stub: HTTP 503") as exc:
        vr._post_chat(TARGET, [], 1.0, 10)
    assert "do-not-echo" not in str(exc.value)
    assert "test-key-not-real" not in str(exc.value)
