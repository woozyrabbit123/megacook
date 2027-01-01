"""quality.loopback_caller transport hardening (#324).

Eval calls are pinned to the loopback router so every gate stays in force.
A process squatting the router port must not be able to bounce the eval
POST (prompt included) off loopback via a redirect, OOM the runner with an
unbounded reply, or get a malformed payload graded/recorded as a model
result instead of failing as a call error.
"""
from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.quality import EvalCallError, QualityError, loopback_caller

CASE = {"id": "case-1", "prompt": "say hi", "category": "code"}
GOOD = {"model": "prov/model-a",
        "choices": [{"message": {"content": "hi"}}]}


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # client may hang up
        pass


class FakeRouter:
    """One configurable loopback HTTP endpoint recording every request."""

    def __init__(self):
        self.hits = []
        self.status = 200
        self.body = json.dumps(GOOD).encode()
        self.headers = {}
        self.truncate = False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                fake.hits.append({
                    "method": self.command, "path": self.path, "raw": raw,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
                body = fake.body
                self.send_response(fake.status)
                for key, value in fake.headers.items():
                    self.send_header(key, value)
                declared = len(body) + 100 if fake.truncate else len(body)
                self.send_header("Content-Length", str(declared))
                self.end_headers()
                try:
                    self.wfile.write(body)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                if fake.truncate:
                    self.close_connection = True
                    self.connection.close()

            do_POST = _handle
            do_GET = _handle

        self.server = _Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    @property
    def cfg(self):
        return {"server": {"port": self.port}}

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture()
def router():
    fake = FakeRouter()
    try:
        yield fake
    finally:
        fake.close()


def _call(router, model="prov/model-a", case="default", timeout=5):
    if case == "default":
        case = dict(CASE)
    return loopback_caller(router.cfg, timeout=timeout)(model, case)


def test_well_formed_call_unchanged_and_header_model_wins(router):
    router.headers = {"X-Megacook-Model": "prov/model-a"}
    payload = _call(router)
    assert payload["choices"][0]["message"]["content"] == "hi"
    assert payload["_megacook_model"] == "prov/model-a"
    (hit,) = router.hits
    assert hit["method"] == "POST"
    assert hit["path"] == "/v1/chat/completions"
    sent = json.loads(hit["raw"])
    assert sent["model"] == "prov/model-a"
    assert sent["messages"] == [{"role": "user", "content": "say hi"}]
    assert sent["max_tokens"] == 512
    assert hit["headers"]["x-megacook-task"] == "code"
    assert "x-megacook-content-source" not in hit["headers"]


def test_no_selected_header_leaves_payload_alone(router):
    payload = _call(router)
    assert "_megacook_model" not in payload


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_off_loopback_is_refused_and_target_never_hit(router, status):
    target = FakeRouter()
    try:
        router.status = status
        router.body = b""
        router.headers = {
            "Location": f"http://127.0.0.1:{target.port}/v1/chat/completions"}
        with pytest.raises(EvalCallError) as excinfo:
            _call(router)
        assert excinfo.value.status == status
        assert target.hits == []  # the prompt never left the router port
        assert len(router.hits) == 1
    finally:
        target.close()


def test_oversize_success_body_fails_closed(router):
    router.body = b'{"pad":"' + b"x" * (1024 * 1024) + b'"}'
    with pytest.raises(EvalCallError):
        _call(router)


def test_http_error_status_preserved_detail_bounded_and_sanitised(router):
    router.status = 429
    router.body = b"quota \x1b[31mexceeded\x07 " + b"y" * (2 * 1024 * 1024)
    with pytest.raises(EvalCallError) as excinfo:
        _call(router)
    assert excinfo.value.status == 429
    message = str(excinfo.value)
    assert "quota" in message
    assert "\x1b" not in message and "\x07" not in message
    assert len(message) <= 400


@pytest.mark.parametrize("body", [
    b"",                                            # empty
    b"[]",                                          # non-object
    b'"just a string"',                             # non-object
    b"42",                                          # non-object
    b"\xff\xfe{}",                                  # non-UTF-8
    b'{"model":"a","model":"b"}',                   # duplicate keys
    b'{"model":"a","x":NaN}',                       # NaN constant
    b'{"model":"a","x":Infinity}',                  # Infinity constant
    b'{"x":' + b"[" * 10000 + b"]" * 10000 + b"}",  # deep nesting
    b'{"model":',                                   # truncated JSON
])
def test_malformed_success_payload_is_call_error_not_result(router, body):
    router.body = body
    with pytest.raises(EvalCallError):
        _call(router)


@pytest.mark.parametrize("status", [201, 204])
def test_non_200_success_status_is_call_error(router, status):
    router.status = status
    router.body = json.dumps(GOOD).encode() if status == 201 else b""
    with pytest.raises(EvalCallError):
        _call(router)


def test_truncated_http_body_is_call_error(router):
    router.truncate = True
    with pytest.raises(EvalCallError):
        _call(router)


@pytest.mark.parametrize("selected", ["m" * 513, "two words", "a\tb"])
def test_malformed_selected_model_header_fails_closed(router, selected):
    router.headers = {"X-Megacook-Model": selected}
    with pytest.raises(EvalCallError):
        _call(router)


@pytest.mark.parametrize("cfg", [
    None, [], {}, {"server": None}, {"server": []}, {"server": {}},
    {"server": {"port": True}}, {"server": {"port": "1234"}},
    {"server": {"port": 0}}, {"server": {"port": 65536}},
    {"server": {"port": 1.5}}, {"server": {"port": math.nan}},
])
def test_bad_port_or_config_shape_refused_before_connecting(cfg):
    with pytest.raises(QualityError):
        loopback_caller(cfg, timeout=5)


@pytest.mark.parametrize("timeout", [
    True, "5", 0, -1, math.nan, math.inf, -math.inf, 3601, 10 ** 30, None,
])
def test_bad_timeout_refused_before_connecting(timeout):
    with pytest.raises(QualityError):
        loopback_caller({"server": {"port": 1234}}, timeout=timeout)


@pytest.mark.parametrize("model,case", [
    ("", dict(CASE)), (None, dict(CASE)), (42, dict(CASE)),
    ("bad\nmodel", dict(CASE)), ("x" * 513, dict(CASE)),
    ("prov/model-a", None), ("prov/model-a", []), ("prov/model-a", {}),
    ("prov/model-a", {"prompt": "hi"}),
    ("prov/model-a", {"prompt": "", "category": "code"}),
    ("prov/model-a", {"prompt": 42, "category": "code"}),
    ("prov/model-a", {"prompt": "hi", "category": "bad\ncat"}),
    ("prov/model-a", {"prompt": "hi", "category": ""}),
    ("prov/model-a", {"prompt": "hi", "category": "code", "tools": "nope"}),
    ("prov/model-a", {"prompt": "hi", "category": "code",
                      "tools": [{"type": "function", "x": object()}]}),
])
def test_bad_model_or_case_refused_before_connecting(router, model, case):
    with pytest.raises(EvalCallError):
        _call(router, model=model, case=case)
    assert router.hits == []


def test_proxy_env_is_ignored(router, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("all_proxy", "http://127.0.0.1:9")
    assert _call(router)["model"] == "prov/model-a"
    assert len(router.hits) == 1
