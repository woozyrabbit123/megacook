"""Vibe client must fail closed on forged/unbounded router and model replies.

``RouterClient`` is the plan stages' only network path: it used plain
``urlopen`` (ambient proxy env honoured, redirects followed with the prompt
body), buffered the reply without limit, and accepted any timeout /
max_tokens shape.  ``extract_json`` accepted duplicate keys (last wins),
NaN/Infinity constants and let deeply nested JSON escape as RecursionError
instead of entering the repair loop.  ``visual_review`` already fixed this
pattern for its own client (#302); the plan client must match.
"""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.vibe.client import (
    RouterClient,
    VibeError,
    ask_json,
    extract_json,
    stage_candidates,
)

CAP = 4 * 1024 * 1024


class _Server:
    """Local router stand-in: records paths, replies per the handler map."""

    def __init__(self, replies):
        self.hits = []
        hits = self.hits

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self):
                hits.append(self.path)
                status, headers, body = replies.get(
                    self.path, (404, {}, b"{}"))
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = _reply
            do_POST = _reply

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


def _chat_body(content):
    return json.dumps({"choices": [{"message": {"content": content},
                                    "finish_reason": "stop"}]}).encode()


@pytest.fixture
def serve():
    servers = []

    def make(replies):
        server = _Server(replies)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


def test_router_client_refuses_redirect_instead_of_resending_prompt(serve):
    server = serve({
        "/v1/chat/completions": (302, {"Location": "/elsewhere"}, b""),
        "/elsewhere": (200, {}, _chat_body("redirected")),
    })
    client = RouterClient(server.base_url, timeout=5)
    with pytest.raises(VibeError, match="router HTTP 302"):
        client.complete("spec", "p/m", [{"role": "user", "content": "x"}], "t")
    assert server.hits == ["/v1/chat/completions"]


def test_router_client_oversized_reply_refused_not_buffered(serve):
    server = serve({"/v1/chat/completions": (200, {}, _chat_body("x" * (CAP + 1024)))})
    client = RouterClient(server.base_url, timeout=10)
    with pytest.raises(VibeError, match="too large"):
        client.complete("spec", "p/m", [], "t")


def test_router_client_duplicate_envelope_keys_refused(serve):
    body = (b'{"choices": [], "choices": [{"message": {"content": "ok"},'
            b' "finish_reason": "stop"}]}')
    server = serve({"/v1/chat/completions": (200, {}, body)})
    client = RouterClient(server.base_url, timeout=5)
    with pytest.raises(VibeError, match="unreadable reply"):
        client.complete("spec", "p/m", [], "t")


def test_router_client_deeply_nested_reply_is_unreadable_not_a_crash(serve):
    body = b'{"choices": ' + b"[" * 5000 + b"]" * 5000 + b"}"
    server = serve({"/v1/chat/completions": (200, {}, body)})
    client = RouterClient(server.base_url, timeout=5)
    with pytest.raises(VibeError, match="unreadable reply"):
        client.complete("spec", "p/m", [], "t")


def test_router_client_small_reply_still_works(serve):
    server = serve({"/v1/chat/completions": (200, {}, _chat_body("ok"))})
    text, used = RouterClient(server.base_url, timeout=5).complete(
        "spec", "p/m", [], "t")
    assert (text, used) == ("ok", "p/m")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0, -1, "60",
                                 None, True, 3601, 1e308, 10**400])
def test_router_client_invalid_timeout_refused_at_construction(bad):
    with pytest.raises(VibeError, match="timeout"):
        RouterClient(timeout=bad)


@pytest.mark.parametrize("bad", [0, -1, 1.5, "10", True])
def test_router_client_invalid_max_tokens_refused_at_construction(bad):
    with pytest.raises(VibeError, match="max_tokens"):
        RouterClient(max_tokens=bad)


@pytest.mark.parametrize("text", [
    '{"a": 1, "a": 2}',
    '{"a": {"b": 1, "b": 2}}',
    '{"a": NaN}',
    '{"a": Infinity}',
    "[" * 5000 + "]" * 5000,
])
def test_extract_json_forged_shapes_are_value_errors(text):
    with pytest.raises(ValueError):
        extract_json(text)


def test_extract_json_oversized_reply_refused():
    with pytest.raises(ValueError, match="too large"):
        extract_json('{"a": "' + "x" * (CAP + 1024) + '"}')


def test_extract_json_legit_reply_unchanged():
    assert extract_json('prefix {"a": [1, 2]} suffix') == {"a": [1, 2]}


@pytest.mark.parametrize("bad", ["3", 2.5, True, 0, -1, None])
def test_ask_json_invalid_max_rounds_refused(bad):
    with pytest.raises(VibeError, match="max_rounds"):
        ask_json("spec", None, {}, lambda repair: [], lambda obj: [],
                 calls=[], task_id="t", max_rounds=bad)


def test_stage_candidates_malformed_cfg_shapes_do_not_crash():
    cfg = {"providers": {"p": {"enabled": True, "models": [
        {"id": "m", "free": True, "max_output_tokens": "big"}]}},
        "roles": ["not-a-dict"]}
    assert stage_candidates("spec", cfg) == ["p/m"]
    with pytest.raises(VibeError, match="no configured free model"):
        stage_candidates("spec", {"providers": ["not-a-dict"]})


# --- Milk review #459 (8278499239) + #314 caps folded in -------------------

@pytest.mark.parametrize("text", [
    '{"x": 1e999}', '{"x": -1e999}', '{"x": [1e999]}', '{"x": {"y": 1e999}}',
])
def test_extract_json_exponent_overflow_is_value_error(text):
    with pytest.raises(ValueError):
        extract_json(text)


def test_router_client_envelope_exponent_overflow_refused(serve):
    body = (b'{"choices": [{"message": {"content": "ok"},'
            b' "finish_reason": "stop"}], "x": 1e999}')
    server = serve({"/v1/chat/completions": (200, {}, body)})
    with pytest.raises(VibeError, match="unreadable reply"):
        RouterClient(server.base_url, timeout=5).complete("spec", "p/m", [], "t")


@pytest.mark.parametrize("bad", [
    "file:///tmp/x", "ftp://127.0.0.1:21", "gopher://127.0.0.1",
    "data:text/plain,hi", "//127.0.0.1:8787", "127.0.0.1:8787",
    "http://exa mple", "http://127.0.0.1:8787/\x01", "http://",
    "http://127.0.0.1:notaport", "http://127.0.0.1:99999",
    "https://exa\tmple.test",
])
def test_router_client_non_http_or_malformed_base_url_refused(bad):
    with pytest.raises(VibeError, match="base_url"):
        RouterClient(bad)


def test_router_client_http_and_https_base_url_accepted():
    assert RouterClient("http://127.0.0.1:8787/").base_url == "http://127.0.0.1:8787"
    assert RouterClient("https://router.test").base_url == "https://router.test"


def test_router_client_huge_int_timeout_and_max_tokens_are_vibe_errors():
    # 10**5000 in an f-string repr hits the int-to-string digit limit and
    # used to escape as a raw ValueError; max_tokens was unbounded (#314 cap).
    with pytest.raises(VibeError, match="timeout"):
        RouterClient(timeout=10 ** 5000)
    with pytest.raises(VibeError, match="max_tokens"):
        RouterClient(max_tokens=10 ** 5000)
    with pytest.raises(VibeError, match="max_tokens"):
        RouterClient(max_tokens=1_000_001)
    assert RouterClient(timeout=3600).timeout == 3600.0
    assert RouterClient(max_tokens=1_000_000).max_tokens == 1_000_000


@pytest.mark.parametrize("forged", [
    "evil\x1b[31mRED", "evil model", "x" * 500,
])
def test_router_client_forged_model_header_falls_back(serve, forged):
    server = serve({"/v1/chat/completions": (
        200, {"X-Megacook-Model": forged}, _chat_body("ok"))})
    text, used = RouterClient(server.base_url, timeout=5).complete(
        "spec", "p/m", [], "t")
    assert (text, used) == ("ok", "p/m")


def test_router_client_timeout_is_total_deadline_not_per_read():
    import time as _time
    body = _chat_body("ok")

    class Drip(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                for i in range(30):  # 1 byte / 0.1s: never trips a 1s per-read timeout
                    self.wfile.write(body[i:i + 1])
                    self.wfile.flush()
                    _time.sleep(0.1)
                self.wfile.write(body[30:])
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Drip)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        start = _time.monotonic()
        with pytest.raises(VibeError, match="unreachable|timed out|deadline"):
            RouterClient(f"http://127.0.0.1:{server.server_address[1]}",
                         timeout=1).complete("spec", "p/m", [], "t")
        assert _time.monotonic() - start < 2.5  # unfixed drip completes in ~3s+
    finally:
        server.shutdown()
        server.server_close()
