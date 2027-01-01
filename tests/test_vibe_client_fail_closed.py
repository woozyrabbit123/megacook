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
