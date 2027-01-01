"""Loopback router clients (vibe + batch) must stay loopback and bounded (#299).

No external network: fake openers record how they were built and how much
the client asked them to read; one real loopback server proves redirects
are refused end to end.
"""
import io
import json
import math
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import batch as batch_mod
from megacook.batch import BatchCallError, BatchError, RouterBatchClient
from megacook.vibe import client as client_mod
from megacook.vibe.client import RouterClient, VibeError

LOOPBACK = "http://127.0.0.1:8787"
OK_BODY = json.dumps(
    {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
).encode()


class _Resp:
    """Response double that records the read size it was asked for."""

    def __init__(self, raw, headers=None):
        self._raw = raw
        self.headers = headers or {}
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        return self._raw if size is None or size < 0 else self._raw[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Opener:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def open(self, req, timeout=None):
        self.calls.append((req, timeout))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _patch_vibe_opener(monkeypatch, result):
    """Patch build_opener; return (handlers_seen, opener)."""
    seen = {}
    opener = _Opener(result)

    def build(*handlers):
        seen["handlers"] = handlers
        return opener

    monkeypatch.setattr(client_mod.urllib.request, "build_opener", build)
    return seen, opener


# ---------------------------------------------------------------------------
# Vibe client: loopback only, no proxy, no redirect
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "https://example.com",
    "http://example.com:8787",
    "http://localhost:8787",
    "https://127.0.0.1:8787",
    "http://user:pass@127.0.0.1:8787",
    "http://127.0.0.1:8787/path",
    "http://127.0.0.1:8787/?q=1",
    "http://127.0.0.1:8787/#frag",
    "http://127.0.0.1",          # no port
    "http://127.0.0.1:99999",    # bad port
    "",
    None,
    8787,
])
def test_vibe_client_refuses_non_loopback_base_url(bad):
    with pytest.raises(VibeError):
        RouterClient(bad)


def test_vibe_client_accepts_literal_loopback():
    assert RouterClient(LOOPBACK).base_url == LOOPBACK
    assert RouterClient(LOOPBACK + "/").base_url == LOOPBACK
    assert RouterClient("http://[::1]:8787").base_url == "http://[::1]:8787"
    assert RouterClient().base_url == LOOPBACK


def test_vibe_complete_uses_no_proxy_no_redirect_opener(monkeypatch):
    seen, opener = _patch_vibe_opener(monkeypatch, _Resp(OK_BODY))
    text, used = RouterClient(LOOPBACK).complete("spec", "p/m", [], "t")
    assert (text, used) == ("ok", "p/m")
    handlers = seen["handlers"]
    proxies = [h for h in handlers if isinstance(h, urllib.request.ProxyHandler)]
    assert proxies and proxies[0].proxies == {}
    redirect = [h for h in handlers
                if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert redirect, "a redirect handler must be installed"
    # Returning None makes urllib raise HTTPError instead of following.
    assert redirect[0].redirect_request(
        opener.calls[0][0], io.BytesIO(b""), 302, "Found", {},
        "http://127.0.0.1:9/elsewhere") is None


def test_vibe_redirect_from_loopback_server_is_refused():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = RouterClient(f"http://127.0.0.1:{server.server_address[1]}")
        with pytest.raises(VibeError, match="router HTTP 302"):
            client.complete("spec", "p/m", [], "t")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Bounded response reads
# ---------------------------------------------------------------------------

def test_vibe_over_cap_reply_refused_with_capped_read(monkeypatch):
    cap = batch_mod.MAX_ROUTER_RESPONSE_BYTES
    resp = _Resp(b"x" * (cap + 100))
    _patch_vibe_opener(monkeypatch, resp)
    with pytest.raises(VibeError, match="too large"):
        RouterClient(LOOPBACK).complete("spec", "p/m", [], "t")
    assert resp.read_sizes == [cap + 1]


def test_vibe_reply_exactly_at_cap_is_parsed(monkeypatch):
    cap = batch_mod.MAX_ROUTER_RESPONSE_BYTES
    body = json.dumps({"choices": [{"message": {"content": "ok"},
                                     "finish_reason": "stop"}],
                       "pad": "x" * cap}).encode()
    # Trim padding so the body is exactly cap bytes.
    body = body[:cap - 2] + b'"}'
    assert len(body) == cap
    resp = _Resp(body)
    _patch_vibe_opener(monkeypatch, resp)
    text, _ = RouterClient(LOOPBACK).complete("spec", "p/m", [], "t")
    assert text == "ok"
    assert resp.read_sizes == [cap + 1]


def test_batch_over_cap_reply_refused_with_capped_read():
    cap = batch_mod.MAX_ROUTER_RESPONSE_BYTES
    resp = _Resp(b"x" * (cap + 100))
    client = RouterBatchClient(LOOPBACK)
    client._opener = _Opener(resp)
    with pytest.raises(BatchCallError) as exc:
        client("prompt", "t")
    assert exc.value.code == "reply_too_large"
    assert resp.read_sizes == [cap + 1]


def test_batch_over_cap_error_body_not_buffered_or_leaked():
    cap = batch_mod.MAX_ROUTER_RESPONSE_BYTES
    secret = "TOPSECRET"
    raw = json.dumps({"error": {"code": "free_lanes_exhausted",
                                 "message": secret},
                      "pad": "x" * (cap + 100)}).encode()
    err = urllib.error.HTTPError(LOOPBACK, 429, "Too Many", {},
                                 io.BytesIO(raw))
    read_sizes = []
    real_read = err.read

    def read(size=-1):
        read_sizes.append(size)
        return real_read(size)

    err.read = read
    client = RouterBatchClient(LOOPBACK)
    client._opener = _Opener(err)
    with pytest.raises(BatchCallError) as exc:
        client("prompt", "t")
    assert exc.value.status == 429
    assert secret not in str(exc.value)
    assert read_sizes == [cap + 1]


def test_batch_small_error_body_still_parsed():
    raw = json.dumps({"error": {"code": "kill_switch", "message": "x"}}).encode()
    err = urllib.error.HTTPError(LOOPBACK, 503, "Down", {}, io.BytesIO(raw))
    client = RouterBatchClient(LOOPBACK)
    client._opener = _Opener(err)
    with pytest.raises(BatchCallError) as exc:
        client("prompt", "t")
    assert exc.value.is_kill_switch


# ---------------------------------------------------------------------------
# Timeout / max_tokens validation, before any socket use
# ---------------------------------------------------------------------------

BAD_TIMEOUTS = [math.nan, math.inf, -math.inf, True, False, 0, -1, "60", None]


@pytest.mark.parametrize("bad", BAD_TIMEOUTS)
def test_vibe_timeout_validated(bad):
    with pytest.raises(VibeError, match="timeout"):
        RouterClient(LOOPBACK, timeout=bad)


@pytest.mark.parametrize("bad", BAD_TIMEOUTS)
def test_batch_timeout_validated(bad):
    with pytest.raises(BatchError, match="timeout"):
        RouterBatchClient(LOOPBACK, timeout=bad)


def test_timeouts_accepted_and_stored_as_float():
    assert RouterClient(LOOPBACK, timeout=12).timeout == 12.0
    assert RouterBatchClient(LOOPBACK, timeout=12).timeout == 12.0


@pytest.mark.parametrize("bad", [True, False, 0, -5, "321", 3.5, math.nan])
def test_vibe_max_tokens_validated(bad):
    with pytest.raises(VibeError, match="max_tokens"):
        RouterClient(LOOPBACK, max_tokens=bad)


def test_vibe_max_tokens_none_and_positive_ok():
    assert RouterClient(LOOPBACK).max_tokens is None
    assert RouterClient(LOOPBACK, max_tokens=321).max_tokens == 321
