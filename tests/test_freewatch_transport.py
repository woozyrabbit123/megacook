"""Transport hardening for `megacook.freewatch.fetch_source` (#328).

Catalogue fetches for nvidia/gemini carry a real API key.  They must never
follow a redirect (urllib copies Authorization/x-goog-api-key headers to the
redirect target), never honour ambient proxy env vars, and a deeply nested
catalogue body must fail that source closed instead of crashing the run.
All servers here are loopback fakes with dummy keys; no external network.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import freewatch


class _Server:
    """Loopback HTTP server recording (path, headers) for every GET."""

    def __init__(self, responder):
        self.hits = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                outer.hits.append((self.path, dict(self.headers)))
                status, headers, body = responder(self.path)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/models"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture
def catalogue_url(monkeypatch):
    def point_at(source, url):
        monkeypatch.setitem(freewatch.SOURCES, source,
                            {**freewatch.SOURCES[source], "url": url})
    return point_at


@pytest.mark.parametrize("source,env,key_header", [
    ("nvidia", {"NVIDIA_API_KEY": "DUMMY-NVIDIA-KEY"}, "Authorization"),
    ("gemini", {"GEMINI_API_KEY": "DUMMY-GEMINI-KEY"}, "X-goog-api-key"),
])
@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirect_is_refused_and_key_never_reaches_target(
        catalogue_url, source, env, key_header, status):
    target = _Server(lambda path: (200, {}, b'{"data": []}'))
    origin = _Server(lambda path: (status, {"Location": target.url}, b""))
    try:
        catalogue_url(source, origin.url)
        with pytest.raises(freewatch.WatchError) as exc:
            freewatch.fetch_source(source, env=env, timeout=5)
        assert target.hits == [], "redirect target must never be contacted"
        assert "DUMMY" not in str(exc.value)
        # The key did go to the configured origin, and only there.
        sent = {k.lower(): v for k, v in origin.hits[0][1].items()}
        assert origin.hits and sent.get(key_header.lower())
    finally:
        origin.close()
        target.close()


def test_proxy_env_is_ignored(catalogue_url, monkeypatch):
    proxy = _Server(lambda path: (200, {}, b'{"data": ["via-proxy"]}'))
    origin = _Server(lambda path: (200, {}, b'{"data": ["direct"]}'))
    try:
        for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                    "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(var, proxy.url.rsplit("/models", 1)[0])
        for var in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(var, raising=False)
        catalogue_url("nvidia", origin.url)
        body = freewatch.fetch_source(
            "nvidia", env={"NVIDIA_API_KEY": "DUMMY-NVIDIA-KEY"}, timeout=5)
        assert body == {"data": ["direct"]}
        assert proxy.hits == [], "ambient proxy must never see the key-bearing fetch"
    finally:
        origin.close()
        proxy.close()


def test_deeply_nested_catalogue_fails_source_not_run(catalogue_url):
    body = b"[" * 10000 + b"]" * 10000
    assert len(body) < freewatch.MAX_CATALOGUE_BYTES
    origin = _Server(lambda path: (200, {}, body))
    try:
        catalogue_url("openrouter", origin.url)
        with pytest.raises(freewatch.WatchError, match="not JSON"):
            freewatch.fetch_source("openrouter", env={}, timeout=5)
    finally:
        origin.close()


def test_well_behaved_catalogue_still_parses(catalogue_url):
    payload = {"data": [{"id": "x/y:free"}]}
    origin = _Server(lambda path: (200, {}, json.dumps(payload).encode()))
    try:
        catalogue_url("nvidia", origin.url)
        assert freewatch.fetch_source(
            "nvidia", env={"NVIDIA_API_KEY": "DUMMY"}, timeout=5) == payload
    finally:
        origin.close()


def test_catalogue_depth_cap_rejects_modest_deep_nesting(catalogue_url):
    body = b"[" * (100) + b"]" * (100)
    origin = _Server(lambda path: (200, {}, body))
    try:
        catalogue_url("openrouter", origin.url)
        with pytest.raises(freewatch.WatchError, match="not JSON"):
            freewatch.fetch_source("openrouter", env={}, timeout=5)
    finally:
        origin.close()


@pytest.mark.parametrize("encoding", ["utf-16", "utf-32"])
def test_utf16_32_catalogue_cannot_bypass_depth_cap(catalogue_url, encoding):
    # U+0122 contains byte 0x22 in UTF-16LE: scanned as UTF-8/replace it
    # flipped the depth scanner into in-string state, hiding 200-deep
    # nesting from the cap while json.loads(bytes) auto-detected the
    # encoding and parsed it (Python 3.14 has no RecursionError backstop).
    body = ('{"x":"\u0122","y":' + "[" * 200 + "]" * 200 + "}").encode(encoding)
    origin = _Server(lambda path: (200, {}, body))
    try:
        catalogue_url("openrouter", origin.url)
        with pytest.raises(freewatch.WatchError, match="not JSON"):
            freewatch.fetch_source("openrouter", env={}, timeout=5)
    finally:
        origin.close()


def test_non_utf8_catalogue_fails_closed(catalogue_url):
    origin = _Server(lambda path: (200, {}, b'{"data": ["\xff"]}'))
    try:
        catalogue_url("openrouter", origin.url)
        with pytest.raises(freewatch.WatchError, match="not JSON"):
            freewatch.fetch_source("openrouter", env={}, timeout=5)
    finally:
        origin.close()


def test_depth_cap_boundary_and_brackets_in_strings(catalogue_url):
    ok = b'{"x":"[[[[{{{{", "y":' + b"[" * 62 + b"]" * 62 + b"}"
    origin = _Server(lambda path: (200, {}, ok))
    try:
        catalogue_url("openrouter", origin.url)
        assert "y" in freewatch.fetch_source("openrouter", env={}, timeout=5)
    finally:
        origin.close()
    deep = b"[" * 65 + b"]" * 65
    origin = _Server(lambda path: (200, {}, deep))
    try:
        catalogue_url("openrouter", origin.url)
        with pytest.raises(freewatch.WatchError, match="not JSON"):
            freewatch.fetch_source("openrouter", env={}, timeout=5)
    finally:
        origin.close()
