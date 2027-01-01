"""CDP HTTP discovery must stay on loopback: no redirects, no proxy env,
no non-HTTP schemes (loopback_only is a hard limit, not just a hostname check)."""
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.consult.errors import TransportError
from megacook.consult.ws import CDP, loopback_only


class _Server:
    def __init__(self, handler):
        self.hits = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def _go(self):
                outer.hits.append((self.command, self.path))
                handler(self)

            do_GET = _go
            do_PUT = _go

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


def _json(body):
    def h(req):
        b = body.encode()
        req.send_response(200)
        req.send_header("Content-Length", str(len(b)))
        req.end_headers()
        req.wfile.write(b)
    return h


@pytest.mark.parametrize("code", [301, 302, 307, 308])
def test_cdp_redirect_refused_target_never_contacted(code):
    target = _Server(_json('{"Browser":"FORGED"}'))
    def redir(req):
        req.send_response(code)
        req.send_header("Location", target.base + "/json/version")
        req.send_header("Content-Length", "0")
        req.end_headers()
    src = _Server(redir)
    try:
        with pytest.raises(TransportError):
            CDP(src.base, timeout=5).version()
        assert target.hits == []
    finally:
        src.close(); target.close()


def test_cdp_proxy_env_ignored(monkeypatch):
    proxy = _Server(_json('{"Browser":"FORGED-VIA-PROXY"}'))
    real = _Server(_json('{"Browser":"Chrome/real"}'))
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("http_proxy", proxy.base)
    monkeypatch.setenv("HTTP_PROXY", proxy.base)
    # urllib caches a global opener (with the proxy env at first use);
    # reset it so this test fails on unfixed code regardless of test order.
    monkeypatch.setattr(urllib.request, "_opener", None)
    try:
        assert CDP(real.base, timeout=5).version() == {"Browser": "Chrome/real"}
        assert proxy.hits == []
    finally:
        proxy.close(); real.close()


@pytest.mark.parametrize("url", [
    "file://127.0.0.1/etc/passwd",
    "file://localhost/etc/passwd",
    "ftp://127.0.0.1/x",
    "gopher://localhost/x",
    "data://127.0.0.1,x",
    "http://user:pass@127.0.0.1:9222",
    "ws://user@127.0.0.1:9222/x",
    "http://127.0.0.1:notaport",
    "http://127.0.0.1:99999",
    "//127.0.0.1:9222",
    "127.0.0.1:9222",
    "http://[::1",                      # malformed IPv6: TransportError, not ValueError
    "http://127.0.0.1\u2100:9222",     # NFKC-hostile netloc, same
])
def test_loopback_only_refuses_non_http_schemes_and_userinfo(url):
    with pytest.raises(TransportError):
        loopback_only(url)


def test_loopback_only_still_allows_http_and_ws():
    for url in ("http://127.0.0.1:9222", "https://localhost:9222",
                "ws://127.0.0.1:9222/devtools/page/1", "http://[::1]:9222"):
        assert loopback_only(url) == url


def test_cdp_file_scheme_base_refused_before_io(tmp_path):
    (tmp_path / "json").mkdir()
    (tmp_path / "json" / "version").write_text('{"Browser":"FROM-FILE"}')
    with pytest.raises(TransportError):
        CDP(f"file://127.0.0.1{tmp_path}", timeout=5)


def test_cdp_well_behaved_still_works():
    real = _Server(_json('{"Browser":"Chrome/real"}'))
    try:
        assert CDP(real.base, timeout=5).version() == {"Browser": "Chrome/real"}
    finally:
        real.close()
