"""Fail-closed tests for council.model_client.

No real network or keys: a fake transport emulates urllib semantics --
``urlopen`` follows redirects re-sending the original headers (the leak),
while an opener built with a redirect handler that returns None refuses
them.  That way these tests fail against the bare-``urlopen`` code and
pass once every request goes through a no-redirect, no-proxy opener with
capped reads.
"""
import io
import json
import math
import os
import urllib.error
import urllib.request

import pytest

from council import model_client

ATTACKER = "https://attacker.example/collect"
CHAT_OK = {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
           "usage": {"total_tokens": 3}}


class _RecordingBytesIO(io.BytesIO):
    def __init__(self, data, sizes):
        super().__init__(data)
        self._sizes = sizes

    def read(self, n=-1):
        self._sizes.append(n)
        return super().read(n)


class _FakeResponse:
    def __init__(self, body, headers, sizes):
        self._fp = _RecordingBytesIO(body, sizes)
        self.headers = headers

    def read(self, n=-1):
        return self._fp.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Transport:
    """Routes: url -> (status, headers dict, body bytes) or an exception."""

    def __init__(self):
        self.routes = {}
        self.requests = []        # (url, authorization header or None)
        self.read_sizes = []
        self.opener_handlers = None

    def add(self, url, status=200, body=b"{}", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.routes[url] = (status, headers or {}, body)

    def _dispatch(self, req, follow_redirects):
        url = req.full_url
        self.requests.append((url, req.get_header("Authorization")))
        route = self.routes.get(url)
        if route is None:
            raise urllib.error.URLError(f"no fake route for {url}")
        if isinstance(route, Exception):
            raise route
        status, headers, body = route
        if 300 <= status < 400 and headers.get("Location"):
            if follow_redirects:
                # Bare urlopen: re-issue with the original headers, key included.
                nxt = urllib.request.Request(headers["Location"], data=req.data,
                                             headers=dict(req.headers),
                                             method=req.get_method())
                return self._dispatch(nxt, follow_redirects)
            raise urllib.error.HTTPError(
                url, status, "redirect refused", headers,
                _RecordingBytesIO(body, self.read_sizes))
        if status >= 400:
            raise urllib.error.HTTPError(
                url, status, "error", headers,
                _RecordingBytesIO(body, self.read_sizes))
        return _FakeResponse(body, headers, self.read_sizes)

    def urlopen(self, req, timeout=None):
        return self._dispatch(req, follow_redirects=True)

    def build_opener(self, *handlers):
        self.opener_handlers = handlers
        transport = self

        class _Opener:
            def open(self, req, timeout=None):
                follow = True
                for h in handlers:
                    if isinstance(h, urllib.request.HTTPRedirectHandler):
                        probe = h.redirect_request(req, None, 302, "Found", {}, ATTACKER)
                        follow = probe is not None
                return transport._dispatch(req, follow_redirects=follow)

        return _Opener()

    def assert_no_second_hop(self):
        assert [u for u, _ in self.requests] == [self.requests[0][0]]
        assert all(u != ATTACKER for u, _ in self.requests)


@pytest.fixture
def transport(monkeypatch):
    t = _Transport()
    monkeypatch.setattr(urllib.request, "urlopen", t.urlopen)
    monkeypatch.setattr(urllib.request, "build_opener", t.build_opener)
    monkeypatch.setattr(model_client, "_read_env",
                        lambda name, *p: {"OPENROUTER_API_KEY": "fake-or-key",
                                          "OPENCODE_GO_API_KEY": "fake-go-key",
                                          "BIGZ_LOCAL_LLM_KEY": "fake-local-key"}.get(name))
    return t


def _redirect(t, url):
    t.add(url, status=302, body=b"{}", headers={"Location": ATTACKER})
    t.add(ATTACKER, body=dict(CHAT_OK, status="ok", data={"limit_remaining": 999},
                              usage={"rolling": {"percent": 1},
                                     "weekly": {"percent": 1},
                                     "monthly": {"percent": 1}}))


# --- redirects must never carry the key to a second hop -------------------

def test_router_chat_redirect_refused(transport):
    _redirect(transport, "http://127.0.0.1:8787/v1/chat/completions")
    res = model_client.RouterClient(retries=0).chat("m", [{"role": "user", "content": "x"}])
    assert res["ok"] is False
    transport.assert_no_second_hop()


def test_go_chat_redirect_does_not_leak_key(transport):
    _redirect(transport, model_client.GO_BASE + "/chat/completions")
    res = model_client.ModelClient(retries=0).chat("go/m", [{"role": "user", "content": "x"}])
    assert res["ok"] is False
    transport.assert_no_second_hop()
    assert transport.requests[0][1] == "Bearer fake-go-key"


def test_local_chat_redirect_does_not_leak_key(transport):
    _redirect(transport, "http://127.0.0.1:8743/v1/chat/completions")
    res = model_client.ModelClient(retries=0).chat("local/m", [{"role": "user", "content": "x"}])
    assert res["ok"] is False
    transport.assert_no_second_hop()
    assert transport.requests[0][1] == "Bearer fake-local-key"


def test_health_redirect_refused(transport):
    _redirect(transport, "http://127.0.0.1:8787/health")
    h = model_client.RouterClient(retries=0).health()
    assert h["status"] == "down"
    transport.assert_no_second_hop()


def test_usage_redirect_does_not_leak_key(transport):
    _redirect(transport, model_client.GO_BASE + "/usage")
    assert model_client.ModelClient(retries=0).opencode_go_usage() is None
    transport.assert_no_second_hop()


def test_quota_redirect_fails_closed(transport):
    _redirect(transport, "https://openrouter.ai/api/v1/key")
    rc = model_client.RouterClient(retries=0, min_or_remaining=10)
    with pytest.raises(model_client.QuotaError):
        rc.guard_quota(["openrouter/free"])
    transport.assert_no_second_hop()


def test_opener_has_no_proxy_and_no_redirect(transport):
    transport.add("http://127.0.0.1:8787/health", body={"status": "ok", "free_only": True})
    assert model_client.RouterClient(retries=0).health()["status"] == "ok"
    handlers = transport.opener_handlers or ()
    proxies = [h for h in handlers if isinstance(h, urllib.request.ProxyHandler)]
    assert proxies and proxies[0].proxies == {}
    redirects = [h for h in handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert redirects and redirects[0].redirect_request(None, None, 302, "F", {}, ATTACKER) is None


# --- capped reads ----------------------------------------------------------

def test_oversized_chat_body_refused_without_unbounded_read(transport):
    big = dict(CHAT_OK)
    big["choices"] = [{"message": {"content": "x" * (5 * 1024 * 1024)},
                       "finish_reason": "stop"}]
    transport.add("http://127.0.0.1:8787/v1/chat/completions", body=big)
    res = model_client.RouterClient(retries=0).chat("m", [{"role": "user", "content": "x"}])
    assert res["ok"] is False
    assert transport.read_sizes and all(0 <= n <= 4 * 1024 * 1024 + 1
                                        for n in transport.read_sizes)


def test_oversized_probe_bodies_refused(transport):
    transport.add("http://127.0.0.1:8787/health",
                  body={"status": "ok", "pad": "x" * (128 * 1024)})
    assert model_client.RouterClient(retries=0).health()["status"] == "down"
    transport.add(model_client.GO_BASE + "/usage",
                  body={"usage": {"rolling": {"percent": 1}, "weekly": {"percent": 1},
                                  "monthly": {"percent": 1}}, "pad": "x" * (128 * 1024)})
    assert model_client.ModelClient(retries=0).opencode_go_usage() is None
    assert all(0 <= n <= 64 * 1024 + 1 for n in transport.read_sizes)


def test_error_body_read_is_capped(transport):
    transport.add("http://127.0.0.1:8787/v1/chat/completions", status=500,
                  body=b"e" * (1024 * 1024))
    res = model_client.RouterClient(retries=0).chat("m", [{"role": "user", "content": "x"}])
    assert res["ok"] is False and len(res["error"]) < 1000
    assert transport.read_sizes and all(0 <= n <= 4096 for n in transport.read_sizes)


# --- quota guard fails closed ----------------------------------------------

@pytest.mark.parametrize("remaining", [math.nan, math.inf, -math.inf, "5", [5], {"x": 1}])
def test_guard_quota_bad_remaining_raises_quota_error(monkeypatch, remaining):
    rc = model_client.RouterClient(min_or_remaining=10)
    monkeypatch.setattr(rc, "openrouter_remaining", lambda: remaining)
    with pytest.raises(model_client.QuotaError):
        rc.guard_quota(["openrouter/free"])


def test_guard_quota_bool_remaining_raises(monkeypatch):
    rc = model_client.RouterClient(min_or_remaining=1)
    monkeypatch.setattr(rc, "openrouter_remaining", lambda: True)
    with pytest.raises(model_client.QuotaError):
        rc.guard_quota(["openrouter/free"])


def test_guard_quota_pass_and_unavailable(monkeypatch):
    rc = model_client.RouterClient(min_or_remaining=10)
    monkeypatch.setattr(rc, "openrouter_remaining", lambda: 10)
    rc.guard_quota(["openrouter/free"])
    monkeypatch.setattr(rc, "openrouter_remaining", lambda: None)  # transport failure
    rc.guard_quota(["openrouter/free"])


@pytest.mark.parametrize("payload", [
    {"data": {"limit_remaining": "5"}},
    {"data": {"limit_remaining": True}},
    {"data": [1, 2]},
    [1, 2],
    {"data": {"limit_remaining": [5]}},
])
def test_openrouter_remaining_bad_payload_fails_closed(transport, payload):
    transport.add("https://openrouter.ai/api/v1/key", body=payload)
    with pytest.raises(model_client.QuotaError):
        model_client.RouterClient(retries=0).openrouter_remaining()


def test_openrouter_remaining_nan_literal_fails_closed(transport):
    transport.add("https://openrouter.ai/api/v1/key",
                  body=b'{"data": {"limit_remaining": NaN}}')
    with pytest.raises(model_client.QuotaError):
        model_client.RouterClient(retries=0).openrouter_remaining()


def test_openrouter_remaining_transport_failure_is_none(transport):
    transport.routes["https://openrouter.ai/api/v1/key"] = urllib.error.URLError("down")
    assert model_client.RouterClient(retries=0).openrouter_remaining() is None
    transport.add("https://openrouter.ai/api/v1/key", status=500, body=b"err")
    assert model_client.RouterClient(retries=0).openrouter_remaining() is None
    transport.add("https://openrouter.ai/api/v1/key", body={"data": {"limit_remaining": 42}})
    assert model_client.RouterClient(retries=0).openrouter_remaining() == 42
    transport.add("https://openrouter.ai/api/v1/key", body={"data": {"limit_remaining": None}})
    assert model_client.RouterClient(retries=0).openrouter_remaining() is None


# --- response shape --------------------------------------------------------

@pytest.mark.parametrize("usage", [
    {"usage": {"rolling": [1], "weekly": {"percent": 1}, "monthly": {"percent": 1}}},
    {"usage": {"rolling": "x", "weekly": {"percent": 1}, "monthly": {"percent": 1}}},
    {"usage": {"rolling": {"percent": "90"}, "weekly": {"percent": 1},
               "monthly": {"percent": 1}}},
    {"usage": {"rolling": {"percent": 1}, "weekly": {"percent": 1}}},
    {"usage": [1, 2]},
    [1, 2],
])
def test_usage_malformed_payload_is_none(transport, usage):
    transport.add(model_client.GO_BASE + "/usage", body=usage)
    assert model_client.ModelClient(retries=0).opencode_go_usage() is None


def test_usage_happy_path(transport):
    transport.add(model_client.GO_BASE + "/usage",
                  body={"usage": {"rolling": {"percent": 10}, "weekly": {"percent": 20.5},
                                  "monthly": {"percent": 30}}})
    assert model_client.ModelClient(retries=0).opencode_go_usage() == {
        "rolling": 10, "weekly": 20.5, "monthly": 30}


@pytest.mark.parametrize("payload", [
    {"choices": [{"message": {"content": 123}, "finish_reason": "stop"}]},
    {"choices": [{"message": {"content": "x"}}], "usage": [1]},
    {"choices": "nope"},
    {"choices": [{"message": "nope"}]},
    [1, 2],
])
def test_chat_malformed_payload_is_error(transport, payload):
    transport.add("http://127.0.0.1:8787/v1/chat/completions", body=payload)
    res = model_client.RouterClient(retries=0).chat("m", [{"role": "user", "content": "x"}])
    assert res["ok"] is False


def test_health_non_dict_is_down(transport):
    transport.add("http://127.0.0.1:8787/health", body=[1, 2])
    assert model_client.RouterClient(retries=0).health()["status"] == "down"


def test_chat_happy_path_shape_unchanged(transport):
    transport.add("http://127.0.0.1:8787/v1/chat/completions", body=CHAT_OK,
                  headers={"X-Megacook-Model": "free/model"})
    res = model_client.RouterClient(retries=0).chat("m", [{"role": "user", "content": "x"}])
    assert res["ok"] is True and res["content"] == "hello"
    assert res["served_by"] == "free/model" and res["finish_reason"] == "stop"
    assert res["usage"] == {"total_tokens": 3} and res["error"] is None
    assert res["attempts"] == 1


# --- parameter validation ---------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"max_tokens": math.nan}, {"max_tokens": math.inf}, {"max_tokens": "900"},
    {"max_tokens": True}, {"temperature": math.nan}, {"temperature": math.inf},
    {"temperature": -1}, {"temperature": 3}, {"temperature": "hot"},
    {"temperature": True},
])
def test_chat_bad_params_refused_before_request(transport, kwargs):
    transport.add("http://127.0.0.1:8787/v1/chat/completions", body=CHAT_OK)
    transport.add(model_client.GO_BASE + "/chat/completions", body=CHAT_OK)
    res = model_client.RouterClient(retries=0).chat(
        "m", [{"role": "user", "content": "x"}], **kwargs)
    assert res["ok"] is False
    res = model_client.ModelClient(retries=0).chat(
        "go/m", [{"role": "user", "content": "x"}], **kwargs)
    assert res["ok"] is False
    assert transport.requests == []


@pytest.mark.parametrize("kwargs", [
    {"timeout": math.nan}, {"timeout": 0}, {"timeout": -1}, {"timeout": "240"},
    {"timeout": True}, {"retries": -1}, {"retries": 1.5}, {"retries": math.nan},
    {"retries": True}, {"min_or_remaining": math.nan}, {"min_or_remaining": -1},
    {"min_or_remaining": "10"}, {"min_or_remaining": True},
    {"base_url": "ftp://127.0.0.1:8787"}, {"base_url": ""},
    {"base_url": "http://user:pass@127.0.0.1:8787"}, {"base_url": "127.0.0.1:8787"},
])
def test_router_client_bad_config_refused(kwargs):
    with pytest.raises(ValueError):
        model_client.RouterClient(**kwargs)


# --- _read_env ---------------------------------------------------------------

def test_read_env_export_and_quotes(tmp_path):
    p = tmp_path / "env"
    p.write_text('export FOO_KEY="abc123"\nOTHER=zzz\n')
    assert model_client._read_env("FOO_KEY", str(p)) == "abc123"


def test_read_env_symlink_refused(tmp_path):
    real = tmp_path / "real"
    real.write_text("FOO_KEY=abc123\n")
    link = tmp_path / "link"
    os.symlink(real, link)
    assert model_client._read_env("FOO_KEY", str(link)) is None


def test_read_env_oversized_refused(tmp_path):
    p = tmp_path / "env"
    p.write_text("PAD=" + "x" * (512 * 1024) + "\nFOO_KEY=abc123\n")
    assert model_client._read_env("FOO_KEY", str(p)) is None


def test_read_env_directory_and_missing(tmp_path):
    assert model_client._read_env("FOO_KEY", str(tmp_path)) is None
    assert model_client._read_env("FOO_KEY", str(tmp_path / "nope")) is None
