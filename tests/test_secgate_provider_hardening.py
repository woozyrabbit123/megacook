"""Issue #280: secgate must fail closed on hostile provider transport/replies.

Offline only: loopback fake servers and monkeypatched ``post_json``; no real
provider calls and no real keys.
"""
import json
import socket
import threading
import time

import pytest

from megacook import secgate


class _Server:
    """One-shot-per-connection loopback HTTP server recording raw requests."""

    def __init__(self, responder):
        self.responder = responder
        self.requests = []
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.5)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.sock.close()
        self.thread.join(3)

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue  # idle stall is not fatal; only close/errors end serving
            except OSError:
                return
            with conn:
                conn.settimeout(5)
                data = b""
                try:
                    while b"\r\n\r\n" not in data:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        data += chunk
                    head, _, body = data.partition(b"\r\n\r\n")
                    length = 0
                    for line in head.split(b"\r\n")[1:]:
                        if line.lower().startswith(b"content-length:"):
                            length = int(line.split(b":", 1)[1])
                    while len(body) < length:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        body += chunk
                except OSError:
                    continue
                self.requests.append(head + b"\r\n\r\n" + body)
                try:
                    conn.sendall(self.responder(self.requests[-1]))
                except OSError:
                    pass

    def url(self, path="/v1/chat"):
        return f"http://127.0.0.1:{self.port}{path}"


def _http(status, body=b"{}", headers=()):
    if isinstance(body, str):
        body = body.encode()
    lines = [f"HTTP/1.1 {status}".encode(), b"Content-Type: application/json",
             f"Content-Length: {len(body)}".encode(), b"Connection: close"]
    lines += [h.encode() for h in headers]
    return b"\r\n".join(lines) + b"\r\n\r\n" + body


# --- transport: bounded read, redirects, proxy, URL/timeout validation ---

def test_server_survives_idle_stall_before_first_request():
    """Regression: accept() timeout must not kill the serving thread.

    A >0.5s stall between server start and the first connection (loaded CI,
    two-server tests idling the first server) previously made _serve()
    return on socket.timeout, so requests were never recorded and
    "never hit" assertions could pass vacuously.
    """
    with _Server(lambda req: _http("200 OK", b'{"echo": true}')) as srv:
        time.sleep(1.2)  # >2x the 0.5s accept timeout
        assert srv.thread.is_alive()
        assert secgate.post_json(srv.url(), "k123", {}, timeout=5) == {"echo": True}
        assert len(srv.requests) == 1


def test_oversized_provider_body_is_rejected():
    big = b'{"x":"' + b"a" * (2 * 1024 * 1024) + b'"}'
    with _Server(lambda req: _http("200 OK", big)) as srv:
        with pytest.raises(ValueError, match="too large"):
            secgate.post_json(srv.url(), "k123", {"messages": []}, timeout=5)


def test_redirect_same_host_never_followed_with_key():
    def responder(req):
        if req.startswith(b"POST /start"):
            return _http("302 Found", b"{}", ["Location: /target"])
        return _http("200 OK", b'{"echo": true}')

    with _Server(responder) as srv:
        with pytest.raises(Exception):
            secgate.post_json(srv.url("/start"), "secret-key", {}, timeout=5)
        assert len(srv.requests) == 1  # target never hit, key never re-sent


def test_redirect_cross_host_never_reaches_target():
    with _Server(lambda req: _http("200 OK", b'{"echo": true}')) as target:
        def responder(req):
            return _http("307 Temporary Redirect", b"{}",
                         [f"Location: {target.url('/steal')}"])

        with _Server(responder) as srv:
            with pytest.raises(Exception):
                secgate.post_json(srv.url("/start"), "secret-key", {}, timeout=5)
        assert target.requests == []


def test_proxy_env_is_ignored_so_key_cannot_route_via_proxy(monkeypatch):
    with _Server(lambda req: _http("200 OK", b'{"via": "proxy"}')) as proxy, \
            _Server(lambda req: _http("200 OK", b'{"echo": true}')) as srv:
        for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                     "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        assert secgate.post_json(srv.url(), "k123", {}, timeout=5) == {"echo": True}
        assert proxy.requests == []
        assert b"Authorization: Bearer k123" in srv.requests[0]


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), "5", True, None])
def test_invalid_timeout_rejected_before_network(timeout):
    with pytest.raises(ValueError, match="timeout"):
        secgate.post_json("https://api.groq.com/v1/chat", "k", {}, timeout=timeout)


@pytest.mark.parametrize("url", [
    "ftp://api.groq.com/v1/chat",
    "http://api.groq.com/v1/chat",               # plaintext off loopback
    "https://user:pass@api.groq.com/v1/chat",    # embedded credentials
    "https:///v1/chat",                          # no host
    "not a url",
    "",
])
def test_invalid_provider_url_rejected(url):
    with pytest.raises(ValueError):
        secgate.post_json(url, "k", {}, timeout=5)


@pytest.mark.parametrize("key", ["", "  ", "k\r\nInjected: 1", "k\n", 123, None])
def test_invalid_api_key_rejected(key):
    with pytest.raises(ValueError):
        secgate.post_json("https://api.groq.com/v1/chat", key, {}, timeout=5)


def test_non_utf8_and_duplicate_key_provider_bodies_rejected():
    bodies = [b'{"x": "\xff\xfe"}', b'{"a": 1, "a": 2}', b'{"a": NaN}', b'[1, 2]']
    for body in bodies:
        with _Server(lambda req, b=body: _http("200 OK", b)) as srv:
            with pytest.raises(ValueError):
                secgate.post_json(srv.url(), "k", {}, timeout=5)


def test_cloudflare_account_id_cannot_reshape_url(monkeypatch):
    calls = []
    monkeypatch.setattr(secgate, "post_json",
                        lambda *a, **k: calls.append(a) or {})
    for acct in ("../other", "a/b", "a?x=1", "a#frag", "a b", "a%2fb", ""):
        env = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": acct}
        out = secgate.check("merge", "clean", env=env)
        assert out["verdict"] == "block", acct
    assert calls == []


# --- verdict parsing: strict JSON, sanitised text ---

@pytest.mark.parametrize("text", [
    '{"verdict":"block","verdict":"pass","reason":"ok","findings":[]}',
    '{"verdict":"pass","reason":"ok","reason":"fine","findings":[]}',
    '{"verdict":"warn","reason":"ok","findings":'
    '[{"severity":"low","severity":"high","issue":"x"}]}',
    '{"verdict":"pass","reason":"ok","findings":[]} '
    '{"verdict":"block","reason":"no","findings":[]}',
    '{"verdict":"pass","reason":NaN,"findings":[]}',
    '{"verdict":"pass","reason":"ok","findings":[],}',
])
def test_duplicate_key_and_two_object_verdicts_rejected(text):
    with pytest.raises(ValueError):
        secgate.parse_verdict(text)


def test_ansi_osc_surrogate_and_bidi_text_sanitised_at_parse():
    reason = "ok\x1b[31m red\x1b[0m \x1b]8;;http://evil\x07link\x1b]8;;\x07 \ud800\udfff end\u202e"
    issue = "bad\x00\x07 thing\r\nnext\tline \x9b31m"
    out = secgate.parse_verdict(json.dumps(
        {"verdict": "warn", "reason": reason,
         "findings": [{"severity": "low", "issue": issue}]},
        ensure_ascii=False))
    for value in (out["reason"], out["findings"][0]["issue"]):
        assert "\x1b" not in value and "\x07" not in value and "\x00" not in value
        assert "\u202e" not in value and "\x9b" not in value
        value.encode("utf-8")  # no lone surrogates survive
    assert "red" in out["reason"] and "link" in out["reason"]
    assert "next" in out["findings"][0]["issue"]


def test_reason_that_is_only_escapes_is_rejected():
    with pytest.raises(ValueError):
        secgate.parse_verdict(json.dumps(
            {"verdict": "pass", "reason": "\x1b[31m\x1b[0m\ud800", "findings": []},
            ensure_ascii=False))


def test_run_cli_prints_sanitised_text_and_keeps_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(secgate, "check", lambda kind, text: {
        "verdict": "warn", "reason": "careful\x1b[31m\ud800 now", "model": "m\x1b[0m",
        "findings": [{"severity": "low", "issue": "thing\x1b]0;title\x07here"}]})
    assert secgate.run_cli("merge\ud800\x1b[31m", "x") == 10
    out = capsys.readouterr().out
    assert "\x1b" not in out
    out.encode("utf-8")
    assert "SECGATE WARN" in out and "careful" in out


# --- response shape + check() input validation: block, never raise ---

@pytest.mark.parametrize("data", [
    {},
    {"choices": "nope"},
    {"choices": []},
    {"choices": ["nope"]},
    {"choices": [{"message": "nope"}]},
    {"choices": [{"message": {"content": 123}}]},
    {"choices": [{"message": {"content": ["x"]}}]},
    {"choices": [{"message": {}}]},
    [],
    "nope",
    None,
])
def test_malformed_provider_shape_blocks_without_raising(monkeypatch, data):
    monkeypatch.setattr(secgate, "post_json", lambda *a, **k: data)
    out = secgate.check("merge", "clean", env={"GROQ_API_KEY": "g"})
    assert out["verdict"] == "block"


@pytest.mark.parametrize("kind,text", [
    (None, "x"), (123, "x"), ("", "x"), ("merge", None),
    ("merge", 123), ("merge", b"bytes"), ("merge", ["x"]),
])
def test_non_string_check_input_blocks_without_raising(kind, text):
    out = secgate.check(kind, text, env={"GROQ_API_KEY": "g"})
    assert out["verdict"] == "block"


def test_non_dict_env_and_non_string_env_values_block():
    assert secgate.check("merge", "x", env=["GROQ_API_KEY"])["verdict"] == "block"
    assert secgate.attempts({"GROQ_API_KEY": 123}) == []
    assert secgate.get_env("GROQ_API_KEY", {"GROQ_API_KEY": 123}) == ""


def test_oversized_route_error_still_blocks_via_check(monkeypatch):
    def boom(*a, **k):
        raise ValueError("provider response too large")

    monkeypatch.setattr(secgate, "post_json", boom)
    out = secgate.check("merge", "clean", env={"GROQ_API_KEY": "g"})
    assert out["verdict"] == "block"
    assert "too large" in out["reason"]


def test_deeply_nested_json_rejected_not_recursion_crash():
    deep = '{"verdict":"pass","reason":"ok","findings":[],"x":' + "[" * 5000 + "]" * 5000 + "}"
    with pytest.raises(ValueError):
        secgate.parse_verdict(deep)
    body = (b'{"x":' + b"[" * 5000 + b"]" * 5000 + b"}")
    with _Server(lambda req: _http("200 OK", body)) as srv:
        with pytest.raises(ValueError):
            secgate.post_json(srv.url(), "k", {}, timeout=5)


@pytest.mark.parametrize("url", [
    "https://api.groq.com/v1/chat\r\nInjected: 1",
    "https://api.groq.com/v1/chat path",
    "https://api.groq.com/\x1b[31m",
])
def test_control_characters_in_url_rejected(url):
    with pytest.raises(ValueError):
        secgate.post_json(url, "k", {}, timeout=5)


def test_cloudflare_model_cannot_reshape_url(monkeypatch):
    calls = []
    monkeypatch.setattr(secgate, "post_json", lambda *a, **k: calls.append(a) or {})
    env = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "acct"}
    with pytest.raises(ValueError):
        secgate._message("cloudflare", "../../other", [], env)
    assert calls == []
