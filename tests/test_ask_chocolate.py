"""`megacook ask` one-shot CLI: loopback router only, fakes only, no sends."""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import cli


class _FakeRouter:
    def __init__(self, spec):
        self.spec = spec
        self.seen = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.path, body, dict(self.headers)))
                status, headers, payload = outer.spec
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture
def router():
    fake = _FakeRouter((200, {"X-Megacook-Model": "prov/model:free"}, {
        "model": "prov/model:free",
        "choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 7},
    }))
    yield fake
    fake.close()


def test_ask_prints_answer_and_sends_one_user_message(router, capsys):
    assert cli.main(["ask", "--router-url", router.url, "hello", "world"]) == 0
    assert capsys.readouterr().out == "hi there\n"
    path, body, headers = router.seen[0]
    assert path == "/v1/chat/completions"
    assert body == {"model": "auto",
                    "messages": [{"role": "user", "content": "hello world"}]}
    lowered = {k.lower(): v for k, v in headers.items()}
    assert lowered.get("x-megacook-task") == "ask"
    assert lowered.get("x-megacook-task-id", "").startswith("ask-")


def test_ask_model_and_json(router, capsys):
    rc = cli.main(["ask", "--router-url", router.url,
                   "--model", "prov/model:free", "--json", "ping"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"answer": "hi there", "model": "prov/model:free",
                   "finish_reason": "stop", "usage": {"total_tokens": 7}}
    assert router.seen[0][1]["model"] == "prov/model:free"


def test_ask_reads_prompt_from_stdin(router, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("from stdin\n"))
    assert cli.main(["ask", "--router-url", router.url]) == 0
    assert capsys.readouterr().out == "hi there\n"
    assert router.seen[0][1]["messages"][0]["content"] == "from stdin"
    monkeypatch.setattr("sys.stdin", io.StringIO("dash stdin\n"))
    assert cli.main(["ask", "--router-url", router.url, "-"]) == 0
    capsys.readouterr()
    assert router.seen[1][1]["messages"][0]["content"] == "dash stdin"


def test_ask_empty_prompt_is_usage_error_and_makes_no_call(router, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("  \n"))
    assert cli.main(["ask", "--router-url", router.url]) == 2
    assert "prompt" in capsys.readouterr().err
    assert router.seen == []


def test_ask_router_refusal_exit_1_and_hides_error_body(capsys):
    fake = _FakeRouter((503, {}, {"error": {
        "code": "kill_switch", "message": "echo TOPSECRET"}}))
    try:
        rc = cli.main(["ask", "--router-url", fake.url, "TOPSECRET"])
    finally:
        fake.close()
    err = capsys.readouterr().err
    assert rc == 1
    assert "kill switch" in err
    assert "TOPSECRET" not in err


def test_ask_unreachable_router_exit_1(capsys):
    fake = _FakeRouter((200, {}, {}))
    url = fake.url
    fake.close()  # nothing listening now
    assert cli.main(["ask", "--router-url", url, "--timeout", "2", "ping"]) == 1
    assert "unreachable" in capsys.readouterr().err


def test_ask_rejects_non_loopback_router_url(capsys):
    rc = cli.main(["ask", "--router-url", "http://example.com:8787", "ping"])
    assert rc == 2
    assert "loopback" in capsys.readouterr().err


def test_ask_kill_switch_blocks_before_any_call(tmp_path, capsys):
    from megacook import ask
    ks = tmp_path / "kill-switch"
    ks.write_text("", encoding="utf-8")
    calls = []
    rc = ask.run_ask(["ping"], cfg={"security": {"kill_switch_path": str(ks)}},
                     client=lambda prompt: calls.append(prompt))
    assert rc == 1
    assert calls == []
    assert "kill switch" in capsys.readouterr().err


def test_ask_help_documents_model_json_and_stdin(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["ask", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--model" in out and "--json" in out and "stdin" in out


def test_ask_error_code_free_text_is_never_surfaced(capsys):
    # Only an identifier-shaped code may be shown; a code field carrying
    # free text (e.g. an echoed prompt / terminal escapes) is dropped.
    fake = _FakeRouter((500, {}, {"error": {
        "code": "echo TOPSECRET\x1b[31m", "message": "TOPSECRET"}}))
    try:
        rc = cli.main(["ask", "--router-url", fake.url, "TOPSECRET"])
    finally:
        fake.close()
    err = capsys.readouterr().err
    assert rc == 1
    assert "TOPSECRET" not in err and "\x1b" not in err


def test_ask_oversized_reply_is_refused(monkeypatch, capsys):
    from megacook import ask
    monkeypatch.setattr(ask, "MAX_REPLY_BYTES", 64)
    fake = _FakeRouter((200, {}, {
        "choices": [{"message": {"content": "x" * 500}}]}))
    try:
        rc = cli.main(["ask", "--router-url", fake.url, "ping"])
    finally:
        fake.close()
    assert rc == 1
    assert "reply_too_large" in capsys.readouterr().err


def test_ask_client_rejects_unbounded_timeout():
    from megacook import ask
    from megacook.batch import BatchError
    for bad in (0, -1, float("inf"), float("nan"), True, "30",
                ask.MAX_TIMEOUT + 1):
        with pytest.raises(BatchError):
            ask.RouterAskClient(timeout=bad)


def test_ask_oversized_stdin_prompt_is_usage_error(monkeypatch, capsys):
    from megacook import ask
    monkeypatch.setattr(ask, "MAX_PROMPT_CHARS", 8)
    calls = []
    rc = ask.run_ask([], stdin=io.StringIO("x" * 100),
                     client=lambda prompt: calls.append(prompt))
    assert rc == 2
    assert calls == []
    assert "too large" in capsys.readouterr().err


def test_ask_invalid_config_port_is_usage_error(capsys):
    from megacook import ask
    for bad in ("8787@evil.example", 0, 65536, True, 87.5):
        rc = ask.run_ask(["ping"], cfg={"server": {"port": bad}})
        assert rc == 2
    assert "server.port" in capsys.readouterr().err
