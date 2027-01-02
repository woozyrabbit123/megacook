"""`python -m megacook.ask` module entry + ask docs: fakes only, no sends.

The `megacook ask` subcommand already exists in cli.py; these tests cover
the missing module main (same flags/exit codes) and the missing
README / cli-reference documentation.
"""
from __future__ import annotations

import io
import json
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from megacook import ask

ROOT = Path(__file__).resolve().parents[1]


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
                outer.seen.append((self.path, body))
                status, payload = outer.spec
                data = json.dumps(payload).encode()
                self.send_response(status)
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
    fake = _FakeRouter((200, {
        "model": "prov/model:free",
        "choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 7},
    }))
    yield fake
    fake.close()


def test_module_main_prints_answer(router, capsys):
    assert ask.main(["--router-url", router.url, "hello", "world"], cfg={}) == 0
    assert capsys.readouterr().out == "hi there\n"
    assert router.seen[0][0] == "/v1/chat/completions"
    assert router.seen[0][1] == {"model": "auto", "messages": [
        {"role": "user", "content": "hello world"}]}


def test_module_main_model_json_timeout(router, capsys):
    rc = ask.main(["--router-url", router.url, "--model", "prov/model:free",
                   "--json", "--timeout", "5", "ping"], cfg={})
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["answer"] == "hi there" and out["model"] == "prov/model:free"
    assert "ping" not in capsys.readouterr().out
    assert router.seen[0][1]["model"] == "prov/model:free"


def test_module_main_reads_stdin(router, capsys):
    assert ask.main(["--router-url", router.url], cfg={},
                    stdin=io.StringIO("from stdin\n")) == 0
    assert capsys.readouterr().out == "hi there\n"
    assert router.seen[0][1]["messages"][0]["content"] == "from stdin"


def test_module_main_empty_prompt_usage_no_call(router, capsys):
    assert ask.main(["--router-url", router.url], cfg={},
                    stdin=io.StringIO("  \n")) == 2
    assert router.seen == []


def test_module_main_kill_switch_refusal_exit_1_no_prompt_echo(capsys):
    fake = _FakeRouter((503, {"error": {
        "code": "kill_switch", "message": "echo TOPSECRET"}}))
    try:
        rc = ask.main(["--router-url", fake.url, "TOPSECRET"], cfg={})
    finally:
        fake.close()
    captured = capsys.readouterr()
    assert rc == 1
    assert "kill switch" in captured.err
    assert "TOPSECRET" not in captured.err + captured.out


def test_module_main_local_kill_switch_blocks_before_call(router, tmp_path, capsys):
    ks = tmp_path / "kill-switch"
    ks.write_text("", encoding="utf-8")
    rc = ask.main(["--router-url", router.url, "ping"],
                  cfg={"security": {"kill_switch_path": str(ks)}})
    assert rc == 1
    assert router.seen == []
    assert "kill switch" in capsys.readouterr().err


def test_module_main_non_loopback_is_usage_error(capsys):
    assert ask.main(["--router-url", "http://example.com:8787", "ping"],
                    cfg={}) == 2
    assert "loopback" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", "1e999", "abc",
                                 str(ask.MAX_TIMEOUT + 1)])
def test_module_main_bad_timeout_is_usage_error_no_call(router, bad, capsys):
    assert ask.main(["--router-url", router.url, "--timeout", bad, "ping"],
                    cfg={}) == 2
    assert router.seen == []
    capsys.readouterr()


def test_module_main_unknown_flag_is_usage_error(router, capsys):
    assert ask.main(["--router-url", router.url, "--nope", "ping"], cfg={}) == 2
    assert router.seen == []
    capsys.readouterr()


def test_module_main_unreadable_explicit_config_fails_closed(router, tmp_path, capsys):
    missing = tmp_path / "nope.toml"
    rc = ask.main(["--config", str(missing), "--router-url", router.url, "ping"])
    assert rc == 2
    assert router.seen == []
    assert "config" in capsys.readouterr().err


def test_module_main_help(capsys):
    with pytest.raises(SystemExit) as exc:
        ask.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for token in ("--model", "--json", "--timeout", "--router-url", "stdin"):
        assert token in out


def test_python_dash_m_ask_entrypoint(router, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv",
                        ["megacook.ask", "--router-url", router.url, "ping"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("megacook.ask", run_name="__main__")
    assert exc.value.code == 0
    assert capsys.readouterr().out == "hi there\n"
    assert len(router.seen) == 1


def test_ask_documented_in_readme_and_cli_reference():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    reference = (ROOT / "docs" / "cli-reference.md").read_text(encoding="utf-8")
    for text in (readme, reference):
        assert "megacook ask" in text
        assert "--json" in text and "--timeout" in text
    assert "python -m megacook.ask" in reference
