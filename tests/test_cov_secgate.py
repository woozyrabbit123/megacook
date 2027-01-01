"""Coverage tests for megacook.secgate: env loading, post_json, provider branches, CLI."""
import json
import socket
import threading

import pytest

from megacook import secgate


def test_load_env_and_get_env_precedence(tmp_path, monkeypatch):
    env_file = tmp_path / "env"
    env_file.write_text("# comment\n\nGROQ_API_KEY = \"g-key\"\nNVIDIA_API_KEY='n-key'\n"
                        "MALFORMED LINE\nCLOUDFLARE_ACCOUNT_ID=acct\n", encoding="utf-8")
    assert secgate.load_env(env_file) == {"GROQ_API_KEY": "g-key", "NVIDIA_API_KEY": "n-key",
                                          "CLOUDFLARE_ACCOUNT_ID": "acct"}
    assert secgate.load_env(tmp_path / "missing") == {}
    monkeypatch.setenv("Q06_SECGATE_TEST", "from-process")
    assert secgate.get_env("Q06_SECGATE_TEST") == "from-process"
    monkeypatch.delenv("Q06_SECGATE_TEST", raising=False)
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: {"Q06_SECGATE_TEST": "from-file"})
    assert secgate.get_env("Q06_SECGATE_TEST") == "from-file"
    monkeypatch.setenv("Q06_SECGATE_TEST", "from-process")
    assert secgate.get_env("Q06_SECGATE_TEST", {"Q06_SECGATE_TEST": "explicit"}) == "explicit"
    assert secgate.get_env("Q06_SECGATE_TEST", {}) == ""


def test_post_json_sends_auth_header_and_fails_on_dead_port():
    seen = []
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        conn, _ = srv.accept()
        seen.append(conn.recv(65536).decode())
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 14\r\nConnection: close\r\n\r\n{\"echo\": true}")
        conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.getsockname()[1]}/v1/chat"
    assert secgate.post_json(url, "k123", {"messages": []}, timeout=5) == {"echo": True}
    thread.join(3)
    srv.close()
    assert seen[0].startswith("POST /v1/chat HTTP/1.1")
    assert "Authorization: Bearer k123" in seen[0] and "Content-Length: 16" in seen[0]
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    with pytest.raises(OSError):
        secgate.post_json(f"http://127.0.0.1:{port}/", "k", {}, timeout=1)


def test_message_routes_groq_nvidia_and_empty_content(monkeypatch):
    calls, reply = [], {"choices": [{"message": {"content": "  hi  "}}]}

    def fake_post(url, key, payload, timeout=120):
        calls.append((url, key, payload))
        return reply

    monkeypatch.setattr(secgate, "post_json", fake_post)
    env = {"GROQ_API_KEY": "gk", "NVIDIA_API_KEY": "nk", "CLOUDFLARE_API_TOKEN": "ck",
           "CLOUDFLARE_ACCOUNT_ID": "acct"}
    msgs = [{"role": "user", "content": "x"}]
    assert secgate._message("groq", "openai/gpt-oss-120b", msgs, env) == "hi"
    assert secgate._message("nvidia", "openai/gpt-oss-20b", msgs, env) == "hi"
    assert calls[0][0] == "https://api.groq.com/openai/v1/chat/completions"
    assert calls[0][1] == "gk" and calls[0][2]["model"] == "openai/gpt-oss-120b"
    assert calls[1][0] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert calls[1][1] == "nk" and calls[1][2]["model"] == "openai/gpt-oss-20b"
    monkeypatch.setattr(secgate, "post_json",
                        lambda *a, **k: {"result": {"choices": [{"message": {"content": None}}]}})
    assert secgate._message("cloudflare", "@cf/openai/gpt-oss-20b", msgs, env) == ""


def test_parse_verdict_and_run_cli(monkeypatch, capsys):
    assert secgate.parse_verdict('noise {"verdict":"PASS","reason":"ok"} tail') == {
        "verdict": "pass", "reason": "ok", "findings": []}
    assert len(secgate.parse_verdict(json.dumps(
        {"verdict": "warn", "reason": "r" * 800, "findings": []}))["reason"]) == 500
    # a non-list findings value is rejected, not silently dropped to []
    with pytest.raises(ValueError, match="findings"):
        secgate.parse_verdict(json.dumps(
            {"verdict": "warn", "reason": "r", "findings": "nope"}))
    with pytest.raises(ValueError, match="no JSON"):
        secgate.parse_verdict("plain text")
    with pytest.raises(ValueError, match="bad verdict"):
        secgate.parse_verdict(json.dumps({"verdict": "maybe"}))
    monkeypatch.setattr(secgate, "check", lambda kind, text: {
        "verdict": "block", "reason": "leaked", "model": "groq:x",
        "findings": [{"severity": "high", "issue": "key"}, "not-a-dict"]})
    assert secgate.run_cli("secrets", "stuff") == 20
    out = capsys.readouterr().out
    assert "SECGATE BLOCK" in out and "(high) key" in out and "not-a-dict" not in out
    monkeypatch.setattr(secgate, "check", lambda kind, text: {
        "verdict": "pass", "reason": "clean", "model": None, "findings": []})
    assert secgate.run_cli("merge", "clean") == 0
