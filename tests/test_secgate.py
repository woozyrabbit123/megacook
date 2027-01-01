import json

import pytest

from megacook import secgate


def _reply(obj):
    return json.dumps(obj)


def test_route_order_prefers_groq_then_nvidia_then_cloudflare():
    env = {"GROQ_API_KEY": "g", "NVIDIA_API_KEY": "n",
           "CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a"}
    routes = secgate.attempts(env)
    assert routes[0] == ("groq", "openai/gpt-oss-120b")
    assert routes[1] == ("groq", "openai/gpt-oss-20b")
    assert ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b") in routes
    assert ("nvidia", "qwen/qwen4-35b-a3b") in routes
    assert routes[-2:] == [("cloudflare", "@cf/openai/gpt-oss-120b"),
                           ("cloudflare", "@cf/openai/gpt-oss-20b")]


def test_no_route_fails_closed():
    out = secgate.check("merge", "clean change", env={})
    assert out["verdict"] == "block"
    assert "no free gpt-oss route" in out["reason"]


def test_clean_merge_passes_via_cloudflare(monkeypatch):
    calls = []

    def fake_post(url, key, payload, timeout=120):
        calls.append(url)
        return {"result": {"choices": [{"message": {"content": _reply(
            {"verdict": "pass", "reason": "clean", "findings": []})}}]}}

    monkeypatch.setattr(secgate, "post_json", fake_post)
    env = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a"}
    out = secgate.check("merge", "README typo fix, approved by Sentinel", env=env)
    assert out["verdict"] == "pass"
    assert out["model"] == "cloudflare:@cf/openai/gpt-oss-120b"
    assert "accounts/a/ai/run/@cf/openai/gpt-oss-120b" in calls[0]


def test_secret_is_blocked_and_falls_back_to_20b(monkeypatch):
    seen = []

    def fake_post(url, key, payload, timeout=120):
        seen.append(url)
        if payload.get("model") == "openai/gpt-oss-120b" or url.endswith("gpt-oss-120b"):
            raise OSError("120b unavailable")
        return {"result": {"choices": [{"message": {"content": _reply(
            {"verdict": "block", "reason": "leaked key",
             "findings": [{"severity": "high", "issue": "API key"}]})}}]}}

    monkeypatch.setattr(secgate, "post_json", fake_post)
    env = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a"}
    out = secgate.check("secrets", "OPENAI_API_KEY=sk-proj-fakefakefake", env=env)
    assert out["verdict"] == "block"
    assert out["model"] == "cloudflare:@cf/openai/gpt-oss-20b"
    assert len(seen) == 2


def test_gate_error_fails_closed(monkeypatch):
    def boom(*a, **k):
        raise OSError("down")

    monkeypatch.setattr(secgate, "post_json", boom)
    env = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a"}
    out = secgate.check("command", "rm -rf /", env=env)
    assert out["verdict"] == "block"
    assert "gate error" in out["reason"]


def test_cli_exit_codes(capsys):
    assert secgate.run_cli.__module__ == "megacook.secgate"
    assert secgate.EXIT_CODES == {"pass": 0, "warn": 10, "block": 20}


def test_explicit_env_is_hermetic_against_process_env(monkeypatch):
    # a shell that exports NVIDIA_API_KEY/CLOUDFLARE_* used to change route
    # order inside check(env=...) because get_env fell back to os.environ
    monkeypatch.setenv("NVIDIA_API_KEY", "leaked-from-shell")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "also-leaked")
    routes = secgate.attempts({"CLOUDFLARE_API_TOKEN": "t",
                               "CLOUDFLARE_ACCOUNT_ID": "a"})
    assert routes == [("cloudflare", "@cf/openai/gpt-oss-120b"),
                      ("cloudflare", "@cf/openai/gpt-oss-20b")]
    assert secgate.attempts({}) == []


def test_check_with_explicit_env_ignores_shell_keys(monkeypatch):
    calls = []

    def fake_post(url, key, payload, timeout=120):
        calls.append(url)
        return {"result": {"choices": [{"message": {"content": _reply(
            {"verdict": "pass", "reason": "clean", "findings": []})}}]}}

    monkeypatch.setenv("NVIDIA_API_KEY", "leaked-from-shell")
    monkeypatch.setattr(secgate, "post_json", fake_post)
    env = {"CLOUDFLARE_API_TOKEN": "t", "CLOUDFLARE_ACCOUNT_ID": "a"}
    out = secgate.check("merge", "README typo fix", env=env)
    assert out["verdict"] == "pass"
    assert out["model"] == "cloudflare:@cf/openai/gpt-oss-120b"
    assert len(calls) == 1 and "api.cloudflare.com" in calls[0]
