import json

from megacook import secgate


def _groq_reply(obj):
    return {"choices": [{"message": {"content": json.dumps(obj)}}]}


def test_attempts_reads_exported_key_when_env_is_none(monkeypatch):
    # get_env's contract: env=None consults the process environment before the
    # config file; attempts()/check() must not pre-resolve None to a dict.
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: {})
    monkeypatch.setenv("GROQ_API_KEY", "g-exported")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    routes = secgate.attempts()
    assert routes == [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b")]


def test_check_reads_exported_key_when_env_is_none(monkeypatch):
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: {})
    monkeypatch.setenv("GROQ_API_KEY", "g-exported")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    seen = []

    def fake_post(url, key, payload, timeout=120):
        seen.append((url, key))
        return _groq_reply({"verdict": "pass", "reason": "clean", "findings": []})

    monkeypatch.setattr(secgate, "post_json", fake_post)
    out = secgate.check("merge", "README typo fix")
    assert "no free gpt-oss route" not in out["reason"]
    assert out["verdict"] == "pass"
    assert out["model"] == "groq:openai/gpt-oss-120b"
    assert seen and seen[0][1] == "g-exported"


def test_explicit_empty_env_stays_hermetic_against_process_env(monkeypatch):
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: {})
    monkeypatch.setenv("GROQ_API_KEY", "g-exported")
    monkeypatch.setenv("NVIDIA_API_KEY", "n-exported")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t-exported")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a-exported")
    assert secgate.attempts({}) == []
    out = secgate.check("merge", "clean change", env={})
    assert out["verdict"] == "block"
    assert "no free gpt-oss route" in out["reason"]
