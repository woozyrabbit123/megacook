"""Groq/Gemini key-gating: env file loading + skipping providers without a key."""
import pytest

from megacook.config import env_with_file, load_env_file
from megacook.router import RequestError, Router

GROQ = "groq/openai/gpt-oss-20b"
GEMINI = "gemini/gemini-3.5-flash-lite"


def test_load_env_file_parses_supported_syntax_and_ignores_junk(tmp_path):
    f = tmp_path / "env"
    f.write_text(
        "# megacook provider keys\n"
        "OPENROUTER_API_KEY=sk-or-test\n"
        'GROQ_API_KEY = "quoted-groq"   \n'
        "export GEMINI_API_KEY='single-gemini'\n"
        "EMPTY=\n"
        "123BAD=nope\n"
        "BAD KEY=nope\n"
        "not a pair\n"
        "CLOUDFLARE_API_TOKEN=cf-token # trailing text is part of the value\n")
    assert load_env_file(f) == {
        "OPENROUTER_API_KEY": "sk-or-test", "GROQ_API_KEY": "quoted-groq",
        "GEMINI_API_KEY": "single-gemini", "EMPTY": "",
        "CLOUDFLARE_API_TOKEN": "cf-token # trailing text is part of the value",
    }
    assert load_env_file(tmp_path / "missing") == {}


def test_env_with_file_fills_missing_and_empty_but_keeps_explicit(tmp_path):
    f = tmp_path / "env"
    f.write_text("GROQ_API_KEY=from-env\nGEMINI_API_KEY=from-env\nOPENROUTER_API_KEY=from-env\n")
    merged = env_with_file({"GROQ_API_KEY": "explicit-groq", "GEMINI_API_KEY": "  "}, f)
    assert merged["GROQ_API_KEY"] == "explicit-groq"
    assert merged["GEMINI_API_KEY"] == "from-env"
    assert merged["OPENROUTER_API_KEY"] == "from-env"


def test_router_reads_env_file_when_env_is_none(tmp_path, monkeypatch, cfg, store, upstream):
    f = tmp_path / "env"
    f.write_text("GEMINI_API_KEY=file-gemini-key\nCLOUDFLARE_API_TOKEN=file-cf-token\n"
                 "CLOUDFLARE_ACCOUNT_ID=file-cf-account\n")
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(f))
    for k in ("OPENROUTER_API_KEY", "NOUS_API_KEY", "GROQ_API_KEY",
              "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    router = Router(cfg, store, transport=upstream.transport, rand=lambda: 0.5)
    models = router.models()
    assert ("gemini", "gemini-3.5-flash-lite") in models
    assert all(p in ("gemini", "cloudflare") for p, _ in models)
    assert router.credentials("gemini") == ("file-gemini-key",
                                           "https://generativelanguage.googleapis.com/v1beta/openai")
    assert router.credentials("groq")[0] == ""          # key absent -> provider skipped
    assert router.credentials("openrouter")[0] == ""


def test_provider_without_key_is_skipped_not_called(cfg, store, upstream, env, clock):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in ("groq", "gemini")
    env = dict(env)
    env.pop("GROQ_API_KEY")
    router = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)

    assert router.models() == [("gemini", "gemini-3.5-flash-lite")]
    ids = [m["id"] for m in router.list_models()["data"]]
    assert ids == ["auto", GEMINI]
    assert GROQ not in ids

    # Explicit request for the unkeyed provider is refused before any upstream call.
    with pytest.raises(RequestError) as e:
        router.complete({"model": GROQ, "messages": [{"role": "user", "content": "hi"}]})
    assert e.value.status == 400
    assert upstream.calls == []

    # auto only ever tries the keyed provider.
    upstream.responses["gemini"] = [{"status": 200}]
    selected, _ = router.complete({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert selected == GEMINI
    assert [c["provider"] for c in upstream.calls] == ["gemini"]

    # Add the key: the same config now lists and routes Groq too.
    env["GROQ_API_KEY"] = "now-present"
    upstream.responses["groq"] = [{"status": 200}]
    selected, _ = router.complete({"model": GROQ, "messages": [{"role": "user", "content": "hi"}]})
    assert selected == GROQ
    assert router.models() == [("groq", "openai/gpt-oss-20b"), ("groq", "openai/gpt-oss-120b"),
                               ("gemini", "gemini-3.5-flash-lite")]
