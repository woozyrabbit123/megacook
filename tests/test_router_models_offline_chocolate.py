import json
from megacook.router import offline_models

CFG = {"providers": {
    "groq": {"enabled": True, "base_url": "https://api.groq.com/openai/v1",
             "api_key_env": "GROQ_API_KEY",
             "models": [{"id": "openai/gpt-oss-20b", "free": True},
                        {"id": "paid-model", "free": True, "paid": True}]},
    "nvidia": {"enabled": False, "base_url": "https://integrate.api.nvidia.com/v1",
               "api_key_env": "NVIDIA_API_KEY",
               "models": [{"id": "not-allowlisted", "free": True}]},
    "nous": {"enabled": True, "base_url": "https://nous.example/v1",
             "api_key_env": "NOUS_KEY", "models": [{"id": "x:free", "free": True}]},
    "pollinations": {"enabled": True, "anonymous": True,
                     "base_url": "https://text.pollinations.ai",
                     "models": [{"id": "openai", "free": True}]},
}}

def test_offline_models_usable_and_reasons():
    out = offline_models(CFG, {"GROQ_API_KEY": "secret-value", "NOUS_KEY": "x"})
    by_key = {r["key"]: r for r in out["models"]}
    assert by_key["groq/openai/gpt-oss-20b"]["usable"] is True
    assert by_key["pollinations/openai"]["usable"] is True  # anonymous lane
    assert "paid" in by_key["groq/paid-model"]["reasons"]
    assert "provider-disabled" in by_key["nvidia/not-allowlisted"]["reasons"]
    assert "credential-env-missing" in by_key["nvidia/not-allowlisted"]["reasons"]
    assert "provider-not-on-free-allowlist" in by_key["nous/x:free"]["reasons"]
    assert out["usable"] == 2 and out["configured"] == 5
    assert "secret-value" not in json.dumps(out)

def test_offline_models_missing_credential_and_junk():
    out = offline_models(CFG, {})
    groq = [r for r in out["models"] if r["provider"] == "groq"][0]
    assert groq["usable"] is False and groq["credential_env"] == "GROQ_API_KEY"
    assert offline_models(None)["configured"] == 0
    assert offline_models({"providers": {"groq": "junk"}})["configured"] == 0

def test_cli_bad_config_is_exit_2(tmp_path):
    from megacook.router import main
    assert main(["models", "--config", str(tmp_path / "missing.toml")]) == 2

def test_offline_models_cloudflare_needs_account_and_clean_key():
    cfg = {"providers": {"cloudflare": {
        "enabled": True, "api_key_env": "CF_KEY", "account_id_env": "CF_ACCT",
        "models": [{"id": "@cf/meta/llama-3.1-8b-instruct", "free": True}]}}}
    # Key present but account missing/invalid: Router.models() drops this
    # lane (credentials() returns ""), so it must not report usable.
    for env in ({"CF_KEY": "x"}, {"CF_KEY": "x", "CF_ACCT": "bad acct!"},
                {"CF_KEY": "a\nb", "CF_ACCT": "acct1"}):
        row = offline_models(cfg, env)["models"][0]
        assert row["usable"] is False
        assert "credential-env-missing" in row["reasons"]
        assert row["account_id_env"] == "CF_ACCT"
    row = offline_models(cfg, {"CF_KEY": "x", "CF_ACCT": "acct1"})["models"][0]
    assert row["usable"] is True
    # credentials() checks the account before the anonymous sentinel, so an
    # anonymous cloudflare lane without an account is still not usable.
    cfg["providers"]["cloudflare"]["anonymous"] = True
    row = offline_models(cfg, {})["models"][0]
    assert row["usable"] is False
    assert "credential-env-missing" in row["reasons"]
    row = offline_models(cfg, {"CF_ACCT": "acct1"})["models"][0]
    assert row["usable"] is True

def test_offline_models_never_echoes_non_env_name_credential():
    cfg = {"providers": {"groq": {
        "enabled": True, "api_key_env": "sk-pasted-secret",
        "models": [{"id": "openai/gpt-oss-20b", "free": True}]}}}
    out = offline_models(cfg, {})
    assert "sk-pasted-secret" not in json.dumps(out)
    assert out["models"][0]["credential_env"] is None
    assert out["models"][0]["usable"] is False
