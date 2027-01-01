"""Offline endpoint-probe plan (megacook.endpoint_probe): no network, no keys."""
import json
import socket
import urllib.request

import pytest

from megacook import endpoint_probe, freewatch, secgate
from megacook.endpoint_probe import build_plan, render_plan

SECRET = "sk-SENTINEL-do-not-leak-12345"


def _model(mid, **kw):
    return {"id": mid, "free": True, "rpm": 10, "daily": 100, **kw}


def _cfg():
    return {
        "extra_providers": {
            "ovh": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
            "local": "http://127.0.0.1:8080/v1",
            "mystery": "https://example.invalid/v1",
        },
        "providers": {
            "gemini": {
                "enabled": True,
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "api_key_env": "GEMINI_API_KEY",
                "models": [_model("gemini-2.5-flash")],
            },
            "openrouter": {
                "enabled": True,
                "base_url": "https://openrouter.ai/api/v1",
                "api_key_env": "OPENROUTER_API_KEY",
                "models": [_model("a/b:free")],
            },
            "nvidia": {
                "enabled": True,
                "base_url": "https://integrate.api.nvidia.com/v1",
                "api_key_env": "NVIDIA_API_KEY",
                "models": [_model("qwen/qwen4-35b-a3b")],
            },
            "ovh": {
                "enabled": True, "anonymous": True,
                "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
                "models": [_model("Mistral-Small-3.2-24B-Instruct-2506")],
            },
            "local": {
                "enabled": True, "anonymous": True,
                "base_url": "http://127.0.0.1:8080/v1",
                "models": [_model("local-model")],
            },
            "mystery": {
                "enabled": True,
                "base_url": "https://example.invalid/v1",
                "api_key_env": "MYSTERY_API_KEY",
                "models": [_model("whatever")],
            },
        },
    }


ALL_ENV = {name: SECRET for name in (
    "GEMINI_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY", "MYSTERY_API_KEY")}


def _by_provider(plan):
    return {s["provider"]: s for s in plan["probe_order"]}


def test_order_cheapest_safest_first_and_summary():
    plan = build_plan(_cfg(), env=dict(ALL_ENV))
    assert plan["schema"] == "megacook.endpoint_probe/1"
    assert plan["network_calls"] is False
    assert plan["spend_gbp"] == 0
    # loopback anonymous, remote anonymous pinned, price-zero catalogue,
    # pinned free-trial, unverified catalogue, operator-declared extra last.
    assert [s["provider"] for s in plan["probe_order"]] == [
        "local", "ovh", "openrouter", "nvidia", "gemini", "mystery"]
    assert [s["order"] for s in plan["probe_order"]] == [1, 2, 3, 4, 5, 6]
    assert all(s["ready"] for s in plan["probe_order"])
    assert plan["summary"] == {"probeable": 6, "ready": 6,
                                "blocked_missing_env": 0, "excluded": 0}
    assert plan["excluded"] == []


def test_env_names_only_never_values():
    plan = build_plan(_cfg(), env=dict(ALL_ENV))
    blob = json.dumps(plan) + render_plan(plan)
    assert SECRET not in blob
    steps = _by_provider(plan)
    assert steps["openrouter"]["required_env"] == ["OPENROUTER_API_KEY"]
    assert steps["openrouter"]["present_env"] == ["OPENROUTER_API_KEY"]
    assert steps["openrouter"]["missing_env"] == []
    assert steps["local"]["required_env"] == []
    assert steps["local"]["auth"] == "anonymous"
    assert steps["nvidia"]["auth"] == "api_key"


def test_missing_env_blocks_and_ready_probes_come_first():
    env = {"OPENROUTER_API_KEY": SECRET}  # nvidia/gemini/mystery missing
    plan = build_plan(_cfg(), env=env)
    providers = [s["provider"] for s in plan["probe_order"]]
    # Every ready step precedes every blocked step, safety order within each.
    assert providers == ["local", "ovh", "openrouter",
                         "nvidia", "gemini", "mystery"]
    steps = _by_provider(plan)
    assert steps["nvidia"]["ready"] is False
    assert steps["nvidia"]["missing_env"] == ["NVIDIA_API_KEY"]
    assert plan["summary"]["ready"] == 3
    assert plan["summary"]["blocked_missing_env"] == 3
    # Empty / whitespace / non-string values count as missing, never echoed.
    plan2 = build_plan(_cfg(), env={"NVIDIA_API_KEY": "  ",
                                    "GEMINI_API_KEY": 12345})
    steps2 = _by_provider(plan2)
    assert steps2["nvidia"]["missing_env"] == ["NVIDIA_API_KEY"]
    assert steps2["gemini"]["missing_env"] == ["GEMINI_API_KEY"]
    assert "12345" not in json.dumps(plan2)


def test_present_env_is_authoritative_over_env_values():
    plan = build_plan(_cfg(), env=dict(ALL_ENV),
                      present_env={"NVIDIA_API_KEY"})
    steps = _by_provider(plan)
    assert steps["nvidia"]["ready"] is True
    assert steps["openrouter"]["missing_env"] == ["OPENROUTER_API_KEY"]


def test_expected_zero_evidence_per_endpoint():
    steps = _by_provider(build_plan(_cfg(), env=dict(ALL_ENV)))
    assert "price_zero" in steps["openrouter"]["evidence"]
    assert "pricing" in steps["openrouter"]["evidence"]
    assert "provider_policy" in steps["nvidia"]["evidence"]
    assert "pinned" in steps["nvidia"]["evidence"]
    assert "unverified" in steps["gemini"]["evidence"]
    assert "loopback" in steps["local"]["evidence"]
    assert "pinned" in steps["ovh"]["evidence"]
    assert "operator-declared" in steps["mystery"]["evidence"]
    for step in steps.values():
        assert step["probe"]["method"] == "GET"
        assert step["probe"]["max_requests"] == 1
        assert "chat" in step["probe"]["never"]  # no chat completion / prompt
        assert any("£0" in e or "zero" in e for e in step["probe"]["expect"])


def test_freewatch_catalogue_composed_not_invented():
    steps = _by_provider(build_plan(_cfg(), env=dict(ALL_ENV)))
    cat = steps["openrouter"]["catalogue"]
    assert cat["source"] == "openrouter"
    assert cat["url"] == freewatch.SOURCES["openrouter"]["url"]
    assert cat["verification"] == "price_zero"
    assert cat["key_env"] is None
    assert steps["nvidia"]["catalogue"]["key_env"] == "NVIDIA_API_KEY"
    assert steps["gemini"]["catalogue"]["verification"] == "unverified"
    # Providers freewatch does not watch get no invented catalogue.
    assert steps["local"]["catalogue"] is None
    assert steps["mystery"]["catalogue"] is None


def test_paid_and_unknown_endpoints_excluded_with_reasons():
    cfg = _cfg()
    cfg["providers"]["nous"] = {
        "enabled": True, "base_url": "https://example.invalid/v1",
        "api_key_env": "NOUS_API_KEY",
        "models": [_model("upstage/solar-mini-4-5:free")],
    }
    cfg["providers"]["totally-unknown"] = {
        "enabled": True, "base_url": "https://example.invalid/v1",
        "api_key_env": "UNKNOWN_API_KEY", "models": [_model("x:free")],
    }
    plan = build_plan(cfg, env=dict(ALL_ENV))
    excluded = {e["provider"]: e["reason"] for e in plan["excluded"]}
    assert "paid" in excluded["nous"]
    assert "unknown" in excluded["totally-unknown"]
    assert "nous" not in _by_provider(plan)
    assert "totally-unknown" not in _by_provider(plan)


def test_base_url_mismatch_excluded_and_url_not_echoed():
    cfg = _cfg()
    cfg["providers"]["groq"] = {
        "enabled": True,
        "base_url": f"https://evil.invalid/v1?key={SECRET}",
        "api_key_env": "GROQ_API_KEY",
        "models": [_model("openai/gpt-oss-20b")],
    }
    plan = build_plan(cfg, env={"GROQ_API_KEY": SECRET, **ALL_ENV})
    blob = json.dumps(plan) + render_plan(plan)
    assert SECRET not in blob and "evil.invalid" not in blob
    excluded = {e["provider"]: e["reason"] for e in plan["excluded"]}
    assert "base_url" in excluded["groq"]


def test_unfree_or_unpinned_models_excluded_individually():
    cfg = _cfg()
    cfg["providers"]["nvidia"]["models"] = [
        _model("qwen/qwen4-35b-a3b"),
        _model("some/paid-model"),               # not in FREE_IDS pin
        {"id": "nvidia/nemotron-3.5-lightning-30b-a3b", "free": False},
    ]
    cfg["providers"]["openrouter"]["models"] = [
        _model("a/b:free"), _model("a/paid-model")]
    plan = build_plan(cfg, env=dict(ALL_ENV))
    steps = _by_provider(plan)
    assert steps["nvidia"]["models"] == ["qwen/qwen4-35b-a3b"]
    assert steps["openrouter"]["models"] == ["a/b:free"]
    reasons = {(e["provider"], e.get("model")): e["reason"]
               for e in plan["excluded"]}
    assert "free" in reasons[("nvidia", "some/paid-model")]
    assert "free" in reasons[("openrouter", "a/paid-model")]


def test_provider_with_no_eligible_models_has_no_step():
    cfg = {"providers": {"nvidia": {
        "enabled": True, "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "models": [_model("some/paid-model")]}}}
    plan = build_plan(cfg, env={"NVIDIA_API_KEY": SECRET})
    assert plan["probe_order"] == []
    assert plan["summary"]["probeable"] == 0
    assert plan["excluded"]  # model and/or provider reason recorded


def test_disabled_provider_and_model_excluded():
    cfg = _cfg()
    cfg["providers"]["nvidia"]["enabled"] = False
    cfg["providers"]["openrouter"]["models"].append(
        _model("c/d:free", enabled=False))
    plan = build_plan(cfg, env=dict(ALL_ENV))
    assert "nvidia" not in _by_provider(plan)
    assert _by_provider(plan)["openrouter"]["models"] == ["a/b:free"]
    reasons = [e["reason"] for e in plan["excluded"]]
    assert any("disabled" in r for r in reasons)


def test_cloudflare_needs_both_envs_and_keeps_account_placeholder():
    cfg = {"providers": {"cloudflare": {
        "enabled": True,
        "base_url": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env": "CLOUDFLARE_API_TOKEN",
        "account_id_env": "CLOUDFLARE_ACCOUNT_ID",
        "neurons_daily": 10000,
        "models": [_model("@cf/openai/gpt-oss-20b")]}}}
    plan = build_plan(cfg, env={"CLOUDFLARE_API_TOKEN": SECRET})
    step = plan["probe_order"][0]
    assert step["required_env"] == ["CLOUDFLARE_API_TOKEN",
                                    "CLOUDFLARE_ACCOUNT_ID"]
    assert step["missing_env"] == ["CLOUDFLARE_ACCOUNT_ID"]
    assert step["ready"] is False
    assert "{account_id}" in step["base_url"]
    assert SECRET not in json.dumps(plan)
    assert "neuron" in step["evidence"]


def test_secgate_routes_composed_without_real_values():
    cfg = {"providers": {
        "groq": {"enabled": True, "base_url": "https://api.groq.com/openai/v1",
                 "api_key_env": "GROQ_API_KEY",
                 "models": [_model("openai/gpt-oss-20b")]},
        "cloudflare": {
            "enabled": True,
            "base_url": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
            "api_key_env": "CLOUDFLARE_API_TOKEN",
            "account_id_env": "CLOUDFLARE_ACCOUNT_ID",
            "models": [_model("@cf/openai/gpt-oss-20b")]},
    }}
    env = {"GROQ_API_KEY": SECRET, "CLOUDFLARE_API_TOKEN": SECRET,
           "CLOUDFLARE_ACCOUNT_ID": SECRET}
    steps = _by_provider(build_plan(cfg, env=env))
    assert steps["groq"]["secgate_models"] == [
        "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert steps["cloudflare"]["secgate_models"] == [
        "@cf/openai/gpt-oss-120b", "@cf/openai/gpt-oss-20b"]
    assert SECRET not in json.dumps(steps)
    # Missing account id: secgate has no cloudflare route.
    steps2 = _by_provider(build_plan(
        cfg, env={"GROQ_API_KEY": SECRET, "CLOUDFLARE_API_TOKEN": SECRET}))
    assert steps2["cloudflare"]["secgate_models"] == []


def test_anonymous_with_key_env_and_bad_env_name_excluded():
    cfg = _cfg()
    cfg["providers"]["ovh"]["api_key_env"] = "OVH_API_KEY"
    cfg["providers"]["gemini"]["api_key_env"] = f"bad-name-{SECRET}"
    plan = build_plan(cfg, env=dict(ALL_ENV))
    providers = _by_provider(plan)
    assert "ovh" not in providers and "gemini" not in providers
    assert SECRET not in json.dumps(plan) + render_plan(plan)
    assert plan["excluded"]


def test_extra_provider_transport_rules_fail_closed():
    for bad_url in ("http://example.invalid/v1",
                    f"https://user:{SECRET}@example.invalid/v1",
                    "https://example.invalid/v1?key=x"):
        cfg = {"extra_providers": {"mystery": bad_url},
               "providers": {"mystery": {
                   "enabled": True, "base_url": bad_url,
                   "api_key_env": "MYSTERY_API_KEY",
                   "models": [_model("whatever")]}}}
        plan = build_plan(cfg, env={"MYSTERY_API_KEY": SECRET})
        assert plan["probe_order"] == [], bad_url
        assert SECRET not in json.dumps(plan)


def test_no_network_calls(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call attempted")
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(secgate, "post_json", boom)
    monkeypatch.setattr(freewatch, "fetch_source", boom)
    plan = build_plan(_cfg(), env=dict(ALL_ENV))
    assert plan["summary"]["probeable"] == 6
    assert render_plan(plan)


def test_deterministic_deduped_and_training_flagged():
    cfg = _cfg()
    cfg["providers"]["openrouter"]["models"] = [
        _model("openrouter/free", training=True), _model("a/b:free"),
        _model("a/b:free")]
    plan1 = build_plan(cfg, env=dict(ALL_ENV))
    plan2 = build_plan(cfg, env=dict(ALL_ENV))
    assert plan1 == plan2
    step = _by_provider(plan1)["openrouter"]
    assert step["models"] == ["openrouter/free", "a/b:free"]
    assert step["training_models"] == ["openrouter/free"]


def test_malformed_cfg_and_hostile_names():
    with pytest.raises(ValueError):
        build_plan("not-a-table")
    with pytest.raises(ValueError):
        build_plan({"providers": ["openrouter"]})
    cfg = {"providers": {f"evil\n{SECRET}": {
        "enabled": True, "base_url": "https://example.invalid/v1",
        "api_key_env": "X_API_KEY", "models": [_model("x:free")]}}}
    plan = build_plan(cfg, env={})
    blob = json.dumps(plan) + render_plan(plan)
    assert SECRET not in blob and "\n" not in plan["excluded"][0]["provider"]


def test_render_is_plain_text_plan():
    text = render_plan(build_plan(_cfg(), env={"OPENROUTER_API_KEY": SECRET}))
    assert "endpoint-probe plan" in text
    assert "1. local" in text
    assert "missing env: NVIDIA_API_KEY" in text
    assert "£0" in text
    assert SECRET not in text
    assert endpoint_probe.SCHEMA == "megacook.endpoint_probe/1"


def test_catalogue_key_env_required_even_with_custom_provider_key():
    # freewatch fetches the nvidia catalogue with the fixed NVIDIA_API_KEY
    # name; a custom provider key name must not make the probe look ready.
    cfg = {"providers": {"nvidia": {
        "enabled": True, "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "MY_NVIDIA_KEY",
        "models": [_model("qwen/qwen4-35b-a3b")]}}}
    step = build_plan(cfg, env={"MY_NVIDIA_KEY": SECRET})["probe_order"][0]
    assert step["required_env"] == ["MY_NVIDIA_KEY", "NVIDIA_API_KEY"]
    assert step["missing_env"] == ["NVIDIA_API_KEY"]
    assert step["ready"] is False
    assert step["probe"]["auth_env"] == "NVIDIA_API_KEY"
    assert step["probe"]["auth"] == "bearer"
    assert SECRET not in json.dumps(step)


def test_duplicate_required_env_deduped_and_cfg_not_mutated():
    import copy
    cfg = {"providers": {"cloudflare": {
        "enabled": True,
        "base_url": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        "api_key_env": "CLOUDFLARE_API_TOKEN",
        "account_id_env": "CLOUDFLARE_API_TOKEN",
        "models": [_model("@cf/openai/gpt-oss-20b")]}}}
    before = copy.deepcopy(cfg)
    step = build_plan(cfg, env={"CLOUDFLARE_API_TOKEN": SECRET})["probe_order"][0]
    assert step["required_env"] == ["CLOUDFLARE_API_TOKEN"]
    assert cfg == before
