"""Offline free-provider onboarding plan (megacook.free_onboard).

Wires the freekeys guide to the config provider sections and doctor's
key-state helpers: configured vs missing free providers, env var NAMES
only (never values), next signup steps, and £0-only exclusion/flagging
of paid or non-zero-cost providers.  No network, no sends.
"""
from __future__ import annotations

import copy
import json
import socket
import tomllib
import urllib.request
from pathlib import Path

import pytest

from megacook import config, free_onboard, freekeys

REPO = Path(__file__).resolve().parents[1]
CANARY = "sk-canary-SECRET-value-12345"


def stanza(provider, *, enabled=True, models=None, **extra):
    guide = {g.provider: g for g in freekeys.guide()}[provider]
    p = {
        "enabled": enabled,
        "base_url": config.OFFICIAL[provider],
        "api_key_env": guide.env,
        "models": models if models is not None else [{"id": "free-model", "free": True}],
    }
    if guide.account_env:
        p["account_id_env"] = guide.account_env
    p.update(extra)
    return p


def cfg(**providers):
    return {"providers": providers}


def row(plan, provider):
    return next(r for r in plan["providers"] if r["provider"] == provider)


# -- configured vs missing, next steps --------------------------------------

def test_missing_keys_plan_lists_signup_steps_in_guide_order():
    plan = free_onboard.build_plan(cfg(groq=stanza("groq")), env={}, env_file={})
    assert plan["object"] == "megacook.free_onboard_plan"
    assert plan["ready"] is False and plan["ready_providers"] == []
    assert row(plan, "groq")["status"] == "missing_key"
    assert row(plan, "groq")["missing_env"] == ["GROQ_API_KEY"]
    # Providers absent from config are still planned, not silently dropped.
    assert row(plan, "openrouter")["status"] == "not_configured"
    assert row(plan, "openrouter")["configured"] is False
    steps = plan["next_steps"]
    assert [s["provider"] for s in steps] == [
        g.provider for g in freekeys.guide() if g.provider != "opencode-go"]
    first = plan["next_step"]
    assert first["provider"] == "openrouter"
    assert first["env_names"] == ["OPENROUTER_API_KEY"]
    assert first["signup"] == "https://openrouter.ai/keys"
    assert "OPENROUTER_API_KEY" in first["action"]
    assert freekeys.KEYLESS_LINE == plan["keyless_line"]


def test_configured_key_is_ready_and_env_file_source_is_reported():
    plan = free_onboard.build_plan(
        cfg(groq=stanza("groq"), gemini=stanza("gemini")),
        env={"GROQ_API_KEY": CANARY},
        env_file={"GEMINI_API_KEY": CANARY},
    )
    assert plan["ready"] is True and plan["ok"] is True
    assert plan["ready_providers"] == ["groq", "gemini"]  # guide order
    assert row(plan, "groq")["status"] == "ready"
    assert row(plan, "groq")["env_vars"] == [
        {"name": "GROQ_API_KEY", "state": "present", "source": "environment"}]
    assert row(plan, "gemini")["env_vars"][0]["source"] == "env-file"
    assert "groq" not in plan["missing_providers"]
    assert all(s["provider"] not in ("groq", "gemini") for s in plan["next_steps"])
    assert CANARY not in json.dumps(plan)
    assert CANARY not in free_onboard.render_plan(plan)


def test_cloudflare_needs_both_token_and_account_id():
    only_token = free_onboard.build_plan(
        cfg(cloudflare=stanza("cloudflare")),
        env={"CLOUDFLARE_API_TOKEN": CANARY}, env_file={})
    r = row(only_token, "cloudflare")
    assert r["status"] == "missing_key"
    assert r["missing_env"] == ["CLOUDFLARE_ACCOUNT_ID"]
    assert r["key_present"] is False

    both = free_onboard.build_plan(
        cfg(cloudflare=stanza("cloudflare")),
        env={"CLOUDFLARE_API_TOKEN": CANARY, "CLOUDFLARE_ACCOUNT_ID": "acct-123"},
        env_file={})
    assert row(both, "cloudflare")["status"] == "ready"
    assert CANARY not in json.dumps(both) and "acct-123" not in json.dumps(both)

    bad_account = free_onboard.build_plan(
        cfg(cloudflare=stanza("cloudflare")),
        env={"CLOUDFLARE_API_TOKEN": CANARY, "CLOUDFLARE_ACCOUNT_ID": "bad acct!"},
        env_file={})
    r = row(bad_account, "cloudflare")
    assert r["status"] == "invalid_key" and r["key_present"] is False
    assert "bad acct!" not in json.dumps(bad_account)


def test_disabled_and_no_usable_model_are_distinct_next_steps():
    plan = free_onboard.build_plan(
        cfg(
            groq=stanza("groq", enabled=False),
            gemini=stanza("gemini", models=[{"id": "paid-model", "free": True, "paid": True}]),
            nvidia=stanza("nvidia", models=[{"id": "not-allowlisted", "free": True}]),
        ),
        env={"GROQ_API_KEY": CANARY, "GEMINI_API_KEY": CANARY, "NVIDIA_API_KEY": CANARY},
        env_file={},
    )
    assert row(plan, "groq")["status"] == "disabled"
    assert row(plan, "groq")["key_present"] is True  # key there, stanza off
    assert "enabled = true" in row(plan, "groq")["next_step"]
    assert row(plan, "gemini")["status"] == "no_usable_model"
    assert row(plan, "gemini")["models_usable"] == 0
    assert row(plan, "nvidia")["status"] == "no_usable_model"  # FREE_IDS gate
    assert plan["ready"] is False


def test_invalid_key_value_newline_is_flagged_without_echo():
    plan = free_onboard.build_plan(
        cfg(groq=stanza("groq")), env={"GROQ_API_KEY": CANARY + "\nINJECTED=1"},
        env_file={})
    r = row(plan, "groq")
    assert r["status"] == "invalid_key"
    assert r["env_vars"][0]["state"] == "invalid"
    blob = json.dumps(plan) + free_onboard.render_plan(plan)
    assert CANARY not in blob and "INJECTED" not in blob


def test_anonymous_official_stanza_follows_doctor_key_present():
    p = stanza("groq", anonymous=True)
    del p["api_key_env"]
    plan = free_onboard.build_plan(cfg(groq=p), env={}, env_file={})
    assert row(plan, "groq")["status"] == "ready"
    assert row(plan, "groq")["anonymous"] is True


def test_shipped_template_with_no_keys_is_not_ready_but_zero_cost_clean():
    template = tomllib.loads((REPO / "megacook/config.toml").read_text(encoding="utf-8"))
    plan = free_onboard.build_plan(template, env={}, env_file={})
    assert plan["zero_cost_ok"] is True
    assert plan["ready"] is False
    assert row(plan, "nvidia")["status"] == "disabled"
    assert row(plan, "groq")["status"] == "missing_key"
    assert row(plan, "opencode-go")["status"] == "excluded_non_zero_cost"
    # Every env name the plan mentions comes from the guide.
    mentioned = {v["name"] for r in plan["providers"] for v in r["env_vars"]}
    assert mentioned <= set(freekeys.env_var_names())


# -- £0 only: paid / non-zero-cost excluded and flagged ----------------------

def test_opencode_go_is_excluded_from_zero_cost_plan_even_when_ready():
    plan = free_onboard.build_plan(
        cfg(**{"opencode-go": stanza("opencode-go")}),
        env={"OPENCODE_GO_API_KEY": CANARY}, env_file={})
    r = row(plan, "opencode-go")
    assert r["zero_cost"] is False
    assert r["status"] == "excluded_non_zero_cost"
    assert plan["ready"] is False and plan["ready_providers"] == []
    assert plan["zero_cost_ok"] is False  # enabled non-zero-cost lane flagged
    assert all(s["provider"] != "opencode-go" for s in plan["next_steps"])
    assert any("opencode-go" in w for w in plan["warnings"])
    assert CANARY not in json.dumps(plan)


def test_paid_and_unknown_enabled_providers_are_flagged_not_counted():
    plan = free_onboard.build_plan(
        {"providers": {
            "groq": stanza("groq"),
            "nous": {"enabled": True, "api_key_env": "NOUS_API_KEY",
                     "models": [{"id": "x:free", "free": True}]},
            "mystery-paid": {"enabled": True, "api_key_env": "MYSTERY_API_KEY",
                             "models": [{"id": "x", "free": True}]},
        }},
        env={"GROQ_API_KEY": CANARY, "NOUS_API_KEY": CANARY}, env_file={})
    assert plan["ready_providers"] == ["groq"]
    assert plan["zero_cost_ok"] is False and plan["ok"] is False
    excluded = {e["provider"]: e for e in plan["excluded"]}
    assert excluded["nous"]["reason"] == "paid_provider"
    assert excluded["mystery-paid"]["reason"] == "not_on_free_allowlist"
    assert "NOUS_API_KEY" in plan["unaccounted_api_key_names"]
    assert CANARY not in json.dumps(plan)


def test_disabled_paid_stanza_is_tolerated_like_doctor():
    plan = free_onboard.build_plan(
        {"providers": {"groq": stanza("groq"), "nous": {"enabled": False}}},
        env={"GROQ_API_KEY": CANARY}, env_file={})
    assert plan["zero_cost_ok"] is True and plan["ok"] is True
    assert plan["excluded"][0]["provider"] == "nous"
    assert plan["excluded"][0]["enabled"] is False


def test_unaccounted_paid_key_name_in_env_breaks_zero_cost():
    plan = free_onboard.build_plan(
        cfg(groq=stanza("groq")),
        env={"GROQ_API_KEY": CANARY, "OPENAI_API_KEY": CANARY, "GH_TOKEN": CANARY},
        env_file={})
    assert plan["unaccounted_api_key_names"] == ["OPENAI_API_KEY"]
    assert plan["zero_cost_ok"] is False and plan["ok"] is False
    assert CANARY not in json.dumps(plan) + free_onboard.render_plan(plan)


def test_extra_provider_is_flagged_not_counted_and_not_verified():
    plan = free_onboard.build_plan(
        {"providers": {"groq": stanza("groq"),
                       "ovh": {"enabled": True, "anonymous": True,
                               "base_url": "https://example.invalid/v1",
                               "models": [{"id": "Mistral-Small-3.2-24B-Instruct-2506",
                                           "free": True}]}},
         "extra_providers": {"ovh": "https://example.invalid/v1"}},
        env={"GROQ_API_KEY": CANARY}, env_file={})
    assert plan["ready_providers"] == ["groq"]  # extra lane not counted here
    assert plan["excluded"] == [
        {"provider": "ovh", "reason": "extra_provider_not_in_guide", "enabled": True}]
    assert any("ovh" in w and "doctor" in w for w in plan["warnings"])
    assert "example.invalid" not in json.dumps(plan)


def test_wrong_base_url_is_invalid_endpoint_without_echo():
    p = stanza("groq", base_url="https://evil.example/" + CANARY)
    plan = free_onboard.build_plan(cfg(groq=p), env={"GROQ_API_KEY": CANARY}, env_file={})
    r = row(plan, "groq")
    assert r["status"] == "invalid_endpoint"
    assert plan["ready"] is False and plan["zero_cost_ok"] is False
    blob = json.dumps(plan) + free_onboard.render_plan(plan)
    assert CANARY not in blob and "evil.example" not in blob


def test_custom_env_name_is_checked_but_only_guide_names_are_printed():
    p = stanza("groq", api_key_env="MY_GROQ_KEY")
    plan = free_onboard.build_plan(cfg(groq=p), env={"MY_GROQ_KEY": CANARY}, env_file={})
    r = row(plan, "groq")
    assert r["status"] == "ready" and r["key_present"] is True
    assert r["env_vars"][0]["name"] == "GROQ_API_KEY"  # guide name printed
    assert r["nonstandard_env_name"] is True
    assert "MY_GROQ_KEY" not in json.dumps(plan)
    assert any("groq" in w for w in plan["warnings"])


# -- malformed config fails closed, never echoing ----------------------------

@pytest.mark.parametrize("bad", [
    None,
    [],
    "providers",
    {},
    {"providers": []},
    {"providers": {"groq": "yes"}},
    {"providers": {"groq": stanza("groq", enabled="yes")}},
    {"providers": {"groq": stanza("groq", anonymous="yes")}},
    {"providers": {"groq": stanza("groq", api_key_env=CANARY)}},
    {"providers": {"groq": stanza("groq", api_key_env="lowercase")}},
    {"providers": {"groq": stanza("groq", models="free-model")}},
    {"providers": {"groq": stanza("groq", models=[CANARY])}},
    {"providers": {"groq": stanza("groq", anonymous=True)}},  # + api_key_env
    {"providers": {"groq": stanza("groq")}, "extra_providers": []},
    {"providers": {CANARY: {"enabled": True}}},
])
def test_malformed_config_fails_closed_without_echo(bad):
    with pytest.raises(free_onboard.FreeOnboardError) as exc:
        free_onboard.build_plan(bad, env={"GROQ_API_KEY": CANARY}, env_file={})
    assert CANARY not in str(exc.value)


@pytest.mark.parametrize("bad_env", [[], "GROQ_API_KEY", 42])
def test_malformed_env_mapping_fails_closed(bad_env):
    with pytest.raises(free_onboard.FreeOnboardError):
        free_onboard.build_plan(cfg(groq=stanza("groq")), env=bad_env, env_file={})


def test_hostile_env_values_never_echo_and_do_not_crash():
    class Exploding:
        def __str__(self):
            raise RuntimeError(CANARY)

    plan = free_onboard.build_plan(
        cfg(groq=stanza("groq"), gemini=stanza("gemini")),
        env={"GROQ_API_KEY": Exploding(), "GEMINI_API_KEY": b"bytes-" + CANARY.encode()},
        env_file={})
    assert row(plan, "groq")["status"] == "invalid_key"
    assert row(plan, "gemini")["status"] == "invalid_key"  # non-string value
    assert CANARY not in json.dumps(plan) + free_onboard.render_plan(plan)


def test_render_plan_withholds_injected_strings():
    plan = free_onboard.build_plan(cfg(groq=stanza("groq")), env={}, env_file={})
    tampered = copy.deepcopy(plan)
    tampered["providers"][0]["provider"] = CANARY
    tampered["providers"][0]["label"] = CANARY
    tampered["next_steps"][0]["signup"] = "https://evil.example/" + CANARY
    tampered["next_steps"][0]["action"] = CANARY
    tampered["warnings"] = [CANARY]
    text = free_onboard.render_plan(tampered)
    assert CANARY not in text and "evil.example" not in text


def test_no_network_and_input_config_is_not_mutated(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("free_onboard must not touch the network")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    original = cfg(groq=stanza("groq"))
    snapshot = copy.deepcopy(original)
    plan = free_onboard.build_plan(original, env={}, env_file={})
    assert original == snapshot
    assert "groq" in free_onboard.render_plan(plan)


def test_main_reads_template_offline_and_reports_names_only(capsys):
    rc = free_onboard.main([], config_file=str(REPO / "megacook/config.toml"),
                           env={"GROQ_API_KEY": CANARY}, env_file={})
    out = capsys.readouterr().out
    assert rc == 0
    assert "groq" in out and "GROQ_API_KEY" in out
    assert "OPENROUTER_API_KEY" in out  # next signup step
    assert CANARY not in out

    rc = free_onboard.main(["--json"], config_file=str(REPO / "megacook/config.toml"),
                           env={}, env_file={})
    out = capsys.readouterr().out
    assert rc == 1  # nothing ready yet
    assert json.loads(out)["ready"] is False

    assert free_onboard.main(["--bogus"], env={}, env_file={}) == 2


def test_blank_env_value_falls_through_to_env_file_like_doctor():
    plan = free_onboard.build_plan(
        cfg(groq=stanza("groq")), env={"GROQ_API_KEY": "   "},
        env_file={"GROQ_API_KEY": CANARY})
    assert row(plan, "groq")["status"] == "ready"
    assert row(plan, "groq")["env_vars"][0]["source"] == "env-file"
    assert CANARY not in json.dumps(plan)


def test_main_malformed_config_file_fails_closed_without_echo(tmp_path, capsys):
    bad = tmp_path / "config.toml"
    bad.write_text(f'[providers.groq]\napi_key_env = "{CANARY}\n', encoding="utf-8")
    rc = free_onboard.main([], config_file=str(bad), env={}, env_file={})
    captured = capsys.readouterr()
    assert rc == 1
    assert CANARY not in captured.out + captured.err
