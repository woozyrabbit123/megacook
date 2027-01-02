"""Offline free-key rotation plan (megacook.key_rotation).

Composes freekeys (guide/env names), config (free allowlist / check_free)
and secgate (which providers carry the security gate) into a one-at-a-time
rotation order with verification steps.  Env-var NAMES only: a planted
secret value must never appear in the plan, its repr, its dict or its text.
"""
import copy
import json
import socket
import tomllib
import urllib.request
from pathlib import Path

import pytest

from megacook import config, freekeys, key_rotation

REPO = Path(__file__).resolve().parents[1]
SECRET = "PLANTED-SECRET-VALUE-9f8e7d6c"


def template_cfg():
    raw = tomllib.loads((REPO / "megacook/config.toml").read_text(encoding="utf-8"))
    return config.validate(raw)


def all_present():
    return set(freekeys.env_var_names())


# -- order, tiers, £0 confirmation -------------------------------------------

def test_all_present_order_tiers_and_free_confirmation():
    plan = key_rotation.build_rotation_plan(template_cfg(), present=all_present())
    # Enabled non-secgate first, then enabled secgate carriers (one at a
    # time so the gate keeps a route), then disabled-but-present keys.
    assert plan.rotation_order == (
        "openrouter", "gemini", "groq", "cloudflare", "nvidia", "cohere", "zai")
    assert plan.free_only_confirmed is True
    assert plan.secgate_routes == ("groq", "nvidia", "cloudflare")
    by_name = {e.provider: e for e in plan.entries}
    assert [by_name[p].order for p in plan.rotation_order] == list(range(1, 8))
    # OpenCode Go is a flat subscription, not £0: never in the rotation order.
    go = by_name["opencode-go"]
    assert go.order is None and go.status == "excluded-not-free"
    assert go.free_only is False
    assert "opencode-go" not in plan.rotation_order
    text = key_rotation.render_rotation_plan(plan)
    assert "£0" in text and "OPENROUTER_API_KEY" in text
    assert "opencode-go" in text  # named as excluded, not silently dropped


def test_selection_subset_ordered_by_tier_not_input_order():
    plan = key_rotation.build_rotation_plan(
        template_cfg(), present=all_present(), providers=["groq", "openrouter"])
    assert plan.rotation_order == ("openrouter", "groq")
    assert [e.provider for e in plan.entries] == ["openrouter", "groq"]


def test_no_cfg_plan_from_present_names():
    plan = key_rotation.build_rotation_plan(
        present={"GROQ_API_KEY", "OPENROUTER_API_KEY"})
    assert plan.rotation_order == ("openrouter", "groq")
    by_name = {e.provider: e for e in plan.entries}
    assert by_name["gemini"].status == "provision-missing-key"
    assert by_name["gemini"].missing_env == ("GEMINI_API_KEY",)
    assert by_name["groq"].enabled is None  # unknown without a config
    assert plan.free_only_confirmed is True


def test_missing_and_partial_keys_are_not_rotated():
    present = {"CLOUDFLARE_API_TOKEN"}  # account id missing -> partial
    plan = key_rotation.build_rotation_plan(template_cfg(), present=present)
    by_name = {e.provider: e for e in plan.entries}
    cf = by_name["cloudflare"]
    assert cf.status == "rotate-partial"
    assert cf.present_env == ("CLOUDFLARE_API_TOKEN",)
    assert cf.missing_env == ("CLOUDFLARE_ACCOUNT_ID",)
    assert plan.rotation_order == ("cloudflare",)
    assert by_name["groq"].status == "provision-missing-key"
    assert by_name["groq"].order is None
    # Token without account id carries no secgate route at all.
    assert cf.secgate_route is False and plan.secgate_routes == ()
    assert any("CLOUDFLARE_ACCOUNT_ID is missing" in s for s in cf.steps)
    # Sole secgate route: the plan must say the gate blocks if it is revoked
    # before the replacement verifies.
    sole = key_rotation.build_rotation_plan(
        template_cfg(), present={"GROQ_API_KEY"})
    groq = {e.provider: e for e in sole.entries}["groq"]
    assert groq.sole_secgate_route is True
    assert any("sole" in s and "secgate" in s for s in groq.steps)


def test_nothing_to_rotate_is_not_a_free_confirmation():
    plan = key_rotation.build_rotation_plan(template_cfg(), present=set())
    assert plan.rotation_order == ()
    assert plan.free_only_confirmed is False
    assert plan.secgate_routes == ()


def test_only_subscription_provider_selected_is_not_free():
    plan = key_rotation.build_rotation_plan(
        template_cfg(), present=all_present(), providers=["opencode-go"])
    assert plan.rotation_order == ()
    assert plan.free_only_confirmed is False


def test_guide_provider_absent_from_cfg_is_reported_not_silent():
    cfg = template_cfg()
    del cfg["providers"]["zai"]
    plan = key_rotation.build_rotation_plan(cfg, present=all_present())
    assert plan.not_configured == ("zai",)
    assert "zai" not in {e.provider for e in plan.entries}
    assert "zai" in key_rotation.render_rotation_plan(plan)


def test_anonymous_extra_provider_is_excluded_keyless():
    cfg = template_cfg()
    cfg["providers"]["local"] = {"enabled": True, "anonymous": True, "models": []}
    plan = key_rotation.build_rotation_plan(cfg, present=all_present())
    assert ("local", "keyless") in [(p, r.split()[0]) for p, r in plan.excluded]


# -- steps: create, install, verify, only then revoke -------------------------

def test_steps_verify_before_revoke_and_cohere_caution():
    plan = key_rotation.build_rotation_plan(template_cfg(), present=all_present())
    by_name = {e.provider: e for e in plan.entries}
    steps = by_name["groq"].steps
    joined = "\n".join(steps)
    assert "GROQ_API_KEY" in joined
    assert "doctor" in joined
    revoke_at = next(i for i, s in enumerate(steps) if "revoke" in s.lower())
    verify_at = next(i for i, s in enumerate(steps) if "verify" in s.lower())
    assert verify_at < revoke_at
    assert any("billing" in s.lower() for s in steps)
    # Cohere trial terms: one key only, never rotate to circumvent limits.
    cohere = "\n".join(by_name["cohere"].steps).lower()
    assert "circumvent" in cohere and "one key" in cohere
    assert plan.verification_steps
    assert any("secgate" in s for s in plan.verification_steps)


def test_plan_dict_is_json_safe_and_names_only():
    plan = key_rotation.build_rotation_plan(template_cfg(), present=all_present())
    data = plan.to_dict()
    assert json.loads(json.dumps(data))["rotation_order"][0] == "openrouter"
    assert data["free_only_confirmed"] is True
    entry = next(e for e in data["entries"] if e["provider"] == "cloudflare")
    assert entry["present_env"] == ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]
    assert entry["missing_env"] == []


# -- secrets never echoed ------------------------------------------------------

def test_env_mapping_secret_values_never_echoed():
    env = {name: SECRET for name in freekeys.env_var_names()}
    env["UNRELATED_API_KEY"] = SECRET
    plan = key_rotation.build_rotation_plan(template_cfg(), present=env)
    blob = repr(plan) + json.dumps(plan.to_dict()) \
        + key_rotation.render_rotation_plan(plan)
    assert SECRET not in blob
    assert plan.rotation_order  # presence was still detected


def test_whitespace_value_counts_as_missing():
    plan = key_rotation.build_rotation_plan(
        present={"GROQ_API_KEY": "   ", "OPENROUTER_API_KEY": SECRET})
    by_name = {e.provider: e for e in plan.entries}
    assert by_name["groq"].status == "provision-missing-key"
    assert SECRET not in repr(plan)


def test_default_presence_reads_process_env_names_only(monkeypatch):
    for name in freekeys.env_var_names():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    plan = key_rotation.build_rotation_plan()
    assert plan.rotation_order == ("groq",)
    assert SECRET not in repr(plan) + key_rotation.render_rotation_plan(plan)


def test_inputs_not_mutated_and_no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("key rotation plan must be offline")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    cfg = template_cfg()
    before = copy.deepcopy(cfg)
    env = {"GROQ_API_KEY": SECRET}
    plan = key_rotation.build_rotation_plan(cfg, present=env)
    key_rotation.render_rotation_plan(plan)
    assert cfg == before and env == {"GROQ_API_KEY": SECRET}


# -- fail closed: missing / unknown / drift ------------------------------------

@pytest.mark.parametrize("providers", [
    ["no-such-provider"], ["groq", "groq"], [], "groq", [SECRET], [123],
])
def test_bad_provider_selection_fails_closed_without_echo(providers):
    with pytest.raises(ValueError) as exc:
        key_rotation.build_rotation_plan(
            template_cfg(), present=all_present(), providers=providers)
    assert SECRET not in str(exc.value)


def test_selected_provider_missing_from_cfg_fails_closed():
    cfg = template_cfg()
    del cfg["providers"]["gemini"]
    with pytest.raises(ValueError):
        key_rotation.build_rotation_plan(
            cfg, present=all_present(), providers=["gemini"])


@pytest.mark.parametrize("present", [
    {"UNKNOWN_API_KEY"}, {SECRET}, "GROQ_API_KEY", {123}, {"groq_api_key"},
])
def test_bad_present_names_fail_closed_without_echo(present):
    with pytest.raises(ValueError) as exc:
        key_rotation.build_rotation_plan(present=present)
    assert SECRET not in str(exc.value)


def test_non_string_env_value_fails_closed_without_echo():
    with pytest.raises(ValueError) as exc:
        key_rotation.build_rotation_plan(present={"GROQ_API_KEY": 12345})
    assert "12345" not in str(exc.value)


@pytest.mark.parametrize("cfg", [123, {}, {"providers": {}}, {"providers": []},
                                 {"providers": {"groq": "x"}}])
def test_malformed_cfg_fails_closed(cfg):
    with pytest.raises(ValueError):
        key_rotation.build_rotation_plan(cfg, present=set())


def test_enabled_paid_provider_fails_closed():
    cfg = template_cfg()
    cfg["providers"]["nous"] = {"enabled": True, "api_key_env": "NOUS_API_KEY"}
    with pytest.raises(ValueError):
        key_rotation.build_rotation_plan(cfg, present=all_present())


def test_disabled_paid_provider_is_excluded_not_rotated():
    cfg = template_cfg()
    cfg["providers"]["nous"] = {"enabled": False, "api_key_env": "NOUS_API_KEY"}
    plan = key_rotation.build_rotation_plan(cfg, present=all_present())
    assert "nous" not in plan.rotation_order
    assert any(p == "nous" for p, _ in plan.excluded)
    assert plan.free_only_confirmed is True


def test_unknown_cfg_provider_with_a_key_fails_closed():
    cfg = template_cfg()
    cfg["providers"]["mystery"] = {"enabled": True, "api_key_env": "MYSTERY_API_KEY"}
    with pytest.raises(ValueError):
        key_rotation.build_rotation_plan(cfg, present=all_present())


def test_api_key_env_drift_fails_closed():
    cfg = template_cfg()
    cfg["providers"]["groq"]["api_key_env"] = "OTHER_API_KEY"
    with pytest.raises(ValueError):
        key_rotation.build_rotation_plan(cfg, present=all_present())


def test_base_url_drift_fails_closed():
    cfg = template_cfg()
    cfg["providers"]["groq"]["base_url"] = "https://example.invalid/v1"
    with pytest.raises(ValueError):
        key_rotation.build_rotation_plan(cfg, present=all_present())


def test_non_free_model_fails_closed_without_echo():
    cfg = template_cfg()
    cfg["providers"]["groq"]["models"] = [
        {"id": SECRET, "free": False, "rpm": 1, "daily": 1}]
    with pytest.raises(ValueError) as exc:
        key_rotation.build_rotation_plan(cfg, present=all_present())
    assert SECRET not in str(exc.value)


def test_forged_plan_render_fails_closed_without_echo():
    entry = key_rotation.ProviderRotation(
        provider=SECRET, order=1, status="rotate", enabled=True,
        key_env="GROQ_API_KEY", account_env="", present_env=("GROQ_API_KEY",),
        missing_env=(), free_only=True, secgate_route=False,
        sole_secgate_route=False, signup="https://example.invalid",
        label=SECRET, steps=(SECRET,))
    plan = key_rotation.RotationPlan(
        entries=(entry,), rotation_order=(SECRET,),
        free_only_confirmed=True, secgate_routes=())
    with pytest.raises(ValueError) as exc:
        key_rotation.render_rotation_plan(plan)
    assert SECRET not in str(exc.value)
