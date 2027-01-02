"""Offline data-egress map: every configured destination, fail-closed verdicts.

The map composes config.validate, privacy classification, hooks.secret_names,
secgate.attempts and sendguard address normalisation. It must never send,
spawn, or reveal a secret value / hook command / owner address: env-var
names only.
"""
import copy
import json
import socket
import subprocess
import urllib.request

import pytest

from megacook.data_egress import (
    DATA_CLASSES,
    EgressError,
    build_egress_map,
    classify_payload,
    egress_verdict,
)

ENV_NAMES = ["GROQ_API_KEY", "OPENROUTER_API_KEY", "MEGACOOK_OWNER_EMAIL"]


def _map(cfg, **kw):
    kw.setdefault("env_names", ENV_NAMES)
    kw.setdefault("kill_switch", False)
    return build_egress_map(cfg, **kw)


def test_map_lists_every_configured_destination(cfg):
    cfg["alert"]["hook"] = "curl https://hooks.example.invalid/SECRETTOKEN"
    cfg["heartbeat"].update(enabled=True, transport="http",
                            peer_url="https://peer.example.invalid:8788",
                            on_peer_down="notify-down", takeover_command="")
    cfg["autoscaler"]["adapter"] = {
        "type": "http", "plugin": "",
        "queue_depth": {"url": "https://adapter.example.invalid/q?token=SECRET",
                        "token_env": "ADAPTER_TOKEN"},
        "current_workers": {"url": "", "token_env": ""},
        "set_workers": {"url": "https://adapter.example.invalid/set",
                        "token_env": "ADAPTER_TOKEN"},
    }
    cfg["opencode_workers"]["models"] = ["opencode/some-free"]
    m = _map(cfg)
    ids = set(m.ids())
    for provider in cfg["providers"]:
        assert f"provider:{provider}" in ids
    assert {
        "secgate:groq", "secgate:nvidia", "secgate:cloudflare",
        "freewatch:openrouter", "freewatch:nvidia", "freewatch:gemini",
        "freewatch:zen", "heartbeat:peer", "hook:alert",
        "hook:heartbeat-on-peer-down", "hook:heartbeat-takeover",
        "autoscaler:adapter-queue_depth", "autoscaler:adapter-current_workers",
        "autoscaler:adapter-set_workers", "opencode-worker:opencode/some-free",
        "sendguard:owner",
    } <= ids
    assert len(ids) == len(m.destinations)  # no duplicate ids
    # Hook commands and URL credentials/query secrets are never echoed.
    blob = json.dumps(m.to_dict())
    assert "SECRETTOKEN" not in blob and "token=SECRET" not in blob
    assert "curl" not in blob
    assert m.get("autoscaler:adapter-queue_depth").endpoint == \
        "https://adapter.example.invalid/q"
    assert m.get("autoscaler:adapter-queue_depth").env_names == ("ADAPTER_TOKEN",)
    # Dry-run autoscaler: reads may run, set_workers may not.
    assert m.get("autoscaler:adapter-queue_depth").enabled is True
    assert m.get("autoscaler:adapter-set_workers").enabled is False
    assert m.get("hook:heartbeat-takeover").enabled is False
    assert m.get("heartbeat:peer").allowed_classes == ("operational",)


def test_provider_classes_private_providers_and_no_personal(cfg):
    cfg["security"]["private_providers"] = ["groq"]
    m = _map(cfg)
    groq = m.get("provider:groq")
    assert groq.enabled and groq.leaves_machine
    assert groq.env_names == ("GROQ_API_KEY",)
    assert "private_redacted" in groq.allowed_classes
    assert "private" not in groq.allowed_classes
    assert "local_only" not in groq.allowed_classes
    # A provider not on the private allowlist never takes private payloads.
    assert "private_redacted" not in m.get("provider:openrouter").allowed_classes
    # no_personal_context lanes take only labelled public payloads.
    cohere = m.get("provider:cohere")
    assert cohere.allowed_classes == ("public_labelled",)
    assert cohere.enabled is False  # ships disabled
    assert not m.verdict("provider:cohere", "public_labelled").allowed
    assert not m.verdict("provider:groq", "public").allowed is False
    assert m.verdict("provider:groq", "private_redacted").allowed
    assert not m.verdict("provider:openrouter", "private_redacted").allowed
    assert not m.verdict("provider:groq", "operational").allowed


def test_private_and_local_only_blocked_from_all_egress(cfg):
    cfg["security"]["private_providers"] = ["groq"]
    cfg["alert"]["hook"] = "notify"
    m = _map(cfg)
    for dest in m.destinations:
        for cls in ("private", "local_only", "credential"):
            v = m.verdict(dest.id, cls)
            assert not v.allowed, (dest.id, cls)
            assert v.reasons
    assert set(DATA_CLASSES) >= {"public", "public_labelled", "private",
                                 "private_redacted", "local_only",
                                 "operational", "credential"}


def test_unknown_destination_and_class_blocked(cfg):
    m = _map(cfg)
    assert not m.verdict("provider:evil", "public").allowed
    assert not m.verdict("https://evil.example.invalid", "public").allowed
    assert not m.verdict("provider:groq", "top_secret").allowed
    assert not m.verdict(None, "public").allowed
    assert not m.verdict("provider:groq", None).allowed
    assert m.get("provider:evil") is None


def test_kill_switch_blocks_everything(cfg):
    m = _map(cfg, kill_switch=True)
    assert m.kill_switch_active is True
    for dest in m.destinations:
        for cls in dest.allowed_classes:
            assert not m.verdict(dest.id, cls).allowed, dest.id


def test_env_names_only_and_secgate_freewatch_presence(cfg, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-live-SECRETVALUE")
    m = _map(cfg, env_names=["GROQ_API_KEY"])
    blob = json.dumps(m.to_dict())
    assert "SECRETVALUE" not in blob
    assert "GROQ_API_KEY" in blob
    assert m.get("secgate:groq").enabled is True
    assert m.get("secgate:groq").models  # gpt-oss routes listed
    assert m.get("secgate:groq").allowed_classes == ("checkpoint_artifact",)
    assert m.get("secgate:nvidia").enabled is False
    assert m.get("secgate:cloudflare").enabled is False
    assert m.get("freewatch:openrouter").enabled is True   # keyless catalogue
    assert m.get("freewatch:nvidia").enabled is False      # key name absent
    # No env_names supplied: keyed routes fail closed, never read os.environ.
    m2 = build_egress_map(cfg, kill_switch=False)
    assert m2.get("secgate:groq").enabled is False
    assert m2.get("freewatch:nvidia").enabled is False
    assert "GROQ_API_KEY" in m2.secret_env_names
    assert "MEGACOOK_HEARTBEAT_SECRET" in m2.secret_env_names


def test_sendguard_owner_address_never_echoed(cfg):
    cfg["sendguard"]["owner_email"] = "owner@example.invalid"
    m = _map(cfg, env_names=[])
    owner = m.get("sendguard:owner")
    assert owner.enabled is True
    assert owner.allowed_classes == ("owner_message",)
    assert owner.env_names == ("MEGACOOK_OWNER_EMAIL",)
    assert "owner@example.invalid" not in json.dumps(m.to_dict())
    assert m.verdict("sendguard:owner", "owner_message").allowed
    assert not m.verdict("sendguard:owner", "public").allowed
    # Corrupt owner address fails closed instead of mapping a bad destination.
    cfg["sendguard"]["owner_email"] = "not-an-address"
    with pytest.raises(EgressError):
        _map(cfg)


def test_classify_and_check_payload(cfg):
    cfg["security"]["private_providers"] = ["groq"]
    cfg["security"]["private_markers"] = ["zebra-marker"]
    m = _map(cfg)
    public = {"model": "auto", "messages": [
        {"role": "user", "content": "explain quicksort"}]}
    labelled = {"model": "auto", "metadata": {"content_source": "code"},
                "messages": [{"role": "user", "content": "explain quicksort"}]}
    private = {"model": "auto", "metadata": {"trust": "private"},
               "messages": [{"role": "user", "content": "explain quicksort"}]}
    marked = {"model": "auto", "messages": [
        {"role": "user", "content": "my zebra-marker details"}]}
    local_only = {"model": "auto", "messages": [
        {"role": "user", "content": "my medical record and diagnosis"}]}
    assert classify_payload(cfg, public) == "public"
    assert classify_payload(cfg, labelled) == "public_labelled"
    assert classify_payload(cfg, private) == "private"
    # An explicit private marker is local-only in privacy.local_only_private.
    assert classify_payload(cfg, marked) == "local_only"
    assert not m.check_payload("provider:groq", marked, redacted=True).allowed
    assert classify_payload(cfg, local_only) == "local_only"
    assert m.check_payload("provider:groq", public).allowed
    assert m.check_payload("provider:groq", labelled).allowed
    # Raw private never egresses; the masked payload may go only to the
    # private allowlist; local-only stays blocked even when redacted.
    assert not m.check_payload("provider:groq", private).allowed
    assert m.check_payload("provider:groq", private, redacted=True).allowed
    assert not m.check_payload(
        "provider:openrouter", private, redacted=True).allowed
    assert not m.check_payload("provider:groq", local_only, redacted=True).allowed
    assert not m.check_payload("provider:evil", public).allowed
    assert not m.check_payload("provider:groq", "not-a-body").allowed
    assert not m.check_payload("provider:groq", None).allowed


def test_corrupt_config_fails_closed(cfg):
    bad = copy.deepcopy(cfg)
    bad["providers"]["evil"] = {"enabled": True,
                                "base_url": "https://evil.example.invalid",
                                "api_key_env": "EVIL_KEY", "models": []}
    with pytest.raises(EgressError):
        _map(bad)
    bad = copy.deepcopy(cfg)
    bad["security"]["private_providers"] = ["cohere"]  # cannot take private
    with pytest.raises(EgressError):
        _map(bad)
    bad = copy.deepcopy(cfg)
    bad["autoscaler"]["adapter"] = {
        "type": "http", "plugin": "",
        "queue_depth": {"url": "https://user:pw@adapter.example.invalid/q",
                        "token_env": "not a name!"},
        "current_workers": {"url": "", "token_env": ""},
        "set_workers": {"url": "", "token_env": ""},
    }
    with pytest.raises(EgressError):
        _map(bad)
    bad = copy.deepcopy(cfg)
    bad["security"]["private_patterns"] = ["(["]  # does not compile
    with pytest.raises(EgressError):
        _map(bad)
    bad = copy.deepcopy(cfg)
    bad["autoscaler"]["adapter"] = {
        "type": "http", "plugin": "",
        "queue_depth": {"url": "http://adapter.example.invalid/q",
                        "token_env": "ADAPTER_TOKEN"},
        "current_workers": {"url": "", "token_env": ""},
        "set_workers": {"url": "", "token_env": ""},
    }
    with pytest.raises(EgressError):  # bearer token would go in clear
        _map(bad)
    for corrupt in (None, [], "cfg", {"providers": []}):
        with pytest.raises(EgressError):
            build_egress_map(corrupt, kill_switch=False)
    with pytest.raises(EgressError):
        _map(cfg, env_names="GROQ_API_KEY")  # a bare string is not a name list
    with pytest.raises(EgressError):
        _map(cfg, env_names=["GROQ_API_KEY", "bad name"])
    with pytest.raises(EgressError):
        _map(cfg, kill_switch="yes")


def test_map_sends_and_spawns_nothing(cfg, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("egress map must not send or spawn")
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    cfg["alert"]["hook"] = "notify"
    m = _map(cfg)
    assert m.verdict("provider:groq", "public").allowed
    assert egress_verdict(cfg, "provider:groq", "public",
                          env_names=ENV_NAMES, kill_switch=False).allowed
    assert not egress_verdict(cfg, "provider:groq", "private",
                              env_names=ENV_NAMES, kill_switch=False).allowed


def test_local_lane_is_not_egress(cfg):
    cfg["local_models"] = {"enabled": True, "policy": "fallback",
                           "endpoints": ["http://127.0.0.1:11434/v1"],
                           "models": ["llama3.1:8b"]}
    cfg["security"]["private_providers"] = ["local"]
    m = _map(cfg)
    local = m.get("provider:local")
    assert local is not None and local.enabled
    assert local.leaves_machine is False
    assert local.env_names == ()
    assert "private_redacted" in local.allowed_classes
    assert not m.verdict("provider:local", "local_only").allowed
    assert not m.verdict("provider:local", "private").allowed
