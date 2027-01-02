"""Offline privacy-aware route selection (chocolate).

Route selection, not verdict-only: private work is forced onto the
literal-loopback local lane with every cloud lane excluded with a reason,
public work gets free cloud+local candidates in routing order, and the
task text itself is never echoed (hash/size preview only).
"""
import copy
import hashlib
import json

import pytest

from megacook.config import validate
from megacook.privacy_route import plan_privacy_route

SECRET = "my health has been bad since the tribunal hearing ZZQSECRET"
PUBLIC_CODE = "def add(a, b):\n    return a + b\n"


@pytest.fixture(autouse=True)
def _no_env_kill_switch(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


def make_cfg(tmp_path, policy="fallback"):
    return {
        "providers": {
            "groq": {
                "enabled": True,
                "base_url": "https://api.groq.com/openai/v1",
                "models": [
                    {"id": "openai/gpt-oss-120b", "free": True,
                     "max_output_tokens": 2048},
                    {"id": "openai/paid-9000", "free": False},
                    {"id": "openai/paid-flag", "free": True, "paid": True},
                ],
            },
            "openrouter": {
                "enabled": True,
                "base_url": "https://openrouter.ai/api/v1",
                "models": [
                    {"id": "acme/model-1:free", "free": True},
                    {"id": "acme/model-1", "free": True},
                ],
            },
            "nous": {
                "enabled": True,
                "base_url": "https://example.invalid/v1",
                "models": [{"id": "acme/model-1:free", "free": True}],
            },
        },
        "local_models": {
            "enabled": True,
            "policy": policy,
            "endpoints": ["http://127.0.0.1:11434/v1"],
            "models": ["llama3.1:8b", "qwen2.5-coder:7b"],
            "max_concurrency": 2,
            "queue_timeout_seconds": 5,
            "timeout_seconds": 120,
        },
        "security": {
            "kill_switch_path": str(tmp_path / "kill-switch"),
            "private_providers": ["local", "groq"],
            "private_patterns": [],
            "private_markers": [],
            "redact_denylist": [],
        },
        "routing": {
            "enabled": True,
            "long_context_chars": 12000,
            "prefer": {"code": ["openrouter/acme/model-1:free"]},
        },
    }


def pairs(plan):
    return [(c["provider"], c["model"]) for c in plan["candidates"]]


def excluded(plan):
    return {(e["provider"], e["model"]): e["reason"] for e in plan["excluded"]}


def test_private_forces_local_only_and_never_echoes_text(tmp_path):
    plan = plan_privacy_route(SECRET, make_cfg(tmp_path))
    assert plan["verdict"] == "local_only"
    assert plan["trust"] == "private"
    assert pairs(plan) == [("local", "llama3.1:8b"),
                           ("local", "qwen2.5-coder:7b")]
    assert all(c["lane"] == "local" for c in plan["candidates"])
    ex = excluded(plan)
    # Even a cloud provider allowlisted for private work is excluded here:
    # this flow is local-only, stricter than the router's private lane.
    assert ex[("groq", "openai/gpt-oss-120b")] == "private_local_only"
    assert ex[("openrouter", "acme/model-1:free")] == "private_local_only"
    assert ex[("groq", "openai/paid-9000")] == "not_free"
    assert ex[("groq", "openai/paid-flag")] == "not_free"
    assert ex[("nous", "acme/model-1:free")] == "not_free_allowlisted"
    assert ex[("openrouter", "acme/model-1")] == "not_free_allowlisted"
    blob = json.dumps(plan)
    assert "ZZQSECRET" not in blob and "tribunal" not in blob
    assert plan["preview"]["chars"] == len(SECRET)
    assert len(plan["preview"]["sha256"]) == 64
    lane = plan["local_lane"]
    assert lane["enabled"] is True and lane["endpoints"] == 1
    assert lane["models"] == 2 and lane["max_concurrency"] == 2
    assert lane["candidates"] == 2 and lane["policy"] == "fallback"
    json.dumps(plan)  # JSON-serialisable throughout


def test_private_blocked_when_local_not_private_allowlisted(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["security"]["private_providers"] = ["groq"]
    plan = plan_privacy_route(SECRET, cfg)
    assert plan["verdict"] == "blocked"
    assert plan["candidates"] == []
    assert excluded(plan)[("local", "llama3.1:8b")] == \
        "private_provider_not_allowlisted"


def test_tagged_private_and_denylist_force_local(tmp_path):
    cfg = make_cfg(tmp_path)
    plan = plan_privacy_route("hello there", cfg,
                              headers={"x-megacook-private": "1"})
    assert plan["verdict"] == "local_only"
    cfg["security"]["redact_denylist"] = ["ZZQSECRET"]
    plan = plan_privacy_route("the code word is ZZQSECRET ok", cfg)
    assert plan["verdict"] == "local_only"
    assert "ZZQSECRET" not in json.dumps(plan)
    assert plan["preview"]["redactions"] >= 1
    # Hash is of the redacted text, never of the raw private text.
    raw = hashlib.sha256(b"the code word is ZZQSECRET ok").hexdigest()
    assert plan["preview"]["sha256"] != raw


def test_public_code_ordered_prefer_then_cloud_then_local_fallback(tmp_path):
    plan = plan_privacy_route(PUBLIC_CODE, make_cfg(tmp_path))
    assert plan["verdict"] == "cloud_or_local"
    assert plan["trust"] == "public"
    assert plan["task_class"] == "code"
    assert pairs(plan) == [
        ("openrouter", "acme/model-1:free"),   # routing.prefer first
        ("groq", "openai/gpt-oss-120b"),
        ("local", "llama3.1:8b"),              # fallback policy: local last
        ("local", "qwen2.5-coder:7b"),
    ]
    assert [c["rank"] for c in plan["candidates"]] == [1, 2, 3, 4]


def test_public_prefer_policy_puts_local_first(tmp_path):
    plan = plan_privacy_route(PUBLIC_CODE, make_cfg(tmp_path, policy="prefer"))
    assert pairs(plan)[:2] == [("local", "llama3.1:8b"),
                               ("local", "qwen2.5-coder:7b")]
    assert pairs(plan)[2] == ("openrouter", "acme/model-1:free")


def test_ranked_hint_orders_but_never_resurrects_excluded(tmp_path):
    ranked = [("groq", "openai/paid-9000"), ("nous", "acme/model-1:free"),
              "local/qwen2.5-coder:7b", ("groq", "openai/gpt-oss-120b"),
              ("groq", "openai/gpt-oss-120b"), "garbage", 42, None]
    plan = plan_privacy_route("hello there", make_cfg(tmp_path), ranked=ranked)
    got = pairs(plan)
    assert ("groq", "openai/paid-9000") not in got
    assert all(p != "nous" for p, _ in got)
    assert got.index(("groq", "openai/gpt-oss-120b")) < \
        got.index(("openrouter", "acme/model-1:free"))
    assert len(got) == len(set(got))


def test_training_model_needs_labelled_public_request(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["providers"]["groq"]["models"][0]["training"] = True
    plan = plan_privacy_route(PUBLIC_CODE, cfg)
    assert excluded(plan)[("groq", "openai/gpt-oss-120b")] == \
        "training_data_refused"
    plan = plan_privacy_route(
        PUBLIC_CODE, cfg,
        headers={"x-megacook-content-source": "code"})
    assert ("groq", "openai/gpt-oss-120b") in pairs(plan)


def test_allowed_classes_unknown_provider_and_endpoint_mismatch(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["providers"]["groq"]["allowed_classes"] = ["chat"]
    cfg["providers"]["mystery"] = {
        "enabled": True, "base_url": "https://paid.example/v1",
        "models": [{"id": "m1", "free": True}]}
    cfg["providers"]["openrouter"]["base_url"] = "https://evil.example/v1"
    plan = plan_privacy_route(PUBLIC_CODE, cfg)
    ex = excluded(plan)
    assert ex[("groq", "openai/gpt-oss-120b")] == "task_class_not_allowed"
    assert ex[("mystery", "m1")] == "not_free_allowlisted"
    assert ex[("openrouter", "acme/model-1:free")] == "endpoint_mismatch"
    assert pairs(plan) == [("local", "llama3.1:8b"),
                           ("local", "qwen2.5-coder:7b")]


def test_fake_local_provider_is_cloud_and_mismatch_blocks(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["local_models"] = {"enabled": False}
    cfg["providers"]["local"] = {
        "enabled": True, "base_url": "https://cloud.example/v1",
        "models": [{"id": "llama3.1:8b", "free": True}]}
    cfg["extra_providers"] = {"local": "https://cloud.example/v1"}
    plan = plan_privacy_route(SECRET, cfg)
    assert plan["candidates"] == [] and plan["verdict"] == "blocked"
    assert excluded(plan)[("local", "llama3.1:8b")] == "private_local_only"

    cfg = make_cfg(tmp_path)
    cfg["providers"]["local"] = {
        "enabled": True, "base_url": "https://cloud.example/v1",
        "models": [{"id": "llama3.1:8b", "free": True}]}
    plan = plan_privacy_route(SECRET, cfg)
    assert plan["verdict"] == "blocked" and plan["candidates"] == []
    assert "malformed_config" in plan["errors"]


def test_kill_switch_blocks_everything(tmp_path):
    cfg = make_cfg(tmp_path)
    (tmp_path / "kill-switch").write_text("stop")
    plan = plan_privacy_route(PUBLIC_CODE, cfg)
    assert plan["verdict"] == "blocked" and plan["candidates"] == []
    assert "kill_switch_active" in plan["reasons"]


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(providers=[]),
    lambda c: c["local_models"].update(endpoints=["http://localhost:11434/v1"]),
    lambda c: c["local_models"].update(models=["gpt-oss:120b-cloud"]),
    lambda c: c["security"].update(private_patterns=["(ZZQSECRET"]),
    lambda c: c["security"].update(private_providers="local"),
    lambda c: c["routing"].update(prefer={"code": "groq/openai/gpt-oss-120b"}),
    lambda c: c["routing"].update(long_context_chars=True),
    lambda c: c["routing"].update(long_context_chars="many"),
    lambda c: c.update(adaptive=[]),
    lambda c: c.update(security=[]),
])
def test_malformed_config_fails_closed_without_echo(tmp_path, mutate):
    cfg = make_cfg(tmp_path)
    mutate(cfg)
    plan = plan_privacy_route(SECRET, cfg)
    assert plan["verdict"] == "blocked"
    assert plan["candidates"] == []
    assert "ZZQSECRET" not in json.dumps(plan)


@pytest.mark.parametrize("task,headers", [
    (42, None), (None, None), ("", None), ("   ", None),
    ("hello", [("x-megacook-private", "1")]),
    ({"messages": "nope ZZQSECRET"}, None),
])
def test_malformed_task_or_headers_fail_closed(tmp_path, task, headers):
    plan = plan_privacy_route(task, make_cfg(tmp_path), headers=headers)
    assert plan["verdict"] == "blocked"
    assert plan["candidates"] == []
    assert "ZZQSECRET" not in json.dumps(plan)


def test_body_dict_private_anywhere_and_cfg_not_mutated(tmp_path):
    cfg = make_cfg(tmp_path)
    before = copy.deepcopy(cfg)
    body = {"model": "auto",
            "messages": [{"role": "user", "content": "summarise this"}],
            "metadata": {"note": "contact ZZQSECRET@example.com"}}
    plan = plan_privacy_route(body, cfg)
    assert plan["verdict"] == "local_only"
    assert "ZZQSECRET" not in json.dumps(plan)
    assert cfg == before


def test_long_context_sizing(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["routing"]["long_context_chars"] = 100
    plan = plan_privacy_route("word " * 60, cfg)
    assert plan["task_class"] == "long_context"
    assert plan["local_lane"]["long_context"] is True
    assert plan["local_lane"]["approx_input_tokens"] >= 75


def test_validated_config_integration(cfg):
    cfg["local_models"] = {
        "enabled": True, "policy": "fallback",
        "endpoints": ["http://127.0.0.1:11434/v1"],
        "models": ["llama3.1:8b"],
    }
    cfg["security"]["private_providers"] = ["local"]
    vcfg = validate(cfg)
    plan = plan_privacy_route(SECRET, vcfg)
    assert plan["verdict"] == "local_only"
    assert pairs(plan) == [("local", "llama3.1:8b")]
    assert plan["candidates"][0]["max_output_tokens"] == 8192
    assert all(c["lane"] == "local" for c in plan["candidates"])
    assert "ZZQSECRET" not in json.dumps(plan)


def test_unreadable_denylist_and_non_text_content_fail_private(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["security"]["redact_denylist_file"] = str(tmp_path / "missing.txt")
    plan = plan_privacy_route("hello there", cfg)
    assert plan["verdict"] == "local_only"
    assert "denylist_unreadable" in plan["reasons"]

    cfg = make_cfg(tmp_path)
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,ZZQSECRET"}}]}]}
    plan = plan_privacy_route(body, cfg)
    assert plan["verdict"] == "local_only"
    assert "ZZQSECRET" not in json.dumps(plan)


def test_multiple_local_endpoints_sized_and_ordered(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["local_models"]["endpoints"] = [
        {"url": "http://127.0.0.1:11434/v1", "models": ["llama3.1:8b"]},
        {"url": "http://[::1]:8080/v1", "models": ["qwen2.5-coder:7b"]},
    ]
    cfg["local_models"]["models"] = []
    cfg["security"]["private_providers"] = ["local", "local-2"]
    plan = plan_privacy_route(SECRET, cfg)
    assert pairs(plan) == [("local", "llama3.1:8b"),
                           ("local-2", "qwen2.5-coder:7b")]
    assert plan["local_lane"]["endpoints"] == 2
    assert plan["local_lane"]["models"] == 2
