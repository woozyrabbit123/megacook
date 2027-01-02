"""Offline request preflight (chocolate): one verdict wiring privacy,
context, structured capabilities and routing.  Nothing is sent; the
verdict must never echo request text or secrets."""
import copy
import json

import pytest

from megacook.preflight import MAX_SCAN_CHARS, preflight_request

CFG = {"security": {"private_providers": ["local"]}}
NO_PRIVATE = {"security": {"private_providers": []}}


@pytest.fixture(autouse=True)
def no_kill_switch_env(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


def body(content="hello there", **kw):
    return {"messages": [{"role": "user", "content": content}], **kw}


def test_public_request_proceeds():
    v = preflight_request(body("write a haiku about rain"), cfg=CFG,
                          context_tokens=100_000)
    assert v["ok"] is True
    assert v["trust"] == "public" and v["private"] is False
    assert v["local_only"] is False and v["redaction_needed"] is False
    assert v["task_class"] == "drafting"
    assert v["fits"] is True and v["blockers"] == []
    assert v["next_action"] == "proceed"
    assert v["total_tokens"] == v["estimated_tokens"] + v["reserved_output_tokens"]
    json.dumps(v)  # verdict is JSON-serialisable


def test_maskable_email_and_credential_stay_public_but_redact():
    for text in ("mail jane.doe@example.com please",
                 "debug sk-1234567890abcdefghij please"):
        v = preflight_request(body(text), cfg=CFG, context_tokens=100_000)
        assert v["redaction_needed"] is True
        assert "redaction_will_apply" in v["warnings"]
        assert v["private"] is False  # masked payload is what would be sent
        assert v["next_action"] == "proceed"


def test_local_only_health_content_is_private():
    v = preflight_request(body("my medical record says rest"), cfg=CFG,
                          context_tokens=100_000)
    assert v["private"] is True and v["local_only"] is True
    assert v["next_action"] == "proceed_private_lane"
    assert v["ok"] is True


def test_private_without_allowlisted_provider_is_blocked():
    v = preflight_request(body("my medical record says rest"), cfg=NO_PRIVATE,
                          context_tokens=100_000)
    assert v["ok"] is False
    assert "private_no_allowlisted_provider" in v["blockers"]
    assert v["next_action"] == "refuse_no_private_provider"


def test_private_without_config_warns_instead_of_blocking():
    v = preflight_request(body("hi"), headers={"x-megacook-private": "1"},
                          context_tokens=100_000)
    assert v["private"] is True
    assert "private_provider_unknown" in v["warnings"]
    assert v["blockers"] == []


def test_tagged_private_and_task_hint_headers():
    v = preflight_request(body("hi"), cfg=CFG, context_tokens=100_000,
                          headers={"x-megacook-private": "yes",
                                   "x-megacook-task": "security"})
    assert v["private"] is True and v["task_class"] == "security"


def test_non_text_content_is_local_only():
    v = preflight_request(
        body([{"type": "image_url", "image_url": {"url": "data:x"}}]),
        cfg=CFG, context_tokens=100_000)
    assert v["private"] is True and v["local_only"] is True
    assert "non_text_content_local_only" in v["warnings"]


def test_denylist_term_redacts_and_missing_denylist_fails_closed(tmp_path):
    cfg = {"security": {"private_providers": ["local"],
                        "redact_denylist": ["Project Falcon"]}}
    v = preflight_request(body("status of Project Falcon?"), cfg=cfg,
                          context_tokens=100_000)
    assert v["redaction_needed"] is True
    assert "Project Falcon" not in json.dumps(v)

    cfg = {"security": {"private_providers": ["local"],
                        "redact_denylist_file": str(tmp_path / "missing.txt")}}
    v = preflight_request(body("hello"), cfg=cfg, context_tokens=100_000)
    assert v["private"] is True and v["ok"] is False
    assert "denylist_unreadable" in v["blockers"]


def test_kill_switch_blocks(monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    v = preflight_request(body("hi"), cfg=CFG, context_tokens=100_000)
    assert v["ok"] is False
    assert "kill_switch_active" in v["blockers"]
    assert v["next_action"] == "refuse_kill_switch"


def test_capabilities_required_and_model_lacks():
    req = body("hi", tools=[{"type": "function", "function": {"name": "f"}}],
               response_format={"type": "json_schema",
                                "json_schema": {"name": "s",
                                                "schema": {"type": "object"}}})
    v = preflight_request(req, cfg=CFG,
                          model_spec={"capabilities": ["tools"],
                                      "context_tokens": 100_000})
    assert v["required_capabilities"] == ["json_schema", "tools"]
    assert v["model_lacks_capabilities"] is True
    assert v["task_class"] == "code"
    assert v["next_action"] == "choose_capable_model"
    assert v["ok"] is False

    v = preflight_request(req, cfg=CFG,
                          model_spec={"capabilities": ["tools", "json_schema"],
                                      "context_tokens": 100_000})
    assert v["model_lacks_capabilities"] is False and v["ok"] is True

    v = preflight_request(req, cfg=CFG, model_spec={"context_tokens": 100_000})
    assert v["model_lacks_capabilities"] is False  # undeclared keeps behaviour
    assert "capabilities_undeclared" in v["warnings"]


def test_reserved_output_mirrors_router():
    spec = {"context_tokens": 100_000, "max_output_tokens": 500,
            "min_output_tokens": 100}
    v = preflight_request(body("hi", max_tokens=10), cfg=CFG, model_spec=spec)
    assert v["reserved_output_tokens"] == 100  # floor wins over request
    v = preflight_request(body("hi", max_tokens=9999), cfg=CFG, model_spec=spec)
    assert v["reserved_output_tokens"] == 500  # cap wins
    v = preflight_request(body("hi"), cfg=CFG, context_tokens=100_000)
    assert v["reserved_output_tokens"] == 2048  # router default
    v = preflight_request(body("hi"), cfg=CFG, context_tokens=100_000,
                          reserved_output=7)
    assert v["reserved_output_tokens"] == 7


def test_unknown_window_fits_is_none_not_a_guess():
    v = preflight_request(body("hi"), cfg=CFG)
    assert v["fits"] is None and v["context_tokens"] is None
    assert "context_window_unknown" in v["warnings"]
    assert v["ok"] is True


def test_compaction_possible_reports_drops():
    history = [{"role": "system", "content": "be terse"}]
    for _ in range(4):
        history.append({"role": "user", "content": "old " + "a" * 300})
        history.append({"role": "assistant", "content": "ans " + "b" * 300})
    history.append({"role": "user", "content": "latest?"})
    v = preflight_request({"messages": history, "max_tokens": 10},
                          cfg=CFG, context_tokens=200)
    assert v["fits"] is False and v["ok"] is False
    assert v["compaction"]["needed"] is True
    assert v["compaction"]["possible"] is True
    assert v["compaction"]["removed_turns"] >= 1
    assert v["compaction"]["removed_messages"] >= v["compaction"]["removed_turns"]
    assert v["blockers"] == []
    assert v["next_action"] == "compact_then_proceed"


def test_context_overflow_when_compaction_cannot_help():
    v = preflight_request(body("x" * 3000, max_tokens=10), cfg=CFG,
                          context_tokens=200)
    assert v["fits"] is False
    assert v["compaction"] == {"needed": True, "possible": False,
                               "removed_turns": None, "removed_messages": None}
    assert "context_overflow" in v["blockers"]
    assert v["next_action"] == "shorten_or_larger_context_model"


@pytest.mark.parametrize("bad", [None, "text", 42, [], b"bytes"])
def test_malformed_body_fails_closed(bad):
    v = preflight_request(bad, cfg=CFG)
    assert v["ok"] is False and v["private"] is True
    assert "malformed_body" in v["blockers"]
    assert v["next_action"] == "fix_request"


@pytest.mark.parametrize("messages", [None, [], "hi", {"role": "user"}])
def test_missing_messages_blocked(messages):
    v = preflight_request({"messages": messages}, cfg=CFG)
    assert v["ok"] is False
    assert "messages_missing_or_empty" in v["blockers"]


def test_malformed_tools_and_config_fail_closed():
    v = preflight_request(body("hi", tools="nope"), cfg=CFG)
    assert "malformed_tools" in v["blockers"] and v["ok"] is False
    v = preflight_request(body("hi"), cfg="not-a-config")
    assert "malformed_config" in v["blockers"]
    assert v["private"] is True and v["ok"] is False


@pytest.mark.parametrize("kw", [
    {"context_tokens": 0}, {"context_tokens": -5}, {"context_tokens": True},
    {"context_tokens": "9000"}, {"context_tokens": 1.5},
    {"reserved_output": -1}, {"reserved_output": True},
    {"reserved_output": float("nan")}, {"reserved_output": float("inf")},
    {"reserved_output": 10 ** 30},
])
def test_invalid_token_counts_blocked(kw):
    v = preflight_request(body("hi"), cfg=CFG, **kw)
    assert v["ok"] is False and v["next_action"] == "fix_request"
    assert any(b.startswith("invalid_") for b in v["blockers"])


def test_huge_request_fails_closed_without_scanning():
    v = preflight_request(body("a" * (MAX_SCAN_CHARS + 1)), cfg=CFG)
    assert v["private"] is True and v["ok"] is False
    assert "request_too_large_to_scan" in v["blockers"]


def test_cyclic_and_non_json_bodies_fail_closed():
    req = body("hi")
    req["self"] = req
    v = preflight_request(req, cfg=CFG)
    assert v["private"] is True and v["ok"] is False
    assert "body_not_json_serialisable" in v["blockers"]
    v = preflight_request(body(b"\x00\x01"), cfg=CFG)
    assert v["private"] is True and v["ok"] is False


def test_verdict_never_echoes_secrets_or_private_text():
    secret = "sk-1234567890abcdefghij"
    v = preflight_request(
        body(f"my medical record, key {secret}, mail jane.doe@example.com"),
        cfg=CFG, context_tokens=100_000,
        headers={"x-megacook-private": secret})
    dumped = json.dumps(v)
    assert secret not in dumped
    assert "jane.doe" not in dumped
    assert "medical" not in dumped


def test_body_is_not_mutated():
    req = body("mail jane.doe@example.com",
               tools=[{"type": "function",
                       "function": {"name": "f",
                                    "description": "mail jane.doe@example.com"}}])
    snapshot = copy.deepcopy(req)
    preflight_request(req, cfg=CFG, context_tokens=100_000)
    assert req == snapshot


def test_bad_private_pattern_fails_closed():
    cfg = {"security": {"private_providers": ["local"],
                        "private_patterns": ["(unclosed"]}}
    v = preflight_request(body("hello there"), cfg=cfg, context_tokens=100_000)
    assert v["private"] is True and v["ok"] is False
    assert "privacy_check_failed" in v["blockers"]
