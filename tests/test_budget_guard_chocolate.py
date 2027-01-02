"""Offline £0 budget audit: historical usage evidence vs the free allowlist.

doctor proves the *configured* setup is £0; nothing audited the *recorded*
usage (store.usage_summary / provider_ledger) against config.check_free, so
paid or unknown-model rows already in the store were invisible. These tests
pin the audit: ok only when every evidenced provider/model is a currently
configured free model, blocked (fail closed) on paid/unknown/malformed/
corrupt evidence, and no prompt/answer/secret text is ever echoed.
"""
from __future__ import annotations

import json
import math

import pytest

from megacook.budget_guard import audit_budget, format_report

SECRET = "sk-live-THISISASECRETVALUE0123456789"


def _cfg(**over):
    cfg = {
        "providers": {
            "groq": {"enabled": True, "models": [
                {"id": "openai/gpt-oss-20b", "free": True}]},
            "openrouter": {"enabled": True, "models": [
                {"id": "recursive/flint-v1.1:free", "free": True}]},
            "nvidia": {"enabled": False, "models": [
                {"id": "nvidia/nemotron-3-ultra-550b-a55b", "free": True}]},
        },
        "security": {"kill_switch_path": "/nonexistent/kill-switch"},
    }
    cfg.update(over)
    return cfg


def _usage(by_model, **total):
    row = {"requests": 2, "successful": 2, "prompt_tokens": 10,
           "completion_tokens": 5, "total_tokens": 15}
    out = {"requests": 0, "successful": 0, "prompt_tokens": 0,
           "completion_tokens": 0, "total_tokens": 0, "by_model": {}}
    for key, over in by_model.items():
        r = {**row, **over}
        out["by_model"][key] = r
        for f in ("requests", "successful", "prompt_tokens",
                  "completion_tokens", "total_tokens"):
            if isinstance(r.get(f), int) and not isinstance(r.get(f), bool):
                out[f] += r[f]
    out.update(total)
    return out


def _audit(cfg=None, usage=None, ledger=None, kill=False):
    return audit_budget(cfg if cfg is not None else _cfg(),
                        usage=usage if usage is not None else _usage({}),
                        ledger=ledger if ledger is not None else {},
                        kill_switch=kill)


def _codes(report):
    return {r["code"] for r in report["reasons"]}


# --- the ok path -----------------------------------------------------------

def test_clean_configured_free_usage_is_ok():
    report = _audit(
        usage=_usage({"groq/openai/gpt-oss-20b": {},
                      "openrouter/recursive/flint-v1.1:free": {}}),
        ledger={"groq": {"requests": 3, "total_tokens": 15,
                         "today": {"requests": 1, "total_tokens": 5}}})
    assert report["verdict"] == "ok" and report["ok"] is True
    assert report["reasons"] == []
    assert report["kill_switch"] == "off"
    assert report["totals"]["requests"] == 4
    assert report["totals"]["total_tokens"] == 30
    models = {m["key"]: m for m in report["models"]}
    assert models["groq/openai/gpt-oss-20b"]["status"] == "free"
    assert models["groq/openai/gpt-oss-20b"]["requests"] == 2
    providers = {p["provider"]: p for p in report["providers"]}
    assert providers["groq"]["requests"] == 2
    assert providers["groq"]["ledger_requests"] == 3
    assert providers["groq"]["ledger_today_requests"] == 1
    json.dumps(report, allow_nan=False)  # JSON-safe, no NaN/inf
    text = format_report(report)
    assert "verdict: ok" in text and "groq/openai/gpt-oss-20b" in text


def test_empty_evidence_and_disabled_free_provider_is_ok():
    report = _audit()
    assert report["verdict"] == "ok"
    assert report["models"] == [] and report["totals"]["requests"] == 0


def test_real_store_round_trip(cfg, store):
    store.record("groq", "openai/gpt-oss-20b", True, 0.1,
                 usage={"prompt_tokens": 3, "completion_tokens": 2,
                        "total_tokens": 5})
    report = audit_budget(cfg, store=store, kill_switch=False)
    assert report["verdict"] == "ok", report["reasons"]
    assert report["totals"]["total_tokens"] == 5


def test_kill_switch_on_is_reported_not_a_spend_block():
    report = _audit(kill=True)
    assert report["kill_switch"] == "on"
    assert report["verdict"] == "ok"


# --- paid / unknown evidence ------------------------------------------------

@pytest.mark.parametrize("key,code", [
    ("openrouter/openai/gpt-4o", "paid_or_unallowlisted_model"),
    ("nous/upstage/solar-mini-4-5:free", "paid_provider"),
    ("mystery/some-model", "unknown_provider"),
    ("groq/llama-3.3-70b-versatile", "unknown_model"),
    ("openrouter/other/model:free", "unknown_model"),
    ("nvidia/not-a-pinned-id", "paid_or_unallowlisted_model"),
])
def test_paid_or_unknown_usage_evidence_is_blocked(key, code):
    report = _audit(usage=_usage({key: {}}))
    assert report["verdict"] == "blocked" and report["ok"] is False
    assert code in _codes(report)
    assert {m["key"]: m for m in report["models"]}[key]["status"] == "blocked"


def test_ledger_only_paid_provider_is_blocked():
    report = _audit(ledger={"nous": {"requests": 1, "total_tokens": 9}})
    assert report["verdict"] == "blocked"
    assert "paid_provider" in _codes(report)


def test_configured_paid_model_blocks_even_without_usage():
    cfg = _cfg()
    cfg["providers"]["openrouter"]["models"] = [{"id": "openai/gpt-4o", "free": True}]
    report = _audit(cfg)
    assert report["verdict"] == "blocked"
    assert "paid_or_unallowlisted_model" in _codes(report)


def test_configured_model_not_marked_free_blocks():
    cfg = _cfg()
    cfg["providers"]["groq"]["models"] = [{"id": "openai/gpt-oss-20b"}]
    assert _audit(cfg)["verdict"] == "blocked"


def test_usage_on_disabled_configured_free_model_is_still_free():
    # History from when it was enabled: configured + allowlisted proves £0.
    report = _audit(usage=_usage(
        {"nvidia/nvidia/nemotron-3-ultra-550b-a55b": {}}))
    assert report["verdict"] == "ok", report["reasons"]


def test_extra_provider_configured_model_is_ok_unconfigured_is_unknown():
    cfg = _cfg(extra_providers={"local": "http://127.0.0.1:8080/v1"})
    cfg["providers"]["local"] = {"enabled": True, "models": [
        {"id": "qwen3-8b", "free": True}]}
    assert _audit(cfg, usage=_usage({"local/qwen3-8b": {}}))["verdict"] == "ok"
    report = _audit(cfg, usage=_usage({"local/other-model": {}}))
    assert report["verdict"] == "blocked" and "unknown_model" in _codes(report)


def test_malformed_extra_providers_blocks_and_never_echoes_url():
    cfg = _cfg(extra_providers={"local": f"https://user:{SECRET}@example.invalid/v1"})
    cfg["providers"]["local"] = {"enabled": True, "models": [
        {"id": "qwen3-8b", "free": True}]}
    report = _audit(cfg, usage=_usage({"local/qwen3-8b": {}}))
    assert report["verdict"] == "blocked"
    assert SECRET not in json.dumps(report) and SECRET not in format_report(report)


# --- malformed / hostile evidence -------------------------------------------

@pytest.mark.parametrize("bad", [
    math.nan, math.inf, -math.inf, -1, True, "12", None, 1.5, 10 ** 30,
])
def test_malformed_counts_block_and_stay_json_safe(bad):
    report = _audit(usage=_usage({"groq/openai/gpt-oss-20b": {"requests": bad}},
                                 requests=0))
    assert report["verdict"] == "blocked"
    assert "malformed_count" in _codes(report)
    json.dumps(report, allow_nan=False)


def test_huge_but_plausible_counts_are_kept():
    report = _audit(usage=_usage({"groq/openai/gpt-oss-20b": {
        "requests": 10 ** 12, "total_tokens": 10 ** 15}}))
    assert report["verdict"] == "ok", report["reasons"]
    assert report["totals"]["total_tokens"] == 10 ** 15


@pytest.mark.parametrize("usage,ledger", [
    (None, {}), ([], {}), ({"by_model": []}, {}), ({"by_model": {"x": 1}}, {}),
    ({"by_model": {"noslash": {"requests": 1}}}, {}),
    ({"by_model": {"/model": {"requests": 1}}}, {}),
    ({"by_model": {"groq/": {"requests": 1}}}, {}),
    ({"by_model": {123: {"requests": 1}}}, {}),
    (_usage({}), None), (_usage({}), []), (_usage({}), {"groq": "x"}),
    (_usage({}), {"groq": {"requests": math.nan}}),
])
def test_malformed_shapes_block_without_crashing(usage, ledger):
    report = audit_budget(_cfg(), usage=usage, ledger=ledger, kill_switch=False)
    assert report["verdict"] == "blocked"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("cfg", [None, [], "x", {"providers": []},
                                 {"providers": {"groq": "x"}},
                                 {"providers": {"groq": {"models": "x"}}},
                                 {"providers": {"groq": {"models": [42]}}},
                                 {"providers": {"groq": {"models": [{"free": True}]}}}])
def test_malformed_config_blocks_without_crashing(cfg):
    report = audit_budget(cfg, usage=_usage({}), ledger={}, kill_switch=False)
    assert report["verdict"] == "blocked"
    json.dumps(report, allow_nan=False)


def test_inconsistent_totals_block():
    report = _audit(usage=_usage({"groq/openai/gpt-oss-20b": {}}, requests=999))
    assert report["verdict"] == "blocked"
    assert "inconsistent_totals" in _codes(report)


def test_row_flood_is_bounded_and_blocked():
    by_model = {f"groq/model-{i}": {} for i in range(2000)}
    report = _audit(usage=_usage(by_model))
    assert report["verdict"] == "blocked"
    assert "truncated" in _codes(report)
    assert len(report["models"]) <= 512


def test_corrupt_store_blocks_without_echoing_error_text():
    class Corrupt:
        def usage_summary(self):
            raise RuntimeError(f"db corrupt near {SECRET}")

        def provider_ledger(self):
            raise RuntimeError(SECRET)

    report = audit_budget(_cfg(), store=Corrupt(), kill_switch=False)
    assert report["verdict"] == "blocked"
    assert "store_unreadable" in _codes(report)
    assert SECRET not in json.dumps(report) and SECRET not in format_report(report)


def test_unreadable_kill_switch_blocks():
    def boom(cfg):
        raise OSError(SECRET)

    report = audit_budget(_cfg(), usage=_usage({}), ledger={}, kill_switch=boom)
    assert report["verdict"] == "blocked"
    assert report["kill_switch"] == "unknown"
    assert SECRET not in json.dumps(report)


# --- secret / content leakage ------------------------------------------------

def test_no_prompt_answer_or_secret_fields_echoed():
    usage = _usage({"groq/openai/gpt-oss-20b": {
        "prompt": SECRET, "answer": SECRET, "api_key": SECRET}})
    usage["prompt"] = SECRET
    ledger = {"groq": {"requests": 1, "error": SECRET, "today": {"requests": 1}}}
    cfg = _cfg()
    cfg["providers"]["groq"]["api_key_env"] = "GROQ_API_KEY"
    cfg["providers"]["groq"]["api_key"] = SECRET
    report = _audit(cfg, usage=usage, ledger=ledger)
    assert SECRET not in json.dumps(report)
    assert SECRET not in format_report(report)


@pytest.mark.parametrize("key", [
    f"groq/{SECRET}", f"{SECRET}/model", "groq/model with spaces",
    "groq/" + "a" * 500, "groq/model\ninjected: ok",
])
def test_secret_shaped_or_unsafe_model_keys_are_redacted(key):
    report = _audit(usage=_usage({key: {}}))
    assert report["verdict"] == "blocked"
    blob = json.dumps(report) + format_report(report)
    assert SECRET not in blob and "injected" not in blob
    assert "a" * 500 not in blob


def test_audit_does_not_mutate_inputs():
    cfg, usage = _cfg(), _usage({"groq/openai/gpt-oss-20b": {}})
    before = json.dumps([cfg, usage], sort_keys=True)
    _audit(cfg, usage=usage, ledger={"groq": {"requests": 1}})
    assert json.dumps([cfg, usage], sort_keys=True) == before


def test_no_evidence_at_all_blocks_but_one_side_alone_audits():
    assert audit_budget(_cfg(), kill_switch=False)["verdict"] == "blocked"
    assert audit_budget(_cfg(), usage=_usage({}),
                        kill_switch=False)["verdict"] == "ok"


def test_long_token_segment_in_model_id_is_redacted():
    token = "Ab3dEf6h" * 6  # 48-char credential-shaped segment
    report = _audit(usage=_usage({f"groq/vendor/{token}": {}}))
    assert report["verdict"] == "blocked"
    assert token not in json.dumps(report) + format_report(report)


def test_malformed_count_marks_model_and_provider_blocked():
    report = _audit(usage=_usage({"groq/openai/gpt-oss-20b": {"requests": -1}},
                                 requests=0),
                    ledger={"groq": {"requests": math.inf}})
    assert report["models"][0]["status"] == "blocked"
    assert report["providers"][0]["status"] == "blocked"
