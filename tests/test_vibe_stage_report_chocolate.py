"""Offline per-stage candidate report for vibe planning (chocolate).

The report must answer, before any router call: which free models would each
vibe stage try, in what order, and which stages have none.  It must never
include paid/disabled models, never echo credentials from the config, and
never crash on a malformed config.
"""
import json
import math

import pytest

from megacook.vibe import client as client_mod
from megacook.vibe.client import (
    VIBE_ROLES,
    VibeError,
    format_stage_candidate_report,
    stage_candidate_report,
    stage_candidates,
)

SECRET = "sk-live-SECRETVALUE1234567890"


def _cfg():
    return {
        "providers": {
            "groq": {"enabled": True, "api_key": SECRET, "models": [
                {"id": "openai/gpt-oss-20b", "free": True,
                 "max_output_tokens": 4096, "api_key": SECRET},
                {"id": "paid-big", "free": False, "max_output_tokens": 99999},
            ]},
            "cloudflare": {"enabled": True, "models": [
                {"id": "@cf/openai/gpt-oss-20b", "free": True,
                 "max_output_tokens": 1024},
            ]},
            "local": {"models": [
                {"id": "tiny", "free": True, "max_output_tokens": 100},
            ]},
        },
        "roles": {"spec": {"model": "local/tiny", "api_key": SECRET}},
        "api_key": SECRET,
    }


def test_report_order_matches_stage_candidates_and_details():
    cfg = _cfg()
    report = stage_candidate_report(cfg)
    assert report["ok"] is True
    assert report["free_model_count"] == 3
    assert list(report["stages"]) == list(VIBE_ROLES)
    for stage in VIBE_ROLES:
        row = report["stages"][stage]
        assert row["candidates"] == stage_candidates(stage, cfg)
        assert row["candidate_count"] == len(row["candidates"])
        assert [d["model"] for d in row["candidate_details"]] == row["candidates"]
        assert [d["rank"] for d in row["candidate_details"]] == [1, 2, 3]
    # Configured role model is pinned first for spec even though it is tiny.
    assert report["stages"]["spec"]["candidates"][0] == "local/tiny"
    spec_details = {d["model"]: d
                    for d in report["stages"]["spec"]["candidate_details"]}
    assert spec_details["local/tiny"]["fits_min_output_tokens"] is False
    assert spec_details["groq/openai/gpt-oss-20b"]["provider"] == "groq"
    assert spec_details["groq/openai/gpt-oss-20b"]["id"] == "openai/gpt-oss-20b"
    assert spec_details["groq/openai/gpt-oss-20b"]["max_output_tokens"] == 4096
    assert report["stages"]["spec"]["min_output_tokens"] == 2000
    assert report["stages"]["intake"]["min_output_tokens"] == 512
    assert report["stages"]["spec"]["fitting_candidates"] == [
        "groq/openai/gpt-oss-20b"]
    # Paid model never appears anywhere.
    assert "paid-big" not in json.dumps(report)
    json.dumps(report)  # JSON-serialisable as-is


def test_report_empty_stages_warn_instead_of_raising():
    for cfg in ({}, None, {"providers": {}}, {"providers": {"p": {"models": [
            {"id": "paid", "free": False}]}}}):
        report = stage_candidate_report(cfg)
        assert report["ok"] is False
        assert report["free_model_count"] == 0
        for stage in VIBE_ROLES:
            row = report["stages"][stage]
            assert row["candidates"] == [] and row["candidate_count"] == 0
            assert any("no configured free model" in w for w in row["warnings"])
        assert len(report["warnings"]) == len(VIBE_ROLES)
        assert all(any(w.startswith(f"{s}:") for w in report["warnings"])
                   for s in VIBE_ROLES)


def test_report_only_strictly_free_and_enabled_models():
    cfg = {"providers": {
        "a": {"enabled": True, "models": [
            {"id": "ok", "free": True},
            {"id": "free-int", "free": 1},
            {"id": "free-str", "free": "true"},
            {"id": "disabled", "free": True, "enabled": False},
            {"id": "enabled-str", "free": True, "enabled": "yes"},
        ]},
        "b": {"enabled": 1, "models": [{"id": "prov-enabled-int", "free": True}]},
        "c": {"enabled": False, "models": [{"id": "prov-off", "free": True}]},
    }}
    report = stage_candidate_report(cfg)
    assert report["free_model_count"] == 1
    for stage in VIBE_ROLES:
        assert report["stages"][stage]["candidates"] == ["a/ok"]


@pytest.mark.parametrize("cfg", [
    "nope", [], 42, {"providers": []}, {"providers": "x"}, {"providers": 7},
    {"providers": {"p": "x"}}, {"providers": {"p": {"models": 7}}},
    {"providers": {"p": {"models": "abc"}}},
    {"providers": {"p": {"models": {"id": "m", "free": True}}}},
    {"providers": {"p": {"models": [None, 7, "m", [], {"free": True},
                                    {"id": 7, "free": True},
                                    {"id": "", "free": True},
                                    {"id": "has space", "free": True},
                                    {"id": "ok", "free": True}]}}},
    {"providers": {7: {"models": [{"id": "m", "free": True}]},
                   "bad/name": {"models": [{"id": "m", "free": True}]},
                   "bad name": {"models": [{"id": "m", "free": True}]}}},
    {"providers": {"p": {"models": [{"id": "m", "free": True}]}},
     "roles": ["spec"]},
    {"providers": {"p": {"models": [{"id": "m", "free": True}]}},
     "roles": {"spec": ["p/m"], "dag": {"model": 7}, "intake": {"model": None}}},
])
def test_report_survives_malformed_config(cfg):
    report = stage_candidate_report(cfg)
    assert list(report["stages"]) == list(VIBE_ROLES)
    json.dumps(report)


@pytest.mark.parametrize("cap", ["4096", None, True, math.nan, math.inf, -5, [9]])
def test_malformed_output_cap_is_not_fitting_and_sorts_last(cap):
    cfg = {"providers": {"p": {"models": [
        {"id": "badcap", "free": True, "max_output_tokens": cap},
        {"id": "roomy", "free": True, "max_output_tokens": 4096},
    ]}}}
    report = stage_candidate_report(cfg)
    row = report["stages"]["spec"]
    assert row["candidates"][-1] == "p/badcap"
    detail = row["candidate_details"][-1]
    assert detail["max_output_tokens"] == 0
    assert detail["fits_min_output_tokens"] is False
    json.dumps(report)


def test_absurd_output_cap_is_clamped_not_crashing():
    cfg = {"providers": {"p": {"models": [
        {"id": "huge", "free": True, "max_output_tokens": 10 ** 400}]}}}
    report = stage_candidate_report(cfg)
    detail = report["stages"]["spec"]["candidate_details"][0]
    assert detail["max_output_tokens"] == 100_000_000
    json.dumps(report)


def test_no_fitting_candidate_warns_but_stage_is_attemptable():
    cfg = {"providers": {"p": {"models": [
        {"id": "tiny", "free": True, "max_output_tokens": 100}]}}}
    report = stage_candidate_report(cfg)
    assert report["ok"] is True  # a candidate exists for every stage
    for stage in VIBE_ROLES:
        assert any("minimum" in w for w in report["stages"][stage]["warnings"])


def test_ignored_role_model_warns_without_echoing_it():
    cfg = _cfg()
    cfg["roles"] = {"spec": {"model": SECRET}, "dag": {"model": "groq/paid-big"}}
    report = stage_candidate_report(cfg)
    assert any("ignored" in w for w in report["stages"]["spec"]["warnings"])
    assert any("ignored" in w for w in report["stages"]["dag"]["warnings"])
    assert SECRET not in json.dumps(report)
    assert "paid-big" not in json.dumps(report)


def test_report_never_leaks_credentials_or_secret_like_ids():
    cfg = _cfg()
    cfg["providers"]["evil"] = {"api_key": SECRET, "models": [
        {"id": SECRET, "free": True}, {"id": "ghp_" + "A" * 30, "free": True}]}
    report = stage_candidate_report(cfg)
    blob = json.dumps(report) + format_stage_candidate_report(report)
    assert SECRET not in blob
    assert "ghp_" not in blob
    assert "api_key" not in blob


def test_report_makes_no_router_or_network_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network/router must not be touched")

    monkeypatch.setattr(client_mod.urllib.request, "urlopen", boom)
    monkeypatch.setattr(client_mod.RouterClient, "complete", boom)
    report = stage_candidate_report(_cfg())
    assert report["ok"] is True
    assert "groq/openai/gpt-oss-20b" in format_stage_candidate_report(report)


def test_format_report_shows_order_and_empty_warnings():
    text = format_stage_candidate_report(stage_candidate_report(_cfg()))
    lines = text.splitlines()
    assert any(line.startswith("spec:") for line in lines)
    assert "1. local/tiny" in text
    assert "below minimum" in text

    empty = format_stage_candidate_report(stage_candidate_report({}))
    for stage in VIBE_ROLES:
        assert f"{stage}:" in empty
    assert empty.count("WARNING") >= len(VIBE_ROLES)
    assert "no configured free model" in empty


def test_format_report_redacts_unsafe_model_names():
    report = {"stages": {"spec": {
        "candidates": [f"p/{SECRET}", "p/ok"], "candidate_count": 2,
        "min_output_tokens": 2000,
        "candidate_details": [
            {"rank": 1, "model": f"p/{SECRET}", "max_output_tokens": 9,
             "fits_min_output_tokens": False},
            {"rank": 2, "model": "p/ok", "max_output_tokens": 4096,
             "fits_min_output_tokens": True}],
        "warnings": []}}}
    text = format_stage_candidate_report(report)
    assert SECRET not in text
    assert "p/ok" in text


def test_duplicate_model_keeps_smallest_cap():
    cfg = {"providers": {"p": {"models": [
        {"id": "m", "free": True, "max_output_tokens": 100},
        {"id": "m", "free": True, "max_output_tokens": 99999},
    ]}}}
    report = stage_candidate_report(cfg)
    assert report["free_model_count"] == 1
    detail = report["stages"]["spec"]["candidate_details"][0]
    assert detail["max_output_tokens"] == 100
    assert detail["fits_min_output_tokens"] is False


def test_stage_candidates_malformed_config_raises_vibe_error_not_type_error():
    for cfg in (None, [], {"providers": 7}, {"roles": []},
                {"providers": {"p": {"models": 7}}}):
        with pytest.raises(VibeError):
            stage_candidates("spec", cfg)
    with pytest.raises(VibeError):
        stage_candidates(["spec"], _cfg())
