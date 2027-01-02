"""Offline free-key pool balancing planner (chocolate).

Env-var NAMES only: a planted secret value must never appear in any output.
"""
import json
import math

import pytest

from megacook.key_pool_flow import freekeys_inventory, main, plan_key_pool, render_plan

NOW = 1_700_000_000.0
SECRET = "sk-live-PLANTED-SECRET-9f8e7d6c5b"


def key(env, provider="groq", remaining=100, limit=100, **kw):
    entry = {"env_name": env, "provider": provider,
             "quota_remaining": remaining, "quota_limit": limit}
    entry.update(kw)
    return entry


def test_weighted_order_shares_and_rotation():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=25),
        key("GEMINI_API_KEY", provider="gemini", remaining=75),
    ], now=NOW, rotation_slots=8)
    assert plan["assignment_order"] == ["GEMINI_API_KEY", "GROQ_API_KEY"]
    shares = {a["env_name"]: a["share_pct"] for a in plan["assignments"]}
    assert shares == {"GEMINI_API_KEY": 75.0, "GROQ_API_KEY": 25.0}
    assert sum(shares.values()) == pytest.approx(100.0)
    assert plan["rotation_order"].count("GEMINI_API_KEY") == 6
    assert plan["rotation_order"].count("GROQ_API_KEY") == 2
    assert plan["totals"]["quota_remaining"] == 100
    assert plan["starvation"] is False


def test_exhausted_and_cooldown_excluded_unknown_last():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=0, reset_at=NOW + 3600),
        key("GEMINI_API_KEY", provider="gemini", remaining=None, limit=None),
        key("COHERE_API_KEY", provider="cohere", remaining=50),
        key("ZAI_API_KEY", provider="zai", remaining=90,
            error_state="rate_limited", reset_at=NOW + 600),
    ], now=NOW)
    assert plan["assignment_order"] == ["COHERE_API_KEY", "GEMINI_API_KEY"]
    reserve = plan["assignments"][1]
    assert reserve["status"] == "reserve" and reserve["share_pct"] == 0.0
    excluded = {e["env_name"]: e["reasons"] for e in plan["excluded"]}
    assert "exhausted" in excluded["GROQ_API_KEY"]
    assert "cooldown" in excluded["ZAI_API_KEY"]
    assert plan["next_reset_at"] == NOW + 600
    assert "unknown_quota" in {w["code"] for w in plan["warnings"]}


def test_all_unknown_quota_equal_shares():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=None, limit=None),
        key("GEMINI_API_KEY", provider="gemini", remaining=None, limit=None),
    ], now=NOW, rotation_slots=4)
    assert [a["share_pct"] for a in plan["assignments"]] == [50.0, 50.0]
    assert all(a["status"] == "usable" for a in plan["assignments"])
    assert sorted(plan["rotation_order"]) == ["GEMINI_API_KEY"] * 2 + ["GROQ_API_KEY"] * 2


def test_empty_pool_and_all_exhausted_starve():
    empty = plan_key_pool([], now=NOW)
    assert empty["assignment_order"] == [] and empty["rotation_order"] == []
    assert empty["starvation"] is True
    assert "empty_pool" in {w["code"] for w in empty["warnings"]}

    dead = plan_key_pool([key("GROQ_API_KEY", remaining=0)], now=NOW)
    assert dead["assignment_order"] == [] and dead["starvation"] is True
    codes = {w["code"] for w in dead["warnings"]}
    assert "all_exhausted" in codes and "no_usable_keys" in codes


def test_secret_value_planted_never_echoed_and_entry_refused():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=10, api_key=SECRET),
        key("GEMINI_API_KEY", provider="gemini", remaining=10,
            error_message=f"auth failed for {SECRET}", note=SECRET,
            provider_note=SECRET),
        {"env_name": SECRET, "provider": SECRET, "quota_remaining": 5,
         "error_state": SECRET, SECRET: SECRET},
    ], now=NOW)
    blob = json.dumps(plan) + render_plan(plan)
    assert SECRET not in blob
    assert "PLANTED" not in blob
    assert plan["assignment_order"] == ["GEMINI_API_KEY"]
    assert "value_field_refused" in {w["code"] for w in plan["warnings"]}
    assert "invalid_env_name" in {w["code"] for w in plan["warnings"]}


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -5, True, "50", [50]])
def test_nan_and_invalid_quota_treated_unknown_not_crash(bad):
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=bad, limit=bad),
        key("GEMINI_API_KEY", provider="gemini", remaining=10),
    ], now=NOW)
    assert plan["assignment_order"] == ["GEMINI_API_KEY", "GROQ_API_KEY"]
    groq = plan["assignments"][1]
    assert groq["quota_remaining"] is None and groq["status"] == "reserve"
    assert json.dumps(plan)  # no NaN/Infinity leaks into output


def test_reset_in_past_revives_exhausted_as_unknown_reserve():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=0, reset_at=NOW - 10),
        key("GEMINI_API_KEY", provider="gemini", remaining=10),
    ], now=NOW)
    assert plan["assignment_order"] == ["GEMINI_API_KEY", "GROQ_API_KEY"]
    assert plan["assignments"][1]["status"] == "reserve"


def test_auth_error_excluded_degraded_demoted():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=100, error_state="degraded"),
        key("GEMINI_API_KEY", provider="gemini", remaining=10),
        key("COHERE_API_KEY", provider="cohere", remaining=100,
            error_state="auth_error"),
    ], now=NOW)
    assert plan["assignment_order"] == ["GEMINI_API_KEY", "GROQ_API_KEY"]
    assert plan["excluded"][0]["env_name"] == "COHERE_API_KEY"
    assert "auth_error" in plan["excluded"][0]["reasons"]


def test_demand_starvation_and_shortfall():
    plan = plan_key_pool([key("GROQ_API_KEY", remaining=30)], now=NOW, demand=100)
    assert plan["starvation"] is True and plan["shortfall"] == 70
    assert "demand_exceeds_known_quota" in {w["code"] for w in plan["warnings"]}
    ok = plan_key_pool([key("GROQ_API_KEY", remaining=30)], now=NOW, demand=10)
    assert ok["starvation"] is False and ok["shortfall"] == 0


def test_duplicate_env_and_provider_inference_from_freekeys():
    plan = plan_key_pool([
        {"env_name": "GROQ_API_KEY", "quota_remaining": 10},
        key("GROQ_API_KEY", remaining=99),
        key("GROQ_API_KEY_2", remaining=10),
    ], now=NOW)
    assert plan["assignment_order"] == ["GROQ_API_KEY", "GROQ_API_KEY_2"]
    assert plan["assignments"][0]["provider"] == "groq"  # inferred from guide
    assert all(a["known_env"] for a in plan["assignments"])
    assert "duplicate_env_name" in {w["code"] for w in plan["warnings"]}


def test_headroom_fraction_and_remaining_capped_at_limit():
    plan = plan_key_pool([
        key("GROQ_API_KEY", remaining=500, limit=100),
        {"env_name": "GEMINI_API_KEY", "provider": "gemini",
         "headroom_fraction": 0.5, "quota_limit": 100},
    ], now=NOW)
    by_env = {a["env_name"]: a for a in plan["assignments"]}
    assert by_env["GROQ_API_KEY"]["headroom_fraction"] == 1.0
    assert by_env["GROQ_API_KEY"]["quota_remaining"] == 100
    assert by_env["GEMINI_API_KEY"]["quota_remaining"] == 50
    assert by_env["GROQ_API_KEY"]["share_pct"] == pytest.approx(66.67, abs=0.01)


def test_inventory_composes_freekeys_names_only():
    inv = freekeys_inventory()
    envs = {e["env_name"] for e in inv}
    assert {"GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"} <= envs
    assert all(set(e) == {"env_name", "provider"} for e in inv)
    plan = plan_key_pool(inv, now=NOW)
    assert len(plan["assignment_order"]) == len(inv)
    assert sum(a["share_pct"] for a in plan["assignments"]) == pytest.approx(100.0)


def test_tie_break_sooner_reset_first_then_name():
    plan = plan_key_pool([
        key("ZAI_API_KEY", provider="zai", remaining=10, reset_at=NOW + 7200),
        key("GROQ_API_KEY", remaining=10, reset_at=NOW + 60),
    ], now=NOW)
    assert plan["assignment_order"] == ["GROQ_API_KEY", "ZAI_API_KEY"]


def test_low_headroom_and_single_key_warnings():
    plan = plan_key_pool([key("GROQ_API_KEY", remaining=5, limit=100)], now=NOW)
    codes = {w["code"] for w in plan["warnings"]}
    assert "low_headroom" in codes and "single_key_concentration" in codes
    assert plan["starvation"] is True


def test_bad_top_level_inputs_raise_generic():
    with pytest.raises(ValueError):
        plan_key_pool("GROQ_API_KEY", now=NOW)
    with pytest.raises(ValueError):
        plan_key_pool([], now=math.nan)
    with pytest.raises(ValueError):
        plan_key_pool([], now=NOW, rotation_slots=10_000)


def test_cli_stdin_json_no_secret_echo(capsys, monkeypatch):
    payload = json.dumps({"keys": [
        key("GROQ_API_KEY", remaining=10, value=SECRET),
        key("GEMINI_API_KEY", provider="gemini", remaining=10)]})
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(payload))
    assert main(["--now", str(NOW)]) == 0
    out = capsys.readouterr().out
    assert SECRET not in out
    assert json.loads(out)["assignment_order"] == ["GEMINI_API_KEY"]


def test_cli_bad_json_generic_error(capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(SECRET + "{"))
    assert main([]) == 2
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err


def test_long_slug_secret_in_provider_never_echoed():
    slug_secret = "sk-live-planted-secret-9f8e7d6c5b4a3"
    plan = plan_key_pool([key("GROQ_API_KEY", provider=slug_secret)], now=NOW)
    assert slug_secret not in json.dumps(plan) + render_plan(plan)
    assert plan["assignments"][0]["provider"] == "groq"  # guide inference


def test_unknown_only_pool_demand_warns_not_starves():
    plan = plan_key_pool(
        [key("GROQ_API_KEY", remaining=None, limit=None)], now=NOW, demand=50)
    assert plan["starvation"] is False
    assert "demand_exceeds_known_quota_reserve_may_cover" in {
        w["code"] for w in plan["warnings"]}
