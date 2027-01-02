"""Offline quota-burn forecast: store usage history + free config only."""
import json
import math

import pytest

from megacook.quota_burn import forecast, from_store, main, render_text

NOW = 1_767_268_800.0  # 2026-01-01T12:00:00Z
HOUR = 3600.0


def cfg():
    return {
        "extra_providers": {},
        "providers": {
            "groq": {
                "enabled": True, "rpm": 10, "daily": 100,
                "reset_timezone": "UTC", "reset_time": "00:00",
                "api_key_env": "GROQ_API_KEY",
                "models": [
                    {"id": "openai/gpt-oss-20b", "free": True, "enabled": True,
                     "rpm": 10, "daily": 40},
                    {"id": "openai/gpt-oss-120b", "free": True, "enabled": True,
                     "rpm": 10, "daily": 100},
                ],
            },
            "openrouter": {
                "enabled": True, "rpm": 20, "daily": 50,
                "reset_timezone": "UTC", "reset_time": "00:00",
                "models": [
                    {"id": "recursive/flint-v1.1:free", "free": True,
                     "enabled": True, "rpm": 20, "daily": 50},
                    # Paid-looking: no :free suffix -> must be blocked, never rotated.
                    {"id": "openai/gpt-5", "free": True, "enabled": True,
                     "rpm": 20, "daily": 50},
                ],
            },
            # Hard paid deny, even with a :free-looking id.
            "nous": {
                "enabled": True, "rpm": 10, "daily": 100,
                "models": [{"id": "upstage/solar-mini-4-5:free", "free": True,
                            "enabled": True, "rpm": 10, "daily": 100}],
            },
            "gemini": {
                "enabled": False, "rpm": 5, "daily": 20,
                "models": [{"id": "gemini-3.5-flash-lite", "free": True,
                            "enabled": True, "rpm": 5, "daily": 20}],
            },
        },
    }


def rows(model, n, *, start_hours_ago=10, step_hours=1, tokens=100, success=1):
    return [{"model": model, "ts": NOW - start_hours_ago * HOUR + i * step_hours * HOUR,
             "success": success, "total_tokens": tokens,
             "prompt_tokens": 60, "completion_tokens": 40,
             "prompt": "SECRET PROMPT", "api_key": "sk-secret-value"}
            for i in range(n)]


def by_model(report):
    return {m["key"]: m for m in report["models"]}


def test_burn_rate_projection_and_throttle():
    history = rows("groq/openai/gpt-oss-20b", 10)  # 10 attempts in lookback
    report = forecast(cfg(), history, now=NOW, lookback_hours=10)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["attempts"] == 10 and m["successes"] == 10
    assert m["requests_per_hour"] == pytest.approx(1.0)
    assert m["tokens_per_hour"] == pytest.approx(100.0)
    assert m["daily_limit"] == 40
    # Snapshot absent: remaining derived from today's attempts (day start < window).
    assert m["used_today"] == 10 and m["remaining_today"] == 30
    assert m["seconds_to_exhaustion"] == pytest.approx(30 * HOUR)
    assert m["projected_exhaustion_at"] == pytest.approx(NOW + 30 * HOUR)
    assert m["will_exhaust_before_reset"] is False  # reset is <24h away, 30h of headroom
    assert m["action"] in ("ok", "watch")
    assert m["sustainable_requests_per_hour"] > 0
    assert 0 < m["throttle_factor"] <= 1.0
    assert report["free_only"] is True and report["spend_gbp"] == 0


def test_fast_burn_throttles_and_rotates_to_idle_model():
    history = rows("groq/openai/gpt-oss-20b", 39, start_hours_ago=4, step_hours=0.1)
    report = forecast(cfg(), history, now=NOW, lookback_hours=4)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["remaining_today"] == 1
    assert m["will_exhaust_before_reset"] is True
    assert m["action"] == "throttle"
    assert m["throttle_factor"] < 0.1
    assert report["throttle_order"][0] == "groq/openai/gpt-oss-20b"
    # Rotate order: safest first, burning model last among enabled free models.
    assert report["rotate_order"][-1] == "groq/openai/gpt-oss-20b"
    assert "groq/openai/gpt-oss-120b" in report["rotate_order"]


def test_exhausted_model_action_and_no_rotation_priority():
    history = rows("groq/openai/gpt-oss-20b", 40, start_hours_ago=4, step_hours=0.1)
    report = forecast(cfg(), history, now=NOW, lookback_hours=4)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["remaining_today"] == 0 and m["action"] == "exhausted"
    assert m["projected_exhaustion_at"] == NOW
    assert m["throttle_factor"] == 0.0


def test_paid_and_unknown_rows_blocked_flagged_never_rotated():
    history = (rows("nous/upstage/solar-mini-4-5:free", 3)
               + rows("openrouter/openai/gpt-5", 2)
               + rows("mystery/paid-model", 4)
               + rows("groq/openai/gpt-oss-20b", 1))
    report = forecast(cfg(), history, now=NOW, lookback_hours=24)
    blocked_keys = {b["key"] for b in report["blocked"]}
    assert "nous/upstage/solar-mini-4-5:free" in blocked_keys
    assert "openrouter/openai/gpt-5" in blocked_keys
    assert "mystery/paid-model" in blocked_keys
    for key in blocked_keys:
        assert key not in report["rotate_order"]
        assert key not in by_model(report)
    flagged = {b["key"]: b for b in report["blocked"]}
    assert flagged["mystery/paid-model"]["history_attempts"] == 4
    assert flagged["nous/upstage/solar-mini-4-5:free"]["history_attempts"] == 3
    assert all(b["reason"] for b in report["blocked"])
    # Disabled provider is not rotated either.
    assert "gemini/gemini-3.5-flash-lite" not in report["rotate_order"]
    assert "gemini/gemini-3.5-flash-lite" in {b["key"] for b in report["blocked"]}


def test_no_prompts_or_keys_in_output():
    history = rows("groq/openai/gpt-oss-20b", 2) + rows("evil/sk-secret-value", 1)
    report = forecast(cfg(), history, now=NOW, lookback_hours=24)
    blob = json.dumps(report) + render_text(report)
    assert "SECRET PROMPT" not in blob
    assert "sk-secret-value" not in blob
    assert "GROQ_API_KEY" not in blob


def test_snapshot_remaining_wins_over_history_derivation():
    snapshot = {"groq": {"buckets": {
        "provider:groq": {"daily_limit": 100, "daily_used": 90,
                          "daily_remaining": 10, "next_daily_reset": NOW + 6 * HOUR},
        "model:groq/openai/gpt-oss-20b": {"daily_limit": 40, "daily_used": 38,
                                          "daily_remaining": 2,
                                          "next_daily_reset": NOW + 6 * HOUR},
    }, "cooldowns": {}}}
    history = rows("groq/openai/gpt-oss-20b", 5, start_hours_ago=5)
    report = forecast(cfg(), history, snapshot=snapshot, now=NOW, lookback_hours=5)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["remaining_today"] == 2 and m["used_today"] == 38
    assert m["next_reset_at"] == NOW + 6 * HOUR
    assert m["will_exhaust_before_reset"] is True  # 1/hr, 2 left, reset in 6h
    provider = {p["provider"]: p for p in report["providers"]}["groq"]
    assert provider["remaining_today"] == 10
    assert provider["requests_per_hour"] == pytest.approx(1.0)


def test_corrupt_future_and_negative_rows_ignored_not_crashing():
    history = [
        {"model": "groq/openai/gpt-oss-20b", "ts": NOW + 9999, "success": 1,
         "total_tokens": 10},
        {"model": "groq/openai/gpt-oss-20b", "ts": "junk", "success": 1},
        {"model": "groq/openai/gpt-oss-20b", "ts": float("nan"), "success": 1},
        {"model": "groq/openai/gpt-oss-20b", "ts": NOW - HOUR, "success": 1,
         "total_tokens": -500},
        {"model": "groq/openai/gpt-oss-20b", "ts": NOW - HOUR, "success": 0,
         "total_tokens": float("inf")},
        {"model": None, "ts": NOW - HOUR, "success": 1},
        "not-a-dict",
    ]
    report = forecast(cfg(), history, now=NOW, lookback_hours=24)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["attempts"] == 2  # only the two sane in-window rows
    assert m["tokens"] == 0  # negative/inf token counts sanitised away
    assert report["ignored_rows"] >= 4
    assert math.isfinite(m["requests_per_hour"])


def test_idle_model_has_no_projection():
    report = forecast(cfg(), [], now=NOW, lookback_hours=24)
    m = by_model(report)["groq/openai/gpt-oss-120b"]
    assert m["requests_per_hour"] == 0.0
    assert m["projected_exhaustion_at"] is None
    assert m["seconds_to_exhaustion"] is None
    assert m["action"] == "idle"
    assert m["throttle_factor"] == 1.0


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), 10_000, "x", True])
def test_invalid_lookback_rejected(bad):
    with pytest.raises(ValueError):
        forecast(cfg(), [], now=NOW, lookback_hours=bad)


def test_from_store_reads_usage_history(store, clock):
    # store fixture cfg is the shipped template; groq model is free there.
    for _ in range(3):
        store.record("groq", "openai/gpt-oss-20b", True, 0.1,
                     usage={"prompt_tokens": 60, "completion_tokens": 40,
                            "total_tokens": 100})
        clock.advance(HOUR)
    report = from_store(store.cfg, store, lookback_hours=6)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["attempts"] == 3
    assert m["tokens"] == 300
    assert m["requests_per_hour"] == pytest.approx(0.5)
    # Quota snapshot was not consumed (record only), so remaining is full-ish;
    # whatever it is, it must be a sane non-negative number.
    assert m["remaining_today"] >= 0
    assert "groq/openai/gpt-oss-20b" in report["rotate_order"]


def test_cli_json_offline(tmp_path, capsys, monkeypatch):
    # Build a minimal validated config via the shipped template is heavy;
    # instead point main() at a stubbed load/Store through monkeypatching
    # the module's seams, proving --json wiring without network or keys.
    import megacook.quota_burn as qb

    class FakeStore:
        cfg = cfg()
        clock = staticmethod(lambda: NOW)

        def quota_snapshot(self):
            return {}

        def tx(self):
            raise AssertionError("history seam should be used in this test")

    monkeypatch.setattr(qb, "_load_config", lambda path=None: cfg())
    monkeypatch.setattr(qb, "_open_store", lambda c: FakeStore())
    monkeypatch.setattr(qb, "_history_rows",
                        lambda store, since, now: rows("groq/openai/gpt-oss-20b", 2))
    assert main(["--json", "--lookback-hours", "10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["free_only"] is True
    assert by_model(out)["groq/openai/gpt-oss-20b"]["attempts"] == 2
    assert main(["--lookback-hours", "10"]) == 0
    assert "groq/openai/gpt-oss-20b" in capsys.readouterr().out
    assert main(["--lookback-hours", "0"]) == 2


def test_monthly_cap_is_binding_over_daily():
    c = cfg()
    c["providers"]["groq"]["monthly"] = 12  # daily headroom is ample, month is not
    history = rows("groq/openai/gpt-oss-20b", 10)  # 1/hr, 2 monthly left
    report = forecast(c, history, now=NOW, lookback_hours=10)
    m = by_model(report)["groq/openai/gpt-oss-20b"]
    assert m["remaining_today"] == 30
    assert m["monthly_remaining"] == 2 and m["binding_remaining"] == 2
    assert m["seconds_to_exhaustion"] == pytest.approx(2 * HOUR)
    assert m["action"] == "throttle"


def test_secret_looking_config_model_blocked_not_redacted_collision():
    c = cfg()
    c["providers"]["groq"]["models"].append(
        {"id": "sk-secret-value", "free": True, "enabled": True,
         "rpm": 1, "daily": 1})
    report = forecast(c, rows("groq/sk-secret-value", 2), now=NOW, lookback_hours=24)
    blob = json.dumps(report)
    assert "sk-secret-value" not in blob
    assert "(redacted)" not in report["rotate_order"]
