"""Quota forecast: which free lane frees next, and when (megacook.quota)."""
import copy
import json
import time

import pytest

from megacook import quota
from megacook.store import Store

GROQ = "openai/gpt-oss-20b"
GEMINI = "gemini-3.5-flash-lite"


def trimmed(cfg, keep=("groq", "gemini")):
    cfg = copy.deepcopy(cfg)
    cfg["providers"] = {k: v for k, v in cfg["providers"].items() if k in keep}
    for p in cfg["providers"].values():
        p["enabled"] = True
        p["models"] = p["models"][:1]
    return cfg


def lane(report, name):
    return next(l for l in report["lanes"] if l["lane"] == name)


def test_available_now_next_lane_and_zero_spend(cfg, clock):
    cfg = trimmed(cfg)
    report = quota.forecast(cfg, Store(cfg, clock))
    assert report["free_only"] is True and report["spend_gbp"] == 0.0
    assert report["lanes_total"] == 2
    assert report["lanes_available_now"] == 2
    assert report["next_lane"]["available_now"] is True
    assert report["next_lane"]["wait_seconds"] == 0.0
    groq = lane(report, f"groq/{GROQ}")
    assert groq["available_now"] and groq["blockers"] == []
    assert groq["rpm_remaining"] == groq["rpm_limit"] == 10
    assert groq["daily_remaining"] == 100
    assert groq["daily_reset_iso"].endswith("T00:00:00Z")
    assert report["earliest_quota_reset_at"] <= groq["daily_reset_at"]
    json.dumps(report)  # fully JSON-serialisable
    text = quota.render_text(report)
    assert "available now" in text and "£0.00" in text


def test_disabled_providers_and_models_are_not_lanes(cfg, clock):
    cfg = trimmed(cfg)
    cfg["providers"]["gemini"]["enabled"] = False
    report = quota.forecast(cfg, Store(cfg, clock))
    assert [l["provider"] for l in report["lanes"]] == ["groq"]
    assert report["providers_disabled"] == 1


def test_rpm_exhaustion_forecasts_minute_window_free_time(cfg, clock):
    cfg = trimmed(cfg, keep=("groq",))
    p = cfg["providers"]["groq"]
    p["rpm"] = p["models"][0]["rpm"] = 2
    store = Store(cfg, clock)
    assert store.consume("groq", GROQ) and store.consume("groq", GROQ)
    clock.advance(10)
    report = quota.forecast(cfg, store)
    groq = lane(report, f"groq/{GROQ}")
    assert not groq["available_now"] and groq["rpm_remaining"] == 0
    assert [b["reason"] for b in groq["blockers"]] == ["rpm_exhausted", "rpm_exhausted"]
    # Both events landed at t0; the window frees at t0+60, i.e. in 50s.
    assert groq["wait_seconds"] == pytest.approx(50.0)
    assert groq["estimated"] is False
    assert report["next_lane"]["lane"] == f"groq/{GROQ}"
    assert "frees in 50s" in quota.render_text(report)


def test_cooldown_and_daily_exhaustion_pick_earliest_lane(cfg, clock):
    cfg = trimmed(cfg)
    cfg["providers"]["gemini"]["daily"] = 1
    cfg["providers"]["gemini"]["models"][0]["daily"] = 1
    store = Store(cfg, clock)
    assert store.consume("gemini", GEMINI)  # daily quota gone until reset
    store.cool("groq", retry_after=600)
    clock.advance(61)  # clear gemini's minute window; daily still exhausted
    report = quota.forecast(cfg, store)
    assert report["lanes_available_now"] == 0
    groq, gemini = lane(report, f"groq/{GROQ}"), lane(report, f"gemini/{GEMINI}")
    assert [b["reason"] for b in groq["blockers"]] == ["cooldown"]
    assert groq["cooldown_until"] == pytest.approx(clock.now + 539)
    assert {b["reason"] for b in gemini["blockers"]} == {"daily_exhausted"}
    assert gemini["next_available_at"] == gemini["daily_reset_at"]
    # Cooldown (minutes) beats the midnight reset: groq is the next lane.
    assert report["next_lane"]["lane"] == f"groq/{GROQ}"
    assert report["lanes"][0]["lane"] == f"groq/{GROQ}"


def test_priority_reserve_blocks_background_until_reset(cfg, clock):
    cfg = trimmed(cfg, keep=("groq",))
    cfg.setdefault("priority", {})["interactive_reserve_fraction"] = 0.5
    p = cfg["providers"]["groq"]
    p["daily"] = p["models"][0]["daily"] = 10
    p["rpm"] = p["models"][0]["rpm"] = 100
    store = Store(cfg, clock)
    for _ in range(6):  # interactive may eat into its own reserve
        assert store.consume("groq", GROQ, priority="interactive")
    clock.advance(61)
    background = quota.forecast(cfg, store, priority="background")
    groq = lane(background, f"groq/{GROQ}")
    assert not groq["available_now"]
    assert {b["reason"] for b in groq["blockers"]} == {"priority_reserve"}
    assert groq["next_available_at"] == groq["daily_reset_at"]
    assert groq["daily_remaining"] == 4  # quota exists, just not for background
    interactive = quota.forecast(cfg, store, priority="interactive")
    assert lane(interactive, f"groq/{GROQ}")["available_now"]


def test_provider_headers_are_advisory_not_a_blocker(cfg, clock):
    cfg = trimmed(cfg, keep=("groq",))
    store = Store(cfg, clock)
    store.record_rate_limit_headers("groq", GROQ, {
        "remaining_requests": 0, "limit_requests": 10,
        "reset_at": clock.now + 3600})
    groq = lane(quota.forecast(cfg, store), f"groq/{GROQ}")
    assert groq["available_now"]  # local buckets are the authority
    assert groq["provider_headers"]["remaining_requests"] == 0


def test_forecast_is_read_only(cfg, clock):
    cfg = trimmed(cfg)
    store = Store(cfg, clock)
    assert store.consume("groq", GROQ)
    store.cool("gemini", retry_after=300)
    before = store.quota_snapshot()
    quota.forecast(cfg, store)
    quota.forecast(cfg, store, priority="background")
    assert store.quota_snapshot() == before


def test_malformed_snapshot_and_non_free_model_fail_closed(cfg, clock):
    cfg = trimmed(cfg, keep=("groq",))
    store = Store(cfg, clock)
    snap = store.quota_snapshot()
    snap["groq"]["buckets"][f"model:groq/{GROQ}"]["daily_remaining"] = float("nan")
    report = quota.forecast_from_snapshot(cfg, snap, clock.now)
    groq = lane(report, f"groq/{GROQ}")
    assert not groq["available_now"] and groq["next_available_at"] is None
    assert groq["blockers"][0]["reason"] == "invalid_state"
    assert report["next_lane"] is None

    cfg["providers"]["groq"]["models"][0]["free"] = False
    report = quota.forecast(cfg, store)
    assert not lane(report, f"groq/{GROQ}")["available_now"]

    with pytest.raises(ValueError):
        quota.forecast_from_snapshot(cfg, snap, clock.now, priority="urgent")
    with pytest.raises(ValueError):
        quota.forecast_from_snapshot(cfg, snap, float("inf"))


def test_zero_rpm_never_frees(cfg, clock):
    cfg = trimmed(cfg, keep=("groq",))
    p = cfg["providers"]["groq"]
    p["rpm"] = p["models"][0]["rpm"] = 0
    groq = lane(quota.forecast(cfg, Store(cfg, clock)), f"groq/{GROQ}")
    assert not groq["available_now"] and groq["next_available_at"] is None
    assert {b["reason"] for b in groq["blockers"]} == {"rpm_exhausted"}


def test_main_json_exit_codes_and_missing_state(cfg, clock, monkeypatch, capsys, tmp_path):
    cfg = trimmed(cfg, keep=("groq",))
    store = Store(cfg, clock)
    monkeypatch.setattr(quota, "load", lambda path=None: cfg)
    assert quota.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["lanes_available_now"] == 1

    with store.tx() as db:
        db.execute("INSERT INTO cooldowns VALUES(?,?,?)",
                   ("groq", time.time() + 600, 1))
    assert quota.main([]) == 1  # none free now, forecast still prints
    assert "next lane: groq/" in capsys.readouterr().out
    assert quota.main(["--provider", "nope"]) == 2
    capsys.readouterr()

    # Missing quota DB: error, and forecasting must not create it.
    cfg["server"]["state_dir"] = str(tmp_path / "never-created")
    assert quota.main([]) == 2
    assert not (tmp_path / "never-created").exists()
