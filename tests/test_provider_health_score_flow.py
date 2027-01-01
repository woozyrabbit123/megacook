"""Composite provider health score flow: offline, fail-closed, £0."""
import json
import math

import pytest

from megacook.provider_health_score_flow import (
    HealthScoreParams,
    classify_free_status,
    routing_weights,
    score_from_store,
    score_provider,
    score_providers,
)

NOW = 1_800_000_000.0


def obs(**kw):
    base = dict(attempts=40.0, successes=38.0, rate_limits=1.0,
                mean_latency_seconds=1.0, quota_remaining_fraction=0.9,
                heartbeat_at=NOW - 5, last_activity_at=NOW - 5,
                observed_at=NOW)
    base.update(kw)
    return base


def cfg():
    return {
        "providers": {
            "groq": {"enabled": True, "models": [
                {"id": "llama-3.3-70b-versatile", "free": True, "enabled": True}]},
            "gemini": {"enabled": True, "models": [
                {"id": "gemini-2.5-flash", "free": True, "enabled": True}]},
            "nous": {"enabled": True, "models": [
                {"id": "x:free", "free": True, "enabled": True}]},
            "mystery": {"enabled": True, "models": [
                {"id": "m", "free": True, "enabled": True}]},
        },
        "extra_providers": {},
    }


# --- core scoring -------------------------------------------------------

def test_healthy_provider_scores_high_with_components_and_confidence():
    row = score_provider("groq", obs(), free_status="free", now=NOW)
    assert row["verdict"] == "healthy"
    assert row["score"] > 0.75
    assert row["confidence"] > 0.8
    assert set(row["components"]) == {"error", "latency", "quota", "heartbeat"}
    assert all(0.0 <= v <= 1.0 for v in row["components"].values())
    assert row["eligible"] is True and row["stale"] is False
    json.dumps(row)  # JSON-serialisable, no NaN


def test_thin_perfect_sample_is_inconclusive_not_healthy():
    row = score_provider("groq", obs(attempts=2, successes=2, rate_limits=0),
                         free_status="free", now=NOW)
    assert row["verdict"] == "inconclusive"
    assert "thin_sample" in row["flags"]
    assert row["score"] < 0.75  # shrunk toward neutral, never "healthy"
    assert row["confidence"] < 0.35


def test_no_data_is_inconclusive_not_healthy():
    row = score_provider("groq", {}, free_status="free", now=NOW)
    assert row["verdict"] == "inconclusive"
    assert row["effective_attempts"] == 0.0
    assert "no_samples" in row["flags"]


def test_error_and_rate_limit_heavy_provider_is_unhealthy():
    row = score_provider("groq", obs(successes=10, rate_limits=20,
                                     mean_latency_seconds=30.0),
                         free_status="free", now=NOW)
    assert row["verdict"] in ("unhealthy", "degraded")
    assert row["components"]["error"] < 0.3
    assert row["score"] < 0.5


def test_slow_latency_lowers_score_monotonically():
    fast = score_provider("groq", obs(mean_latency_seconds=0.5),
                          free_status="free", now=NOW)
    slow = score_provider("groq", obs(mean_latency_seconds=60.0),
                          free_status="free", now=NOW)
    assert slow["components"]["latency"] < fast["components"]["latency"]
    assert slow["score"] < fast["score"]


def test_quota_exhausted_is_unavailable_with_zero_weight():
    row = score_provider("groq", obs(quota_remaining_fraction=0.0),
                         free_status="free", now=NOW)
    assert row["verdict"] == "unavailable"
    assert row["routing_weight_raw"] == 0.0
    assert "quota_exhausted" in row["flags"]


def test_cooling_provider_is_unavailable():
    row = score_provider("groq", obs(cooling_until=NOW + 600),
                         free_status="free", now=NOW)
    assert row["verdict"] == "unavailable"
    assert row["routing_weight_raw"] == 0.0
    assert "cooling_down" in row["flags"]


def test_low_quota_scores_below_ample_quota():
    low = score_provider("groq", obs(quota_remaining_fraction=0.02),
                         free_status="free", now=NOW)
    ample = score_provider("groq", obs(quota_remaining_fraction=0.95),
                           free_status="free", now=NOW)
    assert low["score"] < ample["score"]


# --- decay / staleness / heartbeat --------------------------------------

def test_old_observation_decays_effective_samples_to_inconclusive():
    params = HealthScoreParams(half_life_seconds=600.0)
    fresh = score_provider("groq", obs(), free_status="free", now=NOW,
                           params=params)
    old = score_provider("groq", obs(observed_at=NOW - 3600,
                                     last_activity_at=NOW - 3600,
                                     heartbeat_at=NOW - 3600),
                         free_status="free", now=NOW, params=params)
    assert old["effective_attempts"] < fresh["effective_attempts"] / 8
    assert old["verdict"] == "inconclusive"
    assert old["stale"] is True and "stale_data" in old["flags"]
    assert old["confidence"] < fresh["confidence"]


def test_stale_flagged_even_when_sample_still_sufficient():
    row = score_provider("groq", obs(attempts=10000, successes=9900,
                                     observed_at=NOW - 7200,
                                     last_activity_at=NOW - 7200,
                                     heartbeat_at=NOW - 5),
                         free_status="free", now=NOW)
    assert row["stale"] is True
    assert "stale_data" in row["flags"]


def test_heartbeat_recency_decays_component():
    fresh = score_provider("groq", obs(heartbeat_at=NOW - 2),
                           free_status="free", now=NOW)
    old = score_provider("groq", obs(heartbeat_at=NOW - 900),
                         free_status="free", now=NOW)
    assert fresh["components"]["heartbeat"] > 0.9
    assert old["components"]["heartbeat"] < 0.05
    assert old["score"] < fresh["score"]
    assert "stale_heartbeat" in old["flags"]


def test_missing_heartbeat_is_neutral_flagged_and_less_confident():
    row = score_provider("groq", obs(heartbeat_at=None),
                         free_status="free", now=NOW)
    full = score_provider("groq", obs(), free_status="free", now=NOW)
    assert row["components"]["heartbeat"] == 0.5
    assert "missing_heartbeat" in row["flags"]
    assert row["confidence"] < full["confidence"]


def test_far_future_heartbeat_fails_closed():
    row = score_provider("groq", obs(heartbeat_at=NOW + 86400),
                         free_status="free", now=NOW)
    assert row["components"]["heartbeat"] == 0.0
    assert "future_heartbeat" in row["flags"]
    assert row["verdict"] != "healthy"


def test_confidence_grows_with_sample_size():
    small = score_provider("groq", obs(attempts=6, successes=6, rate_limits=0),
                           free_status="free", now=NOW)
    big = score_provider("groq", obs(attempts=400, successes=396),
                         free_status="free", now=NOW)
    assert big["confidence"] > small["confidence"] > 0


# --- free pool gating ----------------------------------------------------

def test_paid_and_unknown_excluded_from_free_pool():
    for status in ("paid", "unknown"):
        row = score_provider("x", obs(), free_status=status, now=NOW)
        assert row["eligible"] is False
        assert row["verdict"] == "excluded"
        assert row["routing_weight_raw"] == 0.0
        assert f"excluded_{status}" in row["flags"]


def test_classify_free_status_uses_allowlist_and_model_free_flag():
    c = cfg()
    assert classify_free_status(c, "groq") == "free"
    assert classify_free_status(c, "nous") == "paid"       # hard paid deny
    assert classify_free_status(c, "mystery") == "unknown"  # not allowlisted
    assert classify_free_status(c, "absent") == "unknown"
    c["providers"]["groq"]["models"][0]["free"] = False
    assert classify_free_status(c, "groq") == "unknown"     # unmarked = unknown
    c = cfg()
    c["providers"]["groq"]["enabled"] = False
    assert classify_free_status(c, "groq") == "unknown"
    c = cfg()
    c["providers"]["groq"]["models"] = []
    assert classify_free_status(c, "groq") == "unknown"


def test_classify_openrouter_paid_looking_model_is_unknown():
    c = {"providers": {"openrouter": {"enabled": True, "models": [
        {"id": "openai/gpt-5", "free": True, "enabled": True}]}}}
    assert classify_free_status(c, "openrouter") == "unknown"
    c["providers"]["openrouter"]["models"][0]["id"] = "openai/gpt-oss-120b:free"
    assert classify_free_status(c, "openrouter") == "free"


def test_score_providers_weights_sum_to_one_over_free_pool_only():
    out = score_providers(cfg(), {
        "groq": obs(), "gemini": obs(successes=20, rate_limits=10),
        "nous": obs(), "mystery": obs(),
    }, now=NOW)
    weights = {r["provider"]: r["routing_weight"] for r in out["providers"]}
    assert weights["nous"] == 0.0 and weights["mystery"] == 0.0
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["groq"] > weights["gemini"] > 0
    assert out["free_pool"] == ["groq", "gemini"]
    assert {r["provider"] for r in out["excluded"]} == {"nous", "mystery"}
    assert out["recommendation"] == "route_by_weight"


def test_all_thin_pool_is_explore_only_not_healthy():
    out = score_providers(cfg(), {
        "groq": obs(attempts=1, successes=1, rate_limits=0),
        "gemini": obs(attempts=0, successes=0, rate_limits=0),
    }, now=NOW)
    assert out["recommendation"] == "explore_only"
    assert all(r["verdict"] == "inconclusive"
               for r in out["providers"] if r["eligible"])
    # Exploration weight is capped tiny per provider before normalisation.
    assert all(r["routing_weight_raw"] <= 0.05 + 1e-9
               for r in out["providers"] if r["eligible"])


def test_no_free_pool_recommendation():
    only_bad = {"providers": {k: cfg()["providers"][k]
                              for k in ("nous", "mystery")}}
    out = score_providers(only_bad, {"nous": obs(), "mystery": obs()}, now=NOW)
    assert out["free_pool"] == []
    assert out["recommendation"] == "no_free_provider"
    assert all(r["routing_weight"] == 0.0 for r in out["providers"])


def test_routing_weights_helper_renormalises_eligible_only():
    rows = [
        {"provider": "a", "eligible": True, "routing_weight_raw": 3.0},
        {"provider": "b", "eligible": True, "routing_weight_raw": 1.0},
        {"provider": "c", "eligible": False, "routing_weight_raw": 99.0},
        {"provider": "d", "eligible": True, "routing_weight_raw": float("nan")},
    ]
    w = routing_weights(rows)
    assert w == {"a": pytest.approx(0.75), "b": pytest.approx(0.25),
                 "c": 0.0, "d": 0.0}


# --- hostile inputs ------------------------------------------------------

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -5, "40", True,
                                 10 ** 400, None])
def test_malformed_attempts_never_healthy_never_crash(bad):
    row = score_provider("groq", obs(attempts=bad), free_status="free", now=NOW)
    assert row["verdict"] == "inconclusive"
    assert math.isfinite(row["score"]) and math.isfinite(row["confidence"])
    json.dumps(row, allow_nan=False)


def test_inconsistent_counts_clamped_and_flagged():
    row = score_provider("groq", obs(attempts=10, successes=999,
                                     rate_limits=999),
                         free_status="free", now=NOW)
    assert row["error_rate"] <= 1.0 and row["rate_limit_rate"] <= 1.0
    assert "inconsistent_counts" in row["flags"]
    assert 0.0 <= row["score"] <= 1.0


def test_malformed_observation_shapes_do_not_crash():
    for bad in (None, [], "x", 42, {"attempts": {"nested": 1}}):
        row = score_provider("groq", bad, free_status="free", now=NOW)
        assert row["verdict"] == "inconclusive"
    row = score_provider(None, obs(), free_status="free", now=NOW)
    assert row["eligible"] is False and row["verdict"] == "excluded"


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        HealthScoreParams(min_samples=0)
    with pytest.raises(ValueError):
        HealthScoreParams(half_life_seconds=float("nan"))
    with pytest.raises(ValueError):
        HealthScoreParams(latency_scale_seconds=-1)
    with pytest.raises(ValueError):
        HealthScoreParams(healthy_threshold=0.4, degraded_threshold=0.6)


def test_demoted_hint_penalises_and_flags():
    plain = score_provider("groq", obs(), free_status="free", now=NOW)
    demoted = score_provider("groq", obs(demoted=True), free_status="free",
                             now=NOW)
    assert demoted["score"] < plain["score"]
    assert "demoted" in demoted["flags"]


# --- store adapter --------------------------------------------------------

class FakeStore:
    def __init__(self, ledger=None, health=None, quota=None, headers=None,
                 boom=False):
        self._ledger, self._health = ledger or {}, health or {}
        self._quota, self._headers = quota or {}, headers or {}
        self._boom = boom

    def _maybe_boom(self):
        if self._boom:
            raise RuntimeError("db corrupt")

    def provider_ledger(self):
        self._maybe_boom()
        return self._ledger

    def provider_health(self, providers=None):
        self._maybe_boom()
        return self._health

    def quota_snapshot(self):
        self._maybe_boom()
        return self._quota

    def rate_limit_header_summary(self):
        self._maybe_boom()
        return self._headers


def ledger_row(attempts=40, successes=38, rl=1, latency=1.0, last=NOW - 5):
    return {"requests": 100, "successes": 90, "failures": 10,
            "last_request_at": last, "last_success_at": last,
            "recent": {"attempts": attempts, "successes": successes,
                       "rate_limits": rl, "mean_latency_seconds": latency}}


def quota_row(daily_remaining=900, daily_limit=1000, cooling=None):
    return {"buckets": {"provider:x": {
                "rpm": 60, "minute_remaining": 55,
                "daily_limit": daily_limit, "daily_used": daily_limit - daily_remaining,
                "daily_remaining": daily_remaining}},
            "cooldowns": ({"x": {"until": cooling, "failures": 2}}
                          if cooling else {})}


def test_score_from_store_end_to_end():
    store = FakeStore(
        ledger={"groq": ledger_row(), "gemini": ledger_row(40, 15, 15, 25.0),
                "nous": ledger_row(), "ghost": ledger_row()},
        health={"groq": {"demoted": False}, "gemini": {"demoted": True}},
        quota={"groq": quota_row(), "gemini": quota_row(50, 1000)},
    )
    out = score_from_store(cfg(), store, now=NOW,
                           heartbeats={"groq": NOW - 3, "gemini": NOW - 3})
    by = {r["provider"]: r for r in out["providers"]}
    assert by["groq"]["verdict"] == "healthy"
    assert by["groq"]["routing_weight"] > by["gemini"]["routing_weight"]
    assert by["nous"]["verdict"] == "excluded" and by["nous"]["routing_weight"] == 0
    assert by["ghost"]["free_status"] == "unknown"  # ledger-only = unknown
    assert by["ghost"]["routing_weight"] == 0
    assert sum(r["routing_weight"] for r in out["providers"]) == pytest.approx(1.0)
    json.dumps(out, allow_nan=False)


def test_score_from_store_quota_and_cooldown_and_headers():
    store = FakeStore(
        ledger={"groq": ledger_row(), "gemini": ledger_row()},
        quota={"groq": quota_row(cooling=NOW + 300), "gemini": quota_row()},
        headers={"gemini": {"provider": "gemini", "remaining_requests": 1,
                            "limit_requests": 1000, "remaining_tokens": None,
                            "limit_tokens": None, "reset_at": NOW + 3600,
                            "updated_at": NOW - 10}},
    )
    out = score_from_store(cfg(), store, now=NOW,
                           heartbeats={"groq": NOW, "gemini": NOW})
    by = {r["provider"]: r for r in out["providers"]}
    assert by["groq"]["verdict"] == "unavailable"  # cooling
    assert by["gemini"]["components"]["quota"] < 0.05  # header nearly out
    assert "low_quota_headers" in by["gemini"]["flags"]


def test_score_from_store_stale_headers_ignored():
    store = FakeStore(
        ledger={"groq": ledger_row()},
        quota={"groq": quota_row()},
        headers={"groq": {"provider": "groq", "remaining_requests": 0,
                          "limit_requests": 1000, "remaining_tokens": None,
                          "limit_tokens": None, "reset_at": NOW - 10,
                          "updated_at": NOW - 7200}},
    )
    out = score_from_store(cfg(), store, now=NOW, heartbeats={"groq": NOW})
    by = {r["provider"]: r for r in out["providers"]}
    assert by["groq"]["components"]["quota"] > 0.5
    assert "stale_quota_headers" in by["groq"]["flags"]


def test_score_from_store_store_failure_is_inconclusive_not_healthy():
    out = score_from_store(cfg(), FakeStore(boom=True), now=NOW)
    eligible = [r for r in out["providers"] if r["eligible"]]
    assert eligible and all(r["verdict"] == "inconclusive" for r in eligible)
    assert any(f.startswith("store_error") for r in eligible for f in r["flags"])
    assert out["recommendation"] == "explore_only"


def test_score_from_store_thin_recent_despite_big_cumulative():
    # Cumulative glory must not pin health: only decayed recent counts.
    store = FakeStore(ledger={"groq": ledger_row(attempts=1, successes=1, rl=0)},
                      quota={"groq": quota_row()})
    out = score_from_store(cfg(), store, now=NOW, heartbeats={"groq": NOW})
    by = {r["provider"]: r for r in out["providers"]}
    assert by["groq"]["verdict"] == "inconclusive"


def test_malformed_extra_provider_endpoint_is_unknown_not_free():
    c = {"providers": {"acme": {"enabled": True, "models": [
             {"id": "m", "free": True, "enabled": True}]}},
         "extra_providers": {"acme": "http://evil.example.com/v1"}}
    assert classify_free_status(c, "acme") == "unknown"
    c["extra_providers"]["acme"] = "https://api.acme.example/v1"
    assert classify_free_status(c, "acme") == "free"


def test_exhausted_model_bucket_does_not_zero_provider():
    store = FakeStore(
        ledger={"groq": ledger_row()},
        quota={"groq": {"buckets": {
            "provider:groq": {"rpm": 60, "minute_remaining": 55,
                              "daily_limit": 1000, "daily_remaining": 900},
            "model:groq/dead": {"rpm": 60, "minute_remaining": 0,
                                "daily_limit": 10, "daily_remaining": 0}},
            "cooldowns": {}}})
    out = score_from_store(cfg(), store, now=NOW, heartbeats={"groq": NOW})
    by = {r["provider"]: r for r in out["providers"]}
    assert by["groq"]["verdict"] == "healthy"
    assert by["groq"]["components"]["quota"] > 0.5


def test_real_store_round_trip(cfg, store, clock):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in ("openrouter", "gemini")
    mid = cfg["providers"]["openrouter"]["models"][0]["id"]
    for _ in range(20):
        store.record("openrouter", mid, True, 0.5)
    out = score_from_store(cfg, store, now=clock(),
                           heartbeats={"openrouter": clock()})
    by = {r["provider"]: r for r in out["providers"]}
    assert by["openrouter"]["eligible"] is True
    assert by["openrouter"]["verdict"] == "healthy"
    assert by["openrouter"]["routing_weight"] > 0.5
    # Configured but never observed: inconclusive, tiny exploration weight.
    assert by["gemini"]["verdict"] == "inconclusive"
    assert by["gemini"]["routing_weight"] < by["openrouter"]["routing_weight"]
    json.dumps(out, allow_nan=False)
