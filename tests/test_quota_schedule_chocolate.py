"""Offline quota-aware job scheduler (chocolate).

Wires store.day_window/month_window + quality ordering into a deterministic
assignment plan. No network, no spend: paid/unmarked models are excluded.
"""
import math
from datetime import datetime, timezone

import pytest

from megacook.quality import QualityStore
from megacook.quota_schedule import models_from_config, plan_quota_schedule
from megacook.store import day_window, month_window

# 2027-01-15 12:00 UTC, safely inside a day and a month.
NOW = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc).timestamp()


def model(provider="groq", mid="m1", **kw):
    base = {"provider": provider, "id": mid, "free": True, "daily": 10}
    base.update(kw)
    return base


def by_model(plan):
    return {a["model"]: a for a in plan["assignments"]}


# --- core allocation ---------------------------------------------------------

def test_quality_order_fills_best_model_first():
    plan = plan_quota_schedule(
        [model(mid="low", quality=0.2), model(mid="high", quality=0.9)],
        12, tokens_per_job=100, now=NOW)
    assert plan["fits"] is True and plan["overflow_jobs"] == 0
    assert plan["scheduled_jobs"] == 12
    assert plan["estimated_tokens"] == 1200
    got = by_model(plan)
    assert got["groq/high"]["jobs"] == 10
    assert got["groq/low"]["jobs"] == 2
    assert plan["assignments"][0]["model"] == "groq/high"
    assert plan["assignments"][0]["quality_rank"] == 0


def test_quality_store_ordering_wiring(tmp_path):
    store = QualityStore(tmp_path / "q.json", clock=lambda: NOW)
    for _ in range(5):
        store.record("groq/good", "code", 1.0)
        store.record("groq/bad", "code", 0.0)
    plan = plan_quota_schedule(
        [model(mid="bad"), model(mid="good")], 3,
        now=NOW, category="code", quality_store=store, cfg={})
    assert plan["assignments"][0]["model"] == "groq/good"
    assert plan["assignments"][0]["jobs"] == 3
    assert plan["models"][0]["quality"] > plan["models"][1]["quality"]


def test_deterministic_regardless_of_input_order():
    models = [model(mid="b", quality=0.5), model(mid="a", quality=0.5),
              model(provider="gemini", mid="c", quality=0.5)]
    one = plan_quota_schedule(models, 25, now=NOW)
    two = plan_quota_schedule(list(reversed(models)), 25, now=NOW)
    assert one == two


def test_daily_used_reduces_current_window_only():
    plan = plan_quota_schedule([model(daily=10, daily_used=8)], 5, now=NOW)
    assert [(a["window_index"], a["jobs"]) for a in plan["assignments"]] == \
        [(0, 2), (1, 3)]
    assert plan["assignments"][0]["daily_remaining_after"] == 0


def test_spills_to_next_day_window_with_store_boundaries():
    plan = plan_quota_schedule([model(daily=4)], 9, now=NOW, horizon_days=3)
    assert [a["jobs"] for a in plan["assignments"]] == [4, 4, 1]
    start, end = day_window(NOW, "UTC", "00:00")
    assert plan["assignments"][0]["window_start"] == start
    assert plan["assignments"][0]["window_end"] == end
    assert plan["assignments"][1]["window_start"] == end
    assert plan["fits"] is True


def test_monthly_cap_binds_across_day_windows():
    plan = plan_quota_schedule(
        [model(daily=10, monthly=15)], 25, now=NOW, horizon_days=5)
    assert plan["scheduled_jobs"] == 15
    assert plan["overflow_jobs"] == 10 and plan["fits"] is False
    assert [a["jobs"] for a in plan["assignments"]] == [10, 5]
    mstart, mend = month_window(NOW, "UTC")
    assert plan["assignments"][0]["month_window_start"] == mstart
    assert plan["assignments"][0]["month_window_end"] == mend
    assert plan["assignments"][-1]["monthly_remaining_after"] == 0


def test_monthly_used_and_month_boundary_reset():
    # 2027-01-31 12:00 UTC: tomorrow is a fresh UTC monthly bucket (store
    # monthly windows are always UTC), so the monthly cap resets there.
    jan31 = datetime(2027, 1, 31, 12, 0, tzinfo=timezone.utc).timestamp()
    plan = plan_quota_schedule(
        [model(daily=10, monthly=10, monthly_used=10)], 6,
        now=jan31, horizon_days=3)
    assert plan["fits"] is True
    assert [(a["window_index"], a["jobs"]) for a in plan["assignments"]] == [(1, 6)]


def test_token_cap_binds_below_request_cap():
    plan = plan_quota_schedule(
        [model(daily=100, daily_token_cap=250)], 10,
        tokens_per_job=100, now=NOW, horizon_days=1)
    assert plan["scheduled_jobs"] == 2 and plan["overflow_jobs"] == 8
    assert plan["assignments"][0]["estimated_tokens"] == 200


def test_monthly_token_cap_binds():
    plan = plan_quota_schedule(
        [model(daily=100, monthly_token_cap=300)], 10,
        tokens_per_job=100, now=NOW, horizon_days=4)
    assert plan["scheduled_jobs"] == 3 and plan["overflow_jobs"] == 7


def test_provider_shared_daily_cap_not_double_counted():
    models = [model(mid="a", quality=0.9, provider_daily=12),
              model(mid="b", quality=0.1, provider_daily=12)]
    plan = plan_quota_schedule(models, 20, now=NOW, horizon_days=1)
    assert plan["scheduled_jobs"] == 12 and plan["overflow_jobs"] == 8
    got = by_model(plan)
    assert got["groq/a"]["jobs"] == 10 and got["groq/b"]["jobs"] == 2


def test_overflow_flagged_and_next_reset_reported():
    plan = plan_quota_schedule([model(daily=3)], 10, now=NOW, horizon_days=2)
    assert plan["scheduled_jobs"] == 6 and plan["overflow_jobs"] == 4
    assert plan["fits"] is False
    assert plan["next_reset_at"] == day_window(NOW, "UTC", "00:00")[1]
    assert plan["scheduled_jobs"] + plan["overflow_jobs"] == plan["job_count"]


def test_zero_jobs_and_zero_cap():
    plan = plan_quota_schedule([model(daily=0)], 0, now=NOW)
    assert plan["fits"] is True and plan["assignments"] == []
    plan = plan_quota_schedule([model(daily=0)], 3, now=NOW)
    assert plan["overflow_jobs"] == 3 and plan["assignments"] == []
    assert plan["models"][0]["capacity_current_window"] == 0


# --- £0 wall -----------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"free": False}, {"free": None}, {"paid": True},
])
def test_paid_or_unmarked_excluded(bad):
    entry = model()
    entry.update(bad)
    if bad.get("free") is None:
        entry.pop("free")
    plan = plan_quota_schedule([entry, model(mid="ok")], 2, now=NOW)
    assert [a["model"] for a in plan["assignments"]] == ["groq/ok"]
    assert plan["excluded"][0]["model"] == "groq/m1"


def test_paid_provider_and_nonfree_openrouter_refused():
    plan = plan_quota_schedule([
        model(provider="nous", mid="upstage/solar-mini-4-5:free"),
        model(provider="openrouter", mid="openai/gpt-4o"),
        model(provider="openrouter", mid="example/ok:free"),
        model(provider="cohere", mid="not-allowlisted"),
    ], 2, now=NOW)
    assert [a["model"] for a in plan["assignments"]] == \
        ["openrouter/example/ok:free"]
    assert len(plan["excluded"]) == 3


def test_disabled_and_duplicate_excluded():
    plan = plan_quota_schedule(
        [model(enabled=False), model(mid="dup"), model(mid="dup", daily=999)],
        5, now=NOW)
    assert plan["scheduled_jobs"] == 5
    reasons = [e["reason"] for e in plan["excluded"]]
    assert any("disabled" in r for r in reasons)
    assert any("duplicate" in r for r in reasons)
    # The duplicate's larger cap must not widen the first entry's bucket.
    plan = plan_quota_schedule(
        [model(mid="dup", daily=2), model(mid="dup", daily=999)],
        5, now=NOW, horizon_days=1)
    assert plan["scheduled_jobs"] == 2


# --- hostile inputs ----------------------------------------------------------

@pytest.mark.parametrize("cap", [-1, math.nan, math.inf, -math.inf, True,
                                 "10", 1.5, 10 ** 30, None])
def test_invalid_daily_cap_excluded_never_unlimited(cap):
    entry = model(daily=cap)
    if cap is None:
        entry.pop("daily")
    plan = plan_quota_schedule([entry], 3, now=NOW)
    assert plan["scheduled_jobs"] == 0 and plan["overflow_jobs"] == 3
    assert plan["excluded"] and "daily" in plan["excluded"][0]["reason"]


@pytest.mark.parametrize("field,value", [
    ("monthly", math.nan), ("monthly", -5), ("daily_used", -1),
    ("monthly_used", math.inf), ("daily_token_cap", "x"),
    ("provider_daily", -1), ("provider_monthly", math.nan),
])
def test_invalid_optional_caps_excluded(field, value):
    plan = plan_quota_schedule([model(**{field: value})], 1, now=NOW)
    assert plan["scheduled_jobs"] == 0 and plan["excluded"]


def test_used_over_cap_clamps_to_zero_remaining():
    plan = plan_quota_schedule(
        [model(daily=5, daily_used=999)], 2, now=NOW, horizon_days=1)
    assert plan["scheduled_jobs"] == 0 and plan["overflow_jobs"] == 2


@pytest.mark.parametrize("kwargs", [
    {"job_count": -1}, {"job_count": True}, {"job_count": 1.5},
    {"job_count": "3"}, {"job_count": 10 ** 30},
])
def test_invalid_job_count_raises(kwargs):
    with pytest.raises(ValueError):
        plan_quota_schedule([model()], now=NOW, **kwargs)


@pytest.mark.parametrize("kw", [
    {"tokens_per_job": -1}, {"tokens_per_job": math.nan},
    {"tokens_per_job": True}, {"horizon_days": 0},
    {"horizon_days": 367}, {"horizon_days": 1.5},
    {"now": math.nan}, {"now": math.inf}, {"now": -1}, {"now": "x"},
])
def test_invalid_scalars_raise(kw):
    kw.setdefault("now", NOW)
    with pytest.raises(ValueError):
        plan_quota_schedule([model()], 1, **kw)


def test_bad_model_entries_excluded_not_crash():
    plan = plan_quota_schedule(
        [None, "x", {}, {"provider": "groq"}, model(mid="ok")], 1, now=NOW)
    assert plan["scheduled_jobs"] == 1
    assert len(plan["excluded"]) == 4
    with pytest.raises(ValueError):
        plan_quota_schedule(None, 1, now=NOW)
    with pytest.raises(ValueError):
        plan_quota_schedule("groq/m1", 1, now=NOW)


def test_nan_quality_is_neutral_not_crash():
    plan = plan_quota_schedule(
        [model(mid="a", quality=math.nan), model(mid="b", quality=0.9)],
        1, now=NOW)
    assert plan["assignments"][0]["model"] == "groq/b"
    assert plan["models"][1]["quality"] == 0.5


def test_huge_job_count_aggregated_overflow():
    plan = plan_quota_schedule([model(daily=10)], 10 ** 9, now=NOW,
                               horizon_days=7)
    assert plan["scheduled_jobs"] == 70
    assert plan["overflow_jobs"] == 10 ** 9 - 70
    assert len(plan["assignments"]) == 7


# --- timezone windows --------------------------------------------------------

def test_timezone_and_reset_time_windows():
    # 2027-01-15 04:00 UTC is 2027-01-14 23:00 in New York: still the
    # previous NY day window, unlike UTC.
    now = datetime(2027, 1, 15, 4, 0, tzinfo=timezone.utc).timestamp()
    plan = plan_quota_schedule(
        [model(reset_timezone="America/New_York", reset_time="00:00")],
        1, now=now)
    start, end = day_window(now, "America/New_York", "00:00")
    assert plan["assignments"][0]["window_start"] == start
    assert plan["assignments"][0]["window_end"] == end
    assert start != day_window(now, "UTC", "00:00")[0]


def test_reset_time_before_reset_belongs_to_previous_window():
    now = datetime(2027, 1, 15, 5, 0, tzinfo=timezone.utc).timestamp()
    plan = plan_quota_schedule([model(reset_time="06:00")], 1, now=now)
    start, end = day_window(now, "UTC", "06:00")
    assert plan["assignments"][0]["window_start"] == start
    assert plan["assignments"][0]["window_end"] == end
    assert datetime.fromtimestamp(start, timezone.utc).day == 14


@pytest.mark.parametrize("kw", [
    {"reset_timezone": "Not/AZone"}, {"reset_timezone": 5},
    {"reset_time": "25:00"}, {"reset_time": "6pm"}, {"reset_time": None},
])
def test_invalid_window_excluded(kw):
    plan = plan_quota_schedule([model(**kw)], 1, now=NOW)
    assert plan["scheduled_jobs"] == 0 and plan["excluded"]


def test_dst_day_window_spill():
    # US spring-forward 2027-03-14: the NY day window is 23 hours; spilling
    # must land in the next window, not 86400s later in the same one.
    now = datetime(2027, 3, 14, 12, 0, tzinfo=timezone.utc).timestamp()
    plan = plan_quota_schedule(
        [model(daily=1, reset_timezone="America/New_York")], 2, now=now)
    first, second = plan["assignments"]
    assert second["window_start"] == first["window_end"]
    assert first["window_end"] - first["window_start"] == 23 * 3600


# --- config adapter ----------------------------------------------------------

def test_models_from_config_shared_provider_caps():
    cfg = {"providers": {
        "openrouter": {
            "enabled": True, "daily": 50, "monthly": 100,
            "reset_timezone": "UTC", "reset_time": "00:00",
            "models": [
                {"id": "example/a:free", "free": True, "daily": 50},
                {"id": "example/b:free", "free": True, "daily": 50},
            ]},
        "groq": {
            "enabled": False, "daily": 10,
            "models": [{"id": "off", "free": True, "daily": 10}]},
    }}
    models = models_from_config(cfg)
    plan = plan_quota_schedule(models, 60, now=NOW, horizon_days=1)
    # Provider bucket (50) binds, not 50+50; disabled provider excluded.
    assert plan["scheduled_jobs"] == 50 and plan["overflow_jobs"] == 10
    assert any("disabled" in e["reason"] for e in plan["excluded"])


def test_conflicting_duplicates_and_provider_caps_deterministic():
    dup = [model(mid="dup", daily=999), model(mid="dup", daily=2)]
    one = plan_quota_schedule(dup, 5, now=NOW, horizon_days=1)
    two = plan_quota_schedule(list(reversed(dup)), 5, now=NOW, horizon_days=1)
    assert one["scheduled_jobs"] == two["scheduled_jobs"] == 2
    # Omitting the shared provider cap must not bypass it.
    mixed = [model(mid="a", provider_daily=3), model(mid="b")]
    plan = plan_quota_schedule(mixed, 5, now=NOW, horizon_days=1)
    assert plan["scheduled_jobs"] == 3
    assert any("provider" in e["reason"] for e in plan["excluded"])
    plan2 = plan_quota_schedule(list(reversed(mixed)), 5, now=NOW,
                                horizon_days=1)
    assert plan2["scheduled_jobs"] == 3


def test_absurd_now_raises_value_error():
    with pytest.raises(ValueError):
        plan_quota_schedule([model()], 1, now=10 ** 18)


def test_capacity_current_window_standalone_and_zero_jobs():
    plan = plan_quota_schedule(
        [model(mid="a", daily=10, daily_used=4), model(mid="b", daily=7)],
        0, now=NOW)
    caps = {m["model"]: m["capacity_current_window"] for m in plan["models"]}
    assert caps == {"groq/a": 6, "groq/b": 7}
