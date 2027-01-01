"""Behavioural tests for megacook.demand_forecast_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.demand_forecast_flow import (
    DemandForecastError, buckets_from_jobs, capacity_from_remaining,
    plan_demand_forecast,
)

FREE = {"free": True, "paid": False}
HOUR = 3600


def hist(counts, start=0):
    return [{"start_ts": start + i * HOUR, "arrivals": c}
            for i, c in enumerate(counts)]


def cap(cid="remote", slots=10, **kw):
    return {"id": cid, "slots": slots, **FREE, **kw}


def plan(counts, capacity=None, **kw):
    kw.setdefault("now", len(counts) * HOUR)
    kw.setdefault("bucket_seconds", HOUR)
    return plan_demand_forecast(hist(counts),
                                [cap()] if capacity is None else capacity, **kw)


def test_constant_series_forecasts_constant_with_tight_interval():
    p = plan([10] * 48, horizon_buckets=6, season_length=24)
    assert [f["point"] for f in p["forecast"]] == [10.0] * 6
    assert all(f["lower"] <= 10.0 <= f["upper"] for f in p["forecast"])
    assert p["confidence"] == "high"
    assert p["backtest"]["mae"] == 0.0
    json.dumps(p, allow_nan=False)


def test_rising_trend_holt_projects_upwards():
    p = plan(list(range(0, 48, 2)), horizon_buckets=4, season_length=24,
             seasonal_weight=0.0)
    points = [f["point"] for f in p["forecast"]]
    assert points == sorted(points)
    assert points[0] > 46


def test_seasonal_naive_blend_repeats_daily_shape():
    day = [0] * 12 + [20] * 12
    p = plan(day * 3, horizon_buckets=24, season_length=24,
             seasonal_weight=1.0)
    assert [f["point"] for f in p["forecast"]] == [float(x) for x in day]
    assert [f["seasonal_naive"] for f in p["forecast"]] == \
        [float(x) for x in day]


def test_blend_is_between_holt_and_seasonal():
    counts = [5, 15] * 24
    p = plan(counts, horizon_buckets=2, season_length=2, seasonal_weight=0.5)
    for f in p["forecast"]:
        lo, hi = sorted([f["holt"], f["seasonal_naive"]])
        assert lo <= f["point"] <= hi


def test_interval_widens_with_horizon_and_covers_backtest():
    counts = [10 + (7 if i % 3 == 0 else -3) for i in range(48)]
    p = plan(counts, horizon_buckets=8, season_length=24)
    # Half-width above the point (lower is floored at zero).
    widths = [f["upper"] - f["point"] for f in p["forecast"]]
    assert widths == sorted(widths)
    assert widths[-1] > widths[0] > 0
    assert 0.0 <= p["backtest"]["interval_coverage"] <= 1.0
    assert p["backtest"]["mae"] > 0
    assert p["backtest"]["rmse"] >= p["backtest"]["mae"]


def test_backtest_reports_bias_and_smape():
    p = plan(list(range(48)), horizon_buckets=6, season_length=24,
             seasonal_weight=0.0)
    bt = p["backtest"]
    assert bt["available"] is True and bt["holdout_buckets"] >= 1
    assert bt["actual_total"] == sum(range(48 - bt["holdout_buckets"], 48))
    assert 0.0 <= bt["smape"] <= 2.0
    assert math.isfinite(bt["bias"])


def test_thin_history_low_confidence_conservative_plan():
    p = plan([100, 100, 100], horizon_buckets=4, season_length=24,
             current_workers=0, tasks_per_worker=10)
    assert p["confidence"] == "low"
    assert p["planning_basis"] == "lower_interval"
    # Ramp: at most one extra prewarmed worker per bucket on thin data.
    assert [s["planned_workers"] for s in p["prewarm"]] == [1, 2, 3, 4]
    assert p["backtest"]["available"] is False


def test_empty_and_single_bucket_history_do_not_crash():
    p = plan([], horizon_buckets=3, now=0)
    assert p["confidence"] == "low"
    assert [f["point"] for f in p["forecast"]] == [0.0] * 3
    assert p["recommended_workers"] == 0
    p = plan([7], horizon_buckets=2, season_length=24)
    assert p["confidence"] == "low"
    assert all(f["point"] >= 0 for f in p["forecast"])


def test_paid_and_unknown_capacity_never_counts():
    counts = [50] * 48
    p = plan(counts, capacity=[
        {"id": "paid", "slots": 100, "free": False, "paid": True},
        {"id": "mystery", "slots": 100},
        {"id": "half", "slots": 100, "free": True},  # paid unproven
        cap("free", slots=2),
    ], horizon_buckets=3, season_length=24, tasks_per_worker=10,
        current_workers=0)
    assert p["capacity"]["proven_free_slots"] == 2
    assert {e["id"]: e["reason"] for e in p["capacity"]["excluded"]} == {
        "paid": "paid_capacity", "mystery": "not_proven_free",
        "half": "not_proven_free"}
    assert all(s["planned_workers"] <= 2 for s in p["prewarm"])
    assert p["unmet_jobs"] > 0  # shortfall reported, not bought away
    assert p["spend_gbp"] == 0.0


def test_no_proven_free_capacity_plans_zero_workers():
    p = plan([50] * 48, capacity=[{"id": "x", "slots": 9, "paid": True,
                                   "free": False}],
             horizon_buckets=2, season_length=24, min_workers=3)
    assert [s["planned_workers"] for s in p["prewarm"]] == [0, 0]
    assert p["recommended_workers"] == 0


def test_max_workers_caps_even_with_free_slots():
    p = plan([100] * 48, capacity=[cap(slots=50)], horizon_buckets=2,
             season_length=24, tasks_per_worker=10, max_workers=3)
    assert all(s["planned_workers"] <= 3 for s in p["prewarm"])


def test_prewarm_scales_ahead_of_forecast_peak():
    # Seasonal peak arrives in bucket 3 of the horizon; lead=2 must
    # already have workers up in bucket 1.
    day = [0, 0, 100, 0]
    p = plan(day * 12, horizon_buckets=4, season_length=4,
             seasonal_weight=1.0, tasks_per_worker=10, current_workers=0,
             prewarm_lead_buckets=2)
    workers = [s["planned_workers"] for s in p["prewarm"]]
    assert workers[2] == 10
    assert workers[0] == 10  # scaled ahead, not at the peak
    assert p["scale_ahead_bucket"] == 0


def test_pending_backlog_adds_to_first_bucket_demand():
    p = plan([0] * 48, horizon_buckets=2, season_length=24,
             pending_jobs=25, tasks_per_worker=10)
    assert p["prewarm"][0]["planned_workers"] == 3
    assert p["prewarm"][0]["backlog_before"] == 25.0
    assert p["unmet_jobs"] == 0.0


def test_kill_switch_plans_no_prewarm_but_still_forecasts():
    p = plan([50] * 48, horizon_buckets=3, season_length=24,
             kill_switch_active=True, current_workers=4)
    assert [s["planned_workers"] for s in p["prewarm"]] == [0, 0, 0]
    assert p["recommended_workers"] == 0
    assert p["kill_switch_active"] is True
    assert p["forecast"][0]["point"] == 50.0


def test_gaps_filled_with_zero_and_partial_bucket_excluded():
    rows = hist([10, 10]) + [{"start_ts": 4 * HOUR, "arrivals": 10},
                             {"start_ts": 5 * HOUR, "arrivals": 999}]
    p = plan_demand_forecast(rows, [cap()], now=5 * HOUR + 60,
                             bucket_seconds=HOUR, horizon_buckets=2,
                             season_length=24)
    assert p["history"]["buckets_used"] == 5  # 0,1,gap,gap,4
    assert p["history"]["gap_buckets_filled"] == 2
    assert p["history"]["partial_bucket_excluded"] is True
    assert p["forecast"][0]["point"] < 20  # 999 partial bucket not trained on


def test_buckets_from_jobs_uses_created_ts():
    jobs = [{"id": f"j{i}", "created_ts": i * 100, "state": "done"}
            for i in range(40)] + \
           [{"id": "old", "created_ts": 0, "state": "pending"}]
    rows = buckets_from_jobs(jobs, bucket_seconds=HOUR, now=2 * HOUR,
                             history_buckets=2)
    assert rows == [{"start_ts": 0, "arrivals": 37},
                    {"start_ts": HOUR, "arrivals": 4}]
    with pytest.raises(DemandForecastError):
        buckets_from_jobs(jobs + [jobs[0]], bucket_seconds=HOUR,
                          now=2 * HOUR, history_buckets=2)
    with pytest.raises(DemandForecastError):  # future arrival
        buckets_from_jobs([{"id": "f", "created_ts": 99 * HOUR}],
                          bucket_seconds=HOUR, now=2 * HOUR,
                          history_buckets=2)


def test_capacity_from_remaining_requires_proven_free():
    pools = [{"provider": "a", "remaining": 5, "pacing_factor": 0.5},
             {"provider": "b", "remaining": 7}]
    rows = capacity_from_remaining(pools, proven_free=["a"])
    p = plan([10] * 48, capacity=rows, horizon_buckets=1, season_length=24)
    assert p["capacity"]["proven_free_slots"] == 5
    assert p["capacity"]["excluded"][0]["id"] == "b"


def test_deterministic_and_inputs_not_mutated():
    counts = [3, 9, 4, 12] * 12
    rows, capacity = hist(counts), [cap(slots=6), cap("z", slots=2)]
    before = copy.deepcopy((rows, capacity))
    kw = dict(now=48 * HOUR, bucket_seconds=HOUR, horizon_buckets=6,
              season_length=4)
    a = plan_demand_forecast(rows, capacity, **kw)
    b = plan_demand_forecast(list(reversed(rows)),
                             list(reversed(capacity)), **kw)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert (rows, capacity) == before


@pytest.mark.parametrize("mutate", [
    lambda r, c, k: r.append(dict(r[0])),                       # dup bucket
    lambda r, c, k: r[0].update(arrivals=-1),
    lambda r, c, k: r[0].update(arrivals=True),
    lambda r, c, k: r[0].update(arrivals=1.5),
    lambda r, c, k: r[0].update(arrivals="10"),
    lambda r, c, k: r[0].update(start_ts=30),                   # unaligned
    lambda r, c, k: r[0].update(extra=1),                       # unknown key
    lambda r, c, k: r[0].update(start_ts=float("nan")),
    lambda r, c, k: c.append(dict(c[0])),                       # dup capacity
    lambda r, c, k: c[0].update(slots=-1),
    lambda r, c, k: c[0].update(free="yes"),
    lambda r, c, k: k.update(alpha=0),
    lambda r, c, k: k.update(alpha=1.5),
    lambda r, c, k: k.update(beta=float("inf")),
    lambda r, c, k: k.update(seasonal_weight=-0.1),
    lambda r, c, k: k.update(horizon_buckets=0),
    lambda r, c, k: k.update(horizon_buckets=10_000),
    lambda r, c, k: k.update(season_length=0),
    lambda r, c, k: k.update(tasks_per_worker=0),
    lambda r, c, k: k.update(current_workers=True),
    lambda r, c, k: k.update(min_workers=9, max_workers=2),
    lambda r, c, k: k.update(pending_jobs=-1),
    lambda r, c, k: k.update(kill_switch_active="on"),
    lambda r, c, k: k.update(now=-5),
    lambda r, c, k: k.update(bucket_seconds=0),
    lambda r, c, k: k.update(prewarm_lead_buckets=-1),
    lambda r, c, k: k.update(tasks_per_worker=1e-300),
    lambda r, c, k: r[0].update(count=True),  # bool alias of arrivals=10? no: conflict
])
def test_strict_validation(mutate):
    rows, capacity = hist([10] * 48), [cap()]
    kw = dict(now=48 * HOUR, bucket_seconds=HOUR, horizon_buckets=4,
              season_length=24)
    mutate(rows, capacity, kw)
    with pytest.raises(DemandForecastError):
        plan_demand_forecast(rows, capacity, **kw)


def test_future_bucket_rejected_and_error_is_value_error():
    with pytest.raises(ValueError):
        plan_demand_forecast(hist([1], start=10 * HOUR), [cap()], now=HOUR,
                             bucket_seconds=HOUR)
    assert issubclass(DemandForecastError, ValueError)


def test_declining_series_never_forecasts_negative():
    p = plan(list(range(47, -1, -1)), horizon_buckets=12, season_length=24,
             seasonal_weight=0.0)
    assert all(f["point"] >= 0 and f["lower"] >= 0 for f in p["forecast"])


def test_bounds_on_huge_history():
    rows = hist([1] * 5000)
    with pytest.raises(DemandForecastError):
        plan_demand_forecast(rows, [cap()], now=5000 * HOUR,
                             bucket_seconds=HOUR)
