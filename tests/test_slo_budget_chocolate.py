"""Offline SLO / error-budget flow (chocolate).

Composes Store.provider_ledger/provider_health, QualityStore.summary and the
offline health checks (quota/autoscaler; never the router probe) into a
freeze/caution/allow rollout verdict.  Ids and counts only; nothing is
executed or sent, and unknown/corrupt input fails closed as ``freeze``.
"""
from __future__ import annotations

import copy
import json
import math

import pytest

from megacook.quality import QualityStore
from megacook.slo_budget import (
    SloTarget,
    evaluate_from_store,
    evaluate_slo,
    format_slo_budget,
)

TARGET = SloTarget(success_rate=0.99, mean_latency_seconds=10.0,
                   min_samples=100, provider_min_samples=20)


def row(requests=1000, failures=5, latency=2.0, recent_attempts=50.0,
        recent_failures=0.0, **extra):
    out = {
        "requests": requests,
        "successes": requests - failures,
        "failures": failures,
        "mean_latency_seconds": latency,
        "recent": {"attempts": recent_attempts,
                   "successes": recent_attempts - recent_failures,
                   "mean_latency_seconds": latency},
    }
    out.update(extra)
    return out


def ledger(**kw):
    return {"alpha": row(**kw)}


# --- happy paths -----------------------------------------------------------

def test_healthy_ledger_allows_rollout_with_budget_math():
    report = evaluate_slo(ledger(), target=TARGET)
    assert report["verdict"] == "allow"
    assert report["rollout_allowed"] is True
    assert report["reasons"] == []
    agg = report["aggregate"]
    assert agg["requests"] == 1000 and agg["failures"] == 5
    assert agg["success_rate"] == pytest.approx(0.995)
    # 1% of 1000 = 10 allowed errors; 5 used, half the budget remains.
    assert agg["error_budget"] == pytest.approx(10.0)
    assert agg["budget_remaining"] == pytest.approx(5.0)
    assert agg["budget_remaining_fraction"] == pytest.approx(0.5)
    assert agg["burn_rate"] == pytest.approx(0.5)
    assert agg["mean_latency_seconds"] == pytest.approx(2.0)
    assert agg["latency_headroom_ratio"] == pytest.approx(5.0)
    assert report["providers"][0]["provider"] == "alpha"
    assert report["providers"][0]["verdict"] == "allow"


def test_exhausted_budget_freezes():
    # Budget is 1% of 10000 = 100 errors; 150 used, burn 1.5.
    report = evaluate_slo(ledger(requests=10000, failures=150), target=TARGET)
    assert report["verdict"] == "freeze"
    assert "error_budget_exhausted" in report["reasons"]
    assert report["aggregate"]["burn_rate"] == pytest.approx(1.5)


def test_recent_burn_at_budget_rate_is_caution():
    # Cumulative burn 0.5, but the recent window burns at exactly 1.0.
    report = evaluate_slo(
        ledger(recent_attempts=100.0, recent_failures=1.0), target=TARGET)
    assert report["verdict"] == "caution"
    assert "recent_burn" in report["reasons"]


def test_zero_request_provider_is_caution_not_silent():
    report = evaluate_slo(
        {"alpha": row(), "beta": row(requests=0, failures=0, latency=None,
                                     recent_attempts=0.0)},
        target=TARGET)
    assert report["verdict"] == "caution"
    assert "provider_no_data" in report["reasons"]


def test_caution_when_budget_nearly_spent():
    # 9 of 10 budget errors used: burn 0.9, remaining fraction 0.1 < 0.25.
    report = evaluate_slo(ledger(failures=9), target=TARGET)
    assert report["verdict"] == "caution"
    assert report["rollout_allowed"] is True
    assert "error_budget_low" in report["reasons"]


def test_fast_burn_freezes_even_with_budget_left():
    # Aggregate burn 0.5, but decayed recent window is failing hard.
    report = evaluate_slo(
        ledger(recent_attempts=100.0, recent_failures=10.0), target=TARGET)
    assert report["aggregate"]["recent_burn_rate"] == pytest.approx(10.0)
    assert report["verdict"] == "freeze"
    assert report["rollout_allowed"] is False
    assert "recent_fast_burn" in report["reasons"]


def test_latency_slo_breach_freezes():
    report = evaluate_slo(ledger(latency=11.0), target=TARGET)
    assert report["verdict"] == "freeze"
    assert "latency_slo_breach" in report["reasons"]


def test_one_breaching_provider_freezes_despite_healthy_aggregate():
    report = evaluate_slo(
        {"alpha": row(requests=10000, failures=10),
         "beta": row(requests=100, failures=10, recent_attempts=5.0)},
        target=TARGET)
    assert report["aggregate"]["burn_rate"] < 1.0
    assert report["verdict"] == "freeze"
    beta = [p for p in report["providers"] if p["provider"] == "beta"][0]
    assert beta["verdict"] == "freeze"


def test_thin_samples_fail_closed():
    report = evaluate_slo(ledger(requests=50, failures=0), target=TARGET)
    assert report["verdict"] == "freeze"
    assert "insufficient_samples" in report["reasons"]


def test_empty_and_missing_ledger_fail_closed():
    for bad in ({}, None, [], "alpha", 42):
        report = evaluate_slo(bad, target=TARGET)
        assert report["verdict"] == "freeze", bad
        assert report["rollout_allowed"] is False


def test_dict_target_accepted_and_unknown_keys_rejected():
    ok = evaluate_slo(ledger(), target={"success_rate": 0.99,
                                        "mean_latency_seconds": 10.0,
                                        "min_samples": 100,
                                        "provider_min_samples": 20})
    assert ok["verdict"] == "allow"
    bad = evaluate_slo(ledger(), target={"success_rate": 0.99, "surprise": 1})
    assert bad["verdict"] == "freeze"
    assert "invalid_target" in bad["reasons"]


@pytest.mark.parametrize("target", [
    SloTarget(success_rate=1.0), SloTarget(success_rate=0.0),
    SloTarget(success_rate=math.nan), SloTarget(success_rate=math.inf),
    SloTarget(success_rate=True), SloTarget(mean_latency_seconds=0),
    SloTarget(mean_latency_seconds=-1), SloTarget(mean_latency_seconds=math.inf),
    SloTarget(min_samples=0), SloTarget(min_samples=True),
    SloTarget(min_samples=10**30), SloTarget(provider_min_samples=0),
    SloTarget(freeze_burn_rate=1.0), SloTarget(freeze_burn_rate=math.nan),
    SloTarget(caution_remaining_fraction=1.5),
    SloTarget(quality_floor=-0.1), "nope", 42,
])
def test_invalid_targets_fail_closed(target):
    report = evaluate_slo(ledger(), target=target)
    assert report["verdict"] == "freeze"
    assert "invalid_target" in report["reasons"]


# --- corrupt / hostile ledger rows -----------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda r: r.update(requests=math.nan),
    lambda r: r.update(requests=math.inf),
    lambda r: r.update(requests=True),
    lambda r: r.update(requests=1000.0),
    lambda r: r.update(requests=-1),
    lambda r: r.update(requests=10**30),
    lambda r: r.update(successes=9999),          # successes+failures != requests
    lambda r: r.update(failures=-1),
    lambda r: r.update(mean_latency_seconds=math.nan),
    lambda r: r.update(mean_latency_seconds=math.inf),
    lambda r: r.update(mean_latency_seconds=-0.5),
    lambda r: r.update(mean_latency_seconds=None),   # latency unknown
    lambda r: r.update(mean_latency_seconds=10**9),
    lambda r: r.pop("recent"),
    lambda r: r.update(recent=None),
    lambda r: r["recent"].update(attempts=math.nan),
    lambda r: r["recent"].update(successes=9999.0),
    lambda r: r["recent"].update(attempts=-1.0),
    lambda r: r.pop("failures"),
    lambda r: r["recent"].update(attempts=99999.0, successes=99999.0),
    lambda r: r["recent"].update(successes=999.0),
])
def test_corrupt_rows_fail_closed(mutate):
    data = ledger()
    mutate(data["alpha"])
    report = evaluate_slo(data, target=TARGET)
    assert report["verdict"] == "freeze"
    assert report["rollout_allowed"] is False
    assert report["reasons"]


@pytest.mark.parametrize("key", ["", "x" * 500, "a\nb", "a\x00b", 42, None])
def test_malformed_provider_ids_fail_closed_and_are_not_echoed(key):
    report = evaluate_slo({key: row()}, target=TARGET)
    assert report["verdict"] == "freeze"
    assert report["providers"] == []


def test_huge_provider_count_fails_closed():
    data = {f"p{i}": row() for i in range(1001)}
    report = evaluate_slo(data, target=TARGET)
    assert report["verdict"] == "freeze"
    assert "too_many_providers" in report["reasons"]


def test_only_ids_and_counts_are_reported():
    secret = "SECRET-PROMPT-TEXT"
    data = {"alpha": row(error=secret, prompt_tokens=123,
                         last_failure_at=999.0)}
    data["alpha"]["recent"]["error"] = secret
    report = evaluate_slo(data, target=TARGET)
    assert secret not in repr(report)
    assert "prompt_tokens" not in repr(report)


def test_inputs_are_not_mutated():
    data = ledger()
    snapshot = copy.deepcopy(data)
    evaluate_slo(data, target=TARGET,
                 health={"quota": {"ok": True, "status": "ok"}},
                 provider_health={"alpha": {"demoted": False}})
    assert data == snapshot


def test_providers_sorted_deterministically():
    report = evaluate_slo({"beta": row(), "alpha": row()}, target=TARGET)
    assert [p["provider"] for p in report["providers"]] == ["alpha", "beta"]


# --- health / provider-health / quality composition -------------------------

def test_unhealthy_or_malformed_health_freezes():
    for health in ({"quota": {"ok": False, "status": "missing"}},
                   {"autoscaler": {"ok": False, "status": "stale"}},
                   {"quota": {"ok": "yes"}},
                   {"quota": "ok"},
                   {"mystery": {"ok": True}},
                   {"quota": {"ok": True, "status": "down"}},
                   {}, "ok", 42):
        report = evaluate_slo(ledger(), target=TARGET, health=health)
        assert report["verdict"] == "freeze", health
    ok = evaluate_slo(ledger(), target=TARGET,
                      health={"quota": {"ok": True, "status": "ok"},
                              "autoscaler": {"ok": True, "status": "ok"}})
    assert ok["verdict"] == "allow"
    assert ok["health"] == {"quota": True, "autoscaler": True}


def test_demoted_providers_caution_or_freeze():
    some = evaluate_slo(
        {"alpha": row(), "beta": row()}, target=TARGET,
        provider_health={"alpha": {"demoted": True},
                         "beta": {"demoted": False}})
    assert some["verdict"] == "caution"
    assert "provider_demoted" in some["reasons"]

    all_demoted = evaluate_slo(
        ledger(), target=TARGET,
        provider_health={"alpha": {"demoted": True}})
    assert all_demoted["verdict"] == "freeze"
    assert "all_providers_demoted" in all_demoted["reasons"]


@pytest.mark.parametrize("provider_health", [
    {}, {"beta": {"demoted": False}},          # missing / unknown provider
    {"alpha": {"demoted": "yes"}}, {"alpha": None}, "nope",
    {"alpha": {"demoted": False, "reasons": ["slow"]}},
    {"alpha": {"demoted": True, "reasons": ["SECRET"]}},
])
def test_malformed_provider_health_fails_closed(provider_health):
    report = evaluate_slo(ledger(), target=TARGET,
                          provider_health=provider_health)
    assert report["verdict"] == "freeze"


def quality_row(**kw):
    out = {"model": "alpha/m1", "category": "code", "quality": 0.9,
           "samples": 20, "effective_samples": 18.0, "catastrophic": 0,
           "sufficient": True, "last_at": 123.0}
    out.update(kw)
    return out


def test_quality_gate():
    ok = evaluate_slo(ledger(), target=TARGET, quality=[quality_row()])
    assert ok["verdict"] == "allow"
    assert ok["quality"][0]["model"] == "alpha/m1"
    assert "last_at" not in repr(ok["quality"])

    for bad in ([quality_row(quality=0.5)],
                [quality_row(sufficient=False)],
                [quality_row(catastrophic=1)],
                [quality_row(quality=math.nan)],
                [quality_row(samples=True)],
                [quality_row(effective_samples=999.0)],
                [quality_row(model="x" * 500)],
                [quality_row(), quality_row()],   # duplicate target
                [], "nope", [None]):
        report = evaluate_slo(ledger(), target=TARGET, quality=bad)
        assert report["verdict"] == "freeze", bad


# --- store composition -------------------------------------------------------

class FakeStore:
    def __init__(self, ledger_data, health_data=None, boom=False):
        self._ledger = ledger_data
        self._health = health_data
        self._boom = boom
        self.calls = []

    def provider_ledger(self):
        self.calls.append("provider_ledger")
        if self._boom:
            raise RuntimeError("SECRET store detail")
        return self._ledger

    def provider_health(self, providers=None):
        self.calls.append("provider_health")
        if self._health is not None:
            return self._health
        return {name: {"demoted": False} for name in (providers or [])}


def test_evaluate_from_store_reads_only():
    store = FakeStore(ledger())
    report = evaluate_from_store(store, target=TARGET)
    assert report["verdict"] == "allow"
    assert store.calls == ["provider_ledger", "provider_health"]


def test_evaluate_from_store_failures_fail_closed_without_leaking():
    for store in (None, object(), FakeStore(ledger(), boom=True),
                  FakeStore(None), FakeStore(ledger(), health_data=None)):
        report = evaluate_from_store(store, target=TARGET)
        if isinstance(store, FakeStore) and not store._boom \
                and store._ledger is not None:
            assert report["verdict"] == "allow"  # health_data=None -> healthy
        else:
            assert report["verdict"] == "freeze"
            assert "SECRET" not in repr(report)


def test_evaluate_from_store_quality_targets():
    class FakeQuality:
        def summary(self, model, category, now=None):
            return quality_row(model=model, category=category)

    store = FakeStore(ledger())
    ok = evaluate_from_store(store, target=TARGET, quality_store=FakeQuality(),
                             quality_targets=[("alpha/m1", "code")])
    assert ok["verdict"] == "allow"

    missing = evaluate_from_store(store, target=TARGET,
                                  quality_targets=[("alpha/m1", "code")])
    assert missing["verdict"] == "freeze"

    mismatched = evaluate_from_store(
        store, target=TARGET,
        quality_store=type("Q", (), {"summary": lambda s, m, c, now=None:
                                     quality_row(model="other", category=c)})(),
        quality_targets=[("alpha/m1", "code")])
    assert mismatched["verdict"] == "freeze"

    for targets in ([("alpha/m1",)], [("alpha/m1", "code", "x")], ["alpha/m1"],
                    [("", "code")], [(42, "code")], "alpha/m1"):
        report = evaluate_from_store(store, target=TARGET,
                                     quality_store=FakeQuality(),
                                     quality_targets=targets)
        assert report["verdict"] == "freeze", targets


def test_evaluate_from_store_bad_now_fails_closed():
    store = FakeStore(ledger())
    for now in (math.nan, math.inf, "now", True):
        report = evaluate_from_store(store, target=TARGET, now=now)
        assert report["verdict"] == "freeze"


def test_real_store_quality_and_health_composition(cfg, store, clock, tmp_path):
    for _ in range(200):
        store.record("alpha", "m1", True, 1.0)
    store.record("alpha", "m1", False, 1.0)
    store.set_state("autoscaler", json.dumps({"timestamp": clock.now}))
    quality = QualityStore(tmp_path / "quality.json", clock=clock)
    for _ in range(5):
        quality.record("alpha/m1", "code", 1.0)

    target = SloTarget(success_rate=0.99, mean_latency_seconds=10.0,
                       min_samples=100, provider_min_samples=20)
    report = evaluate_from_store(
        store, cfg=cfg, target=target, quality_store=quality,
        quality_targets=[("alpha/m1", "code")], now=clock.now)
    assert report["verdict"] == "allow", report
    assert report["aggregate"]["requests"] == 201
    assert report["health"] == {"quota": True, "autoscaler": True}
    assert report["quality"][0]["sufficient"] is True


def test_real_store_stale_autoscaler_freezes(cfg, store, clock):
    for _ in range(200):
        store.record("alpha", "m1", True, 1.0)
    store.set_state("autoscaler",
                    json.dumps({"timestamp": clock.now - 100000}))
    report = evaluate_from_store(store, cfg=cfg, target=TARGET, now=clock.now)
    assert report["verdict"] == "freeze"
    assert "health_not_ok" in report["reasons"]


# --- formatting ---------------------------------------------------------------

def test_format_is_one_line_ids_and_counts_only():
    report = evaluate_slo(ledger(), target=TARGET)
    line = format_slo_budget(report)
    assert "\n" not in line
    assert "verdict=allow" in line
    assert "requests=1000" in line
    for bad in (None, {}, {"verdict": "allow; rm -rf"},
                {"verdict": "allow", "reasons": ["SECRET"],
                 "aggregate": {"requests": "x"}}):
        line = format_slo_budget(bad)
        assert "SECRET" not in line
        assert "rm -rf" not in line
