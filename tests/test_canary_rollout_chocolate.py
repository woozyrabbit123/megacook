"""Offline canary rollout planning: staged %, evidence verdicts, £0 wall."""
import json

import pytest

from megacook.canary_rollout import (
    CanaryError, CanaryThresholds, format_canary_plan, plan_canary_rollout,
)
from megacook.quality import QualityStore

NOW = 1_800_000_000.0
CAND = "openrouter/acme/candidate-v2:free"
INC = "openrouter/acme/incumbent-v1:free"
CATS = ("code", "chat", "reasoning")


def cfg(candidate_free=True, allowed=None, extra_models=()):
    provider = {"models": [
        {"id": "acme/candidate-v2:free", "free": candidate_free},
        {"id": "acme/incumbent-v1:free", "free": True},
        *extra_models,
    ]}
    if allowed is not None:
        provider["allowed_classes"] = allowed
    return {"providers": {"openrouter": provider}}


def store(tmp_path, cand_score=0.9, inc_score=0.85, n=12, catastrophic=0,
          ts=None):
    qs = QualityStore(tmp_path / "q.json", clock=lambda: NOW)
    for cat in CATS:
        for i in range(n):
            qs.record(CAND, cat, cand_score, ts=NOW if ts is None else ts,
                      catastrophic=i < catastrophic)
            qs.record(INC, cat, inc_score, ts=NOW if ts is None else ts)
    return qs


def report(passed_per_cat=9, total_per_cat=10):
    by = {c: {"total": total_per_cat, "passed": passed_per_cat,
              "pass_rate": passed_per_cat / total_per_cat} for c in CATS}
    total = total_per_cat * len(CATS)
    passed = passed_per_cat * len(CATS)
    return {"total": total, "passed": passed,
            "pass_rate": round(passed / total, 6), "by_category": by,
            "failures": [{"id": f"f{i}", "category": "code", "reason": "x"}
                         for i in range(total - passed)]}


def plan(tmp_path, **kw):
    kw.setdefault("incumbent", INC)
    kw.setdefault("categories", CATS)
    if "quality_store" not in kw:
        kw["quality_store"] = store(tmp_path)
    kw.setdefault("eval_report", report())
    kw.setdefault("incumbent_eval_report", report(8))
    kw.setdefault("now", NOW)
    return plan_canary_rollout(cfg(), CAND, **kw)


def codes(p):
    return {r["code"] for r in p["reasons"]}


# --- promote path: staged, never skips ---------------------------------------

def test_promote_advances_exactly_one_stage(tmp_path):
    p = plan(tmp_path, current_percent=5)
    assert p["verdict"] == "promote"
    assert p["current_percent"] == 5 and p["next_percent"] == 10
    assert p["traffic"] == {"candidate_percent": 10, "incumbent_percent": 90}
    assert [s["percent"] for s in p["stages"]] == [1, 5, 10, 25, 50, 100]
    assert [s["status"] for s in p["stages"]] == [
        "done", "current", "next", "pending", "pending", "pending"]
    assert p["executes"] is False and p["cost_gbp"] == 0
    json.dumps(p)  # plan is a plain serialisable artefact


def test_promote_from_zero_starts_at_first_stage(tmp_path):
    p = plan(tmp_path, current_percent=0)
    assert (p["verdict"], p["next_percent"]) == ("promote", 1)


def test_full_rollout_with_good_evidence_holds_at_100(tmp_path):
    p = plan(tmp_path, current_percent=100)
    assert (p["verdict"], p["next_percent"]) == ("hold", 100)
    assert "full_rollout_sustained" in codes(p)


def test_custom_steps_respected(tmp_path):
    p = plan(tmp_path, current_percent=2, steps=(2, 20, 100))
    assert (p["verdict"], p["next_percent"]) == ("promote", 20)


def test_categories_default_from_eval_report(tmp_path):
    p = plan(tmp_path, categories=None, current_percent=0)
    assert p["categories"] == sorted(CATS)
    assert p["verdict"] == "promote"


# --- rollback path -------------------------------------------------------------

def test_rollback_on_low_quality(tmp_path):
    p = plan(tmp_path, quality_store=store(tmp_path, cand_score=0.3),
             current_percent=25)
    assert (p["verdict"], p["next_percent"]) == ("rollback", 0)
    assert "quality_below_floor" in codes(p)


def test_rollback_on_quality_regression_vs_incumbent(tmp_path):
    # 0.72 clears the 0.60 floor but regresses 0.13 vs incumbent 0.85.
    p = plan(tmp_path, quality_store=store(tmp_path, cand_score=0.72),
             current_percent=10)
    assert p["verdict"] == "rollback"
    assert "quality_regression" in codes(p)


def test_rollback_on_low_eval_pass_rate(tmp_path):
    p = plan(tmp_path, eval_report=report(4), current_percent=10)
    assert p["verdict"] == "rollback"
    assert "eval_below_floor" in codes(p)


def test_rollback_on_repeated_catastrophic(tmp_path):
    p = plan(tmp_path, quality_store=store(tmp_path, catastrophic=2),
             current_percent=10)
    assert p["verdict"] == "rollback"
    assert "catastrophic_failures" in codes(p)


def test_rollback_beats_thin_evidence_elsewhere(tmp_path):
    # Catastrophic evidence is real even if the eval report is missing.
    p = plan(tmp_path, quality_store=store(tmp_path, catastrophic=3),
             eval_report=None, current_percent=10)
    assert p["verdict"] == "rollback"


# --- hold path: thin / unknown / grey evidence --------------------------------

def test_hold_on_thin_quality_samples(tmp_path):
    p = plan(tmp_path, quality_store=store(tmp_path, n=3), current_percent=5)
    assert (p["verdict"], p["next_percent"]) == ("hold", 5)
    assert "quality_thin" in codes(p)


def test_hold_without_any_evidence(tmp_path):
    p = plan(tmp_path, quality_store=None, eval_report=None,
             incumbent_eval_report=None, current_percent=5)
    assert (p["verdict"], p["next_percent"]) == ("hold", 5)
    assert {"quality_unknown", "eval_unknown"} <= codes(p)


def test_hold_on_thin_eval(tmp_path):
    p = plan(tmp_path, eval_report=report(2, 2), current_percent=5)
    assert p["verdict"] == "hold"
    assert "eval_thin" in codes(p)


def test_hold_on_missing_eval_category(tmp_path):
    rep = report()
    del rep["by_category"]["chat"]
    rep["total"] -= 10
    rep["passed"] -= 9
    rep["pass_rate"] = round(rep["passed"] / rep["total"], 6)
    rep["failures"] = rep["failures"][:rep["total"] - rep["passed"]]
    p = plan(tmp_path, eval_report=rep, current_percent=5)
    assert p["verdict"] == "hold"
    assert "eval_category_thin" in codes(p)


def test_hold_on_inconsistent_eval_report(tmp_path):
    rep = report()
    rep["passed"] = rep["total"]  # pass_rate/failures now contradict it
    p = plan(tmp_path, eval_report=rep, current_percent=5)
    assert p["verdict"] == "hold"
    assert "eval_inconsistent" in codes(p)


def test_hold_on_grey_zone_quality(tmp_path):
    # Above the rollback floor, below floor+margin: not enough to promote.
    p = plan(tmp_path, quality_store=store(tmp_path, cand_score=0.63,
                                           inc_score=0.60),
             current_percent=5)
    assert p["verdict"] == "hold"
    assert "quality_grey_zone" in codes(p)


def test_hold_on_single_catastrophic(tmp_path):
    p = plan(tmp_path, quality_store=store(tmp_path, catastrophic=1),
             current_percent=5)
    assert p["verdict"] == "hold"
    assert "catastrophic_single" in codes(p)


def test_hold_when_incumbent_baseline_thin(tmp_path):
    qs = QualityStore(tmp_path / "q.json", clock=lambda: NOW)
    for cat in CATS:
        for _ in range(12):
            qs.record(CAND, cat, 0.9, ts=NOW)
    p = plan(tmp_path, quality_store=qs, current_percent=5)
    assert p["verdict"] == "hold"
    assert "incumbent_quality_thin" in codes(p)


def test_hold_on_future_dated_quality_evidence(tmp_path):
    p = plan(tmp_path, quality_store=store(tmp_path, ts=NOW + 100_000),
             current_percent=5)
    assert p["verdict"] == "hold"
    assert "quality_unknown" in codes(p)


def test_hold_when_quality_store_raises(tmp_path):
    class Broken:
        def summary(self, *a, **k):
            raise RuntimeError("disk gone")
    p = plan(tmp_path, quality_store=Broken(), current_percent=5)
    assert p["verdict"] == "hold"
    assert "quality_unknown" in codes(p)


# --- proven-free wall + routing eligibility ------------------------------------

def test_unproven_candidate_never_promotes(tmp_path):
    for bad_cfg, cand in [
        (cfg(candidate_free=False), CAND),                      # not marked free
        (cfg(), "openrouter/acme/paid-v9"),                     # not :free, unlisted
        (cfg(), "openrouter/acme/ghost:free"),                  # not configured
        ({"providers": {"nous": {"models": [
            {"id": "x/y:free", "free": True}]}}}, "nous/x/y:free"),  # paid provider
    ]:
        p = plan_canary_rollout(
            bad_cfg, cand, incumbent=INC, categories=CATS,
            quality_store=store(tmp_path), eval_report=report(),
            incumbent_eval_report=report(8), now=NOW, current_percent=10)
        assert (p["verdict"], p["next_percent"]) == ("rollback", 0), cand
        assert "not_proven_free" in codes(p)
        assert p["proven_free"] is False


def test_empty_config_rolls_back_not_crashes(tmp_path):
    p = plan_canary_rollout({}, CAND, categories=CATS, now=NOW,
                            current_percent=10)
    assert (p["verdict"], p["next_percent"]) == ("rollback", 0)
    assert "not_proven_free" in codes(p)


def test_provider_allowed_classes_exclude_categories(tmp_path):
    p = plan_canary_rollout(
        cfg(allowed=["code"]), CAND, incumbent=INC, categories=CATS,
        quality_store=store(tmp_path), eval_report=report(),
        incumbent_eval_report=report(8), now=NOW, current_percent=0)
    assert p["categories"] == ["code"]
    assert p["excluded_categories"] == ["chat", "reasoning"]
    assert p["verdict"] == "promote"


def test_no_eligible_category_holds(tmp_path):
    p = plan_canary_rollout(
        cfg(allowed=["extraction"]), CAND, categories=CATS,
        quality_store=store(tmp_path), eval_report=report(),
        now=NOW, current_percent=5)
    assert (p["verdict"], p["next_percent"]) == ("hold", 5)
    assert "no_eligible_category" in codes(p)


# --- structural validation + formatting ----------------------------------------

@pytest.mark.parametrize("kw", [
    {"steps": (5, 5, 100)}, {"steps": (5, 50)}, {"steps": (0, 100)},
    {"steps": (50, 10, 100)}, {"current_percent": 7},
    {"current_percent": -1}, {"categories": ("nonsense_class",)},
    {"categories": ()}, {"incumbent": CAND},
])
def test_structural_errors_raise(tmp_path, kw):
    with pytest.raises(CanaryError):
        plan(tmp_path, **kw)


def test_bad_thresholds_raise():
    with pytest.raises(CanaryError):
        CanaryThresholds(quality_floor=1.5)
    with pytest.raises(CanaryError):
        CanaryThresholds(min_eval_total=0)


def test_format_plan_is_readable(tmp_path):
    text = format_canary_plan(plan(tmp_path, current_percent=5))
    assert "promote" in text and "5% -> 10%" in text and CAND in text
    assert "executes nothing" in text
