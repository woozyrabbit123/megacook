"""Offline local-model swap plan: sequencing, verdicts, rollback.

The planner composes ``local_models.validate_model_id`` (cloud ids refused)
and never loads, unloads or executes anything: it returns an ordered plan
whose every step keeps resident memory inside the budget, or a blocked
verdict with no steps at all (fail closed).
"""
import math

import pytest

from megacook.model_swap import plan_model_swap


def actions(plan):
    return [(s["action"], s["model"]) for s in plan["steps"]]


def test_load_first_when_overlap_fits():
    plan = plan_model_swap({"a:8b": 5000}, {"b:8b": 5000}, ram_mb=16000)
    assert plan["verdict"] == "fits"
    assert plan["strategy"] == "load_first"
    # New model resident before the old one goes: no serving gap.
    assert actions(plan) == [("load", "b:8b"), ("unload", "a:8b")]
    assert [s["resident_mb_after"] for s in plan["steps"]] == [10000, 5000]
    assert plan["peak_mb"] == 10000
    assert plan["budget_mb"] == 16000
    assert plan["headroom_mb"] == 11000
    assert plan["shortfall_mb"] == 0
    assert plan["reasons"] == []


def test_unload_first_when_overlap_would_oom():
    plan = plan_model_swap({"a:32b": 20000}, {"b:32b": 20000}, ram_mb=32768)
    assert plan["verdict"] == "fits"
    assert plan["strategy"] == "unload_first"
    assert actions(plan) == [("unload", "a:32b"), ("load", "b:32b")]
    assert plan["peak_mb"] == 20000
    assert all(s["resident_mb_after"] <= plan["budget_mb"] for s in plan["steps"])


def test_kept_models_have_no_steps_and_noop_plan():
    plan = plan_model_swap({"a": 4000, "b": 4000}, {"b": 4000, "c": 4000},
                           ram_mb=16000)
    assert plan["keep"] == ["b"]
    assert actions(plan) == [("load", "c"), ("unload", "a")]
    noop = plan_model_swap({"a": 4000}, {"a": 4000}, ram_mb=16000)
    assert noop["verdict"] == "fits" and noop["strategy"] == "noop"
    assert noop["steps"] == [] and noop["rollback"] == []


def test_largest_first_within_each_phase_deterministic_ties():
    plan = plan_model_swap(
        {"small": 1000, "big": 9000, "mid": 5000},
        {"zeta": 5000, "alpha": 5000, "huge": 9000},
        ram_mb=20000)
    assert plan["strategy"] == "unload_first"  # 15000 + 19000 > 20000
    assert actions(plan) == [
        ("unload", "big"), ("unload", "mid"), ("unload", "small"),
        ("load", "huge"), ("load", "alpha"), ("load", "zeta"),
    ]


def test_rollback_restores_current_without_exceeding_budget():
    plan = plan_model_swap({"a": 5000, "keep": 3000},
                           {"b": 6000, "keep": 3000}, ram_mb=16000)
    assert plan["strategy"] == "load_first"
    # Rollback unloads the new model before reloading the old one, so it
    # never peaks above max(current, desired) even though the plan did.
    assert [(s["action"], s["model"]) for s in plan["rollback"]] == [
        ("unload", "b"), ("load", "a")]
    assert plan["rollback"][-1]["resident_mb_after"] == plan["current_mb"]
    assert all(s["resident_mb_after"] <= plan["budget_mb"]
               for s in plan["rollback"])


def test_same_id_changed_size_is_a_replacement_not_a_keep():
    plan = plan_model_swap({"a": 5000}, {"a": 3000}, ram_mb=16000)
    assert plan["keep"] == []
    assert actions(plan) == [("load", "a"), ("unload", "a")]
    assert plan["desired_mb"] == 3000


def test_catalog_resolves_bare_ids():
    catalog = {"a:8b": 5000, "b:8b": 6000}
    plan = plan_model_swap(["a:8b"], ["b:8b"], ram_mb=16000, catalog=catalog)
    assert plan["verdict"] == "fits"
    assert actions(plan) == [("load", "b:8b"), ("unload", "a:8b")]
    assert plan["desired_mb"] == 6000


def test_unknown_model_fails_closed():
    plan = plan_model_swap(["a:8b"], ["mystery:70b"], ram_mb=64000,
                           catalog={"a:8b": 5000})
    assert plan["verdict"] == "blocked"
    assert plan["steps"] == [] and plan["rollback"] == []
    assert any("mystery:70b" in r and "unknown" in r for r in plan["reasons"])
    # Unknown current model too: its unload size is unprovable.
    plan = plan_model_swap(["ghost"], ["a:8b"], ram_mb=64000,
                           catalog={"a:8b": 5000})
    assert plan["verdict"] == "blocked" and plan["steps"] == []


def test_insufficient_ram_blocked_with_shortfall_and_no_steps():
    plan = plan_model_swap({"a": 5000}, {"b": 40000}, ram_mb=32768,
                           reserve_mb=2048)
    assert plan["verdict"] == "blocked"
    assert plan["steps"] == [] and plan["rollback"] == []
    assert plan["budget_mb"] == 30720
    assert plan["shortfall_mb"] == 40000 - 30720
    assert any("exceeds" in r for r in plan["reasons"])


def test_reserve_can_block_what_raw_ram_would_fit():
    assert plan_model_swap({}, {"b": 15000}, ram_mb=16000)["verdict"] == "fits"
    plan = plan_model_swap({}, {"b": 15000}, ram_mb=16000, reserve_mb=2048)
    assert plan["verdict"] == "blocked"


def test_cloud_and_invalid_ids_blocked():
    for bad in ("gpt-oss:cloud", "model-cloud", "has space", "", "x" * 300):
        plan = plan_model_swap({}, {bad: 1000}, ram_mb=16000)
        assert plan["verdict"] == "blocked", bad
        assert plan["steps"] == []


@pytest.mark.parametrize("size", [math.nan, math.inf, -math.inf, 0, -1,
                                  True, "5000", None, 1 << 30])
def test_untrustworthy_sizes_fail_closed(size):
    plan = plan_model_swap({}, {"b": size}, ram_mb=1 << 20)
    assert plan["verdict"] == "blocked"
    assert plan["steps"] == []


@pytest.mark.parametrize("ram", [math.nan, math.inf, 0, -1, True, "16G",
                                 None, 1 << 40])
def test_untrustworthy_ram_raises(ram):
    with pytest.raises(ValueError):
        plan_model_swap({}, {"b": 1000}, ram_mb=ram)


@pytest.mark.parametrize("reserve", [math.nan, math.inf, -1, True, "x"])
def test_untrustworthy_reserve_raises(reserve):
    with pytest.raises(ValueError):
        plan_model_swap({}, {"b": 1000}, ram_mb=16000, reserve_mb=reserve)


def test_duplicates_and_bare_string_fail_closed():
    plan = plan_model_swap(["a", "a"], ["b"], ram_mb=16000,
                           catalog={"a": 1000, "b": 1000})
    assert plan["verdict"] == "blocked" and plan["steps"] == []
    with pytest.raises(ValueError):
        plan_model_swap("a", ["b"], ram_mb=16000, catalog={"a": 1, "b": 1})


def test_current_over_budget_still_plans_unload_first_with_warning():
    plan = plan_model_swap({"a": 20000}, {"b": 8000}, ram_mb=16000)
    assert plan["verdict"] == "fits"
    assert plan["strategy"] == "unload_first"
    assert plan["peak_mb"] == 20000  # pre-existing, no step makes it worse
    assert all(s["resident_mb_after"] < 20000 for s in plan["steps"])
    assert any("already exceed" in r for r in plan["reasons"])


def test_empty_desired_unloads_all_and_rollback_reloads():
    plan = plan_model_swap({"a": 5000, "b": 3000}, {}, ram_mb=16000)
    assert plan["verdict"] == "fits"
    assert plan["strategy"] == "unload_only"
    assert actions(plan) == [("unload", "a"), ("unload", "b")]
    # Even a reserve larger than RAM cannot block unloading everything.
    assert plan_model_swap({"a": 5000}, {}, ram_mb=4096,
                           reserve_mb=8192)["verdict"] == "fits"
    assert [(s["action"], s["model"]) for s in plan["rollback"]] == [
        ("load", "a"), ("load", "b")]
    assert plan["rollback"][-1]["resident_mb_after"] == 8000


def test_plan_is_offline_and_json_shaped():
    import json
    plan = plan_model_swap({"a": 5000}, {"b": 5000}, ram_mb=16000)
    assert plan["executes"] is False
    json.dumps(plan)  # no sets / tuples leaking into the result
