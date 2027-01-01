"""Model warmup/readiness sequence planner: offline plan only, fail closed."""
import math

import pytest

from megacook.model_warmup_flow import (
    is_routable,
    plan_warmup,
    probe_plan,
    record_warmup_outcome,
)


def model(mid, size=1000, demand=1, **kw):
    return {"model_id": mid, "size_mb": size, "demand": demand, **kw}


def actions(plan):
    return [(s["action"], s["model_id"]) for s in plan["steps"]]


# --- load order / VRAM fit -------------------------------------------------

def test_load_order_by_demand_desc_then_deterministic_ties():
    plan = plan_warmup(
        [model("b", demand=5), model("a", demand=5), model("c", demand=9)],
        vram_mb=10000, reserve_mb=0)
    assert plan["load_order"] == ["c", "a", "b"]
    assert [s["sequence"] for s in plan["steps"]] == [1, 2, 3]


def test_vram_fit_backfills_smaller_model_and_defers_oversized():
    plan = plan_warmup(
        [model("big", size=6000, demand=10), model("mid", size=5000, demand=9),
         model("small", size=3000, demand=1)],
        vram_mb=9000, reserve_mb=0)
    assert plan["load_order"] == ["big", "small"]
    assert plan["planned_mb"] == 9000
    assert plan["free_mb"] == 0
    assert {d["model_id"]: d["reason"] for d in plan["deferred"]} == {
        "mid": "insufficient_vram"}


def test_reserve_is_never_spent_on_loads():
    plan = plan_warmup([model("a", size=9500)], vram_mb=10000, reserve_mb=1000)
    assert plan["load_order"] == []
    assert plan["usable_mb"] == 9000
    assert plan["deferred"][0]["reason"] == "insufficient_vram"


def test_overhead_counts_toward_footprint():
    plan = plan_warmup([model("a", size=8000, overhead_mb=1500)],
                       vram_mb=9000, reserve_mb=0)
    assert plan["load_order"] == []


def test_zero_demand_cold_model_not_loaded_but_pinned_is():
    plan = plan_warmup([model("idle", demand=0), model("pin", demand=0, pinned=True)],
                       vram_mb=10000, reserve_mb=0)
    assert plan["load_order"] == ["pin"]
    assert {d["model_id"]: d["reason"] for d in plan["deferred"]} == {
        "idle": "no_demand"}


def test_unknown_vram_fails_closed_for_new_loads():
    plan = plan_warmup([model("a")], vram_mb=None)
    assert plan["load_order"] == [] and plan["steps"] == []
    assert plan["blocked"][0]["reason"] == "unknown_vram"
    assert plan["free_mb"] is None


def test_unknown_size_cold_model_blocked_never_loaded():
    plan = plan_warmup([model("a", size=None), model("b")],
                       vram_mb=10000, reserve_mb=0)
    assert plan["load_order"] == ["b"]
    assert {d["model_id"]: d["reason"] for d in plan["blocked"]} == {
        "a": "unknown_size"}


# --- resident / eviction ---------------------------------------------------

def test_eviction_only_when_needed_and_before_loads():
    plan = plan_warmup(
        [model("old", size=6000, demand=0, resident=True, ready=True),
         model("hot", size=6000, demand=10)],
        vram_mb=9000, reserve_mb=0)
    assert actions(plan) == [("evict", "old"), ("load", "hot")]
    assert plan["evictions"] == ["old"]


def test_idle_resident_retained_when_it_fits_leftover():
    plan = plan_warmup(
        [model("old", size=1000, demand=0, resident=True, ready=True),
         model("hot", size=6000, demand=10)],
        vram_mb=9000, reserve_mb=0)
    assert plan["evictions"] == []
    assert "old" in plan["retained"]
    assert plan["routable_now"] == ["old"]


def test_pinned_and_in_use_never_evicted_even_overcommitted():
    plan = plan_warmup(
        [model("pin", size=8000, demand=0, resident=True, ready=True, pinned=True),
         model("busy", size=8000, demand=0, resident=True, ready=True, in_use=True),
         model("hot", size=1000, demand=99)],
        vram_mb=10000, reserve_mb=0)
    assert plan["evictions"] == []
    assert plan["overcommitted"] is True
    assert plan["load_order"] == []
    assert set(plan["routable_now"]) == {"pin", "busy"}


def test_unprotected_resident_evicted_to_relieve_overcommit():
    plan = plan_warmup(
        [model("pin", size=9000, resident=True, ready=True, pinned=True),
         model("old", size=4000, demand=0, resident=True, ready=True)],
        vram_mb=10000, reserve_mb=0)
    assert plan["evictions"] == ["old"]


def test_unknown_size_resident_unprotected_evicted_pinned_blocks_loads():
    plan = plan_warmup(
        [model("mystery", size=None, resident=True, ready=True), model("hot", demand=9)],
        vram_mb=10000, reserve_mb=0)
    assert plan["evictions"] == ["mystery"]
    assert plan["load_order"] == ["hot"]

    plan = plan_warmup(
        [model("mystery", size=None, resident=True, ready=True, pinned=True),
         model("hot", demand=9)],
        vram_mb=10000, reserve_mb=0)
    assert plan["evictions"] == [] and plan["load_order"] == []
    assert plan["routable_now"] == ["mystery"]
    assert plan["free_mb"] is None
    assert plan["blocked"][0]["reason"] == "unknown_resident_size"


def test_evictions_oldest_last_used_first():
    plan = plan_warmup(
        [model("newer", size=4000, demand=0, resident=True, ready=True, last_used_at=50),
         model("older", size=4000, demand=0, resident=True, ready=True, last_used_at=10),
         model("hot", size=9000, demand=9)],
        vram_mb=9000, reserve_mb=0)
    assert plan["evictions"] == ["older", "newer"]


# --- probes / readiness gate ----------------------------------------------

def test_load_step_carries_offline_probe_plan_and_gate():
    plan = plan_warmup([model("a", task_classes=["code", "extraction"])],
                       vram_mb=10000, reserve_mb=0)
    step = plan["steps"][0]
    assert plan["offline_plan_only"] is True and plan["executes"] is False
    assert step["gate"] == {"routable_before_probe_pass": False,
                            "requires_probe_pass": True}
    classes = [p["task_class"] for p in step["probes"]]
    assert classes[0] == "chat" and "code" in classes and "extraction" in classes
    assert all(p["prompt"] and p["expect_contains"] and p["max_tokens"] > 0
               for p in step["probes"])
    assert plan["routable_now"] == []
    assert plan["routable_after_probe_pass"] == ["a"]
    assert is_routable(plan, "a") is False
    assert plan["models"]["a"]["status"] == "probe_pending"


def test_resident_not_ready_gets_probe_only_step():
    plan = plan_warmup([model("a", resident=True, ready=False)],
                       vram_mb=10000, reserve_mb=0)
    assert actions(plan) == [("probe", "a")]
    assert plan["routable_now"] == []
    assert plan["routable_after_probe_pass"] == ["a"]


def test_ready_flag_on_cold_model_is_not_trusted():
    plan = plan_warmup([model("a", resident=False, ready=True)],
                       vram_mb=10000, reserve_mb=0)
    assert actions(plan) == [("load", "a")]
    assert plan["routable_now"] == []


def test_probe_plan_is_deterministic_bounded_and_validated():
    p1 = probe_plan(["code", "code", "chat"])
    assert p1 == probe_plan(["code", "chat"])
    assert len(probe_plan(["code", "reasoning", "extraction", "summarising",
                           "drafting", "review"])) <= 4
    with pytest.raises(ValueError):
        probe_plan(["nonsense"])
    with pytest.raises(ValueError):
        probe_plan("code")


# --- failure / quarantine / retry budget -----------------------------------

def test_quarantined_model_not_loaded_or_routable():
    plan = plan_warmup(
        [model("bad", failures=3, quarantined_until=1000), model("good", demand=1)],
        vram_mb=10000, reserve_mb=0, now=500, retry_budget=2)
    assert plan["load_order"] == ["good"]
    assert plan["quarantined"] == [{"model_id": "bad", "reason": "quarantined",
                                     "retry_after": 1000}]
    assert plan["models"]["bad"]["routable_now"] is False


def test_expired_quarantine_half_opens_for_one_probationary_probe():
    plan = plan_warmup([model("bad", failures=3, quarantined_until=100)],
                       vram_mb=10000, reserve_mb=0, now=500, retry_budget=2)
    assert plan["load_order"] == ["bad"]
    assert plan["steps"][0]["reason"] == "probationary_retry"
    assert plan["routable_now"] == []  # still gated on probe pass
    # Budget spent with no quarantine expiry recorded fails closed.
    plan = plan_warmup([model("bad", failures=3)],
                       vram_mb=10000, reserve_mb=0, now=500, retry_budget=2)
    assert plan["load_order"] == []
    assert plan["quarantined"][0]["model_id"] == "bad"


def test_retry_backoff_defers_until_retry_after():
    plan = plan_warmup([model("a", failures=1, retry_after=900)],
                       vram_mb=10000, reserve_mb=0, now=500)
    assert plan["load_order"] == []
    assert plan["deferred"] == [{"model_id": "a", "reason": "retry_backoff",
                                  "retry_after": 900}]
    plan = plan_warmup([model("a", failures=1, retry_after=900)],
                       vram_mb=10000, reserve_mb=0, now=900)
    assert plan["load_order"] == ["a"]


def test_record_failure_backoff_then_quarantine_after_budget():
    state = model("a")
    out = record_warmup_outcome(state, success=False, now=100, retry_budget=2,
                                backoff_base_seconds=30, quarantine_seconds=900)
    assert out["failures"] == 1 and out["ready"] is False
    assert out["retry_after"] == 130 and out["quarantined_until"] is None
    assert out["action"] == "retry_later"
    out2 = record_warmup_outcome(out, success=False, now=130, retry_budget=2,
                                 backoff_base_seconds=30, quarantine_seconds=900)
    assert out2["retry_after"] == 190  # exponential backoff
    out3 = record_warmup_outcome(out2, success=False, now=190, retry_budget=2,
                                 backoff_base_seconds=30, quarantine_seconds=900)
    assert out3["failures"] == 3
    assert out3["quarantined_until"] == 1090
    assert out3["action"] == "quarantine"
    assert out3["evict_recommended"] is True


def test_record_success_clears_failures_and_marks_ready():
    out = record_warmup_outcome(model("a", failures=2, retry_after=50),
                                success=True, now=100)
    assert out["failures"] == 0 and out["ready"] is True and out["resident"] is True
    assert out["retry_after"] is None and out["quarantined_until"] is None
    assert out["action"] == "routable"


def test_failed_pinned_or_in_use_never_evict_recommended():
    for kw in ({"pinned": True}, {"in_use": True, "resident": True}):
        out = record_warmup_outcome(model("a", failures=9, **kw),
                                    success=False, now=0, retry_budget=0)
        assert out["action"] == "quarantine"
        assert out["evict_recommended"] is False
        assert out["ready"] is False


def test_outcome_during_quarantine_does_not_extend_or_clear_it():
    state = model("a", failures=3, quarantined_until=1000)
    for success in (True, False):
        out = record_warmup_outcome(state, success=success, now=500)
        assert out["failures"] == 3 and out["quarantined_until"] == 1000
        assert out["action"] == "remain_quarantined"


def test_quarantined_resident_unprotected_evicted_pinned_retained_not_routable():
    plan = plan_warmup(
        [model("bad", resident=True, ready=True, failures=3, quarantined_until=9999),
         model("pinbad", resident=True, ready=True, pinned=True,
               failures=3, quarantined_until=9999)],
        vram_mb=10000, reserve_mb=0, now=10)
    assert plan["evictions"] == ["bad"]
    assert plan["routable_now"] == []
    assert "pinbad" in plan["retained"]


# --- validation / fail closed ----------------------------------------------

@pytest.mark.parametrize("bad", [
    model("a", size=True), model("a", size=-1), model("a", size=1.5),
    model("a", size="1000"), model("a", demand=-1), model("a", demand=math.inf),
    model("a", demand=True), model("a", failures=-1), model("a", failures=1.5),
    model("a", pinned="yes"), model("a", task_classes="code"),
    model("a", task_classes=["bogus"]), model("a cloud"), model("x:cloud"),
    model(""), model("a", unknown_key=1), {"size_mb": 1},
    model("a", overhead_mb=-5), model("a", retry_after=math.nan),
    model("a", last_used_at=-1),
])
def test_invalid_model_fails_closed(bad):
    with pytest.raises(ValueError):
        plan_warmup([bad], vram_mb=10000)


def test_duplicate_ids_and_bad_policy_values_rejected():
    with pytest.raises(ValueError):
        plan_warmup([model("a"), model("a")], vram_mb=10000)
    for kw in ({"reserve_mb": -1}, {"reserve_mb": True}, {"now": -1},
               {"retry_budget": -1}, {"retry_budget": 1.5},
               {"probe_timeout_seconds": 0},
               {"probe_timeout_seconds": math.inf}):
        with pytest.raises(ValueError):
            plan_warmup([model("a")], vram_mb=10000, **kw)
    with pytest.raises(ValueError):
        plan_warmup([model("a")], vram_mb=-5)
    with pytest.raises(ValueError):
        plan_warmup("a", vram_mb=10000)
    with pytest.raises(ValueError):
        record_warmup_outcome(model("a"), success="yes", now=0)
    with pytest.raises(ValueError):
        is_routable({"routable_now": []}, "missing")


def test_in_use_but_not_resident_is_blocked_not_loaded():
    plan = plan_warmup([model("a", in_use=True, resident=False)],
                       vram_mb=10000, reserve_mb=0)
    assert plan["load_order"] == []
    assert plan["blocked"][0]["reason"] == "in_use_not_resident"


def test_empty_plan_and_input_not_mutated():
    assert plan_warmup([], vram_mb=10000)["steps"] == []
    src = [model("a", task_classes=["code"])]
    snapshot = [dict(src[0], task_classes=["code"])]
    plan_warmup(src, vram_mb=10000)
    assert src == snapshot


def test_demand_priority_beats_resident_convenience():
    # A cold high-demand model wins VRAM over a resident low-demand one.
    plan = plan_warmup(
        [model("resident", size=8000, demand=1, resident=True, ready=True),
         model("hot", size=8000, demand=50)],
        vram_mb=9000, reserve_mb=0)
    assert plan["load_order"] == ["hot"]
    assert plan["evictions"] == ["resident"]
    assert plan["routable_after_probe_pass"] == ["hot"]


def test_huge_int_figures_raise_value_error_not_overflow():
    with pytest.raises(ValueError):
        plan_warmup([model("a", demand=10 ** 400)], vram_mb=10000)
    with pytest.raises(ValueError):
        plan_warmup([model("a")], vram_mb=10000, now=10 ** 400)


def test_quarantined_unknown_size_pinned_resident_still_blocks_loads():
    plan = plan_warmup(
        [model("mystery", size=None, resident=True, pinned=True,
               failures=3, quarantined_until=9999),
         model("hot", demand=9)],
        vram_mb=10000, reserve_mb=0, now=10)
    assert plan["load_order"] == []
    assert plan["blocked"][0]["reason"] == "unknown_resident_size"
    assert plan["routable_now"] == []


def test_integral_float_sizes_accepted_fractional_refused():
    plan = plan_warmup([model("a", size=1000.0)], vram_mb=10000.0, reserve_mb=0)
    assert plan["load_order"] == ["a"]
