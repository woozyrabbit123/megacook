import json
import math

import pytest

from megacook.load_shedding_flow import LoadSheddingPlanner, plan_load_shedding

NOW = 1_000_000.0


def job(id, cost=1, value=1, **kw):
    return {"id": id, "cost": cost, "value": value, **kw}


def actions(plan):
    return {d["id"]: d["action"] for d in plan["decisions"]}


def reasons(plan):
    return {d["id"]: d["reason"] for d in plan["decisions"]}


def test_under_capacity_keeps_everything():
    plan = plan_load_shedding([job("a"), job("b")], 10, now=NOW)
    assert actions(plan) == {"a": "keep", "b": "keep"}
    assert plan["shedding_active"] is False and plan["fits"] is True
    assert plan["remaining_free_units"] == 8
    json.dumps(plan)  # plan is JSON-serialisable


def test_overload_keeps_priority_then_value_density():
    jobs = [
        job("low-prio-rich", cost=5, value=100, priority=-1),
        job("high-prio", cost=5, value=1, priority=10),
        job("dense", cost=5, value=50, priority=0),
        job("sparse", cost=5, value=5, priority=0),
    ]
    plan = plan_load_shedding(jobs, 10, now=NOW)
    assert set(plan["keep"]) == {"high-prio", "dense"}
    assert set(plan["shed"]) == {"low-prio-rich", "sparse"}
    assert plan["shedding_active"] is True and plan["fits"] is True


def test_greedy_skips_oversized_and_fits_smaller_behind_it():
    jobs = [job("big", cost=9, value=90), job("small", cost=2, value=2),
            job("first", cost=8, value=80, priority=5)]
    plan = plan_load_shedding(jobs, 10, now=NOW)
    assert set(plan["keep"]) == {"first", "small"}
    assert plan["shed"] == ["big"]


def test_defer_only_when_deferrable_with_slack():
    jobs = [
        job("keep", cost=10, value=10, priority=9),
        job("later", cost=5, value=1, deferrable=True,
            deadline_ts=NOW + 3600, duration_seconds=60),
        job("tight", cost=5, value=1, deferrable=True,
            deadline_ts=NOW + 30, duration_seconds=60),  # slack < 0: expired
        job("rigid", cost=5, value=1, deadline_ts=NOW + 3600),
    ]
    plan = plan_load_shedding(jobs, 10, now=NOW, defer_min_slack_seconds=600)
    assert actions(plan)["later"] == "defer"
    assert actions(plan)["rigid"] == "shed"
    assert actions(plan)["tight"] == "shed"
    assert reasons(plan)["tight"] == "deadline_expired"


def test_defer_min_slack_boundary():
    jobs = [job("keep", cost=10, value=10, priority=9),
            job("edge", cost=5, value=1, deferrable=True,
                deadline_ts=NOW + 600)]
    plan = plan_load_shedding(jobs, 10, now=NOW, defer_min_slack_seconds=600)
    assert actions(plan)["edge"] == "shed"  # slack == minimum is not enough


def test_urgent_deadline_beats_density_within_priority():
    jobs = [job("dense-later", cost=5, value=100, deadline_ts=NOW + 86400),
            job("urgent", cost=5, value=1, deadline_ts=NOW + 120)]
    plan = plan_load_shedding(jobs, 5, now=NOW)
    assert plan["keep"] == ["urgent"]


def test_protected_classes_never_shed_and_overcommit_is_honest():
    jobs = [job("sec", cost=8, value=0, task_class="security"),
            job("gate", cost=8, value=0, task_class="review_gate"),
            job("chat", cost=1, value=100)]
    plan = plan_load_shedding(jobs, 10, now=NOW)
    assert set(plan["keep"]) == {"sec", "gate"}
    assert plan["shed"] == ["chat"]
    assert plan["fits"] is False
    assert plan["overcommitted_by_units"] == 6
    assert plan["remaining_free_units"] == -6


def test_protected_classes_overridable():
    jobs = [job("sec", cost=8, value=0, task_class="security"),
            job("chat", cost=8, value=100)]
    plan = plan_load_shedding(jobs, 8, now=NOW, protected_classes=[])
    assert plan["keep"] == ["chat"]


def test_live_lease_never_shed_expired_lease_not_protected():
    jobs = [job("leased", cost=9, value=0, lease_until_ts=NOW + 60),
            job("stale", cost=9, value=100, lease_until_ts=NOW - 1),
            job("flagged", cost=1, value=0, state="leased")]
    plan = plan_load_shedding(jobs, 10, now=NOW)
    assert set(plan["keep"]) == {"leased", "flagged"}
    assert plan["shed"] == ["stale"]
    assert reasons(plan)["leased"] == "live_lease"


def test_paid_capacity_never_assumed():
    jobs = [job("free", cost=5, value=1),
            job("paid", cost=5, value=100, requires_paid=True),
            job("paid-sec", cost=5, value=100, requires_paid=True,
                task_class="security")]
    plan = plan_load_shedding(jobs, {"free_units": 5, "paid_units": 1000},
                              now=NOW)
    assert plan["keep"] == ["free"]
    assert set(plan["shed"]) == {"paid", "paid-sec"}
    assert plan["paid_units_ignored"] == 1000
    assert reasons(plan)["paid"] == "paid_capacity_never_assumed"


def test_leased_paid_job_kept_but_flagged():
    plan = plan_load_shedding(
        [job("x", cost=1, requires_paid=True, lease_until_ts=NOW + 60)],
        10, now=NOW)
    assert plan["keep"] == ["x"]
    assert plan["decisions"][0]["paid_conflict"] is True


def test_unknown_capacity_fails_closed():
    jobs = [job("chat", cost=1, value=100, deferrable=True),
            job("rigid", cost=1, value=100),
            job("sec", cost=1, value=0, task_class="approval"),
            job("leased", cost=1, value=0, leased=True)]
    for capacity in (None, {"free_units": None, "paid_units": 50}):
        plan = plan_load_shedding(jobs, capacity, now=NOW)
        assert actions(plan) == {"chat": "defer", "rigid": "shed",
                                 "sec": "keep", "leased": "keep"}
        assert plan["unknown_load"] is True and plan["fits"] is False
        assert plan["capacity_free_units"] is None
        assert plan["shedding_active"] is True


def test_unknown_cost_job_not_kept_unless_protected():
    jobs = [{"id": "mystery", "value": 100},
            {"id": "sec", "value": 0, "task_class": "security"},
            job("known", cost=1, value=1)]
    plan = plan_load_shedding(jobs, 10, now=NOW)
    assert actions(plan)["mystery"] == "shed"
    assert reasons(plan)["mystery"] == "unknown_cost"
    assert actions(plan)["sec"] == "keep"
    assert plan["unknown_load"] is True and plan["fits"] is False
    assert plan["unknown_cost_kept"] == 1


def test_zero_capacity():
    plan = plan_load_shedding([job("a", deferrable=True), job("b")], 0, now=NOW)
    assert actions(plan) == {"a": "defer", "b": "shed"}
    assert plan["fits"] is True  # nothing kept, nothing overcommitted


def test_hysteresis_band_holds_shed_until_low_watermark():
    planner = LoadSheddingPlanner()  # high 1.0, low 0.85
    jobs = [job("a", cost=6, value=60), job("b", cost=6, value=6)]
    first = planner.plan(jobs, 10, now=NOW)
    assert first["keep"] == ["a"] and first["shed"] == ["b"]
    # Demand 9.5/10 is inside the band: b would fit now but stays shed.
    jobs2 = [job("a", cost=6, value=60), job("b", cost=3.5, value=6)]
    second = planner.plan(jobs2, 10, now=NOW + 60)
    assert second["shed"] == ["b"]
    assert reasons(second)["b"] == "hysteresis_hold"
    assert second["shedding_active"] is True
    # Demand at/below low watermark disengages and readmits.
    jobs3 = [job("a", cost=5, value=60), job("b", cost=3.5, value=6)]
    third = planner.plan(jobs3, 10, now=NOW + 120)
    assert set(third["keep"]) == {"a", "b"}
    assert third["shedding_active"] is False


def test_hysteresis_urgent_and_protected_override_stick():
    planner = LoadSheddingPlanner()
    planner.plan([job("a", cost=6, value=60), job("b", cost=6, value=6)],
                 10, now=NOW)
    urgent_b = [job("a", cost=6, value=60),
                job("b", cost=3.5, value=6, deadline_ts=NOW + 180)]
    plan = planner.plan(urgent_b, 10, now=NOW + 60)
    assert set(plan["keep"]) == {"a", "b"}


def test_hold_seconds_blocks_readmission_then_expires():
    planner = LoadSheddingPlanner(hold_seconds=600)
    planner.plan([job("a", cost=6, value=60), job("b", cost=6, value=6)],
                 10, now=NOW)
    small = [job("a", cost=1, value=60), job("b", cost=1, value=6)]
    held = planner.plan(small, 10, now=NOW + 60)
    assert held["shed"] == ["b"] and reasons(held)["b"] == "hysteresis_hold"
    freed = planner.plan(small, 10, now=NOW + 601)
    assert set(freed["keep"]) == {"a", "b"}


def test_incumbency_bonus_prevents_marginal_churn():
    planner = LoadSheddingPlanner()
    planner.plan([job("incumbent", cost=5, value=50)], 5, now=NOW)
    # Newcomer is 10% denser; 1.25 incumbency bonus keeps the incumbent.
    plan = planner.plan([job("incumbent", cost=5, value=50),
                         job("newcomer", cost=5, value=55)], 5, now=NOW + 60)
    assert plan["keep"] == ["incumbent"]
    # A clearly better newcomer still wins.
    plan = planner.plan([job("incumbent", cost=5, value=50),
                         job("newcomer", cost=5, value=500)], 5, now=NOW + 120)
    assert plan["keep"] == ["newcomer"]


def test_previous_accepts_whole_plan_or_state_and_since_preserved():
    first = plan_load_shedding(
        [job("a", cost=6, value=60), job("b", cost=6, value=6)], 10, now=NOW)
    for previous in (first, first["state"]):
        second = plan_load_shedding(
            [job("a", cost=6, value=60), job("b", cost=3.5, value=6)],
            10, now=NOW + 60, previous=previous)
        assert second["shed"] == ["b"]
        assert second["state"]["decisions"]["b"]["since_ts"] == NOW


def test_deterministic_tie_break_by_id():
    jobs = [job("z", cost=5, value=5), job("a", cost=5, value=5),
            job("m", cost=5, value=5)]
    plan = plan_load_shedding(jobs, 5, now=NOW)
    assert plan["keep"] == ["a"]
    assert plan_load_shedding(list(reversed(jobs)), 5, now=NOW) == plan


def test_expired_and_paid_jobs_do_not_latch_shedding():
    planner = LoadSheddingPlanner()
    planner.plan([job("a", cost=6, value=60), job("b", cost=6, value=6)],
                 10, now=NOW)
    # Only b plus dead weight remains: demand is low, b readmits.
    jobs = [job("b", cost=3, value=6),
            job("dead", cost=100, value=1, deadline_ts=NOW - 10),
            job("paid", cost=100, value=1, requires_paid=True)]
    plan = planner.plan(jobs, 10, now=NOW + 60)
    assert plan["keep"] == ["b"] and plan["shedding_active"] is False


@pytest.mark.parametrize("bad_jobs", [
    [job("a", cost=math.nan)],
    [job("a", cost=math.inf)],
    [job("a", cost=0)],
    [job("a", cost=-1)],
    [job("a", cost=True)],
    [job("a", cost="1")],
    [job("a", value=-1)],
    [job("a", value=math.nan)],
    [job("a", priority=True)],
    [job("a", priority=1.5)],
    [job("a", priority=1001)],
    [job("a", deferrable="yes")],
    [job("a", deadline_ts=math.inf)],
    [job("a", lease_until_ts="soon")],
    [job("a", bogus_key=1)],
    [job("")],
    [job("x" * 257)],
    [{"cost": 1}],
    ["not-a-dict"],
    [job("dup"), job("dup")],
    [job("a", cost=10**400)],
])
def test_malformed_jobs_fail_closed(bad_jobs):
    with pytest.raises(ValueError):
        plan_load_shedding(bad_jobs, 10, now=NOW)


@pytest.mark.parametrize("bad_capacity", [
    math.nan, math.inf, -1, True, "10",
    {"free_units": math.nan}, {"free_units": 5, "paid_units": -1},
    {"free_units": 5, "surprise": 1},
])
def test_malformed_capacity_fails_closed(bad_capacity):
    with pytest.raises(ValueError):
        plan_load_shedding([job("a")], bad_capacity, now=NOW)


@pytest.mark.parametrize("kwargs", [
    {"high_watermark": 0.5, "low_watermark": 0.9},
    {"high_watermark": math.nan},
    {"low_watermark": 0},
    {"hold_seconds": -1},
    {"incumbency_bonus": 0.5},
    {"urgent_slack_seconds": math.inf},
    {"protected_classes": "security"},
    {"now": math.nan},
])
def test_malformed_config_fails_closed(kwargs):
    now = kwargs.pop("now", NOW)
    with pytest.raises(ValueError):
        plan_load_shedding([job("a")], 10, now=now, **kwargs)


@pytest.mark.parametrize("bad_previous", [
    "state",
    {"shedding_active": "yes", "decisions": {}},
    {"decisions": {"a": "maybe"}},
    {"decisions": {"a": {"action": "shed", "since_ts": math.nan}}},
    {"decisions": [], },
    {"surprise": 1},
])
def test_corrupt_previous_state_fails_closed(bad_previous):
    with pytest.raises(ValueError):
        plan_load_shedding([job("a")], 10, now=NOW, previous=bad_previous)


def test_planner_validates_config_and_resets():
    with pytest.raises(ValueError):
        LoadSheddingPlanner(bogus=1)
    with pytest.raises(ValueError):
        LoadSheddingPlanner(low_watermark=2.0)
    planner = LoadSheddingPlanner(hold_seconds=600)
    planner.plan([job("a", cost=6, value=60), job("b", cost=6, value=6)],
                 10, now=NOW)
    planner.reset()
    plan = planner.plan([job("a", cost=1, value=60), job("b", cost=1, value=6)],
                        10, now=NOW + 60)
    assert set(plan["keep"]) == {"a", "b"}


def test_empty_job_list():
    plan = plan_load_shedding([], 10, now=NOW)
    assert plan["counts"] == {"keep": 0, "defer": 0, "shed": 0}
    assert plan["fits"] is True and plan["shedding_active"] is False
