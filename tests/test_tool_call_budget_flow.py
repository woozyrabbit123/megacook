"""Tool-call budget planner: allocation, reserves, £0/private/kill-switch
safety, unknown-cost bounding, and strict validation."""
import copy
import json
import math

import pytest

from megacook.tool_call_budget_flow import (
    ToolCallBudgetError,
    plan_tool_call_budget,
)


def step(sid, **over):
    row = {
        "id": sid, "tool": f"tool-{sid}", "free": True, "paid": False,
        "local": True, "cost_units": 0, "quota_units": 1, "latency_ms": 10,
        "risk": 0.01, "value": 1,
    }
    row.update(over)
    return row


def budget(**over):
    row = {"max_steps": 10, "max_quota_units": 10, "max_latency_ms": 1000}
    row.update(over)
    return row


def plan(steps, bud=None, task=None, **kw):
    return plan_tool_call_budget(task or {"id": "t1"}, steps,
                                 bud or budget(), **kw)


def selected_ids(result):
    return [r["step_id"] for r in result["selected"]]


def deferred_reasons(result):
    return {r["step_id"]: r["reason"] for r in result["deferred"]}


# --- basic allocation -------------------------------------------------------

def test_required_and_optional_fit_within_caps():
    result = plan([step("a", required=True), step("b")])
    assert result["feasible"] and result["decision"] == "proceed"
    assert selected_ids(result) == ["a", "b"]
    assert result["totals"]["committed"]["quota_units"] == 2
    assert result["totals"]["remaining_after_committed"]["steps"] == 8
    json.dumps(result)  # JSON-serialisable


def test_optional_pruned_by_value_density_not_input_order():
    # One quota slot for optional work: the denser step wins even listed last.
    result = plan(
        [step("req", required=True),
         step("fat", value=2, quota_units=2),
         step("lean", value=3, quota_units=2)],
        budget(max_quota_units=3, stop_at_fraction=1.0,
               escalate_at_fraction=0.99, warn_at_fraction=0.98))
    assert selected_ids(result) == ["req", "lean"]
    assert deferred_reasons(result)["fat"] == "exceeds_budget_or_reserve"


def test_dependency_bundle_priced_together():
    # "shiny" alone looks dense but drags an expensive prerequisite; the
    # honest bundle loses to "plain".
    result = plan(
        [step("req", required=True),
         step("prereq", value=0, quota_units=4),
         step("shiny", value=10, quota_units=1, depends_on=["prereq"]),
         step("plain", value=9, quota_units=4)],
        budget(max_quota_units=6, stop_at_fraction=1.0,
               escalate_at_fraction=0.99, warn_at_fraction=0.98))
    assert "plain" in selected_ids(result)
    assert "shiny" not in selected_ids(result)
    assert deferred_reasons(result)["shiny"] == "exceeds_budget_or_reserve"


def test_dependency_selected_with_dependent_and_ordered_first():
    result = plan([step("top", depends_on=["base"]), step("base")])
    assert selected_ids(result) == ["base", "top"]


def test_required_dependency_becomes_effective_required():
    result = plan([step("top", required=True, depends_on=["base"]),
                   step("base")])
    rows = {r["step_id"]: r for r in result["selected"]}
    assert rows["base"]["effective_required"] is True
    assert rows["base"]["required"] is False


def test_attempts_multiply_worst_case_consumption():
    result = plan([step("a", required=True, max_attempts=3, quota_units=2,
                        latency_ms=100)])
    alloc = result["selected"][0]["allocation"]
    assert alloc == {"steps": 3.0, "quota_units": 6.0,
                     "latency_ms": 300.0, "cost_units": 0.0}


def test_zero_value_optional_pruned_and_min_density():
    result = plan([step("worthless", value=0), step("thin", value=0.001)],
                  budget(min_value_density=100))
    assert selected_ids(result) == []
    assert set(deferred_reasons(result).values()) == {
        "below_min_value_density"}


def test_execution_order_work_before_verification():
    result = plan([step("check", phase="verification", required=True),
                   step("do", required=True)])
    assert selected_ids(result) == ["do", "check"]


# --- reserves and thresholds ------------------------------------------------

def test_work_cannot_consume_verification_or_escalation_reserve():
    result = plan(
        [step("req", required=True, quota_units=5),
         step("extra", value=100, quota_units=1),
         step("check", phase="verification", quota_units=2),
         step("help", phase="escalation", quota_units=2)],
        budget(max_quota_units=10,
               verification_reserve={"quota_units": 2},
               escalation_reserve={"quota_units": 2},
               stop_at_fraction=1.0, escalate_at_fraction=0.99,
               warn_at_fraction=0.98))
    # Work pool is 10-2-2=6: req(5) leaves 1, but extra would still fit...
    # quota 5+1=6 fits work pool, so extra is in; verification uses its
    # reserve; escalation is conditional on the remainder.
    assert "extra" in selected_ids(result)
    assert "check" in selected_ids(result)
    assert [r["step_id"] for r in result["conditional_escalation"]] == ["help"]
    assert result["totals"]["remaining_after_conditional"]["quota_units"] == 0


def test_reserve_blocks_optional_work():
    result = plan(
        [step("req", required=True, quota_units=6),
         step("extra", value=100, quota_units=1)],
        budget(max_quota_units=10,
               verification_reserve={"quota_units": 2},
               escalation_reserve={"quota_units": 2}))
    assert selected_ids(result) == ["req"]
    assert deferred_reasons(result)["extra"] == "exceeds_budget_or_reserve"
    # The reserves are still intact in the remainder.
    assert result["totals"]["remaining_after_committed"]["quota_units"] == 4


def test_required_work_over_work_pool_is_infeasible():
    result = plan(
        [step("req", required=True, quota_units=7)],
        budget(max_quota_units=10,
               verification_reserve={"quota_units": 2},
               escalation_reserve={"quota_units": 2}))
    assert not result["feasible"] and result["decision"] == "escalate"
    assert deferred_reasons(result)["req"] == "required_exceeds_budget"


def test_optional_may_not_cross_stop_fraction():
    result = plan(
        [step("req", required=True, quota_units=8),
         step("extra", value=100, quota_units=2)],
        budget(max_quota_units=10))  # stop at 0.95 -> optional cap 9.5
    assert selected_ids(result) == ["req"]
    assert deferred_reasons(result)["extra"] == "exceeds_budget_or_reserve"


def test_required_past_stop_fraction_escalates_before_start():
    result = plan([step("req", required=True, quota_units=10)],
                  budget(max_quota_units=10))
    assert result["feasible"]
    assert result["decision"] == "escalate_before_start"
    assert selected_ids(result) == ["req"]


def test_decision_bands_and_absolute_thresholds():
    result = plan([step("req", required=True, quota_units=9)],
                  budget(max_quota_units=10))
    assert result["decision"] == "proceed_and_escalate"
    assert result["thresholds"]["warn"]["absolute"]["quota_units"] == 7.0
    assert result["thresholds"]["stop"]["fraction"] == 0.95
    caution = plan([step("req", required=True, quota_units=8)],
                   budget(max_quota_units=10))
    assert caution["decision"] == "proceed_with_caution"


def test_escalation_steps_are_conditional_not_committed():
    result = plan([step("req", required=True),
                   step("help", phase="escalation")])
    assert selected_ids(result) == ["req"]
    assert result["conditional_escalation"][0]["conditional"] is True
    assert result["totals"]["committed"]["quota_units"] == 1
    assert result["totals"]["conditional_escalation"]["quota_units"] == 1


# --- infeasibility ----------------------------------------------------------

def test_required_over_cap_no_optional_waste_but_escalation_planned():
    result = plan(
        [step("req", required=True, quota_units=50),
         step("extra", value=100),
         step("help", phase="escalation")],
        budget(max_quota_units=10))
    assert not result["feasible"] and result["decision"] == "escalate"
    assert selected_ids(result) == []
    reasons = deferred_reasons(result)
    assert reasons["req"] == "required_exceeds_budget"
    assert reasons["extra"] == "blocked_by_required_failure"
    assert [r["step_id"] for r in result["conditional_escalation"]] == ["help"]


def test_committed_step_cannot_depend_on_escalation():
    result = plan([step("req", required=True, depends_on=["help"]),
                   step("help", phase="escalation")])
    assert not result["feasible"]
    assert deferred_reasons(result)["req"] == \
        "depends_on_conditional_escalation"


# --- safety: £0, private, unknown, risk, kill switch ------------------------

def test_paid_tool_never_selected_even_if_marked_free():
    result = plan([step("a", paid=True), step("b", required=True)])
    assert selected_ids(result) == ["b"]
    assert deferred_reasons(result)["a"] == "paid_tool"


def test_unmarked_tool_not_assumed_free():
    row = step("a")
    del row["free"], row["paid"]
    result = plan([row])
    assert selected_ids(result) == []
    assert deferred_reasons(result)["a"] == "not_proven_free"


def test_positive_cost_needs_explicit_cost_budget():
    result = plan([step("a", cost_units=1)])
    assert selected_ids(result) == []  # default max_cost_units is £0
    funded = plan([step("a", cost_units=1)], budget(max_cost_units=5))
    assert selected_ids(funded) == ["a"]


def test_private_task_local_tools_only():
    result = plan([step("remote", local=False), step("here")],
                  task={"id": "t", "trust": "private"})
    assert result["private"] is True
    assert selected_ids(result) == ["here"]
    assert deferred_reasons(result)["remote"] == "private_requires_local_tool"


def test_unknown_cost_excluded_never_assumed_free():
    row = step("a")
    del row["cost_units"]
    result = plan([row], budget(max_cost_units=100))
    assert selected_ids(result) == []
    assert deferred_reasons(result)["a"] == "unknown_cost_units"


def test_unknown_cost_bounded_by_worst_case():
    row = step("a", cost_units=None, worst_case_cost_units=3)
    result = plan([row], budget(max_cost_units=3, stop_at_fraction=1.0,
                                 escalate_at_fraction=0.99,
                                 warn_at_fraction=0.98))
    assert selected_ids(result) == ["a"]
    assert result["selected"][0]["bounded_unknown"] == ["cost_units"]
    assert result["selected"][0]["allocation"]["cost_units"] == 3.0
    # And the bound is real: a tighter cap prunes it.
    tight = plan([row], budget(max_cost_units=2))
    assert selected_ids(tight) == []


def test_unknown_quota_and_latency_and_risk_excluded():
    no_quota = step("q")
    del no_quota["quota_units"]
    no_latency = step("l", latency_ms=None)
    no_risk = step("r")
    del no_risk["risk"]
    result = plan([no_quota, no_latency, no_risk])
    reasons = deferred_reasons(result)
    assert reasons == {"q": "unknown_quota_units",
                       "l": "unknown_latency_ms", "r": "unknown_risk"}


def test_risk_caps():
    result = plan([step("scary", risk=0.9), step("calm", risk=0.1)],
                  budget(max_risk=0.5))
    assert selected_ids(result) == ["calm"]
    assert deferred_reasons(result)["scary"] == "risk_above_max"
    # Cumulative: each 0.4-risk step is allowed alone, not together under 0.5.
    both = plan([step("x", risk=0.4), step("y", risk=0.4)],
                budget(max_cumulative_risk=0.5))
    assert len(both["selected"]) == 1
    assert "cumulative_risk_above_max" in deferred_reasons(both).values()
    assert both["totals"]["cumulative_risk"] == pytest.approx(0.4)


def test_kill_switch_plans_nothing():
    result = plan([step("a", required=True),
                   step("help", phase="escalation")],
                  kill_switch_active=True)
    assert result["decision"] == "stop" and not result["feasible"]
    assert result["selected"] == [] and result["conditional_escalation"] == []
    assert set(deferred_reasons(result).values()) == {"kill_switch_active"}


def test_inputs_not_mutated_and_deterministic():
    steps = [step("b", value=2), step("a", value=2), step("c", value=2)]
    bud = budget(max_quota_units=2, stop_at_fraction=1.0,
                 escalate_at_fraction=0.99, warn_at_fraction=0.98)
    snapshot = copy.deepcopy((steps, bud))
    first = plan(steps, bud)
    second = plan(copy.deepcopy(steps), copy.deepcopy(bud))
    assert (steps, bud) == snapshot
    assert first == second
    # Equal density ties break by step id, not input order ("c" loses);
    # execution order itself follows input order among ready steps.
    assert sorted(selected_ids(first)) == ["a", "b"]
    assert deferred_reasons(first)["c"] == "exceeds_budget_or_reserve"


# --- strict validation ------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda s, b, t: s[0].update(surprise=1),
    lambda s, b, t: b.update(surprise=1),
    lambda s, b, t: t.update(surprise=1),
    lambda s, b, t: s.append(step("a")),                    # duplicate id
    lambda s, b, t: s[0].update(depends_on=["ghost"]),
    lambda s, b, t: s[0].update(depends_on=["a"]),          # self-dep
    lambda s, b, t: s[0].update(depends_on=["b", "b"]),
    lambda s, b, t: s[0].update(quota_units=True),          # bool as number
    lambda s, b, t: s[0].update(quota_units="1"),           # no coercion
    lambda s, b, t: s[0].update(quota_units=math.nan),
    lambda s, b, t: s[0].update(latency_ms=math.inf),
    lambda s, b, t: s[0].update(risk=1.5),
    lambda s, b, t: s[0].update(risk=-0.1),
    lambda s, b, t: s[0].update(value=-1),
    lambda s, b, t: s[0].update(phase="sideways"),
    lambda s, b, t: s[0].update(free="yes"),
    lambda s, b, t: s[0].update(max_attempts=0),
    lambda s, b, t: s[0].update(max_attempts=1.5),
    lambda s, b, t: s[0].update(cost_units=5, worst_case_cost_units=4),
    lambda s, b, t: s[0].pop("value"),                      # optional, no value
    lambda s, b, t: s[0].update(id=" padded "),
    lambda s, b, t: b.pop("max_steps"),
    lambda s, b, t: b.update(max_steps=True),
    lambda s, b, t: b.update(warn_at_fraction=0.9),         # warn >= escalate
    lambda s, b, t: b.update(stop_at_fraction=1.5),
    lambda s, b, t: b.update(verification_reserve={"quota_units": 99}),
    lambda s, b, t: b.update(escalation_reserve={"bogus": 1}),
    lambda s, b, t: t.update(trust="secret"),
    lambda s, b, t: t.update(private=True, trust="public"),
])
def test_malformed_input_raises(mutate):
    steps = [step("a"), step("b")]
    bud, task = budget(), {"id": "t1"}
    mutate(steps, bud, task)
    with pytest.raises(ToolCallBudgetError):
        plan_tool_call_budget(task, steps, bud)


def test_dependency_cycle_raises():
    with pytest.raises(ToolCallBudgetError):
        plan([step("a", depends_on=["b"]), step("b", depends_on=["a"])])


def test_oversized_and_wrong_types_raise():
    with pytest.raises(ToolCallBudgetError):
        plan([step(f"s{i}") for i in range(1001)])
    with pytest.raises(ToolCallBudgetError):
        plan_tool_call_budget({"id": "t"}, "not-a-list", budget())
    with pytest.raises(ToolCallBudgetError):
        plan([step("a")], kill_switch_active="yes")
    with pytest.raises(ValueError):  # dedicated error is a ValueError
        plan([step("a", quota_units=math.nan)])
