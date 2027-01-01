"""Offline energy/power budget flow (chocolate).

Scope: per-worker watt estimates against a rig power cap, a deterministic
derate-then-shed order that fits the cap, unknown draw counted worst-case
and flagged, live leases shed last, executes nothing, CLI --json.
"""
import copy
import json
import math

import pytest

from megacook.energy_budget_flow import (
    DEFAULT_UNKNOWN_WATTS,
    main,
    plan_energy_budget,
)


def test_fits_under_cap_keeps_everything():
    plan = plan_energy_budget(
        [{"name": "a", "watts": 100}, {"name": "b", "watts": 150}],
        cap_watts=500,
    )
    assert plan["fits"] is True
    assert plan["total_estimated_watts"] == 250
    assert plan["total_planned_watts"] == 250
    assert plan["headroom_watts"] == 250
    assert plan["shed"] == [] and plan["derated"] == []
    assert plan["kept"] == ["a", "b"]
    assert plan["executes_nothing"] is True and plan["dry_run"] is True


def test_derates_before_shedding():
    plan = plan_energy_budget(
        [
            {"name": "big", "watts": 400, "min_watts": 200, "priority": 1},
            {"name": "small", "watts": 100, "priority": 9},
        ],
        cap_watts=350,
    )
    assert plan["fits"] is True
    assert plan["shed"] == []
    assert plan["derated"] == [
        {"worker": "big", "from_watts": 400, "to_watts": 250}
    ]
    assert plan["total_planned_watts"] == 350


def test_shed_order_low_priority_then_high_watts_then_name():
    plan = plan_energy_budget(
        [
            {"name": "keep", "watts": 100, "priority": 10},
            {"name": "zeta", "watts": 100, "priority": 1},
            {"name": "alpha", "watts": 100, "priority": 1},
            {"name": "hungry", "watts": 300, "priority": 1},
        ],
        cap_watts=200,
    )
    assert plan["fits"] is True
    # hungry (300W, pri 1) first, then alpha before zeta on the name tie-break.
    assert plan["shed"] == ["hungry", "alpha"]
    assert plan["kept"] == ["keep", "zeta"]
    assert plan["total_planned_watts"] == 200


def test_live_lease_shed_last_even_if_low_priority_and_hungry():
    plan = plan_energy_budget(
        [
            {"name": "leased", "watts": 400, "priority": 0, "live_lease": True},
            {"name": "free1", "watts": 200, "priority": 99},
            {"name": "free2", "watts": 200, "priority": 99},
        ],
        cap_watts=400,
    )
    assert plan["shed"] == ["free1", "free2"]
    assert plan["kept"] == ["leased"]
    assert plan["fits"] is True


def test_live_lease_derated_last_too():
    plan = plan_energy_budget(
        [
            {"name": "leased", "watts": 300, "min_watts": 100,
             "priority": 0, "live_lease": True},
            {"name": "free", "watts": 300, "min_watts": 100, "priority": 99},
        ],
        cap_watts=400,
    )
    assert plan["derated"] == [
        {"worker": "free", "from_watts": 300, "to_watts": 100}
    ]
    assert plan["fits"] is True


def test_unknown_draw_counted_worst_case_and_flagged():
    plan = plan_energy_budget(
        [{"name": "mystery"}, {"name": "known", "watts": 50}],
        cap_watts=10_000,
    )
    assert plan["unknown_workers"] == ["mystery"]
    assert plan["total_estimated_watts"] == DEFAULT_UNKNOWN_WATTS + 50
    action = {a["worker"]: a for a in plan["actions"]}["mystery"]
    assert action["unknown_draw"] is True
    assert action["assumed_watts"] == DEFAULT_UNKNOWN_WATTS


def test_unknown_draw_can_force_shed_and_custom_worst_case():
    plan = plan_energy_budget(
        [{"name": "mystery", "watts": None, "priority": 1},
         {"name": "known", "watts": 100, "priority": 5}],
        cap_watts=150,
        unknown_watts=200,
    )
    assert plan["shed"] == ["mystery"]
    assert plan["unknown_workers"] == ["mystery"]
    assert plan["fits"] is True


def test_zero_cap_sheds_everything_including_leased():
    plan = plan_energy_budget(
        [{"name": "a", "watts": 10},
         {"name": "b", "watts": 10, "live_lease": True}],
        cap_watts=0,
    )
    assert plan["fits"] is True
    assert plan["total_planned_watts"] == 0
    assert plan["shed"] == ["a", "b"]  # leased still last
    assert plan["kept"] == []


def test_base_load_counts_and_can_make_plan_unfittable():
    plan = plan_energy_budget(
        [{"name": "a", "watts": 100}], cap_watts=300, base_watts=250,
    )
    assert plan["shed"] == ["a"] and plan["fits"] is True
    assert plan["total_planned_watts"] == 250
    plan = plan_energy_budget(
        [{"name": "a", "watts": 100}], cap_watts=200, base_watts=250,
    )
    assert plan["shed"] == ["a"]
    assert plan["fits"] is False
    assert plan["over_by_watts"] == 50


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1, True, "100", 1e9])
def test_hostile_watts_rejected(bad):
    with pytest.raises(ValueError):
        plan_energy_budget([{"name": "a", "watts": bad}], cap_watts=500)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1, True, "500", None])
def test_hostile_cap_rejected(bad):
    with pytest.raises(ValueError):
        plan_energy_budget([{"name": "a", "watts": 10}], cap_watts=bad)


@pytest.mark.parametrize("kwargs", [
    {"unknown_watts": math.nan}, {"unknown_watts": math.inf},
    {"unknown_watts": 0}, {"unknown_watts": -5},
    {"base_watts": math.nan}, {"base_watts": math.inf}, {"base_watts": -1},
])
def test_hostile_budget_knobs_rejected(kwargs):
    with pytest.raises(ValueError):
        plan_energy_budget([{"name": "a", "watts": 10}], cap_watts=500, **kwargs)


@pytest.mark.parametrize("worker", [
    {"name": "a", "watts": 100, "min_watts": 200},       # floor above draw
    {"name": "a", "watts": 100, "min_watts": math.nan},
    {"name": "a", "watts": 100, "priority": math.inf},
    {"name": "a", "watts": 100, "priority": True},
    {"name": "a", "watts": 100, "live_lease": "yes"},
    {"name": "", "watts": 100},
    {"name": "  ", "watts": 100},
    {"watts": 100},
    "not-a-dict",
])
def test_hostile_worker_rows_rejected(worker):
    with pytest.raises(ValueError):
        plan_energy_budget([worker], cap_watts=500)


def test_duplicate_names_rejected_and_input_not_mutated():
    workers = [{"name": "a", "watts": 400, "min_watts": 100},
               {"name": "b", "watts": 400}]
    snapshot = copy.deepcopy(workers)
    plan_energy_budget(workers, cap_watts=500)
    assert workers == snapshot
    with pytest.raises(ValueError):
        plan_energy_budget(
            [{"name": "a", "watts": 1}, {"name": "a", "watts": 2}],
            cap_watts=500,
        )


def test_empty_fleet_and_determinism():
    plan = plan_energy_budget([], cap_watts=100)
    assert plan["fits"] is True and plan["total_planned_watts"] == 0
    workers = [{"name": n, "watts": 100, "priority": 1} for n in "cab"]
    first = plan_energy_budget(workers, cap_watts=100)
    second = plan_energy_budget(list(reversed(workers)), cap_watts=100)
    assert first == second
    assert first["shed"] == ["a", "b"]


def test_cli_json(capsys):
    rc = main(["--cap-watts", "300", "--worker", "a:200:1",
               "--worker", "b:unknown:5:leased", "--unknown-watts", "150",
               "--json"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["cap_watts"] == 300
    assert plan["unknown_workers"] == ["b"]
    assert plan["shed"] == ["a"]  # non-leased shed before leased unknown
    assert plan["fits"] is True
    assert plan["executes_nothing"] is True


def test_cli_human_and_bad_input(capsys):
    rc = main(["--cap-watts", "500", "--worker", "a:100"])
    assert rc == 0
    assert "a" in capsys.readouterr().out
    assert main(["--cap-watts", "nan", "--worker", "a:100", "--json"]) == 2
    assert main(["--cap-watts", "500", "--worker", "a:inf"]) == 2
    assert main(["--cap-watts", "-1", "--worker", "a:100"]) == 2
    assert main(["--cap-watts", "500", "--worker", "bogus"]) == 2
