"""Behavioural tests for megacook.demand_response_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.demand_response_flow import (
    DemandResponseError, plan_demand_response,
)

NOW = 1_000_000.0
HOUR = 3600.0
FREE = {"free": True, "paid": False}
BASE = {"price_per_kwh": 0.30, "carbon_g_per_kwh": 400.0}


def job(jid="j1", **kw):
    row = {"id": jid, "duration_seconds": HOUR, "energy_kwh": 2.0,
           "deadline_ts": NOW + 12 * HOUR, "deferrable": True}
    row.update(kw)
    return row


def window(wid="cheap", start_h=4, end_h=8, **kw):
    row = {"id": wid, "start_ts": NOW + start_h * HOUR,
           "end_ts": NOW + end_h * HOUR, "price_per_kwh": 0.10,
           "carbon_g_per_kwh": 100.0, "capacity_slots": 2, **FREE}
    row.update(kw)
    return row


def plan(jobs, windows, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("baseline", BASE)
    return plan_demand_response(jobs, windows, **kw)


def test_shifts_into_cheap_low_carbon_window_with_savings():
    out = plan([job()], [window()])
    assert len(out["shifted"]) == 1
    s = out["shifted"][0]
    assert s["window_id"] == "cheap"
    assert s["start_ts"] == NOW + 4 * HOUR
    assert s["finish_ts"] == NOW + 5 * HOUR
    assert s["delay_seconds"] == 4 * HOUR
    assert s["slack_after_seconds"] == 7 * HOUR
    assert s["money_saving"] == pytest.approx(2.0 * 0.20)
    assert s["carbon_saving_g"] == pytest.approx(2.0 * 300.0)
    assert out["totals"]["money_saving"] == pytest.approx(0.40)
    assert out["windows"][0]["used_slots"] == 1
    json.dumps(out)


def test_picks_best_objective_window_not_earliest():
    early = window("early", 1, 3, price_per_kwh=0.20,
                   carbon_g_per_kwh=300.0)
    late = window("late", 5, 8, price_per_kwh=0.05,
                  carbon_g_per_kwh=50.0)
    out = plan([job()], [early, late])
    assert out["shifted"][0]["window_id"] == "late"


def test_carbon_value_can_outweigh_price_and_is_reported():
    dirty_cheap = window("dirty", 1, 3, price_per_kwh=0.10,
                         carbon_g_per_kwh=900.0)
    clean = window("clean", 4, 7, price_per_kwh=0.12,
                   carbon_g_per_kwh=0.0)
    # At 0.05/kg the dirty objective is 0.145 vs clean 0.12.
    out = plan([job()], [dirty_cheap, clean])
    assert out["shifted"][0]["window_id"] == "clean"
    # With carbon valued at zero, the cheaper dirty window wins instead.
    out = plan([job()], [dirty_cheap, clean], carbon_value_per_kg=0.0)
    assert out["shifted"][0]["window_id"] == "dirty"


def test_no_better_window_runs_now():
    pricey = window(price_per_kwh=0.50, carbon_g_per_kwh=900.0)
    out = plan([job()], [pricey])
    assert out["shifted"] == []
    assert out["run_now"][0]["reason"] == "no_better_window"


def test_min_saving_threshold():
    out = plan([job(energy_kwh=0.1)], [window()], min_saving=1.0)
    assert out["shifted"] == []
    assert out["run_now"][0]["reason"] == "no_better_window"


def test_deadline_and_window_end_both_bound_the_fit():
    # Deadline before the cheap window can finish the job.
    out = plan([job(deadline_ts=NOW + 4.5 * HOUR)], [window()])
    assert out["shifted"] == []
    assert out["run_now"][0]["reason"] == "no_feasible_window"
    # Window too short for the duration.
    out = plan([job(duration_seconds=5 * HOUR)], [window()])
    assert out["run_now"][0]["reason"] == "no_feasible_window"
    # Finishing exactly at deadline and window end fits.
    out = plan([job(deadline_ts=NOW + 8 * HOUR,
                    duration_seconds=4 * HOUR)], [window()])
    assert len(out["shifted"]) == 1
    assert out["shifted"][0]["slack_after_seconds"] == 0.0


def test_earliest_ts_delays_start_inside_window():
    out = plan([job(earliest_ts=NOW + 6 * HOUR)], [window()])
    assert out["shifted"][0]["start_ts"] == NOW + 6 * HOUR


def test_least_slack_job_gets_capacity_first():
    tight = job("tight", deadline_ts=NOW + 6 * HOUR)
    loose = job("loose", deadline_ts=NOW + 12 * HOUR)
    out = plan([loose, tight], [window(capacity_slots=1)])
    assert [s["job_id"] for s in out["shifted"]] == ["tight"]
    assert out["run_now"][0]["job_id"] == "loose"
    assert out["run_now"][0]["reason"] == "window_capacity_full"


def test_capacity_never_exceeded_across_windows():
    jobs = [job(f"j{i}") for i in range(5)]
    out = plan(jobs, [window("a", 1, 3, capacity_slots=2),
                      window("b", 4, 7, capacity_slots=1)])
    assert len(out["shifted"]) == 3
    assert sum(w["used_slots"] for w in out["windows"]) == 3
    assert len(out["run_now"]) == 2


@pytest.mark.parametrize("kw,reason", [
    ({"urgent": True, "deferrable": False}, "urgent"),
    ({"deferrable": False}, "not_deferrable"),
    ({"private": True}, "private_local_only"),
    ({"trust": "private"}, "private_local_only"),
])
def test_urgent_private_and_non_deferrable_never_shift(kw, reason):
    out = plan([job(**kw)], [window()])
    assert out["shifted"] == []
    assert out["run_now"][0]["reason"] == reason


def test_missing_deferrable_defaults_to_never_shift():
    row = job()
    del row["deferrable"]
    out = plan([row], [window()])
    assert out["run_now"][0]["reason"] == "not_deferrable"


def test_private_run_now_is_local_only():
    out = plan([job(private=True)], [window(local=True)])
    assert out["run_now"][0]["local_only"] is True
    assert out["shifted"] == []  # even a local cheap window never shifts it


def test_live_lease_pinned_expired_lease_replanned():
    lease = {"lease_id": "l-1", "node": "rig", "lease_until_ts": NOW + 60}
    out = plan([job(state="leased", lease=lease)], [window()])
    assert out["pinned"][0]["job_id"] == "j1"
    assert out["shifted"] == [] and out["run_now"] == []
    lease["lease_until_ts"] = NOW - 60
    out = plan([job(state="leased", lease=lease)], [window()])
    assert out["pinned"] == []
    assert len(out["shifted"]) == 1


def test_terminal_jobs_skipped():
    out = plan([job("a", state="done"), job("b", state="failed")],
               [window()])
    assert [s["reason"] for s in out["skipped"]] == [
        "terminal_done", "terminal_failed"]
    assert out["shifted"] == []


def test_kill_switch_plans_nothing_but_reports_pinned():
    lease = {"lease_id": "l-1", "node": "rig", "lease_until_ts": NOW + 60}
    out = plan([job("a"), job("b", state="leased", lease=lease),
                job("c", urgent=True, deferrable=False)],
               [window()], kill_switch_active=True)
    assert out["shifted"] == [] and out["run_now"] == []
    assert {d["job_id"] for d in out["deferred"]} == {"a", "c"}
    assert all(d["reason"] == "kill_switch_active"
               for d in out["deferred"])
    assert out["pinned"][0]["job_id"] == "b"
    assert out["kill_switch_active"] is True


@pytest.mark.parametrize("row,reason", [
    ({"paid": True}, "paid_capacity"),
    ({"free": False}, "not_proven_free"),
    ({"available": False}, "unavailable"),
    ({"price_per_kwh": None}, "unknown_price"),
    ({"carbon_g_per_kwh": None}, "unknown_carbon"),
    ({"capacity_slots": None}, "unknown_capacity"),
    ({"capacity_slots": 0}, "no_capacity"),
])
def test_unproven_or_unknown_windows_excluded(row, reason):
    w = window()
    for key, value in row.items():
        if value is None:
            del w[key]
        else:
            w[key] = value
    out = plan([job()], [w])
    assert out["shifted"] == []
    assert out["excluded_windows"] == [{"id": "cheap", "reason": reason}]
    assert out["run_now"][0]["reason"] == "no_feasible_window"


def test_unmarked_free_paid_excluded():
    w = window()
    del w["free"], w["paid"]
    out = plan([job()], [w])
    assert out["excluded_windows"][0]["reason"] == "not_proven_free"


def test_current_and_expired_windows_not_shift_targets():
    current = window("now", -1, 2)
    past = window("past", -5, -1)
    out = plan([job()], [current, past])
    reasons = {e["id"]: e["reason"] for e in out["excluded_windows"]}
    assert reasons == {"now": "not_future_window",
                       "past": "expired_window"}
    assert out["shifted"] == []


def test_no_baseline_never_shifts():
    out = plan_demand_response([job()], [window()], now=NOW)
    assert out["shifted"] == []
    assert out["run_now"][0]["reason"] == "baseline_unknown"
    assert out["baseline"] is None


def test_partial_baseline_raises():
    with pytest.raises(DemandResponseError):
        plan([job()], [window()], baseline={"price_per_kwh": 0.3})


def test_unmeetable_deadline_runs_now_flagged():
    out = plan([job(deadline_ts=NOW + 60)], [window()])
    assert out["shifted"] == []
    assert out["run_now"][0]["reason"] == "deadline_unmeetable"
    assert out["run_now"][0]["deadline_at_risk"] is True
    assert out["run_now"][0]["slack_seconds"] < 0


def test_not_yet_ready_job_defers_instead_of_running_now():
    out = plan([job(earliest_ts=NOW + 20 * HOUR,
                    deadline_ts=NOW + 30 * HOUR)], [window()])
    assert out["run_now"] == []
    assert out["deferred"][0]["reason"] == "no_feasible_window"


def test_negative_price_window_is_used_and_saves_more():
    out = plan([job()], [window(price_per_kwh=-0.05)])
    assert out["shifted"][0]["money_saving"] == pytest.approx(0.70)


def test_deterministic_and_inputs_not_mutated():
    jobs = [job("b"), job("a", deadline_ts=NOW + 6 * HOUR)]
    windows = [window("w2", 5, 8), window("w1", 1, 3)]
    frozen = copy.deepcopy((jobs, windows))
    first = plan(jobs, windows)
    second = plan(list(reversed(jobs)), list(reversed(windows)))
    assert (jobs, windows) == frozen
    assert first == second
    json.dumps(first)


@pytest.mark.parametrize("mutate", [
    lambda j, w: j.update(extra=1),
    lambda j, w: w.update(extra=1),
    lambda j, w: j.update(duration_seconds=True),
    lambda j, w: j.update(energy_kwh=math.nan),
    lambda j, w: j.update(deadline_ts=math.inf),
    lambda j, w: j.update(duration_seconds="3600"),
    lambda j, w: j.update(duration_seconds=0),
    lambda j, w: j.update(energy_kwh=-1),
    lambda j, w: j.update(deferrable="yes"),
    lambda j, w: j.update(urgent=True),  # conflicts with deferrable
    lambda j, w: j.update(state="running"),
    lambda j, w: j.update(trust="secret"),
    lambda j, w: j.update(private=True, trust="public"),
    lambda j, w: j.pop("deadline_ts"),
    lambda j, w: w.update(price_per_kwh=math.nan),
    lambda j, w: w.update(carbon_g_per_kwh=-5),
    lambda j, w: w.update(capacity_slots=True),
    lambda j, w: w.update(capacity_slots=1.5),
    lambda j, w: w.update(free="true"),
    lambda j, w: w.update(end_ts=w["start_ts"]),
    lambda j, w: w.update(id=" padded "),
])
def test_malformed_input_raises(mutate):
    j, w = job(), window()
    mutate(j, w)
    with pytest.raises(DemandResponseError):
        plan([j], [w])


def test_duplicate_ids_and_overlapping_windows_raise():
    with pytest.raises(DemandResponseError):
        plan([job("a"), job("a")], [window()])
    with pytest.raises(DemandResponseError):
        plan([job()], [window("a", 1, 5), window("a", 6, 8)])
    with pytest.raises(DemandResponseError):
        plan([job()], [window("a", 1, 5), window("b", 4, 8)])
    # Adjacent (touching) windows are fine.
    out = plan([job()], [window("a", 1, 4), window("b", 4, 8)])
    assert len(out["shifted"]) == 1


def test_lease_shape_validation():
    with pytest.raises(DemandResponseError):
        plan([job(state="leased")], [window()])
    with pytest.raises(DemandResponseError):
        plan([job(lease={"lease_id": "l", "node": "n",
                         "lease_until_ts": NOW + 1})], [window()])
    with pytest.raises(DemandResponseError):
        plan([job(state="leased",
                  lease={"lease_id": "l", "node": "n"})], [window()])


def test_bounds_and_bad_scalars_raise():
    with pytest.raises(DemandResponseError):
        plan([job()] * 10001, [window()])
    with pytest.raises(DemandResponseError):
        plan([job()], [window()], now=True)
    with pytest.raises(DemandResponseError):
        plan([job()], [window()], kill_switch_active="yes")
    with pytest.raises(DemandResponseError):
        plan([job()], [window()], carbon_value_per_kg=math.inf)
    with pytest.raises(DemandResponseError):
        plan([job()], [window()], min_saving=-1)
    with pytest.raises(DemandResponseError):
        plan("nope", [window()])
    with pytest.raises(DemandResponseError):
        plan([job()], [window(capacity_slots=10001)])
