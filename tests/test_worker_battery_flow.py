"""Behavioural tests for megacook.worker_battery_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.worker_battery_flow import (
    WorkerBatteryError, parse_linux_power_supply, plan_worker_battery,
    worker_from_heartbeat,
)

NOW = 1_700_000_000.0


def worker(wid="lap1", charge=80.0, source="battery", drain=10.0, **kw):
    battery = {"charge_percent": charge, "power_source": source,
               "drain_percent_per_hour": drain}
    battery.update(kw.pop("battery", {}))
    return {"id": wid, "slots": 2, "battery": battery, **kw}


def ac_worker(wid="desk", **kw):
    kw.setdefault("charge", 55.0)
    return worker(wid, source="ac", drain=0.0, **kw)


def job(jid="j1", cls="standard", **kw):
    return {"id": jid, "job_class": cls, **kw}


def leased(jid="live1", node="lap1", until=NOW + 600, **kw):
    return {"id": jid, "job_class": kw.pop("cls", "standard"),
            "state": "leased",
            "lease": {"lease_id": f"lease-{jid}", "node": node,
                      "worker_id": "w1", "lease_until_ts": until,
                      **kw.pop("lease", {})},
            **kw}


# --- prediction -----------------------------------------------------------

def test_predicted_minutes_to_reserve():
    # 80% charge, 20% reserve, 10%/h drain -> 6h = 360 minutes.
    plan = plan_worker_battery([worker()], [job()])
    info = plan["workers"]["lap1"]
    assert info["minutes_to_reserve"] == 360.0
    assert info["reserve_percent"] == 20.0
    assert info["power_source"] == "battery"
    assert [a["job_id"] for a in plan["assignments"]] == ["j1"]
    a = plan["assignments"][0]
    assert a["predicted_charge_after_percent"] == pytest.approx(75.0)
    json.dumps(plan, allow_nan=False)


def test_per_worker_reserve_floor_overrides_default():
    plan = plan_worker_battery(
        [worker(battery={"reserve_percent": 50.0})], [job()])
    assert plan["workers"]["lap1"]["minutes_to_reserve"] == 180.0


def test_ac_charging_worker_admits_even_below_reserve():
    plan = plan_worker_battery(
        [ac_worker(charge=10.0, battery={"charging": True})],
        [job(cls="background")])
    info = plan["workers"]["desk"]
    assert info["minutes_to_reserve"] is None  # on AC, not draining
    assert info["class_decisions"]["background"]["decision"] == "admit"
    assert len(plan["assignments"]) == 1


def test_ac_not_charging_below_reserve_drains():
    # Plugged in but not charging at 10%: no buffer if the plug comes out.
    plan = plan_worker_battery([ac_worker(charge=10.0)], [job()])
    assert plan["assignments"] == []
    assert plan["workers"]["desk"]["decision"] == "drain"
    assert plan["deferred"][0]["reason"] == "battery_at_reserve"


def test_ac_with_net_drain_is_treated_as_draining():
    # Weak charger: plugged in but still losing 10%/h net.
    plan = plan_worker_battery(
        [worker(source="ac", charge=30.0, drain=10.0,
                battery={"charging": False})],
        [job(cls="background", estimated_minutes=30)])
    assert plan["workers"]["lap1"]["minutes_to_reserve"] == 60.0
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "insufficient_battery_headroom"


# --- per-class admit / defer / drain --------------------------------------

def test_class_decisions_tighten_with_job_class():
    # 35% charge, reserve 20, drain 10%/h -> 90 minutes to reserve.
    plan = plan_worker_battery([worker(charge=35.0)], [])
    decisions = plan["workers"]["lap1"]["class_decisions"]
    assert decisions["critical"]["decision"] == "admit"
    assert decisions["interactive"]["decision"] == "admit"
    assert decisions["standard"]["decision"] == "admit"
    assert decisions["background"]["decision"] == "defer"


def test_at_or_below_reserve_drains_all_classes():
    plan = plan_worker_battery([worker(charge=20.0)],
                               [job(cls="critical", estimated_minutes=1)])
    info = plan["workers"]["lap1"]
    assert info["minutes_to_reserve"] == 0.0
    assert info["decision"] == "drain"
    assert all(d["decision"] == "drain"
               for d in info["class_decisions"].values())
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "battery_at_reserve"


def test_near_reserve_drains_even_if_tiny_job_would_fit():
    # 22.5% -> 15 minutes to reserve == checkpoint lead: drain, don't admit.
    plan = plan_worker_battery([worker(charge=22.5)],
                               [job(cls="critical", estimated_minutes=1)])
    assert plan["workers"]["lap1"]["decision"] == "drain"
    assert plan["deferred"][0]["reason"] == "battery_draining"


def test_estimated_minutes_must_fit_with_class_buffer():
    # 90 minutes to reserve; standard buffer 20 -> a 71-minute job defers,
    # a 70-minute job admits.
    plan = plan_worker_battery(
        [worker(charge=35.0)],
        [job("big", estimated_minutes=71), job("fits", estimated_minutes=70)])
    assert [a["job_id"] for a in plan["assignments"]] == ["fits"]
    assert plan["deferred"][0]["job_id"] == "big"


def test_admitted_jobs_consume_the_energy_budget():
    # 360 minutes to reserve, slots=2: two 200-minute standard jobs cannot
    # both be promised the same charge.
    plan = plan_worker_battery(
        [worker()], [job("a", estimated_minutes=200),
                     job("b", estimated_minutes=200)])
    assert [a["job_id"] for a in plan["assignments"]] == ["a"]
    assert plan["deferred"][0]["reason"] == "insufficient_battery_headroom"


def test_best_battery_worker_chosen_and_slots_bounded():
    plan = plan_worker_battery(
        [worker("low", charge=40.0), worker("high", charge=90.0)],
        [job(f"j{i}", estimated_minutes=10) for i in range(5)])
    assert [a["worker_id"] for a in plan["assignments"]] == \
        ["high", "high", "low", "low"]
    assert plan["deferred"][0]["reason"] == "no_worker_slots"


def test_current_workers_occupy_slots():
    plan = plan_worker_battery([worker(current_workers=2)], [job()])
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "no_worker_slots"


# --- unknown battery fails closed ------------------------------------------

@pytest.mark.parametrize("battery", [
    None,
    {},
    {"power_source": "battery", "drain_percent_per_hour": 10.0},
    {"charge_percent": None, "power_source": "battery",
     "drain_percent_per_hour": 10.0},
    {"charge_percent": 90.0, "power_source": "unknown",
     "drain_percent_per_hour": 10.0},
    {"charge_percent": 90.0, "drain_percent_per_hour": 10.0},
    {"charge_percent": 90.0, "power_source": "battery"},
    {"charge_percent": 90.0, "power_source": "battery",
     "drain_percent_per_hour": None},
    {"charge_percent": 90.0, "power_source": "battery",
     "drain_percent_per_hour": 0.0},
])
def test_unknown_battery_admits_no_new_work(battery):
    plan = plan_worker_battery(
        [{"id": "lap1", "slots": 2, "battery": battery}],
        [job(cls="critical", estimated_minutes=1)])
    assert plan["assignments"] == []
    assert plan["workers"]["lap1"]["state"] == "unknown"
    assert plan["deferred"][0]["reason"] == "battery_unknown"


def test_missing_battery_key_is_unknown_not_assumed_ac():
    plan = plan_worker_battery([{"id": "lap1", "slots": 1}], [job()])
    assert plan["assignments"] == []
    assert plan["workers"]["lap1"]["state"] == "unknown"


def test_stale_battery_observation_is_unknown():
    w = worker(battery={"observed_at_ts": NOW - 301})
    plan = plan_worker_battery([w], [job()], now=NOW)
    assert plan["assignments"] == []
    assert plan["workers"]["lap1"]["unknown_reason"] == "battery_stale"


def test_fresh_battery_observation_admits():
    w = worker(battery={"observed_at_ts": NOW - 60})
    plan = plan_worker_battery([w], [job()], now=NOW)
    assert len(plan["assignments"]) == 1


def test_future_battery_observation_is_unknown():
    w = worker(battery={"observed_at_ts": NOW + 3600})
    plan = plan_worker_battery([w], [job()], now=NOW)
    assert plan["assignments"] == []
    assert plan["workers"]["lap1"]["unknown_reason"] == \
        "battery_timestamp_in_future"


def test_observed_at_requires_now():
    with pytest.raises(WorkerBatteryError):
        plan_worker_battery(
            [worker(battery={"observed_at_ts": NOW})], [job()])


def test_down_peer_admits_nothing_degraded_limits_classes():
    down = plan_worker_battery([worker(peer_status="down")], [job()])
    assert down["assignments"] == []
    assert down["deferred"][0]["reason"] == "peer_down"
    degraded = plan_worker_battery(
        [worker(peer_status="degraded")],
        [job("bg", cls="background"), job("crit", cls="critical")])
    assert [a["job_id"] for a in degraded["assignments"]] == ["crit"]
    assert degraded["deferred"][0]["reason"] == "peer_degraded"


# --- live leases: checkpoint, never kill -----------------------------------

def test_live_lease_continues_when_battery_healthy():
    plan = plan_worker_battery([worker()], [leased(), job()], now=NOW)
    live = plan["live_leases"][0]
    assert live["action"] == "continue"
    assert live["lease_id"] == "lease-live1"
    assert len(plan["assignments"]) == 1  # second slot still free


def test_live_lease_checkpoints_before_drain_at_reserve():
    plan = plan_worker_battery([worker(charge=18.0)], [leased()], now=NOW)
    live = plan["live_leases"][0]
    assert live["action"] == "checkpoint_before_drain"
    assert live["reason"] == "battery_at_reserve"


def test_live_lease_checkpoints_when_it_cannot_finish_before_reserve():
    # 60 minutes to reserve, lease needs 90 more minutes.
    plan = plan_worker_battery(
        [worker(charge=30.0)],
        [leased(lease={"remaining_minutes": 90})], now=NOW)
    assert plan["live_leases"][0]["action"] == "checkpoint_before_drain"


def test_live_lease_on_unknown_battery_checkpoints_not_killed():
    plan = plan_worker_battery(
        [{"id": "lap1", "slots": 1, "battery": None}], [leased()], now=NOW)
    assert plan["live_leases"][0]["action"] == "checkpoint_before_drain"
    # The planner's only live-lease actions are continue/checkpoint.
    assert {live["action"] for live in plan["live_leases"]} <= \
        {"continue", "checkpoint_before_drain"}


def test_live_lease_on_unknown_worker_pinned_and_reported():
    plan = plan_worker_battery([ac_worker()], [leased(node="ghost")], now=NOW)
    live = plan["live_leases"][0]
    assert live["action"] == "checkpoint_before_drain"
    assert plan["violations"] == [
        {"job_id": "live1", "reason": "pinned_on_unknown_worker"}]


def test_expired_lease_becomes_pending_again():
    plan = plan_worker_battery([worker()],
                               [leased(until=NOW - 1)], now=NOW)
    assert plan["live_leases"] == []
    assert [a["job_id"] for a in plan["assignments"]] == ["live1"]


def test_leased_job_requires_now():
    with pytest.raises(WorkerBatteryError):
        plan_worker_battery([worker()], [leased()])


def test_terminal_jobs_skipped():
    plan = plan_worker_battery(
        [worker()], [job("d", state="done"), job("f", state="failed")])
    assert [s["job_id"] for s in plan["skipped"]] == ["d", "f"]
    assert plan["assignments"] == []


# --- privacy / trust / paid / kill switch ----------------------------------

def test_private_jobs_only_local_or_trusted():
    plan = plan_worker_battery(
        [worker("remote"), worker("friend", trusted=True),
         worker("mine", local=True)],
        [job("p1", private=True), job("p2", trust="private"),
         job("pub")])
    by_job = {a["job_id"]: a["worker_id"] for a in plan["assignments"]}
    assert by_job["p1"] in ("friend", "mine")
    assert by_job["p2"] in ("friend", "mine")
    assert by_job["pub"] == "remote"  # public work spares trusted slots


def test_private_job_defers_without_trusted_worker():
    plan = plan_worker_battery([worker()], [job(private=True)])
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "private_no_trusted_worker"


def test_private_live_lease_on_untrusted_worker_is_violation():
    plan = plan_worker_battery([worker()], [leased(private=True)], now=NOW)
    assert plan["live_leases"][0]["action"] == "continue"  # never killed
    assert {"job_id": "live1",
            "reason": "private_pinned_on_untrusted_worker"} in \
        plan["violations"]


def test_paid_worker_never_admits():
    plan = plan_worker_battery([ac_worker(paid=True)], [job()])
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "paid_worker"


def test_kill_switch_defers_new_and_checkpoints_live():
    plan = plan_worker_battery([ac_worker("lap1")],
                               [leased(), job()], now=NOW,
                               kill_switch_active=True)
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "kill_switch_active"
    assert plan["live_leases"][0]["action"] == "checkpoint_before_drain"
    assert plan["live_leases"][0]["reason"] == "kill_switch_active"
    assert plan["kill_switch_active"] is True


# --- adapters ---------------------------------------------------------------

def test_worker_from_heartbeat_extracts_battery_and_ts():
    message = {"node_id": "lap1", "ts": NOW, "seq": 7,
               "status": {"router": "ok",
                          "battery": {"charge_percent": 80.0,
                                      "power_source": "battery",
                                      "drain_percent_per_hour": 10.0}},
               "mac": "deadbeef"}
    row = worker_from_heartbeat(message, slots=2, trusted=True)
    plan = plan_worker_battery([row], [job()], now=NOW)
    assert len(plan["assignments"]) == 1
    assert plan["workers"]["lap1"]["minutes_to_reserve"] == 360.0


def test_worker_from_heartbeat_without_battery_is_unknown():
    row = worker_from_heartbeat(
        {"node_id": "lap1", "ts": NOW, "seq": 1, "status": {"router": "ok"}})
    plan = plan_worker_battery([row], [job()], now=NOW)
    assert plan["assignments"] == []
    assert plan["workers"]["lap1"]["state"] == "unknown"


def test_parse_linux_power_supply_discharging_with_drain():
    battery = parse_linux_power_supply({
        "capacity": "80\n", "status": "Discharging\n", "online": "0\n",
        "energy_full": "50000000\n", "power_now": "5000000\n"})
    assert battery["charge_percent"] == 80.0
    assert battery["power_source"] == "battery"
    assert battery["drain_percent_per_hour"] == pytest.approx(10.0)
    plan = plan_worker_battery(
        [{"id": "lap1", "battery": battery}], [job()])
    assert plan["workers"]["lap1"]["minutes_to_reserve"] == 360.0


def test_parse_linux_power_supply_charging_and_full():
    charging = parse_linux_power_supply(
        {"capacity": "40", "status": "Charging", "online": "1"})
    assert charging["power_source"] == "ac"
    assert charging["charging"] is True
    full = parse_linux_power_supply(
        {"capacity": "100", "status": "Full", "online": "1"})
    assert full["power_source"] == "ac"
    assert full["drain_percent_per_hour"] == 0.0


def test_parse_linux_power_supply_unknown_status_fails_closed():
    battery = parse_linux_power_supply(
        {"capacity": "90", "status": "Unknown"})
    assert battery["power_source"] == "unknown"
    plan = plan_worker_battery([{"id": "lap1", "battery": battery}], [job()])
    assert plan["assignments"] == []


@pytest.mark.parametrize("files", [
    {"capacity": "101", "status": "Discharging"},
    {"capacity": "-1", "status": "Discharging"},
    {"capacity": "eighty", "status": "Discharging"},
    {"capacity": "80.5", "status": "Discharging"},
    {"status": "Discharging"},
    {"capacity": "80"},
    {"capacity": "80", "status": "Exploding"},
    {"capacity": "80", "status": "Discharging", "online": "yes"},
    {"capacity": "80", "status": "Discharging", "energy_full": "0",
     "power_now": "5"},
    {"capacity": "80", "status": "Discharging", "bogus": "1"},
    {"capacity": "8" * 100, "status": "Discharging"},
    "not-a-dict",
])
def test_parse_linux_power_supply_rejects_malformed(files):
    with pytest.raises(WorkerBatteryError):
        parse_linux_power_supply(files)


# --- strict validation --------------------------------------------------------

@pytest.mark.parametrize("workers,jobs,kw", [
    ([worker(charge=101.0)], [], {}),
    ([worker(charge=-1.0)], [], {}),
    ([worker(charge="80")], [], {}),
    ([worker(charge=True)], [], {}),
    ([worker(charge=math.nan)], [], {}),
    ([worker(drain=math.inf)], [], {}),
    ([worker(drain=-1.0)], [], {}),
    ([worker(source="mains")], [], {}),
    ([worker(battery={"charging": True})], [], {}),  # charging on battery
    ([worker(source="ac", drain=5.0, battery={"charging": True})], [], {}),
    ([worker(battery={"on_ac": True})], [], {}),  # conflicts with battery
    ([worker(battery={"reserve_percent": 100.0})], [], {}),
    ([worker(battery={"surprise": 1})], [], {}),
    ([worker(surprise=1)], [], {}),
    ([worker(), worker()], [], {}),  # duplicate worker id
    ([worker(slots=0)], [job()], {}),  # slots must be >= 1 if given
    ([worker(slots=10_000)], [], {}),
    ([worker(slots=True)], [], {}),
    ([worker(local="yes")], [], {}),
    ([worker(peer_status="sleepy")], [], {}),
    ("not-a-list", [], {}),
    ([worker()], [job(), job()], {}),  # duplicate job id
    ([worker()], [job(cls="urgent")], {}),
    ([worker()], [job(state="running")], {}),
    ([worker()], [job(trust="friends")], {}),
    ([worker()], [job(private="yes")], {}),
    ([worker()], [job(estimated_minutes=0)], {}),
    ([worker()], [job(estimated_minutes=math.nan)], {}),
    ([worker()], [job(surprise=1)], {}),
    ([worker()], [{"id": "x", "job_class": "standard", "kind": "batch"}], {}),
    ([worker()], [job(state="leased")], {"now": NOW}),  # leased, no lease
    ([worker()], [job(lease={"lease_id": "l", "node": "lap1",
                             "lease_until_ts": NOW + 1})], {"now": NOW}),
    ([worker()], [leased(), leased("live2", lease={"lease_id": "lease-live1"})],
     {"now": NOW}),  # duplicate lease id
    ([worker()], [], {"kill_switch_active": "yes"}),
    ([worker()], [], {"reserve_percent": 100.0}),
    ([worker()], [], {"checkpoint_lead_minutes": -1.0}),
    ([worker()], [], {"max_battery_age_seconds": 0}),
    ([worker()], [], {"now": math.inf}),
    ([{"id": " lap1 ", "battery": None}], [], {}),
    ([worker()], [{"id": "", "job_class": "standard"}], {}),
])
def test_malformed_input_raises_dedicated_error(workers, jobs, kw):
    with pytest.raises(WorkerBatteryError):
        plan_worker_battery(workers, jobs, **kw)


def test_error_is_a_value_error():
    assert issubclass(WorkerBatteryError, ValueError)


def test_bounds_enforced():
    with pytest.raises(WorkerBatteryError):
        plan_worker_battery([worker(f"w{i}") for i in range(1001)], [])
    with pytest.raises(WorkerBatteryError):
        plan_worker_battery([worker()],
                            [job(f"j{i}") for i in range(10001)])


def test_inputs_not_mutated_and_output_deterministic():
    workers = [worker("b", charge=60.0), worker("a", charge=90.0)]
    jobs = [job("j2", cls="background"), job("j1", cls="critical")]
    snapshot = copy.deepcopy((workers, jobs))
    first = plan_worker_battery(workers, jobs)
    second = plan_worker_battery(copy.deepcopy(workers),
                                 copy.deepcopy(jobs))
    assert (workers, jobs) == snapshot
    assert json.dumps(first, sort_keys=True, allow_nan=False) == \
        json.dumps(second, sort_keys=True, allow_nan=False)
    # Critical work is planned before background regardless of input order.
    assert [a["job_id"] for a in first["assignments"]] == ["j1", "j2"]
    assert first["summary"] == {"admitted": 2, "deferred": 0,
                                "live_leases": 0, "skipped": 0,
                                "violations": 0}


def test_live_lease_remaining_minutes_consume_energy_budget():
    # 360 minutes to reserve; the live lease needs 350 of them, so a new
    # standard job (30 + 20 buffer) no longer fits and the lease itself
    # is told to checkpoint before the reserve floor.
    plan = plan_worker_battery(
        [worker()], [leased(lease={"remaining_minutes": 350}), job()],
        now=NOW)
    assert plan["live_leases"][0]["action"] == "checkpoint_before_drain"
    assert plan["assignments"] == []
    assert plan["deferred"][0]["reason"] == "insufficient_battery_headroom"


def test_no_workers_defers_everything():
    plan = plan_worker_battery([], [job(), job("p", private=True)])
    assert [d["reason"] for d in plan["deferred"]] == \
        ["private_no_trusted_worker", "no_worker_slots"]


def test_huge_int_charge_raises_not_overflows():
    with pytest.raises(WorkerBatteryError):
        plan_worker_battery([worker(charge=10 ** 400)], [])


def test_tiny_drain_prediction_is_capped_not_infinite():
    plan = plan_worker_battery([worker(drain=0.001)], [job()])
    minutes = plan["workers"]["lap1"]["minutes_to_reserve"]
    assert minutes == 10080.0
    assert plan["workers"]["lap1"]["minutes_capped"] is True
    json.dumps(plan, allow_nan=False)
