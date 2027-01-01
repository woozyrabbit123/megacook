"""Gang scheduling planner: all-or-nothing, offline, lease-safe, fail closed."""
import io
import json
import math

import pytest

from megacook.gang_scheduling_flow import main, plan, plan_gang_schedule


def peer(pid, total=4, occupied=0, leases=0, **kw):
    base = {"peer_id": pid, "total_slots": total, "occupied_slots": occupied,
            "live_lease_slots": leases, "proven_free": True}
    base.update(kw)
    return base


def job(jid, workers=2, **kw):
    base = {"job_id": jid, "workers": workers}
    base.update(kw)
    return base


def scheduled_ids(out):
    return [s["job_id"] for s in out["scheduled"]]


def waiting(out, jid):
    return next(w for w in out["waiting"] if w["job_id"] == jid)


# --- all-or-nothing placement ---------------------------------------------

def test_gang_starts_only_when_every_worker_fits():
    out = plan_gang_schedule([job("g1", 5)], [peer("a", 3), peer("b", 3)])
    assert scheduled_ids(out) == ["g1"]
    placed = sum(p["slots"] for p in out["scheduled"][0]["placements"])
    assert placed == 5
    assert out["invariants"]["partial_gangs_started"] == 0
    assert out["invariants"]["all_or_nothing"] is True


def test_partial_gang_never_started_and_consumes_nothing():
    out = plan_gang_schedule(
        [job("big", 7), job("small", 2)],
        [peer("a", 4, occupied=1), peer("b", 4, occupied=1)])
    assert "big" not in scheduled_ids(out)
    w = waiting(out, "big")
    assert w["reason"] == "insufficient_free_slots"
    assert w["deficit_slots"] == 1
    # The waiting gang reserved nothing: small still fits in the 6 free slots.
    assert scheduled_ids(out) == ["small"]
    assert out["totals"]["allocated_slots"] == 2


def test_spread_balances_across_peers_by_free_slots():
    out = plan_gang_schedule([job("g", 6)], [peer("a", 10), peer("b", 4), peer("c", 4)])
    placements = {p["peer_id"]: p["slots"] for p in out["scheduled"][0]["placements"]}
    # Balanced: no peer carries more than one slot above another with room.
    assert placements == {"a": 2, "b": 2, "c": 2}


def test_pack_fills_largest_peer_first():
    out = plan_gang_schedule([job("g", 5)], [peer("a", 3), peer("b", 6)],
                             {"strategy": "pack"})
    placements = {p["peer_id"]: p["slots"] for p in out["scheduled"][0]["placements"]}
    assert placements == {"b": 5}


def test_max_per_peer_anti_affinity_can_block_gang():
    peers = [peer("a", 10), peer("b", 10)]
    out = plan_gang_schedule([job("g", 5, max_per_peer=2)], peers)
    assert scheduled_ids(out) == []
    # Cap-aware: 2+2 across both peers can never hold 5, however empty.
    assert waiting(out, "g")["reason"] == "exceeds_total_capacity"
    out2 = plan_gang_schedule([job("g", 4, max_per_peer=2)], peers)
    placements = {p["peer_id"]: p["slots"] for p in out2["scheduled"][0]["placements"]}
    assert placements == {"a": 2, "b": 2}


def test_min_peers_forces_spread_even_when_packing():
    out = plan_gang_schedule([job("g", 4, min_peers=3)],
                             [peer("a", 10), peer("b", 10), peer("c", 10)],
                             {"strategy": "pack"})
    assert out["scheduled"][0]["peers_used"] >= 3
    assert sum(p["slots"] for p in out["scheduled"][0]["placements"]) == 4


def test_colocate_needs_one_peer_with_room_for_all():
    peers = [peer("a", 3), peer("b", 3)]
    out = plan_gang_schedule([job("g", 4, colocate=True)], peers)
    assert scheduled_ids(out) == []  # 6 free in total, but no single peer fits 4
    out2 = plan_gang_schedule([job("g", 3, colocate=True)], peers)
    assert len(out2["scheduled"][0]["placements"]) == 1


def test_priority_then_wait_then_id_order():
    peers = [peer("a", 4)]
    out = plan_gang_schedule(
        [job("low", 4, priority=1), job("high", 4, priority=9)], peers)
    assert scheduled_ids(out) == ["high"]
    out2 = plan_gang_schedule(
        [job("newer", 4, priority=5, wait_seconds=10),
         job("older", 4, priority=5, wait_seconds=900)], peers)
    assert scheduled_ids(out2) == ["older"]


def test_backfill_smaller_gang_ahead_of_waiting_large_gang():
    out = plan_gang_schedule(
        [job("large", 8, priority=9), job("small", 2, priority=1)],
        [peer("a", 10, occupied=4)])
    assert scheduled_ids(out) == ["small"]
    assert waiting(out, "large")["bypassed_by"] == 1


def test_no_backfill_option_blocks_smaller_gangs():
    out = plan_gang_schedule(
        [job("large", 8, priority=9), job("small", 2, priority=1)],
        [peer("a", 10, occupied=4)], {"allow_backfill": False})
    assert scheduled_ids(out) == []
    assert waiting(out, "small")["reason"] == "blocked_behind_waiting_gang"


# --- live leases are never evicted -----------------------------------------

def test_live_leases_reduce_free_slots_and_are_never_evicted():
    out = plan_gang_schedule([job("g", 3)], [peer("a", 4, leases=2)])
    assert scheduled_ids(out) == []  # only 2 truly free
    assert out["invariants"]["live_leases_evicted"] == 0
    assert out["eviction_recommendations"] == []
    summary = out["peers"][0]
    assert summary["live_lease_slots"] == 2 and summary["free_after"] == 2


def test_live_lease_list_is_counted_not_echoed():
    leases = [{"lease_id": "secret-ish-1"}, {"lease_id": "secret-ish-2"}]
    p = peer("a", 4)
    del p["live_lease_slots"]
    p["live_leases"] = leases
    out = plan_gang_schedule([job("g", 2)], [p])
    assert scheduled_ids(out) == ["g"]
    assert "secret-ish" not in json.dumps(out)


def test_peer_with_leases_over_capacity_fails_closed():
    out = plan_gang_schedule([job("g", 1)], [peer("a", 2, leases=5), peer("b", 2)])
    assert scheduled_ids(out) == ["g"]
    assert out["scheduled"][0]["placements"][0]["peer_id"] == "b"
    assert out["excluded_peers"] == [{"peer_id": "a", "reason": "invalid_capacity"}]


def test_unproven_or_unhealthy_peers_excluded():
    out = plan_gang_schedule([job("g", 2)], [
        peer("paid", 10, proven_free=False),
        peer("sick", 10, healthy=False),
        peer("ok", 2),
    ])
    assert out["scheduled"][0]["placements"] == [{"peer_id": "ok", "slots": 2}]
    reasons = {e["peer_id"]: e["reason"] for e in out["excluded_peers"]}
    assert reasons == {"paid": "not_proven_free", "sick": "unhealthy"}


def test_contradictory_free_slots_fail_closed():
    out = plan_gang_schedule([job("g", 1)],
                             [peer("a", 4, occupied=1, free_slots=4), peer("b", 2)])
    assert out["scheduled"][0]["placements"][0]["peer_id"] == "b"
    assert out["excluded_peers"][0]["reason"] == "invalid_capacity"


# --- partial holds, deadlock, starvation -----------------------------------

def test_partial_hold_must_release_before_gang_can_start():
    out = plan_gang_schedule(
        [job("g", 4, held_slots=2)], [peer("a", 6, occupied=2)])
    assert scheduled_ids(out) == []
    assert waiting(out, "g")["reason"] == "partial_hold_must_release_first"
    assert out["partial_holds"] == [{"job_id": "g", "held_slots": 2}]


def test_deadlock_when_partial_holds_block_every_gang():
    # Each gang holds 2 of 6 slots, 2 free: neither 4-worker gang can start,
    # but releasing the partial holds frees enough for one to run whole.
    jobs = [job("g1", 4, held_slots=2, priority=5),
            job("g2", 4, held_slots=2, priority=1)]
    out = plan_gang_schedule(jobs, [peer("a", 6, occupied=4)])
    assert scheduled_ids(out) == []
    assert out["deadlock"]["detected"] is True
    assert set(out["deadlock"]["job_ids"]) == {"g1", "g2"}
    assert out["deadlock"]["releasable_slots"] == 4
    # Recommendation releases partial holds only, lowest priority first,
    # and never touches a live lease.
    recs = out["eviction_recommendations"]
    assert [r["job_id"] for r in recs] == ["g2", "g1"]
    assert all(r["action"] == "release_partial_hold" for r in recs)
    assert out["invariants"]["live_leases_evicted"] == 0


def test_no_deadlock_when_a_gang_can_still_run():
    jobs = [job("holder", 4, held_slots=2), job("runner", 2)]
    out = plan_gang_schedule(jobs, [peer("a", 6, occupied=2)])
    assert scheduled_ids(out) == ["runner"]
    assert out["deadlock"]["detected"] is False
    assert out["eviction_recommendations"] == []


def test_starved_gang_reserves_free_slots_against_backfill():
    jobs = [job("starved", 8, priority=1, wait_seconds=7200),
            job("small", 2, priority=9)]
    out = plan_gang_schedule(jobs, [peer("a", 10, occupied=4)])
    # Starved gang cannot fit yet, but its reservation stops small gangs
    # from perpetually stealing the slots it is waiting to accumulate.
    assert scheduled_ids(out) == []
    assert out["starvation"]["starved_job_ids"] == ["starved"]
    assert out["starvation"]["reservation"] == {
        "job_id": "starved", "reserved_slots": 6, "deficit_slots": 2}
    assert waiting(out, "small")["reason"] == "reserved_for_starved_gang"


def test_starvation_by_bypass_count_and_aging_boost():
    jobs = [job("bypassed", 4, priority=1, bypass_count=9),
            job("fresh", 4, priority=5)]
    out = plan_gang_schedule(jobs, [peer("a", 4)])
    assert scheduled_ids(out) == ["bypassed"]
    assert out["starvation"]["starved_job_ids"] == ["bypassed"]


def test_backfill_may_use_slots_a_capped_starved_gang_cannot():
    # Starved gang takes at most 1 slot per peer, so only 1 of peer a's
    # 10 free slots is reserved for it; backfill may use the surplus and
    # that is not a bypass (its deficit is unchanged).
    jobs = [job("starved", 3, max_per_peer=1, wait_seconds=7200),
            job("small", 2)]
    peers = [peer("a", 10), peer("b", 1, occupied=1), peer("c", 1, occupied=1)]
    out = plan_gang_schedule(jobs, peers)
    assert scheduled_ids(out) == ["small"]
    assert out["starvation"]["reservation"]["reserved_slots"] == 1
    assert waiting(out, "starved")["bypassed_by"] == 0
    assert waiting(out, "starved")["deficit_slots"] == 2


def test_unsatisfiable_gang_never_reserves_or_starves_the_queue():
    jobs = [job("huge", 100, wait_seconds=99999), job("small", 2)]
    out = plan_gang_schedule(jobs, [peer("a", 4)])
    assert waiting(out, "huge")["reason"] == "exceeds_total_capacity"
    assert out["starvation"]["reservation"] is None
    assert scheduled_ids(out) == ["small"]


# --- validation / fail closed ----------------------------------------------

@pytest.mark.parametrize("workers", [0, -1, True, 2.5, "3", None, math.inf, 10 ** 9])
def test_invalid_worker_counts_rejected(workers):
    out = plan_gang_schedule([job("g", workers)], [peer("a", 4)])
    assert scheduled_ids(out) == []
    assert out["rejected_jobs"][0]["job_id"] == "g"


def test_duplicate_job_and_peer_ids_rejected():
    out = plan_gang_schedule([job("g", 1), job("g", 1)],
                             [peer("a", 4), peer("a", 4)])
    assert len(out["scheduled"]) == 1
    assert out["rejected_jobs"][0]["reason"] == "duplicate_job_id"
    assert out["excluded_peers"][0]["reason"] == "duplicate_peer_id"


def test_ids_and_counts_only_no_payload_echo():
    out = plan_gang_schedule(
        [job("g", 1, prompt="TOP SECRET PROMPT", command="rm -rf /")],
        [peer("a", 2, token="hunter2")])
    blob = json.dumps(out)
    assert "TOP SECRET" not in blob and "hunter2" not in blob
    assert out["invariants"]["spawns_nothing"] is True
    assert out["invariants"]["cost_gbp"] == 0


def test_empty_and_malformed_top_level():
    out = plan_gang_schedule([], [])
    assert out["scheduled"] == [] and out["totals"]["free_slots"] == 0
    with pytest.raises(ValueError):
        plan_gang_schedule("nope", [])
    with pytest.raises(ValueError):
        plan({"jobs": []})  # peers missing
    with pytest.raises(ValueError):
        plan_gang_schedule([], [], {"strategy": "chaos"})


def test_plan_dict_form_and_determinism():
    payload = {"jobs": [job("b", 2), job("a", 2)],
               "peers": [peer("p2", 2), peer("p1", 2)]}
    first, second = plan(payload), plan(json.loads(json.dumps(payload)))
    assert first == second
    assert scheduled_ids(first) == ["a", "b"]  # id tie-break, input order ignored


# --- CLI --------------------------------------------------------------------

def run_cli(argv, payload):
    out = io.StringIO()
    code = main(argv, stdin=io.StringIO(payload), stdout=out)
    return code, out.getvalue()


def test_cli_json():
    payload = json.dumps({"jobs": [job("g", 2)], "peers": [peer("a", 4)]})
    code, text = run_cli(["--json"], payload)
    assert code == 0
    assert json.loads(text)["scheduled"][0]["job_id"] == "g"


def test_cli_human_summary_and_errors():
    payload = json.dumps({"jobs": [job("g", 9)], "peers": [peer("a", 4)]})
    code, text = run_cli([], payload)
    assert code == 0 and "g" in text and "waiting" in text
    assert run_cli(["--json"], "{not json")[0] == 2
    assert run_cli(["--json"], '{"jobs": [], "jobs": [], "peers": []}')[0] == 2
    assert run_cli(["--json"], '{"jobs": [], "peers": [], "x": NaN}')[0] == 2
    assert run_cli(["--bogus"], payload)[0] == 2
