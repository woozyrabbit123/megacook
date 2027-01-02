"""Offline flap-damping planner: advisory only, fail-closed on bad history."""
import copy
import json
import math

import pytest

from megacook.flap_damping_flow import FlapDampingError, main, plan_flap_damping

NOW = 10_000.0


def peer(pid, state, transitions, **extra):
    return {"peer_id": pid, "current_state": state,
            "transitions": transitions, **extra}


def tr(ts, state):
    return {"ts": ts, "state": state}


def by_id(plan):
    return {p["peer_id"]: p for p in plan["peers"]}


def flapping_transitions(end=NOW - 10):
    # Four alternating transitions in the last minute, ending up.
    return [tr(end - 30, "down"), tr(end - 20, "up"),
            tr(end - 10, "down"), tr(end, "up")]


def test_stable_up_peer_is_claim_eligible_and_live_lease_untouched():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-a", "healthy", [tr(NOW - 3600, "up")],
             leases=[{"lease_id": "l-1", "node": "rig-a",
                      "lease_until_ts": NOW + 120}]),
    ]})
    p = by_id(plan)["rig-a"]
    assert plan["advisory_only"] is True
    assert p["verdict"] == "stable"
    assert p["current_state"] == "up"
    assert p["claim_eligible"] is True
    assert p["eligibility_reason"] == "eligible"
    assert p["damping_hold_seconds"] == 0
    assert p["reeligible_at"] == NOW
    assert p["flap_score"] < 0.01
    assert p["existing_live_leases"] == [
        {"lease_id": "l-1", "lease_until_ts": NOW + 120,
         "action": "leave_untouched"}]
    assert plan["rejoin_order"] == ["rig-a"]
    assert plan["summary"]["claim_eligible"] == 1


def test_flapping_up_peer_may_not_claim_but_keeps_live_leases():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-b", "up", flapping_transitions(),
             leases=[{"lease_id": "l-9", "node": "rig-b",
                      "lease_until_ts": NOW + 60}]),
    ]})
    p = by_id(plan)["rig-b"]
    assert p["verdict"] == "flapping"
    assert p["claim_eligible"] is False
    assert p["eligibility_reason"] == "flapping_damped"
    assert p["flap_score"] >= 3.0
    assert p["transitions_in_window"] == 4
    # Hold decays the penalty to the reuse threshold (half-life 300s).
    expected = 300 * math.log2(p["flap_score"] / 1.5)
    assert p["damping_hold_seconds"] == pytest.approx(expected, abs=1.0)
    assert p["reeligible_at"] == pytest.approx(NOW + expected, abs=1.0)
    assert p["existing_live_leases"][0]["action"] == "leave_untouched"
    assert plan["summary"]["live_leases_untouched"] == 1


def test_down_peer_is_not_eligible_even_with_quiet_history():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-c", "down", [tr(NOW - 3600, "up"), tr(NOW - 1800, "down")],
             leases=[{"lease_id": "l-2", "node": "rig-c",
                      "lease_until_ts": NOW + 30}]),
    ]})
    p = by_id(plan)["rig-c"]
    assert p["verdict"] == "down"
    assert p["claim_eligible"] is False
    assert p["eligibility_reason"] == "peer_down"
    assert p["reeligible_at"] is None
    assert p["existing_live_leases"][0]["lease_id"] == "l-2"
    assert plan["rejoin_order"] == []


def test_degraded_heartbeat_state_counts_as_down():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-d", "degraded", [tr(NOW - 900, "down")])]})
    p = by_id(plan)["rig-d"]
    assert p["verdict"] == "down"
    assert "degraded" in p["flags"]
    assert p["claim_eligible"] is False


@pytest.mark.parametrize("transitions", [[], None, "nope"])
def test_unknown_history_is_flagged_and_not_eligible(transitions):
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-e", "up", transitions)]})
    p = by_id(plan)["rig-e"]
    assert p["verdict"] == "unknown"
    assert p["claim_eligible"] is False
    assert "unknown_history" in p["flags"]
    assert p["reeligible_at"] is None
    assert plan["rejoin_order"] == []


def test_missing_transitions_key_is_unknown_history():
    plan = plan_flap_damping({"now": NOW, "peers": [
        {"peer_id": "rig-f", "current_state": "up"}]})
    assert by_id(plan)["rig-f"]["verdict"] == "unknown"


def test_unknown_current_state_is_not_eligible():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-g", "unknown", [tr(NOW - 3600, "up")])]})
    p = by_id(plan)["rig-g"]
    assert p["verdict"] == "unknown"
    assert p["claim_eligible"] is False
    assert "unknown_state" in p["flags"]


def test_future_transition_is_invalid_history_not_eligible():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-h", "up", [tr(NOW - 3600, "down"), tr(NOW + 500, "up")])]})
    p = by_id(plan)["rig-h"]
    assert p["verdict"] == "unknown"
    assert p["claim_eligible"] is False
    assert "future_transition" in p["flags"]


@pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), True, "9999", None, -5])
def test_hostile_timestamps_are_invalid_history(bad_ts):
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-i", "up", [tr(bad_ts, "up")])]})
    p = by_id(plan)["rig-i"]
    assert p["verdict"] == "unknown"
    assert p["claim_eligible"] is False
    assert "invalid_history" in p["flags"]


def test_single_recent_up_transition_is_stabilising_not_flapping():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-j", "up", [tr(NOW - 5, "up")])]})
    p = by_id(plan)["rig-j"]
    assert p["verdict"] == "stable"
    assert p["claim_eligible"] is False
    assert p["eligibility_reason"] == "stabilising"
    assert p["damping_hold_seconds"] == pytest.approx(25.0)  # 30s min-up
    assert p["reeligible_at"] == pytest.approx(NOW + 25.0)
    assert plan["rejoin_order"] == ["rig-j"]


def test_single_old_transition_is_stable_and_eligible():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-k", "up", [tr(NOW - 600, "up")])]})
    assert by_id(plan)["rig-k"]["claim_eligible"] is True


def test_old_flaps_decay_below_suppression():
    old = [tr(NOW - 4000, "down"), tr(NOW - 3900, "up"),
           tr(NOW - 3800, "down"), tr(NOW - 3700, "up")]
    plan = plan_flap_damping({"now": NOW, "peers": [peer("rig-l", "up", old)]})
    p = by_id(plan)["rig-l"]
    assert p["verdict"] == "stable"
    assert p["claim_eligible"] is True
    assert p["transitions_in_window"] == 0


def test_repeated_same_state_is_not_a_transition():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-m", "up", [tr(NOW - 40, "up"), tr(NOW - 30, "up"),
                             tr(NOW - 20, "up"), tr(NOW - 10, "up")])]})
    p = by_id(plan)["rig-m"]
    assert p["verdict"] == "stable"
    assert p["transition_count"] == 1
    # Up since the first of the run, so the min-up hold has elapsed.
    assert p["claim_eligible"] is True


def test_state_mismatch_with_last_transition_is_unknown():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-n", "up", [tr(NOW - 3600, "down")])]})
    p = by_id(plan)["rig-n"]
    assert p["verdict"] == "unknown"
    assert "state_mismatch" in p["flags"]
    assert p["claim_eligible"] is False


def test_rejoin_order_eligible_then_held_by_reeligible_time():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("flapper", "up", flapping_transitions()),
        peer("downer", "down", [tr(NOW - 100, "down")]),
        peer("steady", "up", [tr(NOW - 3600, "up")]),
        peer("newcomer", "up", [tr(NOW - 5, "up")]),
        peer("mystery", "up", []),
    ]})
    assert plan["rejoin_order"] == ["steady", "newcomer", "flapper"]
    ranks = {p["peer_id"]: p["rejoin_rank"] for p in plan["peers"]}
    assert ranks == {"steady": 1, "newcomer": 2, "flapper": 3,
                     "downer": None, "mystery": None}
    assert plan["summary"] == {
        "total_peers": 5, "stable": 2, "flapping": 1, "down": 1,
        "unknown": 1, "claim_eligible": 1, "held": 2,
        "live_leases_untouched": 0}


def test_empty_peer_list_is_an_empty_plan():
    plan = plan_flap_damping({"now": NOW, "peers": []})
    assert plan["peers"] == []
    assert plan["rejoin_order"] == []
    assert plan["summary"]["total_peers"] == 0


def test_top_level_queue_job_leases_are_assigned_and_expired_ignored():
    plan = plan_flap_damping({
        "now": NOW,
        "peers": [peer("rig-o", "up", flapping_transitions())],
        "jobs": [
            {"id": "job-1", "state": "leased",
             "lease": {"lease_id": "l-live", "node": "rig-o",
                       "worker_id": "w1", "lease_until_ts": NOW + 90}},
            {"id": "job-2", "state": "leased",
             "lease": {"lease_id": "l-dead", "node": "rig-o",
                       "worker_id": "w1", "lease_until_ts": NOW - 1}},
            {"id": "job-3", "state": "pending", "lease": None},
        ]})
    p = by_id(plan)["rig-o"]
    assert [l["lease_id"] for l in p["existing_live_leases"]] == ["l-live"]
    assert p["expired_lease_count"] == 1
    assert p["claim_eligible"] is False  # flapping: no NEW claims


def test_lease_with_unknown_expiry_is_flagged_and_left_untouched():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-p", "up", [tr(NOW - 3600, "up")],
             leases=[{"lease_id": "l-x", "node": "rig-p",
                      "lease_until_ts": float("nan")}])]})
    p = by_id(plan)["rig-p"]
    assert "invalid_lease" in p["flags"]
    assert p["leases_with_unknown_expiry"] == [
        {"lease_id": "l-x", "lease_until_ts": None,
         "action": "leave_untouched"}]
    assert p["claim_eligible"] is True  # lease data does not gate claims


def test_duplicate_peer_ids_are_both_ineligible():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-q", "up", [tr(NOW - 3600, "up")]),
        peer("rig-q", "up", [tr(NOW - 3600, "up")]),
    ]})
    assert all(p["claim_eligible"] is False for p in plan["peers"])
    assert all("duplicate_peer_id" in p["flags"] for p in plan["peers"])
    assert plan["rejoin_order"] == []


def test_missing_peer_id_does_not_crash_and_is_ineligible():
    plan = plan_flap_damping({"now": NOW, "peers": [
        {"current_state": "up", "transitions": [tr(NOW - 3600, "up")]}]})
    p = plan["peers"][0]
    assert p["peer_id"] is None
    assert p["claim_eligible"] is False
    assert "invalid_peer_id" in p["flags"]


def test_bare_timestamp_transitions_count_as_flaps():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-r", "up", [NOW - 40, NOW - 30, NOW - 20, NOW - 10])]})
    p = by_id(plan)["rig-r"]
    assert p["verdict"] == "flapping"
    assert p["claim_eligible"] is False


def test_hold_is_capped_and_flagged():
    many = []
    state = "down"
    for i in range(40):
        many.append(tr(NOW - 40 + i, state))
        state = "up" if state == "down" else "down"
    # Ends up (even count starting down), penalty huge.
    plan = plan_flap_damping({"now": NOW, "max_hold_seconds": 120,
                              "peers": [peer("rig-s", "up", many)]})
    p = by_id(plan)["rig-s"]
    assert p["verdict"] == "flapping"
    assert p["damping_hold_seconds"] == 120
    assert "hold_capped" in p["flags"]


@pytest.mark.parametrize("payload", [
    None, [], {}, {"now": float("nan"), "peers": []},
    {"now": True, "peers": []}, {"now": NOW},
    {"now": NOW, "peers": {}},
    {"now": NOW, "peers": [], "reuse_threshold": 3.0,
     "suppress_threshold": 3.0},
    {"now": NOW, "peers": [], "half_life_seconds": 0},
    {"now": NOW, "peers": [], "min_up_seconds": -1},
])
def test_invalid_top_level_input_raises(payload):
    with pytest.raises(FlapDampingError):
        plan_flap_damping(payload)


def test_input_is_not_mutated():
    payload = {"now": NOW, "peers": [
        peer("rig-t", "up", flapping_transitions(),
             leases=[{"lease_id": "l-1", "node": "rig-t",
                      "lease_until_ts": NOW + 10}])]}
    snapshot = copy.deepcopy(payload)
    plan_flap_damping(payload)
    assert payload == snapshot


def test_cli_reads_file_and_prints_plan(tmp_path, capsys):
    src = tmp_path / "peers.json"
    src.write_text(json.dumps({"now": NOW, "peers": [
        peer("rig-u", "up", [tr(NOW - 3600, "up")])]}))
    assert main([str(src)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["advisory_only"] is True
    assert out["rejoin_order"] == ["rig-u"]


def test_cli_rejects_nan_json_and_missing_file(tmp_path, capsys):
    src = tmp_path / "bad.json"
    src.write_text('{"now": NaN, "peers": []}')
    assert main([str(src)]) == 2
    assert main([str(tmp_path / "missing.json")]) == 2
    assert "error" in capsys.readouterr().err


def test_top_level_lease_for_duplicate_id_is_orphaned_not_doubled():
    plan = plan_flap_damping({
        "now": NOW,
        "peers": [peer("rig-q", "up", [tr(NOW - 3600, "up")]),
                  peer("rig-q", "up", [tr(NOW - 3600, "up")])],
        "leases": [{"lease_id": "l-1", "node": "rig-q",
                    "lease_until_ts": NOW + 60}]})
    assert [l["lease_id"] for l in plan["orphan_live_leases"]] == ["l-1"]
    assert plan["summary"]["live_leases_untouched"] == 1


def test_non_list_leases_are_flagged_or_rejected():
    plan = plan_flap_damping({"now": NOW, "peers": [
        peer("rig-v", "up", [tr(NOW - 3600, "up")], leases="nope")]})
    assert "invalid_lease" in by_id(plan)["rig-v"]["flags"]
    with pytest.raises(FlapDampingError):
        plan_flap_damping({"now": NOW, "peers": [], "jobs": {}})
