"""Offline partition verdict: heartbeat peers + queue leases + zc claims.

The module only observes plain snapshots; it must never recommend takeover
or stealing a lease whose owner/expiry cannot be proved safe.
"""
import copy
import json
import math

import pytest

from megacook.network_partition import partition_verdict, verdict_from_snapshots

NOW = 1_700_000_000.0


def peer(node, age, **kw):
    return {"node_id": node, "last_ts": NOW - age, **kw}


def lease(job, node, until_age=-600, **kw):
    # until_age < 0 means the lease expires that many seconds in the future.
    return {"job_id": job, "node": node, "worker_id": node + "-1",
            "lease_until_ts": NOW - until_age, **kw}


def claim(bot, item, age=60, status="claimed"):
    return {"bot": bot, "item": item, "status": status, "ts": NOW - age}


def verdict(**kw):
    kw.setdefault("self_node", "sentinel")
    kw.setdefault("now", NOW)
    kw.setdefault("peers", [peer("bigz", 5)])
    kw.setdefault("leases", [])
    kw.setdefault("claims", [])
    return partition_verdict(**kw)


# --------------------------------------------------------------- happy paths
def test_all_peers_reachable_is_connected_and_may_claim():
    out = verdict(leases=[lease("j1", "bigz")], claims=[claim("bigz", "x")])
    assert out["verdict"] == "connected"
    assert out["split_brain_risk"] == "none"
    assert out["peers"]["reachable"] == ["bigz"]
    assert out["safe_actions"]["pause_claiming"] is False
    assert out["safe_actions"]["may_claim_new_work"] is True
    assert out["safe_actions"]["may_takeover"] is False
    assert out["observes_only"] is True
    json.dumps(out, allow_nan=False)


def test_stale_peer_is_degraded_not_partitioned():
    out = verdict(peers=[peer("bigz", 60)])  # >45 stale, <=90 not lost
    assert out["verdict"] == "degraded"
    assert out["peers"]["stale"] == ["bigz"]
    assert out["split_brain_risk"] in ("low", "medium")
    assert out["safe_actions"]["pause_claiming"] is False


def test_lost_peer_with_live_lease_is_partitioned_high_risk_pause():
    out = verdict(peers=[peer("bigz", 500), peer("laptop", 5)],
                  leases=[lease("j1", "bigz")])
    assert out["verdict"] == "partitioned"
    assert out["peers"]["lost"] == ["bigz"]
    assert out["split_brain_risk"] == "high"
    assert out["leases"]["held_by_unreachable"] == ["j1"]
    assert out["safe_actions"]["pause_claiming"] is True
    assert out["safe_actions"]["may_claim_new_work"] is False
    assert "pause_claiming" in out["recommended_actions"]
    assert "never_steal_unknown_leases" in out["recommended_actions"]


def test_no_reachable_peer_is_isolated():
    out = verdict(peers=[peer("bigz", 500)])
    assert out["verdict"] == "isolated"
    assert out["safe_actions"]["pause_claiming"] is True


def test_no_peers_is_unknown_but_local_work_not_blocked_without_foreign_work():
    out = verdict(peers=[])
    assert out["verdict"] == "unknown"
    assert out["safe_actions"]["pause_claiming"] is False
    assert "no_peers" in out["reasons"]


def test_no_peers_but_foreign_live_lease_pauses_and_never_steals():
    out = verdict(peers=[], leases=[lease("j9", "ghost")])
    assert out["verdict"] == "unknown"
    assert out["split_brain_risk"] == "high"
    assert out["leases"]["held_by_unknown"] == ["j9"]
    assert out["safe_actions"]["pause_claiming"] is True
    assert out["safe_actions"]["never_steal_unknown_leases"] is True


def test_self_lease_is_held_not_stolen_and_self_peer_ignored():
    out = verdict(peers=[peer("sentinel", 1), peer("bigz", 5)],
                  leases=[lease("mine", "sentinel")])
    assert out["verdict"] == "connected"
    assert out["leases"]["held_by_self"] == ["mine"]
    assert out["safe_actions"]["hold_live_leases"] is True
    assert "hold_live_leases" in out["recommended_actions"]


# ------------------------------------------------------------------- claims
def test_open_claim_by_lost_peer_raises_risk():
    out = verdict(peers=[peer("bigz", 500)], claims=[claim("bigz", "item-1")])
    assert out["claims"]["open"] == ["item-1"]
    assert out["claims"]["by_unreachable"] == ["item-1"]
    assert out["split_brain_risk"] == "high"


def test_same_item_claimed_by_two_bots_is_conflict_even_when_connected():
    out = verdict(claims=[claim("sentinel", "dup"), claim("bigz", "dup")])
    assert out["claims"]["conflicting"] == ["dup"]
    assert out["split_brain_risk"] == "high"
    assert out["safe_actions"]["pause_claiming"] is True


def test_done_and_released_and_expired_claims_are_not_open():
    out = verdict(claims=[
        claim("bigz", "a", status="claimed"), claim("bigz", "a", age=30, status="done"),
        claim("bigz", "b", status="claimed"), claim("bigz", "b", age=30, status="released"),
        claim("bigz", "c", age=49 * 3600),
    ])
    assert out["claims"]["open"] == []
    assert out["split_brain_risk"] == "none"


def test_latest_claim_per_bot_wins_over_older_release():
    out = verdict(claims=[claim("bigz", "a", age=300, status="released"),
                          claim("bigz", "a", age=30, status="claimed")])
    assert out["claims"]["open"] == ["a"]


def test_zc_iso_timestamps_and_queue_status_shape_via_adapter():
    # remote_queue.status() active rows carry lease_until as ISO-Z; zc claim
    # rows carry ts as ISO-Z. 2023-11-14T22:13:20Z == NOW.
    out = verdict_from_snapshots(
        self_node="sentinel", now=NOW,
        heartbeat={"peer_id": "bigz", "last_peer_ts": NOW - 500,
                   "peer_status": "down"},
        queue_status={"active": [{"job_id": "j1", "node": "bigz",
                                  "worker_id": "w1",
                                  "lease_until": "2023-11-14T22:23:20Z",
                                  "attempt": 1}]},
        claims=[{"ts": "2023-11-14T22:12:20Z", "bot": "bigz",
                 "item": "item-1", "status": "claimed", "note": ""}])
    assert out["verdict"] == "isolated"
    assert out["leases"]["live"] == ["j1"]
    assert out["claims"]["open"] == ["item-1"]
    assert out["split_brain_risk"] == "high"


def test_raw_queue_job_shape_with_nested_lease():
    out = verdict(leases=[{"id": "j2", "state": "leased",
                           "lease": {"lease_id": "l-1", "node": "bigz",
                                     "worker_id": "w", "lease_until_ts": NOW + 600}}])
    assert out["leases"]["live"] == ["j2"]


# ------------------------------------------------------------- hostile input
@pytest.mark.parametrize("bad_ts", [math.nan, math.inf, -math.inf, "soon",
                                    True, None, 10 ** 400, [], {}])
def test_corrupt_peer_timestamp_is_unknown_never_reachable(bad_ts):
    out = verdict(peers=[{"node_id": "bigz", "last_ts": bad_ts}])
    assert out["peers"]["reachable"] == []
    assert out["peers"]["unknown"] == ["bigz"]
    assert out["verdict"] == "unknown"
    json.dumps(out, allow_nan=False)


def test_future_peer_beyond_skew_is_unknown_within_skew_reachable():
    assert verdict(peers=[peer("bigz", -30)])["peers"]["reachable"] == ["bigz"]
    out = verdict(peers=[peer("bigz", -3600)])
    assert out["peers"]["unknown"] == ["bigz"]
    assert "clock_skew" in out["reasons"]


def test_duplicate_peer_uses_oldest_and_corrupt_duplicate_poisons():
    out = verdict(peers=[peer("bigz", 5), peer("bigz", 500)])
    assert out["peers"]["lost"] == ["bigz"]  # fresh copy cannot mask old one
    out = verdict(peers=[peer("bigz", 5), {"node_id": "bigz", "last_ts": math.nan}])
    assert out["peers"]["unknown"] == ["bigz"]


def test_duplicate_lease_for_same_job_on_two_nodes_is_conflict():
    out = verdict(leases=[lease("j1", "bigz"), lease("j1", "sentinel")])
    assert out["leases"]["conflicting"] == ["j1"]
    assert out["split_brain_risk"] == "high"
    assert out["safe_actions"]["pause_claiming"] is True


def test_exact_duplicate_rows_dedupe():
    out = verdict(peers=[peer("bigz", 5), peer("bigz", 5)],
                  leases=[lease("j1", "bigz"), lease("j1", "bigz")],
                  claims=[claim("bigz", "x"), claim("bigz", "x")])
    assert out["verdict"] == "connected"
    assert out["counts"]["peers"] == 1
    assert out["leases"]["live"] == ["j1"]
    assert out["claims"]["open"] == ["x"]


@pytest.mark.parametrize("until", [math.nan, math.inf, "never", True, None])
def test_corrupt_lease_expiry_is_unknown_never_stealable(until):
    row = lease("j1", "bigz")
    row["lease_until_ts"] = until
    out = verdict(leases=[row])
    assert out["leases"]["unknown"] == ["j1"]
    assert out["leases"]["expired"] == []
    assert out["safe_actions"]["never_steal_unknown_leases"] is True
    assert out["safe_actions"]["pause_claiming"] is True


def test_lease_expiring_within_skew_window_is_uncertain_not_expired():
    out = verdict(leases=[lease("j1", "bigz", until_age=30)])  # expired 30s ago
    assert out["leases"]["uncertain"] == ["j1"]
    assert out["leases"]["expired"] == []
    out = verdict(leases=[lease("j1", "bigz", until_age=3600)])
    assert out["leases"]["expired"] == ["j1"]


def test_corrupt_claim_rows_do_not_crash_and_raise_unknown():
    out = verdict(claims=[{"bot": "bigz", "item": "x", "status": "claimed",
                           "ts": math.nan},
                          "garbage", {"bot": 7, "item": "y"}])
    assert out["claims"]["corrupt"] >= 1
    assert out["safe_actions"]["pause_claiming"] is True
    json.dumps(out, allow_nan=False)


def test_future_claim_beyond_skew_is_corrupt_not_open():
    out = verdict(claims=[claim("bigz", "x", age=-3600)])
    assert out["claims"]["open"] == []
    assert out["claims"]["corrupt"] == 1


@pytest.mark.parametrize("kw", [
    {"now": math.nan}, {"now": "now"}, {"now": True},
    {"stale_after": -1}, {"stale_after": 100, "lost_after": 50},
    {"max_skew": math.inf}, {"self_node": ""}, {"self_node": 7},
    {"peers": "bigz"}, {"leases": {"j1": {}}}, {"claims": 42},
])
def test_invalid_top_level_inputs_fail_closed(kw):
    out = verdict(**kw)
    assert out["verdict"] == "unknown"
    assert out["safe_actions"]["pause_claiming"] is True
    assert out["safe_actions"]["may_claim_new_work"] is False
    assert out["safe_actions"]["may_takeover"] is False
    json.dumps(out, allow_nan=False)


def test_dual_takeover_claim_is_high_risk():
    out = verdict(peers=[peer("bigz", 5, takeover_priority="primary",
                              takeover_enabled=True)],
                  self_takeover_priority="primary", self_takeover_enabled=True)
    assert out["split_brain_risk"] == "high"
    assert "dual_takeover" in out["reasons"]
    assert out["safe_actions"]["may_takeover"] is False


def test_inputs_are_not_mutated_and_output_is_sorted():
    peers = [peer("zeta", 5), peer("alpha", 500)]
    leases = [lease("j2", "zeta"), lease("j1", "alpha")]
    claims = [claim("zeta", "b"), claim("alpha", "a")]
    snapshot = copy.deepcopy((peers, leases, claims))
    out = verdict(peers=peers, leases=leases, claims=claims)
    assert (peers, leases, claims) == snapshot
    assert out["peers"]["reachable"] == ["zeta"]
    assert out["leases"]["live"] == ["j1", "j2"]
    assert out["claims"]["open"] == ["a", "b"]


def test_oversized_inputs_fail_closed_not_truncated_silently():
    out = verdict(peers=[peer(f"n{i}", 5) for i in range(10001)])
    assert out["verdict"] == "unknown"
    assert "input_too_large" in out["reasons"]
    assert out["safe_actions"]["pause_claiming"] is True


def test_custom_thresholds():
    out = verdict(peers=[peer("bigz", 20)], stale_after=10, lost_after=15)
    assert out["peers"]["lost"] == ["bigz"]


def test_primary_plus_enabled_is_intended_config_not_dual_takeover():
    # heartbeat arbitrates only both-primary or both-enabled.
    out = verdict(peers=[peer("bigz", 5, takeover_enabled=True)],
                  self_takeover_priority="primary")
    assert out["split_brain_risk"] == "none"
    out = verdict(peers=[peer("bigz", 5, status={"takeover_priority": "primary"})],
                  self_takeover_priority="primary")
    assert out["split_brain_risk"] == "high"


def test_corrupt_lease_expiry_not_masked_by_valid_nested_copy():
    out = verdict(leases=[{"job_id": "j1", "node": "bigz",
                           "lease_until": "garbage",
                           "lease": {"node": "bigz",
                                     "lease_until_ts": NOW + 600}}])
    assert out["leases"]["unknown"] == ["j1"]


def test_lease_without_owner_is_unknown_and_pauses():
    out = verdict(leases=[{"job_id": "j1", "lease_until_ts": NOW + 600}])
    assert out["leases"]["held_by_unknown"] == ["j1"]
    assert out["safe_actions"]["pause_claiming"] is True


def test_stale_plus_lost_without_reachable_is_partitioned_and_pauses():
    out = verdict(peers=[peer("a", 60), peer("b", 500)])
    assert out["verdict"] == "partitioned"
    assert out["safe_actions"]["pause_claiming"] is True


def test_other_bot_release_does_not_close_my_claim():
    out = verdict(claims=[claim("sentinel", "x", age=300),
                          claim("bigz", "x", age=200),
                          claim("bigz", "x", age=100, status="released")])
    assert out["claims"]["open"] == ["x"]
    assert out["claims"]["conflicting"] == []
