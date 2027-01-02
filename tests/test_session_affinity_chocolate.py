import copy
import math

import pytest

from megacook.session_affinity import plan_session_affinity

NOW = 1_000.0
MODEL = "free/model-a"


def peer(pid, *, age=0, capacity=10, load=1, models=(MODEL,), warm=None):
    return {"peer_id": pid, "last_heartbeat_ts": None if age is None else NOW - age,
            "capacity": capacity, "load": load, "models": list(models),
            "shared_warm_cache_entries_by_model": warm or {}}


def sess(sid, pid="p1", **kw):
    return {"session_id": sid, "peer_id": pid, "model": MODEL, **kw}


def plan(sessions, peers, **kw):
    return plan_session_affinity(sessions, peers, now=NOW, **kw)


def by_id(result):
    return {d["session_id"]: d for d in result["decisions"]}


def test_sticks_to_warm_healthy_peer():
    r = plan([sess("s1")], [peer("p1", warm={MODEL: 7}), peer("p2", warm={MODEL: 99})])
    d = by_id(r)["s1"]
    assert (d["action"], d["to_peer"], d["reason"], d["warm_cache_entries"]) == \
        ("stay", "p1", "stick_warm", 7)
    assert r["executes_nothing"] is True
    assert r["summary"] == {"total": 1, "by_action": {"stay": 1},
                            "by_reason": {"stick_warm": 1},
                            "private_pinned": 0, "peers": 2}


def test_cold_healthy_still_sticks_no_thrash():
    r = plan([sess("s1")], [peer("p1"), peer("p2", warm={MODEL: 50})])
    assert by_id(r)["s1"]["reason"] == "stick_healthy"


def test_down_peer_moves_to_warmest_healthy_target():
    # interval 30, down at >=120s old.
    r = plan([sess("s1")], [peer("p1", age=200, warm={MODEL: 9}),
                            peer("p2", warm={MODEL: 3}),
                            peer("p3", warm={MODEL: 8})])
    d = by_id(r)["s1"]
    assert (d["action"], d["to_peer"], d["reason"], d["warm_cache_entries"]) == \
        ("move", "p3", "peer_down", 8)


def test_degraded_warm_sticks_but_cold_rebalances():
    # degraded at >=60s, down at >=120s.
    peers = [peer("p1", age=90, warm={MODEL: 4}), peer("p2")]
    warm = plan([sess("s1")], peers)
    assert by_id(warm)["s1"]["reason"] == "stick_degraded_warm"
    cold = plan([sess("s1", cache_opt_out=True)], peers)
    d = by_id(cold)["s1"]
    assert (d["action"], d["reason"]) == ("move", "peer_degraded_cold")


def test_overloaded_peer_sheds_only_excess_coldest_first():
    sessions = [sess("s-warm"), sess("s-cold"), sess("s-mid")]
    # p1 load 9/10 = overload threshold; shedding 1 suffices. Warmth is
    # peer-level, so make s-cold opt out and rely on id order for the rest:
    sessions[1]["cache_opt_out"] = True
    r = plan(sessions, [peer("p1", load=9, warm={MODEL: 5}), peer("p2", load=0)])
    d = by_id(r)
    assert d["s-cold"]["action"] == "move"
    assert d["s-warm"]["reason"] == "stick_overload_shed_enough"
    assert d["s-mid"]["reason"] == "stick_overload_shed_enough"
    assert r["summary"]["by_action"] == {"move": 1, "stay": 2}


def test_private_never_moved_or_shared_even_when_peer_down():
    for kw in ({"private": True}, {"trust": "private"}, {"trust": "secret"}):
        r = plan([sess("s1", **kw)],
                 [peer("p1", age=999, load=10, warm={MODEL: 9}), peer("p2")])
        d = by_id(r)["s1"]
        assert (d["action"], d["to_peer"], d["reason"]) == \
            ("hold", "p1", "private_pinned")
        assert d["warm_cache_entries"] == 0  # warmth never counted/shared
        assert r["summary"]["private_pinned"] == 1


def test_no_eligible_peer_holds_instead_of_moving_to_stale_or_full():
    r = plan([sess("s1")], [peer("p1", age=200), peer("p2", age=200),
                            peer("p3", load=10), peer("p4", models=("free/other",))])
    d = by_id(r)["s1"]
    assert (d["action"], d["to_peer"], d["reason"], d["blocked_reason"]) == \
        ("hold", "p1", "no_eligible_peer", "peer_down")


def test_unassigned_and_unknown_peer_are_assigned():
    r = plan([sess("s1", None), sess("s2", "ghost")],
             [peer("p1", load=0), peer("p2", load=0, warm={MODEL: 2})])
    d = by_id(r)
    assert (d["s1"]["action"], d["s1"]["to_peer"]) == ("assign", "p2")
    assert (d["s2"]["action"], d["s2"]["reason"]) == ("move", "peer_unknown")


def test_planned_moves_never_overfill_target_capacity():
    sessions = [sess(f"s{i}") for i in range(3)]
    # p2 capacity 2, load 1: exactly one planned move fits.
    r = plan(sessions, [peer("p1", age=200, load=3),
                        peer("p2", capacity=2, load=1)])
    assert r["summary"]["by_action"] == {"move": 1, "hold": 2}


def test_model_unavailable_and_routing_disallowed():
    r = plan([sess("s1")], [peer("p1", models=("free/other",)), peer("p2")])
    assert by_id(r)["s1"]["reason"] == "model_unavailable"
    cfg = {"providers": {"free": {"allowed_classes": ["code"]}}}
    r = plan([sess("s1")], [peer("p1"), peer("p2")], cfg=cfg, task="chat")
    d = by_id(r)["s1"]
    assert (d["action"], d["blocked_reason"]) == ("hold", "routing_disallowed")
    r = plan([sess("s1")], [peer("p1")], cfg=cfg, task="code")
    assert by_id(r)["s1"]["action"] == "stay"


def test_future_heartbeat_and_missing_heartbeat_fail_closed():
    future = peer("p1"); future["last_heartbeat_ts"] = NOW + 10_000
    r = plan([sess("s1")], [future, peer("p2")])
    assert by_id(r)["s1"]["reason"] == "peer_down"
    r = plan([sess("s1")], [peer("p1", age=None), peer("p2")])
    assert by_id(r)["s1"]["reason"] == "peer_unknown"


def test_content_fields_are_never_echoed_and_inputs_not_mutated():
    sessions = [sess("s1", messages=[{"content": "SECRET PROMPT"}])]
    peers = [peer("p1", age=200), peer("p2")]
    before = copy.deepcopy((sessions, peers))
    r = plan(sessions, peers)
    assert "SECRET PROMPT" not in repr(r)
    assert (sessions, peers) == before


def test_deterministic_regardless_of_input_order():
    sessions = [sess("s2"), sess("s1")]
    peers = [peer("p2", load=0), peer("p1", age=200, load=2), peer("p3", load=0)]
    a = plan(sessions, peers)
    b = plan(list(reversed(sessions)), list(reversed(peers)))
    assert a == b
    assert [d["session_id"] for d in a["decisions"]] == ["s1", "s2"]


@pytest.mark.parametrize("sessions,peers,kw", [
    ([sess("s1"), sess("s1")], [peer("p1")], {}),                      # dup session
    ([sess("s1")], [peer("p1"), peer("p1")], {}),                      # dup peer
    ([sess("")], [peer("p1")], {}),                                    # empty id
    ([sess("s1", private="yes")], [peer("p1")], {}),                   # non-bool
    ([sess("s1")], [peer("p1", load=True)], {}),                       # bool count
    ([sess("s1")], [peer("p1", load=-1)], {}),                         # negative
    ([sess("s1")], [peer("p1", capacity=0)], {}),                      # zero capacity
    ([sess("s1")], [peer("p1", warm={MODEL: math.nan})], {}),          # NaN count
    ([sess("s1")], [peer("p1")], {"overload_fraction": 1.5}),
    ([sess("s1")], [peer("p1")], {"overload_fraction": math.inf}),
    ([sess("s1")], [peer("p1")], {"miss_threshold": 5, "down_threshold": 2}),
    ("nope", [peer("p1")], {}),
    ([sess("s1")], "nope", {}),
])
def test_invalid_inputs_raise(sessions, peers, kw):
    with pytest.raises(ValueError):
        plan(sessions, peers, **kw)


def test_empty_plan():
    r = plan([], [])
    assert r["decisions"] == [] and r["summary"]["total"] == 0
