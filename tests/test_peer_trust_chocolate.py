"""Offline peer trust flow: liveness + verified claims + route config.

Trust is never self-asserted: config caps the level, heartbeat liveness
gates it, verified zc claims earn it, and a secgate pass is required for
decision-class work. Anything corrupt fails closed to ``untrusted``.
"""
import math

import pytest

from megacook.peer_trust import (
    LEVELS,
    assess_peer,
    assess_peers,
    eligible_peers,
    may_take,
    trust_report,
)

NOW = 1_700_000_000.0


def cfg(max_level="trusted", allowed=None):
    entry = {"max_level": max_level}
    if allowed is not None:
        entry["allowed_classes"] = allowed
    return {
        "heartbeat": {"interval_seconds": 15, "miss_threshold": 3,
                      "down_threshold": 6, "max_skew_seconds": 60},
        "peer_trust": {"peers": {"bigz": entry, "sentinel": dict(entry)}},
    }


def peer(**over):
    rec = {
        "peer_id": "bigz",
        "last_ts": NOW - 5,
        "heartbeat_verified": True,
        "claims": [{"bot": "bigz", "item": "job-1", "status": "done",
                    "ts": NOW - 3600, "verified": True}],
        "secgate": {"verdict": "pass"},
    }
    rec.update(over)
    return rec


# --- happy paths / level ladder -------------------------------------------

def test_fully_evidenced_peer_is_trusted_and_may_take_decision_work():
    a = assess_peer(peer(), cfg(), NOW)
    assert a["level"] == "trusted"
    assert a["liveness"] == "healthy"
    for task in ("chat", "code", "security", "approval", "review_gate"):
        assert may_take(a, task), task
    assert may_take(a, "code", sensitivity="private")


def test_levels_are_ordered_and_work_widens_monotonically():
    assert LEVELS == ("untrusted", "observed", "working", "trusted")
    seen = []
    for rec in (peer(last_ts=None),
                peer(heartbeat_verified=False, claims=[], secgate=None),
                peer(secgate=None),
                peer()):
        a = assess_peer(rec, cfg(), NOW)
        seen.append(set(a["allowed_work"]))
    assert [len(s) for s in seen] == sorted(len(s) for s in seen)
    assert seen[0] == set()
    assert all(x <= y for x, y in zip(seen, seen[1:]))


def test_observed_peer_gets_only_low_risk_public_work():
    a = assess_peer(peer(heartbeat_verified=False, claims=[], secgate=None),
                    cfg(), NOW)
    assert a["level"] == "observed"
    assert may_take(a, "chat") and may_take(a, "summarising")
    assert not may_take(a, "code")
    assert not may_take(a, "chat", sensitivity="private")


def test_working_peer_needs_verified_heartbeat_and_verified_claim():
    assert assess_peer(peer(secgate=None), cfg(), NOW)["level"] == "working"
    # Unsigned claim earns nothing beyond observed.
    unsigned = peer(claims=[{"bot": "bigz", "item": "j", "status": "done",
                             "ts": NOW - 10, "verified": False}], secgate=None)
    assert assess_peer(unsigned, cfg(), NOW)["level"] == "observed"
    # Verified claim but unverified heartbeat: timestamp is self-asserted.
    assert assess_peer(peer(heartbeat_verified=False, secgate=None),
                       cfg(), NOW)["level"] == "observed"
    # A merely-claimed (not done) verified claim reaches working, not trusted.
    claimed = peer(claims=[{"bot": "bigz", "item": "j", "status": "claimed",
                            "ts": NOW - 10, "verified": True}])
    assert assess_peer(claimed, cfg(), NOW)["level"] == "working"


def test_trusted_requires_secgate_pass():
    assert assess_peer(peer(secgate={"verdict": "warn"}), cfg(), NOW)["level"] == "working"
    assert assess_peer(peer(secgate=None), cfg(), NOW)["level"] == "working"
    blocked = assess_peer(peer(secgate={"verdict": "block"}), cfg(), NOW)
    assert blocked["level"] == "untrusted" and blocked["allowed_work"] == []


def test_config_caps_level_and_allowed_classes():
    assert assess_peer(peer(), cfg(max_level="observed"), NOW)["level"] == "observed"
    a = assess_peer(peer(), cfg(allowed=["code", "chat"]), NOW)
    assert a["level"] == "trusted"
    assert a["allowed_work"] == ["chat", "code"]
    assert not may_take(a, "security")


# --- stale / unknown / unconfigured get nothing ----------------------------

@pytest.mark.parametrize("over", [
    {"last_ts": None},                       # never seen
    {"last_ts": NOW - 10_000},               # down / stale
    {"peer_id": "stranger"},                 # not in route config
])
def test_stale_unknown_unconfigured_get_nothing(over):
    a = assess_peer(peer(**over), cfg(), NOW)
    assert a["level"] == "untrusted"
    assert a["allowed_work"] == []
    assert not may_take(a, "chat")


def test_degraded_peer_capped_at_observed():
    # age 50s: past miss (3*15) but before down (6*15)
    a = assess_peer(peer(last_ts=NOW - 50), cfg(), NOW)
    assert a["liveness"] == "degraded"
    assert a["level"] == "observed"


def test_self_assertion_cannot_elevate_unconfigured_peer():
    a = assess_peer(peer(peer_id="mallory"), cfg(), NOW)
    assert a["level"] == "untrusted"
    assert "not_in_route_config" in a["reasons"]


# --- clock skew -------------------------------------------------------------

def test_future_timestamp_beyond_skew_is_untrusted_not_healthy():
    a = assess_peer(peer(last_ts=NOW + 3600), cfg(), NOW)
    assert a["level"] == "untrusted"
    assert "clock_skew" in a["reasons"]


def test_small_future_skew_within_allowance_still_healthy():
    assert assess_peer(peer(last_ts=NOW + 30), cfg(), NOW)["level"] == "trusted"


def test_future_claim_beyond_skew_does_not_count():
    rec = peer(claims=[{"bot": "bigz", "item": "j", "status": "done",
                        "ts": NOW + 3600, "verified": True}], secgate=None)
    assert assess_peer(rec, cfg(), NOW)["level"] == "observed"


def test_old_claim_outside_window_does_not_count():
    rec = peer(claims=[{"bot": "bigz", "item": "j", "status": "done",
                        "ts": NOW - 49 * 3600, "verified": True}], secgate=None)
    assert assess_peer(rec, cfg(), NOW)["level"] == "observed"


@pytest.mark.parametrize("now", [None, "now", float("nan"), float("inf"), True, -5])
def test_corrupt_clock_fails_closed(now):
    assert assess_peer(peer(), cfg(), now)["level"] == "untrusted"


# --- corrupt records fail closed -------------------------------------------

@pytest.mark.parametrize("rec", [
    None, "bigz", 42, [], {},
    {"peer_id": ""}, {"peer_id": 7}, {"peer_id": "big z"},
    {"peer_id": "bigz", "last_ts": "recent"},
    {"peer_id": "bigz", "last_ts": float("nan")},
    {"peer_id": "bigz", "last_ts": float("inf")},
    {"peer_id": "bigz", "last_ts": True},
    {"peer_id": "bigz", "last_ts": -1},
    {"peer_id": "bigz", "last_ts": 10 ** 400},
    {"peer_id": "bigz", "last_ts": NOW, "claims": "lots"},
    {"peer_id": "bigz", "last_ts": NOW, "claims": [{"item": 1}]},
    {"peer_id": "bigz", "last_ts": NOW,
     "claims": [{"bot": "sentinel", "item": "j", "status": "done",
                 "ts": NOW, "verified": True}]},          # someone else's claim
    {"peer_id": "bigz", "last_ts": NOW,
     "claims": [{"bot": "bigz", "item": "j", "status": "done",
                 "ts": float("nan"), "verified": True}]},
    {"peer_id": "bigz", "last_ts": NOW, "secgate": {"verdict": "maybe"}},
    {"peer_id": "bigz", "last_ts": NOW, "secgate": "pass"},
])
def test_corrupt_peer_record_is_untrusted(rec):
    a = assess_peer(rec, cfg(), NOW)
    assert a["level"] == "untrusted"
    assert a["allowed_work"] == []


@pytest.mark.parametrize("bad_cfg", [
    None, "cfg", {},
    {"peer_trust": {"peers": {"bigz": {"max_level": "superuser"}}}},
    {"peer_trust": {"peers": {"bigz": {"max_level": "trusted",
                                       "allowed_classes": "code"}}}},
    {"peer_trust": {"peers": {"bigz": {"max_level": "trusted",
                                       "allowed_classes": ["teleport"]}}}},
    {"peer_trust": {"peers": {"bigz": "trusted"}}},
    {"heartbeat": {"interval_seconds": 0},
     "peer_trust": {"peers": {"bigz": {"max_level": "trusted"}}}},
    {"heartbeat": {"interval_seconds": float("nan")},
     "peer_trust": {"peers": {"bigz": {"max_level": "trusted"}}}},
])
def test_corrupt_or_missing_config_fails_closed(bad_cfg):
    assert assess_peer(peer(), bad_cfg, NOW)["level"] == "untrusted"


def test_duplicate_peer_records_are_ambiguous_and_untrusted():
    out = assess_peers([peer(), peer(peer_id="sentinel",
                                     claims=[{"bot": "sentinel", "item": "j",
                                              "status": "done", "ts": NOW - 5,
                                              "verified": True}]),
                        peer()], cfg(), NOW)
    by_id = {a["peer_id"]: a for a in out}
    assert by_id["bigz"]["level"] == "untrusted"
    assert "duplicate_peer" in by_id["bigz"]["reasons"]
    assert by_id["sentinel"]["level"] == "trusted"
    assert len(out) == 2  # duplicates collapse to one verdict


def test_assess_peers_rejects_non_list_and_caps_size():
    assert assess_peers(None, cfg(), NOW) == []
    assert assess_peers("bigz", cfg(), NOW) == []
    many = [peer(peer_id=f"p{i}") for i in range(300)]
    assert len(assess_peers(many, cfg(), NOW)) <= 256


# --- may_take / eligibility / report ---------------------------------------

@pytest.mark.parametrize("task,sens", [
    ("teleport", "public"), ("", "public"), (None, "public"),
    ("code", "secret"), ("code", None), ("code", ""),
])
def test_may_take_rejects_unknown_task_or_sensitivity(task, sens):
    a = assess_peer(peer(), cfg(), NOW)
    assert not may_take(a, task, sensitivity=sens)
    assert not may_take(None, "chat")
    assert not may_take({"level": "trusted"}, "chat")  # forged bare verdict


def test_eligible_peers_assigns_nothing_just_lists():
    recs = [peer(),
            peer(peer_id="sentinel", last_ts=NOW - 9999,
                 claims=[{"bot": "sentinel", "item": "j", "status": "done",
                          "ts": NOW - 5, "verified": True}])]
    assert eligible_peers(recs, cfg(), NOW, "security") == ["bigz"]
    assert eligible_peers(recs, cfg(), NOW, "chat") == ["bigz"]
    assert eligible_peers(recs, cfg(), NOW, "teleport") == []


def test_report_counts_and_never_echoes_secrets():
    rec = peer(token="sk-SECRETVALUE", mac="deadbeef", secret="hunter2")
    rep = trust_report([rec, peer(peer_id="mallory")], cfg(), NOW)
    assert rep["counts"]["trusted"] == 1
    assert rep["counts"]["untrusted"] == 1
    blob = repr(rep)
    for secret in ("sk-SECRETVALUE", "deadbeef", "hunter2"):
        assert secret not in blob
    assert math.isfinite(rep["generated_at"])
