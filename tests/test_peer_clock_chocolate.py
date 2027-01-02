import copy
import json
import math

import pytest

from megacook.peer_clock import (
    PeerClockError,
    format_peer_clock_report,
    may_claim,
    peer_clock_report,
)

NOW = 1_700_000_000.0


def hb(peer, offset, observed=NOW):
    return {"node_id": peer, "ts": observed + offset, "observed_at": observed}


def peer(report, peer_id):
    return next(p for p in report["peers"] if p["peer_id"] == peer_id)


def test_safe_peer_composes_heartbeat_lease_and_checkpoint():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("bigz", 2.0), hb("bigz", 3.0, NOW - 15)],
        leases=[{"node": "bigz", "peer_now_ts": NOW + 2.5, "observed_at": NOW,
                 "acquired_ts": NOW - 30, "lease_until_ts": NOW + 90}],
        checkpoints=[{"owner": {"instance": "bigz"}, "updated_at": NOW + 2.0,
                      "observed_at": NOW}],
    )
    p = peer(report, "bigz")
    assert p["verdict"] == "safe"
    assert p["offset_seconds"] == pytest.approx(2.5)
    assert p["sources"] == {"heartbeat": 2, "lease": 1, "checkpoint": 1}
    assert p["confidence"] == "high"
    assert p["may_claim"] is True and p["may_steal"] is True
    assert p["active_leases"] == 1
    assert p["min_lease_remaining_seconds"] == pytest.approx(90)
    assert report["correction_order"] == []
    json.dumps(report)  # strict-JSON serialisable, no NaN


def test_ahead_peer_must_not_steal_or_claim():
    report = peer_clock_report(now=NOW, heartbeats=[hb("fast", 300.0)])
    p = peer(report, "fast")
    assert p["verdict"] == "skewed_ahead"
    assert p["may_claim"] is False and p["may_steal"] is False
    assert any("steal" in r or "expired early" in r for r in p["reasons"])
    (step,) = report["correction_order"]
    assert step["peer_id"] == "fast"
    assert step["action"] == "step_clock_back"
    assert step["adjust_by_seconds"] == pytest.approx(-300.0)


def test_behind_peer_overruns_its_lease():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("slow", -200.0)],
        leases=[{"lease": {"node": "slow", "acquired_ts": NOW - 100,
                           "lease_until_ts": NOW + 20}}],
    )
    p = peer(report, "slow")
    assert p["verdict"] == "skewed_behind"
    assert p["may_claim"] is False and p["may_steal"] is False
    assert p["leases_at_risk"] == 1  # thinks it has 220s, server gives 20s
    (step,) = report["correction_order"]
    assert step["action"] == "step_clock_forward"
    assert step["adjust_by_seconds"] == pytest.approx(200.0)


def test_single_peer_needs_no_reference_peer():
    report = peer_clock_report(now=NOW, heartbeats=[hb("only", 1.0)])
    assert report["summary"]["peers"] == 1
    assert peer(report, "only")["verdict"] == "safe"
    assert report["summary"]["observer_may_be_skewed"] is False


def test_median_resists_one_wild_sample_and_many_checkpoints():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("bigz", 2.0), hb("bigz", 2.0, NOW - 15),
                    hb("bigz", 900.0, NOW - 30)],
        checkpoints=[{"peer_id": "bigz", "updated_at": NOW + 2.0,
                      "observed_at": NOW}] * 20,
    )
    p = peer(report, "bigz")
    assert p["offset_seconds"] == pytest.approx(2.0)
    assert p["verdict"] == "safe"


def test_inconsistent_sources_are_unsafe_even_if_median_small():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("bigz", 120.0)],
        checkpoints=[{"peer_id": "bigz", "updated_at": NOW - 120.0,
                      "observed_at": NOW}],
    )
    p = peer(report, "bigz")
    assert p["verdict"] == "inconsistent"
    assert p["may_claim"] is False and p["may_steal"] is False
    assert report["correction_order"][0]["action"] == "investigate_sources"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "soon",
                                 None, 10 ** 400, -5.0])
def test_hostile_timestamps_never_crash_or_read_safe(bad):
    report = peer_clock_report(
        now=NOW,
        heartbeats=[{"node_id": "bigz", "ts": bad, "observed_at": NOW},
                    "not-a-dict", {"ts": NOW}, {"node_id": 7, "ts": NOW}],
        checkpoints=[{"peer_id": "bigz", "updated_at": bad, "observed_at": NOW}],
    )
    p = peer(report, "bigz")
    assert p["verdict"] == "unknown"
    assert p["offset_seconds"] is None
    assert p["may_claim"] is False and p["may_steal"] is False
    assert report["summary"]["invalid_samples"] >= 2
    json.dumps(report, allow_nan=False)


def test_absurd_future_stamp_is_corrupt_not_a_huge_offset():
    report = peer_clock_report(now=NOW, heartbeats=[hb("bigz", 10 * 365 * 86400.0)])
    p = peer(report, "bigz")
    assert p["verdict"] == "unknown"
    assert p["offset_seconds"] is None


def test_stale_observation_does_not_fake_a_behind_peer():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("bigz", 0.0, observed=NOW - 7200)],
    )
    p = peer(report, "bigz")
    assert p["verdict"] == "unknown"
    assert report["summary"]["stale_samples"] == 1


def test_lease_only_peer_is_unknown_and_must_not_claim():
    report = peer_clock_report(
        now=NOW,
        leases=[{"node": "ghost", "acquired_ts": NOW - 10,
                 "lease_until_ts": NOW + 110}],
    )
    p = peer(report, "ghost")
    assert p["verdict"] == "unknown"
    assert p["active_leases"] == 1
    assert may_claim(report, "ghost") is False
    assert may_claim(report, "never-seen") is False
    assert report["correction_order"][0]["action"] == "reobserve"


def test_correction_order_ahead_first_then_largest():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("behind-big", -500.0), hb("ahead-small", 60.0),
                    hb("ahead-big", 400.0), hb("fine", 1.0)],
    )
    assert [s["peer_id"] for s in report["correction_order"]] == [
        "ahead-big", "ahead-small", "behind-big"]
    assert [s["rank"] for s in report["correction_order"]] == [1, 2, 3]


def test_all_peers_shifted_together_hints_observer_skew():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[hb("a", 300.0), hb("b", 305.0), hb("c", 295.0)],
    )
    assert report["summary"]["observer_may_be_skewed"] is True


def test_offset_within_tolerance_but_eating_lease_margin_is_unsafe():
    # 20s skew on a 60s lease: inside a loose 60s tolerance, still unsafe.
    report = peer_clock_report(
        now=NOW, heartbeats=[hb("bigz", 20.0)],
        tolerance_seconds=60.0, lease_seconds=60.0)
    p = peer(report, "bigz")
    assert p["verdict"] == "skewed_ahead"
    assert p["may_claim"] is False


def test_inputs_are_not_mutated_and_report_is_observational():
    heartbeats = [hb("bigz", 300.0)]
    leases = [{"node": "bigz", "lease_until_ts": NOW + 10}]
    before = copy.deepcopy((heartbeats, leases))
    report = peer_clock_report(now=NOW, heartbeats=heartbeats, leases=leases)
    assert (heartbeats, leases) == before
    assert report["observes_only"] is True
    text = format_peer_clock_report(report)
    assert "bigz" in text and "skewed_ahead" in text


@pytest.mark.parametrize("kwargs", [
    {"now": math.nan}, {"now": "now"}, {"now": NOW, "tolerance_seconds": -1},
    {"now": NOW, "lease_seconds": 0}, {"now": NOW, "max_sample_age_seconds": math.inf},
])
def test_invalid_parameters_fail_closed(kwargs):
    with pytest.raises(PeerClockError):
        peer_clock_report(**kwargs)


def test_explicit_nan_observed_at_is_invalid_not_defaulted_to_now():
    report = peer_clock_report(
        now=NOW,
        heartbeats=[{"node_id": "bigz", "ts": NOW, "observed_at": math.nan}])
    assert peer(report, "bigz")["verdict"] == "unknown"


def test_offset_exactly_at_limit_is_safe_just_over_is_not():
    at = peer_clock_report(now=NOW, heartbeats=[hb("a", 10.0)])
    over = peer_clock_report(now=NOW, heartbeats=[hb("a", 10.1)])
    assert peer(at, "a")["verdict"] == "safe"
    assert peer(over, "a")["verdict"] == "skewed_ahead"


def test_empty_report_is_safe_and_formats():
    report = peer_clock_report(now=NOW)
    assert report["peers"] == [] and report["correction_order"] == []
    assert "0/0 safe" in format_peer_clock_report(report)
    assert may_claim(report, "anyone") is False
