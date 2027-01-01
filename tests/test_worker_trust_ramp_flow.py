"""Worker trust ramp: unknown peers start at zero and earn job classes."""
import json
import math

import pytest

from megacook.worker_trust_ramp_flow import (
    JOB_CLASSES,
    LEVELS,
    TOP_LEVEL,
    PeerTrust,
    TrustRampError,
    admission,
    allows,
    benchmark_gate,
    benchmark_score,
    capability_probe_plan,
    concurrency_cap,
    explain,
    from_dict,
    new_peer,
    record_benchmark,
    record_outcome,
    to_dict,
)


def earn(state, job_class, count, quality=0.99):
    for _ in range(count):
        state = record_outcome(state, job_class, success=True, quality=quality)
    return state


def to_level(level):
    """Drive a fresh peer up the ramp the honest way."""
    state = new_peer("peer-1")
    plan = [
        # (eval score, eval samples, qualifying class, successes)
        (0.90, 8, "probe", 3),
        (0.90, 12, "public_low", 5),
        (0.95, 16, "public", 10),
        (0.99, 24, "standard", 20),
    ]
    for score, samples, job_class, count in plan[:level]:
        state = record_benchmark(state, score, samples)
        state = earn(state, job_class, count)
    assert state.level == level
    return state


# --- unknown peer starts at zero -------------------------------------------

def test_unknown_peer_starts_at_zero_probe_only():
    state = new_peer("new-rig")
    assert state.level == 0
    assert allows(state, "probe")
    for job_class in JOB_CLASSES[1:]:
        assert not allows(state, job_class), job_class
    assert concurrency_cap(state) == 1
    assert not explain(state)["private_allowed"]


def test_none_state_is_unknown_peer_not_trusted():
    assert allows(None, "probe")
    assert not allows(None, "public_low")
    assert not allows(None, "private")
    assert admission(None, "private").level == 0
    assert not admission(None, "private").allowed


def test_bad_peer_ids_rejected():
    for bad in ("", "a/b", "..", "a..b", "-lead", "x" * 65, None, 7, "sp ace"):
        with pytest.raises(TrustRampError):
            new_peer(bad)


# --- graduated classes and caps ---------------------------------------------

def test_levels_graduate_classes_and_caps_monotonically():
    caps = [spec.concurrency_cap for spec in LEVELS]
    assert caps == sorted(caps) and caps[0] == 1 and caps[-1] > caps[0]
    seen = set()
    for spec in LEVELS:
        assert seen <= set(spec.job_classes)  # never loses a class going up
        seen = set(spec.job_classes)
    assert seen == set(JOB_CLASSES)


def test_private_only_at_top_level():
    for level in range(TOP_LEVEL):
        state = to_level(level)
        assert not allows(state, "private"), level
        assert not explain(state)["private_allowed"]
    top = to_level(TOP_LEVEL)
    assert allows(top, "private")
    assert explain(top)["private_allowed"]


def test_concurrency_cap_enforced_by_in_flight():
    state = to_level(2)
    cap = concurrency_cap(state)
    assert allows(state, "public", in_flight=cap - 1)
    assert not allows(state, "public", in_flight=cap)
    assert admission(state, "public", in_flight=cap).reason == "at_concurrency_cap"
    assert admission(state, "public", in_flight=0).remaining == cap


@pytest.mark.parametrize("in_flight", [-1, True, 1.5, "0", None, float("nan")])
def test_invalid_in_flight_fails_closed(in_flight):
    assert not allows(to_level(TOP_LEVEL), "private", in_flight=in_flight)


@pytest.mark.parametrize("job_class", ["", "PRIVATE", "secret", None, 3])
def test_unknown_job_class_fails_closed(job_class):
    assert not allows(to_level(TOP_LEVEL), job_class)


def test_unhealthy_peer_gets_no_real_work():
    top = to_level(TOP_LEVEL)
    assert allows(top, "private", health="healthy")
    for health in ("degraded", "down", "unknown", "bogus", None.__class__):
        assert not allows(top, "private", health=health), health
    # A degraded peer may still be probed; a down/unknown one may not.
    assert allows(top, "probe", health="degraded")
    assert not allows(top, "probe", health="down")
    assert not allows(top, "probe", health="unknown")


# --- capability probe plan ---------------------------------------------------

def test_probe_plan_for_unknown_peer_is_synthetic_and_gated():
    plan = capability_probe_plan(new_peer("peer-1"))
    assert plan.level == 0
    assert plan.allowed_job_classes == ("probe",)
    assert plan.max_concurrency == 1
    names = [step.name for step in plan.steps]
    assert names[0] == "identity_and_heartbeat"
    assert "capability_inventory" in names
    assert "benchmark_eval" in names
    for step in plan.steps:
        assert step.job_class == "probe"
        assert step.synthetic_only and not step.contains_private_data
    bench = next(s for s in plan.steps if s.name == "benchmark_eval")
    assert bench.min_samples >= 8 and 0 < bench.min_score <= 1


def test_probe_plan_never_uses_private_jobs_even_at_top():
    plan = capability_probe_plan(to_level(TOP_LEVEL))
    assert all(step.job_class != "private" for step in plan.steps)
    assert all(not step.contains_private_data for step in plan.steps)
    # Top level still gets a periodic revalidation benchmark.
    assert any(step.name == "benchmark_eval" for step in plan.steps)


def test_probe_plan_for_none_is_level_zero():
    assert capability_probe_plan(None).level == 0


# --- benchmark / eval gate ---------------------------------------------------

def test_benchmark_score_from_eval_counts():
    assert benchmark_score(9, 10) == pytest.approx(0.9)
    for passed, total in [(11, 10), (-1, 10), (1, 0), (True, 10), (1.5, 10)]:
        with pytest.raises(TrustRampError):
            benchmark_score(passed, total)


def test_no_promotion_without_benchmark():
    state = earn(new_peer("peer-1"), "probe", 10)
    assert state.level == 0
    gate = benchmark_gate(state)
    assert not gate.passed and gate.reasons


def test_no_promotion_on_thin_or_weak_benchmark():
    thin = earn(record_benchmark(new_peer("p"), 1.0, 2), "probe", 5)
    assert thin.level == 0
    weak = earn(record_benchmark(new_peer("p"), 0.5, 50), "probe", 5)
    assert weak.level == 0


def test_latest_benchmark_wins_not_best():
    state = record_benchmark(new_peer("p"), 1.0, 50)
    state = record_benchmark(state, 0.4, 50)
    assert not benchmark_gate(state).passed
    assert earn(state, "probe", 5).level == 0


@pytest.mark.parametrize("score,samples", [
    (-0.1, 10), (1.1, 10), (float("nan"), 10), (float("inf"), 10),
    (True, 10), ("0.9", 10), (0.9, 0), (0.9, -1), (0.9, True),
    (0.9, 10.0), (0.9, 10 ** 9),
])
def test_invalid_benchmark_rejected(score, samples):
    with pytest.raises(TrustRampError):
        record_benchmark(new_peer("p"), score, samples)


def test_failed_rebenchmark_at_top_loses_private():
    top = to_level(TOP_LEVEL)
    demoted = record_benchmark(top, 0.60, 24)
    assert demoted.level == TOP_LEVEL - 1
    assert not allows(demoted, "private")


def test_thin_rebenchmark_is_inconclusive_not_a_demotion():
    top = to_level(TOP_LEVEL)
    same = record_benchmark(top, 0.0, 1)
    assert same.level == TOP_LEVEL


# --- promotion ----------------------------------------------------------------

def test_promotion_is_one_rung_at_a_time_and_needs_fresh_benchmark():
    state = record_benchmark(new_peer("p"), 1.0, 100)
    state = earn(state, "probe", 50)
    # Perfect scores cannot skip rungs, and the level-0 benchmark is stale
    # at level 1, so endless probe farming goes nowhere.
    assert state.level == 1
    state = earn(state, "public_low", 50)
    assert state.level == 1  # no fresh benchmark at this level
    state = record_benchmark(state, 1.0, 100)
    state = earn(state, "public_low", 5)
    assert state.level == 2


def test_easy_job_farming_does_not_promote():
    state = to_level(1)
    state = record_benchmark(state, 1.0, 100)
    state = earn(state, "probe", 50)  # below the rung's qualifying class
    assert state.level == 1
    assert state.successes_at_level == 0


def test_low_quality_successes_do_not_promote():
    state = record_benchmark(new_peer("p"), 1.0, 100)
    state = earn(state, "probe", 20, quality=0.5)
    assert state.level == 0


def test_ungraded_successes_do_not_promote():
    state = record_benchmark(new_peer("p"), 1.0, 100)
    for _ in range(20):
        state = record_outcome(state, "probe", success=True)
    assert state.level == 0


def test_outcome_for_unallowed_class_cannot_earn_trust():
    state = new_peer("p")
    with pytest.raises(TrustRampError):
        record_outcome(state, "private", success=True, quality=1.0)
    with pytest.raises(TrustRampError):
        record_outcome(state, "public", success=True, quality=1.0)
    assert state.level == 0 and state.total_successes == 0


@pytest.mark.parametrize("quality", [-0.1, 1.1, float("nan"), True, "1"])
def test_invalid_quality_rejected(quality):
    with pytest.raises(TrustRampError):
        record_outcome(new_peer("p"), "probe", success=True, quality=quality)


def test_success_must_be_bool():
    with pytest.raises(TrustRampError):
        record_outcome(new_peer("p"), "probe", success=1, quality=1.0)


# --- demotion -----------------------------------------------------------------

def test_two_consecutive_failures_demote_one_rung():
    state = to_level(2)
    state = record_outcome(state, "public", success=False, quality=0.3)
    assert state.level == 2
    state = record_outcome(state, "public", success=False, quality=0.3)
    assert state.level == 1
    assert not allows(state, "public")


def test_success_resets_consecutive_failure_streak():
    state = to_level(2)
    state = record_outcome(state, "public", success=False)
    state = record_outcome(state, "public", success=True, quality=0.99)
    state = record_outcome(state, "public", success=False)
    assert state.level == 2


def test_catastrophic_failure_demotes_two_and_clears_benchmark():
    top = to_level(TOP_LEVEL)
    state = record_outcome(top, "private", success=False, catastrophic=True)
    assert state.level == TOP_LEVEL - 2
    assert not allows(state, "private")
    assert not benchmark_gate(state).passed


def test_quality_collapse_demotes():
    state = to_level(1)
    # Successes so bad the graded mean collapses: demote back to zero.
    state = earn(state, "public_low", 3, quality=0.1)
    assert state.level == 0


def test_demotion_floors_at_zero():
    state = new_peer("p")
    for _ in range(5):
        state = record_outcome(state, "probe", success=False, catastrophic=True)
    assert state.level == 0


def test_failure_in_easy_class_still_counts():
    state = to_level(3)
    state = record_outcome(state, "probe", success=False)
    state = record_outcome(state, "probe", success=False)
    assert state.level == 2


def test_demoted_peer_must_re_earn_the_rung():
    state = to_level(1)
    state = record_outcome(state, "public_low", success=False)
    state = record_outcome(state, "public_low", success=False)
    assert state.level == 0
    # Old successes do not instantly re-promote: fresh qualifying work needed.
    state = record_benchmark(state, 1.0, 100)
    assert state.level == 0
    state = earn(state, "probe", 3)
    assert state.level == 1


# --- state integrity / persistence -------------------------------------------

def test_state_is_immutable():
    state = new_peer("p")
    with pytest.raises(Exception):
        state.level = TOP_LEVEL  # type: ignore[misc]


@pytest.mark.parametrize("kwargs", [
    {"level": 99}, {"level": -1}, {"level": True},
    {"total_successes": -1}, {"successes_at_level": 5},
    {"quality_total": float("nan")}, {"quality_total": 5.0, "quality_samples": 1},
    {"eval_score": 2.0}, {"eval_level": 99}, {"consecutive_failures": -1},
])
def test_forged_state_rejected(kwargs):
    with pytest.raises(TrustRampError):
        PeerTrust(peer_id="p", **kwargs)


def test_round_trip_through_dict_and_json():
    state = to_level(3)
    restored = from_dict(json.loads(json.dumps(to_dict(state))))
    assert restored == state
    assert allows(restored, "standard")
    assert not allows(restored, "private")


def test_tampered_dict_cannot_inflate_trust():
    data = to_dict(new_peer("p"))
    data["private_allowed"] = True
    with pytest.raises(TrustRampError):
        from_dict(data)
    data = to_dict(new_peer("p"))
    data["level"] = TOP_LEVEL  # level without the history to back it
    with pytest.raises(TrustRampError):
        from_dict(data)
    data = to_dict(to_level(1))
    data["level"] = TOP_LEVEL
    with pytest.raises(TrustRampError):
        from_dict(data)


def test_from_dict_rejects_wrong_types_and_missing_keys():
    data = to_dict(new_peer("p"))
    for mutate in (
        lambda d: d.pop("level"),
        lambda d: d.update(level="4"),
        lambda d: d.update(level=True),
        lambda d: d.update(quality_total="0"),
        lambda d: d.update(peer_id="a/b"),
    ):
        bad = dict(data)
        mutate(bad)
        with pytest.raises(TrustRampError):
            from_dict(bad)
    with pytest.raises(TrustRampError):
        from_dict("not a dict")


def test_explain_reports_next_rung_requirements():
    info = explain(new_peer("p"))
    assert info["level"] == 0 and info["name"] == LEVELS[0].name
    assert info["allowed_job_classes"] == ["probe"]
    assert info["concurrency_cap"] == 1
    nxt = info["next_level"]
    assert nxt["level"] == 1
    assert nxt["successes_remaining"] > 0
    assert nxt["benchmark_passed"] is False
    json.dumps(info)  # JSON-serialisable
    assert explain(to_level(TOP_LEVEL))["next_level"] is None


def test_explain_quality_mean_is_finite():
    info = explain(earn(new_peer("p"), "probe", 2, quality=0.8))
    assert math.isfinite(info["quality_mean"])
    assert info["quality_mean"] == pytest.approx(0.8)


def test_benchmark_recorded_after_work_completes_promotion():
    state = earn(new_peer("p"), "probe", 3)
    assert state.level == 0
    assert record_benchmark(state, 0.9, 8).level == 1


def test_catastrophic_success_is_contradictory():
    with pytest.raises(TrustRampError):
        record_outcome(new_peer("p"), "probe", success=True, catastrophic=True)


def test_invalid_state_object_fails_closed():
    assert not allows("peer-1", "probe")
    assert admission(object(), "private").reason == "invalid_state"


def test_absurd_persisted_counts_rejected():
    data = to_dict(new_peer("p"))
    data.update(level=TOP_LEVEL, total_successes=10 ** 18)
    with pytest.raises(TrustRampError):
        from_dict(data)
