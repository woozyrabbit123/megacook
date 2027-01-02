"""Metrics harness: ack / first-token / tokens-per-second / queue-wait.

Proof tests for ``megacook.metrics_harness`` (not yet on main: every test
here fails at import until the module lands).  The harness is offline and
pure: callers feed it per-request timings, it reports distribution stats
and a budget verdict.  Budgets (Dairy Works lane): ack p95 < 300 ms,
first-token p95 < 1 s.  Bad input fails closed -- a corrupt sample is
refused with ``MetricsError``, never silently dropped, clamped or counted,
and an empty harness never reports a pass.

Timeline semantics (all durations from request submission, milliseconds):
``queue_wait_ms`` (submit -> dispatch) <= ``ack_ms`` (submit -> ack)
<= ``first_token_ms`` (submit -> first streamed token).
``generation_ms`` is first-token -> last-token; tokens/sec for a sample is
``output_tokens / (generation_ms / 1000)``.
"""
from __future__ import annotations

import json
import math

import pytest

from megacook.metrics_harness import (
    ACK_BUDGET_MS,
    FIRST_TOKEN_BUDGET_MS,
    MAX_DURATION_MS,
    MAX_OUTPUT_TOKENS,
    MetricsError,
    MetricsHarness,
    percentile,
)


def sample(**over):
    s = {"queue_wait_ms": 10.0, "ack_ms": 100.0, "first_token_ms": 500.0,
         "generation_ms": 2000.0, "output_tokens": 100}
    s.update(over)
    return s


def harness_with(*samples, **kw):
    h = MetricsHarness(**kw)
    for s in samples:
        h.record(**s)
    return h


# --- budgets / defaults -------------------------------------------------------
def test_budget_constants_match_lane_targets():
    assert ACK_BUDGET_MS == 300.0
    assert FIRST_TOKEN_BUDGET_MS == 1000.0


def test_wellformed_sample_passes_and_reports_all_four_metrics():
    r = harness_with(sample()).summary()
    assert r["ok"] is True and r["verdict"] == "pass"
    assert r["count"] == 1
    assert r["ack_ms"]["p95"] == pytest.approx(100.0)
    assert r["ack_ms"]["budget_ms"] == pytest.approx(300.0)
    assert r["first_token_ms"]["p95"] == pytest.approx(500.0)
    assert r["first_token_ms"]["budget_ms"] == pytest.approx(1000.0)
    assert r["queue_wait_ms"]["mean"] == pytest.approx(10.0)
    assert r["queue_wait_ms"]["budget_ms"] is None  # tracked, not budgeted
    # 100 tokens over 2 s of generation.
    assert r["tokens_per_second"]["mean"] == pytest.approx(50.0)
    assert r["aggregate_tokens_per_second"] == pytest.approx(50.0)
    assert r["total_output_tokens"] == 100


def test_empty_harness_fails_closed_never_passes():
    r = MetricsHarness().summary()
    assert r["ok"] is False and r["verdict"] == "insufficient_data"
    assert r["count"] == 0
    for key in ("ack_ms", "first_token_ms", "queue_wait_ms",
                "tokens_per_second"):
        assert r[key]["count"] == 0
        assert r[key]["p50"] is None and r[key]["p95"] is None
        assert r[key]["mean"] is None and r[key]["max"] is None
    assert r["aggregate_tokens_per_second"] is None


# --- budget verdict -------------------------------------------------------------
def test_ack_p95_over_300ms_fails_even_if_mean_is_fine():
    # 18 fast acks + 2 slow: mean ~190 ms, but p95 (interp. rank 18.05 of
    # 0..19) lands in the slow tail -> breach must not hide behind the mean.
    samples = [sample(ack_ms=100.0) for _ in range(18)]
    samples += [sample(ack_ms=1000.0, first_token_ms=1000.0)
                for _ in range(2)]
    r = harness_with(*samples).summary()
    assert r["ack_ms"]["mean"] == pytest.approx(190.0)
    assert r["ack_ms"]["p95"] > 300.0
    assert r["ack_ms"]["breaches"] == 2
    assert r["ack_ms"]["within_budget_fraction"] == pytest.approx(0.9)
    assert r["ok"] is False and r["verdict"] == "fail"


def test_first_token_p95_over_1s_fails():
    r = harness_with(sample(first_token_ms=1500.0)).summary()
    assert r["first_token_ms"]["breaches"] == 1
    assert r["ok"] is False and r["verdict"] == "fail"


def test_exactly_at_budget_passes_boundary_is_inclusive():
    r = harness_with(sample(queue_wait_ms=300.0, ack_ms=300.0,
                            first_token_ms=1000.0)).summary()
    assert r["ack_ms"]["breaches"] == 0
    assert r["first_token_ms"]["breaches"] == 0
    assert r["ok"] is True


def test_one_ms_over_budget_fails():
    r = harness_with(sample(ack_ms=301.0)).summary()
    assert r["ok"] is False
    r = harness_with(sample(first_token_ms=1001.0)).summary()
    assert r["ok"] is False


def test_custom_budgets_are_honoured():
    r = harness_with(sample(ack_ms=250.0), ack_budget_ms=200.0).summary()
    assert r["ack_ms"]["budget_ms"] == pytest.approx(200.0)
    assert r["ok"] is False


@pytest.mark.parametrize("kw", [
    {"ack_budget_ms": 0}, {"ack_budget_ms": -1}, {"ack_budget_ms": math.nan},
    {"ack_budget_ms": math.inf}, {"ack_budget_ms": True},
    {"ack_budget_ms": "300"}, {"first_token_budget_ms": 0},
    {"first_token_budget_ms": math.nan}, {"max_samples": 0},
    {"max_samples": -5}, {"max_samples": 1.5}, {"max_samples": True},
    {"max_samples": "10"},
])
def test_invalid_harness_config_refused(kw):
    with pytest.raises(MetricsError):
        MetricsHarness(**kw)


# --- percentile correctness -------------------------------------------------------
def test_percentile_linear_interpolation_known_values():
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 0) == pytest.approx(1.0)
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile(values, 99) == pytest.approx(99.01)
    assert percentile(values, 100) == pytest.approx(100.0)


def test_percentile_unsorted_duplicates_and_singleton():
    assert percentile([30.0, 10.0, 20.0], 50) == pytest.approx(20.0)
    assert percentile([5.0, 5.0, 5.0, 9.0], 50) == pytest.approx(5.0)
    assert percentile([42.0], 95) == pytest.approx(42.0)
    # Two points: p25 is a quarter of the way from 0 to 100.
    assert percentile([0.0, 100.0], 25) == pytest.approx(25.0)


def test_percentile_does_not_mutate_input():
    values = [3.0, 1.0, 2.0]
    percentile(values, 50)
    assert values == [3.0, 1.0, 2.0]


@pytest.mark.parametrize("values,q", [
    ([], 50), ([1.0], -1), ([1.0], 101), ([1.0], math.nan),
    ([1.0], math.inf), ([1.0], True), ([1.0], "50"),
    ([math.nan], 50), ([math.inf], 50), ([True], 50), (["1"], 50),
    ([None], 50), ("123", 50), (None, 50), (5.0, 50),
])
def test_percentile_bad_input_refused(values, q):
    with pytest.raises(MetricsError):
        percentile(values, q)


def test_summary_percentiles_over_recorded_samples():
    # ack = 10,20,...,100 ms (queue/first-token kept consistent).
    samples = [sample(queue_wait_ms=0.0, ack_ms=float(a),
                      first_token_ms=1000.0)
               for a in range(10, 101, 10)]
    ack = harness_with(*samples).summary()["ack_ms"]
    assert ack["count"] == 10
    assert ack["mean"] == pytest.approx(55.0)
    assert ack["p50"] == pytest.approx(55.0)
    assert ack["p95"] == pytest.approx(95.5)
    assert ack["p99"] == pytest.approx(99.1)
    assert ack["max"] == pytest.approx(100.0)


# --- tokens/sec -------------------------------------------------------------------
def test_tokens_per_second_mean_of_rates_vs_aggregate():
    # Rates 100 tok/s and 1 tok/s: mean-of-rates 50.5, but aggregate
    # (110 tokens / 11 s) is 10 -- the two must not be conflated.
    r = harness_with(
        sample(output_tokens=100, generation_ms=1000.0),
        sample(output_tokens=10, generation_ms=10000.0),
    ).summary()
    assert r["tokens_per_second"]["mean"] == pytest.approx(50.5)
    assert r["tokens_per_second"]["max"] == pytest.approx(100.0)
    assert r["aggregate_tokens_per_second"] == pytest.approx(10.0)
    assert r["total_output_tokens"] == 110


def test_zero_token_sample_has_no_rate_but_still_counts_for_latency():
    r = harness_with(sample(output_tokens=0, generation_ms=0.0)).summary()
    assert r["count"] == 1
    assert r["tokens_per_second"]["count"] == 0
    assert r["tokens_per_second"]["mean"] is None
    assert r["aggregate_tokens_per_second"] is None
    assert r["ack_ms"]["p95"] == pytest.approx(100.0)
    assert r["ok"] is True  # latency budgets still judged on their own


def test_queue_wait_distribution_reported():
    r = harness_with(sample(queue_wait_ms=0.0),
                     sample(queue_wait_ms=50.0),
                     sample(queue_wait_ms=100.0)).summary()
    q = r["queue_wait_ms"]
    assert q["mean"] == pytest.approx(50.0)
    assert q["p50"] == pytest.approx(50.0)
    assert q["max"] == pytest.approx(100.0)


# --- fail-closed sample validation --------------------------------------------------
@pytest.mark.parametrize("over", [
    {"ack_ms": -1.0}, {"ack_ms": math.nan}, {"ack_ms": math.inf},
    {"ack_ms": "100"}, {"ack_ms": True}, {"ack_ms": None},
    {"ack_ms": MAX_DURATION_MS + 1},
    {"queue_wait_ms": -0.1}, {"first_token_ms": math.nan},
    {"generation_ms": -1.0}, {"generation_ms": math.inf},
    {"output_tokens": -1}, {"output_tokens": 1.5},
    {"output_tokens": True}, {"output_tokens": "100"},
    {"output_tokens": None}, {"output_tokens": MAX_OUTPUT_TOKENS + 1},
    # Tokens with no generation time would be an infinite rate.
    {"output_tokens": 10, "generation_ms": 0.0},
    # Timeline order: queue <= ack <= first token.
    {"queue_wait_ms": 200.0, "ack_ms": 100.0},
    {"ack_ms": 600.0, "first_token_ms": 500.0},
])
def test_corrupt_sample_refused(over):
    with pytest.raises(MetricsError):
        MetricsHarness().record(**sample(**over))


def test_refused_sample_is_not_counted():
    h = harness_with(sample())
    with pytest.raises(MetricsError):
        h.record(**sample(ack_ms=math.nan))
    r = h.summary()
    assert r["count"] == 1 and r["ok"] is True


def test_missing_and_unknown_fields_refused():
    h = MetricsHarness()
    bad = sample()
    del bad["ack_ms"]
    with pytest.raises(MetricsError):
        h.record(**bad)
    with pytest.raises(MetricsError):
        h.record(**sample(prompt="secret prompt text"))
    assert h.summary()["count"] == 0


def test_sample_cap_fails_closed_instead_of_dropping():
    h = harness_with(sample(), sample(), max_samples=2)
    with pytest.raises(MetricsError):
        h.record(**sample())
    assert h.summary()["count"] == 2


# --- timestamp entry point ------------------------------------------------------------
def test_record_timestamps_derives_durations():
    h = MetricsHarness()
    h.record_timestamps(submitted_at=1000.0, dispatched_at=1000.01,
                        ack_at=1000.1, first_token_at=1000.5,
                        finished_at=1002.5, output_tokens=100)
    r = h.summary()
    assert r["queue_wait_ms"]["mean"] == pytest.approx(10.0)
    assert r["ack_ms"]["mean"] == pytest.approx(100.0)
    assert r["first_token_ms"]["mean"] == pytest.approx(500.0)
    assert r["tokens_per_second"]["mean"] == pytest.approx(50.0)


@pytest.mark.parametrize("over", [
    {"ack_at": 999.0},                    # clock went backwards
    {"first_token_at": 1000.05},          # first token before ack
    {"finished_at": 1000.4},              # finished before first token
    {"dispatched_at": math.nan},
    {"submitted_at": math.inf},
    {"output_tokens": -1},
])
def test_record_timestamps_nonmonotonic_or_corrupt_refused(over):
    kw = {"submitted_at": 1000.0, "dispatched_at": 1000.01,
          "ack_at": 1000.1, "first_token_at": 1000.5,
          "finished_at": 1002.5, "output_tokens": 100}
    kw.update(over)
    with pytest.raises(MetricsError):
        MetricsHarness().record_timestamps(**kw)


# --- report hygiene ---------------------------------------------------------------------
def test_summary_is_json_serialisable_with_no_nonfinite_values():
    r = harness_with(sample(), sample(ack_ms=250.0)).summary()
    text = json.dumps(r)  # must not raise
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["count"] == 2


def test_summary_returns_fresh_dict_each_call():
    h = harness_with(sample())
    first = h.summary()
    first["ack_ms"]["p95"] = 999999.0
    first["count"] = 999
    second = h.summary()
    assert second["count"] == 1
    assert second["ack_ms"]["p95"] == pytest.approx(100.0)


def test_reset_clears_samples_back_to_insufficient_data():
    h = harness_with(sample())
    h.reset()
    r = h.summary()
    assert r["count"] == 0 and r["ok"] is False
    h.record(**sample())
    assert h.summary()["ok"] is True


# --- RequestTimer plug-in -------------------------------------------------------
def test_request_timer_feeds_harness_with_injected_clock():
    from megacook.metrics_harness import RequestTimer
    ticks = iter([1000.0, 1000.01, 1000.1, 1000.5, 1002.5])
    h = MetricsHarness()
    t = RequestTimer(h, clock=lambda: next(ticks))
    t.dispatched(); t.ack(); t.first_token()
    r = t.finish(100)
    assert r["ok"] is True and r["count"] == 1
    assert r["tokens_per_second"]["mean"] == pytest.approx(50.0)


def test_request_timer_out_of_order_refused():
    from megacook.metrics_harness import RequestTimer
    t = RequestTimer(MetricsHarness(), clock=lambda: 1.0)
    with pytest.raises(MetricsError):
        t.ack()  # before dispatched
