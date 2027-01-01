"""Input drift planner: counts-only PSI/JS, fail-closed, never spends."""
import copy
import json
import math

import pytest

from megacook.input_drift_flow import (
    InputDriftError,
    categorical_counts,
    histogram_lengths,
    plan_input_drift,
)


def feat(name, counts, **kw):
    return {"name": name, "counts": counts, **kw}


REF = [
    feat("length", {"lt_100": 500, "100_1000": 400, "gte_1000": 100},
         kind="histogram"),
    feat("language", {"en": 800, "fr": 200}),
    feat("topic", {"code": 600, "reasoning": 400}),
    feat("trust", {"public": 900, "private": 100}),
]


def clone(rows):
    return copy.deepcopy(rows)


def test_identical_distributions_are_stable_and_deterministic():
    plan = plan_input_drift(clone(REF), clone(REF)[::-1])
    assert plan["verdict"] == "stable"
    assert plan["actions"] == ["continue_monitoring"]
    assert plan["auto_spend"] is False
    assert plan["estimated_cost_gbp"] == 0.0
    assert [f["name"] for f in plan["features"]] == [
        "language", "length", "topic", "trust"]
    for f in plan["features"]:
        assert f["verdict"] == "stable"
        assert f["psi"] == pytest.approx(0.0, abs=1e-12)
        assert f["js_divergence"] == pytest.approx(0.0, abs=1e-12)
        assert f["confidence"] == "high"
    # Deterministic JSON regardless of input order.
    again = plan_input_drift(clone(REF)[::-1], clone(REF))
    assert json.dumps(plan, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_known_psi_and_js_values():
    ref = [feat("topic", {"a": 50, "b": 50})]
    cur = [feat("topic", {"a": 90, "b": 10})]
    f = plan_input_drift(ref, cur, min_sample=50)["features"][0]
    expected_psi = (0.9 - 0.5) * math.log(0.9 / 0.5) \
        + (0.1 - 0.5) * math.log(0.1 / 0.5)
    assert f["psi"] == pytest.approx(expected_psi)
    # JS divergence (base 2) for p=(.5,.5), q=(.9,.1), m=(.7,.3).
    def kl(p, m):
        return sum(x * math.log2(x / y) for x, y in zip(p, m))
    expected_js = 0.5 * kl((0.5, 0.5), (0.7, 0.3)) \
        + 0.5 * kl((0.9, 0.1), (0.7, 0.3))
    assert f["js_divergence"] == pytest.approx(expected_js)
    assert f["js_distance"] == pytest.approx(math.sqrt(expected_js))
    assert f["total_variation"] == pytest.approx(0.4)
    assert f["verdict"] == "drift"


def test_drift_recommends_reeval_refresh_conservative_never_spend():
    cur = clone(REF)
    cur[0]["counts"] = {"lt_100": 100, "100_1000": 300, "gte_1000": 600}
    cur[3]["counts"] = {"public": 400, "private": 600}
    plan = plan_input_drift(clone(REF), cur)
    assert plan["verdict"] == "drift"
    assert plan["actions"] == [
        "re_eval", "golden_set_refresh", "route_conservative"]
    assert plan["auto_spend"] is False
    assert plan["auto_actions"] == []
    by_name = {f["name"]: f for f in plan["features"]}
    assert by_name["length"]["verdict"] == "drift"
    assert by_name["trust"]["verdict"] == "drift"
    assert by_name["language"]["verdict"] == "stable"
    # Biggest mover first within a feature.
    assert by_name["length"]["bins"][0]["bin"] == "gte_1000"
    assert by_name["length"]["bins"][0]["delta_share"] == pytest.approx(0.5)


def test_watch_band():
    ref = [feat("language", {"en": 800, "fr": 200})]
    cur = [feat("language", {"en": 650, "fr": 350})]  # PSI ~0.115: watch
    plan = plan_input_drift(ref, cur)
    assert plan["features"][0]["verdict"] == "watch"
    assert plan["verdict"] == "watch"
    assert plan["actions"] == ["re_eval", "collect_more_samples"]


def test_thin_samples_are_inconclusive_not_stable():
    ref = [feat("topic", {"code": 5, "reasoning": 5})]
    cur = [feat("topic", {"code": 5, "reasoning": 5})]
    plan = plan_input_drift(ref, cur)
    f = plan["features"][0]
    assert f["verdict"] == "inconclusive"
    assert f["confidence"] == "low"
    assert f["required_min_sample"] == 100
    assert plan["verdict"] == "inconclusive"
    assert "collect_more_samples" in plan["actions"]
    assert "continue_monitoring" not in plan["actions"]


def test_sparse_bins_raise_required_sample():
    counts = {f"b{i}": 10 for i in range(30)}  # 300 total, 30 bins
    plan = plan_input_drift([feat("topic", counts)],
                            [feat("topic", dict(counts))])
    f = plan["features"][0]
    assert f["required_min_sample"] == 150  # max(100, 5 * bins) = 150
    assert f["verdict"] == "stable"  # 300 >= 150, conclusive
    thin = {f"b{i}": 4 for i in range(30)}  # 120 total < 150
    plan = plan_input_drift([feat("topic", thin)], [feat("topic", dict(thin))])
    assert plan["features"][0]["verdict"] == "inconclusive"


def test_drift_plus_inconclusive_overall_is_drift():
    ref = [feat("topic", {"a": 500, "b": 500}),
           feat("language", {"en": 3, "fr": 3})]
    cur = [feat("topic", {"a": 950, "b": 50}),
           feat("language", {"en": 3, "fr": 3})]
    plan = plan_input_drift(ref, cur)
    assert plan["verdict"] == "drift"
    assert plan["inconclusive_features"] == ["language"]
    assert "collect_more_samples" in plan["actions"]


def test_explicit_zero_bin_is_known_and_scores_severe():
    ref = [feat("language", {"en": 1000, "fr": 0})]
    cur = [feat("language", {"en": 500, "fr": 500})]
    f = plan_input_drift(ref, cur)["features"][0]
    assert f["verdict"] == "drift"
    assert math.isfinite(f["psi"]) and f["psi"] > 1.0
    assert 0.0 <= f["js_divergence"] <= 1.0


@pytest.mark.parametrize("ref,cur", [
    # Missing bin in current: fail closed, never zero-fill silently.
    ([feat("language", {"en": 10, "fr": 10})], [feat("language", {"en": 20})]),
    # Unknown/new bin in current.
    ([feat("language", {"en": 20})],
     [feat("language", {"en": 10, "de": 10})]),
    # Missing feature.
    (clone(REF), clone(REF)[:3]),
    # Extra feature.
    (clone(REF)[:1], clone(REF)[:2]),
    # Duplicate feature.
    ([feat("topic", {"a": 1}), feat("topic", {"a": 1})],
     [feat("topic", {"a": 1})]),
    # Empty / zero-total distributions.
    ([], []),
    ([feat("topic", {"a": 0, "b": 0})], [feat("topic", {"a": 1, "b": 1})]),
    ([feat("topic", {"a": 1, "b": 1})], [feat("topic", {"a": 0, "b": 0})]),
    ([feat("topic", {})], [feat("topic", {})]),
    # Declared total disagrees with counts (truncated export).
    ([feat("topic", {"a": 60, "b": 40}, total=99)],
     [feat("topic", {"a": 60, "b": 40})]),
    # Kind mismatch between windows.
    ([feat("length", {"a": 10, "b": 10}, kind="histogram")],
     [feat("length", {"a": 10, "b": 10}, kind="categorical")]),
])
def test_mismatched_shapes_fail_closed(ref, cur):
    with pytest.raises(InputDriftError):
        plan_input_drift(ref, cur)


@pytest.mark.parametrize("bad", [
    feat("topic", {"a": -1, "b": 2}),
    feat("topic", {"a": True, "b": 2}),
    feat("topic", {"a": 1.0, "b": 2}),
    feat("topic", {"a": "10", "b": 2}),
    feat("topic", {"a": float("nan"), "b": 2}),
    feat("topic", {"a": 10 ** 13, "b": 2}),
    feat("Topic", {"a": 1, "b": 2}),
    feat("topic", {"a b": 1, "b": 2}),
    feat("topic", {"a": 1, "b": 2}, kind="numeric"),
    feat("topic", {"a": 1, "b": 2}, weight=0),
    feat("topic", {"a": 1, "b": 2}, weight=float("inf")),
    feat("topic", {"a": 1, "b": 2}, weight=True),
    # Raw private text must never enter: unknown keys are refused.
    feat("topic", {"a": 1, "b": 2}, prompt="secret text"),
    feat("topic", {"a": 1, "b": 2}, text="secret"),
    {"name": "topic"},
    {"counts": {"a": 1}},
    "topic",
    None,
])
def test_strict_validation(bad):
    good = [feat("topic", {"a": 50, "b": 50})]
    with pytest.raises(InputDriftError):
        plan_input_drift([bad], good)
    with pytest.raises(InputDriftError):
        plan_input_drift(good, [bad])


@pytest.mark.parametrize("kwargs", [
    {"min_sample": 0}, {"min_sample": True}, {"min_sample": 1.5},
    {"psi_watch": 0.3, "psi_drift": 0.2},
    {"psi_watch": -0.1}, {"js_watch": 0.2, "js_drift": 0.1},
    {"js_drift": 1.5}, {"psi_drift": float("nan")},
])
def test_threshold_validation(kwargs):
    rows = [feat("topic", {"a": 500, "b": 500})]
    with pytest.raises(InputDriftError):
        plan_input_drift(rows, clone(rows), **kwargs)


def test_window_dict_shape_and_weighted_overall():
    ref = {"window": "2026-w01", "features": [
        feat("topic", {"a": 500, "b": 500}, weight=3.0),
        feat("language", {"en": 500, "fr": 500}, weight=1.0)]}
    cur = {"window": "2026-w02", "features": [
        feat("topic", {"a": 900, "b": 100}, weight=3.0),
        feat("language", {"en": 500, "fr": 500}, weight=1.0)]}
    plan = plan_input_drift(ref, cur)
    assert plan["reference_window"] == "2026-w01"
    assert plan["current_window"] == "2026-w02"
    by_name = {f["name"]: f for f in plan["features"]}
    expected = (3 * by_name["topic"]["psi"]
                + by_name["language"]["psi"]) / 4
    assert plan["weighted_psi"] == pytest.approx(expected)
    with pytest.raises(InputDriftError):
        plan_input_drift({"features": ref["features"], "prompt": "x"}, cur)
    with pytest.raises(InputDriftError):
        plan_input_drift({"window": "has space", "features": ref["features"]},
                         cur)


def test_inputs_not_mutated():
    ref, cur = clone(REF), clone(REF)
    snapshot = (copy.deepcopy(ref), copy.deepcopy(cur))
    plan_input_drift(ref, cur)
    assert (ref, cur) == snapshot


def test_bounds():
    many = [feat(f"f{i}", {"a": 100, "b": 100}) for i in range(65)]
    with pytest.raises(InputDriftError):
        plan_input_drift(many, clone(many))
    wide = [feat("topic", {f"b{i}": 10 for i in range(257)})]
    with pytest.raises(InputDriftError):
        plan_input_drift(wide, clone(wide))


def test_histogram_lengths_counts_only():
    row = histogram_lengths([0, 50, 100, 999, 1000, 5000], [100, 1000])
    assert row == {"name": "length", "kind": "histogram", "counts": {
        "lt_100": 2, "100_999": 2, "gte_1000": 2}}
    # Composes straight into the planner.
    ref = [histogram_lengths([10] * 500 + [2000] * 500, [100, 1000])]
    cur = [histogram_lengths([10] * 100 + [2000] * 900, [100, 1000])]
    assert plan_input_drift(ref, cur)["verdict"] == "drift"
    for lengths, edges in [([-1], [100]), ([True], [100]), ([1.5], [100]),
                           ([1], []), ([1], [100, 100]), ([1], [100, 50]),
                           ([1], [0]), ("abc", [100])]:
        with pytest.raises(InputDriftError):
            histogram_lengths(lengths, edges)


def test_categorical_counts_unknown_label_fails_closed():
    row = categorical_counts(["en", "en", "fr"], ["en", "fr", "de"],
                             name="language")
    assert row["counts"] == {"en": 2, "fr": 1, "de": 0}  # explicit zero
    with pytest.raises(InputDriftError):
        categorical_counts(["en", "es"], ["en", "fr"], name="language")
    with pytest.raises(InputDriftError):
        categorical_counts(["en"], ["en", "en"], name="language")
    with pytest.raises(InputDriftError):
        categorical_counts([], ["en"], name="language")
    # Trust classes line up with privacy.classify_trust outputs.
    row = categorical_counts(["public", "private", "public"],
                             ["public", "private"], name="trust")
    assert row["counts"] == {"public": 2, "private": 1}


def test_hostile_degenerate_and_weighted_inconclusive():
    # A single bin can never drift and hides missing bins: refused.
    with pytest.raises(InputDriftError):
        plan_input_drift([feat("topic", {"a": 1000})],
                         [feat("topic", {"a": 1000})])
    with pytest.raises(InputDriftError):
        categorical_counts(["en"], ["en"], name="language")
    # Zero watch thresholds would flag identical distributions.
    rows = [feat("topic", {"a": 500, "b": 500})]
    for kwargs in ({"psi_watch": 0}, {"js_watch": 0}):
        with pytest.raises(InputDriftError):
            plan_input_drift(rows, clone(rows), **kwargs)
    # Weighted headlines are None, not a dressed-up guess, when nothing
    # is conclusive.
    thin = [feat("topic", {"a": 5, "b": 5})]
    plan = plan_input_drift(thin, clone(thin))
    assert plan["weighted_psi"] is None
    assert plan["weighted_js_divergence"] is None
    # Lowering min_sample makes it conclusive but confidence stays low.
    plan = plan_input_drift(thin, clone(thin), min_sample=10)
    assert plan["features"][0]["verdict"] == "stable"
    assert plan["features"][0]["confidence"] == "low"
