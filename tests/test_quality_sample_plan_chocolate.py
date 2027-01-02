"""Offline quality sample-size planner: Wilson widths and exact extra counts."""
import io
import json
import math
from statistics import NormalDist

import pytest

from megacook.quality_sample_plan import (
    SamplePlanError, extra_samples_needed, main, plan, wilson_interval,
    wilson_width,
)


def oracle_width(rate, total, confidence=0.95):
    """Independent Wilson width at a (possibly fractional) success rate."""
    if total == 0:
        return 1.0
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    denom = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denom
    half = z * math.sqrt(rate * (1 - rate) / total
                         + z * z / (4 * total * total)) / denom
    return min(1.0, centre + half) - max(0.0, centre - half)


# --- Wilson interval --------------------------------------------------------

def test_wilson_known_value():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.403831, abs=1e-6)
    assert high == pytest.approx(0.596169, abs=1e-6)
    assert wilson_width(50, 100) == pytest.approx(high - low)


def test_zero_trials_is_full_width_and_not_trustworthy():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    out = plan([{"model": "m", "category": "code",
                 "successes": 0, "trials": 0}], target_width=0.2)
    row = out["rows"][0]
    assert row["rate"] is None
    assert row["width"] == 1.0
    assert row["trustworthy"] is False
    assert row["verdict"] == "not_trustworthy"
    assert row["zero_coverage"] is True
    assert "zero_coverage" in row["reasons"]
    assert out["zero_coverage"] == [{"model": "m", "category": "code"}]
    # No observed rate: plan at the worst-case rate 0.5.
    assert row["assumed_rate"] == 0.5
    assert row["extra_samples"] == row["extra_samples_conservative"]


def test_all_success_and_all_fail_are_symmetric():
    lo_s, hi_s = wilson_interval(10, 10)
    lo_f, hi_f = wilson_interval(0, 10)
    assert hi_s == 1.0 and lo_f == 0.0
    assert lo_s == pytest.approx(1 - hi_f)
    assert wilson_width(10, 10) == pytest.approx(wilson_width(0, 10))
    assert extra_samples_needed(10, 10, 0.2) == \
        extra_samples_needed(0, 10, 0.2)


@pytest.mark.parametrize("successes,trials,target", [
    (0, 0, 0.2), (5, 10, 0.2), (10, 10, 0.2), (0, 10, 0.1),
    (50, 100, 0.1), (1, 3, 0.3), (90, 100, 0.05), (3, 7, 0.5),
])
def test_extra_samples_is_exact_minimum_at_observed_rate(
        successes, trials, target):
    extra = extra_samples_needed(successes, trials, target)
    rate = successes / trials if trials else 0.5
    total = trials + extra
    assert oracle_width(rate, total) <= target
    if extra:
        # One fewer sample would not have reached the target: exact, not
        # a rounded-up approximation.
        assert oracle_width(rate, total - 1) > target


def test_already_trustworthy_needs_no_extra():
    out = plan([{"model": "m", "category": "code",
                 "successes": 500, "trials": 1000}], target_width=0.2)
    row = out["rows"][0]
    assert row["trustworthy"] is True
    assert row["verdict"] == "trustworthy"
    assert row["extra_samples"] == 0
    assert row["extra_samples_conservative"] == 0
    assert out["eval_order"] == []
    assert out["totals"]["trustworthy"] == 1


def test_higher_confidence_and_narrower_target_need_more():
    base = extra_samples_needed(50, 100, 0.1, confidence=0.95)
    assert extra_samples_needed(50, 100, 0.1, confidence=0.99) > base
    assert extra_samples_needed(50, 100, 0.05) > base
    assert wilson_width(50, 100, confidence=0.99) > wilson_width(50, 100)


def test_conservative_extra_is_a_sufficient_guarantee():
    out = plan([{"model": "m", "category": "code",
                 "successes": 10, "trials": 10}], target_width=0.2)
    row = out["rows"][0]
    assert row["extra_samples_conservative"] >= row["extra_samples"]
    total = 10 + row["extra_samples_conservative"]
    # At that total, even a 50% rate (widest interval) meets the target.
    assert oracle_width(0.5, total) <= 0.2


# --- plan composition --------------------------------------------------------

def test_cheapest_eval_order_fewest_samples_first():
    out = plan([
        {"model": "slow", "category": "code", "successes": 5, "trials": 10},
        {"model": "done", "category": "code",
         "successes": 500, "trials": 1000},
        {"model": "quick", "category": "code", "successes": 27, "trials": 30},
    ], target_width=0.2)
    order = [(r["model"], r["extra_samples"]) for r in out["eval_order"]]
    assert [m for m, _ in order] == ["quick", "slow"]  # done excluded
    assert order[0][1] < order[1][1]
    assert out["totals"]["extra_samples"] == sum(n for _, n in order)


def test_zero_coverage_for_missing_model_category_combos():
    out = plan([
        {"model": "a", "category": "code", "successes": 9, "trials": 10},
        {"model": "b", "category": "reasoning", "successes": 9, "trials": 10},
    ], target_width=0.2)
    missing = {(z["model"], z["category"]) for z in out["zero_coverage"]}
    assert missing == {("a", "reasoning"), ("b", "code")}
    assert out["totals"]["zero_coverage"] == 2
    assert all(r["zero_coverage"] for r in out["rows"]
               if (r["model"], r["category"]) in missing)


def test_expected_categories_and_models_flag_zero_coverage():
    out = plan(
        [{"model": "a", "category": "coding",  # alias -> code
          "successes": 9, "trials": 10}],
        target_width=0.2,
        expected_categories=["code", "extraction"],
        expected_models=["a", "ghost"])
    missing = {(z["model"], z["category"]) for z in out["zero_coverage"]}
    assert missing == {("a", "extraction"), ("ghost", "code"),
                       ("ghost", "extraction")}
    assert {r["category"] for r in out["rows"]} == {"code", "extraction"}


def test_nested_counts_and_duplicate_rows_aggregate():
    nested = plan({"m": {"code": {"successes": 4, "trials": 5}}},
                  target_width=0.2)
    assert nested["rows"][0]["successes"] == 4
    dup = plan([
        {"model": "m", "category": "code", "passed": 4, "samples": 5},
        {"model": "m", "category": "code", "successes": 5, "trials": 5},
    ], target_width=0.2)
    assert len(dup["rows"]) == 1
    assert dup["rows"][0]["successes"] == 9
    assert dup["rows"][0]["trials"] == 10


def test_evalset_categories_accepted():
    out = plan([{"model": "m", "category": "file_edit",
                 "successes": 3, "trials": 4}], target_width=0.4)
    assert out["rows"][0]["category"] == "file_edit"


def test_output_is_json_serialisable_counts_only():
    out = plan([{"model": "m", "category": "code",
                 "successes": 3, "trials": 4}], target_width=0.4)
    assert json.loads(json.dumps(out)) == out
    assert "prompt" not in json.dumps(out)


# --- hostile inputs -----------------------------------------------------------

@pytest.mark.parametrize("row", [
    {"model": "m", "category": "code", "successes": float("nan"),
     "trials": 10},
    {"model": "m", "category": "code", "successes": 5,
     "trials": float("inf")},
    {"model": "m", "category": "code", "successes": True, "trials": 10},
    {"model": "m", "category": "code", "successes": 5.0, "trials": 10},
    {"model": "m", "category": "code", "successes": 11, "trials": 10},
    {"model": "m", "category": "code", "successes": -1, "trials": 10},
    {"model": "m", "category": "code", "successes": 0, "trials": -1},
    {"model": "m", "category": "code", "successes": 0,
     "trials": 10 ** 16},
    {"model": "", "category": "code", "successes": 0, "trials": 0},
    {"model": "m", "category": "not a category!", "successes": 0,
     "trials": 0},
    {"model": "m", "category": "code", "successes": 0, "trials": 0,
     "prompt": "secret text"},
    {"model": "m", "category": "code", "successes": 0, "trials": 0,
     "output": "secret text"},
    {"model": "m", "category": "code", "successes": 0, "trials": 0,
     "surprise": 1},
    {"model": "m", "category": "code", "trials": 10},
    {"category": "code", "successes": 0, "trials": 0},
    "not-a-dict",
])
def test_hostile_rows_rejected(row):
    with pytest.raises(SamplePlanError):
        plan([row])


@pytest.mark.parametrize("kwargs", [
    {"target_width": 0}, {"target_width": -0.1}, {"target_width": 1.1},
    {"target_width": float("nan")}, {"target_width": float("inf")},
    {"target_width": 1e-9}, {"target_width": True},
    {"confidence": 0}, {"confidence": 1}, {"confidence": 1.5},
    {"confidence": float("nan")}, {"confidence": float("inf")},
    {"confidence": 0.9999999},
])
def test_hostile_target_and_confidence_rejected(kwargs):
    with pytest.raises(SamplePlanError):
        plan([{"model": "m", "category": "code",
               "successes": 5, "trials": 10}], **kwargs)


def test_target_width_one_needs_nothing_even_with_zero_trials():
    assert extra_samples_needed(0, 0, 1.0) == 0
    out = plan([{"model": "m", "category": "code",
                 "successes": 0, "trials": 0}], target_width=1.0)
    # Width target met trivially, but zero coverage is still flagged and
    # never called trustworthy: there is no evidence at all.
    assert out["rows"][0]["extra_samples"] == 0
    assert out["rows"][0]["trustworthy"] is False
    assert out["rows"][0]["zero_coverage"] is True


def test_huge_n_is_fast_and_trustworthy():
    out = plan([{"model": "m", "category": "code",
                 "successes": 10 ** 12, "trials": 10 ** 12}],
               target_width=0.2)
    row = out["rows"][0]
    assert row["trustworthy"] is True
    assert row["extra_samples"] == 0
    assert 0 < row["width"] < 1e-5


def test_tiny_target_width_still_exact():
    extra = extra_samples_needed(50, 100, 0.001)
    assert oracle_width(0.5, 100 + extra) <= 0.001
    assert oracle_width(0.5, 99 + extra) > 0.001


# --- CLI ----------------------------------------------------------------------

def test_cli_json_rows_and_expected_category(capsys):
    rc = main(["--json", "--target-width", "0.2",
               "--row", "provider/model:free:code:9:10",
               "--expected-category", "reasoning"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["zero_coverage"] == [
        {"model": "provider/model:free", "category": "reasoning"}]
    assert out["eval_order"][0]["extra_samples"] >= 0


def test_cli_input_file_and_human_output(capsys, tmp_path):
    path = tmp_path / "counts.json"
    path.write_text(json.dumps(
        [{"model": "m", "category": "code", "successes": 5, "trials": 10}]))
    rc = main(["--input", str(path), "--target-width", "0.2"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "m" in text and "not_trustworthy" in text
    assert "eval order" in text.lower()


def test_cli_stdin(capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"rows": [{"model": "m", "category": "code",
                   "successes": 50, "trials": 100}]})))
    assert main(["--json", "--input", "-", "--target-width", "0.2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rows"][0]["trustworthy"] is True


def test_cli_rejects_prompt_text_and_nan_without_traceback(capsys, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[{"model":"m","category":"code","successes":NaN,'
                    '"trials":10}]')
    assert main(["--input", str(path)]) == 2
    err = capsys.readouterr().err
    assert "error" in err.lower() and "Traceback" not in err
    assert main(["--row", "m:code:notanint:10"]) == 2
    assert main([]) == 2  # nothing to plan
