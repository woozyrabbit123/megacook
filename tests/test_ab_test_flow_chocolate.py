"""Offline A/B analysis over recorded quality/evalset results.

The module under test must execute nothing: it only reads recorded
outcomes, so every case here is plain data in, verdict out.
"""
import json
import math
import subprocess
import sys

import pytest

from megacook.ab_test_flow import (
    ABTestError,
    analyse,
    load_records,
    main,
)


def trials(arm, passed, failed, latency=1.0, **extra):
    rows = [{"arm": arm, "passed": True, "latency_seconds": latency, **extra}
            for _ in range(passed)]
    rows += [{"arm": arm, "passed": False, "latency_seconds": latency, **extra}
             for _ in range(failed)]
    return rows


def arm_row(report, arm):
    return next(r for r in report["arms"] if r["arm"] == arm)


# --- core verdicts -------------------------------------------------------

def test_clear_winner_with_enough_samples():
    report = analyse(trials("free/a", 90, 10) + trials("free/b", 60, 40))
    assert report["verdict"] == "winner"
    assert report["winner"] == "free/a"
    assert report["conclusive"] is True
    assert report["reason"] == "significant"
    comp = report["comparison"]
    assert comp["leader"] == "free/a" and comp["runner_up"] == "free/b"
    assert comp["difference"] == pytest.approx(0.30)
    assert comp["p_value"] < 0.05
    a = arm_row(report, "free/a")
    assert (a["samples"], a["successes"], a["failures"]) == (100, 90.0, 10.0)
    assert a["success_rate"] == pytest.approx(0.9)
    lo, hi = a["success_rate_ci"]
    assert lo < 0.9 < hi


def test_thin_samples_are_inconclusive_even_when_lopsided():
    # 5/5 vs 0/5 looks total, but it is five trials: hold.
    report = analyse(trials("a", 5, 0) + trials("b", 0, 5))
    assert report["verdict"] == "hold"
    assert report["winner"] is None
    assert report["conclusive"] is False
    assert report["reason"] == "insufficient_samples"


def test_min_samples_is_configurable_but_still_guards_significance():
    rows = trials("a", 9, 1) + trials("b", 1, 9)
    assert analyse(rows, min_samples=10)["verdict"] == "winner"
    # Same shape, smaller effect: not significant at n=10 each.
    rows = trials("a", 6, 4) + trials("b", 4, 6)
    report = analyse(rows, min_samples=10)
    assert report["verdict"] == "hold"
    assert report["reason"] == "not_significant"


def test_exact_tie_holds_regardless_of_latency():
    rows = trials("fast", 50, 50, latency=0.1) + trials("slow", 50, 50, latency=9.0)
    report = analyse(rows)
    assert report["verdict"] == "hold"
    assert report["reason"] == "tie"
    assert report["winner"] is None
    # Latency is reported, it just never crowns a winner on its own.
    assert arm_row(report, "fast")["latency_seconds"]["p50"] == pytest.approx(0.1)
    assert arm_row(report, "slow")["latency_seconds"]["p50"] == pytest.approx(9.0)


def test_both_perfect_and_both_zero_are_ties_not_crashes():
    for passed, failed in ((40, 0), (0, 40)):
        report = analyse(trials("a", passed, failed) + trials("b", passed, failed))
        assert report["verdict"] == "hold"
        assert report["reason"] == "tie"
        assert report["comparison"]["p_value"] == pytest.approx(1.0)


def test_tiny_effect_holds_even_when_significant():
    # n=100k: 51% vs 50% is significant but below the 5pp effect floor.
    rows = trials("a", 510, 490) + trials("b", 500, 500)
    report = analyse(rows, min_samples=30)
    assert report["comparison"]["p_value"] > 0.05  # sanity: not sig at n=1000
    rows = trials("a", 5200, 4800) + trials("b", 5000, 5000)
    report = analyse(rows)
    assert report["comparison"]["p_value"] < 0.05
    assert report["verdict"] == "hold"
    assert report["reason"] == "effect_too_small"
    # Lowering the floor explicitly lets the same data win.
    assert analyse(rows, min_effect=0.01)["verdict"] == "winner"


def test_zero_samples_and_single_arm_hold():
    for rows, reason in (([], "no_eligible_arms"),
                         (trials("only", 100, 0), "single_arm")):
        report = analyse(rows)
        assert report["verdict"] == "hold"
        assert report["winner"] is None
        assert report["conclusive"] is False
        assert report["reason"] == reason
        assert report["comparison"] is None


def test_arm_with_only_invalid_records_reports_zero_samples():
    rows = [{"arm": "ghost", "passed": "yes"}] + trials("real", 40, 0)
    report = analyse(rows)
    ghost = arm_row(report, "ghost")
    assert ghost["samples"] == 0
    assert ghost["success_rate"] is None
    assert ghost["success_rate_ci"] is None
    assert ghost["latency_seconds"] is None
    assert report["rejected_records"] == 1
    assert report["reason"] == "insufficient_samples"


# --- £0 wall: paid arms excluded, fail closed ----------------------------

def test_paid_arm_is_excluded_and_cannot_win():
    rows = (trials("free/a", 60, 40)
            + trials("paid/b", 100, 0, paid=True)
            + trials("free/c", 55, 45))
    report = analyse(rows)
    assert [r["arm"] for r in report["arms"]] == ["free/a", "free/c"]
    assert report["excluded_arms"] == [
        {"arm": "paid/b", "reason": "paid", "records": 100}]
    assert report["winner"] != "paid/b"


@pytest.mark.parametrize("extra", [
    {"paid": True},
    {"free": False},
    {"cost": 0.01},
    {"cost_gbp": 1},
    {"price_usd": 0.5},
    {"tier": "paid"},
    {"plan": "premium"},
])
def test_every_paid_spelling_excludes_the_arm(extra):
    rows = trials("a", 90, 10) + trials("b", 60, 40, **extra)
    report = analyse(rows)
    assert [r["arm"] for r in report["arms"]] == ["a"]
    assert report["excluded_arms"][0]["arm"] == "b"
    assert report["verdict"] == "hold"  # one eligible arm left


def test_one_paid_record_poisons_the_whole_arm():
    rows = trials("a", 90, 10) + trials("b", 60, 40)
    rows.append({"arm": "b", "passed": True, "cost": 0.01})
    report = analyse(rows)
    assert [r["arm"] for r in report["arms"]] == ["a"]
    assert report["excluded_arms"][0]["reason"] == "paid"


@pytest.mark.parametrize("bad_cost", [math.nan, math.inf, -1.0, "0.01", True])
def test_unverifiable_cost_excludes_arm_fail_closed(bad_cost):
    rows = trials("a", 90, 10) + trials("b", 60, 40, cost=bad_cost)
    report = analyse(rows)
    assert [r["arm"] for r in report["arms"]] == ["a"]
    assert report["excluded_arms"][0]["reason"] == "unverifiable_cost"


def test_explicit_zero_cost_is_free():
    rows = trials("a", 90, 10, cost=0, free=True) + trials("b", 60, 40, cost_gbp=0.0)
    report = analyse(rows)
    assert report["excluded_arms"] == []
    assert report["winner"] == "a"


# --- hostile numerics ----------------------------------------------------

@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1.0, "fast", True])
def test_bad_latency_is_dropped_not_averaged_in(bad):
    rows = trials("a", 40, 0, latency=2.0) + trials("b", 40, 0, latency=2.0)
    rows[0]["latency_seconds"] = bad
    report = analyse(rows)
    a = arm_row(report, "a")
    assert a["samples"] == 40                      # trial still counts
    assert a["latency_seconds"]["count"] == 39     # value does not
    assert a["latency_seconds"]["mean"] == pytest.approx(2.0)
    assert a["invalid_latencies"] == 1
    json.dumps(report, allow_nan=False)            # report is strict JSON


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, 1.5, -0.1, "1", True])
def test_bad_score_record_is_rejected(bad_score):
    rows = [{"arm": "a", "score": bad_score}] + trials("a", 40, 0) + trials("b", 0, 40)
    report = analyse(rows)
    assert report["rejected_records"] == 1
    assert arm_row(report, "a")["samples"] == 40
    json.dumps(report, allow_nan=False)


def test_latency_percentiles_are_deterministic_nearest_rank():
    rows = [{"arm": "a", "passed": True, "latency_ms": ms}
            for ms in (100, 200, 300, 400)]
    rows += trials("b", 4, 0)
    lat = arm_row(analyse(rows, min_samples=1), "a")["latency_seconds"]
    assert lat["count"] == 4
    assert lat["mean"] == pytest.approx(0.25)
    assert lat["p50"] == pytest.approx(0.2)
    assert lat["p95"] == pytest.approx(0.4)
    assert lat["min"] == pytest.approx(0.1) and lat["max"] == pytest.approx(0.4)


# --- recorded-result shapes from quality / evalset -----------------------

def test_quality_store_shape():
    payload = {"scores": {
        "free/a": {"code": [{"score": 1.0, "case_id": f"c{i}"} for i in range(40)]},
        "free/b": {"code": [{"score": 0.0, "case_id": f"c{i}"} for i in range(40)]},
    }, "completed": {}}
    report = analyse(payload)
    assert report["winner"] == "free/a"
    assert arm_row(report, "free/a")["by_category"] == {"code": 40}


def test_run_eval_results_shape_and_skips():
    results = ([{"model": "free/a", "status": "passed", "category": "code"}] * 40
               + [{"model": "free/b", "status": "failed", "category": "code"}] * 40
               + [{"model": "free/b", "status": "skipped_mismatch"}] * 7)
    report = analyse({"results": results})
    assert report["winner"] == "free/a"
    b = arm_row(report, "free/b")
    assert b["samples"] == 40 and b["skipped"] == 7


def test_fractional_scores_count_fractionally():
    rows = [{"arm": "a", "score": 0.5}] * 40 + [{"arm": "b", "score": 0.0}] * 40
    report = analyse(rows)
    assert arm_row(report, "a")["success_rate"] == pytest.approx(0.5)
    assert report["winner"] == "a"


def test_explicit_passed_beats_score():
    rows = [{"arm": "a", "passed": True, "score": 0.0}] * 40
    rows += [{"arm": "b", "passed": False, "score": 1.0}] * 40
    assert analyse(rows)["winner"] == "a"


def test_error_status_is_a_failure_unknown_status_rejected():
    rows = ([{"arm": "a", "status": "error"}] * 40
            + [{"arm": "b", "status": "passed"}] * 40
            + [{"arm": "b", "status": "banana"}])
    report = analyse(rows)
    assert report["winner"] == "b"
    assert report["rejected_records"] == 1


# --- determinism / validation -------------------------------------------

def test_input_order_does_not_change_the_report():
    rows = trials("b", 60, 40, latency=0.3) + trials("a", 90, 10, latency=0.2)
    rows += [{"arm": "a", "passed": True, "latency_seconds": 5.0}]
    assert analyse(rows) == analyse(list(reversed(rows)))


def test_paid_poisoning_is_order_independent():
    rows = (trials("a", 40, 0) + trials("b", 40, 0)
            + [{"arm": "b", "passed": "junk"},
               {"arm": "b", "passed": True, "cost": 1}])
    assert analyse(rows) == analyse(list(reversed(rows)))
    assert analyse(rows)["excluded_arms"] == [
        {"arm": "b", "reason": "paid", "records": 42}]


def test_quality_event_cannot_spoof_its_arm():
    payload = {"scores": {
        "free/a": {"code": [{"score": 1.0, "arm": "free/b"}] * 40},
        "free/b": {"code": [{"score": 0.0}] * 40},
    }}
    assert analyse(payload)["winner"] == "free/a"


def test_more_than_two_arms_uses_bonferroni_guard():
    rows = trials("a", 90, 10) + trials("b", 60, 40) + trials("c", 59, 41)
    report = analyse(rows)
    assert report["winner"] == "a"
    assert report["comparison"]["effective_alpha"] == pytest.approx(0.025)
    assert report["comparison"]["runner_up"] == "b"


@pytest.mark.parametrize("kwargs", [
    {"min_samples": 0}, {"min_samples": True}, {"min_samples": 2.5},
    {"alpha": 0}, {"alpha": 1}, {"alpha": math.nan},
    {"min_effect": -0.1}, {"min_effect": 1.1}, {"min_effect": math.inf},
])
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ABTestError):
        analyse(trials("a", 1, 0), **kwargs)


@pytest.mark.parametrize("payload", [42, "nope", {"bogus": []}, [42], [{"passed": True}]])
def test_malformed_payloads_raise_or_reject(payload):
    if isinstance(payload, list):
        report = analyse(payload)
        assert report["verdict"] == "hold"
        assert report["rejected_records"] == len(payload)
    else:
        with pytest.raises(ABTestError):
            analyse(payload)


def test_arm_names_are_trimmed_and_bounded():
    rows = trials("  a  ", 40, 0) + trials("b", 0, 40)
    assert analyse(rows)["winner"] == "a"
    rows = trials("x" * 500, 40, 0) + trials("b", 0, 40)
    report = analyse(rows)
    assert report["rejected_records"] == 40
    assert report["verdict"] == "hold"


# --- loading + CLI -------------------------------------------------------

def test_load_records_json_and_jsonl_and_strictness(tmp_path):
    rows = trials("a", 2, 0)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(rows))
    assert load_records(p.read_text()) == rows
    jsonl = "\n".join(json.dumps(r) for r in rows)
    assert load_records(jsonl) == rows
    assert load_records("  \n") == []
    with pytest.raises(ABTestError):
        load_records('[{"arm": "a", "score": NaN}]')
    with pytest.raises(ABTestError):
        load_records('[{"arm": "a", "arm": "b", "passed": true}]')
    with pytest.raises(ABTestError):
        load_records("{not json")


def test_cli_json_round_trip(tmp_path, capsys):
    p = tmp_path / "results.jsonl"
    rows = trials("free/a", 90, 10) + trials("free/b", 60, 40)
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert main([str(p), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["winner"] == "free/a"
    assert main([str(p)]) == 0
    assert "winner: free/a" in capsys.readouterr().out


def test_cli_hold_is_success_and_bad_input_is_error(tmp_path, capsys):
    p = tmp_path / "thin.json"
    p.write_text(json.dumps(trials("a", 2, 0) + trials("b", 0, 2)))
    assert main([str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "hold"
    p.write_text("{broken")
    assert main([str(p), "--json"]) == 2
    assert main([str(tmp_path / "missing.json"), "--json"]) == 2
    assert main([str(p), "--min-samples", "0"]) == 2


def test_module_cli_via_python_dash_m(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(trials("a", 90, 10) + trials("b", 60, 40)))
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.ab_test_flow", str(p), "--json"],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["winner"] == "a"
