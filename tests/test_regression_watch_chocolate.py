"""Offline regression watch: quality history + evalset/routing categories."""
import json
import subprocess
import sys

import pytest

from megacook.regression_watch import (
    RegressionWatchError,
    analyse,
    classify_category,
    load_history,
    main,
)

NOW = 1_700_000_000.0
DAY = 86400.0


def ev(score, days_ago, catastrophic=False):
    e = {"ts": NOW - days_ago * DAY, "score": score, "source": "eval"}
    if catastrophic:
        e["catastrophic"] = True
    return e


def history():
    return {"version": 1, "scores": {
        # severe drop in a decision routing class
        "prov/bad": {"security": [ev(1.0, 20)] * 6 + [ev(0.0, 1, True)] * 6},
        # moderate drop in code
        "prov/mid": {"code": [ev(1.0, 20)] * 5 + [ev(0.7, 1)] * 5},
        # stable
        "prov/ok": {"reasoning": [ev(0.9, 20)] * 5 + [ev(0.88, 1)] * 5},
        # thin recent sample: huge apparent drop, must NOT be quarantined
        "prov/thin": {"code": [ev(1.0, 20)] * 6 + [ev(0.0, 1)] * 2},
        # evalset category, improving
        "prov/up": {"code_fix": [ev(0.4, 20)] * 5 + [ev(0.95, 1)] * 5},
        # no recent data
        "prov/stale": {"chat": [ev(1.0, 20)] * 6},
    }}


def row(report, model, category):
    return next(r for r in report["verdicts"]
                if r["model"] == model and r["category"] == category)


def test_verdicts_and_thin_sample_guard():
    report = analyse(history(), now=NOW)
    assert report["executes_nothing"] is True
    assert row(report, "prov/bad", "security")["verdict"] == "degraded_severe"
    assert row(report, "prov/mid", "code")["verdict"] == "degraded"
    assert row(report, "prov/ok", "reasoning")["verdict"] == "stable"
    assert row(report, "prov/up", "code_fix")["verdict"] == "improving"
    thin = row(report, "prov/thin", "code")
    assert thin["verdict"] == "insufficient_data"
    assert thin["thin_sample"] is True
    assert thin["suggested_action"] == "collect_more_samples"
    assert row(report, "prov/stale", "chat")["verdict"] == "no_recent_data"
    assert report["summary"]["degraded_severe"] == 1
    assert report["summary"]["insufficient_data"] == 1


def test_quarantine_order_severe_decision_class_first_thin_excluded():
    report = analyse(history(), now=NOW)
    order = report["suggested_order"]
    assert [(o["model"], o["category"]) for o in order] == [
        ("prov/bad", "security"), ("prov/mid", "code")]
    assert order[0]["rank"] == 1
    assert order[0]["suggested_action"] == "suggest_rollback_or_quarantine"
    assert order[1]["suggested_action"] == "suggest_quarantine_for_category"
    assert all(o["suggestion_only"] is True for o in order)
    assert "prov/thin" not in {o["model"] for o in order}


def test_category_classification_composes_evalset_and_routing():
    assert classify_category("security")["kind"] == "routing_class"
    assert classify_category("security")["decision_class"] is True
    fix = classify_category("code_fix")
    assert fix["kind"] == "evalset_category"
    assert fix["routing_class"] == "code"
    assert classify_category("coding")["category"] == "code"  # quality alias
    assert classify_category("tool_calling")["kind"] == "quality_category"
    unknown = classify_category("mystery_class")
    assert unknown["kind"] == "unknown" and unknown["known"] is False
    # unknown categories are still reported, never silently dropped
    report = analyse({"scores": {"m": {"mystery_class":
                                        [ev(1, 20)] * 5 + [ev(0, 1)] * 5}}},
                      now=NOW)
    assert row(report, "m", "mystery_class")["known_category"] is False


def test_malformed_events_ignored_and_counted_not_credited():
    data = {"scores": {"m": {"code": [
        ev(1.0, 20), ev(1.0, 20), ev(1.0, 20), ev(1.0, 20), ev(1.0, 20),
        {"ts": NOW - DAY, "score": True},          # bool is not a score
        {"ts": NOW - DAY, "score": float("nan")},
        {"ts": NOW - DAY, "score": 7},             # out of range
        {"ts": NOW + 30 * DAY, "score": 0.0},      # future
        {"score": 0.0}, "junk",
        ev(1.0, 1), ev(1.0, 1), ev(1.0, 1), ev(1.0, 1), ev(1.0, 1),
    ]}}}
    report = analyse(data, now=NOW)
    r = row(report, "m", "code")
    assert r["verdict"] == "stable"
    assert r["ignored_events"] == 6
    assert r["recent"]["samples"] == 5


def test_watch_band_and_catastrophic_rate():
    data = {"scores": {"m": {"tool_calling":
                              [ev(1.0, 20)] * 10
                              + [ev(0.85, 1, catastrophic=True)] * 5
                              + [ev(0.85, 1)] * 5}}}
    r = row(analyse(data, now=NOW), "m", "tool_calling")
    assert r["verdict"] == "watch"
    assert r["recent"]["catastrophic_rate"] == 0.5
    assert r["suggested_action"] == "monitor_and_remeasure"


def test_invalid_parameters_fail_closed():
    for kwargs in ({"min_samples": 0}, {"min_samples": True},
                   {"recent_days": 0}, {"recent_days": float("inf")},
                   {"baseline_days": -1}, {"drop_threshold": 0},
                   {"drop_threshold": 0.5, "severe_threshold": 0.4},
                   {"now": float("nan")}):
        with pytest.raises(RegressionWatchError):
            analyse(history(), **{"now": NOW, **kwargs})
    with pytest.raises(RegressionWatchError):
        analyse(["not", "a", "dict"], now=NOW)
    with pytest.raises(RegressionWatchError):
        analyse({"scores": []}, now=NOW)


def test_load_history_and_cli_json(tmp_path, capsys):
    path = tmp_path / "quality.json"
    path.write_text(json.dumps(history()))
    assert load_history(path)["scores"].keys() == history()["scores"].keys()
    assert main([str(path), "--json", "--now", str(NOW)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "megacook.regression_watch/1"
    assert report["suggested_order"][0]["model"] == "prov/bad"
    # human output mentions suggestion-only nature
    assert main([str(path), "--now", str(NOW)]) == 0
    assert "executes nothing" in capsys.readouterr().out


def test_cli_missing_and_corrupt_file(tmp_path, capsys):
    assert main([str(tmp_path / "nope.json"), "--json"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert main([str(bad), "--json"]) == 2
    assert "error" in capsys.readouterr().err.lower()


def test_alias_buckets_merge_and_empty_history():
    # coding/code are one bucket: split spellings cannot dodge the guard
    data = {"scores": {"m": {"coding": [ev(1.0, 20)] * 3,
                              "code": [ev(1.0, 20)] * 2 + [ev(0.0, 1)] * 5}}}
    report = analyse(data, now=NOW)
    assert len(report["verdicts"]) == 1
    assert row(report, "m", "code")["verdict"] == "degraded_severe"
    empty = analyse({"scores": {}}, now=NOW)
    assert empty["verdicts"] == [] and empty["suggested_order"] == []


def test_module_cli_entrypoint_and_no_execution_surface(tmp_path):
    path = tmp_path / "quality.json"
    path.write_text(json.dumps(history()))
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.regression_watch", str(path),
         "--json", "--now", str(NOW)],
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["executes_nothing"] is True
    # The watch must not gain an execution/network/write surface.
    import megacook.regression_watch as rw
    src = open(rw.__file__, encoding="utf-8").read()
    for banned in ("subprocess", "urllib", "socket", "os.system",
                   "write_text", "atomic_write"):
        assert banned not in src
