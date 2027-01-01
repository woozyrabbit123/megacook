"""Huge-int / malformed-numeric answers must fail claims, not crash the grader.

verify() documents "Never raises for a bad answer"; ok=False is a grader
error and run_council refuses to record the whole scoreboard row. A model
answer is untrusted JSON (arbitrary-precision ints) and b01/b02 candidate
code is untrusted, so every numeric conversion of answer/candidate data
must fail closed as a failed claim instead.
"""
from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council import common, verify  # noqa: E402

HUGE = 10**400  # JSON-reachable (401 digits, under the 4300-digit parse limit)


def _task(tid):
    return common.load_task(tid)


# --------------------------------------------------------------------------
# r01 ranking_scores: float(10**400) raised raw OverflowError -> ok=False


@pytest.mark.parametrize("bad", [HUGE, -HUGE, True, float("inf"), float("nan"), "1e999"])
def test_ranking_huge_or_nonfinite_score_fails_claim_not_grader(bad):
    task = _task("r01-ranking-score")
    answer = copy.deepcopy(task["oracle"])
    answer["alpha"] = bad
    res = verify.verify(task, answer)
    assert res["ok"] is True, res
    assert res["claims"][0]["survived"] is False
    assert res["score"] < 1.0


def test_ranking_valid_numeric_string_still_scores():
    task = _task("r01-ranking-score")
    answer = {"alpha": "0.6352", "beta": "0.8321", "winner": "beta"}
    assert verify.verify(task, answer)["score"] == 1.0


@pytest.mark.parametrize("bad", [HUGE, -HUGE, True, float("inf"), float("nan"), "1e999", "nan"])
def test_answer_key_ranking_rejects_huge_or_nonfinite(bad):
    task = _task("r01-ranking-score")
    answer = copy.deepcopy(task["oracle"])
    answer["alpha"] = bad
    assert verify.answer_key(task, answer) is None


def test_answer_key_ranking_valid_unchanged():
    task = _task("r01-ranking-score")
    assert verify.answer_key(task, task["oracle"]) is not None
    assert verify.answer_key(task, task["oracle"]) != verify.answer_key(task, task["wrong"])


# --------------------------------------------------------------------------
# b01 TAP summary: candidate JS can print a fake "# tests <5000 digits>"


def test_tap_summary_huge_test_count_does_not_crash():
    tests, ok, bad = verify._tap_summary("# tests " + "9" * 5000 + "\nok 1 - x\nnot ok 2 - y\n")
    assert tests is None
    assert ok == ["x"] and bad == ["y"]


def test_tap_summary_normal_count_unchanged():
    tests, ok, bad = verify._tap_summary("# tests 3\nok 1 - x\n")
    assert tests == 3 and ok == ["x"] and bad == []


# --------------------------------------------------------------------------
# b02 behaviour runner: candidate return values are untrusted


def _run_b02_locally(monkeypatch, answer):
    """verify_bug_py_behaviour with the sandbox replaced by a local exec of
    the exact runner argv (bwrap may be unavailable; the runner code under
    test is identical)."""
    def fake_run_sandboxed(host_root, argv, *, sandbox_cwd="/work", env=None, timeout=30):
        local = [a.replace("/work/", str(host_root) + "/") if isinstance(a, str) else a
                 for a in argv]
        return subprocess.run(local, cwd=str(host_root), capture_output=True,
                              text=True, timeout=timeout)
    monkeypatch.setattr(verify, "_run_sandboxed", fake_run_sandboxed)
    return verify.verify(_task("b02-day-window-flipped-guard"), answer)


def _b02_answer(ret):
    return {"line": 11,
            "old": "    return boundary(today), boundary(today + timedelta(days=1))",
            "new": f"    return {ret}"}


@pytest.mark.parametrize("ret", [
    "(10**400, 10**400)", "(-(10**400), 10**400)", "(10**5000, 10**5000)",
    "(float('inf'), float('inf'))", "(float('nan'), float('nan'))",
    "(1e308, 1e308)", "('x', 'y')", "(True, True)", "(None, None)",
])
def test_b02_invalid_window_bounds_fail_claims_not_grader(monkeypatch, ret):
    res = _run_b02_locally(monkeypatch, _b02_answer(ret))
    assert res["ok"] is True, res
    assert res["score"] == 0.0
    assert all(not c["survived"] for c in res["claims"])


def test_b02_oracle_still_passes_via_runner(monkeypatch):
    task = _task("b02-day-window-flipped-guard")
    res = _run_b02_locally(monkeypatch, task["oracle"])
    assert res["ok"] is True and res["score"] == 1.0, res


@pytest.mark.parametrize("ret", [(HUGE, HUGE), (float("inf"), float("inf")),
                                 (float("nan"), float("nan")), ("x", "y"), (True, True)])
def test_day_window_checks_host_copy_rejects_invalid_bounds(ret):
    task = _task("b02-day-window-flipped-guard")
    checks = task["verify"]["params"]["checks"]
    out = verify._day_window_checks(lambda *a: ret, checks)
    assert all(ok is False for _ch, ok, _detail in out)
