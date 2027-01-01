"""Fail-closed validation for the eval/compare.py keep/revert gate.

Malformed rows or a malformed --tol must be INVALID (exit 2), never KEEP
and never a traceback. Well-formed fixtures keep their verdicts.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

COMPARE = Path(__file__).resolve().parent.parent / "eval" / "compare.py"
SUITE = "a" * 64


def row(label, tid="t00", **over):
    r = {
        "ts": "2027-01-01T00:00:00Z",
        "run_id": label,
        "rep": 1,
        "suite_sha256": SUITE,
        "task_id": tid,
        "kind": "app",
        "builder": "synthetic",
        "subject_ref": None,
        "pass": True,
        "pass_rate": 1.0,
        "checks": {"passed": 3, "total": 3},
        "tests": {"passed": 6, "total": 6},
        "time_s": 10.0,
        "tokens": {"total": 1000},
        "failing_checks": [],
        "errors": [],
    }
    r.update(over)
    return r


def pair(after_over=None, before_over=None, tids=("t00", "t01")):
    rows = [row("before", t, **(before_over or {})) for t in tids]
    rows += [row("after", t, **(after_over or {})) for t in tids]
    return rows


def run_gate(tmp_path, rows, args=("--before", "before", "--after", "after")):
    path = tmp_path / "results.jsonl"
    if isinstance(rows, bytes):
        path.write_bytes(rows)
    else:
        path.write_text(
            "".join(
                (r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows
            ),
            encoding="utf-8",
        )
    proc = subprocess.run(
        [sys.executable, str(COMPARE), "--results", str(path), "--json", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    try:
        data = json.loads(proc.stdout)
    except Exception:
        data = {}
    return proc.returncode, data, proc.stdout + proc.stderr


def assert_invalid(tmp_path, rows, args=("--before", "before", "--after", "after")):
    rc, data, out = run_gate(tmp_path, rows, args)
    assert rc == 2, out
    assert data.get("decision") == "INVALID", out
    assert data.get("problems"), out


# --- malformed metrics in the after block must not flip the gate to KEEP ---

@pytest.mark.parametrize(
    "over",
    [
        {"pass_rate": float("nan"), "time_s": -5.0},  # the reported KEEP
        {"pass_rate": float("inf")},
        {"pass_rate": float("-inf")},
        {"pass_rate": -0.1},
        {"pass_rate": 1.1},
        {"pass_rate": True},
        {"pass_rate": "1.0"},
        {"pass_rate": None},
        {"time_s": -5.0},
        {"time_s": float("nan")},
        {"time_s": float("inf")},
        {"time_s": True},
        {"time_s": "8"},
        {"tokens": {"total": -1}},
        {"tokens": {"total": float("nan")}},
        {"tokens": {"total": float("inf")}},
        {"tokens": {"total": "800"}},
        {"tokens": {"total": True}},
        {"tokens": {}},
        {"tokens": [800]},
        {"tokens": 800},
        {"checks": {"passed": 4, "total": 3}},
        {"checks": {"passed": -1, "total": 3}},
        {"checks": {"passed": True, "total": 3}},
        {"checks": {"passed": "3", "total": 3}},
        {"checks": {"passed": 3}},
        {"checks": [3, 3]},
        {"tests": {"passed": 7, "total": 6}},
        {"tests": {"passed": 0, "total": -6}},
        {"pass": "yes"},
        {"pass": 1},
        {"pass": None},
        {"failing_checks": [123]},
        {"failing_checks": "x"},
        {"errors": [{"boom": 1}]},
        {"errors": "boom"},
        {"time_s": 1e308},
        {"tokens": {"total": 1e308}},
        {"checks": {"passed": 10**20, "total": 10**20}},
        {"rep": 0},
        {"rep": -1},
        {"rep": "1"},
        {"rep": True},
    ],
)
def test_malformed_after_metrics_invalid(tmp_path, over):
    assert_invalid(tmp_path, pair(after_over=over))


@pytest.mark.parametrize("field", ["pass_rate", "pass", "task_id", "suite_sha256"])
def test_missing_required_field_invalid(tmp_path, field):
    rows = pair()
    del rows[-1][field]
    assert_invalid(tmp_path, rows)


@pytest.mark.parametrize("tid", [123, "", None, ["t00"]])
def test_bad_task_id_invalid(tmp_path, tid):
    assert_invalid(tmp_path, pair(after_over={"task_id": tid}))


@pytest.mark.parametrize("bad", [[1, 2], "row", 42, None, True])
def test_non_dict_row_invalid(tmp_path, bad):
    rows = pair()
    rows.insert(2, bad)  # inside the after block
    assert_invalid(tmp_path, rows)


def test_non_dict_row_elsewhere_invalid(tmp_path):
    assert_invalid(tmp_path, pair() + [[1, 2]])


@pytest.mark.parametrize("bad_run_id", [123, "", None])
def test_bad_run_id_invalid(tmp_path, bad_run_id):
    rows = pair()
    rows.append(row("other"))
    rows[-1]["run_id"] = bad_run_id
    assert_invalid(tmp_path, rows)


def test_missing_run_id_invalid(tmp_path):
    rows = pair()
    del rows[0]["run_id"]
    assert_invalid(tmp_path, rows)


def test_invalid_json_line_invalid(tmp_path):
    assert_invalid(tmp_path, pair() + ["{not json"])


def test_non_utf8_file_invalid(tmp_path):
    assert_invalid(tmp_path, b'{"run_id": "before"}\n\xff\xfe\n')


# --- suite honesty: missing/empty/mixed hash is not "same suite" ---

def test_missing_suite_both_sides_invalid(tmp_path):
    rows = pair()
    for r in rows:
        del r["suite_sha256"]
    # faster after rows would KEEP on main via None == None
    for r in rows[2:]:
        r["time_s"] = 5.0
    assert_invalid(tmp_path, rows)


@pytest.mark.parametrize("sha", ["", None, 123, ["x"]])
def test_bad_suite_hash_invalid(tmp_path, sha):
    assert_invalid(tmp_path, pair(after_over={"suite_sha256": sha}))


def test_mixed_suite_within_block_invalid(tmp_path):
    rows = pair()
    rows[-1]["suite_sha256"] = "b" * 64
    assert_invalid(tmp_path, rows)


def test_suite_mismatch_invalid(tmp_path):
    assert_invalid(tmp_path, pair(after_over={"suite_sha256": "b" * 64}))


# --- reps must match, within a block and across sides ---

def test_unequal_reps_within_block_invalid(tmp_path):
    rows = pair()
    rows.append(row("after", "t00"))  # t00 twice, t01 once, contiguous block
    assert_invalid(tmp_path, rows)


def test_unequal_reps_across_sides_invalid(tmp_path):
    rows = [row("before", "t00"), row("before", "t01")]
    rows += [row("after", t) for t in ("t00", "t01", "t00", "t01")]
    assert_invalid(tmp_path, rows)


def test_task_set_mismatch_invalid(tmp_path):
    rows = pair(tids=("t00", "t01"))[:2] + [row("after", "t00"), row("after", "t02")]
    assert_invalid(tmp_path, rows)


def test_missing_label_invalid(tmp_path):
    assert_invalid(tmp_path, pair()[:2])


# --- --tol must be finite in [0, 1) ---

@pytest.mark.parametrize("tol", ["-0.5", "nan", "inf", "-inf", "1", "1.5"])
def test_bad_tol_invalid(tmp_path, tol):
    # after is 10% slower: negative tol made this KEEP on main
    rows = pair(after_over={"time_s": 11.0})
    assert_invalid(
        tmp_path, rows, ("--before", "before", "--after", "after", f"--tol={tol}")
    )


@pytest.mark.parametrize("tol", ["0", "0.02", "0.999"])
def test_good_tol_accepted(tmp_path, tol):
    rc, data, out = run_gate(
        tmp_path,
        pair(after_over={"time_s": 11.0}),
        ("--before", "before", "--after", "after", f"--tol={tol}"),
    )
    assert rc == 1 and data["decision"] == "REVERT", out


# --- well-formed fixtures keep their verdicts ---

def test_keep_pass_rate_rose(tmp_path):
    rows = pair(before_over={"pass_rate": 0.5, "pass": False})
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 0 and data["decision"] == "KEEP", out


def test_revert_pass_rate_fell(tmp_path):
    rows = pair(after_over={"pass_rate": 0.5, "pass": False, "time_s": 1.0})
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 1 and data["decision"] == "REVERT", out


def test_keep_time_dropped(tmp_path):
    rc, data, out = run_gate(tmp_path, pair(after_over={"time_s": 8.0}))
    assert rc == 0 and data["decision"] == "KEEP", out


def test_revert_nothing_dropped(tmp_path):
    rc, data, out = run_gate(tmp_path, pair())
    assert rc == 1 and data["decision"] == "REVERT", out


def test_tokens_unmeasured_time_drop_keeps(tmp_path):
    rows = pair(before_over={"tokens": None}, after_over={"tokens": None, "time_s": 8.0})
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 0 and data["decision"] == "KEEP", out
    assert data["deltas"]["tokens_comparable"] is False


def test_time_unmeasured_tokens_drop_keeps(tmp_path):
    rows = pair(
        before_over={"time_s": None},
        after_over={"time_s": None, "tokens": {"total": 800}},
    )
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 0 and data["decision"] == "KEEP", out


def test_equal_reps_tokens_per_run_not_divided_by_reps(tmp_path):
    rows = [row("before", t) for t in ("t00", "t01", "t00", "t01")]
    rows += [
        row("after", t, tokens={"total": 800}) for t in ("t00", "t01", "t00", "t01")
    ]
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 0 and data["decision"] == "KEEP", out
    # per-task mean 1000 over 2 tasks = 2000 tokens per run, reps or not
    assert data["before"]["tokens_per_run"] == 2000
    assert data["after"]["tokens_per_run"] == 1600


def test_variant_mode_verdicts(tmp_path):
    rows = [row("a", t) for t in ("t00", "t01")]
    rows += [row("b", t, time_s=8.0) for t in ("t00", "t01")]
    rc, data, out = run_gate(tmp_path, rows, ("--a", "a", "--b", "b"))
    assert rc == 1 and data["decision"] == "PREFER_B", out
    rows = [row("a", t) for t in ("t00", "t01")] + [row("b", t) for t in ("t00", "t01")]
    rc, data, out = run_gate(tmp_path, rows, ("--a", "a", "--b", "b"))
    assert rc == 0 and data["decision"] == "TIE", out


def test_variant_malformed_invalid(tmp_path):
    rows = [row("a", t) for t in ("t00", "t01")]
    rows += [row("b", t, pass_rate=float("nan"), time_s=-1.0) for t in ("t00", "t01")]
    assert_invalid(tmp_path, rows, ("--a", "a", "--b", "b"))


def test_unrelated_legacy_row_does_not_poison_gate(tmp_path):
    # Metric validation applies to the compared blocks; a structurally sound
    # row under another label (even with legacy metrics) is not the input.
    legacy = row("old", "t00", pass_rate="legacy", suite_sha256=None)
    rows = [legacy] + pair(after_over={"time_s": 8.0})
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 0 and data["decision"] == "KEEP", out


def test_short_suite_label_accepted(tmp_path):
    # eval/selftest.py fixtures use suite_sha256="sha-1"; non-empty is enough.
    rows = pair(before_over={"suite_sha256": "sha-1"},
                after_over={"suite_sha256": "sha-1", "time_s": 8.0})
    rc, data, out = run_gate(tmp_path, rows)
    assert rc == 0 and data["decision"] == "KEEP", out



def test_huge_int_literal_invalid(tmp_path):
    # 400-digit int: math.isfinite() would OverflowError without a guard.
    rows = pair()
    rows[-1] = json.dumps(rows[-1]).replace('"pass_rate": 1.0', '"pass_rate": 1' + "0" * 400)
    assert_invalid(tmp_path, rows)


def test_oversized_line_invalid(tmp_path):
    rows = pair()
    rows.append('{"run_id": "x", "pad": "' + "y" * (8 * 1024 * 1024) + '"}')
    assert_invalid(tmp_path, rows)
