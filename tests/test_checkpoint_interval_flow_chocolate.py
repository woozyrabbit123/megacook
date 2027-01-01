"""Chocolate: optimal checkpoint interval planner (Young/Daly)."""
import io
import json
import math
import subprocess
import sys

import pytest

from megacook.checkpoint_interval_flow import (
    derive_mtbf,
    main,
    overhead_at,
    plan_checkpoint_intervals,
)

HISTORY = [
    {"ts": 0, "kind": "heartbeat"},
    {"ts": 36000, "kind": "store"},
    {"ts": 72000, "kind": "heartbeat"},
]


def base(**over):
    payload = {
        "job_classes": [{
            "name": "long", "checkpoint_cost_seconds": 10,
            "checkpoint_size_bytes": 1_000_000, "live_jobs": 2,
            "restart_cost_seconds": 30, "current_interval_seconds": 3600,
            "retained_checkpoints": 3,
        }],
        "failure_history": list(HISTORY),
        "checkpoints": [{
            "version": 1, "job_id": "j1", "status": "running",
            "job_class": "long", "created_at": 0, "updated_at": 10,
            "heartbeat_at": 10, "steps": 5, "resume_count": 1,
        }],
    }
    payload.update(over)
    return payload


def rec(plan, name="long"):
    return next(r for r in plan["recommendations"] if r["name"] == name)


def test_young_interval_and_mtbf_from_history():
    plan = plan_checkpoint_intervals(base())
    assert plan["mtbf"]["mtbf_seconds"] == 36000
    assert plan["mtbf"]["source"] == "failure_history"
    assert plan["mtbf"]["failure_count"] == 3
    r = rec(plan)
    assert r["status"] == "ok"
    assert r["young_interval_seconds"] == pytest.approx(math.sqrt(2 * 10 * 36000), rel=1e-6)
    # Daly restart-adjusted: sqrt(2*C*(M+R)) - C
    assert r["daly_interval_seconds"] == pytest.approx(
        math.sqrt(2 * 10 * 36030) - 10, rel=1e-6)
    assert r["recommended_interval_seconds"] == r["daly_interval_seconds"]
    assert r["expected_lost_work_seconds_per_failure"] == pytest.approx(
        r["recommended_interval_seconds"] / 2, rel=1e-6)
    assert r["skip_live_checkpoint"] is False
    assert r["live_jobs"] == 2  # max(explicit 2, 1 live checkpoint)


def test_overhead_curve_minimum_near_optimum():
    r = rec(plan_checkpoint_intervals(base()))
    curve = r["overhead_curve"]
    assert [c["multiplier"] for c in curve] == [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    totals = [c["total_overhead_fraction"] for c in curve]
    assert totals[3] == min(totals)
    assert curve[0]["checkpoint_overhead_fraction"] > curve[3]["checkpoint_overhead_fraction"]
    assert curve[-1]["expected_lost_work_seconds_per_failure"] > \
        curve[3]["expected_lost_work_seconds_per_failure"]
    # current 3600s vs ~839s optimum: too rare, costlier than optimum
    assert r["current"]["verdict"] == "too_rare"
    assert r["current"]["total_overhead_fraction"] > r["total_overhead_fraction"]


def test_overhead_at_formula():
    o = overhead_at(1000, checkpoint_cost_seconds=10, mtbf_seconds=36000)
    assert o["checkpoint_overhead_fraction"] == pytest.approx(0.01)
    assert o["failure_overhead_fraction"] == pytest.approx(1000 / 72000)
    assert o["expected_lost_work_seconds_per_failure"] == 500


def test_unknown_mtbf_never_guessed_live_never_skipped():
    plan = plan_checkpoint_intervals(base(failure_history=[{"ts": 5, "kind": "store"}]))
    assert plan["mtbf"]["mtbf_seconds"] is None
    r = rec(plan)
    assert r["status"] == "unknown"
    assert r["recommended_interval_seconds"] is None
    assert "mtbf" in r["unknown"]
    assert r["skip_live_checkpoint"] is False
    assert r["checkpoint_action"] == "checkpoint_now_and_measure"


def test_unknown_cost_never_guessed():
    payload = base()
    del payload["job_classes"][0]["checkpoint_cost_seconds"]
    r = rec(plan_checkpoint_intervals(payload))
    assert r["status"] == "unknown" and "checkpoint_cost_seconds" in r["unknown"]
    assert r["recommended_interval_seconds"] is None
    assert r["skip_live_checkpoint"] is False


def test_explicit_mtbf_and_per_class_override():
    payload = base(mtbf_seconds=10000)
    payload["job_classes"].append({
        "name": "cheap", "checkpoint_cost_seconds": 1, "mtbf_seconds": 40000,
        "live_jobs": 1})
    plan = plan_checkpoint_intervals(payload)
    assert plan["mtbf"]["source"] == "explicit"
    assert rec(plan)["young_interval_seconds"] == pytest.approx(math.sqrt(200000), rel=1e-6)
    assert rec(plan, "cheap")["mtbf_seconds"] == 40000
    assert rec(plan, "cheap")["mtbf_source"] == "job_class"
    # no restart cost -> Daly unknown, Young recommended
    assert rec(plan, "cheap")["daly_interval_seconds"] is None
    assert rec(plan, "cheap")["recommended_interval_seconds"] == \
        rec(plan, "cheap")["young_interval_seconds"]


def test_derive_mtbf_needs_two_distinct_failures():
    assert derive_mtbf([])["mtbf_seconds"] is None
    assert derive_mtbf([100])["mtbf_seconds"] is None
    assert derive_mtbf([100, 100])["mtbf_seconds"] is None  # same instant deduped
    d = derive_mtbf([300, 100, 200])  # unsorted numeric form
    assert d["mtbf_seconds"] == 100 and d["failure_count"] == 3


def test_disk_write_budget_floors_interval():
    # 2 live jobs * 1MB per checkpoint; budget 1MB/hour -> interval >= 7200s
    plan = plan_checkpoint_intervals(base(
        disk={"write_budget_bytes_per_hour": 1_000_000, "free_bytes": 10**12}))
    r = rec(plan)
    assert r["disk_interval_floor_seconds"] == 7200
    assert r["recommended_interval_seconds"] == 7200
    assert "disk_write_budget" in r["clamped_by"]
    assert r["skip_live_checkpoint"] is False


def test_disk_retained_budget_reduces_retention_not_live_checkpoint():
    # retained 3*1MB*2 jobs = 6MB > 3MB budget -> keep 1 per live job
    plan = plan_checkpoint_intervals(base(disk={"budget_bytes": 3_000_000}))
    r = rec(plan)
    assert r["retained_checkpoints_recommended"] == 1
    assert plan["disk"]["status"] == "retention_reduced"
    # even 1 per live job (2MB) over a 1MB budget: exceeded, still checkpoint
    plan2 = plan_checkpoint_intervals(base(disk={"budget_bytes": 1_000_000}))
    r2 = rec(plan2)
    assert plan2["disk"]["status"] == "exceeded"
    assert r2["retained_checkpoints_recommended"] == 1
    assert r2["skip_live_checkpoint"] is False
    assert r2["recommended_interval_seconds"] is not None


def test_disk_unknown_size_flagged_not_guessed():
    payload = base(disk={"budget_bytes": 1000, "write_budget_bytes_per_hour": 1000})
    del payload["job_classes"][0]["checkpoint_size_bytes"]
    r = rec(plan_checkpoint_intervals(payload))
    assert r["disk_interval_floor_seconds"] is None
    assert "checkpoint_size_bytes" in r["unknown"]


def test_min_max_clamps():
    r = rec(plan_checkpoint_intervals(base(min_interval_seconds=3600)))
    assert r["recommended_interval_seconds"] == 3600
    assert "min_interval" in r["clamped_by"]
    r2 = rec(plan_checkpoint_intervals(base(max_interval_seconds=300)))
    assert r2["recommended_interval_seconds"] == 300
    assert "max_interval" in r2["clamped_by"]


def test_classes_derived_from_checkpoints_only():
    plan = plan_checkpoint_intervals({
        "checkpoints": [
            {"version": 1, "job_id": "a", "status": "running", "model": "m1"},
            {"version": 1, "job_id": "b", "status": "done", "model": "m1"},
            {"version": 1, "job_id": "c", "status": "claimed", "model": "m2"},
        ],
        "failure_history": HISTORY,
    })
    assert plan["checkpoints"]["live"] == 2
    assert plan["checkpoints"]["by_status"]["done"] == 1
    m1 = rec(plan, "m1")
    assert m1["live_jobs"] == 1 and m1["status"] == "unknown"  # cost unknown
    assert m1["skip_live_checkpoint"] is False


def test_terminal_only_class_needs_no_checkpoint():
    payload = base()
    payload["job_classes"][0]["live_jobs"] = 0
    payload["checkpoints"] = [{"version": 1, "job_id": "j1", "status": "done",
                                "job_class": "long"}]
    r = rec(plan_checkpoint_intervals(payload))
    assert r["checkpoint_action"] == "no_live_checkpoint"
    assert r["skip_live_checkpoint"] is False


@pytest.mark.parametrize("mutate", [
    lambda p: p["job_classes"][0].update(checkpoint_cost_seconds=True),
    lambda p: p["job_classes"][0].update(checkpoint_cost_seconds=float("nan")),
    lambda p: p["job_classes"][0].update(checkpoint_cost_seconds=0),
    lambda p: p["job_classes"][0].update(checkpoint_cost_seconds="10"),
    lambda p: p["job_classes"][0].update(live_jobs=True),
    lambda p: p["job_classes"][0].update(live_jobs=-1),
    lambda p: p["job_classes"][0].update(typo_cost=10),
    lambda p: p.update(mtbf_seconds=float("inf")),
    lambda p: p.update(min_interval_seconds=100, max_interval_seconds=50),
    lambda p: p["failure_history"].append({"ts": True, "kind": "store"}),
    lambda p: p["failure_history"].append({"ts": 1, "kind": "bogus"}),
    lambda p: p["checkpoints"][0].update(status="bogus"),
    lambda p: p["checkpoints"][0].update(version=2),
    lambda p: p.update(disk={"budget_bytes": -1}),
    lambda p: p.update(unknown_top=1),
    lambda p: p["job_classes"].append(dict(p["job_classes"][0])),  # dup name
])
def test_hostile_inputs_fail_closed(mutate):
    payload = base()
    mutate(payload)
    with pytest.raises(ValueError):
        plan_checkpoint_intervals(payload)


def test_caps():
    with pytest.raises(ValueError):
        plan_checkpoint_intervals({"job_classes": [
            {"name": f"c{i}", "checkpoint_cost_seconds": 1} for i in range(1001)]})
    with pytest.raises(ValueError):
        plan_checkpoint_intervals(base(failure_history=list(range(10001))))
    with pytest.raises(ValueError):
        plan_checkpoint_intervals({})
    with pytest.raises(ValueError):
        plan_checkpoint_intervals([])


def run_cli(text, argv=("--json",)):
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), stdin=io.StringIO(text), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_json_stdin():
    code, out, _ = run_cli(json.dumps(base()))
    assert code == 0
    assert json.loads(out)["recommendations"][0]["status"] == "ok"


@pytest.mark.parametrize("text", [
    "", "not json", "[]", '{"job_classes": [], "job_classes": []}',
    '{"mtbf_seconds": NaN}', '{"mtbf_seconds": Infinity}',
    '{"job_classes": [{"name": "x", "checkpoint_cost_seconds": true}]}',
])
def test_cli_invalid_exit2_no_traceback(text):
    code, out, err = run_cli(text)
    assert code == 2 and "Traceback" not in err and out == ""


def test_cli_oversized_stdin_exit2():
    code, _, err = run_cli(" " * (1024 * 1024 + 1))
    assert code == 2 and "Traceback" not in err


def test_cli_module_entrypoint():
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.checkpoint_interval_flow", "--json"],
        input=json.dumps(base()), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["mtbf"]["mtbf_seconds"] == 36000


def test_disk_budget_shared_across_classes_not_double_spent():
    payload = base(disk={"budget_bytes": 4_000_000,
                         "write_budget_bytes_per_hour": 2_000_000})
    payload["job_classes"].append({
        "name": "other", "checkpoint_cost_seconds": 10,
        "checkpoint_size_bytes": 1_000_000, "live_jobs": 2,
        "retained_checkpoints": 3})
    plan = plan_checkpoint_intervals(payload)
    # aggregate round = 4MB; write budget 2MB/h -> common floor 7200s
    assert all(r["disk_interval_floor_seconds"] == 7200
               for r in plan["recommendations"])
    # retained footprints together must fit 4MB (min 1/live job = 4MB total)
    assert sum(r["retained_footprint_bytes"] for r in plan["recommendations"]) <= 4_000_000


def test_zero_write_budget_exceeded_but_live_checkpoint_kept():
    plan = plan_checkpoint_intervals(base(
        disk={"write_budget_bytes_per_hour": 0}))
    r = rec(plan)
    assert plan["disk"]["status"] == "exceeded"
    assert r["skip_live_checkpoint"] is False
    assert r["recommended_interval_seconds"] is not None


def test_long_model_name_derived_class_does_not_crash():
    plan = plan_checkpoint_intervals({
        "checkpoints": [{"version": 1, "job_id": "a", "status": "running",
                         "model": "m" * 300}],
        "failure_history": HISTORY})
    assert plan["recommendations"][0]["live_jobs"] == 1
