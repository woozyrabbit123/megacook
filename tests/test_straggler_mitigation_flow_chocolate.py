"""Offline straggler mitigation planner (chocolate).

Composes store.ranking latency shapes, remote_queue lease shapes and
routing candidates into a speculative-duplicate plan.  Pure/offline:
it never kills a live lease, never duplicates onto unproven capacity,
never flags unknown timings, and keeps private jobs local-only.
"""
import json
import math
import subprocess
import sys

import pytest

from megacook.straggler_mitigation_flow import plan_stragglers, main

NOW = 1_000_000.0


def job(**kw):
    base = {
        "id": "job-1", "state": "leased", "provider": "slowprov",
        "model": "slowprov/m1", "elapsed_seconds": 120.0,
        "lease": {"lease_id": "l-1", "node": "rig-a", "worker_id": "w1",
                  "lease_until_ts": NOW + 300},
        "prompt": "SECRET PROMPT TEXT",
    }
    base.update(kw)
    return base


def latency(**kw):
    base = {"model": "slowprov/m1", "provider": "slowprov", "id": "m1",
            "p50_latency_seconds": 10.0, "p95_latency_seconds": 30.0,
            "requests": 50}
    base.update(kw)
    return base


def cand(**kw):
    base = {"provider": "fastprov", "id": "m2", "idle_slots": 2,
            "available": True, "quota_remaining": 10, "quota_cost": 1,
            "p50_latency_seconds": 8.0, "p95_latency_seconds": 20.0,
            "requests": 40}
    base.update(kw)
    return base


def payload(**kw):
    base = {"now_ts": NOW, "jobs": [job()], "latency": [latency()],
            "candidates": [cand()]}
    base.update(kw)
    return base


def test_tail_job_planned_on_proven_free_capacity():
    out = plan_stragglers(payload())
    assert out["counts"] == {"jobs": 1, "stragglers": 1, "plans": 1,
                             "quota_cost_total": 1}
    (plan,) = out["plans"]
    assert plan["job_id"] == "job-1"
    assert plan["action"] == "speculative_duplicate"
    assert plan["copy_provider"] == "fastprov"
    assert plan["copy_model"] == "m2"
    assert plan["tail_ratio"] == 12.0  # elapsed / p50
    assert plan["expected_saving_seconds"] > 0
    assert plan["quota_cost"] == 1
    assert "SECRET" not in json.dumps(out)  # ids/counts only


def test_cancel_rule_never_kills_live_lease():
    (plan,) = plan_stragglers(payload())["plans"]
    rule = plan["cancel_rule"]
    assert plan["kill_live_lease"] is False
    assert rule["winner"] == "first_finisher"
    assert rule["if_original_finishes_first"] == "cancel_copy"
    assert rule["if_copy_finishes_first"] == "cancel_original"
    assert rule["cancel_timing"] == "only_after_winner_finishes"
    assert rule["kill_live_lease"] is False


def test_not_tail_no_plan():
    out = plan_stragglers(payload(jobs=[job(elapsed_seconds=25.0)]))
    assert out["plans"] == [] and out["counts"]["stragglers"] == 0
    assert out["skipped"]["not_tail"] == 1
    # Past p95 but not 2x p50 is not a tail either.
    out = plan_stragglers(payload(
        jobs=[job(elapsed_seconds=35.0)],
        latency=[latency(p50_latency_seconds=20.0)]))
    assert out["plans"] == [] and out["skipped"]["not_tail"] == 1


@pytest.mark.parametrize("lat", [
    latency(p50_latency_seconds=None),
    latency(p95_latency_seconds=None),
    latency(p50_latency_seconds=0),
    latency(p95_latency_seconds=5.0),          # p95 < p50: malformed shape
    latency(requests=2),                        # too few samples to trust
    latency(requests=None),
    latency(p50_latency_seconds=float("nan")),
    latency(p50_latency_seconds=True),
])
def test_unknown_or_untrusted_timings_never_flagged(lat):
    out = plan_stragglers(payload(latency=[lat]))
    assert out["plans"] == [] and out["counts"]["stragglers"] == 0
    assert out["skipped"]["unknown_timing"] == 1


def test_unknown_elapsed_never_flagged():
    j = job()
    del j["elapsed_seconds"]
    out = plan_stragglers(payload(jobs=[j]))
    assert out["plans"] == [] and out["skipped"]["unknown_timing"] == 1
    out = plan_stragglers(payload(jobs=[job(elapsed_seconds=float("inf"))]))
    assert out["plans"] == [] and out["skipped"]["unknown_timing"] == 1
    out = plan_stragglers(payload(jobs=[job(elapsed_seconds=True)]))
    assert out["plans"] == [] and out["skipped"]["unknown_timing"] == 1


def test_elapsed_derived_from_started_ts():
    j = job(started_ts=NOW - 120)
    del j["elapsed_seconds"]
    assert len(plan_stragglers(payload(jobs=[j]))["plans"]) == 1


@pytest.mark.parametrize("mut", [
    {"state": "pending"},
    {"state": "done"},
    {"lease": {"lease_id": "l-1", "lease_until_ts": NOW - 1}},  # expired
    {"lease": None},
    {"lease": {"lease_id": "l-1"}},                              # unknown expiry
    {"speculative_copy_id": "job-1-copy"},                       # already copied
])
def test_only_live_leased_uncopied_jobs_planned(mut):
    out = plan_stragglers(payload(jobs=[job(**mut)]))
    assert out["plans"] == []


@pytest.mark.parametrize("c", [
    cand(idle_slots=0),
    cand(idle_slots=None),
    cand(idle_slots=True),
    cand(available=False),
    cand(quota_remaining=0),
    cand(quota_remaining=None),        # unproven quota for a remote provider
    cand(provider="slowprov"),          # same (slow) provider as original
    cand(p50_latency_seconds=None, requests=None),
])
def test_unproven_capacity_never_used(c):
    out = plan_stragglers(payload(candidates=[c]))
    assert out["plans"] == []
    assert out["counts"]["stragglers"] == 1
    assert out["skipped"]["no_proven_free_capacity"] == 1


def test_private_job_local_only():
    private = job(private=True)
    out = plan_stragglers(payload(jobs=[private]))
    assert out["plans"] == []  # fastprov is remote
    local = cand(provider="local", id="qwen", local_only=True,
                 quota_remaining=None)
    out = plan_stragglers(payload(jobs=[private], candidates=[cand(), local]))
    (plan,) = out["plans"]
    assert plan["copy_provider"] == "local"
    assert plan["private_local_only"] is True


def test_saving_must_beat_quota_and_minimum():
    # Copy expected to take ~as long as the original's expected remainder.
    slow_copy = cand(p50_latency_seconds=100.0, p95_latency_seconds=200.0)
    out = plan_stragglers(payload(candidates=[slow_copy]))
    assert out["plans"] == []
    assert out["skipped"]["saving_too_small"] == 1


def test_idle_slots_and_quota_budget_cap_allocation():
    jobs = [job(id=f"job-{i}", elapsed_seconds=120.0 + i) for i in range(4)]
    for j in jobs:
        j["lease"] = {"lease_id": "l-" + j["id"], "lease_until_ts": NOW + 300}
    out = plan_stragglers(payload(jobs=jobs, candidates=[cand(idle_slots=2)]))
    assert out["counts"]["plans"] == 2  # idle slots consumed
    # Highest saving (longest elapsed) first.
    assert [p["job_id"] for p in out["plans"]] == ["job-3", "job-2"]
    out = plan_stragglers(payload(
        jobs=jobs, candidates=[cand(idle_slots=9)],
        policy={"max_copies": 1, "quota_budget": 5}))
    assert out["counts"]["plans"] == 1
    out = plan_stragglers(payload(
        jobs=jobs, candidates=[cand(idle_slots=9, quota_cost=3)],
        policy={"quota_budget": 5}))
    assert out["counts"]["plans"] == 1
    assert out["counts"]["quota_cost_total"] == 3


def test_malformed_entries_skipped_not_fatal():
    out = plan_stragglers(payload(
        jobs=[None, "x", {"id": 5}, job(id="x" * 500), job()],
        latency=[None, latency()], candidates=[None, cand()]))
    assert [p["job_id"] for p in out["plans"]] == ["job-1"]
    assert out["skipped"]["malformed"] >= 3


@pytest.mark.parametrize("bad", [
    None, [], "x", 5, {}, {"now_ts": NOW},
    {"now_ts": float("nan"), "jobs": [], "latency": [], "candidates": []},
    {"now_ts": True, "jobs": [], "latency": [], "candidates": []},
    {"now_ts": NOW, "jobs": {}, "latency": [], "candidates": []},
    {"now_ts": NOW, "jobs": [job()] * 1001, "latency": [], "candidates": []},
    {"now_ts": NOW, "jobs": [], "latency": [], "candidates": [],
     "policy": {"max_copies": -1}},
    {"now_ts": NOW, "jobs": [], "latency": [], "candidates": [],
     "policy": {"tail_factor": float("inf")}},
])
def test_top_level_malformed_fails_closed(bad):
    with pytest.raises(ValueError):
        plan_stragglers(bad)


def test_duplicate_job_ids_planned_once():
    out = plan_stragglers(payload(jobs=[job(), job()]))
    assert out["counts"]["plans"] == 1
    assert out["skipped"]["malformed"] == 1


def run_cli(stdin_text, *args):
    return subprocess.run(
        [sys.executable, "-m", "megacook.straggler_mitigation_flow", *args],
        input=stdin_text, capture_output=True, text=True, timeout=30)


def test_cli_json_stdin():
    proc = run_cli(json.dumps(payload()), "--json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["counts"]["plans"] == 1


@pytest.mark.parametrize("text,args", [
    ("not json", ("--json",)),
    ('{"now_ts": NaN, "jobs": [], "latency": [], "candidates": []}', ("--json",)),
    ('{"now_ts": 1, "now_ts": 2, "jobs": [], "latency": [], "candidates": []}',
     ("--json",)),
    ("{}", ("--json",)),
    (json.dumps(payload()), ()),            # --json required
    (json.dumps(payload()), ("--bogus",)),
    ("x" * (1024 * 1024 + 1), ("--json",)),
])
def test_cli_malformed_exit2(text, args):
    proc = run_cli(text, *args)
    assert proc.returncode == 2
    assert "SECRET" not in proc.stdout + proc.stderr


def test_main_returns_2_on_bad_input(monkeypatch, capsys):
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert main(["--json"]) == 2


def test_huge_ints_and_duplicate_candidates_fail_closed():
    out = plan_stragglers(payload(jobs=[job(elapsed_seconds=10 ** 400)]))
    assert out["plans"] == [] and out["skipped"]["unknown_timing"] == 1
    with pytest.raises(ValueError):
        plan_stragglers(payload(now_ts=10 ** 400))
    jobs = [job(id=f"job-{i}") for i in range(3)]
    for j in jobs:
        j["lease"] = {"lease_id": "l-" + j["id"], "lease_until_ts": NOW + 300}
    out = plan_stragglers(payload(
        jobs=jobs, candidates=[cand(idle_slots=1), cand(idle_slots=1)]))
    assert out["counts"]["plans"] == 1  # same slots not counted twice
    bad = cand(p50_latency_seconds="fast")
    out = plan_stragglers(payload(
        candidates=[bad],
        latency=[latency(), latency(model="fastprov/m2", provider="fastprov",
                                   id="m2")]))
    assert out["plans"] == []
