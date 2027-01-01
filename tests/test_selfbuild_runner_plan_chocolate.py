"""Offline runner dry-run plan: pure preview, no git/worker/tests, no writes.

The existing ``run_job(dry_run=True)`` still creates a worktree, runs the
worker and the gates, and writes checkpoints.  ``runner_plan`` is the missing
preflight: what *would* run, with the prompt withheld (size/hash only) and
environment shown as names only.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from megacook.selfbuild.checkpoint import new_job
from megacook.selfbuild.runner import BuildConfig, build_prompt, runner_plan

SECRET = "sk-live-SECRETVALUE1234567890"
REQUEST = f"Add mul() to calc.py. The key is {SECRET} do not print it."


def make_cfg(tmp_path, **over):
    cfg = BuildConfig(
        repo=tmp_path / "repo",
        base="main",
        base_branch="main",
        work_root=tmp_path / "worktrees",
        test_cmd="python3 -m pytest -q",
        gates=("tests", "gitleaks", "secgate"),
        pr_repo="owner/repo",
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def make_job(**over):
    job = new_job(REQUEST)
    job.update(over)
    return job


def blob(plan):
    return json.dumps(plan, sort_keys=True)


def test_plan_covers_worktree_branch_tests_and_secgate_without_prompt(tmp_path):
    cfg, job = make_cfg(tmp_path), make_job()
    plan = runner_plan(job, cfg, jobs_dir=tmp_path / "jobs")
    assert plan["valid"] is True and plan["blockers"] == []
    assert plan["dry_run"] is True
    assert plan["executes"] is False and plan["writes"] is False
    assert plan["job_id"] == job["id"] and plan["branch"] == job["branch"]
    assert plan["worktree"] == str(tmp_path / "worktrees" / job["id"])
    names = [s["name"] for s in plan["steps"]]
    assert names == ["prepare_worktree", "worker_rounds", "gate:tests",
                     "gate:gitleaks", "gate:secgate", "commit", "push", "open_pr"]
    wt = plan["steps"][0]
    assert wt["argv"][:5] == ["git", "-C", str(tmp_path / "repo"), "worktree", "add"]
    assert job["branch"] in wt["argv"] and plan["worktree"] in wt["argv"]
    sec = plan["steps"][4]
    assert sec["patch"] == str(tmp_path / "jobs" / f"{job['id']}.diff")
    assert sec["argv"][-1] == sec["patch"]
    assert sec["max_artifact_chars"] == cfg.max_artifact_chars
    # Prompt withheld: size/hash only, request text nowhere in the plan.
    prompt = build_prompt(job, 1, None, cfg.test_cmd)
    assert plan["prompt"]["withheld"] is True
    assert plan["prompt"]["chars"] == len(prompt)
    assert plan["prompt"]["sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert SECRET not in blob(plan) and "Add mul" not in blob(plan)


def test_plan_env_is_names_only_and_never_reads_values(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_TEST_SECRET", SECRET)
    plan = runner_plan(make_job(), make_cfg(tmp_path))
    assert SECRET not in blob(plan)
    worker = plan["steps"][1]
    assert worker["env_names"] == ["PATH", "HOME", "TMPDIR", "LANG"]
    tests = plan["steps"][2]
    assert "PYTHONDONTWRITEBYTECODE" in tests["env_names"]
    assert all("=" not in n for s in plan["steps"] for n in s.get("env_names", []))


def test_plan_runs_nothing_and_writes_nothing(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("plan must not execute or write")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(Path, "mkdir", boom)
    monkeypatch.setattr(Path, "write_text", boom)
    cfg, job = make_cfg(tmp_path), make_job()
    before = json.dumps(job, sort_keys=True)
    plan = runner_plan(job, cfg, jobs_dir=tmp_path / "jobs")
    assert plan["valid"] is True
    assert json.dumps(job, sort_keys=True) == before  # job not mutated
    assert not (tmp_path / "worktrees").exists()
    assert not (tmp_path / "jobs").exists()


def test_secret_in_commands_is_redacted(tmp_path):
    cfg = make_cfg(
        tmp_path,
        test_cmd=f"API_KEY={SECRET} pytest --token {SECRET} -q",
        secgate_cmd=("secgate", "--api-key", SECRET, "--file", "{patch}"),
    )
    plan = runner_plan(make_job(), cfg, jobs_dir=tmp_path / "jobs")
    assert SECRET not in blob(plan)
    assert "API_KEY=<redacted>" in plan["steps"][2]["argv"]
    assert "<redacted>" in plan["steps"][4]["argv"]


@pytest.mark.parametrize("field,value", [
    ("id", "../../etc/passwd"),
    ("id", "sb-../../escape"),
    ("branch", "../../main"),
    ("branch", "selfbuild/../main"),
    ("branch", "-evil"),
    ("branch", "main"),
    ("worktree", "/etc"),
    ("worktree", "../../outside"),
    ("repo", "/somewhere/else"),
    ("stage", "bogus"),
    ("status", "bogus"),
    ("rounds", -1),
    ("rounds", True),
    ("max_rounds", 0),
    ("request", ""),
    ("request", None),
    ("request", "x" * 200_001),
    ("last_failure_tail", "x" * 200_001),
])
def test_hostile_job_fields_are_blockers_not_echoed(tmp_path, field, value):
    job = make_job(**{field: value})
    plan = runner_plan(job, make_cfg(tmp_path))
    assert plan["valid"] is False and plan["blockers"] and plan["steps"] == []
    if isinstance(value, str) and len(value) > 3 and value != "main":
        assert value not in blob(plan)  # "main" legitimately appears as base
    if field == "branch":
        assert plan["branch"] is None


def test_malformed_and_huge_jobs_fail_closed(tmp_path):
    cfg = make_cfg(tmp_path)
    for bad in (None, [], "job", 42, {f"k{i}": i for i in range(500)}):
        plan = runner_plan(bad, cfg)
        assert plan["valid"] is False and plan["steps"] == []
    job = make_job(changed_files=["x"] * 100_000, events=[{}] * 100_000)
    plan = runner_plan(job, cfg)
    assert plan["valid"] is False  # oversized collections refused, not walked
    assert SECRET not in blob(plan)


def test_unknown_gate_and_protected_base_are_blockers(tmp_path):
    plan = runner_plan(make_job(), make_cfg(tmp_path, gates=("tests", SECRET)))
    assert plan["valid"] is False and SECRET not in blob(plan)
    plan = runner_plan(make_job(branch="trunk"),
                       make_cfg(tmp_path, base_branch="trunk"))
    assert plan["valid"] is False


def test_terminal_job_plans_no_steps_and_no_pr_repo_omits_pr(tmp_path):
    plan = runner_plan(make_job(status="done", stage="done"), make_cfg(tmp_path))
    assert plan["valid"] is True and plan["steps"] == []
    plan = runner_plan(make_job(), make_cfg(tmp_path, pr_repo=None))
    assert [s["name"] for s in plan["steps"]][-1] == "commit"
    assert plan["steps"][-1]["note"]  # explains no push/PR configured


def test_resumed_job_plans_from_its_stage(tmp_path):
    cfg = make_cfg(tmp_path)
    job = make_job(stage="built", rounds=1, max_rounds=3,
                   worktree=str(tmp_path / "worktrees" / make_job()["id"]))
    plan = runner_plan(job, cfg)
    assert plan["valid"] is True
    assert [s["name"] for s in plan["steps"]][0] == "gate:tests"
    assert plan["rounds_remaining"] == 2


def test_more_secret_shapes_and_unencodable_request(tmp_path):
    cfg = make_cfg(tmp_path, test_cmd=(
        f"pytest --token={SECRET} -H 'Authorization: Bearer {SECRET}'"))
    plan = runner_plan(make_job(), cfg)
    assert SECRET not in blob(plan)
    plan = runner_plan(make_job(request="bad \ud800 surrogate"), make_cfg(tmp_path))
    assert plan["valid"] is False and plan["steps"] == []
