"""vibe build pool bounds + poisoned resume state fail closed (#378).

The parallel task-wave pool must reject absurd bounds before touching
anything, and a malformed/planted ``build-state.json`` must raise
``VibeBuildError`` -- never crash raw, hang, or be trusted.
"""
import json
import os
import subprocess
import threading
from types import SimpleNamespace

import pytest

from megacook.vibe import build as vibe_build
from megacook.vibe.build import VibeBuildError, build_plan, build_status
from megacook.vibe.dag import parallel_waves
from megacook.vibe.spec import render_spec_md


def git(repo, *args, check=True):
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, timeout=60)
    if check and proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr}")
    return proc


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@localhost")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("base\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "base")
    return repo


def make_plan(tmp_path):
    plan = tmp_path / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    tasks = [{"id": "T-1", "title": "Build T-1", "files": ["a.txt"],
              "depends_on": [], "test": "tests/test_app.py::test_1",
              "acceptance": ["AC-1"], "hard": False}]
    spec = {
        "title": "Widget", "summary": "A widget.", "goals": ["Build it"],
        "non_goals": [], "requirements": ["It works"], "stack": "python",
        "approach": "Small files.", "plan_steps": ["Build each task"],
        "implementation": {"conventions": [],
                           "files": [{"path": "a.txt", "purpose": "a.txt"}]},
        "converge": ["All checks pass"],
        "acceptance": [{"id": "AC-1", "statement": "T-1 is done.",
                        "tests": ["tests/test_app.py::test_1"]}],
    }
    waves = parallel_waves(tasks)
    (plan / "02-spec.json").write_text(json.dumps(spec, indent=2))
    (plan / "dag.json").write_text(json.dumps({"tasks": tasks, "waves": waves}, indent=2))
    (plan / "spec.md").write_text(render_spec_md(spec, tasks, waves))
    (plan / "dag.md").write_text("# dag\n")
    return plan


class Worker:
    sandbox = True

    def __init__(self, ok=True):
        self.ok = ok
        self.calls = 0

    def run_with_failover(self, prompt, *, workdir, rotate=0):
        self.calls += 1
        if not self.ok:
            return SimpleNamespace(ok=False, model="scripted", error="nope")
        (workdir / "a.txt").write_text("built\n")
        return SimpleNamespace(ok=True, model="scripted", error=None)


def ok_tests(worktree, test_id):
    return {"ok": True, "rc": 0, "output_tail": "1 passed"}


def build(plan, repo, worker, tests=ok_tests, **kw):
    kw.setdefault("sandbox_check", lambda: True)
    kw.setdefault("kill_switch_check", lambda: False)
    return build_plan(plan, repo, worker, test_runner=tests, **kw)


def branches(repo):
    return git(repo, "branch", "--format=%(refname:short)").stdout.split()


# --------------------------------------------------------------------- bounds

def _invalid_bounds(tmp_path, match, **kw):
    # Empty plan dir + missing repo: bounds validation must fire first, with
    # a message naming the bound. On main these fall through to plan/repo
    # validation (different message) or build for real, so this fails fast
    # there without a full git build per case.
    plan = tmp_path / "plan"
    plan.mkdir()
    worker = Worker()
    with pytest.raises(VibeBuildError, match=match):
        build(plan, tmp_path / "no-repo", worker, **kw)
    assert worker.calls == 0
    assert not (plan / "build-state.json").exists()


@pytest.mark.parametrize("value", [0, -1, 65, 10 ** 9, 2.5, True, "2", None,
                                   float("inf")])
def test_invalid_max_parallel_rejected_before_anything(tmp_path, value):
    _invalid_bounds(tmp_path, "max_parallel must be an integer", max_parallel=value)


@pytest.mark.parametrize("value", [-1, 11, 10 ** 6, 1.5, True, "1",
                                   float("nan"), float("inf"), None])
def test_invalid_retries_rejected_before_anything(tmp_path, value):
    _invalid_bounds(tmp_path, "retries must be an integer", retries=value)


@pytest.mark.parametrize("value", [0, -5, float("nan"), float("inf"),
                                   float("-inf"), 604801, 10 ** 400, "900",
                                   True, None])
def test_invalid_test_timeout_rejected_before_anything(tmp_path, value):
    _invalid_bounds(tmp_path, "test_timeout must be", test_timeout=value)


def test_nan_max_parallel_rejected_by_validator():
    # Direct validator check: on main, NaN reaching ThreadPoolExecutor hangs,
    # so do not drive it through build_plan in the proof run.
    validate = vibe_build._validate_pool_bounds
    with pytest.raises(VibeBuildError):
        validate(float("nan"), 1, 900.0)


def test_boundary_bounds_still_build(tmp_path):
    repo, plan, worker = make_repo(tmp_path), make_plan(tmp_path), Worker()
    report = build(plan, repo, worker, max_parallel=64, retries=10,
                   test_timeout=604800)
    assert report["status"] == "passed" and worker.calls == 1


# ------------------------------------------------------------------ state file

MALFORMED_STATES = [
    "[]",
    '"running"',
    '{"tasks": []}',
    '{"tasks": {"T-1": "completed"}}',
    '{"tasks": {"T-1": {"status": "completed", "attempts": "0"}}}',
    '{"tasks": {"T-1": {"status": "completed", "attempts": -1}}}',
    '{"tasks": {"T-1": {"status": "completed", "attempts": true}}}',
    '{"tasks": {"T-1": {"status": "completed", "attempts": 1.5}}}',
    '{"tasks": {"T-1": {"status": "completed", "attempts": 1000001}}}',
    '{"tasks": {"T-1": {"status": 123}}}',
    '{"tasks": {"T-1": {"status": "bogus"}}}',
    '{"tasks": {"T-1": {"status": "completed", "integrated_commit": 123}}}',
    '{"tasks": {"T-1": {"status": "completed", "changed": "a.txt"}}}',
    '{"status": 123, "tasks": {}}',
    '{"repo": 123, "tasks": {}}',
    '{"recovered_interrupted": "T-1", "tasks": {}}',
    '{"status": "running", "status": "passed", "tasks": {}}',  # duplicate key
    '{"tasks": {"T-1": {"status": "pending", "attempts": NaN}}}',
    '{"tasks": {"T-1": {"status": "pending", "attempts": Infinity}}}',
    '{"pad": 1e999, "tasks": {}}',
    '{"tasks": ' + "[" * 5000 + "]" * 5000 + "}",
]


@pytest.mark.parametrize("payload", MALFORMED_STATES)
def test_malformed_state_fails_closed_in_status(tmp_path, payload):
    plan = make_plan(tmp_path)
    (plan / "build-state.json").write_text(payload)
    with pytest.raises(VibeBuildError):
        build_status(plan)


def test_non_utf8_and_oversized_state_fail_closed(tmp_path):
    plan = make_plan(tmp_path)
    (plan / "build-state.json").write_bytes(b'{"tasks": {}}\xff')
    with pytest.raises(VibeBuildError):
        build_status(plan)
    pad = "x" * (8 * 1024 * 1024 + 1)
    (plan / "build-state.json").write_text(json.dumps({"pad": pad, "tasks": {}}))
    with pytest.raises(VibeBuildError):
        build_status(plan)


def test_symlinked_and_hardlinked_state_refused(tmp_path):
    plan = make_plan(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text('{"status": "passed", "tasks": {}}')
    (plan / "build-state.json").symlink_to(outside)
    with pytest.raises(VibeBuildError):
        build_status(plan)
    assert outside.read_text() == '{"status": "passed", "tasks": {}}'
    (plan / "build-state.json").unlink()
    os.link(outside, plan / "build-state.json")
    with pytest.raises(VibeBuildError):
        build_status(plan)


def test_fifo_state_does_not_hang(tmp_path):
    plan = make_plan(tmp_path)
    os.mkfifo(plan / "build-state.json")
    outcome = {}

    def run():
        try:
            build_status(plan)
            outcome["result"] = "returned"
        except BaseException as e:  # noqa: BLE001 - recorded for assertion
            outcome["result"] = type(e).__name__

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "build_status blocked on a FIFO state file"
    assert outcome["result"] == "VibeBuildError"


def test_malformed_state_refuses_build_before_worker(tmp_path):
    repo, plan, worker = make_repo(tmp_path), make_plan(tmp_path), Worker()
    (plan / "build-state.json").write_text('{"tasks": {"T-1": {"attempts": "x"}}}')
    with pytest.raises(VibeBuildError):
        build(plan, repo, worker)
    assert worker.calls == 0
    assert branches(repo) == ["main"]


def test_valid_state_resumes_without_rerunning(tmp_path):
    repo, plan, worker = make_repo(tmp_path), make_plan(tmp_path), Worker()
    assert build(plan, repo, worker)["status"] == "passed"
    assert build_status(plan)["status"] == "passed"
    assert build(plan, repo, worker)["status"] == "passed"
    assert worker.calls == 1


def test_state_writes_are_fsynced(tmp_path, monkeypatch):
    repo, plan, worker = make_repo(tmp_path), make_plan(tmp_path), Worker()
    fsyncs = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: fsyncs.append(fd) or real_fsync(fd))
    assert build(plan, repo, worker)["status"] == "passed"
    assert len(fsyncs) >= 2  # state/report file + directory


# ------------------------------------------------------------ test-runner shape

def test_non_dict_test_result_fails_task_cleanly(tmp_path):
    repo, plan, worker = make_repo(tmp_path), make_plan(tmp_path), Worker()
    report = build(plan, repo, worker, tests=lambda wt, tid: "nope", retries=0)
    assert report["status"] == "failed"
    assert report["tasks"]["T-1"]["status"] == "failed"


def test_non_dict_acceptance_result_fails_check_cleanly(tmp_path):
    repo, plan, worker = make_repo(tmp_path), make_plan(tmp_path), Worker()
    calls = {"n": 0}

    def flaky(worktree, test_id):
        calls["n"] += 1
        return ok_tests(worktree, test_id) if calls["n"] == 1 else None

    report = build(plan, repo, worker, tests=flaky, retries=0)
    assert report["status"] == "failed"
    assert report["acceptance"]["AC-1"]["ok"] is False
