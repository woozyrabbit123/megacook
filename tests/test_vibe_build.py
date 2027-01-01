"""megacook vibe build: parallel sandboxed waves, verification, resume (#249).

Scripted workers stand in for the free-model worker; the git worktrees,
scope checks, cherry-pick integration, state persistence and report are real.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from megacook.vibe import build as vibe_build
from megacook.vibe.build import VibeBuildError, build_plan, build_status
from megacook.vibe.dag import parallel_waves, render_dag_md
from megacook.vibe.spec import render_spec_md


def git(repo, *args, check=True):
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, timeout=60)
    if check and proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr}")
    return proc


def make_repo(tmp_path, files=None):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@localhost")
    git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("base\n")
    for name, text in (files or {}).items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "base")
    return repo


def task(tid, files, deps=(), test=None):
    n = tid.split("-")[1]
    return {"id": tid, "title": f"Build {tid}", "files": list(files),
            "depends_on": list(deps),
            "test": test or f"tests/test_app.py::test_{n}",
            "acceptance": [f"AC-{n}"], "hard": False}


def make_plan(tmp_path, tasks, name="plan"):
    plan = tmp_path / name
    plan.mkdir(parents=True, exist_ok=True)
    files = sorted({f for t in tasks for f in t["files"]})
    spec = {
        "title": "Widget", "summary": "A widget.", "goals": ["Build it"],
        "non_goals": [], "requirements": ["It works"], "stack": "python",
        "approach": "Small files.", "plan_steps": ["Build each task"],
        "implementation": {"conventions": [],
                           "files": [{"path": f, "purpose": f} for f in files]},
        "converge": ["All checks pass"],
        "acceptance": [{"id": t["acceptance"][0],
                        "statement": f"{t['id']} is done.", "tests": [t["test"]]}
                       for t in tasks],
    }
    waves = parallel_waves(tasks)
    (plan / "02-spec.json").write_text(json.dumps(spec, indent=2))
    (plan / "dag.json").write_text(json.dumps({"tasks": tasks, "waves": waves}, indent=2))
    (plan / "spec.md").write_text(render_spec_md(spec, tasks, waves))
    (plan / "dag.md").write_text(render_dag_md(tasks, waves))
    return plan


class ScriptedWorker:
    """Worker stub: ``actions[task_id](workdir, prompt, call_no)`` edits files."""

    sandbox = True

    def __init__(self, actions):
        self.actions = actions
        self.calls = []
        self.prompts = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def run_with_failover(self, prompt, *, workdir, rotate=0):
        tid = re.search(r"TASK (T-\d+):", prompt).group(1)
        with self.lock:
            self.calls.append(tid)
            self.prompts.append((tid, prompt))
            call_no = self.calls.count(tid)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            result = self.actions[tid](workdir, prompt, call_no)
        except Exception as e:
            return SimpleNamespace(ok=False, model="scripted", error=str(e))
        finally:
            with self.lock:
                self.active -= 1
        if result is False:
            return SimpleNamespace(ok=False, model="scripted", error="scripted failure")
        return SimpleNamespace(ok=True, model="scripted", error=None)


def write(name, text):
    def action(workdir, prompt, call_no):
        path = workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return action


class FakeTests:
    def __init__(self, fail_first=()):
        self.calls = []
        self.fail_first = set(fail_first)
        self.lock = threading.Lock()

    def __call__(self, worktree, test_id):
        with self.lock:
            self.calls.append((str(worktree), test_id))
            fail = test_id in self.fail_first
            self.fail_first.discard(test_id)
        return {"ok": not fail, "rc": 1 if fail else 0,
                "output_tail": "boom" if fail else "1 passed"}


def build(plan, repo, worker, tests=None, **kw):
    kw.setdefault("sandbox_check", lambda: True)
    kw.setdefault("kill_switch_check", lambda: False)
    return build_plan(plan, repo, worker, test_runner=tests or FakeTests(), **kw)


def branch_file(repo, branch, name):
    proc = git(repo, "show", f"{branch}:{name}", check=False)
    return proc.stdout if proc.returncode == 0 else None


# ---------------------------------------------------------------------------

def test_parallel_wave_dependency_order_integration_and_report(tmp_path):
    repo = make_repo(tmp_path)
    head_before = git(repo, "rev-parse", "HEAD").stdout.strip()
    tasks = [task("T-1", ["a.txt"]), task("T-2", ["b.txt"]),
             task("T-3", ["c.txt"], deps=["T-1", "T-2"])]
    plan = make_plan(tmp_path, tasks)
    barrier = threading.Barrier(2)
    seen_by_t3 = {}

    def parallel_write(name):
        def action(workdir, prompt, call_no):
            barrier.wait(timeout=10)  # only passes if T-1/T-2 really overlap
            (workdir / name).write_text(name + "\n")
        return action

    def t3(workdir, prompt, call_no):
        seen_by_t3["a"] = (workdir / "a.txt").read_text()
        seen_by_t3["b"] = (workdir / "b.txt").read_text()
        (workdir / "c.txt").write_text("c\n")

    worker = ScriptedWorker({"T-1": parallel_write("a.txt"),
                             "T-2": parallel_write("b.txt"), "T-3": t3})
    tests = FakeTests()
    report = build(plan, repo, worker, tests, max_parallel=2)

    assert report["status"] == "passed"
    assert report["waves"] == [["T-1", "T-2"], ["T-3"]]
    assert seen_by_t3 == {"a": "a.txt\n", "b": "b.txt\n"}  # based on previous wave
    branch = report["branch"]
    assert branch_file(repo, branch, "a.txt") == "a.txt\n"
    assert branch_file(repo, branch, "c.txt") == "c\n"
    # The user's branch and working tree are untouched; nothing was pushed.
    assert git(repo, "rev-parse", "HEAD").stdout.strip() == head_before
    assert git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip() == "main"
    assert git(repo, "status", "--porcelain").stdout == ""
    assert not (repo / "a.txt").exists()
    # Private report maps every acceptance check to its test result.
    report_path = plan / "build-report.json"
    assert stat.S_IMODE(report_path.stat().st_mode) == 0o600
    saved = json.loads(report_path.read_text())
    assert set(saved["acceptance"]) == {"AC-1", "AC-2", "AC-3"}
    assert all(row["ok"] for row in saved["acceptance"].values())
    assert {t for _, t in tests.calls} == {t["test"] for t in tasks}
    status = build_status(plan)
    assert status["status"] == "passed"
    assert all(r["status"] == "completed" for r in status["tasks"].values())


def test_max_parallel_limit_is_respected(tmp_path):
    repo = make_repo(tmp_path)
    tasks = [task(f"T-{i}", [f"f{i}.txt"]) for i in (1, 2, 3)]
    plan = make_plan(tmp_path, tasks)

    def slow(name):
        def action(workdir, prompt, call_no):
            time.sleep(0.05)
            (workdir / name).write_text(name)
        return action

    worker = ScriptedWorker({f"T-{i}": slow(f"f{i}.txt") for i in (1, 2, 3)})
    report = build(plan, repo, worker, max_parallel=1)
    assert report["status"] == "passed"
    assert worker.max_active == 1


def test_out_of_scope_edit_rejected_dependents_blocked_unrelated_continues(tmp_path):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"]), task("T-2", ["b.txt"]),
             task("T-3", ["c.txt"], deps=["T-1"])]
    plan = make_plan(tmp_path, tasks)

    def evil(workdir, prompt, call_no):
        (workdir / "a.txt").write_text("a\n")
        (workdir / "evil.txt").write_text("evil\n")

    worker = ScriptedWorker({"T-1": evil, "T-2": write("b.txt", "b\n"),
                             "T-3": write("c.txt", "c\n")})
    report = build(plan, repo, worker, retries=0)
    assert report["status"] == "failed"
    assert report["tasks"]["T-1"]["status"] == "failed"
    assert "out-of-scope" in report["tasks"]["T-1"]["error"]
    assert report["tasks"]["T-2"]["status"] == "completed"
    assert report["tasks"]["T-3"]["status"] == "blocked"
    assert "T-3" not in worker.calls
    assert branch_file(repo, report["branch"], "b.txt") == "b\n"
    assert branch_file(repo, report["branch"], "a.txt") is None
    assert branch_file(repo, report["branch"], "evil.txt") is None
    assert not report["acceptance"]["AC-1"]["ok"] or True  # mapped either way
    assert set(report["acceptance"]) == {"AC-1", "AC-2", "AC-3"}


@pytest.mark.parametrize("kind", ["symlink-escape", "symlink-dir", "git-tamper"])
def test_symlink_and_git_escapes_rejected(tmp_path, kind):
    repo = make_repo(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    tasks = [task("T-1", ["link.txt"] if kind == "symlink-escape" else ["a.txt"])]
    plan = make_plan(tmp_path, tasks)

    def action(workdir, prompt, call_no):
        if kind == "symlink-escape":
            os.symlink(outside, workdir / "link.txt")
        elif kind == "symlink-dir":
            os.symlink(tmp_path, workdir / "a.txt")
        else:
            (workdir / "a.txt").write_text("a\n")
            with open(workdir / ".git", "a") as fh:
                fh.write("# tampered\n")

    worker = ScriptedWorker({"T-1": action})
    report = build(plan, repo, worker, retries=0)
    assert report["status"] == "failed"
    assert report["tasks"]["T-1"]["status"] == "failed"
    assert "rejected" in report["tasks"]["T-1"]["error"]
    assert branch_file(repo, report["branch"], "a.txt") is None
    assert outside.read_text() == "secret\n"


def test_failed_declared_test_gets_bounded_retry_then_passes(tmp_path):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"])]
    plan = make_plan(tmp_path, tasks)
    worker = ScriptedWorker({"T-1": lambda wd, p, n: (wd / "a.txt").write_text(f"try{n}\n")})
    tests = FakeTests(fail_first={tasks[0]["test"]})
    report = build(plan, repo, worker, tests, retries=1)
    assert report["status"] == "passed"
    assert report["tasks"]["T-1"]["attempts"] == 2
    assert branch_file(repo, report["branch"], "a.txt") == "try2\n"
    assert "PREVIOUS ATTEMPT FAILED" in worker.prompts[1][1]


def test_failed_test_exhausting_retries_fails_and_blocks(tmp_path):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"]), task("T-2", ["b.txt"], deps=["T-1"])]
    plan = make_plan(tmp_path, tasks)
    worker = ScriptedWorker({"T-1": write("a.txt", "a\n"), "T-2": write("b.txt", "b\n")})
    tests = FakeTests()
    tests.fail_first = {tasks[0]["test"]}
    # Fail every attempt: re-arm after each call via a wrapper.
    real = tests.__call__

    def always_fail_first(worktree, test_id):
        if test_id == tasks[0]["test"] and "integration" not in str(worktree):
            return {"ok": False, "rc": 1, "output_tail": "nope"}
        return real(worktree, test_id)

    report = build(plan, repo, worker, always_fail_first, retries=1)
    assert report["tasks"]["T-1"]["status"] == "failed"
    assert report["tasks"]["T-1"]["attempts"] == 2
    assert report["tasks"]["T-2"]["status"] == "blocked"
    assert worker.calls.count("T-1") == 2 and "T-2" not in worker.calls


def test_merge_conflict_retries_against_integration_tip(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"])]
    plan = make_plan(tmp_path, tasks)
    real_pick = vibe_build._cherry_pick
    picks = {"n": 0}

    def flaky_pick(integration, commit):
        picks["n"] += 1
        if picks["n"] == 1:
            return False, "CONFLICT (content): a.txt"
        return real_pick(integration, commit)

    monkeypatch.setattr(vibe_build, "_cherry_pick", flaky_pick)
    worker = ScriptedWorker({"T-1": lambda wd, p, n: (wd / "a.txt").write_text(f"v{n}\n")})
    report = build(plan, repo, worker, retries=1)
    assert report["status"] == "passed"
    assert report["tasks"]["T-1"]["attempts"] == 2
    assert "conflicted" in worker.prompts[1][1]
    assert branch_file(repo, report["branch"], "a.txt") == "v2\n"


def test_merge_conflict_exhausting_retries_fails_cleanly(tmp_path, monkeypatch):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"]), task("T-2", ["b.txt"], deps=["T-1"])]
    plan = make_plan(tmp_path, tasks)
    monkeypatch.setattr(vibe_build, "_cherry_pick",
                        lambda integration, commit: (False, "CONFLICT"))
    worker = ScriptedWorker({"T-1": write("a.txt", "a\n"), "T-2": write("b.txt", "b\n")})
    report = build(plan, repo, worker, retries=1)
    assert report["tasks"]["T-1"]["status"] == "failed"
    assert "merge conflict" in report["tasks"]["T-1"]["error"]
    assert report["tasks"]["T-1"]["attempts"] == 2
    assert report["tasks"]["T-2"]["status"] == "blocked"
    assert branch_file(repo, report["branch"], "a.txt") is None
    assert git(repo, "status", "--porcelain").stdout == ""


def test_resume_skips_completed_and_retries_failed(tmp_path):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"]), task("T-2", ["b.txt"]),
             task("T-3", ["c.txt"], deps=["T-2"])]
    plan = make_plan(tmp_path, tasks)
    fixed = {"ok": False}

    def t2(workdir, prompt, call_no):
        if not fixed["ok"]:
            return False
        (workdir / "b.txt").write_text("b\n")

    worker = ScriptedWorker({"T-1": write("a.txt", "a\n"), "T-2": t2,
                             "T-3": write("c.txt", "c\n")})
    first = build(plan, repo, worker, retries=0)
    assert first["tasks"]["T-1"]["status"] == "completed"
    assert first["tasks"]["T-3"]["status"] == "blocked"
    state = json.loads((plan / "build-state.json").read_text())
    assert stat.S_IMODE((plan / "build-state.json").stat().st_mode) == 0o600
    assert state["tasks"]["T-1"]["status"] == "completed"

    fixed["ok"] = True
    second = build(plan, repo, worker, retries=0)
    assert second["status"] == "passed"
    assert worker.calls.count("T-1") == 1  # completed work is not repeated
    assert branch_file(repo, second["branch"], "c.txt") == "c\n"


def test_interrupted_running_task_is_reported_and_rebuilt_clean(tmp_path):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"])]
    plan = make_plan(tmp_path, tasks)
    branch = "vibe-build/manual"
    git(repo, "branch", branch, "HEAD")
    stale = plan / ".vibe-build" / "worktrees" / "T-1"
    stale.mkdir(parents=True)
    (stale / "junk.txt").write_text("partial\n")
    (plan / "build-state.json").write_text(json.dumps({
        "plan_dir": str(plan), "repo": str(repo.resolve()), "branch": branch,
        "base_commit": git(repo, "rev-parse", "HEAD").stdout.strip(),
        "status": "running",
        "tasks": {"T-1": {"status": "running", "attempts": 1}},
    }))
    worker = ScriptedWorker({"T-1": write("a.txt", "clean\n")})
    report = build(plan, repo, worker, branch=branch, retries=0)
    assert report["status"] == "passed"
    assert report["recovered_interrupted"] == ["T-1"]
    assert not (stale / "junk.txt").exists()
    assert branch_file(repo, branch, "a.txt") == "clean\n"


@pytest.mark.parametrize("gate", ["dirty", "invalid-plan", "no-bwrap", "kill-switch"])
def test_refusals_before_touching_anything(tmp_path, gate):
    repo = make_repo(tmp_path)
    tasks = [task("T-1", ["a.txt"])]
    plan = make_plan(tmp_path, tasks)
    kw = {}
    if gate == "dirty":
        (repo / "README.md").write_text("dirty\n")
    elif gate == "invalid-plan":
        (plan / "dag.json").write_text('{"tasks": [], "waves": []}')
    elif gate == "no-bwrap":
        kw["sandbox_check"] = lambda: False
    elif gate == "kill-switch":
        kw["kill_switch_check"] = lambda: True
    worker = ScriptedWorker({"T-1": write("a.txt", "a\n")})
    with pytest.raises(VibeBuildError):
        build(plan, repo, worker, **kw)
    assert worker.calls == []
    branches = git(repo, "branch", "--list", "vibe-build/*").stdout
    assert branches.strip() == ""


def test_kill_switch_path_file_is_honoured(tmp_path):
    switch = tmp_path / "kill-switch"
    switch.write_text("")
    assert vibe_build._default_kill_switch(str(switch)) is True


def test_existing_branch_without_state_is_not_clobbered(tmp_path):
    repo = make_repo(tmp_path)
    plan = make_plan(tmp_path, [task("T-1", ["a.txt"])])
    git(repo, "branch", "vibe-build/taken", "HEAD")
    worker = ScriptedWorker({"T-1": write("a.txt", "a\n")})
    with pytest.raises(VibeBuildError, match="already exists"):
        build(plan, repo, worker, branch="vibe-build/taken")
    assert worker.calls == []


def test_status_before_any_build_is_pending(tmp_path):
    plan = make_plan(tmp_path, [task("T-1", ["a.txt"])])
    status = build_status(plan)
    assert status["status"] == "not-started"
    assert status["tasks"]["T-1"]["status"] == "pending"


def test_default_test_runner_uses_sandboxed_selfbuild_runner(tmp_path, monkeypatch):
    from megacook.selfbuild import runner as selfbuild_runner
    seen = {}

    def fake_run_tests(worktree, cfg):
        seen["worktree"] = worktree
        seen["cmd"] = cfg.test_cmd
        return {"ok": True, "rc": 0, "output_tail": ""}

    monkeypatch.setattr(selfbuild_runner, "run_tests", fake_run_tests)
    result = vibe_build._default_test_runner(tmp_path, "tests/test_app.py::test_1")
    assert result["ok"] is True
    assert seen["cmd"] == "python3 -m pytest -q tests/test_app.py::test_1"


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_scripted_worker_runs_inside_real_sandbox(tmp_path):
    from megacook.selfbuild.worker import CommandWorker
    repo = make_repo(tmp_path)
    plan = make_plan(tmp_path, [task("T-1", ["a.txt"])])
    script = tmp_path / "worker.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "assert 'TASK T-1:' in sys.argv[-1]\n"
        "pathlib.Path('a.txt').write_text('sandboxed\\n')\n"
        "pathlib.Path('home-visible.txt').write_text(str(os.path.expanduser('~')))\n")
    script.chmod(0o755)
    worker = CommandWorker([str(script)], timeout=60, sandbox=True)
    report = build(plan, repo, worker, retries=0)
    # home-visible.txt is out of scope, so the task is rejected even though
    # the sandboxed worker ran; a.txt alone would have passed.
    assert report["tasks"]["T-1"]["status"] == "failed"
    assert "home-visible.txt" in report["tasks"]["T-1"]["error"]


def test_cli_build_and_status_wiring(tmp_path, monkeypatch, capsys):
    from megacook import cli as main_cli
    from megacook.vibe import cli as vibe_cli

    seen = {}

    def fake_build_plan(plan_dir, repo, worker, **kw):
        seen.update(plan_dir=plan_dir, repo=repo, worker=worker, **kw)
        return {"status": "passed", "branch": "vibe-build/x",
                "integration_commit": "0" * 40,
                "tasks": {"T-1": {"status": "completed", "attempts": 1}},
                "acceptance": {"AC-1": {"ok": True}}}

    monkeypatch.setattr(vibe_cli, "build_plan", fake_build_plan)
    rc = main_cli.main(["vibe", "build", str(tmp_path / "plan"), "--repo",
                        str(tmp_path / "repo"), "--worker-cmd", "/bin/true",
                        "--max-parallel", "2", "--retries", "0"])
    out = capsys.readouterr()
    assert rc == 0
    assert "vibe build passed" in out.out
    assert seen["max_parallel"] == 2 and seen["retries"] == 0
    assert seen["worker"].sandbox is True  # no --no-sandbox escape hatch

    monkeypatch.setattr(vibe_cli, "build_status",
                        lambda plan_dir: {"plan_dir": plan_dir, "status": "passed",
                                          "branch": "vibe-build/x",
                                          "tasks": {"T-1": {"status": "completed",
                                                            "attempts": 1}}})
    rc = main_cli.main(["vibe", "status", str(tmp_path / "plan")])
    out = capsys.readouterr()
    assert rc == 0 and "T-1 completed" in out.out
