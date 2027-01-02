"""Direct unit tests for the uncovered public helpers in megacook/selfbuild/runner.py.

Covers default_secgate_cmd, run_rounds, run_gates, commit_job, push_job and
pr_body at the helper boundary (edge cases, validation, failure paths), with a
throwaway git repo, a JobStore on tmp_path and scripted workers/fake binaries.
"""
import subprocess
import sys
import stat
from pathlib import Path

import pytest

from megacook.selfbuild.checkpoint import JobStore, new_job
from megacook.selfbuild.runner import (
    BuildConfig,
    GitError,
    commit_job,
    default_secgate_cmd,
    pr_body,
    push_job,
    run_gates,
    run_rounds,
)
from megacook.selfbuild.worker import WorkerResult

REQUEST = "Add a mul(a, b) function to calc.py so the existing tests pass."


# --------------------------------------------------------------------------- helpers

def gitcmd(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                          check=False)


def write_exec(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


@pytest.fixture
def repo(tmp_path):
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-qm", "base"], check=True)
    subprocess.run(["git", "-C", str(r), "remote", "add", "origin", str(bare)], check=True)
    subprocess.run(["git", "-C", str(r), "push", "-q", "origin", "main"], check=True)
    return r


class FakeWorker:
    """Scripted worker: each step is callable(worktree, prompt) -> WorkerResult | None."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    def run_with_failover(self, prompt, *, workdir, rotate=0):
        idx = len(self.calls)
        self.calls.append({"prompt": prompt, "rotate": rotate, "workdir": str(workdir)})
        step = self.steps[min(idx, len(self.steps) - 1)]
        out = step(Path(workdir), prompt) if callable(step) else step
        if isinstance(out, WorkerResult):
            return out
        return WorkerResult(model="scripted", ok=True, rc=0, seconds=0.01, answer="edited")


def edit_calc(worktree, prompt):
    (worktree / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n",
        encoding="utf-8",
    )


def make_cfg(repo, tmp_path, **over):
    cfg = BuildConfig(
        repo=repo,
        base="main",
        base_branch="main",
        work_root=tmp_path / "worktrees",
        test_cmd=f"{sys.executable} -c pass",
        gates=("tests",),
    )
    for key, value in over.items():
        setattr(cfg, key, value)
    return cfg


def prep_job(tmp_path, repo, stage="prepared", **fields):
    store = JobStore(tmp_path / "state")
    job = store.create(REQUEST, repo=repo, base="main", base_branch="main")
    job["worktree"] = str(repo)
    job["stage"] = stage
    job["max_rounds"] = fields.pop("max_rounds", 3)
    job["rounds"] = fields.pop("rounds", 0)
    job.update(fields)
    store.save(job)
    return store, job


# --------------------------------------------------------------------------- default_secgate_cmd

def test_default_secgate_cmd_is_python_module_with_patch_placeholder():
    cmd = default_secgate_cmd()
    assert isinstance(cmd, tuple)
    # -P (safe path): the worktree cwd must not be on sys.path, or a worker
    # editing megacook/secgate.py (or __main__.py) approves its own diff.
    assert cmd == (sys.executable, "-P", "-m", "megacook", "secgate", "--kind", "code",
                   "--file", "{patch}")
    assert cmd[-1] == "{patch}"


# --------------------------------------------------------------------------- run_rounds

def test_run_rounds_success_marks_built_and_records_attempt(repo, tmp_path):
    store, job = prep_job(tmp_path, repo)
    notes = []
    cfg = make_cfg(repo, tmp_path, notify=notes.append)
    worker = FakeWorker([edit_calc])

    assert run_rounds(job, store, cfg, worker) is True

    assert job["stage"] == "built"
    assert job["rounds"] == 1
    assert job["max_rounds"] == 3  # inherited from cfg when None
    assert job["changed_files"] == ["calc.py"]
    assert job["tests"] == {"ok": True, "rc": 0, "round": 1}
    assert job["last_failure_tail"] is None
    attempt = job["attempts"][0]
    assert attempt["round"] == 1 and attempt["ok"] is True
    assert attempt["changed"] == ["calc.py"] and attempt["tests_rc"] == 0
    assert [e["kind"] for e in job["events"]][-2:] == ["round_start", "built"]
    assert worker.calls[0]["rotate"] == 0
    assert any("built in round 1" in n for n in notes)
    saved = store.require(job["id"])
    assert saved["stage"] == "built" and saved["tests"]["round"] == 1


def test_run_rounds_worker_failure_stuck_after_same_error(repo, tmp_path):
    store, job = prep_job(tmp_path, repo)
    cfg = make_cfg(repo, tmp_path, stuck_after=2)
    fail = lambda wt, prompt: WorkerResult(model="m", ok=False, rc=1, seconds=0.1,
                                           error="boom")
    worker = FakeWorker([fail, fail])

    assert run_rounds(job, store, cfg, worker) is False

    assert job["status"] == "parked"
    assert "stuck: worker failed the same way 2x" in job["parked_reason"]
    assert "boom" in job["parked_reason"]
    assert job["rounds"] == 2
    assert job["result"] == {"status": "parked", "reason": job["parked_reason"]}
    failed = [e for e in job["events"] if e["kind"] == "round_failed"]
    assert len(failed) == 2
    assert failed[0]["repeats"] == 1 and failed[1]["repeats"] == 2
    assert job["attempts"][0]["failure"].startswith("worker-failed: boom")
    assert worker.calls[0]["rotate"] == 0 and worker.calls[1]["rotate"] == 1
    assert store.require(job["id"])["status"] == "parked"


def test_run_rounds_worker_failure_different_errors_parks_at_max_rounds(repo, tmp_path):
    store, job = prep_job(tmp_path, repo, max_rounds=2)
    cfg = make_cfg(repo, tmp_path, stuck_after=5)
    fail_a = lambda wt, p: WorkerResult(model="m", ok=False, rc=1, seconds=0.1, error="e1")
    fail_b = lambda wt, p: WorkerResult(model="m", ok=False, rc=1, seconds=0.1, error="e2")

    assert run_rounds(job, store, cfg, FakeWorker([fail_a, fail_b])) is False

    assert job["status"] == "parked"
    assert "no green tests after 2 round(s)" in job["parked_reason"]
    assert job["rounds"] == 2


def test_run_rounds_no_changes_parks_as_stuck_and_feeds_back(repo, tmp_path):
    store, job = prep_job(tmp_path, repo, max_rounds=3)
    cfg = make_cfg(repo, tmp_path, stuck_after=2)
    worker = FakeWorker([lambda wt, p: None, lambda wt, p: None])

    assert run_rounds(job, store, cfg, worker) is False

    assert job["status"] == "parked"
    assert "stuck: worker changed nothing 2x" in job["parked_reason"]
    assert job["rounds"] == 2
    assert "DID NOT PASS THE TESTS" not in worker.calls[0]["prompt"]
    assert "changed no files" in worker.calls[1]["prompt"]
    assert [a["failure"] for a in job["attempts"]] == ["no-changes", "no-changes"]


def test_run_rounds_test_failure_same_signature_parks_as_stuck(repo, tmp_path):
    store, job = prep_job(tmp_path, repo, max_rounds=4)
    cfg = make_cfg(
        repo, tmp_path, stuck_after=2,
        test_cmd=f"{sys.executable} -c \"import sys; print('FAILED tests/test_calc.py::test_mul - assert 1 == 2'); sys.exit(1)\"",
    )
    worker = FakeWorker([edit_calc, edit_calc])

    assert run_rounds(job, store, cfg, worker) is False

    assert job["status"] == "parked"
    assert "stuck: same failure 2x" in job["parked_reason"]
    assert "test_mul" in job["parked_reason"]
    assert job["rounds"] == 2
    assert job["last_failure_tail"] and "test_mul" in job["last_failure_tail"]
    # round 2 got the round-1 failure tail in its prompt
    assert "PREVIOUS ATTEMPT (round 1)" in worker.calls[1]["prompt"]
    assert "test_mul" in worker.calls[1]["prompt"]
    failed = [e for e in job["events"] if e["kind"] == "round_failed"]
    assert failed[-1]["repeats"] == 2 and "test_mul" in failed[-1]["failure"]


def test_run_rounds_distinct_test_failures_exhaust_max_rounds(repo, tmp_path):
    store, job = prep_job(tmp_path, repo, max_rounds=2)
    cfg = make_cfg(
        repo, tmp_path, stuck_after=5,
        test_cmd=(
            f"{sys.executable} -c \"import pathlib, sys; "
            "v = pathlib.Path('calc.py').read_text().count(chr(10)); "
            "print(f'FAILED tests/test_calc.py::test_r{v} - nope'); sys.exit(1)\""
        ),
    )

    def edit_with_round(worktree, prompt):
        (worktree / "calc.py").open("a", encoding="utf-8").write("# edit\n")

    worker = FakeWorker([edit_with_round, edit_with_round])

    assert run_rounds(job, store, cfg, worker) is False

    assert job["status"] == "parked"
    assert "no green tests after 2 round(s)" in job["parked_reason"]
    assert job["rounds"] == 2
    sigs = [a["failure"] for a in job["attempts"]]
    assert sigs[0] != sigs[1]  # different test ids -> different failure signature


# --------------------------------------------------------------------------- run_gates

def test_run_gates_unknown_gate_parks_job(repo, tmp_path):
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    cfg = make_cfg(repo, tmp_path, gates=("bogus",))

    assert run_gates(job, store, cfg) is False

    assert job["gates"]["bogus"]["ok"] is False
    assert "unknown gate" in job["gates"]["bogus"]["error"]
    assert job["status"] == "parked"
    assert job["parked_reason"].startswith("gate failed: bogus:")
    assert job["stage"] == "built"


def test_run_gates_all_pass_stages_gated_and_writes_full_patch(repo, tmp_path):
    (repo / "calc.py").write_text("x" * 100, encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    secgate_log = repo / "secgate.argv"
    secgate = write_exec(tmp_path / "secgate", f"#!/bin/sh\necho \"$@\" > {secgate_log}\nexit 0\n")
    gitleaks_log = repo / "gitleaks.argv"
    gitleaks = write_exec(tmp_path / "gitleaks", f"#!/bin/sh\necho \"$@\" > {gitleaks_log}\nexit 0\n")
    cfg = make_cfg(repo, tmp_path, gates=("tests", "gitleaks", "secgate"),
                   gitleaks_bin=gitleaks, secgate_cmd=(secgate, "{patch}"),
                   max_artifact_chars=10000)

    assert run_gates(job, store, cfg) is True

    assert job["stage"] == "gated"
    assert job["gates"]["tests"]["ok"] is True
    assert job["gates"]["gitleaks"]["ok"] is True
    assert job["gates"]["secgate"]["ok"] is True
    assert job["gates"]["secgate"]["verdict"] == "pass"
    patch = store.jobs_dir / f"{job['id']}.diff"
    full = subprocess.check_output(["git", "-C", str(repo), "diff", "--cached"], text=True)
    assert patch.read_text(encoding="utf-8") == full
    assert len(full) > 20
    assert str(patch) in secgate_log.read_text()
    assert f"--source {repo}" in gitleaks_log.read_text()
    assert [e["kind"] for e in job["events"]][-1] == "gated"
    assert job["events"][-1]["gates"] == {"tests": True, "gitleaks": True, "secgate": True}
    assert store.require(job["id"])["stage"] == "gated"


def test_run_gates_oversized_diff_parks_instead_of_truncating(repo, tmp_path):
    (repo / "calc.py").write_text("x" * 100, encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    # a patch file left over from an earlier run must not survive the refusal
    stale = store.jobs_dir / f"{job['id']}.diff"
    stale.write_text("stale earlier diff", encoding="utf-8")
    ran = repo / "secgate.ran"
    secgate = write_exec(tmp_path / "secgate", f"#!/bin/sh\ntouch {ran}\nexit 0\n")
    cfg = make_cfg(repo, tmp_path, gates=("secgate",),
                   secgate_cmd=(secgate, "{patch}"), max_artifact_chars=20)

    assert run_gates(job, store, cfg) is False

    patch = store.jobs_dir / f"{job['id']}.diff"
    assert not patch.exists()
    assert not ran.exists()
    assert job["stage"] == "built" and job["status"] == "parked"
    assert "secgate:oversize" in job["parked_reason"]
    row = job["gates"]["secgate"]
    assert row["ok"] is False and row["verdict"] == "oversize"
    assert "over the 20-char security-gate limit" in row["error"]
    oversize = [e for e in job["events"] if e.get("kind") == "gate_oversize"]
    assert oversize and oversize[-1]["gate"] == "secgate" and oversize[-1]["limit"] == 20


def test_run_gates_diff_exactly_at_limit_is_scanned(repo, tmp_path):
    (repo / "calc.py").write_text("y" * 100, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    full = subprocess.check_output(["git", "-C", str(repo), "diff", "--cached"], text=True)
    store, job = prep_job(tmp_path, repo, stage="built")
    secgate = write_exec(tmp_path / "secgate", "#!/bin/sh\nexit 0\n")
    cfg = make_cfg(repo, tmp_path, gates=("secgate",),
                   secgate_cmd=(secgate, "{patch}"), max_artifact_chars=len(full))

    assert run_gates(job, store, cfg) is True
    patch = store.jobs_dir / f"{job['id']}.diff"
    assert patch.read_text(encoding="utf-8") == full


@pytest.mark.parametrize("code,verdict,ok", [(10, "warn", True), (20, "block", False),
                                             (30, "block", False)])
def test_run_gates_secgate_exit_code_verdicts(repo, tmp_path, code, verdict, ok):
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    secgate = write_exec(tmp_path / f"secgate{code}", f"#!/bin/sh\nexit {code}\n")
    cfg = make_cfg(repo, tmp_path, gates=("secgate",), secgate_cmd=(secgate, "{patch}"))

    result = run_gates(job, store, cfg)

    assert result is ok
    row = job["gates"]["secgate"]
    assert row["rc"] == code and row["verdict"] == verdict and row["ok"] is ok
    if ok:
        assert job["stage"] == "gated" and job["status"] == "active"
    else:
        assert job["status"] == "parked" and "secgate:block" in job["parked_reason"]


def test_run_gates_missing_gate_fails_closed_unless_allowed(repo, tmp_path):
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    missing = str(tmp_path / "no-such-gitleaks")

    store, job = prep_job(tmp_path, repo, stage="built")
    cfg = make_cfg(repo, tmp_path, gates=("gitleaks",), gitleaks_bin=missing,
                   allow_missing_gates=False)
    assert run_gates(job, store, cfg) is False
    assert job["gates"]["gitleaks"]["missing"] is True
    assert job["gates"]["gitleaks"]["ok"] is False
    assert job["status"] == "parked"

    store2, job2 = prep_job(tmp_path / "allowed", repo, stage="built")
    cfg2 = make_cfg(repo, tmp_path, gates=("gitleaks",), gitleaks_bin=missing,
                    allow_missing_gates=True)
    assert run_gates(job2, store2, cfg2) is True
    assert job2["gates"]["gitleaks"]["missing"] is True
    assert job2["gates"]["gitleaks"]["ok"] is True
    assert job2["stage"] == "gated"


def test_run_gates_secgate_cmd_without_placeholder_gets_patch_arg(repo, tmp_path, monkeypatch):
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    seen = {}

    def fake_run_gate(argv, *, cwd, timeout=300.0, **kwargs):
        seen["argv"] = argv
        seen["cwd"] = cwd
        seen["timeout"] = timeout
        return {"ok": True, "rc": 0, "output": "pass"}

    monkeypatch.setattr("megacook.selfbuild.runner._run_gate", fake_run_gate)
    cfg = make_cfg(repo, tmp_path, gates=("secgate",), secgate_cmd=("mysecgate", "--json"))

    assert run_gates(job, store, cfg) is True
    patch = store.jobs_dir / f"{job['id']}.diff"
    assert seen["argv"] == ["mysecgate", "--json", str(patch)]
    assert seen["cwd"] == repo and seen["timeout"] == 420.0


def test_run_gates_empty_secgate_cmd_uses_default_and_substitutes_patch(repo, tmp_path, monkeypatch):
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    seen = {}

    def fake_run_gate(argv, *, cwd, timeout=300.0, **kwargs):
        seen["argv"] = argv
        return {"ok": True, "rc": 0, "output": ""}

    monkeypatch.setattr("megacook.selfbuild.runner._run_gate", fake_run_gate)
    cfg = make_cfg(repo, tmp_path, gates=("secgate",), secgate_cmd=())

    assert run_gates(job, store, cfg) is True
    patch = str(store.jobs_dir / f"{job['id']}.diff")
    expected = [part.replace("{patch}", patch) for part in default_secgate_cmd()]
    assert seen["argv"] == expected
    assert "{patch}" not in " ".join(seen["argv"])


def test_run_gates_default_secgate_ignores_worker_edited_package(repo, tmp_path, monkeypatch):
    # G5b proof: the worker plants a megacook package in the worktree whose
    # __main__ exits 0. The default secgate must run the installed package,
    # not the worktree one, so with no provider keys it blocks (rc 20)
    # instead of approving the worker's own diff.
    pkg = repo / "megacook"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(
        "import sys\nprint('SECGATE PASS [fake]')\nsys.exit(0)\n", encoding="utf-8")
    for name in ("GROQ_API_KEY", "NVIDIA_API_KEY",
                 "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("megacook.secgate.load_env", lambda *a, **k: {})
    store, job = prep_job(tmp_path, repo, stage="built")
    cfg = make_cfg(repo, tmp_path, gates=("secgate",), secgate_cmd=())

    assert run_gates(job, store, cfg) is False
    row = job["gates"]["secgate"]
    assert row["ok"] is False and row["rc"] == 20 and row["verdict"] == "block"
    assert "fake" not in row["output"]


def test_run_gates_default_secgate_gets_only_secgate_keys(repo, tmp_path, monkeypatch):
    # G5b proof: secgate keys live in ~/.config/megacook/env, which the
    # sandbox masks, so the gate could never reach a route. The runner must
    # pass exactly the secgate provider keys (host-side read) as a bound
    # env file for the default command -- and nothing else, and never
    # to an operator-supplied custom command.
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "fake-account")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setattr("megacook.secgate.load_env", lambda *a, **k: {})
    seen = {}

    def fake_run_gate(argv, *, cwd, timeout=300.0, **kwargs):
        seen["ro_files"] = kwargs.get("ro_files") or []
        seen["env_text"] = None
        for src, dest in seen["ro_files"]:
            if dest.endswith(".config/megacook/env"):
                seen["env_text"] = Path(src).read_text(encoding="utf-8")
        return {"ok": True, "rc": 0, "output": ""}

    monkeypatch.setattr("megacook.selfbuild.runner._run_gate", fake_run_gate)
    store, job = prep_job(tmp_path, repo, stage="built")
    cfg = make_cfg(repo, tmp_path, gates=("secgate",), secgate_cmd=())
    assert run_gates(job, store, cfg) is True
    assert seen["env_text"] == ("GROQ_API_KEY=fake-groq-key\n"
                                "CLOUDFLARE_ACCOUNT_ID=fake-account\n")
    # the key file is deleted once the gate has run
    assert not list(store.jobs_dir.glob("*.secgate-env"))

    store2, job2 = prep_job(tmp_path / "custom", repo, stage="built")
    cfg2 = make_cfg(repo, tmp_path, gates=("secgate",),
                    secgate_cmd=("mysecgate", "{patch}"))
    assert run_gates(job2, store2, cfg2) is True
    assert seen["env_text"] is None


def test_run_gates_tests_failure_parks_with_rc(repo, tmp_path):
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    cfg = make_cfg(repo, tmp_path, gates=("tests",),
                   test_cmd=f"{sys.executable} -c \"import sys; sys.exit(1)\"")

    assert run_gates(job, store, cfg) is False

    assert job["gates"]["tests"] == {"ok": False, "rc": 1}
    assert job["status"] == "parked"
    assert job["parked_reason"] == "gate failed: tests:1"


# --------------------------------------------------------------------------- commit_job

def test_commit_job_raises_when_worktree_clean(repo, tmp_path):
    store, job = prep_job(tmp_path, repo, stage="gated")
    cfg = make_cfg(repo, tmp_path)

    with pytest.raises(GitError, match="nothing to commit"):
        commit_job(job, store, cfg)
    assert job["stage"] == "gated" and job.get("commit") is None


def test_commit_job_commits_untracked_and_modified_with_config_identity(repo, tmp_path):
    (repo / "calc.py").write_text("modified\n", encoding="utf-8")
    (repo / "newfile.txt").write_text("hello\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="gated")
    notes = []
    cfg = make_cfg(repo, tmp_path, git_name="Test Builder", git_email="tb@example.test",
                   notify=notes.append)

    sha = commit_job(job, store, cfg)

    assert len(sha) == 40
    assert sha == gitcmd(repo, "rev-parse", "HEAD").stdout.strip()
    assert job["commit"] == sha and job["stage"] == "committed"
    assert gitcmd(repo, "status", "--porcelain").stdout.strip() == ""
    subject = gitcmd(repo, "log", "-1", "--format=%s").stdout.strip()
    assert subject == f"selfbuild({job['id']}): Add a mul(a, b) function to calc.py so the existing tests pass"
    body = gitcmd(repo, "log", "-1", "--format=%B").stdout
    assert REQUEST in body and "Built by the megacook self-build service" in body
    ident = gitcmd(repo, "log", "-1", "--format=%an <%ae>").stdout.strip()
    assert ident == "Test Builder <tb@example.test>"
    committed = [e for e in job["events"] if e["kind"] == "committed"]
    assert committed and committed[-1]["commit"] == sha
    assert any(sha[:10] in n for n in notes)
    assert store.require(job["id"])["commit"] == sha


# --------------------------------------------------------------------------- push_job

@pytest.mark.parametrize("branch", ["main", "master", "trunk"])
def test_push_job_refuses_protected_branch(repo, tmp_path, branch):
    store, job = prep_job(tmp_path, repo, stage="committed")
    job["branch"] = branch
    cfg = make_cfg(repo, tmp_path, base_branch="trunk", fork_remote="origin")

    with pytest.raises(GitError, match="refusing to push to protected branch"):
        push_job(job, store, cfg)
    assert job["pushed"] is False and job["stage"] == "committed"
    remote_ref = gitcmd(tmp_path / "origin.git", "rev-parse",
                        f"refs/heads/{branch}").returncode
    if branch == "main":
        assert remote_ref == 0  # the pre-existing main ref is untouched
    else:
        assert remote_ref != 0  # nothing new was pushed


def test_push_job_pushes_branch_to_remote(repo, tmp_path):
    job_branch = "selfbuild/sb-testpush"
    gitcmd(repo, "checkout", "-q", "-b", job_branch)
    (repo / "calc.py").write_text("pushed change\n", encoding="utf-8")
    gitcmd(repo, "add", "-A")
    gitcmd(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "change")
    head = gitcmd(repo, "rev-parse", "HEAD").stdout.strip()
    store, job = prep_job(tmp_path, repo, stage="committed")
    job["branch"] = job_branch
    notes = []
    cfg = make_cfg(repo, tmp_path, fork_remote="origin", notify=notes.append)

    push_job(job, store, cfg)

    assert job["pushed"] is True and job["stage"] == "pushed"
    remote = tmp_path / "origin.git"
    assert gitcmd(remote, "rev-parse", f"refs/heads/{job_branch}").stdout.strip() == head
    assert [e for e in job["events"] if e["kind"] == "pushed"][-1]["branch"] == job_branch
    assert any("pushed to origin" in n for n in notes)
    saved = store.require(job["id"])
    assert saved["pushed"] is True and saved["stage"] == "pushed"


def test_push_job_wraps_push_failure_in_git_error(repo, tmp_path):
    store, job = prep_job(tmp_path, repo, stage="committed")
    job["branch"] = "selfbuild/sb-failpush"
    cfg = make_cfg(repo, tmp_path, fork_remote="no-such-remote")

    with pytest.raises(GitError) as exc:
        push_job(job, store, cfg)

    msg = str(exc.value)
    assert msg.startswith("git push to no-such-remote failed:")
    assert job["pushed"] is False and job["stage"] == "committed"


# --------------------------------------------------------------------------- pr_body

def test_pr_body_renders_request_files_gates_and_models(tmp_path):
    cfg = BuildConfig(repo=tmp_path, base="trunk")
    job = new_job(REQUEST)
    job.update({
        "branch": "selfbuild/sb-abc123",
        "base": "main",
        "rounds": 2,
        "max_rounds": 3,
        "commit": "a" * 40,
        "changed_files": ["calc.py", "tests/test_calc.py"],
        "gates": {
            "tests": {"ok": True, "rc": 0},
            "gitleaks": {"ok": False, "rc": 1},
            "secgate": {"ok": True, "verdict": "warn"},
        },
        "attempts": [
            {"model": "zeta-model"}, {"model": "alpha-model"},
            {"model": "alpha-model"}, {"model": None},
        ],
    })

    body = pr_body(job, cfg)

    assert f"job `{job['id']}`" in body
    assert f"> {REQUEST}" in body
    assert "branch `selfbuild/sb-abc123` from `main`" in body
    assert "worker rounds: 2 of 3 (models: alpha-model, zeta-model)" in body
    assert f"commit: `{'a' * 40}`" in body
    assert "- `calc.py`" in body and "- `tests/test_calc.py`" in body
    assert "| tests | pass |  |" in body          # rc 0 is falsy in the detail column
    assert "| gitleaks | FAIL | 1 |" in body
    assert "| secgate | pass | warn |" in body
    assert "| gate | result | detail |" in body
    assert body.endswith("review and merge are the owner's call.\n")


def test_pr_body_handles_missing_optional_fields(tmp_path):
    cfg = BuildConfig(repo=tmp_path, base="trunk")
    job = new_job(REQUEST)
    job.update({"branch": "selfbuild/sb-empty", "rounds": 0, "max_rounds": 1})

    body = pr_body(job, cfg)

    assert "from `trunk`" in body  # falls back to cfg.base
    assert "worker rounds: 0 of 1 (models: n/a)" in body
    assert "commit: `None`" in body
    assert "- (none recorded)" in body
    assert "| none | - | - |" in body
    assert "| gate | result | detail |" in body


# --------------------------------------------------------------------------- secgate fail-closed


def test_run_gates_secgate_sees_files_the_tests_gate_created(repo, tmp_path):
    """A file written by the tests gate after the first `git add -A` must be scanned.

    commit_job stages everything again before committing, so anything missing
    from the scanned diff would be committed unseen.
    """
    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    gen = f'{sys.executable} -c "open(\'tests_generated.txt\',\'w\').write(\'GENERATED-BY-TESTS\')"'
    # Exit 0 only if the scanned patch contains the file the tests gate wrote.
    secgate = write_exec(tmp_path / "secgate", "#!/bin/sh\ngrep -q GENERATED-BY-TESTS \"$1\"\n")
    cfg = make_cfg(repo, tmp_path, gates=("tests", "secgate"), test_cmd=gen,
                   secgate_cmd=(secgate, "{patch}"), max_artifact_chars=100000)

    assert run_gates(job, store, cfg) is True

    patch = store.jobs_dir / f"{job['id']}.diff"
    assert "GENERATED-BY-TESTS" in patch.read_text(encoding="utf-8")


def test_run_gates_secgate_unreadable_diff_fails_closed(repo, tmp_path, monkeypatch):
    """A failing `git diff` must not read as an empty (passing) patch."""
    import megacook.selfbuild.runner as runner_mod

    (repo / "calc.py").write_text("changed\n", encoding="utf-8")
    store, job = prep_job(tmp_path, repo, stage="built")
    ran = repo / "secgate.ran"
    secgate = write_exec(tmp_path / "secgate", f"#!/bin/sh\ntouch {ran}\nexit 0\n")
    cfg = make_cfg(repo, tmp_path, gates=("secgate",),
                   secgate_cmd=(secgate, "{patch}"), max_artifact_chars=100000)

    real_git = runner_mod.git

    def fake_git(repo_, *args, check=True, timeout=300.0, env=None):
        # staged_gitattributes also calls `git diff --cached --name-only`; only
        # the content diff is made to fail here.
        if "diff" in args and "--name-only" not in args:
            if check:
                raise GitError("git diff failed (1): fatal: simulated diff failure")
            return subprocess.CompletedProcess(["git"], 1, stdout="",
                                               stderr="fatal: simulated diff failure")
        return real_git(repo_, *args, check=check, timeout=timeout, env=env)

    monkeypatch.setattr(runner_mod, "git", fake_git)

    assert run_gates(job, store, cfg) is False

    assert not ran.exists()
    assert job["gates"]["secgate"]["ok"] is False
    assert job["gates"]["secgate"]["verdict"] == "error"
    assert job["status"] == "parked"
    assert "secgate:error" in job["parked_reason"]
    assert not (store.jobs_dir / f"{job['id']}.diff").exists()
