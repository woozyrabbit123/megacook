"""Behavioural coverage for the remaining error and edge paths in selfbuild.runner.

Exercises git failures, changed-file filtering, worktree preparation edge cases,
test-runner failures/timeouts, gate runner failures and PR fallback/error paths
against a throwaway git repo and stubbed processes (no sleeps, no network).
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from megacook.selfbuild.checkpoint import JobStore
from megacook.selfbuild.runner import (
    BuildConfig,
    GitError,
    _run_gate,
    changed_files,
    git,
    open_pr,
    prepare_worktree,
    run_tests,
    _sandbox_command,
)

REQUEST = "Add a mul(a, b) function to calc.py so the existing tests pass."


def gitcmd(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                          check=False)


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


def make_cfg(repo, tmp_path, **over):
    cfg = BuildConfig(
        repo=repo,
        base="main",
        base_branch="main",
        work_root=tmp_path / "worktrees",
        test_cmd="true",
        gates=("tests",),
    )
    for key, value in over.items():
        setattr(cfg, key, value)
    return cfg


def make_job(tmp_path, repo, **fields):
    store = JobStore(tmp_path / "state")
    job = store.create(REQUEST, repo=repo, base="main", base_branch="main")
    job["worktree"] = str(repo)
    job["stage"] = fields.pop("stage", "pushed")
    job.update(fields)
    store.save(job)
    return store, job


# --------------------------------------------------------------------------- git

def test_git_raises_git_error_with_command_and_detail(repo):
    args = ("rev-parse", "--verify", "refs/heads/does-not-exist")
    proc = git(repo, *args, check=False)
    assert proc.returncode != 0

    with pytest.raises(GitError) as exc:
        git(repo, *args)

    msg = str(exc.value)
    assert msg.startswith(f"git rev-parse --verify refs/heads/does-not-exist failed "
                          f"({proc.returncode})")
    assert msg.endswith(proc.stderr.strip())


# --------------------------------------------------------------------------- changed_files

def test_changed_files_rename_and_junk_filtering(repo):
    gitcmd(repo, "mv", "calc.py", "calc2.py")
    (repo / "good.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "junk.pyc").write_bytes(b"junk")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "calc.cpython-311.pyc").write_bytes(b"junk")
    (repo / ".pytest_cache").mkdir()
    (repo / ".pytest_cache" / "README.md").write_text("junk\n", encoding="utf-8")

    assert changed_files(repo) == ["calc2.py", "good.py"]


def test_changed_files_skips_short_lines_and_dedupes(tmp_path, monkeypatch):
    proc = SimpleNamespace(returncode=0, stdout="??\nX\n?? a.py\n?? a.py\n", stderr="")
    monkeypatch.setattr("megacook.selfbuild.runner.git", lambda *a, **k: proc)

    assert changed_files(tmp_path) == ["a.py"]


# --------------------------------------------------------------------------- prepare_worktree

def test_prepare_worktree_requires_git_checkout(tmp_path):
    store = JobStore(tmp_path / "state")
    plain = tmp_path / "plain"
    plain.mkdir()
    job = store.create(REQUEST, repo=plain, base="main", base_branch="main")
    cfg = make_cfg(plain, tmp_path)

    with pytest.raises(GitError, match="not a git checkout"):
        prepare_worktree(job, store, cfg)


def test_prepare_worktree_reuses_existing_worktree_without_git(repo, tmp_path, monkeypatch):
    store = JobStore(tmp_path / "state")
    job = store.create(REQUEST, repo=repo, base="main", base_branch="main")
    cfg = make_cfg(repo, tmp_path)
    wt = cfg.work_root / job["id"]
    (wt / ".git").mkdir(parents=True)

    def fail(*args, **kwargs):
        raise AssertionError("git must not run for an existing worktree")

    monkeypatch.setattr("megacook.selfbuild.runner.git", fail)
    assert prepare_worktree(job, store, cfg) == wt


def test_prepare_worktree_replaces_stale_directory(repo, tmp_path):
    store = JobStore(tmp_path / "state")
    job = store.create(REQUEST, repo=repo, base="main", base_branch="main")
    cfg = make_cfg(repo, tmp_path)
    wt = cfg.work_root / job["id"]
    wt.mkdir(parents=True)
    (wt / "stale.txt").write_text("stale\n", encoding="utf-8")

    out = prepare_worktree(job, store, cfg)

    assert out == wt
    assert (wt / ".git").exists()
    assert not (wt / "stale.txt").exists()
    assert (wt / "calc.py").exists()


def test_prepare_worktree_uses_existing_branch(repo, tmp_path):
    branch = "selfbuild/sb-existing"
    gitcmd(repo, "checkout", "-q", "-b", branch)
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")
    gitcmd(repo, "add", "-A")
    gitcmd(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "branch work")
    branch_head = gitcmd(repo, "rev-parse", "HEAD").stdout.strip()
    gitcmd(repo, "checkout", "-q", "main")

    store = JobStore(tmp_path / "state")
    job = store.create(REQUEST + " existing branch", repo=repo, base="main",
                       base_branch="main", branch=branch)
    cfg = make_cfg(repo, tmp_path)

    wt = prepare_worktree(job, store, cfg)

    assert wt == cfg.work_root / job["id"]
    assert (wt / ".git").exists()
    assert "a + b + 1" in (wt / "calc.py").read_text(encoding="utf-8")
    assert gitcmd(wt, "rev-parse", "HEAD").stdout.strip() == branch_head


# --------------------------------------------------------------------------- run_tests

def test_run_tests_clears_stale_bytecode_and_flags_no_tests_ran(repo, tmp_path):
    cache = repo / "__pycache__"
    cache.mkdir()
    (cache / "calc.cpython-311.pyc").write_bytes(b"stale")
    cfg = make_cfg(repo, tmp_path,
                   test_cmd=f"{sys.executable} -c \"print('no tests ran')\"")

    result = run_tests(repo, cfg)

    assert not cache.exists()
    assert result["ok"] is False and result["rc"] == 0
    assert "no tests ran" in result["output_tail"].lower()


def test_run_tests_missing_command_returns_127(repo, tmp_path):
    cfg = make_cfg(repo, tmp_path, test_cmd="/no/such/test-runner-xyz")

    result = run_tests(repo, cfg)

    assert result["ok"] is False and result["rc"] == 127
    assert "test command not found" in result["output_tail"]
    assert "test-runner-xyz" in result["output_tail"]


def test_run_tests_timeout_returns_minus_nine(repo, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="tests", timeout=5.0)

    monkeypatch.setattr("megacook.selfbuild.runner._run_bounded", boom)
    cfg = make_cfg(repo, tmp_path, test_cmd=f"{sys.executable} -m pytest", test_timeout=5.0)

    result = run_tests(repo, cfg)

    assert result == {"ok": False, "rc": -9, "output_tail": "tests timed out after 5s"}


# --------------------------------------------------------------------------- _run_gate

def test_run_gate_missing_binary_flags_missing(tmp_path):
    result = _run_gate(["/no/such/gate-binary-xyz"], cwd=tmp_path)

    assert result["ok"] is False and result["rc"] is None and result["missing"] is True
    assert "gate-binary-xyz" in result["output"]


def test_run_gate_timeout_returns_minus_nine(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="gate", timeout=2.5)

    monkeypatch.setattr("megacook.selfbuild.runner._run_bounded", boom)

    result = _run_gate([sys.executable, "gate"], cwd=tmp_path, timeout=2.5)

    assert result == {"ok": False, "rc": -9, "output": "timed out after 2.5s"}


def test_run_gate_success_reports_rc_and_output(tmp_path):
    result = _run_gate([sys.executable, "--version"], cwd=tmp_path)

    assert result["ok"] is True and result["rc"] == 0
    assert "Python" in result["output"]


# --------------------------------------------------------------------------- open_pr

@pytest.mark.parametrize("error", [
    OSError("gh missing"),
    subprocess.TimeoutExpired("gh", 60),
])
def test_open_pr_falls_back_to_create_when_listing_errors(repo, tmp_path, monkeypatch, error):
    store, job = make_job(tmp_path, repo, stage="pushed")
    cfg = make_cfg(repo, tmp_path, pr_repo="owner/repo", fork_owner="owner", pr_draft=True)
    seen = {}

    def fake_gh(cfg_, *args, cwd, timeout=120.0):
        seen["gh_args"] = args
        raise error

    def fake_gate(argv, *, cwd, timeout=300.0, **kwargs):
        seen["argv"] = argv
        seen["cwd"] = cwd
        return {"ok": True, "rc": 0, "output": "https://github.com/owner/repo/pull/123\n"}

    monkeypatch.setattr("megacook.selfbuild.runner._gh", fake_gh)
    monkeypatch.setattr("megacook.selfbuild.runner._run_gate", fake_gate)

    url = open_pr(job, store, cfg)

    assert url == "https://github.com/owner/repo/pull/123"
    assert job["pr_url"] == url and job["stage"] == "done" and job["status"] == "done"
    assert seen["gh_args"][:2] == ("pr", "list")
    assert "--draft" in seen["argv"] and "--body-file" in seen["argv"]
    body = store.jobs_dir / f"{job['id']}.pr.md"
    assert body.exists() and REQUEST in body.read_text(encoding="utf-8")
    done = [e for e in job["events"] if e["kind"] == "done"]
    assert done and done[-1]["pr_url"] == url


def test_open_pr_falls_back_to_create_on_invalid_listing_json(repo, tmp_path, monkeypatch):
    store, job = make_job(tmp_path, repo, stage="pushed")
    cfg = make_cfg(repo, tmp_path, pr_repo="owner/repo", fork_owner="owner")

    def fake_gh(cfg_, *args, cwd, timeout=120.0):
        return SimpleNamespace(returncode=0, stdout="{not json", stderr="")

    def fake_gate(argv, *, cwd, timeout=300.0, **kwargs):
        return {"ok": True, "rc": 0, "output": "https://github.com/owner/repo/pull/9"}

    monkeypatch.setattr("megacook.selfbuild.runner._gh", fake_gh)
    monkeypatch.setattr("megacook.selfbuild.runner._run_gate", fake_gate)

    assert open_pr(job, store, cfg) == "https://github.com/owner/repo/pull/9"
    assert job["status"] == "done" and job["stage"] == "done"


def test_open_pr_create_failure_raises_git_error_and_leaves_job_pushed(repo, tmp_path,
                                                                       monkeypatch):
    store, job = make_job(tmp_path, repo, stage="pushed")
    cfg = make_cfg(repo, tmp_path, pr_repo="owner/repo", fork_owner="owner")

    def fake_gh(cfg_, *args, cwd, timeout=120.0):
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")

    def fake_gate(argv, *, cwd, timeout=300.0, **kwargs):
        return {"ok": False, "rc": 1, "output": "permission denied"}

    monkeypatch.setattr("megacook.selfbuild.runner._gh", fake_gh)
    monkeypatch.setattr("megacook.selfbuild.runner._run_gate", fake_gate)

    with pytest.raises(GitError, match="gh pr create failed: permission denied"):
        open_pr(job, store, cfg)

    assert job["stage"] == "pushed" and job["status"] != "done"
    assert job.get("pr_url") is None
    assert (store.jobs_dir / f"{job['id']}.pr.md").exists()


# --------------------------------------------------------------------------- sandbox by default

def test_run_tests_executes_inside_bwrap_with_private_tmp(repo, tmp_path, monkeypatch):
    name = f"megacook-sb-probe-{os.getpid()}-{tmp_path.name}"
    host_path = Path("/tmp") / name
    host_path.unlink(missing_ok=True)
    script = repo / "probe.sh"
    script.write_text(f"#!/bin/sh\necho x > /tmp/{name}\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    calls = []
    from megacook.selfbuild import runner as _runner
    real_run = _runner._run_bounded

    def spy(*args, **kwargs):
        calls.append(args[0] if args else kwargs.get("argv"))
        return real_run(*args, **kwargs)

    monkeypatch.setattr("megacook.selfbuild.runner._run_bounded", spy)
    cfg = make_cfg(repo, tmp_path, test_cmd=str(script))

    result = run_tests(repo, cfg)

    assert result["ok"] is True, result["output_tail"]
    assert calls and Path(calls[-1][0]).name == "bwrap"
    assert "--clearenv" in calls[-1]
    assert not host_path.exists()


def test_run_gate_defaults_to_sandbox_clean_env_and_empty_home(repo, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-secret")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "oc-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    probe = repo / "envprobe.py"
    probe.write_text(
        "import os\n"
        "for key in ('CLOUDFLARE_API_TOKEN', 'OPENCODE_GO_API_KEY', 'OPENROUTER_API_KEY'):\n"
        "    assert key not in os.environ, key\n"
        "home = os.environ['HOME']\n"
        "assert not os.path.exists(os.path.join(home, '.ssh'))\n"
        "assert not os.path.exists(os.path.join(home, '.bashrc'))\n"
        "for name in os.listdir(home):\n"
        "    assert os.path.isdir(os.path.join(home, name)), name\n"
        "print('CLEAN')\n",
        encoding="utf-8",
    )

    result = _run_gate([sys.executable, str(probe)], cwd=repo)

    assert result["ok"] is True, result["output"]
    assert "CLEAN" in result["output"]


def test_run_tests_refuses_without_bwrap(repo, tmp_path, monkeypatch):
    monkeypatch.setattr("megacook.selfbuild.runner.sandbox_available", lambda: False)

    def fail(*args, **kwargs):
        raise AssertionError("run_tests fell back to the host when bwrap was missing")

    monkeypatch.setattr("megacook.selfbuild.runner._run_bounded", fail)
    result = run_tests(repo, make_cfg(repo, tmp_path, test_cmd="true"))

    assert result["ok"] is False
    assert "bwrap" in result["output_tail"] and "sandbox" in result["output_tail"]


def test_run_gate_refuses_without_bwrap(tmp_path, monkeypatch):
    monkeypatch.setattr("megacook.selfbuild.runner.sandbox_available", lambda: False)

    def fail(*args, **kwargs):
        raise AssertionError("_run_gate fell back to the host when bwrap was missing")

    monkeypatch.setattr("megacook.selfbuild.runner._run_bounded", fail)
    result = _run_gate(["true"], cwd=tmp_path)

    assert result["ok"] is False and result["missing"] is True
    assert "bwrap" in result["output"] and "sandbox" in result["output"]


def test_sandbox_command_binds_user_site_packages_for_python(tmp_path):
    home = tmp_path / "home"
    site = home / ".local" / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    fake_python = home / ".local" / "bin" / "python3"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_python.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()

    _argv, ro = _sandbox_command(
        [str(fake_python), "-m", "pytest"],
        workdir=work,
        home=str(home),
    )

    assert (str(site.resolve()), str(site)) in ro


def test_sandbox_command_never_binds_all_of_dot_local_or_home(tmp_path):
    home = tmp_path / "home"
    (home / ".local" / "lib").mkdir(parents=True)
    (home / ".local" / "bin").mkdir(parents=True)
    py_local = home / ".local" / "bin" / "python3"
    py_local.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py_local.chmod(0o755)
    (home / "lib").mkdir()
    (home / "bin").mkdir()
    py_home = home / "bin" / "python3"
    py_home.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py_home.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()

    for py in (py_local, py_home):
        _argv, ro = _sandbox_command([str(py), "-m", "pytest"], workdir=work,
                                     home=str(home))
        dests = {d for _s, d in ro}
        assert str(home.resolve()) not in dests
        assert str((home / ".local").resolve()) not in dests


def test_sandbox_command_pins_absolute_argv0_for_bare_name(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    argv, _ro = _sandbox_command(["true"], workdir=work)
    assert argv[0].startswith("/") and Path(argv[0]).name == "true"


def test_run_gate_spoofed_execvp_stderr_is_failure_not_missing(tmp_path):
    gate = tmp_path / "fake_gate"
    gate.write_text("#!/bin/sh\necho 'bwrap: execvp fake' >&2\nexit 1\n", encoding="utf-8")
    gate.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    res = _run_gate([str(gate)], cwd=work)
    assert res["ok"] is False
    assert not res.get("missing")

