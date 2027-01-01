"""crew.py branch/base/job-id validation: no force-reset, no duplicate races.

Proof tests: on main @ 378ef63 `validate_branch` accepted refs/heads/main,
-f, refspecs and HEAD (exact-match guard only), `worktree add -B` force-reset
an existing branch, duplicate job ids/branches raced, and --parallel 0 /
empty jobs crashed the pool with a traceback.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CREW = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew"
sys.path.insert(0, str(CREW))

import crew  # noqa: E402


# --- branch / base spelling -------------------------------------------------

@pytest.mark.parametrize("branch", [
    "refs/heads/main", "refs/heads/crew/x", "refs/remotes/origin/main",
    "-f", "--force", "-B", "crew/x:main", ":main", "HEAD", "head",
    "main", "master", "Main", "MASTER", "crew/../main", "crew//x",
    "crew/x.lock", "crew/x.LOCK", ".crew", "crew/.x", "crew/x.", "crew x", "crew\tx",
    "crew@{1}", "crew~1", "crew^1", "crew?x", "crew*x", "crew[x",
    "crew\\x", "", " crew/x", "crew/x ", "/crew/x", "crew/x/",
    "crew/" + "x" * 250,
])
def test_validate_branch_refuses_non_plain_or_protected(branch):
    with pytest.raises(ValueError):
        crew.validate_branch(branch, "main")


@pytest.mark.parametrize("branch", [None, 123, ["crew/x"], {"b": 1}])
def test_validate_branch_refuses_non_string(branch):
    with pytest.raises(ValueError):
        crew.validate_branch(branch, "main")


@pytest.mark.parametrize("base", [
    "refs/heads/main", "-f", "--upload-pack=touch", "main:evil", "HEAD",
    "", " main", "main ", "a..b", "a b", None, 42,
])
def test_validate_branch_refuses_bad_base(base):
    with pytest.raises(ValueError):
        crew.validate_branch("crew/x", base)


def test_validate_branch_accepts_plain_names():
    assert crew.validate_branch("crew/x", "main") == "crew/x"
    assert crew.validate_branch("feature-1.2_x", "release/2027") == "feature-1.2_x"
    with pytest.raises(ValueError):
        crew.validate_branch("release", "release")


# --- job ids / jobs file shape ----------------------------------------------

@pytest.mark.parametrize("jid", [
    "../evil", "a/b", "-x", ".hidden", "a b", "a\tb", "", "x" * 65,
    "a..b", "a.", None, 7,
])
def test_validate_job_id_refuses_path_unsafe(jid):
    with pytest.raises(ValueError):
        crew.validate_job_id(jid)


def test_validate_job_id_accepts_plain():
    assert crew.validate_job_id("expense-splitter_1.2") == "expense-splitter_1.2"


def _job(jid, **kw):
    return {"id": jid, "engine": "opencode", **kw}


def test_validate_jobs_refuses_duplicates_and_bad_shape():
    bad = [
        [],                                    # empty
        "not-a-list",
        [None],
        [{"engine": "opencode"}],              # missing id
        [{"id": "a"}],                         # missing engine
        [_job("../evil")],
        [_job("a"), _job("a")],                # duplicate id
        [_job("a", branch="crew/same"), _job("b", branch="crew/same")],
        [_job("a"), _job("b", branch="crew/a")],   # dup via default branch
        [_job("JobA"), _job("joba")],              # dup id, casefold
        [_job("a", branch="crew/X"), _job("b", branch="crew/x")],
        [_job("a", branch="refs/heads/main")],
        [_job(f"j{i}") for i in range(crew.MAX_JOBS + 1)],  # huge
    ]
    for jobs in bad:
        with pytest.raises(ValueError):
            crew.validate_jobs(jobs, 5)


@pytest.mark.parametrize("parallel", [0, -1, "5", None, True])
def test_validate_jobs_refuses_bad_parallel(parallel):
    with pytest.raises(ValueError):
        crew.validate_jobs([_job("a")], parallel)


def test_validate_jobs_accepts_normal():
    crew.validate_jobs([_job("a"), _job("b", branch="crew/custom")], 2)


# --- run_job: refused before any git / sandbox ------------------------------

def _args(tmp_path, repo="/nonexistent"):
    return SimpleNamespace(
        repo=str(repo), timeout=10, worktree_root=str(tmp_path / "worktrees"),
        log_dir=str(tmp_path / "logs"), pr=False,
        upstream="woozyrabbit123/megacook", head_owner="Woozyrabbit")


@pytest.mark.parametrize("job", [
    _job("j1", branch="refs/heads/main"),
    _job("j2", branch="-f"),
    _job("j3", branch="crew/x:main"),
    _job("../evil"),
    _job("j4", base="-f"),
])
def test_run_job_refused_before_any_git(tmp_path, monkeypatch, job):
    calls = []
    monkeypatch.setattr(crew, "sh", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(crew, "run_sandbox",
                        lambda *a, **k: calls.append(("sandbox",)))
    res = crew.run_job(job, _args(tmp_path))
    assert res.get("error"), res
    assert calls == [], f"git/sandbox attempted for refused job: {calls}"
    assert not (tmp_path / "worktrees").exists()


def _git(repo, *argv):
    return subprocess.run(["git", "-C", str(repo), *argv],
                          capture_output=True, text=True, timeout=60)


def _make_repo(path):
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)],
                   check=True, timeout=60)
    (path / "a.txt").write_text("one\n", encoding="utf-8")
    _git(path, "add", "-A")
    assert _git(path, "-c", "user.name=t", "-c", "user.email=t@t",
                "commit", "-qm", "one").returncode == 0
    return path


def test_existing_branch_is_not_force_reset(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")
    assert _git(repo, "branch", "crew/existing").returncode == 0
    pinned = _git(repo, "rev-parse", "crew/existing").stdout.strip()
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "add", "-A")
    assert _git(repo, "-c", "user.name=t", "-c", "user.email=t@t",
                "commit", "-qm", "two").returncode == 0
    assert _git(repo, "rev-parse", "main").stdout.strip() != pinned
    calls = []
    monkeypatch.setattr(crew, "run_sandbox",
                        lambda *a, **k: calls.append(a) or {
                            "rc": 0, "timed_out": False, "seconds": 0.01,
                            "run_dir": str(tmp_path / "run")})
    res = crew.run_job(_job("j-exist", branch="crew/existing"),
                       _args(tmp_path, repo))
    assert res.get("error"), res
    assert calls == [], "sandbox ran despite pre-existing branch"
    assert _git(repo, "rev-parse", "crew/existing").stdout.strip() == pinned, \
        "existing branch was force-reset"


def test_symlinked_worktree_path_refused(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")
    root = tmp_path / "worktrees"
    root.mkdir()
    (root / "j-link").symlink_to(tmp_path / "elsewhere")  # broken symlink
    calls = []
    monkeypatch.setattr(crew, "run_sandbox",
                        lambda *a, **k: calls.append(a))
    res = crew.run_job(_job("j-link"), _args(tmp_path, repo))
    assert res.get("error"), res
    assert calls == []


def test_symlinked_log_path_refused_before_git(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "j-log.log").symlink_to(tmp_path / "elsewhere.log")
    calls = []
    monkeypatch.setattr(crew, "sh", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(crew, "run_sandbox", lambda *a, **k: calls.append(a))
    res = crew.run_job(_job("j-log"), _args(tmp_path))
    assert res.get("error"), res
    assert calls == []
    assert not (tmp_path / "worktrees").exists()


def test_normal_job_still_runs(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")

    def fake(workdir, cmd, **kw):
        Path(kw["log_path"]).parent.mkdir(parents=True, exist_ok=True)
        return {"rc": 0, "timed_out": False, "seconds": 0.01,
                "run_dir": str(tmp_path / "run")}

    monkeypatch.setattr(crew, "run_sandbox", fake)
    res = crew.run_job(_job("j-ok"), _args(tmp_path, repo))
    assert not res.get("error"), res
    assert res["branch"] == "crew/j-ok" and res["rc"] == 0
    assert _git(repo, "rev-parse", "--verify", "crew/j-ok").returncode == 0


# --- main(): clean non-zero exit, no worktrees, no traceback ----------------

def _run_main(tmp_path, monkeypatch, jobs_obj, *extra):
    jobs_file = tmp_path / "jobs.json"
    jobs_file.write_text(
        jobs_obj if isinstance(jobs_obj, str) else json.dumps(jobs_obj),
        encoding="utf-8")
    argv = ["crew.py", "run", "--jobs", str(jobs_file),
            "--repo", str(tmp_path / "repo"),
            "--worktree-root", str(tmp_path / "worktrees"),
            "--log-dir", str(tmp_path / "logs"),
            "--out", str(tmp_path / "out.json"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return crew.main()


@pytest.mark.parametrize("jobs_obj,extra", [
    ({"jobs": []}, ()),
    ({"jobs": [_job("a")]}, ("--parallel", "0")),
    ({"jobs": [_job("a"), _job("a")]}, ()),
    ({"jobs": [_job("a", branch="crew/s"), _job("b", branch="crew/s")]}, ()),
    ({"nope": []}, ()),
    ("{not json", ()),
    ({"jobs": [_job("a", branch="refs/heads/main")]}, ()),
])
def test_main_refuses_bad_jobs_cleanly(tmp_path, monkeypatch, jobs_obj, extra):
    assert _run_main(tmp_path, monkeypatch, jobs_obj, *extra) == 2
    assert not (tmp_path / "worktrees").exists()
