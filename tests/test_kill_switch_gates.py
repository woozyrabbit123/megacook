"""The kill switch must stop every outbound/worker path, not just the router."""
from __future__ import annotations

import pytest

from megacook.consult.errors import PolicyRefusal
from megacook.consult.seats import run_consult
from megacook.opencode_workers import WorkerPool, run_worker
from megacook.selfbuild.checkpoint import JobStore
from megacook.selfbuild.runner import BuildConfig, run_job, run_rounds


@pytest.mark.parametrize("via", ["env", "user-file"])
def test_opencode_run_worker_refuses_when_kill_switch_on(tmp_path, monkeypatch, via):
    if via == "env":
        monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    else:
        monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
        home = tmp_path / "home"
        kill = home / ".config" / "megacook" / "kill-switch"
        kill.parent.mkdir(parents=True)
        kill.write_text("stop\n")
        monkeypatch.setenv("HOME", str(home))
    work = tmp_path / "work"
    result = run_worker("opencode/big-pickle", "hello", work,
                        opencode_bin=str(tmp_path / "opencode"), sandbox=False)
    assert result.success is False
    assert "kill switch" in (result.error or "")
    assert not work.exists()


def test_worker_pool_run_once_refuses_when_kill_switch_on(cfg, store, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    called = []

    def runner(*args, **kwargs):
        called.append(1)
        raise AssertionError("runner must not run while the kill switch is active")

    pool = WorkerPool(cfg, store, runner=runner, discover=lambda _: ["big-pickle"])
    pool.enqueue({"id": "blocked-by-kill-switch", "prompt": "p"})
    summary = pool.run_once(desired=1)
    assert summary["ran"] == 0 and summary["succeeded"] == 0
    assert "kill switch" in summary["blocked"]
    assert called == []
    assert pool.queue_depth() == 1


def test_selfbuild_run_job_parks_when_kill_switch_on(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    repo = tmp_path / "repo"
    store = JobStore(tmp_path / "state")
    job = store.create("Make a small change", repo=repo, base="main", base_branch="main")
    cfg = BuildConfig(repo=repo, work_root=tmp_path / "worktrees")
    out = run_job(job, store, cfg, None)
    assert out["status"] == "parked"
    assert "kill switch" in out["parked_reason"]
    assert not repo.exists()


def test_consult_refuses_when_kill_switch_on(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    with pytest.raises(PolicyRefusal, match="kill switch"):
        run_consult(question="Is this allowed?", seats="propose:perplexity,attack:grok",
                    dry_run=True, home=tmp_path / "consult-home", consult_id="kill001")
    assert not (tmp_path / "consult-home").exists()


def test_selfbuild_run_job_honours_configured_kill_switch_path(tmp_path, monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # empty home: no user switch
    kill = tmp_path / "switch-dir" / "kill-switch"      # only the configured path exists
    kill.parent.mkdir(parents=True)
    kill.write_text("stop\n")
    repo = tmp_path / "repo"
    store = JobStore(tmp_path / "state")
    job = store.create("Make a small change", repo=repo, base="main", base_branch="main")
    cfg = BuildConfig(repo=repo, work_root=tmp_path / "worktrees",
                      kill_switch_path=str(kill))
    out = run_job(job, store, cfg, None)
    assert out["status"] == "parked"
    assert "kill switch" in out["parked_reason"]
    assert not repo.exists()


def test_selfbuild_run_rounds_honours_configured_kill_switch_path(tmp_path, monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    kill = tmp_path / "switch-dir" / "kill-switch"
    kill.parent.mkdir(parents=True)
    kill.write_text("stop\n")
    repo = tmp_path / "repo"
    store = JobStore(tmp_path / "state")
    job = store.create("Make a small change", repo=repo, base="main", base_branch="main")
    job["worktree"] = str(tmp_path / "wt")
    cfg = BuildConfig(repo=repo, work_root=tmp_path / "worktrees",
                      kill_switch_path=str(kill))
    assert run_rounds(job, store, cfg, None) is False
    assert job["status"] == "parked"
    assert "kill switch" in job["parked_reason"]


# --- #204 review blockers: the switch must be read from config and rechecked --

def test_selfbuild_cli_defaults_kill_switch_path_from_config(tmp_path, monkeypatch):
    """No --kill-switch-path on the CLI: security.kill_switch_path still counts."""
    from pathlib import Path as _P
    from types import SimpleNamespace
    from megacook.selfbuild import cli

    tpl = (_P(cli.__file__).resolve().parent.parent / "config.toml").read_text()
    kill_dir = tmp_path / "switch-dir"
    kill_dir.mkdir()
    kill = kill_dir / "kill-switch"
    assert 'kill_switch_path = "/etc/megacook/kill-switch"' in tpl
    cfg_dir = tmp_path / "cfgdir"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "config.toml"
    cfg_file.write_text(tpl.replace('kill_switch_path = "/etc/megacook/kill-switch"',
                                    f'kill_switch_path = "{kill}"'))
    cfg_file.chmod(0o444)
    kill_dir.chmod(0o555)
    cfg_dir.chmod(0o555)
    monkeypatch.setenv("MEGACOOK_CONFIG", str(cfg_file))

    args = SimpleNamespace(repo=str(tmp_path / "repo"), base="main", base_branch="main",
                           test_cmd="true", max_rounds=1, stuck_after=2, gates="",
                           gitleaks_bin="gitleaks", secgate_cmd="", allow_missing_gates=False,
                           fork_remote="origin", fork_owner=None, pr_repo="r", no_draft=False,
                           gh_bin="gh", json=True)
    cfg = cli.config_from_args(args)
    assert cfg.kill_switch_path == str(kill)

    # An explicit flag still wins over the configured path.
    args.kill_switch_path = str(tmp_path / "flag-switch")
    assert cli.config_from_args(args).kill_switch_path == str(tmp_path / "flag-switch")


def test_consult_check_kill_switch_honours_configured_path(tmp_path, monkeypatch):
    from megacook import config as mconfig
    from megacook.consult import guard

    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    kill = tmp_path / "switch-dir" / "kill-switch"
    kill.parent.mkdir(parents=True)
    monkeypatch.setattr(mconfig, "load", lambda *a, **k: {
        "security": {"kill_switch_path": str(kill)}})

    guard.check_kill_switch()          # no switch file yet: allowed
    kill.write_text("stop\n")
    with pytest.raises(PolicyRefusal, match="kill switch"):
        guard.check_kill_switch()


def _tiny_repo(tmp_path):
    import subprocess
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-qm", "base"], check=True)
    return r


def test_run_rounds_rechecks_switch_before_each_round(tmp_path, monkeypatch):
    """A switch flipped during round 1 stops round 2 from starting a worker."""
    from types import SimpleNamespace
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    kill = tmp_path / "switch-dir" / "kill-switch"
    kill.parent.mkdir(parents=True)
    repo = _tiny_repo(tmp_path)
    store = JobStore(tmp_path / "state")
    job = store.create("Make a small change", repo=repo, base="main", base_branch="main")
    job["worktree"] = str(repo)
    job["max_rounds"] = 4
    cfg = BuildConfig(repo=repo, work_root=tmp_path / "worktrees",
                      kill_switch_path=str(kill))

    calls = []

    class FlipWorker:
        def run_with_failover(self, prompt, *, workdir, rotate=0):
            calls.append(rotate)
            kill.write_text("stop\n")
            return SimpleNamespace(ok=False, model="m", seconds=0.1, tokens={},
                                   error="boom", rate_limited=False)

    assert run_rounds(job, store, cfg, FlipWorker()) is False
    assert len(calls) == 1              # round 2 never ran
    assert job["status"] == "parked"
    assert "kill switch" in job["parked_reason"]


def test_run_job_refuses_to_push_or_open_pr_after_switch_flipped(tmp_path, monkeypatch):
    """A switch flipped after the commit still blocks the push and the PR."""
    from megacook.selfbuild import runner as R
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    kill = tmp_path / "switch-dir" / "kill-switch"
    kill.parent.mkdir(parents=True)
    repo = _tiny_repo(tmp_path)
    store = JobStore(tmp_path / "state")
    job = store.create("Make a small change", repo=repo, base="main", base_branch="main")
    job["stage"] = "gated"
    job["worktree"] = str(repo)
    store.save(job)
    cfg = BuildConfig(repo=repo, work_root=tmp_path / "worktrees",
                      kill_switch_path=str(kill), fork_remote="origin")

    def commit_then_switch_on(j, st, c):
        kill.write_text("stop\n")
        j["stage"] = "committed"

    pushed = []
    monkeypatch.setattr(R, "commit_job", commit_then_switch_on)
    monkeypatch.setattr(R, "push_job", lambda *a, **k: pushed.append(1))
    out = run_job(job, store, cfg, None)
    assert out["status"] == "parked"
    assert "kill switch" in out["parked_reason"]
    assert pushed == []
    assert not out.get("pr_url")


def test_selfbuild_worker_refuses_when_configured_switch_is_on(tmp_path, monkeypatch):
    from megacook.selfbuild.worker import OpencodeCodeWorker
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    kill = tmp_path / "switch-dir" / "kill-switch"
    kill.parent.mkdir(parents=True)
    kill.write_text("stop\n")
    worker = OpencodeCodeWorker(sandbox=False, kill_switch_path=str(kill))
    work = tmp_path / "wt"
    work.mkdir()
    res = worker.run("do the thing", workdir=work)
    assert res.ok is False and "kill switch" in (res.error or "")
    res = worker.run_with_failover("do the thing", workdir=work)
    assert res.ok is False and "kill switch" in (res.error or "")
