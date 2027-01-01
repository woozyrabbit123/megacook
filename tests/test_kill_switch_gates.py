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
    assert cfg.kill_switch_path == (str(kill),)

    # The flag ADDS to the configured path; it never replaces it.
    args.kill_switch_path = str(tmp_path / "flag-switch")
    assert cli.config_from_args(args).kill_switch_path == (
        str(kill), str(tmp_path / "flag-switch"))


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


# --- BLOCK fixes: claims 1-4 (paths only accumulate, OR) --------------------

def _no_env_or_user(monkeypatch, tmp_path):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_system_kill_switch_blocks_despite_configured_path(tmp_path, monkeypatch):
    """Claim 1 regression: system path is ORed in for None/{}/custom cfg."""
    from megacook import privacy
    _no_env_or_user(monkeypatch, tmp_path)
    system = tmp_path / "system-kill-switch"
    system.write_text("stop\n")
    monkeypatch.setattr(privacy, "SYSTEM_KILL_SWITCH", str(system))
    assert privacy.kill_switch_any(None) is True
    assert privacy.kill_switch_any({}) is True
    assert privacy.kill_switch_any(
        {"security": {"kill_switch_path": str(tmp_path / "absent-custom")}}) is True


def test_empty_path_tuple_still_checks_system_and_env(tmp_path, monkeypatch):
    """Empty/None path set must not skip the base env/system/user checks."""
    from megacook import privacy
    from megacook.selfbuild.runner import _kill_switch_active
    _no_env_or_user(monkeypatch, tmp_path)
    system = tmp_path / "system-kill-switch"
    monkeypatch.setattr(privacy, "SYSTEM_KILL_SWITCH", str(system))
    assert privacy.kill_switch_any_paths(()) is False
    assert privacy.kill_switch_any_paths(None) is False
    system.write_text("stop\n")
    assert privacy.kill_switch_any_paths(()) is True
    assert privacy.kill_switch_any_paths((None, "")) is True
    assert _kill_switch_active(BuildConfig(
        repo=tmp_path, kill_switch_path=())) is True
    system.unlink()
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    assert privacy.kill_switch_any_paths(()) is True


def test_cli_flag_and_configured_both_honoured(tmp_path, monkeypatch):
    """Claim 2: flipping only the configured file parks despite the flag."""
    from megacook.selfbuild.runner import _kill_switch_active
    _no_env_or_user(monkeypatch, tmp_path)
    configured = tmp_path / "configured-switch"
    configured.write_text("stop\n")
    cfg = BuildConfig(repo=tmp_path, kill_switch_path=(
        str(configured), str(tmp_path / "flag-switch-absent")))
    assert _kill_switch_active(cfg) is True


def test_cli_config_load_failure_fails_closed(tmp_path, monkeypatch):
    """Broken config must not silently drop the configured switch path."""
    from types import SimpleNamespace
    from megacook.selfbuild import cli
    bad = tmp_path / "config.toml"
    bad.write_text("this is [not toml\n")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(bad))
    args = SimpleNamespace(repo=str(tmp_path / "repo"), base="main",
                           base_branch="main", test_cmd="true", max_rounds=1,
                           stuck_after=2, gates="", gitleaks_bin="gitleaks",
                           secgate_cmd="", allow_missing_gates=False,
                           fork_remote="origin", fork_owner=None, pr_repo="r",
                           no_draft=False, gh_bin="gh", json=True,
                           kill_switch_path=str(tmp_path / "flag-switch"))
    with pytest.raises(OSError, match="refusing to run ungated"):
        cli.config_from_args(args)
    # An explicitly configured but missing config also fails closed.
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "absent.toml"))
    with pytest.raises(OSError, match="refusing to run ungated"):
        cli.config_from_args(args)
    # No config installed at the default path is benign: flag-only union.
    from megacook import config as mconfig
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: tmp_path / "absent.toml")
    assert cli.config_from_args(args).kill_switch_path == (
        str(tmp_path / "flag-switch"),)


def test_run_worker_cfg_none_lazy_loads_configured_path(tmp_path, monkeypatch):
    """Claim 3: direct run_worker(cfg=None) honours configured path."""
    from megacook import config as mconfig
    _no_env_or_user(monkeypatch, tmp_path)
    kill = tmp_path / "configured-switch"
    kill.write_text("stop\n")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", lambda *a, **k: {
        "security": {"kill_switch_path": str(kill)}})
    work = tmp_path / "work"
    result = run_worker("opencode/big-pickle", "hello", work,
                        opencode_bin=str(tmp_path / "opencode"), sandbox=False)
    assert result.success is False and "kill switch" in (result.error or "")
    assert not work.exists()


def test_run_worker_explicit_cfg_not_reloaded_and_load_failure_refuses(
        tmp_path, monkeypatch):
    from megacook import config as mconfig
    from megacook.opencode_workers import OpenCodeWorkerError
    _no_env_or_user(monkeypatch, tmp_path)

    def boom(*a, **k):
        raise AssertionError("explicit cfg must not trigger a reload")
    monkeypatch.setattr(mconfig, "load", boom)
    with pytest.raises(OpenCodeWorkerError, match="not an 'opencode"):
        run_worker("bad-model", "hello", tmp_path / "w", cfg={}, sandbox=False)

    def broken(*a, **k):
        raise ValueError("invalid configuration")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", broken)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "w2",
                        sandbox=False)
    assert result.success is False
    assert "refusing to run a worker" in (result.error or "")
    assert not (tmp_path / "w2").exists()

    # No config at the default path: defaults only, gate still checked.
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: tmp_path / "absent.toml")
    monkeypatch.setattr(mconfig, "load", boom)
    with pytest.raises(OpenCodeWorkerError, match="not an 'opencode"):
        run_worker("bad-model", "hello", tmp_path / "w3", sandbox=False)


def test_run_job_does_not_mutate_worker_kill_switch_path(tmp_path, monkeypatch):
    """Claim 4: per-job path is explicit, worker state untouched (incl. park)."""
    from megacook.selfbuild import runner as R
    _no_env_or_user(monkeypatch, tmp_path)
    repo = _tiny_repo(tmp_path)
    store = JobStore(tmp_path / "state")
    job = store.create("Make a small change", repo=repo, base="main",
                       base_branch="main")
    job["stage"] = "prepared"
    job["worktree"] = str(repo)
    store.save(job)
    seen = []

    class Worker:
        kill_switch_path = str(tmp_path / "worker-own-switch")
        def run_with_failover(self, prompt, *, workdir, rotate=0,
                              kill_switch_path=None):
            seen.append((self.kill_switch_path, kill_switch_path))
            from types import SimpleNamespace
            return SimpleNamespace(ok=False, model="m", seconds=0.1,
                                   tokens={}, error="boom",
                                   rate_limited=False)
    worker = Worker()
    cfg = BuildConfig(repo=repo, work_root=tmp_path / "worktrees",
                      max_rounds=1,
                      kill_switch_path=(str(tmp_path / "job-switch"),))
    out = run_job(job, store, cfg, worker)
    assert worker.kill_switch_path == str(tmp_path / "worker-own-switch")
    assert seen == [(str(tmp_path / "worker-own-switch"),
                     (str(tmp_path / "job-switch"),))]
    assert out["status"] == "parked"


def test_worker_explicit_path_unions_with_own_path(tmp_path, monkeypatch):
    from megacook.selfbuild.worker import CommandWorker, OpencodeCodeWorker
    _no_env_or_user(monkeypatch, tmp_path)
    kill = tmp_path / "job-switch"
    kill.write_text("stop\n")
    work = tmp_path / "wt"
    work.mkdir()
    worker = OpencodeCodeWorker(
        sandbox=False, kill_switch_path=str(tmp_path / "absent-own"))
    res = worker.run("do it", workdir=work, kill_switch_path=(str(kill),))
    assert res.ok is False and "kill switch" in (res.error or "")
    cmd = CommandWorker(["/bin/true"], sandbox=False,
                        kill_switch_path=str(tmp_path / "absent-own"))
    res = cmd.run_with_failover("do it", workdir=work,
                                kill_switch_path=str(kill))
    assert res.ok is False and "kill switch" in (res.error or "")
