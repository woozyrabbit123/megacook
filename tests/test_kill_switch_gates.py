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
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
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


def test_consult_check_kill_switch_config_load_failure_fails_closed(
        tmp_path, monkeypatch):
    """Unparseable/missing explicit config must refuse, not drop the switch."""
    from megacook import config as mconfig
    from megacook.consult import guard
    _no_env_or_user(monkeypatch, tmp_path)
    bad = tmp_path / "config.toml"
    bad.write_text("this is [not toml\n")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(bad))
    with pytest.raises(PolicyRefusal, match="kill switch"):
        guard.check_kill_switch()
    # Explicitly configured but missing config also fails closed.
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "absent.toml"))
    with pytest.raises(PolicyRefusal, match="kill switch"):
        guard.check_kill_switch()
    # No config installed at the default path is benign (defaults only):
    # env/user/system paths are still checked by kill_switch_any(None).
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: tmp_path / "absent.toml")
    guard.check_kill_switch()


def test_load_optional_dangling_symlink_fails_closed(tmp_path, monkeypatch):
    """A dangling config symlink is a broken install, not 'no config'."""
    from megacook import config as mconfig
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    link = tmp_path / "config.toml"
    link.symlink_to(tmp_path / "gone.toml")
    monkeypatch.setattr(mconfig, "config_path", lambda path=None: link)
    with pytest.raises(Exception, match="missing|No such|config"):
        mconfig.load_optional()
    # Genuinely absent default config stays benign.
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: tmp_path / "absent.toml")
    assert mconfig.load_optional() is None


def test_load_optional_unsearchable_parent_fails_closed(tmp_path, monkeypatch):
    """exists() swallows OSError: an unsearchable parent must not read as
    'no config installed' and drop the configured kill-switch path.
    Simulated at lstat (chmod 000 does not stop root in CI containers)."""
    from pathlib import Path

    from megacook import config as mconfig
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    target = tmp_path / "locked" / "config.toml"
    monkeypatch.setattr(mconfig, "config_path", lambda path=None: target)
    real_lstat = Path.lstat

    def denied(self, *a, **k):
        if self == target:
            raise PermissionError(13, "Permission denied", str(self))
        return real_lstat(self, *a, **k)

    monkeypatch.setattr(Path, "lstat", denied)
    with pytest.raises(PermissionError):
        mconfig.load_optional()
    # ENOTDIR (parent component is a file) still proves nothing installed.
    monkeypatch.undo()
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir\n")
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: blocker / "config.toml")
    assert mconfig.load_optional() is None


def _consult_flip_setup(tmp_path, monkeypatch):
    """Configured-path-only switch (absent), fake driver/reader, real limiter.

    MEGACOOK_CONFIG is set so the mocked config.load is reached both at
    305cb4b (guard calls load()) and after the F1 fix (guard calls
    load_optional(), which calls load() when MEGACOOK_CONFIG is set).
    """
    from megacook import config as mconfig
    from megacook.consult import seats as consult_seats
    from megacook.consult.ratelimit import RateLimiter
    _no_env_or_user(monkeypatch, tmp_path)
    kill = tmp_path / "switch-dir" / "kill-switch"
    kill.parent.mkdir(parents=True)
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", lambda *a, **k: {
        "security": {"kill_switch_path": str(kill)}})
    delivered = []

    def fake_deliver(tab, prompt, marker, end_marker=None, **kw):
        delivered.append(marker)
        return {"status": "answered", "text": "ok", "delivered": True}
    monkeypatch.setattr(consult_seats.reader, "deliver_and_read", fake_deliver)
    return consult_seats, RateLimiter, kill, delivered


def test_consult_rechecks_configured_kill_switch_before_each_seat_send(
        tmp_path, monkeypatch):
    """F2: switch flipped after entry (during tab open) stops every send."""
    _seats, RateLimiter, kill, delivered = _consult_flip_setup(
        tmp_path, monkeypatch)

    class FlipDriver:
        def health(self):
            return {"Browser": "FakeChrome/1.0"}

        def ensure_tab(self, surface):
            kill.write_text("stop\n")  # flipped after the entry check
            return object()

    with pytest.raises(PolicyRefusal, match="kill switch"):
        run_consult(question="q", seats="propose:perplexity,attack:grok",
                    consult_id="f2flip1", home=tmp_path / "consult-home",
                    driver=FlipDriver(),
                    limiter=RateLimiter(home=tmp_path / "consult-home"),
                    ledger_path=tmp_path / "ledger.jsonl",
                    answer_timeout=1, poll=0.1)
    assert delivered == []
    assert not (tmp_path / "ledger.jsonl").exists()


def test_consult_kill_switch_recheck_runs_once_per_seat_when_off(
        tmp_path, monkeypatch):
    """F2 pin: 1 entry check + 1 recheck per seat; off switch still sends."""
    from megacook.consult import guard
    _seats, RateLimiter, _kill, delivered = _consult_flip_setup(
        tmp_path, monkeypatch)
    real_check = guard.check_kill_switch
    calls = []

    def counting_check(cfg=None):
        calls.append(1)
        return real_check(cfg)
    monkeypatch.setattr(guard, "check_kill_switch", counting_check)

    class Tab:
        def screenshot_png(self):
            return b"\x89PNG\r\n\x1a\n" + b"\x00" * 8

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1.0"}

        def ensure_tab(self, surface):
            return Tab()

    out = run_consult(question="q", seats="propose:perplexity,attack:grok",
                      consult_id="f2count1", home=tmp_path / "consult-home",
                      driver=Driver(),
                      limiter=RateLimiter(home=tmp_path / "consult-home"),
                      ledger_path=tmp_path / "ledger.jsonl",
                      answer_timeout=1, poll=0.1)
    assert out["sent"] is True and len(delivered) == 2
    assert len(calls) == 3  # entry + one recheck per seat (2 seats)



def test_selfbuild_kill_switch_help_text_complete():
    from megacook.selfbuild import cli
    import argparse
    run_help = ""
    for action in cli.build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            run_help = action.choices["run"].format_help()
    assert ("also honour this kill-switch file in addition to the "
            "configured security.kill_switch_path") in " ".join(run_help.split())


def test_worker_pool_without_configured_path_lazy_loads_config(
        tmp_path, monkeypatch):
    """Directly constructed pool (no security section) honours on-disk config,
    and a broken config blocks run_once instead of running ungated."""
    from megacook import config as mconfig
    _no_env_or_user(monkeypatch, tmp_path)
    kill = tmp_path / "configured-switch"
    kill.write_text("stop\n")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", lambda *a, **k: {
        "security": {"kill_switch_path": str(kill)}})
    called = []
    pool = WorkerPool({"server": {"state_dir": str(tmp_path / "state")}},
                      runner=lambda *a, **k: called.append(1),
                      discover=lambda _: ["big-pickle"])
    pool.enqueue({"id": "blocked-by-configured-switch", "prompt": "p"})
    summary = pool.run_once(desired=1)
    assert summary["ran"] == 0 and "kill switch" in summary["blocked"]
    assert called == [] and pool.queue_depth() == 1

    def broken(*a, **k):
        raise ValueError("invalid configuration")
    monkeypatch.setattr(mconfig, "load", broken)
    summary = pool.run_once(desired=1)
    assert summary["ran"] == 0 and "kill switch" in summary["blocked"]
    assert called == [] and pool.queue_depth() == 1


def test_worker_pool_none_or_empty_cfg_lazy_loads_or_refuses(
        tmp_path, monkeypatch):
    """cfg=None/{} must not silently run ungated: load config or refuse."""
    from megacook import config as mconfig
    from megacook.opencode_workers import OpenCodeWorkerError
    _no_env_or_user(monkeypatch, tmp_path)
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: tmp_path / "absent.toml")
    for bad_cfg in (None, {}):
        with pytest.raises(OpenCodeWorkerError, match="config"):
            WorkerPool(bad_cfg, discover=lambda _: ["big-pickle"])
    # With a loadable config, cfg=None adopts it (incl. its state_dir).
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", lambda *a, **k: {
        "server": {"state_dir": str(tmp_path / "state")},
        "security": {"kill_switch_path": str(tmp_path / "switch")}})
    pool = WorkerPool(None, discover=lambda _: ["big-pickle"])
    assert pool.cfg["security"]["kill_switch_path"] == str(tmp_path / "switch")


# --- F3/F5: stale/explicit cfg, XDG user switch, relative configured path ---

def _isolate_kill_env(monkeypatch, tmp_path):
    """No env/system/user/XDG switch and no installed config, unless a test
    opts back in.  config_path is pinned absent so load_optional() is benign
    (None) until MEGACOOK_CONFIG is set, when the patched load() runs."""
    from megacook import config as mconfig, privacy
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    monkeypatch.delenv("MEGACOOK_CONFIG", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(privacy, "SYSTEM_KILL_SWITCH",
                        str(tmp_path / "absent-system-switch"))
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: tmp_path / "absent-config.toml")
    return mconfig, privacy


def test_kill_switch_any_reloads_configured_path_for_explicit_and_stale_cfg(
        cfg, store, tmp_path, monkeypatch):
    """F3: {} / stale cfg / long-lived pool / BuildConfig(None) must not drop
    the currently configured kill_switch_path; paths only ever accumulate."""
    from megacook.consult import guard
    from megacook.selfbuild.runner import _kill_switch_active
    mconfig, privacy = _isolate_kill_env(monkeypatch, tmp_path)
    configured = tmp_path / "configured-switch"
    configured.write_text("stop\n")
    # The config on disk now points at the flipped switch; every caller below
    # holds either no path or a stale absent one.
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", lambda *a, **k: {
        "security": {"kill_switch_path": str(configured)}})
    stale = {"security": {"kill_switch_path": str(tmp_path / "absent-old")}}
    assert privacy.kill_switch_any({}) is True
    assert privacy.kill_switch_any(stale) is True
    assert privacy.kill_switch_any_paths(None) is True
    assert _kill_switch_active(BuildConfig(
        repo=tmp_path, kill_switch_path=None)) is True
    with pytest.raises(PolicyRefusal, match="kill switch"):
        guard.check_kill_switch({})
    work = tmp_path / "work"
    result = run_worker("opencode/big-pickle", "hello", work, cfg={},
                        opencode_bin=str(tmp_path / "opencode"), sandbox=False)
    assert result.success is False and "kill switch" in (result.error or "")
    assert not work.exists()
    # Pool built once with the stale cfg fixture: a later config move of the
    # switch path is picked up on the next drain, queue left intact.
    called = []
    pool = WorkerPool(cfg, store,
                      runner=lambda *a, **k: called.append(1),
                      discover=lambda _: ["big-pickle"])
    pool.enqueue({"id": "blocked-by-moved-switch", "prompt": "p"})
    summary = pool.run_once(desired=1)
    assert summary["ran"] == 0 and "kill switch" in summary["blocked"]
    assert called == [] and pool.queue_depth() == 1


def test_kill_switch_any_config_reload_failure_fails_closed(tmp_path, monkeypatch):
    """F3: if the current config cannot be loaded, an explicit/stale cfg
    cannot prove the configured switch is off, so the check reads ON.
    No config installed at all stays benign (defaults only)."""
    mconfig, privacy = _isolate_kill_env(monkeypatch, tmp_path)
    assert privacy.kill_switch_any({}) is False
    assert privacy.kill_switch_any_paths(None) is False

    def broken(*a, **k):
        raise ValueError("invalid configuration")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(mconfig, "load", broken)
    assert privacy.kill_switch_any({}) is True
    assert privacy.kill_switch_any(
        {"security": {"kill_switch_path": str(tmp_path / "absent")}}) is True
    assert privacy.kill_switch_any_paths(None) is True


def test_xdg_config_home_user_kill_switch_honoured(tmp_path, monkeypatch):
    """F5: a switch beside the XDG config counts; a relative
    XDG_CONFIG_HOME is ignored (XDG spec), never resolved against CWD."""
    _mconfig, privacy = _isolate_kill_env(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    relative = tmp_path / "relxdg" / "megacook" / "kill-switch"
    relative.parent.mkdir(parents=True)
    relative.write_text("stop\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", "relxdg")
    assert privacy.kill_switch_any({}) is False
    xdg_switch = tmp_path / "xdg" / "megacook" / "kill-switch"
    xdg_switch.parent.mkdir(parents=True)
    xdg_switch.write_text("stop\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert privacy.kill_switch_any({}) is True
    assert privacy.kill_switch_any_paths(None) is True


@pytest.mark.parametrize("bad", [
    "kill-switch", "./kill-switch", "../kill-switch", " ~/kill-switch",
    "/tmp/bad\x00kill-switch", "~other/kill-switch",
])
def test_relative_configured_kill_switch_path_rejected(bad):
    """F5: security.kill_switch_path must be absolute or ~/...; a relative
    path would resolve against each process's CWD, so processes launched
    from different directories would check different files."""
    import copy
    import tomllib
    from megacook.config import DEFAULT_TEMPLATE, ConfigError, validate
    with DEFAULT_TEMPLATE.open("rb") as fh:
        base = tomllib.load(fh)
    cfg = copy.deepcopy(base)
    cfg["security"]["kill_switch_path"] = bad
    with pytest.raises(ConfigError, match="kill_switch_path"):
        validate(cfg)
    for good in ("/etc/megacook/kill-switch", "~/.config/megacook/kill-switch"):
        cfg = copy.deepcopy(base)
        cfg["security"]["kill_switch_path"] = good
        assert validate(cfg)["security"]["kill_switch_path"] == good


def test_load_optional_template_only_is_no_config_installed(tmp_path, monkeypatch):
    """F6: config_path() falls back to the bundled template when nothing is
    installed; load_optional() must read that as None (benign defaults), not
    load the template and fail closed on its production permissions in a
    dev checkout.  Its kill_switch_path is the system path, already checked
    unconditionally, so no configured path is dropped."""
    mconfig, privacy = _isolate_kill_env(monkeypatch, tmp_path)
    monkeypatch.setattr(mconfig, "config_path",
                        lambda path=None: mconfig.DEFAULT_TEMPLATE)
    assert mconfig.load_optional() is None
    assert privacy.kill_switch_any({}) is False
    assert privacy.kill_switch_any_paths(None) is False
