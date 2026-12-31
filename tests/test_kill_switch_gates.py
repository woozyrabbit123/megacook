"""The kill switch must stop every outbound/worker path, not just the router."""
from __future__ import annotations

import pytest

from megacook.consult.errors import PolicyRefusal
from megacook.consult.seats import run_consult
from megacook.opencode_workers import WorkerPool, run_worker
from megacook.selfbuild.checkpoint import JobStore
from megacook.selfbuild.runner import BuildConfig, run_job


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
