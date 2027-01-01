"""Regression: next_job tolerates a request file vanishing between glob and stat."""
from __future__ import annotations

import os
from pathlib import Path

from megacook.selfbuild.checkpoint import JobStore, job_id_for
from megacook.selfbuild.runner import BuildConfig
from megacook.selfbuild.service import SelfbuildService


class NoWorker:
    def run_with_failover(self, *args, **kwargs):
        raise AssertionError("worker must not be called")


def make_cfg(tmp_path):
    return BuildConfig(
        repo=tmp_path / "repo", base="main", base_branch="main",
        work_root=tmp_path / "worktrees", test_cmd="true",
        gates=("tests",), gitleaks_bin="gitleaks", secgate_cmd=("secgate",),
        fork_remote="origin", fork_owner="owner", pr_repo="owner/repo", gh_bin="gh",
    )


def make_svc(tmp_path):
    store = JobStore(tmp_path / "state")
    logs = []
    svc = SelfbuildService(store, make_cfg(tmp_path), NoWorker(),
                           notify_fn=lambda *_: None, log=logs.append)
    return svc, logs


def test_next_job_skips_request_that_vanishes_before_stat(tmp_path, monkeypatch):
    svc, logs = make_svc(tmp_path)
    svc.ensure_dirs()
    a = svc.inbox / "a.request"
    b = svc.inbox / "b.request"
    a.write_text("First request that vanishes before stat.", encoding="utf-8")
    b.write_text("Second request that remains on disk.", encoding="utf-8")

    real_stat = Path.stat

    def flaky_stat(self, *args, **kwargs):
        if self.name == "a.request" and self.parent == svc.inbox:
            raise FileNotFoundError(str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    job = svc.next_job()
    assert job is not None
    assert job["id"] == job_id_for("Second request that remains on disk.")
    assert (svc.active_dir / f"{job['id']}.request").exists()
    assert b.exists() is False


def test_next_job_picks_oldest_request_when_all_stat_ok(tmp_path):
    svc, logs = make_svc(tmp_path)
    svc.ensure_dirs()
    older = svc.inbox / "z-older.request"
    newer = svc.inbox / "a-newer.request"
    older.write_text("Older request body.", encoding="utf-8")
    newer.write_text("Newer request body.", encoding="utf-8")
    os.utime(older, (1_000_000, 1_000_000))
    os.utime(newer, (2_000_000, 2_000_000))
    job = svc.next_job()
    assert job is not None
    assert job["id"] == job_id_for("Older request body.")
