"""Behavioural coverage for megacook.selfbuild.service error paths and lifecycle."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from megacook.selfbuild import service as service_mod
from megacook.selfbuild.checkpoint import CheckpointError, JobStore, job_id_for
from megacook.selfbuild.runner import BuildConfig
from megacook.selfbuild.service import SelfbuildService, ServiceStop, Watchdog, sd_notify

REQUEST = "Add a helper function to the calculator module."


def make_cfg(tmp_path, **over):
    cfg = BuildConfig(
        repo=tmp_path / "repo", base="main", base_branch="main",
        work_root=tmp_path / "worktrees", test_cmd="true",
        gates=("tests",), gitleaks_bin="gitleaks", secgate_cmd=("secgate",),
        fork_remote="origin", fork_owner="owner", pr_repo="owner/repo", gh_bin="gh",
    )
    for key, value in over.items():
        setattr(cfg, key, value)
    return cfg


class NoWorker:
    def run_with_failover(self, *args, **kwargs):
        raise AssertionError("worker must not be called")


def make_svc(tmp_path, cfg, **over):
    store = JobStore(tmp_path / "state")
    logs, seen = [], []
    opts = dict(notify_fn=seen.append, log=logs.append)
    opts.update(over)
    svc = SelfbuildService(store, cfg, NoWorker(), **opts)
    return svc, store, logs, seen


# --------------------------------------------------------------------- sd_notify

@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="abstract namespace unix sockets are Linux-only",
)
def test_sd_notify_supports_abstract_namespace_socket():
    name = f"megacook-cov-{os.getpid()}-notify"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        srv.bind("\x00" + name)
        srv.settimeout(2)
        assert sd_notify("WATCHDOG=1", sock_path="@" + name) is True
        assert srv.recv(128) == b"WATCHDOG=1"
    finally:
        srv.close()


def test_sd_notify_returns_false_without_socket(monkeypatch):
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    assert sd_notify("READY=1") is False


# --------------------------------------------------------------------- Watchdog

def test_watchdog_beat_survives_unwritable_heartbeat_path(tmp_path):
    seen = []
    missing_dir = tmp_path / "missing" / "service.heartbeat"
    wd = Watchdog(interval=1.0, notify_fn=seen.append, heartbeat_path=missing_dir)
    wd.beat()
    assert seen == ["WATCHDOG=1"]
    assert wd.ticks == 1
    assert not missing_dir.exists()


def test_watchdog_beat_writes_heartbeat(tmp_path):
    seen = []
    heart = tmp_path / "service.heartbeat"
    wd = Watchdog(interval=1.0, notify_fn=seen.append, heartbeat_path=heart)
    wd.beat()
    wd.beat()
    assert seen == ["WATCHDOG=1", "WATCHDOG=1"] and wd.ticks == 2
    assert heart.exists() and heart.read_text().strip().endswith("Z")
    assert not heart.with_suffix(".tmp").exists()


# --------------------------------------------------------------------- _claim

def test_claim_expands_id_and_branch(tmp_path):
    cfg = make_cfg(tmp_path)
    script = tmp_path / "claim.sh"
    out = tmp_path / "claim.out"
    script.write_text(f"#!/bin/sh\nprintf '%s|%s' \"$1\" \"$2\" > {out}\n", encoding="utf-8")
    script.chmod(0o755)
    svc, store, logs, seen = make_svc(
        tmp_path, cfg, claim_cmd=[str(script), "{id}", "{branch}"])
    job = store.create(REQUEST, repo=cfg.repo, base="main", base_branch="main")
    assert svc._claim(job) is True
    assert out.read_text() == f"{job['id']}|{job['branch']}"


def test_claim_oserror_records_event_and_refuses(tmp_path):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(
        tmp_path, cfg, claim_cmd=[str(tmp_path / "no-such-binary"), "{id}"])
    job = store.create(REQUEST, repo=cfg.repo, base="main", base_branch="main")
    assert svc._claim(job) is False
    events = [e for e in job["events"] if e["kind"] == "claim_failed"]
    assert events and events[0]["error"]


def test_claim_timeout_records_event_and_refuses(tmp_path):
    cfg = make_cfg(tmp_path)
    script = tmp_path / "claim.sh"
    script.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    script.chmod(0o755)
    svc, store, logs, seen = make_svc(
        tmp_path, cfg, claim_cmd=[str(script), "{id}"], claim_timeout=0.5)
    job = store.create(REQUEST, repo=cfg.repo, base="main", base_branch="main")
    assert svc._claim(job) is False
    events = [e for e in job["events"] if e["kind"] == "claim_failed"]
    assert events and "timed out" in events[0]["error"]


# --------------------------------------------------------------------- next_job

def test_next_job_skips_unreadable_request(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg)
    svc.ensure_dirs()
    bad = svc.inbox / "a.request"
    good = svc.inbox / "b.request"
    bad.write_text(REQUEST, encoding="utf-8")
    good.write_text("Different request that is readable.", encoding="utf-8")
    # Requests are read via service._read_request_file (bounded, no-follow),
    # not Path.read_text.  raising=False so this also runs against main.
    original = getattr(service_mod, "_read_request_file", None)

    def flaky(path):
        if Path(path).name == "a.request":
            raise OSError("permission denied")
        if original is not None:
            return original(path)
        return Path(path).read_text(encoding="utf-8")

    monkeypatch.setattr(service_mod, "_read_request_file", flaky,
                        raising=False)
    job = svc.next_job()
    assert job is not None and job["id"] == job_id_for("Different request that is readable.")
    assert bad.exists() and not good.exists()
    active = list(svc.active_dir.glob("*.request"))
    assert active == [svc.active_dir / f"{job['id']}.request"]
    assert job["request_file"] == str(active[0])


def test_next_job_parks_bad_request_and_takes_next_valid(tmp_path):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg)
    svc.ensure_dirs()
    bad = svc.inbox / "1-bad.request"
    good = svc.inbox / "2-good.request"
    bad.write_text("   \n", encoding="utf-8")
    good.write_text(REQUEST, encoding="utf-8")
    job = svc.next_job()
    assert job is not None and job["id"] == job_id_for(REQUEST)
    assert (svc.parked_dir / "1-bad.request").exists()
    assert not bad.exists()
    assert any("bad request 1-bad.request" in line for line in logs)


# --------------------------------------------------------------------- _finalise

def test_finalise_ignores_missing_request_file(tmp_path):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg)
    job = {"id": "sb-missing", "status": "done", "request_file": None}
    svc._finalise(job)
    assert job["request_file"] is None
    job["request_file"] = str(tmp_path / "gone.request")
    svc._finalise(job)
    assert job["request_file"] == str(tmp_path / "gone.request")


def test_finalise_swallows_rename_oserror(tmp_path):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg)
    svc.ensure_dirs()
    job = {"id": "sb-blocked", "status": "done"}
    src = svc.active_dir / "sb-blocked.request"
    src.write_text(REQUEST, encoding="utf-8")
    job["request_file"] = str(src)
    # An existing non-empty directory at the destination makes rename fail.
    dest = svc.done_dir / "sb-blocked.request"
    dest.mkdir()
    (dest / "keep").write_text("x", encoding="utf-8")
    svc._finalise(job)
    assert src.exists()
    assert job["request_file"] == str(src)


# --------------------------------------------------------------------- run loop

def test_run_survives_checkpoint_error_in_once_mode(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg, once=True)
    monkeypatch.setattr(svc, "next_job", lambda: (_ for _ in ()).throw(
        CheckpointError("checkpoint is corrupt")))
    assert svc.run() == 0
    assert any("checkpoint problem: checkpoint is corrupt" in line for line in logs)
    assert "READY=1" in seen and "STOPPING=1" in seen


def test_run_idle_poll_exits_when_stopping_set_during_wait(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg, once=False, poll=0.05)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        svc._stopping = True

    monkeypatch.setattr(svc, "next_job", lambda: None)
    monkeypatch.setattr(service_mod.time, "sleep", fake_sleep)
    assert svc.run() == 0
    assert sleeps and sleeps[0] <= 0.05
    assert "STOPPING=1" in seen


def test_run_catches_service_stop_and_logs(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg, once=True)
    monkeypatch.setattr(svc, "next_job", lambda: (_ for _ in ()).throw(ServiceStop("signal 15")))
    assert svc.run() == 0
    assert any("stopping: signal 15" in line for line in logs)
    assert "STOPPING=1" in seen


def test_handle_signal_sets_stopping_and_raises_service_stop(tmp_path):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg)
    with pytest.raises(ServiceStop, match="signal 15"):
        svc._handle_signal(15, None)
    assert svc._stopping is True


def test_run_tolerates_lock_close_oserror(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg, once=True)
    real_os = os

    class OsProxy:
        def __getattr__(self, name):
            return getattr(real_os, name)

        def close(self, fd):
            raise OSError("already closed")

    monkeypatch.setattr(service_mod, "os", OsProxy())
    assert svc.run() == 0
    assert "STOPPING=1" in seen


def test_run_sends_stopping_and_reraises_unexpected_error(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    svc, store, logs, seen = make_svc(tmp_path, cfg, once=True)
    monkeypatch.setattr(svc, "next_job", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        svc.run()
    assert seen.count("STOPPING=1") >= 1


def test_run_notify_failure_during_stopping_is_swallowed_and_notify_error_propagates(
        tmp_path, monkeypatch):
    """service.py lets a failing first STOPPING notify replace the original loop error."""
    cfg = make_cfg(tmp_path)
    stop_attempts = []

    def notify(state):
        if state == "STOPPING=1":
            stop_attempts.append(state)
            raise RuntimeError("notify socket gone")

    store = JobStore(tmp_path / "state")
    svc = SelfbuildService(store, cfg, NoWorker(), once=True,
                           notify_fn=notify, log=lambda m: None)
    monkeypatch.setattr(svc, "next_job", lambda: (_ for _ in ()).throw(ValueError("original")))
    with pytest.raises(RuntimeError, match="notify socket gone"):
        svc.run()
    # First STOPPING comes from the inner finally, the second from the outer handler.
    assert len(stop_attempts) == 2
