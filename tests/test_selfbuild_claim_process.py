"""Claim-command process management: group kill, env/stdin hygiene, bounded output."""
import os
import sys
import threading
import time

import pytest

from megacook.selfbuild.checkpoint import JobStore
from megacook.selfbuild.runner import BuildConfig
from megacook.selfbuild.service import SelfbuildService

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="process groups are Linux here")


def make_svc(tmp_path, script_body, **over):
    cfg = BuildConfig(repo=tmp_path / "repo")
    store = JobStore(tmp_path / "state")
    script = tmp_path / "claim.sh"
    script.write_text("#!/bin/sh\n" + script_body, encoding="utf-8")
    script.chmod(0o755)
    svc = SelfbuildService(store, cfg, object(), claim_cmd=[str(script), "{id}"],
                           notify_fn=lambda s: None, log=lambda m: None, **over)
    job = store.create("x", repo=cfg.repo, base="main", base_branch="main")
    return svc, job


def test_grandchild_holding_pipes_does_not_delay_or_survive(tmp_path):
    marker = tmp_path / "marker"
    svc, job = make_svc(tmp_path, f"(sleep 2; touch {marker}) &\nexit 0\n")
    start = time.monotonic()
    assert svc._claim(job) is True
    assert time.monotonic() - start < 1.5
    time.sleep(2.2)
    assert not marker.exists()


def test_timeout_kills_whole_process_group(tmp_path):
    marker = tmp_path / "marker"
    svc, job = make_svc(
        tmp_path, f"(sleep 1; touch {marker}) &\nsleep 30\n", claim_timeout=0.5)
    start = time.monotonic()
    assert svc._claim(job) is False
    assert time.monotonic() - start < 5
    events = [e for e in job["events"] if e["kind"] == "claim_failed"]
    assert events and "timed out" in events[0]["error"]
    time.sleep(1.5)
    assert not marker.exists()


def test_claim_env_scrubs_secrets_and_notify_socket(tmp_path, monkeypatch):
    envfile = tmp_path / "env"
    for name, value in {
        "GH_TOKEN": "dummy-gh", "OPENAI_API_KEY": "dummy-key",
        "MEGACOOK_HEARTBEAT_SECRET": "dummy-hb", "MY_PASSWORD": "dummy-pw",
        "NOTIFY_SOCKET": "/run/dummy.sock", "WATCHDOG_USEC": "1000",
        "PYTHONPATH": "/dummy", "CLAIM_CUSTOM": "keep-me",
    }.items():
        monkeypatch.setenv(name, value)
    svc, job = make_svc(tmp_path, f"env > {envfile}\n")
    assert svc._claim(job) is True
    env = envfile.read_text()
    for leaked in ("dummy-gh", "dummy-key", "dummy-hb", "dummy-pw",
                   "NOTIFY_SOCKET", "WATCHDOG_USEC", "PYTHONPATH"):
        assert leaked not in env
    assert "CLAIM_CUSTOM=keep-me" in env
    assert "PATH=" in env


def test_claim_stdin_is_devnull(tmp_path):
    out = tmp_path / "stdin.out"
    svc, job = make_svc(tmp_path, f"cat > {out}\n")
    read_fd, write_fd = os.pipe()  # write end stays open: inherited stdin would block
    saved = os.dup(0)
    result = {}
    try:
        os.dup2(read_fd, 0)
        worker = threading.Thread(
            target=lambda: result.setdefault("ok", svc._claim(job)), daemon=True)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), "claim blocked reading inherited stdin"
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read_fd, write_fd):
            os.close(fd)
    assert result["ok"] is True
    assert out.read_text() == ""


def test_spewing_claim_is_drained_and_tail_kept(tmp_path):
    svc, job = make_svc(
        tmp_path,
        "python3 -c 'import sys; sys.stdout.write(\"x\" * 5000000);"
        " sys.stderr.write(\"final-error\")'\nexit 3\n")
    start = time.monotonic()
    assert svc._claim(job) is False
    assert time.monotonic() - start < 10
    events = [e for e in job["events"] if e["kind"] == "claim_failed"]
    assert events and events[0]["rc"] == 3
    assert events[0]["output"].endswith("final-error")
    assert len(events[0]["output"]) <= 200


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "60"])
def test_invalid_claim_timeout_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        make_svc(tmp_path, "exit 0\n", claim_timeout=bad)
