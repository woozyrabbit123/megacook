"""Regression: remaining world-readable (0644) state writes are private (0600).

Follow-ups from PR #174 plus the same-pattern writes found in consult and
selfbuild.  Every assertion runs under umask 022 and checks ``mode & 0o077 == 0``
with a positive control on the file's content.
"""
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from megacook import heartbeat
from megacook import opencode_workers as ow
from megacook import zc
from megacook.consult import screens
from megacook.consult.ratelimit import RateLimiter
from megacook.consult.seats import _RunLock
from megacook.opencode_workers import WorkerPool, WorkerResult, run_worker
from megacook.selfbuild import cli as sb_cli
from megacook.selfbuild import runner as sb_runner
from megacook.selfbuild.checkpoint import JobStore
from megacook.selfbuild.runner import BuildConfig
from megacook.selfbuild.service import Watchdog


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def assert_private(path):
    p = Path(path)
    mode = stat.S_IMODE(p.stat().st_mode)
    assert mode & 0o077 == 0, f"{p.name} is group/world accessible: {oct(mode)}"
    return p


def assert_no_temp_leftovers(parent, name):
    leftovers = [p.name for p in Path(parent).iterdir() if p.name.startswith(f".{name}.")]
    assert leftovers == []


EVENTS_OUT = (
    "printf '%s\\n' "
    "'{\"type\":\"step_start\",\"sessionID\":\"ses_1\"}' "
    "'{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"ZEN_OK\"}}' "
    "'{\"type\":\"step_finish\",\"sessionID\":\"ses_1\",\"part\":{\"reason\":\"stop\","
    "\"tokens\":{\"total\":30,\"input\":20,\"output\":5,\"reasoning\":0,\"cache\":{\"write\":0,\"read\":5}},"
    "\"cost\":0}}'\n"
)


class FakeRunner:
    def __call__(self, model, prompt, workdir, **kw):
        toks = {"total": 6, "input": 5, "output": 1, "reasoning": 0,
                "cache_read": 0, "cache_write": 0}
        return WorkerResult(model=model, success=True, rc=0, seconds=0.1,
                            text="ANSWER", tokens=toks, session_id="ses_ok")


class FakeTab:
    def screenshot_png(self):
        return b"\x89PNG\r\n\x1a\n" + b"fake-png-bytes"


def _pool(tmp_path):
    cfg = {
        "server": {"state_dir": str(tmp_path / "state")},
        "opencode_workers": {"queue_file": str(tmp_path / "state" / "opencode_queue.jsonl")},
    }
    return WorkerPool(cfg, runner=FakeRunner(), discover=lambda b: ["big-pickle"],
                      sleep=lambda s: None, clock=lambda: 1000.0)


# --------------------------------------------------------------------------- opencode_workers

def test_run_worker_answer_file_is_private(tmp_path, umask_022):
    fake = tmp_path / "fake-opencode"
    fake.write_text("#!/bin/sh\n" + EVENTS_OUT, encoding="utf-8")
    fake.chmod(0o755)
    answer = tmp_path / "out" / "answer.md"
    answer.parent.mkdir()
    answer.write_text("old world readable\n", encoding="utf-8")
    os.chmod(answer, 0o644)  # a pre-existing wide file is tightened too

    result = run_worker("opencode/big-pickle", "private prompt", tmp_path / "work",
                        opencode_bin=str(fake), answer_file=str(answer), sandbox=False)

    assert result.success is True
    assert assert_private(answer).read_text(encoding="utf-8") == "ZEN_OK"
    assert_no_temp_leftovers(answer.parent, "answer.md")


def test_pool_state_and_answers_are_private(tmp_path, umask_022):
    pool = _pool(tmp_path)
    pool._write_state()
    state = assert_private(pool.state_file)
    assert json.loads(state.read_text(encoding="utf-8"))["pid"] == os.getpid()
    assert_no_temp_leftovers(pool.state_file.parent, pool.state_file.name)

    out = tmp_path / "out" / "answer.md"
    rec = pool.run_job({"id": "p1", "prompt": "private prompt",
                        "model": "opencode/big-pickle", "out": str(out)})
    assert rec["success"] is True
    assert assert_private(rec["answer_file"]).read_text(encoding="utf-8") == "ANSWER"
    assert assert_private(out).read_text(encoding="utf-8") == "ANSWER"


def test_queue_lock_files_are_private(tmp_path, umask_022):
    pool = _pool(tmp_path)
    lock = pool.queue_file.with_suffix(pool.queue_file.suffix + ".lock")

    assert pool._prepend_job({"id": "j1", "prompt": "private"}) is True
    assert assert_private(lock)
    assert assert_private(pool.queue_file)

    assert pool._replace_queued_job("j1", {"id": "j1", "prompt": "changed"}) is True
    assert assert_private(lock)

    lock.unlink()
    claimed = pool.claim_job()
    assert claimed and claimed["id"] == "j1"
    assert assert_private(lock)


# --------------------------------------------------------------------------- consult

def test_consult_screenshot_is_private(tmp_path, umask_022):
    png = tmp_path / "shots" / "shot.png"
    result = screens.save_png(FakeTab(), png)
    data = assert_private(png).read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert result["bytes"] == len(data)
    assert_no_temp_leftovers(png.parent, "shot.png")


def test_consult_locks_are_private(tmp_path, umask_022):
    home = tmp_path / "consult-home"
    home.mkdir()
    run_lock = home / ".run.lock"
    run_lock.write_text("", encoding="utf-8")
    os.chmod(run_lock, 0o644)  # pre-existing wide lock is tightened
    with _RunLock(home):
        assert assert_private(run_lock)

    limiter = RateLimiter(home=home)
    limiter._lock_path.write_text("", encoding="utf-8")
    os.chmod(limiter._lock_path, 0o644)
    with limiter._locked():
        assert assert_private(limiter._lock_path)


# --------------------------------------------------------------------------- selfbuild

def test_selfbuild_submit_request_is_private(tmp_path, umask_022, capsys):
    state = tmp_path / "sb-state"
    rc = sb_cli.main(["submit", "Add a private feature to calc.py",
                      "--state", str(state), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    request = assert_private(payload["request_file"])
    assert "Add a private feature to calc.py" in request.read_text(encoding="utf-8")
    assert_no_temp_leftovers(request.parent, request.name)


def test_selfbuild_diff_and_pr_body_are_private(tmp_path, umask_022, monkeypatch):
    store = JobStore(tmp_path / "sb-state")
    job = store.create("Add a private feature to calc.py", repo=str(tmp_path),
                       base="main", base_branch="main")
    wt = tmp_path / "wt"
    wt.mkdir()
    job["worktree"] = str(wt)

    monkeypatch.setattr(sb_runner, "git", lambda cwd, *a, **kw: SimpleNamespace(
        stdout="diff --git a/x b/x\n", returncode=0, stderr=""))
    monkeypatch.setattr(sb_runner, "_run_gate",
                        lambda argv, **kw: {"ok": True, "rc": 0, "output": ""})
    cfg = BuildConfig(repo=tmp_path, gates=("secgate",), max_artifact_chars=20000,
                      secgate_cmd=("true",))
    sb_runner.run_gates(job, store, cfg)
    diff = assert_private(store.jobs_dir / f"{job['id']}.diff")
    assert diff.read_text(encoding="utf-8") == "diff --git a/x b/x\n"
    assert_no_temp_leftovers(diff.parent, diff.name)

    job["stage"] = "pushed"
    job["status"] = "active"
    monkeypatch.setattr(sb_runner, "_gh", lambda cfg_, *a, **kw: SimpleNamespace(
        returncode=0, stdout="[]", stderr=""))
    monkeypatch.setattr(sb_runner, "_run_gate", lambda argv, **kw: {
        "ok": True, "rc": 0, "output": "https://github.com/owner/repo/pull/1\n"})
    pcfg = BuildConfig(repo=tmp_path, pr_repo="owner/repo", fork_owner="owner")
    sb_runner.open_pr(job, store, pcfg)
    body = assert_private(store.jobs_dir / f"{job['id']}.pr.md")
    assert "Add a private feature to calc.py" in body.read_text(encoding="utf-8")
    assert_no_temp_leftovers(body.parent, body.name)


def test_opencode_adapter_desired_file_is_private(tmp_path, umask_022):
    adapter = ow.OpenCodeWorkerAdapter({"state_dir": str(tmp_path)}, clock=lambda: 123.0)
    adapter.set_workers(3)
    desired = assert_private(tmp_path / ow.DESIRED_FILE)
    data = json.loads(desired.read_text(encoding="utf-8"))
    assert data["desired"] == 3 and data["ts"] == 123.0
    assert_no_temp_leftovers(tmp_path, ow.DESIRED_FILE)


def test_selfbuild_watchdog_and_heartbeat_publish_are_private(tmp_path, umask_022):
    (tmp_path / "state").mkdir()
    hb = tmp_path / "state" / "watchdog.heartbeat"
    Watchdog(interval=1, notify_fn=lambda s: True, heartbeat_path=hb).beat()
    assert assert_private(hb).read_text(encoding="utf-8").strip()

    transport = heartbeat.FileTransport(tmp_path / "shared", "node", "peer")
    transport.publish({"ts": 1, "status": "ok"})
    published = assert_private(tmp_path / "shared" / "node.json")
    assert json.loads(published.read_text(encoding="utf-8"))["status"] == "ok"


# --------------------------------------------------------------------------- zc

def test_zc_board_claims_and_lock_are_private(tmp_path, umask_022):
    coord = tmp_path / "coord"
    coord.mkdir()
    zc._write_json(str(coord / "board.json"), {"schema": 1, "bots": {}})
    board = assert_private(coord / "board.json")
    assert json.loads(board.read_text(encoding="utf-8")) == {"schema": 1, "bots": {}}
    assert_no_temp_leftovers(coord, "board.json")

    zc._append_jsonl(str(coord / "claims.jsonl"), {"bot": "sentinel", "item": "private job"})
    claims = assert_private(coord / "claims.jsonl")
    assert json.loads(claims.read_text(encoding="utf-8"))["item"] == "private job"

    with zc._lock(str(coord)):
        assert assert_private(coord / ".claims.lock")
