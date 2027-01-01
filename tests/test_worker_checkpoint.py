"""Crash-resume tests for long opencode worker jobs (mid-task checkpoints).

The done-check runs a real worker subprocess against a fake ``opencode`` CLI,
kills the pool process mid-task, starts a new pool on the same state directory,
and proves from the fake's own call log and progress file that the resumed job
continued the SAME opencode session at step 3 instead of restarting at step 1.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from megacook.opencode_workers import WorkerPool, WorkerResult, run_worker
from megacook.worker_checkpoint import (
    CheckpointError, CheckpointStore, checkpoint_key, current_owner, owner_alive,
    proc_start_time,
)

REPO_ROOT = str(Path(__file__).resolve().parents[1])
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None,
                                 reason="bwrap not installed")


# The shebang is written at run time from ``sys.executable``: a hardcoded
# /usr/bin/python3 does not exist in python:3.12-slim (python lives in
# /usr/local/bin), where the fake then fails to exec with FileNotFoundError.
FAKE_OPENCODE_BODY = r'''
import json, os, sys, time

args = sys.argv[1:]
if args and args[0] == "models":
    print("opencode/big-pickle")
    sys.exit(0)
if not args or args[0] != "run":
    sys.stderr.write("unexpected argv: %r\n" % (args,))
    sys.exit(2)

def opt(name):
    if name in args:
        return args[args.index(name) + 1]
    return None

model = opt("--model")
session = opt("--session")
message = args[-1]

with open("calls.jsonl", "a") as fh:
    fh.write(json.dumps({"argv": args, "model": model, "session": session,
                         "message": message, "pid": os.getpid()}) + "\n")

ctrl = {}
if os.path.exists(".fake-control.json"):
    ctrl = json.load(open(".fake-control.json"))
total = int(ctrl.get("total", 4))
pause_after = ctrl.get("pause_after_step")
pause_seconds = float(ctrl.get("pause_seconds", 30))
step_sleep = float(ctrl.get("step_sleep", 0.0))

state = {}
if os.path.exists(".fake-state.json"):
    state = json.load(open(".fake-state.json"))
if session and state.get("session") == session:
    resumed = True
    step = int(state.get("step", 0))
else:
    resumed = False
    state = {"session": "ses_fake_%d_%d" % (os.getpid(), int(time.time() * 1000)),
             "step": 0}
    open("progress.log", "w").close()
    step = 0

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({"type": "step_start", "sessionID": state["session"], "part": {"type": "step-start"}})
while step < total:
    step += 1
    with open("progress.log", "a") as fh:
        fh.write("step %d\n" % step)
    state["step"] = step
    with open(".fake-state.json", "w") as fh:
        json.dump(state, fh)
    emit({"type": "step_finish", "sessionID": state["session"],
          "part": {"reason": "tool" if step < total else "stop",
                   "tokens": {"total": 10, "input": 8, "output": 2, "reasoning": 0,
                              "cache": {"read": 0, "write": 0}}, "cost": 0}})
    if pause_after is not None and int(pause_after) == step:
        time.sleep(pause_seconds)
    if step_sleep:
        time.sleep(step_sleep)
emit({"type": "text", "sessionID": state["session"],
      "part": {"type": "text", "text": "DONE after %d steps (resumed=%s)" % (step, resumed)}})
'''


def _fake_python(*, has_system: bool | None = None) -> str:
    # /usr/bin/python3 is visible inside the bwrap sandbox (--ro-bind / /);
    # a venv interpreter under $HOME is masked, so prefer the system path
    # there.  python:3.12-slim has no /usr/bin/python3 (python is in
    # /usr/local/bin), where the hardcoded path made the fake fail to exec
    # with FileNotFoundError - fall back to the running interpreter.
    if has_system is None:
        has_system = os.path.exists("/usr/bin/python3")
    return "/usr/bin/python3" if has_system else sys.executable


def make_fake_opencode(tmp_path: Path) -> Path:
    path = tmp_path / "fake-opencode"
    path.write_text("#!%s -S\n%s" % (_fake_python(), FAKE_OPENCODE_BODY), encoding="utf-8")
    path.chmod(0o755)
    return path


def test_fake_opencode_shebang_uses_an_existing_interpreter(tmp_path):
    # python:3.12-slim has no /usr/bin/python3: a hardcoded shebang there makes
    # every fake-worker subprocess fail with FileNotFoundError.
    fake = make_fake_opencode(tmp_path)
    first = fake.read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("#!"), first
    interp = first[2:].split()[0]
    assert os.path.exists(interp), f"fake shebang interpreter missing: {first!r}"


def test_fake_python_falls_back_to_the_running_interpreter():
    assert _fake_python(has_system=False) == sys.executable


def pool_cfg(tmp_path: Path, fake_bin: Path, *, max_attempts: int = 2) -> dict:
    return {
        "server": {"state_dir": str(tmp_path / "state")},
        "opencode_workers": {
            "bin": str(fake_bin),
            "models": ["opencode/big-pickle"],
            "queue_file": str(tmp_path / "state" / "opencode_queue.jsonl"),
            "max_concurrency": 2,
            "job_timeout_seconds": 30,
            "max_attempts": max_attempts,
            "max_retries": 0,
            "backoff_base_seconds": 0,
            "backoff_max_seconds": 0,
            "poll_seconds": 0.1,
            "retry_delay_seconds": 0,
        },
    }


def make_pool(cfg: dict, runner=None, store=None, clock=None) -> WorkerPool:
    return WorkerPool(cfg, store, runner=runner, discover=lambda b: ["big-pickle"],
                      sleep=lambda s: None, clock=clock or time.time)


def dead_owner() -> dict:
    return {"pid": 999_998, "start": 12345, "instance": "dead-instance"}


def prompt_hash(text: str) -> str:
    """Same 16-hex-char prompt hash the pool writes into a checkpoint."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def wait_for(predicate, timeout: float = 20.0, interval: float = 0.05):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"condition not met in {timeout}s (last={last!r})")


# --------------------------------------------------------------- checkpoint store

def test_checkpoint_key_is_safe_and_collision_free(tmp_path):
    keys = {checkpoint_key(j) for j in
            ("job-1", "job/1", "job 1", "../escape", "ünïcode", "a" * 200, "job-1")}
    assert len(keys) == 6  # the duplicate job-1 collapses, the rest are distinct
    for job_id in ("job/1", "job 1", "../escape", "ünïcode"):
        store = CheckpointStore(tmp_path)
        cp = store.save({"job_id": job_id, "status": "running", "steps": 1})
        assert store.load(job_id)["steps"] == 1
        assert store.checkpoint_path(job_id).parent == tmp_path
        assert "/" not in store.checkpoint_path(job_id).name
        assert cp["version"] == 1


def test_corrupt_checkpoint_is_quarantined_and_fails_loud(tmp_path):
    store = CheckpointStore(tmp_path)
    store.save({"job_id": "good", "status": "running", "steps": 2})

    bad = store.checkpoint_path("bad")
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="corrupt checkpoint"):
        store.load("bad")
    assert bad.exists()  # plain load has no side effects
    with pytest.raises(CheckpointError, match="corrupt checkpoint"):
        store.claim({"id": "bad", "prompt": "x"}, dead_owner())
    assert not bad.exists(), "corrupt checkpoint must be quarantined, not overwritten"
    quarantined = list((tmp_path / "quarantine").glob("*.json"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "{not json"
    assert (quarantined[0].stat().st_mode & 0o777) == 0o600

    bad2 = store.checkpoint_path("bad2")
    bad2.write_text("{still bad", encoding="utf-8")
    with pytest.raises(CheckpointError, match="quarantined"):
        store.load_or_none("bad2")
    assert not bad2.exists()

    bad3 = store.checkpoint_path("bad3")
    bad3.write_text("{bad again", encoding="utf-8")
    listed = store.all_checkpoints()
    assert [c["job_id"] for c in listed] == ["good"]
    assert not bad3.exists()
    assert len(list((tmp_path / "quarantine").glob("*.json"))) == 3
    assert store.summary()["running"] == 1 and store.summary()["total"] == 1


def test_checkpoint_version_mismatch_is_quarantined_and_fails_loud(tmp_path):
    store = CheckpointStore(tmp_path)
    store.save({"job_id": "v1", "status": "running", "steps": 1})
    path = store.checkpoint_path("v1")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["version"] = 999
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="unsupported checkpoint version"):
        store.load("v1")
    with pytest.raises(CheckpointError, match="unsupported checkpoint version"):
        store.claim({"id": "v1", "prompt": "x"}, dead_owner())
    assert not path.exists()
    assert len(list((tmp_path / "quarantine").glob("*.json"))) == 1

    store.save({"job_id": "v2", "status": "running"})
    path2 = store.checkpoint_path("v2")
    raw = json.loads(path2.read_text(encoding="utf-8"))
    raw["version"] = 2
    path2.write_text(json.dumps(raw), encoding="utf-8")
    listed = store.all_checkpoints()
    assert listed == []
    assert not path2.exists()
    assert len(list((tmp_path / "quarantine").glob("*.json"))) == 2


def test_checkpoint_dir_and_files_are_owner_only(tmp_path):
    root = tmp_path / "cps"
    root.mkdir()
    os.chmod(root, 0o775)
    store = CheckpointStore(root)
    assert (root.stat().st_mode & 0o777) == 0o700
    store.save({"job_id": "p", "status": "running"})
    store.save_job("p", {"id": "p", "prompt": "x"}, prompt="x")
    assert (store.checkpoint_path("p").stat().st_mode & 0o777) == 0o600
    assert (store.job_path("p").stat().st_mode & 0o777) == 0o600

    fake = make_fake_opencode(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / ".fake-control.json").write_text(json.dumps({"total": 1}))
    events = tmp_path / "events.jsonl"
    events.write_text("", encoding="utf-8")
    os.chmod(events, 0o664)  # pre-existing loose file gets tightened
    result = run_worker("opencode/big-pickle", "hi", work, opencode_bin=str(fake),
                        sandbox=False, event_log=str(events))
    assert result.success
    assert (events.stat().st_mode & 0o777) == 0o600


def test_event_journal_is_bounded_and_rotated(tmp_path):
    fake = make_fake_opencode(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / ".fake-control.json").write_text(json.dumps({"total": 4}))
    events = tmp_path / "events.jsonl"
    result = run_worker("opencode/big-pickle", "hi", work, opencode_bin=str(fake),
                        sandbox=False, event_log=str(events), event_log_max_bytes=300)
    assert result.success
    rotated = Path(str(events) + ".1")
    assert events.exists() and rotated.exists()
    max_line = max(len(l.encode("utf-8")) for l in
                   (events.read_text() + rotated.read_text()).splitlines())
    assert events.stat().st_size <= 300 + max_line
    assert static_mode(events) == 0o600 and static_mode(rotated) == 0o600
    assert not list(tmp_path.glob("events.jsonl.*.1"))


def static_mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_save_job_filters_env_and_secret_keys(tmp_path):
    store = CheckpointStore(tmp_path)
    job = {
        "id": "s1", "prompt": "do the thing", "workdir": "/tmp/w",
        "model": "opencode/big-pickle", "keep": "yes",
        "env": {"OPENAI_API_KEY": "sk-secret-env", "PATH": "/bin"},
        "API_KEY": "sk-secret-api",
        "headers": {"Authorization": "Bearer sk-secret-header"},
        "nested": {"token": "sk-secret-token", "safe": "ok"},
    }
    payload = store.save_job("s1", job, prompt="do the thing")
    raw = store.job_path("s1").read_text(encoding="utf-8")
    for secret in ("sk-secret-env", "sk-secret-api", "sk-secret-header", "sk-secret-token"):
        assert secret not in raw
    for dropped in ("env", "API_KEY", "headers"):
        assert dropped not in payload["job"] and dropped not in raw
    assert payload["job"]["keep"] == "yes"
    assert payload["job"]["nested"] == {"safe": "ok"}
    assert payload["job"]["id"] == "s1" and payload["prompt"] == "do the thing"


def test_owner_liveness_detects_dead_and_recycled_pids():
    if proc_start_time(os.getpid()) is None:
        pytest.skip("no /proc start times on this platform: the pid-reuse guard is Linux-only")
    me = current_owner("inst")
    assert owner_alive(me)
    assert not owner_alive(dead_owner())
    assert not owner_alive(None)
    # Same pid, wrong starttime = a recycled pid, not the owner.
    assert not owner_alive({"pid": os.getpid(), "start": 1, "instance": "inst"})
    child = subprocess.Popen(["true"])
    start = proc_start_time(child.pid)
    child.wait(timeout=10)
    assert not owner_alive({"pid": child.pid, "start": start, "instance": "inst"})


def test_claim_keeps_active_checkpoint_and_resets_terminal_generation(tmp_path):
    store = CheckpointStore(tmp_path)
    job = {"id": "j1", "prompt": "do it"}
    cp = store.claim(job, dead_owner())
    assert cp["status"] == "claimed"
    store.save({**cp, "status": "resumable", "session_id": "ses_1", "steps": 2,
                "attempts": [{"model": "m", "success": False}]})
    again = store.claim(job, dead_owner())
    assert again["status"] == "claimed"
    assert again["session_id"] == "ses_1" and again["steps"] == 2  # history kept
    store.save({**again, "status": "done", "steps": 9, "session_id": "ses_old"})
    fresh = store.claim(job, dead_owner())
    assert fresh["status"] == "claimed"
    assert fresh["session_id"] is None and fresh["steps"] == 0  # new generation
    assert store.load_job("j1")["job"]["prompt"] == "do it"


# ------------------------------------------------------------ run_worker resume

def test_run_worker_streams_events_and_resumes_a_session(tmp_path):
    fake = make_fake_opencode(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / ".fake-control.json").write_text(json.dumps({"total": 2, "step_sleep": 0.0}))
    events: list[dict] = []
    spawned: list[int] = []
    log = tmp_path / "events.jsonl"

    result = run_worker("opencode/big-pickle", "ORIGINAL PROMPT", work, opencode_bin=str(fake),
                        sandbox=False, answer_file=str(tmp_path / "answer.md"),
                        event_log=str(log), on_event=lambda ev, raw: events.append(ev),
                        on_spawn=lambda pid: spawned.append(pid))
    assert result.success and result.text.startswith("DONE after 2 steps")
    assert result.steps == 2 and result.resumed is False
    assert result.session_id.startswith("ses_fake_")
    assert spawned and spawned[0] > 0
    assert [e.get("type") for e in events].count("step_finish") == 2
    assert any(e.get("sessionID") == result.session_id for e in events)
    assert len(log.read_text().splitlines()) >= 4  # journaled while running
    assert (tmp_path / "answer.md").read_text().startswith("DONE after 2 steps")

    # Continue the SAME session: --session on argv, continuation message sent,
    # and the fake resumes at step 3 rather than restarting.
    resumed = run_worker("opencode/big-pickle", "ORIGINAL PROMPT", work,
                         opencode_bin=str(fake), sandbox=False,
                         session_id=result.session_id,
                         continue_prompt="Continue where you stopped.")
    assert resumed.success and resumed.resumed is True
    assert resumed.session_id == result.session_id
    assert resumed.text == "DONE after 2 steps (resumed=True)"
    calls = [json.loads(l) for l in (work / "calls.jsonl").read_text().splitlines()]
    assert calls[0]["session"] is None and calls[0]["message"] == "ORIGINAL PROMPT"
    assert calls[1]["session"] == result.session_id
    assert calls[1]["message"] == "Continue where you stopped."
    assert "--session" in calls[1]["argv"]


def test_run_worker_refuses_bad_session_id(tmp_path):
    fake = make_fake_opencode(tmp_path)
    for bad in ("--model", "has space", "x" * 200, "ses/../../etc"):
        with pytest.raises(Exception, match="invalid opencode session id"):
            run_worker("opencode/big-pickle", "hi", tmp_path / "w", opencode_bin=str(fake),
                       sandbox=False, session_id=bad)


# ------------------------------------------------------------ pool crash-resume

@needs_bwrap
def test_kill_pool_mid_task_then_resume_continues_from_checkpoint(tmp_path):
    """DONE-CHECK: kill a worker mid-task, resume it, prove continuation."""
    fake = make_fake_opencode(tmp_path)
    cfg = pool_cfg(tmp_path, fake)
    work = tmp_path / "work"
    work.mkdir()
    (work / ".fake-control.json").write_text(
        json.dumps({"total": 4, "pause_after_step": 2, "pause_seconds": 60}))
    pool = make_pool(cfg)
    pool.enqueue({"id": "long-1", "prompt": "do the long task", "workdir": str(work)})

    runner = tmp_path / "run_pool.py"
    runner.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {REPO_ROOT!r})\n"
        "from megacook.opencode_workers import WorkerPool\n"
        f"cfg = json.loads({json.dumps(cfg)!r})\n"
        "pool = WorkerPool(cfg, None, discover=lambda b: ['big-pickle'])\n"
        "print(json.dumps(pool.run_once(desired=1)), flush=True)\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.Popen([sys.executable, str(runner)], cwd=REPO_ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    store = CheckpointStore(cfg["server"]["state_dir"] + "/opencode-checkpoints")
    try:
        cp = wait_for(lambda: (lambda c: c if c and c.get("session_id")
                               and int(c.get("steps") or 0) >= 2 and c.get("child_pid")
                               else None)(store.load_or_none("long-1")))
        assert cp["status"] == "running" and cp["session_id"].startswith("ses_fake_")
        assert cp["steps"] == 2 and cp["owner"]["pid"] == proc.pid
        session = cp["session_id"]
        progress = (work / "progress.log").read_text().splitlines()
        assert progress == ["step 1", "step 2"], progress

        # Crash the pool process mid-task (and its sandboxed worker child).
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and owner_alive(cp.get("owner")):
            time.sleep(0.05)
        assert not owner_alive(cp.get("owner"))
        try:
            os.kill(int(cp["child_pid"]), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        time.sleep(0.4)
        assert (work / "progress.log").read_text().splitlines() == ["step 1", "step 2"]

        # The dead owner left a running checkpoint; nothing is in the queue.
        after_crash = store.load("long-1")
        assert after_crash["status"] == "running"
        assert pool.queue_depth() == 0
        assert pool.summary()["checkpoints"]["recoverable"] == ["long-1"]

        # New pool process (this one) recovers and resumes the same session.
        pool2 = make_pool(cfg)
        summary = pool2.run_once(desired=1)
        assert summary["recovered"] == 1
        assert summary["ran"] == 1 and summary["succeeded"] == 1

        records = [json.loads(l) for l in
                   (Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                   .read_text().splitlines()]
        assert len(records) == 1
        rec = records[0]
        assert rec["success"] is True and rec["resumed"] is True
        assert rec["recovered_from_checkpoint"] is True and rec["resume_count"] == 1
        assert rec["session_id"] == session
        assert len(rec["attempts"]) == 1 and rec["attempts"][0]["resumed"] is True

        # Proof of continuation, not restart: 1,2 (before the kill) then 3,4.
        progress = (work / "progress.log").read_text().splitlines()
        assert progress == ["step 1", "step 2", "step 3", "step 4"], progress
        calls = [json.loads(l) for l in (work / "calls.jsonl").read_text().splitlines()]
        assert len(calls) == 2
        assert calls[0]["session"] is None and calls[0]["message"] == "do the long task"
        assert calls[1]["session"] == session
        assert "interrupted" in calls[1]["message"]
        assert "--session" in calls[1]["argv"]
        assert (work / "opencode-answer.md").read_text() == "DONE after 4 steps (resumed=True)"
        final = store.load("long-1")
        assert final["status"] == "done" and final["steps"] == 4
        assert final["resume_count"] == 1 and final["record"]["job_id"] == "long-1"
        assert store.events_path("long-1").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


@needs_bwrap
def test_kill_worker_child_while_pool_lives_retries_same_session(tmp_path):
    fake = make_fake_opencode(tmp_path)
    cfg = pool_cfg(tmp_path, fake)
    work = tmp_path / "work"
    work.mkdir()
    (work / ".fake-control.json").write_text(
        json.dumps({"total": 3, "pause_after_step": 1, "pause_seconds": 60}))
    pool = make_pool(cfg)
    job = {"id": "child-kill", "prompt": "finish three steps", "workdir": str(work)}
    results: list[dict] = []
    thread = threading.Thread(target=lambda: results.append(pool.run_job(job)), daemon=True)
    thread.start()
    try:
        store = pool.checkpoints
        cp = wait_for(lambda: (lambda c: c if c and c.get("child_pid")
                               and int(c.get("steps") or 0) >= 1 and c.get("session_id")
                               else None)(store.load_or_none("child-kill")))
        session = cp["session_id"]
        os.kill(int(cp["child_pid"]), signal.SIGKILL)  # the worker dies, the pool does not
        thread.join(timeout=30)
        assert not thread.is_alive(), "pool did not finish after the worker was killed"
    finally:
        if thread.is_alive():  # pragma: no cover - defensive cleanup
            pass
    record = results[0]
    assert record["success"] is True and record["resumed"] is True
    assert len(record["attempts"]) == 2
    assert record["attempts"][0]["resumed"] is False
    assert record["attempts"][1]["resumed"] is True
    assert record["attempts"][1]["session_id"] == session
    progress = (work / "progress.log").read_text().splitlines()
    assert progress == ["step 1", "step 2", "step 3"], progress
    calls = [json.loads(l) for l in (work / "calls.jsonl").read_text().splitlines()]
    assert calls[1]["session"] == session and "--session" in calls[1]["argv"]


def test_resume_without_session_id_fails_loud_instead_of_rerunning_prompt(tmp_path):
    """A crash before any sessionID must NOT re-run the full prompt."""
    calls: list[dict] = []

    def runner(model, prompt, workdir, **kw):
        calls.append({"model": model, "prompt": prompt, **kw})
        return WorkerResult(model=model, success=True, rc=0, seconds=0.01, text="OK",
                            session_id="ses_new", steps=1)

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=runner)
    pool.enqueue({"id": "fresh-1", "prompt": "original task", "workdir": str(tmp_path / "w")})
    claimed = pool.claim_job()  # claimed checkpoint written, worker never ran
    assert claimed["id"] == "fresh-1"
    cp = pool.checkpoints.load("fresh-1")
    assert cp["status"] == "claimed" and cp["session_id"] is None
    pool.checkpoints.save({**cp, "owner": dead_owner(),
                           "prompt_sha256": prompt_hash("original task")})

    pool2 = make_pool(cfg, runner=runner)
    summary = pool2.run_once(desired=1)
    assert summary["recovered"] == 1
    assert summary["succeeded"] == 0 and summary["jobs"]["failed"] == 1
    assert calls == [], "pre-sessionID crash re-ran the full prompt (double-apply risk)"
    rec = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                     .read_text().splitlines()[0])
    assert rec["success"] is False
    assert rec["recovered_from_checkpoint"] is True and rec["resumed"] is False
    assert "session id" in rec["error"] and "refusing to re-run" in rec["error"]
    final = pool.checkpoints.load("fresh-1")
    assert final["status"] == "failed" and "refusing to re-run" in final["error"]


def test_corrupt_checkpoint_resume_fails_loud_without_rerunning_prompt(tmp_path):
    calls: list[dict] = []

    def runner(model, prompt, workdir, **kw):
        calls.append({"model": model, "prompt": prompt, **kw})
        return WorkerResult(model=model, success=True, rc=0, seconds=0.01, text="OK",
                            session_id="ses_new", steps=1)

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    cfg["opencode_workers"]["max_retries"] = 3
    pool = make_pool(cfg, runner=runner)
    job = {"id": "corrupt-1", "prompt": "dangerous task", "workdir": str(tmp_path / "w")}
    pool.checkpoints.claim(job, dead_owner())
    pool.checkpoints.save_job("corrupt-1", job, prompt="dangerous task")
    pool.checkpoints.checkpoint_path("corrupt-1").write_text("{not json", encoding="utf-8")
    pool.enqueue(dict(job))  # original queue line: crash between claim and queue rewrite
    summary = pool.run_once(desired=1)
    assert summary["succeeded"] == 0 and summary["jobs"]["failed"] == 1
    assert summary["recovered"] == 1
    assert summary["requeued"] == 0 and summary["parked"] == 1  # permanent, not retried
    assert calls == [], "corrupt checkpoint was treated as fresh and re-ran the prompt"
    rec = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                     .read_text().splitlines()[0])
    assert rec["success"] is False and "quarantined" in rec["error"]
    assert "corrupt" in rec["error"]
    assert pool.queue_depth() == 0
    assert pool.checkpoints.load("corrupt-1")["status"] == "failed"
    assert list((pool.checkpoint_dir / "quarantine").glob("*.json"))


def test_version_mismatch_checkpoint_resume_fails_loud_without_rerunning(tmp_path):
    calls: list[dict] = []

    def runner(model, prompt, workdir, **kw):
        calls.append({"model": model, "prompt": prompt, **kw})
        return WorkerResult(model=model, success=True, rc=0, seconds=0.01, text="OK",
                            session_id="ses_new", steps=1)

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=runner)
    job = {"id": "ver-1", "prompt": "original task", "workdir": str(tmp_path / "w")}
    pool.checkpoints.claim(job, dead_owner())
    pool.checkpoints.save_job("ver-1", job, prompt="original task")
    path = pool.checkpoints.checkpoint_path("ver-1")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.update({"version": 42, "session_id": "ses_old", "status": "running"})
    path.write_text(json.dumps(raw), encoding="utf-8")
    pool.enqueue({**job, "_resume": True})
    summary = pool.run_once(desired=1)
    assert summary["succeeded"] == 0 and summary["jobs"]["failed"] == 1
    assert calls == []
    rec = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                     .read_text().splitlines()[0])
    assert "unsupported checkpoint version" in rec["error"]
    assert list((pool.checkpoint_dir / "quarantine").glob("*.json"))


def test_recover_does_not_duplicate_a_queued_resume_and_is_idempotent(tmp_path):
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=lambda m, p, w, **k: WorkerResult(model=m, success=True, rc=0, seconds=0.0, text="OK"))
    store = pool.checkpoints
    job = {"id": "dup-1", "prompt": "hello"}
    store.claim(job, dead_owner())
    store.save_job("dup-1", job, prompt="hello")
    queue_before = pool.queue_depth()
    first = pool.recover()
    assert len(first) == 1 and first[0]["status"] == "resumable"
    assert pool.queue_depth() == queue_before + 1
    queued = json.loads(pool.queue_file.read_text().splitlines()[0])
    assert queued["id"] == "dup-1" and queued["_resume"] is True
    assert pool.recover() == []  # second pass: nothing left in claimed/running
    assert pool.queue_depth() == queue_before + 1


def test_live_owner_checkpoint_is_not_recovered(tmp_path):
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=lambda m, p, w, **k: WorkerResult(model=m, success=True, rc=0, seconds=0.0, text="OK"))
    job = {"id": "live-1", "prompt": "hello"}
    pool.checkpoints.claim(job, pool._owner())
    assert pool.recover() == []
    assert pool.queue_depth() == 0


def test_crashed_after_answer_record_replays_without_rerunning(tmp_path):
    calls: list[str] = []

    def runner(model, prompt, workdir, **kw):
        calls.append(prompt)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.0, text="NEW RUN")

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=runner)
    spec = {"id": "done-1", "prompt": "one task", "workdir": str(tmp_path / "w")}
    prompt_sha = __import__("hashlib").sha256(b"one task").hexdigest()[:16]
    saved_record = {"job_id": "done-1", "success": True, "model": "opencode/big-pickle",
                    "seconds": 1.0, "error": None, "answer_file": "/tmp/x",
                    "prompt_sha256": prompt_sha,
                    "attempts": [{"model": "opencode/big-pickle", "success": True,
                                  "tokens": {"total": 4}, "resumed": False}]}
    cp = pool.checkpoints.claim(spec, dead_owner())
    pool.checkpoints.save_job("done-1", spec, prompt="one task")
    pool.checkpoints.save({**cp, "status": "running", "prompt_sha256": prompt_sha,
                           "session_id": "ses_done", "steps": 4, "answer": "ANSWER",
                           "record": saved_record})
    summary = pool.run_once(desired=1)
    assert summary["recovered"] == 1 and summary["succeeded"] == 1
    assert calls == [], "the recorded result was re-run instead of replayed"
    assert pool.checkpoints.load("done-1")["status"] == "done"
    jobs = (Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl").read_text().splitlines()
    assert len(jobs) == 1 and json.loads(jobs[0])["job_id"] == "done-1"
    replayed = json.loads(jobs[0])
    assert replayed["success"] is True
    assert replayed["resumed"] is True
    assert replayed["recovered_from_checkpoint"] is True
    assert summary["jobs"] == {"done": 1, "failed": 0}


def _crash_after_answer_checkpoint(tmp_path, pool, spec, *, prompt_sha, prompt="one task"):
    cp = pool.checkpoints.claim(spec, dead_owner())
    pool.checkpoints.save_job("done-1", spec, prompt=prompt)
    saved_record = {"job_id": "done-1", "success": True, "model": "opencode/big-pickle",
                    "seconds": 1.0, "error": None, "answer_file": "/tmp/x",
                    "attempts": [{"model": "opencode/big-pickle", "success": True,
                                  "tokens": {"total": 4}, "resumed": False}]}
    cp = {**cp, "status": "running", "session_id": "ses_done", "steps": 4,
          "answer": "ANSWER", "record": saved_record}
    if prompt_sha is not None:
        cp["prompt_sha256"] = prompt_sha
    pool.checkpoints.save(cp)


def test_checkpoint_without_prompt_hash_is_never_resumed(tmp_path):
    """A checkpoint with no prompt_sha256 cannot be shown to be the same prompt."""
    calls: list[str] = []

    def runner(model, prompt, workdir, **kw):
        calls.append(prompt)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.0, text="NEW RUN")

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=runner)
    spec = {"id": "done-1", "prompt": "one task", "workdir": str(tmp_path / "w")}
    _crash_after_answer_checkpoint(tmp_path, pool, spec, prompt_sha=None)
    summary = pool.run_once(desired=1)
    assert calls == [], "a checkpoint without a prompt hash was replayed/re-run"
    assert summary["succeeded"] == 0
    record = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                        .read_text().splitlines()[-1])
    assert record["success"] is False
    assert "different prompt" in (record["error"] or "")


def test_checkpoint_with_mismatched_prompt_hash_is_never_resumed(tmp_path):
    calls: list[str] = []

    def runner(model, prompt, workdir, **kw):
        calls.append(prompt)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.0, text="NEW RUN")

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=runner)
    spec = {"id": "done-1", "prompt": "one task", "workdir": str(tmp_path / "w")}
    _crash_after_answer_checkpoint(tmp_path, pool, spec, prompt_sha="0123456789abcdef")
    summary = pool.run_once(desired=1)
    assert calls == [], "a checkpoint for a different prompt was resumed"
    assert summary["succeeded"] == 0
    record = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                        .read_text().splitlines()[-1])
    assert record["success"] is False
    assert "different prompt" in (record["error"] or "")


def test_completed_worker_that_logged_429_is_not_rate_limited_or_cooled(tmp_path, cfg, store):
    """A success keeps its rate_limited=False and starts no provider cooldown.

    opencode logs '429 rate limit; retrying' while it backs off by itself; the
    job then answers and exits 0.  The pool must neither flag it rate-limited
    nor cool the whole opencode provider (which stall the queue).
    """
    events = (
        "printf '%s\\n' "
        "'{\"type\":\"step_start\",\"sessionID\":\"ses_1\"}' "
        "'{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"ZEN_OK\"}}' "
        "'{\"type\":\"step_finish\",\"sessionID\":\"ses_1\",\"part\":{\"reason\":\"stop\","
        "\"tokens\":{\"total\":30,\"input\":20,\"output\":5,\"reasoning\":0,"
        "\"cache\":{\"write\":0,\"read\":5}},\"cost\":0}}'\n"
    )
    b = tmp_path / "fake-opencode-429ok"
    b.write_text("#!/bin/sh\necho 'ERROR 429 rate limit; retrying' >&2\n" + events)
    b.chmod(0o755)

    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=str(b), sandbox=False, timeout=30)
    assert result.success and result.rc == 0 and result.text == "ZEN_OK", result
    assert result.rate_limited is False

    cfg["opencode_workers"]["bin"] = str(b)
    cfg["opencode_workers"]["max_attempts"] = 1
    pool = make_pool(
        cfg, store=store,
        runner=lambda m, p, w, **k: run_worker(m, p, w, opencode_bin=str(b),
                                               sandbox=False, timeout=30))
    pool.enqueue({"id": "ok-with-429-log", "prompt": "p", "workdir": str(tmp_path / "w")})
    summary = pool.run_once(desired=1)
    assert summary["succeeded"] == 1
    record = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                        .read_text().splitlines()[-1])
    assert record["attempts"][0]["rate_limited"] is False
    assert store.rate_limit_summary()["total"] == 0
    with sqlite3.connect(store.path) as db:
        cooled = db.execute("SELECT COUNT(*) FROM cooldowns WHERE provider='opencode'").fetchone()[0]
    assert cooled == 0


def test_failed_job_checkpoint_is_terminal_and_not_resumed(tmp_path):
    calls: list[str] = []

    def runner(model, prompt, workdir, **kw):
        calls.append(prompt)
        return WorkerResult(model=model, success=False, rc=1, seconds=0.0,
                            error="HTTP 429 rate limit", rate_limited=True,
                            retry_after=45.0)

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin", max_attempts=1)
    pool = make_pool(cfg, runner=runner)
    pool.enqueue({"id": "fail-1", "prompt": "x", "workdir": str(tmp_path / "w")})
    summary = pool.run_once(desired=1)
    assert summary["succeeded"] == 0 and summary["jobs"]["failed"] == 1
    assert summary["parked"] == 1
    cp = pool.checkpoints.load("fail-1")
    assert cp["status"] == "failed" and cp["owner"] is None
    pool2 = make_pool(cfg, runner=runner)
    assert pool2.recover() == []
    assert pool2.queue_depth() == 0
    assert pool2.dead_letter_count() == 1


def test_checkpointed_failure_goes_through_dead_letter_retry_path(tmp_path):
    calls: list[str] = []

    def runner(model, prompt, workdir, **kw):
        calls.append(prompt)
        if len(calls) == 1:
            return WorkerResult(model=model, success=False, rc=1, seconds=0.0,
                                error="upstream exploded")
        return WorkerResult(model=model, success=True, rc=0, seconds=0.01, text="OK",
                            session_id="ses_retry", steps=1)

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin", max_attempts=1)
    cfg["opencode_workers"]["max_retries"] = 1
    cfg["opencode_workers"]["retry_backoff_seconds"] = 10
    now = [1000.0]
    pool = make_pool(cfg, runner=runner, clock=lambda: now[0])
    pool.enqueue({"id": "dl-1", "prompt": "retry me", "workdir": str(tmp_path / "w")})
    first = pool.run_once(desired=1)
    assert first["ran"] == 1 and first["succeeded"] == 0
    assert first["requeued"] == 1 and first["parked"] == 0
    assert pool.queue_depth() == 1
    queued = json.loads(pool.queue_file.read_text().splitlines()[0])
    assert queued["id"] == "dl-1" and queued["_retries"] == 1
    assert queued["_not_before"] == 1010.0
    assert "upstream exploded" in queued["_last_error"]
    assert pool.checkpoints.load("dl-1")["status"] == "failed"

    now[0] = 1010.0
    second = pool.run_once(desired=1)
    assert second["ran"] == 1 and second["succeeded"] == 1
    assert second["requeued"] == 0 and second["parked"] == 0
    assert pool.queue_depth() == 0 and pool.dead_letter_count() == 0
    assert calls == ["retry me", "retry me"]


def test_status_summary_reports_checkpoints(tmp_path, cfg):
    import argparse
    import contextlib
    import io

    from megacook import cli

    cfg["opencode_workers"]["bin"] = str(tmp_path / "unused-bin")
    cfg["opencode_workers"]["models"] = ["opencode/big-pickle"]
    cfg["opencode_workers"]["queue_file"] = str(tmp_path / "state" / "opencode_queue.jsonl")
    pool = make_pool(cfg, runner=lambda m, p, w, **k: WorkerResult(model=m, success=True, rc=0, seconds=0.0, text="OK"))
    pool.enqueue({"id": "s1", "prompt": "x", "workdir": str(tmp_path / "w")})
    pool.run_once(desired=1)
    summary = pool.summary()
    assert summary["checkpoints"]["done"] == 1 and summary["checkpoints"]["total"] == 1
    assert summary["checkpoints"]["recoverable"] == []
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = cli._opencode(cfg, argparse.Namespace(opencode_command="status"))
    assert rc == 0
    data = json.loads(out.getvalue())
    assert data["checkpoints"]["done"] == 1 and "checkpoint_dir" in data
    assert "recoverable" in data["checkpoints"]


def test_recovered_queue_line_gets_resume_flag_and_continues_session(tmp_path):
    seen: list[dict] = []

    def runner(model, prompt, workdir, **kw):
        seen.append({"model": model, "prompt": prompt, **kw})
        return WorkerResult(model=model, success=True, rc=0, seconds=0.0, text="DONE",
                            session_id=kw.get("session_id") or "ses_new", steps=3)

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    store = CheckpointStore(cfg["server"]["state_dir"] + "/opencode-checkpoints")
    job = {"id": "q-1", "prompt": "continue me", "workdir": str(tmp_path / "w")}
    cp = store.claim(job, dead_owner())
    store.save_job("q-1", job, prompt="continue me")
    store.save({**cp, "status": "resumable", "session_id": "ses_q", "steps": 2,
                "model": "opencode/big-pickle", "prompt_sha256": prompt_hash("continue me")})
    pool = make_pool(cfg, runner=runner)
    pool.enqueue(job)  # the original queue line survived the crash
    assert pool.summary()["checkpoints"]["recoverable"] == ["q-1"]
    summary = pool.run_once(desired=1)
    assert summary["succeeded"] == 1  # already resumable: claim picks it up
    assert seen[0]["session_id"] == "ses_q"
    assert "interrupted" in seen[0]["continue_prompt"]
    rec = json.loads((Path(cfg["server"]["state_dir"]) / "opencode_jobs.jsonl")
                     .read_text().splitlines()[0])
    assert rec["resumed"] is True and rec["resume_count"] == 1


def test_recover_kills_orphaned_worker_child_before_resuming(tmp_path):
    if proc_start_time(os.getpid()) is None:
        pytest.skip("no /proc start times on this platform: orphan kill is Linux-only")
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg, runner=lambda m, p, w, **k: WorkerResult(model=m, success=True, rc=0, seconds=0.0, text="OK"))
    child = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        start = proc_start_time(child.pid)
        job = {"id": "orphan-1", "prompt": "x"}
        cp = pool.checkpoints.claim(job, dead_owner())
        pool.checkpoints.save_job("orphan-1", job, prompt="x")
        pool.checkpoints.save({**cp, "child_pid": child.pid, "child_start": start})
        recovered = pool.recover()
        assert len(recovered) == 1
        assert child.wait(timeout=10) == -signal.SIGKILL
        assert pool.queue_depth() == 1
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def _fsync_kind(fd: int) -> str:
    import stat as _stat
    return "dir" if _stat.S_ISDIR(os.fstat(fd).st_mode) else "file"


def test_claim_job_queue_rewrite_fsyncs_file_and_parent_dir(tmp_path, monkeypatch):
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-fsync", "prompt": "hello"})

    events: list[tuple[str, str]] = []
    real_fsync, real_replace = os.fsync, os.replace

    def spy_fsync(fd):
        events.append(("fsync", _fsync_kind(fd)))
        return real_fsync(fd)

    def spy_replace(src, dst):
        events.append(("replace", str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)
    claimed = pool.claim_job()
    assert claimed["id"] == "j-fsync"

    queue = str(pool.queue_file)
    index = [i for i, e in enumerate(events) if e == ("replace", queue)]
    assert len(index) == 1  # the queue rewrite goes through atomic_write_private
    assert ("fsync", "file") in events[:index[0]]  # temp file fsynced before replace
    assert ("fsync", "dir") in events[index[0] + 1:]  # parent dir fsynced after


def test_failed_queue_rewrite_restores_resumable_checkpoint(tmp_path, monkeypatch):
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    job = {"id": "j-enospc", "prompt": "do it", "workdir": str(tmp_path / "w")}
    cp = pool.checkpoints.claim(job, dead_owner())
    pool.checkpoints.save({**cp, "status": "resumable", "session_id": "ses_ABC", "steps": 2})
    pool.enqueue(dict(job))

    real_replace = os.replace

    def enospc(src, dst):
        if str(dst) == str(pool.queue_file):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", enospc)
    with pytest.raises(OSError):
        pool.claim_job()
    monkeypatch.setattr(os, "replace", real_replace)

    assert pool.queue_depth() == 1  # the job line survived the failed rewrite
    restored = pool.checkpoints.load("j-enospc")
    assert restored["status"] == "resumable" and restored["session_id"] == "ses_ABC"
    assert restored["steps"] == 2

    claimed = pool.claim_job()
    assert claimed["id"] == "j-enospc" and claimed.get("_resume") is True


def test_failed_queue_rewrite_removes_fresh_claim_checkpoint(tmp_path, monkeypatch):
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-fresh", "prompt": "hello"})

    real_replace = os.replace

    def enospc(src, dst):
        if str(dst) == str(pool.queue_file):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", enospc)
    with pytest.raises(OSError):
        pool.claim_job()
    monkeypatch.setattr(os, "replace", real_replace)

    assert pool.queue_depth() == 1
    assert pool.checkpoints.load_or_none("j-fresh") is None
    claimed = pool.claim_job()
    assert claimed["id"] == "j-fresh"


def _spy_fsync_replace(events):
    real_fsync, real_replace = os.fsync, os.replace

    def spy_fsync(fd):
        events.append(("fsync", _fsync_kind(fd)))
        return real_fsync(fd)

    def spy_replace(src, dst):
        events.append(("replace", str(dst)))
        return real_replace(src, dst)

    return spy_fsync, spy_replace


def test_claim_checkpoint_is_durable_before_queue_rewrite(tmp_path, monkeypatch):
    """A power cut after the durable dequeue must still find the claim on disk."""
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-durable", "prompt": "hello"})

    events: list[tuple[str, str]] = []
    spy_fsync, spy_replace = _spy_fsync_replace(events)
    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)
    claimed = pool.claim_job()
    assert claimed["id"] == "j-durable"

    spec = str(pool.checkpoints.job_path("j-durable"))
    ckpt = str(pool.checkpoints.checkpoint_path("j-durable"))
    queue = str(pool.queue_file)
    si = [i for i, e in enumerate(events) if e == ("replace", spec)]
    ci = [i for i, e in enumerate(events) if e == ("replace", ckpt)]
    qi = [i for i, e in enumerate(events) if e == ("replace", queue)]
    assert len(si) == 1 and len(ci) == 1 and len(qi) == 1, events
    assert si[0] < ci[0] < qi[0]
    # job spec: file fsynced before its replace
    assert ("fsync", "file") in events[:si[0]]
    # claim checkpoint: file fsynced before replace, parent dir fsynced after,
    # all before the queue line is durably removed
    assert ("fsync", "file") in events[si[0] + 1:ci[0]]
    assert ("fsync", "dir") in events[ci[0] + 1:qi[0]]
    # the dequeue itself stays durable
    assert ("fsync", "file") in events[ci[0] + 1:qi[0]]
    assert ("fsync", "dir") in events[qi[0] + 1:]


def test_failed_queue_rewrite_durably_restores_resumable_checkpoint(tmp_path, monkeypatch):
    """The rollback of a non-terminal checkpoint must be fsynced like the claim."""
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    job = {"id": "j-rb", "prompt": "do it", "workdir": str(tmp_path / "w")}
    cp = pool.checkpoints.claim(job, dead_owner())
    pool.checkpoints.save({**cp, "status": "resumable", "session_id": "ses_ABC", "steps": 2})
    pool.enqueue(dict(job))

    events: list[tuple[str, str]] = []
    spy_fsync, _ = _spy_fsync_replace(events)
    monkeypatch.setattr(os, "fsync", spy_fsync)
    real_replace = os.replace

    def enospc(src, dst):
        events.append(("replace", str(dst)))
        if str(dst) == str(pool.queue_file):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", enospc)
    with pytest.raises(OSError):
        pool.claim_job()
    monkeypatch.setattr(os, "replace", real_replace)

    ckpt = str(pool.checkpoints.checkpoint_path("j-rb"))
    ci = [i for i, e in enumerate(events) if e == ("replace", ckpt)]
    assert len(ci) == 2, events  # the claim, then the restore
    assert ("fsync", "file") in events[ci[0] + 1:ci[1]]
    assert ("fsync", "dir") in events[ci[1] + 1:]
    restored = pool.checkpoints.load("j-rb")
    assert restored["status"] == "resumable" and restored["session_id"] == "ses_ABC"


def test_failed_queue_rewrite_fsyncs_dir_after_unlink(tmp_path, monkeypatch):
    """Removing a fresh claim checkpoint must fsync the directory, not just unlink."""
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-unlink", "prompt": "hello"})

    events: list[tuple[str, str]] = []
    real_fsync, real_unlink = os.fsync, os.unlink

    def spy_fsync(fd):
        events.append(("fsync", _fsync_kind(fd)))
        return real_fsync(fd)

    def spy_unlink(path, *a, **k):
        events.append(("unlink", str(path)))
        return real_unlink(path, *a, **k)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "unlink", spy_unlink)
    real_replace = os.replace

    def enospc(src, dst):
        if str(dst) == str(pool.queue_file):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", enospc)
    with pytest.raises(OSError):
        pool.claim_job()
    monkeypatch.setattr(os, "replace", real_replace)

    ckpt = str(pool.checkpoints.checkpoint_path("j-unlink"))
    ui = [i for i, e in enumerate(events) if e == ("unlink", ckpt)]
    assert ui, events
    assert ("fsync", "dir") in events[ui[0] + 1:]
    assert pool.checkpoints.load_or_none("j-unlink") is None


def test_failed_rollback_does_not_mask_queue_write_error(tmp_path, monkeypatch):
    """A non-OSError raised while rolling back must not replace the original error."""
    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    job = {"id": "j-mask", "prompt": "do it", "workdir": str(tmp_path / "w")}
    cp = pool.checkpoints.claim(job, dead_owner())
    pool.checkpoints.save({**cp, "status": "resumable", "session_id": "ses_ABC"})
    pool.enqueue(dict(job))

    def boom(*a, **k):
        raise RuntimeError("rollback save blew up")

    monkeypatch.setattr(pool.checkpoints, "save", boom)
    real_replace = os.replace

    def enospc(src, dst):
        if str(dst) == str(pool.queue_file):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", enospc)
    with pytest.raises(OSError) as excinfo:
        pool.claim_job()
    assert excinfo.value.errno == 28
    monkeypatch.setattr(os, "replace", real_replace)
    assert pool.queue_depth() == 1


def test_atomic_write_fsync_of_parent_dir_error_is_swallowed(tmp_path, monkeypatch):
    """Refutes the dir-fsync mechanism: an EIO/ENOSPC from the parent-dir fsync
    is caught inside private_fs and cannot raise after os.replace."""
    import megacook.opencode_workers as ow

    path = tmp_path / "queue.jsonl"
    path.write_text("old\n")
    real_fsync = os.fsync

    def fsync_fails_for_dir(fd):
        if _fsync_kind(fd) == "dir":
            raise OSError(5, "Input/output error")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync_fails_for_dir)
    ow.atomic_write_private(path, "new\n")  # must not raise
    assert path.read_text() == "new\n"


@pytest.mark.parametrize("pre_status", [None, "resumable"])
@pytest.mark.parametrize("exc", [OSError(5, "Input/output error"), KeyboardInterrupt()])
def test_claim_job_keeps_job_when_queue_write_raises_after_replace(
        tmp_path, monkeypatch, pre_status, exc):
    """A post-replace exception (KeyboardInterrupt, or a wrapper raising after
    the real write) must not leave the job neither queued nor claimed."""
    import megacook.opencode_workers as ow

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    job = {"id": "j-post", "prompt": "do it", "workdir": str(tmp_path / "w")}
    if pre_status:
        cp = pool.checkpoints.claim(job, dead_owner())
        pool.checkpoints.save({**cp, "status": pre_status,
                               "session_id": "ses_ABC", "steps": 2})
    pool.enqueue(dict(job))

    real_write = ow.atomic_write_private
    state = {"raised": False}

    def write_then_raise(path, text):
        real_write(path, text)
        if not state["raised"]:
            state["raised"] = True
            raise exc

    monkeypatch.setattr(ow, "atomic_write_private", write_then_raise)
    with pytest.raises(type(exc)):
        pool.claim_job()
    monkeypatch.setattr(ow, "atomic_write_private", real_write)

    queued = any(
        isinstance(json.loads(line), dict) and json.loads(line).get("id") == "j-post"
        for line in pool.queue_file.read_text().splitlines() if line.strip()
    )
    cp = pool.checkpoints.load_or_none("j-post")
    assert queued or (cp is not None and cp.get("status") == "claimed"), (queued, cp)

    # The job must be claimable again without losing its session.
    claimed = pool.claim_job()
    assert claimed["id"] == "j-post"
    if pre_status == "resumable":
        assert claimed.get("_resume") is True


@pytest.mark.parametrize("pre_status", [None, "resumable"])
@pytest.mark.parametrize("exc", [OSError(5, "Input/output error"), KeyboardInterrupt()])
def test_claim_job_failed_requeue_after_replace_restores_checkpoint(
        tmp_path, monkeypatch, pre_status, exc):
    """The re-queue rewrite raises *after* its own os.replace landed.

    The job line is back in the queue, so the checkpoint must return to its
    pre-claim state.  Leaving ``claimed`` beside a queued line is the duplicate
    state: the job is queued and claimed at once, and a second worker can pick
    the queue line up while the checkpoint still says it is claimed.
    """
    import megacook.opencode_workers as ow

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    job = {"id": "j-requeue", "prompt": "do it", "workdir": str(tmp_path / "w")}
    if pre_status:
        cp = pool.checkpoints.claim(job, dead_owner())
        pool.checkpoints.save({**cp, "status": pre_status,
                               "session_id": "ses_ABC", "steps": 2})
    pool.enqueue(dict(job))

    real_write = ow.atomic_write_private
    writes = {"n": 0}

    def write_lands_then_raises(path, text):
        writes["n"] += 1
        real_write(path, text)  # the replace lands ...
        raise exc               # ... and the call raises anyway

    monkeypatch.setattr(ow, "atomic_write_private", write_lands_then_raises)
    with pytest.raises(type(exc)):
        pool.claim_job()
    monkeypatch.setattr(ow, "atomic_write_private", real_write)

    assert writes["n"] == 2, writes  # claim rewrite, then the re-queue rewrite
    queued = [json.loads(line).get("id")
              for line in pool.queue_file.read_text().splitlines() if line.strip()]
    assert queued.count("j-requeue") == 1, queued
    cp = pool.checkpoints.load_or_none("j-requeue")
    if pre_status == "resumable":
        assert cp is not None and cp.get("status") == "resumable", (queued, cp)
        assert cp.get("session_id") == "ses_ABC"
    else:
        # A claimed checkpoint beside a queued line is the duplicate state.
        assert cp is None, (queued, cp)

    # The job must be claimable again, keeping a resumable session.
    claimed = pool.claim_job()
    assert claimed["id"] == "j-requeue"
    if pre_status == "resumable":
        assert claimed.get("_resume") is True


def test_claim_job_requeue_probe_failure_does_not_leave_queued_and_claimed(
        tmp_path, monkeypatch):
    """A queue probe raising inside cleanup must not leave queued + claimed."""
    import megacook.opencode_workers as ow

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-probe", "prompt": "do it", "workdir": str(tmp_path / "w")})

    real_write = ow.atomic_write_private

    def write_lands_then_raises(path, text):
        real_write(path, text)
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(ow, "atomic_write_private", write_lands_then_raises)
    real_ids = pool._queued_job_ids
    calls = {"n": 0}

    def probe_raises_after_requeue():
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("queue probe failed")
        return real_ids()

    monkeypatch.setattr(pool, "_queued_job_ids", probe_raises_after_requeue)
    with pytest.raises((OSError, RuntimeError)):
        pool.claim_job()

    queued = any(
        isinstance(json.loads(line), dict) and json.loads(line).get("id") == "j-probe"
        for line in pool.queue_file.read_text().splitlines() if line.strip()
    )
    cp = pool.checkpoints.load_or_none("j-probe")
    assert queued, "the re-queue write landed, so the line must stay queued"
    assert not (queued and cp is not None and cp.get("status") == "claimed"), (queued, cp)


def test_claim_job_restore_failure_does_not_leave_queued_and_claimed(
        tmp_path, monkeypatch):
    """A restore raising inside cleanup must not leave queued + claimed."""
    import megacook.opencode_workers as ow

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-restore", "prompt": "do it", "workdir": str(tmp_path / "w")})

    real_write = ow.atomic_write_private

    def write_lands_then_raises(path, text):
        real_write(path, text)
        raise OSError(5, "Input/output error")

    def restore_raises(job_id, before):
        raise RuntimeError("restore failed")

    monkeypatch.setattr(ow, "atomic_write_private", write_lands_then_raises)
    monkeypatch.setattr(pool, "_restore_claim_checkpoint", restore_raises)
    with pytest.raises((OSError, RuntimeError)):
        pool.claim_job()

    queued = any(
        isinstance(json.loads(line), dict) and json.loads(line).get("id") == "j-restore"
        for line in pool.queue_file.read_text().splitlines() if line.strip()
    )
    cp = pool.checkpoints.load_or_none("j-restore")
    assert queued, "the re-queue write landed, so the line must stay queued"
    assert not (queued and cp is not None and cp.get("status") == "claimed"), (queued, cp)


def test_claim_job_keeps_claim_until_requeued_line_is_fsync_durable(tmp_path, monkeypatch):
    """Un-fsynced requeue presence must not roll back the only checkpoint."""
    import megacook.opencode_workers as ow

    cfg = pool_cfg(tmp_path, tmp_path / "unused-bin")
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-durable", "prompt": "do it", "workdir": str(tmp_path / "w")})

    real_write = ow.atomic_write_private
    real_fsync = pool._fsync_dir

    def write_lands_then_raises(path, text):
        real_write(path, text)
        raise KeyboardInterrupt("after replace, before dir fsync")

    def fsync_raises(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(ow, "atomic_write_private", write_lands_then_raises)
    monkeypatch.setattr(pool, "_fsync_dir", fsync_raises)
    with pytest.raises(KeyboardInterrupt):
        pool.claim_job()

    cp = pool.checkpoints.load_or_none("j-durable")
    assert cp is not None and cp.get("status") == "claimed", cp

    # Once the filesystem is healthy again, the stale queued+claimed residue
    # is reconciled by the next claim instead of blocking or double-running it.
    monkeypatch.setattr(ow, "atomic_write_private", real_write)
    monkeypatch.setattr(pool, "_fsync_dir", real_fsync)
    claimed = pool.claim_job()
    assert claimed["id"] == "j-durable"
    assert "j-durable" not in pool._queued_job_ids()
