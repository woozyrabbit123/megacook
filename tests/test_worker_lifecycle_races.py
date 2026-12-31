"""Regression tests for worker lifecycle races around checkpoint/queue ordering.

Three coupled defects, each reproduced deterministically with events (no sleep
polling) against the real ``WorkerPool``:

1. ``recover()`` snapshotted checkpoints and read the queued-id set outside the
   queue lock.  A claim landing in that window was invisible, so recover()
   re-prepended the stale spec and overwrote the live claim's checkpoint
   (``resumable`` / dead owner) and a third pool ran the same job id alongside
   the first.
2. The failed attempt's terminal checkpoint save (``status=failed``,
   ``owner=None``) was written from a stale snapshot after the retry had
   already been appended to the queue, clobbering a live retry's checkpoint so
   a crash stranded the job (empty queue, recover() skips terminal checkpoints).
3. A retry claimed in that window inherited the failed attempt's checkpoint
   (``attempts == max_attempts``), so the retry executed zero attempts and
   settled straight to dead-letter.
"""
from __future__ import annotations

import hashlib
import threading
import time
from types import SimpleNamespace

from megacook.opencode_workers import WorkerPool


def _cfg(state, *, max_attempts=1, max_retries=0):
    return {
        "server": {"state_dir": str(state)},
        "opencode_workers": {
            "models": ["opencode/test-model"],
            "max_attempts": max_attempts,
            "max_retries": max_retries,
            "retry_backoff_seconds": 0,
            "retry_delay_seconds": 0,
        },
    }


def _result(*, success, error=None, session_id="ses-1", text="done"):
    return SimpleNamespace(
        success=success, rc=0 if success else 1, seconds=0.01,
        tokens={"total": 1}, cost=0.0, session_id=session_id, error=error,
        rate_limited=False, steps=1, text=text,
    )


DISCOVER = lambda _bin: ["test-model"]


def _seed_crashed_checkpoint(pool, job_id, prompt, state):
    """Crash state: job line queued, checkpoint says running, owner dead."""
    sha = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    now = time.time()
    crashed = {
        "version": 1, "job_id": job_id, "status": "running",
        "prompt_sha256": sha, "model": "opencode/test-model",
        "workdir": str(state / "work"), "session_id": "ses-1", "steps": 2,
        "tokens": {"total": 2, "input": 1, "output": 1, "reasoning": 0,
                   "cache_read": 0, "cache_write": 0},
        "attempt_index": 0, "attempts": [], "resume_count": 0, "resumed": False,
        "owner": {"pid": 999999, "start": 1, "instance": "dead-pool"},
        "child_pid": None, "child_start": None,
        "created_at": now, "updated_at": now, "heartbeat_at": now,
        "answer": None, "record": None, "error": None,
    }
    pool.checkpoints.save(crashed)
    pool.checkpoints.save_job(job_id, {"id": job_id, "prompt": prompt}, prompt=prompt)


def test_recover_vs_claim_does_not_duplicate_execution(tmp_path):
    """recover() must not clobber a claim that lands after its snapshot."""
    state = tmp_path / "state"
    state.mkdir()
    job_id = "j1"
    prompt = "run the side-effecting task once"
    cfg = _cfg(state)

    runner_calls = []
    runner_entered = threading.Event()
    runner_gate = threading.Event()

    def runner(model, prompt_, workdir, **kw):
        runner_calls.append(kw.get("session_id"))
        runner_entered.set()
        runner_gate.wait(timeout=10)
        return _result(success=True, session_id=kw.get("session_id") or "ses-new")

    pool_a = WorkerPool(cfg, discover=DISCOVER, runner=runner, sleep=lambda s: None)
    pool_b = WorkerPool(cfg, discover=DISCOVER, runner=runner, sleep=lambda s: None)
    pool_c = WorkerPool(cfg, discover=DISCOVER, runner=runner, sleep=lambda s: None)

    pool_a.enqueue({"id": job_id, "prompt": prompt})
    _seed_crashed_checkpoint(pool_a, job_id, prompt, state)

    # B.recover() takes its snapshot, then pauses before touching the queue.
    # A claims j1 in that window.
    snapshot_taken = threading.Event()
    claim_done = threading.Event()
    orig_all = pool_b.checkpoints.all_checkpoints

    def paused_all():
        snap = orig_all()
        snapshot_taken.set()
        claim_done.wait(timeout=10)
        return snap

    pool_b.checkpoints.all_checkpoints = paused_all

    recovered = {}

    def run_recover():
        recovered["value"] = pool_b.recover()

    tb = threading.Thread(target=run_recover, daemon=True)
    tb.start()
    assert snapshot_taken.wait(10), "recover never took its checkpoint snapshot"

    job_a = pool_a.claim_job()
    assert job_a is not None and job_a["id"] == job_id
    claim_done.set()
    tb.join(10)
    assert not tb.is_alive()

    # The live claim's checkpoint and popped queue line must survive recover().
    cp_after = pool_a.checkpoints.load(job_id)
    queue_lines = [l for l in pool_a.queue_file.read_text().splitlines() if l.strip()]
    assert queue_lines == [], f"recover() re-prepended a live claim: {queue_lines}"
    assert cp_after["status"] in ("claimed", "running"), cp_after["status"]
    assert (cp_after.get("owner") or {}).get("instance") == pool_a.instance_id
    assert recovered.get("value") == []

    # No third pool can claim the same job id while A still owns it.
    job_c = pool_c.claim_job()
    assert job_c is None, f"third pool claimed live job: {job_c}"

    ta = threading.Thread(
        target=lambda: pool_a.run_job(job_a, settle=True), daemon=True)
    ta.start()
    try:
        assert runner_entered.wait(10), "pool A never entered its runner"
    finally:
        runner_gate.set()
    ta.join(10)
    assert len(runner_calls) == 1, f"expected one execution, got {runner_calls}"
    assert pool_a.checkpoints.load(job_id)["status"] == "done"


def test_stale_final_save_does_not_clobber_live_retry(tmp_path):
    """The failed attempt must not mark a live retry's checkpoint failed."""
    state = tmp_path / "state"
    state.mkdir()
    job_id = "retry1"

    def failing_runner(model, prompt, workdir, **kw):
        return _result(success=False, error="boom")

    pool_a = WorkerPool(_cfg(state, max_attempts=1, max_retries=1), discover=DISCOVER,
                        runner=failing_runner, sleep=lambda s: None)
    pool_b = WorkerPool(_cfg(state, max_attempts=2, max_retries=1), discover=DISCOVER,
                        runner=failing_runner, sleep=lambda s: None)

    # A's _finish pauses after settle_failure appended the retry line.
    in_finish = threading.Event()
    release_a = threading.Event()
    orig_finish = pool_a._finish

    def paused_finish(record, tokens):
        orig_finish(record, tokens)
        in_finish.set()
        release_a.wait(timeout=2)

    pool_a._finish = paused_finish

    pool_a.enqueue({"id": job_id, "prompt": "do it"})
    job_a = pool_a.claim_job()
    assert job_a is not None and job_a["id"] == job_id

    ta = threading.Thread(
        target=lambda: pool_a.run_job(job_a, settle=True), daemon=True)
    ta.start()
    assert in_finish.wait(10), "A never reached _finish"

    retry_lines = [l for l in pool_b.queue_file.read_text().splitlines() if l.strip()]
    assert retry_lines, "retry was not queued"

    # B claims the retry and is mid-run in its runner.
    b_entered = threading.Event()
    b_gate = threading.Event()

    def b_runner(model, prompt, workdir, **kw):
        b_entered.set()
        b_gate.wait(timeout=10)
        return _result(success=True, session_id="ses-b")

    pool_b._runner = b_runner
    job_b = pool_b.claim_job()
    assert job_b is not None and job_b["id"] == job_id

    tb = threading.Thread(
        target=lambda: pool_b.run_job(job_b, settle=True), daemon=True)
    tb.start()
    try:
        assert b_entered.wait(10), "B never entered its runner"
        # Let A's paused _finish and its finally save complete.
        release_a.set()
        ta.join(10)
        assert not ta.is_alive()
        # A's terminal save must not have clobbered B's live checkpoint.
        cp_final = pool_b.checkpoints.load(job_id)
        assert cp_final["status"] in ("claimed", "running"), cp_final["status"]
        assert (cp_final.get("owner") or {}).get("instance") == pool_b.instance_id
    finally:
        b_gate.set()
        release_a.set()
    tb.join(10)
    assert not tb.is_alive()
    assert pool_b.checkpoints.load(job_id)["status"] == "done"


def test_retry_executes_attempts_instead_of_dead_lettering_immediately(tmp_path):
    """A retry claimed between settle append and terminal save must run."""
    state = tmp_path / "state"
    state.mkdir()
    job_id = "retry4"
    cfg = _cfg(state, max_attempts=2, max_retries=1)

    calls = {"a": 0, "b": 0}

    def make_runner(tag):
        def runner(model, prompt, workdir, **kw):
            calls[tag] += 1
            return _result(success=False, error="boom")
        return runner

    pool_a = WorkerPool(cfg, discover=DISCOVER, runner=make_runner("a"),
                        sleep=lambda s: None)
    pool_b = WorkerPool(cfg, discover=DISCOVER, runner=make_runner("b"),
                        sleep=lambda s: None)

    in_finish = threading.Event()
    release_a = threading.Event()
    orig_finish = pool_a._finish

    def paused_finish(record, tokens):
        orig_finish(record, tokens)
        in_finish.set()
        release_a.wait(timeout=2)

    pool_a._finish = paused_finish

    pool_a.enqueue({"id": job_id, "prompt": "do it"})
    job_a = pool_a.claim_job()
    assert job_a is not None and job_a["id"] == job_id

    ta = threading.Thread(
        target=lambda: pool_a.run_job(job_a, settle=True), daemon=True)
    ta.start()
    assert in_finish.wait(10), "A never reached _finish"
    assert calls["a"] == 2

    retry_lines = [l for l in pool_b.queue_file.read_text().splitlines() if l.strip()]
    assert retry_lines, "retry was not queued"

    job_b = pool_b.claim_job()
    assert job_b is not None and job_b["id"] == job_id
    cp_b = pool_b.checkpoints.load(job_id)
    assert len(cp_b.get("attempts") or []) == 0, "retry inherited a full attempt budget"

    rec_b = pool_b.run_job(job_b, settle=True)
    release_a.set()
    ta.join(10)
    assert not ta.is_alive()

    # The retry must actually execute its own attempts (2), then park legitimately.
    assert calls["b"] == 2, f"retry executed {calls['b']} attempts, expected 2"
    assert rec_b["success"] is False
    assert pool_b.dead_letter_count() == 1
