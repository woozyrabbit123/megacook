"""Tests for the OpenCode CLI worker adapter (Zen free models, opencode run)."""

import json
import shutil
import sqlite3
import threading
import time
import tomllib
from pathlib import Path

import pytest

from megacook import cli
from megacook.autoscaler import make_adapter
from megacook.config import DEFAULT_TEMPLATE, ConfigError, validate
from megacook.opencode_workers import (
    STATE_FILE, DESIRED_FILE, OpenCodeWorkerAdapter, OpenCodeWorkerError, WorkerPool,
    WorkerResult, discover_models, parse_events, resolve_models, run_worker,
)


def fake_bin(tmp_path, body, name="fake-opencode"):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


MODELS_OUT = (
    "printf '%s\\n' 'opencode/big-pickle' 'opencode/deepseek-v4.1-flash-free' "
    "'opencode-go/beam-contributor' 'openrouter/z-ai/glm-5.3:free' 'opencode/iceman-free'\n"
)

EVENTS_OUT = (
    "printf '%s\\n' "
    "'{\"type\":\"step_start\",\"sessionID\":\"ses_1\"}' "
    "'{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"ZEN_OK\"}}' "
    "'{\"type\":\"step_finish\",\"sessionID\":\"ses_1\",\"part\":{\"reason\":\"stop\","
    "\"tokens\":{\"total\":30,\"input\":20,\"output\":5,\"reasoning\":0,\"cache\":{\"write\":0,\"read\":5}},"
    "\"cost\":0}}'\n"
)


def test_discover_models_reads_only_opencode_prefix(tmp_path):
    b = fake_bin(tmp_path, MODELS_OUT)
    assert discover_models(b) == ["big-pickle", "deepseek-v4.1-flash-free", "iceman-free"]


def test_discover_models_missing_binary_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="opencode binary not found"):
        discover_models(str(tmp_path / "nope"))


def test_resolve_models_default_priority_then_rest():
    discovered = ["iceman-free", "muse-ember-1.1-free", "big-pickle", "deepseek-v4.1-flash-free"]
    models = resolve_models((), discovered)
    assert models == [
        "opencode/deepseek-v4.1-flash-free", "opencode/big-pickle", "opencode/iceman-free",
        "opencode/muse-ember-1.1-free",
    ]


def test_resolve_models_refuses_metered_and_unknown_ids():
    discovered = ["big-pickle"]
    with pytest.raises(ValueError, match="Zen free model id"):
        resolve_models(["opencode-go/beam-contributor"], discovered)
    with pytest.raises(ValueError, match="Zen free model id"):
        resolve_models(["openrouter/z-ai/glm-5.3:free"], discovered)
    with pytest.raises(ValueError, match="not in the live"):
        resolve_models(["opencode/gone-free"], discovered)
    with pytest.raises(ValueError, match="no opencode/\\*"):
        resolve_models((), [])


def test_resolve_models_configured_order_and_dedupe():
    discovered = ["big-pickle", "iceman-free"]
    assert resolve_models(["opencode/iceman-free", "opencode/big-pickle",
                           "opencode/iceman-free"], discovered) == [
        "opencode/iceman-free", "opencode/big-pickle"]


def test_parse_events_sums_tokens_and_text():
    lines = [
        {"type": "text", "part": {"type": "text", "text": "first"}},
        {"type": "step_finish", "sessionID": "ses_a", "part": {
            "tokens": {"total": 10, "input": 7, "output": 3, "reasoning": 0,
                       "cache": {"write": 0, "read": 2}}, "cost": 0}},
        {"type": "text", "part": {"type": "text", "text": "second"}},
        {"type": "step_finish", "sessionID": "ses_a", "part": {
            "tokens": {"total": 5, "input": 4, "output": 1, "reasoning": 1,
                       "cache": {"write": 1, "read": 0}}, "cost": 0}},
    ]
    parsed = parse_events("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    assert parsed["text"] == "first\nsecond"
    assert parsed["tokens"] == {"total": 15, "input": 11, "output": 4, "reasoning": 1,
                                "cache_read": 2, "cache_write": 1}
    assert parsed["session_id"] == "ses_a" and parsed["steps"] == 2


def test_run_worker_parses_success_and_writes_answer(tmp_path):
    b = fake_bin(tmp_path, EVENTS_OUT)
    answer = tmp_path / "answer.md"
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, answer_file=str(answer), sandbox=False)
    assert result.success and result.rc == 0 and result.text == "ZEN_OK"
    assert result.tokens["total"] == 30 and result.cost == 0.0
    assert result.session_id == "ses_1" and result.error is None
    assert answer.read_text() == "ZEN_OK"


def test_run_worker_detects_rate_limit_and_retry_after(tmp_path):
    b = fake_bin(tmp_path, "echo 'Error: 429 rate limit exceeded; retry-after: 45' >&2\nexit 1\n")
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work", opencode_bin=b,
                        sandbox=False)
    assert not result.success and result.rate_limited and result.retry_after == 45.0
    assert "429" in (result.error or "")


def test_run_worker_timeout_kills_process_group(tmp_path):
    b = fake_bin(tmp_path, "sleep 30\n")
    started = time.monotonic()
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=0.4, sandbox=False)
    assert result.timed_out and not result.success and result.rc == -9
    assert time.monotonic() - started < 10


def test_run_worker_aborts_hung_free_limit_error_event(tmp_path):
    # observed live: opencode logs "Free usage limit reached" and then hangs
    # forever; the worker must return rate_limited without waiting for exit
    body = (
        "printf '%s\\n' "
        "'{\"type\":\"error\",\"error\":{\"name\":\"APIError\",\"data\":"
        "{\"message\":\"AI_APICallError: Free usage limit reached. "
        "Free models work in OpenCode\"}}}'\n"
        "exec sleep 60\n"
    )
    b = fake_bin(tmp_path, body)
    started = time.monotonic()
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=60, sandbox=False)
    elapsed = time.monotonic() - started
    assert elapsed < 5, f"waited {elapsed:.1f}s for a hung worker"
    assert result.rate_limited and not result.success and not result.timed_out
    assert result.rc == -9
    assert "usage limit" in (result.error or "").lower()


def test_run_worker_aborts_hung_free_limit_stderr_log(tmp_path):
    # opencode also writes its ERROR log line to stderr (no JSON wrapper)
    body = (
        "echo 'message=\"stream error\" error.error=\"AI_APICallError: "
        "Free usage limit reached; retry-after: 45\"' >&2\n"
        "exec sleep 60\n"
    )
    b = fake_bin(tmp_path, body)
    started = time.monotonic()
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=60, sandbox=False)
    elapsed = time.monotonic() - started
    assert elapsed < 5, f"waited {elapsed:.1f}s for a hung worker"
    assert result.rate_limited and result.retry_after == 45.0
    assert not result.success and not result.timed_out


def test_run_worker_completed_while_logging_429_stays_success(tmp_path, cfg, store):
    # opencode can log "429 rate limit; retrying" to stderr and still finish:
    # emitting valid text + step_finish and exiting 0.  That completed job must
    # keep rc=0/success and must not cool the provider.
    body = EVENTS_OUT + "echo 'ERROR 429 rate limit; retrying' >&2\n"
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=10, sandbox=False)
    assert result.success and result.rc == 0, result
    assert result.text == "ZEN_OK"
    assert not result.rate_limited

    cfg["opencode_workers"]["bin"] = b
    cfg["opencode_workers"]["job_timeout_seconds"] = 10
    now = [1000.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def runner(model, prompt, workdir, **kw):
        return run_worker(model, prompt, workdir, opencode_bin=b, sandbox=False,
                          timeout=cfg["opencode_workers"]["job_timeout_seconds"])

    pool = WorkerPool(cfg, store, runner=runner, discover=lambda _: list(DISCOVERED),
                      sleep=sleep, clock=lambda: now[0])
    pool.enqueue({"id": "done-with-429-log", "prompt": "p"})
    summary = pool.run_once(desired=1)
    assert summary["ran"] == 1 and summary["succeeded"] == 1
    record = json.loads((pool.state_dir / "opencode_jobs.jsonl").read_text().splitlines()[-1])
    assert record["success"] is True
    attempt = record["attempts"][0]
    assert attempt["rc"] == 0 and attempt["success"] is True
    assert attempt["rate_limited"] is False
    assert sleeps == []
    assert pool._backoff_remaining() == 0
    assert store.rate_limit_summary()["total"] == 0
    with sqlite3.connect(store.path) as db:
        cooled = db.execute("SELECT COUNT(*) FROM cooldowns WHERE provider='opencode'").fetchone()[0]
    assert cooled == 0


def test_run_worker_delayed_completion_after_429_retrying_stays_success(tmp_path):
    # worker logs a transient "429 ... retrying" line, then sleeps longer than
    # any abort grace while opencode backs off, and finally completes cleanly.
    # The pool must keep it alive and record success (not rc=-9 rate_limited).
    body = (
        "echo 'ERROR 429 rate limit; retrying' >&2\n"
        "sleep 1\n"
        + EVENTS_OUT
    )
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=10, sandbox=False)
    assert result.success and result.rc == 0, result
    assert result.text == "ZEN_OK"
    assert not result.rate_limited


def test_run_worker_delayed_completion_after_nonterminal_429_event_stays_success(tmp_path):
    # an error event carrying a bare 429 (no terminal quota wording) is a
    # retryable API error, not a refusal: opencode may keep backing off and
    # finish; only terminal quota text may abort the child.
    body = (
        "printf '%s\\n' "
        "'{\"type\":\"error\",\"error\":{\"name\":\"APIError\",\"data\":"
        "{\"message\":\"AI_APICallError: 429 Too Many Requests\"}}}' >&2\n"
        "sleep 0.6\n"
        + EVENTS_OUT
    )
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=10, sandbox=False)
    assert result.success and result.rc == 0, result
    assert result.text == "ZEN_OK"
    assert not result.rate_limited


def test_run_worker_failure_after_429_retrying_is_still_rate_limited(tmp_path):
    body = (
        "echo 'ERROR 429 rate limit; retrying' >&2\n"
        "sleep 0.4\n"
        "exit 1\n"
    )
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=10, sandbox=False)
    assert not result.success and result.rc == 1
    assert result.rate_limited


def test_run_worker_answer_text_mentioning_usage_limit_is_not_rate_limited(tmp_path):
    body = (
        "printf '%s\\n' "
        "'{\"type\":\"text\",\"part\":{\"type\":\"text\","
        "\"text\":\"The usage limit and rate limit are 5 per day\"}}' "
        "'{\"type\":\"step_finish\",\"part\":{\"tokens\":{\"total\":5,"
        "\"input\":3,\"output\":2},\"cost\":0}}'\n"
    )
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=b, timeout=10, sandbox=False)
    assert result.success and not result.rate_limited
    assert "usage limit" in result.text


def test_run_worker_refuses_non_free_model():
    with pytest.raises(ValueError, match="Zen free model id"):
        run_worker("opencode-go/beam-contributor", "hi", "/tmp", opencode_bin="/bin/false")


class FakeRunner:
    def __init__(self, tokens=30, fail_models=(), rate_limited=False, sleep=0.0, gate=None):
        self.tokens = tokens
        self.fail_models = set(fail_models)
        self.rate_limited = rate_limited
        self.sleep = sleep
        self.gate = gate
        self.calls = []
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, model, prompt, workdir, **kw):
        with self.lock:
            self.calls.append((model, prompt, workdir))
            self.active += 1
            self.peak = max(self.peak, self.active)
        if self.gate is not None:
            # rendezvous: every worker in the wave must be active before any
            # finishes, so peak concurrency is deterministic under CPU load
            self.gate.wait(timeout=5)
        if self.sleep:
            time.sleep(self.sleep)
        with self.lock:
            self.active -= 1
        toks = {"total": self.tokens, "input": self.tokens - 10, "output": 10,
                "reasoning": 0, "cache_read": 0, "cache_write": 0}
        if self.rate_limited:
            return WorkerResult(model=model, success=False, rc=1, seconds=0.1,
                                error="HTTP 429 rate limit", rate_limited=True,
                                retry_after=45.0, tokens=toks)
        if model in self.fail_models:
            return WorkerResult(model=model, success=False, rc=1, seconds=0.1,
                                error="upstream exploded", tokens=toks)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.1,
                            text="ANSWER:" + prompt, tokens=toks)


DISCOVERED = ["deepseek-v4.1-flash-free", "big-pickle", "flint-v1.1-free"]


def make_pool(cfg, store=None, runner=None, clock=time.time, sleep=None):
    pool = WorkerPool(cfg, store, runner=runner, discover=lambda b: list(DISCOVERED),
                      sleep=sleep or (lambda s: None), clock=clock)
    return pool


def test_pool_drains_queue_concurrently_and_records_usage(cfg, store):
    # 3 workers must be in flight at once: rendezvous in the runner instead of
    # relying on sleep(0.05) beating thread startup (it lost on 2-vCPU CI, peak 2).
    runner = FakeRunner(tokens=30, gate=threading.Barrier(3))
    pool = make_pool(cfg, store, runner)
    for i in range(6):
        pool.enqueue({"id": f"job-{i}", "prompt": f"prompt {i}"})
    assert pool.queue_depth() == 6
    summary = pool.run_once(desired=3)
    assert summary["ran"] == 6 and summary["succeeded"] == 6
    assert runner.peak == 3, f"expected 3 concurrent workers, peaked at {runner.peak}"
    assert pool.queue_depth() == 0
    # every attempt is a usage row under opencode/<id> so megacook usage / stats see them
    usage = store.usage_summary()
    assert usage["requests"] == 6 and usage["successful"] == 6
    assert usage["total_tokens"] == 180 and usage["prompt_tokens"] == 120
    assert usage["completion_tokens"] == 60
    ok_rows = {k: v for k, v in usage["by_model"].items() if k.startswith("opencode/")}
    assert sum(v["requests"] for v in ok_rows.values()) == 6
    state = json.loads((pool.state_dir / STATE_FILE).read_text())
    assert state["jobs"] == {"done": 6, "failed": 0}
    assert state["tokens"]["total"] == 180 and state["running"] == 0
    assert len((pool.state_dir / "opencode_jobs.jsonl").read_text().splitlines()) == 6
    # answer file lands in the job workdir
    answer = pool.state_dir / "opencode-jobs" / "job-0" / "opencode-answer.md"
    assert answer.read_text() == "ANSWER:prompt 0"


def test_pool_rotates_models_and_retries_on_next_model(cfg, store):
    # the first scheduled model fails once, the retry must use a different model
    runner = FakeRunner(tokens=11, fail_models={"opencode/deepseek-v4.1-flash-free"})
    pool = make_pool(cfg, store, runner)
    pool.enqueue({"id": "j1", "prompt": "hello"})
    record = pool.run_job(pool.claim_job())
    assert record["success"] is True
    models = [a["model"] for a in record["attempts"]]
    assert models == ["opencode/deepseek-v4.1-flash-free", "opencode/big-pickle"]
    assert [a["success"] for a in record["attempts"]] == [False, True]
    usage = store.usage_summary()
    assert usage["requests"] == 2 and usage["successful"] == 1


def test_pool_backs_off_shared_bucket_on_429_and_leaves_queue(cfg, store):
    now = [1000.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(round(seconds, 1))
        now[0] += seconds

    runner = FakeRunner(rate_limited=True)
    pool = make_pool(cfg, store, runner, clock=lambda: now[0], sleep=sleep)
    for i in range(4):
        pool.enqueue({"id": f"b-{i}", "prompt": "p"})
    summary = pool.run_once(max_jobs=2, desired=1)
    # the first job's two attempts both hit 429; the pool then stops claiming and
    # leaves the rest queued rather than hammering the per-IP limit
    assert summary["ran"] == 1 and summary["succeeded"] == 0
    assert summary["requeued"] == 1 and summary["parked"] == 0
    # the failed job is re-queued (not lost) behind the three still-pending jobs
    assert pool.queue_depth() == 4
    queued = [json.loads(line) for line in pool.queue_file.read_text().splitlines() if line.strip()]
    assert [j["id"] for j in queued] == ["b-1", "b-2", "b-3", "b-0"]
    assert queued[-1]["_retries"] == 1 and queued[-1]["_not_before"] > now[0]
    state = json.loads((pool.state_dir / STATE_FILE).read_text())
    assert state["backoff_until"] > now[0]
    assert state["rate_limit_streak"] >= 1
    assert pool._backoff_remaining() > 0
    assert any(s >= 30 for s in sleeps), sleeps  # waited out the backoff between attempts
    # the rate limit is recorded in megacook's own store, keyed to the shared provider
    assert store.rate_limit_summary()["total"] >= 1
    assert "opencode/" in "".join(store.rate_limit_summary()["by_model"])
    # after the backoff passes, the same pool drains the rest, then the retry
    now[0] = state["backoff_until"] + 1
    runner.rate_limited = False
    done = pool.run_once(max_jobs=2, desired=1)
    assert done["succeeded"] == 2 and pool.queue_depth() == 2
    rest = pool.run_once(desired=1)  # b-3, then the retried b-0
    assert rest["succeeded"] == 2 and pool.queue_depth() == 0
    assert not pool.dead_letter_file.exists()  # nothing parked: the retry succeeded


def test_pool_aborts_hung_rate_limited_worker_and_leaves_queue(tmp_path, cfg, store):
    # end-to-end: fake opencode prints the free-limit error event and never
    # exits; run_worker must abort it fast, so the pool applies backoff and
    # leaves the later queue items instead of blocking for job_timeout_seconds
    body = (
        "printf '%s\\n' "
        "'{\"type\":\"error\",\"error\":{\"name\":\"APIError\",\"data\":"
        "{\"message\":\"AI_APICallError: Free usage limit reached. "
        "Free models work in OpenCode\"}}}'\n"
        "exec sleep 60\n"
    )
    b = fake_bin(tmp_path, body)
    cfg["opencode_workers"]["bin"] = b
    cfg["opencode_workers"]["job_timeout_seconds"] = 60
    cfg["opencode_workers"]["max_attempts"] = 2
    cfg["opencode_workers"]["backoff_base_seconds"] = 45
    cfg["opencode_workers"]["backoff_max_seconds"] = 90
    now = [1000.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(round(seconds, 1))
        now[0] += seconds

    def runner(model, prompt, workdir, **kw):
        return run_worker(model, prompt, workdir, opencode_bin=b, sandbox=False,
                          timeout=cfg["opencode_workers"]["job_timeout_seconds"])

    pool = WorkerPool(cfg, store, runner=runner, discover=lambda _: list(DISCOVERED),
                      sleep=sleep, clock=lambda: now[0])
    for i in range(4):
        pool.enqueue({"id": f"rl-{i}", "prompt": "p"})
    started = time.monotonic()
    summary = pool.run_once(desired=1)
    elapsed = time.monotonic() - started
    assert elapsed < 10, f"pool waited {elapsed:.1f}s for a hung worker"
    assert summary["ran"] == 1 and summary["succeeded"] == 0
    # the 429 failure is re-queued (behind the still-pending jobs) by the
    # dead-letter retry layer; the rest of the queue is left untouched for
    # after the shared-bucket backoff
    assert summary["requeued"] == 1
    assert pool.queue_depth() == 4
    queued = [json.loads(line) for line in pool.queue_file.read_text().splitlines() if line.strip()]
    assert [j["id"] for j in queued] == ["rl-1", "rl-2", "rl-3", "rl-0"]
    assert queued[-1]["_retries"] == 1 and queued[-1]["_not_before"] > now[0]
    record = json.loads((pool.state_dir / "opencode_jobs.jsonl").read_text().splitlines()[-1])
    assert len(record["attempts"]) == 2
    assert all(a["rate_limited"] and not a["success"] for a in record["attempts"])
    assert record["attempts"][0]["seconds"] < 10
    assert "usage limit" in (record["error"] or "").lower()
    assert any(s >= 44.0 for s in sleeps), sleeps  # retry waited out the first backoff
    assert pool._backoff_remaining() > 0
    state = json.loads((pool.state_dir / STATE_FILE).read_text())
    assert state["backoff_until"] > now[0]
    assert store.rate_limit_summary()["total"] >= 1


def test_pool_honours_desired_file_from_adapter(cfg, store):
    runner = FakeRunner(tokens=7, sleep=0.05)
    pool = make_pool(cfg, store, runner)
    (pool.state_dir / DESIRED_FILE).write_text(json.dumps({"desired": 2, "ts": time.time()}))
    for i in range(5):
        pool.enqueue({"id": f"d-{i}", "prompt": "p"})
    summary = pool.run_once()
    assert summary["ran"] == 5 and summary["desired"] == 2
    assert runner.peak <= 2


def test_pool_records_invalid_queue_line_as_failed_job(cfg, store):
    runner = FakeRunner()
    pool = make_pool(cfg, store, runner)
    pool.queue_file.parent.mkdir(parents=True, exist_ok=True)
    pool.queue_file.write_text("not json at all\n")
    summary = pool.run_once(desired=1)
    assert summary["ran"] == 1 and summary["succeeded"] == 0
    assert summary["jobs"]["failed"] == 1 and runner.calls == []


def test_pool_parallel_claims_and_state_writes_do_not_race(cfg, store):
    # regression: concurrent jobs used to collide on the shared snapshot tmp file
    # and one worker crashed before it ever ran (live smoke: 8 launched, 7 records)
    runner = FakeRunner(tokens=5, gate=threading.Barrier(8))
    pool = make_pool(cfg, store, runner)
    for i in range(24):
        pool.enqueue({"id": f"p-{i}", "prompt": f"task {i}"})
    summary = pool.run_once(desired=8)
    assert summary["ran"] == 24 and summary["succeeded"] == 24
    assert summary["jobs"] == {"done": 24, "failed": 0}
    lines = (pool.state_dir / "opencode_jobs.jsonl").read_text().splitlines()
    assert len(lines) == 24
    assert runner.peak == 8


def test_adapter_protocol_reads_queue_state_and_sets_desired(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    adapter = OpenCodeWorkerAdapter({"state_dir": str(state), "max_workers": 6})
    assert adapter.queue_depth() == 0 and adapter.current_workers() == 0
    (state / "opencode_queue.jsonl").write_text('{"prompt":"a"}\n\n{"prompt":"b"}\n{"prompt":"c"}\n')
    assert adapter.queue_depth() == 3
    (state / STATE_FILE).write_text(json.dumps({"updated": time.time(), "running": 4}))
    assert adapter.current_workers() == 4
    (state / STATE_FILE).write_text(json.dumps({"updated": 1, "running": 4}))  # stale snapshot
    assert adapter.current_workers() == 0
    adapter.set_workers(5)
    assert json.loads((state / DESIRED_FILE).read_text())["desired"] == 5
    adapter.set_workers(99)
    assert json.loads((state / DESIRED_FILE).read_text())["desired"] == 6


def test_snapshot_stays_fresh_while_in_flight_job_runs_past_stale_window(cfg, store):
    """Regression (t_f49f0da7): a >180 s job used to freeze `updated` and the
    autoscaler / /v1/status read current_workers == 0 although it was running."""
    now = [1000.0]
    started = threading.Event()
    release = threading.Event()

    def runner(model, prompt, workdir, **kw):
        started.set()
        assert release.wait(timeout=10)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.1,
                            text="OK", tokens={"total": 6, "input": 5, "output": 1})

    cfg["opencode_workers"]["state_refresh_seconds"] = 0.05
    pool = make_pool(cfg, store, runner, clock=lambda: now[0])
    adapter = OpenCodeWorkerAdapter({"state_dir": str(pool.state_dir), "max_workers": 8},
                                    clock=lambda: now[0])
    pool.enqueue({"id": "slow", "prompt": "long job"})
    worker = threading.Thread(target=lambda: pool.run_once(desired=1))
    worker.start()
    try:
        assert started.wait(timeout=5), "job never started"
        initial = json.loads((pool.state_dir / STATE_FILE).read_text())
        assert initial["running"] == 1 and initial["updated"] == 1000.0
        for step in range(2):
            # advance well past the adapter's 180 s staleness window each time
            now[0] += 200.0
            want = now[0]
            deadline = time.monotonic() + 5
            state = {}
            while time.monotonic() < deadline:
                state = json.loads((pool.state_dir / STATE_FILE).read_text())
                if state.get("updated") == want:
                    break
                time.sleep(0.01)
            assert state.get("updated") == want, f"snapshot not refreshed at step {step}"
            assert state["running"] == 1
            assert adapter.current_workers() == 1, f"workers vanished at step {step}"
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    final = json.loads((pool.state_dir / STATE_FILE).read_text())
    assert final["running"] == 0 and final["jobs"] == {"done": 1, "failed": 0}


def test_autoscaler_plugin_resolves_opencode_adapter(tmp_path, cfg):
    cfg["autoscaler"]["adapter"] = {"type": "plugin",
                                    "plugin": "megacook.opencode_workers:OpenCodeWorkerAdapter"}
    cfg["autoscaler"]["state_dir"] = str(tmp_path / "adapter-state")
    adapter = make_adapter(cfg)
    assert isinstance(adapter, OpenCodeWorkerAdapter)
    path = tmp_path / "adapter-state" / "opencode_queue.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text('{"prompt":"x"}\n{"prompt":"y"}\n')
    assert adapter.queue_depth() == 2
    adapter.set_workers(3)
    assert json.loads((path.parent / DESIRED_FILE).read_text())["desired"] == 3


def test_config_defaults_and_metered_model_refusal():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        cfg = validate(tomllib.load(fh))
    ow = cfg["opencode_workers"]
    assert ow["bin"] == "opencode" and ow["models"] == [] and ow["max_concurrency"] == 8
    assert ow["state_refresh_seconds"] == 5
    with DEFAULT_TEMPLATE.open("rb") as fh:
        bad = tomllib.load(fh)
    bad["opencode_workers"] = {"models": ["opencode-go/beam-contributor"]}
    with pytest.raises(ConfigError, match="Zen free model id"):
        validate(bad)
    with DEFAULT_TEMPLATE.open("rb") as fh:
        good = tomllib.load(fh)
    good["opencode_workers"] = {"models": ["opencode/big-pickle", "opencode/deepseek-v4.1-flash-free"]}
    assert validate(good)["opencode_workers"]["models"] == [
        "opencode/big-pickle", "opencode/deepseek-v4.1-flash-free"]


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_cli_opencode_models_and_run(monkeypatch, capsys, cfg, store, tmp_path):
    import megacook.store as store_mod
    cfg["opencode_workers"]["bin"] = fake_bin(tmp_path, MODELS_OUT + "\n" + EVENTS_OUT)
    monkeypatch.setattr(cli, "load", lambda path: cfg)
    monkeypatch.setattr(store_mod, "Store", lambda c: store)
    assert cli.main(["--config", "/nonexistent", "opencode", "models"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["opencode/deepseek-v4.1-flash-free", "opencode/big-pickle",
                     "opencode/iceman-free"]
    assert cli.main(["--config", "/nonexistent", "opencode", "run", "hello"]) == 0
    assert "ZEN_OK" in capsys.readouterr().out
    assert cli.main(["--config", "/nonexistent", "opencode", "run", "hello", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["success"] is True and record["attempts"][0]["tokens"]["total"] == 30
    assert store.usage_summary()["requests"] == 2
    assert cli.main(["--config", "/nonexistent", "opencode", "submit", "queued job"]) == 0
    job_id = capsys.readouterr().out.strip()
    assert job_id
    assert cli.main(["--config", "/nonexistent", "opencode", "status"]) == 0
    assert "queue_depth" in capsys.readouterr().out


# ----------------------------------------------------------------- sandbox

@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_sandbox_argv_masks_home_and_forward_only_explicit_env(tmp_path):
    from megacook.opencode_workers import sandbox_argv

    home = tmp_path / "home"
    (home / ".local" / "share" / "opencode").mkdir(parents=True)
    auth = home / ".local" / "share" / "opencode" / "auth.json"
    auth.write_text("{}")
    work = tmp_path / "work"
    work.mkdir()
    b = fake_bin(tmp_path, "echo hi")
    argv = sandbox_argv(b, [b, "run", "--format", "json", "--model", "opencode/big-pickle", "p"],
                        work, home=home, env={"KEEP_ME": "1", "HOME": "/should/be/ignored"})
    assert argv[0] == "bwrap"
    assert "--clearenv" in argv and "--unshare-pid" in argv and "--unshare-ipc" in argv
    assert "--die-with-parent" in argv
    # HOME is masked by a tmpfs; the binary and auth.json are rebound after it
    i = argv.index("--tmpfs")
    assert argv[i + 1] == str(home.resolve())
    assert argv.count("--ro-bind") >= 2
    assert f"{auth}" in argv
    # workdir bound read-write, never the host home
    assert ["--bind", str(work.resolve()), str(work.resolve())] == argv[argv.index("--bind"):argv.index("--bind") + 3]
    assert "--setenv" in argv and "KEEP_ME" in argv
    assert "HOME" not in argv[argv.index("--setenv") + 1:argv.index("--setenv") + 4:2]
    # no host secret env is forwarded by default
    argv_default = sandbox_argv(b, [b, "run", "p"], work, home=home)
    assert "OPENCODE_GO_API_KEY" not in argv_default
    assert "MEGACOOK_DEV_CONFIG" not in argv_default
    assert argv_default.count("--setenv") == 4  # only PATH/HOME/TMPDIR/LANG


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_sandbox_argv_resolves_tilde_home_and_rejects_dangerous_workdirs(tmp_path, monkeypatch):
    from megacook.opencode_workers import sandbox_argv

    real_home = tmp_path / "realhome"
    (real_home / ".local" / "share" / "opencode").mkdir(parents=True)
    (real_home / ".local" / "share" / "opencode" / "auth.json").write_text("{}")
    monkeypatch.setenv("HOME", str(real_home))
    work = real_home / "job"
    work.mkdir()
    b = fake_bin(tmp_path, "echo hi")
    argv = sandbox_argv(b, [b, "run", "p"], work, home="~")
    assert "~" not in argv
    i = argv.index("--tmpfs")
    assert argv[i + 1] == str(real_home.resolve())
    link = tmp_path / "link-to-home"
    link.symlink_to(real_home)
    for bad in ("/", real_home, real_home.parent, link):
        with pytest.raises(OpenCodeWorkerError, match="workdir"):
            sandbox_argv(b, [b, "run", "p"], bad, home="~")


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_run_worker_env_none_does_not_forward_host_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("PROBE_HOST_SECRET", "probe-canary-59")
    monkeypatch.setenv("GH_TOKEN", "ghp_canary_59")
    monkeypatch.setenv("HERMES_API_KEY", "hermes-canary-59")
    home = tmp_path / "home"
    home.mkdir()
    body = (
        "printf '{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"GH=[%s] HS=[%s] HK=[%s]\"}}\\n' "
        "\"${GH_TOKEN:-}\" \"${PROBE_HOST_SECRET:-}\" \"${HERMES_API_KEY:-}\"\n"
    )
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work", opencode_bin=b,
                        home=home)
    assert result.success, result.error
    assert result.text.strip() == "GH=[] HS=[] HK=[]"


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_run_worker_rejects_home_root_and_ancestor_workdirs(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    marker = tmp_path / "ran"
    b = fake_bin(tmp_path, f"touch {marker}\n" + EVENTS_OUT)
    for bad in (home, "/", home.parent):
        marker.unlink(missing_ok=True)
        result = run_worker("opencode/big-pickle", "hello", bad, opencode_bin=b, home=home)
        assert result.success is False, bad
        assert "workdir" in (result.error or "")
        assert not marker.exists(), f"worker ran with forbidden workdir {bad}"


def test_pool_job_rejects_workdir_home_root_and_ancestor(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "secret.txt").write_text("CANARY-VALUE-59")
    monkeypatch.setenv("HOME", str(home))
    called: list[str] = []

    def runner(model, prompt, workdir, **kw):
        called.append(workdir)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.0, text="OK")

    cfg = {"server": {"state_dir": str(tmp_path / "state")},
           "opencode_workers": {"models": ["opencode/big-pickle"], "bin": "opencode"}}
    pool = WorkerPool(cfg, discover=lambda b: ["big-pickle"], runner=runner)
    for i, bad in enumerate((home, "/", home.parent)):
        record = pool.run_job({"id": f"bad-{i}", "prompt": "hi", "workdir": str(bad)})
        assert record["success"] is False, bad
        assert "invalid job workdir" in (record["error"] or "")
    assert called == [], "runner was invoked for a forbidden workdir"
    ok = pool.run_job({"id": "good", "prompt": "hi", "workdir": str(home / "job")})
    assert ok["success"] is True, ok
    assert [Path(p).resolve() for p in called] == [(home / "job").resolve()]


def test_run_worker_fails_closed_when_bwrap_is_missing(tmp_path, monkeypatch):
    import megacook.selfbuild.sandbox as sb
    marker = tmp_path / "ran-without-sandbox"
    b = fake_bin(tmp_path, f"touch {marker}\n" + EVENTS_OUT)
    monkeypatch.setattr(sb, "sandbox_available", lambda bwrap="bwrap": False)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work", opencode_bin=b,
                        home=tmp_path / "home")
    assert result.success is False and "bwrap" in (result.error or "")
    assert not marker.exists(), "worker ran unsandboxed instead of failing closed"


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_run_worker_sandbox_hides_host_home_secrets(tmp_path):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    (home / ".hermes" / ".env").write_text("SECRET=X\n")
    (home / ".config" / "megacook").mkdir(parents=True)
    (home / ".config" / "megacook" / "env").write_text("KEY=Y\n")
    body = (
        "if [ -r \"$HOME/.hermes/.env\" ] || [ -r \"$HOME/.config/megacook/env\" ]; "
        "then R=HOME_READABLE; else R=HOME_BLOCKED; fi; "
        "if [ -n \"${MEGACOOK_TEST_SECRET:-}\" ]; then E=ENV_LEAKED; else E=ENV_CLEAR; fi; "
        "printf '{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"%s %s\"}}\\n' \"$R\" \"$E\"\n"
    )
    b = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work", opencode_bin=b,
                        home=home, env={"MEGACOOK_TEST_SECRET": "leak"})
    assert result.success, result.error
    assert result.text.strip() == "HOME_BLOCKED ENV_CLEAR"
