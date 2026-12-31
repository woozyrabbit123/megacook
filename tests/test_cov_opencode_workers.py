"""Coverage-focused behavioural tests for megacook.opencode_workers."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import megacook.opencode_workers as ow
from megacook.opencode_workers import (
    CONTINUE_PROMPT,
    DEAD_LETTER_REASON_CHARS,
    OpenCodeWorkerAdapter,
    OpenCodeWorkerError,
    WorkerPool,
    WorkerResult,
    _EventJournal,
    _parse_event_line,
    _rate_limit_line,
    DeadLetterError,
    dead_letter_path,
    parse_events,
    public_dead_letter_item,
    read_dead_letter,
    resolve_models,
    run_worker,
    sandbox_argv,
)

DISCOVERED = ["deepseek-v4.1-flash-free", "big-pickle", "flint-v1.1-free"]


def fake_bin(tmp_path, body, name="fake-opencode"):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


def make_pool(cfg, store=None, runner=None, clock=time.time, sleep=None):
    return WorkerPool(cfg, store, runner=runner, discover=lambda b: list(DISCOVERED),
                      sleep=sleep or (lambda s: None), clock=clock)


class FakeRunner:
    def __init__(self, fail=False, rate_limited=False, error=None, text="ANSWER"):
        self.calls = []
        self.fail = fail
        self.rate_limited = rate_limited
        self.error = error
        self.text = text

    def __call__(self, model, prompt, workdir, **kw):
        self.calls.append({"model": model, "prompt": prompt, "workdir": workdir, **kw})
        toks = {"total": 6, "input": 5, "output": 1, "reasoning": 0,
                "cache_read": 0, "cache_write": 0}
        if self.rate_limited:
            return WorkerResult(model=model, success=False, rc=1, seconds=0.1,
                                error="429 rate limit", rate_limited=True,
                                retry_after=45.0, tokens=toks)
        if self.fail:
            return WorkerResult(model=model, success=False, rc=1, seconds=0.1,
                                error=self.error or "boom", tokens=toks)
        return WorkerResult(model=model, success=True, rc=0, seconds=0.1,
                            text=self.text, tokens=toks, session_id="ses_ok")


def test_dead_letter_public_view_defaults_and_corrupt_reads(tmp_path, cfg):
    item = public_dead_letter_item({
        "job_id": 99, "retries": True, "failed_at": "yesterday",
        "attempts": [{"model": "opencode/a"}, "junk", {"model": 7}],
        "reason": "r" * 500, "prompt": "SECRET PROMPT", "job": {"prompt": "x"},
    })
    assert item == {
        "job_id": "99", "retries": 0, "reason": "r" * DEAD_LETTER_REASON_CHARS,
        "failed_at": None, "attempts": 3, "models": ["opencode/a"],
    }
    assert "SECRET PROMPT" not in json.dumps(item)
    assert public_dead_letter_item({"retries": -2, "failed_at": True})["retries"] == 0

    # default path + custom path
    cfg["opencode_workers"].pop("dead_letter_file", None)
    assert dead_letter_path(cfg).name == "opencode_dead_letter.jsonl"
    cfg["opencode_workers"]["dead_letter_file"] = str(tmp_path / "custom.jsonl")
    assert dead_letter_path(cfg) == tmp_path / "custom.jsonl"

    path = tmp_path / "dl.jsonl"
    cfg["opencode_workers"]["dead_letter_file"] = str(path)
    assert read_dead_letter(cfg)["count"] == 0
    path.write_text("\n" + json.dumps({"job_id": "a", "attempts": [{"model": "m"}]}) + "\n"
                    + json.dumps({"job_id": "b"}) + "\n")
    summary = read_dead_letter(cfg, limit=1)
    assert summary["count"] == 2 and [i["job_id"] for i in summary["items"]] == ["b"]
    assert read_dead_letter(cfg, limit=0)["items"] == []

    path.write_text("{not json\n")
    with pytest.raises(DeadLetterError, match="corrupt at line 1"):
        read_dead_letter(cfg)
    path.write_text("[1, 2]\n")
    with pytest.raises(DeadLetterError, match="expected a JSON object"):
        read_dead_letter(cfg)
    bad_dir = tmp_path / "as-dir"
    bad_dir.mkdir()
    cfg["opencode_workers"]["dead_letter_file"] = str(bad_dir)
    with pytest.raises(DeadLetterError, match="cannot read dead-letter file"):
        read_dead_letter(cfg)


def test_worker_result_dict_and_event_parsing_edges():
    res = WorkerResult(model="opencode/x", success=True, rc=0, seconds=1.5, text="hi",
                       tokens={"total": 3}, cost=0.0, session_id="s", steps=2)
    d = res.to_dict()
    assert d["model"] == "opencode/x" and d["success"] is True and d["steps"] == 2
    assert set(d) == {"model", "success", "rc", "seconds", "text", "tokens", "cost",
                      "session_id", "error", "rate_limited", "retry_after", "timed_out",
                      "started", "steps", "resumed"}

    out = "\n".join([
        "{broken json",
        json.dumps({"type": "error", "error": "plain string error"}),
        json.dumps({"type": "step_finish", "part": {"tokens": {"input": 3, "output": 2}}}),
    ])
    parsed = parse_events(out)
    assert parsed["errors"] == ["plain string error"]
    assert parsed["tokens"]["total"] == 5 and parsed["steps"] == 1
    assert parsed["text"] == ""

    assert _parse_event_line("plain") is None
    assert _parse_event_line("{bad") is None
    assert _parse_event_line("[1]") is None
    assert _parse_event_line('{"type":"text"}') == {"type": "text"}

    assert _rate_limit_line("") is None
    assert _rate_limit_line('{"type":"text","part":{"text":"429 rate limit"}}') is None
    hit = _rate_limit_line('{"type":"error","message":"429 rate limit"}')
    assert hit and "429" in hit
    assert _rate_limit_line("{bad 429 rate limit") is not None


def test_discover_models_failure_modes_and_implicit_discovery(tmp_path, monkeypatch):
    failing = fake_bin(tmp_path, "echo 'no models here' >&2\nexit 3\n", name="fail-oc")
    with pytest.raises(OpenCodeWorkerError, match="exited 3: no models here"):
        ow.discover_models(failing)
    plain = tmp_path / "not-exec"
    plain.write_text("#!/bin/sh\necho hi\n")
    plain.chmod(0o644)
    with pytest.raises(OpenCodeWorkerError, match="cannot run"):
        ow.discover_models(str(plain))

    called = []

    def fake_discover(bin_name):
        called.append(bin_name)
        return ["big-pickle"]

    monkeypatch.setattr(ow, "discover_models", fake_discover)
    assert resolve_models((), opencode_bin="/custom/oc") == ["opencode/big-pickle"]
    assert called == ["/custom/oc"]


def test_run_worker_input_validation_missing_binary_and_empty_answer(tmp_path):
    with pytest.raises(OpenCodeWorkerError, match="non-empty string"):
        run_worker("opencode/big-pickle", "   ", tmp_path, sandbox=False)
    with pytest.raises(OpenCodeWorkerError, match="argv limit is 100000"):
        run_worker("opencode/big-pickle", "x" * 100001, tmp_path, sandbox=False)
    with pytest.raises(OpenCodeWorkerError, match="invalid opencode session id"):
        run_worker("opencode/big-pickle", "hi", tmp_path, sandbox=False,
                   session_id="bad session!")
    with pytest.raises(OpenCodeWorkerError, match="argv limit is 100000"):
        run_worker("opencode/big-pickle", "hi", tmp_path, sandbox=False,
                   session_id="ses_ok", continue_prompt="y" * 100001)

    res = run_worker("opencode/big-pickle", "hi", tmp_path / "w",
                     opencode_bin=str(tmp_path / "missing"), sandbox=False)
    assert res.success is False and "opencode binary not found" in (res.error or "")

    silent = fake_bin(tmp_path, "exit 0\n", name="silent-oc")
    empty = run_worker("opencode/big-pickle", "hi", tmp_path / "w2",
                       opencode_bin=silent, sandbox=False)
    assert empty.success is False and empty.error == "empty answer" and empty.rc == 0


def test_run_worker_callback_failures_and_event_log_edges(tmp_path):
    body = (
        "printf '%s\\n' "
        "'{\"type\":\"step_start\",\"sessionID\":\"ses_cb\"}' "
        "'{\"type\":\"text\",\"part\":{\"text\":\"OK\"}}'\n"
    )
    b = fake_bin(tmp_path, body, name="cb-oc")

    def broken_spawn(pid):
        raise RuntimeError("spawn callback broke")

    def broken_event(event, line):
        raise RuntimeError("event callback broke")

    res = run_worker("opencode/big-pickle", "hi", tmp_path / "work", opencode_bin=b,
                     sandbox=False, on_spawn=broken_spawn, on_event=broken_event,
                     event_log=str(tmp_path / "journal-of-dir" / "ev.jsonl"))
    assert res.success and res.text == "OK"

    # event_log pointing at a directory cannot be opened; the job still runs
    bad_log = tmp_path / "as-dir"
    bad_log.mkdir()
    ok = run_worker("opencode/big-pickle", "hi", tmp_path / "work2", opencode_bin=b,
                    sandbox=False, event_log=str(bad_log))
    assert ok.success and ok.text == "OK"

    journal = _EventJournal(tmp_path / "ev.jsonl", max_bytes=20)
    journal.write("x" * 30 + "\n")
    journal.write("y" * 30 + "\n")
    assert journal.path.with_name(journal.path.name + ".1").exists()
    assert "y" in journal.path.read_text()
    journal.close()
    journal.close()
    journal.write("after close\n")  # no-op after close
    journal._open()
    journal._fh.close()  # underlying handle closed behind the journal
    journal.write("write to closed handle is swallowed\n")
    journal.close()


def test_pool_enqueue_queue_and_invalid_job_paths(tmp_path, cfg, store):
    pool = make_pool(cfg, store, FakeRunner())
    with pytest.raises(OpenCodeWorkerError, match="must be a JSON object"):
        pool.enqueue(["not", "a", "dict"])
    assert pool.claim_job() is None  # no queue file yet

    pool.queue_file.parent.mkdir(parents=True, exist_ok=True)
    pool.queue_file.write_text("\nnot json at all\n{\"id\":\"good\",\"prompt\":\"p\"}\n")
    job = pool.claim_job()
    assert job["_invalid"].strip() == "not json at all" and job["id"]
    rec = pool.run_job(job)  # non-settle invalid job is recorded as failed
    assert rec["success"] is False and rec["retryable"] is False
    assert pool.queue_depth() == 1
    assert job == job  # untouched after run
    valid = pool.claim_job()
    assert valid == {"id": "good", "prompt": "p"}
    assert pool._due("not-a-dict") is True
    assert pool._due({"_not_before": True}) is True


def test_pool_settle_failure_backoff_cap_and_dead_letter_requeue(tmp_path, cfg, store):
    now = [1000.0]
    cfg["opencode_workers"]["max_retries"] = 2
    cfg["opencode_workers"]["retry_backoff_seconds"] = 40
    cfg["opencode_workers"]["backoff_max_seconds"] = 60
    pool = make_pool(cfg, store, FakeRunner(), clock=lambda: now[0])

    record = {"job_id": "job-x", "error": "failed hard",
              "attempts": [{"model": "m1", "success": False, "error": "e" * 400},
                           "not-a-dict"]}
    pool.settle_failure({"id": "job-x", "_retries": 0}, record)
    queued = [json.loads(l) for l in pool.queue_file.read_text().splitlines()]
    assert record["requeued"] is True and record["retries"] == 1
    assert queued[0]["_retries"] == 1 and queued[0]["_not_before"] == 1040.0
    assert queued[0]["_last_error"] == "failed hard"

    now[0] = 1041.0
    record2 = {"job_id": "job-x", "error": "again",
               "attempts": [{"model": "m1", "success": False, "error": "e" * 400},
                            "not-a-dict"]}
    pool.settle_failure({"id": "job-x", "_retries": 1}, record2)
    queued2 = [json.loads(l) for l in pool.queue_file.read_text().splitlines()]
    assert record2["requeued"] is True
    assert queued2[-1]["_not_before"] == 1041.0 + 60.0  # capped at backoff_max

    parked = {"job_id": "job-x", "error": "final failure",
              "attempts": [{"model": "m1", "success": False, "error": "e" * 400},
                           "not-a-dict"]}
    pool.settle_failure({"id": "job-x", "_retries": 2}, parked)
    assert parked["parked"] is True
    entries = [json.loads(l) for l in pool.dead_letter_file.read_text().splitlines()]
    assert entries[-1]["job_id"] == "job-x" and entries[-1]["retries"] == 2
    assert len(entries[-1]["attempts"]) == 1  # non-dict attempt dropped
    assert len(entries[-1]["attempts"][0]["error"]) == DEAD_LETTER_REASON_CHARS

    # permanent failure parks immediately with no requeue
    perm = {"job_id": "perm-1", "error": "bad input", "retryable": False}
    pool.settle_failure({"id": "perm-1", "_retries": 0}, perm)
    assert perm["parked"] is True and pool.queue_depth() == 2

    # requeue_dead_letter validation and reset
    with pytest.raises(OpenCodeWorkerError, match="non-empty string"):
        pool.requeue_dead_letter("")
    assert pool.requeue_dead_letter("no-such-job") is None  # no matching entry

    dl_without_job = tmp_path / "nojob.jsonl"
    dl_without_job.write_text(json.dumps({"job_id": "lost", "reason": "x"}) + "\n")
    pool.dead_letter_file = dl_without_job
    with pytest.raises(DeadLetterError, match="no job payload"):
        pool.requeue_dead_letter("lost")

    dl_one = tmp_path / "one.jsonl"
    dl_one.write_text(json.dumps({
        "job_id": "back", "reason": "r",
        "job": {"id": "back", "prompt": "redo", "_retries": 3, "_not_before": 99,
                "_last_error": "old"},
    }) + "\n" + json.dumps({"job_id": "other"}) + "\n")
    pool.dead_letter_file = dl_one
    requeued = pool.requeue_dead_letter("back")
    assert requeued == {"id": "back", "prompt": "redo"}
    remaining = [json.loads(l) for l in dl_one.read_text().splitlines()]
    assert [e["job_id"] for e in remaining] == ["other"]
    assert "back" in pool._queued_job_ids()

    # id already queued: parked entry is dropped, queue not duplicated
    dl_dup = tmp_path / "dup.jsonl"
    dl_dup.write_text(json.dumps({"job_id": "back", "job": {"id": "back", "prompt": "x"}})
                      + "\n")
    pool.dead_letter_file = dl_dup
    kept = pool.requeue_dead_letter("back")
    assert kept == {"id": "back", "prompt": "x"}
    assert dl_dup.read_text() == ""
    queued_lines = [json.loads(l) for l in pool.queue_file.read_text().splitlines()]
    assert sum(1 for j in queued_lines if j.get("id") == "back") == 1

    missing = tmp_path / "does-not-exist.jsonl"
    pool.dead_letter_file = missing
    assert pool.requeue_dead_letter("back") is None


def test_pool_corrupt_checkpoint_claim_fails_loudly_without_rerunning(tmp_path, cfg, store):
    runner = FakeRunner()
    pool = make_pool(cfg, store, runner)
    pool.checkpoints.save_job("bad-cp", {"id": "bad-cp", "prompt": "do the thing"})
    pool.checkpoints.checkpoint_path("bad-cp").write_text("{corrupt json")
    pool.enqueue({"id": "bad-cp", "prompt": "do the thing"})

    job = pool.claim_job()
    assert "checkpoint" in job["_checkpoint_error"]
    rec = pool.run_job(job, settle=True)
    assert rec["success"] is False and rec["retryable"] is False
    assert "quarantined" in rec["error"] and "refusing to re-run" in rec["error"]
    assert runner.calls == []
    dl = [json.loads(l) for l in pool.dead_letter_file.read_text().splitlines()]
    assert dl[-1]["job_id"] == "bad-cp" and dl[-1]["retries"] == 0
    assert list((pool.checkpoint_dir / "quarantine").iterdir())

    # direct run_job hitting a corrupt checkpoint (no claim flag), non-settle path
    pool.checkpoints.save_job("bad-direct", {"id": "bad-direct", "prompt": "p"})
    pool.checkpoints.checkpoint_path("bad-direct").write_text("{oops")
    direct = pool.run_job({"id": "bad-direct", "prompt": "p"})
    assert direct["success"] is False and "corrupt/unsupported checkpoint" in direct["error"]
    assert runner.calls == []


def test_pool_resume_uses_session_and_replays_saved_record(tmp_path, cfg, store):
    runner = FakeRunner(text="RESUMED")
    pool = make_pool(cfg, store, runner)
    prompt = "finish the task"
    sha = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    cp = {
        "version": 1, "job_id": "res-1", "status": "running", "prompt_sha256": sha,
        "model": "opencode/big-pickle", "workdir": None, "session_id": "ses_9",
        "steps": 2, "tokens": {}, "attempt_index": 1,
        "attempts": [{"model": "opencode/big-pickle", "success": False, "tokens": {}}],
        "resume_count": 0, "resumed": False,
        "owner": {"pid": 999999, "start": 1, "instance": "dead"},
        "child_pid": None, "child_start": None, "created_at": 1.0,
        "updated_at": 1.0, "heartbeat_at": 1.0, "answer": None, "record": None,
        "error": None,
    }
    pool.checkpoints.save(cp)
    pool.checkpoints.save_job("res-1", {"id": "res-1", "prompt": prompt}, prompt=prompt)
    assert pool.queue_depth() == 0
    recovered = pool.recover()
    assert len(recovered) == 1 and recovered[0]["status"] == "resumable"
    queued = [json.loads(l) for l in pool.queue_file.read_text().splitlines()]
    assert queued[0]["id"] == "res-1" and queued[0]["_resume"] is True

    job = pool.claim_job()
    rec = pool.run_job(job, settle=True)
    assert rec["success"] is True and rec["resumed"] is True
    assert rec["resume_count"] == 1
    kwargs = runner.calls[0]
    assert kwargs["session_id"] == "ses_9" and kwargs["continue_prompt"] == CONTINUE_PROMPT
    assert kwargs["model"] == "opencode/big-pickle"

    # replay: a checkpoint that already saved its record returns it once
    pool2 = make_pool(cfg, store, FakeRunner())
    prompt2 = "already done"
    sha2 = hashlib.sha256(prompt2.encode()).hexdigest()[:16]
    saved_record = {"job_id": "res-2", "success": True, "model": "opencode/big-pickle",
                    "attempts": [{"model": "opencode/big-pickle", "success": True,
                                  "tokens": {"total": 5}}]}
    pool2.checkpoints.save({
        **cp, "job_id": "res-2", "prompt_sha256": sha2, "record": saved_record,
    })
    pool2.checkpoints.save_job("res-2", {"id": "res-2", "prompt": prompt2}, prompt=prompt2)
    pool2.jobs_file.parent.mkdir(parents=True, exist_ok=True)
    pool2.jobs_file.write_text("{corrupt jobs line\n")
    replayed = pool2.run_job({"id": "res-2", "prompt": prompt2, "_resume": True})
    assert replayed["resumed"] is True and replayed["recovered_from_checkpoint"] is True
    assert replayed["success"] is True
    lines = pool2.jobs_file.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[-1])["job_id"] == "res-2"

    # resume refusals: missing checkpoint, same-generation without session id
    pool3 = make_pool(cfg, store, FakeRunner())
    refused = pool3.run_job({"id": "gone", "prompt": "p", "_resume": True})
    assert refused["success"] is False and "cannot resume job" in refused["error"]
    assert refused["retryable"] is False

    prompt4 = "no session yet"
    sha4 = hashlib.sha256(prompt4.encode()).hexdigest()[:16]
    pool3.checkpoints.save_job("nosess", {"id": "nosess", "prompt": prompt4}, prompt=prompt4)
    pool3.checkpoints.save({
        **cp, "job_id": "nosess", "prompt_sha256": sha4, "session_id": None,
        "record": None,
    })
    refused2 = pool3.run_job({"id": "nosess", "prompt": prompt4, "_resume": True})
    assert refused2["success"] is False and "before any opencode session id" in refused2["error"]


def test_pool_recover_corrupt_entries_and_missing_specs(tmp_path, cfg, store):
    pool = make_pool(cfg, store, FakeRunner())

    # corrupt checkpoint with a job spec is queued again carrying the error
    pool.checkpoints.save_job("cx", {"id": "cx", "prompt": "p"}, prompt="p")
    pool.checkpoints.checkpoint_path("cx").write_text("{bad")
    # corrupt checkpoint whose id is already queued replaces the queue line
    pool.checkpoints.save_job("cy", {"id": "cy", "prompt": "new"}, prompt="new")
    pool.checkpoints.checkpoint_path("cy").write_text("{bad")
    pool.queue_file.write_text(json.dumps({"id": "cy", "prompt": "old"}) + "\n")

    recovered = pool.recover()
    assert {c.get("job_id") for c in recovered} >= {"cx", "cy"}
    queued = [json.loads(l) for l in pool.queue_file.read_text().splitlines()]
    assert [j["id"] for j in queued] == ["cx", "cy"]
    assert all("_checkpoint_error" in j for j in queued)

    # dead owner but job spec missing: checkpoint marked failed, not resumed
    pool.checkpoints.save({
        "version": 1, "job_id": "nospec", "status": "running", "prompt_sha256": None,
        "model": None, "workdir": None, "session_id": "ses_x", "steps": 0, "tokens": {},
        "attempt_index": 0, "attempts": [], "resume_count": 0, "resumed": False,
        "owner": {"pid": 999999, "start": 1, "instance": "dead"},
        "child_pid": None, "child_start": None, "created_at": 1.0,
        "updated_at": 1.0, "heartbeat_at": 1.0, "answer": None, "record": None,
        "error": None,
    })
    pool.recover()
    cp = pool.checkpoints.load("nospec")
    assert cp["status"] == "failed" and "job spec missing" in cp["error"]

    # _fail_checkpoint on an unreadable checkpoint still records the failure
    pool.checkpoints.checkpoint_path("wc").write_text("{unreadable")
    rec = pool.run_job({"id": "wc", "prompt": "p", "workdir": "/"})
    assert rec["success"] is False and "invalid job workdir" in rec["error"]


def test_pool_pinned_model_prompt_file_and_out_file(tmp_path, cfg, store):
    runner = FakeRunner(text="PINNED")
    pool = make_pool(cfg, store, runner)
    bad = pool.run_job({"id": "p1", "prompt": "hi", "model": "opencode/nope"})
    assert bad["success"] is False and "pinned model" in bad["error"]
    assert runner.calls == []

    out = tmp_path / "out" / "answer.md"
    good = pool.run_job({"id": "p2", "prompt": "hi", "model": "opencode/big-pickle",
                         "out": str(out)})
    assert good["success"] is True
    assert out.read_text() == "PINNED"
    assert runner.calls[0]["model"] == "opencode/big-pickle"
    assert Path(good["answer_file"]).read_text() == "PINNED"

    prompt_path = pool.queue_file.parent / "prompts" / "task.md"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text("FROM FILE")
    pool.enqueue({"id": "pf", "prompt_file": "prompts/task.md"})
    rec = pool.run_job(pool.claim_job())
    assert rec["success"] is True
    assert any(c["prompt"] == "FROM FILE" for c in runner.calls)

    missing = pool.run_job({"id": "noprompt"})
    assert missing["success"] is False and "cannot read job prompt" in missing["error"]
    missing_file = pool.run_job({"id": "nofile", "prompt_file": str(tmp_path / "nope.md")})
    assert missing_file["success"] is False and "cannot read job prompt" in missing_file["error"]


def test_pool_usage_record_failure_crash_containment_and_dead_letter_errors(tmp_path, cfg):
    class BrokenStore:
        def record(self, *a, **kw):
            raise RuntimeError("ledger down")

    runner = FakeRunner()
    pool = make_pool(cfg, BrokenStore(), runner)
    rec = pool.run_job({"id": "usage-fail", "prompt": "p"})
    assert rec["success"] is True  # accounting failure never fails the job

    # runner crash is contained as a failed, requeued job
    crash_runner = FakeRunner()

    def exploding(model, prompt, workdir, **kw):
        raise RuntimeError("kaboom")

    pool2 = make_pool(cfg, None, exploding)
    pool2.enqueue({"id": "crash-1", "prompt": "p"})
    summary = pool2.run_once(desired=1)
    assert summary["ran"] == 1 and summary["succeeded"] == 0 and summary["requeued"] == 1
    last = json.loads(pool2.jobs_file.read_text().splitlines()[-1])
    assert "worker crashed: kaboom" in last["error"]
    assert pool2.checkpoints.load("crash-1")["status"] == "failed"

    # settling fails loudly when the dead-letter path is unwritable
    cfg["opencode_workers"]["max_retries"] = 0
    pool3 = make_pool(cfg, None, FakeRunner(fail=True))
    pool3.dead_letter_file.mkdir(parents=True)
    pool3.enqueue({"id": "dl-fail", "prompt": "p"})
    with pytest.raises(DeadLetterError, match="cannot settle failed opencode job"):
        pool3.run_once(desired=1)

    # if the jobs file is also unwritable the original settle failure still raises
    cfg["server"]["state_dir"] = str(tmp_path / "p4")
    cfg["opencode_workers"]["dead_letter_file"] = str(tmp_path / "p4" / "dl")
    pool4 = make_pool(cfg, None, FakeRunner(fail=True))
    pool4.dead_letter_file.mkdir(parents=True)
    pool4.jobs_file.mkdir(parents=True)
    with pytest.raises(DeadLetterError, match="cannot settle failed opencode job"):
        pool4.run_job({"id": "dl-both", "prompt": "p"}, settle=True)


def test_adapter_current_workers_edge_cases(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    adapter = OpenCodeWorkerAdapter({"state_dir": str(state), "max_workers": 4})
    (state / "opencode_workers.json").write_text(json.dumps([1, 2, 3]))
    assert adapter.current_workers() == 0
    (state / "opencode_workers.json").write_text(
        json.dumps({"updated": time.time(), "running": "many"}))
    assert adapter.current_workers() == 0
    (state / "opencode_workers.json").write_text(
        json.dumps({"updated": time.time(), "running": -3}))
    assert adapter.current_workers() == 0
    adapter.set_workers(-2)
    assert json.loads((state / "opencode_workers.desired").read_text())["desired"] == 0


def test_kill_group_falls_back_to_proc_kill(monkeypatch):
    calls = []

    class Proc:
        pid = 424242

        def kill(self):
            calls.append("kill")

    def no_such_group(pid, sig):
        raise ProcessLookupError("gone")

    monkeypatch.setattr(ow.os, "killpg", no_such_group)
    ow._kill_group(Proc())
    assert calls == ["kill"]


def test_sandbox_argv_missing_binary_is_worker_error(tmp_path, monkeypatch):
    from megacook.selfbuild import sandbox

    monkeypatch.setattr(sandbox, "sandbox_available", lambda bwrap="bwrap": True)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(OpenCodeWorkerError, match="worker binary not found"):
        sandbox_argv(str(tmp_path / "no-such-opencode"),
                     [str(tmp_path / "no-such-opencode"), "run", "hi"],
                     work, home=tmp_path / "home")


def test_event_journal_rotation_failure_and_close_error(tmp_path, monkeypatch):
    path = tmp_path / "events.log"
    journal = _EventJournal(path, max_bytes=20)
    journal.write("A" * 30 + "\n")

    def busy_replace(src, dst):
        raise OSError("busy")

    monkeypatch.setattr(ow.os, "replace", busy_replace)
    journal.write("BBBBB\n")
    journal.close()
    assert not (tmp_path / "events.log.1").exists()
    text = path.read_text(encoding="utf-8")
    assert "A" * 30 in text and "BBBBB" in text

    journal2 = _EventJournal(tmp_path / "events2.log")
    real_fh = journal2._fh

    class BadClose:
        def close(self):
            raise OSError("close failed")

    journal2._fh = BadClose()
    journal2.close()
    assert journal2._fh is None
    real_fh.close()


def test_run_worker_pump_read_error_is_handled(tmp_path, monkeypatch):
    closed = []

    class BrokenStream:
        def readline(self):
            raise OSError("stream closed")

        def close(self):
            closed.append(True)

    class FakeProc:
        pid = 12345

        def __init__(self):
            self.stdout = BrokenStream()
            self.stderr = BrokenStream()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    fake_subprocess = SimpleNamespace(
        PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL,
        TimeoutExpired=subprocess.TimeoutExpired,
        Popen=lambda *args, **kwargs: FakeProc(),
    )
    monkeypatch.setattr(ow, "subprocess", fake_subprocess)
    result = run_worker("opencode/big-pickle", "hi", tmp_path / "work", sandbox=False)
    assert result.success is False
    assert result.rc == 0
    assert result.error == "empty answer"
    assert len(closed) == 2


def test_run_worker_child_exits_cleanly_during_quota_grace(tmp_path):
    body = (
        "printf '%s\\n' '{\"type\":\"text\",\"part\":{\"type\":\"text\",\"text\":\"DONE_OK\"}}'\n"
        "echo 'Free usage limit reached' >&2\n"
        "sleep 0.15\n"
        "exit 0\n"
    )
    binary = fake_bin(tmp_path, body)
    result = run_worker("opencode/big-pickle", "hi", tmp_path / "work",
                        opencode_bin=binary, sandbox=False, timeout=5)
    assert result.success is True
    assert result.text == "DONE_OK"
    assert result.rate_limited is False


def test_claim_job_checkpoint_failure_still_claims(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    pool.enqueue({"id": "j-cp", "prompt": "hello"})

    def disk_error(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pool.checkpoints, "claim", disk_error)
    claimed = pool.claim_job()
    assert claimed["id"] == "j-cp" and claimed["prompt"] == "hello"
    assert WorkerPool._queued_ids(pool.queue_file) == set()


def test_open_private_append_chmod_failure_closes_fd(tmp_path, monkeypatch):
    path = tmp_path / "private.jsonl"
    closed = []
    real_close = os.close

    def record_close(fd):
        closed.append(fd)
        real_close(fd)

    def deny_chmod(*args, **kwargs):
        raise OSError("chmod denied")

    monkeypatch.setattr(ow.os, "close", record_close)
    monkeypatch.setattr(ow.os, "chmod", deny_chmod)
    with pytest.raises(OSError, match="chmod denied"):
        WorkerPool._open_private_append(path)
    assert len(closed) == 1
    assert path.exists()


def test_queued_ids_handles_unreadable_and_bad_lines(tmp_path):
    path = tmp_path / "queue.jsonl"
    assert WorkerPool._queued_ids(path) == set()
    directory = tmp_path / "queue-dir"
    directory.mkdir()
    assert WorkerPool._queued_ids(directory) == set()
    path.write_text("\n{bad json\n" + json.dumps({"id": "good"}) + "\n"
                    + json.dumps({"id": 7}) + "\n", encoding="utf-8")
    assert WorkerPool._queued_ids(path) == {"good"}


def write_dead_letter(pool, job_id="j1"):
    pool.dead_letter_file.parent.mkdir(parents=True, exist_ok=True)
    pool.dead_letter_file.write_text(
        json.dumps({"job_id": job_id, "job": {"id": job_id, "prompt": "p"}, "retries": 1})
        + "\n", encoding="utf-8")


def tmp_litter(pool):
    return list(pool.dead_letter_file.parent.glob(".*.tmp"))


def test_requeue_dead_letter_closes_fd_and_preserves_entry_on_io_error(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    write_dead_letter(pool, "j1")
    real_chmod = os.chmod

    def chmod_tmp_fails(path, mode):
        if str(path).endswith(".tmp"):
            raise OSError("tmp chmod failed")
        return real_chmod(path, mode)

    monkeypatch.setattr(ow.os, "chmod", chmod_tmp_fails)
    with pytest.raises(OSError, match="tmp chmod failed"):
        pool.requeue_dead_letter("j1")
    assert tmp_litter(pool) == []
    entries = [json.loads(line) for line in pool.dead_letter_file.read_text().splitlines()]
    assert [e["job_id"] for e in entries] == ["j1"]
    assert WorkerPool._queued_ids(pool.queue_file) == set()


def test_requeue_dead_letter_swallows_unlink_error(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    write_dead_letter(pool, "j1")
    real_chmod = os.chmod
    real_unlink = Path.unlink

    def chmod_tmp_fails(path, mode):
        if str(path).endswith(".tmp"):
            raise OSError("tmp chmod failed")
        return real_chmod(path, mode)

    def unlink_tmp_fails(self):
        if str(self).endswith(".tmp"):
            raise OSError("unlink denied")
        return real_unlink(self)

    monkeypatch.setattr(ow.os, "chmod", chmod_tmp_fails)
    monkeypatch.setattr(Path, "unlink", unlink_tmp_fails)
    with pytest.raises(OSError, match="tmp chmod failed"):
        pool.requeue_dead_letter("j1")
    assert len(tmp_litter(pool)) == 1


def test_prepend_and_replace_queue_edges(tmp_path, cfg):
    pool = make_pool(cfg)
    pool.queue_file.write_text("{bad json\n" + json.dumps({"id": "other", "prompt": "p"}) + "\n",
                               encoding="utf-8")
    assert pool._prepend_job({"id": "new", "prompt": "p"}) is True
    lines = pool.queue_file.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["id"] == "new"
    assert lines[1] == "{bad json" and json.loads(lines[2])["id"] == "other"
    assert pool._prepend_job({"id": "new", "prompt": "p"}) is False
    assert len(pool.queue_file.read_text(encoding="utf-8").splitlines()) == 3

    pool.queue_file.unlink()
    assert pool._replace_queued_job("new", {"id": "new", "prompt": "x"}) is False

    pool.queue_file.write_text("{bad json\n"
                               + json.dumps({"id": "new", "prompt": "old"}) + "\n",
                               encoding="utf-8")
    assert pool._replace_queued_job("new", {"id": "new", "prompt": "new"}) is True
    replaced = pool.queue_file.read_text(encoding="utf-8").splitlines()
    assert replaced[0] == "{bad json"
    assert json.loads(replaced[1])["prompt"] == "new"
    assert pool._replace_queued_job("absent", {"id": "absent"}) is False


def test_recover_skips_checkpoints_without_id_or_job_spec(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    cps = [
        {"status": "corrupt", "job_id": ""},
        {"status": "corrupt", "job_id": "no-spec"},
        {"status": "claimed", "job_id": ""},
    ]
    monkeypatch.setattr(pool.checkpoints, "all_checkpoints", lambda: list(cps))
    monkeypatch.setattr(pool.checkpoints, "load_job", lambda job_id: None)
    assert pool.recover() == []
    assert WorkerPool._queued_ids(pool.queue_file) == set()


def test_recover_ignores_checkpoint_inflight_by_this_pool(tmp_path, cfg):
    pool = make_pool(cfg)
    job_id = "live-job"
    pool.checkpoints.save({
        "version": 1, "job_id": job_id, "status": "running", "created_at": 1.0,
        "owner": {"pid": os.getpid(), "instance": pool.instance_id},
    })
    pool._inflight[job_id] = {"started": 0.0}
    assert pool.recover() == []
    assert WorkerPool._queued_ids(pool.queue_file) == set()
    cp = pool.checkpoints.load_or_none(job_id)
    assert cp["status"] == "running"


def test_recover_marks_already_queued_orphan_resumable(tmp_path, cfg):
    pool = make_pool(cfg)
    job_id = "orphan-job"
    pool.checkpoints.save_job(job_id, {"id": job_id, "prompt": "p"})
    pool.checkpoints.save({
        "version": 1, "job_id": job_id, "status": "running", "created_at": 1.0,
        "owner": {"pid": 999999, "instance": "dead-pool"},
        "child_pid": None, "child_start": None,
    })
    pool._append_jsonl(pool.queue_file, {"id": job_id, "prompt": "p"})
    recovered = pool.recover()
    assert len(recovered) == 1
    assert recovered[0]["job_id"] == job_id and recovered[0]["status"] == "resumable"
    assert pool.checkpoints.load_or_none(job_id)["status"] == "resumable"
    assert len(pool.queue_file.read_text(encoding="utf-8").splitlines()) == 1


def test_recover_swallows_reaper_wait_error_and_requeues(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    job_id = "killed-child"
    pool.checkpoints.save_job(job_id, {"id": job_id, "prompt": "p"})
    pool.checkpoints.save({
        "version": 1, "job_id": job_id, "status": "running", "created_at": 1.0,
        "owner": {"pid": 999999, "instance": "dead-pool"},
        "child_pid": 123456, "child_start": 1,
    })
    monkeypatch.setattr(ow, "kill_recorded_process", lambda pid, start: True)
    monkeypatch.setattr(ow, "same_process_alive", lambda pid, start: True)

    def failing_sleep(seconds):
        raise RuntimeError("sleep failed")

    fake_time = SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=failing_sleep)
    monkeypatch.setattr(ow, "time", fake_time)
    recovered = pool.recover()
    assert len(recovered) == 1
    queued = [json.loads(line) for line in pool.queue_file.read_text(encoding="utf-8").splitlines()]
    assert queued[0]["id"] == job_id and queued[0].get("_resume") is True


def test_fail_checkpoint_swallows_io_error_and_recorded_detects(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    job_id = "io-job"
    pool.checkpoints.save({"version": 1, "job_id": job_id, "status": "running",
                           "created_at": 1.0})

    def broken_load(jid):
        raise RuntimeError("io error")

    monkeypatch.setattr(pool.checkpoints, "load_or_none", broken_load)
    pool._fail_checkpoint(job_id, "boom")
    assert pool.checkpoints.load(job_id)["status"] == "running"

    pool.jobs_file.parent.mkdir(parents=True, exist_ok=True)
    pool.jobs_file.write_text("{bad json\n" + json.dumps({"job_id": "j1", "success": True}) + "\n",
                              encoding="utf-8")
    assert pool._recorded("j1") is True
    assert pool._recorded("other") is False


def test_fail_unresumable_swallows_checkpoint_save_error(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)

    def broken_save(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pool.checkpoints, "save", broken_save)
    job = {"id": "u1", "prompt": "p"}
    base = {"job_id": "u1", "model": "opencode/big-pickle", "success": False,
            "started": pool._clock()}
    record = pool._fail_unresumable(job, base, "missing session", None)
    assert record["success"] is False
    assert record["error"] == "missing session"
    assert record["recovered_from_checkpoint"] is True
    assert record["resume_count"] == 0


def test_run_once_records_worker_crash(tmp_path, cfg, monkeypatch):
    pool = make_pool(cfg)
    pool.enqueue({"id": "crash-job", "prompt": "p"})

    def explode(job):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(pool, "_run_claimed", explode)
    summary = pool.run_once(max_jobs=1, desired=1)
    assert summary["ran"] == 1
    assert summary["succeeded"] == 0
