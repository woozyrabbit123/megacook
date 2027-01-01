"""Coverage tests for megacook.selfbuild.worker: run(), timeouts, errors, CommandWorker."""
import sys

import pytest

from megacook.selfbuild import worker as worker_mod
from megacook.selfbuild.worker import (
    MAX_PROMPT_CHARS, CommandWorker, OpencodeCodeWorker, WorkerError, WorkerResult,
    worker_from_command,
)

FAKE = '''#!/usr/bin/env python3
import sys, time
p = sys.argv[-1]
if p == "slow": time.sleep(10)
elif p == "rate":
    print('{"type":"step_finish","part":{"tokens":{"total":5,"input":2,"output":3},"cost":0.01}}')
    sys.stderr.write("429 Too Many Requests Retry-After: 30"); sys.exit(1)
elif p == "a":
    print('{"type":"text","part":{"text":"hello"}}')
    print('{"type":"step_finish","part":{"tokens":{"total":5,"input":2,"output":3},"cost":0.01}}')
elif p == "err":
    print('{"type":"error","error":{"message":"model boom"}}')
    print('{"type":"text","part":{"text":"partial"}}')
else:
    sys.stderr.write("boom"); sys.exit(3)
'''


def _fake_binary(tmp_path):
    path = tmp_path / "fake-opencode"
    path.write_text(FAKE, encoding="utf-8")
    path.chmod(0o755)
    return path


def _worker(tmp_path, **kw):
    work = tmp_path / "wt"
    work.mkdir(exist_ok=True)
    kw.setdefault("sandbox", False)
    kw.setdefault("timeout", 20)
    return OpencodeCodeWorker(binary=str(_fake_binary(tmp_path)), models=["opencode/x"], **kw), work


def test_worker_result_to_dict_and_empty_models_raise():
    d = WorkerResult(model="m", ok=True, rc=0, seconds=1.0, answer="a").to_dict()
    assert d["ok"] is True and "answer" not in d and d["sandboxed"] is True
    with pytest.raises(WorkerError, match="no worker models"):
        OpencodeCodeWorker(models=(m for m in []))  # truthy generator, empty list


def test_resolved_binary_and_argv_auth_file(tmp_path):
    missing = OpencodeCodeWorker(binary=str(tmp_path / "nope"), models=["opencode/x"])
    with pytest.raises(WorkerError, match="worker binary not found"):
        missing.resolved_binary()
    auth = tmp_path / "auth.json"
    auth.write_text("{}", encoding="utf-8")
    work = tmp_path / "wt"
    work.mkdir()
    w = OpencodeCodeWorker(home=tmp_path, binary=sys.executable, auth_file=auth,
                           models=["opencode/x"])
    argv = w.argv("opencode/x", "p", workdir=work)
    assert str(auth) in argv and argv[0] == "bwrap"


def test_run_success_rate_limit_error_event_and_failure(tmp_path):
    w, work = _worker(tmp_path)
    ok = w.run("a", workdir=work)
    assert ok.ok is True and ok.answer == "hello" and ok.rc == 0
    assert ok.tokens["total"] == 5 and ok.cost == 0.01 and ok.error is None
    limited = w.run("rate", workdir=work)
    assert not limited.ok and limited.rate_limited and limited.retry_after == 30.0
    assert limited.tokens["total"] == 5 and "429" in limited.error
    parsed_err = w.run("err", workdir=work)
    assert parsed_err.ok and parsed_err.answer == "partial" and parsed_err.error == "model boom"
    failed = w.run("fail", workdir=work)
    assert not failed.ok and failed.rc == 3 and "boom" in failed.error


def test_run_timeout_kills_group_and_validates_inputs(tmp_path, monkeypatch):
    w, work = _worker(tmp_path, timeout=0.3)
    res = w.run("slow", workdir=work)
    assert res.timed_out and res.rc == -9 and res.error == "timeout after 0.3s"
    assert res.seconds >= 0.3
    with pytest.raises(WorkerError, match="non-empty"):
        w.run("  ", workdir=work)
    with pytest.raises(WorkerError, match="limit"):
        w.run("x" * (MAX_PROMPT_CHARS + 1), workdir=work)
    with pytest.raises(WorkerError, match="workdir does not exist"):
        w.run("a", workdir=tmp_path / "absent")
    monkeypatch.setattr(worker_mod, "sandbox_available", lambda bwrap="bwrap": False)
    sandboxed = OpencodeCodeWorker(binary=str(_fake_binary(tmp_path)), sandbox=True,
                                   models=["opencode/x"])
    with pytest.raises(WorkerError, match="bwrap is not installed"):
        sandboxed.run("a", workdir=work)


def test_run_with_failover_accumulates_tokens_and_final_error(tmp_path, monkeypatch):
    w, work = _worker(tmp_path)
    w.models = ["opencode/a", "opencode/b"]

    def fake_run(prompt, *, workdir, model=None):
        if model == "opencode/a":
            return WorkerResult(model=model, ok=False, rc=1, seconds=1.0, error="first",
                                tokens={"total": 2, "input": 2})
        return WorkerResult(model=model, ok=False, rc=1, seconds=2.0, error="second",
                            tokens={"total": 3, "output": 3})

    monkeypatch.setattr(w, "run", fake_run)
    res = w.run_with_failover("p", workdir=work)
    assert not res.ok and res.error == "second" and res.seconds == 3.0
    assert res.tokens == {"total": 5, "input": 2, "output": 3}
    monkeypatch.setattr(w, "run", lambda prompt, *, workdir, model=None: WorkerResult(
        model=model, ok=False, rc=1, seconds=0.1, error=None))
    assert w.run_with_failover("p", workdir=work).error == "no worker model answered"


def test_command_worker_validation_errors_timeout_and_factory(tmp_path, monkeypatch):
    work = tmp_path / "wt"
    work.mkdir()
    with pytest.raises(WorkerError, match="worker_cmd is empty"):
        CommandWorker([])
    w = CommandWorker([sys.executable, str(_fake_binary(tmp_path))], sandbox=False, timeout=0.3)
    with pytest.raises(WorkerError, match="non-empty"):
        w.run_with_failover(" ", workdir=work)
    with pytest.raises(WorkerError, match="workdir does not exist"):
        w.run_with_failover("a", workdir=tmp_path / "absent")
    slow = w.run_with_failover("slow", workdir=work)
    assert slow.timed_out and slow.rc == -9 and slow.error == "timeout after 0.3s"
    missing = CommandWorker([str(tmp_path / "no-such-worker")], sandbox=False)
    with pytest.raises(WorkerError, match="worker command not found"):
        missing.run_with_failover("a", workdir=work)
    monkeypatch.setattr(worker_mod, "sandbox_available", lambda bwrap="bwrap": False)
    with pytest.raises(WorkerError, match="bwrap is not installed"):
        CommandWorker([sys.executable], sandbox=True).run_with_failover("a", workdir=work)
    built = worker_from_command([sys.executable], sandbox=False)
    assert isinstance(built, CommandWorker) and built.models[0].startswith("cmd:")
