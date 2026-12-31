"""Behavioural coverage of megacook.selfbuild.cli: flags, errors, status, resume.

The build loop itself is covered by test_selfbuild.py; here run_job is stubbed so
the CLI's own decisions (early exit, resume event, exit codes, plain-text output)
can be asserted without touching git or a worker process.
"""
import io
import json
import sys
from types import SimpleNamespace

import pytest

from megacook.selfbuild import cli
from megacook.selfbuild.checkpoint import job_id_for
from megacook.selfbuild.worker import DEFAULT_MODELS, CommandWorker, OpencodeCodeWorker, WorkerError

REQUEST = "Add a mul(a, b) function to calc.py so the existing tests pass."


def _store_job(tmp_path, request=REQUEST, **fields):
    store = cli.store_for(tmp_path / "state")
    job = store.create(request, repo="/r", base="main", base_branch="main")
    if fields:
        store.update(job, **fields)
    return store, job


def test_worker_from_args_defaults_to_opencode_and_honours_flags():
    parser = cli.build_parser()
    worker = cli.worker_from_args(parser.parse_args(["run", REQUEST]))
    assert isinstance(worker, OpencodeCodeWorker)
    assert worker.models == list(DEFAULT_MODELS)
    assert worker.sandbox is True and worker.timeout == 900.0

    args = parser.parse_args([
        "run", REQUEST, "--model", "opencode/glm-4.5-air",
        "--model", "opencode/big-pickle", "--timeout", "12.5", "--no-sandbox",
    ])
    worker = cli.worker_from_args(args)
    assert worker.models == ["opencode/glm-4.5-air", "opencode/big-pickle"]
    assert worker.timeout == 12.5 and worker.sandbox is False

    cmd = parser.parse_args(["run", REQUEST, "--worker-cmd", f"{sys.executable} -u worker.py",
                             "--no-sandbox"])
    worker = cli.worker_from_args(cmd)
    assert isinstance(worker, CommandWorker)
    assert worker.worker_cmd == [sys.executable, "-u", "worker.py"]
    assert worker.sandbox is False


def test_worker_from_args_rejects_a_non_opencode_model():
    args = cli.build_parser().parse_args(["run", REQUEST, "--model", "gpt-4"])
    with pytest.raises(WorkerError, match="must be an opencode/<id>"):
        cli.worker_from_args(args)


def test_run_refuses_a_bad_model_with_exit_error_and_message(tmp_path, capsys):
    state = tmp_path / "state"
    rc = cli.main(["run", REQUEST, "--repo", str(tmp_path), "--state", str(state),
                   "--model", "gpt-4"])
    captured = capsys.readouterr()
    assert rc == cli.EXIT_ERROR
    assert "must be an opencode/<id>" in captured.err
    assert captured.out == ""
    # no checkpoint was created for a job that could never start
    assert not list((state / "jobs").glob("*.json"))


def test_run_refuses_an_empty_request(tmp_path, capsys):
    state = tmp_path / "state"
    rc = cli.main(["run", "   ", "--state", str(state)])
    captured = capsys.readouterr()
    assert rc == cli.EXIT_ERROR
    assert "request is empty" in captured.err
    assert not list((state / "jobs").glob("*.json"))


def test_submit_refuses_an_empty_request(tmp_path, capsys):
    state = tmp_path / "state"
    rc = cli.main(["submit", "", "--state", str(state)])
    captured = capsys.readouterr()
    assert rc == cli.EXIT_ERROR
    assert "request is empty" in captured.err
    assert not (state / "inbox").exists()


def test_submit_reads_the_request_from_stdin_and_prints_json(tmp_path, capsys, monkeypatch):
    state = tmp_path / "state"
    request = "Add a --json flag to the stats command."
    monkeypatch.setattr(sys, "stdin", io.StringIO(request))
    rc = cli.main(["submit", "-", "--state", str(state), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == job_id_for(request)
    assert payload["title"] == "Add a --json flag to the stats command"
    queued = state / "inbox" / f"{payload['id']}.request"
    assert payload["request_file"] == str(queued)
    assert queued.read_text(encoding="utf-8") == request


def test_status_plain_text_shows_pr_url_and_parked_reason(tmp_path, capsys):
    state = tmp_path / "state"
    store = cli.store_for(state)
    parked = store.create("First request: add mul", repo="/r", base="main",
                          base_branch="main")
    store.update(parked, status="parked", stage="gated", rounds=2,
                 pr_url="https://github.com/o/r/pull/9", parked_reason="tests failed")
    active = store.create("Second request: tidy docs", repo="/r", base="main",
                          base_branch="main")

    rc = cli.main(["status", "--state", str(state)])
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"state: {state}  jobs: 2"

    parked_line = next(line for line in lines if parked["id"] in line)
    assert "parked" in parked_line and "stage=gated" in parked_line
    assert "rounds=2" in parked_line
    assert "pr=https://github.com/o/r/pull/9" in parked_line
    assert "reason=tests failed" in parked_line
    assert parked["title"] in parked_line

    active_line = next(line for line in lines if active["id"] in line)
    assert "active" in active_line and "stage=queued" in active_line
    assert "rounds=0" in active_line
    assert "pr=" not in active_line and "reason=" not in active_line


def test_run_on_a_parked_job_prints_the_summary_and_exits_parked(tmp_path, capsys,
                                                                 monkeypatch):
    store, job = _store_job(tmp_path, status="parked", stage="gated", rounds=2,
                            pr_url="https://github.com/o/r/pull/9",
                            parked_reason="tests failed")
    ran = []
    monkeypatch.setattr(cli, "run_job", lambda *a, **k: ran.append(a))

    rc = cli.main(["run", REQUEST, "--state", str(tmp_path / "state")])
    line = capsys.readouterr().out.strip()
    assert rc == cli.EXIT_PARKED
    assert ran == []
    assert line.startswith(f"{job['id']} parked stage=gated rounds=2")
    assert "pr=https://github.com/o/r/pull/9" in line
    assert "reason=tests failed" in line


def test_run_resumes_a_non_terminal_job_and_records_a_resume_event(tmp_path, capsys,
                                                                    monkeypatch):
    store, job = _store_job(tmp_path)
    assert job["status"] == "active"
    seen = {}

    def fake_run_job(job_arg, store_arg, cfg, worker, dry_run=False):
        seen["id"] = job_arg["id"]
        seen["worker"] = type(worker).__name__
        seen["dry_run"] = dry_run
        job_arg["status"] = "done"
        job_arg["stage"] = "done"
        job_arg["rounds"] = 1
        store_arg.save(job_arg)

    monkeypatch.setattr(cli, "run_job", fake_run_job)
    rc = cli.main(["run", REQUEST, "--repo", str(tmp_path),
                   "--state", str(tmp_path / "state"), "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == job["id"] and payload["status"] == "done"
    assert seen == {"id": job["id"], "worker": "OpencodeCodeWorker", "dry_run": False}
    resume = [e for e in store.require(job["id"])["events"] if e.get("kind") == "resume"]
    assert len(resume) == 1 and resume[0]["stage"] == "queued"


def test_unknown_selfbuild_command_is_refused(capsys):
    rc = cli.selfbuild_command(SimpleNamespace(selfbuild_cmd="explode"))
    assert rc == cli.EXIT_ERROR
    assert "unknown command 'explode'" in capsys.readouterr().err
