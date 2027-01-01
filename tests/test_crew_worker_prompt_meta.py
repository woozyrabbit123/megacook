"""crew_worker prompt/meta symlink, header/log injection, fail-closed tests.

Mocked sandbox only: no engine, network or real keys.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CREW = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew"
sys.path.insert(0, str(CREW))

import crew_worker  # noqa: E402


@pytest.fixture()
def env(tmp_path, monkeypatch):
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "PROMPT.md").write_text("do the task\n", encoding="utf-8")
    crew = tmp_path / "crew"
    crew.mkdir()
    calls = []

    def fake_sandbox(workdir_arg, cmd, **kw):
        calls.append((workdir_arg, cmd, kw))
        return {"rc": 0, "timed_out": False, "seconds": 0.1, "run_dir": str(tmp_path / "run")}

    monkeypatch.setattr(crew_worker, "CREW", crew)
    monkeypatch.setattr(crew_worker, "run_sandbox", fake_sandbox)
    monkeypatch.setenv("EVAL_WORKDIR", str(workdir))
    monkeypatch.setenv("EVAL_TASK_ID", "a01-habit-tracker")
    monkeypatch.setenv("EVAL_PROMPT_FILE", str(workdir / "PROMPT.md"))
    monkeypatch.setenv("EVAL_META_FILE", str(tmp_path / "meta.json"))
    monkeypatch.setattr(sys, "argv", ["crew_worker.py", "--engine", "opencode"])
    return tmp_path, workdir, crew, calls


def test_normal_run_writes_meta_and_unique_ids(env):
    tmp_path, workdir, crew, calls = env
    assert crew_worker.main() == 0
    assert crew_worker.main() == 0
    assert len(calls) == 2
    assert "do the task" in calls[0][1][-1]
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    # same-second runs must not share run_id / session / log
    assert calls[0][2]["job_id"] != calls[1][2]["job_id"]
    assert calls[0][2]["log_path"] != calls[1][2]["log_path"]
    assert Path(calls[0][2]["log_path"]).resolve().parent == (crew / "runs").resolve()
    assert "\n" not in meta["sandbox"]["session"]
    assert meta["task_id"] == "a01-habit-tracker"


def test_prompt_symlink_to_host_file_refused(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    sentinel = tmp_path / "host-secret.txt"
    sentinel.write_text("SENTINEL-SECRET", encoding="utf-8")
    link = workdir / "LINK.md"
    link.symlink_to(sentinel)
    monkeypatch.setenv("EVAL_PROMPT_FILE", str(link))
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_missing_prompt_refused_before_engine(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    monkeypatch.setenv("EVAL_PROMPT_FILE", str(workdir / "NOPE.md"))
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_empty_prompt_refused(env):
    tmp_path, workdir, crew, calls = env
    (workdir / "PROMPT.md").write_text("  \n", encoding="utf-8")
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_prompt_outside_workdir_refused(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    outside = tmp_path / "outside.md"
    outside.write_text("outside task", encoding="utf-8")
    monkeypatch.setenv("EVAL_PROMPT_FILE", str(outside))
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_oversized_prompt_refused(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    monkeypatch.setattr(crew_worker, "MAX_PROMPT_BYTES", 16)
    (workdir / "PROMPT.md").write_text("x" * 100, encoding="utf-8")
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_meta_symlink_refused_sentinel_intact(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    sentinel = tmp_path / "victim.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    link = tmp_path / "meta-link.json"
    link.symlink_to(sentinel)
    monkeypatch.setenv("EVAL_META_FILE", str(link))
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert sentinel.read_text(encoding="utf-8") == "keep me"
    assert calls == []  # refused before burning an engine run


def test_meta_parent_missing_refused_before_engine(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    monkeypatch.setenv("EVAL_META_FILE", str(tmp_path / "nope" / "meta.json"))
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


@pytest.mark.parametrize("task_id", ["../../evil", "a/b", "a b", "a\nX-Injected: 1",
                                     "a\r\nX: y", "..", ".hidden", "a" * 100, "a:b"])
def test_bad_task_id_refused(env, monkeypatch, task_id):
    tmp_path, workdir, crew, calls = env
    monkeypatch.setenv("EVAL_TASK_ID", task_id)
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


@pytest.mark.parametrize("timeout", ["inf", "-inf", "nan", "-1", "0", "999999999"])
def test_bad_timeout_refused(env, monkeypatch, timeout):
    tmp_path, workdir, crew, calls = env
    monkeypatch.setattr(sys, "argv",
                        ["crew_worker.py", "--engine", "opencode", "--timeout", timeout])
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_missing_workdir_refused(env, monkeypatch):
    tmp_path, workdir, crew, calls = env
    monkeypatch.setenv("EVAL_WORKDIR", str(tmp_path / "gone"))
    with pytest.raises(SystemExit):
        crew_worker.main()
    assert calls == []


def test_engine_spec_session_header_injection_refused(monkeypatch):
    monkeypatch.setattr(crew_worker, "read_env_file_key", lambda name: "k")
    for session in ["s\nX-Injected: 1", "s\r\nX: y", "../../evil", "a b", ""]:
        with pytest.raises(SystemExit):
            crew_worker.engine_spec("goose", "m", "p", session)
        with pytest.raises(SystemExit):
            crew_worker.engine_spec("openhands", "m", "p", session)


def test_env_file_symlink_and_oversize_not_read(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    real = tmp_path / "real.env"
    real.write_text("OPENCODE_GO_API_KEY=should-not-be-read\n", encoding="utf-8")
    (home / ".hermes" / ".env").symlink_to(real)
    assert crew_worker.read_env_file_key("OPENCODE_GO_API_KEY") == ""
    (home / ".hermes" / ".env").unlink()
    (home / ".hermes" / ".env").write_text(
        "OPENCODE_GO_API_KEY=ok\n" + "X=" + "y" * 200_000 + "\n", encoding="utf-8")
    assert crew_worker.read_env_file_key("OPENCODE_GO_API_KEY") == ""
