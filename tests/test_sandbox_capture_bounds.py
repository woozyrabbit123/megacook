"""Sandbox env/capture/result-read bounds (council verify + selfbuild).

Untrusted answer/worker/test/gate code must not be able to (a) inherit the
parent environment through a missing --clearenv / env=None default, (b) flood
host memory with unbounded captured stdout/stderr, or (c) plant a symlink /
FIFO / oversized file where the council host reads result.json.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council import common, verify  # noqa: E402
from megacook.selfbuild import sandbox as sb_sandbox  # noqa: E402
from megacook.selfbuild import worker as sb_worker  # noqa: E402
from megacook.selfbuild.runner import BuildConfig, _run_gate, run_tests  # noqa: E402

HAS_BWRAP = shutil.which("bwrap") is not None
SYS_PY = "/usr/bin/python3"
CAP = 1024 * 1024
FLOOD = "import sys; sys.stdout.write('x' * 4000000); sys.stdout.flush()"


def _council_sandbox_or_skip(tmp_path):
    """Skip where bwrap exists but cannot build the council sandbox (e.g. a
    nested VM refusing the /proc mount); CI runs these for real."""
    (tmp_path / "home").mkdir(exist_ok=True)
    try:
        proc = verify._run_sandboxed(tmp_path, [SYS_PY, "-c", "pass"], timeout=30)
    except verify.VerifyError as e:
        pytest.skip(f"council sandbox unavailable here: {e}")
    if proc.returncode != 0:
        pytest.skip(f"council sandbox unavailable here: {proc.stderr[:200]}")


# ---------------------------------------------------------------- council env

@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_council_sandbox_argv_clearenv_and_setenv(tmp_path):
    (tmp_path / "home").mkdir()
    argv = verify._sandbox_argv(tmp_path, [SYS_PY, "-c", "pass"], "/work", "/work/home")
    assert "--clearenv" in argv
    pairs = {(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv[:-2]) if a == "--setenv"}
    assert ("HOME", "/work/home") in pairs
    assert ("TMPDIR", "/work/home") in pairs
    assert any(k == "PATH" for k, _ in pairs)
    assert any(k == "LANG" for k, _ in pairs)


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_council_run_sandboxed_default_env_does_not_leak_parent(tmp_path, monkeypatch):
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("MEGACOOK_TEST_SECRET_XYZ", "should-not-leak")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(verify.subprocess, "run", fake_run)
    if hasattr(verify, "run_capped"):
        monkeypatch.setattr(verify, "run_capped", fake_run)
    verify._run_sandboxed(tmp_path, [SYS_PY, "-c", "pass"], timeout=30)
    env = seen.get("env")
    assert env is not None, "env=None hands the full parent env to bwrap"
    assert "MEGACOOK_TEST_SECRET_XYZ" not in env
    assert env.get("HOME") == "/work/home"
    assert "PATH" in env and "LANG" in env
    assert "--clearenv" in seen["cmd"]


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_council_child_env_has_no_parent_secret(tmp_path, monkeypatch):
    _council_sandbox_or_skip(tmp_path)
    monkeypatch.setenv("MEGACOOK_TEST_SECRET_XYZ", "should-not-leak")
    proc = verify._run_sandboxed(
        tmp_path,
        [SYS_PY, "-c", "import os, json; print(json.dumps(dict(os.environ)))"],
        timeout=30)
    assert proc.returncode == 0, proc.stderr
    env = json.loads(proc.stdout)
    assert "MEGACOOK_TEST_SECRET_XYZ" not in env
    assert env.get("HOME") == "/work/home"


# ------------------------------------------------------- council bounded capture

@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_council_run_sandboxed_bounds_stdout_flood(tmp_path):
    _council_sandbox_or_skip(tmp_path)
    proc = verify._run_sandboxed(tmp_path, [SYS_PY, "-c", FLOOD], timeout=30)
    assert len(proc.stdout) <= CAP
    assert proc.returncode != 0
    assert "exceeded" in (proc.stderr or "")


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_council_run_sandboxed_bounds_stderr_flood(tmp_path):
    _council_sandbox_or_skip(tmp_path)
    code = "import sys; sys.stderr.write('y' * 4000000); sys.stderr.flush()"
    proc = verify._run_sandboxed(tmp_path, [SYS_PY, "-c", code], timeout=30)
    assert len(proc.stderr) <= CAP
    assert proc.returncode != 0


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_council_run_sandboxed_exact_cap_output_ok(tmp_path):
    _council_sandbox_or_skip(tmp_path)
    code = f"import sys; sys.stdout.write('x' * {CAP})"
    proc = verify._run_sandboxed(tmp_path, [SYS_PY, "-c", code], timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert len(proc.stdout) == CAP


# --------------------------------------------------- council result.json reading

def test_council_read_result_refuses_symlink_to_dev_zero(tmp_path):
    out = tmp_path / "result.json"
    out.symlink_to("/dev/zero")
    with pytest.raises((OSError, ValueError)):
        verify._read_result_json(out)


def test_council_read_result_refuses_symlink_to_fifo(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    out = tmp_path / "result.json"
    out.symlink_to(fifo)
    with pytest.raises((OSError, ValueError)):
        verify._read_result_json(out)


def test_council_read_result_refuses_fifo_itself(tmp_path):
    out = tmp_path / "result.json"
    os.mkfifo(out)
    with pytest.raises((OSError, ValueError)):
        verify._read_result_json(out)


def test_council_read_result_refuses_oversized_and_directory(tmp_path):
    out = tmp_path / "result.json"
    out.write_bytes(b"x" * (2 * CAP))
    with pytest.raises((OSError, ValueError)):
        verify._read_result_json(out)
    out.unlink()
    out.mkdir()
    with pytest.raises((OSError, ValueError)):
        verify._read_result_json(out)


def test_council_read_result_accepts_small_regular_file(tmp_path):
    out = tmp_path / "result.json"
    out.write_text('{"load_error": null, "results": []}', encoding="utf-8")
    assert verify._read_result_json(out) == {"load_error": None, "results": []}


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_b02_candidate_planted_result_symlink_refused(tmp_path):
    _council_sandbox_or_skip(tmp_path)
    task = common.load_task("b02-day-window-flipped-guard")
    plant = ("exec(\"import os; open('/work/big', 'w').write('x'); "
             "os.symlink('/work/big', '/work/result.json')\"); ")
    new = (plant + "today = today - timedelta(days=1) "
           "if now < boundary(today) else today")
    res = verify.verify(task, {"line": 9, "new": new})
    # The runner's JSON lands in the symlink target; the host must refuse to
    # follow it rather than grade from a candidate-planted link.
    assert res["ok"] is False
    assert res["score"] == 0.0


# ------------------------------------------------------ selfbuild bounded capture

@pytest.mark.skipif(not HAS_BWRAP or not Path(SYS_PY).exists(),
                    reason="bwrap and system python are required")
def test_selfbuild_run_sandboxed_bounds_flood(tmp_path):
    proc = sb_sandbox.run_sandboxed([SYS_PY, "-c", FLOOD], workdir=tmp_path,
                                    timeout=30)
    assert len(proc.stdout) <= CAP
    assert proc.returncode != 0
    assert "exceeded" in (proc.stderr or "")


@pytest.mark.skipif(not HAS_BWRAP or not Path(SYS_PY).exists(),
                    reason="bwrap and system python are required")
def test_selfbuild_run_gate_bounds_flood(tmp_path):
    res = _run_gate([SYS_PY, "-c", FLOOD], cwd=tmp_path, timeout=30)
    assert res["ok"] is False
    assert res["rc"] != 0
    assert len(res["output"]) <= 1500


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
def test_selfbuild_run_tests_bounds_flood(tmp_path):
    cfg = BuildConfig(repo=tmp_path,
                      test_cmd=f"{SYS_PY} -c \"{FLOOD}\"",
                      test_timeout=30)
    res = run_tests(tmp_path, cfg)
    assert res["ok"] is False
    assert res["rc"] != 0
    assert len(res["output_tail"]) <= 4000


def test_worker_wait_bounds_flood():
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; sys.stdout.write('x' * 9000000); sys.stdout.flush()"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True)
    rc, out, err, timed_out, _seconds = sb_worker._wait(proc, 30)
    assert len(out) <= 8 * CAP
    assert rc != 0
    assert timed_out is False
    assert "exceeded" in (err or "")


def test_worker_wait_timeout_still_kills_group():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    rc, _out, _err, timed_out, _seconds = sb_worker._wait(proc, 0.3)
    assert timed_out is True
    assert rc == -9


# ------------------------------------------------------------- run_capped unit

def test_run_capped_bounds_flood_and_marks_exceeded():
    proc = sb_sandbox.run_capped([sys.executable, "-c", FLOOD], timeout=30)
    assert len(proc.stdout) <= CAP
    assert proc.returncode == -9
    assert "exceeded" in proc.stderr


def test_run_capped_exact_cap_and_small_output_ok():
    proc = sb_sandbox.run_capped(
        [sys.executable, "-c", f"import sys; sys.stdout.write('x' * {CAP})"],
        timeout=30)
    assert proc.returncode == 0 and len(proc.stdout) == CAP
    proc = sb_sandbox.run_capped([sys.executable, "-c", "print('hi')"], timeout=30)
    assert proc.returncode == 0 and proc.stdout == "hi\n"


def test_run_capped_timeout_raises_with_capped_output():
    with pytest.raises(subprocess.TimeoutExpired):
        sb_sandbox.run_capped(
            [sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.3)
