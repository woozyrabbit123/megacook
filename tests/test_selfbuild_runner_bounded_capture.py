"""Bounded capture in selfbuild.runner (#481).

The runner executes worker-written code (tests, gates) and reads
worker-controlled git output (the secgate diff, status lists).  Only a
small tail / a capped artifact is ever used, so buffering a flood whole
in the long-running service parent is an OOM the worker controls.
"""
import subprocess
import sys
import time
import tracemalloc

import pytest

from megacook.selfbuild.runner import BuildConfig, GitError, _gh, _run_gate, git

FLOOD = (
    "import sys\n"
    "chunk = b'x' * 65536\n"
    "for _ in range(768):\n"          # 48 MiB
    "    sys.stdout.buffer.write(chunk)\n"
    "sys.stdout.buffer.write(b'FLOOD-TAIL-MARKER\\n')\n"
)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(r)], check=True)
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-qm", "base"], check=True)
    return r


def test_gate_flood_is_drained_not_buffered(tmp_path):
    tracemalloc.start()
    try:
        res = _run_gate([sys.executable, "-c", FLOOD], cwd=tmp_path,
                        timeout=60, sandbox=False)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res["ok"] is True and res["rc"] == 0
    assert "FLOOD-TAIL-MARKER" in res["output"]
    # 48 MiB was produced; retaining only the tail keeps the parent peak
    # far below the flood size (unbounded capture peaks above it).
    assert peak < 24 * 1024 * 1024


def test_gate_non_utf8_output_fails_soft_with_tail(tmp_path):
    script = "import sys; sys.stdout.buffer.write(b'\\xff\\xfe gate-ok\\n')"
    res = _run_gate([sys.executable, "-c", script], cwd=tmp_path,
                    timeout=30, sandbox=False)
    assert res["ok"] is True
    assert "gate-ok" in res["output"]


def test_git_diff_overflow_fails_closed_not_buffered(repo):
    (repo / "big.txt").write_bytes(b"y" * (12 * 1024 * 1024))
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    with pytest.raises(GitError, match="exceeded"):
        git(repo, "diff", "--cached", "--text")


def test_gh_flood_fails_closed(tmp_path):
    fake = tmp_path / "gh"
    fake.write_text("#!/bin/sh\nhead -c 4194304 /dev/zero | tr '\\0' 'z'\n",
                    encoding="utf-8")
    fake.chmod(0o755)
    cfg = BuildConfig(repo=tmp_path, gh_bin=str(fake))
    with pytest.raises(GitError, match="exceeded"):
        _gh(cfg, "pr", "list", cwd=tmp_path, timeout=30)


def test_gate_grandchild_holding_pipes_does_not_stall(tmp_path):
    # Leader exits at once; a setsid grandchild inherits stdout/stderr and
    # sleeps.  Waiting for pipe EOF would stall (or time out) the gate.
    script = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "                 start_new_session=True)\n"
        "print('leader-done')\n"
    )
    t0 = time.monotonic()
    res = _run_gate([sys.executable, "-c", script], cwd=tmp_path,
                    timeout=20, sandbox=False)
    assert time.monotonic() - t0 < 10
    assert res["ok"] is True
    assert "leader-done" in res["output"]


def test_gate_timeout_kills_whole_process_group(tmp_path):
    marker = tmp_path / "grandchild-ran"
    inner = f"import time; time.sleep(2); open({str(marker)!r}, 'w').write('x')"
    script = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {inner!r}])\n"
        "time.sleep(30)\n"
    )
    res = _run_gate([sys.executable, "-c", script], cwd=tmp_path,
                    timeout=1, sandbox=False)
    assert res["rc"] == -9
    time.sleep(3)
    assert not marker.exists()
