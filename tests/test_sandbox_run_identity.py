"""sandbox_run identity validation: job_id traversal + allow-host injection.

A caller-supplied job_id must never escape RUNS_DIR (it is rmtree'd), and an
allow entry must never inject extra /etc/hosts lines or out-of-range ports.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

CREW = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew"
sys.path.insert(0, str(CREW))

import sandbox_run  # noqa: E402


class _DummyProc:
    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_run, "HOME", tmp_path / "home")
    monkeypatch.setattr(sandbox_run, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(sandbox_run, "SOCK_DIR", tmp_path / "socks")
    monkeypatch.setattr(sandbox_run.subprocess, "Popen", lambda *a, **k: _DummyProc())
    monkeypatch.setattr(sandbox_run, "_wait_sock", lambda path, timeout=10.0: True)
    monkeypatch.setattr(
        sandbox_run.subprocess, "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, None, None))
    return tmp_path


def _sentinel(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "keep.txt").write_text("keep", encoding="utf-8")
    return path


@pytest.mark.parametrize("job_id", [
    "../victim", "a/../../victim", "..", ".", "", "a/b", "a\\b",
    "a\x00b", "a b", "a\nb", "-leading", ".hidden", "_leading",
    "x" * 129, "café", "job;rm", "job$(id)", 123, b"bytes-id",
])
def test_traversing_or_malformed_job_id_refused_before_rmtree(sandbox, job_id):
    victim = _sentinel(sandbox / "victim")
    with pytest.raises(ValueError):
        sandbox_run.run_sandbox(str(sandbox / "wd"), ["true"],
                                job_id=job_id, timeout=5)
    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_absolute_job_id_refused_and_sentinel_intact(sandbox):
    victim = _sentinel(sandbox / "abs-victim")
    with pytest.raises(ValueError):
        sandbox_run.run_sandbox(str(sandbox / "wd"), ["true"],
                                job_id=str(victim), timeout=5)
    assert (victim / "keep.txt").exists()


def test_symlinked_run_dir_refused_and_target_intact(sandbox):
    victim = _sentinel(sandbox / "link-victim")
    runs = sandbox / "runs"
    runs.mkdir()
    (runs / "linkjob").symlink_to(victim, target_is_directory=True)
    with pytest.raises(ValueError):
        sandbox_run.run_sandbox(str(sandbox / "wd"), ["true"],
                                job_id="linkjob", timeout=5)
    assert (victim / "keep.txt").exists()
    assert not (victim / "home").exists()


@pytest.mark.parametrize("job_id", [
    "crew-123", "crew-123-donecheck",
    "opencode-task1-20270101T000000Z",
    "20270101T000000Z-abc123", "a.b_c-1", "x" * 128, "A",
])
def test_legitimate_job_ids_still_run(sandbox, job_id):
    meta = sandbox_run.run_sandbox(str(sandbox / "wd"), ["true"],
                                   job_id=job_id, timeout=5)
    assert meta["rc"] == 0
    assert Path(meta["run_dir"]).parent == sandbox / "runs"


def test_bad_allow_refused_before_existing_run_dir_deleted(sandbox):
    existing = _sentinel(sandbox / "runs" / "keepjob")
    with pytest.raises(ValueError):
        sandbox_run.run_sandbox(str(sandbox / "wd"), ["true"],
                                allow=["x\n127.0.0.1 evil:443"],
                                job_id="keepjob", timeout=5)
    assert (existing / "keep.txt").exists()


@pytest.mark.parametrize("entry", [
    "x\n127.0.0.1 evil:443", "x 127.0.0.1 evil:443", "x\t:443",
    "example.com:0", "example.com:65536", "example.com:99999",
    "example.com:-1", "example.com:443x", "example.com:", ":443",
    "example.com", "", "999.1.1.1:443", "256.0.0.1:443",
    "01.2.3.4:443", "1.2.3:443", "1.2.3.4.5:443",
    "-bad.com:443", "bad-.com:443", "bad..com:443",
    ".example.com:443", "example.com.:443", "exam_ple.com:443",
    "exam ple.com:443", "example.com:٤٤٣", "a" * 64 + ".com:443",
    ("a." * 130) + "com:443", 123, None, "example.com:0443x",
    "[::1]:443", "example.com:443:extra",
])
def test_malformed_allow_entries_refused(entry):
    with pytest.raises(ValueError):
        sandbox_run.plan_allow([entry])


def test_too_many_hostname_allows_refused():
    with pytest.raises(ValueError):
        sandbox_run.plan_allow([f"h{i}.example.com:443" for i in range(300)])


@pytest.mark.parametrize("entry", [
    "127.0.0.1:8787", "opencode.ai:443", "localhost:8080",
    "my-host-1:65535", "a.b.c.d.example.com:1", "0.0.0.0:53",
])
def test_legitimate_allow_entries_still_plan(entry):
    hosts, maps = sandbox_run.plan_allow([entry])
    assert len(maps) == 1
    assert all("\n" not in line for line in hosts)
