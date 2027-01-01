"""Planted inbox request files must not hang, leak or OOM the service.

``SelfbuildService.next_job`` read ``inbox/*.request`` with a plain
``Path.read_text`` -- the one state-file read in selfbuild that was not
no-follow / non-blocking / bounded (checkpoints already are).  A planted
FIFO blocked the main loop forever (the watchdog thread keeps beating,
so systemd never restarts the wedged service), a symlink/hardlink to a
file outside the inbox turned that file's text into a job request (and
its first line into the logged/PR title), a symlink to ``/dev/zero`` or
a huge regular file was buffered unbounded before the checkpoint cap
ever applied, and a dangling symlink was skipped on every poll forever.

Each bad request must instead be parked (like a non-UTF-8 request) and
the next valid request taken in the same pass.
"""
import os
import threading

import pytest

from megacook.selfbuild import service as service_mod
from megacook.selfbuild.checkpoint import JobStore, job_id_for
from megacook.selfbuild.runner import BuildConfig
from megacook.selfbuild.service import SelfbuildService

REQUEST = "Add a helper function to the calculator module."
SECRET = "Outside text that must never become a job request."


class NoWorker:
    def run_with_failover(self, *args, **kwargs):
        raise AssertionError("worker must not be called")


def make_svc(tmp_path):
    cfg = BuildConfig(repo=tmp_path / "repo", pr_repo=None)
    store = JobStore(tmp_path / "state")
    logs = []
    svc = SelfbuildService(store, cfg, NoWorker(),
                           notify_fn=lambda msg: None, log=logs.append)
    svc.ensure_dirs()
    return svc, store, logs


def plant_oldest(svc, name="1-bad.request"):
    """Path for a bad request that sorts before the good one."""
    return svc.inbox / name


def plant_good(svc):
    good = svc.inbox / "2-good.request"
    good.write_text(REQUEST, encoding="utf-8")
    os.utime(good, (2_000_000, 2_000_000))
    return good


def age(path):
    os.utime(path, (1_000_000, 1_000_000), follow_symlinks=False)


def next_job_no_hang(svc, timeout=10):
    result = {}
    thread = threading.Thread(
        target=lambda: result.setdefault("job", svc.next_job()), daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "next_job blocked (planted FIFO?)"
    return result.get("job")


def assert_good_job_taken(svc, store, job):
    assert job is not None and job["id"] == job_id_for(REQUEST)
    assert store.load(job_id_for(SECRET)) is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_fifo_request_is_parked_not_blocked_on(tmp_path):
    svc, store, _logs = make_svc(tmp_path)
    bad = plant_oldest(svc)
    os.mkfifo(bad)
    age(bad)
    plant_good(svc)

    job = next_job_no_hang(svc)

    assert_good_job_taken(svc, store, job)
    assert not bad.exists() and not os.path.lexists(bad)
    assert os.path.lexists(svc.parked_dir / "1-bad.request")


def test_symlink_request_target_text_never_becomes_a_job(tmp_path):
    svc, store, _logs = make_svc(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text(SECRET, encoding="utf-8")
    bad = plant_oldest(svc)
    bad.symlink_to(outside)
    age(bad)
    plant_good(svc)

    job = svc.next_job()

    assert_good_job_taken(svc, store, job)
    assert not os.path.lexists(bad)
    assert (svc.parked_dir / "1-bad.request").is_symlink()
    assert outside.read_text(encoding="utf-8") == SECRET


def test_dangling_symlink_request_is_parked_not_skipped_forever(tmp_path):
    svc, store, _logs = make_svc(tmp_path)
    bad = plant_oldest(svc)
    bad.symlink_to(tmp_path / "missing.txt")
    age(bad)
    plant_good(svc)

    job = svc.next_job()

    assert_good_job_taken(svc, store, job)
    assert not os.path.lexists(bad)
    assert (svc.parked_dir / "1-bad.request").is_symlink()


def test_hardlink_request_is_parked_not_read(tmp_path):
    svc, store, _logs = make_svc(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text(SECRET, encoding="utf-8")
    bad = plant_oldest(svc)
    os.link(outside, bad)
    age(bad)
    plant_good(svc)

    job = svc.next_job()

    assert_good_job_taken(svc, store, job)
    assert not os.path.lexists(bad)
    assert outside.read_text(encoding="utf-8") == SECRET


def test_oversize_request_is_parked_without_being_taken(tmp_path, monkeypatch):
    # raising=False so this also runs (and fails) against main, which has
    # no request cap at all and happily creates the job.
    monkeypatch.setattr(service_mod, "MAX_REQUEST_BYTES", 1024, raising=False)
    svc, store, _logs = make_svc(tmp_path)
    bad = plant_oldest(svc)
    bad.write_text("x" * 2048, encoding="utf-8")
    age(bad)
    plant_good(svc)

    job = svc.next_job()

    assert job is not None and job["id"] == job_id_for(REQUEST)
    assert not bad.exists()
    assert (svc.parked_dir / "1-bad.request").exists()


def test_cross_filesystem_park_of_symlink_does_not_copy_target(
        tmp_path, monkeypatch):
    """Copy fallback (EXDEV inbox) must not follow the planted link."""
    svc, store, _logs = make_svc(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text(SECRET, encoding="utf-8")
    bad = plant_oldest(svc)
    bad.symlink_to(outside)
    age(bad)
    plant_good(svc)

    def exdev_link(src, dst, *args, **kwargs):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", exdev_link)
    job = svc.next_job()

    assert_good_job_taken(svc, store, job)
    parked = svc.parked_dir / "1-bad.request"
    # Either it could not be parked (still in the inbox, logged) or it was
    # parked as a link -- never as a copy of the target's text.
    if parked.exists() and not parked.is_symlink():
        assert parked.read_text(encoding="utf-8") != SECRET


def test_valid_request_is_still_taken(tmp_path):
    svc, store, _logs = make_svc(tmp_path)
    plant_good(svc)
    job = svc.next_job()
    assert job is not None and job["id"] == job_id_for(REQUEST)
    assert (svc.active_dir / f"{job['id']}.request").exists()
