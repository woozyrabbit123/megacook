"""A malformed inbox request must not brick the selfbuild service.

Regression tests for two request-file disposition bugs in
``megacook.selfbuild.service``:

* a non-UTF-8 ``*.request`` file raised ``UnicodeDecodeError`` out of
  ``next_job`` (only ``CheckpointError`` is caught in the run loop), so the
  systemd service (``Restart=always``) crash-looped on the same poison file
  forever and no later job was ever picked up;
* moving a request to ``parked/``/``done/`` used a bare rename, silently
  overwriting an earlier request file of the same name -- the parked request
  a human was meant to read was destroyed.
"""
from megacook.selfbuild.checkpoint import JobStore, job_id_for
from megacook.selfbuild.runner import BuildConfig
from megacook.selfbuild.service import SelfbuildService

REQUEST = "Add a helper function to the calculator module."


class NoWorker:
    def run_with_failover(self, *args, **kwargs):
        raise AssertionError("worker must not be called")


def make_svc(tmp_path, **over):
    cfg = BuildConfig(repo=tmp_path / "repo", pr_repo=None)
    store = JobStore(tmp_path / "state")
    logs = []
    svc = SelfbuildService(store, cfg, NoWorker(),
                           notify_fn=lambda msg: None, log=logs.append, **over)
    svc.ensure_dirs()
    return svc, store, logs


def test_non_utf8_request_is_parked_and_next_valid_job_is_taken(tmp_path):
    svc, store, logs = make_svc(tmp_path)
    poison = svc.inbox / "1-poison.request"
    poison.write_bytes(b"caf\xe9 request in latin-1, not utf-8 \xff\xfe")
    good = svc.inbox / "2-good.request"
    good.write_text(REQUEST, encoding="utf-8")

    job = svc.next_job()

    assert job is not None and job["id"] == job_id_for(REQUEST)
    assert not poison.exists()
    parked = svc.parked_dir / "1-poison.request"
    assert parked.read_bytes() == b"caf\xe9 request in latin-1, not utf-8 \xff\xfe"
    assert any("1-poison.request" in line for line in logs)


def test_non_utf8_request_alone_returns_none_instead_of_raising(tmp_path):
    svc, store, logs = make_svc(tmp_path)
    (svc.inbox / "poison.request").write_bytes(b"\xff\xfe\x00binary")
    assert svc.next_job() is None
    assert (svc.parked_dir / "poison.request").exists()
    # Second poll: the poison file is gone from the inbox, still no crash.
    assert svc.next_job() is None


def test_parking_bad_request_never_overwrites_earlier_parked_request(tmp_path):
    svc, store, logs = make_svc(tmp_path)
    earlier = svc.parked_dir / "same.request"
    earlier.write_text("earlier parked request a human must read", encoding="utf-8")
    bad = svc.inbox / "same.request"
    bad.write_text("   \n", encoding="utf-8")

    assert svc.next_job() is None

    assert earlier.read_text(encoding="utf-8") == \
        "earlier parked request a human must read"
    parked = sorted(p.name for p in svc.parked_dir.glob("*.request"))
    assert len(parked) == 2 and "same.request" in parked
    assert not bad.exists()


def test_finalise_never_overwrites_earlier_done_request(tmp_path):
    svc, store, logs = make_svc(tmp_path)
    job = store.create(REQUEST)
    src = svc.active_dir / f"{job['id']}.request"
    src.write_text(REQUEST, encoding="utf-8")
    earlier = svc.done_dir / f"{job['id']}.request"
    earlier.write_text("earlier done request", encoding="utf-8")
    job["status"] = "done"
    job["request_file"] = str(src)

    svc._finalise(job)

    assert earlier.read_text(encoding="utf-8") == "earlier done request"
    assert not src.exists()
    assert job["request_file"] != str(earlier)
    from pathlib import Path
    assert Path(job["request_file"]).read_text(encoding="utf-8") == REQUEST
