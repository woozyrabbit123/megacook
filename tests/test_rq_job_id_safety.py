"""Regression tests for remote_queue job_id path traversal and record permissions.

QueueStore.enqueue used to accept arbitrary job ids (bounded only by length)
and RemoteQueueWorker._write_record joined the id straight into out_dir and
wrote it with plain open(..., "w"), so job_id="../escaped" wrote an answer
record outside out_dir with umask-derived 0644 permissions while queue state
is deliberately 0600.
"""
import json
import os
import stat

import pytest

from megacook.remote_queue import QueueError, QueueStore, RemoteQueueWorker


class FakeClient:
    def __init__(self, store):
        self.store = store

    def claim(self, node, worker_id, cap=1, accept_models=None):
        return self.store.claim(node, worker_id, cap=cap, accept_models=accept_models)

    def heartbeat(self, lease_id, progress=None, *, state=None,
                  output_bytes=None, step=None):
        return self.store.heartbeat(lease_id, progress=progress, state=state,
                                    output_bytes=output_bytes, step=step)

    def finish(self, lease_id, **fields):
        return self.store.finish(lease_id, **fields)

    def abandon(self, lease_id, reason="abandoned"):
        return self.store.abandon(lease_id, reason=reason)


def make_worker(store, out_dir, log=None):
    worker = RemoteQueueWorker(FakeClient(store), node="n", worker_id="w",
                               llm_url="http://127.0.0.1:9", model="m",
                               out_dir=str(out_dir), log=log)
    worker._chat = lambda job: {"answer": "secret answer", "model": "m",
                                "provider": "p", "tokens_in": 1, "tokens_out": 1}
    return worker


@pytest.mark.parametrize("bad_id", [
    "../escaped", "..", ".", "a/b", "a\\b", "/etc/passwd", "j/../x",
    "..foo", "foo..bar", "-leading", "_leading", "with space", "j\nid",
    "j-safe\n", "a\x00b",
])
def test_enqueue_rejects_unsafe_job_ids(tmp_path, bad_id):
    store = QueueStore(tmp_path / "queue.json")
    with pytest.raises(QueueError) as err:
        store.enqueue("hello", job_id=bad_id)
    assert err.value.code == "bad_request"
    assert store.status()["counts"]["total"] == 0


def test_enqueue_accepts_safe_job_ids(tmp_path):
    store = QueueStore(tmp_path / "queue.json")
    for job_id in ("j-fixed", "j-priv", "job_1.2", "a" * 128):
        res = store.enqueue("hello", job_id=job_id)
        assert res["job"]["id"] == job_id


def test_repro_path_traversal_job_id_refused_and_never_written_outside(tmp_path):
    old_umask = os.umask(0o022)
    try:
        out_dir = tmp_path / "out"
        store = QueueStore(tmp_path / "queue.json")
        with pytest.raises(QueueError):
            store.enqueue("hello", job_id="../escaped")
        worker = make_worker(store, out_dir)
        rec = worker.run_once()
        assert rec["claimed"] is False
        assert not (tmp_path / "escaped.json").exists()
    finally:
        os.umask(old_umask)


def test_write_record_defensively_refuses_traversal(tmp_path):
    store = QueueStore(tmp_path / "queue.json")
    worker = make_worker(store, tmp_path / "out")
    for bad in ("../escaped", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            worker._write_record({"job_id": bad, "answer": "secret"})
    assert not (tmp_path / "escaped.json").exists()


def test_write_record_refuses_symlink_escape(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    victim = tmp_path / "victim.json"
    (out_dir / "j-link.json").symlink_to(victim)
    store = QueueStore(tmp_path / "queue.json")
    worker = make_worker(store, out_dir)
    with pytest.raises(ValueError):
        worker._write_record({"job_id": "j-link", "answer": "secret"})
    assert not victim.exists()


def test_worker_record_is_0600_and_inside_out_dir(tmp_path):
    old_umask = os.umask(0o022)
    try:
        out_dir = tmp_path / "out"
        store = QueueStore(tmp_path / "queue.json")
        store.enqueue("hello", job_id="j-safe")
        worker = make_worker(store, out_dir)
        rec = worker.run_once()
        assert rec["outcome"] == "done"
        path = out_dir / "j-safe.json"
        assert path.exists()
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert json.loads(path.read_text(encoding="utf-8"))["answer"] == "secret answer"
        assert sorted(p.name for p in out_dir.iterdir()) == ["j-safe.json"]

        os.chmod(path, 0o664)
        worker._write_record({"job_id": "j-safe", "answer": "second"})
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    finally:
        os.umask(old_umask)


def test_worker_defends_against_legacy_unsafe_id_in_state(tmp_path):
    """Even if an existing queue state holds a traversal id (pre-fix data),
    the worker must not write outside out_dir or crash."""
    old_umask = os.umask(0o022)
    try:
        out_dir = tmp_path / "out"
        store = QueueStore(tmp_path / "queue.json")
        store.enqueue("hello", job_id="j-legacy")
        with store._transaction() as state:
            state["jobs"][0]["id"] = "../escaped"
        worker = make_worker(store, out_dir)
        rec = worker.run_once()
        assert rec["claimed"] is True
        assert rec["outcome"] == "done"
        assert not (tmp_path / "escaped.json").exists()
        assert not out_dir.exists() or list(out_dir.iterdir()) == []
    finally:
        os.umask(old_umask)


def test_record_write_failure_does_not_kill_worker(tmp_path):
    out_dir = tmp_path / "out"
    store = QueueStore(tmp_path / "queue.json")
    store.enqueue("hello", job_id="j-writefail")
    events = []
    worker = make_worker(store, out_dir, log=events.append)

    def boom(record):
        raise OSError("disk full")

    worker._write_record = boom
    rec = worker.run_once()
    assert rec["claimed"] is True
    assert rec["outcome"] == "done"
    assert any("record_failed" in line for line in events)


def test_symlinked_out_dir_still_works(tmp_path):
    real_dir = tmp_path / "real_out"
    real_dir.mkdir()
    link = tmp_path / "out_link"
    link.symlink_to(real_dir)
    store = QueueStore(tmp_path / "queue.json")
    store.enqueue("hello", job_id="j-linkdir")
    worker = make_worker(store, link)
    rec = worker.run_once()
    assert rec["outcome"] == "done"
    path = real_dir / "j-linkdir.json"
    assert path.exists()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
