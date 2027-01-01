"""PR #232 worker-side heartbeat race regressions.

Two defects (see run2/pr232-tests/REPORT.md probes 11-12, measured
13F/16P in run2/pr232-tests-run/):

1. ``_heartbeat_loop`` caught only ``QueueClientError``; any other error
   killed the heartbeat thread silently, ``hb_state`` stayed clean, and
   the worker kept running (and could finish) a job whose lease would
   expire and be re-claimed -- duplicate execution.
2. ``run_once`` joined the heartbeat thread with ``timeout=2.0`` while
   the queue client timeout is 15s, then checked ``lost`` and called
   ``finish()`` even with a beat still in flight -- it could finish on
   a lease that beat was about to learn is lost/reclaimed.
"""
import threading

import pytest

from megacook.remote_queue import QueueClientError, RemoteQueueWorker


def _worker(client):
    return RemoteQueueWorker(client, node="laptop", worker_id="w1",
                             llm_url="http://127.0.0.1:9")


@pytest.mark.parametrize("exc", [RuntimeError("boom"), ValueError("bad"),
                                 OSError("socket gone"), TypeError("bug")])
def test_worker_heartbeat_loop_records_non_client_error_as_lost(exc):
    class ExplodingClient:
        def heartbeat(self, lease_id):
            raise exc

    class FakeStop:
        def wait(self, interval):
            return False

    worker = _worker(ExplodingClient())
    state = {}
    worker._heartbeat_loop("l-1", 0.01, FakeStop(), state)  # must not raise
    assert state.get("lost") is True
    assert state.get("beats", 0) == 0
    assert type(exc).__name__ in state.get("error", "")


def test_worker_heartbeat_loop_client_error_still_lost_guard():
    class LostClient:
        def heartbeat(self, lease_id):
            raise QueueClientError(409, "lease gone")

    class FakeStop:
        def wait(self, interval):
            return False

    state = {}
    _worker(LostClient())._heartbeat_loop("l-1", 0.01, FakeStop(), state)
    assert state.get("lost") is True
    assert state.get("error") == "heartbeat: lease gone"


class _BlockingHeartbeatClient:
    """Heartbeat blocks until released, then returns/raises as configured."""

    def __init__(self, *, timeout=None, release_exc=None):
        if timeout is not None:
            self.timeout = timeout
        self.release_exc = release_exc
        self.hb_entered = threading.Event()
        self.hb_release = threading.Event()
        self.finish_called = threading.Event()
        self.abandon_called = threading.Event()

    def claim(self, node, worker_id, cap=1, accept_models=None):
        return {"job": {"id": "j-1", "prompt": "x", "lease_id": "l-1",
                        "lease_seconds": 3.0, "attempts": 1,
                        "max_quiet": 10000.0}}

    def heartbeat(self, lease_id):
        self.hb_entered.set()
        self.hb_release.wait(timeout=30)
        if self.release_exc is not None:
            raise self.release_exc
        return {"ok": True}

    def finish(self, lease_id, **fields):
        self.finish_called.set()
        return {"ok": True}

    def abandon(self, lease_id, reason="abandoned"):
        self.abandon_called.set()
        return {"ok": True}


def _run_blocked(client):
    worker = _worker(client)
    worker._chat = lambda job: (client.hb_entered.wait(timeout=10),
                                {"answer": "a", "model": "m",
                                 "provider": "p", "tokens_in": 0,
                                 "tokens_out": 0})[1]
    record = {}
    runner = threading.Thread(
        target=lambda: record.update(worker.run_once()), daemon=True)
    runner.start()
    return record, runner


def test_worker_does_not_finish_while_heartbeat_in_flight():
    client = _BlockingHeartbeatClient()
    record, runner = _run_blocked(client)
    try:
        # Head: join(2.0) expires, finish fires while the beat is blocked.
        # Fixed: finish waits for the beat to settle first.
        assert not client.finish_called.wait(timeout=4.0), \
            "finish called while heartbeat still in flight"
    finally:
        client.hb_release.set()
        runner.join(timeout=10)
    assert not runner.is_alive()
    assert record.get("outcome") == "done" and client.finish_called.is_set()


def test_worker_discards_when_in_flight_heartbeat_learns_lease_lost():
    client = _BlockingHeartbeatClient(
        release_exc=QueueClientError(409, "lease reclaimed"))
    record, runner = _run_blocked(client)
    try:
        assert not client.finish_called.wait(timeout=4.0), \
            "finish called while heartbeat still in flight"
    finally:
        client.hb_release.set()
        runner.join(timeout=10)
    assert not runner.is_alive()
    assert record.get("outcome") == "lease_lost"
    assert not client.finish_called.is_set()


def test_worker_discards_when_in_flight_heartbeat_raises_non_client_error():
    client = _BlockingHeartbeatClient(release_exc=RuntimeError("boom"))
    record, runner = _run_blocked(client)
    try:
        assert not client.finish_called.wait(timeout=4.0), \
            "finish called while heartbeat still in flight"
    finally:
        client.hb_release.set()
        runner.join(timeout=10)
    assert not runner.is_alive()
    assert record.get("outcome") == "lease_lost"
    assert not client.finish_called.is_set()


def test_worker_discards_instead_of_finishing_when_heartbeat_never_settles():
    # A heartbeat that outlives the client timeout (+ grace) must fail
    # closed: discard the result, never finish, and do not hang the
    # worker forever on a stuck/dripping connection.
    client = _BlockingHeartbeatClient(timeout=0.05)
    record, runner = _run_blocked(client)
    try:
        runner.join(timeout=15)
        assert not runner.is_alive(), "run_once hung on stuck heartbeat"
        assert record.get("outcome") == "lease_lost"
        assert not client.finish_called.is_set()
    finally:
        client.hb_release.set()
        runner.join(timeout=10)

def test_join_heartbeat_huge_int_client_timeout_does_not_crash():
    # float(10**400) raises OverflowError, not ValueError: the defensive
    # timeout read must fall back to the default, not kill run_once.
    class HugeTimeoutClient:
        timeout = 10 ** 400

    worker = _worker(HugeTimeoutClient())
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join(timeout=5)
    assert worker._join_heartbeat(thread) is True

