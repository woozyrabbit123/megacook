"""Probes for PR #232 listed defects 2, 3, 5, 6, 7 (comment 8275646796).

These are the defects that had no probe test in the earlier test lane
(3, 5, 7), a non-proving guard (6), or an unprobed half (2: the stale
stored deadline returned by heartbeat).  Defect probes fail at head
6e47c7b0885fc424fb4c1ee6bf08dfd22cc3f1e7; tests named *_guard pass there
by design and must stay green.
"""
import json

import pytest

from megacook.remote_queue import (
    QueueClient, QueueError, QueueStore, RemoteQueueWorker, _timestamp,
    utcnow,
)


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


def make_store(tmp_path, clock, **kwargs):
    kwargs.setdefault("caps", {"max_active": 8,
                               "per_node": {"laptop": 4, "rig": 4},
                               "per_worker": 2})
    kwargs.setdefault("lease_seconds", 100.0)
    return QueueStore(tmp_path / "queue.json", clock=clock, **kwargs)


def claim_one(store, node="laptop", worker="laptop-1"):
    job = store.claim(node, worker)["job"]
    assert job is not None
    return job


def edit_lease(tmp_path, **fields):
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    lease = state["jobs"][0]["lease"]
    lease.update(fields)
    path.write_text(json.dumps(state), encoding="utf-8")
    return lease


def stored_lease(tmp_path):
    state = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    return state["jobs"][0]["lease"]


# --------------------------------------------------------------- defect 5
def test_max_quiet_zero_progress_free_beat_at_last_progress_instant_409(
        tmp_path, clock):
    # now == last_progress_ts (claim instant): 0 > 0 is False at head, so
    # a progress-free renewal slips through despite max_quiet=0 meaning
    # "progress required at every renewal".
    store = make_store(tmp_path, clock, max_lease_age=10000.0)
    store.enqueue("strict job", max_quiet=0)
    lease = claim_one(store)["lease_id"]
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)  # no clock advance, no progress
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "no progress" in err.value.message


def test_max_quiet_zero_progress_at_same_instant_then_repeat_409(
        tmp_path, clock):
    store = make_store(tmp_path, clock, max_lease_age=10000.0)
    store.enqueue("strict job", max_quiet=0)
    lease = claim_one(store)["lease_id"]
    assert store.heartbeat(lease, step=1)["ok"] is True
    # Repeating the same step at the same instant is not progress.
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, step=1)
    assert err.value.http_status == 409


# --------------------------------------------------------------- defect 6
def test_timestamp_bool_returns_fail_closed_default():
    # Distinguishing probe: the earlier guard used lease_until_ts=True,
    # where 1.0 and the default are both expired, so it passed at head
    # without proving anything.  A sentinel default separates them.
    sentinel = -12345.0
    assert _timestamp(True, sentinel) == sentinel
    assert _timestamp(False, sentinel) == sentinel


def test_timestamp_numeric_and_corrupt_guard():
    sentinel = -12345.0
    assert _timestamp(1_800_000_000, sentinel) == 1_800_000_000.0
    assert _timestamp(1.5, sentinel) == 1.5
    assert _timestamp("not-a-time", sentinel) == sentinel
    assert _timestamp(None, sentinel) == sentinel
    assert _timestamp(float("inf"), sentinel) == sentinel
    assert _timestamp(float("nan"), sentinel) == sentinel


# --------------------------------------------------------------- defect 7
def capturing_client():
    client = QueueClient("http://127.0.0.1:9")
    calls = []

    def fake_request(method, path, body=None, timeout=None):
        calls.append((method, path, body))
        return {"ok": True}

    client.request = fake_request
    return client, calls


def test_client_heartbeat_misspelled_flat_key_raises_type_error():
    client, calls = capturing_client()
    with pytest.raises(TypeError):
        client.heartbeat("l-1", steps=2)  # not step=2: must not be dropped
    assert calls == []  # refused locally, nothing sent


def test_client_heartbeat_flat_fields_sent_and_none_omitted_guard():
    client, calls = capturing_client()
    client.heartbeat("l-1", step=2)
    assert calls[-1] == ("POST", "/heartbeat",
                         {"lease_id": "l-1", "step": 2})
    client.heartbeat("l-1", state="building", output_bytes=0, step=0)
    assert calls[-1][2] == {"lease_id": "l-1", "state": "building",
                            "output_bytes": 0, "step": 0}
    client.heartbeat("l-1", progress={"step": 3})
    assert calls[-1][2] == {"lease_id": "l-1", "progress": {"step": 3}}
    client.heartbeat("l-1")
    assert calls[-1][2] == {"lease_id": "l-1"}


# --------------------------------------------------------------- defect 2
def test_heartbeat_returns_computed_deadline_not_stale_stored(
        tmp_path, clock):
    # Stored max_lease_age is correct; only the stored deadline fields
    # are stale/inflated.  Head returns lease["lease_deadline"] verbatim.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)
    store.enqueue("stale deadline job")
    job = claim_one(store)
    acquired = clock.now
    edit_lease(tmp_path,
               lease_deadline_ts=acquired + 9999.0,
               lease_deadline=utcnow(acquired + 9999.0))
    clock.advance(90)
    beat = store.heartbeat(job["lease_id"], output_bytes=1)
    assert beat["lease_deadline"] == utcnow(acquired + 250.0)
    lease = stored_lease(tmp_path)
    assert lease["lease_deadline_ts"] == acquired + 250.0
    assert lease["lease_deadline"] == utcnow(acquired + 250.0)


def test_heartbeat_clamps_inflated_stored_max_lease_age_to_store_cap(
        tmp_path, clock):
    # Inflated persisted max_lease_age (<= 7d MAX, > store cap) must not
    # beat the store cap, and the clamped fields must be persisted.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)
    store.enqueue("inflated age job")
    job = claim_one(store)
    acquired = clock.now
    edit_lease(tmp_path, max_lease_age=10000.0,
               lease_deadline_ts=acquired + 10000.0,
               lease_deadline=utcnow(acquired + 10000.0))
    clock.advance(90)
    beat = store.heartbeat(job["lease_id"], output_bytes=1)
    assert beat["lease_deadline"] == utcnow(acquired + 250.0)
    lease = stored_lease(tmp_path)
    assert lease["max_lease_age"] == 250.0
    assert lease["lease_deadline_ts"] == acquired + 250.0
    assert lease["lease_deadline"] == utcnow(acquired + 250.0)


def test_heartbeat_absurd_future_deadline_does_not_crash_or_report_stale(
        tmp_path, clock):
    # Corrupt far-future acquired_ts: the corrupt-timestamp lane fences
    # the lease outright (deadline -inf) rather than letting heartbeat
    # succeed with an unformattable/None deadline.  Either way it must
    # not crash formatting a deadline or report the stale stored one.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)
    store.enqueue("absurd deadline job")
    job = claim_one(store)
    edit_lease(tmp_path, acquired_ts=1e18)
    with pytest.raises(QueueError) as err:
        store.heartbeat(job["lease_id"], output_bytes=1)
    assert err.value.code == "lease_lost" and err.value.http_status == 409


def test_heartbeat_normal_deadline_unchanged_guard(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)
    store.enqueue("normal job")
    job = claim_one(store)
    clock.advance(90)
    beat = store.heartbeat(job["lease_id"], output_bytes=1)
    assert beat["lease_deadline"] == job["lease_deadline"]
    assert stored_lease(tmp_path)["lease_deadline"] == job["lease_deadline"]


# --------------------------------------------------------------- defect 3
class WorkerFakeClient:
    """Claim returns one job with the given max_quiet; records calls."""

    def __init__(self, max_quiet_marker):
        self.max_quiet_marker = max_quiet_marker
        self.abandoned = []
        self.finished = []
        self.beats = []

    def claim(self, node, worker_id, cap=1, accept_models=None):
        job = {"id": "j-1", "kind": "prompt", "prompt": "work",
               "model": None, "max_tokens": None, "meta": {},
               "attempts": 1, "max_attempts": 3, "lease_id": "l-1",
               "lease_seconds": 120.0, "max_lease_age": 3600.0}
        if self.max_quiet_marker != "missing":
            job["max_quiet"] = self.max_quiet_marker
        return {"job": job, "queue": {}}

    def heartbeat(self, lease_id, progress=None, **fields):
        self.beats.append(lease_id)
        return {"ok": True}

    def finish(self, lease_id, **fields):
        self.finished.append((lease_id, fields))
        return {"ok": True}

    def abandon(self, lease_id, reason="abandoned"):
        self.abandoned.append((lease_id, reason))
        return {"ok": True, "requeued": True}


def run_worker(max_quiet_marker, llm_timeout=10.0):
    client = WorkerFakeClient(max_quiet_marker)
    worker = RemoteQueueWorker(client, node="laptop", worker_id="w1",
                               llm_url="http://127.0.0.1:9", model="m",
                               llm_timeout=llm_timeout)
    chat_calls = []

    def fake_chat(job):
        chat_calls.append(job["id"])
        return {"answer": "a", "model": "m", "provider": "p",
                "tokens_in": 1, "tokens_out": 1}

    worker._chat = fake_chat
    record = worker.run_once()
    return client, chat_calls, record


@pytest.mark.parametrize("max_quiet", [0, 0.0, 5.0, 10.0])
def test_worker_refuses_max_quiet_not_covering_llm_timeout_before_llm(
        max_quiet):
    # This worker emits no progress during its blocking LLM call, so a
    # quiet window that does not cover llm_timeout risks a mid-call
    # no_progress 409, requeue and a repeated paid call.
    client, chat_calls, record = run_worker(max_quiet, llm_timeout=10.0)
    assert chat_calls == []  # LLM never invoked: no paid call
    assert client.finished == []
    assert len(client.abandoned) == 1
    assert client.abandoned[0][0] == "l-1"
    assert "max_quiet" in client.abandoned[0][1]
    assert record["claimed"] is True
    assert record["outcome"] == "incompatible_lease"


@pytest.mark.parametrize("max_quiet", ["ages", True,
                                       float("nan"), float("inf"), -1])
def test_worker_refuses_unprovable_max_quiet_before_llm(max_quiet):
    # Corrupt max_quiet cannot prove the quiet window covers the call;
    # fail closed before spending on the LLM.
    client, chat_calls, record = run_worker(max_quiet, llm_timeout=10.0)
    assert chat_calls == []
    assert len(client.abandoned) == 1
    assert record["outcome"] == "incompatible_lease"


@pytest.mark.parametrize("max_quiet", ["missing", None])
def test_worker_accepts_absent_max_quiet_old_server_guard(max_quiet):
    # A claim response without max_quiet is an older server with no
    # progress gate at all (heartbeat renews unconditionally), so the
    # job may run; only a present-but-corrupt/too-small value refuses.
    client, chat_calls, record = run_worker(max_quiet, llm_timeout=10.0)
    assert chat_calls == ["j-1"]
    assert client.abandoned == []
    assert record["outcome"] == "done"


def test_worker_runs_job_whose_max_quiet_covers_llm_timeout_guard():
    client, chat_calls, record = run_worker(300.0, llm_timeout=10.0)
    assert chat_calls == ["j-1"]
    assert client.abandoned == []
    assert record["outcome"] == "done"
