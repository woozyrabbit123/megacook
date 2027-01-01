"""Leases that can't be kept alive by a zombie.

heartbeat() used to renew a lease forever: no maximum age, no progress
check, so a stuck job whose heartbeat thread was still running was never
reclaimed.  Renewal is now progress-gated (state change / output_bytes
growing / step growing, or still inside the job's max_quiet window) and
capped by max_lease_age, after which the lease must be re-claimed.
"""
import json

import pytest

from megacook.remote_queue import (
    QueueError, QueueStore, handle_store_request,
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


def test_heartbeat_without_progress_loses_lease_after_max_quiet(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    job_id = store.enqueue("stuck job")["job"]["id"]
    lease = claim_one(store)["lease_id"]

    clock.advance(90)  # inside max_quiet: progress-free renewal still ok
    assert store.heartbeat(lease)["ok"] is True

    clock.advance(90)  # 180s since claim/last progress > max_quiet=150
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "no progress" in err.value.message

    # The lease is lost immediately, not at lease_until: job is pending
    # again and the zombie can neither heartbeat nor finish it.
    assert store.status()["counts"]["pending"] == 1
    history = store.job(job_id)["job"]["history"]
    assert any(e["event"] == "lease_expired" and e.get("reason") == "no_progress"
               for e in history)
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="zombie answer")
    assert err.value.http_status == 409


def test_max_quiet_zero_requires_progress_at_every_renewal(tmp_path, clock):
    store = make_store(tmp_path, clock, max_lease_age=10000.0)
    store.enqueue("strict job", max_quiet=0)
    lease = claim_one(store)["lease_id"]
    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)
    assert err.value.http_status == 409

    # The same job re-claimed: progress at every renewal keeps it.
    lease = claim_one(store, "rig", "rig-1")["lease_id"]
    for step in (1, 2, 3):
        clock.advance(90)
        assert store.heartbeat(lease, progress={"step": step})["ok"] is True
    # Repeating the same step is not progress.
    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, progress={"step": 3})
    assert err.value.http_status == 409


def test_legit_long_build_with_growing_output_keeps_lease(tmp_path, clock):
    # Store default quiet window is short; the job declares a long one.
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    store.enqueue("long build", max_quiet=1000.0)
    job = claim_one(store)
    assert job["max_quiet"] == 1000.0
    lease = job["lease_id"]

    output = 0
    for _ in range(10):  # 900s of build, output growing: well past the
        clock.advance(90)  # store default max_quiet, inside the declared one
        output += 4096
        beat = store.heartbeat(lease, progress={"output_bytes": output,
                                                "state": "building"})
        assert beat["ok"] is True
        assert beat["progress"]["output_bytes"] == output

    # A quiet stretch inside the declared window is fine too...
    for _ in range(5):
        clock.advance(90)
        assert store.heartbeat(lease)["ok"] is True
    # ...and fresh output after it resets the quiet clock.
    clock.advance(90)
    assert store.heartbeat(lease, output_bytes=output + 1)["ok"] is True
    assert store.finish(lease, outcome="done", answer="built")["ok"] is True


def test_state_change_is_progress_but_repeating_it_is_not(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    store.enqueue("phases")
    lease = claim_one(store)["lease_id"]
    clock.advance(90)
    assert store.heartbeat(lease, state="compiling")["ok"] is True
    clock.advance(90)  # 90s quiet, inside window
    assert store.heartbeat(lease, state="compiling")["ok"] is True
    clock.advance(90)  # 180s since the state change: no new progress
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, state="compiling")
    assert err.value.http_status == 409


def test_max_lease_age_forces_reclaim_despite_progress(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    job_id = store.enqueue("endless job")["job"]["id"]
    job = claim_one(store)
    assert job["max_lease_age"] == 250.0
    lease = job["lease_id"]

    output = 0
    for _ in range(2):  # t=90, t=180: progressing renewals succeed
        clock.advance(90)
        output += 100
        assert store.heartbeat(lease, output_bytes=output)["ok"] is True
    clock.advance(60)  # t=240, still inside the age cap
    output += 100
    beat = store.heartbeat(lease, output_bytes=output)
    assert beat["ok"] is True
    # Renewal is capped at the max-age deadline, not now + lease_seconds.
    lease_until = store.job(job_id)["job"]["lease"]["lease_until_ts"]
    assert lease_until == pytest.approx(clock.now + 10)

    clock.advance(11)  # t=251 > max_lease_age, however much progress
    output += 100
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=output)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" in err.value.message
    assert store.status()["counts"]["pending"] == 1

    # Re-claim succeeds and gets a fresh age budget.
    reclaimed = claim_one(store, "rig", "rig-1")
    assert reclaimed["id"] == job_id and reclaimed["attempts"] == 2
    clock.advance(90)
    assert store.heartbeat(reclaimed["lease_id"], output_bytes=1)["ok"] is True


def test_expired_lease_cannot_finish_409(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("slow job")
    lease = claim_one(store)["lease_id"]
    clock.advance(251)  # past max age (and past the capped lease_until)
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="too late")
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert store.status()["counts"]["pending"] == 1

    # Same over HTTP: finish on the expired lease answers 409, not 200.
    code, payload = handle_store_request(
        store, "POST", "/queue/finish",
        {"lease_id": lease, "outcome": "done", "answer": "too late"})
    assert code == 409 and payload["error"] == "lease_lost"


def test_reclaim_after_no_progress_expiry_succeeds_exactly_once(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    job_id = store.enqueue("one job")["job"]["id"]
    zombie = claim_one(store)["lease_id"]
    clock.advance(90)
    assert store.heartbeat(zombie)["ok"] is True
    clock.advance(90)
    with pytest.raises(QueueError):
        store.heartbeat(zombie)  # no progress past max_quiet: lease lost

    first = store.claim("rig", "rig-1")["job"]
    second = store.claim("laptop", "laptop-2")["job"]
    assert first is not None and first["id"] == job_id
    assert first["attempts"] == 2 and first["lease_id"] != zombie
    assert second is None  # exactly one reclaim wins

    # The zombie is fenced off and the new lease is intact.
    with pytest.raises(QueueError) as err:
        store.heartbeat(zombie, output_bytes=999)
    assert err.value.http_status == 409
    clock.advance(30)
    assert store.heartbeat(first["lease_id"], output_bytes=10)["ok"] is True
    assert store.finish(first["lease_id"], outcome="done",
                        answer="reclaimed")["ok"] is True


def test_http_heartbeat_progress_and_no_progress_409(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    code, payload = handle_store_request(
        store, "POST", "/queue/enqueue",
        {"prompt": "http job", "max_quiet": 150})
    assert code == 201
    code, payload = handle_store_request(
        store, "POST", "/queue/claim", {"node": "laptop", "worker_id": "laptop-1"})
    lease = payload["job"]["lease_id"]

    clock.advance(90)
    code, payload = handle_store_request(
        store, "POST", "/queue/heartbeat",
        {"lease_id": lease, "progress": {"output_bytes": 512}})
    assert code == 200 and payload["ok"] is True

    clock.advance(90)  # quiet 90s: still inside max_quiet
    code, _ = handle_store_request(store, "POST", "/queue/heartbeat",
                                   {"lease_id": lease})
    assert code == 200

    clock.advance(90)  # quiet 180s > max_quiet: renewal refused
    code, payload = handle_store_request(store, "POST", "/queue/heartbeat",
                                         {"lease_id": lease})
    assert code == 409 and payload["error"] == "lease_lost"
    assert store.status()["counts"]["pending"] == 1


def test_progress_and_quiet_validation(tmp_path, clock):
    store = make_store(tmp_path, clock)
    with pytest.raises(QueueError) as err:
        store.enqueue("bad quiet", max_quiet=-1)
    assert err.value.code == "bad_request"
    with pytest.raises(QueueError):
        store.enqueue("bad quiet", max_quiet=10 ** 9)
    with pytest.raises(QueueError):
        store.enqueue("bad quiet", max_quiet="ages")

    store.enqueue("work")
    lease = claim_one(store)["lease_id"]
    for bad in ({"output_bytes": -1}, {"step": True}, {"state": "x" * 65},
                {"tokens": 5}):
        with pytest.raises(QueueError) as err:
            store.heartbeat(lease, progress=bad)
        assert err.value.code == "bad_request" and err.value.http_status == 400
    # A rejected report does not lose the lease.
    assert store.heartbeat(lease, output_bytes=1)["ok"] is True


def test_store_config_via_caps_and_validation(tmp_path, clock):
    store = QueueStore(tmp_path / "q.json", clock=clock,
                       caps={"max_lease_age": 500, "max_quiet": 60})
    assert store.max_lease_age == 500.0 and store.max_quiet == 60.0
    status = store.status()
    assert status["max_lease_age"] == 500.0 and status["max_quiet"] == 60.0
    with pytest.raises(ValueError):
        QueueStore(tmp_path / "q2.json", clock=clock, max_lease_age=0)
    with pytest.raises(ValueError):
        QueueStore(tmp_path / "q3.json", clock=clock, max_quiet=-5)


def test_legacy_lease_without_progress_fields_still_renews(tmp_path, clock):
    # A state file written before progress tracking: lease has none of the
    # new fields.  Defaults apply and a progress report starts tracking.
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    store.enqueue("legacy job")
    lease = claim_one(store)["lease_id"]
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    for key in ("progress", "last_progress_ts", "last_progress_at",
                "max_quiet", "max_lease_age", "lease_deadline",
                "lease_deadline_ts"):
        state["jobs"][0]["lease"].pop(key, None)
    state["jobs"][0].pop("max_quiet", None)
    path.write_text(json.dumps(state), encoding="utf-8")

    clock.advance(90)
    beat = store.heartbeat(lease, output_bytes=10)
    assert beat["ok"] is True and beat["progress"]["output_bytes"] == 10


def test_huge_int_seconds_is_bad_request_not_overflow(tmp_path, clock):
    store = make_store(tmp_path, clock)
    with pytest.raises(QueueError) as err:
        store.enqueue("x", max_quiet=10 ** 400)
    assert err.value.code == "bad_request" and err.value.http_status == 400
    code, payload = handle_store_request(
        store, "POST", "/queue/enqueue",
        {"prompt": "x", "max_quiet": 10 ** 400})
    assert code == 400 and payload["error"] == "bad_request"
    with pytest.raises(ValueError):
        QueueStore(tmp_path / "q2.json", clock=clock, max_lease_age=10 ** 400)
    with pytest.raises(ValueError):
        QueueStore(tmp_path / "q3.json", clock=clock, max_quiet=10 ** 400)

    # Corrupt stored timestamps fail closed (lease expires for re-claim),
    # never OverflowError and never immortality.
    store.enqueue("corrupt until")
    claim_one(store)
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["jobs"][0]["lease"]["lease_until_ts"] = 10 ** 400
    path.write_text(json.dumps(state), encoding="utf-8")
    assert store.status()["counts"]["pending"] == 1

    store.enqueue("corrupt acquired")
    lease = claim_one(store)["lease_id"]
    state = json.loads(path.read_text(encoding="utf-8"))
    for job in state["jobs"]:
        if job.get("lease"):
            job["lease"]["acquired_ts"] = 10 ** 400
            job["lease"]["last_progress_ts"] = 10 ** 400
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)
    assert err.value.code == "lease_lost" and err.value.http_status == 409


def test_worker_heartbeat_reports_no_fabricated_progress():
    from megacook.remote_queue import RemoteQueueWorker

    calls = []

    class FakeClient:
        def heartbeat(self, *args, **kwargs):
            calls.append((args, kwargs))
            return {"ok": True}

    class FakeStop:
        def __init__(self):
            self.waits = 0

        def wait(self, interval):
            self.waits += 1
            return self.waits > 1  # run one beat, then stop

    worker = RemoteQueueWorker(FakeClient(), node="laptop", worker_id="w1",
                               llm_url="http://127.0.0.1:9")
    state = {}
    worker._heartbeat_loop("l-1", 0.01, FakeStop(), state)
    assert calls == [(("l-1",), {})]  # no progress kwarg at all
    assert state.get("beats") == 1 and "lost" not in state


def test_reap_at_max_lease_age_records_reason(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    job_id = store.enqueue("capped job")["job"]["id"]
    lease = claim_one(store)["lease_id"]  # lease_seconds=100, deadline=+250
    output = 0
    for advance in (90, 90, 60):  # t=90, 180, 240; until capped at +250
        clock.advance(advance)
        output += 100
        assert store.heartbeat(lease, output_bytes=output)["ok"] is True
    clock.advance(11)  # t=251, past deadline; sweep via status()
    assert store.status()["counts"]["pending"] == 1
    history = store.job(job_id)["job"]["history"]
    assert any(e["event"] == "lease_expired"
               and e.get("reason") == "max_lease_age" for e in history)


def test_long_expired_unrenewed_lease_reason_is_lease_expired(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    job_id = store.enqueue("abandoned job")["job"]["id"]
    lease = claim_one(store)["lease_id"]  # until=+100, deadline=+250
    clock.advance(251)  # died unrenewed at +100, long before the deadline
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="too late")
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" not in err.value.message
    history = store.job(job_id)["job"]["history"]
    assert any(e["event"] == "lease_expired"
               and e.get("reason") == "lease_expired" for e in history)
    assert not any(e.get("reason") == "max_lease_age" for e in history)


def test_long_expired_unrenewed_lease_heartbeat_reason_is_lease_expired(
        tmp_path, clock):
    # Mirror of the finish case for the heartbeat path (_active_lease
    # serves both).
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    job_id = store.enqueue("abandoned job")["job"]["id"]
    lease = claim_one(store)["lease_id"]  # until=+100, deadline=+250
    clock.advance(251)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=999)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" not in err.value.message
    history = store.job(job_id)["job"]["history"]
    assert any(e["event"] == "lease_expired"
               and e.get("reason") == "lease_expired" for e in history)
