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


def _rewrite_lease(tmp_path, **changes):
    """Mutate the sole stored lease in place; value ... deletes the key."""
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    lease = next(j["lease"] for j in state["jobs"] if j.get("lease"))
    for key, value in changes.items():
        if value is ...:
            lease.pop(key, None)
        else:
            lease[key] = value
    state["jobs"][0].pop("max_quiet", None)
    path.write_text(json.dumps(state), encoding="utf-8")
    return lease


_LEGACY_STRIP = dict(
    progress=..., last_progress_ts=..., last_progress_at=...,
    acquired_ts=..., acquired_at=..., max_quiet=..., max_lease_age=...,
    lease_deadline=..., lease_deadline_ts=...)


def test_legacy_lease_no_timestamps_anchors_and_quiet_expires(tmp_path, clock):
    # Pre-tracking lease: neither timestamp present.  The first heartbeat
    # anchors both at now (persisted), so progress-free renewals are then
    # bounded by max_quiet instead of resetting the window every beat.
    store = make_store(tmp_path, clock, max_quiet=50.0, max_lease_age=120.0)
    job_id = store.enqueue("legacy zombie")["job"]["id"]
    lease = claim_one(store)["lease_id"]
    _rewrite_lease(tmp_path, **_LEGACY_STRIP)

    # Adjudicated semantics: acquisition is inferred from the last
    # renewal (lease_until_ts - lease_seconds = claim time here), not
    # granted fresh at first heartbeat, so quiet/age run from then.
    clock.advance(30)
    beat = store.heartbeat(lease)  # first beat: stamps inferred anchor
    assert beat["ok"] is True and beat["lease_deadline"] is not None
    stored = store.job(job_id)["job"]["lease"]
    assert stored["acquired_ts"] == pytest.approx(clock.now - 30)
    assert stored["last_progress_ts"] == pytest.approx(clock.now - 30)
    assert stored["lease_deadline_ts"] == pytest.approx(clock.now + 90)

    clock.advance(15)  # 45s quiet since inferred anchor: inside 50
    assert store.heartbeat(lease)["ok"] is True
    clock.advance(10)  # 55s quiet since inferred anchor: expires
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert store.status()["counts"]["pending"] == 1


def test_legacy_lease_no_timestamps_max_age_caps_progress(tmp_path, clock):
    # Anchoring also gives the legacy lease a max-age deadline: even
    # progressing renewals cannot run past anchor + max_lease_age.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=120.0)
    job_id = store.enqueue("legacy endless")["job"]["id"]
    lease = claim_one(store)["lease_id"]
    _rewrite_lease(tmp_path, **_LEGACY_STRIP)

    clock.advance(30)
    assert store.heartbeat(lease, output_bytes=10)["ok"] is True
    anchor = clock.now
    clock.advance(60)  # t=anchor+60; renewal capped at the deadline
    assert store.heartbeat(lease, output_bytes=20)["ok"] is True
    stored = store.job(job_id)["job"]["lease"]
    assert stored["lease_until_ts"] == pytest.approx(anchor + 120)

    clock.advance(61)  # past anchor + max_lease_age, progress or not
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=30)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" in err.value.message
    assert store.status()["counts"]["pending"] == 1


def test_legacy_lease_missing_acquired_only_still_gets_deadline(
        tmp_path, clock):
    # Partial legacy state: last_progress_ts present, acquired_ts absent.
    # Progressing renewals must still acquire a max-age deadline.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=120.0)
    store.enqueue("partial legacy")
    lease = claim_one(store)["lease_id"]
    _rewrite_lease(tmp_path, acquired_ts=..., acquired_at=...,
                   max_lease_age=..., lease_deadline=...,
                   lease_deadline_ts=...)

    clock.advance(30)
    assert store.heartbeat(lease, output_bytes=10)["ok"] is True
    clock.advance(60)
    assert store.heartbeat(lease, output_bytes=20)["ok"] is True
    clock.advance(61)  # past first-beat anchor + max_lease_age
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=30)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert store.status()["counts"]["pending"] == 1


def test_null_acquired_ts_fails_closed_not_legacy(tmp_path, clock):
    # Explicit JSON null is corrupt state, not a legacy lease: it must
    # expire for re-claim even on a progressing heartbeat.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("null acquired")
    lease = claim_one(store)["lease_id"]
    _rewrite_lease(tmp_path, acquired_ts=None, last_progress_ts=None)
    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=10)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert store.status()["counts"]["pending"] == 1


def test_null_last_progress_ts_fails_closed_not_acquired(tmp_path, clock):
    # Explicit null last_progress_ts must not fall back to acquired_ts
    # (which would grant a fresh quiet window); no progress => lost.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("null progress ts")
    lease = claim_one(store)["lease_id"]
    _rewrite_lease(tmp_path, last_progress_ts=None)
    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "no progress" in err.value.message
    assert store.status()["counts"]["pending"] == 1



# --------------------------------------------------------------------------
# Corrupt stored counters / inflated stored max_lease_age (#232 review
# defects 2 and 4).  Stored state is hand-editable / foreign-writer
# territory: a corrupt counter must never escape heartbeat() as a bare
# ValueError/TypeError/OverflowError/AttributeError (HTTP 500), and a
# stored max_lease_age must never beat the store-level hard cap.
# Decision (reviewer-prescribed): corrupt counters coerce to 0 -- the
# same repair as corrupt stored max_quiet/max_lease_age -- rather than
# fencing the lease; max_quiet/max_lease_age still bound renewal.
# --------------------------------------------------------------------------

def _surgery(tmp_path, mutate):
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    mutate(state)
    path.write_text(json.dumps(state), encoding="utf-8")
    return state


def _leased_lease(state):
    return next(j["lease"] for j in state["jobs"] if j.get("lease"))


@pytest.mark.parametrize("corrupt", [
    "lots", -10, True, 1.5, float("inf"), float("nan"), [1], {"x": 1},
])
def test_corrupt_stored_progress_counters_coerced_not_500(
        tmp_path, clock, corrupt):
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("corrupt counters")
    lease = claim_one(store)["lease_id"]
    _surgery(tmp_path, lambda s: _leased_lease(s).update(
        progress={"state": None, "output_bytes": corrupt, "step": corrupt},
        heartbeats=corrupt))

    clock.advance(10)  # inside max_quiet: progress-free renewal is fine
    beat = store.heartbeat(lease)
    assert beat["ok"] is True
    assert beat["progress"] == {"state": None, "output_bytes": 0, "step": 0}
    assert beat["heartbeats"] == 1
    # The repaired counters are persisted, so real progress counts from 0.
    beat = store.heartbeat(lease, output_bytes=5, step=1)
    assert beat["progress"] == {"state": None, "output_bytes": 5, "step": 1}
    assert beat["heartbeats"] == 2


@pytest.mark.parametrize("corrupt", ["lots", [1], 42, True])
def test_non_dict_stored_progress_coerced_not_500(tmp_path, clock, corrupt):
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("non-dict progress")
    lease = claim_one(store)["lease_id"]
    _surgery(tmp_path, lambda s: _leased_lease(s).update(progress=corrupt))

    clock.advance(10)
    beat = store.heartbeat(lease, output_bytes=5)
    assert beat["ok"] is True
    assert beat["progress"] == {"state": None, "output_bytes": 5, "step": 0}
    assert beat["heartbeats"] == 1


def test_corrupt_stored_progress_state_sanitised_counters_kept(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("corrupt state")
    lease = claim_one(store)["lease_id"]
    _surgery(tmp_path, lambda s: _leased_lease(s).update(
        progress={"state": 123, "output_bytes": 7, "step": 2}))

    clock.advance(10)
    beat = store.heartbeat(lease)
    assert beat["progress"] == {"state": None, "output_bytes": 7, "step": 2}


def test_corrupt_negative_stored_counter_does_not_fabricate_progress(
        tmp_path, clock):
    # max_quiet=0: every renewal needs progress.  Stored output_bytes=-10
    # must not make a report of 0 count as growth.
    store = make_store(tmp_path, clock, max_lease_age=10000.0)
    store.enqueue("strict", max_quiet=0)
    lease = claim_one(store)["lease_id"]
    _surgery(tmp_path, lambda s: _leased_lease(s).update(
        progress={"state": None, "output_bytes": -10, "step": -1}))

    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=0, step=0)
    assert err.value.code == "lease_lost" and err.value.http_status == 409


def test_inflated_stored_max_lease_age_clamped_to_store_cap(tmp_path, clock):
    # Store cap 250 is a hard ceiling: a stored 604800 (7d) must not mint
    # a week, and heartbeat must return/persist the clamped deadline, not
    # the stale stored one.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)
    store.enqueue("inflated cap")
    job = claim_one(store)
    lease = job["lease_id"]
    acquired = clock.now
    _surgery(tmp_path, lambda s: _leased_lease(s).update(
        max_lease_age=604800.0, lease_deadline_ts=acquired + 604800.0,
        lease_deadline="2999-01-01T00:00:00Z"))

    clock.advance(90)
    beat = store.heartbeat(lease, output_bytes=100)
    assert beat["ok"] is True
    assert beat["lease_deadline"] == job["lease_deadline"]  # acquired + 250
    state = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    assert _leased_lease(state)["lease_deadline_ts"] == acquired + 250.0
    assert _leased_lease(state)["lease_deadline"] == job["lease_deadline"]

    clock.advance(90)   # t=+180, still inside the store cap
    assert store.heartbeat(lease, output_bytes=200)["ok"] is True
    clock.advance(90)   # t=+270, past acquired+250 despite stored 604800
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=300)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" in err.value.message
    assert store.status()["counts"]["pending"] == 1


def test_inflated_stored_max_lease_age_sweep_reaps_at_store_cap(
        tmp_path, clock):
    # Same clamp on the _expire() sweep path, with lease_until inflated
    # too: status() past the store cap reaps as max_lease_age.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)
    job_id = store.enqueue("inflated sweep")["job"]["id"]
    claim_one(store)
    acquired = clock.now
    _surgery(tmp_path, lambda s: _leased_lease(s).update(
        max_lease_age=604800.0, lease_until_ts=acquired + 604800.0))

    clock.advance(251)
    assert store.status()["counts"]["pending"] == 1
    history = store.job(job_id)["job"]["history"]
    assert any(e["event"] == "lease_expired"
               and e.get("reason") == "max_lease_age" for e in history)


def test_lowered_store_cap_clamps_existing_lease(tmp_path, clock):
    # Claimed under a 10000s cap; the store is then reconfigured to 250s.
    # The store cap is a hard ceiling, so the existing lease is clamped.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("lowered cap")
    lease = claim_one(store)["lease_id"]
    acquired = clock.now
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=250.0)

    clock.advance(90)
    beat = store.heartbeat(lease, output_bytes=100)
    assert beat["ok"] is True
    state = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    assert _leased_lease(state)["lease_deadline_ts"] == acquired + 250.0

    clock.advance(90)   # t=+180, still inside the lowered cap
    assert store.heartbeat(lease, output_bytes=200)["ok"] is True
    clock.advance(90)   # t=+270, past the lowered cap
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=300)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" in err.value.message


def test_stored_max_lease_age_below_store_cap_still_wins(tmp_path, clock):
    # Clamp is a ceiling, not a floor: a tighter stored cap (250) under a
    # looser store cap (10000) must still fence at 250, never be raised.
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("tighter stored cap")
    lease = claim_one(store)["lease_id"]
    acquired = clock.now
    _surgery(tmp_path, lambda s: _leased_lease(s).update(
        max_lease_age=250.0))

    clock.advance(90)
    beat = store.heartbeat(lease, output_bytes=100)
    assert beat["ok"] is True
    state = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    assert _leased_lease(state)["lease_deadline_ts"] == acquired + 250.0

    clock.advance(90)   # t=+180, still inside the tighter stored cap
    assert store.heartbeat(lease, output_bytes=200)["ok"] is True
    clock.advance(90)   # t=+270, past the tighter stored cap
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=300)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert "max_lease_age" in err.value.message


def test_worker_refuses_incompatible_max_quiet_before_llm(tmp_path, clock):
    # Defect 3: the worker emits no progress, so claiming a job whose
    # max_quiet cannot cover a worst-case LLM call risks mid-call expiry,
    # requeue and repeated paid calls.  It must refuse before the LLM.
    from megacook.remote_queue import RemoteQueueWorker

    class FakeClient:
        def __init__(self, job):
            self.job = job
            self.abandoned = []
            self.finished = []

        def claim(self, node, worker_id, cap=1, accept_models=None):
            return {"job": self.job}

        def heartbeat(self, lease_id, progress=None, **fields):
            return {"ok": True}

        def finish(self, lease_id, **fields):
            self.finished.append((lease_id, fields))
            return {"ok": True}

        def abandon(self, lease_id, reason="abandoned"):
            self.abandoned.append((lease_id, reason))
            return {"ok": True}

    base = {"id": "j-1", "prompt": "work", "lease_id": "l-1",
            "lease_seconds": 120.0, "max_lease_age": 3600.0,
            "max_quiet": 300.0, "attempts": 1}
    for bad in ({"max_quiet": 0}, {"max_quiet": 60.0},
                {"max_quiet": 180.0},  # == llm_timeout: not enough
                {"max_quiet": "soon"}, {"max_quiet": True},
                {"max_quiet": float("nan")}, {"max_lease_age": 60.0}):
        client = FakeClient({**base, **bad})
        worker = RemoteQueueWorker(client, node="laptop", worker_id="w1",
                                   llm_url="http://127.0.0.1:9",
                                   llm_timeout=180.0)
        chats = []
        worker._chat = lambda job: chats.append(job) or {
            "answer": "x", "model": "m", "provider": "p",
            "tokens_in": 1, "tokens_out": 1}
        record = worker.run_once()
        assert chats == [], bad  # LLM never invoked
        assert record["outcome"] == "incompatible_lease", bad
        assert client.abandoned and client.finished == [], bad

    # A compatible job still runs; a corrupt lease_seconds in the claim
    # response must not crash the worker either.
    client = FakeClient({**base, "lease_seconds": "soon"})
    worker = RemoteQueueWorker(client, node="laptop", worker_id="w1",
                               llm_url="http://127.0.0.1:9", llm_timeout=180.0)
    worker._chat = lambda job: {"answer": "x", "model": "m", "provider": "p",
                                "tokens_in": 1, "tokens_out": 1}
    assert worker.run_once()["outcome"] == "done"

    # Integration: a real max_quiet=0 job is abandoned, never run.
    store = make_store(tmp_path, clock)
    store.enqueue("strict job", max_quiet=0)

    class StoreClient(FakeClient):
        def claim(self, node, worker_id, cap=1, accept_models=None):
            return store.claim(node, worker_id, cap=cap,
                               accept_models=accept_models)

        def abandon(self, lease_id, reason="abandoned"):
            return store.abandon(lease_id, reason=reason)

    worker = RemoteQueueWorker(StoreClient(None), node="laptop",
                               worker_id="w1", llm_url="http://127.0.0.1:9")
    chats = []
    worker._chat = lambda job: chats.append(job)
    record = worker.run_once()
    assert chats == [] and record["outcome"] == "incompatible_lease"
    assert store.status()["counts"]["pending"] == 1


def test_caveats_whitespace_state_submit_zero_and_non_dict_body(
        tmp_path, clock, monkeypatch):
    # Review caveats: whitespace progress.state, --max-quiet 0 forwarding,
    # non-dict HTTP body.  The first was a real hole (whitespace variants
    # counted as state-change progress); the other two already held.
    store = make_store(tmp_path, clock, max_lease_age=10000.0)
    store.enqueue("strict", max_quiet=0)
    lease = claim_one(store)["lease_id"]
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, state="   ")
    assert err.value.code == "bad_request" and err.value.http_status == 400
    assert store.heartbeat(lease, state="running")["ok"] is True
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, state=" running ")  # same state, padded
    assert err.value.http_status == 409

    code, payload = handle_store_request(store, "POST", "/queue/heartbeat",
                                         ["not", "a", "dict"])
    assert code == 400 and payload["error"] == "bad_request"

    import megacook.remote_queue as rq
    sent = {}

    class FakeClient:
        def __init__(self, url, token=""):
            pass

        def enqueue(self, prompt, **fields):
            sent.update(fields)
            return {"job": {"id": "j-1"}}

    monkeypatch.setattr(rq, "QueueClient", FakeClient)

    class Args:
        url = "http://127.0.0.1:9"
        token = None
        token_file = None
        prompt = "work"
        prompt_file = None
        json = False
        id = kind = model = max_attempts = max_tokens = None
        idempotency_key = None
        max_quiet = 0

    assert rq._cmd_submit(Args()) == 0
    assert sent == {"max_quiet": 0}  # 0 forwarded, not dropped as falsy


def test_validation_coverage_already_correct_on_6e47c7b(tmp_path, clock):
    # Defect 8 coverage for behaviour that already held on 6e47c7b
    # (passes before and after; not claimed as proof-gate evidence):
    # non-dict progress and nan/inf/bool max_quiet are bad_request.
    store = make_store(tmp_path, clock)
    for bad in (float("nan"), float("inf"), True, "ages"):
        with pytest.raises(QueueError) as err:
            store.enqueue("bad quiet", max_quiet=bad)
        assert err.value.code == "bad_request"
        with pytest.raises(ValueError):
            QueueStore(tmp_path / "q2.json", clock=clock, max_quiet=bad)
    store.enqueue("work")
    lease = claim_one(store)["lease_id"]
    for bad in ("junk", [1], 42):
        with pytest.raises(QueueError) as err:
            store.heartbeat(lease, progress=bad)
        assert err.value.code == "bad_request" and err.value.http_status == 400
    assert store.heartbeat(lease, output_bytes=1)["ok"] is True
