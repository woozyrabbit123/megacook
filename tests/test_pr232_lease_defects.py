"""PR #232 defect probes: legacy expiry, corrupt timestamps, races, fencing.

Target head: 6e47c7b0885fc424fb4c1ee6bf08dfd22cc3f1e7
(megacook/remote_queue.py + tests/test_lease_progress_heartbeat.py).

Design rule: a probe FAILS on the target head iff the defect is present,
and passes under either fail-closed fix (expire legacy/corrupt leases) or
stamp-and-cap fix (stamp acquired/last-progress on first sight, then apply
the normal max_quiet / max_lease_age caps).  Guard tests are labelled as
such: they are expected to PASS on the head and exist to stop a fix from
breaking fencing / exactly-one-claim while closing the holes.

No network, no sleeps except the bounded worker-join probe (events +
timeouts everywhere).  State-file surgery mirrors the existing legacy /
corrupt tests in test_lease_progress_heartbeat.py.
"""
import json
import threading

import pytest

from megacook.remote_queue import QueueError, QueueStore, RemoteQueueWorker

LEGACY_STRIP = ("acquired_ts", "acquired_at", "progress", "last_progress_ts",
                "last_progress_at", "max_quiet", "max_lease_age",
                "lease_deadline", "lease_deadline_ts")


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
                               "per_worker": 4})
    kwargs.setdefault("lease_seconds", 100.0)
    return QueueStore(tmp_path / "queue.json", clock=clock, **kwargs)


def claim_one(store, node="laptop", worker="laptop-1"):
    job = store.claim(node, worker)["job"]
    assert job is not None
    return job


def surgery(tmp_path, mutate):
    """Rewrite the state file in place; mutate(state) edits the dict."""
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    mutate(state)
    path.write_text(json.dumps(state), encoding="utf-8")
    return state


def leased_job(state):
    return next(j for j in state["jobs"] if j.get("lease"))


def make_legacy(tmp_path, **lease_overrides):
    def mutate(state):
        lease = leased_job(state)["lease"]
        for key in LEGACY_STRIP:
            lease.pop(key, None)
        leased_job(state).pop("max_quiet", None)
        lease.update(lease_overrides)
    surgery(tmp_path, mutate)


# --------------------------------------------------------------------------
# 1. Legacy expiry (HIGH): no acquired_ts -> _lease_deadline() is None and
#    heartbeat() sets last_progress_ts = now on EVERY beat, so neither
#    max_lease_age nor max_quiet can ever fire.  A pre-upgrade zombie
#    heartbeat thread keeps the lease forever; the job never reclaims.
# --------------------------------------------------------------------------

def test_legacy_lease_cannot_heartbeat_forever_past_max_lease_age(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("legacy zombie")
    lease = claim_one(store)["lease_id"]
    make_legacy(tmp_path)

    lost_at = None
    for beat in range(1, 11):  # progress beats every 90s, to t=+900
        clock.advance(90)
        try:
            store.heartbeat(lease, output_bytes=beat * 100)
        except QueueError as err:
            assert err.code == "lease_lost" and err.http_status == 409
            lost_at = beat * 90
            break
    # Expire-immediately and stamp-on-first-sight (cap = first beat + 250)
    # both lose the lease well before +900; uncapped renewal never does.
    assert lost_at is not None and lost_at <= 450
    assert store.status()["counts"]["pending"] == 1


def test_legacy_lease_quiet_clock_does_not_reset_every_heartbeat(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    store.enqueue("legacy quiet zombie")
    lease = claim_one(store)["lease_id"]
    make_legacy(tmp_path)

    lost_at = None
    for beat in range(1, 7):  # NO progress, beats every 90s, to t=+540
        clock.advance(90)
        try:
            store.heartbeat(lease)
        except QueueError as err:
            assert err.http_status == 409
            lost_at = beat * 90
            break
    # Stamp-on-first-sight: quiet runs from +90, so loss by +270.
    # Head: last_progress_ts defaults to now on every beat -> never lost.
    assert lost_at is not None and lost_at <= 360


def test_legacy_lease_far_future_until_is_reaped(tmp_path, clock):
    # Missing acquired_ts + a lease_until_ts no claim could have written
    # (clock skew / corrupt legacy row): nothing bounds this lease, a
    # status/claim sweep must not leave it leased for years.
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("legacy far future")
    claim_one(store)
    make_legacy(tmp_path, lease_until_ts=clock.now + 10 * 365 * 86400.0)

    clock.advance(251)  # past max_lease_age from any plausible acquisition
    counts = store.status()["counts"]
    assert counts["leased"] == 0 and counts["pending"] == 1


def test_legacy_lease_finish_after_max_age_is_fenced(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("legacy late finish")
    lease = claim_one(store)["lease_id"]
    make_legacy(tmp_path, lease_until_ts=clock.now + 10 * 365 * 86400.0)

    clock.advance(251)
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="zombie answer")
    assert err.value.code == "lease_lost" and err.value.http_status == 409


# --------------------------------------------------------------------------
# 2. Corrupt timestamps: fail closed, never immortal, never a 500/poison.
# --------------------------------------------------------------------------

def test_future_acquired_ts_does_not_extend_max_lease_age(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("future acquired")
    lease = claim_one(store)["lease_id"]
    surgery(tmp_path, lambda s: leased_job(s)["lease"].update(
        acquired_ts=clock.now + 10 * 365 * 86400.0))

    lost = False
    for beat in range(1, 8):  # progressing beats to t=+630
        clock.advance(90)
        try:
            store.heartbeat(lease, output_bytes=beat * 100)
        except QueueError:
            lost = True
            break
    assert lost, "future acquired_ts granted a decade of lease age"


def test_huge_last_seen_ts_does_not_poison_every_transaction(tmp_path, clock):
    store = make_store(tmp_path, clock)
    store.enqueue("poisoned clock")
    claim_one(store)
    surgery(tmp_path, lambda s: s.update(last_seen_ts=1e18))

    # Must degrade (expire/repair), not raise OverflowError from utcnow()
    # and persist the poison via _transaction's finally-save forever.
    assert store.status()["ok"] is True
    assert store.status()["ok"] is True
    assert store.enqueue("still alive")["duplicate"] is False


def test_corrupt_last_seen_ts_does_not_revive_expired_lease(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=10000.0)
    store.enqueue("revival")
    lease = claim_one(store)["lease_id"]  # lease_until = t0+100
    start = clock.now
    clock.advance(200)  # lease really expired at t0+100; no sweep yet
    surgery(tmp_path, lambda s: s.update(last_seen_ts="corrupt"))
    clock.now = start + 50  # wall clock steps back inside the old window

    # Monotonic protection must fail closed on a corrupt last_seen_ts,
    # not default to the (stepped-back) raw clock and revive the lease.
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=1)
    assert err.value.http_status == 409


@pytest.mark.parametrize("bad_until", ["not-a-time", None, True, 10 ** 400,
                                       float("nan"), float("inf")])
def test_corrupt_lease_until_ts_expires_guard(tmp_path, clock, bad_until):
    # GUARD (expected pass on head): _timestamp() already fails closed here.
    store = make_store(tmp_path, clock)
    store.enqueue("corrupt until")
    claim_one(store)
    surgery(tmp_path, lambda s: leased_job(s)["lease"].update(
        lease_until_ts=bad_until))
    assert store.status()["counts"]["pending"] == 1


@pytest.mark.parametrize("bad_acquired", ["not-a-time", 10 ** 400,
                                          float("nan"), float("inf")])
def test_corrupt_acquired_ts_heartbeat_fenced_guard(tmp_path, clock, bad_acquired):
    # GUARD (expected pass on head): present-but-corrupt acquired_ts -> -inf.
    store = make_store(tmp_path, clock)
    store.enqueue("corrupt acquired")
    lease = claim_one(store)["lease_id"]
    surgery(tmp_path, lambda s: leased_job(s)["lease"].update(
        acquired_ts=bad_acquired))
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=1)
    assert err.value.http_status == 409


def test_corrupt_last_progress_ts_no_progress_heartbeat_fenced_guard(tmp_path, clock):
    # GUARD (expected pass on head).
    store = make_store(tmp_path, clock, max_quiet=150.0, max_lease_age=10000.0)
    store.enqueue("corrupt progress clock")
    lease = claim_one(store)["lease_id"]
    surgery(tmp_path, lambda s: leased_job(s)["lease"].update(
        last_progress_ts="corrupt"))
    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)  # no progress + corrupt quiet clock = lost
    assert err.value.http_status == 409




def test_inflated_stored_max_lease_age_does_not_beat_store_cap(tmp_path, clock):
    # PROBE / decision for coordinator: the lease row carries its own
    # max_lease_age and _lease_deadline() trusts it over the store cap
    # (comment in __init__: "max_lease_age is a store-level hard cap").
    # If retaining the claim-time cap after a config change is intended,
    # drop this probe; a tampered/corrupt row must not mint 7 days.
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("inflated cap")
    lease = claim_one(store)["lease_id"]
    surgery(tmp_path, lambda s: leased_job(s)["lease"].update(
        max_lease_age=604800.0))

    lost = False
    for beat in range(1, 8):
        clock.advance(90)
        try:
            store.heartbeat(lease, output_bytes=beat * 100)
        except QueueError:
            lost = True
            break
    assert lost


# --------------------------------------------------------------------------
# 3. Heartbeat races.
# --------------------------------------------------------------------------

def test_concurrent_claims_exactly_one_winner_guard(tmp_path, clock):
    # GUARD (expected pass on head): flock + per-instance lock serialise.
    store = make_store(tmp_path, clock)
    job_id = store.enqueue("one job")["job"]["id"]
    stores = [make_store(tmp_path, clock) for _ in range(8)]
    barrier = threading.Barrier(8)
    results, errors = [], []

    def claim(i):
        try:
            barrier.wait(timeout=10)
            results.append(stores[i].claim("laptop", "w-%d" % i)["job"])
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=claim, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors and not any(t.is_alive() for t in threads)
    winners = [j for j in results if j is not None]
    assert len(winners) == 1 and winners[0]["id"] == job_id
    assert store.job(job_id)["job"]["attempts"] == 1


def test_heartbeat_at_exact_lease_until_is_expired_guard(tmp_path, clock):
    # GUARD (expected pass on head): boundary is exclusive (until <= now).
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=10000.0)
    store.enqueue("boundary")
    lease = claim_one(store)["lease_id"]
    clock.advance(100)  # exactly lease_until
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=1)
    assert err.value.http_status == 409


def test_concurrent_heartbeat_and_finish_finish_wins_once_guard(tmp_path, clock):
    # GUARD (expected pass on head): either order ends done exactly once;
    # heartbeat is ok-then-finish or 409-after-finish, never resurrects.
    store = make_store(tmp_path, clock)
    job_id = store.enqueue("race")["job"]["id"]
    lease = claim_one(store)["lease_id"]
    barrier = threading.Barrier(2)
    outcome = {}

    def beat():
        barrier.wait(timeout=10)
        try:
            outcome["beat"] = store.heartbeat(lease, output_bytes=1)["ok"]
        except QueueError as err:
            outcome["beat"] = err.http_status

    def finish():
        barrier.wait(timeout=10)
        try:
            outcome["finish"] = store.finish(
                lease, outcome="done", answer="raced")["ok"]
        except QueueError as err:
            outcome["finish"] = err.http_status

    threads = [threading.Thread(target=beat), threading.Thread(target=finish)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert outcome["finish"] is True
    assert outcome["beat"] in (True, 409)
    job = store.job(job_id)["job"]
    assert job["state"] == "done" and job["result"]["answer"] == "raced"
    with pytest.raises(QueueError):
        store.finish(lease, outcome="done", answer="second")


def test_worker_heartbeat_loop_records_non_client_error_as_lost():
    # _heartbeat_loop only catches QueueClientError: any other error kills
    # the thread silently, hb_state stays clean, the worker keeps running
    # a job whose lease will expire and be re-claimed (duplicate work).
    class ExplodingClient:
        def heartbeat(self, lease_id):
            raise RuntimeError("boom")

    class FakeStop:
        def wait(self, interval):
            return False

    worker = RemoteQueueWorker(ExplodingClient(), node="laptop",
                               worker_id="w1", llm_url="http://127.0.0.1:9")
    state = {}
    worker._heartbeat_loop("l-1", 0.01, FakeStop(), state)  # must not raise
    assert state.get("lost") is True


def test_worker_does_not_finish_while_heartbeat_in_flight():
    # run_once: stop.set(); hb_thread.join(timeout=2.0); then it checks
    # hb_state["lost"] and finishes even if the heartbeat HTTP call is
    # still in flight (client timeout is 15s) -- so it can finish on a
    # lease the in-flight beat is about to learn is lost/reclaimed.
    hb_entered, hb_release, finish_called = (threading.Event(),
                                             threading.Event(),
                                             threading.Event())

    class FakeClient:
        def claim(self, node, worker_id, cap=1, accept_models=None):
            return {"job": {"id": "j-1", "prompt": "x", "lease_id": "l-1",
                            "lease_seconds": 3.0, "attempts": 1,
                            "max_quiet": 10000.0}}

        def heartbeat(self, lease_id):
            hb_entered.set()
            hb_release.wait(timeout=10)
            return {"ok": True}

        def finish(self, lease_id, **fields):
            finish_called.set()
            return {"ok": True}

        def abandon(self, lease_id, reason="abandoned"):
            return {"ok": True}

    worker = RemoteQueueWorker(FakeClient(), node="laptop", worker_id="w1",
                               llm_url="http://127.0.0.1:9")
    worker._chat = lambda job: (hb_entered.wait(timeout=10),
                                {"answer": "a", "model": "m",
                                 "provider": "p", "tokens_in": 0,
                                 "tokens_out": 0})[1]
    record = {}
    runner = threading.Thread(
        target=lambda: record.update(worker.run_once()), daemon=True)
    runner.start()
    try:
        # Head: join(2.0) expires, finish fires while the beat is blocked.
        # Fixed: finish waits for the beat to settle first.
        assert not finish_called.wait(timeout=4.0), \
            "finish called while heartbeat still in flight"
    finally:
        hb_release.set()
        runner.join(timeout=10)
    assert not runner.is_alive()
    assert record.get("outcome") == "done" and finish_called.is_set()


# --------------------------------------------------------------------------
# 4. Duplicate execution / fencing.
# --------------------------------------------------------------------------

def test_reclaimed_lease_fences_old_worker_completely_guard(tmp_path, clock):
    # GUARD (expected pass on head).
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=10000.0)
    job_id = store.enqueue("fenced")["job"]["id"]
    old = claim_one(store)["lease_id"]
    clock.advance(101)  # lease_until passed
    new = claim_one(store, "rig", "rig-1")
    assert new["id"] == job_id and new["attempts"] == 2
    assert new["lease_id"] != old

    for act in (lambda: store.heartbeat(old, output_bytes=999),
                lambda: store.finish(old, outcome="done", answer="zombie"),
                lambda: store.abandon(old, reason="zombie")):
        with pytest.raises(QueueError) as err:
            act()
        assert err.value.http_status == 409
    # New lease untouched by the zombie's attempts.
    assert store.finish(new["lease_id"], outcome="done",
                        answer="real")["ok"] is True
    assert store.job(job_id)["job"]["result"]["answer"] == "real"


def test_concurrent_duplicate_finish_exactly_one_wins_guard(tmp_path, clock):
    # GUARD (expected pass on head).
    store = make_store(tmp_path, clock)
    job_id = store.enqueue("finish race")["job"]["id"]
    lease = claim_one(store)["lease_id"]
    barrier = threading.Barrier(2)
    results = []

    def finish(answer):
        barrier.wait(timeout=10)
        try:
            store.finish(lease, outcome="done", answer=answer)
            results.append(("ok", answer))
        except QueueError as err:
            results.append((err.http_status, answer))

    threads = [threading.Thread(target=finish, args=(a,))
               for a in ("first", "second")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert sorted((r[0] for r in results), key=str) == [409, "ok"]
    winner = next(a for code, a in results if code == "ok")
    assert store.job(job_id)["job"]["result"]["answer"] == winner


def test_duplicate_enqueue_id_never_dispatches_twice_guard(tmp_path, clock):
    # GUARD (expected pass on head): idempotency key = job id.
    store = make_store(tmp_path, clock)
    first = store.enqueue("same task", job_id="task-1")
    lease = claim_one(store)["lease_id"]
    again = store.enqueue("same task", job_id="task-1")
    assert first["duplicate"] is False and again["duplicate"] is True
    assert store.status()["counts"]["total"] == 1
    assert store.claim("rig", "rig-1")["job"] is None  # no second dispatch
    store.finish(lease, outcome="done", answer="done")
    assert store.enqueue("same task", job_id="task-1")["duplicate"] is True
    assert store.status()["counts"]["total"] == 1
