"""PR #232 corrupt-timestamp probes (subset of the 8 lease defects).

Target head: 6e47c7b0885fc424fb4c1ee6bf08dfd22cc3f1e7
(megacook/remote_queue.py).  Scope: present-but-corrupt / future stored
timestamps only -- NOT legacy missing-field expiry, NOT inflated stored
max_lease_age, NOT corrupt progress counters (sibling lanes).

Probes FAIL on the head iff the defect is present and pass under the
fail-closed fix in fix.patch.  Guards PASS on the head and must stay
green (fencing / monotonic clamp / progress renewal not broken).

NOT RUN in this lane (execution-risk notice; see REPORT.md).  Predicted
on head: 16 FAIL / 16 PASS (32 cases).  Coordinator: copy to tests/ in a fresh
clone at the head, run, apply fix.patch, run again (must be all green).
"""
import json

import pytest

from megacook.remote_queue import QueueError, QueueStore

TEN_YEARS = 10 * 365 * 86400.0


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
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    mutate(state)
    path.write_text(json.dumps(state), encoding="utf-8")
    return state


def leased_job(state):
    return next(j for j in state["jobs"] if j.get("lease"))


def set_lease(tmp_path, **fields):
    surgery(tmp_path, lambda s: leased_job(s)["lease"].update(fields))


# ---------------------------------------------------------------------------
# Future / huge / stringly acquired_ts: deadline must not move years out.
# Head: _lease_deadline() = acquired + max_age, no sanity bound on acquired.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_acquired", ["future", "huge", "string"])
def test_future_acquired_ts_does_not_extend_max_lease_age(
        tmp_path, clock, bad_acquired):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("future acquired")
    lease = claim_one(store)["lease_id"]
    value = {"future": clock.now + TEN_YEARS,
             "huge": 1e18,
             "string": str(clock.now + TEN_YEARS)}[bad_acquired]
    set_lease(tmp_path, acquired_ts=value)

    # Fail closed at once (409), not after a decade of progressing beats.
    # Head: heartbeat succeeds (until = min(now+100, deadline-years-out)).
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=1)
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert store.status()["counts"]["pending"] == 1


def test_future_acquired_ts_finish_is_fenced(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("future acquired finish")
    lease = claim_one(store)["lease_id"]
    set_lease(tmp_path, acquired_ts=clock.now + TEN_YEARS,
              lease_until_ts=clock.now + TEN_YEARS)
    clock.advance(251)  # past max age from any plausible acquisition
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="zombie answer")
    assert err.value.http_status == 409


# ---------------------------------------------------------------------------
# Corrupt / implausible last_seen_ts: no poison, no revival, anchor repaired.
# Head: _timestamp(last_seen, raw) defaults corrupt to the raw clock (revival
# after a step back) and trusts a finite huge value (utcnow(1e18) raises
# OverflowError; _transaction's finally-save persists the poison forever).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_last_seen", [1e18, "future"])
def test_implausible_last_seen_ts_does_not_poison_queue(
        tmp_path, clock, bad_last_seen):
    store = make_store(tmp_path, clock)
    store.enqueue("poisoned clock")
    claim_one(store)
    start = clock.now
    value = 1e18 if bad_last_seen == 1e18 else start + TEN_YEARS
    surgery(tmp_path, lambda s: s.update(last_seen_ts=value))

    # Degrade (reap + repair), never raise, never stick a decade ahead.
    # Head: 1e18 raises OverflowError on every call; +10y silently moves
    # "now" a decade out and persists it, so the next claim is acquired
    # in the far future.
    assert store.status()["ok"] is True
    assert store.status()["counts"]["pending"] == 1
    assert store.enqueue("still alive")["duplicate"] is False
    job = claim_one(store, "rig", "rig-1")
    full = store.job(job["id"])["job"]
    assert full["lease"]["acquired_ts"] == pytest.approx(start)


@pytest.mark.parametrize("bad_last_seen",
                         ["corrupt", "1800000000", True, [], None,
                          float("nan"), float("inf")])
def test_corrupt_last_seen_ts_does_not_revive_expired_lease(
        tmp_path, clock, bad_last_seen):
    store = make_store(tmp_path, clock, max_quiet=10000.0,
                       max_lease_age=10000.0)
    store.enqueue("revival")
    lease = claim_one(store)["lease_id"]  # lease_until = t0+100
    start = clock.now
    clock.advance(200)  # lease really expired at t0+100; no sweep yet
    surgery(tmp_path, lambda s: s.update(last_seen_ts=bad_last_seen))
    clock.now = start + 50  # wall clock steps back inside the old window

    # Monotonic protection must fail closed on a present-but-corrupt
    # anchor, not default to the stepped-back raw clock and revive.
    # Head: every value above defaults/clamps to raw -> heartbeat ok.
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=1)
    assert err.value.http_status == 409
    # And the queue keeps working afterwards (anchor repaired).
    assert store.status()["counts"]["pending"] == 1


def test_corrupt_last_seen_ts_with_no_leases_is_repaired_guard(tmp_path, clock):
    # GUARD (pass on head): corruption with nothing leased must not wedge.
    store = make_store(tmp_path, clock)
    store.enqueue("no leases yet")
    surgery(tmp_path, lambda s: s.update(last_seen_ts="corrupt"))
    assert store.status()["ok"] is True
    assert claim_one(store)["lease_id"]


def test_missing_last_seen_ts_still_works_guard(tmp_path, clock):
    # GUARD: fresh / pre-monotonic state has no anchor; that is not
    # corruption and must not reap a live lease.
    store = make_store(tmp_path, clock)
    store.enqueue("legacy anchor")
    lease = claim_one(store)["lease_id"]
    surgery(tmp_path, lambda s: s.pop("last_seen_ts", None))
    clock.advance(10)
    assert store.heartbeat(lease, output_bytes=1)["ok"] is True


def test_ordinary_clock_step_back_still_clamped_guard(tmp_path, clock):
    # GUARD: the 7d plausibility bound must not break monotonic clamping
    # for an ordinary step back (existing test_remote_queue behaviour).
    store = make_store(tmp_path, clock)
    store.enqueue("clock test")
    clock.advance(100)
    store.status()
    last_seen = clock.now
    clock.now -= 50
    job = claim_one(store)
    full = store.job(job["id"])["job"]
    assert full["lease"]["acquired_ts"] == pytest.approx(last_seen)


def test_modestly_future_last_seen_expires_not_immortal_guard(tmp_path, clock):
    # GUARD / pinned decision: last_seen within the 7d bound is treated
    # as a genuine step back -- "now" jumps, leases expire (fail
    # closed), nothing is granted extra life.  Bounded, no crash.
    store = make_store(tmp_path, clock)
    store.enqueue("stepped clock")
    claim_one(store)
    surgery(tmp_path, lambda s: s.update(last_seen_ts=clock.now + 3600.0))
    assert store.status()["counts"]["pending"] == 1


# ---------------------------------------------------------------------------
# Future last_progress_ts: max_quiet gate must still fire.
# Head: now - last_progress_ts is negative, so `> quiet` is never true and
# progress-free heartbeats renew until max_lease_age (up to 7d).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_progress", ["future", "huge", "string"])
def test_future_last_progress_ts_no_progress_heartbeat_fenced(
        tmp_path, clock, bad_progress):
    store = make_store(tmp_path, clock, max_quiet=150.0,
                       max_lease_age=10000.0)
    store.enqueue("future progress clock")
    lease = claim_one(store)["lease_id"]
    value = {"future": clock.now + TEN_YEARS,
             "huge": 1e18,
             "string": str(clock.now + TEN_YEARS)}[bad_progress]
    set_lease(tmp_path, last_progress_ts=value)
    clock.advance(10)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)  # no progress: quiet clock is corrupt
    assert err.value.http_status == 409


def test_future_last_progress_ts_progress_still_renews_guard(tmp_path, clock):
    # GUARD: consistent with existing corrupt-progress semantics -- a
    # genuine progress report renews and restamps last_progress_ts.
    store = make_store(tmp_path, clock, max_quiet=150.0,
                       max_lease_age=10000.0)
    store.enqueue("future progress, real progress")
    lease = claim_one(store)["lease_id"]
    set_lease(tmp_path, last_progress_ts=clock.now + TEN_YEARS)
    clock.advance(10)
    assert store.heartbeat(lease, output_bytes=10)["ok"] is True
    # Restamped: a later progress-free beat past max_quiet is fenced.
    clock.advance(200)
    with pytest.raises(QueueError):
        store.heartbeat(lease)


# ---------------------------------------------------------------------------
# Guards: already fail closed on head; fix must not break them.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_until", ["not-a-time", None, True, 10 ** 400,
                                       float("nan"), float("inf")])
def test_corrupt_lease_until_ts_expires_guard(tmp_path, clock, bad_until):
    store = make_store(tmp_path, clock)
    store.enqueue("corrupt until")
    claim_one(store)
    set_lease(tmp_path, lease_until_ts=bad_until)
    assert store.status()["counts"]["pending"] == 1


def test_future_lease_until_ts_bounded_by_deadline_guard(tmp_path, clock):
    # GUARD: with a valid acquired_ts the max-age deadline already caps
    # a far-future lease_until_ts; the sweep reaps at the deadline.
    store = make_store(tmp_path, clock, max_quiet=10000.0, max_lease_age=250.0)
    store.enqueue("future until")
    claim_one(store)
    set_lease(tmp_path, lease_until_ts=clock.now + TEN_YEARS)
    clock.advance(251)
    assert store.status()["counts"]["pending"] == 1


@pytest.mark.parametrize("bad_acquired", ["not-a-time", 10 ** 400,
                                          float("nan"), float("inf")])
def test_corrupt_acquired_ts_heartbeat_fenced_guard(
        tmp_path, clock, bad_acquired):
    store = make_store(tmp_path, clock)
    store.enqueue("corrupt acquired")
    lease = claim_one(store)["lease_id"]
    set_lease(tmp_path, acquired_ts=bad_acquired)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease, output_bytes=1)
    assert err.value.http_status == 409
