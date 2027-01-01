"""Extra hostile probes for PR #232 (head 6e47c7b0), beyond
run2/pr232-tests/test_pr232_lease_defects.py.

Predicted on head: all FAIL.  Predicted with fix.patch: all PASS.
Not run in this lane (execution-risk notice on the clone; see REPORT.md).
Copy into tests/ in a fresh clone at the head to measure.
"""
import json

import pytest

from megacook.remote_queue import QueueError, QueueStore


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


def surgery(tmp_path, mutate):
    path = tmp_path / "queue.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    mutate(state)
    path.write_text(json.dumps(state), encoding="utf-8")


def leased(state):
    return next(j for j in state["jobs"] if j.get("lease"))


def test_legacy_null_acquired_ts_is_bounded_like_missing(tmp_path, clock):
    # acquired_ts=None takes the same deadline=None + last=now path as a
    # missing field on head: immortal zombie.
    store = make_store(tmp_path, clock, max_quiet=150.0,
                       max_lease_age=10000.0)
    store.enqueue("legacy null")
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]

    def mutate(state):
        row = leased(state)["lease"]
        for key in ("progress", "last_progress_ts", "last_progress_at",
                    "max_quiet", "max_lease_age", "lease_deadline",
                    "lease_deadline_ts"):
            row.pop(key, None)
        row["acquired_ts"] = None
    surgery(tmp_path, mutate)

    lost = False
    for _ in range(6):  # no-progress beats to t=+540
        clock.advance(90)
        try:
            store.heartbeat(lease)
        except QueueError:
            lost = True
            break
    assert lost and store.status()["counts"]["pending"] == 1


def test_future_last_progress_ts_does_not_disable_quiet(tmp_path, clock):
    store = make_store(tmp_path, clock, max_quiet=150.0,
                       max_lease_age=10000.0)
    store.enqueue("future progress clock")
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    surgery(tmp_path, lambda s: leased(s)["lease"].update(
        last_progress_ts=clock.now + 10 * 365 * 86400.0))
    clock.advance(90)
    with pytest.raises(QueueError) as err:
        store.heartbeat(lease)  # no progress; quiet clock is corrupt
    assert err.value.http_status == 409


def test_corrupt_attempts_does_not_wedge_expired_job(tmp_path, clock):
    # Head: int("many") raises in _expire_job after lease=None was set,
    # the finally-save persists it, job stays leased-with-no-lease and
    # every later sweep raises again (slot leaked forever).
    store = make_store(tmp_path, clock)
    store.enqueue("corrupt attempts")
    store.claim("laptop", "laptop-1")
    surgery(tmp_path, lambda s: leased(s).update(attempts="many"))
    clock.advance(101)  # lease_until passed
    assert store.status()["counts"]["pending"] == 1
    assert store.claim("rig", "rig-1")["job"] is not None


def test_finish_with_corrupt_tokens_does_not_persist_done_without_result(
        tmp_path, clock):
    # Head: int("x") raises inside the result dict after
    # state="done"/lease=None; finally-save persists done-with-no-result.
    store = make_store(tmp_path, clock)
    job_id = store.enqueue("corrupt tokens")["job"]["id"]
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="a", tokens_in="x")
    assert err.value.code == "bad_request"
    job = store.job(job_id)["job"]
    assert job["state"] == "leased" and job["result"] is None
    # And the lease is still usable.
    assert store.finish(lease, outcome="done", answer="a")["ok"] is True
