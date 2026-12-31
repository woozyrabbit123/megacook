"""Regression tests for the consult rate-limit check-then-record race.

Two threads synchronise on a barrier and both attempt to reserve a send on a
surface limited to one per hour.  Exactly one must be allowed; the other must
be refused and only one timestamp may be recorded.  Derived from the
concurrency repro for megacook.consult.ratelimit.
"""
import json
import threading

import pytest

from megacook.consult import seats
from megacook.consult.errors import TransportError
from megacook.consult.ratelimit import RateLimiter
from megacook.consult.seats import Seat, _RunLock


def _limiter(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps({
        "surfaces": {
            "chatgpt": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 100},
        },
    }), encoding="utf-8")
    return RateLimiter(home=tmp_path, clock=lambda: 1000.0)


def test_concurrent_reserve_allows_exactly_one_with_max_per_hour_one(tmp_path):
    lim = _limiter(tmp_path)
    barrier = threading.Barrier(2)
    decisions = []
    lock = threading.Lock()

    def call():
        barrier.wait()
        result = lim.reserve("chatgpt", now=1000.0)
        with lock:
            decisions.append(result)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    allowed = [d for d in decisions if d[0]]
    refused = [d for d in decisions if not d[0]]
    assert len(allowed) == 1, f"expected exactly one allowed, got {decisions}"
    assert len(refused) == 1
    assert "1/1 in the last hour on chatgpt" in refused[0][1]
    assert lim.usage("chatgpt", now=1000.0)["hour"] == 1


def test_check_is_read_only_and_refused_reserve_records_nothing(tmp_path):
    lim = _limiter(tmp_path)

    assert lim.check("chatgpt", now=1000.0)[0] is True
    assert lim.usage("chatgpt", now=1000.0)["hour"] == 0

    ok, reason, wait, sent_at = lim.reserve("chatgpt", now=1000.0)
    assert ok is True and reason == "ok" and wait == 0.0 and sent_at == 1000.0

    ok2, reason2, wait2, sent_at2 = lim.reserve("chatgpt", now=1000.0)
    assert ok2 is False and sent_at2 is None
    assert "1/1 in the last hour on chatgpt" in reason2
    assert lim.usage("chatgpt", now=1000.0)["hour"] == 1


def test_run_consult_checks_limits_only_after_acquiring_run_lock(tmp_path):
    class SpyLimiter:
        def __init__(self):
            self.checks = []

        def check(self, surface, now=None):
            self.checks.append(surface)
            return True, "ok", 0.0

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ready_surfaces(self):
            return []

    spy = SpyLimiter()
    with _RunLock(tmp_path):
        with pytest.raises(TransportError, match="run lock held"):
            seats.run_consult(
                question="q",
                seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
                consult_id="lockorder", home=tmp_path, driver=Driver(), limiter=spy)

    assert spy.checks == []
