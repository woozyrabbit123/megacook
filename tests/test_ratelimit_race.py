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
from megacook.consult.errors import PolicyRefusal, TransportError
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


class _Tab:
    def navigate(self, url, timeout=None):
        pass

    def close(self):
        pass


def _write_limits(tmp_path, surfaces):
    (tmp_path / "limits.json").write_text(
        json.dumps({"surfaces": surfaces}), encoding="utf-8")


def test_run_consult_refusal_records_nothing(tmp_path):
    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
    })
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)
    lim.record("perplexity", now=1000.0)
    lim.record("grok", now=1000.0)

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            raise AssertionError("no tab should be opened on a rate refusal")

    with pytest.raises(PolicyRefusal, match="refused by per-chatbot rate limits"):
        seats.run_consult(
            question="q",
            seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
            consult_id="refuse-nothing", home=tmp_path, driver=Driver(), limiter=lim)

    assert lim.usage("perplexity", now=1000.0)["hour"] == 1
    assert lim.usage("grok", now=1000.0)["hour"] == 1
    assert not (tmp_path / "runs").exists()


def test_run_consult_failed_tab_does_not_consume_quota(tmp_path, monkeypatch):
    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
    })
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            if surface == "grok":
                raise TransportError("grok: no tab")
            return _Tab()

    monkeypatch.setattr(seats.reader, "deliver_and_read",
                        lambda *a, **k: {"status": "answered", "text": "ok",
                                         "delivered": True})
    monkeypatch.setattr(seats.screens, "save_png",
                        lambda tab, path: str(path))

    with pytest.raises(TransportError, match="fewer than 2 seats ready"):
        seats.run_consult(
            question="q",
            seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
            consult_id="quota-fail", home=tmp_path, driver=Driver(), limiter=lim,
            ledger_path=tmp_path / "ledger.jsonl")

    assert lim.usage("perplexity", now=1000.0)["hour"] == 0
    assert lim.usage("grok", now=1000.0)["hour"] == 0


def test_run_consult_one_failed_tab_of_three_still_sends_two(tmp_path, monkeypatch):
    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
        "chatgpt": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
    })
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            if surface == "grok":
                raise TransportError("grok: no tab")
            return _Tab()

    monkeypatch.setattr(seats.reader, "deliver_and_read",
                        lambda *a, **k: {"status": "answered", "text": "ok",
                                         "delivered": True})
    monkeypatch.setattr(seats.screens, "save_png",
                        lambda tab, path: str(path))

    out = seats.run_consult(
        question="q",
        seats=[Seat("propose", "perplexity"), Seat("attack", "grok"),
               Seat("alternatives", "chatgpt")],
        consult_id="quota-fail-3", home=tmp_path, driver=Driver(), limiter=lim,
        ledger_path=tmp_path / "ledger.jsonl")

    by_surface = {r["surface"]: r for r in out["results"]}
    assert by_surface["perplexity"]["status"] == "answered"
    assert by_surface["chatgpt"]["status"] == "answered"
    assert by_surface["grok"]["status"] == "error"
    assert lim.usage("perplexity", now=1000.0)["hour"] == 1
    assert lim.usage("chatgpt", now=1000.0)["hour"] == 1
    assert lim.usage("grok", now=1000.0)["hour"] == 0


def test_reserve_many_rejects_duplicates_and_bad_minimum(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)
    with pytest.raises(ValueError, match="duplicate surfaces"):
        lim.reserve_many(["chatgpt", "chatgpt"])
    with pytest.raises(ValueError, match="min_allowed"):
        lim.reserve_many(["chatgpt", "grok"], min_allowed=0)
    with pytest.raises(ValueError, match="min_allowed"):
        lim.reserve_many(["chatgpt", "grok"], min_allowed=3)
    assert lim.usage("chatgpt", now=1000.0)["total_recorded"] == 0


def test_run_consult_external_reservation_between_check_and_reserve(tmp_path, monkeypatch):
    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
    })
    real = RateLimiter(home=tmp_path, clock=lambda: 1000.0)

    class RacingLimiter:
        def check(self, surface, now=None):
            result = real.check(surface, now)
            # Simulate an external sender reserving both seats after check().
            real.record(surface, now=1000.0)
            return result

        def reserve_many(self, surfaces, now=None, min_allowed=1):
            return real.reserve_many(surfaces, now=now, min_allowed=min_allowed)

    delivered = []

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            return _Tab()

    monkeypatch.setattr(seats.reader, "deliver_and_read",
                        lambda *a, **k: delivered.append(a) or {
                            "status": "answered", "text": "x", "delivered": True})

    with pytest.raises(PolicyRefusal, match="refused by per-chatbot rate limits"):
        seats.run_consult(
            question="q",
            seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
            consult_id="external-race", home=tmp_path, driver=Driver(),
            limiter=RacingLimiter(), ledger_path=tmp_path / "ledger.jsonl")

    assert delivered == []
    assert real.usage("perplexity", now=1000.0)["hour"] == 1
    assert real.usage("grok", now=1000.0)["hour"] == 1


def test_run_consult_reserve_refusal_skips_send(tmp_path, monkeypatch):
    class RefusingLimiter:
        def check(self, surface, now=None):
            return True, "ok", 0.0

        def reserve_many(self, surfaces, now=None, min_allowed=1):
            return {s: (False, "blocked on " + s, 30.0, None) for s in surfaces}

    delivered = []

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            return _Tab()

    monkeypatch.setattr(seats.reader, "deliver_and_read",
                        lambda *a, **k: delivered.append(a) or {
                            "status": "answered", "text": "x", "delivered": True})

    with pytest.raises(PolicyRefusal, match="refused by per-chatbot rate limits"):
        seats.run_consult(
            question="q",
            seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
            consult_id="reserve-refuse", home=tmp_path, driver=Driver(),
            limiter=RefusingLimiter(), ledger_path=tmp_path / "ledger.jsonl")

    assert delivered == []


def test_dry_run_below_minimum_returns_plan_without_recording(tmp_path):
    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
    })
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)
    lim.record("perplexity", now=1000.0)
    lim.record("grok", now=1000.0)

    out = seats.run_consult(
        question="q",
        seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
        consult_id="dry-run-refused", home=tmp_path, limiter=lim, dry_run=True)

    assert out["dry_run"] is True
    assert all(not c["allowed"] for c in out["rate_checks"].values())
    assert lim.usage("perplexity", now=1000.0)["hour"] == 1
    assert lim.usage("grok", now=1000.0)["hour"] == 1
    assert not (tmp_path / "runs").exists()


def test_concurrent_run_consult_does_not_exceed_limit(tmp_path, monkeypatch):
    import time

    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 1, "max_per_day": 10},
    })
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            return _Tab()

    delivered = []

    def fake_deliver(tab, prompt, marker, end_marker=None, **kw):
        time.sleep(0.05)
        delivered.append(tab)
        return {"status": "answered", "text": "x", "delivered": True}

    monkeypatch.setattr(seats.reader, "deliver_and_read", fake_deliver)
    monkeypatch.setattr(seats.screens, "save_png", lambda tab, path: str(path))

    barrier = threading.Barrier(2)
    outcomes = []
    lock = threading.Lock()

    def call(index):
        barrier.wait()
        try:
            seats.run_consult(
                question="q",
                seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
                consult_id=f"race{index:04d}", home=tmp_path, driver=Driver(),
                limiter=lim, ledger_path=tmp_path / f"ledger{index}.jsonl")
            outcome = "ok"
        except (TransportError, PolicyRefusal) as exc:
            outcome = type(exc).__name__
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert outcomes.count("ok") == 1, outcomes
    assert len(outcomes) == 2
    assert len(delivered) == 2
    assert lim.usage("perplexity", now=1000.0)["hour"] == 1
    assert lim.usage("grok", now=1000.0)["hour"] == 1


def test_reserve_then_not_sent_is_counted_conservatively(tmp_path, monkeypatch):
    _write_limits(tmp_path, {
        "perplexity": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
        "grok": {"min_gap_seconds": 0, "max_per_hour": 5, "max_per_day": 10},
    })
    lim = RateLimiter(home=tmp_path, clock=lambda: 1000.0)

    class Driver:
        def health(self):
            return {"Browser": "FakeChrome/1"}

        def ensure_tab(self, surface):
            return _Tab()

    monkeypatch.setattr(seats.reader, "deliver_and_read",
                        lambda *a, **k: {"status": "not-sent", "text": "",
                                         "delivered": False})

    with pytest.raises(TransportError, match="no seat delivered"):
        seats.run_consult(
            question="q",
            seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
            consult_id="not-sent", home=tmp_path, driver=Driver(), limiter=lim,
            ledger_path=tmp_path / "ledger.jsonl")

    # Reservation is deliberately conservative: quota is spent once a send is
    # attempted, even if delivery reports not-sent.
    assert lim.usage("perplexity", now=1000.0)["hour"] == 1
    assert lim.usage("grok", now=1000.0)["hour"] == 1
