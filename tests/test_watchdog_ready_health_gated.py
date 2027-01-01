"""READY=1 must be health-gated, not sent blindly at thread start.

start_watchdog is called before serve()/run() in cli.py, and the
heartbeat check is explicitly "a tick has happened". Sending READY=1
before the first successful health check tells systemd the service is
ready when it may never become healthy (and even when the stop event
was already set). A READY datagram that fails to send must also be
retried on the next healthy cycle instead of being lost forever, and
WATCHDOG=1 must not precede a successful READY=1.
"""
import pytest

from megacook import watchdog


class FakeStop:
    """Stop event whose wait() never sleeps and stops after N waits."""

    def __init__(self, max_waits=1, preset=False):
        self.max_waits = max_waits
        self.waits = 0
        self._set = preset

    def is_set(self):
        return self._set

    def set(self):
        self._set = True

    def wait(self, timeout=None):
        self.waits += 1
        if self.waits >= self.max_waits:
            self._set = True
        return self._set


def run(monkeypatch, outcomes, notify_results=None, preset_stop=False):
    """Drive the loop for len(outcomes) health checks; return (sent, calls)."""
    sent, calls, sent_after_calls = [], [], []
    results = list(notify_results or [])

    def fake_notify(msg, env=None):
        sent.append(msg)
        sent_after_calls.append(len(calls))
        return results.pop(0) if results else True

    monkeypatch.setattr(watchdog, "notify", fake_notify)
    remaining = list(outcomes)

    def check():
        calls.append(1)
        outcome = remaining.pop(0) if remaining else True
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    stop = FakeStop(max_waits=max(len(outcomes), 1), preset=preset_stop)
    returned, thread = watchdog.start_watchdog(
        check, interval=10, env={}, stop=stop)
    thread.join(5)
    assert not thread.is_alive()
    assert returned is stop
    return sent, calls, sent_after_calls


@pytest.mark.parametrize("bad", [False, RuntimeError("down"), None, 0, ""])
def test_no_ready_until_first_healthy_check(monkeypatch, bad):
    sent, calls, sent_after = run(monkeypatch, [bad, bad, True, True])
    assert len(calls) == 4
    assert sent == ["READY=1", "WATCHDOG=1", "WATCHDOG=1"]
    # READY only after the third (first healthy) check, never before it.
    assert sent_after == [3, 3, 4]


def test_never_healthy_sends_nothing(monkeypatch):
    sent, _, _after = run(monkeypatch, [False, RuntimeError("down"), False])
    assert sent == []


def test_already_stopped_sends_nothing_and_never_checks(monkeypatch):
    sent, calls, sent_after = run(monkeypatch, [True], preset_stop=True)
    assert sent == []
    assert calls == []


def test_failed_ready_is_retried_before_any_watchdog(monkeypatch):
    # First READY datagram is lost; the next healthy cycle must retry
    # READY (not jump straight to WATCHDOG), then ping normally.
    sent, _, _after = run(monkeypatch, [True, True, True],
                  notify_results=[False, True, True, True])
    assert sent == ["READY=1", "READY=1", "WATCHDOG=1", "WATCHDOG=1"]


def test_ready_sent_once_across_health_flaps(monkeypatch):
    sent, _, _after = run(monkeypatch, [True, False, True, True])
    assert sent == ["READY=1", "WATCHDOG=1", "WATCHDOG=1", "WATCHDOG=1"]
