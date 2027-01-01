"""Watchdog period reconciliation tests (#297).

The effective ping period must never exceed half of systemd's
WATCHDOG_USEC deadline, must have a sane floor so a tiny configured
interval cannot busy-loop the health check, and invalid intervals must
fail closed to a safe period instead of crashing/hanging the thread.
"""
import math
import socket

import pytest

from megacook import watchdog


class FakeStop:
    """Stop event that records wait() periods and stops after one wait."""

    def __init__(self):
        self.waits = []
        self._set = False

    def is_set(self):
        return self._set

    def set(self):
        self._set = True

    def wait(self, timeout=None):
        self.waits.append(timeout)
        self._set = True
        return True


def run_once(monkeypatch, interval, env, healthy=True):
    sent = []
    monkeypatch.setattr(watchdog, "notify",
                        lambda msg, env=None: sent.append(msg) or True)
    stop = FakeStop()
    returned_stop, thread = watchdog.start_watchdog(
        lambda: healthy, interval=interval, env=env, stop=stop)
    thread.join(5)
    assert not thread.is_alive()
    assert returned_stop is stop
    assert len(stop.waits) == 1
    return stop.waits[0], sent


# WATCHDOG_USEC=30s (shipped router WatchdogSec=30) -> half is 15s.
SYSTEMD_30S = {"WATCHDOG_USEC": "30000000"}


def test_interval_larger_than_half_systemd_deadline_is_clamped(monkeypatch):
    period, sent = run_once(monkeypatch, interval=60, env=SYSTEMD_30S)
    assert period == 15.0
    assert sent == ["READY=1", "WATCHDOG=1"]


def test_smaller_configured_interval_still_wins(monkeypatch):
    period, _ = run_once(monkeypatch, interval=10, env=SYSTEMD_30S)
    assert period == 10.0


def test_shipped_defaults_unchanged(monkeypatch):
    # Config default 10s with router WatchdogSec=30: unchanged.
    period, _ = run_once(monkeypatch, interval=10, env=SYSTEMD_30S)
    assert period == 10.0
    # No systemd deadline: configured interval used as today.
    period, _ = run_once(monkeypatch, interval=10, env={})
    assert period == 10.0
    # No interval, no systemd: existing 10s default.
    period, _ = run_once(monkeypatch, interval=None, env={})
    assert period == 10.0
    # No interval with systemd: existing half-deadline derivation.
    period, _ = run_once(monkeypatch, interval=None, env=SYSTEMD_30S)
    assert period == 15.0


@pytest.mark.parametrize("interval", [0.001, 0.01, 0.5])
def test_tiny_interval_is_floored_without_systemd(monkeypatch, interval):
    period, _ = run_once(monkeypatch, interval=interval, env={})
    assert period == watchdog.MIN_WATCHDOG_PERIOD
    assert period >= 1.0


def test_floor_never_pushes_period_past_systemd_deadline(monkeypatch):
    # WatchdogSec=0.1s -> half is 0.05s, below the floor. Meeting the
    # deadline wins over the floor, otherwise systemd kills the service.
    period, _ = run_once(monkeypatch, interval=0.001,
                         env={"WATCHDOG_USEC": "100000"})
    assert period == pytest.approx(0.05)


@pytest.mark.parametrize("interval", [
    float("nan"), float("inf"), float("-inf"), True, False, "10",
    None.__class__, 0, -5, 10 ** 400, object(),
])
def test_invalid_interval_fails_closed_to_safe_default(monkeypatch, interval):
    period, sent = run_once(monkeypatch, interval=interval, env={})
    assert period == 10.0
    assert sent == ["READY=1", "WATCHDOG=1"]


@pytest.mark.parametrize("interval", [float("nan"), True, "soon", -1])
def test_invalid_interval_with_systemd_uses_systemd_period(monkeypatch, interval):
    period, _ = run_once(monkeypatch, interval=interval, env=SYSTEMD_30S)
    assert period == 15.0


def test_huge_interval_is_capped_without_systemd(monkeypatch):
    period, _ = run_once(monkeypatch, interval=1e308, env={})
    assert math.isfinite(period)
    assert period == watchdog.MAX_WATCHDOG_PERIOD


@pytest.mark.parametrize("raw", [
    "abc", "0", "-5", "", "1.5", "  ", None, 3.5, object(),
])
def test_watchdog_seconds_rejects_bad_values(raw):
    assert watchdog.watchdog_seconds({"WATCHDOG_USEC": raw}) is None


def test_watchdog_seconds_huge_value_is_bounded():
    result = watchdog.watchdog_seconds({"WATCHDOG_USEC": "9" * 400})
    assert result is not None
    assert math.isfinite(result)
    assert result <= watchdog.MAX_WATCHDOG_PERIOD


def test_watchdog_seconds_non_mapping_env():
    assert watchdog.watchdog_seconds(object()) is None


def test_unhealthy_check_still_withholds_ping_at_clamped_period(monkeypatch):
    period, sent = run_once(monkeypatch, interval=60, env=SYSTEMD_30S,
                            healthy=False)
    assert period == 15.0
    # READY=1 is health-gated too: unhealthy sends nothing at all.
    assert sent == []


def test_notify_bad_inputs_return_false_not_raise():
    assert watchdog.notify("READY=1", env={"NOTIFY_SOCKET": 123}) is False
    assert watchdog.notify("READY=1", env=object()) is False
    assert watchdog.notify("\ud800", env={"NOTIFY_SOCKET": "@nope"}) is False
    assert watchdog.notify(None, env={"NOTIFY_SOCKET": "@nope"}) is False


def test_notify_socket_failure_returns_false(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no socket")
    monkeypatch.setattr(socket, "socket", boom)
    assert watchdog.notify("READY=1", env={"NOTIFY_SOCKET": "@x"}) is False


def test_notify_sets_bounded_timeout(monkeypatch):
    seen = {}

    class FakeSock:
        def settimeout(self, value):
            seen["timeout"] = value

        def connect(self, addr):
            seen["addr"] = addr

        def sendall(self, data):
            seen["data"] = data

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(socket, "socket", lambda *a, **k: FakeSock())
    assert watchdog.notify("WATCHDOG=1", env={"NOTIFY_SOCKET": "@wd"}) is True
    assert seen["addr"] == "\0wd"
    assert seen["data"] == b"WATCHDOG=1"
    assert seen["closed"] is True
    assert 0 < seen["timeout"] <= 5
