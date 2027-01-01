"""Coverage tests for megacook.watchdog: notify failures, interval parsing, thread loop."""
import logging
import os
import socket
import sys
import threading

import pytest

from megacook import watchdog


@pytest.mark.skipif(sys.platform != "linux", reason="abstract unix sockets are Linux-only")
def test_notify_sends_to_abstract_socket_and_fails_softly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = f"megacook-wd-cov-{os.getpid()}"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind("\0" + name)
    srv.settimeout(2)
    try:
        assert watchdog.notify("WATCHDOG=1", env={"NOTIFY_SOCKET": "@" + name}) is True
        assert srv.recv(64) == b"WATCHDOG=1"
    finally:
        srv.close()
    assert watchdog.notify("READY=1", env={}) is False
    assert watchdog.notify("READY=1", env={"NOTIFY_SOCKET": "\0missing-wd-cov"}) is False


@pytest.mark.parametrize("raw", ["abc", "0", "-5", ""])
def test_watchdog_seconds_rejects_bad_values(raw):
    assert watchdog.watchdog_seconds({"WATCHDOG_USEC": raw} if raw else {}) is None
    assert watchdog.watchdog_seconds({"WATCHDOG_USEC": "20000000"}) == 10.0


def test_start_watchdog_pings_while_healthy(monkeypatch):
    sent, calls, stop = [], [], threading.Event()
    monkeypatch.setattr(watchdog, "notify", lambda msg, env=None: sent.append(msg) or True)

    def check():
        calls.append(1)
        if len(calls) >= 2:
            stop.set()
        return True

    stop, thread = watchdog.start_watchdog(check, interval=0.01, stop=stop)
    thread.join(3)
    assert not thread.is_alive() and sent[0] == "READY=1" and sent.count("WATCHDOG=1") >= 2


def test_start_watchdog_withholds_ping_when_check_fails_or_raises(monkeypatch, caplog):
    sent = []
    monkeypatch.setattr(watchdog, "notify", lambda msg, env=None: sent.append(msg) or True)
    for behaviour in (lambda: False, lambda: (_ for _ in ()).throw(RuntimeError("down"))):
        sent.clear()
        stop, calls = threading.Event(), []

        def check(fn=behaviour):
            calls.append(1)
            if len(calls) >= 2:
                stop.set()
            return fn()

        with caplog.at_level(logging.WARNING, logger="megacook"):
            stop, thread = watchdog.start_watchdog(check, interval=0.01, stop=stop)
            thread.join(3)
        # READY=1 is health-gated: a never-healthy service sends nothing.
        assert not thread.is_alive() and sent == []
        assert "withholding WATCHDOG=1" in caplog.text
