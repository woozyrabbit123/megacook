import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from megacook.health import check_autoscaler, check_router, local_health
from megacook.server import make_server
from megacook.watchdog import notify, watchdog_seconds


ROOT = Path(__file__).resolve().parents[1]


def _section(text, name):
    out, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = s.strip("[]")
            continue
        if cur == name and s and not s.startswith("#"):
            out.append(s)
    return out


@pytest.mark.skipif(sys.platform != "linux", reason="abstract unix sockets are Linux-only")
def test_notify_sends_watchdog_datagram():
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    path = f"\0megacook-watchdog-{os.getpid()}"
    server.bind(path)
    server.settimeout(2)
    try:
        assert notify("WATCHDOG=1", env={"NOTIFY_SOCKET": path}) is True
        data, _ = server.recvfrom(1024)
        assert data == b"WATCHDOG=1"
    finally:
        server.close()


def test_notify_is_noop_without_socket():
    assert notify("READY=1", env={}) is False


def test_watchdog_seconds_reads_half_interval():
    assert watchdog_seconds({"WATCHDOG_USEC": "30000000"}) == 15.0
    assert watchdog_seconds({}) is None


def test_router_health_ok_and_down(cfg, router):
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        cfg["server"]["port"] = server.server_address[1]
        result = check_router(cfg, timeout=2)
        assert result["ok"] is True
        assert result["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    down = check_router(cfg, timeout=0.3)
    assert down["ok"] is False
    assert down["status"] == "down"


def test_autoscaler_health_fresh_and_stale(cfg, store, clock):
    cfg["health"] = {"autoscaler_stale_seconds": 180, "router_timeout_seconds": 2,
                     "watchdog_interval_seconds": 10}
    missing = check_autoscaler(cfg, store, now=clock())
    assert missing["ok"] is False
    store.set_state("autoscaler", json.dumps({"timestamp": clock(), "dry_run": True}))
    fresh = check_autoscaler(cfg, store, now=clock())
    assert fresh["ok"] is True
    clock.advance(181)
    stale = check_autoscaler(cfg, store, now=clock())
    assert stale["ok"] is False
    assert stale["status"] == "stale"


def test_local_health_reports_quota_and_services(cfg, store, router, clock):
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        cfg["server"]["port"] = server.server_address[1]
        store.set_state("autoscaler", json.dumps({"timestamp": clock(), "status": "adapter_not_configured"}))
        report = local_health(cfg, store, now=clock())
        assert report["quota"]["ok"] is True
        assert report["router"]["ok"] is True
        assert report["autoscaler"]["ok"] is True
        assert report["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("unit", [
    "megacook-router.service",
    "megacook-autoscaler.service",
    "megacook-heartbeat.service",
])
def test_long_running_units_watchdog_and_restart_limits(unit):
    text = (ROOT / "systemd" / unit).read_text()
    u = dict(l.split("=", 1) for l in _section(text, "Unit"))
    s = dict(l.split("=", 1) for l in _section(text, "Service"))
    assert s.get("Restart") == "on-failure"
    assert s.get("RestartPreventExitStatus") == "2"
    assert s.get("NotifyAccess") == "main"
    watchdog = s.get("WatchdogSec")
    assert watchdog is not None
    secs = int(watchdog.rstrip("s")) if watchdog.endswith("s") or watchdog.isdigit() else None
    assert secs is not None and secs >= 15
    interval = u.get("StartLimitIntervalSec")
    burst = u.get("StartLimitBurst")
    assert interval is not None and burst is not None
    assert int(burst) <= 10
    assert "MemoryMax" in s


def test_backup_timer_and_oneshot_unit_exist():
    timer = (ROOT / "systemd" / "megacook-backup.timer").read_text()
    service = (ROOT / "systemd" / "megacook-backup.service").read_text()
    assert "OnCalendar=" in timer
    assert "Persistent=true" in timer
    assert "Type=oneshot" in service
    assert "backup" in service
    assert "env" not in service.lower() or "EnvironmentFile" in service


@pytest.mark.parametrize("unit", [
    "megacook-router.service",
    "megacook-autoscaler.service",
    "megacook-heartbeat.service",
])
def test_units_record_crash_and_alert_on_failure(unit):
    text = (ROOT / "systemd" / unit).read_text()
    u = dict(l.split("=", 1) for l in _section(text, "Unit"))
    s = dict(l.split("=", 1) for l in _section(text, "Service"))
    assert "record-crash" in s.get("ExecStopPost", "")
    assert u.get("OnFailure") == "megacook-alert@%n.service"
    assert u.get("StartLimitBurst") == "5"
    assert u.get("StartLimitIntervalSec") in ("300", "300s")


def test_alert_unit_is_oneshot_and_local():
    text = (ROOT / "systemd" / "megacook-alert@.service").read_text()
    assert "Type=oneshot" in text
    assert "alert" in text
    assert "ssh" not in text
    assert "systemctl --user restart" not in text
