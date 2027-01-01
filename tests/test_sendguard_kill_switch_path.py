"""Configured kill-switch path must stop alert/heartbeat hook sends (#482).

SECURITY.md promises sendguard honours both the configured
``security.kill_switch_path`` and ``/etc/megacook/kill-switch``.  In the
user layout the configured path is ``~/.config/megacook/kill-switch``;
alert and heartbeat reserved their external hook sends without passing
it, so creating that switch stopped router model calls but hooks kept
sending.
"""

from pathlib import Path

import pytest

from megacook import alert as alert_mod
from megacook import heartbeat as heartbeat_mod
from megacook.alert import raise_alert
from megacook.config import validate
from megacook.heartbeat import Heartbeat
from megacook.sendguard import SendGuardError


@pytest.fixture(autouse=True)
def _no_env_switch(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


def _alert_calls(cfg, monkeypatch):
    calls = []
    cfg["alert"] = {"hook": ["/bin/true"], "timeout_seconds": 5}
    monkeypatch.setattr(
        alert_mod, "run_command",
        lambda command, timeout, env=None, extra=None, hide=None: calls.append(command))
    return calls


def test_alert_hook_refused_by_configured_kill_switch(cfg, monkeypatch):
    calls = _alert_calls(cfg, monkeypatch)
    Path(cfg["security"]["kill_switch_path"]).touch()
    assert raise_alert(cfg, "unit-failed:x.service", "boom",
                       clock=lambda: 123.0) is True
    assert calls == []


def test_alert_hook_runs_once_when_switch_absent(cfg, monkeypatch):
    calls = _alert_calls(cfg, monkeypatch)
    assert raise_alert(cfg, "unit-failed:x.service", "boom",
                       clock=lambda: 123.0) is True
    assert len(calls) == 1
    # Same open incident: duplicate suppressed, hook not re-run.
    assert raise_alert(cfg, "unit-failed:x.service", "boom",
                       clock=lambda: 124.0) is False
    assert len(calls) == 1


def _heartbeat(cfg, tmp_path, **overrides):
    h = cfg.setdefault("heartbeat", {})
    h.update({
        "enabled": True,
        "node_id": "sentinel",
        "peer_id": "bigz",
        "transport": "file",
        "shared_dir": str(tmp_path / "shared"),
        "bind": "127.0.0.1",
        "port": 8788,
        "peer_url": "http://bigz.local:8788",
        "interval_seconds": 15,
        "miss_threshold": 3,
        "down_threshold": 6,
        "max_skew_seconds": 60,
        "secret_env": "MEGACOOK_HEARTBEAT_SECRET",
        "on_peer_down": "",
        "takeover_command": "",
        "hook_timeout_seconds": 5,
    })
    h.update(overrides)
    loaded = validate(cfg)
    return Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": "test-secret"},
                     clock=lambda: 1_000_000.0,
                     health=lambda: {"router": "ok"})


def test_heartbeat_hook_reservation_refused_by_configured_kill_switch(cfg, tmp_path):
    node = _heartbeat(cfg, tmp_path)
    node.watch_started = 1_000_000.0
    Path(cfg["security"]["kill_switch_path"]).touch()
    with pytest.raises(SendGuardError):
        node._reserve_hook("on-peer-down")


def test_heartbeat_hook_reservation_allowed_when_switch_absent(cfg, tmp_path):
    node = _heartbeat(cfg, tmp_path)
    node.watch_started = 1_000_000.0
    assert node._reserve_hook("on-peer-down") is not None
    # At-most-once unchanged: same incident reserves only once.
    assert node._reserve_hook("on-peer-down") is None


def test_heartbeat_on_peer_down_hook_not_run_under_configured_switch(
        cfg, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        heartbeat_mod, "run_command",
        lambda command, timeout, env=None, extra=None, hide=None: calls.append(command))
    node = _heartbeat(cfg, tmp_path, on_peer_down=["/bin/true"])
    node.watch_started = 1_000_000.0
    Path(cfg["security"]["kill_switch_path"]).touch()
    node._on_down()
    assert calls == []
