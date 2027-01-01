"""Retried external sends must not go out twice (sendguard coverage).

Covers the non-email send paths routed through
``sendguard.reserve_external_send`` (alert hook, heartbeat hooks, consult
browser submit) plus remote-queue enqueue's stable idempotency key.
All transports are mocked; nothing leaves the process.
"""
from pathlib import Path

import pytest

from megacook import alert as alert_mod
from megacook import heartbeat as heartbeat_mod
from megacook.alert import raise_alert
from megacook.consult import reader
from megacook.heartbeat import Heartbeat
from megacook.remote_queue import QueueClient, QueueStore, handle_store_request
from megacook.sendguard import SendGuardError, reserve_external_send


@pytest.fixture(autouse=True)
def _no_kill_switch(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


def test_reserve_external_send_is_at_most_once(tmp_path):
    store = tmp_path / "sendguard.sqlite3"
    assert reserve_external_send(store, "task-1:send") is True
    assert reserve_external_send(store, "task-1:send") is False
    assert reserve_external_send(store, "task-2:send") is True
    with pytest.raises(SendGuardError):
        reserve_external_send(store, "  ")


def test_alert_hook_retry_does_not_send_twice(cfg, monkeypatch):
    calls = []
    cfg["alert"] = {"hook": ["/bin/true"], "timeout_seconds": 5}
    monkeypatch.setattr(alert_mod, "run_command",
                        lambda *a, **k: calls.append(k["extra"]))
    assert raise_alert(cfg, "unit-failed:x.service", "boom", clock=lambda: 123.0) is True
    assert len(calls) == 1
    assert calls[0]["MEGACOOK_IDEMPOTENCY_KEY"] == "alert:unit-failed:x.service:123.0"

    # Retry of the same incident, even with alerts.json lost: sendguard's
    # persisted reservation suppresses the hook.
    (Path(cfg["server"]["state_dir"]) / "alerts.json").unlink()
    assert raise_alert(cfg, "unit-failed:x.service", "boom", clock=lambda: 123.0) is True
    assert len(calls) == 1

    # A genuinely new incident (later opened-at) sends again.
    (Path(cfg["server"]["state_dir"]) / "alerts.json").unlink()
    assert raise_alert(cfg, "unit-failed:x.service", "boom again", clock=lambda: 456.0) is True
    assert len(calls) == 2


def _heartbeat(cfg, monkeypatch, calls):
    hb = Heartbeat.__new__(Heartbeat)
    hb.cfg = cfg
    hb.h = {"peer_id": "peer1", "hook_timeout_seconds": 5,
            "on_peer_down": ["/bin/true"], "takeover_command": ["/bin/true"],
            "takeover_priority": "primary", "down_threshold": 3}
    hb.env = {}
    hb.clock = lambda: 1000.0
    hb.last_peer_ts = 900.0
    hb.watch_started = 800.0
    hb.last_peer_status = {}
    hb.peer_role_verified = True
    hb.takeover_disabled = False
    hb.takeover_done = False
    hb.down_ticks = 3
    monkeypatch.setattr(heartbeat_mod, "raise_alert", lambda *a, **k: True)
    monkeypatch.setattr(heartbeat_mod, "run_command",
                        lambda *a, **k: calls.append(k["extra"]))
    monkeypatch.setattr(Heartbeat, "_save_state", lambda self: None)
    return hb


def test_heartbeat_hooks_retry_does_not_send_twice(cfg, monkeypatch):
    calls = []
    hb = _heartbeat(cfg, monkeypatch, calls)
    hb._on_down()          # on_peer_down hook + takeover hook
    assert len(calls) == 2
    assert {c["MEGACOOK_IDEMPOTENCY_KEY"] for c in calls} == {
        "heartbeat:on-peer-down:peer1:900.0", "heartbeat:takeover:peer1:900.0"}

    # Restart/retry of the same down incident: neither hook runs again.
    hb2 = _heartbeat(cfg, monkeypatch, calls)
    hb2._on_down()
    assert len(calls) == 2


class _FakeTab:
    def __init__(self):
        self.presses = 0
        self.inserted = []

    def eval(self, expression, timeout=None, await_promise=True):
        if "NO-COMPOSER" in expression:
            return "OK:TEXTAREA"
        if "Math.max" in expression:
            return 10
        if "t.includes(m)" in expression:
            return True
        return None

    def insert_text(self, text):
        self.inserted.append(text)

    def press_enter(self):
        self.presses += 1

    def click_xy(self, x, y):  # pragma: no cover - enter path delivers
        raise AssertionError("click fallback should not run")


def test_consult_submit_retry_does_not_send_twice(tmp_path):
    store = tmp_path / "sendguard.sqlite3"
    tab = _FakeTab()
    marker = "JARVIS-CONSULT-MARKER:c1:propose"
    first = reader.submit_prompt(tab, "hello " + marker, marker,
                                 sleep=lambda s: None, sendguard_store=store)
    assert first["status"] == "delivered"
    assert tab.presses == 1

    second = reader.submit_prompt(tab, "hello " + marker, marker,
                                  sleep=lambda s: None, sendguard_store=store)
    assert second["status"] == "duplicate-suppressed"
    assert tab.presses == 1


def test_remote_queue_enqueue_retry_with_idempotency_key(tmp_path):
    store = QueueStore(str(tmp_path / "queue.json"))

    class LocalClient(QueueClient):
        def request(self, method, path, body=None, timeout=None):
            code, payload = handle_store_request(store, method, "/queue" + path, body)
            assert code in (200, 201), payload
            return payload

    client = LocalClient("http://127.0.0.1:9")
    first = client.enqueue("do it", idempotency_key="task-42")
    second = client.enqueue("do it", idempotency_key="task-42")
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert first["job"]["id"] == second["job"]["id"] == "task-42"
    assert store.status()["counts"]["total"] == 1
