"""Behavioural coverage for heartbeat validation, storage, HTTP and run loop."""
from __future__ import annotations

import http.client
import json
import logging
import signal
import threading
from pathlib import Path

import pytest

from megacook import heartbeat
from megacook.config import validate
from megacook.heartbeat import (
    FileTransport,
    Heartbeat,
    HeartbeatError,
    decode_message,
    encode_message,
    sign_payload,
)

SECRET = "test-heartbeat-secret"


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def hb_cfg(cfg, tmp_path, **overrides):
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
    return validate(cfg)


def signed(fields, secret=SECRET):
    payload = dict(fields)
    payload["mac"] = sign_payload(payload, secret)
    return payload


def send_raw(port, method, path, headers, body=b""):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path, skip_accept_encoding=True)
        for key, value in headers.items():
            conn.putheader(key, value)
        conn.endheaders()
        if body:
            conn.send(body)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, json.loads(data)
    finally:
        conn.close()


def test_decode_message_rejects_non_object_and_missing_mac():
    with pytest.raises(HeartbeatError, match="must be an object"):
        decode_message([], SECRET, now=1000.0, max_skew=60, expected_node="sentinel")
    with pytest.raises(HeartbeatError, match="mac missing"):
        decode_message({}, SECRET, now=1000.0, max_skew=60, expected_node="sentinel")


def test_decode_message_turns_compare_digest_error_into_mac_mismatch(monkeypatch):
    msg = encode_message("sentinel", 1000.0, 1, {"router": "ok"}, SECRET)

    def boom(left, right):
        raise TypeError("digest type mismatch")

    monkeypatch.setattr(heartbeat.hmac, "compare_digest", boom)
    with pytest.raises(HeartbeatError, match="mac mismatch"):
        decode_message(msg, SECRET, now=1000.0, max_skew=60, expected_node="sentinel")


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"node_id": "sentinel", "seq": 1, "status": {"router": "ok"}},
         "timestamp or sequence is invalid"),
        ({"node_id": "sentinel", "ts": "not-a-float", "seq": 1, "status": {"router": "ok"}},
         "timestamp or sequence is invalid"),
        ({"node_id": "sentinel", "ts": 1000.0, "seq": 0, "status": {"router": "ok"}},
         "sequence is invalid"),
        ({"node_id": "sentinel", "ts": 1000.0, "seq": 1, "status": "ok"},
         "status must be an object"),
    ],
)
def test_decode_message_validates_timestamp_sequence_and_status(fields, match):
    msg = signed(fields)
    with pytest.raises(HeartbeatError, match=match):
        decode_message(msg, SECRET, now=1000.0, max_skew=60, expected_node="sentinel")


def test_file_transport_fetch_peer_returns_none_for_corrupt_json(tmp_path):
    shared = tmp_path / "shared"
    transport = FileTransport(shared, "sentinel", "bigz")
    shared.mkdir()
    (shared / "bigz.json").write_text("{broken")
    assert transport.fetch_peer() is None


def test_load_state_ignores_corrupt_or_invalid_state_files(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path)
    state_dir = Path(loaded["server"]["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "heartbeat-state-sentinel.json"
    env = {"MEGACOOK_HEARTBEAT_SECRET": SECRET}
    for content in ("{not json", "[1, 2, 3]", '{"seq": "not-a-number"}'):
        path.write_text(content)
        node = Heartbeat(loaded, env=env, clock=Clock(), health=lambda: {"router": "ok"})
        assert node.seq == 0
        assert node.last_peer_seq == 0
        assert node.last_peer_ts is None


def test_load_state_restores_persisted_fields(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path)
    state_dir = Path(loaded["server"]["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "heartbeat-state-sentinel.json").write_text(json.dumps({
        "seq": 7,
        "peer_seq": 3,
        "peer_ts": 990.0,
        "takeover_disabled": True,
        "peer_role_verified": True,
        "takeover_done": True,
        "peer_role": {"router": "ok"},
    }))
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=lambda: {"router": "ok"})
    assert node.seq == 7
    assert node.last_peer_seq == 3
    assert node.last_peer_ts == 990.0
    assert node.takeover_disabled is True
    assert node.peer_role_verified is True
    assert node.takeover_done is True
    assert node.last_peer_status == {"router": "ok"}


def test_probe_health_falls_back_to_router_down_when_probe_raises(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path)

    def broken():
        raise RuntimeError("probe failed")

    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=broken)
    result = node.tick()
    assert result["peer_status"] == "unknown"
    assert node.last_message["status"]["router"] == "down"


def test_probe_health_uses_check_router_when_no_health_callable(cfg, tmp_path, monkeypatch):
    import megacook.health as health_mod

    calls = []

    def fake_check(config):
        calls.append(config)
        return {"ok": True, "status": "ok"}

    monkeypatch.setattr(health_mod, "check_router", fake_check)
    loaded = hb_cfg(cfg, tmp_path)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=None)
    result = node.tick()
    assert calls == [loaded]
    assert node.last_message["status"]["router"] == "ok"
    assert result["seq"] == 1


def test_http_post_rejects_malformed_bodies(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=lambda: {"router": "ok"})
    node.start_server()
    try:
        cases = [
            ({"Content-Length": "abc"}, b""),
            ({}, b""),
            ({"Content-Length": str(heartbeat.MAX_BODY + 1)}, b""),
            ({"Content-Length": "5"}, b"{bad!"),
        ]
        for headers, body in cases:
            status, payload = send_raw(node.server_port, "POST", "/heartbeat", headers, body)
            assert status == 401
            assert payload["error"] == "unauthenticated heartbeat"
    finally:
        node.stop_server()


def test_http_unknown_paths_return_404(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=lambda: {"router": "ok"})
    node.start_server()
    try:
        status, payload = send_raw(node.server_port, "GET", "/nope", {})
        assert status == 404
        assert payload["error"] == "not found"
        status, payload = send_raw(node.server_port, "POST", "/nope",
                                   {"Content-Length": "2"}, b"{}")
        assert status == 404
        assert payload["error"] == "not found"
    finally:
        node.stop_server()


def test_http_post_accepts_signed_peer_heartbeat(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    node.start_server()
    try:
        msg = encode_message("bigz", clock(), 1, {"router": "ok"}, SECRET)
        body = json.dumps(msg).encode()
        status, payload = send_raw(
            node.server_port, "POST", "/heartbeat",
            {"Content-Type": "application/json", "Content-Length": str(len(body))},
            body,
        )
        assert status == 200
        assert payload == {"status": "ok"}
        assert node.last_peer_seq == 1
        assert node.last_peer_ts == clock()
        assert node.last_peer_status == {"router": "ok"}
        assert node.fresh_peer is True
        assert node.peer_role_verified is True
    finally:
        node.stop_server()


def test_accept_peer_ignores_newer_sequence_with_older_timestamp(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    first = {"node_id": "bigz", "ts": 1000.0, "seq": 5,
             "status": {"router": "ok"}, "mac": "x"}
    second = {"node_id": "bigz", "ts": 999.0, "seq": 6,
              "status": {"router": "bad"}, "mac": "x"}
    node._accept_peer(first)
    assert node.last_peer_seq == 5
    node._accept_peer(second)
    assert node.last_peer_seq == 5
    assert node.last_peer_ts == 1000.0
    assert node.last_peer_status == {"router": "ok"}


def test_fetch_http_peer_rejects_heartbeat_signed_with_wrong_secret(cfg, tmp_path, caplog):
    clock = Clock()
    remote_cfg = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0,
                        node_id="bigz", peer_id="sentinel", peer_url="http://127.0.0.1:1")
    remote = Heartbeat(remote_cfg, env={"MEGACOOK_HEARTBEAT_SECRET": "wrong-secret"},
                       clock=clock, health=lambda: {"router": "ok"})
    remote.start_server()
    try:
        remote.tick()
        local_cfg = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0,
                           node_id="sentinel", peer_id="bigz")
        local = Heartbeat(local_cfg, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                          clock=clock, health=lambda: {"router": "ok"})
        local.peer_url = f"http://127.0.0.1:{remote.server_port}"
        with caplog.at_level(logging.WARNING, logger="megacook"):
            assert local._fetch_http_peer() is None
        assert "rejected peer heartbeat" in caplog.text
    finally:
        remote.stop_server()


def test_peer_age_status_is_unknown_before_first_tick(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    assert node._peer_age_status(clock()) == "unknown"
    clock.advance(300)
    assert node._peer_age_status(clock()) == "unknown"


def test_peer_down_hook_failure_is_logged_not_raised(cfg, tmp_path, monkeypatch, caplog):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path, on_peer_down=["/bin/true"])
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})

    def broken(*args, **kwargs):
        raise RuntimeError("hook exploded")

    monkeypatch.setattr(heartbeat, "run_command", broken)
    node.tick()
    assert node.peer_status == "unknown"
    clock.advance(15 * 6)
    with caplog.at_level(logging.ERROR, logger="megacook"):
        node.tick()
    assert node.peer_status == "down"
    assert "on_peer_down hook failed" in caplog.text


def test_takeover_skips_when_persisted_peer_claims_primary(cfg, tmp_path):
    clock = Clock()
    marker = tmp_path / "takeover.out"
    takeover = tmp_path / "takeover.sh"
    takeover.write_text("#!/bin/sh\nprintf 'ran' > \"$1\"\n")
    takeover.chmod(0o755)
    loaded = hb_cfg(cfg, tmp_path,
                    takeover_command=[str(takeover), str(marker)],
                    takeover_priority="primary")
    state_dir = Path(loaded["server"]["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "heartbeat-state-sentinel.json").write_text(json.dumps({
        "seq": 1, "peer_seq": 1, "peer_ts": 1_000_000.0,
        "takeover_disabled": False, "peer_role_verified": True,
        "takeover_done": False,
        "peer_role": {"router": "ok", "takeover_priority": "primary"},
    }))
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    assert node.peer_role_verified is True
    node.tick()
    clock.advance(15 * 6)
    for _ in range(6):
        node.tick()
    assert node.peer_status == "down"
    assert node.down_ticks == 6
    assert node.takeover_done is False
    assert not marker.exists()


def test_takeover_hook_failure_is_logged_and_not_marked_done(cfg, tmp_path, monkeypatch, caplog):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path, takeover_command=["/bin/true"],
                    takeover_priority="primary")
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    peer = encode_message("bigz", clock(), 1, {
        "router": "ok", "takeover_priority": "secondary", "takeover_enabled": False,
    }, SECRET)
    shared = Path(loaded["heartbeat"]["shared_dir"])
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "bigz.json").write_text(json.dumps(peer))
    node.tick()
    assert node.peer_status == "healthy"

    calls = []

    def broken(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("takeover failed")

    monkeypatch.setattr(heartbeat, "run_command", broken)
    clock.advance(15 * 6)
    with caplog.at_level(logging.ERROR, logger="megacook"):
        for _ in range(6):
            node.tick()
    assert node.peer_status == "down"
    assert node.down_ticks == 6
    assert calls
    assert node.takeover_done is False
    assert "takeover_command hook failed" in caplog.text


def test_http_tick_starts_server_and_stops_it_cleanly(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0,
                    peer_url="http://127.0.0.1:1")
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    assert node.server is None
    try:
        result = node.tick()
        assert node.server is not None
        port = node.server_port
        assert isinstance(port, int) and port > 0
        assert result["seq"] == 1
        node.tick()
        assert node.server_port == port
    finally:
        node.stop_server()
    assert node.server is None


class FakeEvent:
    instances = []
    on_wait = None

    def __init__(self):
        self.flag = False
        self.wait_timeouts = []
        FakeEvent.instances.append(self)

    def is_set(self):
        return self.flag

    def set(self):
        self.flag = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if FakeEvent.on_wait is not None:
            callback = FakeEvent.on_wait
            FakeEvent.on_wait = None
            callback()
        return self.flag


class ThreadingProxy:
    Event = FakeEvent

    def __getattr__(self, name):
        return getattr(threading, name)


class SignalProxy:
    SIGTERM = signal.SIGTERM
    SIGINT = signal.SIGINT

    def __init__(self):
        self.registered = []

    def signal(self, signum, handler):
        self.registered.append((signum, handler))


def trigger_registered_signals(sig):
    def trigger():
        for _, handler in sig.registered:
            handler(signal.SIGTERM, None)

    return trigger


def test_run_registers_signals_logs_tick_failure_and_waits_when_disabled(
        cfg, tmp_path, monkeypatch, caplog):
    FakeEvent.instances.clear()
    loaded = validate(cfg)
    loaded["heartbeat"]["enabled"] = False
    node = Heartbeat(loaded, env={}, clock=Clock(), health=lambda: {})
    sig = SignalProxy()
    monkeypatch.setattr(heartbeat, "threading", ThreadingProxy())
    monkeypatch.setattr(heartbeat, "signal", sig)
    calls = []

    def failing_tick():
        calls.append(1)
        raise RuntimeError("cycle boom")

    monkeypatch.setattr(node, "tick", failing_tick)
    FakeEvent.on_wait = trigger_registered_signals(sig)
    try:
        with caplog.at_level(logging.ERROR, logger="megacook"):
            node.run()
    finally:
        FakeEvent.on_wait = None
    assert len(calls) == 1
    assert [signum for signum, _ in sig.registered] == [signal.SIGTERM, signal.SIGINT]
    event = FakeEvent.instances[-1]
    assert event.is_set() is True
    assert event.wait_timeouts == [30]
    assert "heartbeat cycle failed" in caplog.text


def test_run_starts_http_server_ticks_and_stops_server(cfg, tmp_path, monkeypatch):
    FakeEvent.instances.clear()
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0,
                    peer_url="http://127.0.0.1:1")
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    sig = SignalProxy()
    monkeypatch.setattr(heartbeat, "threading", ThreadingProxy())
    monkeypatch.setattr(heartbeat, "signal", sig)
    FakeEvent.on_wait = trigger_registered_signals(sig)
    try:
        node.run()
    finally:
        FakeEvent.on_wait = None
    assert node.server is None
    assert node.seq == 1
    assert node.last_message is not None
    assert node.last_message["node_id"] == "sentinel"
    event = FakeEvent.instances[-1]
    assert event.is_set() is True
    assert event.wait_timeouts == [15]
