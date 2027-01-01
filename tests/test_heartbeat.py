import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from megacook.config import ConfigError, DEFAULT_TEMPLATE, validate
from megacook.heartbeat import (
    Heartbeat, HeartbeatError, classify_peer, decode_message, encode_message,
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


def test_check_config_warns_when_takeover_is_set(cfg, tmp_path, capsys):
    from megacook.cli import main
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('takeover_command = ""', 'takeover_command = "true"', 1)
    path.write_text(text)
    assert main(["check-config", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "split-brain" in out.lower() or "partition" in out.lower()
    assert "configuration OK" in out


def test_default_config_disables_heartbeat(cfg):
    loaded = validate(cfg)
    assert loaded["heartbeat"]["enabled"] is False
    assert loaded["heartbeat"]["peer_url"]
    assert "sentinel.local" in loaded["heartbeat"]["peer_url"] or "bigz.local" in loaded["heartbeat"]["peer_url"] or loaded["heartbeat"]["peer_url"].startswith("http://")


def test_heartbeat_peer_address_comes_from_config(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path, peer_url="http://peer.example:8788")
    assert loaded["heartbeat"]["peer_url"] == "http://peer.example:8788"


@pytest.mark.parametrize("change", [
    {"node_id": "../etc"},
    {"peer_id": "bigz/../x"},
    {"transport": "carrier-pigeon"},
    {"peer_url": "http://user:pass@bigz.local:8788"},
    {"secret_env": "not a var"},
    {"miss_threshold": 0},
    {"miss_threshold": 2},
    {"down_threshold": 2},
])
def test_heartbeat_config_rejects_unsafe_settings(cfg, tmp_path, change):
    with pytest.raises(ConfigError):
        hb_cfg(cfg, tmp_path, **change)


def test_signed_heartbeat_round_trip():
    clock = Clock()
    msg = encode_message("sentinel", clock(), 1, {"router": "ok"}, SECRET)
    body = decode_message(msg, SECRET, now=clock(), max_skew=60, expected_node="sentinel")
    assert body["node_id"] == "sentinel"
    assert body["seq"] == 1
    assert body["status"]["router"] == "ok"


def test_heartbeat_rejects_bad_mac_and_stale_timestamp():
    clock = Clock()
    msg = encode_message("sentinel", clock(), 1, {"router": "ok"}, SECRET)
    with pytest.raises(HeartbeatError):
        decode_message(msg, "other-secret", now=clock(), max_skew=60, expected_node="sentinel")
    tampered = dict(msg)
    tampered["seq"] = 99
    with pytest.raises(HeartbeatError):
        decode_message(tampered, SECRET, now=clock(), max_skew=60, expected_node="sentinel")
    clock.advance(120)
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=clock(), max_skew=60, expected_node="sentinel")
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=Clock().now, max_skew=60, expected_node="bigz")


def test_classify_peer_degraded_then_down():
    assert classify_peer(None, 100, 15, 3, 6) == "unknown"
    assert classify_peer(100, 110, 15, 3, 6) == "healthy"
    assert classify_peer(100, 100 + 15 * 3, 15, 3, 6) == "degraded"
    assert classify_peer(100, 100 + 15 * 6, 15, 3, 6) == "down"


def test_file_transport_mutual_heartbeat(cfg, tmp_path):
    clock = Clock()
    shared = tmp_path / "shared"
    a_cfg = hb_cfg(cfg, tmp_path, node_id="sentinel", peer_id="bigz", shared_dir=str(shared))
    b_cfg = hb_cfg(cfg, tmp_path, node_id="bigz", peer_id="sentinel", shared_dir=str(shared),
                   peer_url="http://sentinel.local:8788")
    env = {"MEGACOOK_HEARTBEAT_SECRET": SECRET}
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok", "autoscaler": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok", "autoscaler": "ok"})
    a.tick()
    b.tick()
    a.tick()
    assert a.peer_status == "healthy"
    assert b.peer_status == "healthy"
    published = json.loads((shared / "sentinel.json").read_text())
    assert published["node_id"] == "sentinel"
    assert "mac" in published
    assert SECRET not in (shared / "sentinel.json").read_text()


def test_file_transport_marks_peer_down_and_runs_hook(cfg, tmp_path):
    clock = Clock()
    hook = tmp_path / "hook"
    hook.write_text("#!/bin/sh\nprintf '%s %s' \"$MEGACOOK_PEER_ID\" \"$MEGACOOK_PEER_STATUS\" > \"$1\"\n")
    hook.chmod(0o755)
    marker = tmp_path / "hook.out"
    loaded = hb_cfg(cfg, tmp_path, on_peer_down=[str(hook), str(marker)])
    env = {
        "MEGACOOK_HEARTBEAT_SECRET": SECRET,
        "OPENROUTER_API_KEY": "must-not-leak",
    }
    node = Heartbeat(loaded, env=env, clock=clock, health=lambda: {"router": "ok"})
    node.tick()
    assert node.peer_status == "unknown"
    clock.advance(15 * 3)
    node.tick()
    assert node.peer_status == "degraded"
    clock.advance(15 * 3)
    node.tick()
    assert node.peer_status == "down"
    assert marker.read_text() == "bigz down"
    # Hook runs once per down transition, not every later tick.
    marker.write_text("unchanged")
    node.tick()
    assert marker.read_text() == "unchanged"


def test_file_transport_ignores_forged_peer_file(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path)
    shared = Path(loaded["heartbeat"]["shared_dir"])
    shared.mkdir(parents=True)
    forged = encode_message("bigz", clock(), 1, {"router": "ok"}, "wrong-secret")
    (shared / "bigz.json").write_text(json.dumps(forged))
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET}, clock=clock,
                     health=lambda: {"router": "ok"})
    node.tick()
    assert node.peer_status == "unknown"


def test_heartbeat_requires_secret_when_enabled(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path)
    with pytest.raises(HeartbeatError):
        Heartbeat(loaded, env={}, clock=Clock(), health=lambda: {})


def test_http_transport_mutual_heartbeat(cfg, tmp_path):
    clock = Clock()
    env = {"MEGACOOK_HEARTBEAT_SECRET": SECRET}
    a_cfg = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0,
                   peer_url="http://127.0.0.1:1")
    b_cfg = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0,
                   node_id="bigz", peer_id="sentinel", peer_url="http://127.0.0.1:1")
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    a.start_server()
    b.start_server()
    try:
        a.peer_url = f"http://127.0.0.1:{b.server_port}"
        b.peer_url = f"http://127.0.0.1:{a.server_port}"
        a.tick()
        b.tick()
        a.tick()
        assert a.peer_status == "healthy"
        assert b.peer_status == "healthy"
    finally:
        a.stop_server()
        b.stop_server()


def test_http_transport_rejects_unauthenticated_post(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET}, clock=clock,
                     health=lambda: {"router": "ok"})
    node.start_server()
    try:
        import urllib.error
        import urllib.request
        req = urllib.request.Request(
            f"http://127.0.0.1:{node.server_port}/heartbeat",
            data=json.dumps({"node_id": "bigz"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as e:
            opener.open(req, timeout=2)
        assert e.value.code in (400, 401, 403)
    finally:
        node.stop_server()


def test_takeover_and_peer_down_hooks_default_off(cfg, tmp_path):
    loaded = validate(cfg)
    assert loaded["heartbeat"]["on_peer_down"] == ""
    assert loaded["heartbeat"]["takeover_command"] == ""
    clock = Clock()
    enabled = hb_cfg(cfg, tmp_path)
    assert enabled["heartbeat"]["on_peer_down"] == ""
    assert enabled["heartbeat"]["takeover_command"] == ""
    marker = tmp_path / "should-not-exist"
    node = Heartbeat(enabled, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET}, clock=clock,
                     health=lambda: {"router": "ok"})
    node.tick()
    clock.advance(15 * 6)
    node.tick()
    assert node.peer_status == "down"
    assert not marker.exists()


def test_disabled_heartbeat_tick_is_noop(cfg, tmp_path):
    loaded = validate(cfg)
    loaded["heartbeat"]["enabled"] = False
    node = Heartbeat(loaded, env={}, clock=Clock(), health=lambda: {})
    result = node.tick()
    assert result["enabled"] is False
    assert node.peer_status == "disabled"


def test_peer_down_alerts_once_and_can_take_over_locally(cfg, tmp_path):
    from megacook.alert import read_alerts

    clock = Clock()
    alert_hook = tmp_path / "alert-hook"
    alert_hook.write_text("#!/bin/sh\nprintf '%s\\n' \"$MEGACOOK_ALERT_KEY\" >> \"$1\"\n")
    alert_hook.chmod(0o755)
    alert_log = tmp_path / "alerts.out"
    takeover = tmp_path / "takeover"
    takeover.write_text("#!/bin/sh\nprintf 'local-takeover %s' \"$MEGACOOK_PEER_ID\" > \"$1\"\n")
    takeover.chmod(0o755)
    takeover_out = tmp_path / "takeover.out"
    loaded = hb_cfg(
        cfg, tmp_path,
        takeover_command=[str(takeover), str(takeover_out)],
        takeover_priority="primary",
    )
    loaded["alert"] = {
        "hook": [str(alert_hook), str(alert_log)],
        "timeout_seconds": 5,
    }
    env = {"MEGACOOK_HEARTBEAT_SECRET": SECRET, "OPENROUTER_API_KEY": "must-not-leak"}
    node = Heartbeat(loaded, env=env, clock=clock, health=lambda: {"router": "ok"})
    peer = encode_message("bigz", clock(), 1, {
        "router": "ok", "takeover_priority": "secondary", "takeover_enabled": False,
    }, SECRET)
    shared = Path(loaded["heartbeat"]["shared_dir"])
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "bigz.json").write_text(json.dumps(peer))
    node.tick()
    clock.advance(15 * 6)
    node.tick()
    assert node.peer_status == "down"
    for _ in range(5):
        node.tick()
    assert takeover_out.read_text() == "local-takeover bigz"
    assert alert_log.read_text().splitlines() == ["peer-down:bigz"]
    node.tick()
    node.tick()
    assert alert_log.read_text().splitlines() == ["peer-down:bigz"]
    alerts = read_alerts(loaded)
    assert alerts["peer-down:bigz"]["open"] is True


def test_peer_recovery_clears_alert_so_later_outage_can_fire(cfg, tmp_path):
    clock = Clock()
    shared = tmp_path / "shared"
    a_cfg = hb_cfg(cfg, tmp_path, shared_dir=str(shared))
    b_cfg = hb_cfg(cfg, tmp_path, node_id="bigz", peer_id="sentinel", shared_dir=str(shared),
                   peer_url="http://sentinel.local:8788")
    env = {"MEGACOOK_HEARTBEAT_SECRET": SECRET}
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    a.tick()
    b.tick()
    a.tick()
    assert a.peer_status == "healthy"
    clock.advance(15 * 6)
    a.tick()
    assert a.peer_status == "down"
    b.tick()
    a.tick()
    assert a.peer_status == "healthy"
    clock.advance(15 * 6)
    a.tick()
    assert a.peer_status == "down"


def test_heartbeat_response_never_kills_or_restarts_peer():
    source = Path(__file__).resolve().parents[1] / "megacook" / "heartbeat.py"
    text = source.read_text()
    for banned in ("systemctl", "ssh ", "kill(", "reboot", "peer_url + \"/restart\""):
        assert banned not in text
    assert "mark" in text.lower() or "peer_status" in text
