"""Fail-closed heartbeat validation (#300).

Every test here fails on the pre-fix code: a signed NaN/huge/coerced
timestamp or sequence pinned a dead peer healthy forever, poisoned the
persisted replay high-water mark, or crashed the loop/startup, and peer
files / HTTP bodies were read unbounded or silently truncated.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from megacook import heartbeat
from megacook.config import validate
from megacook.heartbeat import (
    FileTransport,
    Heartbeat,
    HeartbeatError,
    classify_peer,
    decode_message,
    encode_message,
    sign_payload,
)

SECRET = "test-heartbeat-secret"
NOW = 1_000_000.0


class Clock:
    def __init__(self, now=NOW):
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
    """Sign the pre-fix way (allow_nan) so malformed-but-MAC-valid
    messages a buggy/old peer could send can be constructed."""
    payload = dict(fields)
    body = {k: payload[k] for k in payload if k != "mac"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    payload["mac"] = hmac.new(secret.encode(), canonical, hashlib.sha256).hexdigest()
    return payload


def base_fields(**overrides):
    fields = {"node_id": "bigz", "ts": NOW, "seq": 1, "status": {"router": "ok"}}
    fields.update(overrides)
    return fields


@pytest.mark.parametrize("ts", [
    math.nan, 10 ** 400, str(NOW), True,
])
def test_decode_rejects_non_finite_huge_or_coerced_ts(ts):
    # now=1.0 keeps bool ts (float(True) == 1.0) inside skew on old code.
    now = 1.0 if ts is True else NOW
    msg = signed(base_fields(ts=ts))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=now, max_skew=60, expected_node="bigz")


@pytest.mark.parametrize("seq", [True, 1.0, 1.9, "7", 10 ** 400, 2 ** 63])
def test_decode_rejects_coerced_or_huge_seq(seq):
    msg = signed(base_fields(seq=seq))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="bigz")


@pytest.mark.parametrize("now,max_skew", [
    (math.nan, 60), (NOW, math.nan), (NOW, math.inf),
    (str(NOW), 60), (NOW, "60"), (True, 60),
])
def test_decode_rejects_non_finite_now_or_max_skew(now, max_skew):
    ts = 1.0 if now is True else NOW
    msg = signed(base_fields(ts=ts))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=now, max_skew=max_skew, expected_node="bigz")


@pytest.mark.parametrize("status", [
    {"router": math.nan}, {"router": math.inf}, {"x": "\ud800"},
])
def test_decode_rejects_non_finite_or_surrogate_status(status):
    msg = signed(base_fields(status=status))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="bigz")


def test_decode_rejects_deep_and_cyclic_status_without_crashing():
    deep = {}
    cursor = deep
    for _ in range(2000):
        cursor["x"] = {}
        cursor = cursor["x"]
    cyclic = {}
    cyclic["self"] = cyclic
    for status in (deep, cyclic):
        msg = base_fields(status=status)
        msg["mac"] = "0" * 64
        with pytest.raises(HeartbeatError):
            decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="bigz")


@pytest.mark.parametrize("last_ts,now,interval,miss,down", [
    (math.nan, NOW, 15, 3, 6),
    (math.inf, NOW, 15, 3, 6),
    (NOW, math.nan, 15, 3, 6),
    (NOW, NOW + 10, math.inf, 3, 6),
    (NOW, NOW + 10, 15, math.nan, 6),
    (10 ** 400, NOW, 15, 3, 6),
    ("1000", NOW, 15, 3, 6),
    (True, 1.0, 15, 3, 6),
])
def test_classify_peer_non_finite_never_healthy(last_ts, now, interval, miss, down):
    assert classify_peer(last_ts, now, interval, miss, down) == "down"


def make_node(cfg, tmp_path, state_text=None, **overrides):
    loaded = hb_cfg(cfg, tmp_path, **overrides)
    if state_text is not None:
        state_dir = Path(loaded["server"]["state_dir"])
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "heartbeat-state-sentinel.json").write_text(state_text)
    return Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=lambda: {"router": "ok"})


@pytest.mark.parametrize("state", [
    '{"seq": 1e999}',
    '{"peer_ts": 1' + "0" * 400 + "}",
    '{"peer_ts": NaN}',
    '{"peer_seq": Infinity}',
    '{"seq": -5, "peer_seq": -2, "peer_ts": -100.0}',
    '{"seq": true, "peer_seq": "7", "peer_ts": "990.0"}',
    '{"seq": 1' + "0" * 400 + ', "peer_seq": 1' + "0" * 400 + "}",
    '{"peer_ts": 1e308}',
    '{"peer_ts": 2000000000.0}',
])
def test_load_state_corrupt_values_never_poison_or_crash(cfg, tmp_path, state):
    node = make_node(cfg, tmp_path, state)
    assert node.seq == 0
    assert node.last_peer_seq == 0
    assert node.last_peer_ts is None


def test_load_state_oversized_file_is_ignored(cfg, tmp_path):
    state = json.dumps({"seq": 7, "peer_seq": 3, "peer_ts": NOW}) + " " * 40000
    node = make_node(cfg, tmp_path, state)
    assert node.seq == 0
    assert node.last_peer_seq == 0
    assert node.last_peer_ts is None


def test_load_state_corrupt_peer_ts_keeps_takeover_disabled(cfg, tmp_path):
    # Salvaging per-field must not let a corrupt peer_ts clear the
    # persisted split-brain guard.
    state = json.dumps({
        "seq": 7, "peer_seq": 3, "peer_ts": math.nan,
        "takeover_disabled": True, "peer_role_verified": "yes",
    })
    node = make_node(cfg, tmp_path, state)
    assert node.last_peer_ts is None
    assert node.takeover_disabled is True
    assert node.peer_role_verified is False


def test_fetch_peer_oversized_file_returns_none(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    msg = encode_message("bigz", NOW, 1, {"router": "ok"}, SECRET)
    (shared / "bigz.json").write_text(json.dumps(msg) + " " * (heartbeat.MAX_BODY + 1))
    transport = FileTransport(shared, "sentinel", "bigz")
    assert transport.fetch_peer() is None


def test_fetch_peer_deep_json_returns_none_not_crash(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "bigz.json").write_text("[" * 20000 + "]" * 20000)
    transport = FileTransport(shared, "sentinel", "bigz")
    assert transport.fetch_peer() is None


def test_nan_peer_file_does_not_pin_peer_healthy(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path)
    shared = Path(loaded["heartbeat"]["shared_dir"])
    shared.mkdir(parents=True, exist_ok=True)
    msg = signed(base_fields(ts=math.nan))
    (shared / "bigz.json").write_text(json.dumps(msg))
    clock = Clock()
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=clock, health=lambda: {"router": "ok"})
    node.tick()
    assert node.peer_status != "healthy"
    assert node.last_peer_ts is None
    clock.advance(15 * 6)
    node.tick()
    assert node.peer_status == "down"


def serve_body(body: bytes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_fetch_http_peer_rejects_oversized_body_instead_of_truncating(cfg, tmp_path):
    msg = encode_message("bigz", NOW, 1, {"router": "ok"}, SECRET)
    body = json.dumps(msg).encode() + b" " * (heartbeat.MAX_BODY + 1)
    server = serve_body(body)
    try:
        node = make_node(cfg, tmp_path, transport="http", bind="127.0.0.1", port=0)
        node.peer_url = f"http://127.0.0.1:{server.server_address[1]}"
        assert node._fetch_http_peer() is None
    finally:
        server.shutdown()
        server.server_close()


