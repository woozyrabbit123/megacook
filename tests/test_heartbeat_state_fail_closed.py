"""Heartbeat peer/state input must fail closed, never read as healthy.

A non-finite peer timestamp used to sail through the skew check
(``abs(now - nan) > max_skew`` is False) and then classify as "healthy"
forever, suppressing the down alert and takeover.  Persisted state and
the shared peer file were read unbounded, followed planted links, and
trusted duplicate keys / NaN / wrong-typed fields, with partial mutation
when a later field was invalid.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path

import pytest

from megacook.config import validate
from megacook.heartbeat import (
    FileTransport,
    Heartbeat,
    HeartbeatError,
    classify_peer,
    decode_message,
    encode_message,
)

SECRET = "test-heartbeat-secret"
NOW = 1_000_000.0


def signed(fields, secret=SECRET):
    """Sign the way a peer on the wire would, incl. non-finite values."""
    payload = dict(fields)
    body = {k: payload[k] for k in payload if k != "mac"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    payload["mac"] = hmac.new(secret.encode(), canonical, hashlib.sha256).hexdigest()
    return payload


def good_fields(**overrides):
    fields = {"node_id": "sentinel", "ts": NOW, "seq": 1,
              "status": {"router": "ok"}}
    fields.update(overrides)
    return fields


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


def load_node(cfg, tmp_path, content):
    loaded = hb_cfg(cfg, tmp_path)
    state_dir = Path(loaded["server"]["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "heartbeat-state-sentinel.json"
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=lambda: NOW, health=lambda: {"router": "ok"})


def assert_defaults(node):
    assert node.seq == 0
    assert node.last_peer_seq == 0
    assert node.last_peer_ts is None
    assert node.takeover_disabled is False
    assert node.peer_role_verified is False
    assert node.takeover_done is False
    assert node.last_peer_status == {}


# --- decode_message -------------------------------------------------------

@pytest.mark.parametrize("ts", [float("nan"), float("inf"), float("-inf"),
                                True, str(NOW), -1.0, None, 10**400])
def test_decode_rejects_non_finite_or_wrong_typed_ts(ts):
    msg = signed(good_fields(ts=ts))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="sentinel")


@pytest.mark.parametrize("seq", [True, 1.9, "1", -1, None])
def test_decode_rejects_wrong_typed_seq(seq):
    msg = signed(good_fields(seq=seq))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="sentinel")


@pytest.mark.parametrize("now,max_skew", [(float("nan"), 60), (float("inf"), 60),
                                          (NOW, float("nan")), (NOW, float("inf")),
                                          (NOW, -1), (True, 60), (NOW, True)])
def test_decode_rejects_invalid_clock_or_skew(now, max_skew):
    msg = signed(good_fields())
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=now, max_skew=max_skew,
                       expected_node="sentinel")


@pytest.mark.parametrize("secret,node", [("", "sentinel"), (None, "sentinel"),
                                         (SECRET, None), (SECRET, 7), (SECRET, "")])
def test_decode_rejects_missing_secret_or_expected_node(secret, node):
    msg = signed(good_fields())
    with pytest.raises(HeartbeatError):
        decode_message(msg, secret, now=NOW, max_skew=60, expected_node=node)


def test_decode_rejects_non_finite_status_value():
    msg = signed(good_fields(status={"router": float("nan")}))
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="sentinel")


def test_decode_deeply_nested_status_is_heartbeat_error_not_recursion():
    status = current = {}
    for _ in range(2000):
        current["x"] = {}
        current = current["x"]
    msg = good_fields(status=status)
    msg["mac"] = "0" * 64
    with pytest.raises(HeartbeatError):
        decode_message(msg, SECRET, now=NOW, max_skew=60, expected_node="sentinel")


def test_decode_valid_message_unchanged():
    msg = encode_message("sentinel", NOW, 3, {"router": "ok"}, SECRET)
    body = decode_message(msg, SECRET, now=NOW, max_skew=60,
                          expected_node="sentinel")
    assert body["ts"] == NOW and body["seq"] == 3
    assert body["status"] == {"router": "ok"}


# --- classify_peer --------------------------------------------------------

@pytest.mark.parametrize("args", [
    (float("nan"), NOW, 15, 3, 6),
    (float("inf"), NOW, 15, 3, 6),
    (NOW + 10**9, NOW, 15, 3, 6),          # far-future state: not healthy
    (NOW, float("nan"), 15, 3, 6),
    (NOW, NOW, float("nan"), 3, 6),
    (NOW, NOW, -15, 3, 6),
    (NOW, NOW, 15, float("inf"), 6),
    (NOW, NOW, 15, 6, 3),                  # down before miss is nonsense
    (True, NOW, 15, 3, 6),
    (10**400, NOW, 15, 3, 6),
])
def test_classify_peer_invalid_inputs_are_unknown_never_healthy(args):
    assert classify_peer(*args) == "unknown"


def test_classify_peer_valid_inputs_unchanged():
    assert classify_peer(NOW, NOW + 10, 15, 3, 6) == "healthy"
    assert classify_peer(NOW, NOW + 45, 15, 3, 6) == "degraded"
    assert classify_peer(NOW, NOW + 90, 15, 3, 6) == "down"
    assert classify_peer(None, NOW, 15, 3, 6) == "unknown"


# --- FileTransport.fetch_peer ---------------------------------------------

def fetch(tmp_path, content, name="bigz.json"):
    shared = tmp_path / "shared"
    shared.mkdir(exist_ok=True)
    path = shared / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return FileTransport(shared, "sentinel", "bigz").fetch_peer()


def test_fetch_peer_rejects_duplicate_keys_and_nan(tmp_path):
    assert fetch(tmp_path, '{"node_id": "bigz", "node_id": "sentinel"}') is None
    assert fetch(tmp_path, '{"node_id": "bigz", "ts": NaN}') is None
    assert fetch(tmp_path, '{"node_id": "bigz", "ts": Infinity}') is None


def test_fetch_peer_rejects_oversized_and_deep_and_non_utf8(tmp_path):
    big = json.dumps({"node_id": "bigz", "status": {"pad": "x" * 9000}})
    assert fetch(tmp_path, big) is None
    assert fetch(tmp_path, "[" * 4000 + "]" * 4000) is None
    assert fetch(tmp_path, b'{"node_id": "\xff"}') is None


def test_fetch_peer_rejects_planted_symlink_and_hardlink(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"node_id": "bigz"}))
    (shared / "bigz.json").symlink_to(target)
    assert FileTransport(shared, "sentinel", "bigz").fetch_peer() is None
    (shared / "bigz.json").unlink()
    os.link(target, shared / "bigz.json")
    assert FileTransport(shared, "sentinel", "bigz").fetch_peer() is None


def test_fetch_peer_valid_file_unchanged(tmp_path):
    msg = encode_message("bigz", NOW, 1, {"router": "ok"}, SECRET)
    assert fetch(tmp_path, json.dumps(msg)) == msg


# --- persisted state -------------------------------------------------------

@pytest.mark.parametrize("content", [
    '{"seq": 7, "peer_ts": NaN}',
    '{"seq": 7, "peer_ts": Infinity}',
    '{"seq": 7, "seq": 8}',
    '{"seq": true}',
    '{"seq": 7.9}',
    '{"seq": -1}',
    '{"peer_seq": -1}',
    '{"seq": 7, "peer_seq": "not-a-number"}',   # no partial mutation
    '{"takeover_disabled": "false"}',
    '{"peer_role_verified": 1}',
    '{"takeover_done": "yes"}',
    '{"peer_role": "primary"}',
    '{"peer_ts": 1' + "0" * 400 + '}',
    "[" * 4000 + "]" * 4000,
])
def test_load_state_corrupt_or_wrong_typed_is_all_defaults(cfg, tmp_path, content):
    assert_defaults(load_node(cfg, tmp_path, content))


def test_load_state_oversized_and_non_utf8_are_defaults(cfg, tmp_path):
    big = json.dumps({"seq": 7, "peer_role": {"pad": "x" * 70000}})
    assert_defaults(load_node(cfg, tmp_path, big))
    assert_defaults(load_node(cfg, tmp_path, b'{"seq": "\xff"}'))


def test_load_state_planted_symlink_and_hardlink_are_defaults(cfg, tmp_path):
    loaded = hb_cfg(cfg, tmp_path)
    state_dir = Path(loaded["server"]["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"seq": 7, "peer_seq": 3, "peer_ts": NOW}))
    path = state_dir / "heartbeat-state-sentinel.json"
    path.symlink_to(target)
    env = {"MEGACOOK_HEARTBEAT_SECRET": SECRET}
    node = Heartbeat(loaded, env=env, clock=lambda: NOW,
                     health=lambda: {"router": "ok"})
    assert_defaults(node)
    path.unlink()
    os.link(target, path)
    node = Heartbeat(loaded, env=env, clock=lambda: NOW,
                     health=lambda: {"router": "ok"})
    assert_defaults(node)


def test_load_state_valid_file_unchanged(cfg, tmp_path):
    node = load_node(cfg, tmp_path, json.dumps({
        "seq": 7, "peer_seq": 3, "peer_ts": NOW - 10,
        "takeover_disabled": True, "peer_role_verified": True,
        "takeover_done": False, "peer_role": {"router": "ok"},
    }))
    assert node.seq == 7
    assert node.last_peer_seq == 3
    assert node.last_peer_ts == NOW - 10
    assert node.takeover_disabled is True
    assert node.peer_role_verified is True
    assert node.last_peer_status == {"router": "ok"}
