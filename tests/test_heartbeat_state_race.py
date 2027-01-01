"""Regression tests for concurrent Heartbeat._save_state writes."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from megacook import heartbeat
from megacook.config import validate
from megacook.heartbeat import Heartbeat

SECRET = "test-heartbeat-secret"


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def hb_cfg(cfg, tmp_path):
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
    return validate(cfg)


def test_concurrent_save_state_uses_unique_temp_and_keeps_max_seq(cfg, tmp_path, monkeypatch):
    loaded = hb_cfg(cfg, tmp_path)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": SECRET},
                     clock=Clock(), health=lambda: {"router": "ok"})
    node.seq = 5
    node.last_peer_seq = 3
    node._save_state()
    node.seq = 42
    node.last_peer_seq = 17

    real_replace = os.replace
    barrier = threading.Barrier(2, timeout=0.5)
    errors = []

    def synced_replace(src, dst, *args, **kwargs):
        if "heartbeat-state-" in Path(src).name:
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(heartbeat.os, "replace", synced_replace)

    def save():
        try:
            node._save_state()
        except BaseException as exc:  # noqa: BLE001 - collect every failure mode
            errors.append(repr(exc))

    threads = [threading.Thread(target=save) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    monkeypatch.undo()

    assert errors == []
    path = Path(loaded["server"]["state_dir"]) / "heartbeat-state-sentinel.json"
    data = json.loads(path.read_text())
    assert data["seq"] == 42
    assert data["peer_seq"] == 17
    assert (path.stat().st_mode & 0o777) == 0o600
    leftovers = [p.name for p in path.parent.iterdir() if p.name != path.name]
    assert leftovers == []
