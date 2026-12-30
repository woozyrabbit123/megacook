"""Breaker falsifiers for PR #2 (two-machine heartbeat, self-heal, alerts, backups).

Each xfail(strict=True) test asserts the acceptance claim. A failure here means the
claim is currently false. Do not flip these to passing without a production fix.
"""
from __future__ import annotations

import copy
import json
import os
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from megacook.alert import raise_alert
from megacook.autoscaler import make_adapter
from megacook.backup import backup, list_backups, prune, restore
from megacook.config import DEFAULT_TEMPLATE, validate
from megacook.heartbeat import Heartbeat, HeartbeatError, decode_message, encode_message
from megacook.store import Store

CANARY = "CANARY-SECRET-123"
OR = "recursive/flint-v1.1:free"
ROOT = Path(__file__).resolve().parents[1]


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
        "port": 0,
        "peer_url": "http://127.0.0.1:1",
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


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    if "[backup]" not in text:
        text += f'\n[backup]\ndir = "{tmp_path / "backups"}"\nkeep = 3\n'
    else:
        text = text.replace('dir = "~/.local/state/megacook/backups"', f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": cfg.get("backup", {}).get("keep", 3)}
    return path


def _hook(path: Path, out: Path) -> list[str]:
    path.write_text(f"#!/bin/sh\nprintf 'x\\n' >> '{out}'\n")
    path.chmod(0o755)
    return [str(path)]


# --- claim 1: alerts, partition, hung service --------------------------------

def test_partition_does_not_take_over_work_on_both_nodes(cfg, tmp_path):
    clock = Clock()
    take_a = tmp_path / "take_a"
    take_b = tmp_path / "take_b"
    a_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, shared_dir=str(tmp_path / "share_a"),
                   takeover_command=_hook(tmp_path / "ta", take_a))
    a_cfg["server"]["state_dir"] = str(tmp_path / "state_a")
    a_cfg = validate(a_cfg)
    b_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, node_id="bigz", peer_id="sentinel",
                   shared_dir=str(tmp_path / "share_b"),
                   peer_url="http://sentinel.local:8788",
                   takeover_command=_hook(tmp_path / "tb", take_b))
    b_cfg["server"]["state_dir"] = str(tmp_path / "state_b")
    b_cfg = validate(b_cfg)
    env = {"MEGACOOK_HEARTBEAT_SECRET": CANARY}
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    a.tick()
    b.tick()
    clock.advance(15 * 6)
    for _ in range(6):
        a.tick()
        b.tick()
    assert a.peer_status == "down" and b.peer_status == "down"
    took_a = take_a.exists()
    took_b = take_b.exists()
    assert not (took_a and took_b), "partitioned nodes both ran takeover_command"


def test_hung_router_raises_exactly_one_alert(cfg, tmp_path):
    from megacook.alert import read_alerts

    clock = Clock()
    shared = tmp_path / "shared"
    a_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, shared_dir=str(shared))
    a_cfg["server"]["state_dir"] = str(tmp_path / "state_a")
    a_cfg = validate(a_cfg)
    b_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, node_id="bigz", peer_id="sentinel",
                   shared_dir=str(shared), peer_url="http://sentinel.local:8788")
    b_cfg["server"]["state_dir"] = str(tmp_path / "state_b")
    b_cfg = validate(b_cfg)
    env = {"MEGACOOK_HEARTBEAT_SECRET": CANARY}
    observer = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    hung = Heartbeat(b_cfg, env=env, clock=clock,
                     health=lambda: {"router": "down", "autoscaler": "ok"})
    observer.tick()
    hung.tick()
    observer.tick()
    # Router stays hung, but both heartbeat processes keep publishing.
    for _ in range(8):
        clock.advance(15)
        hung.tick()
        observer.tick()
    alerts = []
    for node_cfg in (a_cfg, b_cfg):
        alerts.extend(k for k, v in read_alerts(node_cfg).items() if isinstance(v, dict) and v.get("open"))
    assert observer.peer_status != "healthy" or alerts, (
        f"hung router left peer_status={observer.peer_status} alerts={alerts}")
    assert len(alerts) == 1


def test_concurrent_raise_alert_does_not_crash(cfg, tmp_path):
    cfg["alert"] = {"hook": "", "timeout_seconds": 5}
    errors = []

    def worker():
        try:
            raise_alert(cfg, "unit-failed:megacook-router.service", "failed")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_dead_peer_alerts_once_across_later_ticks(cfg, tmp_path):
    clock = Clock()
    out = tmp_path / "alerts.out"
    loaded = hb_cfg(copy.deepcopy(cfg), tmp_path)
    loaded["alert"] = {"hook": _hook(tmp_path / "hook", out), "timeout_seconds": 5}
    loaded = validate(loaded)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": CANARY}, clock=clock,
                     health=lambda: {"router": "ok"})
    node.tick()
    clock.advance(15 * 6)
    node.tick()
    node.tick()
    node.tick()
    assert node.peer_status == "down"
    assert out.read_text().splitlines() == ["x"]


def test_heartbeat_source_never_kills_peer():
    text = (ROOT / "megacook" / "heartbeat.py").read_text()
    for banned in ("systemctl", "ssh ", "kill(", "reboot"):
        assert banned not in text


# --- claim 2: HMAC, replay, secret ------------------------------------------

def test_replayed_heartbeat_rejected_after_process_restart(cfg, tmp_path):
    clock = Clock()
    shared = tmp_path / "shared"
    a_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, shared_dir=str(shared))
    b_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, node_id="bigz", peer_id="sentinel",
                   shared_dir=str(shared), peer_url="http://sentinel.local:8788")
    env = {"MEGACOOK_HEARTBEAT_SECRET": CANARY}
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    a.tick()
    b.tick()
    a.tick()
    captured = (shared / "bigz.json").read_text()
    # Peer dies; observer restarts within max_skew and sees the captured file again.
    clock.advance(30)
    restarted = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    (shared / "bigz.json").write_text(captured)
    restarted.tick()
    assert restarted.peer_status != "healthy", (
        "restarted observer accepted a replayed heartbeat and marked a silent peer healthy")


def test_stale_in_skew_heartbeat_does_not_look_fresh(cfg, tmp_path):
    clock = Clock()
    shared = tmp_path / "shared"
    a_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, shared_dir=str(shared))
    b_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, node_id="bigz", peer_id="sentinel",
                   shared_dir=str(shared), peer_url="http://sentinel.local:8788")
    env = {"MEGACOOK_HEARTBEAT_SECRET": CANARY}
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    a.tick()
    b.tick()
    a.tick()
    clock.advance(50)  # still within max_skew=60, but older than miss_threshold*interval=45
    restarted = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    restarted.tick()
    assert restarted.peer_status in ("degraded", "down"), (
        f"50s-old heartbeat treated as fresh; status={restarted.peer_status}")


def test_unicode_mac_is_rejected_as_heartbeat_error():
    clock = Clock()
    msg = encode_message("bigz", clock(), 1, {"router": "ok"}, CANARY)
    msg["mac"] = "é" * 64
    with pytest.raises(HeartbeatError):
        decode_message(msg, CANARY, now=clock(), max_skew=60, expected_node="bigz")


def test_http_unicode_mac_returns_401(cfg, tmp_path):
    clock = Clock()
    loaded = hb_cfg(copy.deepcopy(cfg), tmp_path, transport="http", bind="127.0.0.1", port=0)
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": CANARY}, clock=clock,
                     health=lambda: {"router": "ok"})
    node.start_server()
    try:
        body = {"node_id": "bigz", "ts": clock(), "seq": 1, "status": {}, "mac": "é" * 64}
        req = urllib.request.Request(
            f"http://127.0.0.1:{node.server_port}/heartbeat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as err:
            opener.open(req, timeout=2)
        assert err.value.code in (400, 401, 403)
        assert CANARY not in err.value.read().decode()
    finally:
        node.stop_server()


def test_autoscaler_adapter_does_not_inherit_heartbeat_secret(cfg, tmp_path, monkeypatch):
    helper = tmp_path / "dump.py"
    out = tmp_path / "leaked"
    helper.write_text(
        "import os, sys\n"
        "open(sys.argv[1], 'w').write(os.environ.get('MEGACOOK_HEARTBEAT_SECRET', 'missing'))\n"
        "print(0)\n"
    )
    cfg["autoscaler"]["adapter"]["type"] = "command"
    for name in ("queue_depth", "current_workers", "set_workers"):
        cfg["autoscaler"]["adapter"][name]["command"] = [sys.executable, str(helper), str(out)]
    loaded = validate(cfg)
    monkeypatch.setenv("MEGACOOK_HEARTBEAT_SECRET", CANARY)
    adapter = make_adapter(loaded)
    adapter.queue_depth()
    leaked = out.read_text()
    assert CANARY not in leaked
    assert leaked == "missing"


def test_forged_stale_and_skewed_heartbeats_are_rejected():
    clock = Clock()
    msg = encode_message("bigz", clock(), 1, {"router": "ok"}, CANARY)
    with pytest.raises(HeartbeatError):
        decode_message(msg, "wrong-secret", now=clock(), max_skew=60, expected_node="bigz")
    missing = dict(msg)
    missing.pop("mac")
    with pytest.raises(HeartbeatError):
        decode_message(missing, CANARY, now=clock(), max_skew=60, expected_node="bigz")
    with pytest.raises(HeartbeatError):
        decode_message(msg, CANARY, now=clock() + 61, max_skew=60, expected_node="bigz")
    future = encode_message("bigz", clock() + 61, 1, {"router": "ok"}, CANARY)
    with pytest.raises(HeartbeatError):
        decode_message(future, CANARY, now=clock(), max_skew=60, expected_node="bigz")
    reordered = {"status": msg["status"], "mac": msg["mac"], "seq": msg["seq"],
                 "node_id": msg["node_id"], "ts": msg["ts"]}
    decode_message(reordered, CANARY, now=clock(), max_skew=60, expected_node="bigz")


def test_heartbeat_startup_fails_closed_without_secret(cfg, tmp_path):
    loaded = hb_cfg(copy.deepcopy(cfg), tmp_path)
    for env in ({}, {"MEGACOOK_HEARTBEAT_SECRET": ""}, {"MEGACOOK_HEARTBEAT_SECRET": "   "}):
        with pytest.raises(HeartbeatError):
            Heartbeat(loaded, env=env, clock=Clock(), health=lambda: {})


def test_canary_secret_absent_from_health_heartbeat_and_crashlog(cfg, store, tmp_path, monkeypatch):
    from megacook.cli import main
    from megacook.crashlog import record_crash
    from megacook.health import local_health

    cfg_path = write_config(cfg, tmp_path)
    text = cfg_path.read_text().replace("enabled = false", "enabled = true")
    text = text.replace('shared_dir = "~/.local/state/megacook/heartbeat"',
                        f'shared_dir = "{tmp_path / "shared"}"')
    cfg_path.write_text(text)
    monkeypatch.setenv("MEGACOOK_HEARTBEAT_SECRET", CANARY)
    loaded = validate(cfg)
    loaded["heartbeat"]["enabled"] = True
    loaded["heartbeat"]["shared_dir"] = str(tmp_path / "shared")
    node = Heartbeat(loaded, env={"MEGACOOK_HEARTBEAT_SECRET": CANARY}, clock=store.clock,
                     health=lambda: {"router": "ok"})
    tick = node.tick()
    crash = record_crash(loaded, "megacook-heartbeat.service", log_lines=["cycle failed"],
                         clock=store.clock, env={"MEGACOOK_HEARTBEAT_SECRET": CANARY})
    report = local_health(loaded, store, now=store.clock())
    blobs = [
        json.dumps(tick), json.dumps(report), Path(crash).read_text(),
        (Path(loaded["server"]["state_dir"]) / "crash-latest.json").read_text(),
    ]
    shared = tmp_path / "shared"
    if shared.exists():
        blobs.extend(p.read_text() for p in shared.glob("*.json"))
    for blob in blobs:
        assert CANARY not in blob
    assert main(["--config", str(cfg_path), "heartbeat", "--once"]) == 0
    assert main(["--config", str(cfg_path), "health"]) in (0, 1)


# --- claim 3: backup / restore / retention ----------------------------------

def test_backup_never_follows_config_symlink_to_env(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    env_path = tmp_path / "env"
    env_path.write_text(f"MEGACOOK_HEARTBEAT_SECRET={CANARY}\n")
    config_path.unlink()
    config_path.symlink_to(env_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    copied = (snap / "config.toml").read_text()
    assert CANARY not in copied
    assert not (snap / "config.toml").is_symlink()


def test_retention_never_deletes_last_good_when_newer_is_corrupt(cfg, store, tmp_path):
    cfg["backup"]["keep"] = 1
    config_path = write_config(cfg, tmp_path)
    loaded = validate(cfg)
    loaded["backup"]["keep"] = 1
    good = backup(loaded, config_path, clock=lambda: 1_700_000_000.0)
    bad = Path(loaded["backup"]["dir"]) / "20990101T000000Z"
    bad.mkdir(parents=True)
    (bad / "megacook.sqlite3").write_bytes(b"corrupt")
    (bad / "config.toml").write_text("x = 1\n")
    prune(loaded)
    remaining = list_backups(loaded)
    assert good.exists(), f"only good backup deleted; remaining={[p.name for p in remaining]}"


def test_retention_ignores_partial_empty_snapshot(cfg, store, tmp_path):
    cfg["backup"]["keep"] = 1
    config_path = write_config(cfg, tmp_path)
    loaded = validate(cfg)
    loaded["backup"]["keep"] = 1
    good = backup(loaded, config_path, clock=lambda: 1_700_000_000.0)
    partial = Path(loaded["backup"]["dir"]) / "20990101T000000Z"
    partial.mkdir()
    (partial / "megacook.sqlite3").write_bytes(b"")
    prune(loaded)
    assert good.exists()


def test_restore_refuses_symlink_config_member(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    stolen = tmp_path / "outside_secret"
    stolen.write_text(f"STOLEN={CANARY}\n")
    member = snap / "config.toml"
    member.unlink()
    member.symlink_to(stolen)
    dest = tmp_path / "restored.toml"
    with pytest.raises(Exception):
        restore(validate(cfg), snap, config_dest=dest, state_dest=tmp_path / "st")
    if dest.exists():
        assert CANARY not in dest.read_text()


def test_restore_refuses_symlink_db_member(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    live = Path(cfg["server"]["state_dir"]) / "megacook.sqlite3"
    (snap / "megacook.sqlite3").unlink()
    (snap / "megacook.sqlite3").symlink_to(live)
    with pytest.raises(Exception):
        restore(validate(cfg), snap, config_dest=tmp_path / "c.toml", state_dest=tmp_path / "st")


def test_restore_while_live_does_not_roll_back_quota(cfg, store, tmp_path):
    for _ in range(10):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    for _ in range(5):
        assert store.consume("openrouter", OR)
    before = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    with pytest.raises(Exception):
        restore(validate(cfg), snap, config_path)
    after = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    assert after >= before, f"restore rolled quota from {before} back to {after}"


def test_restore_refuses_tampered_quota_rows(cfg, store, tmp_path):
    for _ in range(4):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    db = sqlite3.connect(snap / "megacook.sqlite3")
    db.execute("UPDATE buckets SET daily_used=0")
    db.commit()
    db.close()
    with pytest.raises(Exception):
        restore(validate(cfg), snap, config_dest=tmp_path / "c.toml", state_dest=tmp_path / "st")


def test_restore_refuses_tampered_config(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    (snap / "config.toml").write_text("TAMPERED = 1\n")
    dest = tmp_path / "out.toml"
    with pytest.raises(Exception):
        restore(validate(cfg), snap, config_dest=dest, state_dest=tmp_path / "st")
    if dest.exists():
        assert "TAMPERED" not in dest.read_text()


def test_backup_omits_env_hidden_and_renamed_secret_files(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    state = Path(cfg["server"]["state_dir"])
    (tmp_path / "env").write_text(f"MEGACOOK_HEARTBEAT_SECRET={CANARY}\n")
    (tmp_path / ".env").write_text(f"MEGACOOK_HEARTBEAT_SECRET={CANARY}\n")
    (state / "env.bak").write_text(f"MEGACOOK_HEARTBEAT_SECRET={CANARY}\n")
    (state / ".env").write_text(f"MEGACOOK_HEARTBEAT_SECRET={CANARY}\n")
    snap = backup(validate(cfg), config_path, clock=store.clock)
    names = {p.name for p in snap.iterdir()}
    assert "env" not in names and ".env" not in names and "env.bak" not in names
    for path in snap.rglob("*"):
        if path.is_file():
            assert CANARY not in path.read_text(errors="ignore")


def test_restore_refuses_corrupt_sqlite(cfg, tmp_path):
    from megacook.backup import BackupError
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "megacook.sqlite3").write_bytes(b"not a database")
    (bad / "config.toml").write_text("x = 1\n")
    with pytest.raises(BackupError):
        restore(validate(cfg), bad, config_dest=tmp_path / "c.toml", state_dest=tmp_path / "st")


# --- claim 4: restart storms -------------------------------------------------

def test_rapid_autoscaler_restarts_ramp_from_min(cfg, store, env):
    from megacook.autoscaler import Autoscaler

    class FakeAdapter:
        def __init__(self):
            self.depth = 30
            self.current = 6
            self.changes = []

        def queue_depth(self):
            return self.depth

        def current_workers(self):
            return self.current

        def set_workers(self, n):
            self.changes.append(n)
            self.current = n

    cfg["autoscaler"]["dry_run"] = False
    adapter = FakeAdapter()
    memory = lambda: {"available_mb": 8300, "swap_total_mb": 1000, "swap_free_mb": 1000}
    for _ in range(8):
        scaler = Autoscaler(cfg, store, adapter, memory, env, ramp_on_start=True)
        decision = scaler.tick()
        assert decision["target_workers"] == cfg["autoscaler"]["min_workers"]
        assert adapter.current == cfg["autoscaler"]["min_workers"]


def test_store_restart_does_not_reset_quota_or_replay(cfg, store, router, upstream):
    selected, _ = router.complete({"model": "openrouter/" + OR, "messages": [{"role": "user", "content": "hi"}]})
    assert selected == "openrouter/" + OR
    calls = len(upstream.calls)
    used = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    restarted = Store(cfg, store.clock)
    assert restarted.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"] == used
    assert len(upstream.calls) == calls


# --- landed security follow-ups ---------------------------------------------

def test_takeover_and_peer_down_hooks_are_off_by_default(cfg, tmp_path):
    loaded = validate(cfg)
    assert loaded["heartbeat"]["on_peer_down"] == ""
    assert loaded["heartbeat"]["takeover_command"] == ""
    enabled = hb_cfg(copy.deepcopy(cfg), tmp_path)
    assert enabled["heartbeat"]["on_peer_down"] == ""
    assert enabled["heartbeat"]["takeover_command"] == ""
    marker = tmp_path / "takeover-ran"
    clock = Clock()
    node = Heartbeat(enabled, env={"MEGACOOK_HEARTBEAT_SECRET": CANARY}, clock=clock,
                     health=lambda: {"router": "ok"})
    node.tick()
    clock.advance(15 * 6)
    node.tick()
    assert node.peer_status == "down"
    assert not marker.exists()


@pytest.mark.skipif(os.geteuid() == 0,
                    reason="owner-mismatch refusal is intentionally bypassed for root")
def test_cli_restore_refuses_non_owner_callers(cfg, store, tmp_path, monkeypatch, capsys):
    from megacook.backup import BackupError, assert_owner_restore
    from megacook.cli import main

    for _ in range(4):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--config", str(config_path)]) == 0
    store.consume("openrouter", OR)
    used_before = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    capsys.readouterr()

    assert main(["restore", "--latest", "--config", str(config_path)]) == 2
    assert used_before == Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]

    monkeypatch.setenv("MEGACOOK_AGENT", "1")
    assert main(["restore", "--latest", "--i-am-owner", "--config", str(config_path)]) == 2
    monkeypatch.delenv("MEGACOOK_AGENT")

    monkeypatch.setenv("INVOCATION_ID", "systemd-unit-invocation")
    assert main(["restore", "--latest", "--i-am-owner", "--config", str(config_path)]) == 2
    monkeypatch.delenv("INVOCATION_ID")

    loaded = validate(cfg)
    loaded["backup"]["dir"] = str(tmp_path / "backups")
    with pytest.raises(BackupError):
        assert_owner_restore(loaded, True, env={}, uid=os.getuid() + 1)
    assert used_before == Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]


def test_library_restore_requires_owner_gate(cfg, store, tmp_path):
    for _ in range(5):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    store.consume("openrouter", OR)
    before = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    with pytest.raises(Exception):
        restore(validate(cfg), snap, config_path)
    after = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    assert after == before, f"ungated restore rolled quota from {before} to {after}"


def test_cli_restore_requires_interactive_tty(cfg, store, tmp_path, monkeypatch):
    from megacook.cli import main

    assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--config", str(config_path)]) == 0
    store.consume("openrouter", OR)
    before = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    rc = main(["restore", "--latest", "--i-am-owner", "--config", str(config_path)])
    after = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    assert rc != 0 and after == before


# --- 39b6fa1 arbitration / owner-gate falsifiers -----------------------------

def _pair(cfg, tmp_path, clock, priority_a="primary", priority_b="primary", shared=False):
    take_a = tmp_path / "take_a"
    take_b = tmp_path / "take_b"
    share_a = tmp_path / ("shared" if shared else "share_a")
    share_b = tmp_path / ("shared" if shared else "share_b")
    a_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, shared_dir=str(share_a),
                   takeover_command=_hook(tmp_path / "ta", take_a),
                   takeover_priority=priority_a)
    a_cfg["server"]["state_dir"] = str(tmp_path / "state_a")
    a_cfg = validate(a_cfg)
    b_cfg = hb_cfg(copy.deepcopy(cfg), tmp_path, node_id="bigz", peer_id="sentinel",
                   shared_dir=str(share_b), peer_url="http://sentinel.local:8788",
                   takeover_command=_hook(tmp_path / "tb", take_b),
                   takeover_priority=priority_b)
    b_cfg["server"]["state_dir"] = str(tmp_path / "state_b")
    b_cfg = validate(b_cfg)
    env = {"MEGACOOK_HEARTBEAT_SECRET": CANARY}
    a = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    return a, b, a_cfg, b_cfg, take_a, take_b


def test_both_primary_partition_from_startup_does_not_double_takeover(cfg, tmp_path):
    clock = Clock()
    a, b, a_cfg, b_cfg, take_a, take_b = _pair(cfg, tmp_path, clock)
    a.tick()
    b.tick()
    clock.advance(15 * 6)
    for _ in range(8):
        a.tick()
        b.tick()
    assert a.peer_status == "down" and b.peer_status == "down"
    assert not (take_a.exists() and take_b.exists()), (
        "both primaries ran takeover after a partition from startup")


def test_dual_primary_conflict_survives_restart_mid_partition(cfg, tmp_path):
    clock = Clock()
    a, b, a_cfg, b_cfg, take_a, take_b = _pair(cfg, tmp_path, clock, shared=True)
    for _ in range(3):
        a.tick()
        b.tick()
    assert a.takeover_disabled and b.takeover_disabled
    a.transport.dir = tmp_path / "share_a"
    b.transport.dir = tmp_path / "share_b"
    clock.advance(15 * 6)
    for _ in range(8):
        a.tick()
        b.tick()
    assert not take_a.exists() and not take_b.exists()
    env = {"MEGACOOK_HEARTBEAT_SECRET": CANARY}
    a2 = Heartbeat(a_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    b2 = Heartbeat(b_cfg, env=env, clock=clock, health=lambda: {"router": "ok"})
    a2.transport.dir = tmp_path / "share_a"
    b2.transport.dir = tmp_path / "share_b"
    a2.tick()
    b2.tick()
    clock.advance(15 * 6)
    for _ in range(8):
        a2.tick()
        b2.tick()
    assert not (take_a.exists() and take_b.exists()), (
        "restart mid-partition forgot the takeover conflict and both nodes took over")


def test_library_restore_state_dest_cannot_bypass_euid_gate(cfg, store, tmp_path):
    for _ in range(4):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    store.consume("openrouter", OR)
    before = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    live_state = Path(cfg["server"]["state_dir"])
    try:
        restore(validate(cfg), snap, config_dest=config_path, state_dest=live_state)
    except Exception:
        pass
    after = Store(cfg, store.clock).quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]
    assert after == before, f"state_dest restore rolled quota from {before} to {after} without euid 0"
