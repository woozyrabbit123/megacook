"""Offline disk-pressure reclaim plan: composes backup retention, cache
limits, checkpoints and crashlog sizes; deletes nothing."""
import json
import os
import sqlite3

import pytest

from megacook.backup import TABLES
from megacook.crashlog import MAX_CRASH_LOG_BYTES
from megacook.disk_pressure import DiskPressureError, main, plan
from megacook.worker_checkpoint import checkpoint_key


def make_cfg(tmp_path, *, keep=2, cache_entries=2, cache_bytes=100):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    return {
        "server": {"state_dir": str(state)},
        "backup": {"dir": str(tmp_path / "backups"), "keep": keep},
        "cache": {"enabled": True, "persistent": True, "dir": "",
                  "max_entries": cache_entries, "max_bytes": cache_bytes,
                  "ttl_seconds": 300},
        "opencode_workers": {"checkpoint_dir": ""},
    }


def snapshot(tmp_path, name, payload, mtime):
    snap = tmp_path / "backups" / name
    snap.mkdir(parents=True)
    conn = sqlite3.connect(snap / "megacook.sqlite3")
    for table in TABLES:
        conn.execute(f"CREATE TABLE {table} (x)")
    conn.commit()
    conn.close()
    (snap / "config.toml").write_text(payload)
    os.utime(snap, (mtime, mtime))
    return snap


def cache_file(cfg, name, size, mtime):
    root = tmp_path_of(cfg) / "response-cache"
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_bytes(b"c" * size)
    os.utime(path, (mtime, mtime))
    return path


def tmp_path_of(cfg):
    from pathlib import Path
    return Path(cfg["server"]["state_dir"])


def checkpoint(cfg, job_id, status, created, extra=0):
    root = tmp_path_of(cfg) / "opencode-checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    key = checkpoint_key(job_id)
    path = root / f"{key}.json"
    path.write_text(json.dumps(
        {"version": 1, "job_id": job_id, "status": status,
         "created_at": created}))
    if extra:
        (root / f"{key}.events.jsonl").write_bytes(b"e" * extra)
    return path


def tree_state(root):
    return sorted((str(p.relative_to(root)), p.stat().st_size)
                  for p in root.rglob("*") if p.is_file()
                  and not p.is_symlink())


def test_plan_composes_all_classes_and_deletes_nothing(tmp_path):
    cfg = make_cfg(tmp_path)
    for i in range(4):  # keep=2 -> two oldest reclaimable, newest protected
        snapshot(tmp_path, f"2026010{i + 1}T000000Z", "x" * 10, 1000 + i)
    for i in range(3):  # 3 entries/150B vs limits 2/100 -> oldest over limit
        cache_file(cfg, f"{i}.json", 50, 2000 + i)
    checkpoint(cfg, "old-done", "done", 10, extra=30)
    checkpoint(cfg, "new-done", "done", 20)
    checkpoint(cfg, "live", "running", 30, extra=99)
    state = tmp_path_of(cfg)
    (state / "crash.log").write_bytes(b"L" * (MAX_CRASH_LOG_BYTES + 40))
    (state / "crash-latest.json").write_text("{}")
    before = tree_state(tmp_path)

    result = plan(cfg, keep_terminal=1)

    assert tree_state(tmp_path) == before  # deletes nothing
    assert result["dry_run"] is True and result["deletes_nothing"] is True
    classes = result["classes"]
    assert classes["cache"]["total_bytes"] == 150
    assert classes["cache"]["reclaimable_bytes"] == 150
    assert classes["cache"]["over_limit_bytes"] == 50
    assert classes["crashlog"]["reclaimable_bytes"] == 40
    assert classes["crashlog"]["protected_bytes"] == \
        MAX_CRASH_LOG_BYTES + 2
    ck = classes["checkpoints"]
    assert ck["reclaimable_count"] == 1  # only old-done (+ its events)
    assert ck["protected_count"] == 2    # new-done and live
    bk = classes["backups"]
    assert bk["good_count"] == 4 and bk["reclaimable_count"] == 2
    assert bk["protected_count"] == 2
    assert bk["newest_good"].endswith("20260104T000000Z")
    # Safe order: over-limit cache, crashlog excess, rest of cache,
    # terminal checkpoints, then backups last.
    order = [s["class"] for s in result["steps"]]
    assert order == ["cache", "crashlog", "cache", "cache",
                     "checkpoints", "backups", "backups"]
    assert result["reclaimable_bytes"] == sum(
        s["bytes"] for s in result["steps"])
    assert result["steps"][-1]["cumulative_bytes"] == \
        result["reclaimable_bytes"]
    protected_paths = {s["path"] for s in result["steps"]}
    assert not any("20260104" in p or "20260103" in p
                   for p in protected_paths)


def test_newest_good_never_reclaimable_even_at_zero_retention(tmp_path):
    cfg = make_cfg(tmp_path, keep=0)
    snapshot(tmp_path, "20260101T000000Z", "a", 1000)
    newest = snapshot(tmp_path, "20260102T000000Z", "b", 1001)
    checkpoint(cfg, "only-done", "done", 10)
    result = plan(cfg, keep_terminal=0)
    assert result["classes"]["backups"]["reclaimable_count"] == 1
    assert all(s["path"] != str(newest) for s in result["steps"])
    assert result["classes"]["checkpoints"]["reclaimable_count"] == 0


def test_target_selects_safe_prefix_and_reports_shortfall(tmp_path):
    cfg = make_cfg(tmp_path)
    for i in range(3):
        cache_file(cfg, f"{i}.json", 50, 2000 + i)
    small = plan(cfg, target_bytes=60)
    assert small["meets_target"] is True and small["shortfall_bytes"] == 0
    assert [s["bytes"] for s in small["selected_steps"]] == [50, 50]
    huge = plan(cfg, target_bytes=10 ** 9)
    assert huge["meets_target"] is False
    assert huge["shortfall_bytes"] == 10 ** 9 - 150
    assert huge["selected_bytes"] == 150  # never dips into protected data


def test_corrupt_and_active_checkpoints_and_bad_backups_not_reclaimable(
        tmp_path):
    cfg = make_cfg(tmp_path, keep=1)
    snapshot(tmp_path, "20260101T000000Z", "a", 1000)
    bad = tmp_path / "backups" / "20260102T000000Z"
    bad.mkdir(parents=True)
    (bad / "junk").write_bytes(b"j" * 500)  # not a good snapshot
    checkpoint(cfg, "resumable", "resumable", 10, extra=70)
    root = tmp_path_of(cfg) / "opencode-checkpoints"
    (root / "broken.json").write_text("{nope")
    (root / "orphan.events.jsonl").write_bytes(b"o" * 33)
    result = plan(cfg, keep_terminal=0)
    assert result["classes"]["backups"]["reclaimable_bytes"] == 0
    assert result["classes"]["backups"]["unclassified_bytes"] == 500
    ck = result["classes"]["checkpoints"]
    assert ck["reclaimable_bytes"] == 0
    assert ck["unclassified_bytes"] >= 33
    assert result["steps"] == []


def test_symlinks_never_followed_or_counted(tmp_path):
    cfg = make_cfg(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.json").write_bytes(b"b" * 999)
    state = tmp_path_of(cfg)
    (state / "response-cache").symlink_to(outside, target_is_directory=True)
    (state / "crash.log").symlink_to(outside / "big.json")
    result = plan(cfg)
    assert result["classes"]["cache"]["reclaimable_bytes"] == 0
    assert result["classes"]["cache"]["error"]
    assert result["classes"]["crashlog"]["reclaimable_bytes"] == 0
    assert (outside / "big.json").stat().st_size == 999


def test_invalid_limits_fail_closed_not_coerced(tmp_path):
    cfg = make_cfg(tmp_path, keep=True)  # bool must not become keep=1
    snapshot(tmp_path, "20260101T000000Z", "a", 1000)
    snapshot(tmp_path, "20260102T000000Z", "b", 1001)
    cfg["cache"]["max_bytes"] = -5
    cache_file(cfg, "a.json", 10, 2000)
    result = plan(cfg)
    assert result["classes"]["backups"]["reclaimable_bytes"] == 0
    assert result["classes"]["backups"]["error"]
    assert result["classes"]["cache"]["over_limit_bytes"] is None
    with pytest.raises((ValueError, DiskPressureError)):
        plan(cfg, target_bytes=-1)
    with pytest.raises((ValueError, DiskPressureError)):
        plan(cfg, keep_terminal=True)


def test_missing_dirs_are_zero_not_errors(tmp_path):
    result = plan(make_cfg(tmp_path))
    assert result["reclaimable_bytes"] == 0 and result["steps"] == []
    assert all(not c.get("error") for c in result["classes"].values())


def test_cli_json(tmp_path, capsys):
    cfg = make_cfg(tmp_path)
    cache_file(cfg, "a.json", 10, 2000)
    from megacook.config import DEFAULT_TEMPLATE
    config = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{tmp_path_of(cfg)}"').replace(
        'dir = "~/.local/state/megacook/backups"',
        f'dir = "{tmp_path / "backups"}"')
    config.write_text(text)
    os.chmod(config, 0o444)  # config.load refuses writable config files
    os.chmod(tmp_path, 0o555)
    try:
        rc = main(["--config", str(config), "--json",
                   "--target-bytes", "5"])
    finally:
        os.chmod(tmp_path, 0o755)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["deletes_nothing"] is True
    assert payload["target_bytes"] == 5
    assert payload["classes"]["cache"]["total_bytes"] == 10
