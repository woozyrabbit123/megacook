"""Atomic publish / non-destructive restore fault-injection tests (#263)."""
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from megacook import backup as backup_mod
from megacook.backup import BackupError, backup, list_backups, prune, sqlite_backup, verify
from megacook.config import DEFAULT_TEMPLATE


def write_config(cfg, tmp_path, keep=3):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": keep}
    return path


def make_db(path, value=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
        # A stand-in quota DB must carry the core tables backup validates.
        for _t in ("buckets", "minute_events", "cooldowns", "events", "state"):
            conn.execute(f"CREATE TABLE IF NOT EXISTS {_t} (x INTEGER)")
        conn.execute("DELETE FROM t")
        conn.execute("INSERT INTO t VALUES (?)", (value,))
        conn.commit()
    finally:
        conn.close()
    return path


def setup_live(cfg, tmp_path, keep=3):
    config_path = write_config(cfg, tmp_path, keep=keep)
    state = Path(cfg["server"]["state_dir"])
    make_db(state / "megacook.sqlite3", 1)
    (state / "quota.initialized").write_text("marker-v1\n")
    return config_path, state


def root_of(cfg):
    return Path(cfg["backup"]["dir"])


# --- backup publish atomicity -------------------------------------------------

@pytest.mark.parametrize("stage", ["db", "marker", "config", "manifest", "publish"])
def test_failed_backup_publishes_nothing_and_prune_keeps_older(cfg, tmp_path, monkeypatch, stage):
    config_path, state = setup_live(cfg, tmp_path, keep=1)
    older = backup(cfg, config_path, clock=lambda: 1700000000.0)
    assert list_backups(cfg) == [older]

    if stage == "db":
        def boom(src, dest):
            raise OSError("injected db failure")
        monkeypatch.setattr(backup_mod, "sqlite_backup", boom)
    elif stage in ("marker", "config"):
        real_copy2 = backup_mod.shutil.copy2
        target_name = "quota.initialized" if stage == "marker" else "config.toml"

        def flaky_copy2(src, dest, *a, **k):
            if Path(src).name == target_name:
                # Partial write to whatever destination we were handed, then fail.
                Path(dest).write_bytes(b"partial-garbage")
                raise OSError(f"injected {stage} failure")
            return real_copy2(src, dest, *a, **k)
        monkeypatch.setattr(backup_mod.shutil, "copy2", flaky_copy2)
    elif stage == "manifest":
        def boom_manifest(snap):
            raise OSError("injected manifest failure")
        monkeypatch.setattr(backup_mod, "_write_manifest", boom_manifest)
    else:  # publish rename
        real_rename = os.rename

        def flaky_rename(src, dest, *a, **k):
            if Path(src).name.startswith(".partial-"):
                raise OSError("injected publish failure")
            return real_rename(src, dest, *a, **k)
        monkeypatch.setattr(backup_mod.os, "rename", flaky_rename)

    with pytest.raises((OSError, BackupError)):
        backup(cfg, config_path, clock=lambda: 1700003600.0)

    # No new snapshot is visible, the older good one is intact, prune (keep=1)
    # must not delete it because of the failed attempt, and no partial remains.
    assert list_backups(cfg) == [older]
    prune(cfg)
    assert list_backups(cfg) == [older]
    assert older.is_dir()
    leftovers = [p.name for p in root_of(cfg).iterdir() if p.name.startswith(".")]
    assert leftovers == [], leftovers


def test_missing_config_backup_leaves_no_snapshot(cfg, tmp_path):
    config_path, _ = setup_live(cfg, tmp_path)
    with pytest.raises(BackupError, match="configuration file .* is missing"):
        backup(cfg, tmp_path / "no-config.toml", clock=lambda: 1700000000.0)
    assert list_backups(cfg) == []
    assert list(root_of(cfg).iterdir()) == []


def test_crashed_partial_directory_is_ignored(cfg, tmp_path):
    config_path, _ = setup_live(cfg, tmp_path, keep=1)
    older = backup(cfg, config_path, clock=lambda: 1700000000.0)
    # Simulate a crash mid-backup: a complete-looking hidden partial that is
    # newer than the good snapshot.
    partial = root_of(cfg) / ".partial-20990101T000000Z-crashed"
    partial.mkdir()
    make_db(partial / "megacook.sqlite3", 99)
    (partial / "config.toml").write_text("x = 99\n")
    backup_mod._write_manifest(partial)

    assert list_backups(cfg) == [older]
    prune(cfg)
    assert older.is_dir()
    assert partial.is_dir()  # ignored, not counted or pruned as a snapshot
    report = verify(cfg)  # verify-latest must pick the good snapshot
    assert report["snapshot"] == str(older)


def test_successful_backup_publishes_final_name_only(cfg, tmp_path):
    config_path, _ = setup_live(cfg, tmp_path)
    snap = backup(cfg, config_path, clock=lambda: 1700000000.0)
    assert snap.name == "20231114T221320Z"
    assert [p.name for p in root_of(cfg).iterdir()] == [snap.name]
    assert stat.S_IMODE(snap.stat().st_mode) == 0o700
    for name in ("megacook.sqlite3", "config.toml", "quota.initialized", "SHA256SUMS"):
        assert stat.S_IMODE((snap / name).stat().st_mode) == 0o600, name
    assert list_backups(cfg) == [snap]


# --- sqlite_backup / restore non-destruction ----------------------------------

def test_sqlite_backup_failure_leaves_dest_byte_identical(tmp_path, monkeypatch):
    src = make_db(tmp_path / "src.sqlite3", 7)
    dest = tmp_path / "dest.sqlite3"
    dest.write_bytes(b"previous-destination-bytes")
    real_connect = sqlite3.connect

    class ExplodingConn:
        def backup(self, target, **k):
            raise sqlite3.OperationalError("injected mid-copy failure")
        def close(self):
            pass

    def fake_connect(path, *a, **k):
        if Path(path) == src:
            return ExplodingConn()
        return real_connect(path, *a, **k)

    monkeypatch.setattr(backup_mod.sqlite3, "connect", fake_connect)
    with pytest.raises(BackupError):
        sqlite_backup(src, dest)
    assert dest.read_bytes() == b"previous-destination-bytes"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_sqlite_backup_same_file_refusal_preserved(tmp_path):
    src = make_db(tmp_path / "db.sqlite3", 3)
    before = src.read_bytes()
    with pytest.raises(BackupError, match="onto itself"):
        sqlite_backup(src, src)
    hard = tmp_path / "hard.sqlite3"
    os.link(src, hard)
    with pytest.raises(BackupError, match="onto itself"):
        sqlite_backup(src, hard)
    assert src.read_bytes() == before


def make_snapshot(cfg, tmp_path):
    config_path, state = setup_live(cfg, tmp_path)
    snap = backup(cfg, config_path, clock=lambda: 1700000000.0)
    return config_path, state, snap


def prepare_dest(tmp_path):
    dest_state = tmp_path / "restore-state"
    dest_state.mkdir()
    make_db(dest_state / "megacook.sqlite3", 42)
    (dest_state / "quota.initialized").write_text("old-marker\n")
    dest_config = tmp_path / "restore-config.toml"
    dest_config.write_text("old-config = true\n")
    return dest_state, dest_config


def test_restore_db_failure_leaves_destination_byte_identical(cfg, tmp_path, monkeypatch):
    _, _, snap = make_snapshot(cfg, tmp_path)
    dest_state, dest_config = prepare_dest(tmp_path)
    before_db = (dest_state / "megacook.sqlite3").read_bytes()
    before_cfg = dest_config.read_bytes()
    before_marker = (dest_state / "quota.initialized").read_bytes()

    real_connect = sqlite3.connect
    src_db = snap / "megacook.sqlite3"

    class ExplodingConn:
        def backup(self, target, **k):
            raise sqlite3.OperationalError("injected restore db failure")
        def close(self):
            pass
        def execute(self, *a, **k):
            return real_connect(src_db).execute(*a, **k)

    def fake_connect(path, *a, **k):
        if Path(path) == src_db:
            return ExplodingConn()
        return real_connect(path, *a, **k)

    monkeypatch.setattr(backup_mod.sqlite3, "connect", fake_connect)
    with pytest.raises(BackupError):
        backup_mod._restore_files(cfg, snap, config_dest=dest_config, state_dest=dest_state)
    assert (dest_state / "megacook.sqlite3").read_bytes() == before_db
    assert dest_config.read_bytes() == before_cfg
    assert (dest_state / "quota.initialized").read_bytes() == before_marker


def test_restore_config_failure_leaves_destination_byte_identical(cfg, tmp_path, monkeypatch):
    _, _, snap = make_snapshot(cfg, tmp_path)
    dest_state, dest_config = prepare_dest(tmp_path)
    before_db = (dest_state / "megacook.sqlite3").read_bytes()
    before_cfg = dest_config.read_bytes()
    before_marker = (dest_state / "quota.initialized").read_bytes()

    real_copy2 = backup_mod.shutil.copy2

    def flaky_copy2(src, dest, *a, **k):
        if Path(src).name == "config.toml":
            Path(dest).write_bytes(b"partial-garbage")
            raise OSError("injected restore config failure")
        return real_copy2(src, dest, *a, **k)

    monkeypatch.setattr(backup_mod.shutil, "copy2", flaky_copy2)
    with pytest.raises(OSError):
        backup_mod._restore_files(cfg, snap, config_dest=dest_config, state_dest=dest_state)
    # Nothing may have been published: DB and marker are untouched too.
    assert (dest_state / "megacook.sqlite3").read_bytes() == before_db
    assert dest_config.read_bytes() == before_cfg
    assert (dest_state / "quota.initialized").read_bytes() == before_marker
    leftovers = [p.name for p in dest_state.iterdir() if p.name.startswith(".")]
    assert leftovers == [], leftovers


def test_successful_restore_unchanged_rows_config_marker_modes(cfg, tmp_path):
    _, _, snap = make_snapshot(cfg, tmp_path)
    dest_state, dest_config = prepare_dest(tmp_path)
    live = backup_mod._restore_files(cfg, snap, config_dest=dest_config, state_dest=dest_state)
    conn = sqlite3.connect(live)
    try:
        assert conn.execute("SELECT x FROM t").fetchall() == [(1,)]
    finally:
        conn.close()
    assert dest_config.read_bytes() == (snap / "config.toml").read_bytes()
    assert (dest_state / "quota.initialized").read_text() == "marker-v1\n"
    assert stat.S_IMODE(dest_state.stat().st_mode) == 0o700
    for p in (live, dest_config, dest_state / "quota.initialized"):
        assert stat.S_IMODE(p.stat().st_mode) == 0o600, p


# --- legacy compatibility ------------------------------------------------------

def test_legacy_manifestless_snapshot_still_lists_and_verifies(cfg, tmp_path):
    write_config(cfg, tmp_path)
    root = root_of(cfg)
    snap = root / "20260101T000000Z"
    snap.mkdir(parents=True)
    make_db(snap / "megacook.sqlite3", 5)
    (snap / "config.toml").write_text("x = 1\n")
    assert list_backups(cfg) == [snap]
    report = verify(cfg, snap, dest_dir=tmp_path / "verify-dest")
    assert report["ok"] is True


def test_manifest_snapshot_with_corrupted_member_still_refused(cfg, tmp_path):
    _, _, snap = make_snapshot(cfg, tmp_path)
    (snap / "config.toml").write_text("tampered = true\n")
    assert list_backups(cfg) == []
    with pytest.raises(BackupError):
        verify(cfg, snap, dest_dir=tmp_path / "verify-dest")
