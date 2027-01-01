"""A corrupt, empty or wrong-schema live DB must never become a "good" backup.

Regression: backup() only checked the live file was non-empty, so an
empty-but-valid (or foreign-schema) database was published as a snapshot,
counted good by list_backups(), and prune(keep=1) deleted the last real
snapshot. A structurally corrupt database was copied verbatim and backup()
still reported success. Garbage raised a raw sqlite3.DatabaseError instead
of BackupError.
"""
import sqlite3
from pathlib import Path

import pytest

from megacook import backup as backup_mod
from megacook.backup import BackupError, backup, list_backups, prune, verify
from megacook.config import DEFAULT_TEMPLATE, validate


def write_config(cfg, tmp_path, keep=1):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": keep}
    return path


def good_backup(cfg, store, tmp_path, clock):
    config_path = write_config(cfg, tmp_path, keep=1)
    assert store.consume("openrouter", "recursive/flint-v1.1:free")
    snap = backup(validate(cfg), config_path, clock=clock)
    assert list_backups(cfg) == [snap]
    return config_path, snap


def replace_live(store, make):
    store.path.unlink()
    conn = sqlite3.connect(store.path)
    try:
        make(conn)
        conn.commit()
    finally:
        conn.close()


def assert_backup_refused_and_good_kept(cfg, config_path, good, clock):
    clock.advance(60)
    with pytest.raises(BackupError):
        backup(validate(cfg), config_path, clock=clock)
    # Nothing published (no partials left behind), last good snapshot intact.
    root = Path(cfg["backup"]["dir"])
    assert [p.name for p in root.iterdir()] == [good.name]
    assert list_backups(cfg) == [good]


def test_backup_refuses_empty_database_and_keeps_last_good(cfg, store, tmp_path, clock):
    config_path, good = good_backup(cfg, store, tmp_path, clock)
    # Valid SQLite file, zero tables: e.g. a fresh DB created after the real
    # one was lost. Publishing it would reset quota counters on restore.
    def make(conn):
        conn.execute("CREATE TABLE x (a INTEGER)")
        conn.execute("DROP TABLE x")
    replace_live(store, make)
    assert store.path.stat().st_size > 0
    assert_backup_refused_and_good_kept(cfg, config_path, good, clock)


def test_backup_refuses_wrong_schema_database(cfg, store, tmp_path, clock):
    config_path, good = good_backup(cfg, store, tmp_path, clock)
    replace_live(store, lambda c: c.execute("CREATE TABLE other (a INTEGER)"))
    assert_backup_refused_and_good_kept(cfg, config_path, good, clock)


def test_backup_refuses_partially_migrated_database(cfg, store, tmp_path, clock):
    config_path, good = good_backup(cfg, store, tmp_path, clock)
    # Some core tables present, others missing (interrupted migration).
    def make(conn):
        conn.execute("CREATE TABLE buckets (key TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
    replace_live(store, make)
    assert_backup_refused_and_good_kept(cfg, config_path, good, clock)


def test_backup_refuses_corrupt_database(cfg, store, tmp_path, clock):
    config_path, good = good_backup(cfg, store, tmp_path, clock)
    conn = sqlite3.connect(store.path)
    try:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        for i in range(200):
            conn.execute(
                "INSERT INTO events(model, ts, success, latency, error)"
                " VALUES (?, 1, 1, 1, ?)", (f"model-{i}", "x" * 50))
        conn.commit()
    finally:
        conn.close()
    data = bytearray(store.path.read_bytes())
    for page in range(2, 6):  # smash btree page-type bytes
        offset = (page - 1) * page_size
        if offset < len(data):
            data[offset] = 0xFF
    store.path.write_bytes(bytes(data))
    assert_backup_refused_and_good_kept(cfg, config_path, good, clock)


def test_backup_garbage_database_raises_backup_error(cfg, store, tmp_path, clock):
    config_path, good = good_backup(cfg, store, tmp_path, clock)
    store.path.write_bytes(b"not a database at all" * 100)
    assert_backup_refused_and_good_kept(cfg, config_path, good, clock)


def plant_snapshot(root, name, make):
    snap = root / name
    snap.mkdir(parents=True)
    conn = sqlite3.connect(snap / "megacook.sqlite3")
    try:
        make(conn)
        conn.commit()
    finally:
        conn.close()
    (snap / "config.toml").write_text("x = 1\n")
    backup_mod._write_manifest(snap)
    return snap


def test_empty_snapshot_is_not_good_and_prune_keeps_real_one(cfg, store, tmp_path, clock):
    _, good = good_backup(cfg, store, tmp_path, clock)
    root = Path(cfg["backup"]["dir"])
    empty = plant_snapshot(root, "20270101T000000Z",
                           lambda c: c.execute("CREATE TABLE other (a INTEGER)"))
    assert list_backups(cfg) == [good]
    prune(validate(cfg))
    assert good.is_dir()
    assert empty.is_dir()  # left alone, just never counted as a backup


def test_verify_refuses_empty_snapshot(cfg, store, tmp_path, clock):
    good_backup(cfg, store, tmp_path, clock)
    root = Path(cfg["backup"]["dir"])
    def make_empty(conn):
        conn.execute("CREATE TABLE x (a INTEGER)")
        conn.execute("DROP TABLE x")
    empty = plant_snapshot(root, "20270101T000000Z", make_empty)
    with pytest.raises(BackupError):
        verify(validate(cfg), empty)


def test_restore_files_refuses_wrong_schema_snapshot(cfg, store, tmp_path, clock):
    good_backup(cfg, store, tmp_path, clock)
    root = Path(cfg["backup"]["dir"])
    bad = plant_snapshot(root, "20270101T000000Z",
                         lambda c: c.execute("CREATE TABLE other (a INTEGER)"))
    dest_state = tmp_path / "restore-state"
    with pytest.raises(BackupError):
        backup_mod._restore_files(cfg, bad,
                                  config_dest=tmp_path / "c.toml",
                                  state_dest=dest_state)
    assert not (dest_state / "megacook.sqlite3").exists()
