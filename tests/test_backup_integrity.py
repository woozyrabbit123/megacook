"""Snapshot integrity: the bytes verified must be exactly the bytes restored.

A planted SQLite WAL sidecar is not covered by SHA256SUMS, yet a normal
sqlite open applies it -- so verify/list/restore used to accept (and restore)
rows the manifest never vouched for.  The manifest parser also accepted
duplicate/garbage/extra lines, crashed list_backups on non-UTF-8 bytes, and
treated a broken-symlink manifest as a legacy manifest-less snapshot.
Hardlinked members bypassed the symlink refusals the same way.
"""
import os
import sqlite3

import pytest

from megacook import backup as backup_mod
from megacook.backup import BackupError, backup, list_backups, verify
from megacook.config import DEFAULT_TEMPLATE


def make_db(path, value="orig", wal=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        if wal:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (x TEXT)")
        conn.execute("INSERT INTO t VALUES (?)", (value,))
        # Upstream (#413) refuses snapshots whose database lacks the core
        # quota tables, so a fixture snapshot must carry them to be "good".
        for table in backup_mod.TABLES:
            conn.execute(f"CREATE TABLE {table} (x TEXT)")
        conn.commit()
        if wal:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()
    return path


def make_snap(root, name="20260101T000000Z", *, wal=False, manifest=True):
    snap = root / name
    snap.mkdir(parents=True)
    make_db(snap / "megacook.sqlite3", wal=wal)
    (snap / "config.toml").write_text("x = 1\n")
    if manifest:
        backup_mod._write_manifest(snap)
    return snap


def point_cfg_at(cfg, root):
    cfg["backup"] = {"dir": str(root), "keep": 3}
    return cfg


def test_planted_wal_sidecar_cannot_smuggle_rows_past_manifest(cfg, tmp_path):
    root = tmp_path / "backups"
    snap = make_snap(root, wal=True)
    point_cfg_at(cfg, root)
    assert list_backups(cfg) == [snap]

    # Plant rows that live only in the WAL: the manifest digest of the main
    # database file still matches, so only a sidecar refusal stops them.
    conn = sqlite3.connect(snap / "megacook.sqlite3")
    try:
        conn.execute("INSERT INTO t VALUES ('planted')")
        conn.commit()
        assert (snap / "megacook.sqlite3-wal").exists()
        assert backup_mod._is_good_snapshot(snap) is False
        assert list_backups(cfg) == []
        with pytest.raises(BackupError, match="sidecar"):
            backup_mod._check_manifest(snap)
        with pytest.raises(BackupError, match="sidecar"):
            backup_mod.table_rows(snap / "megacook.sqlite3")
        with pytest.raises(BackupError, match="sidecar"):
            verify(cfg, snap, dest_dir=tmp_path / "verify-dest")
    finally:
        conn.close()


def test_planted_journal_sidecar_refused(cfg, tmp_path):
    snap = make_snap(tmp_path / "backups")
    (snap / "megacook.sqlite3-journal").write_bytes(b"")
    assert backup_mod._is_good_snapshot(snap) is False
    with pytest.raises(BackupError, match="sidecar"):
        backup_mod._open_checked(snap / "megacook.sqlite3")


@pytest.mark.parametrize("mutate", [
    "non-utf8", "duplicate", "garbage", "extra-member", "uppercase-digest",
    "single-space", "no-trailing-newline", "blank-line", "crlf", "huge",
])
def test_manifest_must_be_exactly_the_two_member_lines(cfg, tmp_path, mutate):
    snap = make_snap(tmp_path / "backups")
    manifest = snap / "SHA256SUMS"
    text = manifest.read_text()
    if mutate == "non-utf8":
        manifest.write_bytes(b"\xff\xfe\n" + text.encode())
    elif mutate == "duplicate":
        manifest.write_text(text + text)
    elif mutate == "garbage":
        manifest.write_text(text + "garbage line\n")
    elif mutate == "extra-member":
        manifest.write_text(text + "0" * 64 + "  ../../etc/passwd\n")
    elif mutate == "uppercase-digest":
        manifest.write_text(text.upper().replace("MEGACOOK.SQLITE3", "megacook.sqlite3")
                            .replace("CONFIG.TOML", "config.toml"))
    elif mutate == "single-space":
        manifest.write_text(text.replace("  ", " "))
    elif mutate == "no-trailing-newline":
        manifest.write_text(text.rstrip("\n"))
    elif mutate == "blank-line":
        manifest.write_text(text + "\n")
    elif mutate == "crlf":
        manifest.write_bytes(text.replace("\n", "\r\n").encode())
    elif mutate == "huge":
        manifest.write_text(text + "a" * 100_000 + "\n")
    # Fail closed with BackupError / not-good, never a raw decode crash and
    # never a pass.
    with pytest.raises(BackupError):
        backup_mod._check_manifest(snap)
    assert backup_mod._is_good_snapshot(snap) is False


def test_broken_symlink_manifest_is_not_legacy_manifestless(cfg, tmp_path):
    root = tmp_path / "backups"
    snap = make_snap(root, manifest=False)
    point_cfg_at(cfg, root)
    assert backup_mod._is_good_snapshot(snap) is True  # legacy snapshot
    (snap / "SHA256SUMS").symlink_to(tmp_path / "missing-manifest")
    assert backup_mod._is_good_snapshot(snap) is False
    assert list_backups(cfg) == []
    with pytest.raises(BackupError):
        verify(cfg, snap, dest_dir=tmp_path / "verify-dest")


def test_hardlinked_manifest_refused(tmp_path):
    snap = make_snap(tmp_path / "backups")
    outside = tmp_path / "outside-sums"
    outside.write_text((snap / "SHA256SUMS").read_text())
    (snap / "SHA256SUMS").unlink()
    os.link(outside, snap / "SHA256SUMS")
    with pytest.raises(BackupError):
        backup_mod._check_manifest(snap)
    assert backup_mod._is_good_snapshot(snap) is False


@pytest.mark.parametrize("member", ["config.toml", "megacook.sqlite3"])
def test_hardlinked_snapshot_member_refused(cfg, tmp_path, member):
    root = tmp_path / "backups"
    snap = make_snap(root)
    point_cfg_at(cfg, root)
    secret = tmp_path / "secret"
    if member == "config.toml":
        secret.write_text("OPENROUTER_API_KEY=secret-value\n")
    else:
        make_db(secret, value="secret-row")
    (snap / member).unlink()
    os.link(secret, snap / member)
    backup_mod._write_manifest(snap)  # digest matches the hardlinked bytes
    with pytest.raises(BackupError):
        backup_mod._check_manifest(snap)
    assert backup_mod._is_good_snapshot(snap) is False
    dest = tmp_path / "verify-dest"
    with pytest.raises(BackupError):
        verify(cfg, snap, dest_dir=dest)
    assert not (dest / "config.toml").exists()


@pytest.mark.parametrize("kind", ["hardlink", "directory"])
def test_planted_marker_refused_on_restore(cfg, tmp_path, kind):
    snap = make_snap(tmp_path / "backups")
    marker = snap / "quota.initialized"
    if kind == "hardlink":
        secret = tmp_path / "secret"
        secret.write_text("secret-value\n")
        os.link(secret, marker)
    else:
        marker.mkdir()
    dest_state = tmp_path / "dest-state"
    with pytest.raises(BackupError, match="marker"):
        backup_mod._restore_files(
            cfg, snap, config_dest=tmp_path / "dest-config.toml",
            state_dest=dest_state)
    assert not (dest_state / "quota.initialized").exists()


def write_live(cfg, tmp_path):
    config_path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    config_path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    state = tmp_path / "state"
    make_db(state / "megacook.sqlite3")
    return config_path, state


def test_backup_config_hardlink_to_secret_is_not_copied(cfg, tmp_path):
    _config_path, _state = write_live(cfg, tmp_path)
    secret = tmp_path / "env"
    secret.write_text("OPENROUTER_API_KEY=secret-value\n")
    linked = tmp_path / "config-link.toml"
    os.link(secret, linked)
    snap = backup(cfg, linked)
    copied = (snap / "config.toml").read_text()
    assert "secret-value" not in copied
    assert "refused" in copied


def test_backup_marker_hardlink_refused(cfg, tmp_path):
    config_path, state = write_live(cfg, tmp_path)
    secret = tmp_path / "env"
    secret.write_text("secret-value\n")
    os.link(secret, state / "quota.initialized")
    with pytest.raises(BackupError, match="marker"):
        backup(cfg, config_path)
    assert list_backups(cfg) == []


def test_table_rows_handles_weird_and_without_rowid_tables(tmp_path):
    db = tmp_path / "snap.sqlite3"
    conn = sqlite3.connect(db)
    try:
        conn.execute('CREATE TABLE "weird "" name" (x TEXT)')
        conn.execute('INSERT INTO "weird "" name" VALUES (\'a\')')
        conn.execute("CREATE TABLE wr (x TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.execute("INSERT INTO wr VALUES ('b')")
        conn.commit()
    finally:
        conn.close()
    rows = backup_mod.table_rows(db)
    assert rows['weird " name'] == [("a",)]
    assert rows["wr"] == [("b",)]


def test_fifo_member_and_manifest_refused_without_hanging(tmp_path):
    # A FIFO swapped in after the regular-file pre-check must fail the
    # fstat, not hang os.open waiting for a writer.
    fifo = tmp_path / "planted-fifo"
    os.mkfifo(fifo)
    with pytest.raises(BackupError):
        backup_mod._digest(fifo)
    with pytest.raises(BackupError):
        backup_mod._read_manifest(fifo)


def test_table_rows_refuses_symlinked_database(tmp_path):
    db = make_db(tmp_path / "real.sqlite3")
    link = tmp_path / "link.sqlite3"
    link.symlink_to(db)
    with pytest.raises(BackupError, match="private regular file"):
        backup_mod.table_rows(link)


def test_verify_leaves_snapshot_bytes_and_listing_unchanged(cfg, tmp_path):
    root = tmp_path / "backups"
    snap = make_snap(root, wal=True)
    point_cfg_at(cfg, root)
    before = {p.name: p.read_bytes() for p in snap.iterdir()}
    result = verify(cfg, snap, dest_dir=tmp_path / "verify-dest")
    assert result["ok"] is True
    after = {p.name: p.read_bytes() for p in snap.iterdir()}
    assert after == before


def test_stale_destination_wal_cannot_resurrect_pre_restore_rows(cfg, tmp_path):
    snap = make_snap(tmp_path / "backups")
    dest_state = tmp_path / "dest-state"
    dest_state.mkdir()
    live = dest_state / "megacook.sqlite3"
    conn = sqlite3.connect(live)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (x TEXT)")
        conn.execute("INSERT INTO t VALUES ('newer')")
        conn.commit()
        assert (dest_state / "megacook.sqlite3-wal").exists()
        # Even with the live database moved away (the documented live-restore
        # dance), a leftover WAL must not be applied to the restored file:
        # that would silently resurrect the pre-restore quota counters.
        live.unlink()
        with pytest.raises(BackupError, match="sidecar"):
            backup_mod._restore_files(
                cfg, snap, config_dest=tmp_path / "dest-config.toml",
                state_dest=dest_state)
        assert not live.exists()
        assert not (tmp_path / "dest-config.toml").exists()
    finally:
        conn.close()
