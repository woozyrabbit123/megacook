"""Behavioural coverage for megacook.backup edge and refusal paths."""
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from megacook import backup as backup_mod
from megacook.backup import (
    BackupError, _check_manifest, _is_good_snapshot, _open_checked,
    assert_owner_restore, backup, list_backups, prune, restore,
    sqlite_backup, verify,
)
from megacook.config import DEFAULT_TEMPLATE, validate


OR = "recursive/flint-v1.1:free"


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    return path


def make_db(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE t (x INTEGER)")
        # A stand-in quota DB must carry the core tables backup validates.
        for _t in ("buckets", "minute_events", "cooldowns", "events", "state"):
            conn.execute(f"CREATE TABLE IF NOT EXISTS {_t} (x INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.commit()
    finally:
        conn.close()
    return path


def make_snap(root, name="20260101T000000Z", *, db=True, config=True, manifest=False):
    snap = root / name
    snap.mkdir(parents=True)
    if db:
        make_db(snap / "megacook.sqlite3")
    if config:
        (snap / "config.toml").write_text("x = 1\n")
    if manifest:
        backup_mod._write_manifest(snap)
    return snap


def _sudo_identity(monkeypatch):
    real = os.getuid()
    monkeypatch.setattr("megacook.backup.os.getuid", lambda: 0)
    monkeypatch.setattr("megacook.backup.os.geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", str(real))


class FakeCursor:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class FakeConn:
    def __init__(self, row=("corrupt",), closed=None):
        self.row = row
        self.closed = closed

    def execute(self, sql, *args):
        return FakeCursor(self.row)

    def close(self):
        if self.closed is not None:
            self.closed.append(True)


def test_owned_by_checks_existence_and_uid(tmp_path):
    target = tmp_path / "f"
    target.write_text("x")
    uid = os.getuid()
    assert backup_mod._owned_by(target, uid) is True
    assert backup_mod._owned_by(target, uid + 1) is False
    assert backup_mod._owned_by(tmp_path / "missing", uid) is False


def test_assert_owner_restore_requires_tty(tmp_path, monkeypatch):
    cfg = {"backup": {"dir": str(tmp_path / "backups")}, "server": {"state_dir": str(tmp_path / "state")}}
    root = tmp_path / "backups"
    root.mkdir()
    class NoTTY:
        def isatty(self):
            return False
    class TTY:
        def isatty(self):
            return True
    monkeypatch.setattr(backup_mod.sys, "stdin", NoTTY())
    with pytest.raises(BackupError, match="interactive TTY required"):
        assert_owner_restore(cfg, True, env={}, uid=os.getuid(), euid=0, require_tty=True)
    monkeypatch.setattr(backup_mod.sys, "stdin", TTY())
    assert_owner_restore(cfg, True, env={}, uid=os.getuid(), euid=0, require_tty=True)


def test_assert_owner_restore_refuses_foreign_owned_db(tmp_path, monkeypatch):
    cfg = {"backup": {"dir": str(tmp_path / "backups")}, "server": {"state_dir": str(tmp_path / "state")}}
    root = tmp_path / "backups"
    root.mkdir()
    state = tmp_path / "state"
    db = make_db(state / "megacook.sqlite3")
    real_stat = os.stat
    foreign = os.getuid() + 1

    def fake_stat(path, *args, **kwargs):
        s = real_stat(path, *args, **kwargs)
        if str(path) == str(db):
            vals = list(s)
            vals[4] = foreign
            return os.stat_result(vals)
        return s

    monkeypatch.setattr(backup_mod.os, "stat", fake_stat)
    with pytest.raises(BackupError, match="quota database is not owned"):
        assert_owner_restore(cfg, True, env={}, uid=os.getuid(), euid=0)


def test_check_manifest_missing_empty_corrupt_and_valid(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    with pytest.raises(BackupError, match="manifest is missing"):
        _check_manifest(snap)

    manifest = snap / "SHA256SUMS"
    manifest.write_text("")
    with pytest.raises(BackupError, match="megacook.sqlite3 is missing"):
        _check_manifest(snap)

    db_bytes = b"db"
    (snap / "megacook.sqlite3").write_bytes(db_bytes)
    (snap / "config.toml").write_text("cfg")
    import hashlib
    digest = hashlib.sha256(db_bytes).hexdigest()
    manifest.write_text(digest + "  megacook.sqlite3\n")
    with pytest.raises(BackupError, match="config.toml failed integrity check"):
        _check_manifest(snap)

    backup_mod._write_manifest(snap)
    _check_manifest(snap)

    # A member symlink is refused even if the manifest digest matches the target.
    other = tmp_path / "elsewhere"
    other.write_bytes(b"db")
    (snap / "megacook.sqlite3").unlink()
    (snap / "megacook.sqlite3").symlink_to(other)
    with pytest.raises(BackupError, match="missing or a symlink"):
        _check_manifest(snap)


def test_is_good_snapshot_rejects_bad_shapes_and_corruption(tmp_path, monkeypatch):
    root = tmp_path / "snaps"
    root.mkdir()
    good = make_snap(root, "good")
    assert _is_good_snapshot(good) is True

    plain = root / "plain"
    plain.write_text("not a dir")
    assert _is_good_snapshot(plain) is False

    link = root / "link"
    link.symlink_to(good)
    assert _is_good_snapshot(link) is False

    empty_db = make_snap(root, "empty-db", db=False)
    (empty_db / "megacook.sqlite3").write_bytes(b"")
    assert _is_good_snapshot(empty_db) is False

    no_cfg = make_snap(root, "no-cfg", config=False)
    assert _is_good_snapshot(no_cfg) is False

    corrupt = make_snap(root, "corrupt")
    (corrupt / "megacook.sqlite3").write_bytes(b"not sqlite at all")
    assert _is_good_snapshot(corrupt) is False

    bad_integrity = make_snap(root, "bad-integrity")
    monkeypatch.setattr(backup_mod.sqlite3, "connect",
                        lambda *a, **k: FakeConn(("not ok",)))
    assert _is_good_snapshot(bad_integrity) is False


def test_list_backups_missing_root_and_filters(tmp_path, cfg):
    cfg["backup"] = {"dir": str(tmp_path / "absent"), "keep": 3}
    assert list_backups(cfg) == []

    root = tmp_path / "backups"
    root.mkdir()
    cfg["backup"]["dir"] = str(root)
    good = make_snap(root, "20260101T000000Z")
    make_snap(root, "20260102T000000Z", config=False)
    (root / "junk.txt").write_text("x")
    assert list_backups(cfg) == [good]


def test_sqlite_backup_refuses_nonregular_and_overwrites_dest(tmp_path):
    link = tmp_path / "dblink"
    target = make_db(tmp_path / "real.sqlite3")
    link.symlink_to(target)
    with pytest.raises(BackupError, match="non-regular database"):
        sqlite_backup(link, tmp_path / "out.sqlite3")
    with pytest.raises(BackupError, match="non-regular database"):
        sqlite_backup(tmp_path, tmp_path / "out.sqlite3")

    dest = tmp_path / "dest" / "copy.sqlite3"
    dest.parent.mkdir()
    dest.write_bytes(b"stale")
    sqlite_backup(target, dest)
    assert dest.stat().st_size > 0
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    conn = sqlite3.connect(dest)
    try:
        assert conn.execute("SELECT x FROM t").fetchone() == (1,)
    finally:
        conn.close()


def test_backup_refuses_missing_empty_or_symlink_live_db(cfg, tmp_path):
    config_path = write_config(cfg, tmp_path)
    state = Path(cfg["server"]["state_dir"])
    state.mkdir(parents=True, exist_ok=True)
    with pytest.raises(BackupError, match="missing or empty"):
        backup(cfg, config_path)
    (state / "megacook.sqlite3").write_bytes(b"")
    with pytest.raises(BackupError, match="missing or empty"):
        backup(cfg, config_path)
    real = make_db(tmp_path / "outside.sqlite3")
    (state / "megacook.sqlite3").unlink()
    (state / "megacook.sqlite3").symlink_to(real)
    with pytest.raises(BackupError, match="missing or empty"):
        backup(cfg, config_path)


def test_backup_same_stamp_gets_millisecond_suffix(cfg, tmp_path):
    config_path = write_config(cfg, tmp_path)
    state = Path(cfg["server"]["state_dir"])
    make_db(state / "megacook.sqlite3")
    stamp = lambda: 1700000000.0
    first = backup(cfg, config_path, clock=stamp)
    second = backup(cfg, config_path, clock=stamp)
    assert first.name == "20231114T221320Z"
    assert second.name == "20231114T221320Z-000"
    assert first.is_dir() and second.is_dir()


def test_backup_config_symlink_is_not_followed(cfg, tmp_path):
    write_config(cfg, tmp_path)
    state = Path(cfg["server"]["state_dir"])
    make_db(state / "megacook.sqlite3")
    secret = tmp_path / "env"
    secret.write_text("OPENROUTER_API_KEY=secret-value\n")
    config_path = tmp_path / "config-link.toml"
    config_path.symlink_to(secret)
    snap = backup(cfg, config_path)
    copied = snap / "config.toml"
    assert not copied.is_symlink()
    assert "refused to follow a config symlink" in copied.read_text()
    assert "secret-value" not in copied.read_text()
    assert stat.S_IMODE(copied.stat().st_mode) == 0o600
    assert secret.read_text() == "OPENROUTER_API_KEY=secret-value\n"


def test_backup_missing_config_raises(cfg, tmp_path):
    write_config(cfg, tmp_path)
    state = Path(cfg["server"]["state_dir"])
    make_db(state / "megacook.sqlite3")
    with pytest.raises(BackupError, match="configuration file .* is missing"):
        backup(cfg, tmp_path / "no-config.toml")


def test_open_checked_rejects_bad_files_and_corrupt_db(tmp_path, monkeypatch):
    missing = tmp_path / "missing.sqlite3"
    with pytest.raises(BackupError, match="missing, empty or a symlink"):
        _open_checked(missing)
    empty = tmp_path / "empty.sqlite3"
    empty.write_bytes(b"")
    with pytest.raises(BackupError, match="missing, empty or a symlink"):
        _open_checked(empty)
    real = make_db(tmp_path / "real.sqlite3")
    link = tmp_path / "link.sqlite3"
    link.symlink_to(real)
    with pytest.raises(BackupError, match="missing, empty or a symlink"):
        _open_checked(link)

    junk = tmp_path / "junk.sqlite3"
    junk.write_bytes(b"not a database")
    with pytest.raises(BackupError, match="unreadable"):
        _open_checked(junk)

    db = _open_checked(real)
    db.close()

    closed = []
    monkeypatch.setattr(backup_mod.sqlite3, "connect",
                        lambda *a, **k: FakeConn(("corrupt",), closed=closed))
    with pytest.raises(BackupError, match="failed integrity_check"):
        _open_checked(junk)
    assert closed == [True]


def test_restore_files_refuses_symlink_member_and_missing_config(cfg, tmp_path, monkeypatch):
    _sudo_identity(monkeypatch)
    write_config(cfg, tmp_path)
    root = tmp_path / "backups"
    snap = make_snap(root, "symlink-db", db=False)
    target = make_db(tmp_path / "elsewhere.sqlite3")
    (snap / "megacook.sqlite3").symlink_to(target)
    dest = tmp_path / "verify-dest"
    with pytest.raises(BackupError, match="backup member is a symlink"):
        restore(cfg, snap, state_dest=dest)

    snap2 = make_snap(root, "no-config", config=False)
    with pytest.raises(BackupError, match="backup config .* is missing or a symlink"):
        verify(cfg, snap2, dest_dir=tmp_path / "verify-dest2")


def test_restore_creates_empty_marker_when_snapshot_has_none(cfg, tmp_path):
    write_config(cfg, tmp_path)
    root = tmp_path / "backups"
    snap = make_snap(root, "no-marker")
    dest = tmp_path / "restored-state"
    report = verify(cfg, snap, dest_dir=dest)
    assert report["ok"] is True
    marker = dest / "quota.initialized"
    assert marker.is_file()
    assert marker.read_text() == ""
    assert stat.S_IMODE(marker.stat().st_mode) == 0o600


def test_chown_restored_skips_none_and_missing(tmp_path, monkeypatch):
    real = tmp_path / "file"
    real.write_text("x")
    calls = []
    monkeypatch.setattr(backup_mod.os, "geteuid", lambda: 0)
    monkeypatch.setattr(backup_mod.os, "chown", lambda p, u, g: calls.append((str(p), u, g)))
    backup_mod._chown_restored([None, tmp_path / "absent", real],
                               {"SUDO_UID": "1000", "SUDO_GID": "1001"})
    assert calls == [(str(real), 1000, 1001)]


def test_restore_refuses_while_live_db_exists(cfg, tmp_path, monkeypatch):
    _sudo_identity(monkeypatch)
    config_path = write_config(cfg, tmp_path)
    state = Path(cfg["server"]["state_dir"])
    make_db(state / "megacook.sqlite3")
    snap = backup(cfg, config_path)
    with pytest.raises(BackupError, match="move the live quota database first"):
        restore(cfg, snap, config_path)


def test_verify_no_backups_and_live_dest_refused(cfg, tmp_path):
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    root = tmp_path / "backups"
    root.mkdir()
    with pytest.raises(BackupError, match="no backups available"):
        verify(cfg)

    write_config(cfg, tmp_path)
    snap = make_snap(root, "valid")
    state = Path(cfg["server"]["state_dir"])
    with pytest.raises(BackupError, match="live state directory"):
        verify(cfg, snap, dest_dir=state)


def test_verify_detects_restored_corruption_and_row_mismatch(cfg, tmp_path, monkeypatch):
    write_config(cfg, tmp_path)
    root = tmp_path / "backups"
    snap = make_snap(root, "valid", manifest=True)
    dest = tmp_path / "restored"
    restored_db = dest / "megacook.sqlite3"
    real_connect = sqlite3.connect
    copied = {"done": False}
    real_copy = backup_mod.sqlite_backup

    def copy_then_flag(src, target):
        result = real_copy(src, target)
        copied["done"] = True
        return result

    def connect_by_path(path, *args, **kwargs):
        if copied["done"] and Path(path) == restored_db:
            return FakeConn(("corrupt",))
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(backup_mod, "sqlite_backup", copy_then_flag)
    monkeypatch.setattr(backup_mod.sqlite3, "connect", connect_by_path)
    with pytest.raises(BackupError, match="restored database failed integrity_check"):
        verify(cfg, snap, dest_dir=dest)

    monkeypatch.setattr(backup_mod, "sqlite_backup", real_copy)

    def fake_rows(path):
        return {"t": [(1,)]} if Path(path) == snap / "megacook.sqlite3" else {"t": [(2,)]}

    monkeypatch.setattr(backup_mod, "table_rows", fake_rows)
    with pytest.raises(BackupError, match="restored rows do not match"):
        verify(cfg, snap, dest_dir=tmp_path / "restored2")


def test_prune_stops_when_only_one_snapshot_remains(cfg, tmp_path, monkeypatch):
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 1}
    root = tmp_path / "backups"
    snaps = [make_snap(root, n) for n in ("20260101T000000Z", "20260102T000000Z",
                                          "20260103T000000Z")]
    calls = {"n": 0}

    def fake_list(c):
        calls["n"] += 1
        return snaps if calls["n"] == 1 else [snaps[-1]]

    monkeypatch.setattr(backup_mod, "list_backups", fake_list)
    removed = []
    monkeypatch.setattr(backup_mod.shutil, "rmtree", lambda p: removed.append(p))
    prune(cfg)
    assert removed == []
    assert calls["n"] == 2
