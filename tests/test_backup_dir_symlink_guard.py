"""Directory-level planted symlinks must not redirect backup/restore.

Member symlinks inside a snapshot were already refused, but the directories
themselves were followed: a symlinked backup root was chmodded and filled
(and pruned) through the link, a symlinked snapshot dir was trusted by a
root restore, and symlinked restore/verify/config destination dirs were
resolved, chmodded 0700 and written into.  Each test plants a link at a
victim directory with known mode/contents and requires a BackupError with
the victim byte- and mode-identical afterwards.
"""
import os
import stat

import pytest

from megacook import backup as backup_mod
from megacook.backup import (
    BackupError, assert_owner_restore, backup, list_backups, prune, restore,
    verify,
)
from megacook.config import DEFAULT_TEMPLATE, validate


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace(
        'dir = "~/.local/state/megacook/backups"',
        f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    return path


def victim(tmp_path, name="victim"):
    path = tmp_path / name
    path.mkdir()
    (path / "keep.txt").write_text("keep\n")
    os.chmod(path, 0o755)
    return path


def assert_victim_unchanged(path):
    assert stat.S_IMODE(path.stat().st_mode) == 0o755
    assert sorted(p.name for p in path.iterdir()) == ["keep.txt"]
    assert (path / "keep.txt").read_text() == "keep\n"


def sudo_identity(monkeypatch):
    real = os.getuid()
    monkeypatch.setattr("megacook.backup.os.getuid", lambda: 0)
    monkeypatch.setattr("megacook.backup.os.geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", str(real))


def make_snap(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    return config_path, snap


def test_backup_refuses_symlinked_backup_root(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    target = victim(tmp_path)
    (tmp_path / "backups").symlink_to(target, target_is_directory=True)
    with pytest.raises(BackupError, match="symlink"):
        backup(validate(cfg), config_path, clock=store.clock)
    assert_victim_unchanged(target)


def test_backup_refuses_dangling_symlinked_backup_root(cfg, store, tmp_path):
    config_path = write_config(cfg, tmp_path)
    (tmp_path / "backups").symlink_to(tmp_path / "missing-target")
    with pytest.raises(BackupError, match="symlink"):
        backup(validate(cfg), config_path, clock=store.clock)
    assert not (tmp_path / "missing-target").exists()


def test_list_and_prune_refuse_symlinked_backup_root(cfg, store, tmp_path):
    config_path, snap = make_snap(cfg, store, tmp_path)
    store.clock.advance(1)
    backup(validate(cfg), config_path, clock=store.clock)
    root = tmp_path / "backups"
    link = tmp_path / "backups-link"
    link.symlink_to(root, target_is_directory=True)
    cfg["backup"] = {"dir": str(link), "keep": 1}
    with pytest.raises(BackupError, match="symlink"):
        list_backups(validate(cfg))
    with pytest.raises(BackupError, match="symlink"):
        prune(validate(cfg))
    # Nothing was pruned through the link.
    assert snap.is_dir()
    assert len([p for p in root.iterdir() if not p.name.startswith(".")]) == 2


def test_restore_refuses_symlinked_snapshot_dir(cfg, store, tmp_path, monkeypatch):
    _config_path, snap = make_snap(cfg, store, tmp_path)
    link = tmp_path / "snap-link"
    link.symlink_to(snap, target_is_directory=True)
    sudo_identity(monkeypatch)
    dest_state = tmp_path / "restored-state"
    with pytest.raises(BackupError, match="symlink"):
        restore(validate(cfg), link, tmp_path / "restored-config.toml",
                state_dest=dest_state)
    assert not dest_state.exists()
    assert not (tmp_path / "restored-config.toml").exists()


def test_restore_files_refuses_symlinked_snapshot_dir(cfg, store, tmp_path):
    _config_path, snap = make_snap(cfg, store, tmp_path)
    link = tmp_path / "snap-link"
    link.symlink_to(snap, target_is_directory=True)
    dest_state = tmp_path / "restored-state"
    with pytest.raises(BackupError, match="symlink"):
        backup_mod._restore_files(validate(cfg), link, state_dest=dest_state)
    assert not dest_state.exists()


def test_restore_refuses_symlinked_state_dest(cfg, store, tmp_path, monkeypatch):
    config_path, snap = make_snap(cfg, store, tmp_path)
    target = victim(tmp_path)
    link = tmp_path / "state-link"
    link.symlink_to(target, target_is_directory=True)
    sudo_identity(monkeypatch)
    with pytest.raises(BackupError, match="symlink"):
        restore(validate(cfg), snap, config_path, state_dest=link)
    assert_victim_unchanged(target)


def test_restore_refuses_symlinked_config_parent(cfg, store, tmp_path, monkeypatch):
    _config_path, snap = make_snap(cfg, store, tmp_path)
    target = victim(tmp_path)
    link = tmp_path / "config-link"
    link.symlink_to(target, target_is_directory=True)
    sudo_identity(monkeypatch)
    dest_state = tmp_path / "restored-state"
    with pytest.raises(BackupError, match="symlink"):
        restore(validate(cfg), snap, link / "config.toml",
                state_dest=dest_state)
    assert_victim_unchanged(target)
    # Preflighted: the state destination was not written either.
    assert not dest_state.exists()


def test_verify_refuses_symlinked_dest_dir(cfg, store, tmp_path):
    _config_path, snap = make_snap(cfg, store, tmp_path)
    target = victim(tmp_path)
    link = tmp_path / "verify-link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(BackupError, match="symlink"):
        verify(validate(cfg), snap, dest_dir=link)
    assert_victim_unchanged(target)


def test_verify_refuses_symlinked_snapshot_dir(cfg, store, tmp_path):
    _config_path, snap = make_snap(cfg, store, tmp_path)
    link = tmp_path / "snap-link"
    link.symlink_to(snap, target_is_directory=True)
    dest = tmp_path / "verify-dest"
    with pytest.raises(BackupError, match="symlink"):
        verify(validate(cfg), link, dest_dir=dest)
    assert not dest.exists()


def test_assert_owner_restore_refuses_symlinked_backup_root(cfg, tmp_path):
    write_config(cfg, tmp_path)
    target = victim(tmp_path)
    (tmp_path / "backups").symlink_to(target, target_is_directory=True)
    with pytest.raises(BackupError, match="symlink"):
        assert_owner_restore(validate(cfg), True, env={},
                             uid=os.getuid(), euid=0)


def test_assert_owner_restore_refuses_symlinked_state_dir(cfg, tmp_path):
    write_config(cfg, tmp_path)
    (tmp_path / "backups").mkdir()
    target = victim(tmp_path)
    (target / "megacook.sqlite3").write_bytes(b"db")
    state = tmp_path / "state"
    state.symlink_to(target, target_is_directory=True)
    cfg["server"]["state_dir"] = str(state)
    with pytest.raises(BackupError, match="symlink"):
        assert_owner_restore(validate(cfg), True, env={},
                             uid=os.getuid(), euid=0)


def test_normal_backup_verify_restore_still_succeed(cfg, store, tmp_path, monkeypatch):
    config_path, snap = make_snap(cfg, store, tmp_path)
    report = verify(validate(cfg), snap, dest_dir=tmp_path / "verify-dest")
    assert report["ok"] is True
    sudo_identity(monkeypatch)
    live = restore(validate(cfg), snap, tmp_path / "restored-config.toml",
                   state_dest=tmp_path / "restored-state")
    assert live.is_file()
    assert (tmp_path / "restored-config.toml").is_file()


def test_symlinked_ancestor_above_owned_leaf_is_allowed(cfg, store, tmp_path):
    # Only the leaf megacook owns/creates is checked; a symlinked ancestor
    # (symlinked home, /tmp alias) must keep working.
    config_path = write_config(cfg, tmp_path)
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real_parent, target_is_directory=True)
    cfg["backup"] = {"dir": str(alias / "backups"), "keep": 3}
    snap = backup(validate(cfg), config_path, clock=store.clock)
    assert (real_parent / "backups" / snap.name).is_dir()
    report = verify(validate(cfg), snap, dest_dir=alias / "verify-dest")
    assert report["ok"] is True


def test_backup_refuses_symlinked_state_dir(cfg, store, tmp_path):
    # The live DB is read from the state leaf: a planted link there must
    # not snapshot a victim database (restore already refused this).
    config_path = write_config(cfg, tmp_path)
    real_state = tmp_path / "state"
    link = tmp_path / "state-link"
    link.symlink_to(real_state, target_is_directory=True)
    cfg["server"]["state_dir"] = str(link)
    with pytest.raises(BackupError, match="symlink"):
        backup(validate(cfg), config_path, clock=store.clock)
    assert not (tmp_path / "backups").exists()


def test_non_directory_leaf_refused_cleanly(cfg, store, tmp_path):
    # A regular file where the backup root belongs crashed raw
    # (FileExistsError/NotADirectoryError); it must fail closed.
    config_path = write_config(cfg, tmp_path)
    (tmp_path / "backups").write_text("not a dir\n")
    with pytest.raises(BackupError, match="not a directory"):
        backup(validate(cfg), config_path, clock=store.clock)
    with pytest.raises(BackupError, match="not a directory"):
        list_backups(validate(cfg))
    assert (tmp_path / "backups").read_text() == "not a dir\n"


def test_hostile_leaf_paths_fail_closed(cfg, store, tmp_path):
    _config_path, snap = make_snap(cfg, store, tmp_path)
    # None means "latest" for verify, so it is not a hostile leaf here.
    for hostile in (123, b"/tmp", "~nosuchuser99/snap", "a\x00b"):
        with pytest.raises(BackupError):
            verify(validate(cfg), hostile, dest_dir=tmp_path / "verify-dest")
    assert snap.is_dir()


def test_chmod_dir_nofollow_refuses_swapped_link(tmp_path):
    target = victim(tmp_path)
    link = tmp_path / "chmod-link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(BackupError, match="not a directory"):
        backup_mod._chmod_dir_nofollow(link, "state destination")
    assert_victim_unchanged(target)
