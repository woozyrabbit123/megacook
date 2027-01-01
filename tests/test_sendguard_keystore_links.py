"""KeyStore must never follow a planted link at the store path (#310).

The at-most-once store lives in the state directory. A planted symlink
(or hardlink/FIFO/directory) at the store path must fail closed with
SendGuardError before any chmod or sqlite write, at construction and on
every per-reserve reopen -- mirroring private_fs.open_private_lock.
"""
import os
import stat

import pytest

from megacook.sendguard import KeyStore, SendGuardError


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_symlink_store_refused_target_untouched(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    store = tmp_path / "keys.sqlite3"
    store.symlink_to(victim)

    with pytest.raises(SendGuardError):
        KeyStore(store)

    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert mode(victim) == 0o644
    assert store.is_symlink()


def test_dangling_symlink_store_refused_target_not_created(tmp_path):
    target = tmp_path / "elsewhere" / "created.sqlite3"
    target.parent.mkdir()
    store = tmp_path / "keys.sqlite3"
    store.symlink_to(target)

    with pytest.raises(SendGuardError):
        KeyStore(store)

    assert not target.exists()
    assert store.is_symlink()


def test_hardlink_store_refused_other_name_untouched(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    store = tmp_path / "keys.sqlite3"
    os.link(victim, store)

    with pytest.raises(SendGuardError):
        KeyStore(store)

    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert mode(victim) == 0o644


def test_fifo_store_refused_without_hanging(tmp_path):
    store = tmp_path / "keys.sqlite3"
    os.mkfifo(store, 0o644)
    os.chmod(store, 0o644)

    with pytest.raises(SendGuardError):
        KeyStore(store)

    assert stat.S_ISFIFO(os.stat(store).st_mode)
    assert mode(store) == 0o644


def test_directory_store_refused(tmp_path):
    store = tmp_path / "keys.sqlite3"
    store.mkdir()

    with pytest.raises(SendGuardError):
        KeyStore(store)


def test_swap_after_init_reserve_refuses_and_does_not_write_through(tmp_path):
    store_path = tmp_path / "keys.sqlite3"
    store = KeyStore(store_path)
    store.reserve("first")

    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    store_path.unlink()
    store_path.symlink_to(victim)

    with pytest.raises(SendGuardError):
        store.reserve("second")

    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert mode(victim) == 0o644


def test_normal_store_created_private_and_at_most_once(tmp_path):
    store_path = tmp_path / "nested" / "keys.sqlite3"
    store = KeyStore(store_path)
    assert mode(store_path) == 0o600

    store.reserve("key-1")
    with pytest.raises(SendGuardError, match="already used"):
        store.reserve("key-1")

    # Existing legitimate store reopens, keys persist, mode stays 0600.
    reopened = KeyStore(store_path)
    assert mode(store_path) == 0o600
    with pytest.raises(SendGuardError, match="already used"):
        reopened.reserve("key-1")
    reopened.reserve("key-2")
