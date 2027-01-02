"""Planted-link refusal for the quota DB and its marker (issue #373).

The quota database is the £0 wall's counters: a symlink/hardlink/FIFO
planted at ``megacook.sqlite3`` (or at ``quota.initialized``) must fail
closed with QuotaStateError before anything is chmodded or written
through the link, including a path swapped in after Store construction.
"""
from __future__ import annotations

import os

import pytest

from megacook.store import MARKER, QuotaStateError, Store


def _state(cfg, tmp_path):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    cfg["server"]["state_dir"] = str(state)
    return state


def test_dangling_symlink_db_refused_target_never_created(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    target = tmp_path / "elsewhere.db"
    (state / "megacook.sqlite3").symlink_to(target)
    with pytest.raises(QuotaStateError):
        Store(cfg)
    assert not target.exists()


def test_symlink_db_refused_victim_bytes_and_mode_unchanged(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("precious\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    (state / "megacook.sqlite3").symlink_to(victim)
    with pytest.raises(QuotaStateError):
        Store(cfg)
    assert victim.read_text(encoding="utf-8") == "precious\n"
    assert victim.stat().st_mode & 0o777 == 0o644


def test_hardlink_db_refused_victim_unchanged(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"x")
    os.link(victim, state / "megacook.sqlite3")
    with pytest.raises(QuotaStateError):
        Store(cfg)
    assert victim.read_bytes() == b"x"


def test_fifo_db_refused_without_hanging(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    os.mkfifo(state / "megacook.sqlite3")
    with pytest.raises(QuotaStateError):
        Store(cfg)


def test_directory_db_refused(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    (state / "megacook.sqlite3").mkdir()
    with pytest.raises(QuotaStateError):
        Store(cfg)


def test_dangling_symlink_marker_refused_target_never_created(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    Store(cfg)
    (state / MARKER).unlink()
    target = tmp_path / "marker-victim"
    (state / MARKER).symlink_to(target)
    with pytest.raises(QuotaStateError):
        Store(cfg)
    assert not target.exists()


def test_symlink_marker_refused_victim_unchanged(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    Store(cfg)
    (state / MARKER).unlink()
    victim = tmp_path / "marker-victim"
    victim.write_text("keep", encoding="utf-8")
    os.chmod(victim, 0o644)
    (state / MARKER).symlink_to(victim)
    with pytest.raises(QuotaStateError):
        Store(cfg)
    assert victim.read_text(encoding="utf-8") == "keep"
    assert victim.stat().st_mode & 0o777 == 0o644


def test_swap_db_to_dangling_symlink_after_init_refused(cfg, tmp_path):
    _state(cfg, tmp_path)
    store = Store(cfg)
    target = tmp_path / "fresh.db"
    store.path.unlink()
    store.path.symlink_to(target)
    with pytest.raises(QuotaStateError):
        store.set_state("k", "v")
    assert not target.exists()


def test_swap_db_to_hardlink_after_init_refused(cfg, tmp_path):
    _state(cfg, tmp_path)
    store = Store(cfg)
    victim = tmp_path / "victim.db"
    victim.write_bytes(b"")
    store.path.unlink()
    os.link(victim, store.path)
    with pytest.raises(QuotaStateError):
        store.set_state("k", "v")
    assert victim.read_bytes() == b""


def test_deleted_db_after_init_refused_not_recreated(cfg, tmp_path):
    _state(cfg, tmp_path)
    store = Store(cfg)
    store.path.unlink()
    with pytest.raises(QuotaStateError):
        store.set_state("k", "v")
    assert not store.path.exists()


def test_fresh_store_and_reopen_persist_private_files(cfg, tmp_path):
    state = _state(cfg, tmp_path)
    store = Store(cfg)
    store.set_state("k", "v")
    assert store.path.stat().st_mode & 0o777 == 0o600
    assert (state / MARKER).stat().st_mode & 0o777 == 0o600
    assert Store(cfg).get_state("k") == "v"


def test_missing_db_after_marker_still_refused(cfg, tmp_path):
    _state(cfg, tmp_path)
    store = Store(cfg)
    store.path.unlink()
    with pytest.raises(QuotaStateError):
        Store(cfg)
