import os
import sqlite3
import stat
from pathlib import Path

import pytest

from megacook.backup import BackupError, backup, list_backups, restore, verify
from megacook.config import DEFAULT_TEMPLATE, validate
from megacook.store import Store


OR = "recursive/flint-v1.1:free"


def used(store):
    return store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"', f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    return path


def test_backup_copies_quota_db_and_config_not_env(cfg, store, tmp_path):
    for _ in range(7):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    env_path = tmp_path / "env"
    env_path.write_text("OPENROUTER_API_KEY=secret-must-not-be-copied\n")
    snap = backup(validate(cfg), config_path, clock=store.clock)
    assert snap.is_dir()
    assert (snap / "megacook.sqlite3").is_file()
    assert (snap / "config.toml").is_file()
    assert (snap / "quota.initialized").is_file()
    names = {p.name for p in snap.iterdir()}
    assert "env" not in names
    assert "secret-must-not-be-copied" not in (snap / "config.toml").read_text()
    copied = sqlite3.connect(snap / "megacook.sqlite3")
    try:
        row = copied.execute("SELECT daily_used FROM buckets WHERE key=?", ("provider:openrouter",)).fetchone()
        assert row[0] == 7
    finally:
        copied.close()
    mode = stat.S_IMODE(snap.stat().st_mode)
    assert mode == 0o700
    assert stat.S_IMODE((snap / "megacook.sqlite3").stat().st_mode) == 0o600


def test_backup_uses_online_api_while_writer_holds_connection(cfg, store, tmp_path):
    assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    live = sqlite3.connect(store.path, timeout=30, isolation_level=None)
    try:
        live.execute("BEGIN IMMEDIATE")
        live.execute("UPDATE buckets SET daily_used=daily_used")
        snap = backup(validate(cfg), config_path, clock=store.clock)
        live.execute("COMMIT")
    finally:
        live.close()
    restored_probe = sqlite3.connect(snap / "megacook.sqlite3")
    try:
        used_rows = restored_probe.execute(
            "SELECT daily_used FROM buckets WHERE key=?", ("provider:openrouter",)).fetchone()
        assert used_rows[0] == 1
    finally:
        restored_probe.close()


def test_retention_keeps_newest_snapshots(cfg, store, tmp_path, clock):
    config_path = write_config(cfg, tmp_path)
    cfg["backup"]["keep"] = 2
    snaps = []
    for i in range(4):
        clock.advance(1)
        snaps.append(backup(validate(cfg), config_path, clock=clock))
    remaining = list_backups(validate(cfg))
    assert len(remaining) == 2
    assert remaining[-1] == snaps[-1]
    assert snaps[0] not in remaining
    assert snaps[1] not in remaining


def _sudo_identity(monkeypatch):
    real = os.getuid()
    monkeypatch.setattr("megacook.backup.os.getuid", lambda: 0)
    monkeypatch.setattr("megacook.backup.os.geteuid", lambda: 0)
    monkeypatch.setenv("SUDO_UID", str(real))


def test_restore_recovers_quota_and_config(cfg, store, tmp_path, monkeypatch):
    _sudo_identity(monkeypatch)
    for _ in range(5):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    os.remove(store.path)
    config_path.write_text("# overwritten\n")
    restore(validate(cfg), snap, config_path)
    recovered = Store(cfg, store.clock)
    assert used(recovered) == 5
    assert "overwritten" not in config_path.read_text()
    assert (Path(cfg["server"]["state_dir"]) / "quota.initialized").is_file()


def test_restore_rejects_missing_or_invalid_backup(cfg, tmp_path):
    config_path = write_config(cfg, tmp_path)
    missing = tmp_path / "no-such-backup"
    with pytest.raises(BackupError):
        restore(validate(cfg), missing, config_path)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "megacook.sqlite3").write_bytes(b"not a database")
    (bad / "config.toml").write_text("x = 1\n")
    with pytest.raises(BackupError):
        restore(validate(cfg), bad, config_path)


def test_cli_backup_and_restore(cfg, store, tmp_path, capsys, monkeypatch):
    from megacook.cli import main
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    _sudo_identity(monkeypatch)
    for _ in range(3):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    # Persist backup dir into the on-disk config used by the CLI.
    text = config_path.read_text()
    if "[backup]" not in text:
        text += f'\n[backup]\ndir = "{tmp_path / "backups"}"\nkeep = 3\n'
        config_path.write_text(text)
    assert main(["backup", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "backup" in out.lower() or "wrote" in out.lower() or str(tmp_path / "backups") in out
    os.remove(store.path)
    assert main(["restore", "--latest", "--config", str(config_path)]) == 2
    assert main(["restore", "--latest", "--i-am-owner", "--config", str(config_path)]) == 0
    assert used(Store(cfg, store.clock)) == 3


def _table_rows(path):
    db = sqlite3.connect(path)
    try:
        tables = [r[0] for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        out = {}
        for name in tables:
            out[name] = list(db.execute(f"SELECT * FROM {name} ORDER BY rowid"))
        return out
    finally:
        db.close()


def test_backup_restore_into_temp_integrity_and_row_compare(cfg, store, tmp_path):
    for _ in range(6):
        assert store.consume("openrouter", OR)
    store.record("openrouter", OR, True, 0.4)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    dest = tmp_path / "verify-restore"
    report = verify(validate(cfg), snap, dest_dir=dest)
    assert report["ok"] is True
    assert report["integrity"] == "ok"
    restored = dest / "megacook.sqlite3"
    assert restored.is_file()
    assert _table_rows(snap / "megacook.sqlite3") == _table_rows(restored)
    live = sqlite3.connect(restored)
    try:
        assert live.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        live.close()


def test_cli_verify_latest_backup(cfg, store, tmp_path, capsys):
    from megacook.cli import main
    assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--config", str(config_path)]) == 0
    capsys.readouterr()
    assert main(["verify", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out.lower()
    assert "ok" in out or "integrity" in out
    assert used(Store(cfg, store.clock)) == 1


def test_cli_restore_requires_owner_flag(cfg, store, tmp_path, capsys):
    from megacook.cli import main
    for _ in range(4):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--config", str(config_path)]) == 0
    store.consume("openrouter", OR)
    assert used(store) == 5
    capsys.readouterr()
    assert main(["restore", "--latest", "--config", str(config_path)]) == 2
    err = capsys.readouterr().err.lower()
    assert "owner" in err or "i-am-owner" in err
    assert used(Store(cfg, store.clock)) == 5


def test_cli_restore_refuses_agent_and_systemd_context(cfg, store, tmp_path, monkeypatch, capsys):
    from megacook.cli import main
    assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--config", str(config_path)]) == 0
    store.consume("openrouter", OR)
    capsys.readouterr()
    monkeypatch.setenv("MEGACOOK_AGENT", "1")
    assert main(["restore", "--latest", "--i-am-owner", "--config", str(config_path)]) == 2
    assert "megacook_agent" in capsys.readouterr().err.lower()
    monkeypatch.delenv("MEGACOOK_AGENT")
    monkeypatch.setenv("INVOCATION_ID", "systemd-unit-invocation")
    assert main(["restore", "--latest", "--i-am-owner", "--config", str(config_path)]) == 2
    assert "systemd" in capsys.readouterr().err.lower() or "agent" in capsys.readouterr().err.lower()
    assert used(Store(cfg, store.clock)) == 2


@pytest.mark.skipif(os.geteuid() == 0,
                    reason="owner-mismatch refusal is intentionally bypassed for root")
def test_restore_refuses_when_backups_or_db_not_owned(cfg, store, tmp_path, monkeypatch):
    from megacook.backup import assert_owner_restore
    config_path = write_config(cfg, tmp_path)
    backup(validate(cfg), config_path, clock=store.clock)
    loaded = validate(cfg)
    foreign = os.getuid() + 1
    monkeypatch.setattr("megacook.backup.os.getuid", lambda: foreign)
    with pytest.raises(BackupError) as e:
        assert_owner_restore(loaded, True, env={}, euid=0)
    assert "owned" in str(e.value).lower()


@pytest.mark.skipif(os.geteuid() == 0,
                    reason="needs a non-root owner uid; files created as root are owned by root")
def test_sudo_restore_accepts_invoking_user_owned_backups(cfg, store, tmp_path):
    from megacook.backup import assert_owner_restore
    config_path = write_config(cfg, tmp_path)
    backup(validate(cfg), config_path, clock=store.clock)
    loaded = validate(cfg)
    owner = Path(loaded["backup"]["dir"]).stat().st_uid
    # sudo: real uid 0, euid 0, backups still owned by the invoking user.
    assert_owner_restore(loaded, True, env={"SUDO_UID": str(owner)}, uid=0, euid=0)
    with pytest.raises(BackupError):
        assert_owner_restore(loaded, True, env={}, uid=0, euid=0)


def test_invoking_owner_requires_euid_zero_and_numeric_sudo_ids(monkeypatch):
    from megacook import backup as backup_mod

    monkeypatch.setattr(backup_mod.os, "geteuid", lambda: 0)
    assert backup_mod._invoking_owner({"SUDO_UID": "1000", "SUDO_GID": "1001"}) == (1000, 1001)
    assert backup_mod._invoking_owner({"SUDO_UID": "1000"}) is None
    assert backup_mod._invoking_owner({"SUDO_UID": "1000", "SUDO_GID": "abc"}) is None
    assert backup_mod._invoking_owner({"SUDO_UID": "", "SUDO_GID": "1001"}) is None
    monkeypatch.setattr(backup_mod.os, "geteuid", lambda: 1000)
    assert backup_mod._invoking_owner({"SUDO_UID": "1000", "SUDO_GID": "1001"}) is None


def test_sudo_restore_chowns_restored_files_to_invoking_user(cfg, store, tmp_path, monkeypatch):
    owner_uid = os.getuid()
    owner_gid = os.getgid()
    _sudo_identity(monkeypatch)
    monkeypatch.setenv("SUDO_GID", str(owner_gid))
    for _ in range(4):
        assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    os.remove(store.path)
    config_path.write_text("# overwritten\n")
    calls = []
    monkeypatch.setattr(
        "megacook.backup.os.chown", lambda p, u, g: calls.append((Path(p), u, g)))
    restore(validate(cfg), snap, config_path)
    state = Path(cfg["server"]["state_dir"])
    chowned = {p for p, _, _ in calls}
    assert state / "megacook.sqlite3" in chowned
    assert state / "quota.initialized" in chowned
    assert config_path in chowned
    assert state in chowned
    assert {(u, g) for _, u, g in calls} == {(owner_uid, owner_gid)}
    assert used(Store(cfg, store.clock)) == 4


def test_restore_without_sudo_gid_does_not_chown(cfg, store, tmp_path, monkeypatch):
    _sudo_identity(monkeypatch)
    assert store.consume("openrouter", OR)
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=store.clock)
    os.remove(store.path)
    calls = []
    monkeypatch.setattr(
        "megacook.backup.os.chown", lambda p, u, g: calls.append((p, u, g)))
    restore(validate(cfg), snap, config_path)
    assert calls == []
