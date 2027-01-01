import sqlite3

from megacook.backup import backup
from megacook.config import DEFAULT_TEMPLATE, validate


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"', f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 10}
    return path


def test_repeated_same_timestamp_backups_get_unique_directories(cfg, store, tmp_path, clock):
    config_path = write_config(cfg, tmp_path)
    snaps = [backup(validate(cfg), config_path, clock=clock) for _ in range(3)]

    names = [snap.name for snap in snaps]
    assert len(set(names)) == 3, names
    assert names[0] == "20261229T000000Z"
    for snap in snaps:
        assert snap.is_dir()
        assert (snap / "megacook.sqlite3").is_file()
        assert (snap / "config.toml").is_file()
        db = sqlite3.connect(snap / "megacook.sqlite3")
        try:
            row = db.execute("PRAGMA integrity_check").fetchone()
        finally:
            db.close()
        assert row[0] == "ok"
