import json

import pytest

from megacook.backup import BackupError, backup, backup_status, main, render_backup_status
from megacook.config import DEFAULT_TEMPLATE, validate


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace(
        'dir = "~/.local/state/megacook/backups"', f'dir = "{tmp_path / "backups"}"')
    path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    return path


def make_two(cfg, store, tmp_path, clock):
    config_path = write_config(cfg, tmp_path)
    first = backup(validate(cfg), config_path, clock=clock)
    clock.advance(3600)
    second = backup(validate(cfg), config_path, clock=clock)
    return first, second


def test_backup_status_lists_good_snapshots_newest_first(cfg, store, tmp_path, clock):
    first, second = make_two(cfg, store, tmp_path, clock)
    # A corrupt lookalike and a hidden partial must never be listed as good.
    bad = tmp_path / "backups" / "20990101T000000Z"
    bad.mkdir(parents=True)
    (bad / "megacook.sqlite3").write_bytes(b"not sqlite")
    (bad / "config.toml").write_text("x")
    hidden = tmp_path / "backups" / ".partial-20990101T000000Z-abc"
    hidden.mkdir()

    status = backup_status(validate(cfg), now=clock() + 60)

    assert status["count"] == 2
    assert status["keep"] == 3
    assert [s["name"] for s in status["snapshots"]] == [second.name, first.name]
    newest = status["snapshots"][0]
    assert newest["path"] == str(second)
    assert newest["age_seconds"] == 60
    assert newest["size_bytes"] > 0
    assert newest["has_manifest"] is True
    assert status["newest"] == second.name
    assert status["oldest"] == first.name


def test_backup_status_limit_and_empty(cfg, tmp_path):
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 2}
    empty = backup_status(validate(cfg))
    assert empty["count"] == 0
    assert empty["snapshots"] == []
    assert empty["newest"] is None
    assert "no backups" in render_backup_status(empty).lower()

    with pytest.raises(BackupError):
        backup_status(validate(cfg), limit=0)
    with pytest.raises(BackupError):
        backup_status(validate(cfg), limit=True)


def test_backup_list_cli_json_and_text(cfg, store, tmp_path, clock, capsys):
    first, second = make_two(cfg, store, tmp_path, clock)

    assert main(["list", "--dir", str(tmp_path / "backups"), "--limit", "1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 2
    assert [s["name"] for s in payload["snapshots"]] == [second.name]

    assert main(["list", "--dir", str(tmp_path / "backups")]) == 0
    out = capsys.readouterr().out
    assert second.name in out and first.name in out
    assert "2 backup" in out
