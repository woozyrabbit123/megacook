"""`megacook backup --list [--json]`: inspect snapshots before restore.

Bare `megacook backup` must keep writing a snapshot; --list is read-only,
lists only snapshots that pass the same validity check restore/verify use,
and never echoes snapshot config contents.
"""
import hashlib
import json
import os
import shutil

import pytest

from megacook.backup import backup, backup_report
from megacook.cli import main
from megacook.config import DEFAULT_TEMPLATE, validate

SECRET = "backup-list-secret-must-not-be-echoed"


def write_config(cfg, tmp_path):
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    path.write_text(text + f"\n# {SECRET}\n")
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 10}
    return path


def tree_state(root):
    state = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            state[rel] = ("link", os.readlink(path))
        elif path.is_dir():
            state[rel] = ("dir",)
        else:
            state[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
    return state


def test_backup_list_json_newest_first_with_age_size_validity(
        cfg, store, tmp_path, clock, capsys):
    config_path = write_config(cfg, tmp_path)
    older = backup(validate(cfg), config_path, clock=clock)
    clock.advance(3600)
    newer = backup(validate(cfg), config_path, clock=clock)
    root = tmp_path / "backups"
    before = tree_state(root)

    assert main(["--config", str(config_path), "backup", "--list", "--json"]) == 0
    out = capsys.readouterr().out
    assert SECRET not in out
    report = json.loads(out)
    assert report["backup_dir"] == str(root)
    assert report["count"] == 2
    assert report["skipped_count"] == 0
    rows = report["backups"]
    assert [r["name"] for r in rows] == [newer.name, older.name]
    assert [r["path"] for r in rows] == [str(newer), str(older)]
    assert rows[0]["latest"] is True and rows[1]["latest"] is False
    for row, snap in zip(rows, (newer, older)):
        assert row["valid"] is True
        assert row["manifest"] is True
        assert row["database_bytes"] == (snap / "megacook.sqlite3").stat().st_size
        assert row["config_bytes"] == (snap / "config.toml").stat().st_size
        assert row["size_bytes"] >= row["database_bytes"] + row["config_bytes"]
        assert row["created_at"].endswith("Z")
        assert row["age_seconds"] >= 0
    # Listing is read-only: nothing created, changed or left as a sidecar.
    assert tree_state(root) == before


def test_backup_list_text_and_bare_backup_still_writes(
        cfg, store, tmp_path, capsys):
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--config", str(config_path)]) == 0
    snap = capsys.readouterr().out.strip()
    assert (tmp_path / "backups" / os.path.basename(snap)).is_dir()

    assert main(["backup", "--list", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert SECRET not in out
    assert os.path.basename(snap) in out
    assert "valid" in out and "latest" in out and "age=" in out
    assert "size=" in out and "manifest=yes" in out
    # --list wrote no second snapshot.
    assert len(list((tmp_path / "backups").iterdir())) == 1


def test_backup_list_empty_is_ok_and_creates_nothing(cfg, store, tmp_path, capsys):
    config_path = write_config(cfg, tmp_path)
    assert not (tmp_path / "backups").exists()
    assert main(["backup", "--list", "--json", "--config", str(config_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 0 and report["backups"] == []
    assert report["skipped_count"] == 0
    assert main(["backup", "--list", "--config", str(config_path)]) == 0
    assert "no valid backups" in capsys.readouterr().out
    assert not (tmp_path / "backups").exists()


def test_backup_list_never_lists_corrupt_partial_or_tampered_as_good(
        cfg, store, tmp_path, capsys):
    config_path = write_config(cfg, tmp_path)
    good = backup(validate(cfg), config_path, clock=store.clock)
    root = tmp_path / "backups"

    corrupt = root / "20990101T000000Z"
    corrupt.mkdir()
    (corrupt / "megacook.sqlite3").write_bytes(b"not a database")
    (corrupt / "config.toml").write_text(f"# {SECRET}-corrupt\n")
    shutil.copytree(good, root / ".partial-20990102T000000Z-abc")
    tampered = root / "20990103T000000Z"
    shutil.copytree(good, tampered)
    with open(tampered / "config.toml", "a") as fh:
        fh.write(f"# {SECRET}-tampered\n")
    (root / "20990104T000000Z").symlink_to(good, target_is_directory=True)
    (root / "stray.txt").write_text(SECRET)
    before = tree_state(root)

    assert main(["backup", "--list", "--json", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert SECRET not in out
    report = json.loads(out)
    assert [r["name"] for r in report["backups"]] == [good.name]
    assert report["skipped_count"] == 5
    assert tree_state(root) == before

    assert main(["backup", "--list", "--config", str(config_path)]) == 0
    text = capsys.readouterr().out
    assert "skipped 5" in text and SECRET not in text


def test_backup_json_without_list_is_refused_and_writes_nothing(
        cfg, store, tmp_path, capsys):
    config_path = write_config(cfg, tmp_path)
    assert main(["backup", "--json", "--config", str(config_path)]) == 2
    assert "--list" in capsys.readouterr().err
    assert not (tmp_path / "backups").exists()


def test_backup_list_backup_dir_is_a_file_fails_cleanly(cfg, store, tmp_path, capsys):
    config_path = write_config(cfg, tmp_path)
    (tmp_path / "backups").write_text("not a directory")
    assert main(["backup", "--list", "--config", str(config_path)]) == 2
    assert "megacook:" in capsys.readouterr().err


def test_backup_report_legacy_manifestless_and_mtime_age(cfg, store, tmp_path, clock):
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=clock)
    legacy = tmp_path / "backups" / "legacy-snapshot"
    snap.rename(legacy)
    (legacy / "SHA256SUMS").unlink()
    (legacy / "extra.bin").write_bytes(b"x" * 10000)
    created = clock() - 7200
    os.utime(legacy, (created, created))

    report = backup_report(validate(cfg), now=clock())
    assert report["count"] == 1
    row = report["backups"][0]
    assert row["name"] == "legacy-snapshot"
    assert row["valid"] is True and row["manifest"] is False
    assert row["age_seconds"] == 7200
    # Size covers the known snapshot members only, not stray extra files.
    assert row["size_bytes"] == (
        row["database_bytes"] + row["config_bytes"]
        + (legacy / "quota.initialized").stat().st_size)


def test_backup_list_escapes_planted_names_and_clamps_future_age(
        cfg, store, tmp_path, clock, capsys):
    config_path = write_config(cfg, tmp_path)
    snap = backup(validate(cfg), config_path, clock=clock)
    root = tmp_path / "backups"
    shutil.copytree(snap, root / "evil\nname\x1b[31m")
    shutil.copytree(snap, root / "29990101T000000Z")       # future stamp
    impossible = root / "20261301T000000Z"                  # month 13
    shutil.copytree(snap, impossible)
    created = clock() - 60
    os.utime(impossible, (created, created))

    report = backup_report(validate(cfg), now=clock())
    by_name = {r["name"]: r for r in report["backups"]}
    assert by_name["29990101T000000Z"]["age_seconds"] == 0
    assert by_name["20261301T000000Z"]["age_seconds"] == 60

    assert main(["backup", "--list", "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "evil\\x0aname\\x1b[31m" in out
    assert len(out.strip().splitlines()) == report["count"]


def test_backup_list_skips_legacy_snapshot_with_extreme_mtime(
        cfg, store, tmp_path, clock, capsys):
    # A legacy (manifest-less, unstamped) snapshot takes its creation time
    # from the directory mtime.  An mtime outside datetime's range (year
    # 33658, or before year 1) must skip that snapshot, not abort the whole
    # listing with ValueError from datetime.fromtimestamp.
    config_path = write_config(cfg, tmp_path)
    good = backup(validate(cfg), config_path, clock=clock)
    root = tmp_path / "backups"
    planted = 0
    for name, mtime in (("legacy-far-future", 10**12),
                        ("legacy-before-year-one", -(10**11))):
        legacy = root / name
        shutil.copytree(good, legacy)
        (legacy / "SHA256SUMS").unlink()
        os.utime(legacy, (mtime, mtime))
        # Some filesystems clamp extreme mtimes into datetime's range; such
        # a snapshot is listable there and does not exercise this path.
        stored = legacy.stat().st_mtime
        if stored > 253402300799 or stored < -62167219200:
            planted += 1
    if not planted:
        pytest.skip("filesystem clamps extreme mtimes into datetime range")

    report = backup_report(validate(cfg), now=clock())
    assert [r["name"] for r in report["backups"]] == [good.name]
    assert report["count"] == 1
    assert report["skipped_count"] == planted
    assert report["backups"][0]["latest"] is True

    assert main(["backup", "--list", "--json",
                 "--config", str(config_path)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in listed["backups"]] == [good.name]
    assert listed["skipped_count"] == planted


def test_backup_help_documents_list(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["backup", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--list" in out and "--json" in out
