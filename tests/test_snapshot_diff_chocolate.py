"""Offline backup snapshot diff: added/removed/changed by hash/size.

Corrupt or partial snapshots are flagged and never trusted, file contents
are never echoed, and nothing is written.
"""
import hashlib
import json
import os
import sqlite3

import pytest

from megacook.backup import TABLES
from megacook.snapshot_diff import diff_snapshots, inventory_snapshot, main

SECRET = "SECRET-CONTENT-MUST-NOT-ECHO"


def make_db(path, rows=1):
    conn = sqlite3.connect(path)
    try:
        for table in TABLES:
            conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, v TEXT)")
        for i in range(rows):
            conn.execute("INSERT INTO state (v) VALUES (?)",
                         (f"row-{i}-" + "x" * 500,))
        conn.commit()
    finally:
        conn.close()


def write_manifest(snap):
    lines = []
    for name in ("megacook.sqlite3", "config.toml"):
        p = snap / name
        if p.is_file() and not p.is_symlink():
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}")
    (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def make_snapshot(root, name="20270101T000000Z", config="# cfg\n", rows=1,
                  marker=True, manifest=True):
    snap = root / name
    snap.mkdir(parents=True)
    make_db(snap / "megacook.sqlite3", rows=rows)
    (snap / "config.toml").write_text(config)
    if marker:
        (snap / "quota.initialized").write_text("")
    if manifest:
        write_manifest(snap)
    return snap


def tree_state(root):
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns,
                                       hashlib.sha256(p.read_bytes()).hexdigest()
                                       if p.is_file() and not p.is_symlink() else None)
            for p in sorted(root.rglob("*"))}


# --- happy path -----------------------------------------------------------

def test_identical_trusted_snapshots(tmp_path):
    old = make_snapshot(tmp_path / "a")
    new = make_snapshot(tmp_path / "b")
    # sqlite files may differ bytewise; copy to force identical entries
    for p in old.iterdir():
        (new / p.name).write_bytes(p.read_bytes())
    report = diff_snapshots(old, new)
    assert report["trusted"] is True
    assert report["identical"] is True
    assert report["added"] == report["removed"] == report["changed"] == []
    assert report["unknown"] == []
    assert {e["name"] for e in report["unchanged"]} == {
        "megacook.sqlite3", "config.toml", "quota.initialized", "SHA256SUMS"}
    assert report["summary"] == {"added": 0, "removed": 0, "changed": 0,
                                  "unchanged": 4, "unknown": 0, "size_delta": 0}


def test_added_removed_changed_by_hash_and_size(tmp_path):
    old = make_snapshot(tmp_path / "a", config="# same-size-a\n", marker=True)
    new = make_snapshot(tmp_path / "b", name="20270102T000000Z",
                        config="# same-size-b\n", marker=False)
    for p in old.iterdir():  # identical db so only config/manifest differ
        if p.name == "megacook.sqlite3":
            (new / p.name).write_bytes(p.read_bytes())
    write_manifest(new)
    report = diff_snapshots(old, new)
    assert report["trusted"] is True
    assert report["identical"] is False
    assert [e["name"] for e in report["removed"]] == ["quota.initialized"]
    assert report["added"] == []
    changed = {e["name"]: e for e in report["changed"]}
    assert set(changed) == {"config.toml", "SHA256SUMS"}
    cfg = changed["config.toml"]  # same size, different hash
    assert cfg["old_size"] == cfg["new_size"]
    assert cfg["size_delta"] == 0
    assert cfg["old_sha256"] == hashlib.sha256(b"# same-size-a\n").hexdigest()
    assert cfg["new_sha256"] == hashlib.sha256(b"# same-size-b\n").hexdigest()
    assert report["summary"]["removed"] == 1
    assert report["summary"]["changed"] == 2


def test_added_marker_and_grown_db(tmp_path):
    old = make_snapshot(tmp_path / "a", marker=False, rows=1)
    new = make_snapshot(tmp_path / "b", name="20270102T000000Z", marker=True, rows=50)
    (new / "config.toml").write_bytes((old / "config.toml").read_bytes())
    write_manifest(new)
    report = diff_snapshots(old, new)
    assert report["trusted"] is True
    assert [e["name"] for e in report["added"]] == ["quota.initialized"]
    db = {e["name"]: e for e in report["changed"]}["megacook.sqlite3"]
    assert db["new_size"] > db["old_size"]
    assert db["size_delta"] == db["new_size"] - db["old_size"] > 0
    assert report["summary"]["size_delta"] == sum(
        e["size_delta"] for e in report["changed"]) + sum(
        e["size"] for e in report["added"]) - sum(
        e["size"] for e in report["removed"])


def test_inventory_hashes_sizes_no_contents(tmp_path):
    snap = make_snapshot(tmp_path, config=f"# {SECRET}\n")
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is True
    assert inv["problems"] == []
    entries = {e["name"]: e for e in inv["entries"]}
    assert entries["config.toml"]["sha256"] == hashlib.sha256(
        f"# {SECRET}\n".encode()).hexdigest()
    assert entries["config.toml"]["size"] == len(f"# {SECRET}\n")
    assert SECRET not in json.dumps(inv)


# --- corrupt / partial: flagged, never trusted ----------------------------

def test_manifest_hash_mismatch_is_corrupt_and_untrusted(tmp_path):
    old = make_snapshot(tmp_path / "a")
    new = make_snapshot(tmp_path / "b", name="20270102T000000Z")
    (new / "config.toml").write_text(f"# tampered {SECRET}\n")  # stale manifest
    report = diff_snapshots(old, new)
    assert report["trusted"] is False
    assert report["new"]["trusted"] is False
    assert any(p["code"] == "manifest_mismatch" and p["entry"] == "config.toml"
               for p in report["new"]["problems"])
    assert SECRET not in json.dumps(report)


def test_missing_manifest_never_trusted(tmp_path):
    snap = make_snapshot(tmp_path, manifest=False)
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    assert any(p["code"] == "manifest_missing" for p in inv["problems"])


@pytest.mark.parametrize("mutate,code", [
    (lambda s: (s / "config.toml").unlink(), "missing_member"),
    (lambda s: (s / "megacook.sqlite3").unlink(), "missing_member"),
    (lambda s: (s / "megacook.sqlite3").write_bytes(b""), "empty_database"),
    (lambda s: (s / "megacook.sqlite3").write_bytes(SECRET.encode() * 10),
     "database_corrupt"),
])
def test_partial_or_corrupt_members_flagged(tmp_path, mutate, code):
    snap = make_snapshot(tmp_path)
    mutate(snap)
    if (snap / "config.toml").exists() and (snap / "megacook.sqlite3").exists():
        write_manifest(snap)  # manifest agrees; member itself is bad
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    assert any(p["code"] == code for p in inv["problems"]), inv["problems"]
    assert SECRET not in json.dumps(inv)


def test_wrong_schema_db_flagged(tmp_path):
    snap = make_snapshot(tmp_path)
    (snap / "megacook.sqlite3").unlink()
    conn = sqlite3.connect(snap / "megacook.sqlite3")
    conn.execute("CREATE TABLE other (id INTEGER)")
    conn.commit()
    conn.close()
    write_manifest(snap)
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    assert any(p["code"] == "database_corrupt" for p in inv["problems"])


@pytest.mark.parametrize("manifest_text", [
    "not-a-hash  config.toml\n",
    f"{'0' * 64}  ../escape.toml\n",
    f"{'0' * 64}  config.toml\n{'1' * 64}  config.toml\n",
    f"{'0' * 64}  env\n",
    "",
    f"{'0' * 64} config.toml\n",  # single space: not sha256sum format
])
def test_malformed_manifest_flagged_never_echoed(tmp_path, manifest_text):
    snap = make_snapshot(tmp_path)
    (snap / "SHA256SUMS").write_text(manifest_text + SECRET + "\n")
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    assert any(p["code"].startswith("manifest_") for p in inv["problems"])
    assert SECRET not in json.dumps(inv)


def test_partial_hidden_snapshot_and_missing_root(tmp_path):
    partial = make_snapshot(tmp_path, name=".partial-20270101T000000Z-abc")
    inv = inventory_snapshot(partial)
    assert inv["trusted"] is False
    assert any(p["code"] == "partial_snapshot" for p in inv["problems"])
    missing = inventory_snapshot(tmp_path / "nope")
    assert missing["trusted"] is False
    assert missing["entries"] == []
    assert any(p["code"] == "missing_snapshot" for p in missing["problems"])


def test_symlink_root_and_symlink_member_not_followed(tmp_path):
    snap = make_snapshot(tmp_path / "a")
    outside = tmp_path / "outside-secret"
    outside.write_text(SECRET)
    (snap / "config.toml").unlink()
    (snap / "config.toml").symlink_to(outside)
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    entry = {e["name"]: e for e in inv["entries"]}["config.toml"]
    assert entry["sha256"] is None  # target never read/hashed
    assert SECRET not in json.dumps(inv)
    link = tmp_path / "link"
    link.symlink_to(snap, target_is_directory=True)
    assert inventory_snapshot(link)["trusted"] is False


def test_unexpected_entries_flagged_not_recursed(tmp_path):
    snap = make_snapshot(tmp_path)
    (snap / "env").write_text(SECRET)
    (snap / "subdir").mkdir()
    (snap / "subdir" / "nested").write_text(SECRET)
    os.mkfifo(snap / "pipe")
    (snap / ".megacook.sqlite3.abc.tmp").write_text(SECRET)
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    codes = {p["code"] for p in inv["problems"]}
    assert "unexpected_entry" in codes
    names = {e["name"] for e in inv["entries"]}
    assert "nested" not in names and "subdir/nested" not in names
    assert SECRET not in json.dumps(inv)


def test_unsafe_entry_name_not_echoed(tmp_path):
    snap = make_snapshot(tmp_path)
    (snap / f"evil\x1b[31m{SECRET}").write_text("x")
    inv = inventory_snapshot(snap)
    dumped = json.dumps(inv)
    assert SECRET not in dumped and "\x1b" not in dumped
    assert inv["trusted"] is False


def test_wal_sidecar_means_partial(tmp_path):
    snap = make_snapshot(tmp_path)
    (snap / "megacook.sqlite3-wal").write_bytes(b"\x00" * 32)
    inv = inventory_snapshot(snap)
    assert inv["trusted"] is False
    assert any(p["code"] == "unexpected_entry" for p in inv["problems"])


def test_oversize_entry_unknown_not_unchanged(tmp_path, monkeypatch):
    import megacook.snapshot_diff as sd
    old = make_snapshot(tmp_path / "a")
    new = make_snapshot(tmp_path / "b")
    for p in old.iterdir():
        (new / p.name).write_bytes(p.read_bytes())
    monkeypatch.setattr(sd, "MAX_FILE_BYTES", 10)
    report = diff_snapshots(old, new)
    assert report["trusted"] is False
    assert report["identical"] is False
    assert report["unknown"], "unhashable entries must not claim unchanged"
    assert all(e["name"] not in {u["name"] for u in report["unchanged"]}
               for e in report["unknown"])


# --- writes nothing / CLI ---------------------------------------------------

def test_writes_nothing(tmp_path):
    old = make_snapshot(tmp_path / "a")
    new = make_snapshot(tmp_path / "b", name="20270102T000000Z", rows=5)
    before = (tree_state(old), tree_state(new))
    diff_snapshots(old, new)
    assert (tree_state(old), tree_state(new)) == before
    assert not list(tmp_path.rglob("*-wal")) and not list(tmp_path.rglob("*-shm"))


def test_cli_json_exit_codes(tmp_path, capsys):
    old = make_snapshot(tmp_path / "a")
    same = make_snapshot(tmp_path / "b")
    for p in old.iterdir():
        (same / p.name).write_bytes(p.read_bytes())
    assert main([str(old), str(same), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["identical"] is True

    diff = make_snapshot(tmp_path / "c", name="20270102T000000Z", marker=False)
    (diff / "megacook.sqlite3").write_bytes((old / "megacook.sqlite3").read_bytes())
    (diff / "config.toml").write_bytes((old / "config.toml").read_bytes())
    write_manifest(diff)
    assert main([str(old), str(diff), "--json"]) == 1
    out = capsys.readouterr().out
    assert [e["name"] for e in json.loads(out)["removed"]] == ["quota.initialized"]

    (diff / "config.toml").write_text(SECRET)  # corrupt vs manifest
    assert main([str(old), str(diff), "--json"]) == 2
    out = capsys.readouterr().out
    assert json.loads(out)["trusted"] is False
    assert SECRET not in out

    assert main([str(old), str(tmp_path / "missing"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["trusted"] is False


def test_real_backup_snapshots_diff_trusted(cfg, store, tmp_path):
    """Compose with megacook.backup itself, not just lookalike fixtures."""
    from megacook.backup import backup
    from megacook.config import DEFAULT_TEMPLATE, validate
    config_path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    config_path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    assert store.consume("openrouter", "recursive/flint-v1.1:free")
    first = backup(validate(cfg), config_path, clock=store.clock)
    store.clock.advance(60)
    assert store.consume("openrouter", "recursive/flint-v1.1:free")
    second = backup(validate(cfg), config_path, clock=store.clock)
    before = (tree_state(first), tree_state(second))
    report = diff_snapshots(first, second)
    assert report["trusted"] is True, report["old"]["problems"] + \
        report["new"]["problems"]
    assert "megacook.sqlite3" in {e["name"] for e in report["changed"]}
    assert (tree_state(first), tree_state(second)) == before


def test_cli_text_no_contents(tmp_path, capsys):
    old = make_snapshot(tmp_path / "a", config=f"# {SECRET}\n")
    new = make_snapshot(tmp_path / "b", name="20270102T000000Z", marker=False)
    assert main([str(old), str(new)]) in (1, 2)
    out = capsys.readouterr().out
    assert SECRET not in out
    assert "quota.initialized" in out
