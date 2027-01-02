"""Restore drill: newest provably-good snapshot, checklist, zero side effects."""
import hashlib
import os
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

from megacook.backup import backup
from megacook.config import DEFAULT_TEMPLATE, validate
from megacook.restore_drill import STEPS, render_restore_drill, restore_drill

OR = "recursive/flint-v1.1:free"


def _setup(cfg, tmp_path):
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 14}
    path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    # Snapshot config must carry the same kill-switch path validation expects.
    text = text.replace('kill_switch_path = "/etc/megacook/kill-switch"',
                        f'kill_switch_path = "{cfg["security"]["kill_switch_path"]}"')
    path.write_text(text)
    return validate(cfg), path


def _snap(cfg, store, tmp_path, clock, advance=60):
    loaded, config_path = _setup(cfg, tmp_path)
    clock.advance(advance)
    return backup(loaded, config_path, clock=clock), loaded


def _age(path, seconds_ago):
    when = time.time() - seconds_ago
    os.utime(path, (when, when))


def _tree(root):
    out = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            out[str(path)] = ("link", os.readlink(path))
        elif path.is_file():
            out[str(path)] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
        elif path.is_dir():
            out[str(path)] = ("dir", None)
    return out


def _clone(snap, dest):
    shutil.copytree(snap, dest)
    return dest


def _remanifest(snap):
    lines = []
    for name in ("megacook.sqlite3", "config.toml"):
        digest = hashlib.sha256((snap / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def test_ready_picks_newest_good_and_mutates_nothing(cfg, store, tmp_path, clock):
    assert store.consume("openrouter", OR)
    older, loaded = _snap(cfg, store, tmp_path, clock)
    _age(older, 3600)
    assert store.consume("openrouter", OR)
    newer, loaded = _snap(cfg, store, tmp_path, clock)
    _age(newer, 60)
    before = _tree(tmp_path)
    report = restore_drill(loaded)
    assert report["verdict"] == "ready" and report["ready"] is True
    assert report["snapshot"]["name"] == newer.name
    assert report["older_unexamined"] == 1
    assert report["rejected"] == [] and report["blockers"] == []
    assert [s["name"] for s in report["steps"]] == list(STEPS)
    assert report["steps"][0]["status"] == "ok"
    assert all(s["status"] == "planned" for s in report["steps"][1:])
    assert report["executed"] is False and report["restored"] is False
    assert report["live"]["db_present"] is True
    assert _tree(tmp_path) == before  # no restore, no wal/shm, no deletes
    text = render_restore_drill(report)
    assert "READY" in text and newer.name in text and "rollback" in text


def test_corrupt_partial_and_symlink_newer_never_chosen(cfg, store, tmp_path, clock):
    good, loaded = _snap(cfg, store, tmp_path, clock)
    _age(good, 3600)
    root = Path(loaded["backup"]["dir"])
    corrupt = _clone(good, root / "29990101T000000Z")
    (corrupt / "megacook.sqlite3").write_bytes(b"not a database" * 64)
    _age(corrupt, 300)
    partial = _clone(good, root / ".partial-29990101T000100Z-xyz")
    _age(partial, 200)
    link = root / "29990101T000200Z"
    link.symlink_to(good, target_is_directory=True)
    fifo_snap = _clone(good, root / "29990101T000300Z")
    (fifo_snap / "config.toml").unlink()
    os.mkfifo(fifo_snap / "config.toml")
    _age(fifo_snap, 100)
    report = restore_drill(loaded)
    assert report["ready"] is True
    assert report["snapshot"]["name"] == good.name
    reasons = {r["name"]: r["reason"] for r in report["rejected"]}
    assert "integrity" in reasons[corrupt.name]
    assert "partial" in reasons[partial.name]
    assert "symlink" in reasons[link.name]
    assert "FIFO" in reasons[fifo_snap.name]


def test_only_bad_snapshots_blocked(cfg, store, tmp_path, clock):
    good, loaded = _snap(cfg, store, tmp_path, clock)
    (good / "config.toml").write_text("# tampered\n")
    report = restore_drill(loaded)
    assert report["verdict"] == "blocked" and report["snapshot"] is None
    assert all(s["status"] == "blocked" for s in report["steps"])
    assert "no provably good snapshot" in report["blockers"][0]


@pytest.mark.parametrize("kind", ["missing", "symlink", "fifo", "file", "empty"])
def test_backup_root_refused(cfg, tmp_path, kind):
    loaded, _ = _setup(cfg, tmp_path)
    root = Path(loaded["backup"]["dir"])
    if kind == "symlink":
        target = tmp_path / "elsewhere"
        target.mkdir()
        root.symlink_to(target, target_is_directory=True)
    elif kind == "fifo":
        os.mkfifo(root)
    elif kind == "file":
        root.write_text("x")
    elif kind == "empty":
        root.mkdir()
    report = restore_drill(loaded)
    assert report["verdict"] == "blocked" and report["snapshot"] is None
    assert report["blockers"]


@pytest.mark.parametrize("tamper", [
    "member-symlink", "sidecar", "extra-symlink", "manifest-extra",
    "manifest-duplicate", "manifest-traversal", "placeholder-config",
    "foreign-db", "writable-member",
])
def test_tampered_snapshot_rejected_even_with_matching_hashes(
        cfg, store, tmp_path, clock, tamper):
    snap, loaded = _snap(cfg, store, tmp_path, clock)
    if tamper == "member-symlink":
        target = tmp_path / "outside.toml"
        target.write_text((snap / "config.toml").read_text())
        (snap / "config.toml").unlink()
        (snap / "config.toml").symlink_to(target)
    elif tamper == "sidecar":
        (snap / "megacook.sqlite3-wal").write_bytes(b"wal")
    elif tamper == "extra-symlink":
        (snap / "planted").symlink_to("/etc/passwd")
    elif tamper == "manifest-extra":
        with open(snap / "SHA256SUMS", "a") as fh:
            fh.write(f"{'0' * 64}  env\n")
    elif tamper == "manifest-duplicate":
        lines = (snap / "SHA256SUMS").read_text()
        (snap / "SHA256SUMS").write_text(lines + lines.splitlines()[0] + "\n")
    elif tamper == "manifest-traversal":
        (snap / "SHA256SUMS").write_text(
            (snap / "SHA256SUMS").read_text().replace("config.toml", "../config.toml"))
    elif tamper == "placeholder-config":
        (snap / "config.toml").write_text(
            "# backup refused to follow a config symlink\n")
        _remanifest(snap)
    elif tamper == "foreign-db":
        (snap / "megacook.sqlite3").unlink()
        db = sqlite3.connect(snap / "megacook.sqlite3")
        db.execute("CREATE TABLE other (x INTEGER)")
        db.commit()
        db.close()
        os.chmod(snap / "megacook.sqlite3", 0o600)
        _remanifest(snap)
    elif tamper == "writable-member":
        os.chmod(snap / "megacook.sqlite3", 0o666)
    report = restore_drill(loaded)
    assert report["verdict"] == "blocked", report
    assert report["snapshot"] is None and report["rejected"]


def test_stale_and_future_snapshots_blocked(cfg, store, tmp_path, clock):
    snap, loaded = _snap(cfg, store, tmp_path, clock)
    _age(snap, 10 * 86400)
    stale = restore_drill(loaded, max_age_seconds=86400)
    assert stale["verdict"] == "blocked" and "old" in stale["blockers"][0]
    _age(snap, -86400)  # future-dated: recency cannot be trusted
    future = restore_drill(loaded)
    assert future["verdict"] == "blocked"
    assert "future-dated" in future["rejected"][0]["reason"]


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_unsafe_live_db_blocks_swap_but_not_verify(cfg, store, tmp_path, clock, kind):
    snap, loaded = _snap(cfg, store, tmp_path, clock)
    live = Path(cfg["server"]["state_dir"]) / "megacook.sqlite3"
    live.unlink()
    if kind == "symlink":
        live.symlink_to(snap / "megacook.sqlite3")
    else:
        os.mkfifo(live)
    report = restore_drill(loaded)
    assert report["verdict"] == "blocked"
    assert report["snapshot"]["name"] == snap.name
    assert report["steps"][0]["status"] == "ok"
    assert all(s["status"] == "blocked" for s in report["steps"][1:])


def test_no_live_db_still_ready_with_rollback_note(cfg, store, tmp_path, clock):
    snap, loaded = _snap(cfg, store, tmp_path, clock)
    (Path(cfg["server"]["state_dir"]) / "megacook.sqlite3").unlink()
    (Path(cfg["server"]["state_dir"]) / "quota.initialized").unlink()
    report = restore_drill(loaded)
    assert report["ready"] is True and report["live"]["db_present"] is False
    assert "no live database" in report["steps"][-1]["action"]


def test_kill_switch_state_reported_not_touched(cfg, store, tmp_path, clock):
    snap, loaded = _snap(cfg, store, tmp_path, clock)
    switch = Path(cfg["security"]["kill_switch_path"])
    assert restore_drill(loaded)["live"]["kill_switch_engaged"] is False
    switch.write_text("on\n")
    report = restore_drill(loaded)
    assert report["ready"] is True
    assert report["live"]["kill_switch_engaged"] is True
    assert switch.read_text() == "on\n"


@pytest.mark.parametrize("bad_cfg,bad_age", [
    ({}, None), ({"backup": {"dir": 3}}, None), ("not-a-dict", None),
    (None, float("nan")), (None, -1), (None, "soon"),
])
def test_malformed_inputs_fail_closed(cfg, store, tmp_path, clock, bad_cfg, bad_age):
    snap, loaded = _snap(cfg, store, tmp_path, clock)
    report = restore_drill(loaded if bad_cfg is None else bad_cfg,
                           max_age_seconds=bad_age)
    assert report["verdict"] == "blocked" and report["blockers"]
    assert [s["name"] for s in report["steps"]] == list(STEPS)
