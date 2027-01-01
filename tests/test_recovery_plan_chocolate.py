"""Read-only recovery readiness plan: backups + checkpoints + crashlog."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

from megacook.backup import TABLES
from megacook.recovery_plan import recovery_plan
from megacook.worker_checkpoint import CheckpointStore, checkpoint_key, current_owner

SECRET = "sk-do-not-echo-this"


def make_cfg(tmp_path):
    state = tmp_path / "state"
    backups = tmp_path / "backups"
    state.mkdir()
    backups.mkdir()
    cfg = {
        "server": {"state_dir": str(state)},
        "backup": {"dir": str(backups), "keep": 3},
        "opencode_workers": {"checkpoint_dir": ""},
    }
    return cfg, state, backups


def make_snapshot(backups: Path, name: str, *, manifest=True, tamper=False):
    snap = backups / name
    snap.mkdir()
    db = snap / "megacook.sqlite3"
    conn = sqlite3.connect(db)
    for table in TABLES:
        conn.execute(f"CREATE TABLE {table} (id INTEGER)")
    conn.commit()
    conn.close()
    (snap / "config.toml").write_text("# cfg\n")
    if manifest:
        lines = []
        for member in ("megacook.sqlite3", "config.toml"):
            digest = hashlib.sha256((snap / member).read_bytes()).hexdigest()
            lines.append(f"{digest}  {member}")
        (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    if tamper:
        with open(snap / "config.toml", "a") as fh:
            fh.write("# tampered after manifest\n")
    return snap


def tree_state(root: Path):
    out = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            out[rel] = ("link", os.readlink(path))
        elif path.is_dir():
            out[rel] = ("dir",)
        else:
            out[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def add_checkpoint(state, job_id, status, *, spec=True, owner=None, **extra):
    store = CheckpointStore(state / "opencode-checkpoints")
    if spec:
        store.save_job(job_id, {"id": job_id}, prompt=f"prompt {SECRET}")
    record = {
        "version": 1, "job_id": job_id, "status": status,
        "created_at": 100.0, "updated_at": 200.0, "steps": 3,
        "session_id": "sess-1", "owner": owner,
        "answer": SECRET, "error": SECRET,
    }
    record.update(extra)
    store.save(record, touch=False)
    return store


def test_ready_plan_wires_all_three_sources_and_writes_nothing(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    older = make_snapshot(backups, "20260101T000000Z")
    newer = make_snapshot(backups, "20260102T000000Z")
    os.utime(older, (1000, 1000))
    os.utime(newer, (2000, 2000))
    add_checkpoint(state, "job-a", "resumable")
    add_checkpoint(state, "job-done", "done")
    (state / "crash.log").write_text(json.dumps({
        "timestamp": "2026-01-02T01:00:00Z", "unit": "megacook.service",
        "result": "exit-code", "log_lines": [f"boom {SECRET}"],
    }) + "\n")

    before = tree_state(tmp_path)
    plan = recovery_plan(cfg)
    assert tree_state(tmp_path) == before  # read-only: no quarantine/temp/lock

    assert plan["verdict"] == "ready"
    assert plan["backups"]["good"] == 2
    assert plan["backups"]["corrupt"] == 0
    assert plan["backups"]["newest_good"] == "20260102T000000Z"
    assert plan["backups"]["manifest_verified"] is True
    expected = hashlib.sha256((newer / "megacook.sqlite3").read_bytes()).hexdigest()
    assert plan["backups"]["newest_db_sha256"] == expected
    assert plan["checkpoints"]["resumable"] == [
        {"job_id": "job-a", "steps": 3, "has_session": True}]
    assert plan["checkpoints"]["terminal"] == 1
    assert plan["crashlog"] == {
        "readable": True, "records": 1, "corrupt_lines": 0,
        "latest_timestamp": "2026-01-02T01:00:00Z"}
    steps = plan["steps"]
    verify_at = next(i for i, s in enumerate(steps) if "verify" in s)
    restore_at = next(i for i, s in enumerate(steps) if "restore" in s)
    resume_at = next(i for i, s in enumerate(steps) if "resume" in s)
    assert verify_at < restore_at < resume_at
    assert SECRET not in repr(plan)


def test_no_good_backup_is_blocked_and_creates_nothing(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    backups.rmdir()
    plan = recovery_plan(cfg)
    assert plan["verdict"] == "blocked"
    assert "no_good_backup" in plan["reasons"]
    assert plan["backups"]["newest_good"] is None
    assert not backups.exists()  # inventory must not create directories
    assert not (state / "opencode-checkpoints").exists()
    assert any("do not restore" in s for s in plan["steps"])


def test_corrupt_partial_and_tampered_items_degrade_but_older_good_wins(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    good = make_snapshot(backups, "20260101T000000Z")
    make_snapshot(backups, "20260103T000000Z", tamper=True)  # manifest mismatch
    (backups / ".partial-20260104T000000Z-x").mkdir()        # in-progress partial
    (backups / "20260105T000000Z").mkdir()                   # empty snapshot dir
    (backups / "stray.txt").write_text("junk")
    os.utime(good, (1000, 1000))

    plan = recovery_plan(cfg)
    assert plan["verdict"] == "degraded"
    assert plan["backups"]["good"] == 1
    assert plan["backups"]["newest_good"] == "20260101T000000Z"
    assert plan["backups"]["corrupt"] == 3
    assert plan["backups"]["partial"] == 1
    assert "corrupt_backups" in plan["reasons"]


def test_legacy_backup_without_manifest_is_degraded(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    make_snapshot(backups, "20260101T000000Z", manifest=False)
    plan = recovery_plan(cfg)
    assert plan["verdict"] == "degraded"
    assert plan["backups"]["manifest_verified"] is False
    assert "backup_without_manifest" in plan["reasons"]


def test_symlinked_backup_root_is_blocked_and_never_followed(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    real = tmp_path / "elsewhere"
    real.mkdir()
    make_snapshot(real, "20260101T000000Z")
    backups.rmdir()
    backups.symlink_to(real, target_is_directory=True)
    plan = recovery_plan(cfg)
    assert plan["verdict"] == "blocked"
    assert "backup_dir_unreadable" in plan["reasons"]
    assert plan["backups"]["good"] == 0


def test_corrupt_checkpoints_counted_not_quarantined_or_echoed(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    make_snapshot(backups, "20260101T000000Z")
    store = add_checkpoint(state, "job-ok", "resumable")
    root = state / "opencode-checkpoints"
    (root / "broken-0123456789.json").write_text("{not json " + SECRET)
    # Valid JSON, wrong filename for its job_id: corrupt, never resumable.
    (root / "other-0123456789.json").write_text(json.dumps(
        {"version": 1, "job_id": "job-x", "status": "resumable"}))
    # Duplicate keys / NaN must fail closed, not parse leniently.
    key = checkpoint_key("job-dup")
    (root / f"{key}.json").write_text(
        '{"version": 1, "version": 1, "job_id": "job-dup",'
        ' "status": "resumable", "updated_at": NaN}')
    (root / "huge-0123456789.json").write_text(" " * (2 * 1024 * 1024))

    before = tree_state(tmp_path)
    plan = recovery_plan(cfg)
    assert tree_state(tmp_path) == before  # no quarantine moves
    assert not (root / "quarantine").exists()
    assert plan["verdict"] == "degraded"
    assert plan["checkpoints"]["corrupt"] == 4
    assert [c["job_id"] for c in plan["checkpoints"]["resumable"]] == ["job-ok"]
    assert SECRET not in repr(plan)


def test_resumable_without_job_spec_is_not_resumable(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    make_snapshot(backups, "20260101T000000Z")
    add_checkpoint(state, "job-nospec", "resumable", spec=False)
    plan = recovery_plan(cfg)
    assert plan["verdict"] == "degraded"
    assert plan["checkpoints"]["resumable"] == []
    assert plan["checkpoints"]["missing_job_spec"] == 1


def test_live_and_orphaned_active_checkpoints_degrade(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    make_snapshot(backups, "20260101T000000Z")
    add_checkpoint(state, "job-live", "running", owner=current_owner("inst"))
    add_checkpoint(state, "job-dead", "claimed",
                   owner={"pid": 999999, "start": 1, "instance": "gone"})
    plan = recovery_plan(cfg)
    assert plan["verdict"] == "degraded"
    assert plan["checkpoints"]["active_live"] == 1
    assert plan["checkpoints"]["active_orphaned"] == 1
    assert "active_workers" in plan["reasons"]
    assert "stop" in plan["steps"][0]


def test_symlinked_checkpoint_and_crashlog_are_not_followed(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    make_snapshot(backups, "20260101T000000Z")
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(
        {"version": 1, "job_id": "job-link", "status": "resumable",
         "answer": SECRET}))
    root = state / "opencode-checkpoints"
    root.mkdir()
    (root / f"{checkpoint_key('job-link')}.json").symlink_to(outside)
    crash_target = tmp_path / "crash-target.log"
    crash_target.write_text(json.dumps(
        {"timestamp": "2026-01-02T01:00:00Z", "log_lines": [SECRET]}) + "\n")
    (state / "crash.log").symlink_to(crash_target)

    plan = recovery_plan(cfg)
    assert plan["verdict"] == "degraded"
    assert plan["checkpoints"]["corrupt"] == 1
    assert plan["checkpoints"]["resumable"] == []
    assert plan["crashlog"]["readable"] is False
    assert plan["crashlog"]["records"] == 0
    assert SECRET not in repr(plan)


def test_corrupt_crash_lines_counted_valid_ones_kept(tmp_path):
    cfg, state, backups = make_cfg(tmp_path)
    make_snapshot(backups, "20260101T000000Z")
    (state / "crash.log").write_text(
        json.dumps({"timestamp": "2026-01-01T00:00:00Z", "log_lines": []}) + "\n"
        + "garbage " + SECRET + "\n"
        + json.dumps({"timestamp": "not-a-time"}) + "\n"
        + json.dumps({"timestamp": "2026-01-03T00:00:00Z"}) + "\n")
    plan = recovery_plan(cfg)
    assert plan["verdict"] == "degraded"
    assert plan["crashlog"]["records"] == 2
    assert plan["crashlog"]["corrupt_lines"] == 2
    assert plan["crashlog"]["latest_timestamp"] == "2026-01-03T00:00:00Z"
    assert SECRET not in repr(plan)


def test_malformed_config_fails_closed_without_raising():
    for cfg in (None, {}, {"backup": {"dir": 42}}, {"server": {}},
                {"server": {"state_dir": "/nonexistent-x"},
                 "backup": {"dir": "  "}}):
        plan = recovery_plan(cfg)
        assert plan["verdict"] == "blocked"
        assert plan["backups"]["newest_good"] is None
        assert plan["steps"]
