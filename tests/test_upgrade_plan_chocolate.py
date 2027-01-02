"""Offline safe-upgrade plan: backup gate + provision units + doctor findings.

The plan executes nothing; it is blocked unless a recent good backup exists
and doctor reports no failures, and its steps run stop -> backup -> upgrade
-> verify with a conditional rollback tail.
"""
import hashlib
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timezone

import pytest

from megacook.backup import TABLES
from megacook.provision import UNITS
from megacook.upgrade_plan import build_upgrade_plan, render

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp()
SECRET = "sk-live-do-not-leak-1234567890"


def stamp(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_snapshot(root, epoch, *, corrupt=False, manifest=True):
    snap = root / stamp(epoch)
    if snap.exists():
        return snap
    snap.mkdir(parents=True)
    db = snap / "megacook.sqlite3"
    if corrupt:
        db.write_bytes(b"not a sqlite database at all" * 8)
    else:
        conn = sqlite3.connect(db)
        for table in TABLES:
            conn.execute(f"CREATE TABLE {table} (id INTEGER)")
        conn.commit()
        conn.close()
    (snap / "config.toml").write_text("[server]\n")
    if manifest:
        lines = []
        for name in ("megacook.sqlite3", "config.toml"):
            digest = hashlib.sha256((snap / name).read_bytes()).hexdigest()
            lines.append(f"{digest}  {name}")
        (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    os.utime(snap, (epoch, epoch))
    return snap


def make_units(tmp_path, names=UNITS):
    units = tmp_path / "units"
    units.mkdir(exist_ok=True)
    for name in names:
        (units / name).write_text("[Unit]\n")
    return units


def doctor(*checks, zero_cost_ok=True):
    return {
        "ok": all(c[1] != "fail" for c in checks),
        "checks": [{"name": n, "status": s, "detail": d} for n, s, d in checks],
        "zero_cost": {"ok": zero_cost_ok},
        "services": [],
    }


GOOD_DOCTOR = doctor(("env.config", "ok", "fine"), ("zero_cost.mode", "ok", "READY"))


def plan(tmp_path, *, backup_age=3600, doctor_report=GOOD_DOCTOR, units=UNITS, **kw):
    root = tmp_path / "backups"
    root.mkdir(exist_ok=True)
    if backup_age is not None:
        make_snapshot(root, NOW - backup_age)
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    kw.setdefault("now", NOW)
    return build_upgrade_plan(cfg, doctor_report=doctor_report,
                              units_dir=make_units(tmp_path, units), **kw)


def phases(p):
    return [s["phase"] for s in p["steps"]]


def test_ready_plan_orders_stop_backup_upgrade_verify_rollback(tmp_path):
    p = plan(tmp_path, target_version="1.2.3")
    assert p["status"] == "ready"
    assert p["blocked_reasons"] == []
    order = phases(p)
    assert order.index("stop") < order.index("backup") < order.index("upgrade")
    assert order.index("upgrade") < order.index("verify") < order.index("rollback")
    # Fresh backup is planned even though a recent one already exists.
    assert any(s["id"] == "backup.fresh" for s in p["steps"])
    rollback = [s for s in p["steps"] if s["phase"] == "rollback"]
    assert rollback and all(s["conditional"] for s in rollback)
    assert p["backup"]["newest"] == stamp(NOW - 3600)
    assert p["backup"]["age_seconds"] == 3600
    json.dumps(p)  # plain data only


def test_stop_order_stops_consumers_before_router(tmp_path):
    p = plan(tmp_path)
    stop = next(s for s in p["steps"] if s["id"] == "stop.units")
    assert stop["units"].index("megacook-backup.timer") < \
        stop["units"].index("megacook-autoscaler.service")
    assert stop["units"][-1] == "megacook-router.service"
    start = next(s for s in p["steps"] if s["id"] == "start.units")
    assert start["units"][0] == "megacook-router.service"


def test_no_backup_blocks(tmp_path):
    p = plan(tmp_path, backup_age=None)
    assert p["status"] == "blocked"
    assert "no_good_backup" in p["blocked_reasons"]


def test_stale_backup_blocks(tmp_path):
    p = plan(tmp_path, backup_age=90_000)
    assert p["status"] == "blocked"
    assert "stale_backup" in p["blocked_reasons"]


def test_corrupt_only_backup_blocks(tmp_path):
    root = tmp_path / "backups"
    root.mkdir()
    make_snapshot(root, NOW - 60, corrupt=True)
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    p = build_upgrade_plan(cfg, doctor_report=GOOD_DOCTOR,
                           units_dir=make_units(tmp_path), now=NOW)
    assert p["status"] == "blocked"
    assert "no_good_backup" in p["blocked_reasons"]


def test_tampered_manifest_backup_is_not_good(tmp_path):
    root = tmp_path / "backups"
    root.mkdir()
    snap = make_snapshot(root, NOW - 60)
    (snap / "config.toml").write_text("[server]\n# tampered after manifest\n")
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    p = build_upgrade_plan(cfg, doctor_report=GOOD_DOCTOR,
                           units_dir=make_units(tmp_path), now=NOW)
    assert p["status"] == "blocked"


def test_corrupt_newest_falls_back_to_recent_good(tmp_path):
    root = tmp_path / "backups"
    root.mkdir()
    make_snapshot(root, NOW - 3600)
    make_snapshot(root, NOW - 60, corrupt=True)
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    p = build_upgrade_plan(cfg, doctor_report=GOOD_DOCTOR,
                           units_dir=make_units(tmp_path), now=NOW)
    assert p["status"] == "ready"
    assert p["backup"]["newest"] == stamp(NOW - 3600)
    assert p["backup"]["good_count"] == 1


def test_future_backup_blocks(tmp_path):
    p = plan(tmp_path, backup_age=-3600)
    assert p["status"] == "blocked"
    assert "future_backup" in p["blocked_reasons"]


def test_touched_mtime_cannot_freshen_old_stamp(tmp_path):
    root = tmp_path / "backups"
    root.mkdir()
    snap = make_snapshot(root, NOW - 90_000)
    os.utime(snap, (NOW, NOW))  # touch: mtime lies, stamp does not
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    p = build_upgrade_plan(cfg, doctor_report=GOOD_DOCTOR,
                           units_dir=make_units(tmp_path), now=NOW)
    assert p["status"] == "blocked"
    assert "stale_backup" in p["blocked_reasons"]


def test_doctor_failure_blocks_and_missing_doctor_blocks(tmp_path):
    bad = doctor(("env.config", "fail", "broken"), ("zero_cost.mode", "ok", ""))
    p = plan(tmp_path, doctor_report=bad)
    assert p["status"] == "blocked"
    assert "doctor_failures" in p["blocked_reasons"]
    assert p["doctor"]["failed_checks"] == ["env.config"]

    root = tmp_path / "backups"
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    p2 = build_upgrade_plan(cfg, doctor_report=None,
                            units_dir=tmp_path / "units", now=NOW)
    assert p2["status"] == "blocked"
    assert "doctor_missing" in p2["blocked_reasons"]


def test_zero_cost_failure_blocks(tmp_path):
    p = plan(tmp_path, doctor_report=doctor(("env.config", "ok", ""),
                                            zero_cost_ok=False))
    assert p["status"] == "blocked"
    assert "doctor_failures" in p["blocked_reasons"]


def test_missing_core_unit_blocks_optional_only_warns(tmp_path):
    core_missing = [u for u in UNITS if u != "megacook-router.service"]
    p = plan(tmp_path, units=core_missing)
    assert p["status"] == "blocked"
    assert "missing_core_units" in p["blocked_reasons"]

    optional_missing = [u for u in UNITS if u != "megacook-heartbeat.service"]
    root = tmp_path / "backups"
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    units2 = tmp_path / "units2"
    units2.mkdir()
    for name in optional_missing:
        (units2 / name).write_text("[Unit]\n")
    p2 = build_upgrade_plan(cfg, doctor_report=GOOD_DOCTOR,
                            units_dir=units2, now=NOW)
    assert p2["status"] == "ready"
    assert any("heartbeat" in w for w in p2["warnings"])


def test_doctor_detail_secret_never_leaks(tmp_path):
    report = doctor(("env.config", "fail", f"key {SECRET} rejected"),
                    ("gpu.nvidia", "warn", SECRET))
    p = plan(tmp_path, doctor_report=report)
    assert SECRET not in json.dumps(p)
    assert SECRET not in render(p)


def test_invalid_inputs_raise(tmp_path):
    with pytest.raises(ValueError):
        plan(tmp_path, target_version="1.0; rm -rf /")
    with pytest.raises(ValueError):
        plan(tmp_path, max_backup_age_seconds=0)
    with pytest.raises(ValueError):
        plan(tmp_path, max_backup_age_seconds=float("nan"))
    with pytest.raises(ValueError):
        plan(tmp_path, now=float("inf"))


def test_plan_executes_and_writes_nothing(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("plan must execute nothing")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(os, "system", boom)
    p = plan(tmp_path)
    assert p["status"] == "ready"
    assert p["executes_nothing"] is True
    before = sorted(str(x) for x in tmp_path.rglob("*"))
    render(p)
    assert sorted(str(x) for x in tmp_path.rglob("*")) == before


def test_render_shows_blocked_and_steps(tmp_path):
    text = render(plan(tmp_path, backup_age=None))
    assert "BLOCKED" in text
    assert "no_good_backup" in text
    text = render(plan(tmp_path))
    assert "READY" in text
    for phase in ("stop", "backup", "upgrade", "verify", "rollback"):
        assert phase in text


def test_boundary_age_and_stop_order_covers_all_units(tmp_path):
    from megacook.upgrade_plan import STOP_ORDER
    assert set(STOP_ORDER) == set(UNITS)
    assert plan(tmp_path, backup_age=86_400)["status"] == "ready"
    root = tmp_path / "backups"
    cfg = {"backup": {"dir": str(root), "keep": 3}}
    p = build_upgrade_plan(cfg, doctor_report=GOOD_DOCTOR,
                           units_dir=tmp_path / "units", now=NOW + 1)
    assert p["status"] == "blocked"  # one second past the limit


def test_hostile_doctor_check_name_not_echoed(tmp_path):
    report = doctor((SECRET, "fail", "x"), ("env.config", "ok", ""))
    report["ok"] = False
    p = plan(tmp_path, doctor_report=report)
    assert p["status"] == "blocked"  # ok=False still blocks
    assert SECRET not in json.dumps(p)
