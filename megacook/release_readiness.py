"""Release readiness: one go/no-go checklist before a release.

megacook already knows how to answer the pieces -- ``config.validate``,
``health.local_health``, ``doctor.run_doctor``, ``backup.list_backups``
and the kill switch -- but nothing composes them into the single
question an operator asks before shipping: *go or no-go, and if no-go,
what do I fix first?*  This module is that composition, and only that:

* It releases nothing, writes nothing, creates no directories and calls
  no provider.  ``collect_release_readiness`` runs the existing
  read-only probes; ``assess_release_readiness`` is a pure function of
  their reports, so the verdict logic is testable without a live rig.
* Blockers vs warnings: anything failed, missing, unknown or corrupt
  is a blocker (no-go).  Warnings (a doctor warning, a stale or
  undated backup) are listed with fix steps but do not block.
* Fail closed: an unverifiable input never reads as healthy.  A health
  or doctor report whose overall verdict disagrees with its parts is
  corrupt and blocks, rather than trusting the healthier half.
* No secret values: detail strings from the input reports are never
  copied into the verdict (they may carry paths or credential-shaped
  values).  Check names are echoed only when they match a strict
  identifier shape; everything else is reported as ``invalid``.
* The kill switch is never weakened or cleared here: engaged,
  unverifiable, or impossible to engage (its directory is missing, so
  nobody could stop a bad release) all block.
"""
from __future__ import annotations

import copy
import math
import re
import time
from pathlib import Path

from .backup import list_backups
from .config import validate
from .doctor import run_doctor
from .health import local_health
from .privacy import kill_switch_on

__all__ = [
    "assess_release_readiness",
    "collect_release_readiness",
    "render",
    "DEFAULT_MAX_BACKUP_AGE_SECONDS",
]

# A rollback point older than this is a warning, not a blocker: the
# release can still be undone, just to an older state than ideal.
DEFAULT_MAX_BACKUP_AGE_SECONDS = 7 * 24 * 3600.0
_MAX_THRESHOLD_SECONDS = 3660 * 24 * 3600.0
# Bounds so a corrupt/hostile report cannot make the verdict unbounded.
_MAX_DOCTOR_CHECKS = 512
_MAX_BACKUPS = 10000
_SAFE_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,79}\Z")
# Doctor check names are dotted ids under known namespaces
# (env.config, zero_cost.proof.gpu, service.<unit>, ...).  Echoing only
# those means a credential-shaped string planted as a check name is
# reported as doctor.invalid, never copied into the verdict.  A future
# doctor namespace blocks here until added -- fail closed, visibly.
_DOCTOR_NAMESPACES = ("env", "gpu", "providers", "service", "zero_cost")
_HEALTH_PARTS = ("quota", "router", "autoscaler")
_DOCTOR_STATUSES = ("ok", "info", "warn", "fail")
_KILL_STATES = ("off", "on", "unknown", "unavailable")


def _is_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _safe_name(value) -> str | None:
    if isinstance(value, str) and _SAFE_NAME.match(value):
        return value
    return None


def _doctor_name(value) -> str | None:
    name = _safe_name(value)
    if name is None or "." not in name:
        return None
    if name.split(".", 1)[0] not in _DOCTOR_NAMESPACES:
        return None
    return name


class _Checklist:
    """Accumulates checks/blockers/warnings in checklist order."""

    def __init__(self):
        self.checks = []
        self.blockers = []
        self.warnings = []

    def check(self, name, status, detail):
        self.checks.append({"name": name, "status": status, "detail": detail})

    def block(self, name, detail, fix):
        self.blockers.append({"name": name, "detail": detail, "fix": fix})

    def warn(self, name, detail, fix):
        self.warnings.append({"name": name, "detail": detail, "fix": fix})


def _assess_config(out, config_valid):
    if config_valid is True:
        out.check("config.validate", "pass", "config validates")
    elif config_valid is False:
        out.check("config.validate", "block", "config does not validate")
        out.block("config.validate", "config does not validate",
                  "fix the config so it validates, then re-run readiness")
    else:
        out.check("config.validate", "unknown", "config validity unknown")
        out.block("config.validate", "config validity unknown",
                  "fix the config so it validates, then re-run readiness")


def _assess_kill_switch(out, kill_switch):
    state = kill_switch if kill_switch in _KILL_STATES else "unknown"
    if state == "off":
        out.check("kill_switch", "pass",
                  "kill switch is off and can be engaged")
    elif state == "on":
        out.check("kill_switch", "block", "kill switch is engaged")
        out.block("kill_switch", "kill switch is engaged",
                  "resolve why the kill switch is engaged; do not release "
                  "until whoever engaged it clears it")
    elif state == "unavailable":
        out.check("kill_switch", "block",
                  "kill switch cannot be engaged (directory missing)")
        out.block("kill_switch",
                  "kill switch cannot be engaged (directory missing)",
                  "create the kill-switch directory so the kill switch "
                  "can be engaged to stop a bad release")
    else:
        out.check("kill_switch", "unknown", "kill switch state unknown")
        out.block("kill_switch", "kill switch state unknown",
                  "verify the kill switch state by hand; an unverifiable "
                  "kill switch blocks the release")


def _assess_health(out, health):
    if not isinstance(health, dict):
        out.check("health.report", "unknown", "health report unavailable")
        out.block("health.report", "health report unavailable",
                  "restore the health probe; unverifiable health blocks "
                  "the release")
        return
    part_ok = {}
    for part in _HEALTH_PARTS:
        entry = health.get(part)
        ok = entry.get("ok") if isinstance(entry, dict) else None
        if ok is True:
            out.check(f"health.{part}", "pass", f"{part} healthy")
            part_ok[part] = True
        elif ok is False:
            out.check(f"health.{part}", "block", f"{part} not healthy")
            out.block(f"health.{part}", f"{part} not healthy",
                      f"restore {part} health (see megacook health), "
                      "then re-run readiness")
            part_ok[part] = False
        else:
            out.check(f"health.{part}", "unknown", f"{part} health unknown")
            out.block(f"health.{part}", f"{part} health unknown",
                      f"restore the {part} health probe; unverifiable "
                      "health blocks the release")
            part_ok[part] = None
    overall = health.get("ok")
    if not isinstance(overall, bool) or (
            all(v is not None for v in part_ok.values())
            and overall is not all(part_ok.values())):
        out.check("health.report", "block",
                  "health report is inconsistent with its parts")
        out.block("health.report",
                  "health report is inconsistent with its parts",
                  "treat the health report as corrupt; fix the probe "
                  "before trusting any part of it")


def _assess_doctor(out, doctor):
    rows = doctor.get("checks") if isinstance(doctor, dict) else None
    overall = doctor.get("ok") if isinstance(doctor, dict) else None
    if not isinstance(rows, list) or not rows \
            or not isinstance(overall, bool) \
            or len(rows) > _MAX_DOCTOR_CHECKS:
        out.check("doctor", "unknown", "doctor report unavailable or corrupt")
        out.block("doctor", "doctor report unavailable or corrupt",
                  "run megacook doctor and fix what it reports; an "
                  "unverifiable doctor report blocks the release")
        return
    blocked = warned = False
    fails = 0
    for row in rows:
        name = _doctor_name(row.get("name")) if isinstance(row, dict) else None
        status = row.get("status") if isinstance(row, dict) else None
        if name is None or status not in _DOCTOR_STATUSES:
            blocked = True
            label = f"doctor.{name}" if name else "doctor.invalid"
            out.block(label, "doctor check is corrupt or unidentifiable",
                      "run megacook doctor and fix what it reports; a "
                      "corrupt doctor check blocks the release")
            if status == "fail":
                fails += 1
            continue
        if status == "fail":
            blocked = True
            fails += 1
            out.block(f"doctor.{name}", "doctor check failed",
                      f"fix doctor check {name} (run megacook doctor), "
                      "then re-run readiness")
        elif status == "warn":
            warned = True
            out.warn(f"doctor.{name}", "doctor check warning",
                     f"consider fixing doctor check {name} "
                     "(run megacook doctor)")
    if overall is not (fails == 0):
        blocked = True
        out.block("doctor", "doctor verdict is inconsistent with its checks",
                  "treat the doctor report as corrupt; fix the probe "
                  "before trusting any part of it")
    status = "block" if blocked else "warn" if warned else "pass"
    detail = {"pass": "doctor reports no failures",
              "warn": "doctor reports warnings only",
              "block": "doctor reports failures"}[status]
    out.check("doctor", status, detail)


def _backup_age(entry):
    """Age in seconds, None for present-but-undated, or 'corrupt'."""
    if isinstance(entry, dict):
        if "age_seconds" not in entry:
            return None
        entry = entry["age_seconds"]
        if entry is None:
            return None
    if isinstance(entry, (str, Path)):
        return None if str(entry).strip() else "corrupt"
    if _is_number(entry) and entry >= 0:
        return float(entry)
    return "corrupt"


def _assess_backups(out, backups, max_age):
    fix = ("take a backup first (megacook backup), so the release can "
           "be rolled back")
    if not _is_number(max_age) or not 0 < max_age <= _MAX_THRESHOLD_SECONDS:
        out.check("backup.inventory", "unknown",
                  "backup freshness threshold is invalid")
        out.block("backup.inventory",
                  "backup freshness threshold is invalid", fix)
        return
    if not isinstance(backups, (list, tuple)) or len(backups) > _MAX_BACKUPS:
        out.check("backup.inventory", "unknown",
                  "backup inventory unavailable or corrupt")
        out.block("backup.inventory",
                  "backup inventory unavailable or corrupt", fix)
        return
    if not backups:
        out.check("backup.inventory", "block", "no backups available")
        out.block("backup.inventory", "no backups available", fix)
        return
    ages = [_backup_age(entry) for entry in backups]
    if "corrupt" in ages:
        out.check("backup.inventory", "block",
                  "backup inventory contains a corrupt entry")
        out.block("backup.inventory",
                  "backup inventory contains a corrupt entry",
                  "verify the backup inventory by hand; a corrupt "
                  "rollback point blocks the release")
        return
    known = [age for age in ages if age is not None]
    if not known:
        out.check("backup.inventory", "warn",
                  "backup present but its age is unknown")
        out.warn("backup.inventory", "backup present but its age is unknown",
                 "take a fresh backup (megacook backup) so the rollback "
                 "point is dated")
    elif min(known) > max_age:
        out.check("backup.inventory", "warn", "newest backup is stale")
        out.warn("backup.inventory", "newest backup is stale",
                 "take a fresh backup (megacook backup) before releasing")
    else:
        out.check("backup.inventory", "pass",
                  "a recent backup is available to roll back to")


def assess_release_readiness(*, config_valid, kill_switch, health, doctor,
                             backups,
                             max_backup_age_seconds=DEFAULT_MAX_BACKUP_AGE_SECONDS):
    """Pure go/no-go verdict over already-collected probe reports.

    ``config_valid`` is True/False/None(unknown); ``kill_switch`` is
    "off"/"on"/"unknown"/"unavailable"; ``health`` and ``doctor`` are
    the dicts from ``health.local_health`` / ``doctor.run_doctor``;
    ``backups`` is an inventory of snapshots (dicts with optional
    ``age_seconds``, bare ages, or paths/names of unknown age).
    Anything else is treated as unknown/corrupt and blocks.  Never
    raises on malformed input, and never copies input detail strings
    into the verdict.
    """
    out = _Checklist()
    _assess_config(out, config_valid)
    _assess_kill_switch(out, kill_switch)
    _assess_health(out, health)
    _assess_doctor(out, doctor)
    _assess_backups(out, backups, max_backup_age_seconds)
    fix_steps = []
    for row in out.blockers + out.warnings:
        if row["fix"] not in fix_steps:
            fix_steps.append(row["fix"])
    ok = not out.blockers
    return {
        "object": "megacook.release_readiness",
        "verdict": "go" if ok else "no_go",
        "ok": ok,
        "checks": out.checks,
        "blockers": out.blockers,
        "warnings": out.warnings,
        "fix_steps": fix_steps,
        "counts": {
            "checks": len(out.checks),
            "blockers": len(out.blockers),
            "warnings": len(out.warnings),
        },
    }


def _kill_switch_state(cfg, kill_switch_fn):
    security = cfg.get("security") if isinstance(cfg, dict) else None
    path = security.get("kill_switch_path") if isinstance(security, dict) \
        else None
    if not isinstance(path, str) or not path.strip():
        return "unavailable"
    try:
        parent = Path(path).expanduser().parent
        if not parent.is_dir():
            return "unavailable"
    except (OSError, RuntimeError, ValueError):
        return "unknown"
    try:
        engaged = kill_switch_fn(cfg)
    except Exception:
        return "unknown"
    if engaged is True:
        return "on"
    if engaged is False:
        return "off"
    return "unknown"


def _backup_inventory(cfg, backup_fn, now):
    try:
        snaps = backup_fn(cfg)
    except Exception:
        return None
    if isinstance(snaps, (str, bytes, dict)) or snaps is None:
        return None
    try:
        snaps = list(snaps)
    except TypeError:
        return None
    if len(snaps) > _MAX_BACKUPS:
        return None
    inventory = []
    for snap in snaps:
        if isinstance(snap, (str, Path)):
            try:
                age = now - Path(snap).stat().st_mtime
            except (OSError, ValueError):
                inventory.append(None)  # corrupt entry: blocks
            else:
                inventory.append({"age_seconds": age})
        else:
            inventory.append(snap)
    return inventory


def collect_release_readiness(cfg, *, store=None, now=None, health_fn=None,
                              doctor_fn=None, backup_fn=None,
                              validate_fn=None, kill_switch_fn=None,
                              max_backup_age_seconds=DEFAULT_MAX_BACKUP_AGE_SECONDS):
    """Run the existing read-only probes and assess the verdict.

    Every probe is injectable for tests; defaults compose
    ``config.validate``, ``health.local_health`` (pass ``store`` if the
    caller already holds one -- without it the autoscaler is
    unverifiable and blocks, by design), ``doctor.run_doctor``,
    ``backup.list_backups`` and ``privacy.kill_switch_on``.  A probe
    that raises becomes an unknown blocker, never a crash.  Nothing is
    written, created or released, and ``cfg`` is not mutated.
    """
    if now is None:
        now = time.time()
    now_ok = _is_number(now)
    try:
        probe_cfg = copy.deepcopy(cfg)
    except Exception:
        probe_cfg = cfg
    try:
        validated = (validate_fn or validate)(copy.deepcopy(probe_cfg))
    except Exception:
        config_valid = False
    else:
        config_valid = isinstance(validated, dict)
        if config_valid:
            probe_cfg = validated
    try:
        health = (health_fn or local_health)(
            probe_cfg, store=store, now=now if now_ok else None)
    except Exception:
        health = None
    try:
        doctor = (doctor_fn or run_doctor)()
    except Exception:
        doctor = None
    backups = _backup_inventory(probe_cfg, backup_fn or list_backups,
                                float(now) if now_ok else 0.0)
    if not now_ok:
        backups = None
    return assess_release_readiness(
        config_valid=config_valid,
        kill_switch=_kill_switch_state(probe_cfg,
                                       kill_switch_fn or kill_switch_on),
        health=health,
        doctor=doctor,
        backups=backups,
        max_backup_age_seconds=max_backup_age_seconds,
    )


def render(report) -> str:
    """Human-readable verdict.  A malformed or self-contradictory
    report renders as NO-GO, never as GO."""
    def corrupt():
        return "megacook release readiness: NO-GO (report unavailable or corrupt)"

    if not isinstance(report, dict):
        return corrupt()
    verdict = report.get("verdict")
    blockers = report.get("blockers")
    warnings = report.get("warnings")
    fix_steps = report.get("fix_steps")
    if verdict not in ("go", "no_go") \
            or not isinstance(blockers, list) \
            or not isinstance(warnings, list) \
            or not isinstance(fix_steps, list) \
            or report.get("ok") is not (verdict == "go") \
            or (verdict == "go" and blockers) \
            or (verdict == "no_go" and not blockers):
        return corrupt()

    def names(rows):
        out = []
        for row in rows:
            name = _safe_name(row.get("name")) if isinstance(row, dict) \
                else None
            out.append(name or "invalid")
        return out

    lines = [f"megacook release readiness: "
             f"{'GO' if verdict == 'go' else 'NO-GO'}"]
    for label, rows in (("blocker", blockers), ("warning", warnings)):
        for name in names(rows):
            lines.append(f"  {label}: {name}")
    steps = [s for s in fix_steps if isinstance(s, str) and s.strip()]
    if steps:
        lines.append("  fix first:")
        for i, step in enumerate(steps, 1):
            clean = "".join(c for c in step if c.isprintable())[:200]
            lines.append(f"    {i}. {clean}")
    return "\n".join(lines)
