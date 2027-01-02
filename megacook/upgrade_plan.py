"""Offline safe-upgrade plan: backup gate + provision units + doctor findings.

Distinct from doctor-fix (remediating findings) and recovery planning
(restoring after a crash): this composes the three existing inventories into
the sequence an operator follows to upgrade megacook without losing quota
state, and refuses to call that sequence ready unless it is actually safe:

* a *recent good* backup must already exist -- ``backup.list_backups`` only
  returns snapshots whose database passes integrity/table checks and whose
  SHA256SUMS manifest (when present) matches, so corrupt or tampered
  snapshots never count.  Age is taken from the snapshot stamp, and a
  touched mtime cannot make an old snapshot look fresh (the older of the
  two wins); a future-dated snapshot blocks (untrusted clock).
* doctor must have been run and report no failed checks and a proven £0
  mode.  Only check *names* and statuses are copied into the plan, never
  detail text, so nothing a finding quoted can leak through the plan.
* the core provision units (router, autoscaler) must be installed; missing
  optional units only warn.  Unit names come from ``provision.UNITS`` --
  nothing caller-supplied is echoed into a step.

The plan itself executes nothing and writes nothing: it returns plain data
(steps in stop -> backup -> upgrade -> verify order, plus a conditional
rollback tail naming the pre-upgrade snapshot) for an operator or a future
executor to follow.  A fresh backup is always planned after stopping the
units, even when the gate backup is recent, so the rollback target captures
the exact pre-upgrade state.
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from .backup import list_backups
from .provision import UNITS

CORE_UNITS = ("megacook-router.service", "megacook-autoscaler.service")
# Stop consumers before the router they talk to; timers first so nothing
# fires mid-upgrade.  Start is the exact reverse.
STOP_ORDER = (
    "megacook-backup.timer",
    "megacook-alert@.service",
    "megacook-selfbuild.service",
    "megacook-heartbeat.service",
    "megacook-backup.service",
    "megacook-autoscaler.service",
    "megacook-router.service",
)
DEFAULT_MAX_BACKUP_AGE_SECONDS = 24 * 3600
_CLOCK_SKEW_SECONDS = 300
_STAMP = re.compile(r"^(\d{8}T\d{6}Z)(?:-\d+)?$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")
_CHECK_NAME = re.compile(
    r"^(?:service|env|providers|gpu|zero_cost)(?:\.[A-Za-z0-9_@\-]{1,60})+$")


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _snapshot_epoch(path: Path):
    """Snapshot creation epoch, conservative against a touched mtime.

    The stamp in the name is written at publish time; mtime can be moved
    later by ``touch`` or a copy.  Take the older of the two so neither
    can freshen a stale snapshot.  Unparseable (legacy) names use mtime.
    """
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    match = _STAMP.match(path.name)
    if not match:
        return mtime
    try:
        stamp = datetime.strptime(
            match.group(1), "%Y%m%dT%H%M%SZ").replace(
            tzinfo=timezone.utc).timestamp()
    except ValueError:
        return mtime
    return min(stamp, mtime)


def _backup_gate(cfg, now, max_age):
    """(inventory dict, blocked reasons, warnings) from good snapshots only."""
    try:
        good = list_backups(cfg)
    except Exception:  # unreadable backup dir/config: fail closed, no detail
        good = []
    inventory = {"good_count": len(good), "newest": None,
                 "age_seconds": None, "max_age_seconds": max_age}
    if not good:
        return inventory, ["no_good_backup"], []
    newest = good[-1]
    epoch = _snapshot_epoch(newest)
    if epoch is None:
        return inventory, ["no_good_backup"], []
    age = now - epoch
    inventory["newest"] = newest.name
    inventory["age_seconds"] = int(age)
    if age < -_CLOCK_SKEW_SECONDS:
        return inventory, ["future_backup"], []
    if age > max_age:
        return inventory, ["stale_backup"], []
    warnings = []
    if age > 0.75 * max_age:
        warnings.append("newest good backup is near the staleness limit; "
                        "the planned fresh backup matters")
    return inventory, [], warnings


def _doctor_gate(report):
    """(summary dict, blocked reasons, warnings); names/statuses only."""
    if not isinstance(report, dict):
        return {"provided": False, "failed_checks": [], "warn_checks": []}, \
            ["doctor_missing"], []
    failed, warned = [], []
    checks = report.get("checks")
    if isinstance(checks, list):
        for check in checks:
            if not isinstance(check, dict):
                continue
            name = check.get("name")
            if not isinstance(name, str) or not _CHECK_NAME.match(name):
                continue  # never echo unvalidated caller text
            if check.get("status") == "fail":
                failed.append(name)
            elif check.get("status") == "warn":
                warned.append(name)
    zero_cost = report.get("zero_cost")
    zero_cost_ok = isinstance(zero_cost, dict) and zero_cost.get("ok") is True
    summary = {"provided": True, "failed_checks": sorted(set(failed)),
               "warn_checks": sorted(set(warned)),
               "zero_cost_ok": zero_cost_ok}
    blocked = []
    if failed or not zero_cost_ok or report.get("ok") is False:
        blocked.append("doctor_failures")
    warnings = [f"doctor warning: {name}" for name in summary["warn_checks"]]
    return summary, blocked, warnings


def _unit_inventory(units_dir):
    """(installed, missing, linked) against provision.UNITS, names only."""
    root = Path(units_dir).expanduser() if units_dir else \
        Path.home() / ".config" / "systemd" / "user"
    installed, missing, linked = [], [], []
    for unit in UNITS:
        path = root / unit
        if path.is_symlink():
            installed.append(unit)
            linked.append(unit)
        elif path.is_file():
            installed.append(unit)
        else:
            missing.append(unit)
    return installed, missing, linked


def _step(step_id, phase, title, detail, units=(), conditional=False):
    return {"id": step_id, "phase": phase, "title": title, "detail": detail,
            "units": list(units), "conditional": conditional}


def build_upgrade_plan(cfg, *, doctor_report=None, units_dir=None, now=None,
                       max_backup_age_seconds=DEFAULT_MAX_BACKUP_AGE_SECONDS,
                       target_version=None) -> dict:
    """Compose the offline upgrade plan.  Executes and writes nothing."""
    now = _finite_number(time.time() if now is None else now, "now")
    max_age = _finite_number(max_backup_age_seconds,
                             "max_backup_age_seconds")
    if max_age <= 0:
        raise ValueError("max_backup_age_seconds must be positive")
    if target_version is not None and (
            not isinstance(target_version, str)
            or not _VERSION.match(target_version)):
        raise ValueError("target_version is not a plain version string")

    backup_inv, blocked, warnings = _backup_gate(cfg, now, max_age)
    doctor_inv, doctor_blocked, doctor_warnings = _doctor_gate(doctor_report)
    blocked += doctor_blocked
    warnings += doctor_warnings

    installed, missing, linked = _unit_inventory(units_dir)
    missing_core = [u for u in missing if u in CORE_UNITS]
    if missing_core:
        blocked.append("missing_core_units")
    warnings += [f"optional unit not installed: {u}"
                 for u in missing if u not in CORE_UNITS]
    warnings += [f"unit is a symlink (linked unit): {u}" for u in linked]

    stop_units = [u for u in STOP_ORDER if u in installed]
    start_units = list(reversed(stop_units))
    snapshot = backup_inv["newest"] or "<fresh pre-upgrade snapshot>"
    target = target_version or "the new version"

    steps = [
        _step("preflight.doctor", "preflight", "Re-run doctor",
              "Confirm no failed checks and £0 mode proven before touching "
              "anything; abort on any failure."),
        _step("preflight.backup", "preflight", "Verify gate backup",
              f"Verify snapshot {snapshot} restores cleanly "
              "(backup verify); abort if it does not."),
        _step("stop.units", "stop", "Stop units",
              "Stop timers first, then consumers, router last; confirm "
              "each is inactive before continuing.", stop_units),
        _step("backup.fresh", "backup", "Take fresh backup",
              "Back up quota database and config now that writers are "
              "stopped, then verify the new snapshot; this is the "
              "rollback target."),
        _step("upgrade.install", "upgrade", f"Install {target}",
              "Install the new package and re-render provision units; "
              "keep the previous version available for rollback."),
        _step("start.units", "start", "Start units",
              "Start router first, then consumers, timers last.",
              start_units),
        _step("verify.doctor", "verify", "Verify with doctor",
              "Doctor must report no failures and £0 mode proven on the "
              "new version."),
        _step("verify.backup", "verify", "Verify post-upgrade backup",
              "Take and verify a backup on the new version before "
              "declaring the upgrade done."),
        _step("rollback.stop", "rollback", "Stop units (rollback)",
              "Only if verify fails: stop units again in stop order.",
              stop_units, conditional=True),
        _step("rollback.restore", "rollback", "Restore pre-upgrade state",
              "Only if verify fails: reinstall the previous version and "
              "restore the fresh pre-upgrade snapshot (owner restore).",
              conditional=True),
        _step("rollback.start", "rollback", "Start units (rollback)",
              "Only if verify fails: start units in start order and "
              "re-run doctor before reopening traffic.",
              start_units, conditional=True),
    ]

    return {
        "object": "megacook.upgrade_plan",
        "status": "blocked" if blocked else "ready",
        "blocked_reasons": blocked,
        "warnings": warnings,
        "target_version": target_version,
        "backup": backup_inv,
        "doctor": doctor_inv,
        "units": {"installed": installed, "missing": missing,
                  "missing_core": missing_core, "linked": linked},
        "steps": steps,
        "executes_nothing": True,
    }


def render(plan: dict) -> str:
    """Human-readable plan text; carries no doctor detail or paths."""
    lines = [f"megacook upgrade plan: {plan['status'].upper()}"]
    if plan.get("target_version"):
        lines.append(f"  target: {plan['target_version']}")
    backup = plan.get("backup") or {}
    if backup.get("newest"):
        lines.append(f"  newest good backup: {backup['newest']} "
                     f"(age {backup['age_seconds']}s, "
                     f"limit {int(backup['max_age_seconds'])}s, "
                     f"{backup['good_count']} good)")
    else:
        lines.append("  newest good backup: none")
    for reason in plan.get("blocked_reasons") or []:
        lines.append(f"  BLOCKED: {reason}")
    for warning in plan.get("warnings") or []:
        lines.append(f"  warn: {warning}")
    lines.append("  steps (plan only; nothing is executed):")
    for i, step in enumerate(plan.get("steps") or [], 1):
        mark = " [only if verify fails]" if step.get("conditional") else ""
        lines.append(f"    {i:2}. [{step['phase']}] {step['title']}{mark}")
        if step.get("units"):
            lines.append(f"        units: {', '.join(step['units'])}")
    return "\n".join(lines)
