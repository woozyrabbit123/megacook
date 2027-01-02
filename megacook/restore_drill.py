"""Offline backup restore drill: prove a restore *would* work, restore nothing.

``backup.verify`` proves a snapshot by restoring it into a temp directory.
That is the right proof, but it writes and deletes files, and it says nothing
about the live target, the swap, or how to roll back.  This module is the
read-only complement an operator (or an agent that must never restore) can run
any time:

* scan the backup directory newest-first and pick the newest snapshot that is
  *provably* good -- strict SHA256SUMS manifest, streamed hashes, a read-only
  immutable SQLite integrity/table check, and a snapshot config that parses
  and passes :func:`megacook.config.validate`;
* corrupt, partial (hidden), future-dated, symlinked, FIFO, sidecar-carrying
  or otherwise non-regular snapshots are rejected with a reason and are never
  chosen, however new they look;
* assess the live state directory read-only (a symlinked/FIFO live database
  blocks the drill) and emit the drill checklist --
  verify / stage / swap / verify / rollback -- as a plan.

Nothing here restores, deletes, writes, executes a subprocess, or touches the
kill switch / spend wall / sendguard / leases / yes-gate.  The live restore
itself stays owner-only root work (``backup.assert_owner_restore``); the
checklist says so instead of doing it.  Doctor/provision are deliberately not
called: both probe/execute external tools, which a no-execute drill must not.
Every failure fails closed to a ``blocked`` verdict rather than raising.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import stat
import time
import tomllib
from pathlib import Path

from .backup import TABLES, backup_dir
from .config import state_dir, validate
from .store import MARKER

__all__ = ["restore_drill", "render_restore_drill", "STEPS"]

STEPS = ("verify-snapshot", "stage", "swap", "verify-restored", "rollback")
_MEMBERS = ("megacook.sqlite3", "config.toml", "SHA256SUMS")
_ALLOWED = frozenset(_MEMBERS) | {MARKER}
_SIDECARS = ("megacook.sqlite3-wal", "megacook.sqlite3-shm",
             "megacook.sqlite3-journal")
_STAMP = re.compile(r"^(\d{8}T\d{6}Z)(?:-(\d+))?$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MAX_ENTRIES = 1000
_MAX_MANIFEST = 64 * 1024
_MAX_CONFIG = 1024 * 1024
_FUTURE_SKEW = 300.0


def _kind(mode: int) -> str:
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISFIFO(mode):
        return "FIFO"
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISREG(mode):
        return "regular file"
    return "non-regular file"


def _read_regular(path: Path, limit: int | None):
    """(bytes|None, sha256, size) via O_NOFOLLOW; raises OSError/ValueError.

    The file is re-stat'ed after reading: a member that changed under the
    drill (a backup still being written, a tamper) is rejected, not trusted
    on a hash of bytes that may no longer be there.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path.name} is a {_kind(before.st_mode)}, not a regular file")
        if limit is not None and before.st_size > limit:
            raise ValueError(f"{path.name} is implausibly large ({before.st_size} bytes)")
        digest = hashlib.sha256()
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if limit is not None and total > limit:
                raise ValueError(f"{path.name} grew past {limit} bytes while reading")
            digest.update(chunk)
            if limit is not None:
                chunks.append(chunk)
        after = os.fstat(fd)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns) or total != before.st_size:
            raise ValueError(f"{path.name} changed while being read")
        return (b"".join(chunks) if limit is not None else None,
                digest.hexdigest(), total, before)
    finally:
        os.close(fd)


def _owner_ok(owner: int, env) -> bool:
    euid = os.geteuid()
    if owner == euid:
        return True
    if euid == 0:  # sudo drill over the invoking user's backups, as restore allows
        raw = str(env.get("SUDO_UID", "")) if isinstance(env, dict) else ""
        return raw.isascii() and raw.isdigit() and owner == int(raw)
    return False


def _check_snapshot(path: Path, now: float, env) -> dict:
    """Provably-good check for one candidate.  Returns info or raises ValueError."""
    info = os.lstat(path)
    if path.name.startswith("."):
        raise ValueError("hidden partial snapshot (in-progress or crash leftover)")
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"snapshot is a {_kind(info.st_mode)}, not a directory")
    if info.st_mode & 0o022:
        raise ValueError("snapshot directory is group/other-writable")
    if not _owner_ok(info.st_uid, env):
        raise ValueError("snapshot is not owned by the running user")
    if info.st_mtime > now + _FUTURE_SKEW:
        raise ValueError("snapshot is future-dated; refusing to trust its recency")
    warnings = []
    if not _STAMP.match(path.name):
        warnings.append("snapshot name is not a backup timestamp stamp")
    entries = {}
    with os.scandir(path) as scan:
        for entry in scan:
            entries[entry.name] = entry
            if len(entries) > 100:
                raise ValueError("snapshot contains implausibly many entries")
    for sidecar in _SIDECARS:
        if sidecar in entries:
            raise ValueError(f"snapshot carries a live SQLite sidecar ({sidecar}); "
                             "it was not cleanly checkpointed")
    for name, entry in entries.items():
        mode = entry.stat(follow_symlinks=False).st_mode
        if name not in _ALLOWED:
            if not stat.S_ISREG(mode):
                raise ValueError(f"snapshot contains a {_kind(mode)} entry ({name})")
            warnings.append(f"snapshot contains an unrecognised file ({name})")
    for name in _MEMBERS:
        if name not in entries:
            raise ValueError(f"snapshot is missing {name} (partial backup)")
        mode = entries[name].stat(follow_symlinks=False).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"{name} is a {_kind(mode)}, not a regular file")
        if mode & 0o022:
            raise ValueError(f"{name} is group/other-writable")
    if MARKER in entries:
        mode = entries[MARKER].stat(follow_symlinks=False).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"{MARKER} is a {_kind(mode)}, not a regular file")
    else:
        warnings.append(f"snapshot has no {MARKER} marker; restore would create one")

    manifest_raw, _, _, _ = _read_regular(path / "SHA256SUMS", _MAX_MANIFEST)
    try:
        manifest_text = manifest_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("SHA256SUMS is not UTF-8 text") from exc
    expected = {}
    for line in manifest_text.splitlines():
        digest, sep, name = line.partition("  ")
        if not sep or not _DIGEST.match(digest) or name not in _MEMBERS[:2]:
            raise ValueError(f"SHA256SUMS has a malformed or unexpected entry ({line[:80]!r})")
        if name in expected:
            raise ValueError(f"SHA256SUMS lists {name} twice")
        expected[name] = digest
    if set(expected) != set(_MEMBERS[:2]):
        raise ValueError("SHA256SUMS does not cover both the database and the config")

    _, db_digest, db_size, _ = _read_regular(path / "megacook.sqlite3", None)
    if db_size <= 0:
        raise ValueError("snapshot database is empty")
    if db_digest != expected["megacook.sqlite3"]:
        raise ValueError("snapshot database failed its SHA256SUMS integrity check (corrupt)")
    config_raw, cfg_digest, cfg_size, _ = _read_regular(path / "config.toml", _MAX_CONFIG)
    if cfg_size <= 0:
        raise ValueError("snapshot config is empty")
    if cfg_digest != expected["config.toml"]:
        raise ValueError("snapshot config failed its SHA256SUMS integrity check (corrupt)")

    # Immutable + read-only: opening the snapshot can create no -wal/-shm,
    # recover no journal and write nothing.  Sidecars were refused above, so
    # immutable mode cannot hide uncheckpointed rows.
    uri = (path / "megacook.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            row = db.execute("PRAGMA integrity_check").fetchone()
            if not row or row[0] != "ok":
                raise ValueError("snapshot database failed SQLite integrity_check")
            tables = {r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            db.close()
    except sqlite3.Error as exc:
        raise ValueError(f"snapshot database is unreadable: {exc}") from exc
    missing = [name for name in TABLES if name not in tables]
    if missing:
        raise ValueError("snapshot database is missing core quota tables "
                         f"({', '.join(missing)}); not a megacook backup")

    try:
        parsed = tomllib.loads(config_raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"snapshot config does not parse as TOML: {exc}") from exc
    if not isinstance(parsed, dict) or not {"server", "backup", "security"} <= set(parsed):
        raise ValueError("snapshot config lacks [server]/[backup]/[security] "
                         "(placeholder or truncated config, not a restorable one)")
    try:
        validated = validate(parsed)
    except Exception as exc:  # ConfigError and friends: fail closed, name it
        raise ValueError(f"snapshot config fails validation: {exc}") from exc

    return {"path": str(path), "name": path.name, "mtime": info.st_mtime,
            "db_bytes": db_size, "config_bytes": cfg_size,
            "tables": sorted(tables), "warnings": warnings,
            "_config": validated}


def _sort_key(path: Path):
    try:
        mtime_ns = os.lstat(path).st_mtime_ns
    except OSError:
        mtime_ns = 0
    match = _STAMP.match(path.name)
    stamp = match.group(1) if match else ""
    suffix = int(match.group(2)) if match and match.group(2) is not None else -1
    return (mtime_ns, stamp, suffix, path.name)


def _live_target(cfg) -> tuple[dict, list[str]]:
    """Read-only assessment of where a restore would land."""
    blockers = []
    live = {"state_dir": None, "db_present": False, "kill_switch_engaged": None}
    try:
        state = state_dir(cfg)
    except Exception as exc:
        return live, [f"live state directory is not configured: {exc}"]
    live["state_dir"] = str(state)
    try:
        info = os.lstat(state)
    except FileNotFoundError:
        info = None
    except OSError as exc:
        return live, [f"live state directory cannot be inspected: {exc}"]
    if info is not None and stat.S_ISDIR(info.st_mode) and info.st_mode & 0o022:
        blockers.append("live state directory is group/other-writable; a staged "
                        "swap could be tampered with")
    if info is not None and not stat.S_ISDIR(info.st_mode):
        blockers.append(f"live state path is a {_kind(info.st_mode)}, not a directory; "
                        "a swap must not follow or replace it blindly")
    elif info is not None:
        for name in ("megacook.sqlite3", MARKER):
            try:
                member = os.lstat(state / name)
            except FileNotFoundError:
                continue
            except OSError as exc:
                blockers.append(f"live {name} cannot be inspected: {exc}")
                continue
            if not stat.S_ISREG(member.st_mode):
                blockers.append(f"live {name} is a {_kind(member.st_mode)}, not a regular "
                                "file; refusing to plan a swap over it")
            elif name == "megacook.sqlite3":
                live["db_present"] = member.st_size > 0
                if member.st_size <= 0:
                    blockers.append("live quota database is empty; preserve it and "
                                    "investigate before any swap")
    security = cfg.get("security") if isinstance(cfg, dict) else None
    raw_switch = security.get("kill_switch_path") if isinstance(security, dict) else None
    if isinstance(raw_switch, str) and raw_switch.strip():
        switch = Path(raw_switch).expanduser()
        live["kill_switch_path"] = str(switch)
        try:
            switch_info = os.lstat(switch)
        except FileNotFoundError:
            live["kill_switch_engaged"] = False
        except OSError:
            live["kill_switch_engaged"] = None
            blockers.append("kill switch path cannot be inspected; fail closed")
        else:
            if stat.S_ISREG(switch_info.st_mode):
                live["kill_switch_engaged"] = True
            else:
                live["kill_switch_engaged"] = None
                blockers.append(f"kill switch path is a {_kind(switch_info.st_mode)}, "
                                "not a regular file; fail closed")
    else:
        blockers.append("security.kill_switch_path is not configured; fail closed")
    return live, blockers


def _checklist(snapshot, live, blockers, snapshot_blocker) -> list[dict]:
    chosen = snapshot["name"] if snapshot else "the newest good snapshot"
    rollback_live = ("the preserved live database/config" if live["db_present"]
                     else "the pre-swap state (no live database to preserve)")
    plan = [
        ("verify-snapshot",
         f"Re-verify {chosen}: SHA256SUMS hashes, SQLite integrity_check, core "
         "quota tables, snapshot config parses and validates. Abort on any mismatch."),
        ("stage",
         "Stage copies beside the live state directory (never in place), fsync, "
         "re-hash the staged copies against SHA256SUMS, chmod 0600."),
        ("swap",
         "Owner-only, as root with --i-am-owner: engage the kill switch, stop the "
         "services, move the live database/config aside (never delete), then "
         "atomically replace them with the staged copies."),
        ("verify-restored",
         "Integrity-check the swapped-in database, confirm the core quota tables "
         "and counters, run doctor for the £0 verdict, and only then disengage "
         "the kill switch and restart services."),
        ("rollback",
         f"If verify-restored fails: stop services, swap {rollback_live} back "
         "atomically, re-verify it, and leave the snapshot untouched for forensics."),
    ]
    steps = []
    for name, action in plan:
        if snapshot_blocker:
            status, detail = "blocked", snapshot_blocker
        elif name == "verify-snapshot":
            status, detail = "ok", f"{chosen} passed every read-only check in this drill"
        elif blockers:
            status, detail = "blocked", "; ".join(blockers)
        else:
            status, detail = "planned", "not executed by this drill"
        steps.append({"name": name, "status": status, "detail": detail, "action": action})
    return steps


def restore_drill(cfg, *, now=None, max_age_seconds=None, env=None) -> dict:
    """Run the offline drill.  Read-only; always returns a verdict dict."""
    env = os.environ if env is None else env
    report = {"object": "megacook.restore_drill", "verdict": "blocked",
              "ready": False, "snapshot": None, "rejected": [],
              "older_unexamined": 0, "warnings": [], "blockers": [],
              "live": {}, "steps": [], "executed": False, "restored": False}
    try:
        moment = time.time() if now is None else float(now) if not isinstance(now, bool) else float("nan")
    except (TypeError, ValueError):
        moment = float("nan")
    if not math.isfinite(moment):
        report["blockers"] = ["drill clock is not a finite time; fail closed"]
        report["steps"] = _checklist(None, {"db_present": False}, [], report["blockers"][0])
        return report
    if max_age_seconds is not None:
        try:
            max_age = float(max_age_seconds) if not isinstance(max_age_seconds, bool) else float("nan")
        except (TypeError, ValueError):
            max_age = float("nan")
        if not math.isfinite(max_age) or max_age <= 0:
            report["blockers"] = ["max_age_seconds must be a positive finite number"]
            report["steps"] = _checklist(None, {"db_present": False}, [],
                                         report["blockers"][0])
            return report
    else:
        max_age = None

    live, live_blockers = _live_target(cfg)
    report["live"] = live

    snapshot = None
    snapshot_blocker = None
    try:
        root = backup_dir(cfg)
    except Exception as exc:
        root, snapshot_blocker = None, f"backup directory is not configured: {exc}"
    if root is not None:
        report["backup_dir"] = str(root)
        try:
            root_info = os.lstat(root)
        except FileNotFoundError:
            snapshot_blocker = f"backup directory {root} does not exist; no snapshots"
        except OSError as exc:
            snapshot_blocker = f"backup directory cannot be inspected: {exc}"
        else:
            if not stat.S_ISDIR(root_info.st_mode):
                snapshot_blocker = (f"backup path is a {_kind(root_info.st_mode)}, not a "
                                    "directory; refusing to follow it")
            elif root_info.st_mode & 0o022:
                snapshot_blocker = "backup directory is group/other-writable; fail closed"
            elif not _owner_ok(root_info.st_uid, env):
                snapshot_blocker = "backup directory is not owned by the running user"
    if root is not None and snapshot_blocker is None:
        try:
            with os.scandir(root) as scan:
                candidates = [Path(entry.path) for entry in scan]
        except OSError as exc:
            candidates, snapshot_blocker = [], f"backup directory cannot be listed: {exc}"
        if snapshot_blocker is None and len(candidates) > _MAX_ENTRIES:
            snapshot_blocker = (f"backup directory holds {len(candidates)} entries "
                                f"(> {_MAX_ENTRIES}); cannot prove which snapshot is "
                                "newest, fail closed")
        if snapshot_blocker is None:
            candidates.sort(key=_sort_key, reverse=True)
            for index, candidate in enumerate(candidates):
                try:
                    snapshot = _check_snapshot(candidate, moment, env)
                except (ValueError, OSError) as exc:
                    report["rejected"].append({"name": candidate.name,
                                                "reason": str(exc)})
                    continue
                report["older_unexamined"] = len(candidates) - index - 1
                break
            if snapshot is None:
                snapshot_blocker = ("no provably good snapshot in the backup directory"
                                    if candidates else
                                    "backup directory is empty; no snapshots")

    if snapshot is not None and max_age is not None:
        age = moment - snapshot["mtime"]
        if age > max_age:
            snapshot_blocker = (f"newest good snapshot {snapshot['name']} is "
                                f"{int(age)}s old, over the {int(max_age)}s drill limit")
            report["rejected"].append({"name": snapshot["name"],
                                        "reason": snapshot_blocker})
            snapshot = None
    if snapshot is not None:
        snap_cfg = snapshot.pop("_config")
        report["warnings"].extend(snapshot.pop("warnings"))
        # A snapshot config pointing elsewhere is a migration decision for the
        # owner, not silent drill readiness: warn, loudly, but do not block.
        try:
            if str(state_dir(snap_cfg)) != live.get("state_dir"):
                report["warnings"].append(
                    "snapshot config state_dir differs from the live state_dir; "
                    "restoring its config would move state")
            if str(backup_dir(snap_cfg)) != report.get("backup_dir"):
                report["warnings"].append(
                    "snapshot config backup dir differs from the live backup dir")
        except Exception:
            report["warnings"].append("snapshot config paths could not be compared "
                                       "with the live config")
        snapshot["age_seconds"] = max(0.0, moment - snapshot["mtime"])
        report["snapshot"] = snapshot

    blockers = ([snapshot_blocker] if snapshot_blocker else []) + live_blockers
    report["blockers"] = blockers
    report["steps"] = _checklist(snapshot, live, live_blockers, snapshot_blocker)
    if snapshot is not None and not blockers:
        report["verdict"], report["ready"] = "ready", True
    return report


def render_restore_drill(report: dict) -> str:
    """Human-readable drill report.  Plain text; executes nothing."""
    lines = [f"megacook restore drill: {report.get('verdict', 'blocked').upper()} "
             "(offline; nothing restored, deleted or executed)"]
    snapshot = report.get("snapshot")
    if snapshot:
        lines.append(f"newest good snapshot: {snapshot['path']} "
                     f"(db {snapshot['db_bytes']} bytes, "
                     f"age {int(snapshot.get('age_seconds', 0))}s)")
    for rejected in report.get("rejected", []):
        lines.append(f"rejected {rejected['name']}: {rejected['reason']}")
    if report.get("older_unexamined"):
        lines.append(f"older snapshots not examined: {report['older_unexamined']}")
    for warning in report.get("warnings", []):
        lines.append(f"warning: {warning}")
    for blocker in report.get("blockers", []):
        lines.append(f"blocked: {blocker}")
    lines.append("checklist:")
    for step in report.get("steps", []):
        lines.append(f"  [{step['status']:7}] {step['name']}: {step['action']}")
    return "\n".join(lines)
