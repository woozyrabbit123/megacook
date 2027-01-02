"""Read-only recovery readiness plan.

One question, answered without touching anything: *if this rig died now,
could we recover, from what, and in what order?*  The pieces already exist
separately -- :mod:`megacook.backup` inventories and digest-checks quota
snapshots, :mod:`megacook.worker_checkpoint` validates per-job checkpoints,
:mod:`megacook.crashlog` records unit failures -- but nothing joins them
into a verdict an operator (or a future CLI/doctor check) can act on.

This module only reads:

* backups via ``backup.list_backups`` (the good snapshots, oldest first)
  plus a directory inventory so corrupt/tampered/partial entries that
  ``list_backups`` silently skips are counted, and the newest good
  snapshot's manifest/digest helpers;
* checkpoints by scanning the checkpoint directory directly and running
  ``worker_checkpoint._validate_checkpoint`` -- deliberately *not*
  ``CheckpointStore``, whose constructor creates/chmods the directory and
  whose ``all_checkpoints`` quarantines (moves) corrupt files;
* ``crash.log`` records if present and readable (crashlog has no reader).

It restores nothing, writes nothing, creates no directories, lock files or
quarantine entries, follows no symlinks, and echoes no payloads: checkpoint
answers/errors, job prompts and crash log lines never appear in the plan,
only counts, job ids, snapshot names, digests and timestamps.

Verdict: ``blocked`` when there is no good backup to restore from (or the
backup directory/config cannot be read at all); ``degraded`` when recovery
is possible but something needs attention first (corrupt items, partial
snapshots, a manifest-less legacy backup, live/orphaned workers, resumable
checkpoints without a job spec, an unreadable/corrupt crash log);
``ready`` otherwise.
"""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from .backup import BackupError, _check_manifest, _digest, backup_dir, list_backups
from .config import state_dir
from .crashlog import MAX_CRASH_LOG_BYTES
from .worker_checkpoint import (
    ACTIVE_STATUSES,
    CHECKPOINT_DIR,
    RESUMABLE_STATUSES,
    TERMINAL_STATUSES,
    CheckpointError,
    _validate_checkpoint,
    checkpoint_key,
    owner_alive,
)

_MAX_SCAN = 10_000          # directory entries examined per source
_MAX_LISTED = 100           # job ids listed; counts stay exact
_MAX_CHECKPOINT_BYTES = 1024 * 1024
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _read_bounded(path: Path, cap: int) -> bytes:
    """Read a regular file without following symlinks; raise OSError if the
    path is a symlink, not regular, oversized or unreadable."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("not a regular file")
        if info.st_size > cap:
            raise OSError("file too large")
        chunks = []
        remaining = cap + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > cap:
            raise OSError("file too large")
        return data
    finally:
        os.close(fd)


def _strict_json(raw: bytes):
    """Parse JSON failing closed on duplicate keys and NaN/Infinity."""
    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    def no_constants(name):
        raise ValueError(f"non-finite constant {name}")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=no_dupes,
                      parse_constant=no_constants)


def _scan_dir(root: Path):
    """(entries, truncated) for a real directory, else (None, False).

    A symlinked or non-directory root is never followed.
    """
    try:
        info = os.lstat(root)
    except OSError:
        return None, False
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        return None, False
    entries = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                if len(entries) >= _MAX_SCAN:
                    return entries, True
                entries.append(entry)
    except OSError:
        return None, False
    return entries, False


def _backup_inventory(cfg, reasons: list[str]) -> dict:
    info = {"good": 0, "corrupt": 0, "partial": 0, "newest_good": None,
            "newest_db_sha256": None, "manifest_verified": False}
    try:
        raw = cfg["backup"]["dir"]
        if not isinstance(raw, str) or not raw.strip():
            raise TypeError("backup dir is not a non-empty path string")
        root = backup_dir(cfg)
    except Exception:
        reasons.append("backup_dir_unreadable")
        return info
    entries, truncated = _scan_dir(root)
    if entries is None:
        # Missing directory = simply no backups yet; a symlink/file in its
        # place is a misconfiguration that must not be followed.
        if os.path.lexists(root):
            reasons.append("backup_dir_unreadable")
        reasons.append("no_good_backup")
        return info
    try:
        good = list_backups(cfg)
    except Exception:
        reasons.append("backup_dir_unreadable")
        reasons.append("no_good_backup")
        return info
    good_names = {snap.name for snap in good}
    for entry in entries:
        if entry.name in good_names:
            continue
        if entry.name.startswith("."):
            info["partial"] += 1  # in-progress/crashed backup, never published
        else:
            info["corrupt"] += 1
    if truncated:
        reasons.append("backup_scan_truncated")
    info["good"] = len(good)
    if not good:
        reasons.append("no_good_backup")
        return info
    newest = good[-1]
    info["newest_good"] = newest.name
    try:
        info["newest_db_sha256"] = _digest(newest / "megacook.sqlite3")
    except OSError:
        reasons.append("backup_digest_unreadable")
    if (newest / "SHA256SUMS").exists():
        try:
            _check_manifest(newest)
            info["manifest_verified"] = True
        except (BackupError, OSError):
            reasons.append("backup_manifest_failed")
    else:
        reasons.append("backup_without_manifest")
    if info["corrupt"]:
        reasons.append("corrupt_backups")
    if info["partial"]:
        reasons.append("partial_backups")
    return info


def _job_spec_ok(root: Path, stem: str, job_id: str) -> bool:
    """A resumable checkpoint is only resumable with its immutable job spec."""
    try:
        data = _strict_json(_read_bounded(root / f"{stem}.job.json",
                                           _MAX_CHECKPOINT_BYTES))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    spec_id = data.get("job_id")
    if spec_id is None and isinstance(data.get("job"), dict):
        spec_id = data["job"].get("id")
    return spec_id == job_id


def _checkpoint_inventory(root: Path | None, reasons: list[str]) -> dict:
    info = {"total": 0, "resumable": [], "active_live": 0,
            "active_orphaned": 0, "terminal": 0, "corrupt": 0,
            "missing_job_spec": 0, "resumable_total": 0}
    if root is None:
        reasons.append("checkpoint_dir_unreadable")
        return info
    entries, truncated = _scan_dir(root)
    if entries is None:
        if os.path.lexists(root):
            reasons.append("checkpoint_dir_unreadable")
        return info  # no checkpoint dir yet: nothing to resume, not a fault
    if truncated:
        reasons.append("checkpoint_scan_truncated")
    for entry in sorted(entries, key=lambda e: e.name):
        name = entry.name
        if name.startswith(".") or not name.endswith(".json") \
                or name.endswith(".job.json"):
            continue
        info["total"] += 1
        try:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                raise OSError("not a regular file")
            data = _strict_json(_read_bounded(Path(entry.path),
                                               _MAX_CHECKPOINT_BYTES))
            _validate_checkpoint(data, Path(entry.path))
            if checkpoint_key(data["job_id"]) + ".json" != name:
                raise CheckpointError("job_id does not match its file")
        except (OSError, ValueError, CheckpointError):
            info["corrupt"] += 1
            continue
        status = data["status"]
        if status in TERMINAL_STATUSES:
            info["terminal"] += 1
        elif status in ACTIVE_STATUSES:
            if owner_alive(data.get("owner")):
                info["active_live"] += 1
            else:
                info["active_orphaned"] += 1
        elif status in RESUMABLE_STATUSES:
            stem = name[: -len(".json")]
            if not _job_spec_ok(root, stem, data["job_id"]):
                info["missing_job_spec"] += 1
            else:
                info["resumable_total"] += 1
                if len(info["resumable"]) < _MAX_LISTED:
                    steps = data.get("steps")
                    info["resumable"].append({
                        "job_id": data["job_id"],
                        "steps": steps if isinstance(steps, int) else 0,
                        "has_session": bool(data.get("session_id")),
                    })
    if info["corrupt"]:
        reasons.append("corrupt_checkpoints")
    if info["missing_job_spec"]:
        reasons.append("checkpoints_missing_job_spec")
    if info["active_live"] or info["active_orphaned"]:
        reasons.append("active_workers")
    return info


def _crashlog_inventory(state: Path | None, reasons: list[str]) -> dict:
    info = {"readable": False, "records": 0, "corrupt_lines": 0,
            "latest_timestamp": None}
    if state is None:
        reasons.append("crashlog_unreadable")
        return info
    path = state / "crash.log"
    if not os.path.lexists(path):
        info["readable"] = True  # no crashes recorded: readable and empty
        return info
    try:
        raw = _read_bounded(path, MAX_CRASH_LOG_BYTES * 2)
    except OSError:
        reasons.append("crashlog_unreadable")
        return info
    info["readable"] = True
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            record = _strict_json(line)
        except ValueError:
            info["corrupt_lines"] += 1
            continue
        timestamp = record.get("timestamp") if isinstance(record, dict) else None
        if not isinstance(timestamp, str) or not _TIMESTAMP_RE.match(timestamp):
            info["corrupt_lines"] += 1
            continue
        info["records"] += 1
        if info["latest_timestamp"] is None or timestamp > info["latest_timestamp"]:
            info["latest_timestamp"] = timestamp
    if info["corrupt_lines"]:
        reasons.append("corrupt_crashlog_records")
    return info


def _safe_label(text) -> str:
    """Filesystem/job labels in operator steps: no control characters."""
    return "".join(c if c.isprintable() else "?" for c in str(text))[:128]


def _checkpoint_root(cfg, state: Path | None, override) -> Path | None:
    if override is not None:
        return Path(override).expanduser()
    workers = cfg.get("opencode_workers") if isinstance(cfg, dict) else None
    configured = workers.get("checkpoint_dir") if isinstance(workers, dict) else None
    if isinstance(configured, str) and configured.strip():
        return Path(configured).expanduser()
    if configured not in (None, ""):
        return None  # malformed config: fail closed, don't guess a path
    if state is None:
        return None
    return state / CHECKPOINT_DIR


def recovery_plan(cfg, *, checkpoint_dir=None) -> dict:
    """Join backup, checkpoint and crashlog state into a recovery verdict.

    Read-only and fail-closed: malformed config or unreadable sources yield
    ``blocked``/``degraded`` with reason codes, never an exception and never
    a guess.  ``steps`` is the ordered operator sequence the verdict implies;
    executing it (verify, owner restore, resume) stays with the existing
    gated commands -- this plan performs none of it.
    """
    reasons: list[str] = []
    try:
        state = state_dir(cfg)
    except Exception:
        state = None
        reasons.append("state_dir_unreadable")

    backups = _backup_inventory(cfg, reasons)
    checkpoints = _checkpoint_inventory(
        _checkpoint_root(cfg, state, checkpoint_dir), reasons)
    crashlog = _crashlog_inventory(state, reasons)

    if backups["good"] == 0:
        verdict = "blocked"
    elif reasons:
        verdict = "degraded"
    else:
        verdict = "ready"

    steps: list[str] = []
    if checkpoints["active_live"]:
        steps.append(
            f"stop the worker pool and wait for {checkpoints['active_live']} "
            "live checkpoint(s) to finish or checkpoint before restoring")
    if checkpoints["active_orphaned"]:
        steps.append(
            f"let pool recovery re-queue {checkpoints['active_orphaned']} "
            "orphaned active checkpoint(s) whose owner process is gone")
    if crashlog["records"]:
        steps.append(
            f"review the {crashlog['records']} crash record(s) in crash.log "
            f"(latest {crashlog['latest_timestamp']}) before restoring")
    if backups["good"] == 0:
        steps.append(
            "do not restore: no verified backup exists; fix the backup "
            "directory and take a fresh backup first")
    else:
        steps.append(
            f"verify the newest good backup {_safe_label(backups['newest_good'])} "
            "(megacook verify) before trusting it")
        steps.append(
            f"owner restores {_safe_label(backups['newest_good'])} as root with "
            "--i-am-owner (restore rolls back quota counters)")
    if checkpoints["resumable"]:
        ids = ", ".join(_safe_label(c["job_id"])
                        for c in checkpoints["resumable"][:10])
        steps.append(
            f"resume {checkpoints['resumable_total']} resumable "
            f"checkpoint(s) from their job specs: {ids}")
    corrupt = (backups["corrupt"] + backups["partial"]
               + checkpoints["corrupt"] + checkpoints["missing_job_spec"]
               + crashlog["corrupt_lines"])
    if corrupt:
        steps.append(
            f"inspect and quarantine {corrupt} corrupt/partial item(s) "
            "manually; they were counted, not touched")
    steps.append("re-check recovery readiness before resuming traffic")

    return {
        "verdict": verdict,
        "reasons": reasons,
        "backups": backups,
        "checkpoints": checkpoints,
        "crashlog": crashlog,
        "steps": steps,
    }
