"""Offline disk-pressure reclaim plan: what *could* be freed, safely.

Each megacook subsystem already bounds itself in isolation -- backup
retention (``backup.keep``), the response-cache entry/byte caps, terminal
checkpoint pruning, the 1 MiB crash log -- but nothing answers the operator
question when the disk fills: how much can be reclaimed in total, from
where, and in what order that never endangers recovery?

This module composes those four classes into one read-only plan:

* **cache** -- regenerable, so every persisted entry is reclaimable;
  entries beyond the configured entry/byte limits are flagged separately
  (``over_limit_bytes``) and ordered first.
* **crashlog** -- only the excess over ``MAX_CRASH_LOG_BYTES`` is
  reclaimable (oldest records); the newest record and its
  ``crash-latest.json`` mirror are never counted.  Contents are never read.
* **checkpoints** -- terminal (``done``/``failed``) checkpoints beyond
  ``keep_terminal``, oldest first, counting the checkpoint/job/events
  trio.  Active and resumable checkpoints are never reclaimable, corrupt
  or orphaned files are reported as unclassified (never reclaimable), and
  the newest valid terminal checkpoint is protected even at
  ``keep_terminal=0``.
* **backups** -- good snapshots (per :func:`megacook.backup.list_backups`,
  the canonical definition) beyond ``backup.keep``, oldest first.  The
  newest good snapshot is never reclaimable, even at ``keep=0``; entries
  that are not good snapshots are unclassified, never reclaimable.

Safe reclaim order: over-limit cache, crashlog excess, remaining cache,
terminal checkpoints, backups last.  With ``target_bytes`` the plan selects
the shortest safe prefix meeting the target and reports any shortfall --
it never dips into protected data to meet a target.

The planner deletes nothing and mutates nothing: it only stats files
(and reads checkpoint headers to classify them).  Symlinks are never
followed or counted; a symlinked class directory is an error for that
class, not a path to walk.  Invalid limits (bool, negative, non-int) fail
closed for the affected class instead of being coerced.  Byte counts are
apparent sizes; hardlinked files may free less than counted.

CLI: ``python3 -m megacook.disk_pressure [--config PATH] [--json]
[--target-bytes N] [--keep-terminal N]``.  Linux, offline, £0.
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

from .backup import backup_dir, list_backups
from .config import ConfigError, load, state_dir
from .crashlog import MAX_CRASH_LOG_BYTES
from .worker_checkpoint import (
    TERMINAL_STATUSES, CheckpointError, _validate_checkpoint, checkpoint_key)

_MAX_SCAN_ENTRIES = 200_000
_MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
_DEFAULT_KEEP_TERMINAL = 500  # mirrors CheckpointStore.prune's default


class DiskPressureError(ValueError):
    """Bad planner input (target / keep_terminal), never a disk problem."""


def _strict_nonneg_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DiskPressureError(
            f"{name} must be a non-negative int, got {value!r}")
    return value


def _cfg_limit(section, key):
    """A configured limit, or None if missing/invalid (fail closed)."""
    if not isinstance(section, dict):
        return None
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _cfg_path(section, key, default):
    if isinstance(section, dict):
        raw = section.get(key)
        if isinstance(raw, str) and raw.strip():
            return Path(raw).expanduser()
    return default


def _dir_state(root):
    """('missing'|'symlink'|'notdir'|'ok') without following symlinks."""
    try:
        st = os.lstat(root)
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "notdir"
    if stat.S_ISLNK(st.st_mode):
        return "symlink"
    return "ok" if stat.S_ISDIR(st.st_mode) else "notdir"


def _walk_bytes(root):
    """Apparent bytes of regular files under root; symlinks never followed.

    Returns (bytes, truncated).  Bounded so a planted tree cannot make the
    planner run forever; truncation only ever undercounts (safe).
    """
    total = 0
    seen = 0
    stack = [Path(root)]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if seen > _MAX_SCAN_ENTRIES:
                return total, True
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
    return total, False


def _file_size(path):
    """Size of a regular non-symlink file, else None."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return st.st_size


def _class_base(root):
    return {"dir": str(root), "total_bytes": 0, "reclaimable_bytes": 0,
            "protected_bytes": 0, "unclassified_bytes": 0,
            "reclaimable_count": 0, "protected_count": 0, "error": None}


def _scan_cache(cfg, state):
    root = _cfg_path(cfg.get("cache"), "dir", state / "response-cache")
    info = _class_base(root)
    cache_cfg = cfg.get("cache") if isinstance(cfg.get("cache"), dict) else {}
    info["enabled"] = cache_cfg.get("enabled") is True
    info["persistent"] = cache_cfg.get("persistent") is True
    max_entries = _cfg_limit(cache_cfg, "max_entries")
    max_bytes = _cfg_limit(cache_cfg, "max_bytes")
    info["max_entries"] = max_entries
    info["max_bytes"] = max_bytes
    info["entries"] = 0
    info["over_limit_bytes"] = None
    steps = []
    state_of_dir = _dir_state(root)
    if state_of_dir == "missing":
        info["over_limit_bytes"] = 0
        return info, steps
    if state_of_dir != "ok":
        info["error"] = f"cache dir is a {state_of_dir}; not scanned"
        return info, steps
    files = []
    try:
        entries = list(os.scandir(root))
    except OSError as e:
        info["error"] = f"cache dir unreadable: {e}"
        return info, steps
    for entry in entries[:_MAX_SCAN_ENTRIES]:
        try:
            if entry.is_file(follow_symlinks=False) \
                    and entry.name.endswith(".json"):
                st = entry.stat(follow_symlinks=False)
                files.append((st.st_mtime_ns, entry.name, st.st_size))
            elif entry.is_dir(follow_symlinks=False):
                info["unclassified_bytes"] += _walk_bytes(entry.path)[0]
            elif entry.is_file(follow_symlinks=False):
                info["unclassified_bytes"] += \
                    entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    files.sort()  # oldest first: eviction order matches entry age
    info["entries"] = len(files)
    info["total_bytes"] = sum(size for _, _, size in files)
    info["reclaimable_bytes"] = info["total_bytes"]
    info["reclaimable_count"] = len(files)
    # Oldest prefix whose removal brings both caps back in line.
    over = []
    if max_entries is not None and max_bytes is not None \
            and max_entries >= 1 and max_bytes >= 1:
        remaining_entries = len(files)
        remaining_bytes = info["total_bytes"]
        for item in files:
            if remaining_entries <= max_entries \
                    and remaining_bytes <= max_bytes:
                break
            over.append(item)
            remaining_entries -= 1
            remaining_bytes -= item[2]
        info["over_limit_bytes"] = sum(size for _, _, size in over)
    over_names = {name for _, name, _ in over}
    for _, name, size in over:
        steps.append((0, {"class": "cache", "action": "delete",
                          "path": str(root / name), "bytes": size,
                          "reason": "cache entry over configured limits"}))
    for _, name, size in files:
        if name not in over_names:
            steps.append((2, {"class": "cache", "action": "delete",
                              "path": str(root / name), "bytes": size,
                              "reason": "regenerable cache entry"}))
    return info, steps


def _scan_crashlog(state):
    info = _class_base(state)
    info["cap_bytes"] = MAX_CRASH_LOG_BYTES
    steps = []
    log_size = _file_size(state / "crash.log")
    latest_size = _file_size(state / "crash-latest.json")
    if log_size is None and ((state / "crash.log").exists()
                             or (state / "crash.log").is_symlink()):
        info["error"] = "crash.log is not a regular file; not counted"
        log_size = None
    log_size = log_size or 0
    latest_size = latest_size or 0
    excess = max(0, log_size - MAX_CRASH_LOG_BYTES)
    info["log_bytes"] = log_size
    info["latest_bytes"] = latest_size
    info["total_bytes"] = log_size + latest_size
    info["reclaimable_bytes"] = excess
    info["reclaimable_count"] = 1 if excess else 0
    info["protected_bytes"] = info["total_bytes"] - excess
    info["protected_count"] = (1 if log_size else 0) + (1 if latest_size else 0)
    if excess:
        steps.append((1, {"class": "crashlog",
                          "action": "drop_oldest_records",
                          "path": str(state / "crash.log"), "bytes": excess,
                          "reason": "crash.log excess over its size cap; "
                                    "newest records kept"}))
    return info, steps


def _scan_checkpoints(cfg, state, keep_terminal):
    root = _cfg_path(cfg.get("opencode_workers"), "checkpoint_dir",
                     state / "opencode-checkpoints")
    info = _class_base(root)
    info["keep_terminal"] = keep_terminal
    steps = []
    state_of_dir = _dir_state(root)
    if state_of_dir == "missing":
        return info, steps
    if state_of_dir != "ok":
        info["error"] = f"checkpoint dir is a {state_of_dir}; not scanned"
        return info, steps
    try:
        entries = list(os.scandir(root))
    except OSError as e:
        info["error"] = f"checkpoint dir unreadable: {e}"
        return info, steps
    by_name = {}
    for entry in entries[:_MAX_SCAN_ENTRIES]:
        try:
            if entry.is_file(follow_symlinks=False):
                by_name[entry.name] = entry.stat(
                    follow_symlinks=False).st_size
            elif entry.is_dir(follow_symlinks=False):
                # quarantine/ and friends: unknown, never reclaimable.
                info["unclassified_bytes"] += _walk_bytes(entry.path)[0]
        except OSError:
            continue
    accounted = set()
    valid = []  # (created_at, job_id, status, trio_bytes, path)
    for name, size in sorted(by_name.items()):
        if not name.endswith(".json") or name.endswith(".job.json"):
            continue
        trio = [name, name[:-5] + ".job.json", name[:-5] + ".events.jsonl"]
        trio_bytes = sum(by_name.get(t, 0) for t in trio)
        data = None
        if size <= _MAX_CHECKPOINT_BYTES:
            try:
                fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    raw = os.read(fd, _MAX_CHECKPOINT_BYTES + 1)
                finally:
                    os.close(fd)
                data = _validate_checkpoint(
                    json.loads(raw.decode("utf-8")), root / name)
                if checkpoint_key(data["job_id"]) + ".json" != name:
                    data = None
            except (OSError, ValueError, CheckpointError):
                data = None
        accounted.update(t for t in trio if t in by_name)
        if data is None:
            info["unclassified_bytes"] += trio_bytes
            continue
        created = data.get("created_at")
        created = float(created) if isinstance(created, (int, float)) \
            and not isinstance(created, bool) else 0.0
        valid.append((created, data["job_id"], data["status"], trio_bytes,
                      str(root / name)))
    for name, size in by_name.items():
        if name not in accounted:
            info["unclassified_bytes"] += size
    info["total_bytes"] = sum(v[3] for v in valid) \
        + info["unclassified_bytes"]
    terminal = sorted(v for v in valid if v[2] in TERMINAL_STATUSES)
    active = [v for v in valid if v[2] not in TERMINAL_STATUSES]
    # Newest valid terminal checkpoint is protected even at keep=0.
    keep = max(keep_terminal, 1) if terminal else 0
    reclaimable = terminal[:max(0, len(terminal) - keep)]
    protected = terminal[len(reclaimable):] + active
    info["terminal_count"] = len(terminal)
    info["active_count"] = len(active)
    info["reclaimable_count"] = len(reclaimable)
    info["protected_count"] = len(protected)
    info["reclaimable_bytes"] = sum(v[3] for v in reclaimable)
    info["protected_bytes"] = sum(v[3] for v in protected)
    info["newest_terminal"] = terminal[-1][4] if terminal else None
    for _, job_id, status, trio_bytes, path in reclaimable:
        steps.append((3, {"class": "checkpoints", "action": "delete",
                          "path": path, "bytes": trio_bytes,
                          "reason": f"terminal checkpoint ({status}) beyond "
                                    f"keep_terminal={keep_terminal}"}))
    return info, steps


def _scan_backups(cfg):
    try:
        root = backup_dir(cfg)
    except (KeyError, TypeError, ValueError, AttributeError):
        root = Path("")
    info = _class_base(root)
    info["keep"] = _cfg_limit(cfg.get("backup"), "keep")
    info["good_count"] = 0
    info["newest_good"] = None
    steps = []
    if not str(root):
        info["error"] = "backup dir not configured; not scanned"
        return info, steps
    state_of_dir = _dir_state(root)
    if state_of_dir == "missing":
        return info, steps
    if state_of_dir != "ok":
        info["error"] = f"backup dir is a {state_of_dir}; not scanned"
        return info, steps
    try:
        good = list_backups(cfg)  # oldest first, canonical "good" definition
    except OSError as e:
        info["error"] = f"backup dir unreadable: {e}"
        return info, steps
    good_set = {str(p) for p in good}
    try:
        for entry in list(os.scandir(root))[:_MAX_SCAN_ENTRIES]:
            if entry.path in good_set:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    info["unclassified_bytes"] += _walk_bytes(entry.path)[0]
                elif entry.is_file(follow_symlinks=False):
                    info["unclassified_bytes"] += entry.stat(
                        follow_symlinks=False).st_size
            except OSError:
                continue
    except OSError as e:
        info["error"] = f"backup dir unreadable: {e}"
        return info, steps
    sized = [(p, _walk_bytes(p)[0]) for p in good]
    info["good_count"] = len(good)
    info["newest_good"] = str(good[-1]) if good else None
    info["total_bytes"] = sum(size for _, size in sized) \
        + info["unclassified_bytes"]
    if info["keep"] is None:
        info["error"] = "backup.keep is not a non-negative int; " \
                        "all snapshots protected"
        reclaimable = []
    else:
        # Newest good snapshot is protected even at keep=0.
        keep = max(info["keep"], 1) if good else 0
        reclaimable = sized[:max(0, len(sized) - keep)]
    protected = sized[len(reclaimable):]
    info["reclaimable_count"] = len(reclaimable)
    info["protected_count"] = len(protected)
    info["reclaimable_bytes"] = sum(size for _, size in reclaimable)
    info["protected_bytes"] = sum(size for _, size in protected)
    for path, size in reclaimable:
        steps.append((4, {"class": "backups", "action": "delete",
                          "path": str(path), "bytes": size,
                          "reason": f"good snapshot beyond backup.keep="
                                    f"{info['keep']}; newest good kept"}))
    return info, steps


def plan(cfg, *, target_bytes=None, keep_terminal=_DEFAULT_KEEP_TERMINAL):
    """Build the reclaim plan for a validated config dict.  Deletes nothing."""
    if not isinstance(cfg, dict):
        raise DiskPressureError(f"cfg must be a dict, got {type(cfg).__name__}")
    if target_bytes is not None:
        target_bytes = _strict_nonneg_int("target_bytes", target_bytes)
    keep_terminal = _strict_nonneg_int("keep_terminal", keep_terminal)
    state = state_dir(cfg)
    classes = {}
    ranked = []
    for name, (info, steps) in (
            ("cache", _scan_cache(cfg, state)),
            ("crashlog", _scan_crashlog(state)),
            ("checkpoints", _scan_checkpoints(cfg, state, keep_terminal)),
            ("backups", _scan_backups(cfg))):
        classes[name] = info
        ranked.extend(steps)
    ranked.sort(key=lambda item: item[0])  # stable within each rank
    steps = []
    cumulative = 0
    for _, step in ranked:
        cumulative += step["bytes"]
        steps.append({**step, "cumulative_bytes": cumulative})
    reclaimable = cumulative
    if target_bytes is None:
        selected = steps
    else:
        selected = []
        running = 0
        for step in steps:
            if running >= target_bytes:
                break
            selected.append(step)
            running += step["bytes"]
    selected_bytes = sum(s["bytes"] for s in selected)
    return {
        "dry_run": True,
        "deletes_nothing": True,
        "target_bytes": target_bytes,
        "meets_target": target_bytes is None
        or selected_bytes >= target_bytes,
        "shortfall_bytes": 0 if target_bytes is None
        else max(0, target_bytes - selected_bytes),
        "total_bytes": sum(c["total_bytes"] for c in classes.values()),
        "reclaimable_bytes": reclaimable,
        "protected_bytes": sum(c["protected_bytes"]
                               for c in classes.values()),
        "unclassified_bytes": sum(c["unclassified_bytes"]
                                  for c in classes.values()),
        "selected_bytes": selected_bytes,
        "classes": classes,
        "steps": steps,
        "selected_steps": selected,
    }


def _report(result):
    lines = ["disk-pressure reclaim plan (dry run; deletes nothing)"]
    for name, info in result["classes"].items():
        line = (f"{name}: total={info['total_bytes']}B "
                f"reclaimable={info['reclaimable_bytes']}B "
                f"protected={info['protected_bytes']}B "
                f"unclassified={info['unclassified_bytes']}B")
        if info.get("error"):
            line += f" error={info['error']}"
        lines.append(line)
    lines.append(f"reclaimable total: {result['reclaimable_bytes']}B "
                 f"in {len(result['steps'])} step(s), safest first")
    if result["target_bytes"] is not None:
        lines.append(
            f"target {result['target_bytes']}B: selected "
            f"{result['selected_bytes']}B, shortfall "
            f"{result['shortfall_bytes']}B")
    for step in result["selected_steps"]:
        lines.append(f"  {step['action']} {step['path']} "
                     f"({step['bytes']}B) -- {step['reason']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.disk_pressure",
        description="Offline disk-pressure reclaim plan (deletes nothing)")
    parser.add_argument("--config", help="config file (default: standard path)")
    parser.add_argument("--json", action="store_true",
                        help="print the plan as JSON")
    parser.add_argument("--target-bytes", type=int, default=None,
                        help="bytes that must be freed; selects the safest "
                             "prefix of steps and reports any shortfall")
    parser.add_argument("--keep-terminal", type=int,
                        default=_DEFAULT_KEEP_TERMINAL,
                        help="terminal checkpoints to keep "
                             f"(default {_DEFAULT_KEEP_TERMINAL}; newest "
                             "terminal always kept)")
    args = parser.parse_args(argv)
    try:
        cfg = load(args.config)
        result = plan(cfg, target_bytes=args.target_bytes,
                      keep_terminal=args.keep_terminal)
    except (ConfigError, DiskPressureError, OSError) as e:
        print(f"disk_pressure: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(_report(result), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
