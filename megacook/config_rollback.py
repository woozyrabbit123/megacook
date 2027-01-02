"""Offline config rollback planner.

Composes the backup and config APIs to answer one question without
touching anything: "if the live config is broken, which prior snapshot
config should it roll back to, what would change, and in what order
should a human apply it?"

Trust model (fail closed): a snapshot is only a candidate when its name
is a backup stamp, it is not a symlink, it is not future-dated, its
SHA256SUMS manifest is present and matches, ``backup.list_backups``
accepts it (database integrity + manifest), and its ``config.toml``
parses and passes ``config.validate``. Corrupt, legacy manifest-less,
hidden-partial and unknown-named snapshots are reported as rejected,
never chosen. The newest valid snapshot that actually differs from the
current config wins; identical snapshots are skipped.

The diff summary contains key names only. Values are compared in memory
and never copied into the plan, and exception text (which can echo
config values) is never included either -- only generic error codes.
Key segments that are not plain identifiers are redacted, so a secret
smuggled in as a key name cannot leak through the diff.

This module writes nothing, restores nothing (in particular it never
rolls back the quota database), and weakens no gate. Applying the plan
is a deliberate human step; step 1 re-verifies the candidate because a
plan can go stale between planning and applying.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from .backup import backup_dir, list_backups
from .config import DEFAULT_TEMPLATE, ConfigError, config_path, validate

_MAX_CONFIG_BYTES = 1024 * 1024
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_SNAPSHOTS_SCANNED = 1000
_MAX_REJECTED_LISTED = 100
_MAX_DIFF_KEYS = 10000
_MAX_DIFF_DEPTH = 16
_FUTURE_SKEW_SECONDS = 86400

_STAMP_NAME = re.compile(r"^(\d{8}T\d{6}Z)(?:-(\d{1,9}))?$")
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (megacook\.sqlite3|config\.toml)$")


def _read_capped(path: Path, cap: int) -> bytes | None:
    """Read at most cap+1 bytes; None when the file exceeds the cap."""
    with path.open("rb") as fh:
        data = fh.read(cap + 1)
    return None if len(data) > cap else data


def _parse_config_bytes(data: bytes):
    """(validated dict, None) or (None, generic error code)."""
    try:
        raw = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError, RecursionError):
        return None, "unparseable"
    try:
        return validate(raw), None
    except ConfigError:
        return None, "invalid"
    except Exception:  # validate must fail closed, never leak its input
        return None, "invalid"


def _load_current(path: Path):
    """(validated dict | None, error code | None) for the live config.

    A broken, missing or symlinked current config is exactly when a
    rollback is needed, so it is reported, not raised. Symlinks are not
    followed, matching backup.backup's refusal to follow a config link.
    """
    if path.is_symlink():
        return None, "symlink"
    if not path.is_file():
        return None, "not_a_file" if os.path.lexists(path) else "missing"
    try:
        data = _read_capped(path, _MAX_CONFIG_BYTES)
    except OSError:
        return None, "unreadable"
    if data is None:
        return None, "too_large"
    return _parse_config_bytes(data)


def _manifest_config_digest(snap: Path):
    """(sha256 of config.toml per manifest, None) or (None, reason)."""
    manifest = snap / "SHA256SUMS"
    if manifest.is_symlink():
        return None, "symlink"
    if not manifest.is_file():
        return None, "manifest_missing"
    try:
        data = _read_capped(manifest, _MAX_MANIFEST_BYTES)
    except OSError:
        return None, "manifest_invalid"
    if data is None:
        return None, "manifest_invalid"
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return None, "manifest_invalid"
    entries = {}
    for line in lines:
        if not line:
            continue
        match = _MANIFEST_LINE.match(line)
        if not match or match.group(2) in entries:
            return None, "manifest_invalid"
        entries[match.group(2)] = match.group(1)
    if set(entries) != {"megacook.sqlite3", "config.toml"}:
        return None, "manifest_invalid"
    return entries["config.toml"], None


def _candidate_config(snap: Path, trusted_names: set, now: float):
    """(validated dict, None) or (None, rejection reason) for a snapshot."""
    if snap.is_symlink():
        return None, "symlink"
    if not snap.is_dir():
        return None, "not_a_directory"
    stamp = _STAMP_NAME.match(snap.name).group(1)
    try:
        taken = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(
            tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None, "invalid_stamp"
    if taken > now + _FUTURE_SKEW_SECONDS:
        return None, "future_dated"
    member = snap / "config.toml"
    if member.is_symlink():
        return None, "symlink"
    if not member.is_file():
        return None, "config_missing"
    expected, reason = _manifest_config_digest(snap)
    if reason is not None:
        return None, reason
    try:
        data = _read_capped(member, _MAX_CONFIG_BYTES)
    except OSError:
        return None, "config_unreadable"
    if data is None:
        return None, "config_too_large"
    # Hash and parse the same bytes, so what was verified is what is read.
    if hashlib.sha256(data).hexdigest() != expected:
        return None, "manifest_mismatch"
    if snap.name not in trusted_names:
        # list_backups rejected it (corrupt database, bad manifest, ...).
        return None, "untrusted_snapshot"
    cfg, error = _parse_config_bytes(data)
    if error is not None:
        return None, f"config_{error}"
    return cfg, None


def _normalise_path(path: tuple) -> tuple:
    """Wildcard the dynamic-name segment of known dynamic tables."""
    if len(path) >= 2 and path[0] in ("providers", "extra_providers"):
        return (path[0], "*") + path[2:]
    if len(path) >= 3 and path[:2] in (("routing", "prefer"),
                                       ("security", "send_recipient_paths")):
        return path[:2] + ("*",) + path[3:]
    return path


_KNOWN_PATHS = None
_KNOWN_PREFIXES = None


def _known_paths():
    """Key paths of the shipped, validated template: the diff allowlist.

    Only these paths are ever printed verbatim. Anything else (unknown
    sections/keys, where a secret could be smuggled in as a key name)
    is redacted segment by segment past the longest known prefix.
    """
    global _KNOWN_PATHS, _KNOWN_PREFIXES
    if _KNOWN_PATHS is None:
        try:
            template = validate(tomllib.loads(DEFAULT_TEMPLATE.read_text()))
            _KNOWN_PATHS = {_normalise_path(path) for path in _flatten(template)}
        except Exception:  # allowlist failure redacts everything, never crashes
            _KNOWN_PATHS = set()
        _KNOWN_PATHS.add(("extra_providers", "*"))
        _KNOWN_PREFIXES = {path[:i] for path in _KNOWN_PATHS
                           for i in range(1, len(path) + 1)}
    return _KNOWN_PATHS, _KNOWN_PREFIXES


def _display_path(path: tuple) -> str:
    known, prefixes = _known_paths()
    if _normalise_path(path) in known:
        keep = len(path)
    else:
        keep = 0
        for i in range(1, len(path) + 1):
            if _normalise_path(path[:i]) in prefixes:
                keep = i
    parts = [segment if i < keep and _SAFE_SEGMENT.match(segment)
             else "<redacted-key>" for i, segment in enumerate(path)]
    return ".".join(parts)


def _flatten(cfg: dict):
    """{key-path tuple: leaf value}, or None past the size/depth caps."""
    flat = {}
    stack = [((), cfg, 0)]
    while stack:
        prefix, value, depth = stack.pop()
        if isinstance(value, dict) and value:
            if depth >= _MAX_DIFF_DEPTH:
                return None
            for key, child in value.items():
                stack.append((prefix + (str(key),), child, depth + 1))
        else:
            flat[prefix] = value
            if len(flat) > _MAX_DIFF_KEYS:
                return None
    return flat


def _leaf_equal(a, b, depth=0) -> bool:
    """Type-sensitive equality (TOML true is not 1) for diff leaves.

    Past the depth cap, report unequal rather than recursing into a
    hostile deeply-nested value.
    """
    if type(a) is not type(b) or depth > _MAX_DIFF_DEPTH:
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(
            _leaf_equal(x, y, depth + 1) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            _leaf_equal(a[k], b[k], depth + 1) for k in a)
    return a == b


def diff_config_keys(current: dict, candidate: dict):
    """Key-name-only diff of a rollback, or None past the caps.

    ``added``/``removed``/``changed`` describe what installing the
    candidate would do to the current config. Values never appear.
    """
    cur, cand = _flatten(current), _flatten(candidate)
    if cur is None or cand is None:
        return None
    return {
        "added": sorted(_display_path(k) for k in cand.keys() - cur.keys()),
        "removed": sorted(_display_path(k) for k in cur.keys() - cand.keys()),
        "changed": sorted(_display_path(k) for k in cur.keys() & cand.keys()
                          if not _leaf_equal(cur[k], cand[k])),
    }


def _steps(current: Path, snap: Path, preserve: Path) -> list:
    return [
        {"order": 1, "action": "reverify_candidate",
         "detail": f"Re-check {snap / 'SHA256SUMS'} against "
                   f"{snap / 'config.toml'} and validate that config "
                   "again immediately before applying; this plan may "
                   "be stale. Stop if anything differs."},
        {"order": 2, "action": "stop_services",
         "detail": "Stop the services (systemctl --user stop "
                   "megacook-router megacook-autoscaler) so no "
                   "request runs against a half-swapped config. Leave "
                   "the kill switch and the £0 spend gates exactly as "
                   "they are; do not restore the snapshot database or "
                   "quota counters."},
        {"order": 3, "action": "preserve_current",
         "detail": f"Copy the current config to {preserve} (mode 0600), "
                   "even if it is invalid, and record its owner and "
                   "mode. Stop if that path already exists."},
        {"order": 4, "action": "install_candidate",
         "detail": f"Copy {snap / 'config.toml'} to a temporary sibling "
                   f"of {current} (mode 0600), fsync it, then atomically "
                   "rename it over the current config. Never follow a "
                   "symlink at the destination; replace the link itself "
                   "or stop. Restore the recorded owner and mode."},
        {"order": 5, "action": "validate_restored",
         "detail": "Load and validate the installed config before "
                   "restarting anything. If validation fails, reinstall "
                   f"{preserve} the same atomic way and stop."},
        {"order": 6, "action": "restart_services",
         "detail": "Run: systemctl --user restart megacook-router "
                   "megacook-autoscaler, then confirm both are healthy "
                   "before declaring the rollback done."},
    ]


def plan_config_rollback(cfg, current_config=None, *, now=None) -> dict:
    """Plan (never perform) a rollback to the newest valid prior config.

    ``cfg`` only needs the backup location (``cfg["backup"]["dir"]``),
    so planning still works when the live config is too broken to load.
    Writes nothing. See the module docstring for the trust model.
    """
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a config table")
    try:
        root = backup_dir(cfg)
    except (KeyError, TypeError, AttributeError):
        raise ValueError("cfg must define backup.dir") from None
    if not isinstance(cfg.get("backup", {}).get("dir"), (str, Path)) \
            or not str(cfg["backup"]["dir"]).strip():
        raise ValueError("cfg must define backup.dir")
    now = time.time() if now is None else now
    current_path = config_path(current_config)
    current_cfg, current_error = _load_current(current_path)

    try:
        trusted_names = {p.name for p in list_backups(cfg)}
    except (OSError, KeyError, TypeError):
        trusted_names = set()

    stamped, rejected = [], []
    try:
        entries = list(root.iterdir()) if root.is_dir() else []
    except OSError:
        entries = []
    for entry in entries:
        match = _STAMP_NAME.match(entry.name)
        if match:
            suffix = int(match.group(2)) if match.group(2) is not None else -1
            stamped.append(((match.group(1), suffix), entry))
        else:
            rejected.append({
                "snapshot": entry.name if _SAFE_NAME.match(entry.name)
                else "<unknown>",
                "reason": "unknown_snapshot",
            })
    stamped.sort(key=lambda item: item[0], reverse=True)

    candidate = None
    candidate_cfg = None
    skipped_identical = 0
    saw_valid = False
    examined = stamped[:_MAX_SNAPSHOTS_SCANNED]
    for _key, snap in examined:
        snap_cfg, reason = _candidate_config(snap, trusted_names, now)
        if reason is not None:
            rejected.append({"snapshot": snap.name, "reason": reason})
            continue
        saw_valid = True
        if current_cfg is not None and _leaf_equal(snap_cfg, current_cfg):
            skipped_identical += 1
            continue
        candidate, candidate_cfg = snap, snap_cfg
        break

    rejected.sort(key=lambda r: r["snapshot"], reverse=True)
    plan = {
        "ok": candidate is not None,
        "status": "ready" if candidate is not None
        else "already_current" if saw_valid else "no_valid_snapshot",
        "backup_dir": str(root),
        "current": {"path": str(current_path),
                    "valid": current_error is None,
                    "error": current_error},
        "candidate": None,
        "diff": None,
        "diff_error": None,
        "skipped_identical": skipped_identical,
        "rejected": rejected[:_MAX_REJECTED_LISTED],
        "rejected_omitted": max(0, len(rejected) - _MAX_REJECTED_LISTED)
        + max(0, len(stamped) - len(examined)),
        "preserve_path": None,
        "steps": [],
    }
    if candidate is not None:
        stamp = _STAMP_NAME.match(candidate.name).group(1)
        preserve = Path(f"{current_path}.pre-rollback-{stamp}")
        for n in range(1, 100):
            if not os.path.lexists(preserve):
                break
            preserve = Path(f"{current_path}.pre-rollback-{stamp}-{n}")
        plan["candidate"] = {"snapshot": str(candidate),
                             "config_path": str(candidate / "config.toml"),
                             "stamp": stamp}
        if current_cfg is not None:
            plan["diff"] = diff_config_keys(current_cfg, candidate_cfg)
            if plan["diff"] is None:
                plan["diff_error"] = "too_large"
        plan["preserve_path"] = str(preserve)
        plan["steps"] = _steps(current_path, candidate, preserve)
    return plan
