"""Offline, dry-run manifest for a shareable megacook archive.

This module answers "what *would* go into an archive I could share, and what
must stay behind?" without exporting, writing or deleting anything.  The raw
quota database and raw backup snapshots are never proposed as entries: both
hold unfiltered rows (free-text errors, task ids, node token digests, state
values).  Instead each allowlisted table is proposed as a logical JSONL entry
containing only rows that pass type validation and the existing privacy /
credential screens in :mod:`megacook.privacy`; every other row is excluded
and counted by reason.  Tables that carry free text or identifiers, and any
table this code does not recognise, are excluded wholesale -- fail closed.

Nothing from an excluded row, the config file or a prompt is ever echoed:
the manifest carries only entry names, row counts, byte sizes and SHA-256
hashes of the *included* canonical payload.  If leakage cannot be ruled out
(missing/corrupt database, missing core tables, an unreadable denylist, an
invalid private pattern, or a hit when the included payload is rescanned)
the manifest is blocked: ``shareable`` is False and no entries are proposed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from .backup import TABLES as CORE_TABLES
from .backup import list_backups
from .config import ConfigError, state_dir
from .privacy import (
    CREDENTIAL_PATTERNS,
    content_private,
    load_denylist,
    local_only_private,
    redact_patterns,
    redact_text,
)
from .store import MARKER

FORMAT_VERSION = 1
MAX_TEXT_CHARS = 1024
MAX_CONFIG_BYTES = 1024 * 1024
MAX_MARKER_BYTES = 4096
_MAX_INT = 4_000_000_000_000_000_000
_MAX_REAL = 1e18

# Allowlisted tables and the exact columns a shareable row may carry.
# Column kinds: "text", "int", "real"; a trailing "?" means NULL is allowed.
# Any schema drift (missing/extra column) excludes the whole table's rows:
# an unrecognised column could hold anything, so it is never read or echoed.
_CANDIDATE_TABLES = {
    "buckets": (("key", "text"), ("tokens", "real"), ("updated", "real"),
                ("day_start", "real"), ("daily_used", "real")),
    "minute_events": (("bucket", "text"), ("ts", "real")),
    "cooldowns": (("provider", "text"), ("until", "real"),
                  ("failures", "int")),
    "rate_limits": (("id", "int"), ("ts", "real"), ("provider", "text"),
                    ("model", "text"), ("retry_after", "text?")),
    "provider_quota_headers": (
        ("scope", "text"), ("provider", "text"),
        ("remaining_requests", "int?"), ("limit_requests", "int?"),
        ("remaining_tokens", "int?"), ("limit_tokens", "int?"),
        ("reset_at", "real?"), ("updated_at", "real")),
    "priority_usage": (
        ("priority", "text"), ("requests", "int"), ("successful", "int"),
        ("prompt_tokens", "int"), ("completion_tokens", "int"),
        ("total_tokens", "int"), ("reasoning_tokens", "int"),
        ("cached_tokens", "int"), ("no_usage", "int"),
        ("measured_success", "int")),
    "provider_ledger": (
        ("provider", "text"), ("requests", "int"), ("successes", "int"),
        ("failures", "int"), ("rate_limits", "int"),
        ("prompt_tokens", "int"), ("completion_tokens", "int"),
        ("total_tokens", "int"), ("latency_total", "real"),
        ("latency_samples", "int"), ("last_request", "real?"),
        ("last_success", "real?"), ("last_failure", "real?"),
        ("last_rate_limit", "real?"), ("day_start", "real"),
        ("day_requests", "int"), ("day_successes", "int"),
        ("day_failures", "int"), ("day_rate_limits", "int"),
        ("day_total_tokens", "int"), ("recent_updated", "real"),
        ("recent_attempts", "real"), ("recent_successes", "real"),
        ("recent_rate_limits", "real"), ("recent_latency_sum", "real"),
        ("rl_streak", "int")),
    "structured_counts": (("model", "text"), ("valid", "int"),
                          ("invalid", "int"), ("last_at", "real?")),
}

# Known tables that are never shareable, even row by row: free-text errors
# can echo prompts, task ids / request hashes identify client work, state
# values and node rows carry markers, addresses and token digests, and
# prefix-change reasons describe client system prompts.
_EXCLUDED_TABLES = frozenset({
    "events", "usage", "tasks", "task_requests", "prefix_changes",
    "state", "nodes",
})

# A config assignment to a credential-shaped key with a literal value is a
# secret even when the value matches no known credential pattern.  Empty
# values and environment references (``${VAR}``, ``env:VAR``) are fine:
# megacook configs name env vars, they do not hold the secrets themselves.
_CONFIG_SECRET_RE = re.compile(
    r"(?im)^[ \t]*[\"']?[A-Za-z0-9_.-]*"
    r"(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|"
    r"passwd|passphrase|private[_-]?key|credential)"
    r"[A-Za-z0-9_.-]*[\"']?[ \t]*[:=][ \t]*"
    r"[\"']?(?P<value>[^\"'\s#]+)")
_SNAPSHOT_NAME_RE = re.compile(r"^\d{8}T\d{6}Z(?:-\d+)?$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_NAME_RE = re.compile(r"^[A-Za-z0-9_./-]+$")


class ArchiveExportError(RuntimeError):
    """The manifest request itself is invalid (bad cfg or clock)."""


def _check(check_id, status, detail):
    return {"id": check_id, "status": status, "detail": detail}


def _empty_totals():
    return {"entries": 0, "rows_included": 0, "excluded_private": 0,
            "excluded_secret": 0, "excluded_corrupt": 0,
            "excluded_table": 0, "payload_bytes": 0,
            "estimated_tar_bytes": 0}


def _tar_estimate(entries):
    """ustar size: a 512-byte header per entry, payload padded to 512,
    plus the two zero blocks that end a tar archive."""
    total = 1024
    for entry in entries:
        total += 512 + ((entry["bytes"] + 511) // 512) * 512
    return total


def _scan_cfg(cfg, denylist_terms):
    """A cfg copy whose denylist is already loaded, so the per-row privacy
    screens do not re-read (or race) the denylist file for every row."""
    sec = dict(cfg.get("security") or {})
    sec["redact_denylist"] = list(denylist_terms)
    sec["redact_denylist_file"] = ""
    return {**cfg, "security": sec}


def _classify_text(text, scan_cfg, denylist_terms):
    """None if shareable, else "secret" or "private".  Never returns text."""
    if not text:
        return None
    if redact_patterns(text, CREDENTIAL_PATTERNS) != text:
        return "secret"
    if redact_text(text, denylist_terms) != text:
        return "private"
    body = {"messages": [{"role": "user", "content": text}]}
    try:
        if content_private(body, scan_cfg) or local_only_private(body, scan_cfg):
            return "private"
    except Exception:  # noqa: BLE001 - a screen failure must fail closed
        return "private"
    return None


def _valid_value(value, kind):
    nullable = kind.endswith("?")
    base = kind.rstrip("?")
    if value is None:
        return nullable
    if base == "text":
        if not isinstance(value, str) or len(value) > MAX_TEXT_CHARS:
            return False
        if not nullable and not value:
            return False
        # Control characters / surrogates mark a corrupt or planted cell;
        # ordinary provider and model names never contain them.
        return all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in value) \
            and _encodable(value)
    if base == "int":
        return isinstance(value, int) and not isinstance(value, bool) \
            and 0 <= value <= _MAX_INT
    # real
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and 0 <= value <= _MAX_REAL


def _encodable(text):
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _regular_file_state(path):
    """'ok', 'missing', 'symlink' or 'not_regular' via lstat (no following)."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "not_regular", None
    if stat.S_ISLNK(info.st_mode):
        return "symlink", info
    if not stat.S_ISREG(info.st_mode):
        return "not_regular", info
    return "ok", info


def _read_regular(path, cap):
    """Bytes of a regular non-symlink file up to cap, else (None, reason).

    Opens with O_NOFOLLOW and re-checks the inode, so a path swapped for a
    symlink between lstat and open is refused rather than followed onto a
    secret (the same discipline backup.py applies to the config file)."""
    state, info = _regular_file_state(path)
    if state != "ok":
        return None, state
    if info.st_size > cap:
        return None, "oversized"
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None, "unreadable"
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) \
                or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            return None, "symlink"
        chunks = []
        remaining = cap + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    except OSError:
        return None, "unreadable"
    finally:
        os.close(fd)
    if len(data) > cap:
        return None, "oversized"
    return data, None


def _config_entry(config_file, scan_cfg, denylist_terms):
    """(entry or None, disposition dict, checklist item)."""
    if config_file is None:
        return None, {"disposition": "excluded", "reason": "not_provided"}, \
            _check("config_screened", "warn",
                   "no config file was supplied, so none is proposed")
    data, reason = _read_regular(Path(config_file), MAX_CONFIG_BYTES)
    if data is None:
        return None, {"disposition": "excluded", "reason": reason}, \
            _check("config_screened", "warn",
                   f"config file excluded ({reason}); it is never followed "
                   "or echoed")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, {"disposition": "excluded", "reason": "corrupt"}, \
            _check("config_screened", "warn",
                   "config file is not valid UTF-8 and was excluded")
    for match in _CONFIG_SECRET_RE.finditer(text):
        value = match.group("value")
        if value and not value.startswith(("${", "env:", "$")):
            return None, {"disposition": "excluded", "reason": "secret"}, \
                _check("config_screened", "warn",
                       "config file assigns a literal credential and was "
                       "excluded wholesale")
    verdict = _classify_text(text, scan_cfg, denylist_terms)
    if verdict is not None:
        return None, {"disposition": "excluded", "reason": verdict}, \
            _check("config_screened", "warn",
                   f"config file matched the {verdict} screen and was "
                   "excluded wholesale")
    entry = {"name": "config.toml", "kind": "config", "bytes": len(data),
             "sha256": hashlib.sha256(data).hexdigest()}
    return entry, {"disposition": "included", "reason": None}, \
        _check("config_screened", "pass",
               "config file passed the secret/private screens")


def _marker_entry(state_path, scan_cfg, denylist_terms):
    data, reason = _read_regular(state_path / MARKER, MAX_MARKER_BYTES)
    if data is None:
        return None, _check("quota_marker", "warn",
                            f"quota marker excluded ({reason})")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or _classify_text(text, scan_cfg, denylist_terms):
        return None, _check("quota_marker", "warn",
                            "quota marker content failed screening and was "
                            "excluded")
    entry = {"name": MARKER, "kind": "marker", "bytes": len(data),
             "sha256": hashlib.sha256(data).hexdigest()}
    return entry, _check("quota_marker", "pass",
                         "quota marker is a screened regular file")


def _table_report(disposition):
    return {"disposition": disposition, "rows_total": 0, "rows_included": 0,
            "excluded_private": 0, "excluded_secret": 0,
            "excluded_corrupt": 0, "excluded_table": 0}


def _scan_table(db, name, spec, scan_cfg, denylist_terms):
    """Stream one allowlisted table; return (entry, report, rescan_ok)."""
    report = _table_report("included")
    columns = [row[1] for row in db.execute(f'PRAGMA table_info("{name}")')]
    expected = [col for col, _kind in spec]
    digest = hashlib.sha256()
    size = 0
    rescan_ok = True
    verdict_cache = {}

    def classify(text):
        if text not in verdict_cache:
            if len(verdict_cache) >= 10000:
                return _classify_text(text, scan_cfg, denylist_terms)
            verdict_cache[text] = _classify_text(text, scan_cfg, denylist_terms)
        return verdict_cache[text]
    if columns != expected:
        # Schema drift: count the rows, read none of them.
        report["rows_total"] = db.execute(
            f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        report["excluded_corrupt"] = report["rows_total"]
        report["disposition"] = "excluded"
        entry = {"name": f"tables/{name}.jsonl", "kind": "table",
                 "table": name, "rows_included": 0, "bytes": 0,
                 "sha256": digest.hexdigest()}
        return entry, report, rescan_ok
    select = ", ".join(f'"{col}"' for col in expected)
    for row in db.execute(f'SELECT {select} FROM "{name}"'):
        report["rows_total"] += 1
        values = dict(zip(expected, row))
        if any(not _valid_value(values[col], kind) for col, kind in spec):
            report["excluded_corrupt"] += 1
            continue
        verdict = None
        for col, kind in spec:
            if kind.startswith("text") and values[col]:
                verdict = classify(values[col])
                if verdict:
                    break
        if verdict:
            report[f"excluded_{verdict}"] += 1
            continue
        line = (json.dumps(values, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False) + "\n"
                ).encode("ascii")
        # Rescan the exact canonical bytes that would be archived: a hit
        # here means the row screen and the payload disagree, which blocks
        # the whole manifest rather than shipping a doubtful row.
        if _classify_text(line.decode("ascii"), scan_cfg, denylist_terms):
            rescan_ok = False
            continue
        digest.update(line)
        size += len(line)
        report["rows_included"] += 1
    entry = {"name": f"tables/{name}.jsonl", "kind": "table", "table": name,
             "rows_included": report["rows_included"], "bytes": size,
             "sha256": digest.hexdigest()}
    return entry, report, rescan_ok


def build_archive_export_manifest(cfg, config_file=None, clock=time.time,
                                  include_backup_inventory=False):
    """Build the dry-run manifest.  Reads only; writes/exports nothing.

    ``cfg`` is a validated megacook config (only ``server.state_dir`` and
    the ``security`` screens are consulted).  ``config_file`` is the config
    that would be archived; omit it to propose no config entry.  Backup
    snapshots are inventoried only on request and are never proposed as
    entries, because a snapshot holds the unfiltered database and config.
    """
    if not isinstance(cfg, dict):
        raise ArchiveExportError("cfg must be a config mapping")
    try:
        state_path = state_dir(cfg)
    except ConfigError:
        raise ArchiveExportError(
            "cfg has no usable server.state_dir") from None
    try:
        now = float(clock())
    except (TypeError, ValueError, OverflowError):
        raise ArchiveExportError("clock must return epoch seconds") from None
    if not math.isfinite(now) or now < 0 or now > 253402300799:
        raise ArchiveExportError("clock must return finite epoch seconds")

    manifest = {
        "kind": "megacook-archive-export-manifest",
        "format_version": FORMAT_VERSION,
        "generated_at": datetime.fromtimestamp(
            now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": True,
        "writes_performed": False,
        "shareable": False,
        "blocked_reasons": [],
        "entries": [],
        "tables": {},
        "config": {"disposition": "excluded", "reason": "not_screened"},
        "backups": {"count": None, "latest": None, "included": False},
        "totals": _empty_totals(),
        "size_estimate_method": "ustar: 512-byte header per entry, "
                                "payload padded to 512, 1024 end blocks; "
                                "compression not estimated",
        "verification_checklist": [],
    }
    checks = manifest["verification_checklist"]
    blocked = manifest["blocked_reasons"]

    # Privacy screens must be usable before anything is classified: an
    # unreadable denylist or an uncompilable pattern means private rows
    # cannot be ruled out, so the whole manifest blocks.
    if cfg.get("security") is not None and not isinstance(cfg.get("security"), dict):
        raise ArchiveExportError("cfg security must be a mapping")
    sec = cfg.get("security") or {}
    for field in ("private_patterns", "private_markers", "redact_denylist"):
        value = sec.get(field)
        if value is not None and (not isinstance(value, (list, tuple))
                                  or any(not isinstance(v, str) for v in value)):
            blocked.append("invalid_private_pattern")
            break
    for pattern in sec.get("private_patterns") or []:
        if not isinstance(pattern, str) or not pattern:
            blocked.append("invalid_private_pattern")
            break
        try:
            re.compile(pattern)
        except re.error:
            blocked.append("invalid_private_pattern")
            break
    try:
        denylist_terms = load_denylist(cfg)
    except (OSError, ValueError):
        denylist_terms = []
        blocked.append("denylist_unavailable")
    if blocked:
        checks.append(_check(
            "privacy_screens_usable", "fail",
            "denylist or private patterns are unusable; private rows "
            "cannot be ruled out"))
        checks.append(_check("no_writes_performed", "pass",
                             "manifest only; nothing was written or exported"))
        return manifest
    checks.append(_check("privacy_screens_usable", "pass",
                         "denylist loaded and private patterns compile"))
    scan_cfg = _scan_cfg(cfg, denylist_terms)

    db_path = state_path / "megacook.sqlite3"
    state, info = _regular_file_state(db_path)
    if state != "ok" or info.st_size <= 0:
        blocked.append(f"database_{state if state != 'ok' else 'empty'}")
        checks.append(_check("database_present", "fail",
                             "quota database is missing, empty, a symlink "
                             "or not a regular file"))
        checks.append(_check("no_writes_performed", "pass",
                             "manifest only; nothing was written or exported"))
        return manifest
    checks.append(_check("database_present", "pass",
                         "quota database is a non-empty regular file"))

    wal_state, _wal = _regular_file_state(Path(f"{db_path}-wal"))
    uri = "file:" + urllib.parse.quote(str(db_path)) + "?mode=ro"
    if wal_state == "missing":
        # No WAL to replay: immutable=1 guarantees the read creates no
        # -shm/-wal side files.  With a WAL present, plain mode=ro is
        # required to see committed rows still living in it.
        uri += "&immutable=1"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=5)
    except sqlite3.Error:
        blocked.append("database_unreadable")
        checks.append(_check("database_integrity", "fail",
                             "quota database could not be opened read-only"))
        checks.append(_check("no_writes_performed", "pass",
                             "manifest only; nothing was written or exported"))
        return manifest
    entries = []
    rescan_ok = True
    try:
        db.execute("BEGIN")  # one consistent snapshot for every table
        try:
            row = db.execute("PRAGMA integrity_check").fetchone()
            integrity_ok = bool(row) and row[0] == "ok"
            names = [r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        except sqlite3.Error:
            integrity_ok = False
            names = []
        if not integrity_ok:
            blocked.append("database_integrity_failed")
            checks.append(_check("database_integrity", "fail",
                                 "PRAGMA integrity_check did not return ok"))
            return _finish(manifest, checks)
        checks.append(_check("database_integrity", "pass",
                             "PRAGMA integrity_check returned ok"))
        missing_core = [name for name in CORE_TABLES if name not in names]
        if missing_core:
            blocked.append("core_tables_missing")
            checks.append(_check("core_tables_present", "fail",
                                 "core quota tables are missing; the archive "
                                 "would be misleading"))
            return _finish(manifest, checks)
        checks.append(_check("core_tables_present", "pass",
                             "all core quota tables are present"))

        for name in names:
            if name in _CANDIDATE_TABLES:
                entry, report, table_rescan = _scan_table(
                    db, name, _CANDIDATE_TABLES[name], scan_cfg,
                    denylist_terms)
                entries.append(entry)
                manifest["tables"][name] = report
                rescan_ok = rescan_ok and table_rescan
            else:
                # A planted table name is untrusted text: never echo it.
                # Only plain identifiers are reported by name; anything
                # else merges into one unrecognised bucket, unread.
                safe_name = name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) \
                    else "unrecognised_table"
                report = manifest["tables"].get(safe_name) or _table_report("excluded")
                try:
                    quoted = '"' + name.replace('"', '""') + '"'
                    report["rows_total"] += db.execute(
                        f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
                except sqlite3.Error:
                    blocked.append("table_unreadable")
                report["excluded_table"] = report["rows_total"]
                manifest["tables"][safe_name] = report
        for name in sorted(_CANDIDATE_TABLES):
            if name not in manifest["tables"]:
                report = _table_report("missing")
                manifest["tables"][name] = report
    except sqlite3.Error:
        blocked.append("database_unreadable")
        checks.append(_check("database_read", "fail",
                             "quota database could not be read"))
        return _finish(manifest, checks)
    finally:
        try:
            db.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        db.close()

    unknown = [n for n in manifest["tables"]
               if n not in _CANDIDATE_TABLES and n not in _EXCLUDED_TABLES]
    checks.append(_check(
        "unrecognised_tables_excluded", "warn" if unknown else "pass",
        "unrecognised tables are excluded wholesale" if unknown
        else "no unrecognised tables"))
    checks.append(_check(
        "sensitive_tables_excluded", "pass",
        "free-text/identifier tables (events, usage, tasks, state, nodes, "
        "...) are excluded wholesale"))
    if not rescan_ok:
        blocked.append("included_payload_rescan_failed")
    checks.append(_check(
        "included_payload_rescan", "pass" if rescan_ok else "fail",
        "canonical included payload rescanned clean" if rescan_ok
        else "included payload rescanned with a private/secret hit"))

    config_entry, manifest["config"], config_check = _config_entry(
        config_file, scan_cfg, denylist_terms)
    checks.append(config_check)
    if config_entry is not None:
        entries.append(config_entry)
    marker_entry, marker_check = _marker_entry(
        state_path, scan_cfg, denylist_terms)
    checks.append(marker_check)
    if marker_entry is not None:
        entries.append(marker_entry)

    if include_backup_inventory:
        try:
            snaps = list_backups(cfg)
            latest = snaps[-1].name if snaps else None
            manifest["backups"] = {
                "count": len(snaps),
                "latest": latest if latest and _SNAPSHOT_NAME_RE.match(latest)
                else None,
                "included": False,
            }
            checks.append(_check(
                "backup_snapshots_excluded", "pass",
                "raw backup snapshots hold unfiltered data and are never "
                "proposed as entries"))
        except Exception:  # noqa: BLE001 - inventory is advisory only
            checks.append(_check(
                "backup_snapshots_excluded", "warn",
                "backup inventory unavailable; snapshots are still never "
                "proposed as entries"))
    else:
        checks.append(_check(
            "backup_snapshots_excluded", "pass",
            "raw backup snapshots are never proposed as entries"))

    totals = manifest["totals"]
    for report in manifest["tables"].values():
        for key in ("rows_included", "excluded_private", "excluded_secret",
                    "excluded_corrupt", "excluded_table"):
            totals[key] += report[key]
    checks.append(_check(
        "corrupt_rows_excluded",
        "warn" if totals["excluded_corrupt"] else "pass",
        "corrupt/schema-drifted rows were excluded and counted"
        if totals["excluded_corrupt"] else "no corrupt rows found"))

    if blocked:
        return _finish(manifest, checks)
    entries.sort(key=lambda e: e["name"])
    manifest["entries"] = entries
    totals["entries"] = len(entries)
    totals["payload_bytes"] = sum(e["bytes"] for e in entries)
    totals["estimated_tar_bytes"] = _tar_estimate(entries)
    manifest["shareable"] = True
    return _finish(manifest, checks)


def _finish(manifest, checks):
    if manifest["blocked_reasons"]:
        manifest["shareable"] = False
        manifest["entries"] = []
        manifest["totals"]["entries"] = 0
        manifest["totals"]["payload_bytes"] = 0
        manifest["totals"]["estimated_tar_bytes"] = 0
        manifest["totals"]["rows_included"] = 0
    checks.append(_check("no_writes_performed", "pass",
                         "manifest only; nothing was written, exported or "
                         "deleted"))
    checks.append(_check(
        "verify_before_sharing", "warn",
        "re-run this manifest immediately before any real export and "
        "compare hashes; this dry run exports nothing"))
    return manifest


def verify_manifest(manifest):
    """Internal-consistency check of a manifest dict; problem codes only."""
    problems = []
    if not isinstance(manifest, dict) \
            or manifest.get("kind") != "megacook-archive-export-manifest" \
            or manifest.get("format_version") != FORMAT_VERSION:
        return {"ok": False, "problems": ["unrecognised_manifest"]}
    entries = manifest.get("entries")
    totals = manifest.get("totals")
    blocked = manifest.get("blocked_reasons")
    if not isinstance(entries, list) or not isinstance(totals, dict) \
            or not isinstance(blocked, list):
        return {"ok": False, "problems": ["malformed_manifest"]}
    if manifest.get("shareable") and blocked:
        problems.append("shareable_with_blockers")
    if blocked and entries:
        problems.append("entries_proposed_while_blocked")
    if manifest.get("dry_run") is not True \
            or manifest.get("writes_performed") is not False:
        problems.append("not_a_dry_run")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            problems.append("malformed_entry")
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not _ENTRY_NAME_RE.match(name) \
                or name.startswith("/") or ".." in name.split("/"):
            problems.append("unsafe_entry_name")
        elif name in seen:
            problems.append("duplicate_entry_name")
        seen.add(name)
        if not isinstance(entry.get("sha256"), str) \
                or not _HEX64_RE.match(entry["sha256"]):
            problems.append("invalid_entry_hash")
        size = entry.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            problems.append("invalid_entry_size")
    valid = [e for e in entries if isinstance(e, dict)
             and isinstance(e.get("bytes"), int)
             and not isinstance(e.get("bytes"), bool) and e["bytes"] >= 0]
    if totals.get("entries") != len(entries):
        problems.append("entry_count_mismatch")
    if totals.get("payload_bytes") != sum(e["bytes"] for e in valid):
        problems.append("payload_bytes_mismatch")
    expected_tar = _tar_estimate(valid) if valid else 0
    if totals.get("estimated_tar_bytes") != expected_tar:
        problems.append("estimated_tar_bytes_mismatch")
    rows = sum(e.get("rows_included", 0) for e in valid
               if isinstance(e.get("rows_included", 0), int))
    if totals.get("rows_included") != rows:
        problems.append("rows_included_mismatch")
    return {"ok": not problems, "problems": sorted(set(problems))}


def format_archive_export_manifest(manifest):
    """Plain-text summary.  Renders only names, counts, sizes and hashes
    from known fields, so a foreign or tampered manifest cannot smuggle
    row/config content into the output."""
    if not isinstance(manifest, dict):
        raise ArchiveExportError("manifest must be a mapping")
    lines = [
        "megacook archive-export manifest (dry run; nothing exported)",
        f"shareable: {'yes' if manifest.get('shareable') else 'no'}",
    ]
    blocked = manifest.get("blocked_reasons") or []
    if blocked:
        lines.append("blocked: " + ", ".join(
            str(r) for r in blocked if isinstance(r, str)
            and re.fullmatch(r"[a-z_]+", r)))
    totals = manifest.get("totals") or {}
    lines.append(
        "totals: entries={entries} rows_included={rows} "
        "excluded_private={priv} excluded_secret={sec} "
        "excluded_corrupt={cor} excluded_table={tab} "
        "payload_bytes={payload} estimated_tar_bytes={tar}".format(
            entries=_safe_int(totals.get("entries")),
            rows=_safe_int(totals.get("rows_included")),
            priv=_safe_int(totals.get("excluded_private")),
            sec=_safe_int(totals.get("excluded_secret")),
            cor=_safe_int(totals.get("excluded_corrupt")),
            tab=_safe_int(totals.get("excluded_table")),
            payload=_safe_int(totals.get("payload_bytes")),
            tar=_safe_int(totals.get("estimated_tar_bytes"))))
    for entry in manifest.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        digest = entry.get("sha256")
        # Only the entry names this module itself proposes may render;
        # a tampered manifest cannot smuggle arbitrary text through one.
        known = {"config.toml", MARKER} | {
            f"tables/{t}.jsonl" for t in _CANDIDATE_TABLES}
        if name not in known:
            continue
        lines.append("  {name} bytes={size} rows={rows} sha256={digest}".format(
            name=name, size=_safe_int(entry.get("bytes")),
            rows=_safe_int(entry.get("rows_included")),
            digest=digest if isinstance(digest, str)
            and _HEX64_RE.match(digest) else "invalid"))
    lines.append("verification checklist:")
    for item in manifest.get("verification_checklist") or []:
        if not isinstance(item, dict):
            continue
        check_id, status = item.get("id"), item.get("status")
        if isinstance(check_id, str) and re.fullmatch(r"[a-z_]+", check_id) \
                and status in ("pass", "warn", "fail"):
            lines.append(f"  [{status}] {check_id}")
    return "\n".join(lines) + "\n"


def _safe_int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) \
        and value >= 0 else 0
