"""Offline integrity audit for the persistent response cache.

``ResponseCache`` loading is destructive by design: corrupt, expired and
over-capacity records are silently unlinked so a bad cache can never block
startup, and ``megacook cache`` builds a cache just to snapshot it.  There
was no way to ask, beforehand and without side effects, *what* is in the
cache directory, whether any of it should never have been stored, and what
a cleanup would keep versus quarantine.

This module answers that question read-only.  It never creates, moves,
chmods or deletes anything, never instantiates ``ResponseCache`` (whose
constructor loads and prunes), and reports hashes only: entry ids are
SHA-256 of the filename, key hashes are SHA-256 of the record key, and no
filename, key, model, prompt or answer text is ever copied into the report.

Checks, composed from the existing cache/privacy rules:

* orphan -- filename is not ``sha256(key).json`` (the only name
  ``ResponseCache._path`` writes), or the key is absent from a caller
  supplied known-key set;
* expired / expiry_beyond_ttl -- expiry at or before ``now``, or further
  out than one TTL (a record this cache could not have written, which
  would otherwise never expire);
* corrupt / oversized -- strict JSON (duplicate keys and NaN/Infinity
  rejected, as on load), wrong record shape, error/choiceless body, or a
  value larger than ``max_bytes``;
* refused_symlink / refused_non_regular / hardlink -- planted links, FIFOs,
  directories and multiply-linked files are counted, never followed or
  opened (a FIFO must not block the audit);
* private_content -- answer text (or a persisted prompt) that
  ``privacy.content_private`` / ``local_only_private`` flag, or provenance
  claiming private trust.  The on-disk record carries no trust field -- the
  key is an opaque hash -- so isolation cannot be proved offline and such
  entries are quarantine candidates for operator review, not proof of a
  leak;
* opt_out_violation -- embedded provenance (request/headers/metadata)
  showing ``cache_opt_out`` was in force.  Absence of provenance proves
  nothing about the original request; only a positive marker is flagged;
* unexpected_fields -- anything beyond ``{key, expires, value:{model,
  body}}``, the only shape the router persists;
* permissive_mode -- group/other-accessible record files (writes are 0600);
* over_capacity -- beyond ``max_entries`` / ``max_bytes``, keeping the
  newest suffix exactly as load-time eviction would.

The result is a keep/quarantine *plan*.  Acting on it is the operator's
decision; this audit deletes nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import time
from pathlib import Path

from .cache import _validate_limit, _validate_ttl, cache_opt_out
from .privacy import content_private, local_only_private, tagged_private

__all__ = ["audit_cache_directory", "format_cache_integrity_report", "REASONS"]

REASONS = (
    "orphan", "expired", "expiry_beyond_ttl", "corrupt", "oversized",
    "refused_symlink", "refused_non_regular", "hardlink", "private_content",
    "opt_out_violation", "unexpected_fields", "permissive_mode",
    "duplicate_key", "over_capacity",
)
_RECORD_NAME = re.compile(r"^[0-9a-f]{64}\.json$")
_ID = re.compile(r"^[0-9a-f]{64}$")
# Mirror ResponseCache._RECORD_SLACK_BYTES: wrapper around the value.
_RECORD_SLACK_BYTES = 8192
_PROVENANCE_KEYS = ("request", "headers", "metadata", "origin", "context")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def _strict_json(raw: bytes):
    def reject_constant(name):
        raise ValueError(f"non-finite JSON constant {name}")

    def reject_duplicates(pairs):
        obj = {}
        for key, item in pairs:
            if key in obj:
                raise ValueError("duplicate key in cache record")
            obj[key] = item
        return obj

    return json.loads(raw.decode("utf-8"), parse_constant=reject_constant,
                      object_pairs_hook=reject_duplicates)


class _Refused(Exception):
    """Entry swapped for a link/non-regular/hardlink between lstat and open."""


def _read_bounded(dir_fd, name, cap):
    """Read one regular file without following links; bytes or None if huge."""
    fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise _Refused
        chunks, total = [], 0
        while total <= cap:
            chunk = os.read(fd, min(65536, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return None if total > cap else b"".join(chunks)
    finally:
        os.close(fd)


def _provenance(record, value, body):
    """(candidate body, candidate headers, containers) from provenance fields.

    Only provenance containers are inspected for opt-out/trust markers --
    never answer content, where the words are just text.
    """
    containers = []

    def collect(source, depth):
        if not isinstance(source, dict) or depth > 4:
            return
        containers.append(source)
        for key in _PROVENANCE_KEYS:
            collect(source.get(key), depth + 1)

    for source in (record, value, body):
        if isinstance(source, dict):
            # A container may itself be the provenance (flags inline), but
            # the completion body is answer content, not provenance.
            if source is not body:
                containers.append(source)
            for key in _PROVENANCE_KEYS:
                collect(source.get(key), 0)
    body_candidate, headers = {}, {}
    for container in containers:
        if container.get("cache") is False:
            body_candidate["cache"] = False
        if isinstance(container.get("messages"), list):
            body_candidate.setdefault("messages", container["messages"])
        if isinstance(container.get("metadata"), dict):
            body_candidate.setdefault("metadata", container["metadata"])
        for key, item in container.items():
            if isinstance(key, str) and isinstance(item, (str, int, float, bool)):
                headers.setdefault(key.lower().replace("_", "-"), item)
    return body_candidate, headers, containers


def _private_flagged(messages, cfg) -> bool:
    if not messages:
        return False
    probe = {"messages": messages}
    try:
        return bool(content_private(probe, cfg) or local_only_private(probe, cfg))
    except Exception:  # noqa: BLE001 - a broken privacy config fails closed
        return True


def _inspect(record, cfg):
    """(reasons, key, expires, value_bytes) for one parsed record."""
    reasons = set()
    if not isinstance(record, dict):
        return {"corrupt"}, None, None, None
    if set(record) - {"key", "expires", "value"}:
        reasons.add("unexpected_fields")
    key, expires, value = record.get("key"), record.get("expires"), record.get("value")
    if not isinstance(key, str) or not key:
        reasons.add("corrupt")
        key = None
    if isinstance(expires, bool) or not isinstance(expires, (int, float)):
        reasons.add("corrupt")
        expires = None
    else:
        try:
            if not math.isfinite(expires):
                reasons.add("corrupt")
                expires = None
        except OverflowError:  # huge int expiry: never expires, corrupt
            reasons.add("corrupt")
            expires = None
    body = value.get("body") if isinstance(value, dict) else None
    if not isinstance(value, dict) or not isinstance(body, dict):
        reasons.add("corrupt")
        value, body = {}, {}
    if set(value) - {"model", "body"}:
        reasons.add("unexpected_fields")
    if not isinstance(value.get("model"), str) or not value.get("model"):
        reasons.add("corrupt")
    choices = body.get("choices")
    if body.get("error") or not isinstance(choices, list) or not choices \
            or not all(isinstance(c, dict) and isinstance(c.get("message"), dict)
                       for c in choices):
        reasons.add("corrupt")
        choices = choices if isinstance(choices, list) else []
    try:
        value_bytes = len(json.dumps(value, ensure_ascii=False,
                                     allow_nan=False).encode())
    except (TypeError, ValueError, RecursionError):
        reasons.add("corrupt")
        value_bytes = None
    # A persisted prompt/input is a violation whatever it says: legitimate
    # records hold only the answer.
    if any(isinstance(src, dict) and {"prompt", "messages", "input"} & set(src)
           for src in (record, value)):
        reasons.add("private_content")

    candidate, headers, containers = _provenance(record, value, body)
    if cache_opt_out(candidate, headers):
        reasons.add("opt_out_violation")
    if tagged_private(candidate, headers) or any(
            c.get("private") is True or c.get("local_only") is True
            or str(c.get("trust") or c.get("classification") or "").strip().lower()
            not in ("", "public", "0", "false", "no")
            for c in containers):
        reasons.add("private_content")
    messages = [c["message"] for c in choices if isinstance(c, dict)
                and isinstance(c.get("message"), dict)]
    # A persisted prompt is never part of a legitimate record; scan it too.
    if isinstance(candidate.get("messages"), list):
        messages = messages + [m for m in candidate["messages"]
                               if isinstance(m, dict)]
    if _private_flagged(messages, cfg):
        reasons.add("private_content")
    return reasons, key, expires, value_bytes


def audit_cache_directory(directory, *, now=None, ttl_seconds=300,
                          max_entries=256, max_bytes=8 * 1024 * 1024,
                          cfg=None, known_keys=None, max_scan=4096) -> dict:
    """Audit a persistent-cache directory read-only; see module docstring."""
    ttl = _validate_ttl(ttl_seconds)
    max_entries = _validate_limit("max_entries", max_entries)
    max_bytes = _validate_limit("max_bytes", max_bytes)
    max_scan = _validate_limit("max_scan", max_scan)
    if now is None:
        now = time.time()
    try:
        now_ok = not isinstance(now, bool) and isinstance(now, (int, float)) \
            and math.isfinite(now)
    except OverflowError:
        now_ok = False
    if not now_ok:
        raise ValueError("now must be a finite number")
    now = float(now)
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a dict")
    known = None
    if known_keys is not None:
        try:
            known = {k for k in known_keys if isinstance(k, str)}
        except TypeError:
            raise ValueError("known_keys must be an iterable of strings") from None

    report = {
        "ok": False,
        "directory_status": "ok",
        "directory_mode_permissive": False,
        "scanned": 0,
        "truncated": False,
        "counts": {reason: 0 for reason in REASONS},
        "entries": [],
        "plan": {"keep": [], "quarantine": []},
        "limits": {"ttl_seconds": ttl, "max_entries": max_entries,
                   "max_bytes": max_bytes, "max_scan": max_scan},
        "deletes_nothing": True,
        "content_echoed": False,
    }
    try:
        path = Path(directory).expanduser()
    except (TypeError, ValueError):
        raise ValueError("directory must be a path") from None
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        report["directory_status"] = "missing"
        return report
    except OSError:
        report["directory_status"] = "unreadable"
        return report
    if stat.S_ISLNK(info.st_mode):
        report["directory_status"] = "symlink"
        return report
    if not stat.S_ISDIR(info.st_mode):
        report["directory_status"] = "not_directory"
        return report
    report["directory_mode_permissive"] = bool(info.st_mode & 0o077)
    try:
        # Pin the directory inode: entries are opened relative to this fd,
        # so swapping the path mid-audit cannot redirect the scan.
        dir_fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        report["directory_status"] = "unreadable"
        return report
    try:
        names = []
        try:
            with os.scandir(dir_fd) as scan:
                for entry in scan:
                    if len(names) > max_scan:
                        break
                    names.append(entry.name)
        except OSError:
            report["directory_status"] = "unreadable"
            return report
        if len(names) > max_scan:
            report["truncated"] = True
            names = names[:max_scan]
        names.sort()
        report["scanned"] = len(names)

        entries, seen_keys = [], set()
        for name in names:
            entry = {"id": _hash(name), "key_hash": None, "size_bytes": None,
                     "expires_in_seconds": None, "action": "quarantine",
                     "reasons": [], "_mtime": 0.0, "_value_bytes": 0}
            reasons = set()
            try:
                info = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                reasons.add("corrupt")
                entry["reasons"] = sorted(reasons)
                entries.append(entry)
                continue
            entry["_mtime"] = info.st_mtime
            if stat.S_ISLNK(info.st_mode):
                reasons.add("refused_symlink")
            elif not stat.S_ISREG(info.st_mode):
                reasons.add("refused_non_regular")
            elif info.st_nlink != 1:
                reasons.add("hardlink")
                entry["size_bytes"] = info.st_size
            else:
                entry["size_bytes"] = info.st_size
                if info.st_mode & 0o077:
                    reasons.add("permissive_mode")
                if not _RECORD_NAME.match(name):
                    reasons.add("orphan")
                cap = max_bytes + _RECORD_SLACK_BYTES
                if info.st_size > cap:
                    reasons.add("oversized")
                else:
                    try:
                        raw = _read_bounded(dir_fd, name, cap)
                    except _Refused:
                        raw = b""
                        reasons.add("refused_non_regular")
                    except OSError:
                        raw = b""
                        reasons.add("corrupt")
                    if raw is None:
                        reasons.add("oversized")
                    elif raw:
                        try:
                            record = _strict_json(raw)
                        except (ValueError, RecursionError):
                            reasons.add("corrupt")
                        else:
                            found, key, expires, value_bytes = _inspect(record, cfg)
                            reasons |= found
                            if value_bytes is not None:
                                entry["_value_bytes"] = value_bytes
                                if value_bytes > max_bytes:
                                    reasons.add("oversized")
                            if key is not None:
                                entry["key_hash"] = _hash(key)
                                if name != entry["key_hash"] + ".json":
                                    reasons.add("orphan")
                                if known is not None and key not in known:
                                    reasons.add("orphan")
                                if entry["key_hash"] in seen_keys:
                                    reasons.add("duplicate_key")
                                seen_keys.add(entry["key_hash"])
                            if expires is not None:
                                entry["expires_in_seconds"] = round(
                                    max(-1e9, min(1e9, expires - now)), 3)
                                if expires <= now:
                                    reasons.add("expired")
                                elif expires > now + ttl + 1.0:
                                    reasons.add("expiry_beyond_ttl")
                    elif not reasons:
                        reasons.add("corrupt")  # empty file
            entry["reasons"] = sorted(reasons)
            entries.append(entry)

        # Capacity, mirroring load: newest suffix kept, the rest excess.
        candidates = [e for e in entries if not e["reasons"]]
        candidates.sort(key=lambda e: (e["_mtime"], e["id"]), reverse=True)
        kept, kept_bytes = 0, 0
        for entry in candidates:
            if kept < max_entries and kept_bytes + entry["_value_bytes"] <= max_bytes:
                kept += 1
                kept_bytes += entry["_value_bytes"]
                entry["action"] = "keep"
            else:
                # No skipping: once the suffix is full, all older entries
                # are excess even if a small one would still fit.
                kept = max_entries
                entry["reasons"] = ["over_capacity"]
        for entry in entries:
            for reason in entry["reasons"]:
                report["counts"][reason] += 1
            report["plan"][entry["action"]].append(entry["id"])
            del entry["_mtime"], entry["_value_bytes"]
        entries.sort(key=lambda e: e["id"])
        report["entries"] = entries
        report["plan"]["keep"].sort()
        report["plan"]["quarantine"].sort()
        report["ok"] = not report["truncated"] \
            and not report["directory_mode_permissive"] \
            and not report["plan"]["quarantine"]
        return report
    finally:
        os.close(dir_fd)


def format_cache_integrity_report(report) -> str:
    """Hash-only text rendering; forged report content is refused."""
    if not isinstance(report, dict) or not isinstance(report.get("entries"), list) \
            or not isinstance(report.get("counts"), dict) \
            or report.get("directory_status") not in (
                "ok", "missing", "symlink", "not_directory", "unreadable") \
            or isinstance(report.get("scanned"), bool) \
            or not isinstance(report.get("scanned"), int) \
            or report["scanned"] < 0:
        raise ValueError("not a cache integrity report")
    lines = [
        f"cache-integrity ok={bool(report.get('ok'))} "
        f"directory={report.get('directory_status')} "
        f"scanned={report.get('scanned')} truncated={bool(report.get('truncated'))}",
    ]
    for reason in REASONS:
        count = report["counts"].get(reason, 0)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("not a cache integrity report")
        if count:
            lines.append(f"  {reason}={count}")
    for entry in report["entries"]:
        if not isinstance(entry, dict) or not _ID.match(str(entry.get("id") or "")) \
                or entry.get("action") not in ("keep", "quarantine") \
                or not isinstance(entry.get("reasons"), list) \
                or any(r not in REASONS for r in entry["reasons"]):
            raise ValueError("not a cache integrity report")
        suffix = (" " + ",".join(entry["reasons"])) if entry["reasons"] else ""
        lines.append(f"{entry['action']} {entry['id']}{suffix}")
    lines.append("plan only: nothing was deleted, moved or modified")
    return "\n".join(lines) + "\n"
