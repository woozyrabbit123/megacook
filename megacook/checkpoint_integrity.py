"""Offline, read-only integrity audit of worker checkpoints.

The existing reads cannot answer "which checkpoints on disk are provably
good?" without side effects: ``CheckpointStore.all_checkpoints()`` (and
therefore ``summary()``/``prune()``) *moves* corrupt files into
``quarantine/`` as it scans, and ``load()`` follows symlinks and reports no
hash.  After a crash, a disk scare or a restore from a copied state
directory, an operator needs the verdicts first and the moves later, if at
all.

:func:`audit_checkpoints` composes the existing checkpoint schema
(:func:`megacook.worker_checkpoint._validate_checkpoint`, the same strict
check recovery uses -- deliberately not ``CheckpointStore``, whose
constructor creates and chmods the directory) with the fail-closed file
handling of :mod:`megacook.private_fs` / :mod:`megacook.backup`:
``lstat`` first, ``O_NOFOLLOW`` opens, regular-file and single-link checks
on the opened inode, bounded reads.  It reports, per checkpoint file in
the live directory and in ``quarantine/``:

* a verdict -- ``ok``, ``corrupt``, ``truncated``, ``schema_invalid``,
  ``unsupported_version``, ``filename_mismatch``, ``hash_mismatch``,
  ``symlink_refused``, ``not_regular_file``, ``hardlink_refused``,
  ``too_large``, ``unreadable`` or ``changed_during_read``;
* the SHA-256 and size of every regular file it read (the backup
  manifest idea, applied to checkpoints), optionally checked against
  caller-supplied ``expected_sha256`` digests;
* the newest provably-good checkpoint per job (and per worker instance),
  where "provably good" means: regular single-link file, strict JSON
  (no duplicate keys, no NaN/Infinity), schema-valid, filename matching
  ``checkpoint_key(job_id)``, and hash matching when an expected digest
  was supplied;
* a dry-run quarantine plan for bad live files.

It deletes, moves, restores and chmods nothing, creates no directory,
and never echoes checkpoint content: only hash, size and -- when the
filename proves it belongs to that job -- job id, status, worker
instance and timestamps.  Schema/parse error text is mapped to fixed
verdict codes because the underlying messages embed field values.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from .worker_checkpoint import (
    QUARANTINE_DIR, CheckpointError, _validate_checkpoint, checkpoint_key,
)

DEFAULT_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_ENTRIES = 10_000
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_MANUAL = {"symlink_refused", "not_regular_file", "hardlink_refused"}


def _strict_loads(text: str):
    """json.loads rejecting duplicate keys and NaN/Infinity constants."""
    def reject_constant(name):
        raise ValueError("non-finite JSON constant")

    def reject_duplicates(pairs):
        obj = {}
        for key, item in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = item
        return obj

    return json.loads(text, parse_constant=reject_constant,
                      object_pairs_hook=reject_duplicates)


def _parse_verdict(raw: bytes):
    """(data, verdict): data only when strict JSON parses to an object."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "corrupt"
    if not text.strip():
        return None, "truncated"
    try:
        data = _strict_loads(text)
    except json.JSONDecodeError as e:
        # A half-written checkpoint fails at (or in an unterminated
        # string reaching) end-of-input; garbage fails mid-input, and
        # trailing data after a complete document is corruption, not
        # truncation.
        if e.msg.startswith("Extra data"):
            return None, "corrupt"
        if e.msg.startswith("Unterminated string") or e.pos >= len(text.rstrip()):
            return None, "truncated"
        return None, "corrupt"
    except (ValueError, RecursionError):
        return None, "corrupt"
    if not isinstance(data, dict):
        return None, "schema_invalid"
    return data, None


def _filename_matches(name: str, job_id: str, location: str) -> bool:
    key = checkpoint_key(job_id)
    if name == key + ".json":
        return True
    # Quarantined generations are "<key>.<reason>.<ns>.json".
    return location == "quarantine" and name.startswith(key + ".") \
        and name.endswith(".json")


def _audit_file(path: Path, location: str, max_bytes: int,
                expected: str | None) -> dict:
    entry = {"name": path.name, "location": location, "verdict": None,
             "ok": False, "sha256": None, "size_bytes": None,
             "job_id": None, "status": None, "worker": None,
             "updated_at": None, "warnings": []}
    try:
        before = os.lstat(path)
    except OSError:
        entry["verdict"] = "unreadable"
        return entry
    if stat.S_ISLNK(before.st_mode):
        entry["verdict"] = "symlink_refused"
        return entry
    if not stat.S_ISREG(before.st_mode):
        entry["verdict"] = "not_regular_file"  # FIFO/device/dir: never opened
        return entry
    if before.st_nlink != 1:
        entry["verdict"] = "hardlink_refused"
        return entry
    entry["size_bytes"] = before.st_size
    if before.st_size > max_bytes:
        entry["verdict"] = "too_large"
        return entry
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) \
        | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        entry["verdict"] = "unreadable"
        return entry
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 \
                or (opened.st_ino, opened.st_dev) != (before.st_ino, before.st_dev):
            entry["verdict"] = "changed_during_read"
            return entry
        chunks, total = [], 0
        while total <= max_bytes:
            chunk = os.read(fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        after = os.fstat(fd)
    except OSError:
        entry["verdict"] = "unreadable"
        return entry
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if total > max_bytes:
        entry["verdict"] = "too_large"
        entry["size_bytes"] = total
        return entry
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns) \
            or len(raw) != before.st_size:
        entry["verdict"] = "changed_during_read"
        return entry
    entry["sha256"] = hashlib.sha256(raw).hexdigest()
    entry["size_bytes"] = len(raw)
    data, verdict = _parse_verdict(raw)
    if verdict is not None:
        entry["verdict"] = verdict
        return entry
    try:
        _validate_checkpoint(data, path.name)
    except CheckpointError as e:
        entry["verdict"] = "unsupported_version" \
            if "unsupported checkpoint version" in str(e) else "schema_invalid"
        return entry
    except (OverflowError, ValueError, RecursionError):
        # e.g. a 400-digit timestamp overflows math.isfinite in the schema
        # check; that is a corrupt checkpoint, not an audit crash.
        entry["verdict"] = "schema_invalid"
        return entry
    if not _filename_matches(path.name, data["job_id"], location):
        entry["verdict"] = "filename_mismatch"
        return entry
    # Filename proves this metadata belongs to the named job; content
    # fields (answer/error/session/prompt) are never copied out.
    entry["job_id"] = data["job_id"]
    entry["status"] = data["status"]
    owner = data.get("owner")
    if isinstance(owner, dict) and isinstance(owner.get("instance"), str) \
            and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", owner["instance"]):
        entry["worker"] = owner["instance"]
    for field in ("updated_at", "created_at"):
        value = data.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool) \
                and math.isfinite(value):
            entry["updated_at"] = float(value)
            break
    if expected is not None and entry["sha256"] != expected:
        entry["verdict"] = "hash_mismatch"
        return entry
    entry["verdict"] = "ok"
    entry["ok"] = True
    return entry


def _scan(directory: Path, location: str, max_bytes: int,
          expected: dict, budget: list, warnings: list) -> list[dict]:
    entries = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        warnings.append(f"{location}_unreadable")
        return entries
    for name in names:
        if name.startswith(".") or not name.endswith(".json") \
                or name.endswith(".job.json"):
            continue
        if budget[0] <= 0:
            break
        budget[0] -= 1
        want = expected.get(name) if location == "live" else None
        entry = _audit_file(directory / name, location, max_bytes, want)
        if location == "live":
            stem = name[: -len(".json")]
            for suffix, warning in ((".job.json", "missing_job_spec"),
                                    (".events.jsonl", "missing_events")):
                try:
                    os.lstat(directory / (stem + suffix))
                except OSError:
                    entry["warnings"].append(warning)
        entries.append(entry)
    return entries


def audit_checkpoints(root, *, max_bytes: int = DEFAULT_MAX_BYTES,
                      max_entries: int = DEFAULT_MAX_ENTRIES,
                      expected_sha256: dict | None = None) -> dict:
    """Audit a checkpoint directory offline; see module docstring.

    ``expected_sha256`` maps a live checkpoint filename to the digest it
    must have (e.g. from a backup manifest).  A missing root is an empty
    report (fresh install); a symlink or non-directory root is refused.
    """
    for label, value in (("max_bytes", max_bytes), ("max_entries", max_entries)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{label} must be a positive int")
    expected = {}
    for name, digest in (expected_sha256 or {}).items():
        if not isinstance(name, str) or "/" in name or not name.endswith(".json") \
                or not isinstance(digest, str) or not _HEX64.match(digest):
            raise ValueError("expected_sha256 must map checkpoint filenames "
                             "to 64-char hex digests")
        expected[name] = digest.lower()

    root = Path(root).expanduser()
    report = {"root": str(root), "root_exists": True, "overall_ok": True,
              "entries": [], "counts": {"total": 0, "good": 0, "bad": 0},
              "newest_good_by_job": {}, "newest_good_by_worker": {},
              "quarantine_plan": [], "missing_expected": [], "warnings": []}
    try:
        info = os.lstat(root)
    except FileNotFoundError:
        report["root_exists"] = False
        report["missing_expected"] = sorted(expected)
        report["overall_ok"] = not expected
        return report
    except OSError as e:
        raise ValueError(f"cannot stat checkpoint root: {e.strerror or e}") from e
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise ValueError("checkpoint root is a symlink or not a directory")

    budget = [max_entries]
    entries = _scan(root, "live", max_bytes, expected, budget, report["warnings"])
    qdir = root / QUARANTINE_DIR
    try:
        qinfo = os.lstat(qdir)
    except OSError:
        qinfo = None
    if qinfo is not None:
        if stat.S_ISLNK(qinfo.st_mode):
            report["warnings"].append("quarantine_symlink_refused")
        elif not stat.S_ISDIR(qinfo.st_mode):
            report["warnings"].append("quarantine_not_directory")
        else:
            entries += _scan(qdir, "quarantine", max_bytes, {}, budget, report["warnings"])
    if budget[0] <= 0:
        report["warnings"].append("entry_limit_reached")
    entries.sort(key=lambda e: (e["location"] != "live", e["name"]))
    report["entries"] = entries

    counts = report["counts"]
    counts["total"] = len(entries)
    for entry in entries:
        counts[entry["verdict"]] = counts.get(entry["verdict"], 0) + 1
        counts["good" if entry["ok"] else "bad"] += 1

    def newest(key_of):
        best = {}
        for entry in entries:
            if not entry["ok"]:
                continue
            key = key_of(entry)
            rank = (entry["updated_at"] or 0.0,
                    entry["location"] == "live", entry["name"])
            if key not in best or rank > best[key][0]:
                best[key] = (rank, {f: entry[f] for f in (
                    "name", "location", "job_id", "status", "worker",
                    "sha256", "size_bytes", "updated_at")})
        return {k: best[k][1] for k in sorted(best)}

    report["newest_good_by_job"] = newest(lambda e: e["job_id"])
    report["newest_good_by_worker"] = newest(
        lambda e: e["worker"] or e["job_id"])

    live_names = {e["name"] for e in entries if e["location"] == "live"}
    report["missing_expected"] = sorted(set(expected) - live_names)

    taken = {e["name"] for e in entries if e["location"] == "quarantine"}
    for entry in entries:
        if entry["location"] != "live" or entry["ok"]:
            continue
        if entry["verdict"] in _MANUAL:
            report["quarantine_plan"].append({
                "name": entry["name"], "action": "manual_inspection",
                "reason": entry["verdict"], "destination": None,
                "executed": False})
            continue
        stem = entry["name"][: -len(".json")]
        tag = entry["sha256"][:12] if entry["sha256"] else entry["verdict"]
        dest_name = f"{stem}.corrupt.{tag}.json"
        n = 2
        while dest_name in taken:
            dest_name = f"{stem}.corrupt.{tag}-{n}.json"
            n += 1
        taken.add(dest_name)
        report["quarantine_plan"].append({
            "name": entry["name"], "action": "quarantine",
            "reason": entry["verdict"],
            "destination": f"{QUARANTINE_DIR}/{dest_name}",
            "executed": False})

    report["overall_ok"] = not report["warnings"] \
        and not report["missing_expected"] \
        and all(e["ok"] for e in entries if e["location"] == "live")
    return report


def render_report(report: dict) -> str:
    """One line per checkpoint: verdict, name, size, hash prefix only."""
    lines = [f"checkpoint integrity: {'OK' if report['overall_ok'] else 'FAIL'} "
             f"({report['counts']['good']} good, {report['counts']['bad']} bad)"]
    for entry in report["entries"]:
        size = entry["size_bytes"]
        digest = (entry["sha256"] or "-")[:12]
        lines.append(f"{entry['verdict']:<20} {entry['location']}/{entry['name']} "
                     f"size={size if size is not None else '-'} sha256={digest}")
    for step in report["quarantine_plan"]:
        dest = f" -> {step['destination']}" if step["destination"] else ""
        lines.append(f"plan (not executed): {step['action']} {step['name']}{dest}")
    return "\n".join(lines) + "\n"
