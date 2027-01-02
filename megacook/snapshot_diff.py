"""Offline diff of two backup snapshots, by entry hash and size.

``python3 -m megacook.snapshot_diff OLD NEW [--json]`` answers "what
changed between these two backups?" without restoring either one.  It
composes the backup inventory (``megacook.sqlite3``, ``config.toml``,
``quota.initialized``, ``SHA256SUMS``) and the manifest hashes written by
:mod:`megacook.backup`: each known member is hashed (streaming, never
echoed), the manifest is re-verified against the bytes on disk, and the
database is checked read-only for integrity and the core quota tables.

Trust contract: a snapshot is trusted only if it is a non-hidden real
directory holding exactly the expected members, its manifest is present,
well-formed and matches, and its database is intact.  Anything corrupt,
partial, symlinked, unexpected or unreadable is flagged in ``problems``
and makes the whole diff untrusted -- the entry lists are still shown for
diagnosis, but must never be treated as proof.  Exit status is 0 for
identical trusted snapshots, 1 for a trusted diff, 2 when either side is
untrusted (or on usage error).

Nothing is written, nothing is sent anywhere, and file contents are never
echoed: reports carry only entry names (sanitised), sizes and hashes.
Unexpected files are not even read, so a planted secret file cannot leak
through its hash.  The database is opened ``mode=ro&immutable=1`` so no
``-wal``/``-shm`` sidecars are created.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import stat
import sys
from pathlib import Path
from urllib.parse import quote

from .backup import TABLES

KNOWN_MEMBERS = ("megacook.sqlite3", "config.toml", "quota.initialized",
                 "SHA256SUMS")
REQUIRED_MEMBERS = ("megacook.sqlite3", "config.toml")
HASHED_MEMBERS = ("megacook.sqlite3", "config.toml")  # covered by SHA256SUMS
MANIFEST = "SHA256SUMS"
DATABASE = "megacook.sqlite3"

MAX_ENTRIES = 64
MAX_FILE_BYTES = 2 * 1024 ** 3
MAX_TOTAL_BYTES = 4 * 1024 ** 3
MAX_MANIFEST_BYTES = 64 * 1024
_CHUNK = 1024 * 1024

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  ([A-Za-z0-9][A-Za-z0-9._-]{0,127})$")


def _display_name(name: str) -> str:
    """Name safe to print; anything else is replaced, never echoed raw.

    Entry names are attacker-controlled (a planted file could carry
    terminal escapes or a secret in its name), so unsafe names become a
    stable placeholder keyed by a hash of the name.
    """
    if _SAFE_NAME.match(name):
        return name
    digest = hashlib.sha256(name.encode("utf-8", "surrogateescape")).hexdigest()
    return f"<unsafe-name:{digest[:16]}>"


def _problem(code: str, entry, detail: str) -> dict:
    return {"code": code,
            "entry": _display_name(entry) if entry else None,
            "detail": detail}


def _hash_file(path: Path, expected: os.stat_result):
    """(sha256, size) of a regular file, or (None, size) if it moved.

    O_NOFOLLOW plus inode/size/mtime checks before and after reading mean
    a file swapped or mutated mid-hash is reported, never trusted.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode)
                or (before.st_dev, before.st_ino)
                != (expected.st_dev, expected.st_ino)):
            return None, expected.st_size
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, _CHUNK)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
        after = os.fstat(fd)
        if (total != before.st_size or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns
                or (after.st_dev, after.st_ino)
                != (before.st_dev, before.st_ino)):
            return None, before.st_size
        return digest.hexdigest(), total
    finally:
        os.close(fd)


def _read_bounded(path: Path, limit: int):
    """Bytes of a regular non-symlink file up to ``limit``, else None."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        data = b""
        while len(data) <= limit:
            chunk = os.read(fd, min(_CHUNK, limit + 1 - len(data)))
            if not chunk:
                return data
            data += chunk
        return None  # over the limit
    finally:
        os.close(fd)


def _check_database(path: Path) -> bool:
    """True iff the snapshot DB is intact and holds the core tables.

    Opened read-only and immutable: no lock files, no WAL sidecars, no
    writes of any kind.
    """
    uri = "file:" + quote(os.path.abspath(path)) + "?mode=ro&immutable=1"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            if not row or row[0] != "ok":
                return False
            names = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            return all(table in names for table in TABLES)
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError):
        return False


def _check_manifest(root: Path, entries: dict, problems: list) -> None:
    manifest = entries.get(MANIFEST)
    if manifest is None:
        problems.append(_problem(
            "manifest_missing", MANIFEST,
            "no SHA256SUMS manifest; member integrity cannot be verified"))
        return
    if manifest["kind"] != "file" or manifest["sha256"] is None:
        problems.append(_problem(
            "manifest_unreadable", MANIFEST,
            "manifest is not a readable regular file"))
        return
    raw = _read_bounded(root / MANIFEST, MAX_MANIFEST_BYTES)
    if raw is None or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        problems.append(_problem(
            "manifest_unreadable", MANIFEST,
            "manifest is oversized or changed while being read"))
        return
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        problems.append(_problem(
            "manifest_malformed", MANIFEST, "manifest is not ASCII text"))
        return
    expected: dict[str, str] = {}
    malformed = False
    for line in text.splitlines():
        match = _MANIFEST_LINE.match(line)
        if not match or match.group(2) in expected:
            malformed = True
            continue
        expected[match.group(2)] = match.group(1)
    if malformed or not expected:
        problems.append(_problem(
            "manifest_malformed", MANIFEST,
            "manifest has malformed or duplicate lines"))
    for name in sorted(expected):
        if name not in HASHED_MEMBERS:
            problems.append(_problem(
                "manifest_unexpected", name,
                "manifest lists a member backups never hash"))
    for name in HASHED_MEMBERS:
        entry = entries.get(name)
        if name not in expected:
            if entry is not None:
                problems.append(_problem(
                    "manifest_incomplete", name,
                    "manifest does not cover this member"))
        elif entry is None or entry["sha256"] != expected[name]:
            problems.append(_problem(
                "manifest_mismatch", name,
                "member bytes do not match the manifest hash"))


def inventory_snapshot(path) -> dict:
    """Inventory one snapshot directory; never writes, never echoes content."""
    root = Path(path)
    label = _display_name(root.name) if root.name else "<unnamed>"
    problems: list[dict] = []
    entries: dict[str, dict] = {}
    truncated = False

    try:
        root_stat = os.lstat(root)
    except FileNotFoundError:
        problems.append(_problem("missing_snapshot", None,
                                 "snapshot directory does not exist"))
        return _inventory(label, entries, problems, truncated)
    except OSError:
        problems.append(_problem("unreadable_snapshot", None,
                                 "snapshot directory cannot be inspected"))
        return _inventory(label, entries, problems, truncated)
    if stat.S_ISLNK(root_stat.st_mode):
        problems.append(_problem("symlink_snapshot", None,
                                 "snapshot path is a symlink; not followed"))
        return _inventory(label, entries, problems, truncated)
    if not stat.S_ISDIR(root_stat.st_mode):
        problems.append(_problem("not_a_directory", None,
                                 "snapshot path is not a directory"))
        return _inventory(label, entries, problems, truncated)
    if root.name.startswith("."):
        problems.append(_problem(
            "partial_snapshot", None,
            "hidden snapshot name: an in-progress or crashed backup partial"))

    try:
        with os.scandir(root) as scan:
            children = sorted(scan, key=lambda e: e.name)
    except OSError:
        problems.append(_problem("unreadable_snapshot", None,
                                 "snapshot directory cannot be listed"))
        return _inventory(label, entries, problems, truncated)
    if len(children) > MAX_ENTRIES:
        truncated = True
        problems.append(_problem(
            "too_many_entries", None,
            f"snapshot holds more than {MAX_ENTRIES} entries; "
            "inventory truncated"))
        children = children[:MAX_ENTRIES]

    hashed_total = 0
    for child in children:
        name = child.name
        display = _display_name(name)
        try:
            info = os.lstat(child.path)
        except OSError:
            problems.append(_problem("unreadable_entry", name,
                                     "entry cannot be inspected"))
            entries[display] = {"name": display, "kind": "other",
                                "size": None, "sha256": None}
            continue
        if stat.S_ISLNK(info.st_mode):
            kind = "symlink"
        elif stat.S_ISDIR(info.st_mode):
            kind = "directory"
        elif stat.S_ISREG(info.st_mode):
            kind = "file"
        else:
            kind = "other"
        entry = {"name": display, "kind": kind,
                 "size": info.st_size if kind == "file" else None,
                 "sha256": None}
        entries[display] = entry
        if name not in KNOWN_MEMBERS:
            # Never read unexpected files: their contents (and even a
            # confirming hash) stay private; presence alone is the signal.
            problems.append(_problem(
                "unexpected_entry", name,
                "entry is not a backup member; not read"))
            continue
        if kind != "file":
            problems.append(_problem(
                "member_not_regular", name,
                "backup member is not a regular file; not followed"))
            continue
        if info.st_size > MAX_FILE_BYTES or \
                hashed_total + info.st_size > MAX_TOTAL_BYTES:
            problems.append(_problem(
                "oversize_entry", name,
                "member exceeds the hashing size bound; not hashed"))
            continue
        hashed_total += info.st_size
        try:
            digest, size = _hash_file(Path(child.path), info)
        except OSError:
            problems.append(_problem("unreadable_entry", name,
                                     "member cannot be read"))
            continue
        entry["size"] = size
        entry["sha256"] = digest
        if digest is None:
            problems.append(_problem(
                "changed_during_read", name,
                "member changed while being hashed; hash discarded"))

    for name in REQUIRED_MEMBERS:
        if name not in entries:
            problems.append(_problem("missing_member", name,
                                     "required backup member is absent"))
    database = entries.get(DATABASE)
    if database is not None and database["kind"] == "file":
        if database["size"] == 0:
            problems.append(_problem("empty_database", DATABASE,
                                     "quota database is empty"))
        elif database["sha256"] is not None and \
                not _check_database(root / DATABASE):
            problems.append(_problem(
                "database_corrupt", DATABASE,
                "quota database failed integrity or core-table checks"))
    _check_manifest(root, entries, problems)
    return _inventory(label, entries, problems, truncated)


def _inventory(label, entries, problems, truncated) -> dict:
    ordered = [entries[name] for name in sorted(entries)]
    return {
        "snapshot": label,
        "trusted": not problems,
        "truncated": truncated,
        "entries": ordered,
        "total_size": sum(e["size"] or 0 for e in ordered),
        "problems": problems,
    }


def diff_snapshots(old, new) -> dict:
    """Diff two snapshot directories by entry hash and size. Read-only."""
    old_inv = inventory_snapshot(old)
    new_inv = inventory_snapshot(new)
    old_map = {e["name"]: e for e in old_inv["entries"]}
    new_map = {e["name"]: e for e in new_inv["entries"]}
    added, removed, changed, unchanged, unknown = [], [], [], [], []
    for name in sorted(new_map.keys() - old_map.keys()):
        added.append(dict(new_map[name]))
    for name in sorted(old_map.keys() - new_map.keys()):
        removed.append(dict(old_map[name]))
    for name in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[name], new_map[name]
        if before["kind"] != after["kind"] or (
                before["size"] is not None and after["size"] is not None
                and before["size"] != after["size"]) or (
                before["sha256"] is not None and after["sha256"] is not None
                and before["sha256"] != after["sha256"]):
            changed.append({
                "name": name,
                "old_kind": before["kind"], "new_kind": after["kind"],
                "old_size": before["size"], "new_size": after["size"],
                "size_delta": (after["size"] or 0) - (before["size"] or 0),
                "old_sha256": before["sha256"],
                "new_sha256": after["sha256"],
            })
        elif before["sha256"] is None or after["sha256"] is None:
            # Same apparent size but no hash to prove sameness: say so
            # instead of claiming unchanged.
            unknown.append({"name": name, "old_size": before["size"],
                            "new_size": after["size"],
                            "reason": "hash_unavailable"})
        else:
            unchanged.append(dict(after))
    trusted = old_inv["trusted"] and new_inv["trusted"]
    identical = (not added and not removed and not changed and not unknown
                 and not old_inv["truncated"] and not new_inv["truncated"])
    return {
        "trusted": trusted,
        "identical": identical,
        "old": old_inv,
        "new": new_inv,
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged": unchanged,
        "unknown": unknown,
        "summary": {
            "added": len(added), "removed": len(removed),
            "changed": len(changed), "unchanged": len(unchanged),
            "unknown": len(unknown),
            "size_delta": new_inv["total_size"] - old_inv["total_size"],
        },
    }


def _short(digest) -> str:
    return digest[:12] if digest else "-"


def render_text(report: dict) -> str:
    lines = [
        f"old: {report['old']['snapshot']} "
        f"({'trusted' if report['old']['trusted'] else 'UNTRUSTED'})",
        f"new: {report['new']['snapshot']} "
        f"({'trusted' if report['new']['trusted'] else 'UNTRUSTED'})",
        f"identical: {'yes' if report['identical'] else 'no'}",
    ]
    for entry in report["added"]:
        lines.append(f"+ {entry['name']} ({entry['size'] if entry['size'] is not None else '?'} bytes, "
                     f"sha256 {_short(entry['sha256'])})")
    for entry in report["removed"]:
        lines.append(f"- {entry['name']} ({entry['size'] if entry['size'] is not None else '?'} bytes, "
                     f"sha256 {_short(entry['sha256'])})")
    for entry in report["changed"]:
        lines.append(
            f"~ {entry['name']} ({entry['old_size']} -> {entry['new_size']} "
            f"bytes, sha256 {_short(entry['old_sha256'])} -> "
            f"{_short(entry['new_sha256'])})")
    for entry in report["unknown"]:
        lines.append(f"? {entry['name']} (hash unavailable; "
                     "sameness unproven)")
    for side in ("old", "new"):
        for problem in report[side]["problems"]:
            where = f" {problem['entry']}" if problem["entry"] else ""
            lines.append(f"! {side}{where}: {problem['code']} - "
                         f"{problem['detail']}")
    if not report["trusted"]:
        lines.append("UNTRUSTED: a snapshot is corrupt or partial; "
                     "do not rely on this diff")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.snapshot_diff",
        description="Diff two backup snapshots by entry hash and size. "
                    "Read-only; contents are never printed.")
    parser.add_argument("old", help="older snapshot directory")
    parser.add_argument("new", help="newer snapshot directory")
    parser.add_argument("--json", action="store_true",
                        help="emit the report as JSON")
    args = parser.parse_args(argv)
    report = diff_snapshots(args.old, args.new)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        sys.stdout.write(render_text(report))
    if not report["trusted"]:
        return 2
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
