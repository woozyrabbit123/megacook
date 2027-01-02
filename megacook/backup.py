from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import config_path, state_dir
from .store import MARKER


class BackupError(RuntimeError):
    pass


SYSTEMD_MARKERS = ("INVOCATION_ID", "JOURNAL_STREAM", "NOTIFY_SOCKET")
TABLES = ("buckets", "minute_events", "cooldowns", "events", "state")
# A snapshot is exactly its two manifest members.  SQLite sidecars are not
# covered by SHA256SUMS, yet a normal sqlite open would apply a planted
# -wal/-journal to the verified main file, so their presence refuses the
# snapshot outright and snapshot reads use immutable connections that can
# neither apply nor create them.
_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_MANIFEST_MEMBERS = ("megacook.sqlite3", "config.toml")
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (megacook\.sqlite3|config\.toml)$")
_MAX_MANIFEST_BYTES = 4096


def _owned_by(path: Path, uid: int) -> bool:
    return path.exists() and path.stat().st_uid == uid


def _restore_owner_uids(uid: int, euid: int, env) -> set[int]:
    """Owners allowed for a live restore.

    sudo sets both uid and euid to 0, while the backups directory stays owned
    by the invoking user in SUDO_UID. Accept that user or root.
    """
    allowed = {uid}
    if euid == 0:
        allowed.add(0)
        raw = env.get("SUDO_UID", "")
        if str(raw).isdigit():
            allowed.add(int(raw))
    return allowed


def assert_owner_restore(cfg, i_am_owner=True, env=None, uid=None, require_tty=False, euid=None) -> None:
    """Refuse live restore unless the owner runs it as root.

    Restore rolls quota counters back to an earlier snapshot. An agent can fake
    a TTY, so the security boundary is euid 0 (sudo). Agent and systemd markers
    are checked first. verify stays unprivileged and restores only to temp.
    """
    env = os.environ if env is None else env
    uid = os.getuid() if uid is None else uid
    euid = os.geteuid() if euid is None else euid
    if env.get("MEGACOOK_AGENT"):
        raise BackupError("restore refused: MEGACOOK_AGENT is set")
    if any(env.get(name) for name in SYSTEMD_MARKERS):
        raise BackupError("restore refused: systemd or agent context")
    if not i_am_owner:
        raise BackupError(
            "restore rolls back quota counters; re-run as root with --i-am-owner")
    if euid != 0:
        raise BackupError("restore refused: live restore requires euid 0 (sudo)")
    if require_tty and not sys.stdin.isatty():
        raise BackupError("restore refused: interactive TTY required")
    owners = _restore_owner_uids(uid, euid, env)
    root = backup_dir(cfg)
    # Owner checks must stat the directory itself, not a link target an
    # attacker chose: a symlinked root/state dir is refused outright.
    _refuse_dir_symlink(root, "restore refused: backups directory")
    if not root.exists() or root.stat().st_uid not in owners:
        raise BackupError("restore refused: backups directory is missing or not owned by the running user")
    state = state_dir(cfg)
    _refuse_dir_symlink(state, "restore refused: state directory")
    db = state / "megacook.sqlite3"
    target = db if db.exists() else state
    if target.exists() and target.stat().st_uid not in owners:
        raise BackupError("restore refused: quota database is not owned by the running user")


def backup_dir(cfg) -> Path:
    return Path(cfg["backup"]["dir"]).expanduser()


def _refuse_dir_symlink(path, what: str) -> None:
    """Refuse a planted symlink at a directory megacook owns/trusts.

    Member symlinks inside a snapshot were already refused, but the
    directories themselves were followed: a symlinked backup root was
    chmodded, filled and pruned through the link, a symlinked snapshot
    was trusted by a root restore, and symlinked restore/verify/config
    destination dirs were resolved, chmodded 0700 and written into
    (as root, for live restore).  Only the leaf megacook owns, creates
    or trusts is checked; symlinked ancestors above it (a symlinked
    home directory, a /tmp alias) keep working.
    """
    try:
        leaf = Path(path).expanduser()
        if "\x00" in str(leaf):
            raise ValueError("embedded null byte")
    except (TypeError, ValueError, RuntimeError):
        # Hostile leaf (non-path type, NUL, ~nosuchuser): fail closed as
        # BackupError, never a raw traceback, and never echo the value.
        raise BackupError(
            f"{what} path is invalid; refusing to follow it") from None
    if leaf.is_symlink():
        shown = repr(str(path))[:200]
        raise BackupError(
            f"{what} {shown} is a symlink; refusing to follow it onto its target")
    if os.path.lexists(leaf) and not leaf.is_dir():
        # A regular file/FIFO/device where a directory is owned/trusted:
        # mkdir(exist_ok)/iterdir would crash raw or worse.  Refuse here,
        # before any write.  A missing leaf is fine: callers create it or
        # report it missing with their own message.
        raise BackupError(
            f"{what} {repr(str(path))[:200]} is not a directory; refusing it")


def _chmod_dir_nofollow(path, what: str) -> None:
    """chmod 0700 the directory itself, never a swapped-in link target.

    The leaf check and the chmod are separate path operations; opening
    with O_NOFOLLOW|O_DIRECTORY and fchmod-ing the fd closes the race
    where the leaf is replaced by a symlink between the two.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                     | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise BackupError(
            f"{what} {repr(str(path))[:200]} is not a directory; refusing it"
        ) from None
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise BackupError(
                f"{what} {repr(str(path))[:200]} is not a directory; refusing it")
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _regular_file(path: Path) -> bool:
    """A private regular file: not a symlink, FIFO, device or hardlink.

    A hardlink bypasses every symlink refusal (a config hardlinked to the
    env file copies the secret into the snapshot; a member hardlinked to a
    live file is not the snapshot's own bytes), so nlink must be exactly 1,
    as in private_fs/crashlog.
    """
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _refuse_sidecars(db: Path, what: str = "backup database") -> None:
    for suffix in _SIDECAR_SUFFIXES:
        if os.path.lexists(f"{db}{suffix}"):
            raise BackupError(
                f"{what} sidecar {db}{suffix} is present; refusing bytes "
                "that are not covered by the snapshot manifest")


def _connect_immutable(path: Path) -> sqlite3.Connection:
    """Read-only snapshot connection: applies no WAL, creates no sidecars."""
    uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True, timeout=30)


def _digest(path: Path) -> str:
    # O_NONBLOCK: a FIFO swapped in after the caller's regular-file check
    # must fail the fstat below, not hang the open forever.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise BackupError(f"backup member {path} is not a private regular file")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _temp_sibling(dest: Path) -> Path:
    """Create a hidden 0600 temp file beside dest; caller publishes or unlinks."""
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    return Path(name)


def _discard_temp(tmp: Path) -> None:
    for candidate in (tmp, Path(f"{tmp}-wal"), Path(f"{tmp}-shm"),
                      Path(f"{tmp}-journal")):
        try:
            candidate.unlink()
        except OSError:
            pass


def _publish_temp(tmp: Path, dest: Path) -> None:
    """Atomically replace dest with the staged temp, durably.

    os.replace swaps the directory entry, so a symlink dest is replaced
    itself rather than followed onto its target.
    """
    _chmod_file(tmp)
    _fsync_file(tmp)
    os.replace(tmp, dest)
    _fsync_dir(dest.parent)


def _stage_copy(src: Path, dest: Path) -> Path:
    """Copy src to a temp sibling of dest; dest is untouched until publish."""
    tmp = _temp_sibling(dest)
    try:
        shutil.copy2(src, tmp, follow_symlinks=False)
        _chmod_file(tmp)
        _fsync_file(tmp)
    except BaseException:
        _discard_temp(tmp)
        raise
    return tmp


def _copy_file_atomic(src: Path, dest: Path) -> None:
    tmp = _stage_copy(src, dest)
    try:
        _publish_temp(tmp, dest)
    except BaseException:
        _discard_temp(tmp)
        raise


def _write_file_atomic(dest: Path, text: str) -> None:
    tmp = _temp_sibling(dest)
    try:
        tmp.write_text(text)
        _publish_temp(tmp, dest)
    except BaseException:
        _discard_temp(tmp)
        raise


def _write_manifest(snap: Path) -> None:
    lines = []
    for name in ("megacook.sqlite3", "config.toml"):
        path = snap / name
        if _regular_file(path):
            lines.append(f"{_digest(path)}  {name}")
    _write_file_atomic(snap / "SHA256SUMS", "\n".join(lines) + "\n")


def _read_manifest(manifest: Path) -> dict:
    """Parse SHA256SUMS strictly: exactly the two member lines, nothing else.

    Duplicate, garbage, extra-member, CRLF, non-ASCII or oversized manifests
    fail closed with BackupError instead of being silently skipped (or, for
    non-UTF-8 bytes, crashing list_backups with a raw UnicodeDecodeError).
    """
    fd = os.open(manifest, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size > _MAX_MANIFEST_BYTES):
            raise BackupError("backup manifest is malformed")
        raw = b""
        while len(raw) <= _MAX_MANIFEST_BYTES:
            chunk = os.read(fd, _MAX_MANIFEST_BYTES + 1 - len(raw))
            if not chunk:
                break
            raw += chunk
    finally:
        os.close(fd)
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise BackupError("backup manifest is malformed")
    if not raw:
        return {}
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise BackupError("backup manifest is malformed") from None
    if "\r" in text or not text.endswith("\n"):
        raise BackupError("backup manifest is malformed")
    expected = {}
    for line in text[:-1].split("\n"):
        match = _MANIFEST_LINE.match(line)
        if not match or match.group(2) in expected:
            raise BackupError("backup manifest is malformed")
        expected[match.group(2)] = match.group(1)
    return expected


def _check_manifest(snap: Path) -> None:
    _refuse_sidecars(snap / "megacook.sqlite3")
    manifest = snap / "SHA256SUMS"
    if not os.path.lexists(manifest):
        raise BackupError("backup manifest is missing")
    if not _regular_file(manifest):
        raise BackupError("backup manifest is malformed")
    for name in _MANIFEST_MEMBERS:
        if not _regular_file(snap / name):
            raise BackupError(f"backup member {name} is missing or a symlink")
    expected = _read_manifest(manifest)
    for name in _MANIFEST_MEMBERS:
        if expected.get(name) != _digest(snap / name):
            raise BackupError(f"backup member {name} failed integrity check")


def _check_db_contents(db: sqlite3.Connection, path: Path) -> None:
    """Fail closed unless db is intact and holds the core quota tables.

    An empty-but-valid or foreign-schema database passes integrity_check,
    yet restoring it would silently reset quota counters, and publishing
    it as a snapshot lets prune delete the last real backup. Extra tables
    are fine: later migrations add tables, they never drop the core ones.
    """
    try:
        row = db.execute("PRAGMA integrity_check").fetchone()
        if not row or row[0] != "ok":
            raise BackupError(f"backup database {path} failed integrity_check")
        names = {r[0] for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    except sqlite3.Error as e:
        raise BackupError(f"backup database {path} is unreadable: {e}") from e
    missing = [name for name in TABLES if name not in names]
    if missing:
        raise BackupError(
            f"backup database {path} is missing core quota tables "
            f"({', '.join(missing)}); refusing to treat it as a megacook backup")


def _is_good_snapshot(path: Path) -> bool:
    # Hidden entries are in-progress partials (or crash leftovers of one),
    # never published snapshots, however complete they look.
    if path.name.startswith(".") or path.is_symlink() or not path.is_dir():
        return False
    db = path / "megacook.sqlite3"
    cfg = path / "config.toml"
    if not _regular_file(db) or db.stat().st_size <= 0 or not _regular_file(cfg):
        return False
    try:
        _refuse_sidecars(db)
        conn = _connect_immutable(db)
        try:
            _check_db_contents(conn, db)
        finally:
            conn.close()
        # lexists, not exists: a broken-symlink manifest is a planted
        # manifest, not a legacy manifest-less snapshot.
        if os.path.lexists(path / "SHA256SUMS"):
            _check_manifest(path)
        return True
    except (BackupError, OSError, sqlite3.Error, ValueError):
        return False


_SNAPSHOT_NAME = re.compile(r"^(\d{8}T\d{6}Z)(?:-(\d+))?$")


def _snapshot_sort_key(path: Path):
    """Chronological order: directory mtime, then numeric stamp and suffix.

    A plain stamp is the oldest name for its second (suffix -1), and parsing
    the suffix numerically keeps -1000 after -999 instead of before it.
    """
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    match = _SNAPSHOT_NAME.match(path.name)
    if not match:
        return (mtime, path.name, -1)
    suffix = int(match.group(2)) if match.group(2) is not None else -1
    return (mtime, match.group(1), suffix)


def list_backups(cfg) -> list[Path]:
    root = backup_dir(cfg)
    # Listing feeds prune (rmtree) and restore-latest selection, so a
    # symlinked root must not redirect either onto a victim directory.
    _refuse_dir_symlink(root, "backups directory")
    if not root.exists():
        return []
    snaps = [p for p in root.iterdir() if _is_good_snapshot(p)]
    return sorted(snaps, key=_snapshot_sort_key)


def _snapshot_created(path: Path) -> float:
    """Snapshot creation time: the UTC stamp in its name, else dir mtime.

    A stamp-shaped name with an impossible date (month 13) falls back to
    mtime rather than crashing the listing.
    """
    match = _SNAPSHOT_NAME.match(path.name)
    if match:
        try:
            return datetime.strptime(
                match.group(1), "%Y%m%dT%H%M%SZ").replace(
                    tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    return path.stat().st_mtime


def backup_report(cfg, now=None) -> dict:
    """Read-only inventory of the valid snapshots, newest first.

    Only snapshots passing the same validity check restore/verify rely on
    (:func:`_is_good_snapshot`: intact quota DB, private regular members,
    manifest verified when present, no sidecars, not a hidden partial) are
    listed, each marked valid.  Corrupt, partial, tampered, symlinked and
    stray entries are counted in ``skipped_count`` and never listed as
    good.  Sizes come from ``lstat`` of the known members only; snapshot
    config contents are never echoed (only hashed by the manifest check),
    and nothing is created,
    modified or deleted (a missing backup directory reports empty).
    """
    root = backup_dir(cfg)
    report = {"backup_dir": str(root), "count": 0, "skipped_count": 0,
              "backups": []}
    if not os.path.lexists(root):
        return report
    if not root.is_dir():
        raise BackupError(f"backup directory {root} is not a directory")
    try:
        entries = list(root.iterdir())
    except OSError as e:
        raise BackupError(f"cannot list backup directory {root}: {e}") from e
    good = sorted((p for p in entries if _is_good_snapshot(p)),
                  key=_snapshot_sort_key)
    report["skipped_count"] = len(entries) - len(good)
    moment = time.time() if now is None else now
    rows = []
    for snap in reversed(good):  # newest first: what restore would pick
        sizes = {}
        for name in (*_MANIFEST_MEMBERS, "SHA256SUMS", MARKER):
            member = snap / name
            if not os.path.lexists(member):
                if name in _MANIFEST_MEMBERS:
                    sizes = None
                    break
                continue
            if not _regular_file(member):
                # Swapped for a symlink/hardlink/FIFO after the validity
                # check: do not list it as good on stale evidence.
                sizes = None
                break
            try:
                sizes[name] = member.lstat().st_size
            except OSError:
                sizes = None
                break
        if sizes is None:
            report["skipped_count"] += 1
            continue
        try:
            created = _snapshot_created(snap)
            # An extreme directory mtime (the legacy/impossible-stamp
            # fallback) can sit outside datetime's range: skip that
            # snapshot like any other unlistable entry instead of
            # aborting the whole listing.
            created_at = datetime.fromtimestamp(
                created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            report["skipped_count"] += 1
            continue
        rows.append({
            "name": snap.name,
            "path": str(snap),
            "created_at": created_at,
            "age_seconds": max(0, int(moment - created)),
            "size_bytes": sum(sizes.values()),
            "database_bytes": sizes["megacook.sqlite3"],
            "config_bytes": sizes["config.toml"],
            "manifest": "SHA256SUMS" in sizes,
            "valid": True,
            "latest": not rows,
        })
    report["backups"] = rows
    report["count"] = len(rows)
    return report


def _chmod_file(path: Path) -> None:
    os.chmod(path, 0o600)


def _stage_sqlite_backup(src: Path, dest: Path) -> Path:
    """Back src up to a temp sibling of dest; dest is untouched until publish."""
    if src.is_symlink() or not src.is_file():
        raise BackupError(f"refusing to back up non-regular database {src}")
    # Backing a database up onto itself corrupts/hangs in sqlite: refuse
    # same-file (incl. hardlink) destinations before touching anything.
    if Path(dest).resolve() == Path(src).resolve() or (
            Path(dest).exists() and os.path.samefile(src, dest)):
        raise BackupError(f"refusing to back up {src} onto itself")
    tmp = _temp_sibling(dest)
    try:
        source = sqlite3.connect(src, timeout=30)
        try:
            target = sqlite3.connect(tmp, timeout=30)
            try:
                source.backup(target)
                target.commit()
            finally:
                target.close()
        finally:
            source.close()
        _chmod_file(tmp)
        _fsync_file(tmp)
    except sqlite3.Error as e:
        # Garbage, corrupt or locked source: fail closed as BackupError
        # (the caller's contract), never as a raw sqlite error.
        _discard_temp(tmp)
        raise BackupError(f"failed to back up database {src}: {e}") from e
    except BaseException:
        _discard_temp(tmp)
        raise
    return tmp


def sqlite_backup(src: Path, dest: Path) -> None:
    # Write beside dest and os.replace into place: a failed copy leaves any
    # previous destination byte-identical instead of unlinking it first.
    tmp = _stage_sqlite_backup(src, dest)
    try:
        _publish_temp(tmp, dest)
    except BaseException:
        _discard_temp(tmp)
        raise


def _stamp(clock) -> str:
    return datetime.fromtimestamp(clock(), timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def prune(cfg, protect=None) -> None:
    keep = max(cfg["backup"]["keep"], 1)
    snaps = list_backups(cfg)
    if len(snaps) <= 1:
        return
    protected = Path(protect) if protect is not None else None
    for old in snaps[:-keep]:
        if protected is not None and old == protected:
            continue
        if len(list_backups(cfg)) <= 1:
            break
        shutil.rmtree(old)


def _same_stamp_suffixes(root: Path, stamp: str) -> list[int]:
    prefix = f"{stamp}-"
    suffixes = []
    for entry in root.iterdir():
        if not entry.name.startswith(prefix):
            continue
        tail = entry.name[len(prefix):]
        if tail.isdigit():
            suffixes.append(int(tail))
    return suffixes


def backup(cfg, config_file=None, clock=time.time) -> Path:
    state = state_dir(cfg)
    # The live DB/marker are read from the state leaf; a planted link
    # there would snapshot a victim database.  Same refusal restore
    # already applies via assert_owner_restore.
    _refuse_dir_symlink(state, "state directory")
    live = state / "megacook.sqlite3"
    if live.is_symlink() or not live.exists() or live.stat().st_size <= 0:
        raise BackupError(f"quota database {live} is missing or empty")
    root = backup_dir(cfg)
    _refuse_dir_symlink(root, "backups directory")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    _refuse_dir_symlink(root, "backups directory")
    _chmod_dir_nofollow(root, "backups directory")
    stamp = _stamp(clock)
    # Build in a hidden partial sibling and publish with a single rename.
    # list_backups/prune/verify ignore hidden entries, so a failed or
    # interrupted backup is never mistaken for a (legacy manifest-less)
    # snapshot and can never cause prune to delete an older good one.
    partial = Path(tempfile.mkdtemp(prefix=f".partial-{stamp}-", dir=root))
    try:
        os.chmod(partial, 0o700)
        sqlite_backup(live, partial / "megacook.sqlite3")
        # Validate the staged copy, never the live DB (no lock contention
        # with writers): a corrupt, empty or wrong-schema live database
        # must fail here, before publish, so prune can never delete the
        # last good snapshot in favour of a useless one.
        _open_checked(partial / "megacook.sqlite3").close()
        marker = state / MARKER
        if os.path.lexists(marker) and not marker.is_symlink():
            if not _regular_file(marker):
                raise BackupError(
                    "refusing to back up a non-regular quota marker "
                    "(hardlink, FIFO or directory)")
            _copy_file_atomic(marker, partial / MARKER)
        src_cfg = Path(config_file) if config_file else config_path()
        dest_cfg = partial / "config.toml"
        if src_cfg.is_symlink() or (src_cfg.is_file()
                                    and not _regular_file(src_cfg)):
            # Never follow a config symlink -- or copy a config hardlinked
            # to the env file -- onto any secret.
            _write_file_atomic(
                dest_cfg, "# backup refused to follow a config symlink/hardlink\n")
        elif not src_cfg.is_file():
            raise BackupError(f"configuration file {src_cfg} is missing")
        else:
            _copy_file_atomic(src_cfg, dest_cfg)
        _write_manifest(partial)
        _fsync_dir(partial)
        snap = _publish_snapshot(partial, root, stamp, clock)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    prune(cfg, protect=snap)
    if not snap.is_dir():
        raise BackupError(f"backup snapshot {snap} disappeared during prune")
    return snap


def _publish_snapshot(partial: Path, root: Path, stamp: str, clock) -> Path:
    """Rename a finished partial to its final stamp name.

    Name allocation matches the historical scheme (plain stamp first, then
    -NNN suffixes). Renaming a directory onto a non-empty directory fails,
    so a concurrent backup that claimed the candidate first is detected and
    the next suffix tried; any other rename failure propagates with the
    partial still in place for the caller's cleanup.
    """
    plain = root / stamp
    suffixes = _same_stamp_suffixes(root, stamp)
    if not plain.exists() and not suffixes:
        candidates = [plain]
        suffix = int(clock() * 1000) % 1000
    else:
        seed = int(clock() * 1000) % 1000
        suffix = max([seed] + [s + 1 for s in suffixes])
        candidates = []
    while True:
        snap = candidates.pop(0) if candidates else root / f"{stamp}-{suffix:03d}"
        if not candidates:
            suffix += 1
        try:
            os.rename(partial, snap)
        except OSError:
            if not snap.exists() and not snap.is_symlink():
                raise
            continue  # candidate was claimed concurrently; try next suffix
        _fsync_dir(root)
        return snap


def _open_checked(path: Path) -> sqlite3.Connection:
    if not _regular_file(path) or path.stat().st_size <= 0:
        raise BackupError(f"backup database {path} is missing, empty or a symlink")
    _refuse_sidecars(path)
    db = _connect_immutable(path)
    try:
        _check_db_contents(db, path)
    except BaseException:
        db.close()
        raise
    return db


def table_rows(path: Path) -> dict:
    _refuse_sidecars(Path(path))
    if not _regular_file(Path(path)):
        # _connect_immutable resolves the path, so without this a symlinked
        # (or hardlinked/FIFO) database would be read from outside the
        # snapshot the manifest vouched for.
        raise BackupError(
            f"backup database {path} is missing or not a private regular file")
    try:
        db = _connect_immutable(Path(path))
    except sqlite3.Error as e:
        raise BackupError(f"backup database is unreadable: {e}") from e
    try:
        tables = list(db.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"))
        rows = {}
        for name, sql in tables:
            # Quote the identifier: a planted table name must not break (or
            # bend) the query, and WITHOUT ROWID tables have no rowid.
            quoted = '"' + str(name).replace('"', '""') + '"'
            if sql and re.search(r"\)\s*WITHOUT\s+ROWID\s*$", sql, re.IGNORECASE):
                rows[name] = sorted(db.execute(f"SELECT * FROM {quoted}"),
                                    key=repr)
            else:
                rows[name] = list(db.execute(
                    f"SELECT * FROM {quoted} ORDER BY rowid"))
        return rows
    except sqlite3.Error as e:
        raise BackupError(f"backup database is unreadable: {e}") from e
    finally:
        db.close()


def _resolve(path) -> Path:
    return Path(path).expanduser().resolve()


def _restore_files(cfg, snap, config_dest=None, state_dest=None) -> Path:
    # Preflight every directory before opening or writing anything: the
    # snapshot source a root restore trusts, the state destination it
    # chmods and fills, and the config destination's parent.  Callers
    # that resolve paths first (restore/verify) check the raw leaf
    # before resolving; this is the second layer for direct callers.
    _refuse_dir_symlink(snap, "restore refused: backup snapshot")
    _refuse_dir_symlink(
        state_dest if state_dest is not None else state_dir(cfg),
        "restore refused: state destination")
    if config_dest is not None:
        _refuse_dir_symlink(
            Path(config_dest).expanduser().parent,
            "restore refused: config destination directory")
    snap = Path(snap)
    src_db = snap / "megacook.sqlite3"
    src_cfg = snap / "config.toml"
    if src_db.is_symlink() or src_cfg.is_symlink():
        raise BackupError("restore refused: backup member is a symlink")
    if os.path.lexists(snap / "SHA256SUMS") or state_dest is None:
        _check_manifest(snap)
    db = _open_checked(src_db)
    db.close()
    if not _regular_file(src_cfg):
        raise BackupError(f"backup config {src_cfg} is missing or a symlink")
    state = _resolve(state_dest) if state_dest else _resolve(state_dir(cfg))
    if state == _resolve(snap):
        raise BackupError("restore refused: destination is the backup snapshot itself")
    if config_dest is not None and _resolve(config_dest) == _resolve(src_cfg):
        raise BackupError("restore refused: config destination is the backup config itself")
    # A stale destination WAL/journal would be applied to the restored
    # main file on next open, resurrecting pre-restore quota counters and
    # defeating the rollback.  Refuse before touching any destination.
    _refuse_sidecars(state / "megacook.sqlite3", "restore destination")
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    _refuse_dir_symlink(state, "restore refused: state destination")
    _chmod_dir_nofollow(state, "restore refused: state destination")
    live = state / "megacook.sqlite3"
    marker_src = snap / MARKER
    marker = state / MARKER
    dest = Path(config_dest) if config_dest is not None else None
    if dest is not None and _resolve(dest) in (_resolve(live), _resolve(marker)):
        raise BackupError(
            "restore refused: config destination is the restore database/marker itself")
    # Stage the marker/config copies to temp siblings first, then copy the
    # database (itself temp-sibling + os.replace), and only then publish the
    # staged files: a failure mid-DB-, marker- or config-copy leaves every
    # pre-existing destination byte-identical.
    if (os.path.lexists(marker_src) and not marker_src.is_symlink()
            and not _regular_file(marker_src)):
        raise BackupError(
            "restore refused: backup marker is not a private regular file")
    staged: list[tuple[Path, Path]] = []
    try:
        if marker_src.exists() and not marker_src.is_symlink():
            staged.append((_stage_copy(marker_src, marker), marker))
        elif not marker.exists() or marker.is_symlink():
            staged.append((_temp_sibling(marker), marker))
        # else: snapshot has no marker and destination already has one;
        # keep its existing content, as the old O_CREAT-without-trunc did.
        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged.append((_stage_copy(src_cfg, dest), dest))
        sqlite_backup(src_db, live)
        for tmp, target in staged:
            _publish_temp(tmp, target)
        if marker.exists() and not marker.is_symlink():
            _chmod_file(marker)
    except BaseException:
        for tmp, _target in staged:
            _discard_temp(tmp)
        raise
    return live


def _invoking_owner(env):
    """(uid, gid) of the sudo caller, or None outside a real sudo restore.

    sudo runs with euid 0; without this the files a restore writes are created
    root-owned and the user units can no longer open them.
    """
    if os.geteuid() != 0:
        return None
    ids = []
    for name in ("SUDO_UID", "SUDO_GID"):
        raw = str(env.get(name, ""))
        if not raw.isascii() or not raw.isdigit():
            return None
        ids.append(int(raw))
    return ids[0], ids[1]


def _chown_restored(paths, env) -> None:
    owner = _invoking_owner(env)
    if owner is None:
        return
    for path in paths:
        if path is None:
            continue
        p = Path(path)
        if p.exists() and not p.is_symlink():
            os.chown(p, owner[0], owner[1])


def restore(cfg, snap, config_dest=None, state_dest=None, env=None) -> Path:
    assert_owner_restore(cfg, True, env=env)
    # Check the raw destination leaf before _resolve() hides the link:
    # a symlinked state dest would otherwise be chmodded/written as root.
    if state_dest is not None:
        _refuse_dir_symlink(state_dest, "restore refused: state destination")
    if config_dest is not None:
        _refuse_dir_symlink(
            Path(config_dest).expanduser().parent,
            "restore refused: config destination directory")
    live_state = _resolve(state_dir(cfg))
    dest_state = _resolve(state_dest) if state_dest is not None else live_state
    live_db = live_state / "megacook.sqlite3"
    if dest_state == live_state and live_db.exists():
        raise BackupError("restore refused: stop services and move the live quota database first")
    live = _restore_files(cfg, snap, config_dest=config_dest, state_dest=dest_state)
    env = os.environ if env is None else env
    _chown_restored([dest_state, live, dest_state / MARKER, config_dest], env)
    return live


def verify(cfg, snap=None, dest_dir=None) -> dict:
    # Raw leaves first, before resolving or opening the snapshot DB:
    # a symlinked dest would be chmodded/filled, a symlinked snapshot
    # would be opened (read-write) through the link.
    if dest_dir is not None:
        _refuse_dir_symlink(dest_dir, "verify refused: destination directory")
    snaps = list_backups(cfg)
    if snap is None:
        if not snaps:
            raise BackupError("no backups available to verify")
        snap = snaps[-1]
    _refuse_dir_symlink(snap, "verify refused: backup snapshot")
    snap = Path(snap)
    src_db = snap / "megacook.sqlite3"
    db = _open_checked(src_db)
    integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
    db.close()
    cleanup = dest_dir is None
    dest = Path(dest_dir) if dest_dir else Path(tempfile.mkdtemp(prefix="megacook-verify-"))
    try:
        dest_real = _resolve(dest)
        live_real = _resolve(state_dir(cfg))
        if dest_real == live_real:
            raise BackupError("verify refused: temporary restore path resolved to the live state directory")
        _restore_files(cfg, snap, config_dest=dest_real / "config.toml", state_dest=dest_real)
        restored = dest / "megacook.sqlite3"
        check = sqlite3.connect(restored)
        try:
            restored_integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            check.close()
        if restored_integrity != "ok":
            raise BackupError("restored database failed integrity_check")
        if table_rows(src_db) != table_rows(restored):
            raise BackupError("restored rows do not match the backup")
        return {
            "ok": True,
            "integrity": integrity,
            "snapshot": str(snap),
            "restored": str(restored),
        }
    finally:
        if cleanup:
            shutil.rmtree(dest, ignore_errors=True)


def _snapshot_size(snap: Path) -> int:
    total = 0
    for name in ("megacook.sqlite3", "config.toml", "SHA256SUMS", MARKER):
        path = snap / name
        if _regular_file(path):
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def backup_status(cfg, limit=20, now=None) -> dict:
    """Read-only inventory of good backup snapshots, newest first.

    Only snapshots that pass the same integrity/manifest checks as
    list_backups are counted, so a corrupt or partial directory is never
    presented as a usable backup. Nothing is written or restored.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise BackupError("backup list limit must be an integer between 1 and 1000")
    now = time.time() if now is None else now
    snaps = list_backups(cfg)
    entries = []
    for snap in reversed(snaps[-limit:]):
        match = _SNAPSHOT_NAME.match(snap.name)
        if match:
            mtime = datetime.strptime(
                match.group(1), "%Y%m%dT%H%M%SZ").replace(
                tzinfo=timezone.utc).timestamp()
        else:
            try:
                mtime = snap.stat().st_mtime
            except OSError:
                mtime = now
        entries.append({
            "name": snap.name,
            "path": str(snap),
            "age_seconds": max(0, int(now - mtime)),
            "size_bytes": _snapshot_size(snap),
            "has_manifest": _regular_file(snap / "SHA256SUMS"),
        })
    return {
        "dir": str(backup_dir(cfg)),
        "keep": cfg["backup"].get("keep"),
        "count": len(snaps),
        "newest": snaps[-1].name if snaps else None,
        "oldest": snaps[0].name if snaps else None,
        "snapshots": entries,
    }


def render_backup_status(status: dict) -> str:
    if not status["count"]:
        return f"no backups in {status['dir']} (keep={status['keep']})"
    lines = [f"{status['count']} backup(s) in {status['dir']} (keep={status['keep']}), newest first:"]
    for entry in status["snapshots"]:
        manifest = "manifest" if entry["has_manifest"] else "no-manifest"
        lines.append(
            f"  {entry['name']}  age={entry['age_seconds']}s  "
            f"size={entry['size_bytes']}B  {manifest}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.backup",
        description="Inspect megacook backup snapshots (read-only).")
    sub = ap.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list good backup snapshots, newest first")
    listing.add_argument("--config", default=None, help="config.toml path")
    listing.add_argument("--dir", default=None,
                         help="backups directory (skips config loading)")
    listing.add_argument("--limit", type=int, default=20)
    listing.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)

    try:
        if args.dir:
            cfg = {"backup": {"dir": args.dir, "keep": None}}
        else:
            from .config import load
            cfg = load(args.config)
        status = backup_status(cfg, limit=args.limit)
    except (BackupError, OSError, ValueError) as exc:
        print(f"backup: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(status, indent=1, sort_keys=True))
    else:
        print(render_backup_status(status))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
