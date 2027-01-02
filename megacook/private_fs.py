"""Private (0600) atomic writes and lock files for state on disk.

State under the user's state directory can carry prompts, model answers, diffs,
PR bodies and browser evidence.  Creating a temp file with the process umask
leaves it 0644 under the usual umask 022, so everything here uses ``mkstemp``
(0600 by construction, ``O_CREAT|O_EXCL``) and ``fchmod``, fsyncs before the
replace and fsyncs the parent directory afterwards where the platform allows it.
"""
from __future__ import annotations

import errno
import os
import stat
import tempfile
from pathlib import Path


def _atomic_write(path: Path, data: str | bytes, binary: bool, mkdir: bool) -> None:
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        mode = "wb" if binary else "w"
        kwargs = {} if binary else {"encoding": "utf-8"}
        with os.fdopen(fd, mode, **kwargs) as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:  # make the rename itself durable where the platform allows it
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def atomic_write_text(path: Path, text: str, *, mkdir: bool = False) -> None:
    """Atomically replace ``path`` with ``text`` at mode 0600."""
    _atomic_write(path, text, binary=False, mkdir=mkdir)


def atomic_write_bytes(path: Path, data: bytes, *, mkdir: bool = False) -> None:
    """Atomically replace ``path`` with ``data`` at mode 0600."""
    _atomic_write(path, data, binary=True, mkdir=mkdir)


def open_private_lock(path: Path):
    """Open an append-mode lock file that is 0600 from creation.

    Fail closed on a planted link or non-regular file at the lock path:
    following a symlink (or opening a hardlink/FIFO) would fchmod a file
    that is not the lock and hand callers a flock on the wrong inode, so
    two processes could each believe they hold the same lock.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError(errno.EINVAL, "lock path is not a private regular file", str(path))
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "a+")


# -- read-only audit ------------------------------------------------------------
# The writers above guarantee 0600 for files they create, but nothing could
# check an existing state tree (restored backup, copied directory, planted
# symlink) without reading contents. audit() reports kind/mode/privacy per
# path, never follows a symlink, never opens a file, is bounded, and
# creates nothing.
def _audit_one(path: Path) -> dict:
    row = {"path": str(path), "kind": "missing", "mode": None, "private": False,
           "size": None, "hardlinks": None, "problem": None}
    try:
        info = path.lstat()
    except FileNotFoundError:
        row["problem"] = "missing"
        return row
    except OSError as exc:
        row.update(kind="unreadable", problem=f"cannot stat: {exc}")
        return row
    mode = stat.S_IMODE(info.st_mode)
    row.update(mode=oct(mode), size=info.st_size, hardlinks=info.st_nlink)
    if stat.S_ISLNK(info.st_mode):
        row.update(kind="symlink", problem="symlink (not followed)")
    elif stat.S_ISDIR(info.st_mode):
        row["kind"] = "directory"
        row["private"] = mode & 0o077 == 0
        if not row["private"]:
            row["problem"] = "directory is group/other accessible (want 0700)"
    elif stat.S_ISREG(info.st_mode):
        row["kind"] = "file"
        row["private"] = mode & 0o077 == 0 and info.st_nlink == 1
        if mode & 0o077:
            row["problem"] = "file is group/other accessible (want 0600)"
        elif info.st_nlink != 1:
            row["problem"] = "file has multiple hardlinks"
    else:
        row.update(kind="other", problem="not a regular file or directory")
    return row


def audit(paths, *, recursive=False, limit=1000) -> dict:
    """Audit ``paths`` (optionally a directory tree) for private modes."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    limit = max(1, min(int(limit), 100_000))
    rows, queue = [], [Path(p).expanduser() for p in paths]
    truncated = False
    index = 0
    while index < len(queue):
        if len(rows) >= limit:
            truncated = True
            break
        path = queue[index]
        index += 1
        row = _audit_one(path)
        rows.append(row)
        if recursive and row["kind"] == "directory":
            # Bound memory as well as rows: materialising+sorting every
            # child of a huge directory defeats limit. nsmallest keeps
            # only the cap we could still check (+1 to prove truncation).
            cap = max(0, limit - len(rows) - (len(queue) - index) + 1)
            try:
                import heapq
                children = heapq.nsmallest(cap, path.iterdir(),
                                           key=lambda p: p.name)
            except OSError as exc:
                row["problem"] = f"cannot list directory: {exc}"
                continue
            queue[index:index] = children
    problems = [r for r in rows if r["problem"]]
    return {"ok": not problems and not truncated, "checked": len(rows),
            "problem_count": len(problems), "truncated": truncated,
            "rows": rows, "reads_no_contents": True, "creates_nothing": True}


def main(argv=None) -> int:
    """``python3 -m megacook.private_fs audit [--recursive] PATH...``"""
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python3 -m megacook.private_fs")
    sub = parser.add_subparsers(dest="command", required=True)
    au = sub.add_parser("audit", help="report non-private modes/symlinks; reads no contents")
    au.add_argument("paths", nargs="+")
    au.add_argument("--recursive", action="store_true")
    au.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args(argv)
    out = audit(args.paths, recursive=args.recursive, limit=args.limit)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
