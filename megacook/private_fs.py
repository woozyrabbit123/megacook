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
