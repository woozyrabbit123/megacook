"""Bounded, private crash records.

One JSON record per unit failure is appended to ``crash.log`` in the state
directory, and the newest record is mirrored to ``crash-latest.json``.
A unit in a crash loop is exactly when this matters, so growth is bounded
by construction rather than by an external rotator:

- ``crash.log`` never exceeds ``MAX_CRASH_LOG_BYTES`` (1 MiB). When an
  append would cross the cap, the oldest complete records are dropped and
  the newest records that fit are kept (tail-keep), via a 0600 temp file
  atomically renamed over the log. The newest record is always present.
- Each record is bounded: at most ``MAX_LOG_LINES`` log lines of at most
  ``MAX_LINE_CHARS`` characters, and scalar fields of at most
  ``MAX_FIELD_CHARS`` characters. Anything cut carries an explicit
  ``...[truncated]`` marker; non-string values are coerced to strings
  instead of crashing ``json.dumps`` in the failure path.
- A malformed clock (NaN/inf/huge/non-numeric, or one that raises) falls
  back to the wall clock, then to the epoch, so recording a crash never
  masks the crash itself with a raw ``ValueError``/``OverflowError``.
- Journal capture is bounded before the record caps run: ``journalctl``
  output is streamed (never buffered whole), decoded as UTF-8 with
  replacement so binary a unit printed cannot raise ``UnicodeDecodeError``
  out of the recorder, at most ``MAX_JOURNAL_CAPTURE_BYTES`` are processed
  in at most ``_JOURNAL_TIMEOUT_SECONDS``, bytes kept per line are capped
  (the rest of a huge line is drained and discarded, so later lines still
  arrive), stderr is discarded rather than buffered, and the child is
  killed and reaped on timeout or when the byte budget is exhausted.

Privacy is unchanged: files are 0600 from creation, a symlinked
``crash.log`` is refused (``O_NOFOLLOW``) rather than followed, and the
append/rotate sequence is serialised with a private lock file so two
concurrent recorders cannot interleave a rotation.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import select
import stat
import subprocess
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .config import state_dir
from .private_fs import atomic_write_text, open_private_lock

MAX_CRASH_LOG_BYTES = 1024 * 1024
MAX_LOG_LINES = 30
MAX_LINE_CHARS = 2000
MAX_FIELD_CHARS = 512
# Journal capture bounds (see module docstring): bytes kept per line are
# enough for MAX_LINE_CHARS of 4-byte UTF-8; total bytes processed and wall
# time are capped so a flooding/hanging journalctl cannot stall or OOM the
# failure path. Anything cut carries the truncation marker.
MAX_JOURNAL_LINE_BYTES = MAX_LINE_CHARS * 4
MAX_JOURNAL_CAPTURE_BYTES = 4 * 1024 * 1024
_JOURNAL_TIMEOUT_SECONDS = 5.0
_TRUNCATED = "...[truncated]"
# datetime.fromtimestamp range guard (9999-12-31T23:59:59Z).
_MAX_TIMESTAMP = 253402300799


def _journal_lines(unit: str, limit: int = 30) -> list[str]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("journal line limit must be a positive integer")
    limit = min(limit, MAX_LOG_LINES)
    if (not isinstance(unit, str) or not unit.strip()
            or any(ord(c) < 0x20 or ord(c) == 0x7F for c in unit)):
        return []
    try:
        proc = subprocess.Popen(
            # --unit=<value> form: a unit name can never be read as an option.
            ["journalctl", "--user", f"--unit={unit}", "-n", str(limit),
             "--no-pager", "-o", "cat"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            # stderr is diagnostics we never record: discard it instead of
            # buffering an unbounded amount of it in the failure path.
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return []
    lines: deque[str] = deque(maxlen=limit)
    current = bytearray()
    current_truncated = False

    def finish_line() -> None:
        nonlocal current, current_truncated
        raw = bytes(current)
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        # Replacement decoding: binary a unit printed must never raise
        # UnicodeDecodeError out of the crash recorder.
        text = raw.decode("utf-8", "replace")
        if current_truncated:
            text += _TRUNCATED
        if text:
            lines.append(_cap_text(text, MAX_LINE_CHARS))
        current = bytearray()
        current_truncated = False

    def feed(chunk: bytes) -> None:
        nonlocal current, current_truncated
        start = 0
        while True:
            newline = chunk.find(b"\n", start)
            segment = chunk[start:] if newline < 0 else chunk[start:newline]
            room = MAX_JOURNAL_LINE_BYTES - len(current)
            if len(segment) > room:
                # Keep only the capped prefix; drain and discard the rest
                # of the huge line so later lines still arrive.
                current += segment[:room]
                current_truncated = True
            else:
                current += segment
            if newline < 0:
                return
            finish_line()
            start = newline + 1

    processed = 0
    stopped_early = False
    deadline = time.monotonic() + _JOURNAL_TIMEOUT_SECONDS
    try:
        fd = proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stopped_early = True
                break
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                stopped_early = True
                break
            chunk = os.read(fd, 65536)
            if not chunk:
                break  # EOF
            processed += len(chunk)
            if processed > MAX_JOURNAL_CAPTURE_BYTES:
                # Feed only up to the budget, then stop: capture memory
                # and work stay bounded however much journalctl emits.
                feed(chunk[:len(chunk) - (processed
                                          - MAX_JOURNAL_CAPTURE_BYTES)])
                stopped_early = True
                break
            feed(chunk)
    except OSError:
        stopped_early = True
    finally:
        if proc.poll() is None:
            if stopped_early:
                proc.kill()
            else:
                # EOF but the child has not exited: give it only the time
                # left in the budget, then kill rather than hang recording.
                try:
                    proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    stopped_early = True
                    proc.kill()
        proc.wait()  # always reap; never leave a zombie journalctl
        proc.stdout.close()
    if current or current_truncated:
        finish_line()
    if not stopped_early and proc.returncode:
        return []
    return list(lines)


def _coerce_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if value is None:
        return ""
    return str(value)


def _cap_text(value, max_chars: int) -> str:
    text = _coerce_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(_TRUNCATED)] + _TRUNCATED


def _bounded_log_lines(log_lines) -> list[str]:
    if isinstance(log_lines, (str, bytes, bytearray)):
        items = [log_lines]
    else:
        try:
            items = list(log_lines)
        except TypeError:
            items = [log_lines]
    omitted = len(items) - MAX_LOG_LINES
    if omitted > 0:
        marker = f"{_TRUNCATED} {omitted + 1} earlier log lines omitted"
        items = [marker] + items[-(MAX_LOG_LINES - 1):]
    return [_cap_text(item, MAX_LINE_CHARS) for item in items]


def _stamp(clock) -> str:
    for candidate in (clock, time.time):
        try:
            value = candidate()
        except Exception:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value) and 0 <= value <= _MAX_TIMESTAMP:
            return datetime.fromtimestamp(value, timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
    return "1970-01-01T00:00:00Z"


def _fsync_dir(directory: Path) -> None:
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _append_record(path: Path, payload: bytes) -> None:
    """Append payload, tail-keeping older records so the cap holds.

    Caller holds the lock. A symlinked or non-regular log is refused via
    O_NOFOLLOW + fstat before anything is written or replaced.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND
                 | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("crash.log is not a private regular file")
        os.fchmod(fd, 0o600)
        size = info.st_size
        prefix = b""
        if size and os.pread(fd, 1, size - 1) != b"\n":
            prefix = b"\n"  # keep every record on its own parseable line
        if size + len(prefix) + len(payload) <= MAX_CRASH_LOG_BYTES:
            os.write(fd, prefix + payload)
            os.fsync(fd)
            return
        # Over the cap: keep the newest complete records that fit beside
        # the new one. Read only the tail we might keep, never the whole
        # (possibly huge, pre-existing) file.
        keep_budget = MAX_CRASH_LOG_BYTES - len(payload)
        tail = b""
        if keep_budget > 0 and size:
            start = max(0, size - keep_budget)
            tail = os.pread(fd, size - start, start)
            if start:
                newline = tail.find(b"\n")
                tail = tail[newline + 1:] if newline >= 0 else b""
            if tail and not tail.endswith(b"\n"):
                tail += b"\n"
        content = tail + payload
    finally:
        os.close(fd)
    # Atomic replace through a 0600 temp file in the same directory; the
    # O_NOFOLLOW check above already refused a planted symlink, and the
    # state directory is 0700, so the rename cannot be redirected by
    # another user between the check and the replace.
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".crash.", suffix=".tmp",
                                        dir=str(path.parent))
    try:
        os.fchmod(tmp_fd, 0o600)
        with os.fdopen(tmp_fd, "wb") as fh:
            tmp_fd = -1
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def record_crash(cfg, unit, result=None, exit_code=None, exit_status=None,
                 log_lines=None, clock=time.time, env=None) -> Path:
    env = os.environ if env is None else env
    result = result if result is not None else env.get("SERVICE_RESULT", "unknown")
    exit_code = exit_code if exit_code is not None else env.get("EXIT_CODE", "")
    exit_status = exit_status if exit_status is not None else env.get("EXIT_STATUS", "")
    if log_lines is None:
        log_lines = _journal_lines(unit)
    directory = state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)
    record = {
        "timestamp": _stamp(clock),
        "unit": _cap_text(unit, MAX_FIELD_CHARS),
        "result": _cap_text(result, MAX_FIELD_CHARS),
        "exit_code": _cap_text(exit_code, MAX_FIELD_CHARS),
        "exit_status": _cap_text(exit_status, MAX_FIELD_CHARS),
        "log_lines": _bounded_log_lines(log_lines),
    }
    payload = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    path = directory / "crash.log"
    # Journal lines can carry anything a unit printed, so the record must
    # be private before any of it is written: 0600 from creation, a
    # pre-existing file tightened via fchmod before writing, and a symlink
    # planted at crash.log refused (O_NOFOLLOW) instead of appended to --
    # and chmodded -- through its target. The lock serialises recorders
    # so a rotation cannot race another append.
    lock = open_private_lock(directory / "crash.log.lock")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        _append_record(path, payload)
        # Atomic 0600 replace: a symlinked crash-latest.json is replaced
        # rather than followed, and a crash mid-write cannot leave corrupt
        # JSON behind.
        atomic_write_text(directory / "crash-latest.json",
                          json.dumps(record, indent=2, sort_keys=True) + "\n")
        _fsync_dir(directory)
    finally:
        lock.close()
    return path
