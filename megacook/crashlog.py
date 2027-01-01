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

Privacy is unchanged: files are 0600 from creation, a symlinked
``crash.log`` is refused (``O_NOFOLLOW``) rather than followed, and the
append/rotate sequence is serialised with a private lock file so two
concurrent recorders cannot interleave a rotation.

Credentials are redacted before the size caps (#376): journal lines are
where a provider error or debug print can echo a key, and
``crash-latest.json`` is the shareable debugging artifact. Exact values
of cfg-named secret env vars (provider ``api_key_env``/``account_id_env``,
heartbeat ``secret_env``) are swept first, longest first, mirroring the
doctor's known-credential sweep; credential shapes
(``privacy.CREDENTIAL_PATTERNS``, plus ``Authorization:`` header values
and URL userinfo passwords) are swept second. Redacting before capping
means a secret straddling the truncation boundary cannot leak a prefix.
Malformed cfg falls back to pattern-only redaction, and a hostile
``__str__`` falls back to a placeholder, so recording a crash still
never masks the crash itself. Ordinary text is byte-identical.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import stat
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import state_dir
from .hooks import secret_names
from .privacy import CREDENTIAL_PATTERNS
from .private_fs import atomic_write_text, open_private_lock

MAX_CRASH_LOG_BYTES = 1024 * 1024
MAX_LOG_LINES = 30
MAX_LINE_CHARS = 2000
MAX_FIELD_CHARS = 512
_TRUNCATED = "...[truncated]"
_REDACTED = "[redacted]"
# Pattern redaction runs on at most this prefix: far beyond the final
# caps, so nothing that survives capping escapes the sweep, while a
# huge planted line cannot make the recorder do unbounded regex work.
# Exact known-secret values are swept over the full text first.
_MAX_REDACT_CHARS = 16384
# Shapes CREDENTIAL_PATTERNS does not cover, keeping the readable name.
# The URL patterns must not eat an ordinary host:port: the @-form needs
# the closing @, and the truncated form needs a long non-numeric
# password, which a port never is.
_EXTRA_PATTERNS = (
    r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic|token)?\s*)\S+",
    r"(?i)\b((?:api[ _-]?key|access[ _-]?token|auth[ _-]?token|"
    r"secret[ _-]?key|client[ _-]?secret|password|passwd|passphrase)\b"
    r"\s*(?:[:=]|is)\s*[\"']?)[^\s\"']+",
    r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^/\s@]+@",
    r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+:)"
    r"(?=[^/\s@]*[A-Za-z])[^/\s@]{8,}",
    r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@]{20,}@",
)
_EXTRA_RES = tuple(re.compile(pattern) for pattern in _EXTRA_PATTERNS)
_CREDENTIAL_RES = tuple(re.compile(pattern)
                        for pattern in CREDENTIAL_PATTERNS)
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
        proc = subprocess.run(
            # --unit=<value> form: a unit name can never be read as an option.
            ["journalctl", "--user", f"--unit={unit}", "-n", str(limit),
             "--no-pager", "-o", "cat"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode:
        return []
    return [line for line in proc.stdout.splitlines() if line][-limit:]


def _coerce_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if value is None:
        return ""
    try:
        return str(value)
    except Exception:
        # A hostile __str__ must not mask the crash being recorded, and
        # its message may itself carry a secret: name only the type.
        return f"<unprintable {type(value).__name__}>"


def _known_secrets(cfg, env) -> list[str]:
    """Exact cfg-named secret values present in env, longest first.

    Raw and stripped forms both count (the router strips keys before
    use); values under 4 chars are ignored, as in the doctor, so an
    ordinary short word is never blanked. Malformed cfg yields no
    known values rather than raising: pattern redaction still applies
    and the crash is still recorded.
    """
    try:
        names = secret_names(cfg)
    except Exception:
        return []
    values = set()
    for name in names:
        try:
            raw = env.get(name, "")
        except Exception:
            continue
        if not isinstance(raw, str):
            continue
        for value in (raw, raw.strip()):
            if len(value) >= 4:
                values.add(value)
    return sorted(values, key=len, reverse=True)


def _redact(text: str, secrets) -> str:
    for value in secrets:
        text = text.replace(value, _REDACTED)
    if len(text) > _MAX_REDACT_CHARS:
        text = text[:_MAX_REDACT_CHARS]
    for pattern in _EXTRA_RES:
        text = pattern.sub(
            lambda m: m.group(1) + _REDACTED
            + ("@" if m.group(0).endswith("@") else ""), text)
    for pattern in _CREDENTIAL_RES:
        text = pattern.sub(_REDACTED, text)
    return text


def _cap_text(value, max_chars: int, secrets=()) -> str:
    text = _redact(_coerce_text(value), secrets)
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(_TRUNCATED)] + _TRUNCATED


def _bounded_log_lines(log_lines, secrets=()) -> list[str]:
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
    return [_cap_text(item, MAX_LINE_CHARS, secrets) for item in items]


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
    secrets = _known_secrets(cfg, env)
    record = {
        "timestamp": _stamp(clock),
        "unit": _cap_text(unit, MAX_FIELD_CHARS, secrets),
        "result": _cap_text(result, MAX_FIELD_CHARS, secrets),
        "exit_code": _cap_text(exit_code, MAX_FIELD_CHARS, secrets),
        "exit_status": _cap_text(exit_status, MAX_FIELD_CHARS, secrets),
        "log_lines": _bounded_log_lines(log_lines, secrets),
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
