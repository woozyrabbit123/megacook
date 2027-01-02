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

Reading back (``list_crashes``/``show_crash``, or
``python3 -m megacook.crashlog list|show``) is the operator's view of
that log, newest first. It is bounded and fail-closed like the writer:
only the last ``MAX_CRASH_LOG_BYTES`` are scanned, a symlinked or
non-regular log is refused rather than followed, and corrupt, partial
or foreign lines are skipped and counted -- never raised on, and never
presented as records. Returned records carry only the writer's fields,
re-capped to the writer's bounds, so a planted record cannot smuggle
unbounded or extra data into the output.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import stat
import subprocess
import sys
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
DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 200
# A writer-produced record is at most ~30 lines x 2000 chars plus fields,
# JSON-escaped; anything far beyond that was not written by record_crash.
MAX_RECORD_BYTES = 512 * 1024
_RECORD_FIELDS = ("timestamp", "unit", "result", "exit_code", "exit_status")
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


def _parse_record(line: bytes) -> dict | None:
    """One log line -> a bounded record dict, or None if corrupt/foreign.

    Fail-closed on shape: exactly the writer's fields are returned (extra
    keys dropped), every scalar must be a string and ``log_lines`` a list
    of strings, and everything is re-capped to the writer's bounds.
    """
    if len(line) > MAX_RECORD_BYTES:
        return None
    try:
        raw = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    if any(not isinstance(raw.get(field), str) for field in _RECORD_FIELDS):
        return None
    log_lines = raw.get("log_lines")
    if (not isinstance(log_lines, list)
            or any(not isinstance(item, str) for item in log_lines)):
        return None
    record = {field: _cap_text(raw[field], MAX_FIELD_CHARS)
              for field in _RECORD_FIELDS}
    record["log_lines"] = _bounded_log_lines(log_lines)
    return record


def _scan(cfg, limit: int) -> tuple[list[dict], int]:
    """(newest-first records up to limit, corrupt lines skipped).

    Only the last MAX_CRASH_LOG_BYTES are read, so a pre-existing or
    planted oversized log cannot make the reader unbounded; a record
    straddling that boundary is counted corrupt rather than half-read.
    A missing log is simply no crashes yet. A symlinked, non-regular or
    hard-linked log is refused (OSError), mirroring the writer: the
    reader must never be pointed at some other file.
    """
    path = state_dir(cfg) / "crash.log"
    try:
        # O_NONBLOCK: a planted FIFO must be refused by the fstat
        # check below, not block the open forever.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return [], 0
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError("crash.log is not a private regular file")
        size = info.st_size
        start = max(0, size - MAX_CRASH_LOG_BYTES)
        chunks = []
        offset = start
        while offset < size:
            chunk = os.pread(fd, size - offset, offset)
            if not chunk:
                break  # truncated under us; parse what we have
            chunks.append(chunk)
            offset += len(chunk)
        data = b"".join(chunks)
        truncated_head = bool(start) and os.pread(fd, 1, start - 1) != b"\n"
    finally:
        os.close(fd)
    corrupt = 0
    if truncated_head:
        newline = data.find(b"\n")
        data = data[newline + 1:] if newline >= 0 else b""
        corrupt += 1
    records = []
    for line in data.split(b"\n"):
        if not line.strip():
            continue  # blank lines are not records, and not corruption
        record = _parse_record(line)
        if record is None:
            corrupt += 1
        else:
            records.append(record)
    records.reverse()  # file order is oldest first; operators want newest
    return records[:limit], corrupt


def _checked_limit(limit) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("crash list limit must be a positive integer")
    return min(limit, MAX_LIST_LIMIT)


def list_crashes(cfg, limit: int = DEFAULT_LIST_LIMIT) -> list[dict]:
    """Newest crash records first, at most ``limit`` (clamped to
    MAX_LIST_LIMIT). Corrupt/partial lines are skipped; use the CLI's
    ``--json`` output (``corrupt_skipped``) to see how many."""
    records, _corrupt = _scan(cfg, _checked_limit(limit))
    return records


def _checked_index(index) -> int:
    if (isinstance(index, bool) or not isinstance(index, int)
            or not 0 <= index < MAX_LIST_LIMIT):
        raise ValueError(
            f"crash index must be an integer in [0, {MAX_LIST_LIMIT})")
    return index


def show_crash(cfg, index: int = 0) -> dict | None:
    """The ``index``-th newest crash record (0 = newest), or None."""
    records = list_crashes(cfg, limit=_checked_index(index) + 1)
    return records[index] if index < len(records) else None


# Control characters and bidi overrides in unit names / journal lines must
# not reach the operator's terminal as escape sequences or spoofed text.
_UNSAFE_CHARS = frozenset(
    chr(c) for c in range(0x20)) | {"\x7f"} | {
    chr(c) for c in range(0x80, 0xA0)} | {
    chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))}


def _clean(text: str) -> str:
    # Lone surrogates (from \ud800-style escapes in a planted record)
    # would crash printing to a UTF-8 terminal; neutralise them too.
    return "".join(
        "?" if c in _UNSAFE_CHARS or 0xD800 <= ord(c) <= 0xDFFF else c
        for c in text)


def _format_list(records: list[dict]) -> str:
    lines = []
    for record in records:
        lines.append(
            f"{_clean(record['timestamp']) or '-'}  "
            f"{_clean(record['unit']) or '-'}  "
            f"result={_clean(record['result']) or '-'}  "
            f"exit={_clean(record['exit_code']) or '-'}"
            f"/{_clean(record['exit_status']) or '-'}  "
            f"({len(record['log_lines'])} log lines)")
    return "\n".join(lines) + "\n"


def _format_show(record: dict) -> str:
    lines = [f"{field}: {_clean(record[field]) or '-'}"
             for field in _RECORD_FIELDS]
    if record["log_lines"]:
        lines.append("log_lines:")
        lines.extend(f"  {_clean(line)}" for line in record["log_lines"])
    else:
        lines.append("log_lines: (none)")
    return "\n".join(lines) + "\n"


def _positive_int(text: str) -> int:
    try:
        value = int(text, 10)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text, 10)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.crashlog",
        description="List or show recorded unit crashes, newest first")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON")
    common.add_argument("--config", help="config file (default: discovered)")
    common.add_argument("--state-dir",
                        help="state directory holding crash.log "
                             "(skips config loading)")
    list_parser = sub.add_parser("list", parents=[common],
                                 help="list recent crash records")
    list_parser.add_argument(
        "--limit", type=_positive_int, default=DEFAULT_LIST_LIMIT,
        help=f"max records to show (default {DEFAULT_LIST_LIMIT}, "
             f"max {MAX_LIST_LIMIT})")
    show_parser = sub.add_parser("show", parents=[common],
                                 help="show one crash record in full")
    show_parser.add_argument(
        "index", nargs="?", type=_non_negative_int, default=0,
        help="0 = newest (default), 1 = the one before, ...")
    args = parser.parse_args(argv)

    if args.state_dir is not None:
        cfg = {"server": {"state_dir": args.state_dir}}
    else:
        try:
            from .config import load
            cfg = load(args.config)
        except Exception as exc:  # broken config must not hide the crashes
            print(f"megacook crashlog: cannot load config: {exc} "
                  f"(try --state-dir)", file=sys.stderr)
            return 2
    try:
        if args.command == "list":
            records, corrupt = _scan(cfg, _checked_limit(args.limit))
            if args.json:
                print(json.dumps({"crashes": records,
                                  "corrupt_skipped": corrupt},
                                 indent=2, sort_keys=True))
            elif records:
                print(_format_list(records), end="")
            else:
                print("no crash records")
            if corrupt and not args.json:
                print(f"megacook crashlog: skipped {corrupt} corrupt "
                      f"record(s) in crash.log", file=sys.stderr)
            return 0
        records, corrupt = _scan(cfg, _checked_index(args.index) + 1)
        record = records[args.index] if args.index < len(records) else None
        if corrupt:
            print(f"megacook crashlog: skipped {corrupt} corrupt "
                  f"record(s) in crash.log", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"megacook crashlog: {exc}", file=sys.stderr)
        return 2
    if record is None:
        print("megacook crashlog: no crash record at that index",
              file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        print(_format_show(record), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
