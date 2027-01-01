"""One alert per open incident, deduplicated in ``alerts.json``.

Fail-closed contract (#279): the dedupe state guards an external send (the
alert hook), so corrupt state must never be treated as "no incidents" --
that silently re-fires the hook for an incident that may already be open.

- ``read_alerts`` returns ``{}`` only when ``alerts.json`` is genuinely
  absent. Corrupt, truncated, non-dict, oversized, symlinked/hardlinked or
  schema-invalid state raises :class:`AlertStateError`.
- ``raise_alert`` on corrupt state or a refused lock logs an error, returns
  ``False`` (suppressed), does not run the hook and leaves the state file
  byte-identical for the operator to repair; it is never silently reset.
- ``clear_alert`` on corrupt state logs an error and no-ops.
- The lock goes through ``private_fs.open_private_lock`` (``O_NOFOLLOW``,
  regular-file and single-link checks), so a planted symlink/hardlink/FIFO
  cannot hand two processes flocks on different inodes or get a foreign
  file chmodded.
- A clock returning a non-finite/non-numeric/negative value (or raising)
  falls back to wall time, so invalid JSON (``NaN``) is never written and
  the incident is not lost. Invalid hook/timeout config likewise records
  the incident first and skips the hook instead of crashing after the
  write. Well-formed state, the sendguard reservation and its idempotency
  key format are unchanged.
- Huge ints (too large to convert to float, where ``math.isfinite`` raises
  ``OverflowError``) and deeply nested JSON (``RecursionError``) follow the
  same contract instead of escaping as raw crashes; a timeout above the
  hook cap is invalid config up front, before any sendguard reservation.
  Overflow floats (``1e999`` -> ``inf``, bypassing ``parse_constant``) are
  rejected at parse time wherever they appear, including preserved extra
  record fields, so a later rewrite cannot crash on ``allow_nan=False``.
"""
from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import stat
import tempfile
import time
from pathlib import Path

from .config import state_dir
from .hooks import MAX_HOOK_TIMEOUT_SECONDS, run_command, secret_names
from .private_fs import open_private_lock
from .sendguard import reserve_external_send

log = logging.getLogger("megacook")

# alerts.json holds one small record per incident key; anything larger is
# corrupt or planted, and reading it unbounded would let it OOM the caller.
MAX_ALERTS_BYTES = 1024 * 1024


class AlertStateError(RuntimeError):
    """alerts.json exists but is corrupt, oversized, linked or malformed."""


def _path(cfg) -> Path:
    directory = state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)
    return directory / "alerts.json"


def _lock(cfg):
    """Flock alerts.lock, refusing planted links/non-regular files."""
    handle = open_private_lock(_path(cfg).with_suffix(".lock"))
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    except BaseException:
        handle.close()
        raise
    return handle


def _unlock(handle) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _no_duplicates(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise AlertStateError(f"alerts.json has duplicate key {key!r}")
        data[key] = value
    return data


def _reject_constant(name):
    raise AlertStateError(f"alerts.json contains non-finite constant {name}")


def _parse_finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise AlertStateError(
            f"alerts.json contains non-finite float {text}")
    return value


def _is_finite_number(value) -> bool:
    """True for a real int/float; huge ints are not finite timestamps.

    ``math.isfinite(10**400)`` raises ``OverflowError`` (int too large to
    convert to float) instead of returning False, so it must be caught
    here or the fail-closed contract above escapes as a raw crash.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_record(key, record) -> None:
    if not isinstance(record, dict):
        raise AlertStateError(f"alert record {key!r} is not an object")
    if not isinstance(record.get("open"), bool):
        raise AlertStateError(f"alert record {key!r} has non-bool 'open'")
    at = record.get("at")
    if not _is_finite_number(at) or at < 0:
        raise AlertStateError(f"alert record {key!r} has invalid 'at'")
    if not isinstance(record.get("message"), str):
        raise AlertStateError(f"alert record {key!r} has non-string 'message'")


def read_alerts(cfg) -> dict:
    """Return validated alert records; ``{}`` only when no state file exists.

    Raises :class:`AlertStateError` for any present-but-untrustworthy state
    instead of pretending there are no open incidents.
    """
    path = _path(cfg)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise AlertStateError(f"alerts.json cannot be opened safely: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AlertStateError("alerts.json is not a private regular file")
        if info.st_size > MAX_ALERTS_BYTES:
            raise AlertStateError(
                f"alerts.json is {info.st_size} bytes, over the "
                f"{MAX_ALERTS_BYTES}-byte cap")
        chunks = []
        remaining = MAX_ALERTS_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except AlertStateError:
        raise
    except OSError as e:
        raise AlertStateError(f"alerts.json cannot be read: {e}") from e
    finally:
        os.close(fd)
    if len(raw) > MAX_ALERTS_BYTES:
        raise AlertStateError(f"alerts.json exceeds the {MAX_ALERTS_BYTES}-byte cap")
    try:
        data = json.loads(raw.decode("utf-8"),
                          object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant,
                          parse_float=_parse_finite_float)
    except AlertStateError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        # RecursionError: deeply nested JSON within the size cap.
        raise AlertStateError(f"alerts.json is corrupt: {e}") from e
    if not isinstance(data, dict):
        raise AlertStateError("alerts.json is not a JSON object")
    for key, record in data.items():
        _validate_record(key, record)
    return data


def _write(cfg, data) -> None:
    path = _path(cfg)
    fd, tmp_name = tempfile.mkstemp(prefix=".alerts.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, sort_keys=True,
                                allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        # os.replace swaps the directory entry itself, so a planted symlink
        # at the destination is replaced, never followed. The temp file is
        # already 0600; do not chmod the destination path afterwards, as a
        # swapped-in foreign file would be chmodded instead.
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _opened_at(clock) -> float:
    """Clock value, falling back to wall time on any unusable reading."""
    try:
        at = clock()
    except Exception as e:
        log.error("alert clock failed (%s); using wall time", type(e).__name__)
        return time.time()
    if not _is_finite_number(at) or at < 0:
        log.error("alert clock returned invalid value %r; using wall time", at)
        return time.time()
    return at


def _hook_config(cfg):
    """(hook, timeout) or (None, None) when config is invalid.

    Validated before any hook runs; the caller records the incident either
    way so a config mistake cannot lose it or crash after the write.
    """
    alert_cfg = cfg.get("alert") if isinstance(cfg, dict) else None
    if alert_cfg is None:
        return "", 15
    if not isinstance(alert_cfg, dict):
        log.error("alert config is not a table; hook skipped")
        return None, None
    hook = alert_cfg.get("hook", "")
    if hook in ("", None, []):
        return "", 15
    if not (isinstance(hook, str)
            or (isinstance(hook, list) and hook
                and all(isinstance(part, str) for part in hook))):
        log.error("alert hook must be a shell string or argument array; hook skipped")
        return None, None
    timeout = alert_cfg.get("timeout_seconds", 15)
    # Above the hook cap run_command would refuse only after the sendguard
    # reservation is burned, so treat it as invalid config here instead.
    if not _is_finite_number(timeout) or timeout <= 0 \
            or timeout > MAX_HOOK_TIMEOUT_SECONDS:
        log.error("alert timeout_seconds %r is invalid; hook skipped", timeout)
        return None, None
    return hook, timeout


def raise_alert(cfg, key, message, env=None, clock=time.time) -> bool:
    """Raise one alert per open incident. Returns True when this call is the first.

    Returns False without running the hook when the incident is already
    open, when key/message are not strings, or when the dedupe state or
    lock cannot be trusted (fail closed: a duplicate external send is
    worse than a suppressed one, and the error is logged for repair).
    """
    if not isinstance(key, str) or not key or not isinstance(message, str):
        log.error("alert refused: key and message must be strings (key=%r)", key)
        return False
    hook, timeout = _hook_config(cfg)
    try:
        lock = _lock(cfg)
    except OSError as e:
        log.error("alert %s suppressed: lock refused (%s)", key, e)
        return False
    try:
        try:
            alerts = read_alerts(cfg)
        except AlertStateError as e:
            log.error("alert %s suppressed: %s; state left untouched for repair",
                      key, e)
            return False
        current = alerts.get(key)
        if isinstance(current, dict) and current.get("open"):
            log.info("alert suppressed duplicate %s", key)
            return False
        at = _opened_at(clock)
        alerts[key] = {"open": True, "at": at, "message": message}
        _write(cfg, alerts)
    finally:
        _unlock(lock)
    log.error("ALERT %s %s", key, message)
    if hook:
        # The hook is the external send (Telegram/email/webhook script). Route
        # it through sendguard: one reservation per incident (key + opened-at),
        # persisted before the hook runs, so a retry cannot send twice even if
        # alerts.json is lost. The stable key is passed to the hook as well.
        idempotency_key = f"alert:{key}:{at}"
        try:
            if not reserve_external_send(state_dir(cfg) / "sendguard.sqlite3",
                                         idempotency_key):
                log.info("alert hook suppressed duplicate %s", key)
                return True
            run_command(hook, timeout, env=env, extra={
                "MEGACOOK_ALERT_KEY": key,
                "MEGACOOK_ALERT_MESSAGE": message,
                "MEGACOOK_IDEMPOTENCY_KEY": idempotency_key,
            }, hide=secret_names(cfg))
        except Exception as e:
            log.error("alert hook failed (%s)", type(e).__name__)
    return True


def clear_alert(cfg, key) -> None:
    """Mark an incident closed; corrupt state is logged and left untouched."""
    try:
        lock = _lock(cfg)
    except OSError as e:
        log.error("alert clear %s skipped: lock refused (%s)", key, e)
        return
    try:
        try:
            alerts = read_alerts(cfg)
        except AlertStateError as e:
            log.error("alert clear %s skipped: %s; state left untouched for repair",
                      key, e)
            return
        current = alerts.get(key)
        if isinstance(current, dict) and current.get("open"):
            current["open"] = False
            alerts[key] = current
            _write(cfg, alerts)
    finally:
        _unlock(lock)
