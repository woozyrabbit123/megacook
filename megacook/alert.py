from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
import time
from pathlib import Path

from .config import state_dir
from .hooks import run_command, secret_names
from .sendguard import reserve_external_send

log = logging.getLogger("megacook")


def _path(cfg) -> Path:
    directory = state_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)
    return directory / "alerts.json"


def _lock(cfg):
    path = _path(cfg).with_suffix(".lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def _unlock(fd) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def read_alerts(cfg) -> dict:
    path = _path(cfg)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(cfg, data) -> None:
    path = _path(cfg)
    fd, tmp_name = tempfile.mkstemp(prefix=".alerts.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def raise_alert(cfg, key, message, env=None, clock=time.time) -> bool:
    """Raise one alert per open incident. Returns True when this call is the first."""
    lock = _lock(cfg)
    try:
        alerts = read_alerts(cfg)
        current = alerts.get(key)
        if isinstance(current, dict) and current.get("open"):
            log.info("alert suppressed duplicate %s", key)
            return False
        at = clock()
        alerts[key] = {"open": True, "at": at, "message": message}
        _write(cfg, alerts)
    finally:
        _unlock(lock)
    log.error("ALERT %s %s", key, message)
    hook = (cfg.get("alert") or {}).get("hook", "")
    if hook:
        timeout = (cfg.get("alert") or {}).get("timeout_seconds", 15)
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
    lock = _lock(cfg)
    try:
        alerts = read_alerts(cfg)
        current = alerts.get(key)
        if isinstance(current, dict) and current.get("open"):
            current["open"] = False
            alerts[key] = current
            _write(cfg, alerts)
    finally:
        _unlock(lock)
