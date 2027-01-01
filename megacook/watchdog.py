from __future__ import annotations

import logging
import math
import os
import socket
import threading

log = logging.getLogger("megacook")

# Ping period bounds. The floor stops a tiny configured interval from
# busy-looping the health check (the shipped default is 10s and the
# smallest shipped WatchdogSec is 30s, so 1s is still far more frequent
# than any shipped unit needs). The cap stops a huge interval from
# parking the thread in an effectively unbounded wait. Neither bound
# may push the period past half of systemd's WATCHDOG_USEC deadline:
# when that half-deadline is smaller, it wins (see _effective_period).
MIN_WATCHDOG_PERIOD = 1.0
MAX_WATCHDOG_PERIOD = 3600.0
DEFAULT_WATCHDOG_PERIOD = 10.0
NOTIFY_TIMEOUT_SECONDS = 1.0


def _env_get(env, key):
    try:
        return env.get(key)
    except Exception:
        return None


def notify(message: str, env=None) -> bool:
    """Send one sd_notify datagram; never raise and never hang.

    Returns False (rather than raising) for a missing/malformed
    NOTIFY_SOCKET, an unencodable message, or any socket failure, and
    bounds the socket with a timeout so a stuck receiver cannot wedge
    the watchdog loop.
    """
    env = os.environ if env is None else env
    addr = _env_get(env, "NOTIFY_SOCKET")
    if not isinstance(addr, str) or not addr:
        return False
    if not isinstance(message, str):
        return False
    try:
        payload = message.encode()
    except (UnicodeEncodeError, ValueError):
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    sock = None
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.settimeout(NOTIFY_TIMEOUT_SECONDS)
        sock.connect(addr)
        sock.sendall(payload)
        return True
    except Exception:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def watchdog_seconds(env=None):
    """Half of systemd's WATCHDOG_USEC deadline, in seconds, or None.

    Malformed values (non-numeric, non-positive, wrong type, non-mapping
    env) return None. Absurdly large values are capped at
    MAX_WATCHDOG_PERIOD: pinging more often than half of a huge deadline
    is always safe, and the cap keeps the period finite and bounded.
    """
    env = os.environ if env is None else env
    raw = _env_get(env, "WATCHDOG_USEC")
    if raw is None or isinstance(raw, bool):
        return None
    # Env values are strings; accept plain ints too, but refuse floats
    # and other types rather than silently truncating them.
    if not isinstance(raw, (str, int)):
        return None
    try:
        usec = int(raw)
    except (ValueError, TypeError, OverflowError):
        return None
    if usec <= 0:
        return None
    if usec >= MAX_WATCHDOG_PERIOD * 2_000_000:
        return MAX_WATCHDOG_PERIOD
    return usec / 2_000_000.0


def _effective_period(interval, env):
    """Reconcile the configured interval with systemd's deadline.

    - A valid configured interval wins when it is smaller than half of
      WATCHDOG_USEC, and is clamped to that half-deadline when larger,
      so valid config can never make systemd kill a healthy service.
    - Tiny intervals are floored at MIN_WATCHDOG_PERIOD so the health
      check cannot be busy-looped -- unless half the systemd deadline
      is itself below the floor, in which case meeting the deadline
      wins (systemd would otherwise kill the service).
    - Invalid intervals (bool, non-numeric, non-finite, non-positive,
      overflowing) fail closed to the systemd-derived period, or the
      10s default when systemd set no deadline.
    - The result is always finite and capped at MAX_WATCHDOG_PERIOD.
    """
    systemd_period = watchdog_seconds(env)
    if interval is None:
        period = systemd_period if systemd_period is not None \
            else DEFAULT_WATCHDOG_PERIOD
        return min(period, MAX_WATCHDOG_PERIOD)
    valid = not isinstance(interval, bool) \
        and isinstance(interval, (int, float))
    value = None
    if valid:
        try:
            value = float(interval)
        except (OverflowError, ValueError, TypeError):
            valid = False
        else:
            valid = math.isfinite(value) and value > 0
    if not valid:
        log.warning("watchdog: invalid interval (type %s); "
                    "using safe period", type(interval).__name__)
        period = systemd_period if systemd_period is not None \
            else DEFAULT_WATCHDOG_PERIOD
        return min(period, MAX_WATCHDOG_PERIOD)
    period = max(value, MIN_WATCHDOG_PERIOD)
    if systemd_period is not None:
        period = min(period, systemd_period)
    return min(period, MAX_WATCHDOG_PERIOD)


def start_watchdog(check, interval=None, env=None, stop=None):
    """Ping systemd only while the local health check succeeds.

    READY=1 is health-gated: callers start the watchdog before
    serve()/run(), so announcing readiness before the first successful
    check would tell systemd a possibly-never-healthy service is ready
    (and did so even when ``stop`` was already set). READY=1 is sent
    once, on the first healthy cycle; a failed READY datagram is
    retried on the next healthy cycle, and WATCHDOG=1 never precedes
    a successful READY=1. Without a notify socket notify() returns
    False, so readiness is simply re-attempted each healthy cycle and
    nothing is ever sent -- the same observable behaviour as before.
    """
    env = os.environ if env is None else env
    stop = stop or threading.Event()
    period = _effective_period(interval, env)

    def loop():
        ready_sent = False
        while not stop.is_set():
            try:
                healthy = bool(check())
            except Exception:
                healthy = False
            if healthy:
                if not ready_sent:
                    ready_sent = bool(notify("READY=1", env=env))
                if ready_sent:
                    notify("WATCHDOG=1", env=env)
            else:
                log.warning("watchdog health check failed; withholding WATCHDOG=1")
            stop.wait(period)

    thread = threading.Thread(target=loop, name="megacook-watchdog", daemon=True)
    thread.start()
    return stop, thread
