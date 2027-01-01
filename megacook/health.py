from __future__ import annotations

import http.client
import json
import math
import time
import urllib.error
import urllib.request

from .store import MARKER, Store

# The healthy payload is a tiny {"status": "ok", "free_only": true} object.
# Anything larger is a buggy or squatting process on the router port, not a
# health answer, so the probe never buffers more than this.
MAX_HEALTH_BYTES = 64 * 1024
# A liveness probe that waits longer than this is not a liveness probe; the
# watchdog/heartbeat callers poll on much shorter cycles. Config validation
# only requires a positive number, so re-check here for direct callers too
# (same reasoning as check_autoscaler's timestamp re-validation).
MAX_ROUTER_TIMEOUT_SECONDS = 60.0
# The autoscaler state is a tiny {"timestamp": ...} object written every
# poll cycle; anything larger is corrupt/planted state, not a heartbeat,
# so it is never parsed in full on every watchdog poll.
MAX_AUTOSCALER_STATE_BYTES = 64 * 1024
# A staleness threshold beyond this can only pin a hung autoscaler
# "healthy" for practical purposes (shipped default is 180s); config
# validation sets no upper bound, so re-check here like the router timeout.
MAX_AUTOSCALER_STALE_SECONDS = 7 * 24 * 3600.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: the probe must stay on 127.0.0.1:<port>/health.

    Returning None makes urllib raise HTTPError for the 30x instead of
    following it, so a process squatting the router port cannot bounce the
    probe off loopback.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _down(error):
    return {"ok": False, "status": "down", "error": error}


def _strict_loads(raw):
    """json.loads that fails closed: duplicate keys and the non-standard
    NaN/Infinity constants are rejected instead of last-wins/round-tripped,
    so a planted payload cannot smuggle a second, healthier value past
    the first.  Raises ValueError/RecursionError/TypeError on bad input;
    callers turn those into a not-ok verdict."""
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key: {key!r}")
            obj[key] = value
        return obj

    def no_constants(name):
        raise ValueError(f"non-standard JSON constant: {name}")

    return json.loads(raw, object_pairs_hook=no_duplicates,
                      parse_constant=no_constants)


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # int too large to convert to float
        return False


def check_router(cfg, timeout=None):
    """Probe the router's /health on loopback; report down, never raise.

    Invalid timeout/port/config shapes are reported down before any socket
    work, the response body is read with a hard cap, and redirects are
    refused, so a bad config or a squatting process cannot crash or OOM
    the watchdog/heartbeat callers that rely on this verdict.
    """
    if not isinstance(cfg, dict):
        return _down("invalid config")
    health = cfg.get("health", {})
    if not isinstance(health, dict):
        return _down("invalid config")
    if timeout is None:
        timeout = health.get("router_timeout_seconds", 2)
    if not _is_number(timeout) or timeout <= 0 \
            or timeout > MAX_ROUTER_TIMEOUT_SECONDS:
        return _down("invalid timeout")
    server = cfg.get("server")
    port = server.get("port") if isinstance(server, dict) else None
    if isinstance(port, bool) or not isinstance(port, int) \
            or not 1 <= port <= 65535:
        return _down("invalid port")
    url = f"http://127.0.0.1:{port}/health"
    try:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect())
        with opener.open(url, timeout=timeout) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status is not None and status != 200:
                return _down("unexpected health payload")
            body = resp.read(MAX_HEALTH_BYTES + 1)
        if not isinstance(body, (bytes, str)):
            return _down("unexpected health payload")
        if len(body) > MAX_HEALTH_BYTES:
            return _down("health payload too large")
        data = _strict_loads(body)
        if isinstance(data, dict) and data.get("status") == "ok" and data.get("free_only") is True:
            return {"ok": True, "status": "ok"}
        return _down("unexpected health payload")
    except (OSError, ValueError, OverflowError, RecursionError,
            urllib.error.URLError, http.client.HTTPException) as e:
        return _down(type(e).__name__)


def check_autoscaler(cfg, store, now=None):
    """Autoscaler heartbeat verdict; report invalid/missing, never raise.

    This runs inside the watchdog health callable: any exception here
    kills the ping loop instead of withholding the ping, so malformed
    config, a raising/corrupt store, and deep, duplicate-key or
    oversized state all fail closed as not-ok.
    """
    def invalid():
        return {"ok": False, "status": "invalid"}
    if not isinstance(cfg, dict):
        return invalid()
    health = cfg.get("health", {})
    if not isinstance(health, dict):
        return invalid()
    stale = health.get("autoscaler_stale_seconds", 180)
    if now is None:
        now = time.time()
    if not _is_number(now) or not _is_number(stale) \
            or not 0 <= stale <= MAX_AUTOSCALER_STALE_SECONDS:
        return invalid()
    try:
        raw = store.get_state("autoscaler")
    except Exception:
        return invalid()
    if raw is None:
        return {"ok": False, "status": "missing"}
    if not isinstance(raw, (str, bytes)) \
            or len(raw) > MAX_AUTOSCALER_STATE_BYTES:
        return invalid()
    if not raw:
        return {"ok": False, "status": "missing"}
    try:
        data = _strict_loads(raw)
        if not isinstance(data, dict):
            return invalid()
        stamp = data["timestamp"]
        if not _is_number(stamp):
            return invalid()
        ts = float(stamp)
    except (TypeError, ValueError, KeyError, OverflowError,
            RecursionError):
        return invalid()
    # Fail closed on an untrustworthy clock reading: a future timestamp
    # (corrupt state, clock stepped backwards) would make the staleness
    # comparison False forever, so the watchdog would keep pinging for a
    # hung autoscaler.  (Non-finite values are rejected above.)
    now = float(now)
    stale = float(stale)
    if ts > now:
        return invalid()
    if now - ts > stale:
        return {"ok": False, "status": "stale", "age_seconds": now - ts}
    return {"ok": True, "status": "ok", "age_seconds": now - ts}


def check_quota(cfg, store=None):
    """Quota store verdict; report not-ok, never raise.

    Store construction validates the config and raises ConfigError (a
    ValueError) on malformed shapes, and a corrupt store can surface
    errors beyond OSError; all of them mean the quota
    state is unverifiable, which must read as not-ok, not crash the
    combined health report.
    """
    try:
        if store is None:
            store = Store(cfg)
        if not store.path.exists() or store.path.stat().st_size <= 0:
            return {"ok": False, "status": "missing"}
        marker = store.path.parent / MARKER
        if not marker.exists():
            return {"ok": False, "status": "unmarked"}
        store.get_state("autoscaler")
        return {"ok": True, "status": "ok"}
    except Exception as e:
        return {"ok": False, "status": "error", "error": type(e).__name__}


def local_health(cfg, store=None, now=None):
    """Combined quota/router/autoscaler report.

    With ``store=None`` the autoscaler state cannot be read, so that part
    reports ``unavailable`` and the overall verdict is not ok: an
    unverifiable autoscaler must not read as healthy.
    """
    quota = check_quota(cfg, store)
    router = check_router(cfg)
    autoscaler = check_autoscaler(cfg, store, now=now) if store is not None and quota["ok"] else {
        "ok": False, "status": "unavailable"}
    report = {
        "quota": quota,
        "router": router,
        "autoscaler": autoscaler,
    }
    report["ok"] = all(part["ok"] for part in report.values())
    return report
