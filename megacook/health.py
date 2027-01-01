from __future__ import annotations

import argparse
import http.client
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from .config import ConfigError, load, state_dir
from .store import MARKER, QuotaStateError, Store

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


def _probe(check):
    """Run one component check; a raising check reports error, never crashes.

    The individual checks already report their expected failures, but a
    corrupt quota database or an unexpected config shape can still raise
    (e.g. ConfigError from Store construction).  A health verdict that
    tracebacks is useless to the watchdog/script asking for it, so any
    escape becomes an error verdict carrying only the exception type name.
    """
    try:
        result = check()
    except Exception as e:  # noqa: BLE001 - verdict, not traceback, is the point
        return {"ok": False, "status": "error", "error": type(e).__name__}
    if not isinstance(result, dict) or "ok" not in result:
        return {"ok": False, "status": "error", "error": "invalid health result"}
    return result


def _components(cfg, store, now, timeout, quota=None):
    if quota is None:
        quota = _probe(lambda: check_quota(cfg, store))
    # Keep the historical one-argument call when no timeout was requested.
    if timeout is None:
        router = _probe(lambda: check_router(cfg))
    else:
        router = _probe(lambda: check_router(cfg, timeout=timeout))
    if store is not None and quota.get("ok"):
        autoscaler = _probe(lambda: check_autoscaler(cfg, store, now=now))
    else:
        autoscaler = {"ok": False, "status": "unavailable"}
    return {"router": router, "autoscaler": autoscaler, "quota": quota}


def local_health(cfg, store=None, now=None, timeout=None):
    """Combined quota/router/autoscaler report.

    With ``store=None`` the autoscaler state cannot be read, so that part
    reports ``unavailable`` and the overall verdict is not ok: an
    unverifiable autoscaler must not read as healthy.
    """
    components = _components(cfg, store, now, timeout)
    report = {
        "quota": components["quota"],
        "router": components["router"],
        "autoscaler": components["autoscaler"],
    }
    report["ok"] = all(part["ok"] for part in report.values())
    return report


# --- Shareable health report -------------------------------------------------
#
# ``local_health`` answers ok/not-ok for in-process callers.  The report is
# the operator-facing version: an overall ok/degraded/down verdict with a
# matching exit code, safe to paste into a bug report (fixed status/error
# vocabulary only -- no config values, paths, keys or exception messages)
# and safe to gate a shell script on:
#
#   ok        every component healthy                 exit 0
#   degraded  router serving, autoscaler/quota not    exit 1
#   down      router not answering                    exit 2
#
# The router is the service everything else exists for, so its failure is
# "down" even if the quota database and autoscaler look fine.

VERDICT_EXIT_CODES = {"ok": 0, "degraded": 1, "down": 2}

_KNOWN_STATUSES = frozenset({
    "ok", "down", "missing", "stale", "invalid", "unavailable", "unmarked",
    "error",
})
_KNOWN_ERRORS = frozenset({
    "invalid config", "invalid timeout", "invalid port",
    "unexpected health payload", "health payload too large",
    "invalid health result",
})
_EXCEPTION_NAME = re.compile(r"[A-Z][A-Za-z0-9]*(?:Error|Exception)\Z")


def verdict_for(components):
    """Overall ok/degraded/down verdict for router/autoscaler/quota parts.

    Missing components fail closed: an empty/partial mapping is never ok.
    """
    parts = {name: components.get(name) or {}
             for name in ("router", "autoscaler", "quota")}
    if all(part.get("ok") for part in parts.values()):
        return "ok"
    if not parts["router"].get("ok"):
        return "down"
    return "degraded"


def _safe_component(part):
    """Whitelist one component for sharing: ok/status/error/age only."""
    ok = part.get("ok") is True
    status = part.get("status")
    if status not in _KNOWN_STATUSES:
        status = "ok" if ok else "error"
    safe = {"ok": ok, "status": status}
    error = part.get("error")
    if isinstance(error, str) and (error in _KNOWN_ERRORS
                                   or _EXCEPTION_NAME.match(error)):
        safe["error"] = error
    age = part.get("age_seconds")
    if isinstance(age, (int, float)) and not isinstance(age, bool) \
            and math.isfinite(age) and age >= 0:
        safe["age_seconds"] = round(float(age), 3)
    return safe


def _quota_without_creating_state(cfg):
    """Resolve (store, quota) for a report without initialising quota state.

    ``check_quota(cfg, store=None)`` constructs a Store, which creates the
    state directory/database/marker -- a read-only report must not conjure
    a healthy-looking quota database on a machine that never ran megacook.
    Only an already-initialised database (present and marked) is opened;
    anything else reports missing/unmarked with no store to read the
    autoscaler from.  Returns ``(store, None)`` when the store was opened
    and quota still needs checking, else ``(None, quota_verdict)``.
    """
    try:
        directory = state_dir(cfg)
    except (ConfigError, ValueError, TypeError) as e:
        return None, {"ok": False, "status": "error", "error": type(e).__name__}
    try:
        db = directory / "megacook.sqlite3"
        present = db.is_file() and db.stat().st_size > 0
        marked = (directory / MARKER).exists()
    except OSError as e:
        return None, {"ok": False, "status": "error", "error": type(e).__name__}
    if not present:
        return None, {"ok": False, "status": "missing"}
    if not marked:
        return None, {"ok": False, "status": "unmarked"}
    try:
        return Store(cfg), None
    except (OSError, QuotaStateError, ConfigError, ValueError) as e:
        return None, {"ok": False, "status": "error", "error": type(e).__name__}


def _generated_at(stamp):
    try:
        return datetime.fromtimestamp(stamp, timezone.utc) \
            .isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        return None


def _build_report(components, stamp):
    safe = {name: _safe_component(part) for name, part in components.items()}
    verdict = verdict_for(safe)
    return {
        "verdict": verdict,
        "ok": verdict == "ok",
        "exit_code": VERDICT_EXIT_CODES[verdict],
        "generated_at": _generated_at(stamp),
        "components": safe,
    }


def health_report(cfg, store=None, now=None, timeout=None):
    """Shareable router/autoscaler/quota report with verdict and exit code.

    Never raises for a down router, broken quota state or invalid config:
    those are verdicts.  ``timeout`` bounds the router probe (see
    ``check_router``; values outside (0, MAX_ROUTER_TIMEOUT_SECONDS] report
    the router down rather than being honoured).  With ``store=None`` the
    quota state is only read if it already exists -- reporting never
    initialises it.
    """
    stamp = now if isinstance(now, (int, float)) and not isinstance(now, bool) \
        and math.isfinite(now) else time.time()
    quota = None
    if store is None:
        store, quota = _quota_without_creating_state(cfg)
    components = _components(cfg, store, stamp if now is None else now,
                             timeout, quota=quota)
    return _build_report(components, stamp)


_GENERATED_AT = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\Z")


def format_report(report):
    """Plain-text rendering of ``health_report`` for terminals/bug reports.

    Re-whitelists every field it prints, so even a hand-built/hostile
    report mapping cannot smuggle arbitrary text into the shareable output.
    """
    verdict = report.get("verdict")
    if verdict not in VERDICT_EXIT_CODES:
        verdict = "down"
    lines = [f"megacook health: {verdict.upper()}"]
    components = report.get("components") or {}
    for name in ("router", "autoscaler", "quota"):
        part = _safe_component(components.get(name) or {})
        line = f"{name}: {part['status']}"
        if "age_seconds" in part:
            line += f" (age {part['age_seconds']:.0f}s)"
        elif part.get("error"):
            line += f" ({part['error']})"
        lines.append(line)
    generated_at = report.get("generated_at")
    if isinstance(generated_at, str) and _GENERATED_AT.match(generated_at):
        lines.append(f"generated_at: {generated_at}")
    return "\n".join(lines)


def _bounded_timeout(value):
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid timeout value: {value!r}") from None
    if not math.isfinite(seconds) or seconds <= 0 \
            or seconds > MAX_ROUTER_TIMEOUT_SECONDS:
        raise argparse.ArgumentTypeError(
            f"timeout must be greater than 0 and at most "
            f"{MAX_ROUTER_TIMEOUT_SECONDS:g} seconds, got {value!r}")
    return seconds


def main(argv=None):
    """``python3 -m megacook.health report [--json] [--config PATH]``.

    Always emits a report: an unreadable/invalid config is a "down"
    verdict (exit 2) carrying only the exception type name, never the
    config path or contents.  Exit code is the verdict's: ok 0,
    degraded 1, down 2.
    """
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.health",
        description="Shareable local health report (router, autoscaler, quota)",
        allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    report_cmd = sub.add_parser(
        "report", help="print the health verdict and exit with its code "
                       "(ok 0, degraded 1, down 2)")
    report_cmd.add_argument("--json", action="store_true",
                            help="print the report as JSON")
    report_cmd.add_argument("--config",
                            help="configuration file (default: XDG discovery, "
                                 "then packaged config)")
    report_cmd.add_argument("--timeout", type=_bounded_timeout,
                            help="router probe timeout seconds "
                                 f"(max {MAX_ROUTER_TIMEOUT_SECONDS:g})")
    args = parser.parse_args(argv)
    try:
        cfg = load(args.config)
    except Exception as e:  # noqa: BLE001 - broken config is a down verdict
        report = _build_report({
            "router": {"ok": False, "status": "down", "error": type(e).__name__},
            "autoscaler": {"ok": False, "status": "unavailable"},
            "quota": {"ok": False, "status": "error", "error": type(e).__name__},
        }, time.time())
    else:
        report = health_report(cfg, timeout=args.timeout)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_report(report))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
