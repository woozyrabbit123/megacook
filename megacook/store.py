from __future__ import annotations

import hashlib
import hmac
import math
import json
import logging
import os
import sqlite3
import stat
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import state_dir

log = logging.getLogger("megacook")

MARKER = "quota.initialized"


class QuotaStateError(RuntimeError):
    """The persisted quota database is missing, empty or unreadable after it was initialised."""


def _lstat_private(path, label):
    """lstat `path`, refusing a planted link/non-regular file; None if absent.

    A dangling symlink must not read as "absent": following it would create
    a fresh quota database (or marker) at the target and silently split or
    reset the counters, and chmodding through it would damage a foreign
    file. Mirrors private_fs.open_private_lock's fail-closed check.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise QuotaStateError(f"{label} {path} cannot be inspected: {e}") from e
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise QuotaStateError(
            f"{label} {path} is not a private regular file "
            "(planted symlink, hardlink or non-regular file?); refusing to "
            "follow it and risk resetting quota counters or writing through "
            "the link. Remove the planted entry, or restore from backup")
    return info


def _open_private(path, label, *, create=False, write_only=False):
    """Open `path` without following links; return a validated fd.

    O_NOFOLLOW refuses symlinks (incl. dangling), O_NONBLOCK keeps a
    planted FIFO from blocking the open, and the fstat regular-file /
    single-link check runs before any chmod or write, so a hardlink or
    FIFO is refused untouched.
    """
    flags = (os.O_WRONLY if write_only else os.O_RDWR) \
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as e:
        raise QuotaStateError(
            f"{label} {path} is not a private regular file "
            f"({e.strerror or e}); refusing to follow it and risk resetting "
            "quota counters or writing through a planted link. Remove the "
            "planted entry, or restore from backup") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise QuotaStateError(
                f"{label} {path} is not a private regular file "
                "(planted hardlink or non-regular file?); refusing to "
                "write through it. Remove the planted entry, or restore "
                "from backup")
    except BaseException:
        os.close(fd)
        raise
    return fd


def day_window(now: float, tz: str = "UTC", reset: str = "00:00") -> tuple[float, float]:
    zone = ZoneInfo(tz)
    today = datetime.fromtimestamp(now, zone).date()
    hh, mm = map(int, reset.split(":"))

    def boundary(d):
        return datetime(d.year, d.month, d.day, hh, mm, tzinfo=zone).timestamp()

    if now < boundary(today):
        today -= timedelta(days=1)
    return boundary(today), boundary(today + timedelta(days=1))


def month_window(now: float, tz: str = "UTC") -> tuple[float, float]:
    zone = ZoneInfo(tz)
    current = datetime.fromtimestamp(now, zone)
    start = datetime(current.year, current.month, 1, tzinfo=zone)
    if current.month == 12:
        end = datetime(current.year + 1, 1, 1, tzinfo=zone)
    else:
        end = datetime(current.year, current.month + 1, 1, tzinfo=zone)
    return start.timestamp(), end.timestamp()


# Cap on an honoured upstream Retry-After: one hour. Values longer than
# this are treated as malformed (buggy or hostile upstream) and clamped to
# the cap rather than persisted as a multi-day cooldown that parks a lane.
MAX_RETRY_AFTER_SECONDS = 3600.0


def parse_retry_after(value, now: float) -> float:
    """Seconds to wait per an upstream Retry-After, or 0.0 if unusable.

    NaN/inf already returned 0.0 so the capped computed backoff applies.
    Finite values up to one hour are honoured exactly; anything longer is
    clamped to one hour so a hostile header cannot park a free lane for
    days or weeks. Past HTTP-dates and unparseable values return 0.0 and
    fall back to the computed backoff.
    """
    if value is None:
        return 0.0
    value = str(value).strip()
    try:
        n = float(value)
        if math.isfinite(n):
            return min(max(0.0, n), MAX_RETRY_AFTER_SECONDS)
        return 0.0
    except ValueError:
        pass
    try:
        d = parsedate_to_datetime(value)
        if d.tzinfo is None:
            d = d.replace(tzinfo=ZoneInfo("UTC"))
        seconds = d.timestamp() - now
        if seconds <= 0:
            return 0.0
        return min(seconds, MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def model_key(provider: str, mid: str) -> str:
    return f"{provider}/{mid}"


PRIORITIES = ("interactive", "normal", "background")

# Providers whose rate-limit headers describe one pool shared by all their
# free models (config.toml documents this for OpenRouter), so the persisted
# header view is scoped to the provider, not the model.
SHARED_RATE_LIMIT_PROVIDERS = frozenset({"openrouter"})


def _fraction(value, default=0.0):
    """A config fraction, defensively: bool/non-finite/out-of-range -> default/clamp.

    validate() rejects these in config files; this guards Store use with an
    unvalidated cfg so reserve arithmetic can never see NaN/inf.
    """
    if isinstance(value, bool) or value is None:
        return default
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(f):
        return default
    return min(max(f, 0.0), 1.0)


# Bounds for usage accounting (issue #375). A single reported token field is
# clamped to a generous per-request cap, and cumulative counters are clamped
# well below SQLite's int64 range, so poisoned/huge values can never overflow
# a bind and silently drop the whole counter or ledger update.
MAX_USAGE_TOKENS = 10 ** 12
MAX_COUNTER = 4_000_000_000_000_000_000
# A single attempt cannot legitimately take a week; anything beyond that is
# poison that would otherwise persist into latency totals and ranking scores.
MAX_LATENCY_SECONDS = 7 * 86400.0

USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens",
                "reasoning_tokens", "cached_tokens")


def _quota_value(value, field, key):
    """A persisted bucket value or bucket limit, strictly.

    SQLite type affinity lets TEXT live in REAL columns, and a negative
    ``daily_used`` would widen ``daily_remaining`` past the daily cap, so
    anything that is not a finite, non-negative number is corrupt quota
    state: fail closed with QuotaStateError rather than widen, reset or
    silently repair the counters.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuotaStateError(
            f"quota bucket {key!r} has non-numeric {field} {value!r}; "
            "refusing to trust corrupt quota counters")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or number < 0:
        raise QuotaStateError(
            f"quota bucket {key!r} has invalid {field} {value!r}; "
            "refusing to trust corrupt quota counters")
    return number


def _cost_value(value):
    """A bucket cost (e.g. neurons) as a float, or None if it is invalid.

    Negative costs would refund quota on every consume and NaN slips every
    comparison, so callers fail closed (unavailable) on None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _usage_count(value):
    """One reported token count: int in [0, MAX_USAGE_TOKENS], else None.

    None means "not reported / not trustworthy" and is stored as NULL, the
    same unknown the summary already counts as no_usage, rather than a
    fabricated zero. Oversized counts clamp to the cap so the row and the
    counters still record.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        value = int(value)
    if value < 0:
        return None
    return min(value, MAX_USAGE_TOKENS)


def _sanitised_usage(usage):
    """The usage dict with every token field passed through _usage_count.

    A non-dict usage block is no usage at all (None), never a crash or a
    silently dropped counter update.
    """
    if not isinstance(usage, dict):
        return None
    return {field: _usage_count(usage.get(field)) for field in USAGE_FIELDS}


def _latency_value(value):
    """A recorded latency: finite seconds in [0, MAX_LATENCY_SECONDS].

    Non-numeric/non-finite/negative latencies become 0 (the ledger already
    treated unparseable latency that way) so they cannot persist into
    events, latency totals or ranking scores.
    """
    number = _cost_value(value)
    if number is None:
        return 0.0
    return min(number, MAX_LATENCY_SECONDS)


def _counter_value(value):
    """A persisted cumulative counter clamped to [0, MAX_COUNTER]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float):
        if math.isnan(value) or value == -math.inf:
            return 0
        if value == math.inf:
            return MAX_COUNTER
        value = int(value)
    return min(max(value, 0), MAX_COUNTER)


def _protected(bucket, priority):
    """Daily units of `bucket` that `priority` may not consume (the reserve)."""
    if priority == "interactive":
        return 0
    if priority == "normal":
        return bucket["reserve_interactive"]
    return bucket["reserve_interactive"] + bucket["reserve_normal"]


LEDGER_DEFAULTS = {
    "requests": 0, "successes": 0, "failures": 0, "rate_limits": 0,
    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    "latency_total": 0.0, "latency_samples": 0,
    "last_request": None, "last_success": None, "last_failure": None, "last_rate_limit": None,
    "day_start": 0.0, "day_requests": 0, "day_successes": 0, "day_failures": 0,
    "day_rate_limits": 0, "day_total_tokens": 0,
    "recent_updated": 0.0, "recent_attempts": 0.0, "recent_successes": 0.0,
    "recent_rate_limits": 0.0, "recent_latency_sum": 0.0, "rl_streak": 0,
}

LEDGER_COLUMNS = ("provider",) + tuple(LEDGER_DEFAULTS)

# Worker-node registry bounds (issue #374). Registration is authenticated by a
# shared join token every worker holds, so row count and per-row payload must
# be bounded in the store itself, not only at the HTTP edge; reads must also
# fail closed on planted/corrupt rows instead of echoing them or 500ing.
MAX_NODES = 128               # registered rows; fleet is a handful of machines
MAX_LISTED_NODES = 512        # planted-DB defence for list/status reads
NODE_PRUNE_AFTER_SECONDS = 3600.0   # unseen this long: prunable to make room
NODE_CLOCK_SKEW_SECONDS = 300.0     # last_seen further ahead = corrupt, stale
MAX_NODE_CAPABILITY_ENTRIES = 32    # top-level and per nested object
MAX_NODE_CAPABILITIES_BYTES = 8192  # serialized, per node
MAX_STALE_AFTER_SECONDS = 86400.0


class NodeLimitError(RuntimeError):
    """The node registry is full of recently-seen nodes."""


def _clean_node_text(value, limit):
    """Bounded printable text or None: no control chars, no surrogates."""
    if not isinstance(value, str) or len(value) > limit:
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F or 0xD800 <= ord(c) <= 0xDFFF
           for c in value):
        return None
    return value


def _node_capability_scalar(value):
    """JSON-safe capability scalar, or None to drop (existing drop policy)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _clean_node_text(value, 256)
    if isinstance(value, int):
        return value if -(2 ** 63) <= value < 2 ** 63 else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def clean_node_capabilities(caps):
    """Bounded, JSON-safe capabilities dict; unsafe entries are dropped.

    One implementation for the HTTP edge, direct store writes and planted-row
    reads, so a value refused on the way in cannot reappear on the way out.
    """
    if not isinstance(caps, dict):
        return {}
    clean = {}
    for key, value in caps.items():
        if len(clean) >= MAX_NODE_CAPABILITY_ENTRIES:
            break
        if _clean_node_text(key, 64) is None or not key:
            continue
        safe = _node_capability_scalar(value)
        if safe is not None:
            clean[key] = safe
        elif isinstance(value, dict):
            inner = {}
            for ikey, ivalue in value.items():
                if len(inner) >= MAX_NODE_CAPABILITY_ENTRIES:
                    break
                if _clean_node_text(ikey, 64) is None or not ikey:
                    continue
                isafe = _node_capability_scalar(ivalue)
                if isafe is not None:
                    inner[ikey] = isafe
            if inner:
                clean[key] = inner
    while clean and len(json.dumps(
            clean, ensure_ascii=False, allow_nan=False).encode("utf-8")) \
            > MAX_NODE_CAPABILITIES_BYTES:
        clean.popitem()
    return clean


# -- worker-node capacity accounting -----------------------------------------
# A connected node's advertised cpu/ram is counted as cluster worker
# capacity (autoscaler decision + doctor unlocks).  There is still no
# remote dispatch, so this never raises the *local* worker target; it is
# the counted headroom a future dispatcher may use.  Malformed advertised
# capacity fails closed: that node contributes zero workers.
NODE_MAX_WORKERS = 32          # same ceiling as config autoscaler.max_workers
_NODE_MAX_CPU = 4096           # beyond this the probe is lying, not sizing
_NODE_MAX_RAM_MB = 16 * 1024 * 1024  # 16 TiB
_NODE_CLOCK_SKEW_SECONDS = 5.0


def _node_figure(value, maximum):
    """An advertised capacity figure as int, or None if untrustworthy.

    Bool, strings, non-finite, fractional, negative and absurd figures are
    not measurements.  Integral floats (JSON numbers) keep working.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        return None
    value = int(value)
    return value if 0 <= value <= maximum else None


def node_worker_capacity(capabilities, worker_mb=512, reserve_mb=2048):
    """Workers one node advertises it can host: ``(workers, reason)``.

    ``reason`` is None for a trustworthy advertisement, else why the node
    counts as zero (fail closed).  Sizing mirrors resources.plan: one
    worker per two logical CPUs and one ``worker_mb`` of RAM each after
    ``reserve_mb``, capped at NODE_MAX_WORKERS.  An explicit
    ``workers``/``max_workers`` advertisement is honoured but never above
    what the advertised cpu/ram support when those are also present.
    """
    if not isinstance(capabilities, dict):
        return 0, "capabilities is not an object"
    # Same bounded cleaner as registration/planted-row reads: an oversized
    # or unsafe advertisement cannot reappear here in a stronger form.
    capabilities = clean_node_capabilities(capabilities)
    worker = _node_figure(worker_mb, _NODE_MAX_RAM_MB)
    reserve = _node_figure(reserve_mb, _NODE_MAX_RAM_MB)
    if not worker or reserve is None:
        return 0, "invalid worker sizing"
    caps = []
    for key in ("workers", "max_workers"):
        if key in capabilities:
            explicit = _node_figure(capabilities[key], 1 << 20)
            if explicit is None:
                return 0, f"malformed {key}"
            caps.append(explicit)
            break
    cpu_raw = next((capabilities[k] for k in ("cpu_logical", "cpu", "cpu_physical")
                    if k in capabilities), None)
    if cpu_raw is not None or "ram_mb" in capabilities:
        cpu = _node_figure(cpu_raw, _NODE_MAX_CPU)
        ram = _node_figure(capabilities.get("ram_mb"), _NODE_MAX_RAM_MB)
        if not cpu:
            return 0, "malformed cpu capacity"
        if not ram:
            return 0, "malformed ram_mb capacity"
        caps.append(max(1, cpu // 2))
        caps.append(max(0, (ram - reserve) // worker))
    if not caps:
        return 0, "no advertised capacity"
    return min(*caps, NODE_MAX_WORKERS), None


def summarize_node_capacity(nodes, now, stale_after=90, worker_mb=512,
                            reserve_mb=2048):
    """Count connected nodes' advertised worker capacity, fail closed.

    ``nodes`` are list_nodes-shaped dicts.  Staleness is recomputed from
    ``last_seen`` against ``now`` (never trusted from the row): stale,
    future-dated and garbage timestamps are excluded, as is any node with
    malformed advertised capacity.  An invalid stale window counts
    nothing rather than everything.
    """
    window = stale_after
    if (isinstance(window, bool) or not isinstance(window, (int, float))
            or not math.isfinite(window) or window < 0
            or isinstance(now, bool) or not isinstance(now, (int, float))
            or not math.isfinite(now)):
        window = None
    elif window > MAX_STALE_AFTER_SECONDS:
        # Same clamp as list_nodes: a huge configured window must not make
        # ancient nodes read as connected forever.
        window = MAX_STALE_AFTER_SECONDS
    out = {"connected_nodes": 0, "stale_nodes": 0, "malformed_nodes": 0,
           "node_workers": 0, "stale_after_seconds": stale_after, "nodes": []}
    if not isinstance(nodes, (list, tuple)):
        if nodes is not None:
            out["malformed_nodes"] += 1
        nodes = []
    for node in nodes[:MAX_LISTED_NODES]:
        if not isinstance(node, dict):
            out["malformed_nodes"] += 1
            continue
        last_seen = node.get("last_seen")
        age = None
        if (isinstance(last_seen, (int, float)) and not isinstance(last_seen, bool)
                and math.isfinite(last_seen)):
            age = float(now) - float(last_seen)
        stale = (window is None or age is None or age > window
                 or age < -_NODE_CLOCK_SKEW_SECONDS)
        entry = {"node_id": _clean_node_text(node.get("node_id"), 128) or "",
                 "name": _clean_node_text(node.get("name"), 64) or "",
                 "workers": 0, "stale": stale,
                 "age_seconds": round(max(0.0, age), 3) if age is not None else None,
                 "malformed": False, "reason": None}
        if stale:
            out["stale_nodes"] += 1
            if (age is None or last_seen < 0
                    or age < -_NODE_CLOCK_SKEW_SECONDS):
                entry["malformed"] = True
                entry["reason"] = "malformed last_seen"
                out["malformed_nodes"] += 1
        else:
            out["connected_nodes"] += 1
            workers, reason = node_worker_capacity(
                node.get("capabilities"), worker_mb=worker_mb, reserve_mb=reserve_mb)
            entry["workers"] = workers
            if reason is not None:
                entry["malformed"] = True
                entry["reason"] = reason
                out["malformed_nodes"] += 1
            out["node_workers"] += workers
        out["nodes"].append(entry)
    return out


class Store:
    def __init__(self, cfg, clock=time.time):
        self.cfg = cfg
        self.clock = clock
        directory = state_dir(cfg)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(directory, 0o700)  # tighten a pre-existing state directory too
        self.path = directory / "megacook.sqlite3"
        marker = directory / MARKER
        # A missing or zero-length database after initialisation means the quota
        # counters were lost. Recreating it would silently reset today's usage,
        # so refuse instead. SQLite itself treats a zero-length file as new.
        # Refuse planted links/non-regular files at either path before
        # anything is created, chmodded or written through them. The
        # configured state directory itself may legitimately be a symlink
        # and stays allowed; only the entries inside it are pinned.
        initialised = _lstat_private(marker, "quota marker") is not None
        db_info = _lstat_private(self.path, "quota database")
        present = db_info is not None and db_info.st_size > 0
        if initialised and not present:
            raise QuotaStateError(
                f"quota database {self.path} is missing or empty but {marker} exists; "
                "refusing to reset quota counters. Restore the database from backup, or "
                f"delete {marker} only if you intentionally want to start new counters")
        if not initialised and present:
            # Upgrade from a version without the marker: adopt the existing database.
            self._write_marker(marker)
            initialised = True
        fd = _open_private(self.path, "quota database", create=True)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        with self.tx() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS buckets (
                key TEXT PRIMARY KEY, tokens REAL NOT NULL, updated REAL NOT NULL,
                day_start REAL NOT NULL, daily_used REAL NOT NULL)""")
            db.execute("CREATE TABLE IF NOT EXISTS minute_events (bucket TEXT NOT NULL, ts REAL NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS minute_idx ON minute_events(bucket, ts)")
            db.execute("""CREATE TABLE IF NOT EXISTS cooldowns (
                provider TEXT PRIMARY KEY, until REAL NOT NULL, failures INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL,
                ts REAL NOT NULL, success INTEGER NOT NULL, latency REAL NOT NULL, error TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS events_model ON events(model, id)")
            db.execute("""CREATE TABLE IF NOT EXISTS usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, ts REAL NOT NULL,
                success INTEGER NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER,
                total_tokens INTEGER, reasoning_tokens INTEGER, cached_tokens INTEGER,
                task_id TEXT, role TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS usage_model ON usage(model, id)")
            columns = {r[1] for r in db.execute("PRAGMA table_info(usage)")}
            for name in ("task_id", "role", "priority"):
                if name not in columns:
                    db.execute(f"ALTER TABLE usage ADD COLUMN {name} TEXT")
            # Bounded provider rate-limit header view (issue #246): one row
            # per model, or per provider for shared pools (OpenRouter).
            # Additive only; existing counters are never rewritten.
            db.execute("""CREATE TABLE IF NOT EXISTS provider_quota_headers (
                scope TEXT PRIMARY KEY, provider TEXT NOT NULL,
                remaining_requests INTEGER, limit_requests INTEGER,
                remaining_tokens INTEGER, limit_tokens INTEGER,
                reset_at REAL, updated_at REAL NOT NULL)""")
            # Usage-by-priority counters (issue #246): one bounded row per
            # priority. A separate counter table, rather than writing a
            # usage row for every attempt, preserves the existing usage
            # semantics exactly (usage.requests counts usage-bearing rows;
            # a failed/bad-usage attempt still leaves no usage row).
            db.execute("""CREATE TABLE IF NOT EXISTS priority_usage (
                priority TEXT PRIMARY KEY, requests INTEGER NOT NULL DEFAULT 0,
                successful INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                no_usage INTEGER NOT NULL DEFAULT 0,
                measured_success INTEGER NOT NULL DEFAULT 0)""")
            if db.execute("SELECT COUNT(*) FROM priority_usage").fetchone()[0] == 0:
                # Seed "unknown" from retained legacy usage rows (priority
                # NULL): reported honestly, never fabricated as normal.
                legacy = db.execute(
                    "SELECT COUNT(*) FROM usage WHERE priority IS NULL").fetchone()[0]
                if legacy:
                    db.execute("""INSERT INTO priority_usage
                        SELECT 'unknown', COUNT(*), COALESCE(SUM(success),0),
                          COALESCE(SUM(CASE WHEN success=1 THEN prompt_tokens ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN success=1 THEN completion_tokens ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN success=1 THEN total_tokens ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN success=1 THEN reasoning_tokens ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN success=1 THEN cached_tokens ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN total_tokens IS NULL THEN 1 ELSE 0 END),0),
                          COALESCE(SUM(CASE WHEN success=1 AND total_tokens IS NOT NULL
                                            THEN 1 ELSE 0 END),0)
                        FROM usage WHERE priority IS NULL""")
            db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY, ts REAL NOT NULL, success INTEGER NOT NULL, role TEXT)
                """)
            db.execute("""CREATE TABLE IF NOT EXISTS task_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                task_id TEXT NOT NULL, req_hash TEXT NOT NULL)
                """)
            db.execute("""CREATE TABLE IF NOT EXISTS prefix_changes (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                scope TEXT NOT NULL, reasons TEXT NOT NULL)
                """)
            db.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS rate_limits (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                provider TEXT NOT NULL, model TEXT NOT NULL, retry_after TEXT)""")
            # Per-provider usage ledger. Cumulative and daily counters answer "how
            # much has this provider cost us today"; the recent_* columns hold
            # time-decayed outcome weights the adaptive router reads to steer away
            # from a provider that is rate-limiting or slow.
            db.execute("""CREATE TABLE IF NOT EXISTS provider_ledger (
                provider TEXT PRIMARY KEY,
                requests INTEGER NOT NULL DEFAULT 0, successes INTEGER NOT NULL DEFAULT 0,
                failures INTEGER NOT NULL DEFAULT 0, rate_limits INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                latency_total REAL NOT NULL DEFAULT 0, latency_samples INTEGER NOT NULL DEFAULT 0,
                last_request REAL, last_success REAL, last_failure REAL, last_rate_limit REAL,
                day_start REAL NOT NULL DEFAULT 0, day_requests INTEGER NOT NULL DEFAULT 0,
                day_successes INTEGER NOT NULL DEFAULT 0, day_failures INTEGER NOT NULL DEFAULT 0,
                day_rate_limits INTEGER NOT NULL DEFAULT 0,
                day_total_tokens INTEGER NOT NULL DEFAULT 0,
                recent_updated REAL NOT NULL DEFAULT 0,
                recent_attempts REAL NOT NULL DEFAULT 0,
                recent_successes REAL NOT NULL DEFAULT 0,
                recent_rate_limits REAL NOT NULL DEFAULT 0,
                recent_latency_sum REAL NOT NULL DEFAULT 0,
                rl_streak INTEGER NOT NULL DEFAULT 0)""")
            # Strict structured-output outcomes per model (issue #244): how
            # often a validated answer was valid vs invalid. Ordering input
            # for auto requests that need tools/JSON, and /stats reporting.
            db.execute("""CREATE TABLE IF NOT EXISTS structured_counts (
                model TEXT PRIMARY KEY, valid INTEGER NOT NULL DEFAULT 0,
                invalid INTEGER NOT NULL DEFAULT 0, last_at REAL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY, name TEXT NOT NULL, token_digest TEXT NOT NULL,
                addr TEXT, capabilities TEXT NOT NULL, registered_at REAL NOT NULL,
                last_seen REAL NOT NULL)""")
        if not initialised:
            self._write_marker(marker)

    @staticmethod
    def _write_marker(marker):
        fd = _open_private(marker, "quota marker", create=True, write_only=True)
        try:
            os.fchmod(fd, 0o600)
            os.fsync(fd)
        finally:
            os.close(fd)

    @contextmanager
    def tx(self):
        # Re-validate on every reopen: a DB path swapped for a planted
        # link after construction must not be followed into a fresh or
        # foreign database. Opening sqlite via the validated fd
        # (/proc/self/fd, Linux-only like the rest of megacook) pins the
        # inode we checked, so even a swap racing the connect cannot
        # redirect the write; mode=rw also refuses to recreate a deleted
        # database. Without /proc, fall back to the validated path.
        fd = _open_private(self.path, "quota database")
        try:
            proc = f"/proc/self/fd/{fd}"
            if os.path.exists(proc):
                db = sqlite3.connect(f"file:{proc}?mode=rw", uri=True,
                                     timeout=30, isolation_level=None)
            else:
                db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        finally:
            os.close(fd)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def bucket_specs(self, provider, mid=None, neurons=0):
        p = self.cfg["providers"][provider]
        specs = [(f"provider:{provider}", p["rpm"], p["daily"], 1)]
        if mid is not None:
            m = next(m for m in p["models"] if m["id"] == mid)
            specs.append((f"model:{model_key(provider, mid)}", m["rpm"], m["daily"], 1))
        if "neurons_daily" in p:
            specs.append((f"neurons:{provider}", None, p["neurons_daily"], neurons))
        if "monthly" in p:
            specs.append((f"monthly:{provider}", None, p["monthly"], 1))
        return specs

    def _bucket(self, db, provider, spec, now):
        key, rpm, daily, cost = spec
        p = self.cfg["providers"][provider]
        if key.startswith("monthly:"):
            start, end = month_window(now, "UTC")
        else:
            start, end = day_window(now, p["reset_timezone"], p["reset_time"])
        # Limits and persisted state are validated before any arithmetic
        # (issue #375): config validate() bounds these in files, but an
        # unvalidated cfg or a corrupt/planted bucket row must fail closed
        # here rather than widen the quota or crash with a raw TypeError.
        # An invalid cost becomes +inf so availability checks refuse it and
        # no bucket is ever debited or refunded for it.
        daily = _quota_value(daily, "daily limit", key)
        if daily.is_integer():
            daily = int(daily)
        if rpm is not None:
            rpm = _quota_value(rpm, "rpm limit", key)
            if rpm.is_integer():
                rpm = int(rpm)
        cost = _cost_value(cost)
        if cost is None:
            cost = math.inf
        row = db.execute("SELECT * FROM buckets WHERE key=?", (key,)).fetchone()
        cap = float(rpm or 0)
        if row is None:
            tokens, used, updated = cap, 0.0, now
        else:
            row_tokens = _quota_value(row["tokens"], "tokens", key)
            row_updated = _quota_value(row["updated"], "updated", key)
            row_day_start = _quota_value(row["day_start"], "day_start", key)
            used = _quota_value(row["daily_used"], "daily_used", key)
            updated = max(now, row_updated)
            tokens = row_tokens + max(0.0, now - row_updated) * cap / 60.0
            tokens = min(cap, tokens)
            if start > row_day_start:
                used = 0.0
            else:
                start = row_day_start
        recent = 0
        if rpm is not None:
            recent = db.execute(
                "SELECT COUNT(*) FROM minute_events WHERE bucket=? AND ts>?", (key, now - 60)
            ).fetchone()[0]
        minute_available = True
        minute_remaining = None
        if rpm is not None:
            minute_remaining = max(0, min(int(tokens + 1e-9), rpm - recent))
            minute_available = minute_remaining >= 1
        daily_remaining = max(0.0, daily - used)
        # Priority reserve (issue #246): floor(daily * fraction) units of
        # this daily bucket are protected from lower priorities. A positive
        # interactive fraction on a tiny quota still reserves 1 (daily >= 2);
        # the total reserve is capped at daily - 1 so rounding alone never
        # locks background out entirely. Fractions 0 (the default) reserve
        # nothing and admission is exactly as before.
        pr = self.cfg.get("priority") or {}
        fi = _fraction(pr.get("interactive_reserve_fraction", 0.0))
        fn = _fraction(pr.get("normal_reserve_fraction", 0.0))
        reserve_i = int(daily * fi) if daily > 0 else 0
        reserve_n = int(daily * fn) if daily > 0 else 0
        if fi > 0 and reserve_i == 0 and daily >= 2:
            reserve_i = 1
        cap = max(0, int(daily) - 1) if daily >= 2 else 0
        if reserve_i + reserve_n > cap:
            reserve_n = max(0, cap - reserve_i)
            reserve_i = min(reserve_i, cap)
        return {
            "key": key, "tokens": tokens, "updated": updated, "day_start": start,
            "daily_used": used, "rpm": rpm, "daily_limit": daily,
            "minute_remaining": minute_remaining, "daily_remaining": daily_remaining,
            "next_daily_reset": end,
            "available": minute_available and daily_remaining + 1e-9 >= cost and daily_remaining > 0,
            "cost": cost,
            "reserve_interactive": reserve_i, "reserve_normal": reserve_n,
            "remaining_for": {
                "interactive": daily_remaining,
                "normal": max(0.0, daily_remaining - reserve_i),
                "background": max(0.0, daily_remaining - reserve_i - reserve_n),
            },
        }

    def _cooldown(self, db, provider, now):
        row = db.execute("SELECT * FROM cooldowns WHERE provider=?", (provider,)).fetchone()
        if row and row["until"] > now:
            return row["until"]
        return 0.0

    def status(self, provider, mid, neurons=0):
        now = self.clock()
        with self.tx() as db:
            bs = [self._bucket(db, provider, s, now) for s in self.bucket_specs(provider, mid, neurons)]
            cool = max(self._cooldown(db, provider, now), self._cooldown(db, model_key(provider, mid), now))
        return {"available": not cool and all(b["available"] for b in bs), "cooling_until": cool or None}

    def status_priority(self, provider, mid, priority="normal", neurons=0):
        """Advisory availability for one priority (reserve-aware).

        Only a hint for queue admission/ordering: the atomic proof is
        consume_result() inside its BEGIN IMMEDIATE transaction.
        """
        if priority not in PRIORITIES:
            priority = "normal"
        now = self.clock()
        with self.tx() as db:
            bs = [self._bucket(db, provider, s, now)
                  for s in self.bucket_specs(provider, mid, neurons)]
            cool = max(self._cooldown(db, provider, now),
                       self._cooldown(db, model_key(provider, mid), now))
        available = not cool and all(
            b["available"]
            and b["daily_remaining"] - b["cost"] + 1e-9 >= _protected(b, priority)
            for b in bs)
        return {"available": available, "cooling_until": cool or None}

    def consume(self, provider, mid, neurons=0, priority="normal") -> bool:
        """Atomically reserve one upstream attempt across provider and model buckets."""
        return self.consume_result(provider, mid, neurons, priority)[0]

    def consume_result(self, provider, mid, neurons=0, priority="normal"):
        """Atomically reserve one attempt; lower priorities cannot eat the reserve.

        Returns (ok, reason, retry_after): reason "ok" | "reserve" |
        "unavailable". retry_after is set only for "reserve": seconds until
        the earliest reset among the reserve-blocked buckets. The reserve
        check and the quota debit share this one BEGIN IMMEDIATE
        transaction, so concurrent Store instances cannot over-admit: a
        background call is admitted only while every daily bucket still
        holds its protected reserve after this call's cost. An unknown
        priority fails closed to "normal" (the router 400s bad headers;
        a forgetful internal caller cannot eat the interactive reserve).
        """
        if priority not in PRIORITIES:
            priority = "normal"
        now = self.clock()
        with self.tx() as db:
            if self._cooldown(db, provider, now) or self._cooldown(db, model_key(provider, mid), now):
                return False, "unavailable", None
            bs = [self._bucket(db, provider, s, now) for s in self.bucket_specs(provider, mid, neurons)]
            reserve_after = None
            for b in bs:
                if b["rpm"] is not None and (b["minute_remaining"] or 0) < 1:
                    return False, "unavailable", None
                if b["daily_remaining"] <= 0 or b["daily_remaining"] - b["cost"] < -1e-9:
                    return False, "unavailable", None
                if b["daily_remaining"] - b["cost"] + 1e-9 < _protected(b, priority):
                    wait = max(0.0, b["next_daily_reset"] - now)
                    reserve_after = wait if reserve_after is None else min(reserve_after, wait)
            if reserve_after is not None:
                return False, "reserve", reserve_after
            db.execute("DELETE FROM minute_events WHERE ts<=?", (now - 60,))
            for b in bs:
                minute = b["rpm"] is not None
                db.execute("""INSERT INTO buckets(key,tokens,updated,day_start,daily_used)
                    VALUES(?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET
                    tokens=excluded.tokens, updated=excluded.updated,
                    day_start=excluded.day_start, daily_used=excluded.daily_used""",
                    (b["key"], b["tokens"] - (1 if minute else 0), b["updated"],
                     b["day_start"], b["daily_used"] + b["cost"]))
                if minute:
                    db.execute("INSERT INTO minute_events(bucket,ts) VALUES(?,?)", (b["key"], now))
            return True, "ok", None

    def cool(self, target, retry_after=None, random_value=0.5, minimum=0):
        now = self.clock()
        s = self.cfg["server"]
        with self.tx() as db:
            row = db.execute("SELECT * FROM cooldowns WHERE provider=?", (target,)).fetchone()
            failures = (row["failures"] if row else 0) + 1
            base = min(s["backoff_max_seconds"], s["backoff_base_seconds"] * (2 ** min(failures - 1, 20)))
            delay = min(s["backoff_max_seconds"], base * (0.75 + 0.5 * random_value))
            delay = max(delay, minimum, parse_retry_after(retry_after, now))
            until = max(now + delay, row["until"] if row else 0)
            db.execute("""INSERT INTO cooldowns(provider,until,failures) VALUES(?,?,?)
                ON CONFLICT(provider) DO UPDATE SET until=excluded.until, failures=excluded.failures""",
                (target, until, failures))
        return until - now

    def _ledger_half_life(self):
        return float((self.cfg.get("adaptive") or {}).get("half_life_seconds", 60.0))

    def _ledger_day_start(self, provider, now):
        p = self.cfg["providers"].get(provider) or {}
        start, _ = day_window(now, p.get("reset_timezone", "UTC"), p.get("reset_time", "00:00"))
        return start

    @staticmethod
    def _decay(elapsed, half_life):
        if elapsed <= 0 or half_life <= 0:
            return 1.0 if elapsed <= 0 else 0.0
        return 0.5 ** (elapsed / half_life)

    def _ledger_touch(self, db, provider, now, attempt=False, success=False, latency=0.0,
                      usage=None, rate_limit=False):
        """Update one provider's ledger row and decay its recent-health weights to `now`."""
        row = db.execute("SELECT * FROM provider_ledger WHERE provider=?", (provider,)).fetchone()
        cur = {"provider": provider, **LEDGER_DEFAULTS}
        if row is not None:
            cur.update({k: row[k] for k in LEDGER_DEFAULTS})
        # Clamp persisted counters before arithmetic (issue #375) so a
        # corrupt/huge row cannot crash the update or overflow a bind and
        # silently drop it; the rewritten row is back in range.
        for k in ("requests", "successes", "failures", "rate_limits",
                  "prompt_tokens", "completion_tokens", "total_tokens",
                  "latency_samples", "day_requests", "day_successes",
                  "day_failures", "day_rate_limits", "day_total_tokens",
                  "rl_streak"):
            cur[k] = _counter_value(cur[k])
        for k in ("latency_total", "recent_attempts", "recent_successes",
                  "recent_rate_limits", "recent_latency_sum"):
            value = _cost_value(cur[k])
            cur[k] = min(value, float(MAX_COUNTER)) if value is not None else 0.0
        for k in ("last_request", "last_success", "last_failure", "last_rate_limit"):
            cur[k] = _cost_value(cur[k])
        cur["day_start"] = _cost_value(cur["day_start"]) or 0.0
        cur["recent_updated"] = _cost_value(cur["recent_updated"]) or 0.0
        factor = self._decay(max(0.0, now - (cur["recent_updated"] or now)), self._ledger_half_life())
        for k in ("recent_attempts", "recent_successes", "recent_rate_limits", "recent_latency_sum"):
            cur[k] *= factor
        cur["recent_updated"] = now
        start = self._ledger_day_start(provider, now)
        if start > cur["day_start"]:
            cur.update(day_start=start, day_requests=0, day_successes=0, day_failures=0,
                       day_rate_limits=0, day_total_tokens=0)
        if attempt:
            lat = _latency_value(latency)
            cur["requests"] += 1
            cur["latency_total"] += lat
            cur["latency_samples"] += 1
            cur["last_request"] = now
            cur["day_requests"] += 1
            cur["recent_attempts"] += 1.0
            cur["recent_latency_sum"] += lat
            if success:
                cur["successes"] += 1
                cur["day_successes"] += 1
                cur["last_success"] = now
                cur["recent_successes"] += 1.0
                cur["rl_streak"] = 0
            else:
                cur["failures"] += 1
                cur["day_failures"] += 1
                cur["last_failure"] = now
            clean = _sanitised_usage(usage)
            if clean is not None:
                vals = {}
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    vals[k] = clean[k] or 0
                    cur[k] += vals[k]
                added = vals["total_tokens"]
                if added == 0:
                    # Some providers report only prompt/completion tokens.
                    added = vals["prompt_tokens"] + vals["completion_tokens"]
                cur["day_total_tokens"] += added
        if rate_limit:
            cur["rate_limits"] += 1
            cur["day_rate_limits"] += 1
            cur["last_rate_limit"] = now
            cur["recent_rate_limits"] += 1.0
            cur["rl_streak"] += 1
        db.execute("INSERT OR REPLACE INTO provider_ledger(" + ", ".join(LEDGER_COLUMNS) + ") VALUES ("
                   + ", ".join(":" + c for c in LEDGER_COLUMNS) + ")", cur)

    def record(self, provider, mid, success, latency, error=None, usage=None,
               task_id=None, role=None, priority=None):
        key = model_key(provider, mid)
        now = self.clock()
        # Sanitise once, before anything is persisted (issue #375): raw
        # negative/text/NaN/huge token counts and non-finite latency used to
        # poison the usage rows, counters, ledger and ranking, or overflow a
        # bind and drop the update entirely.
        clean_usage = _sanitised_usage(usage)
        clean_latency = _latency_value(latency)
        with self.tx() as db:
            db.execute("INSERT INTO events(model,ts,success,latency,error) VALUES(?,?,?,?,?)",
                       (key, now, int(success), clean_latency, error))
            db.execute("""DELETE FROM events WHERE model=? AND id NOT IN
                (SELECT id FROM events WHERE model=? ORDER BY id DESC LIMIT 200)""", (key, key))
            if clean_usage is not None or task_id is not None:
                fields = clean_usage or {field: None for field in USAGE_FIELDS}
                try:
                    db.execute("""INSERT INTO usage(model,ts,success,prompt_tokens,completion_tokens,
                        total_tokens,reasoning_tokens,cached_tokens,task_id,role,priority)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                               (key, self.clock(), int(success),
                                fields["prompt_tokens"], fields["completion_tokens"],
                                fields["total_tokens"], fields["reasoning_tokens"],
                                fields["cached_tokens"], task_id, role,
                                priority if priority in PRIORITIES else None))
                    # Keep the table bounded; aggregates cover the retained window.
                    db.execute("DELETE FROM usage WHERE id <= (SELECT MAX(id) FROM usage) - 50000")
                except Exception:  # noqa: BLE001 - usage is best-effort, never fails a completion
                    log.warning("usage row not recorded", exc_info=True)
            if priority in PRIORITIES:
                try:
                    vals = {f: (clean_usage[f] or 0) if success and clean_usage else 0
                            for f in USAGE_FIELDS}
                    has_total = bool(success and clean_usage
                                     and clean_usage["total_tokens"] is not None)
                    # Clamp the persisted counter into [0, MAX_COUNTER]
                    # before adding, so a corrupt/huge existing value cannot
                    # overflow SQLite int64 and drop the whole update.
                    clamp = ("(CASE WHEN typeof({col}) IN ('integer', 'real') "
                             "THEN MAX(0, MIN({col}, %d)) ELSE 0 END) "
                             "+ excluded.{col}") % MAX_COUNTER
                    updates = ", ".join(
                        f"{col}=" + clamp.format(col=col) for col in
                        ("requests", "successful", "prompt_tokens",
                         "completion_tokens", "total_tokens", "reasoning_tokens",
                         "cached_tokens", "no_usage", "measured_success"))
                    db.execute(f"""INSERT INTO priority_usage(priority,requests,successful,
                        prompt_tokens,completion_tokens,total_tokens,reasoning_tokens,
                        cached_tokens,no_usage,measured_success)
                        VALUES(?,1,?,?,?,?,?,?,?,?)
                        ON CONFLICT(priority) DO UPDATE SET {updates}""",
                               (priority, int(bool(success)), vals["prompt_tokens"],
                                vals["completion_tokens"], vals["total_tokens"],
                                vals["reasoning_tokens"], vals["cached_tokens"],
                                0 if has_total else 1, 1 if has_total else 0))
                except Exception:  # noqa: BLE001 - counters never fail a completion
                    log.warning("priority usage counter not recorded", exc_info=True)
            if success:
                # A concurrent success must not clear an active cooldown imposed by another request.
                db.execute("DELETE FROM cooldowns WHERE provider IN (?,?) AND until<=?",
                           (provider, key, self.clock()))
            try:
                self._ledger_touch(db, provider, now, attempt=True, success=bool(success),
                                   latency=clean_latency, usage=clean_usage)
            except Exception:  # noqa: BLE001 - ledger accounting must never fail a completion
                log.warning("provider ledger not updated", exc_info=True)

    def record_structured(self, provider, mid, valid):
        """Count one strict-validated structured answer for a model."""
        key = model_key(provider, mid)
        column = "valid" if valid else "invalid"
        with self.tx() as db:
            db.execute(
                f"""INSERT INTO structured_counts(model, {column}, last_at)
                    VALUES(?, 1, ?)
                    ON CONFLICT(model) DO UPDATE SET
                        {column} = {column} + 1, last_at = excluded.last_at""",
                (key, self.clock()))

    def structured_summary(self):
        """Per-model valid/invalid structured-output counts for /stats."""
        with self.tx() as db:
            rows = db.execute(
                "SELECT model, valid, invalid, last_at FROM structured_counts "
                "ORDER BY model").fetchall()
        by_model = {}
        for r in rows:
            valid, invalid = int(r["valid"]), int(r["invalid"])
            total = valid + invalid
            by_model[r["model"]] = {
                "valid": valid, "invalid": invalid, "total": total,
                "valid_rate": round(valid / total, 4) if total else None,
                "last_at": r["last_at"],
            }
        return {
            "valid": sum(v["valid"] for v in by_model.values()),
            "invalid": sum(v["invalid"] for v in by_model.values()),
            "by_model": by_model,
        }

    def record_rate_limit(self, provider, mid, retry_after=None):
        """Count a 429 for the metrics; the model cooldown itself is in `cooldowns`."""
        now = self.clock()
        with self.tx() as db:
            db.execute("INSERT INTO rate_limits(ts,provider,model,retry_after) VALUES(?,?,?,?)",
                       (now, provider, mid,
                        str(retry_after) if retry_after is not None else None))
            db.execute("DELETE FROM rate_limits WHERE id <= (SELECT MAX(id) FROM rate_limits) - 10000")
            try:
                self._ledger_touch(db, provider, now, rate_limit=True)
            except Exception:  # noqa: BLE001 - ledger accounting must never fail a request
                log.warning("provider ledger 429 not recorded", exc_info=True)

    def recent_rate_limits(self, seconds):
        """Number of 429s recorded in the last `seconds` (for the autoscaler brake)."""
        since = self.clock() - seconds
        with self.tx() as db:
            return db.execute("SELECT COUNT(*) FROM rate_limits WHERE ts>=?", (since,)).fetchone()[0]

    def rate_limit_summary(self):
        now = self.clock()
        day_start, _ = day_window(now, "UTC", "00:00")
        with self.tx() as db:
            rows = db.execute("""SELECT provider, model, COUNT(*) AS n, MAX(ts) AS last,
                    SUM(CASE WHEN ts>=? THEN 1 ELSE 0 END) AS today
                FROM rate_limits GROUP BY provider, model ORDER BY n DESC LIMIT 50""",
                              (day_start,)).fetchall()
            total = db.execute("SELECT COUNT(*) FROM rate_limits").fetchone()[0]
            today = db.execute("SELECT COUNT(*) FROM rate_limits WHERE ts>=?",
                               (day_start,)).fetchone()[0]
        return {"total": total, "today": today, "by_model": {
            model_key(r["provider"], r["model"]): {"count": r["n"], "today": r["today"],
                                                   "last_at": r["last"]} for r in rows}}

    def provider_ledger(self):
        """Per-provider usage ledger: cumulative, today and decayed recent health."""
        now = self.clock()
        half = self._ledger_half_life()
        with self.tx() as db:
            rows = db.execute("SELECT * FROM provider_ledger ORDER BY provider").fetchall()
        out = {}
        for row in rows:
            provider = row["provider"]
            requests = int(row["requests"])
            successes = int(row["successes"])
            rate_limits = int(row["rate_limits"])
            factor = self._decay(max(0.0, now - (row["recent_updated"] or now)), half)
            attempts = row["recent_attempts"] * factor
            recent_successes = row["recent_successes"] * factor
            recent_rate_limits = row["recent_rate_limits"] * factor
            recent_latency = row["recent_latency_sum"] * factor
            rolled = self._ledger_day_start(provider, now) > row["day_start"]
            day = (0, 0, 0, 0, 0) if rolled else (
                row["day_requests"], row["day_successes"], row["day_failures"],
                row["day_rate_limits"], row["day_total_tokens"])
            out[provider] = {
                "requests": requests, "successes": successes, "failures": int(row["failures"]),
                "success_rate": round(successes / requests, 4) if requests else None,
                "rate_limits": rate_limits,
                "rate_limit_rate": round(rate_limits / requests, 4) if requests else None,
                "prompt_tokens": int(row["prompt_tokens"]),
                "completion_tokens": int(row["completion_tokens"]),
                "total_tokens": int(row["total_tokens"]),
                "mean_latency_seconds": (round(row["latency_total"] / row["latency_samples"], 4)
                                         if row["latency_samples"] else None),
                "last_request_at": row["last_request"],
                "last_success_at": row["last_success"],
                "last_failure_at": row["last_failure"],
                "last_rate_limit_at": row["last_rate_limit"],
                "today": {"requests": day[0], "successes": day[1], "failures": day[2],
                          "rate_limits": day[3], "total_tokens": day[4]},
                "recent": {
                    "attempts": round(attempts, 4),
                    "successes": round(recent_successes, 4),
                    "rate_limits": round(recent_rate_limits, 4),
                    "mean_latency_seconds": (round(recent_latency / attempts, 4)
                                             if attempts > 1e-9 else None),
                },
            }
        return out

    def provider_health(self, providers=None):
        """Decayed per-provider health, the input to adaptive ordering.

        A provider is demoted when either:
          * `rate_limit_streak` consecutive 429s were recorded with no success in
            between, and the last one is no older than two half-lives, or
          * its decayed recent 429 share (`rate_limit_rate`, smoothed by a six-
            attempt prior) is above `adaptive.rate_limit_threshold`, or
          * its decayed mean latency (one-attempt prior) is above
            `adaptive.slow_seconds`.
        Demotion is an ordering hint, never a hard refusal: a demoted provider is
        still tried when no healthy provider can serve the request.
        """
        now = self.clock()
        ad = self.cfg.get("adaptive") or {}
        half = float(ad.get("half_life_seconds", 60.0))
        threshold = float(ad.get("rate_limit_threshold", 0.20))
        streak_min = int(ad.get("rate_limit_streak", 2))
        slow = float(ad.get("slow_seconds", 10.0))
        r = self.cfg.get("ranking") or {}
        lat_scale = float(r.get("latency_scale_seconds", 10.0))
        lat_penalty = float(r.get("latency_penalty", 0.30))
        names = list(providers) if providers is not None else sorted(self.cfg["providers"])
        if not names:
            return {}
        with self.tx() as db:
            rows = {row["provider"]: row for row in db.execute("SELECT * FROM provider_ledger")}
        out = {}
        for name in dict.fromkeys(names):
            row = rows.get(name)
            if row is None:
                out[name] = {"score": 0.8, "demoted": False, "reasons": [],
                             "recent_attempts": 0.0, "success_rate": 0.8,
                             "rate_limit_rate": 0.0, "mean_latency_seconds": 0.0,
                             "rate_limit_streak": 0}
                continue
            factor = self._decay(max(0.0, now - (row["recent_updated"] or now)), half)
            w = row["recent_attempts"] * factor
            s = row["recent_successes"] * factor
            rl = row["recent_rate_limits"] * factor
            ls = row["recent_latency_sum"] * factor
            # Same pseudo-observation as the model ranking for the success rate;
            # the 429 share has a six-attempt zero prior and latency a one-attempt
            # zero prior so a short history is not judged as harshly as a long one.
            success_rate = (s + 0.8) / (w + 1.0)
            rl_rate = rl / (w + 6.0)
            mean_latency = ls / (w + 1.0)
            lat_pen = (lat_penalty * mean_latency / (mean_latency + lat_scale) if lat_scale > 0
                       else 0.0)
            rl_pen = min(1.0, rl_rate / threshold) if threshold > 0 else 0.0
            score = success_rate * (1.0 - lat_pen) * (1.0 - 0.5 * rl_pen)
            streak = int(row["rl_streak"] or 0)
            last_rl = row["last_rate_limit"]
            burst = (streak >= streak_min and last_rl is not None
                     and now - last_rl <= 2.0 * half)
            reasons = []
            if burst or (threshold > 0 and rl_rate > threshold):
                reasons.append("rate_limits")
            if slow > 0 and mean_latency > slow:
                reasons.append("slow")
            out[name] = {
                "score": round(score, 6), "demoted": bool(reasons), "reasons": reasons,
                "recent_attempts": round(w, 4), "success_rate": round(success_rate, 4),
                "rate_limit_rate": round(rl_rate, 4),
                "mean_latency_seconds": round(mean_latency, 4),
                "rate_limit_streak": streak,
            }
        return out

    def last_errors(self, limit=20):
        """Most recent failed attempts (model, time, message), newest first."""
        with self.tx() as db:
            rows = db.execute("""SELECT model, ts, error FROM events
                WHERE success=0 AND error IS NOT NULL ORDER BY id DESC LIMIT ?""",
                              (limit,)).fetchall()
        return [{"model": r["model"], "at": r["ts"], "error": (r["error"] or "")[:300]}
                for r in rows]

    def ranking(self, models):
        now = self.clock()
        r = self.cfg["ranking"]
        out = []
        with self.tx() as db:
            for provider, mid in models:
                key = model_key(provider, mid)
                rows = db.execute("SELECT * FROM events WHERE model=? ORDER BY id", (key,)).fetchall()
                weight = success_weight = latency_weight = 0.0
                for e in rows:
                    w = 0.5 ** (max(0.0, now - e["ts"]) / r["half_life_seconds"])
                    weight += w
                    if e["success"]:
                        success_weight += w
                        latency_weight += w * e["latency"]
                # Prior of one pseudo-observation; old observations decay toward it.
                success = (success_weight + 0.8) / (weight + 1.0)
                latency = latency_weight / success_weight if success_weight > 1e-12 else 0.0
                penalty = r["latency_penalty"] * latency / (latency + r["latency_scale_seconds"])
                score = success * (1.0 - penalty)
                latencies = sorted(e["latency"] for e in rows)

                def pct(q):
                    if not latencies:
                        return None
                    return round(latencies[max(0, math.ceil(q * len(latencies)) - 1)], 4)

                last = db.execute(
                    "SELECT ts,error FROM events WHERE model=? AND error IS NOT NULL ORDER BY id DESC LIMIT 1",
                    (key,)).fetchone()
                out.append({
                    "model": key, "provider": provider, "id": mid,
                    "requests": len(rows),
                    "success_rate": round(sum(e["success"] for e in rows) / len(rows), 4) if rows else None,
                    "p50_latency_seconds": pct(0.50), "p95_latency_seconds": pct(0.95),
                    "last_error": ({"at": last["ts"], "error": last["error"]} if last else None),
                    "score": round(score, 6),
                })
        return sorted(out, key=lambda x: -x["score"])

    def quota_snapshot(self):
        now = self.clock()
        result = {}
        with self.tx() as db:
            for provider, p in self.cfg["providers"].items():
                ids = [None] + [m["id"] for m in p.get("models", [])]
                buckets = {}
                for mid in ids:
                    for spec in self.bucket_specs(provider, mid):
                        if spec[0] not in buckets:
                            b = self._bucket(db, provider, spec, now)
                            buckets[spec[0]] = {k: b[k] for k in (
                                "rpm", "minute_remaining", "daily_limit", "daily_used",
                                "daily_remaining", "next_daily_reset",
                                "reserve_interactive", "reserve_normal")}
                            buckets[spec[0]]["remaining_interactive"] = \
                                b["remaining_for"]["interactive"]
                            buckets[spec[0]]["remaining_normal"] = \
                                b["remaining_for"]["normal"]
                            buckets[spec[0]]["remaining_background"] = \
                                b["remaining_for"]["background"]
                cooldowns = {}
                for row in db.execute("SELECT * FROM cooldowns WHERE until>?", (now,)):
                    if row["provider"] == provider or any(
                        row["provider"] == model_key(provider, m["id"]) for m in p.get("models", [])
                    ):
                        cooldowns[row["provider"]] = {"until": row["until"], "failures": row["failures"]}
                result[provider] = {"buckets": buckets, "cooldowns": cooldowns}
        return result

    def usage_summary(self):
        """Aggregate upstream-reported token usage (all retained rows).

        Rows with no usage block (a stream that did not ask for include_usage)
        are counted in requests and no_usage, and excluded from the
        tokens_per_success denominator so they do not silently dilute it.
        no_usage counts every recorded row with NULL total_tokens, including
        failed upstream attempts, not only successful calls.
        """
        fields = ("prompt_tokens", "completion_tokens", "total_tokens",
                  "reasoning_tokens", "cached_tokens")
        sums = ", ".join(
            f"COALESCE(SUM(CASE WHEN success=1 THEN {f} ELSE 0 END),0) AS {f}" for f in fields)
        extras = (", COALESCE(SUM(CASE WHEN total_tokens IS NULL THEN 1 ELSE 0 END),0) AS no_usage, "
                  "COALESCE(SUM(CASE WHEN success=1 AND total_tokens IS NOT NULL THEN 1 ELSE 0 "
                  "END),0) AS measured_success")
        query = ("SELECT COUNT(*) AS requests, COALESCE(SUM(success),0) AS successful, "
                 + sums + extras + " FROM usage")
        grouped = ("SELECT model, COUNT(*) AS requests, COALESCE(SUM(success),0) AS successful, "
                   + sums + extras + " FROM usage GROUP BY model ORDER BY model")
        with self.tx() as db:
            total = db.execute(query).fetchone()
            models = {}
            for r in db.execute(grouped).fetchall():
                models[r["model"]] = self._usage_row(r, fields)
            # Attempts by priority from the bounded counter table; this
            # counts every recorded attempt, unlike the usage-row totals
            # above. Legacy usage seeds "unknown" at migration.
            priorities = {}
            for r in db.execute("SELECT * FROM priority_usage ORDER BY priority"):
                name = r["priority"] if r["priority"] in PRIORITIES else "unknown"
                priorities[name] = self._usage_row(r, fields)
        out = self._usage_row(total, fields)
        out["by_model"] = models
        out["by_priority"] = priorities
        return out

    @staticmethod
    def _usage_row(row, fields):
        # Clamp every aggregate: legacy/corrupt rows (negative, TEXT or inf
        # token counts written before record() sanitised its input) must not
        # make summary totals negative, non-finite or crash the summary.
        out = {"requests": _counter_value(row["requests"]),
               "successful": _counter_value(row["successful"]),
               "no_usage": _counter_value(row["no_usage"])}
        for f in fields:
            out[f] = _counter_value(row[f])
        measured = _counter_value(row["measured_success"])
        out["tokens_per_success"] = (round(out["total_tokens"] / measured, 1)
                                     if measured else None)
        return out

    def record_rate_limit_headers(self, provider, mid, parsed):
        """Persist one bounded provider rate-limit header view (issue #246).

        Whole-row replace: fields absent from `parsed` become NULL, so a
        partial update cannot resurrect a stale remaining count. Only
        provider metadata is stored, never prompt/content.
        """
        if not parsed:
            return
        scope = provider if provider in SHARED_RATE_LIMIT_PROVIDERS \
            else model_key(provider, mid)
        now = self.clock()
        with self.tx() as db:
            db.execute("""INSERT INTO provider_quota_headers
                (scope,provider,remaining_requests,limit_requests,
                 remaining_tokens,limit_tokens,reset_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(scope) DO UPDATE SET
                  provider=excluded.provider,
                  remaining_requests=excluded.remaining_requests,
                  limit_requests=excluded.limit_requests,
                  remaining_tokens=excluded.remaining_tokens,
                  limit_tokens=excluded.limit_tokens,
                  reset_at=excluded.reset_at, updated_at=excluded.updated_at""",
                       (scope, provider, parsed.get("remaining_requests"),
                        parsed.get("limit_requests"), parsed.get("remaining_tokens"),
                        parsed.get("limit_tokens"), parsed.get("reset_at"), now))
            db.execute("DELETE FROM provider_quota_headers WHERE updated_at<?",
                       (now - 8 * 86400,))

    def low_quota_models(self, models):
        """Model keys whose fresh provider headers say nearly exhausted.

        Demote-only ordering input: headers never admit or refuse a
        request; local quota/cooldowns remain the authority.
        priority.low_quota_fraction = 0 disables this entirely.
        """
        pr = self.cfg.get("priority") or {}
        frac = _fraction(pr.get("low_quota_fraction", 0.10), default=0.0)
        if frac <= 0 or not models:
            return set()
        now = self.clock()
        with self.tx() as db:
            rows = {r["scope"]: r for r in
                    db.execute("SELECT * FROM provider_quota_headers")}
        low = set()
        for provider, mid in models:
            cands = [rows.get(model_key(provider, mid)), rows.get(provider)]
            row = max((r for r in cands if r is not None),
                      key=lambda r: r["updated_at"], default=None)
            if row is None:
                continue
            if row["reset_at"] is not None:
                if row["reset_at"] <= now:
                    continue  # window already reset: the view is stale
            elif now - row["updated_at"] > 3600:
                continue
            for rem, lim in ((row["remaining_requests"], row["limit_requests"]),
                             (row["remaining_tokens"], row["limit_tokens"])):
                if rem is None:
                    continue
                threshold = max(1, math.ceil(frac * lim)) if lim else 2
                if rem <= threshold:
                    low.add(model_key(provider, mid))
                    break
        return low

    def rate_limit_header_summary(self):
        """Persisted provider header views for stats/status, by scope."""
        with self.tx() as db:
            rows = db.execute(
                "SELECT * FROM provider_quota_headers ORDER BY scope").fetchall()
        return {r["scope"]: {
            "provider": r["provider"],
            "remaining_requests": r["remaining_requests"],
            "limit_requests": r["limit_requests"],
            "remaining_tokens": r["remaining_tokens"],
            "limit_tokens": r["limit_tokens"],
            "reset_at": r["reset_at"], "updated_at": r["updated_at"],
        } for r in rows}

    def record_task(self, task_id, success, role=None):
        """Record a client-reported task outcome (POST /v1/megacook/task)."""
        with self.tx() as db:
            db.execute("""INSERT INTO tasks(task_id,ts,success,role) VALUES(?,?,?,?)
                ON CONFLICT(task_id) DO UPDATE SET
                    ts=excluded.ts, success=excluded.success,
                    role=COALESCE(excluded.role, tasks.role)""",
                       (task_id, self.clock(), int(success), role))
            # Keep the table bounded like usage/task_requests/prefix_changes.
            db.execute("DELETE FROM tasks WHERE rowid <= (SELECT MAX(rowid) FROM tasks) - 50000")

    def task_summary(self):
        """Success and cost per reported task, overall and by role.

        Requests count every upstream attempt carrying a task id (including
        failed attempts); retries = requests / successful tasks - 1.
        """
        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        sums = ", ".join(f"COALESCE(SUM(u.{f}),0) AS {f}" for f in fields)

        def merge(tasks, successful, row):
            out = {"tasks": int(tasks), "successful": int(successful),
                   "requests": int(row["requests"]) if row else 0}
            for f in fields:
                out[f] = int(row[f]) if row else 0
            if out["successful"]:
                out["requests_per_successful_task"] = round(out["requests"] / out["successful"], 2)
                out["retries_per_successful_task"] = round(
                    max(0.0, out["requests"] / out["successful"] - 1), 2)
            else:
                out["requests_per_successful_task"] = None
                out["retries_per_successful_task"] = None
            return out

        with self.tx() as db:
            total_t = db.execute(
                "SELECT COUNT(*) AS tasks, COALESCE(SUM(success),0) AS successful FROM tasks"
            ).fetchone()
            total_u = db.execute(
                "SELECT COUNT(*) AS requests, " + sums + " FROM usage u WHERE u.task_id IS NOT NULL"
            ).fetchone()
            merged = {}
            for r in db.execute(
                    "SELECT COALESCE(role,'') AS role, COUNT(*) AS tasks, "
                    "COALESCE(SUM(success),0) AS successful FROM tasks GROUP BY 1").fetchall():
                merged[r["role"]] = {"tasks": r["tasks"], "successful": r["successful"]}
            for r in db.execute(
                    "SELECT COALESCE(t.role,'') AS role, COUNT(*) AS requests, " + sums +
                    " FROM usage u JOIN tasks t ON t.task_id = u.task_id GROUP BY 1").fetchall():
                merged.setdefault(r["role"], {"tasks": 0, "successful": 0})["usage"] = r
        out = merge(total_t["tasks"], total_t["successful"], total_u)
        out["by_role"] = {name or "(none)": merge(m["tasks"], m["successful"], m.get("usage"))
                          for name, m in sorted(merged.items())}
        return out

    def task_attempts(self, task_id):
        """Failed upstream attempts recorded so far for a task id.

        Only rows with success=0 count: successful calls are not attempts
        against the breaker, otherwise a task doing N good calls would trip
        max_attempts_per_task on call N+1.
        """
        with self.tx() as db:
            return int(db.execute("SELECT COUNT(*) FROM usage WHERE task_id=? AND success=0",
                                  (task_id,)).fetchone()[0])

    def record_task_request(self, task_id, req_hash):
        """Remember one client request (one hash per /v1/chat/completions call)."""
        with self.tx() as db:
            db.execute("INSERT INTO task_requests(ts,task_id,req_hash) VALUES(?,?,?)",
                       (self.clock(), task_id, req_hash))
            db.execute("DELETE FROM task_requests WHERE task_id=? AND id NOT IN "
                       "(SELECT id FROM task_requests WHERE task_id=? ORDER BY id DESC LIMIT 500)",
                       (task_id, task_id))

    def task_identical(self, task_id, req_hash):
        """Times this exact client request hash has been sent under the task id."""
        with self.tx() as db:
            return int(db.execute("SELECT COUNT(*) FROM task_requests WHERE task_id=? AND req_hash=?",
                                  (task_id, req_hash)).fetchone()[0])

    def record_prefix_change(self, scope, reasons):
        """Log a change of the cacheable prefix (system message + tools) for a scope."""
        with self.tx() as db:
            db.execute("INSERT INTO prefix_changes(ts,scope,reasons) VALUES(?,?,?)",
                       (self.clock(), scope, ",".join(reasons)))
            db.execute("DELETE FROM prefix_changes WHERE id <= "
                       "(SELECT MAX(id) FROM prefix_changes) - 1000")

    def prefix_summary(self, recent=10):
        """Prefix-change report: total, counts by reason, latest rows."""
        with self.tx() as db:
            total = db.execute("SELECT COUNT(*) FROM prefix_changes").fetchone()[0]
            by_reason = {}
            for r in db.execute("SELECT reasons FROM prefix_changes").fetchall():
                for reason in r["reasons"].split(","):
                    by_reason[reason] = by_reason.get(reason, 0) + 1
            rows = db.execute("SELECT ts, scope, reasons FROM prefix_changes "
                              "ORDER BY id DESC LIMIT ?", (recent,)).fetchall()
        return {"changes": int(total), "by_reason": by_reason,
                "recent": [{"ts": r["ts"], "scope": r["scope"],
                            "reasons": r["reasons"].split(",")} for r in rows]}

    def set_state(self, key, value):
        with self.tx() as db:
            db.execute("INSERT INTO state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (key, value))

    def get_state(self, key):
        with self.tx() as db:
            row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
            return row["value"] if row else None

    def mark_unavailable(self, key, ttl_seconds):
        """Record a temporary unavailable marker that expires after ttl_seconds.

        A non-finite TTL must never be written: inf would wedge the marker
        live forever and NaN would silently expire it at once
        (``max(0.0, nan) == 0.0``), making a known-unavailable model
        routable again. Reject it before touching any existing marker.
        """
        if isinstance(ttl_seconds, bool):
            raise ValueError("ttl_seconds must be a finite number")
        try:
            ttl = float(ttl_seconds)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("ttl_seconds must be a finite number") from None
        if not math.isfinite(ttl):
            raise ValueError("ttl_seconds must be a finite number")
        until = self.clock() + max(0.0, ttl)
        self.set_state(key, json.dumps({"until": until}))

    def unavailable(self, key) -> bool:
        """True while a mark_unavailable marker is still live (expired markers clear)."""
        raw = self.get_state(key)
        if not raw:
            return False
        if raw == "1":  # bare marker written without an expiry: treat as live
            return True
        try:
            parsed = json.loads(raw)["until"]
            if isinstance(parsed, bool):
                return True
            until = float(parsed)
        except (ValueError, KeyError, TypeError, OverflowError):
            return True
        # json.loads accepts NaN/Infinity literals. A NaN expiry compares
        # False against every clock reading and would be cleared as expired;
        # fail closed like every other corrupt marker instead.
        if not math.isfinite(until):
            return True
        if self.clock() < until:
            return True
        self.set_state(key, "")
        return False

    # -- worker-node registry (additive scaling; registry only, no remote dispatch) --

    @staticmethod
    def _token_digest(token):
        """Node tokens are bearer credentials: only their SHA-256 is stored."""
        return hashlib.sha256(str(token).encode("utf-8", "surrogatepass")).hexdigest()

    @staticmethod
    def _node_timestamp(value):
        """Finite non-negative epoch float, or None for a corrupt/planted row.

        SQLite type affinity lets TEXT (or a huge/negative REAL) sit in the
        REAL timestamp columns; float() on those used to 500 /v1/nodes and
        /v1/status, and a far-future last_seen read as active forever.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            ts = float(value)
        except OverflowError:
            return None
        return ts if math.isfinite(ts) and ts >= 0 else None

    @staticmethod
    def _node_row(row):
        caps = row["capabilities"]
        # A planted capabilities blob is never parsed unbounded or echoed
        # as-is: oversized/non-text/non-object becomes {}, and what remains
        # goes through the same cleaner as registration (no NaN/Infinity,
        # no control/surrogate strings, bounded count and size).
        if not isinstance(caps, str) or len(caps) > MAX_NODE_CAPABILITIES_BYTES * 4:
            caps = {}
        else:
            try:
                caps = json.loads(caps) if caps else {}
            except ValueError:
                caps = {}
        name = _clean_node_text(row["name"], 64)
        addr = _clean_node_text(row["addr"], 256)
        node_id = _clean_node_text(row["node_id"], 128)
        return {
            "node_id": node_id if node_id is not None else "",
            "name": name if name is not None else "",
            "addr": addr,
            "capabilities": clean_node_capabilities(caps),
            "registered_at": Store._node_timestamp(row["registered_at"]) or 0.0,
            "last_seen": Store._node_timestamp(row["last_seen"]) or 0.0,
        }

    def register_node(self, node_id, name, token, addr, capabilities):
        if _clean_node_text(node_id, 128) is None or not node_id:
            raise ValueError("node_id must be a short printable string")
        if _clean_node_text(name, 64) is None or not name:
            raise ValueError("name must be a short printable string")
        if addr is not None and _clean_node_text(addr, 256) is None:
            raise ValueError("addr must be a short printable string")
        if not isinstance(token, str) or not token or len(token) > 512 \
                or _clean_node_text(token, 512) is None:
            raise ValueError("token must be a short printable string")
        if capabilities is None:
            capabilities = {}
        if not isinstance(capabilities, dict):
            raise ValueError("capabilities must be an object")
        clean = clean_node_capabilities(capabilities)
        if clean != capabilities:
            # The HTTP edge pre-cleans (drop policy); a direct caller passing
            # NaN/surrogate/oversized capabilities is a bug, not data to store.
            raise ValueError("capabilities contain unsafe or oversized values")
        caps = json.dumps(clean, ensure_ascii=False, sort_keys=True,
                          allow_nan=False)
        now = self.clock()
        digest = self._token_digest(token)
        with self.tx() as db:
            exists = db.execute("SELECT 1 FROM nodes WHERE node_id=?",
                                (node_id,)).fetchone()
            if exists is None:
                count = db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
                if count >= MAX_NODES:
                    # Make room only from rows unseen for over an hour (a
                    # returning node then gets 404 and rejoins, fail-closed);
                    # never evict a recently-seen node for a new registration.
                    db.execute(
                        "DELETE FROM nodes WHERE typeof(last_seen) IN "
                        "('integer','real') AND last_seen < ?",
                        (now - NODE_PRUNE_AFTER_SECONDS,))
                    count = db.execute(
                        "SELECT COUNT(*) FROM nodes").fetchone()[0]
                    if count >= MAX_NODES:
                        raise NodeLimitError(
                            f"node registry is full ({MAX_NODES} nodes)")
            db.execute("""INSERT INTO nodes(node_id,name,token_digest,addr,capabilities,registered_at,last_seen)
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(node_id) DO UPDATE SET
                    name=excluded.name, token_digest=excluded.token_digest, addr=excluded.addr,
                    capabilities=excluded.capabilities, last_seen=excluded.last_seen""",
                       (node_id, name, digest, addr, caps, now, now))
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        return self._node_row(row)

    @staticmethod
    def _node_token_ok(row, token):
        digest = row["token_digest"]
        if not isinstance(digest, str) or not isinstance(token, str) \
                or not token or len(token) > 512:
            return False
        return hmac.compare_digest(digest, Store._token_digest(token))

    def heartbeat_node(self, node_id, token):
        now = self.clock()
        with self.tx() as db:
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
            if row is None:
                return None, "unknown"
            if not self._node_token_ok(row, token):
                return None, "forbidden"
            db.execute("UPDATE nodes SET last_seen=? WHERE node_id=?", (now, node_id))
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        return self._node_row(row), "ok"

    def list_nodes(self, stale_after=90):
        # A NaN/inf/huge/text stale window must not disable staleness or 500:
        # invalid falls back to the default, finite values clamp to a day.
        try:
            window = float(stale_after)
        except (TypeError, ValueError, OverflowError):
            window = 90.0
        if not math.isfinite(window):
            window = 90.0
        window = min(max(window, 0.0), MAX_STALE_AFTER_SECONDS)
        now = self.clock()
        with self.tx() as db:
            rows = db.execute(
                "SELECT * FROM nodes ORDER BY registered_at, node_id "
                "LIMIT ?", (MAX_LISTED_NODES,)).fetchall()
        out = []
        for row in rows:
            item = self._node_row(row)
            last_seen = self._node_timestamp(row["last_seen"])
            if last_seen is None or last_seen > now + NODE_CLOCK_SKEW_SECONDS:
                # Corrupt or far-future (planted / clock jumped): stale,
                # never active-forever. Small skew still reads active and
                # the next heartbeat rewrites last_seen with the new clock.
                item["age_seconds"] = round(window + 1, 3)
                item["stale"] = True
            else:
                age = max(0.0, now - last_seen)
                item["age_seconds"] = round(age, 3)
                item["stale"] = age > window
            out.append(item)
        return out

    def node_capacity(self, stale_after=None, worker_mb=512, reserve_mb=2048):
        """Counted worker capacity of connected nodes (see summarize_*)."""
        if stale_after is None:
            cfg = self.cfg if isinstance(self.cfg, dict) else {}
            nodes_cfg = cfg.get("nodes")
            if not isinstance(nodes_cfg, dict):
                nodes_cfg = {}
            stale_after = nodes_cfg.get("stale_after_seconds", 90)
        return summarize_node_capacity(
            self.list_nodes(stale_after=stale_after), now=self.clock(),
            stale_after=stale_after, worker_mb=worker_mb, reserve_mb=reserve_mb)

    def delete_node(self, node_id, token):
        with self.tx() as db:
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
            if row is None:
                return "unknown"
            if not self._node_token_ok(row, token):
                return "forbidden"
            db.execute("DELETE FROM nodes WHERE node_id=?", (node_id,))
        return "ok"


# -- read-only store/quota report ----------------------------------------------
# Store() creates/chmods the state dir, database and marker, and every
# summary method opens a BEGIN IMMEDIATE transaction, so there was no way to
# ask "what quota state is actually persisted?" without mutating it.  This
# is deliberately not the quota forecast (megacook.quota, which answers
# which free lane frees next from config): it needs no config, computes no
# availability/reset, and inventories the persisted rows as stored.
# It opens SQLite mode=ro&immutable=1 through a pinned O_NOFOLLOW fd,
# creates/deletes/sends nothing, and never returns row content that could
# carry secrets: no state values, event errors, node names/addresses/token
# digests, task ids or unknown table/bucket names -- counts only for those.
_REPORT_TABLES = (
    "buckets", "minute_events", "cooldowns", "events", "usage",
    "provider_quota_headers", "priority_usage", "tasks", "task_requests",
    "prefix_changes", "state", "rate_limits", "provider_ledger",
    "structured_counts", "nodes",
)
_REPORT_BUCKET_PREFIXES = ("provider:", "model:", "neurons:", "monthly:")
_REPORT_MAX_SCAN = 512


def _report_num(value):
    """Finite non-negative float for a persisted number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _report_name(value, prefixes=()):
    """Bounded printable persisted name, else None (never echo the raw)."""
    if _clean_node_text(value, 256) is None or not value or " " in value:
        return None
    if prefixes and not value.startswith(prefixes):
        return None
    return value


def store_report(db_path, now=None, limit=100) -> dict:
    """Inventory persisted quota state at `db_path`, strictly read-only.

    Missing/empty/symlinked/corrupt databases and a non-empty WAL sidecar
    (which immutable reads would silently undercount) are reported in
    ``error`` rather than created, followed or guessed at.  Bucket and
    cooldown listings are bounded by `limit` (clamped 1..512); corrupt
    planted rows (unknown bucket prefix, TEXT/negative/non-finite numbers,
    control characters) are counted in ``corrupt_rows``, never echoed.
    """
    stamp = _report_num(now) if now is not None else None
    if stamp is None:
        stamp = time.time()
    try:
        limit = 100 if isinstance(limit, bool) else int(limit)
    except (TypeError, ValueError, OverflowError):
        limit = 100
    limit = min(max(limit, 1), _REPORT_MAX_SCAN)
    if not isinstance(db_path, (str, Path)) or not str(db_path):
        path = Path(".")
        out_path_error = True
    else:
        path = Path(db_path).expanduser()
        out_path_error = False
    out = {
        "generated_at": stamp, "db_exists": False, "db_kind": "missing",
        "db_size_bytes": None, "marker_present": False, "marker_kind": "missing",
        "tables": {name: None for name in _REPORT_TABLES},
        "missing_tables": list(_REPORT_TABLES), "extra_tables_count": 0,
        "buckets": [], "buckets_total": 0, "buckets_truncated": False,
        "cooldowns": [], "cooldowns_total": 0, "cooldowns_active": 0,
        "cooldowns_active_partial": False,
        "cooldowns_truncated": False, "minute_events_last_minute": None,
        "corrupt_rows": 0, "error": None, "read_only": True,
        "creates_nothing": True, "spend_gbp": 0.0,
    }
    if out_path_error:
        out.update(db_kind="unreadable", error="no quota database path given")
        return out
    try:
        marker_info = os.lstat(path.parent / MARKER)
    except OSError:
        marker_info = None
    if marker_info is not None:
        if stat.S_ISREG(marker_info.st_mode) and marker_info.st_nlink == 1:
            out["marker_present"] = True
            out["marker_kind"] = "regular-file"
        elif stat.S_ISLNK(marker_info.st_mode):
            out["marker_kind"] = "symlink"
        else:
            out["marker_kind"] = "not-a-regular-file"
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        out["error"] = ("quota database is missing"
                        + (" but the initialised marker exists; counters may "
                           "have been lost" if out["marker_present"] else
                           "; nothing was created"))
        return out
    except OSError as exc:
        out.update(db_kind="unreadable",
                   error=f"quota database cannot be inspected ({type(exc).__name__})")
        return out
    out["db_exists"] = True
    out["db_size_bytes"] = info.st_size
    if stat.S_ISLNK(info.st_mode):
        out.update(db_kind="symlink",
                   error="quota database is a symlink; refusing to follow it")
        return out
    if not stat.S_ISREG(info.st_mode):
        out.update(db_kind="not-a-regular-file",
                   error="quota database is not a regular file; refusing to open it")
        return out
    if info.st_nlink != 1:
        out.update(db_kind="hardlink",
                   error="quota database is hardlinked; refusing to open it")
        return out
    out["db_kind"] = "regular-file"
    if info.st_size == 0:
        out["error"] = ("quota database is empty"
                        + (" but the initialised marker exists; counters may "
                           "have been lost" if out["marker_present"] else ""))
        return out
    try:
        wal_info = os.lstat(str(path) + "-wal")
    except OSError:
        wal_info = None
    # A symlink/FIFO WAL has lstat size 0 or path-length, not content size:
    # any non-regular sidecar, or a non-empty regular one, means immutable
    # reads could silently undercount.
    if wal_info is not None and (not stat.S_ISREG(wal_info.st_mode)
                                 or wal_info.st_size):
        out["error"] = ("quota database has a WAL sidecar; a "
                        "read-only report would undercount, so none was made")
        return out
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        out.update(db_kind="unreadable",
                   error=f"quota database cannot be opened ({type(exc).__name__})")
        return out
    try:
        pinned = os.fstat(fd)
        if not stat.S_ISREG(pinned.st_mode) or pinned.st_nlink != 1:
            out.update(db_kind="not-a-regular-file",
                       error="quota database changed while opening; refusing it")
            return out
        proc = f"/proc/self/fd/{fd}"
        if os.path.exists(proc):
            uri = f"file:{proc}?mode=ro&immutable=1"
        else:  # pragma: no cover - megacook is Linux-only, /proc is expected
            from urllib.parse import quote
            uri = f"file:{quote(str(path.absolute()))}?mode=ro&immutable=1"
        try:
            db = sqlite3.connect(uri, uri=True, timeout=5)
        except sqlite3.Error as exc:
            out["error"] = f"quota database unreadable ({type(exc).__name__})"
            return out
        try:
            _fill_store_report(db, out, stamp, limit)
        except sqlite3.Error as exc:
            out["error"] = (f"quota database unreadable or corrupt "
                            f"({type(exc).__name__}); counts may be partial")
        finally:
            db.close()
    finally:
        os.close(fd)
    return out


def _fill_store_report(db, out, stamp, limit):
    placeholders = ",".join("?" * len(_REPORT_TABLES))
    names = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        f"AND name IN ({placeholders})", _REPORT_TABLES)}
    out["missing_tables"] = [n for n in _REPORT_TABLES if n not in names]
    out["extra_tables_count"] = int(db.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
        f"AND name NOT LIKE 'sqlite_%' AND name NOT IN ({placeholders})",
        _REPORT_TABLES).fetchone()[0])
    for name in _REPORT_TABLES:
        if name in names:
            out["tables"][name] = int(
                db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
    if "minute_events" in names:
        out["minute_events_last_minute"] = int(db.execute(
            "SELECT COUNT(*) FROM minute_events WHERE "
            "typeof(ts) IN ('integer','real') AND ts>? AND ts<=?",
            (stamp - 60, stamp)).fetchone()[0])
    if "buckets" in names:
        out["buckets_total"] = out["tables"]["buckets"]
        rows = db.execute(
            "SELECT substr(key,1,257),"
            " CASE WHEN typeof(tokens) IN ('integer','real') THEN tokens END,"
            " CASE WHEN typeof(updated) IN ('integer','real') THEN updated END,"
            " CASE WHEN typeof(day_start) IN ('integer','real') THEN day_start END,"
            " CASE WHEN typeof(daily_used) IN ('integer','real') THEN daily_used END"
            " FROM buckets ORDER BY key LIMIT ?", (_REPORT_MAX_SCAN,)).fetchall()
        valid = 0
        for key, tokens, updated, day_start, daily_used in rows:
            nums = [_report_num(v) for v in (tokens, updated, day_start, daily_used)]
            name = _report_name(key, _REPORT_BUCKET_PREFIXES)
            if name is None or any(v is None for v in nums):
                out["corrupt_rows"] += 1
                continue
            valid += 1
            if len(out["buckets"]) < limit:
                out["buckets"].append({
                    "key": name, "tokens": nums[0], "updated": nums[1],
                    "day_start": nums[2], "daily_used": nums[3]})
        # Truncated means valid rows exist beyond the listing/scan window;
        # corrupt rows skipped inside the window are not truncation.
        out["buckets_truncated"] = (valid > len(out["buckets"])
                                    or out["buckets_total"] > len(rows))
    if "cooldowns" in names:
        out["cooldowns_total"] = out["tables"]["cooldowns"]
        rows = db.execute(
            "SELECT substr(provider,1,257),"
            " CASE WHEN typeof(until) IN ('integer','real') THEN until END,"
            " CASE WHEN typeof(failures) IN ('integer','real') THEN failures END"
            " FROM cooldowns ORDER BY provider LIMIT ?",
            (_REPORT_MAX_SCAN,)).fetchall()
        valid = 0
        for provider, until, failures in rows:
            name = _report_name(provider)
            until_num, failures_num = _report_num(until), _report_num(failures)
            if name is None or until_num is None or failures_num is None:
                out["corrupt_rows"] += 1
                continue
            valid += 1
            active = until_num > stamp
            out["cooldowns_active"] += int(active)
            if len(out["cooldowns"]) < limit:
                out["cooldowns"].append({
                    "provider": name, "until": until_num,
                    "failures": int(failures_num), "active": active})
        out["cooldowns_truncated"] = (valid > len(out["cooldowns"])
                                      or out["cooldowns_total"] > len(rows))
        # Active is counted over the scanned window only; say so when the
        # table is bigger than the window instead of undercounting silently.
        out["cooldowns_active_partial"] = out["cooldowns_total"] > len(rows)


def _render_store_report(out) -> str:
    lines = [f"store report: {out['db_kind']}"
             + (f", {out['db_size_bytes']} bytes" if out["db_size_bytes"] else "")
             + f", marker {'present' if out['marker_present'] else 'absent'}"
             + " (read-only, spend £0.00)"]
    if out["error"]:
        lines.append(f"error: {out['error']}")
    present = {k: v for k, v in out["tables"].items() if v is not None}
    lines.append("tables: " + (", ".join(f"{k}={v}" for k, v in present.items())
                               or "none"))
    if out["missing_tables"]:
        lines.append("missing tables: " + ", ".join(out["missing_tables"]))
    lines.append(f"buckets: {out['buckets_total']} total, "
                 f"{out['corrupt_rows']} corrupt rows counted, "
                 f"cooldowns active {out['cooldowns_active']}/"
                 f"{out['cooldowns_total']}")
    for bucket in out["buckets"]:
        lines.append(f"  {bucket['key']}: daily_used={bucket['daily_used']:g} "
                     f"tokens={bucket['tokens']:g}")
    for cool in out["cooldowns"]:
        if cool["active"]:
            lines.append(f"  cooldown {cool['provider']}: until "
                         f"{cool['until']:.0f} failures={cool['failures']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    """``python3 -m megacook.store report [--db P | --config P] [--json]``."""
    import argparse

    parser = argparse.ArgumentParser(prog="python3 -m megacook.store")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser(
        "report", help="read-only inventory of persisted quota state; "
                       "creates/sends/spends nothing")
    group = rep.add_mutually_exclusive_group()
    group.add_argument("--db", default=None, help="quota database path")
    group.add_argument("--config", default=None,
                       help="config file locating the state dir "
                            "(default: discovered config)")
    rep.add_argument("--limit", type=int, default=100,
                     help="max buckets/cooldowns listed (clamped 1..512)")
    rep.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)
    if args.db:
        db_path = Path(args.db).expanduser()
    else:
        from .config import ConfigError, load
        try:
            db_path = state_dir(load(args.config)) / "megacook.sqlite3"
        except (ConfigError, OSError, ValueError) as exc:
            print(f"store report: cannot locate quota database "
                  f"({type(exc).__name__})", file=sys.stderr)
            return 2
    out = store_report(db_path, limit=args.limit)
    print(json.dumps(out, indent=2, sort_keys=True) if args.json
          else _render_store_report(out))
    return 1 if out["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
