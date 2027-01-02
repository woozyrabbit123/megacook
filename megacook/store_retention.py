"""Offline retention plan for store history rows. Deletes nothing.

Composes three existing pieces that previously never met:

* store history/stats (``events``/``usage``/``tasks``/... rows plus the
  ``usage_summary``/``task_summary``/``rate_limit_summary`` aggregates),
* the backup keep policy (``backup.keep`` snapshots; rows newer than the
  newest retained snapshot are not backed up yet and are never candidates),
* privacy classification (``privacy.content_private`` /
  ``local_only_private`` on row text, in memory only) so private rows are
  flagged for earlier pruning than public ones.

The result is a dry-run plan: keep/prune candidates by age and per-table
count, estimated rows/bytes reclaimed, and warnings.  Row content is never
copied into the plan (only table, numeric id, timestamp, size estimate,
classification and reason codes), nothing is deleted, no quota/cooldown/
kill-switch state is touched, and no network or paid service is used.
Actually pruning remains a separate, owner-approved operation; SQLite page
reclamation would additionally need a VACUUM, so byte figures are estimates.
"""
from __future__ import annotations

import math
import itertools
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import quote

from . import backup as _backup
from .privacy import content_private, local_only_private

MAX_SCAN_ROWS = 250_000        # hard cap on rows examined per plan
MAX_CANDIDATES_LISTED = 1_000  # candidate detail listed; totals stay exact
MAX_ROW_BYTES = 1 << 40        # per-row size clamp for hostile magnitudes
MAX_TEXT_SCAN = 100_000        # chars of row text privacy-scanned
CLOCK_SKEW_SECONDS = 300.0     # timestamps further ahead are corrupt
DEFAULT_MAX_AGE_SECONDS = 30 * 86400.0
DEFAULT_PRIVATE_MAX_AGE_SECONDS = 7 * 86400.0

_TABLE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_TEXT_FIELDS = ("error", "text", "content", "message", "reasons", "role")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _policy_seconds(name, value, *, allow_zero=False):
    number = _finite_number(value)
    if number is None or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'non-negative' if allow_zero else 'positive'} number")
    return number


def _clean_table(value):
    if isinstance(value, str) and _TABLE_RE.match(value):
        return value
    return "other"


def _row_bytes(row):
    for field in ("bytes", "size_bytes", "estimated_bytes"):
        if field in row:
            number = _finite_number(row[field])
            if number is None or number < 0:
                return 0, False
            return int(min(number, MAX_ROW_BYTES)), True
    return 0, False


def _is_private(row, cfg):
    """Privacy classification for one row; text is scanned, never retained."""
    if row.get("private") is True:
        return True
    for field in ("classification", "trust"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            # Any label that is not explicitly public fails closed.
            if value.strip().lower() not in ("public", "0", "false", "no"):
                return True
        elif value is not None and not isinstance(value, str):
            return True
    for field in _TEXT_FIELDS:
        value = row.get(field)
        if value is not None and not isinstance(value, str):
            return True  # unclassifiable shape: fail closed
        if not value:
            continue
        if len(value) > MAX_TEXT_SCAN:
            return True  # cannot fully scan: fail closed
        body = {"messages": [{"role": "user", "content": value}]}
        try:
            if content_private(body, cfg) or local_only_private(body, cfg):
                return True
        except Exception:  # noqa: BLE001 - unclassifiable text counts private
            return True
    return False


def _backup_policy(cfg, snapshots, now, warnings):
    keep = 14
    if isinstance(cfg, dict):
        raw = (cfg.get("backup") or {}).get("keep") if isinstance(cfg.get("backup"), dict) else None
        if isinstance(raw, int) and not isinstance(raw, bool):
            keep = min(max(raw, 1), 365)
        elif raw is not None:
            keep = 1
            warnings.append("backup.keep invalid; assuming keep=1")
    if snapshots is None:
        warnings.append("backup snapshots not checked; backup protection not applied")
        return {"keep": keep, "checked": False, "snapshots_considered": 0,
                "snapshots_retained": 0, "snapshot_prune_candidates": 0,
                "newest_kept_snapshot_at": None, "oldest_kept_snapshot_at": None}
    valid = []
    corrupt = 0
    for snap in itertools.islice(snapshots, 10_000):
        ts = _finite_number(snap)
        if ts is None or ts <= 0 or ts > now + CLOCK_SKEW_SECONDS:
            corrupt += 1
        else:
            valid.append(ts)
    if corrupt:
        warnings.append(f"ignored {corrupt} corrupt backup snapshot timestamp(s)")
    valid.sort()
    retained = valid[-keep:]
    if not valid:
        warnings.append("no valid backup snapshots; take a backup before pruning")
    return {"keep": keep, "checked": True, "snapshots_considered": len(valid),
            "snapshots_retained": len(retained),
            "snapshot_prune_candidates": len(valid) - len(retained),
            "newest_kept_snapshot_at": retained[-1] if retained else None,
            "oldest_kept_snapshot_at": retained[0] if retained else None}


def _clean_stats(store_stats):
    out = {}
    if not isinstance(store_stats, dict):
        return out
    for key, value in list(store_stats.items())[:64]:
        if not isinstance(key, str) or not _TABLE_RE.match(key):
            continue
        number = _finite_number(value)
        if number is None or number < 0:
            continue
        out[key] = int(min(number, MAX_ROW_BYTES)) if number == int(number) else round(number, 4)
    return out


def plan_retention(rows, cfg=None, *, now=None,
                   max_age_seconds=DEFAULT_MAX_AGE_SECONDS,
                   private_max_age_seconds=DEFAULT_PRIVATE_MAX_AGE_SECONDS,
                   max_rows_per_table=None, backup_snapshots=None,
                   store_stats=None):
    """Build a dry-run retention plan over row metadata dicts.

    Each row: ``table``, optional numeric ``id``, ``ts`` (epoch seconds),
    optional ``bytes`` estimate, optional ``classification``/``private``
    label and optional text (``error``/``text``/...) used only for privacy
    classification and never echoed.  A row is a prune candidate when it is
    older than ``max_age_seconds`` (``private_max_age_seconds`` if private)
    or beyond the newest ``max_rows_per_table`` rows of its table -- unless
    it is the newest row of its table, newer than the newest retained
    backup snapshot (not backed up yet), or its timestamp is corrupt/future.
    Those are always kept.  Deletes nothing.
    """
    if now is None:
        now = time.time()
    now = _policy_seconds("now", now)
    max_age = _policy_seconds("max_age_seconds", max_age_seconds)
    private_max_age = _policy_seconds("private_max_age_seconds",
                                      private_max_age_seconds, allow_zero=True)
    if private_max_age > max_age:
        raise ValueError("private_max_age_seconds must not exceed max_age_seconds")
    if max_rows_per_table is not None and (
            isinstance(max_rows_per_table, bool)
            or not isinstance(max_rows_per_table, int) or max_rows_per_table < 0):
        raise ValueError("max_rows_per_table must be a non-negative int or None")
    privacy_cfg = cfg if isinstance(cfg, dict) else {}

    warnings = []
    backup = _backup_policy(cfg, backup_snapshots, now, warnings)
    newest_snapshot = backup["newest_kept_snapshot_at"]

    if rows is None or isinstance(rows, (str, bytes, dict)):
        raise TypeError("rows must be an iterable of row dicts")

    scanned = invalid = duplicates = corrupt_ts = unknown_bytes = 0
    truncated = False
    seen = set()
    valid = []  # dicts: table,id,ts,bytes,private,index
    for index, row in enumerate(rows):
        if scanned >= MAX_SCAN_ROWS:
            truncated = True
            break
        scanned += 1
        if not isinstance(row, dict):
            invalid += 1
            continue
        table = _clean_table(row.get("table"))
        rid = row.get("id")
        rid = rid if isinstance(rid, int) and not isinstance(rid, bool) else None
        if rid is not None:
            if (table, rid) in seen:
                duplicates += 1
                continue
            seen.add((table, rid))
        ts = _finite_number(row.get("ts", row.get("at", row.get("timestamp"))))
        if ts is None or ts <= 0 or ts > now + CLOCK_SKEW_SECONDS:
            corrupt_ts += 1
            valid.append({"table": table, "id": rid, "ts": None, "bytes": 0,
                          "private": _is_private(row, privacy_cfg), "index": index,
                          "corrupt": True})
            continue
        size, known = _row_bytes(row)
        if not known:
            unknown_bytes += 1
        valid.append({"table": table, "id": rid, "ts": ts, "bytes": size,
                      "private": _is_private(row, privacy_cfg), "index": index,
                      "corrupt": False})
    if truncated:
        warnings.append(f"scan capped at {MAX_SCAN_ROWS} rows; totals are partial")
    if corrupt_ts:
        warnings.append(f"{corrupt_ts} row(s) have corrupt/future timestamps; kept for review")
    if unknown_bytes:
        warnings.append(f"{unknown_bytes} row(s) have unknown size; byte estimate is a floor")

    # Newest valid row per table and per-table count rank (newest first).
    by_table_rows = {}
    for entry in valid:
        if not entry["corrupt"]:
            by_table_rows.setdefault(entry["table"], []).append(entry)
    newest_index = set()
    count_excess = set()
    for entries in by_table_rows.values():
        ordered = sorted(entries, key=lambda e: (e["ts"], e["id"] or 0, e["index"]),
                         reverse=True)
        newest_index.add(ordered[0]["index"])
        if max_rows_per_table is not None:
            for entry in ordered[max_rows_per_table:]:
                count_excess.add(entry["index"])

    candidates = []
    by_table = {}
    keep_reasons = {}
    totals = {"rows": scanned, "keep": 0, "prune_candidates": 0,
              "private_rows": 0, "private_prune_candidates": 0,
              "backup_protected": 0, "corrupt_timestamps": corrupt_ts,
              "invalid_rows": invalid, "duplicate_rows": duplicates,
              "estimated_rows_reclaimed": 0, "estimated_bytes_reclaimed": 0}
    for entry in valid:
        table_stats = by_table.setdefault(entry["table"], {
            "rows": 0, "keep": 0, "prune_candidates": 0, "private_rows": 0,
            "estimated_bytes_reclaimed": 0})
        table_stats["rows"] += 1
        if entry["private"]:
            totals["private_rows"] += 1
            table_stats["private_rows"] += 1
        reasons = []
        keep_reason = None
        if entry["corrupt"]:
            keep_reason = "corrupt_timestamp"
        elif entry["ts"] > now:
            keep_reason = "future_timestamp"
        elif entry["index"] in newest_index:
            keep_reason = "newest_in_table"
        elif newest_snapshot is not None and entry["ts"] > newest_snapshot:
            keep_reason = "backup_protected"
            totals["backup_protected"] += 1
        else:
            age = now - entry["ts"]
            if entry["private"] and age > private_max_age:
                reasons.append("private_age")
            elif age > max_age:
                reasons.append("age")
            if entry["index"] in count_excess:
                reasons.append("count")
            if not reasons:
                keep_reason = "within_policy"
        if keep_reason is not None:
            totals["keep"] += 1
            table_stats["keep"] += 1
            keep_reasons[keep_reason] = keep_reasons.get(keep_reason, 0) + 1
            continue
        totals["prune_candidates"] += 1
        totals["estimated_rows_reclaimed"] += 1
        totals["estimated_bytes_reclaimed"] = min(
            totals["estimated_bytes_reclaimed"] + entry["bytes"], MAX_ROW_BYTES * 1000)
        table_stats["prune_candidates"] += 1
        table_stats["estimated_bytes_reclaimed"] = min(
            table_stats["estimated_bytes_reclaimed"] + entry["bytes"],
            MAX_ROW_BYTES * 1000)
        if entry["private"]:
            totals["private_prune_candidates"] += 1
        candidates.append({
            "table": entry["table"], "id": entry["id"], "ts": entry["ts"],
            "age_seconds": round(now - entry["ts"], 3), "bytes": entry["bytes"],
            "classification": "private" if entry["private"] else "public",
            "reasons": reasons})
    # Invalid/duplicate entries are kept (never pruned sight-unseen).
    totals["keep"] += invalid + duplicates
    if invalid or duplicates:
        keep_reasons["invalid_or_duplicate"] = invalid + duplicates

    candidates.sort(key=lambda c: (c["ts"], c["table"], c["id"] or 0))
    listed = candidates[:MAX_CANDIDATES_LISTED]
    return {
        "generated_at": now,
        "deletes_nothing": True,
        "content_withheld": True,
        "policy": {"max_age_seconds": max_age,
                   "private_max_age_seconds": private_max_age,
                   "max_rows_per_table": max_rows_per_table},
        "backup": backup,
        "store_stats": _clean_stats(store_stats),
        "totals": totals,
        "by_table": dict(sorted(by_table.items())),
        "keep_reasons": keep_reasons,
        "candidates": listed,
        "candidates_truncated": len(candidates) > len(listed),
        "truncated": truncated,
        "warnings": warnings[:20],
        "next_action": ("review candidates, take/verify a backup, then prune "
                        "with a separate owner-approved operation"
                        if totals["prune_candidates"] else
                        "nothing to prune under this policy"),
    }


# History tables read by plan_from_store: (id expr, ts col, text col or None,
# byte-estimate SQL).  Only metadata + classifiable text is selected; hashes,
# task ids and quota/cooldown state are never read.
_HISTORY_TABLES = {
    "events": ("id", "ts", "error", "64 + length(coalesce(error,''))"),
    "usage": ("id", "ts", None, "96"),
    "tasks": ("rowid", "ts", "role", "64 + length(coalesce(role,''))"),
    "task_requests": ("id", "ts", None, "64"),
    "prefix_changes": ("id", "ts", "reasons", "64 + length(coalesce(reasons,''))"),
    "rate_limits": ("id", "ts", "retry_after", "64 + length(coalesce(retry_after,''))"),
    "minute_events": ("rowid", "ts", "bucket", "48 + length(coalesce(bucket,''))"),
}
_PER_TABLE_LIMIT = 30_000


def _store_stats(store, warnings):
    stats = {}
    for prefix, method in (("usage", "usage_summary"), ("task", "task_summary"),
                           ("rate_limit", "rate_limit_summary"),
                           ("prefix", "prefix_summary"),
                           ("structured", "structured_summary")):
        fn = getattr(store, method, None)
        if not callable(fn):
            continue
        try:
            summary = fn()
        except Exception:  # noqa: BLE001 - stats are context, never fatal
            warnings.append(f"{method} unavailable; stats partial")
            continue
        if isinstance(summary, dict):
            for key, value in summary.items():
                if isinstance(key, str) and _finite_number(value) is not None:
                    stats[f"{prefix}_{key}"] = value
    return stats


def plan_from_store(store, cfg=None, *, backup_snapshots=None, **policy):
    """Retention plan over a live Store's history, read-only.

    Opens the database ``mode=ro`` and selects only row metadata (plus text
    classified in memory and withheld from the plan).  Backup snapshots come
    from ``backup.list_backups(cfg)`` unless timestamps are supplied.
    """
    cfg = cfg if isinstance(cfg, dict) else getattr(store, "cfg", None)
    warnings = []
    if backup_snapshots is None and isinstance(cfg, dict):
        try:
            backup_snapshots = [p.stat().st_mtime for p in _backup.list_backups(cfg)]
        except Exception:  # noqa: BLE001 - unreadable backups: say so, plan on
            warnings.append("backup snapshots unreadable; backup protection not applied")
            backup_snapshots = None
    rows = []
    path = Path(getattr(store, "path", ""))
    try:
        conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        conn = None
    if conn is None:
        warnings.append("store database unreadable; plan covers no rows")
    else:
        try:
            present = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            for table, (id_expr, ts_col, text_col, size_sql) in _HISTORY_TABLES.items():
                if table not in present:
                    continue
                text_sql = text_col if text_col else "NULL"
                fetched = conn.execute(
                    f"SELECT {id_expr}, {ts_col}, {text_sql}, {size_sql} "
                    f"FROM {table} ORDER BY {id_expr} LIMIT ?",
                    (_PER_TABLE_LIMIT + 1,)).fetchall()
                if len(fetched) > _PER_TABLE_LIMIT:
                    warnings.append(f"{table} scan capped at {_PER_TABLE_LIMIT} rows")
                    fetched = fetched[:_PER_TABLE_LIMIT]
                for rid, ts, text, size in fetched:
                    row = {"table": table, "id": rid, "ts": ts, "bytes": size}
                    if isinstance(text, str) and text:
                        row["error"] = text
                    rows.append(row)
        except sqlite3.Error:
            warnings.append("store history unreadable; plan may be partial")
        finally:
            conn.close()
    plan = plan_retention(rows, cfg=cfg, backup_snapshots=backup_snapshots,
                          store_stats=_store_stats(store, warnings), **policy)
    plan["warnings"] = (warnings + plan["warnings"])[:20]
    try:
        plan["store_bytes"] = path.stat().st_size
    except OSError:
        plan["store_bytes"] = None
    return plan


def render_plan(plan):
    """Short human summary of a plan; contains no row content."""
    totals = plan.get("totals") or {}
    backup = plan.get("backup") or {}
    lines = [
        "store retention plan (dry run, deletes nothing, content withheld)",
        f"rows={totals.get('rows', 0)} keep={totals.get('keep', 0)} "
        f"prune_candidates={totals.get('prune_candidates', 0)} "
        f"private_candidates={totals.get('private_prune_candidates', 0)}",
        f"estimated reclaim: {totals.get('estimated_rows_reclaimed', 0)} rows, "
        f"{totals.get('estimated_bytes_reclaimed', 0)} bytes (estimate; VACUUM needed)",
        f"backup keep={backup.get('keep')} retained={backup.get('snapshots_retained')} "
        f"snapshot_prune_candidates={backup.get('snapshot_prune_candidates')} "
        f"backup_protected_rows={totals.get('backup_protected', 0)}",
    ]
    for table, stats in (plan.get("by_table") or {}).items():
        lines.append(f"  {table}: rows={stats['rows']} keep={stats['keep']} "
                     f"candidates={stats['prune_candidates']}")
    for warning in plan.get("warnings") or []:
        lines.append(f"warning: {warning}")
    lines.append(f"next: {plan.get('next_action', '')}")
    return "\n".join(lines)
