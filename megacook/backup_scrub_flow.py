"""Backup integrity scrub schedule: an offline planner.

:mod:`megacook.backup` writes a ``SHA256SUMS`` manifest per snapshot and
``verify()`` re-checks one snapshot (the newest by default), but nothing
ever re-reads the older snapshots: bit rot in a month-old backup is only
discovered on the day it is the last one left.  ``list_backups`` even
hides corrupt snapshots entirely, and legacy manifest-less snapshots are
treated as good.  This module plans the missing scrub:

* the newest usable backup is always scheduled first (it is the one a
  restore would reach for), even under live load;
* then oldest-unverified first, then stale verifications, so coverage
  converges to 100% instead of re-checking the same recent snapshots;
* a per-window I/O budget shrinks with live load and pauses non-newest
  scrubbing entirely under heavy load; a backup too large for the
  remaining budget is sampled (a rotating window of bytes, honestly
  flagged as not completing verification) rather than skipped forever;
* corrupt backups are quarantined, never deleted, and never scheduled
  or counted as coverage;
* a backup whose expected checksum is unknown/malformed (e.g. a legacy
  manifest-less snapshot) is flagged unverifiable -- a self-reported
  hash proves nothing -- and never counted as verified.

Offline planner only: inputs are ids, timestamps, sizes and hashes;
outputs are counts, hash prefixes and a schedule.  No filesystem,
network, process or secret access, and error messages never echo
caller-supplied values.
"""
from __future__ import annotations

import hashlib
import math
import re

MAX_BACKUPS = 100_000
MAX_SIZE_BYTES = 1 << 62
CLOCK_SKEW_SECONDS = 300.0
LOAD_PAUSE_THRESHOLD = 0.9
DEFAULT_REVERIFY_AFTER_SECONDS = 7 * 86400.0
DEFAULT_SAMPLE_FRACTION = 0.25
DEFAULT_MIN_SAMPLE_BYTES = 4096

_CHECKSUM_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_KNOWN_FIELDS = ("id", "created_at", "size_bytes", "checksum",
                 "last_verified_at", "last_result")


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalise_checksum(value):
    """Lowercase 64-hex digest, or None when unknown/malformed."""
    if isinstance(value, str) and _CHECKSUM_RE.match(value.strip()):
        return value.strip().lower()
    return None


def classify_observation(expected, observed) -> str:
    """``ok`` / ``corrupt`` / ``unverifiable`` for one scrub read.

    Unknown expected checksum is unverifiable whatever was observed;
    a missing/malformed observation is a read failure (unverifiable),
    not proof of corruption.
    """
    expected = _normalise_checksum(expected)
    observed = _normalise_checksum(observed)
    if expected is None or observed is None:
        return "unverifiable"
    return "ok" if observed == expected else "corrupt"


def _validate_records(backups, now):
    if not isinstance(backups, (list, tuple)):
        raise ValueError("backups must be a list of records")
    if len(backups) > MAX_BACKUPS:
        raise ValueError("too many backup records")
    records = []
    seen = set()
    for index, raw in enumerate(backups):
        # Generic messages only: a planted value must never be echoed.
        def bad(field):
            raise ValueError(f"backup record {index}: invalid {field}")
        if not isinstance(raw, dict):
            bad("record")
        rid = raw.get("id")
        if (not isinstance(rid, str) or not rid.strip()
                or len(rid) > 256
                or any(ord(c) < 32 or ord(c) == 127 for c in rid)):
            bad("id")
        if rid in seen:
            raise ValueError(f"backup record {index}: duplicate id")
        seen.add(rid)
        created = raw.get("created_at")
        if not _is_number(created) or created < 0:
            bad("created_at")
        if created > now + CLOCK_SKEW_SECONDS:
            # A future-dated snapshot would hijack newest-first forever.
            bad("created_at")
        size = raw.get("size_bytes")
        if not _is_int(size) or size < 0 or size > MAX_SIZE_BYTES:
            bad("size_bytes")
        verified = raw.get("last_verified_at")
        if verified is not None:
            if not _is_number(verified) or verified < 0:
                bad("last_verified_at")
            if verified > now + CLOCK_SKEW_SECONDS:
                bad("last_verified_at")
        result = raw.get("last_result")
        if result not in (None, "ok", "corrupt"):
            bad("last_result")
        records.append({
            "id": rid,
            "created_at": float(created),
            "size_bytes": size,
            "checksum": _normalise_checksum(raw.get("checksum")),
            "last_verified_at": (None if verified is None
                                 else float(verified)),
            "last_result": result,
        })
    return records


def _validate_now(now):
    if not _is_number(now) or now < 0:
        raise ValueError("now must be a finite non-negative number")
    return float(now)


def _is_verified_ok(record) -> bool:
    return (record["last_result"] == "ok"
            and record["last_verified_at"] is not None
            and record["last_verified_at"] >= record["created_at"])


def _sample_offset(record_id, size, sample_bytes, now, window_seconds):
    if sample_bytes >= size:
        return 0
    seed = int.from_bytes(
        hashlib.sha256(record_id.encode("utf-8")).digest()[:8], "big")
    epoch = int(now // window_seconds)
    return (seed + epoch * sample_bytes) % (size - sample_bytes + 1)


def plan_scrub(backups, *, now, budget_bytes, live_load=0.0,
               window_seconds=3600.0,
               reverify_after_seconds=DEFAULT_REVERIFY_AFTER_SECONDS,
               sample_fraction=DEFAULT_SAMPLE_FRACTION,
               min_sample_bytes=DEFAULT_MIN_SAMPLE_BYTES,
               max_items=None) -> dict:
    """Plan one scrub window.  Pure: no I/O, input never mutated.

    ``budget_bytes`` is the hard per-window read cap; the effective
    budget for non-newest work is ``budget_bytes * (1 - live_load)``
    and drops to zero at ``live_load >= 0.9``.  The newest usable
    backup is always first and may exceed the effective (never the
    hard) budget; if it exceeds even that it is sampled first.
    """
    now = _validate_now(now)
    if not _is_int(budget_bytes) or not 0 < budget_bytes <= MAX_SIZE_BYTES:
        raise ValueError("budget_bytes must be a positive int")
    if not _is_number(live_load) or not 0.0 <= live_load <= 1.0:
        raise ValueError("live_load must be a number in [0, 1]")
    if not _is_number(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if not _is_number(reverify_after_seconds) or reverify_after_seconds < 0:
        raise ValueError("reverify_after_seconds must be non-negative")
    if not _is_number(sample_fraction) or not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")
    if not _is_int(min_sample_bytes) or min_sample_bytes < 1:
        raise ValueError("min_sample_bytes must be a positive int")
    if max_items is not None and (not _is_int(max_items) or max_items < 1):
        raise ValueError("max_items must be a positive int or None")

    records = _validate_records(backups, now)

    quarantine, unverifiable, eligible = [], [], []
    for record in records:
        if record["last_result"] == "corrupt" or record["size_bytes"] == 0:
            quarantine.append({
                "id": record["id"], "action": "quarantine",
                "delete": False,
                "reason": ("corrupt" if record["last_result"] == "corrupt"
                           else "empty_backup")})
        elif record["checksum"] is None:
            unverifiable.append({
                "id": record["id"], "action": "flag_unverifiable",
                "delete": False, "reason": "unknown_checksum"})
        else:
            eligible.append(record)
    # Newest first in the quarantine/unverifiable lists too: a corrupt
    # newest backup is the most urgent thing on the page.
    by_newest = {r["id"]: r["created_at"] for r in records}
    quarantine.sort(key=lambda q: (-by_newest[q["id"]], q["id"]))
    unverifiable.sort(key=lambda u: (-by_newest[u["id"]], u["id"]))

    load_paused = live_load >= LOAD_PAUSE_THRESHOLD
    effective = 0 if load_paused else int(budget_bytes * (1.0 - live_load))

    ordered = []  # (record, reason)
    newest_id = None
    if eligible:
        newest = max(eligible, key=lambda r: (r["created_at"], r["id"]))
        newest_id = newest["id"]
        ordered.append((newest, "newest"))
        rest = [r for r in eligible if r is not newest]
        unverified = sorted(
            (r for r in rest if not _is_verified_ok(r)),
            key=lambda r: (r["created_at"], r["id"]))
        stale = sorted(
            (r for r in rest if _is_verified_ok(r)
             and now - r["last_verified_at"] >= reverify_after_seconds),
            key=lambda r: (r["last_verified_at"], r["id"]))
        ordered += [(r, "unverified") for r in unverified]
        ordered += [(r, "stale") for r in stale]

    schedule, deferred = [], []
    planned = 0
    remaining = effective
    for position, (record, reason) in enumerate(ordered):
        size = record["size_bytes"]
        if max_items is not None and len(schedule) >= max_items:
            deferred.append({"id": record["id"], "reason": reason,
                             "size_bytes": size})
            continue
        if position == 0:
            # Newest: mandatory, hard budget is the only cap.
            read = min(size, budget_bytes)
        elif size <= remaining:
            read = size
        else:
            cap = max(1, math.ceil(size * sample_fraction))
            read = min(remaining, cap)
            if read < min(min_sample_bytes, size):
                deferred.append({"id": record["id"], "reason": reason,
                                 "size_bytes": size})
                continue
        mode = "full" if read >= size else "sample"
        schedule.append({
            "id": record["id"], "reason": reason, "mode": mode,
            "bytes_to_read": read, "size_bytes": size,
            "sample_offset": (_sample_offset(record["id"], size, read,
                                             now, window_seconds)
                              if mode == "sample" else 0),
            "checksum_prefix": record["checksum"][:12],
            "completes_verification": mode == "full",
        })
        planned += read
        remaining = max(0, remaining - read)

    verified_ok = [r for r in eligible if _is_verified_ok(r)]
    corrupt_count = sum(1 for r in records
                        if r["last_result"] == "corrupt")
    # Denominator includes corrupt backups with a known checksum: 1 good
    # + 1 corrupt is 50% coverage, never a reassuring 100%.
    verifiable_count = len(eligible) + sum(
        1 for r in records if r["last_result"] == "corrupt"
        and r["checksum"] is not None and r["size_bytes"] > 0)
    unverified_count = len(eligible) - len(verified_ok)
    remaining_bytes = sum(r["size_bytes"] for r in eligible
                          if not _is_verified_ok(r))
    if remaining_bytes == 0:
        projected_windows = 0
    elif effective > 0:
        projected_windows = math.ceil(remaining_bytes / effective)
    else:
        projected_windows = None
    coverage = {
        "total": len(records),
        "verifiable": verifiable_count,
        "verified_ok": len(verified_ok),
        "unverified": unverified_count,
        "corrupt": corrupt_count,
        "quarantined": len(quarantine),
        "unverifiable": len(unverifiable),
        "coverage_pct": (round(100.0 * len(verified_ok) / verifiable_count, 2)
                         if verifiable_count else None),
        "verified_bytes": sum(r["size_bytes"] for r in verified_ok),
        "verifiable_bytes": sum(r["size_bytes"] for r in eligible),
        "remaining_bytes": remaining_bytes,
        "projected_windows": projected_windows,
        "projected_seconds": (None if projected_windows is None
                              else projected_windows * window_seconds),
        "stalled": projected_windows is None,
    }
    return {
        "ok": not quarantine and not unverifiable,
        "now": now,
        "budget_bytes": budget_bytes,
        "live_load": float(live_load),
        "effective_budget_bytes": effective,
        "planned_bytes": planned,
        "over_effective_budget": planned > effective,
        "load_paused": load_paused,
        "newest_id": newest_id,
        "schedule": schedule,
        "deferred": deferred,
        "quarantine": quarantine,
        "unverifiable": unverifiable,
        "coverage": coverage,
    }


def apply_scrub_results(backups, results, *, now) -> dict:
    """Fold observed checksums back into records.  Never deletes.

    ``results`` maps backup id -> observed checksum (or None for a read
    failure).  Corrupt records are returned in ``quarantine`` with
    ``delete: False``; unknown-checksum and read-failure records are
    flagged unverifiable and left unmarked, never counted as corrupt
    or verified.  Only known fields survive into the returned records,
    so stray secret-bearing fields are dropped, not propagated.
    """
    now = _validate_now(now)
    records = _validate_records(backups, now)
    if not isinstance(results, dict):
        raise ValueError("results must be a mapping of id to checksum")
    known = {r["id"] for r in records}
    for rid in results:
        if rid not in known:
            raise ValueError("results contain an unknown backup id")

    verified, corrupt, quarantine, unverifiable = [], [], [], []
    for record in records:
        if record["id"] not in results:
            continue
        if record["size_bytes"] == 0:
            corrupt.append(record["id"])
            quarantine.append({"id": record["id"], "action": "quarantine",
                               "delete": False, "reason": "empty_backup"})
            continue
        verdict = classify_observation(record["checksum"],
                                       results[record["id"]])
        if verdict == "ok":
            record["last_result"] = "ok"
            record["last_verified_at"] = now
            verified.append(record["id"])
        elif verdict == "corrupt":
            record["last_result"] = "corrupt"
            record["last_verified_at"] = now
            corrupt.append(record["id"])
            quarantine.append({"id": record["id"], "action": "quarantine",
                               "delete": False, "reason": "corrupt"})
        else:
            unverifiable.append({
                "id": record["id"], "action": "flag_unverifiable",
                "delete": False,
                "reason": ("unknown_checksum" if record["checksum"] is None
                           else "read_failure")})
    return {
        "records": [{field: r[field] for field in _KNOWN_FIELDS}
                    for r in records],
        "verified": verified,
        "corrupt": corrupt,
        "quarantine": quarantine,
        "unverifiable": unverifiable,
        "counts": {"total": len(records), "verified": len(verified),
                   "corrupt": len(corrupt),
                   "unverifiable": len(unverifiable)},
    }
