"""Offline data-subject export / erasure planner (advisory only).

megacook keeps one submitter's data in several places with different
shapes: remote-queue jobs (:mod:`megacook.remote_queue`, ``id`` /
``state`` / ``lease`` / ``meta``), response-cache entries
(:mod:`megacook.cache`, ``key`` / ``value`` / ``expires``), store rows
(:mod:`megacook.store`, ``id`` / ``table``), worker checkpoints
(:mod:`megacook.worker_checkpoint`, ``job_id`` / ``status`` /
``prompt_sha256`` / ``owner_alive``) and backups
(:mod:`megacook.backup`, snapshots that cannot be selectively erased).

Answering "what do we hold for submitter X, and in what order would it
be erased?" previously meant eyeballing each store by hand, with the
prompt/answer text right there in the records.  This module composes
plain-dict records from all of those shapes into one plan:

* an **export manifest** -- counts, SHA-256 hashes, sizes and locations
  grouped by kind, and
* an **erasure order** -- queue first (so nothing re-creates the data),
  then cache, store, checkpoints, and backups last flagged
  ``expire_only`` (they are never selectively erased, only aged out).

Safety properties, by construction:

* **No content ever.**  Only an allowlist of metadata fields is read
  out; prompt/answer/content/value text contributes only its byte
  length and hash.  Ids, locations, states and store names that do not
  match a strict safe pattern are replaced by hash fingerprints, so a
  hostile record cannot smuggle text into the plan through any field.
* **Live leases are held, not erased.**  A leased queue job or running
  checkpoint is listed under ``held`` with its retry time; a lease with
  no expiry is held fail-closed.
* **Other submitters are untouched** and unlisted (only an aggregate
  count is reported).  A record id claimed by two submitters, or also
  present unattributed, is held as ambiguous.
* **Never claims full erasure.**  Unknown stores, unattributed
  records, held leases and expire-only backups all make the verdict
  ``incomplete``; even a clean plan is only
  ``complete_for_known_stores_advisory_only`` with
  ``full_erasure_claimed`` always ``False``.  Nothing here deletes,
  exports or sends anything -- it only plans, offline, at £0.

CLI::

    python3 -m megacook.data_subject_flow [--submitter ID] [--now TS]
        [--strict] records.json

where ``records.json`` is ``{"submitter_id": ..., "records": [...]}``,
a bare record list, or a ``{store: [records]}`` mapping.  ``--strict``
exits 3 when the verdict is incomplete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_RECORDS = 100_000
MAX_SUBMITTER_LEN = 128

# Erasure phase order: queue first so no pending/leased job can
# re-create cache/store/checkpoint copies while erasure proceeds;
# backups last because they only expire.
KIND_ORDER = ("remote_queue", "cache", "store", "checkpoint", "backup")
KNOWN_KINDS = frozenset(KIND_ORDER)
_KIND_ALIASES = {
    "queue": "remote_queue", "remote-queue": "remote_queue",
    "jobs": "remote_queue", "job": "remote_queue",
    "response_cache": "cache", "response-cache": "cache",
    "checkpoints": "checkpoint", "worker_checkpoint": "checkpoint",
    "worker-checkpoint": "checkpoint",
    "backups": "backup", "snapshot": "backup", "snapshots": "backup",
    "db": "store", "database": "store", "sqlite": "store",
}
_ACTIVE_STATES = frozenset({"leased", "running", "claimed"})
_KNOWN_STATES = frozenset({
    "pending", "leased", "done", "failed", "claimed", "running",
    "resumable", "cached", "stored", "active", "expired", "complete",
    "completed", "cancelled", "canceled",
})
_SUBMITTER_FIELDS = ("submitter_id", "submitter", "subject_id",
                     "data_subject_id", "owner_id")
_ID_FIELDS = ("id", "record_id", "job_id", "key", "cache_key",
              "checkpoint_key", "name")
# Fields whose *text* must never be echoed: only length + hash are used.
_CONTENT_FIELDS = ("prompt", "answer", "content", "text", "value",
                   "body", "result", "messages", "events", "record")
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SAFE_LOCATION_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*\Z")
_SAFE_KIND_RE = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_HEX_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
_ISO_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\Z")

_REASON_ORDER = ("unknown_store", "unattributed_records",
                 "ambiguous_attribution", "live_lease_held",
                 "unknown_state_held", "backup_expire_only")


def _fingerprint(text):
    return hashlib.sha256(str(text).encode("utf-8", "replace")).hexdigest()


def _safe_id(value):
    if isinstance(value, str) and _SAFE_ID_RE.match(value) \
            and ".." not in value:
        return value
    return None


def _normalise_kind(value):
    if not isinstance(value, str) or not value.strip():
        return "unknown_store"
    kind = value.strip().lower()
    kind = _KIND_ALIASES.get(kind, kind)
    if kind in KNOWN_KINDS:
        return kind
    if _SAFE_KIND_RE.match(kind):
        return kind  # unknown store, name is safe to report
    return "unknown_store_" + _fingerprint(value)[:8]


def _submitter_of(record):
    for source in (record, record.get("meta"), record.get("job")):
        if isinstance(source, dict):
            for field in _SUBMITTER_FIELDS:
                value = source.get(field)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return None


def _record_id(record, kind, submitter):
    for field in _ID_FIELDS:
        value = record.get(field)
        if value is None:
            continue
        safe = _safe_id(value) if isinstance(value, str) else None
        if safe:
            return safe, "provided"
        # Present but unsafe (or non-string): fingerprint, never echo.
        return "rec-" + _fingerprint(value)[:16], "fingerprinted"
    return "rec-" + _fingerprint(
        f"{kind}\0{submitter}\0{_content_hash(record)}")[:16], "generated"


def _content_items(record):
    return [(f, record[f]) for f in _CONTENT_FIELDS if f in record]


def _content_hash(record):
    items = _content_items(record)
    if not items:
        return None
    try:
        blob = json.dumps(dict(items), sort_keys=True, default=str)
    except (TypeError, ValueError):
        blob = repr(sorted(f for f, _ in items))
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()


def _hash_of(record, kind, record_id, submitter):
    for field in ("sha256", "hash", "digest", "prompt_sha256",
                  "content_sha256"):
        value = record.get(field)
        if isinstance(value, str) and _HEX_RE.match(value.strip()):
            return value.strip().lower(), "provided"
    computed = _content_hash(record)
    if computed:
        return computed, "computed"
    return _fingerprint(f"{kind}\0{record_id}\0{submitter}"), "computed"


def _size_of(record):
    for field in ("size_bytes", "bytes", "size"):
        value = record.get(field)
        if isinstance(value, int) and not isinstance(value, bool) \
                and 0 <= value <= 2 ** 63:
            return value, True
    total = 0
    seen = False
    for _field, value in _content_items(record):
        seen = True
        if isinstance(value, str):
            total += len(value.encode("utf-8", "replace"))
        elif isinstance(value, (bytes, bytearray)):
            total += len(value)
        else:
            try:
                total += len(json.dumps(value, sort_keys=True,
                                        default=str).encode())
            except (TypeError, ValueError):
                pass
    return total, seen


def _location_of(record, kind, record_id):
    for field in ("location", "path", "table", "directory"):
        value = record.get(field)
        if isinstance(value, str) and len(value) <= 200 \
                and _SAFE_LOCATION_RE.match(value) and ".." not in value:
            return value
        if value is not None:
            break  # present but unsafe: fall back, never echo it
    return f"{kind}/{record_id}"


def _state_of(record):
    for field in ("state", "status"):
        value = record.get(field)
        if value is None:
            continue
        if isinstance(value, str) and value.strip().lower() in _KNOWN_STATES:
            return value.strip().lower(), True
        return "unknown", False
    return None, True


def _ts(value):
    """Epoch seconds from a number or ISO-8601 string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if isinstance(value, str) and _ISO_RE.match(value.strip()):
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _lease_expiry(record):
    lease = record.get("lease")
    sources = [lease] if isinstance(lease, dict) else []
    sources.append(record)
    for source in sources:
        for field in ("lease_until_ts", "leased_until_ts",
                      "lease_expires_ts", "lease_until", "leased_until",
                      "lease_expires_at"):
            ts = _ts(source.get(field))
            if ts is not None:
                return ts
    return None


def _held_reason(record, kind, state, state_known, now):
    """(reason, retry_after_ts) if the record must be held, else None."""
    expiry = _lease_expiry(record)
    if record.get("live_lease") is True or record.get("leased") is True:
        return "live_lease", expiry
    if kind == "remote_queue" and state == "leased":
        if expiry is None or expiry > now:
            return "live_lease", expiry
        return None  # expired lease: the queue would reap it; erasable
    if kind == "checkpoint" and state in ("running", "claimed"):
        if record.get("owner_alive") is False:
            return None  # dead owner: resumable debris, erasable
        return "live_lease", expiry
    if state in _ACTIVE_STATES and expiry is not None and expiry > now:
        return "live_lease", expiry
    if not state_known and kind in ("remote_queue", "checkpoint"):
        return "unknown_state", None
    return None


def _flatten(records):
    """Accept a record list or a {store: [records]} mapping."""
    if isinstance(records, dict):
        flat = []
        for store, rows in records.items():
            if not isinstance(rows, (list, tuple)):
                raise ValueError("records mapping values must be lists")
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("each record must be an object")
                row = dict(row)
                row.setdefault("kind", store)
                flat.append(row)
        return flat
    if isinstance(records, (list, tuple)):
        for row in records:
            if not isinstance(row, dict):
                raise ValueError("each record must be an object")
        return list(records)
    raise ValueError("records must be a list or a store mapping")


def plan_data_subject_request(submitter_id, records, *, now=None):
    """Plan an export + erasure for one submitter. Advisory only.

    ``records`` is a list of plain dicts in any mix of the store /
    cache / remote_queue / checkpoint / backup shapes (each carrying a
    ``kind`` or ``store``), or a ``{store: [records]}`` mapping.
    Returns the manifest/plan dict described in the module docstring.
    Raises ``ValueError`` (with no input echoed) on malformed input.
    """
    if not isinstance(submitter_id, str) \
            or not submitter_id.strip() \
            or len(submitter_id.strip()) > MAX_SUBMITTER_LEN \
            or any(c.isspace() or ord(c) < 32 for c in submitter_id.strip()):
        raise ValueError("submitter_id must be a short non-empty token")
    submitter_id = submitter_id.strip()
    if now is None:
        now = time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now):
        raise ValueError("now must be a finite epoch timestamp")
    now = float(now)
    flat = _flatten(records)
    if len(flat) > MAX_RECORDS:
        raise ValueError("too many records")

    mine, other_count, unattributed = [], 0, 0
    other_keys, unattributed_keys = set(), set()
    for record in flat:
        kind = _normalise_kind(
            record.get("kind") or record.get("store")
            or record.get("source") or record.get("store_kind"))
        owner = _submitter_of(record)
        record_id, _src = _record_id(record, kind, owner)
        if owner is None:
            unattributed += 1
            unattributed_keys.add((kind, record_id))
        elif owner != submitter_id:
            other_count += 1
            other_keys.add((kind, record_id))
        else:
            mine.append((kind, record_id, record))

    # Group duplicates of the same record; the most restrictive copy
    # (held beats erasable, then larger size) represents the group.
    groups = {}
    for kind, record_id, record in mine:
        state, state_known = _state_of(record)
        held = _held_reason(record, kind, state, state_known, now)
        size, size_known = _size_of(record)
        digest, hash_source = _hash_of(record, kind, record_id,
                                       submitter_id)
        entry = {
            "record_id": record_id, "kind": kind,
            "location": _location_of(record, kind, record_id),
            "size_bytes": size, "size_known": size_known,
            "sha256": digest, "hash_source": hash_source,
            "state": state,
            "_held": held,
        }
        for field, out in (("created_at", "created_at"),
                           ("created_ts", "created_ts"),
                           ("updated_at", "updated_at"),
                           ("expires_at", "expires_at_ts"),
                           ("expires", "expires_at_ts")):
            ts = _ts(record.get(field))
            if ts is not None and out not in entry:
                entry[out] = ts
        key = (kind, record_id)
        existing = groups.get(key)
        if existing is None:
            groups[key] = entry
        else:
            # Merge duplicates restrictively: held wins, size is max.
            if existing["_held"] is None and held is not None:
                existing["_held"] = held
            if size > existing["size_bytes"]:
                existing["size_bytes"] = size
                existing["size_known"] = size_known
    duplicate_records = len(mine) - len(groups)

    reasons = set()
    unknown_stores = sorted({k for k, _ in groups if k not in KNOWN_KINDS})
    if unknown_stores:
        reasons.add("unknown_store")
    if unattributed:
        reasons.add("unattributed_records")

    def sort_key(entry):
        kind = entry["kind"]
        phase = KIND_ORDER.index(kind) if kind in KNOWN_KINDS \
            else len(KIND_ORDER)
        return phase, kind, entry["record_id"]

    entries = sorted(groups.values(), key=sort_key)
    steps, held_list = [], []
    for entry in entries:
        kind, record_id = entry["kind"], entry["record_id"]
        held = entry.pop("_held")
        if (kind, record_id) in other_keys \
                or (kind, record_id) in unattributed_keys:
            held = ("ambiguous_attribution", None)
            reasons.add("ambiguous_attribution")
        if kind not in KNOWN_KINDS and held is None:
            held = ("unknown_store", None)
        if held is not None:
            reason, retry = held
            if reason == "live_lease":
                reasons.add("live_lease_held")
            elif reason == "unknown_state":
                reasons.add("unknown_state_held")
            held_list.append({
                "kind": kind, "record_id": record_id,
                "location": entry["location"], "reason": reason,
                "retry_after_ts": retry,
            })
            continue
        if kind == "backup":
            reasons.add("backup_expire_only")
            steps.append({
                "seq": len(steps) + 1, "kind": kind,
                "record_id": record_id, "location": entry["location"],
                "action": "expire_only",
                "expires_at_ts": entry.get("expires_at_ts"),
                "sha256": entry["sha256"],
            })
        else:
            steps.append({
                "seq": len(steps) + 1, "kind": kind,
                "record_id": record_id, "location": entry["location"],
                "action": "erase", "sha256": entry["sha256"],
            })

    by_kind = {}
    for entry in entries:
        bucket = by_kind.setdefault(entry["kind"], {
            "count": 0, "bytes": 0, "record_ids": [], "locations": [],
            "hashes": []})
        bucket["count"] += 1
        bucket["bytes"] += entry["size_bytes"]
        bucket["record_ids"].append(entry["record_id"])
        bucket["locations"].append(entry["location"])
        bucket["hashes"].append(entry["sha256"])

    ordered_reasons = [r for r in _REASON_ORDER if r in reasons]
    verdict = "incomplete" if ordered_reasons else \
        "complete_for_known_stores_advisory_only"
    return {
        "submitter_id": submitter_id,
        "advisory_only": True,
        "full_erasure_claimed": False,
        "generated_at_ts": now,
        "export_manifest": {
            "total_records": len(entries),
            "total_bytes": sum(e["size_bytes"] for e in entries),
            "by_kind": by_kind,
            "records": entries,
        },
        "erasure_plan": {
            "order": list(KIND_ORDER),
            "steps": steps,
            "held": held_list,
        },
        "completeness": {
            "verdict": verdict,
            "reasons": ordered_reasons,
            "unknown_stores": unknown_stores,
            "full_erasure_claimed": False,
            "note": "advisory plan over the records supplied; stores "
                    "not supplied cannot be accounted for",
        },
        "other_submitter_records_untouched": other_count,
        "unattributed_records": unattributed,
        "duplicate_records": duplicate_records,
    }


# Friendly aliases for callers that think in export/erasure halves.
build_export_manifest = plan_data_subject_request
plan_erasure = plan_data_subject_request


def _strict_loads(text):
    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constants(_name):
        raise ValueError("non-finite constant")

    return json.loads(text, object_pairs_hook=no_dupes,
                      parse_constant=no_constants)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.data_subject_flow",
        description="Offline advisory data-subject export/erasure "
                    "planner; prints a plan, deletes nothing.")
    parser.add_argument("input", help="JSON file, or - for stdin")
    parser.add_argument("--submitter", default=None,
                        help="submitter id (overrides the file's)")
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds to plan as-of")
    parser.add_argument("--strict", action="store_true",
                        help="exit 3 if the verdict is incomplete")
    args = parser.parse_args(argv)
    try:
        text = sys.stdin.read() if args.input == "-" else \
            Path(args.input).read_text(encoding="utf-8")
        payload = _strict_loads(text)
        submitter, now, records = args.submitter, args.now, payload
        if isinstance(payload, dict) and "records" in payload:
            submitter = submitter or payload.get("submitter_id")
            if now is None and isinstance(payload.get("now"), (int, float)):
                now = payload["now"]
            records = payload["records"]
        if not submitter:
            raise ValueError("no submitter id supplied")
        plan = plan_data_subject_request(submitter, records, now=now)
    except (OSError, ValueError):
        print("error: could not read a valid records file",
              file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True))
    if args.strict and plan["completeness"]["verdict"] == "incomplete":
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
