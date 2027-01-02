"""Offline checkpoint storage-tiering planner (advisory only).

Composes the plain-dict shapes already used around checkpoints --
:mod:`megacook.worker_checkpoint` inventory records (``job_id``/``status``/
``created_at``, including synthetic ``status="corrupt"`` entries), backup
snapshot sizes (:mod:`megacook.backup`) and disk figures in the
``shutil.disk_usage`` / resources shape (``total``/``free`` bytes) -- into a
hot / warm / cold / delete-candidate plan with the bytes each tier would
reclaim from hot storage.

Safety rules, in priority order (fail-safe: anything unproven stays hot):

* corrupt/quarantined checkpoints are quarantined in the plan and are
  *never* delete-candidates;
* live (``claimed``/``running``/``resumable``) and unknown/missing-state
  checkpoints are always hot;
* the newest usable checkpoint per job is always hot (so a job's only
  checkpoint is hot however old it is);
* only terminal (``done``/``failed``), superseded checkpoints with a known
  age and a known, very low restore likelihood can become
  delete-candidates.  Disk pressure never escalates a tier; an uncovered
  shortfall is reported instead.

This module moves and deletes nothing, reads no checkpoint files, and emits
ids and sizes only -- never paths, prompts or error text from the input.

    python3 -m megacook.checkpoint_tiering_flow --input inventory.json --json
    cat inventory.json | python3 -m megacook.checkpoint_tiering_flow

Input JSON is a list of checkpoints, or an object with ``checkpoints`` plus
optional ``disk`` / ``backup`` shapes.  Each checkpoint accepts
``id``/``checkpoint_id``, ``job``/``job_id``, ``state``/``status``,
``size_bytes``/``size``, ``age_seconds``/``age`` or
``created_at``/``updated_at`` (with ``--now``), and
``restore_likelihood``/``likelihood`` in [0, 1].
"""
from __future__ import annotations

import argparse
import json
import math
import sys

DAY = 86400
LIVE_STATES = ("claimed", "running", "resumable")
TERMINAL_STATES = ("done", "failed")
CORRUPT_STATES = ("corrupt", "quarantined")
KNOWN_STATES = LIVE_STATES + TERMINAL_STATES + CORRUPT_STATES
TIERS = ("hot", "warm", "cold", "delete-candidate", "quarantined")
# Beyond this a size is not a real file (cf. resources' sanity bounds); it is
# reported unknown and the checkpoint stays hot rather than sizing a plan
# against a lying figure.
MAX_SIZE_BYTES = 1 << 63
MAX_CHECKPOINTS = 100_000
MAX_INPUT_BYTES = 4 * 1024 * 1024


def _num(value):
    """Finite non-bool number as float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _size(value):
    """Valid byte size as int, else None (unknown)."""
    n = _num(value)
    if n is None or n < 0 or n > MAX_SIZE_BYTES or not float(n).is_integer():
        return None
    return int(n)


def _first(row, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _clean_id(value):
    return value if isinstance(value, str) and value else None


def _normalise(row, now):
    if not isinstance(row, dict):
        row = {}
    state = _first(row, "state", "status")
    state = state.lower() if isinstance(state, str) else None
    age = _num(_first(row, "age_seconds", "age"))
    if age is None and now is not None:
        stamp = _num(_first(row, "updated_at", "created_at"))
        if stamp is not None:
            age = now - stamp
    if age is not None and age < 0:
        age = None
    likelihood = _num(_first(row, "restore_likelihood", "likelihood"))
    if likelihood is not None and not 0.0 <= likelihood <= 1.0:
        likelihood = None
    return {
        "id": _clean_id(_first(row, "id", "checkpoint_id")),
        "job": _clean_id(_first(row, "job", "job_id")),
        "state": state if state in KNOWN_STATES else "unknown",
        "size_bytes": _size(_first(row, "size_bytes", "size")),
        "age_seconds": age,
        "likelihood": likelihood,
    }


def _validate_params(warm, cold, delete, keep, high, low, target):
    for name, value in (("warm_after_seconds", warm),
                        ("cold_after_seconds", cold),
                        ("delete_after_seconds", delete)):
        if _num(value) is None or value < 0:
            raise ValueError(f"{name} must be a finite number >= 0")
    if not warm <= cold <= delete:
        raise ValueError("require warm_after <= cold_after <= delete_after")
    if not isinstance(keep, int) or isinstance(keep, bool) or keep < 1:
        raise ValueError("keep_newest_per_job must be an int >= 1")
    for name, value in (("high_likelihood", high),
                        ("delete_likelihood_below", low)):
        if _num(value) is None or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if low > high:
        raise ValueError("delete_likelihood_below must be <= high_likelihood")
    if target is not None and _size(target) is None:
        raise ValueError("target_free_bytes must be a valid byte size")


def _tier_for(cp, *, is_newest, warm, cold, delete, high, low):
    """(tier, reason codes) for one normalised checkpoint."""
    if cp["state"] in CORRUPT_STATES:
        return "quarantined", ["corrupt-never-deleted"]
    if cp["state"] in LIVE_STATES:
        return "hot", ["live-state"]
    if cp["state"] == "unknown":
        return "hot", ["unknown-state"]
    if cp["id"] is None or cp["job"] is None:
        return "hot", ["missing-id-or-job"]
    if cp["size_bytes"] is None:
        return "hot", ["unknown-size"]
    if is_newest:
        return "hot", ["newest-per-job"]
    age, like = cp["age_seconds"], cp["likelihood"]
    if age is None:
        return "hot", ["unknown-age"]
    if age < warm:
        return "hot", ["young"]
    if like is not None and like >= high:
        return ("hot", ["young", "high-restore-likelihood"]) if age < cold \
            else ("warm", ["high-restore-likelihood"])
    if age < cold:
        return "warm", ["aged"]
    if age < delete:
        return "cold", ["old"]
    if like is not None and like < low:
        return "delete-candidate", ["old", "low-restore-likelihood",
                                     "superseded"]
    return "cold", ["old", "likelihood-unproven"]


def _disk_plan(disk, freed, target):
    if not isinstance(disk, dict):
        disk = {}
    total = _size(_first(disk, "total_bytes", "total"))
    free = _size(_first(disk, "free_bytes", "free"))
    if total is not None and free is not None and free > total:
        free = None  # lying probe: report unknown, never project from it
    projected = free + freed if free is not None else None
    shortfall = None
    if target is not None:
        shortfall = max(0, target - projected) if projected is not None \
            else target
    return {"total_bytes": total, "free_bytes": free,
            "projected_free_bytes": projected,
            "target_free_bytes": target, "shortfall_bytes": shortfall}


def _backup_plan(backup):
    """Backup bytes are reserved, never reclaimable by this plan."""
    if isinstance(backup, list):
        sizes = [_size(_first(b, "size_bytes", "size", "bytes"))
                 if isinstance(b, dict) else None for b in backup]
        known = [s for s in sizes if s is not None]
        return {"bytes": sum(known) if len(known) == len(sizes) else None,
                "snapshots": len(backup)}
    if isinstance(backup, dict):
        snaps = _num(_first(backup, "snapshots", "count"))
        return {"bytes": _size(_first(backup, "bytes", "size_bytes", "size")),
                "snapshots": int(snaps) if snaps is not None and snaps >= 0
                else None}
    return {"bytes": None, "snapshots": None}


def plan_tiering(checkpoints, *, now=None, disk=None, backup=None,
                 target_free_bytes=None, warm_after_seconds=DAY,
                 cold_after_seconds=7 * DAY, delete_after_seconds=30 * DAY,
                 keep_newest_per_job=1, high_likelihood=0.5,
                 delete_likelihood_below=0.05):
    """Advisory tiering plan for plain-dict checkpoint inventory.

    ``bytes_reclaimed`` per tier is bytes that would leave hot storage
    (warm/cold: moved off; delete-candidate: freed entirely; hot and
    quarantined: 0).  Unknown sizes are excluded from every byte total and
    counted in ``unknown_size_count``.
    """
    if not isinstance(checkpoints, (list, tuple)):
        raise ValueError("checkpoints must be a list of dicts")
    if len(checkpoints) > MAX_CHECKPOINTS:
        raise ValueError(f"too many checkpoints (>{MAX_CHECKPOINTS})")
    _validate_params(warm_after_seconds, cold_after_seconds,
                     delete_after_seconds, keep_newest_per_job,
                     high_likelihood, delete_likelihood_below,
                     target_free_bytes)
    now_num = _num(now) if now is not None else None
    rows = [_normalise(r, now_num) for r in checkpoints]

    seen, duplicate = set(), [False] * len(rows)
    for i, cp in enumerate(rows):
        if cp["id"] is not None:
            duplicate[i] = cp["id"] in seen
            seen.add(cp["id"])

    # Newest usable (non-corrupt, identified) checkpoints per job: smallest
    # known age first; unknown age sorts last but still counts, so a job
    # whose ages are all unknown keeps its checkpoints hot.
    by_job = {}
    for i, cp in enumerate(rows):
        if (cp["job"] and cp["id"] and not duplicate[i]
                and cp["state"] not in CORRUPT_STATES):
            by_job.setdefault(cp["job"], []).append(i)
    newest = set()
    for idxs in by_job.values():
        idxs.sort(key=lambda i: (rows[i]["age_seconds"] is None,
                                 rows[i]["age_seconds"] or 0.0,
                                 rows[i]["id"]))
        newest.update(idxs[:keep_newest_per_job])

    entries = []
    for i, cp in enumerate(rows):
        if duplicate[i]:
            tier, reasons = "quarantined", ["duplicate-id-never-deleted"]
        else:
            tier, reasons = _tier_for(
                cp, is_newest=i in newest, warm=warm_after_seconds,
                cold=cold_after_seconds, delete=delete_after_seconds,
                high=high_likelihood, low=delete_likelihood_below)
        entries.append({"id": cp["id"], "job": cp["job"],
                        "state": cp["state"], "tier": tier,
                        "size_bytes": cp["size_bytes"],
                        "age_seconds": cp["age_seconds"],
                        "reasons": reasons})

    tiers = {}
    for tier in TIERS:
        members = [e for e in entries if e["tier"] == tier]
        nbytes = sum(e["size_bytes"] or 0 for e in members)
        tiers[tier] = {
            "count": len(members), "bytes": nbytes,
            "bytes_reclaimed": 0 if tier in ("hot", "quarantined") else nbytes,
            "ids": [e["id"] for e in members],
        }
    freed = tiers["delete-candidate"]["bytes"]
    reclaim = sorted(
        (e for e in entries if e["tier"] == "delete-candidate"),
        key=lambda e: (-(e["age_seconds"] or 0.0), -(e["size_bytes"] or 0),
                       e["id"] or ""))
    return {
        "advisory_only": True,
        "entries": entries,
        "tiers": tiers,
        "total_bytes": sum(t["bytes"] for t in tiers.values()),
        "unknown_size_count": sum(1 for e in entries
                                  if e["size_bytes"] is None),
        "bytes_reclaimed_from_hot": sum(t["bytes_reclaimed"]
                                        for t in tiers.values()),
        "bytes_freed_if_deleted": freed,
        "reclaim_order": [e["id"] for e in reclaim],
        "disk": _disk_plan(disk, freed, target_free_bytes),
        "backup": _backup_plan(backup),
    }


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant {value} not allowed")


def _load_input(text):
    if len(text.encode("utf-8", "replace")) > MAX_INPUT_BYTES:
        raise ValueError("input too large")
    data = json.loads(text, parse_constant=_reject_constant)
    if isinstance(data, list):
        return data, None, None
    if isinstance(data, dict):
        return (data.get("checkpoints") or [], data.get("disk"),
                data.get("backup"))
    raise ValueError("input must be a list or an object with checkpoints")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="checkpoint_tiering_flow",
        description="Advisory checkpoint storage-tiering plan "
                    "(moves/deletes nothing).")
    parser.add_argument("--input", help="JSON file (default: stdin)")
    parser.add_argument("--now", type=float,
                        help="epoch seconds for created_at/updated_at ages")
    parser.add_argument("--target-free-bytes", type=int)
    parser.add_argument("--warm-after-seconds", type=float, default=DAY)
    parser.add_argument("--cold-after-seconds", type=float, default=7 * DAY)
    parser.add_argument("--delete-after-seconds", type=float,
                        default=30 * DAY)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.input:
            with open(args.input, encoding="utf-8") as fh:
                text = fh.read(MAX_INPUT_BYTES + 1)
        else:
            text = sys.stdin.read(MAX_INPUT_BYTES + 1)
        checkpoints, disk, backup = _load_input(text)
        plan = plan_tiering(
            checkpoints, now=args.now, disk=disk, backup=backup,
            target_free_bytes=args.target_free_bytes,
            warm_after_seconds=args.warm_after_seconds,
            cold_after_seconds=args.cold_after_seconds,
            delete_after_seconds=args.delete_after_seconds)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, allow_nan=False))
    else:
        for tier in TIERS:
            t = plan["tiers"][tier]
            print(f"{tier}: {t['count']} checkpoints, {t['bytes']} bytes, "
                  f"{t['bytes_reclaimed']} reclaimed from hot")
        print(f"advisory only: nothing moved or deleted; "
              f"{plan['bytes_freed_if_deleted']} bytes freed if "
              f"delete-candidates are removed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
