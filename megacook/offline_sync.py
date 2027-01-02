"""Reconnect sync *plan* for a rig that worked offline.  Plans, never syncs.

When a second rig (laptop, standby box) runs megacook jobs while cut off
from the shared state, reconnecting needs an order of operations across the
three state stores that can each have moved independently:

* :mod:`megacook.remote_queue` job rows (pending / leased / done / failed,
  attempts, live leases),
* :mod:`megacook.zc` coordination claims (``claimed`` / ``done`` /
  ``released`` per bot, 48h window), and
* :mod:`megacook.worker_checkpoint` checkpoints (status, ``updated_at``,
  steps, ``prompt_sha256``).

Nothing composed those three before: each store could be eyeballed alone,
but there was no single answer to "what uploads, what downloads, and what
must a human look at first?"  :func:`plan_sync` is that answer.  It is a
pure function over two snapshots (``{"queue": ..., "claims": ...,
"checkpoints": ...}``; the queue may be a row list or a
``QueueStore.status()`` dict, claims a list or a ``zc.snapshot()``-style
``{"open_claims": [...]}`` dict).  It performs no I/O, mutates nothing, and
its output carries only ids, reasons and SHA-256 digests of the compared
fields -- never prompt, answer, note or session text.

Rules, in the order the plan emits steps:

1. **Conflicts first, never auto-merged.**  Both-terminal disagreement,
   two live leases, two bots claiming one item, a checkpoint whose
   ``prompt_sha256`` differs, a running checkpoint newer than a terminal
   one (resurrection), corrupt/duplicate entries and clock skew are
   flagged for a human; no transfer is planned for that id.
2. **Live leases win.**  A job under an unexpired lease is ``hold`` (safe
   deferral, not a conflict): nothing overwrites it and its checkpoint
   does not move until the lease ends.  A live lease facing a terminal
   record is a conflict, because one side finished work the other side
   still owns.
3. **Downloads before uploads**, so remote terminal results and claims
   land before local work is pushed -- that is what stops a reconnected
   rig re-running finished jobs or stealing claimed items.  Downloads run
   queue -> claims -> checkpoints; uploads run checkpoints -> queue ->
   claims, so the evidence for a result arrives before the result.
4. **Newer wins where newer is provable**: higher queue attempts, the
   later claim per bot, the later checkpoint (``updated_at``, then
   steps).  Equal timestamps with different content are conflicts, not
   coin flips.  Timestamps further than ``max_clock_skew`` in the future
   never win; they are flagged as skew.  A lease expiring implausibly far
   ahead (queue leases are minutes) is skew too, not a long hold.

Executing a plan is deliberately out of scope: the caller feeds each
upload/download step to the owning store's own API, which keeps its lease,
sendguard and spend rules.  Linux, stdlib only, £0.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone

MAX_ENTRIES = 10_000          # per collection, per side
MAX_CLOCK_SKEW = 300.0        # seconds of future-dating tolerated
MAX_LEASE_HORIZON = 3600.0    # a lease further out than this is skew
CLAIM_WINDOW_SECONDS = 48 * 3600   # mirrors megacook.zc
JOB_STATES = ("pending", "leased", "done", "failed")
TERMINAL_JOB_STATES = ("done", "failed")
CLAIM_STATUSES = ("claimed", "done", "released")
CHECKPOINT_STATUSES = ("claimed", "running", "resumable", "done", "failed")
TERMINAL_CHECKPOINTS = ("done", "failed")
_ID_RE = re.compile(r"[^\s\x00-\x1f\x7f]{1,256}\Z")
_SHA_RE = re.compile(r"[0-9a-f]{64}\Z")


class SyncError(ValueError):
    """A snapshot is structurally unusable; planning fails closed."""


# ------------------------------------------------------------------ helpers
def _digest(fields) -> str:
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _ts(value):
    """Epoch seconds from a number or ISO-8601 string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if isinstance(value, str) and 0 < len(value) <= 64:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        stamp = parsed.timestamp()
        return stamp if math.isfinite(stamp) and stamp >= 0 else None
    return None


def _id(value):
    return value if isinstance(value, str) and _ID_RE.match(value) else None


def _text_or_none(value):
    if value is None:
        return None, True
    if isinstance(value, str) and len(value) <= 256 and _ID_RE.match(value):
        return value, True
    return None, False


def _step(action, kind, ident, reason, local=None, remote=None, winner=None):
    return {"action": action, "kind": kind, "id": ident, "reason": reason,
            "winner": winner,
            "local_digest": _digest(local) if local is not None else None,
            "remote_digest": _digest(remote) if remote is not None else None}


# ------------------------------------------------------------- normalisation
# Each _norm_* returns (records_by_id, blocked_ids, conflict_steps).
# Records are small tuples/dicts of compared fields only; payload text from
# the source rows is never copied into them, so it cannot leak into a plan.

def _corrupt(kind, ident, raw, side):
    try:
        raw_digest = _digest(raw)
    except (TypeError, ValueError):  # unserialisable junk must not crash planning
        raw_digest = _digest({"type": type(raw).__name__,
                              "keys": sorted(str(k) for k in raw)
                              if isinstance(raw, dict) else None})
    fields = {"side": side, "raw_digest": raw_digest}
    step = _step("conflict", kind, ident or "unknown-" + fields["raw_digest"][:12],
                 "corrupt_entry",
                 local=fields if side == "local" else None,
                 remote=fields if side == "remote" else None)
    return step


def _queue_rows(snapshot, side):
    queue = snapshot.get("queue", snapshot.get("jobs", []))
    if isinstance(queue, dict):
        rows, active = queue.get("jobs"), queue.get("active", [])
        if not isinstance(rows, list) or not isinstance(active, list):
            raise SyncError(f"{side} queue status must hold jobs/active lists")
        if len(rows) + len(active) > MAX_ENTRIES:
            raise SyncError(f"{side} queue exceeds {MAX_ENTRIES} entries")
        rows = [dict(r) if isinstance(r, dict) else r for r in rows]
        by_id = {r.get("id"): r for r in rows if isinstance(r, dict)}
        for entry in active:  # a live lease must never be lost in the merge
            if not isinstance(entry, dict) or _id(entry.get("job_id")) is None:
                rows.append(entry)
                continue
            row = by_id.get(entry["job_id"])
            if row is None:
                row = {"id": entry["job_id"], "state": "leased",
                       "attempts": entry.get("attempt", 0)}
                rows.append(row)
                by_id[row["id"]] = row
            for field, value in (("lease_until", entry.get("lease_until")),
                                 ("lease_node", entry.get("node")),
                                 ("lease_worker_id", entry.get("worker_id"))):
                if row.get(field) is None:
                    row[field] = value
        return rows
    if not isinstance(queue, list):
        raise SyncError(f"{side} queue must be a list or status object")
    return queue


def _norm_queue(snapshot, side, now, skew):
    rows = _queue_rows(snapshot, side)
    if len(rows) > MAX_ENTRIES:
        raise SyncError(f"{side} queue exceeds {MAX_ENTRIES} entries")
    records, blocked, conflicts = {}, set(), []
    for raw in rows:
        ident = _id(raw.get("id")) if isinstance(raw, dict) else None
        rec = _queue_record(raw, now, skew) if ident else None
        if rec is None:
            conflicts.append(_corrupt("queue", ident, raw, side))
            if ident:
                blocked.add(ident)
            continue
        if ident in records and records[ident] != rec:
            blocked.add(ident)
            conflicts.append(_step("conflict", "queue", ident, "duplicate_entry",
                                   local=records[ident] if side == "local" else rec,
                                   remote=rec if side == "local" else records[ident]))
        records.setdefault(ident, rec)
    return records, blocked, conflicts


def _queue_record(raw, now, skew):
    state, attempts = raw.get("state"), raw.get("attempts", 0)
    if state not in JOB_STATES or not _is_int(attempts) or not 0 <= attempts <= 10_000:
        return None
    lease = raw.get("lease") if isinstance(raw.get("lease"), dict) else {}
    result = raw.get("result") if isinstance(raw.get("result"), dict) else {}
    outcome = raw.get("outcome") or result.get("outcome")
    if outcome is not None and outcome not in TERMINAL_JOB_STATES:
        return None
    if state in TERMINAL_JOB_STATES and outcome not in (None, state):
        return None
    if state not in TERMINAL_JOB_STATES and outcome is not None:
        return None
    node, ok_node = _text_or_none(raw.get("lease_node") or lease.get("node"))
    worker, ok_worker = _text_or_none(
        raw.get("lease_worker_id") or lease.get("worker_id"))
    if not (ok_node and ok_worker):
        return None
    lease_until = None
    if state == "leased":
        lease_until = _ts(raw.get("lease_until") or lease.get("lease_until_ts")
                          or lease.get("lease_until"))
        if lease_until is None:
            return None  # leased with no expiry: cannot prove it is dead
    for field in ("created_at", "finished_at"):
        if raw.get(field) is not None and _ts(raw[field]) is None:
            return None
    finished = _ts(raw.get("finished_at"))
    return {"id": raw["id"], "state": state, "attempts": attempts,
            "outcome": outcome, "lease_until": lease_until,
            "lease_node": node, "lease_worker_id": worker,
            "skewed": bool((lease_until and lease_until > now + MAX_LEASE_HORIZON)
                           or (finished and finished > now + skew))}


def _norm_claims(snapshot, side, now, skew):
    claims = snapshot.get("claims", [])
    if isinstance(claims, dict):
        claims = claims.get("open_claims")
    if not isinstance(claims, list):
        raise SyncError(f"{side} claims must be a list or snapshot object")
    if len(claims) > MAX_ENTRIES:
        raise SyncError(f"{side} claims exceed {MAX_ENTRIES} entries")
    records, blocked, conflicts = {}, set(), []
    for raw in claims:
        ident = _id(raw.get("item")) if isinstance(raw, dict) else None
        bot = _id(raw.get("bot")) if isinstance(raw, dict) else None
        stamp = _ts(raw.get("ts")) if isinstance(raw, dict) else None
        if not ident or not bot or stamp is None \
                or raw.get("status") not in CLAIM_STATUSES:
            conflicts.append(_corrupt("claim", ident, raw, side))
            if ident:
                blocked.add(ident)
            continue
        entry = {"item": ident, "bot": bot, "status": raw["status"], "ts": stamp,
                 "skewed": stamp > now + skew}
        entries = records.setdefault(ident, [])
        if entry not in entries:  # exact duplicates collapse
            entries.append(entry)
    return records, blocked, conflicts


def _norm_checkpoints(snapshot, side, now, skew):
    rows = snapshot.get("checkpoints", [])
    if not isinstance(rows, list):
        raise SyncError(f"{side} checkpoints must be a list")
    if len(rows) > MAX_ENTRIES:
        raise SyncError(f"{side} checkpoints exceed {MAX_ENTRIES} entries")
    records, blocked, conflicts = {}, set(), []
    for raw in rows:
        ident = _id(raw.get("job_id")) if isinstance(raw, dict) else None
        rec = _checkpoint_record(raw, now, skew) if ident else None
        if rec is None:
            conflicts.append(_corrupt("checkpoint", ident, raw, side))
            if ident:
                blocked.add(ident)
            continue
        if ident in records and records[ident] != rec:
            blocked.add(ident)
            conflicts.append(_step("conflict", "checkpoint", ident, "duplicate_entry",
                                   local=records[ident] if side == "local" else rec,
                                   remote=rec if side == "local" else records[ident]))
        records.setdefault(ident, rec)
    return records, blocked, conflicts


def _checkpoint_record(raw, now, skew):
    if raw.get("status") not in CHECKPOINT_STATUSES:
        return None
    updated = None
    for field in ("updated_at", "heartbeat_at", "created_at"):
        if raw.get(field) is not None:
            updated = _ts(raw[field])
            break
    steps = raw.get("steps", 0)
    sha = raw.get("prompt_sha256")
    if updated is None or not _is_int(steps) or not 0 <= steps <= 10_000_000:
        return None
    if sha is not None and not (isinstance(sha, str) and _SHA_RE.match(sha)):
        return None
    return {"job_id": raw["job_id"], "status": raw["status"], "updated_at": updated,
            "steps": steps, "prompt_sha256": sha, "skewed": updated > now + skew}


# ------------------------------------------------------------------- compare
def _live(rec, now):
    return bool(rec and rec["state"] == "leased"
                and rec["lease_until"] is not None and rec["lease_until"] > now)


def _queue_steps(local, remote, blocked, now):
    steps, in_sync, live_side = [], 0, {}
    for ident in sorted(set(local) | set(remote)):
        if ident in blocked:
            continue
        lo, re_ = local.get(ident), remote.get(ident)
        if (lo and lo["skewed"]) or (re_ and re_["skewed"]):
            steps.append(_step("conflict", "queue", ident, "clock_skew", lo, re_))
            continue
        live_lo, live_re = _live(lo, now), _live(re_, now)
        if live_lo and live_re:
            holder = lambda r: (r["lease_node"], r["lease_worker_id"])  # noqa: E731
            if holder(lo) == holder(re_) and lo["lease_worker_id"] is not None:
                in_sync += 1
                live_side[ident] = "both"
            else:
                steps.append(_step("conflict", "queue", ident, "double_lease", lo, re_))
                live_side[ident] = "both"
            continue
        if live_lo or live_re:
            winner = "local" if live_lo else "remote"
            live_side[ident] = winner
            other = re_ if live_lo else lo
            if other and other["state"] in TERMINAL_JOB_STATES:
                steps.append(_step("conflict", "queue", ident,
                                   "live_lease_vs_terminal", lo, re_))
            else:
                steps.append(_step("hold", "queue", ident, "live_lease",
                                   lo, re_, winner=winner))
            continue
        if lo is None or re_ is None:
            action = "upload" if re_ is None else "download"
            steps.append(_step(action, "queue", ident,
                               "local_only" if re_ is None else "remote_only",
                               lo, re_, winner="local" if re_ is None else "remote"))
            continue
        core = lambda r: (r["state"], r["attempts"], r["outcome"])  # noqa: E731
        if core(lo) == core(re_):
            in_sync += 1
        elif lo["state"] in TERMINAL_JOB_STATES and re_["state"] in TERMINAL_JOB_STATES:
            if lo["state"] != re_["state"]:
                steps.append(_step("conflict", "queue", ident,
                                   "terminal_mismatch", lo, re_))
            else:
                steps.append(_newer_attempt(ident, lo, re_))
        elif lo["state"] in TERMINAL_JOB_STATES or re_["state"] in TERMINAL_JOB_STATES:
            term, other = (lo, re_) if lo["state"] in TERMINAL_JOB_STATES else (re_, lo)
            if other["attempts"] > term["attempts"]:
                steps.append(_step("conflict", "queue", ident,
                                   "terminal_vs_newer_attempt", lo, re_))
            else:
                winner = "local" if term is lo else "remote"
                steps.append(_step("upload" if winner == "local" else "download",
                                   "queue", ident, "terminal_wins", lo, re_,
                                   winner=winner))
        elif lo["attempts"] != re_["attempts"]:
            steps.append(_newer_attempt(ident, lo, re_))
        else:  # pending vs expired lease, same attempts: the claim happened
            winner = "local" if lo["state"] == "leased" else "remote"
            steps.append(_step("upload" if winner == "local" else "download",
                               "queue", ident, "expired_lease", lo, re_, winner=winner))
    return steps, in_sync, live_side


def _newer_attempt(ident, lo, re_):
    winner = "local" if lo["attempts"] > re_["attempts"] else "remote"
    return _step("upload" if winner == "local" else "download", "queue", ident,
                 "newer_attempt", lo, re_, winner=winner)


def _latest_by_bot(entries):
    latest = {}
    for entry in entries or []:
        current = latest.get(entry["bot"])
        if current is None or entry["ts"] > current["ts"]:
            latest[entry["bot"]] = entry
    return latest


def _claim_steps(local, remote, blocked, now):
    steps, in_sync = [], 0
    for ident in sorted(set(local) | set(remote)):
        if ident in blocked:
            continue
        lo_entries, re_entries = local.get(ident), remote.get(ident)
        lo_latest, re_latest = _latest_by_bot(lo_entries), _latest_by_bot(re_entries)
        view = lambda latest: sorted(  # noqa: E731
            (e["bot"], e["status"], e["ts"]) for e in latest.values())
        lo_view = view(lo_latest) if lo_entries is not None else None
        re_view = view(re_latest) if re_entries is not None else None
        if any(e["skewed"] for e in (lo_entries or []) + (re_entries or [])):
            steps.append(_step("conflict", "claim", ident, "clock_skew",
                               lo_view, re_view))
            continue
        # Same bot, same instant, different status: no provable winner.
        # (Also catches conflicting duplicates within one side, whose
        # latest-by-bot view would otherwise silently pick the first.)
        by_bot_ts = {}
        mismatch = False
        for entry in (lo_entries or []) + (re_entries or []):
            key = (entry["bot"], entry["ts"])
            if by_bot_ts.setdefault(key, entry["status"]) != entry["status"]:
                mismatch = True
        if mismatch:
            steps.append(_step("conflict", "claim", ident, "claim_mismatch",
                               lo_view, re_view))
            continue
        merged = {}
        for latest in (lo_latest, re_latest):
            for bot, entry in latest.items():
                if bot not in merged or entry["ts"] > merged[bot]["ts"]:
                    merged[bot] = entry
        live_claims = [e for e in merged.values() if e["status"] == "claimed"
                       and now - e["ts"] <= CLAIM_WINDOW_SECONDS]
        if len(live_claims) >= 2:
            steps.append(_step("conflict", "claim", ident, "double_claim",
                               lo_view, re_view))
            continue
        directions = set()
        for bot in set(lo_latest) | set(re_latest):
            lo_e, re_e = lo_latest.get(bot), re_latest.get(bot)
            if lo_e and re_e and lo_e["ts"] == re_e["ts"]:
                continue
            directions.add("upload" if re_e is None
                           or (lo_e and lo_e["ts"] > re_e["ts"]) else "download")
        if not directions:
            in_sync += 1
            continue
        for action in sorted(directions):
            if lo_entries is None or re_entries is None:
                reason = "local_only" if re_entries is None else "remote_only"
            else:
                reason = "newer_claim"
            steps.append(_step(action, "claim", ident, reason, lo_view, re_view,
                               winner="local" if action == "upload" else "remote"))
    return steps, in_sync


def _checkpoint_steps(local, remote, blocked, live_side):
    steps, in_sync = [], 0
    for ident in sorted(set(local) | set(remote)):
        if ident in blocked:
            continue
        lo, re_ = local.get(ident), remote.get(ident)
        if (lo and lo["skewed"]) or (re_ and re_["skewed"]):
            steps.append(_step("conflict", "checkpoint", ident, "clock_skew", lo, re_))
            continue
        if lo is not None and re_ is not None:
            if lo["prompt_sha256"] and re_["prompt_sha256"] \
                    and lo["prompt_sha256"] != re_["prompt_sha256"]:
                steps.append(_step("conflict", "checkpoint", ident,
                                   "prompt_mismatch", lo, re_))
                continue
            core = lambda r: (r["status"], r["updated_at"], r["steps"],  # noqa: E731
                              r["prompt_sha256"])
            if core(lo) == core(re_):
                in_sync += 1
                continue
            lo_term = lo["status"] in TERMINAL_CHECKPOINTS
            re_term = re_["status"] in TERMINAL_CHECKPOINTS
            if lo_term and re_term and lo["status"] != re_["status"]:
                steps.append(_step("conflict", "checkpoint", ident,
                                   "terminal_mismatch", lo, re_))
                continue
            if lo_term != re_term:
                term, other = (lo, re_) if lo_term else (re_, lo)
                if term["updated_at"] < other["updated_at"]:
                    steps.append(_step("conflict", "checkpoint", ident,
                                       "terminal_resurrection", lo, re_))
                    continue
                winner = "local" if term is lo else "remote"
            elif (lo["updated_at"], lo["steps"]) == (re_["updated_at"], re_["steps"]):
                steps.append(_step("conflict", "checkpoint", ident,
                                   "checkpoint_mismatch", lo, re_))
                continue
            else:
                winner = "local" if (lo["updated_at"], lo["steps"]) \
                    > (re_["updated_at"], re_["steps"]) else "remote"
            action = "upload" if winner == "local" else "download"
            reason = "newer_checkpoint"
        else:
            winner = "local" if re_ is None else "remote"
            action = "upload" if re_ is None else "download"
            reason = "local_only" if re_ is None else "remote_only"
        if ident in live_side:  # a live lease owns this job; its checkpoint waits
            steps.append(_step("hold", "checkpoint", ident, "live_lease",
                               lo, re_, winner=live_side[ident]))
        else:
            steps.append(_step(action, "checkpoint", ident, reason, lo, re_,
                               winner=winner))
    return steps, in_sync


_PHASE = {"conflict": 0, "hold": 1, "download": 2, "upload": 3}
_KIND_ORDER = {  # downloads: queue, claim, checkpoint; uploads: reverse evidence
    "download": {"queue": 0, "claim": 1, "checkpoint": 2},
    "upload": {"checkpoint": 0, "queue": 1, "claim": 2},
}


def plan_sync(local, remote, *, now=None, max_clock_skew=MAX_CLOCK_SKEW):
    """Plan a reconnect sync between two snapshots.  Pure; syncs nothing.

    Returns ``{"ok", "now", "steps", "counts", "digest"}``.  ``ok`` is
    False exactly when a conflict needs a human; holds are safe deferrals.
    Raises :class:`SyncError` only for structurally unusable input --
    corrupt *entries* are flagged as conflicts so the rest still plans.
    """
    if not isinstance(local, dict) or not isinstance(remote, dict):
        raise SyncError("snapshots must be objects")
    now = time.time() if now is None else now
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now) or now <= 0:
        raise SyncError("now must be a finite positive epoch time")
    if isinstance(max_clock_skew, bool) \
            or not isinstance(max_clock_skew, (int, float)) \
            or not math.isfinite(max_clock_skew) \
            or not 0 <= max_clock_skew <= 86_400:
        raise SyncError("max_clock_skew must be within 0..86400 seconds")
    now, skew = float(now), float(max_clock_skew)

    norm = {}
    steps, blocked = [], {}
    for side, snapshot in (("local", local), ("remote", remote)):
        for kind, fn in (("queue", _norm_queue), ("claim", _norm_claims),
                         ("checkpoint", _norm_checkpoints)):
            records, bad, conflicts = fn(snapshot, side, now, skew)
            norm[(side, kind)] = records
            blocked.setdefault(kind, set()).update(bad)
            steps.extend(conflicts)

    queue_steps, queue_sync, live_side = _queue_steps(
        norm[("local", "queue")], norm[("remote", "queue")], blocked["queue"], now)
    claim_steps, claim_sync = _claim_steps(
        norm[("local", "claim")], norm[("remote", "claim")], blocked["claim"], now)
    cp_steps, cp_sync = _checkpoint_steps(
        norm[("local", "checkpoint")], norm[("remote", "checkpoint")],
        blocked["checkpoint"], live_side)
    steps.extend(queue_steps + claim_steps + cp_steps)
    seen, unique = set(), []
    for step in steps:
        key = json.dumps(step, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(step)
    steps = unique
    steps.sort(key=lambda s: (_PHASE[s["action"]],
                              _KIND_ORDER.get(s["action"], {}).get(
                                  s["kind"], {"queue": 0, "claim": 1,
                                              "checkpoint": 2}[s["kind"]]),
                              s["id"], s["reason"], s["action"]))
    counts = {"upload": 0, "download": 0, "conflict": 0, "hold": 0,
              "in_sync": queue_sync + claim_sync + cp_sync}
    for step in steps:
        counts[step["action"]] += 1
    return {"ok": counts["conflict"] == 0, "now": now, "steps": steps,
            "counts": counts,
            "digest": _digest({"steps": steps, "counts": counts})}
