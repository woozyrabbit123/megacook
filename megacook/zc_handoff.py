"""Offline worker handoff planner: zc claims + heartbeat liveness + queue leases.

The three existing pieces each answer one question and none composes them:

* :mod:`megacook.zc` records who claimed an item (and a free-text handoff
  *note*), but never decides whether claimed work may move to another bot;
* :mod:`megacook.heartbeat` classifies a peer healthy / degraded / down /
  unknown, but knows nothing about claims or leases;
* :mod:`megacook.remote_queue` expires a lease and requeues its job, but
  knows nothing about zc claims or whether the lease holder is actually
  down rather than merely slow.

:func:`plan_handoff` is that missing composition, as a pure function over
snapshots the caller already holds.  It writes nothing, claims nothing and
opens no socket: it returns ordered steps for a human/executor to run, plus
the blockers that make every other unit unsafe to move.  Executing a step
still goes through the existing gates (zc's claim guard, the queue's lease
expiry and caps); the plan only says in which order, and what to re-verify
immediately before each claim, because a snapshot can go stale.

Safety rules (fail closed, in this order per work unit):

* a corrupt or conflicting record (bad ids, unparseable/future timestamps,
  claim holder != lease holder, a sticky ``done`` inside zc's claim window,
  duplicate jobs that disagree) is never reassigned;
* a holder that is healthy keeps its work -- a live claim is never
  reassigned, however old the claim looks;
* a holder that is merely degraded or unknown keeps its work too: only a
  peer classified ``down`` by :func:`heartbeat.classify_peer` (or an
  explicit ``down`` status when no timestamp is supplied) is eligible;
* even for a down holder, a queue lease that has not yet expired blocks
  reassignment until ``lease_until`` -- the plan reports the wait instead
  of stealing the lease;
* activity after the holder's last heartbeat (a claim timestamped later
  than the peer was last seen) blocks: the peer may be alive on a path
  heartbeat cannot see;
* targets are healthy peers only, chosen deterministically (least loaded,
  then peer id), respecting per-peer capacity, the queue's per-node and
  global caps, model acceptance, and the job's remaining attempts.

Payload bodies are never echoed: claim notes, prompts, answers and meta are
withheld, and secret-looking fields surface as *names only* in
``secret_names``.  Identifiers that look like secrets are treated as
corrupt and are not echoed either.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from . import heartbeat, remote_queue, zc

__all__ = ["plan_handoff", "MAX_UNITS"]

# Bounds: a plan over more records than this is a corrupt/planted snapshot,
# not a bigger legitimate fleet.  Fail closed rather than truncate, since a
# truncated plan could reassign work whose blocker was cut off.
MAX_UNITS = 10_000
_MAX_SCAN_NODES = 100_000
_MAX_SCAN_DEPTH = 8

# Heartbeat defaults mirror megacook.config's heartbeat section.
DEFAULT_INTERVAL_SECONDS = 15.0
DEFAULT_MISS_THRESHOLD = 3
DEFAULT_DOWN_THRESHOLD = 6
DEFAULT_MAX_SKEW_SECONDS = 60.0

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_SECRET_KEY_RE = re.compile(
    r"(?i)(secret|password|passwd|pwd|token|api[_-]?key|credential|"
    r"private[_-]?key|authorization|bearer|cookie|session)")
_BODY_KEYS = frozenset({
    "note", "prompt", "answer", "text", "body", "meta", "result",
    "history", "error", "last_error", "doing", "next", "sig", "key",
})
_PEER_STATES = ("healthy", "degraded", "down", "unknown")
_CLAIM_STATES = ("claimed", "done", "released")


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _ts(value):
    """Epoch seconds from an epoch number or a zc/queue ISO timestamp."""
    number = _finite(value)
    if number is not None:
        return number
    if isinstance(value, datetime):
        aware = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return aware.timestamp()
    parsed = zc._parse(value) if isinstance(value, str) else None
    return parsed.timestamp() if parsed else None


def _safe_id(value):
    return (isinstance(value, str) and ".." not in value
            and _ID_RE.fullmatch(value) is not None
            and not zc.SECRET_RE.search(value))


def _safe_model(value):
    if value is None:
        return None
    if (isinstance(value, str) and ".." not in value
            and _MODEL_RE.fullmatch(value) and not zc.SECRET_RE.search(value)):
        return value
    return False  # present but unusable: caller poisons the unit


def _count(value, default=None):
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _scan_names(*roots):
    """(secret_names, withheld_fields): field *names* only, never values."""
    secrets, withheld = set(), set()
    stack = [(root, 0) for root in roots]
    seen = 0
    while stack and seen < _MAX_SCAN_NODES:
        node, depth = stack.pop()
        seen += 1
        if depth > _MAX_SCAN_DEPTH:
            continue
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(key, str):
                    # Names only: charset-checked, but a name like
                    # "password" must not be filtered by the value regex.
                    if _SECRET_KEY_RE.search(key) \
                            and _ID_RE.fullmatch(key):
                        secrets.add(key)
                    elif key in _BODY_KEYS:
                        withheld.add(key)
                stack.append((value, depth + 1))
        elif isinstance(node, (list, tuple)):
            stack.extend((item, depth + 1) for item in node)
    return sorted(secrets), sorted(withheld)


def _peer_rows(peers):
    """Normalise peers to {id: row}; corrupt rows keep a poison marker."""
    rows = {}
    if peers is None:
        return rows
    if isinstance(peers, dict):
        items = list(peers.items())
    elif isinstance(peers, (list, tuple)):
        items = []
        for entry in peers:
            if isinstance(entry, dict):
                ident = entry.get("id") or entry.get("node") \
                    or entry.get("bot") or entry.get("name")
                items.append((ident, entry))
            else:
                items.append((None, entry))
    else:
        raise ValueError("peers must be a mapping or a list")
    if len(items) > MAX_UNITS:
        raise ValueError("too many peers")
    for ident, entry in items:
        if not _safe_id(ident):
            continue  # an unnameable peer can neither hold nor take work
        if ident in rows:
            rows[ident] = {"corrupt": True}
            continue
        if isinstance(entry, str):
            entry = {"status": entry}
        elif _finite(entry) is not None:
            entry = {"last_ts": entry}
        if not isinstance(entry, dict):
            rows[ident] = {"corrupt": True}
            continue
        last_ts = None
        corrupt = False
        for field in ("last_ts", "last_seen_ts", "heartbeat_ts",
                      "last_seen", "seen_at"):
            if entry.get(field) is not None:
                last_ts = _ts(entry.get(field))
                corrupt = last_ts is None
                break
        status = entry.get("status") or entry.get("liveness") \
            or entry.get("state")
        if status is not None and status not in _PEER_STATES:
            corrupt = True
        capacity = _count(entry.get("capacity",
                                    entry.get("cap",
                                              entry.get("max_active"))))
        if capacity is not None and not 0 <= capacity <= MAX_UNITS:
            corrupt = True
        models = entry.get("models", entry.get("accept_models"))
        if models is not None:
            if not isinstance(models, (list, tuple)) or \
                    any(_safe_model(m) in (None, False) for m in models):
                corrupt = True
            else:
                models = frozenset(models)
        rows[ident] = {"corrupt": True} if corrupt else {
            "last_ts": last_ts, "status": status,
            "capacity": capacity, "models": models}
    return rows


def _classify(row, now, interval, miss, down, skew):
    if row.get("corrupt"):
        return "unknown"
    last_ts = row.get("last_ts")
    if last_ts is not None:
        if last_ts > now + skew:
            return "unknown"  # future heartbeat: never "healthy forever"
        return heartbeat.classify_peer(last_ts, now, interval, miss, down)
    return row.get("status") or "unknown"


def _claim_rows(claims, now, blockers):
    """Latest in-window claim per item, plus sticky-done / conflict marks."""
    if claims is None:
        entries = []
    elif isinstance(claims, dict):  # a zc.snapshot()-shaped mapping
        entries = claims.get("claims") or claims.get("open_claims") or []
        if not isinstance(entries, (list, tuple)):
            raise ValueError("claims must be a list")
    elif isinstance(claims, (list, tuple)):
        entries = claims
    else:
        raise ValueError("claims must be a list or a zc snapshot mapping")
    if len(entries) > MAX_UNITS:
        raise ValueError("too many claims")
    cutoff = now - zc.CLAIM_WINDOW_SECONDS
    latest, done_items, poisoned = {}, set(), set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not _safe_id(entry.get("item")) \
                or not _safe_id(entry.get("bot")) \
                or entry.get("status") not in _CLAIM_STATES:
            blockers.append({"item": None, "holder": None,
                             "code": "corrupt_claim",
                             "detail": f"claim record {index} is malformed; "
                                       "it cannot be handed off"})
            continue
        ts = _ts(entry.get("ts"))
        if ts is None or ts > now + DEFAULT_MAX_SKEW_SECONDS:
            poisoned.add(entry["item"])
            continue
        if ts < cutoff:
            continue  # outside zc's guard window: no longer an open claim
        if entry["status"] == "done":
            done_items.add(entry["item"])
        current = latest.get(entry["item"])
        if current is None or ts > current["ts"]:
            latest[entry["item"]] = {"bot": entry["bot"],
                                     "status": entry["status"], "ts": ts}
        elif ts == current["ts"] and (entry["bot"] != current["bot"]
                                      or entry["status"] != current["status"]):
            poisoned.add(entry["item"])  # same instant, two stories
    return latest, done_items, poisoned


def _queue_rows(queue, blockers):
    """Job rows + caps from a QueueStore.status() mapping or a job list."""
    if queue is None:
        return {}, {}
    if isinstance(queue, (list, tuple)):
        jobs, active, caps = list(queue), [], {}
    elif isinstance(queue, dict):
        jobs = queue.get("jobs") or []
        active = queue.get("active") or []
        caps = queue.get("caps") if isinstance(queue.get("caps"), dict) else {}
        if not isinstance(jobs, (list, tuple)) \
                or not isinstance(active, (list, tuple)):
            raise ValueError("queue jobs/active must be lists")
    else:
        raise ValueError("queue must be a status mapping or a job list")
    if len(jobs) + len(active) > MAX_UNITS:
        raise ValueError("too many queue jobs")
    rows, poisoned = {}, set()
    for index, job in enumerate(jobs):
        if not isinstance(job, dict) or not _safe_id(job.get("id")) \
                or job.get("state") not in remote_queue.JOB_STATES:
            blockers.append({"item": None, "holder": None,
                             "code": "corrupt_job",
                             "detail": f"queue record {index} is malformed; "
                                       "it cannot be handed off"})
            continue
        lease = job.get("lease") if isinstance(job.get("lease"), dict) else {}
        holder = lease.get("node") or job.get("lease_node")
        until = _ts(lease.get("lease_until_ts", lease.get("lease_until"))) \
            if lease else _ts(job.get("lease_until"))
        if holder is not None and not _safe_id(holder):
            poisoned.add(job["id"])
            holder, until = None, None
        # A leased row missing holder/until may be completed by the
        # status "active" list below; poison only if still incomplete.
        model = _safe_model(job.get("model"))
        attempts = _count(job.get("attempts"), 0)
        max_attempts = _count(job.get("max_attempts"))
        if model is False or attempts < 0 \
                or (max_attempts is not None and max_attempts < 0):
            poisoned.add(job["id"])
        row = {"state": job["state"], "holder": holder, "until": until,
               "model": model or None, "attempts": attempts,
               "max_attempts": max_attempts,
               "acquired_ts": _ts(lease.get("acquired_ts")) if lease else None}
        if job["id"] in rows and rows[job["id"]] != row:
            poisoned.add(job["id"])
        rows.setdefault(job["id"], row)
    for entry in active:
        if not isinstance(entry, dict) or not _safe_id(entry.get("job_id")) \
                or not _safe_id(entry.get("node")):
            blockers.append({"item": None, "holder": None,
                             "code": "corrupt_lease",
                             "detail": "an active-lease record is malformed; "
                                       "it cannot be handed off"})
            continue
        until = _ts(entry.get("lease_until"))
        row = rows.get(entry["job_id"])
        if row is None:
            rows[entry["job_id"]] = {
                "state": "leased", "holder": entry["node"], "until": until,
                "model": None, "attempts": _count(entry.get("attempt"), 0),
                "max_attempts": None, "acquired_ts": None}
        elif row["holder"] not in (None, entry["node"]) \
                or (row["until"] is not None and until is not None
                    and row["until"] != until) or until is None:
            poisoned.add(entry["job_id"])
        else:
            row["holder"], row["until"] = entry["node"], until
            row["state"] = "leased"
    for item, row in rows.items():
        if row["state"] == "leased" \
                and (row["holder"] is None or row["until"] is None):
            poisoned.add(item)
    for item in poisoned:
        if item in rows:
            rows[item]["poisoned"] = True
    return rows, caps


def plan_handoff(claims=None, peers=None, queue=None, *, now,
                 interval_seconds=DEFAULT_INTERVAL_SECONDS,
                 miss_threshold=DEFAULT_MISS_THRESHOLD,
                 down_threshold=DEFAULT_DOWN_THRESHOLD,
                 max_skew_seconds=DEFAULT_MAX_SKEW_SECONDS):
    """Plan safe handoff of claimed work from down peers to healthy peers.

    ``claims`` is a zc claims list (``{ts, bot, item, status, note}`` rows)
    or a :func:`zc.snapshot` mapping; ``peers`` maps peer id to
    ``{last_ts|last_seen, status, capacity, models}`` (or a bare status /
    last-seen epoch); ``queue`` is a ``QueueStore.status()`` mapping or a
    raw job list.  A zc item and a queue job with the same id are one unit.
    ``now`` is epoch seconds (or an ISO/datetime instant).  Pure and
    deterministic: same snapshots in, byte-identical plan out.
    """
    now_ts = _ts(now)
    if now_ts is None:
        raise ValueError("now must be epoch seconds or an ISO timestamp")
    interval, skew = _finite(interval_seconds), _finite(max_skew_seconds)
    miss, down = _finite(miss_threshold), _finite(down_threshold)
    if interval is None or interval <= 0 or skew is None or skew < 0 \
            or miss is None or down is None or miss < 0 or down < miss:
        raise ValueError("invalid heartbeat thresholds")

    secret_names, withheld = _scan_names(claims, peers, queue)
    blockers = []
    peer_rows = _peer_rows(peers)
    liveness = {ident: _classify(row, now_ts, interval, miss, down, skew)
                for ident, row in peer_rows.items()}
    claim_latest, done_items, claim_poisoned = _claim_rows(claims, now_ts,
                                                           blockers)
    job_rows, caps = _queue_rows(queue, blockers)

    items = sorted(set(claim_latest) | set(job_rows) | claim_poisoned)
    if len(items) > MAX_UNITS:
        raise ValueError("too many work units")

    def holder_of(item):
        claim, job = claim_latest.get(item), job_rows.get(item)
        claim_holder = claim["bot"] if claim and claim["status"] == "claimed" \
            else None
        lease_holder = job["holder"] if job and job["state"] == "leased" \
            else None
        return claim, job, claim_holder, lease_holder

    # Load a healthy peer already carries: units it holds that stay put.
    load = {ident: 0 for ident in peer_rows}
    live_leases = 0
    for item in items:
        _claim, job, claim_holder, lease_holder = holder_of(item)
        holder = claim_holder or lease_holder
        if job and job["state"] == "leased" and job["until"] is not None \
                and job["until"] > now_ts:
            live_leases += 1
        if holder in load and liveness.get(holder) == "healthy":
            load[holder] += 1

    per_node = caps.get("per_node") if isinstance(caps.get("per_node"), dict) \
        else {}
    default_cap = _count(caps.get("default_per_node"),
                         remote_queue.DEFAULT_PER_NODE)
    max_active = _count(caps.get("max_active"),
                        remote_queue.DEFAULT_MAX_ACTIVE)

    def capacity_of(ident):
        explicit = peer_rows[ident].get("capacity")
        if explicit is not None:
            return explicit
        return max(0, _count(per_node.get(ident), default_cap))

    assignments, kept, ignored = [], [], 0
    planned_queue = 0
    for item in items:
        claim, job, claim_holder, lease_holder = holder_of(item)
        holder = claim_holder or lease_holder
        if holder is None:
            if item in claim_poisoned or (job and job.get("poisoned")):
                blockers.append({
                    "item": item, "holder": None, "code": "corrupt_record",
                    "detail": "conflicting or malformed records; resolve "
                              "before handoff"})
            else:
                ignored += 1  # released / pending / terminal: not claimed
            continue

        def block(code, detail, **extra):
            blockers.append({"item": item, "holder": holder, "code": code,
                             "detail": detail, **extra})

        if item in claim_poisoned or (job and job.get("poisoned")):
            block("corrupt_record",
                  "conflicting or malformed records; resolve before handoff")
            continue
        if claim_holder and lease_holder and claim_holder != lease_holder:
            block("holder_conflict",
                  "zc claim holder and queue lease holder disagree")
            continue
        if item in done_items:
            block("done_sticky",
                  "a done claim inside zc's guard window blocks re-claim")
            continue
        if job and job["state"] in ("done", "failed"):
            block("terminal_job", f"queue job is {job['state']}")
            continue
        state = liveness.get(holder)
        if state is None:
            block("unknown_holder_liveness",
                  "holder has no liveness record; never assume it is down")
            continue
        if state == "healthy":
            kept.append({"item": item, "holder": holder,
                         "code": "live_claim",
                         "detail": "holder is healthy; a live claim is "
                                   "never reassigned"})
            continue
        if state != "down":
            block("peer_not_confirmed_down",
                  f"holder is {state}, not down; wait for confirmation")
            continue
        last_ts = peer_rows[holder].get("last_ts")
        activity = max([t for t in (claim["ts"] if claim else None,
                                     job["acquired_ts"] if job else None)
                        if t is not None], default=None)
        if last_ts is not None and activity is not None \
                and activity > last_ts + skew:
            block("activity_after_last_heartbeat",
                  "work was claimed after the holder was last seen; it may "
                  "be alive where heartbeat cannot see it")
            continue
        if job and job["state"] == "leased" and job["until"] > now_ts:
            block("live_lease",
                  "holder is down but its queue lease has not expired; "
                  "reassignment must wait for lease expiry",
                  wait_until=job["until"])
            continue
        if job and job["max_attempts"] is not None \
                and job["attempts"] >= job["max_attempts"]:
            block("attempts_exhausted",
                  "queue job has no attempts left; expiry will fail it")
            continue
        healthy = [ident for ident in sorted(peer_rows)
                   if ident != holder and liveness[ident] == "healthy"]
        if not healthy:
            block("no_live_peer", "no healthy peer can take this work")
            continue
        model = job["model"] if job else None
        capable = [ident for ident in healthy
                   if model is None or peer_rows[ident]["models"] is None
                   or model in peer_rows[ident]["models"]]
        if not capable:
            block("no_capable_peer",
                  "no healthy peer accepts this job's model")
            continue
        if job and live_leases + planned_queue >= max(0, max_active):
            block("at_global_cap", "queue global active-lease cap is full")
            continue
        free = [ident for ident in capable
                if load[ident] < capacity_of(ident)]
        if not free:
            block("at_capacity", "every healthy peer is at capacity")
            continue
        target = min(free, key=lambda ident: (load[ident], ident))
        load[target] += 1
        if job:
            planned_queue += 1
        steps = [{"action": "confirm_holder_down", "item": item,
                  "holder": holder,
                  "detail": "re-check heartbeat immediately before claiming; "
                            "abort if the holder is no longer down"}]
        if job and job["state"] == "leased":
            steps.append({"action": "confirm_lease_expired", "item": item,
                          "holder": holder,
                          "detail": "re-check the queue lease has expired; "
                                    "never steal a live lease"})
            steps.append({"action": "requeue_expired_lease", "item": item,
                          "detail": "let the queue expire the lease back to "
                                    "pending (status/claim path); do not "
                                    "edit queue state directly"})
        if claim_holder:
            steps.append({"action": "claim_item", "item": item,
                          "from": holder, "to": target,
                          "detail": "target takes the zc claim (force "
                                    "takeover is justified only by the "
                                    "confirmed-down holder above)"})
        if job:
            steps.append({"action": "claim_job", "item": item,
                          "from": holder, "to": target,
                          "detail": "target claims from the queue and must "
                                    "verify the returned job id matches; "
                                    "if it differs, stop and re-plan"})
        steps.append({"action": "verify_new_holder", "item": item,
                      "to": target,
                      "detail": "confirm the new claim/lease names the "
                                "target before starting work"})
        steps.append({"action": "record_handoff", "item": item,
                      "from": holder, "to": target,
                      "detail": "append a zc handoff note naming item and "
                                "peers only; no payload bodies or secrets"})
        assignments.append({"item": item, "from": holder, "to": target,
                            "model": model,
                            "reason": "holder_down_lease_expired" if job
                            and job["state"] == "leased"
                            else "holder_down",
                            "steps": steps})

    ordered_steps = []
    for assignment in assignments:
        for step in assignment["steps"]:
            ordered_steps.append({"seq": len(ordered_steps) + 1, **step})
    blockers.sort(key=lambda b: (b["item"] or "", b["code"], b["detail"]))
    return {
        "ok": not blockers,
        "now": now_ts,
        "peers": {ident: liveness[ident] for ident in sorted(liveness)},
        "assignments": assignments,
        "steps": ordered_steps,
        "kept": kept,
        "blockers": blockers,
        "summary": {"units": len(items), "assigned": len(assignments),
                    "kept": len(kept), "blocked": len(blockers),
                    "ignored": ignored},
        "secret_names": secret_names,
        "withheld_fields": withheld,
        "writes": "none: this plan claims and writes nothing; execute the "
                  "steps through zc / remote_queue so their gates apply",
    }
