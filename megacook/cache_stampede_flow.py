"""Offline cache-stampede / request-coalescing planner.

When a popular cache entry expires, every queued duplicate job can
otherwise recompute the same answer at once -- a stampede against the
free providers megacook is trying to stay within.  ``cache.py`` already
coalesces identical *in-flight* requests inside one router process
(``Inflight``) and keys entries by agent+trust (``cache_key``); what was
missing is a way to look at the whole picture -- pending queue jobs,
cache entries with their expiries, computations already in flight, and
heartbeat peer health -- and plan who should compute, who should wait,
and who can be served stale, *before* anything runs.

This module is that planner.  It is pure and offline: plain dicts in,
plain dicts out, nothing executed, no network, no files (the CLI only
reads the JSON it is handed).  Inputs use the shapes the rest of
megacook already produces:

* jobs:     ``{"id", "cache_key", "submitter"/"agent", "state",
  "created_ts"}`` (remote_queue rows; any ``prompt`` is ignored)
* entries:  ``{"key", "expires"}`` or a ``{key: {"expires": ...}}``
  mapping (the persisted ResponseCache record shape), optionally
  ``age_seconds`` + ``ttl_seconds`` instead of an absolute expiry
* inflight: ``{"cache_key", "job_id", "node_id", "started_ts"}``
* peers:    ``{"node_id"/"peer_id", "peer_status", "ts", "seq"}``
  (heartbeat tick / message shapes)

Verdicts per coalescing group: ``serve_fresh``,
``serve_fresh_refresh_ahead``, ``stale_while_revalidate`` (serve the
stale entry to everyone, one leader revalidates), ``wait_inflight``
(a computation is already running -- do not duplicate it) and
``elect_leader`` (oldest job computes, the rest wait on it).

Safety rules, fail-closed throughout:

* Private jobs/entries/inflight work (``private``/``trust="private"``)
  are never coalesced or shared across submitters, and a private job
  is never served a public entry or vice versa.  A private job with
  no submitter is an isolated singleton.
* NaN/inf/bool ages and expiries never count as fresh (NaN comparisons
  are all False, which is exactly how entries used to never expire).
  A NaN-age in-flight computation is not proof of death either, so
  waiters still wait rather than spend a duplicate computation --
  unless its heartbeat peer is down or it is older than
  ``max_inflight_age_seconds``, in which case a new leader is elected.
* Output is hashes and counts only: cache keys, job ids, submitters
  and node ids are emitted as truncated SHA-256 fingerprints, and
  prompt/response text is never read, let alone echoed.
* Refreshes are jittered deterministically (hash of the group) so
  entries that share an expiry do not re-align into the next stampede.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time

_MAX_ITEMS = 20_000
_MAX_INPUT_BYTES = 5_000_000
_PENDING_STATES = {"pending", "queued", "waiting", "ready", ""}
_PEER_RANK = {"healthy": 0, "degraded": 1, "unknown": 2, "down": 3}

_DEFAULTS = {
    "stale_window_seconds": 300.0,
    "refresh_ahead_seconds": 30.0,
    "jitter_window_seconds": 60.0,
    "max_inflight_age_seconds": 1800.0,
}


def _finite(value):
    """Finite float for a real int/float, else None (bool is not a number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value, limit):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and len(value) <= limit else None


def _fingerprint(value):
    raw = str(value).encode("utf-8", "surrogatepass")
    return hashlib.sha256(raw).hexdigest()[:16]


def _fraction(seed):
    digest = hashlib.sha256(seed.encode("utf-8", "surrogatepass")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _is_private(record):
    if record.get("private") is True or record.get("cache_private") is True:
        return True
    for field in ("trust", "visibility", "scope"):
        value = record.get(field)
        if isinstance(value, str) and value.strip().lower() in (
                "private", "owner-only", "owner_only"):
            return True
    return False


def _submitter(record):
    for field in ("submitter", "agent", "owner", "user", "submitted_by"):
        value = _text(record.get(field), 256)
        if value:
            return value
    return None


def _cache_key(record):
    for field in ("cache_key", "key", "hash", "request_hash"):
        value = _text(record.get(field), 1024)
        if value:
            return value
    return None


def _as_list(value, mapping_key=None):
    """List from a list/tuple, a {key: record} mapping, or one record."""
    if value is None:
        return []
    if isinstance(value, dict):
        # A single record has scalar-ish identity fields; a mapping of
        # records has dict values.  Treat {key: {...}} as records with
        # the mapping key filled in (persisted-cache / queue shapes).
        if value and all(isinstance(v, dict) for v in value.values()) \
                and not any(k in value for k in
                            ("id", "cache_key", "key", "node_id", "peer_id",
                             "peer_status", "expires")):
            out = []
            for key, record in value.items():
                record = dict(record)
                if mapping_key and not record.get(mapping_key):
                    record[mapping_key] = key
                out.append(record)
            return out
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _age(record, now, age_fields, ts_fields):
    """(age_seconds or None, saw_invalid).  Future stamps clamp to 0."""
    for field in age_fields:
        if field in record and record[field] is not None:
            age = _finite(record[field])
            if age is None or age < 0:
                return None, True
            return age, False
    for field in ts_fields:
        if field in record and record[field] is not None:
            stamp = _finite(record[field])
            if stamp is None:
                return None, True
            if now is None:
                return None, False
            return max(0.0, now - stamp), False
    return None, False


def _entry_expiry(record, now):
    """(expires_at or None, saw_invalid)."""
    for field in ("expires", "expires_at", "expires_ts", "expiry_ts"):
        if field in record and record[field] is not None:
            expires = _finite(record[field])
            return (expires, False) if expires is not None else (None, True)
    ttl = None
    for field in ("ttl_seconds", "ttl"):
        if field in record and record[field] is not None:
            ttl = _finite(record[field])
            if ttl is None or ttl <= 0:
                return None, True
            break
    if ttl is not None and now is not None:
        age, invalid = _age(record, now, ("age_seconds",),
                            ("stored_at", "created_ts", "stored_ts"))
        if age is not None:
            return now - age + ttl, False
        if invalid:
            return None, True
    return None, True


def _peer_status(record, now):
    raw = record.get("peer_status", record.get("status"))
    if isinstance(raw, str) and raw.strip():
        status = raw.strip().lower()
        if status in ("healthy", "ok", "up"):
            return "healthy"
        if status in ("degraded", "warn", "warning"):
            return "degraded"
        if status in ("down", "dead", "offline"):
            return "down"
        return "unknown"
    stamp = None
    for field in ("ts", "last_peer_ts", "peer_ts", "last_seen_ts"):
        if field in record and record[field] is not None:
            stamp = _finite(record[field])
            if stamp is None:
                return "down"  # NaN heartbeat is not a healthy peer
            break
    if stamp is None or now is None:
        return "unknown"
    age = now - stamp
    if age < -300:
        return "down"  # absurd future stamp pins a peer healthy: refuse
    if age <= 45:
        return "healthy"
    if age <= 180:
        return "degraded"
    return "down"


def plan_cache_stampede(payload=None, *, jobs=None, entries=None,
                        inflight=None, peers=None, now=None,
                        stale_window_seconds=None,
                        refresh_ahead_seconds=None,
                        jitter_window_seconds=None,
                        max_inflight_age_seconds=None):
    """Plan coalescing for pending jobs.  Pure; executes nothing.

    ``payload`` may be one dict with jobs/entries/inflight/peers/now
    (plus config) keys, or pass each part as a keyword.  Pass ``now``
    for a deterministic plan; it defaults to the current time.
    """
    if isinstance(payload, (list, tuple)):
        payload = {"jobs": list(payload)}
    if not isinstance(payload, dict):
        payload = {}
    jobs = jobs if jobs is not None else payload.get(
        "jobs", payload.get("pending", payload.get("queue")))
    entries = entries if entries is not None else payload.get(
        "entries", payload.get("cache_entries", payload.get("cache")))
    inflight = inflight if inflight is not None else payload.get(
        "inflight", payload.get("in_flight", payload.get("running")))
    peers = peers if peers is not None else payload.get(
        "peers", payload.get("heartbeat_peers", payload.get("heartbeat")))
    if now is None:
        now = payload.get("now")

    summary = {
        "jobs_seen": 0, "jobs_planned": 0, "groups": 0,
        "leaders_elected": 0, "revalidators": 0, "waiters_coalesced": 0,
        "cache_hits": 0, "stale_served": 0, "inflight_waits": 0,
        "private_groups": 0, "computations_planned": 0,
        "computations_saved": 0, "duplicate_jobs": 0,
        "skipped_nonpending": 0, "invalid_jobs": 0, "invalid_entries": 0,
        "duplicate_entries": 0, "invalid_inflight": 0,
        "redundant_inflight": 0, "invalid_peers": 0, "invalid_ages": 0,
        "invalid_config": 0, "truncated": 0,
        "groups_without_available_peer": 0,
    }

    config = {}
    given = {"stale_window_seconds": stale_window_seconds,
             "refresh_ahead_seconds": refresh_ahead_seconds,
             "jitter_window_seconds": jitter_window_seconds,
             "max_inflight_age_seconds": max_inflight_age_seconds}
    for name, default in _DEFAULTS.items():
        value = given[name] if given[name] is not None else payload.get(name)
        if value is None:
            config[name] = default
            continue
        number = _finite(value)
        if number is None or number < 0:
            summary["invalid_config"] += 1
            config[name] = default
        else:
            config[name] = number

    if now is None:
        now_value = time.time()
    else:
        now_value = _finite(now)  # None => cannot judge freshness at all
        if now_value is None:
            summary["invalid_config"] += 1

    def capped(items):
        items = _as_list(items[0], items[1]) if isinstance(items, tuple) \
            else _as_list(items)
        if len(items) > _MAX_ITEMS:
            summary["truncated"] += len(items) - _MAX_ITEMS
            items = items[:_MAX_ITEMS]
        return items

    # -- heartbeat peers --------------------------------------------------
    peer_by_node = {}
    for record in capped(peers):
        if not isinstance(record, dict):
            summary["invalid_peers"] += 1
            continue
        node = _text(record.get("node_id") or record.get("peer_id")
                     or record.get("node") or record.get("peer"), 256)
        if not node:
            summary["invalid_peers"] += 1
            continue
        seq = _finite(record.get("seq"))
        candidate = {"node": node, "seq": seq if seq is not None else -1,
                     "status": _peer_status(record, now_value)}
        old = peer_by_node.get(node)
        if old is None or candidate["seq"] >= old["seq"]:
            peer_by_node[node] = candidate
    peer_counts = {"healthy": 0, "degraded": 0, "down": 0, "unknown": 0,
                   "invalid": summary["invalid_peers"]}
    for peer in peer_by_node.values():
        peer_counts[peer["status"]] += 1
    available_peers = sorted(
        (p for p in peer_by_node.values()
         if p["status"] in ("healthy", "degraded")),
        key=lambda p: (_PEER_RANK[p["status"]], _fingerprint(p["node"])))

    # -- cache entries, scoped so private/public never cross --------------
    entry_by_scope = {}
    for record in capped((entries, "key")):
        if not isinstance(record, dict):
            summary["invalid_entries"] += 1
            continue
        key = _cache_key(record)
        if not key:
            summary["invalid_entries"] += 1
            continue
        private = _is_private(record)
        submitter = _submitter(record) if private else None
        if private and not submitter:
            summary["invalid_entries"] += 1  # unownable: never serve it
            continue
        expires, invalid = _entry_expiry(record, now_value)
        if invalid:
            summary["invalid_ages"] += 1
        scope = ("private" if private else "public", key, submitter or "")
        candidate = {"expires": expires}
        old = entry_by_scope.get(scope)
        if old is not None:
            summary["duplicate_entries"] += 1
            # Keep the latest valid expiry; a valid record beats a
            # NaN-expiry duplicate, never the other way round.
            if old["expires"] is not None and (
                    expires is None or old["expires"] >= expires):
                continue
        entry_by_scope[scope] = candidate

    # -- in-flight computations, same scoping ------------------------------
    inflight_by_scope = {}
    for record in capped((inflight, "cache_key")):
        if not isinstance(record, dict):
            summary["invalid_inflight"] += 1
            continue
        key = _cache_key(record)
        if not key:
            summary["invalid_inflight"] += 1
            continue
        private = _is_private(record)
        submitter = _submitter(record) if private else None
        if private and not submitter:
            summary["invalid_inflight"] += 1
            continue
        age, invalid = _age(record, now_value, ("age_seconds",),
                            ("started_ts", "started_at_ts"))
        if invalid:
            summary["invalid_ages"] += 1
        node = _text(record.get("node_id") or record.get("peer_id")
                     or record.get("node") or record.get("peer"), 256)
        if node in peer_by_node:
            peer_status = peer_by_node[node]["status"]
        elif isinstance(record.get("peer_status"), str):
            peer_status = _peer_status(record, now_value)
        else:
            peer_status = "unknown"
        job_id = _text(record.get("job_id") or record.get("id"), 256)
        scope = ("private" if private else "public", key, submitter or "")
        inflight_by_scope.setdefault(scope, []).append({
            "age": age, "peer_status": peer_status,
            "job_hash": _fingerprint(job_id) if job_id else None,
        })

    # -- pending jobs -> coalescing groups ---------------------------------
    groups = {}
    seen_job_ids = set()
    raw_jobs = capped((jobs, "id"))
    summary["jobs_seen"] = len(raw_jobs)
    for index, record in enumerate(raw_jobs):
        if not isinstance(record, dict):
            summary["invalid_jobs"] += 1
            continue
        state = record.get("state", record.get("status", "pending"))
        if not isinstance(state, str) \
                or state.strip().lower() not in _PENDING_STATES:
            summary["skipped_nonpending"] += 1
            continue
        key = _cache_key(record)
        if not key:
            summary["invalid_jobs"] += 1
            continue
        job_id = _text(record.get("id") or record.get("job_id"), 256)
        if job_id is not None:
            if job_id in seen_job_ids:
                summary["duplicate_jobs"] += 1
                continue
            seen_job_ids.add(job_id)
        else:
            job_id = f"anonymous-{index}-{key}"
        age, invalid = _age(
            record, now_value,
            ("age_seconds", "queued_age_seconds", "wait_seconds"),
            ("created_ts", "created_at_ts", "enqueued_ts"))
        if invalid:
            summary["invalid_ages"] += 1
        private = _is_private(record)
        submitter = _submitter(record) if private else None
        if private and not submitter:
            # Unknown owner: isolate, never coalesce with anyone.
            scope = ("private", key, f"\x00singleton\x00{job_id}")
        elif private:
            scope = ("private", key, submitter)
        else:
            scope = ("public", key, "")
        group = groups.setdefault(scope, {
            "scope": scope, "key": key, "private": private,
            "submitter": submitter, "jobs": [],
        })
        group["jobs"].append({"id": job_id, "age": age})
        summary["jobs_planned"] += 1

    # -- verdict per group --------------------------------------------------
    planned = []
    for scope in sorted(groups, key=lambda s: (_fingerprint(s[1]), s[0],
                                               _fingerprint(s[2]))):
        group = groups[scope]
        # Oldest waiter leads; unknown/NaN ages sort last, ties by hash.
        members = sorted(
            group["jobs"],
            key=lambda j: (j["age"] is None, -(j["age"] or 0.0),
                           _fingerprint(j["id"])))
        count = len(members)
        entry = entry_by_scope.get(scope)
        reasons = []
        if entry is None:
            entry_state, expires = "missing", None
        elif entry["expires"] is None or now_value is None:
            entry_state, expires = "invalid", entry["expires"]
            reasons.append("entry_expiry_invalid")
        elif entry["expires"] > now_value:
            entry_state, expires = "fresh", entry["expires"]
        elif now_value - entry["expires"] <= config["stale_window_seconds"]:
            entry_state, expires = "stale", entry["expires"]
        else:
            entry_state, expires = "expired", entry["expires"]

        candidates = inflight_by_scope.get(scope, [])
        if len(candidates) > 1:
            summary["redundant_inflight"] += len(candidates) - 1
        usable = []
        for cand in candidates:
            if cand["peer_status"] == "down":
                reasons.append("inflight_peer_down")
            elif cand["age"] is not None and \
                    cand["age"] > config["max_inflight_age_seconds"]:
                reasons.append("inflight_abandoned")
            else:
                if cand["age"] is None:
                    reasons.append("inflight_age_unknown")
                usable.append(cand)
        usable.sort(key=lambda c: (_PEER_RANK[c["peer_status"]],
                                   c["age"] is None, -(c["age"] or 0.0)))
        running = usable[0] if usable else None

        leader = None
        serve = waiters = computations = 0
        if entry_state == "fresh":
            serve = count
            summary["cache_hits"] += count
            near_expiry = expires - now_value <= \
                config["refresh_ahead_seconds"]
            if near_expiry and running is None and \
                    config["refresh_ahead_seconds"] > 0:
                verdict = "serve_fresh_refresh_ahead"
                leader, computations = members[0], 1
                reasons.append("expiry_within_refresh_ahead")
            else:
                verdict = "serve_fresh"
                if running is not None:
                    reasons.append("refresh_already_inflight")
        elif entry_state == "stale":
            verdict = "stale_while_revalidate"
            serve = count
            summary["stale_served"] += count
            if running is not None:
                reasons.append("revalidation_already_inflight")
            else:
                leader, computations = members[0], 1
        elif running is not None:
            verdict = "wait_inflight"
            waiters = count
            summary["inflight_waits"] += count
        else:
            verdict = "elect_leader"
            leader, computations = members[0], 1
            waiters = count - 1
            summary["leaders_elected"] += 1
        if computations and verdict != "elect_leader":
            summary["revalidators"] += 1
        if group["private"]:
            summary["private_groups"] += 1
        summary["waiters_coalesced"] += waiters
        summary["computations_planned"] += computations
        summary["computations_saved"] += count - computations

        # Deterministic jitter so shared expiries spread out again.
        refresh = None
        if computations and entry_state in ("fresh", "stale", "expired",
                                           "invalid"):
            if entry_state == "fresh":
                base = max(0.0, expires - config["refresh_ahead_seconds"]
                           - now_value)
                span = min(config["jitter_window_seconds"],
                           config["refresh_ahead_seconds"])
            else:
                base, span = 0.0, config["jitter_window_seconds"]
            jitter = _fraction("\x00".join(scope)) * span
            delay = round(base + jitter, 3)
            refresh = {
                "jitter_seconds": round(jitter, 3),
                "delay_seconds": delay,
                "refresh_at": round(now_value + delay, 3)
                if now_value is not None else None,
            }

        planned.append({
            "key_hash": _fingerprint(group["key"]),
            "scope": "private" if group["private"] else "public",
            "submitter_hash": _fingerprint(group["submitter"])
            if group["submitter"] else None,
            "verdict": verdict,
            "reasons": sorted(set(reasons)),
            "entry_state": entry_state,
            "entry_expires_at": expires,
            "seconds_to_expiry": round(expires - now_value, 3)
            if expires is not None and now_value is not None
            and expires > now_value else None,
            "stale_age_seconds": round(now_value - expires, 3)
            if expires is not None and now_value is not None
            and expires <= now_value else None,
            "job_count": count,
            "leader_job_hash": _fingerprint(leader["id"]) if leader else None,
            "waiter_job_hashes": [_fingerprint(j["id"]) for j in members
                                  if leader is None or j is not leader]
            if waiters else [],
            "waiter_count": waiters,
            "serve_count": serve,
            "inflight_count": len(candidates),
            "inflight_leader_job_hash": running["job_hash"]
            if running else None,
            "assigned_peer_hash": None,
            "computations_planned": computations,
            "computations_saved": count - computations,
            "refresh": refresh,
        })
    summary["groups"] = len(planned)

    # -- peer suggestion, then jittered refresh schedule -------------------
    computing = sorted(
        (g for g in planned if g["computations_planned"]),
        key=lambda g: (g["refresh"]["delay_seconds"] if g["refresh"] else 0.0,
                       g["key_hash"]))
    if peer_by_node:
        for index, group in enumerate(computing):
            if available_peers:
                peer = available_peers[index % len(available_peers)]
                group["assigned_peer_hash"] = _fingerprint(peer["node"])
            else:
                summary["groups_without_available_peer"] += 1

    schedule = [g for g in planned if g["refresh"] is not None]
    schedule.sort(key=lambda g: (g["refresh"]["delay_seconds"],
                                 g["key_hash"], g["leader_job_hash"] or ""))
    refresh_schedule = []
    for rank, group in enumerate(schedule, 1):
        group["refresh"]["rank"] = rank
        refresh_schedule.append({
            "rank": rank,
            "key_hash": group["key_hash"],
            "scope": group["scope"],
            "verdict": group["verdict"],
            "jitter_seconds": group["refresh"]["jitter_seconds"],
            "delay_seconds": group["refresh"]["delay_seconds"],
            "refresh_at": group["refresh"]["refresh_at"],
            "leader_job_hash": group["leader_job_hash"],
            "assigned_peer_hash": group["assigned_peer_hash"],
        })

    return {
        "ok": True,
        "executes": False,
        "now": now_value,
        "config": config,
        "summary": summary,
        "peers": peer_counts,
        "groups": planned,
        "refresh_schedule": refresh_schedule,
    }


# Short alias for callers that think in stampedes, not cache keys.
plan_stampede = plan_cache_stampede


def _reject_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key")
        obj[key] = value
    return obj


def main(argv=None, stdin=None, stdout=None, stderr=None):
    """CLI: read one JSON payload (file or stdin), print the plan.

    Executes nothing; the plan is advice for whoever owns the queue.
    """
    parser = argparse.ArgumentParser(
        prog="cache_stampede_flow",
        description="Offline cache-stampede/coalescing planner "
                    "(hashes and counts only; executes nothing).")
    parser.add_argument("--input", metavar="PATH",
                        help="JSON payload file (default: stdin)")
    parser.add_argument("--now", type=float, default=None)
    parser.add_argument("--stale-window-seconds", type=float, default=None)
    parser.add_argument("--refresh-ahead-seconds", type=float, default=None)
    parser.add_argument("--jitter-window-seconds", type=float, default=None)
    parser.add_argument("--max-inflight-age-seconds", type=float,
                        default=None)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args(argv)
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    stderr = stderr if stderr is not None else sys.stderr
    try:
        if args.input:
            with open(args.input, encoding="utf-8") as handle:
                text = handle.read(_MAX_INPUT_BYTES + 1)
        else:
            text = stdin.read(_MAX_INPUT_BYTES + 1)
        if len(text) > _MAX_INPUT_BYTES:
            raise ValueError("input too large")
        # NaN/Infinity literals are accepted here and then sanitised by
        # the planner (never fresh, never echoed); duplicate keys are not.
        payload = json.loads(text, object_pairs_hook=_reject_duplicates)
        if not isinstance(payload, (dict, list)):
            raise ValueError("payload must be an object or a job list")
    except (OSError, ValueError):
        print("cache_stampede_flow: invalid JSON input", file=stderr)
        return 2
    plan = plan_cache_stampede(
        payload, now=args.now,
        stale_window_seconds=args.stale_window_seconds,
        refresh_ahead_seconds=args.refresh_ahead_seconds,
        jitter_window_seconds=args.jitter_window_seconds,
        max_inflight_age_seconds=args.max_inflight_age_seconds)
    json.dump(plan, stdout, allow_nan=False, sort_keys=True,
              indent=2 if args.pretty else None)
    stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
