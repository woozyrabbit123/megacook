"""Offline work-stealing planner for megacook's multi-rig queue.

Why: ``remote_queue`` lets any rig claim pending work, ``heartbeat`` says
whether a peer is alive, and the autoscaler knows how many workers a rig can
run -- but nothing composes those three views to answer "this rig is buried
in queued jobs while that proven-free rig sits idle; which jobs should move,
in what order?"  This module is that planner.  It is a pure function over a
JSON snapshot: it never claims, leases, sends, or spends anything.  Applying
a plan stays with the queue's own claim/lease path, so the kill switch, the
£0 spend wall, sendguard, leases and the yes-gate are untouched.

Input (one JSON object on stdin)::

    {
      "now": 1800000000,                     // optional, for heartbeat age
      "heartbeat": {"interval_seconds": 15,  // optional, config defaults
                    "miss_threshold": 3, "down_threshold": 6,
                    "max_skew_seconds": 60},
      "caps": {"max_active": 8,              // remote_queue status caps
               "per_node": {"rig": 4}, "default_per_node": 2},
      "peers": [
        {"node_id": "rig", "peer_status": "healthy", "capacity": 4,
         "active": 4, "cost": "free", "locality": "local"},
        {"node_id": "laptop", "ts": 1799999995, "seq": 41,
         "status": {"router": "ok"},         // heartbeat message shape
         "max_workers": 2, "cost": "free", "locality": "remote",
         "accept_models": ["some-free-model"]}
      ],
      "jobs": [
        {"id": "j-1", "state": "pending", "node": "rig",
         "created_ts": 1799999900, "attempts": 0, "max_attempts": 3,
         "private": false, "model": "some-free-model"},
        {"id": "j-2", "state": "leased", "node": "rig",
         "lease": {"node": "rig", "lease_until_ts": 1800000100}}
      ]
    }

Rules (all fail closed):

* Only *queued* jobs move: ``state`` is ``pending``/``queued`` and the job
  carries no lease at all.  A leased job never moves -- live, expired, or
  unknown -- because requeueing an expired lease is the queue's job, not
  the planner's.  A pending job that still carries lease fields is treated
  as unknown-leased and never moves.  Unknown states never move.
* Only idle, healthy, proven-free peers steal: heartbeat status must be
  ``healthy`` (an explicit ``peer_status`` and/or a fresh ``ts`` classified
  with the same thresholds as ``heartbeat.classify_peer``; disagreement or
  an unverifiable timestamp means not healthy), cost must be proven free
  (``cost: "free"`` or ``proven_free: true``; paid or unknown cost gets
  nothing, and any paid indicator overrides a free claim), and the peer
  must have a spare slot: load (active + queued + already stolen) below
  its capacity (declared capacity, capped by ``caps.per_node``).
* Private jobs (``private: true`` / ``privacy: "private"``; anything
  ambiguous counts as private, only an explicit public marker counts as
  public) move only to local peers (``locality: "local"`` / ``local:
  true``, with no remote indicator).
* A job moves only from an overloaded source: queued beyond the slots
  the source itself has spare (queued > capacity - active; an unknown
  or orphan source is assumed to have no spare slots), to a thief with a
  spare slot.  Jobs the source can start itself stay put, so balanced
  peers do not churn.  The global ``caps.max_active`` ceiling also
  bounds total active + stolen.
* Deterministic steal order: jobs with the fewest eligible thieves first
  (private and model-restricted jobs, so public jobs cannot consume the
  last local slot a private job needs), then most-backlogged source,
  then oldest first (``created_ts``, then id); each job goes to the
  least-loaded compatible thief, ties by id.  Output
  carries ids and counts only -- prompt/answer text in the input is
  ignored and never echoed.

Structural malformation (wrong types, bool-as-number, NaN/Infinity,
duplicate ids/keys, oversized input) raises :class:`WorkStealingError`;
the CLI exits 2.  Semantic unknowns (down peer, unknown cost, leased job)
are not errors: they are simply excluded and counted.

CLI::

    python -m megacook.work_stealing_flow [--json] < snapshot.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

MAX_INPUT_BYTES = 1024 * 1024
MAX_PEERS = 256
MAX_JOBS = 10000
MAX_CAPACITY = 1024
MAX_COUNT = 100000
MAX_TS = 4102444800.0  # 2100-01-01 UTC, mirrors heartbeat's sanity ceiling
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_PEER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

# heartbeat config defaults (megacook/config.toml [heartbeat])
_DEFAULT_HEARTBEAT = {"interval_seconds": 15.0, "miss_threshold": 3.0,
                      "down_threshold": 6.0, "max_skew_seconds": 60.0}

_QUEUED_STATES = ("pending", "queued")
_TERMINAL_STATES = ("done", "failed")


class WorkStealingError(ValueError):
    """The snapshot is structurally malformed; no plan is produced."""


# ---------------------------------------------------------------- validation
def _fail(message):
    raise WorkStealingError(message)


def _is_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _finite(value, field, low, high):
    if not _is_number(value):
        _fail(f"{field} must be a number")
    try:
        number = float(value)
    except OverflowError:
        _fail(f"{field} is out of range")
    if not math.isfinite(number) or not low <= number <= high:
        _fail(f"{field} is out of range")
    return number


def _count(value, field, high=MAX_COUNT):
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{field} must be an integer")
    if not 0 <= value <= high:
        _fail(f"{field} is out of range")
    return value


def _id(value, field, pattern=_ID_RE):
    if not isinstance(value, str) or not pattern.fullmatch(value) or ".." in value:
        _fail(f"{field} must be a safe id string")
    return value


def _alias(record, names, field):
    """The single agreed value among alias keys, or None if all absent.

    Disagreeing aliases are ambiguous input and fail closed.
    """
    found = [record[name] for name in names if name in record]
    if not found:
        return None
    if any(type(value) is not type(found[0]) or value != found[0]
           for value in found[1:]):
        _fail(f"{field} has conflicting alias values")
    return found[0]


def _opt_str(value, field, limit=128):
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > limit:
        _fail(f"{field} must be a short string")
    return value


# ------------------------------------------------------------------- parsing
def _parse_heartbeat_cfg(payload):
    cfg = dict(_DEFAULT_HEARTBEAT)
    raw = payload.get("heartbeat")
    if raw is None:
        return cfg
    if not isinstance(raw, dict):
        _fail("heartbeat must be an object")
    for key in cfg:
        if key in raw:
            cfg[key] = _finite(raw[key], f"heartbeat.{key}", 0.0, 86400.0)
    if cfg["interval_seconds"] <= 0:
        _fail("heartbeat.interval_seconds must be positive")
    if cfg["down_threshold"] < cfg["miss_threshold"]:
        _fail("heartbeat.down_threshold must be >= miss_threshold")
    return cfg


def _parse_caps(payload):
    raw = payload.get("caps")
    caps = {"max_active": None, "per_node": {}, "default_per_node": None}
    if raw is None:
        return caps
    if not isinstance(raw, dict):
        _fail("caps must be an object")
    if raw.get("max_active") is not None:
        caps["max_active"] = _count(raw["max_active"], "caps.max_active",
                                     MAX_CAPACITY * MAX_PEERS)
    if raw.get("default_per_node") is not None:
        caps["default_per_node"] = _count(raw["default_per_node"],
                                          "caps.default_per_node", MAX_CAPACITY)
    per_node = raw.get("per_node")
    if per_node is not None:
        if not isinstance(per_node, dict) or len(per_node) > MAX_PEERS:
            _fail("caps.per_node must be an object of node caps")
        for node, cap in per_node.items():
            _id(node, "caps.per_node key", _PEER_ID_RE)
            caps["per_node"][node] = _count(cap, "caps.per_node value",
                                            MAX_CAPACITY)
    return caps


def _peer_healthy(peer, now, hb_cfg):
    """Healthy only on positive proof; every doubt means not healthy."""
    explicit = _alias(peer, ("peer_status", "health"), "peer status")
    status = peer.get("status")
    if isinstance(status, str):
        if explicit is not None and explicit != status:
            _fail("peer status has conflicting alias values")
        explicit = status
    elif status is not None and not isinstance(status, dict):
        _fail("peer status must be a string or an object")
    if explicit is not None and not isinstance(explicit, str):
        _fail("peer_status must be a string")
    enabled = peer.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        _fail("peer enabled must be a boolean")
    if enabled is False:
        return False
    if isinstance(status, dict) and status.get("router") not in (None, "ok"):
        return False

    ts = _alias(peer, ("ts", "last_ts", "last_seen_ts"), "peer ts")
    seq = peer.get("seq")
    if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int)
                            or not 1 <= seq <= 2 ** 63 - 1):
        _fail("peer seq must be a positive integer")
    if ts is not None:
        ts = _finite(ts, "peer ts", 0.0, MAX_TS)
        if now is None:
            return False  # freshness unverifiable: fail closed
        age = now - ts
        if age < -hb_cfg["max_skew_seconds"]:
            return False  # timestamp from the future beyond skew
        # Same thresholds as heartbeat.classify_peer.
        if age >= hb_cfg["interval_seconds"] * hb_cfg["down_threshold"]:
            return False
        if age >= hb_cfg["interval_seconds"] * hb_cfg["miss_threshold"]:
            return False
        # A fresh timestamp proves health unless an explicit status
        # disagrees; disagreement fails closed.
        return explicit is None or explicit == "healthy"
    return explicit == "healthy"


def _peer_free(peer):
    cost = peer.get("cost")
    if cost is not None and not isinstance(cost, str):
        _fail("peer cost must be a string")
    proven = peer.get("proven_free")
    if proven is not None and not isinstance(proven, bool):
        _fail("peer proven_free must be a boolean")
    paid = peer.get("paid")
    if paid is not None and not isinstance(paid, bool):
        _fail("peer paid must be a boolean")
    if paid is True or cost == "paid":
        return False, "paid"
    if cost == "free" or proven is True:
        # A free claim contradicted by proven_free: false is not proof.
        if proven is False:
            return False, "cost_unknown"
        return True, None
    return False, "cost_unknown"


def _peer_local(peer):
    locality = peer.get("locality")
    if locality is not None and not isinstance(locality, str):
        _fail("peer locality must be a string")
    local = peer.get("local")
    if local is not None and not isinstance(local, bool):
        _fail("peer local must be a boolean")
    if locality == "remote" or local is False:
        return False
    return locality == "local" or local is True


def _parse_peers(payload, now, hb_cfg, caps):
    raw = payload.get("peers", [])
    if not isinstance(raw, list) or len(raw) > MAX_PEERS:
        _fail(f"peers must be a list of at most {MAX_PEERS}")
    peers = {}
    for entry in raw:
        if not isinstance(entry, dict):
            _fail("each peer must be an object")
        node_id = _id(_alias(entry, ("node_id", "id", "node"), "peer id"),
                      "peer id", _PEER_ID_RE)
        if node_id in peers:
            _fail(f"duplicate peer id {node_id!r}")
        capacity = _alias(entry, ("capacity", "max_workers", "target_workers",
                                  "slots"), "peer capacity")
        if capacity is not None:
            capacity = _count(capacity, "peer capacity", MAX_CAPACITY)
        cap = caps["per_node"].get(node_id, caps["default_per_node"])
        if cap is not None:
            capacity = cap if capacity is None else min(capacity, cap)
        active = _alias(entry, ("active", "current_workers", "running"),
                        "peer active")
        if active is not None:
            active = _count(active, "peer active")
        accept = _alias(entry, ("accept_models", "models"), "peer models")
        if accept is not None:
            if not isinstance(accept, list) or len(accept) > 256:
                _fail("peer accept_models must be a short list")
            accept = {_opt_str(item, "peer model") for item in accept}
            if None in accept or "" in accept:
                _fail("peer accept_models must hold model id strings")
        free, cost_reason = _peer_free(entry)
        reasons = []
        if not _peer_healthy(entry, now, hb_cfg):
            reasons.append("not_healthy")
        if not free:
            reasons.append(cost_reason)
        if capacity is None:
            reasons.append("capacity_unknown")
        peers[node_id] = {
            "node_id": node_id, "capacity": capacity,
            "declared_active": active, "accept_models": accept,
            "local": _peer_local(entry), "reasons": reasons,
            "active": 0, "queued": 0, "load": 0,
            "stolen_in": 0, "stolen_out": 0,
        }
    return peers


def _job_private(job):
    """Private unless explicitly public; ambiguity counts as private."""
    private = job.get("private")
    privacy = job.get("privacy")
    if privacy is not None and not isinstance(privacy, str):
        _fail("job privacy must be a string")
    if private is True or privacy in ("private", "local", "local_only"):
        return True
    if private is False and privacy in (None, "public"):
        return False
    if private is None and privacy == "public":
        return False
    if private is None and privacy is None:
        return False  # no privacy marker at all: ordinary public job
    return True  # "false", 1, "secret", contradictions: fail closed


def _parse_jobs(payload):
    raw = payload.get("jobs", [])
    if not isinstance(raw, list) or len(raw) > MAX_JOBS:
        _fail(f"jobs must be a list of at most {MAX_JOBS}")
    jobs = []
    seen = set()
    for entry in raw:
        if not isinstance(entry, dict):
            _fail("each job must be an object")
        job_id = _id(entry.get("id"), "job id")
        if job_id in seen:
            _fail(f"duplicate job id {job_id!r}")
        seen.add(job_id)
        state = entry.get("state")
        if not isinstance(state, str) or len(state) > 32:
            _fail("job state must be a short string")
        owner = _alias(entry, ("owner", "assigned_node", "home_node",
                               "queue_node", "source_node", "node"),
                       "job owner")
        if owner is not None:
            owner = _id(owner, "job owner", _PEER_ID_RE)
        lease = entry.get("lease")
        if lease is not None and not isinstance(lease, dict):
            _fail("job lease must be an object or null")
        lease_node = entry.get("lease_node")
        if lease_node is not None:
            lease_node = _id(lease_node, "job lease_node", _PEER_ID_RE)
        if lease is not None:
            inner = lease.get("node")
            if inner is not None:
                inner = _id(inner, "job lease node", _PEER_ID_RE)
                if lease_node is not None and lease_node != inner:
                    _fail("job lease node has conflicting values")
                lease_node = inner
            until = lease.get("lease_until_ts")
            if until is not None:
                _finite(until, "job lease_until_ts", 0.0, MAX_TS)
        if entry.get("lease_until_ts") is not None:
            _finite(entry["lease_until_ts"], "job lease_until_ts", 0.0, MAX_TS)
        has_lease = lease is not None or lease_node is not None \
            or entry.get("lease_until") is not None \
            or entry.get("lease_until_ts") is not None \
            or entry.get("lease_id") is not None
        attempts = entry.get("attempts")
        if attempts is not None:
            attempts = _count(attempts, "job attempts", 1000)
        max_attempts = entry.get("max_attempts")
        if max_attempts is not None:
            max_attempts = _count(max_attempts, "job max_attempts", 1000)
            if max_attempts < 1:
                _fail("job max_attempts must be at least 1")
        created = entry.get("created_ts")
        if created is not None:
            created = _finite(created, "job created_ts", 0.0, MAX_TS)
        jobs.append({
            "id": job_id, "state": state, "owner": owner,
            "lease_node": lease_node, "has_lease": has_lease,
            "private": _job_private(entry),
            "model": _opt_str(entry.get("model"), "job model"),
            "attempts": attempts, "max_attempts": max_attempts,
            "created_ts": created, "stolen_to": None,
        })
    return jobs


# ------------------------------------------------------------------- planner
def plan(payload):
    """Return the work-stealing plan for one snapshot dict.

    Pure and deterministic; raises WorkStealingError on malformed input.
    """
    if not isinstance(payload, dict):
        _fail("snapshot must be a JSON object")
    now = payload.get("now")
    if now is not None:
        now = _finite(now, "now", 0.0, MAX_TS)
    hb_cfg = _parse_heartbeat_cfg(payload)
    caps = _parse_caps(payload)
    peers = _parse_peers(payload, now, hb_cfg, caps)
    jobs = _parse_jobs(payload)

    # Loads: active is the worse of declared vs actually-leased (fail safe
    # against a peer understating its load); queued counts stealable-shape
    # jobs assigned to the peer.  Orphan sources (owner not a known peer,
    # or unassigned) get their own load bucket so imbalance stays honest.
    leased_on = {}
    for job in jobs:
        if job["state"] == "leased" and job["lease_node"] is not None:
            leased_on[job["lease_node"]] = leased_on.get(job["lease_node"], 0) + 1
    total_active = sum(1 for job in jobs if job["state"] == "leased")
    buckets = {}  # source id (or None) -> {"load": int, "queued": int}
    for peer in peers.values():
        peer["active"] = max(peer["declared_active"] or 0,
                             leased_on.get(peer["node_id"], 0))
        peer["load"] = peer["active"]
        buckets[peer["node_id"]] = peer
    for job in jobs:
        if job["state"] in _QUEUED_STATES and not job["has_lease"]:
            bucket = buckets.get(job["owner"])
            if bucket is None:
                bucket = buckets[job["owner"]] = {
                    "node_id": job["owner"], "load": 0, "queued": 0,
                    "stolen_out": 0}
            bucket["queued"] += 1
            bucket["load"] += 1
    for peer in peers.values():
        peer["active_before"] = peer["active"]
        peer["queued_before"] = peer["queued"]
        peer["load_before"] = peer["load"]
        if not peer["reasons"] and peer["load"] >= peer["capacity"]:
            peer["reasons"].append("no_idle_capacity")

    stealable = [job for job in jobs
                 if job["state"] in _QUEUED_STATES and not job["has_lease"]
                 and not (job["attempts"] is not None
                          and job["max_attempts"] is not None
                          and job["attempts"] >= job["max_attempts"])]
    stealable.sort(key=lambda j: (j["created_ts"] is None,
                                  j["created_ts"] or 0.0, j["id"]))
    thieves = [p for p in peers.values()
               if not any(r != "no_idle_capacity" for r in p["reasons"])
               and p["capacity"] is not None]

    def backlog(bucket):
        """Queued jobs the source cannot start itself right now."""
        capacity = bucket.get("capacity")
        if capacity is None:
            return bucket["queued"]
        spare = max(0, capacity - bucket.get("active", 0))
        return max(0, bucket["queued"] - spare)

    def compatible(job, thief):
        return (not job["private"] or thief["local"]) and (
            thief["accept_models"] is None or job["model"] is None
            or job["model"] in thief["accept_models"])

    # One greedy pass: assigning a job only shrinks source backlog and
    # thief spare slots, so a skipped job can never become movable later
    # in the pass.  Constrained jobs (fewest eligible thieves) go first.
    initial_backlog = {source_id: backlog(bucket)
                       for source_id, bucket in buckets.items()}
    ordered = sorted(
        stealable,
        key=lambda j: (sum(1 for t in thieves
                           if t["node_id"] != j["owner"]
                           and compatible(j, t)),
                       -initial_backlog.get(j["owner"], 0),
                       j["created_ts"] is None, j["created_ts"] or 0.0,
                       j["id"]))
    steals = []
    for job in ordered:
        if caps["max_active"] is not None \
                and total_active + len(steals) >= caps["max_active"]:
            break
        source = buckets[job["owner"]]
        if backlog(source) <= 0:
            continue
        candidates = [t for t in thieves
                      if t["node_id"] != job["owner"]
                      and t["load"] < t["capacity"]
                      and compatible(job, t)]
        if not candidates:
            continue
        thief = min(candidates, key=lambda t: (t["load"], t["node_id"]))
        source["load"] -= 1
        source["queued"] -= 1
        source["stolen_out"] += 1
        thief["load"] += 1
        thief["active"] += 1
        thief["stolen_in"] += 1
        job["stolen_to"] = thief["node_id"]
        steals.append({"order": len(steals) + 1, "job_id": job["id"],
                       "from": job["owner"], "to": thief["node_id"],
                       "private": job["private"]})

    def imbalance(loads):
        if not loads:
            return {"max_load": 0, "min_load": 0, "spread": 0}
        return {"max_load": max(loads), "min_load": min(loads),
                "spread": max(loads) - min(loads)}

    load_rows = []
    for source_id in sorted(buckets, key=lambda s: (s is not None, s or "")):
        bucket = buckets[source_id]
        # Peers recorded load_before; orphan buckets only ever lose jobs.
        before = bucket["load_before"] if source_id in peers \
            else bucket["queued"] + bucket["stolen_out"]
        load_rows.append({"node_id": source_id, "load_before": before,
                          "load_after": bucket["load"]})

    blocked = {"leased": 0, "unknown_lease": 0, "unknown_state": 0,
               "terminal": 0, "attempts_exhausted": 0,
               "private_no_local": 0, "model_no_match": 0,
               "no_idle_capacity": 0, "balanced": 0, "global_cap": 0}
    for job in jobs:
        if job["stolen_to"] is not None:
            continue
        if job["state"] == "leased":
            blocked["leased"] += 1
        elif job["state"] in _TERMINAL_STATES:
            blocked["terminal"] += 1
        elif job["state"] not in _QUEUED_STATES:
            blocked["unknown_state"] += 1
        elif job["has_lease"]:
            blocked["unknown_lease"] += 1
        elif job["attempts"] is not None and job["max_attempts"] is not None \
                and job["attempts"] >= job["max_attempts"]:
            blocked["attempts_exhausted"] += 1
        elif backlog(buckets[job["owner"]]) <= 0:
            blocked["balanced"] += 1
        elif caps["max_active"] is not None \
                and total_active + len(steals) >= caps["max_active"]:
            blocked["global_cap"] += 1
        else:
            others = [t for t in thieves if t["node_id"] != job["owner"]]
            if job["private"] and not any(
                    t["local"] and t["load"] < t["capacity"] for t in others):
                blocked["private_no_local"] += 1
            elif job["model"] is not None and others and all(
                    t["accept_models"] is not None
                    and job["model"] not in t["accept_models"]
                    for t in others):
                blocked["model_no_match"] += 1
            elif not any(t["load"] < t["capacity"] for t in others):
                blocked["no_idle_capacity"] += 1
            else:
                blocked["balanced"] += 1

    return {
        "ok": True,
        "steals": steals,
        "counts": {
            "peers": len(peers),
            "eligible_peers": sum(1 for p in peers.values()
                                  if not p["reasons"]),
            "jobs": len(jobs),
            "queued": sum(1 for j in jobs
                          if j["state"] in _QUEUED_STATES
                          and not j["has_lease"]),
            "stealable": len(stealable),
            "stolen": len(steals),
            "active": total_active,
            "blocked": blocked,
        },
        "imbalance": {
            "before": imbalance([r["load_before"] for r in load_rows]),
            "after": imbalance([r["load_after"] for r in load_rows]),
            "loads": load_rows,
        },
        "peers": [{
            "node_id": p["node_id"],
            "eligible": not p["reasons"],
            "reasons": list(p["reasons"]),
            "local": p["local"],
            "capacity": p["capacity"],
            "active_before": p["active_before"],
            "queued_before": p["queued_before"],
            "load_before": p["load_before"],
            "load_after": p["load"],
            "stolen_in": p["stolen_in"],
            "stolen_out": p["stolen_out"],
        } for p in (peers[k] for k in sorted(peers))],
    }


# ----------------------------------------------------------------------- CLI
def _reject_constant(value):
    raise WorkStealingError(f"non-finite JSON constant {value} is not allowed")


def _no_duplicate_keys(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise WorkStealingError(f"duplicate JSON key {key!r}")
        record[key] = value
    return record


def main(argv=None, stdin=None, stdout=None, stderr=None):
    parser = argparse.ArgumentParser(
        prog="megacook.work_stealing_flow",
        description="Offline work-stealing planner: reads a JSON snapshot "
                    "of peers and queued jobs on stdin, prints which queued "
                    "jobs idle proven-free peers should steal.")
    parser.add_argument("--json", action="store_true",
                        help="print the plan as JSON")
    args = parser.parse_args(argv)
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    try:
        raw = stdin.buffer.read(MAX_INPUT_BYTES + 1) \
            if hasattr(stdin, "buffer") else stdin.read(MAX_INPUT_BYTES + 1)
        if isinstance(raw, str):
            raw = raw.encode()
        if len(raw) > MAX_INPUT_BYTES:
            _fail(f"input is larger than {MAX_INPUT_BYTES} bytes")
        if not raw.strip():
            _fail("input is empty; expected a JSON snapshot object")
        try:
            payload = json.loads(raw.decode("utf-8"),
                                 parse_constant=_reject_constant,
                                 object_pairs_hook=_no_duplicate_keys)
        except WorkStealingError:
            raise
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            _fail(f"input is not valid JSON: {exc}")
        result = plan(payload)
    except WorkStealingError as exc:
        print(f"work_stealing_flow: {exc}", file=stderr)
        return 2
    if args.json:
        print(json.dumps(result, sort_keys=True, allow_nan=False), file=stdout)
    else:
        counts = result["counts"]
        print(f"steals: {counts['stolen']} of {counts['stealable']} "
              f"stealable queued jobs "
              f"(imbalance spread {result['imbalance']['before']['spread']} "
              f"-> {result['imbalance']['after']['spread']})", file=stdout)
        for steal in result["steals"]:
            print(f"{steal['order']}. {steal['job_id']}: "
                  f"{steal['from'] or 'unassigned'} -> {steal['to']}"
                  f"{' (private)' if steal['private'] else ''}", file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
