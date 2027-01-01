"""Peer version-skew compatibility planner (offline, executes nothing).

Composes the shapes megacook already has -- heartbeat peer messages
(``{"node_id": ..., "status": {...}}``, see heartbeat.py) and the routing
task classes / ``allowed_classes`` allowlist semantics (routing.py:
an absent/empty allowlist means every class) -- into one plan:

* a compatibility matrix of every peer against every job class, judged
  against a minimum (and optional maximum) supported version plus each
  class's own version window, so a peer that is too old or too new is
  shown exactly which job classes it may not claim, and why;
* peers whose version is missing or malformed are *unknown*: flagged,
  ineligible for every class (fail closed, never guessed at), and they
  block the rolling plan until identified;
* a safe rolling-upgrade order to a target version: one failure domain
  at a time (domains are finished before the next starts, one peer at a
  time inside a domain), quorum of claim-capable peers kept at every
  step, and live leases drained -- finished, never interrupted --
  before that peer's upgrade step.

Input is one JSON object on stdin, e.g.::

    {"minimum_supported_version": "1.2.0",
     "maximum_supported_version": "2.9.9",
     "target_version": "2.0.0",
     "quorum": 2,
     "job_classes": [{"id": "code", "minimum_version": "1.5.0"},
                     {"id": "chat"}],
     "peers": [{"node_id": "rig-a",
                "status": {"version": "1.4.0", "domain": "rack-1",
                           "live_leases": 2}},
               {"id": "rig-b", "version": "2.0.0", "domain": "rack-2",
                "allowed_classes": ["chat"]}]}

``job_classes`` defaults to routing.TASK_CLASSES at the minimum
supported version; ``target_version`` defaults to the newest known peer
version (else the minimum); ``quorum`` defaults to a majority of peers.
A peer may be flat or heartbeat-shaped; its version may sit at the top
level or in ``status`` under ``version``/``megacook_version``; live
leases may be a ``live_leases`` count or a ``leases`` list (counted,
never echoed).

Malformed *configuration* (bad minimum/target/class versions, duplicate
ids, bool/NaN/huge numbers, over-cap input) is rejected with exit 2.
A malformed *peer* version only makes that peer unknown/ineligible.
Output carries ids, validated version strings and counts only -- never
arbitrary input values. Linux only, £0, no new dependencies, gates
(kill switch / spend wall / sendguard / leases / yes-gate) untouched:
this plans, it does not upgrade, claim, kill or send anything.

    python -m megacook.version_skew_flow [--json] < plan.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from .routing import TASK_CLASSES

MAX_STDIN_BYTES = 1_000_000
MAX_PEERS = 512
MAX_JOB_CLASSES = 64
MAX_LIVE_LEASES = 100_000
MAX_ID_LEN = 128
MAX_VERSION_LEN = 32
MAX_VERSION_COMPONENT = 999_999
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){0,3}$")


class PlanError(ValueError):
    """Invalid input; str(exc) is a bare code, never an input value."""


def parse_version(value):
    """Strict version -> 4-tuple of ints, or None if malformed.

    Only canonical dotted-numeric strings count ("1", "1.2", "1.2.3",
    "1.2.3.4"; no leading zeros, signs, suffixes, whitespace, bools or
    numbers). Anything else is unknown, never coerced.
    """
    if not isinstance(value, str) or len(value) > MAX_VERSION_LEN \
            or not _VERSION_RE.fullmatch(value):
        return None
    parts = [int(p) for p in value.split(".")]
    if any(p > MAX_VERSION_COMPONENT for p in parts):
        return None
    return tuple(parts + [0] * (4 - len(parts)))


def _format_version(parts):
    trimmed = list(parts)
    while len(trimmed) > 3 and trimmed[-1] == 0:
        trimmed.pop()
    return ".".join(str(p) for p in trimmed)


def _valid_id(value):
    return isinstance(value, str) and 0 < len(value) <= MAX_ID_LEN \
        and bool(_ID_RE.fullmatch(value))


def _config_version(payload, key, required=False):
    raw = payload.get(key)
    if raw is None:
        if required:
            raise PlanError(f"missing_{key}")
        return None
    parsed = parse_version(raw)
    if parsed is None:
        raise PlanError(f"invalid_{key}")
    return parsed


def _job_classes(payload, minimum):
    raw = payload.get("job_classes")
    if raw is None:
        return [{"id": name, "minimum": minimum, "maximum": None}
                for name in TASK_CLASSES]
    if not isinstance(raw, list) or not raw or len(raw) > MAX_JOB_CLASSES:
        raise PlanError("invalid_job_classes")
    classes, seen = [], set()
    for entry in raw:
        if not isinstance(entry, dict) or not _valid_id(entry.get("id")):
            raise PlanError("invalid_job_class")
        if entry["id"] in seen:
            raise PlanError("duplicate_job_class")
        seen.add(entry["id"])
        low = _config_version(entry, "minimum_version") or minimum
        high = _config_version(entry, "maximum_version")
        if high is not None and low > high:
            raise PlanError("invalid_job_class_window")
        classes.append({"id": entry["id"], "minimum": low, "maximum": high})
    return classes


def _peer_field(peer, status, *keys):
    found = [source[key] for source in (peer, status) for key in keys
             if key in source]
    if not found:
        return None, False
    if any(value != found[0] for value in found[1:]):
        raise PlanError("conflicting_peer_field")
    return found[0], True


def _live_leases(peer, status):
    counts = []
    for source in (peer, status):
        if "live_leases" in source:
            value = source["live_leases"]
            if type(value) is not int or not 0 <= value <= MAX_LIVE_LEASES:
                raise PlanError("invalid_live_leases")
            counts.append(value)
        if "leases" in source:
            value = source["leases"]
            if not isinstance(value, list) or len(value) > MAX_LIVE_LEASES:
                raise PlanError("invalid_leases")
            counts.append(len(value))
    if len(set(counts)) > 1:
        raise PlanError("conflicting_live_leases")
    return counts[0] if counts else 0


def _peers(payload, class_ids):
    raw = payload.get("peers")
    if not isinstance(raw, list) or not raw or len(raw) > MAX_PEERS:
        raise PlanError("invalid_peers")
    peers, seen = [], set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise PlanError("invalid_peer")
        status = entry.get("status", {})
        if not isinstance(status, dict):
            raise PlanError("invalid_peer_status")
        peer_id, _ = _peer_field(entry, status, "id", "node_id", "peer_id")
        alt_id, _ = _peer_field(entry, {}, "node_id")
        if "id" in entry and alt_id is not None and entry["id"] != alt_id:
            raise PlanError("conflicting_peer_id")
        if not _valid_id(peer_id):
            raise PlanError("invalid_peer_id")
        if peer_id in seen:
            raise PlanError("duplicate_peer_id")
        seen.add(peer_id)
        domain, has_domain = _peer_field(entry, status, "domain",
                                         "failure_domain")
        if has_domain and not _valid_id(domain):
            raise PlanError("invalid_peer_domain")
        raw_version, _ = _peer_field(entry, status, "version",
                                     "megacook_version", "peer_version")
        allowed, has_allowed = _peer_field(entry, status, "allowed_classes",
                                           "job_classes")
        if has_allowed:
            if not isinstance(allowed, list) \
                    or len(allowed) > MAX_JOB_CLASSES \
                    or any(not _valid_id(a) or a not in class_ids
                           for a in allowed) \
                    or len(set(allowed)) != len(allowed):
                raise PlanError("invalid_allowed_classes")
            allowed = set(allowed) or None  # empty = all, as in routing
        else:
            allowed = None
        peers.append({
            "id": peer_id,
            "domain": domain if has_domain else "default",
            "version": parse_version(raw_version),  # None = unknown
            "live_leases": _live_leases(entry, status),
            "allowed": allowed,
        })
    return peers


def _claim_reason(peer, job_class, minimum, maximum, version):
    """Why ``version`` of this peer may/may not claim the class."""
    if version is None:
        return "unknown_version"
    if version < minimum:
        return "too_old"
    if maximum is not None and version > maximum:
        return "too_new"
    if peer["allowed"] is not None and job_class["id"] not in peer["allowed"]:
        return "not_in_peer_allowlist"
    if version < job_class["minimum"]:
        return "below_class_minimum"
    if job_class["maximum"] is not None and version > job_class["maximum"]:
        return "above_class_maximum"
    return "ok"


def _eligible(peer, classes, minimum, maximum, version):
    """Claim-capable: compatible and able to claim at least one class."""
    return any(_claim_reason(peer, c, minimum, maximum, version) == "ok"
               for c in classes)


def plan_version_skew(payload):
    """Compatibility matrix + rolling-upgrade plan for one payload dict.

    Raises PlanError (bare code) on malformed configuration. Pure: no
    I/O, no execution, no spend.
    """
    if not isinstance(payload, dict):
        raise PlanError("invalid_payload")
    minimum = _config_version(payload, "minimum_supported_version",
                              required=True)
    maximum = _config_version(payload, "maximum_supported_version")
    if maximum is not None and maximum < minimum:
        raise PlanError("invalid_version_window")
    classes = _job_classes(payload, minimum)
    peers = _peers(payload, {c["id"] for c in classes})

    target = _config_version(payload, "target_version")
    if target is None:
        known = [p["version"] for p in peers if p["version"] is not None]
        target = max(known) if known else minimum
    if target < minimum or (maximum is not None and target > maximum):
        raise PlanError("invalid_target_version")

    quorum = payload.get("quorum", payload.get("minimum_available"))
    if "quorum" in payload and "minimum_available" in payload \
            and payload["quorum"] != payload["minimum_available"]:
        raise PlanError("conflicting_quorum")
    if quorum is None:
        quorum = len(peers) // 2 + 1
    if type(quorum) is not int or not 1 <= quorum <= len(peers):
        raise PlanError("invalid_quorum")

    peer_rows, matrix = [], {}
    coverage = {c["id"]: [] for c in classes}
    for peer in sorted(peers, key=lambda p: p["id"]):
        version = peer["version"]
        if version is None:
            state = "unknown"
        elif version < minimum:
            state = "too_old"
        elif maximum is not None and version > maximum:
            state = "too_new"
        else:
            state = "compatible"
        if version is None:
            skew = "unknown"
        elif version < target:
            skew = "behind_target"
        elif version > target:
            skew = "ahead_of_target"
        else:
            skew = "at_target"
        cells, claimable = {}, []
        for job_class in classes:
            reason = _claim_reason(peer, job_class, minimum, maximum, version)
            cells[job_class["id"]] = {"claimable": reason == "ok",
                                      "reason": reason}
            if reason == "ok":
                claimable.append(job_class["id"])
                coverage[job_class["id"]].append(peer["id"])
        matrix[peer["id"]] = cells
        peer_rows.append({
            "id": peer["id"],
            "domain": peer["domain"],
            "version": _format_version(version) if version else None,
            "state": state,
            "skew": skew,
            "eligible": bool(claimable),
            "claimable_classes": claimable,
            "live_leases": peer["live_leases"],
            "_peer": peer,
        })

    # Rolling order: domains finished one at a time (domain holding the
    # oldest peer first), oldest peer first inside a domain. Simulate
    # eligibility so every step shows quorum before/during/after; a peer
    # being upgraded is unavailable, and its live leases must drain
    # (finish) before the step starts -- they are never interrupted.
    upgrading = [r for r in peer_rows
                 if r["_peer"]["version"] is not None
                 and r["_peer"]["version"] < target]
    domains = {}
    for row in upgrading:
        domains.setdefault(row["domain"], []).append(row)
    ordered_domains = sorted(
        domains,
        key=lambda d: (min(r["_peer"]["version"] for r in domains[d]), d))
    eligible_now = {r["id"] for r in peer_rows if r["eligible"]}
    steps = []
    for domain in ordered_domains:
        for row in sorted(domains[domain],
                          key=lambda r: (r["_peer"]["version"], r["id"])):
            before = len(eligible_now)
            during = before - (1 if row["id"] in eligible_now else 0)
            steps.append({
                "order": len(steps) + 1,
                "peer_id": row["id"],
                "domain": domain,
                "from_version": row["version"],
                "to_version": _format_version(target),
                "action": "drain_then_upgrade" if row["live_leases"]
                          else "upgrade",
                "drain_required": bool(row["live_leases"]),
                "live_leases_to_finish": row["live_leases"],
                "eligible_before": before,
                "eligible_during": during,
                "quorum": quorum,
                "quorum_ok": during >= quorum,
            })
            if _eligible(row["_peer"], classes, minimum, maximum, target):
                eligible_now.add(row["id"])
            else:
                eligible_now.discard(row["id"])
            steps[-1]["eligible_after"] = len(eligible_now)

    blocked = [{"peer_id": r["id"], "reason": "unknown_version"}
               for r in peer_rows if r["state"] == "unknown"]
    blocked += [{"peer_id": r["id"], "reason": "too_new_no_downgrade"}
                for r in peer_rows if r["state"] == "too_new"]
    initial_eligible = sum(1 for r in peer_rows if r["eligible"])
    quorum_kept = initial_eligible >= quorum \
        and all(s["quorum_ok"] for s in steps)
    for row in peer_rows:
        del row["_peer"]

    return {
        "minimum_supported_version": _format_version(minimum),
        "maximum_supported_version":
            _format_version(maximum) if maximum else None,
        "target_version": _format_version(target),
        "quorum": quorum,
        "executes_nothing": True,
        "spend_gbp": 0,
        "job_classes": [{
            "id": c["id"],
            "minimum_version": _format_version(c["minimum"]),
            "maximum_version":
                _format_version(c["maximum"]) if c["maximum"] else None,
        } for c in classes],
        "peers": peer_rows,
        "compatibility_matrix": matrix,
        "class_coverage": {
            cid: {"eligible_peer_ids": ids, "eligible_count": len(ids),
                  "uncovered": not ids}
            for cid, ids in coverage.items()
        },
        "upgrade_steps": steps,
        "blocked_peers": blocked,
        "safe_to_roll": quorum_kept
                        and not any(b["reason"] == "unknown_version"
                                    for b in blocked),
        "fully_compatible": all(r["state"] == "compatible"
                                for r in peer_rows),
        "summary": {
            "peers": len(peer_rows),
            "compatible": sum(1 for r in peer_rows
                              if r["state"] == "compatible"),
            "too_old": sum(1 for r in peer_rows if r["state"] == "too_old"),
            "too_new": sum(1 for r in peer_rows if r["state"] == "too_new"),
            "unknown_version": sum(1 for r in peer_rows
                                   if r["state"] == "unknown"),
            "eligible": initial_eligible,
            "projected_eligible": len(eligible_now),
            "upgrade_steps": len(steps),
            "blocked_peers": len(blocked),
            "live_leases_to_drain": sum(s["live_leases_to_finish"]
                                        for s in steps),
            "uncovered_classes": sum(1 for ids in coverage.values()
                                     if not ids),
        },
    }


def _strict_loads(raw):
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise PlanError("duplicate_keys")
            obj[key] = value
        return obj

    def no_constants(_name):  # NaN / Infinity / -Infinity
        raise PlanError("invalid_json_constant")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise PlanError("invalid_utf8") from None
    try:
        return json.loads(text, object_pairs_hook=no_duplicates,
                          parse_constant=no_constants)
    except PlanError:
        raise
    except (ValueError, RecursionError, MemoryError):
        raise PlanError("invalid_json") from None


def main(argv=None, stdin=None):
    parser = argparse.ArgumentParser(
        prog="version_skew_flow",
        description="Peer version-skew compatibility matrix and safe "
                    "rolling-upgrade plan from JSON on stdin "
                    "(plans only; executes nothing, £0).")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    stream = sys.stdin.buffer if stdin is None else stdin
    try:
        raw = stream.read(MAX_STDIN_BYTES + 1)
        if len(raw) > MAX_STDIN_BYTES:
            raise PlanError("input_too_large")
        report = plan_version_skew(_strict_loads(raw))
    except PlanError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        s = report["summary"]
        print(f"{s['peers']} peers: {s['compatible']} compatible, "
              f"{s['too_old']} too old, {s['too_new']} too new, "
              f"{s['unknown_version']} unknown version; "
              f"{s['eligible']} eligible (quorum {report['quorum']}), "
              f"target {report['target_version']}, "
              f"safe_to_roll={report['safe_to_roll']}")
        for step in report["upgrade_steps"]:
            print(f"step {step['order']}: {step['peer_id']} "
                  f"({step['domain']}) {step['from_version']} -> "
                  f"{step['to_version']} {step['action']} "
                  f"leases_to_finish={step['live_leases_to_finish']} "
                  f"eligible_during={step['eligible_during']} "
                  f"quorum_ok={step['quorum_ok']}")
        for blocked in report["blocked_peers"]:
            print(f"blocked: {blocked['peer_id']} {blocked['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
