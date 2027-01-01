"""Staged config rollout planner (canary -> expand -> full), offline only.

Planning and gate evaluation are pure functions over plain dicts: nothing
here writes a config, contacts a peer, sends, or spends.  A caller (future
CLI/operator tooling) executes a plan; this module decides *who* gets a
proposed config first, what health/quality evidence each stage must show
before advancing, and the halt/rollback order when a stage regresses.

Invariants:
- Config values are never echoed.  Diffs and plans carry dotted paths and
  SHA-256 hashes of canonical JSON only, so a secret in either config
  (join token, credential name, ...) cannot leak through a plan, a log
  line built from one, or an error message.
- Safety-gate config is not canary-able at all: changes under
  ``security``/``sendguard``/``providers``/``extra_providers``, the kill
  switch, heartbeat secret/takeover hooks, the node join token, the
  server bind host, command hooks/adapters and the prefix guard are
  refused outright, not staged.  Those go through manual review.
- A peer is eligible only with a known software version (unknown/missing
  version fails closed), a healthy heartbeat classification, and enough
  quality samples to have a baseline worth regressing against.
- Stage evaluation fails closed: missing/thin evidence *holds* (no
  advance, no rollback), while unhealthy, below-gate, regressed or
  catastrophic evidence *halts* further stages and rolls the cumulative
  peers back to the previous config hash, newest first.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from .config import NODE_ID

MAX_PEERS = 10_000
MAX_STAGES = 10
_MAX_DEPTH = 32
_MAX_NODES = 100_000
_MAX_STRING = 65_536
_KEY_RE = re.compile(r"[A-Za-z0-9_*][A-Za-z0-9_*+-]{0,127}\Z")

DEFAULT_STAGE_FRACTIONS = (0.1, 0.25, 0.5, 1.0)

# Whole sections whose change can weaken a safety gate (£0 allowlist,
# privacy, kill switch, sendguard, credential routing).  Refused, not staged.
_SAFETY_SECTIONS = frozenset({
    "security", "sendguard", "providers", "extra_providers",
})
# Individual paths (or prefixes) outside those sections with the same power:
# command execution hooks, takeover, bind host, guard toggles, join token.
_SAFETY_PATHS = (
    "server.host",
    "nodes.join_token",
    "heartbeat.secret_env",
    "heartbeat.takeover_command",
    "heartbeat.takeover_priority",
    "heartbeat.on_peer_down",
    "alert.hook",
    "autoscaler.adapter",
    "opencode_workers.bin",
    "prefix_guard",
)
# Leaf names that are safety gates wherever they appear.
_SAFETY_LEAVES = frozenset({
    "kill_switch_path", "free_only", "send_tool_policy", "send_tool_strict",
    "private_providers", "private_patterns", "redact_denylist",
})
_SECRET_LEAF_RE = re.compile(
    r"(secret|token|password|passwd|credential|api[_-]?key|private[_-]?key"
    r"|join[_-]?token|_env\Z|owner_email)", re.IGNORECASE)


class CanaryError(ValueError):
    """A rollout cannot be planned/evaluated as asked (fail closed)."""


def _validate_value(value, depth, budget):
    """Reject non-JSON-like, non-finite, cyclic or absurdly large configs."""
    budget[0] -= 1
    if budget[0] < 0 or depth > _MAX_DEPTH:
        raise CanaryError("config is too large or too deeply nested")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        if abs(value) > 2 ** 63:
            raise CanaryError("config integer out of range")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanaryError("config numbers must be finite")
        return
    if isinstance(value, str):
        if len(value) > _MAX_STRING:
            raise CanaryError("config string too large")
        return
    if isinstance(value, list):
        for item in value:
            _validate_value(item, depth + 1, budget)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not _KEY_RE.match(key):
                raise CanaryError("config keys must be plain identifiers")
            _validate_value(item, depth + 1, budget)
        return
    raise CanaryError("config values must be tables, arrays or scalars")


def _check_config(cfg, what):
    if not isinstance(cfg, dict):
        raise CanaryError(f"{what} config must be a table")
    _validate_value(cfg, 0, [_MAX_NODES])


def _hash(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"),
                           allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _is_secret_path(path: str) -> bool:
    return bool(_SECRET_LEAF_RE.search(path.rsplit(".", 1)[-1]))


def _is_safety_path(path: str) -> bool:
    if path.split(".", 1)[0] in _SAFETY_SECTIONS:
        return True
    if path.rsplit(".", 1)[-1] in _SAFETY_LEAVES:
        return True
    return any(path == p or path.startswith(p + ".")
               or p.startswith(path + ".") for p in _SAFETY_PATHS)


def diff_config(current, proposed) -> list:
    """Path/hash-only diff; values (secret or not) are never returned."""
    _check_config(current, "current")
    _check_config(proposed, "proposed")
    changes = []

    def walk(old, new, prefix):
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted(set(old) | set(new)):
                path = f"{prefix}.{key}" if prefix else key
                if key not in old:
                    # Recurse into an added table so leaf safety paths
                    # (heartbeat.secret_env in a brand-new [heartbeat])
                    # are seen, not just the section name.
                    if isinstance(new[key], dict) and new[key]:
                        walk({}, new[key], path)
                    else:
                        changes.append(_change(path, "added", None, new[key]))
                elif key not in new:
                    if isinstance(old[key], dict) and old[key]:
                        walk(old[key], {}, path)
                    else:
                        changes.append(_change(path, "removed", old[key], None))
                else:
                    walk(old[key], new[key], path)
        elif type(old) is not type(new) or old != new:
            changes.append(_change(prefix, "changed", old, new))

    def _change(path, kind, old, new):
        return {
            "path": path,
            "kind": kind,
            "secret": _is_secret_path(path),
            "old_hash": None if kind == "added" else _hash(old),
            "new_hash": None if kind == "removed" else _hash(new),
        }

    walk(current, proposed, "")
    return changes


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _healthy(value) -> bool:
    """Heartbeat classify_peer states / local_health verdicts, fail closed."""
    if isinstance(value, dict):
        return value.get("ok") is True and value.get("status") in ("ok", "healthy")
    return value in ("healthy", "ok")


def _peer_health(peer):
    for key in ("health", "status", "heartbeat"):
        if key in peer:
            return peer[key]
    return None


def _peer_samples(peer):
    for key in ("samples", "effective_samples"):
        if key in peer:
            return _number(peer[key])
    return None


def _validate_gates(stage_fractions, min_quality, max_quality_drop,
                    min_samples, soak_seconds):
    if (not isinstance(stage_fractions, (list, tuple))
            or not 1 <= len(stage_fractions) <= MAX_STAGES):
        raise CanaryError("stage_fractions must be 1-10 fractions")
    fractions = [_number(f) for f in stage_fractions]
    if any(f is None or not 0 < f <= 1 for f in fractions):
        raise CanaryError("stage fractions must be in (0, 1]")
    if fractions != sorted(fractions) or len(set(fractions)) != len(fractions):
        raise CanaryError("stage fractions must strictly increase")
    if fractions[-1] != 1.0:
        raise CanaryError("final stage fraction must be 1.0 (full coverage)")
    quality = _number(min_quality)
    if quality is None or not 0 <= quality <= 1:
        raise CanaryError("min_quality must be in [0, 1]")
    drop = _number(max_quality_drop)
    if drop is None or not 0 <= drop <= 1:
        raise CanaryError("max_quality_drop must be in [0, 1]")
    samples = _number(min_samples)
    if samples is None or samples < 1:
        raise CanaryError("min_samples must be >= 1")
    soak = _number(soak_seconds)
    if soak is None or soak < 0:
        raise CanaryError("soak_seconds must be >= 0")
    return fractions, {
        "require_healthy": True,
        "min_quality": quality,
        "max_quality_drop": drop,
        "min_samples": samples,
        "max_catastrophic": 0,
        "soak_seconds": soak,
    }


def plan_rollout(current, proposed, peers, *, known_versions,
                 stage_fractions=DEFAULT_STAGE_FRACTIONS, min_quality=0.8,
                 max_quality_drop=0.05, min_samples=3, soak_seconds=300):
    """Plan a staged rollout of ``proposed`` over ``current``.

    ``peers`` are dicts with id/node_id, version, health (heartbeat
    classification), quality and samples (quality-store summary shape).
    Returns a JSON-serialisable plan; raises CanaryError for safety-gate
    changes or malformed input.  Executes nothing.
    """
    fractions, gates = _validate_gates(
        stage_fractions, min_quality, max_quality_drop, min_samples,
        soak_seconds)
    if (not isinstance(known_versions, (set, frozenset, list, tuple))
            or not known_versions
            or any(not isinstance(v, str) or not v for v in known_versions)):
        raise CanaryError("known_versions must name at least one version")
    known = set(known_versions)
    if not isinstance(peers, (list, tuple)) or len(peers) > MAX_PEERS:
        raise CanaryError(f"peers must be a list of at most {MAX_PEERS}")

    changes = diff_config(current, proposed)
    safety = [c["path"] for c in changes if _is_safety_path(c["path"])]
    if safety:
        raise CanaryError(
            "safety-gate config changes are refused, not canaried: "
            + ", ".join(sorted(safety)))

    current_hash, proposed_hash = _hash(current), _hash(proposed)
    plan = {
        "status": "planned",
        "current_hash": current_hash,
        "proposed_hash": proposed_hash,
        "changes": changes,
        "gates": gates,
        "eligible_peers": [],
        "ineligible": [],
        "stages": [],
        "rollback": {
            "action": "restore_previous_config",
            "restore_hash": current_hash,
            "trigger": "any stage gate failure",
            "halt_further_stages": True,
        },
    }
    if not changes:
        plan["status"] = "no_change"
        return plan

    eligible, seen = [], set()
    for index, peer in enumerate(peers):
        reasons = []
        if not isinstance(peer, dict):
            plan["ineligible"].append(
                {"peer_id": f"<invalid:{index}>", "reasons": ["invalid_peer"]})
            continue
        pid = peer.get("id", peer.get("node_id"))
        if not isinstance(pid, str) or not NODE_ID.fullmatch(pid):
            # Never echo an unvalidated id back into a plan/log.
            plan["ineligible"].append(
                {"peer_id": f"<invalid:{index}>",
                 "reasons": ["invalid_peer_id"]})
            continue
        if pid in seen:
            reasons.append("duplicate_peer_id")
        seen.add(pid)
        version = peer.get("version", peer.get("config_version"))
        if not isinstance(version, str) or version not in known:
            reasons.append("unknown_version")
        if not _healthy(_peer_health(peer)):
            reasons.append("not_healthy")
        quality = _number(peer.get("quality"))
        if quality is None or not 0 <= quality <= 1:
            reasons.append("invalid_quality")
        elif quality < gates["min_quality"]:
            reasons.append("quality_below_gate")
        samples = _peer_samples(peer)
        if samples is None or samples < gates["min_samples"]:
            reasons.append("insufficient_quality_samples")
        if reasons:
            plan["ineligible"].append({"peer_id": pid, "reasons": reasons})
        else:
            eligible.append({"peer_id": pid, "version": version,
                             "baseline_quality": quality,
                             "baseline_samples": samples})

    if not eligible:
        plan["status"] = "blocked_no_eligible_peers"
        return plan

    # Deterministic spread: order by hash of (proposed config, peer) so the
    # canary subset is stable for a given change, independent of input
    # order, and different changes pick different canaries.
    eligible.sort(key=lambda e: _hash([proposed_hash, e["peer_id"]]))
    plan["eligible_peers"] = [e["peer_id"] for e in eligible]
    baselines = {e["peer_id"]: e["baseline_quality"] for e in eligible}

    counts, previous = [], 0
    for fraction in fractions:
        count = max(previous + 1 if previous < len(eligible) else previous,
                    math.ceil(fraction * len(eligible)))
        count = min(count, len(eligible))
        if count > previous:
            counts.append(count)
            previous = count
        if previous == len(eligible):
            break
    introduced = 0
    for i, count in enumerate(counts):
        cumulative = plan["eligible_peers"][:count]
        plan["stages"].append({
            "index": i,
            "name": "canary" if i == 0 and len(counts) > 1 else
                    "full" if count == len(eligible) else f"stage-{i + 1}",
            "peers": cumulative[introduced:],
            "cumulative_peers": cumulative,
            "baseline_quality": {pid: baselines[pid] for pid in cumulative},
            "gates": dict(gates),
            "rollback_peers": list(reversed(cumulative)),
            "rollback_action": "restore_previous_config",
            "restore_hash": current_hash,
        })
        introduced = count
    return plan


def _observations_by_peer(observations):
    if observations is None:
        return {}
    if isinstance(observations, dict):
        return {pid: obs for pid, obs in observations.items()
                if isinstance(pid, str) and isinstance(obs, dict)}
    if isinstance(observations, (list, tuple)):
        by_peer = {}
        for obs in observations:
            if isinstance(obs, dict):
                pid = obs.get("peer_id", obs.get("id", obs.get("node_id")))
                if isinstance(pid, str):
                    if pid in by_peer:
                        raise CanaryError("duplicate peer observation")
                    by_peer[pid] = obs
        return by_peer
    raise CanaryError("observations must be a mapping or a list")


def evaluate_stage(plan, stage_index, observations):
    """Gate verdict for one stage: advance/complete, hold, or halt_rollback.

    Missing or too-thin evidence holds (never advances on absence of bad
    news); unhealthy / below-gate / regressed / catastrophic evidence
    halts further stages and rolls cumulative peers back, newest first.
    """
    if not isinstance(plan, dict) or not isinstance(plan.get("stages"), list):
        raise CanaryError("plan must come from plan_rollout")
    if (isinstance(stage_index, bool) or not isinstance(stage_index, int)
            or not 0 <= stage_index < len(plan["stages"])):
        raise CanaryError("stage_index out of range")
    stage = plan["stages"][stage_index]
    if not isinstance(stage, dict):
        raise CanaryError("plan stage is malformed")
    cumulative = stage.get("cumulative_peers")
    if (not isinstance(cumulative, list) or not cumulative
            or any(not isinstance(pid, str) or not NODE_ID.fullmatch(pid)
                   for pid in cumulative)
            or len(set(cumulative)) != len(cumulative)):
        raise CanaryError("plan stage has no valid cumulative peers")
    gates = stage.get("gates")
    if not isinstance(gates, dict):
        raise CanaryError("plan stage gates are missing")
    min_quality = _number(gates.get("min_quality"))
    max_drop = _number(gates.get("max_quality_drop"))
    min_samples = _number(gates.get("min_samples"))
    if (min_quality is None or not 0 <= min_quality <= 1
            or max_drop is None or not 0 <= max_drop <= 1
            or min_samples is None or min_samples < 1):
        raise CanaryError("plan stage gates are invalid")
    baselines = stage.get("baseline_quality")
    if not isinstance(baselines, dict) or any(
            _number(baselines.get(pid)) is None for pid in cumulative):
        raise CanaryError("plan stage baselines are missing")
    by_peer = _observations_by_peer(observations)

    failures, holds = [], []
    for pid in cumulative:
        obs = by_peer.get(pid)
        if obs is None:
            holds.append({"peer_id": pid, "reasons": ["missing_observation"]})
            continue
        reasons, pending = [], []
        if not _healthy(_peer_health(obs)):
            reasons.append("not_healthy")
        catastrophic = _number(obs.get("catastrophic", 0))
        if catastrophic is None or catastrophic != 0:
            reasons.append("catastrophic")
        quality = _number(obs.get("quality"))
        samples = _peer_samples(obs)
        if quality is None or not 0 <= quality <= 1:
            pending.append("missing_quality")
        elif samples is None or samples < min_samples:
            pending.append("insufficient_quality_samples")
        else:
            if quality < min_quality:
                reasons.append("quality_below_gate")
            baseline = _number(baselines.get(pid))
            if baseline - quality > max_drop:
                reasons.append("quality_regression")
        if reasons:
            failures.append({"peer_id": pid, "reasons": reasons})
        elif pending:
            holds.append({"peer_id": pid, "reasons": pending})

    base = {"stage_index": stage_index, "stage_name": stage.get("name"),
            "failures": failures, "holds": holds,
            "restore_hash": stage.get("restore_hash")}
    if failures:
        return {**base, "decision": "halt_rollback",
                "halt_further_stages": True,
                "rollback_peers": list(reversed(cumulative)),
                "rollback_action": "restore_previous_config"}
    if holds:
        return {**base, "decision": "hold", "halt_further_stages": False,
                "rollback_peers": []}
    last = stage_index == len(plan["stages"]) - 1
    return {**base, "decision": "complete" if last else "advance",
            "halt_further_stages": False, "rollback_peers": []}
