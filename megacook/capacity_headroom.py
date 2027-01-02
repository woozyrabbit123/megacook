"""Offline capacity headroom: how many more free workers fit on this rig.

Composes resources.plan (CPU/RAM caps + ready providers) with
heartbeat.classify_peer (peer liveness). Spawns, executes and sends
nothing; it only accounts. Distinct from autoscale-plan (desired
workers from demand) and resources-plan (install-time sizing): this is
live headroom against the current worker count.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
from pathlib import Path

from .heartbeat import classify_peer
from .resources import plan as _resource_plan

MAX_INPUT_BYTES = 1_000_000


def headroom(facts, current_workers, peers=(), now=None,
             interval=30.0, miss_threshold=2, down_threshold=4) -> dict:
    if isinstance(current_workers, bool) or not isinstance(current_workers, int) \
            or current_workers < 0:
        raise ValueError("current_workers must be a non-negative integer")
    if not isinstance(facts, dict):
        raise ValueError("facts must be a mapping")
    planned = _resource_plan(facts)
    max_workers = planned["max_workers"]

    states = {"healthy": 0, "degraded": 0, "down": 0, "unknown": 0}
    for last_ts in peers or ():
        state = classify_peer(last_ts, now, interval, miss_threshold, down_threshold)
        states[state if state in states else "unknown"] += 1

    blockers = []
    if not planned["has_ready_provider"]:
        blockers.append("no free provider key ready")
    if current_workers > max_workers:
        blockers.append("current workers exceed the CPU/RAM cap")

    additional = 0 if blockers else max(0, max_workers - current_workers)
    if blockers:
        verdict = "blocked"
    elif additional:
        verdict = "room"
    else:
        verdict = "full"
    return {
        "verdict": verdict,
        "current_workers": current_workers,
        "max_workers": max_workers,
        "additional_workers": additional,
        "caps": planned["caps"],
        "providers_ready": planned["providers_ready"],
        "healthy_peers": states["healthy"],
        "peer_states": states,
        "blockers": blockers,
        "next_action": {
            "room": f"start up to {additional} more free worker(s)",
            "full": "at capacity; wait for a worker to finish",
            "blocked": "fix blockers before adding workers",
        }[verdict],
    }


def render_headroom(out: dict) -> str:
    lines = [
        f"capacity {out['verdict']}: {out['current_workers']}/{out['max_workers']} "
        f"workers, room for {out['additional_workers']} more",
        f"healthy peers: {out['healthy_peers']}",
        f"next: {out['next_action']}",
    ]
    lines += [f"blocker: {b}" for b in out["blockers"]]
    return "\n".join(lines)


def _read_facts(path: Path) -> dict:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError("refusing symlink input")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("input must be a regular file")
    if st.st_size > MAX_INPUT_BYTES:
        raise ValueError("input too large")
    data = json.loads(path.read_bytes().decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("facts"), dict):
        raise ValueError("input must be {facts: {...}, current_workers: N}")
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.capacity_headroom",
        description="Offline worker-capacity headroom from a facts JSON file.")
    ap.add_argument("facts_json")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        data = _read_facts(Path(args.facts_json))
        peers = data.get("peers") or ()
        if not isinstance(peers, (list, tuple)) or any(
                isinstance(p, bool) or not isinstance(p, (int, float))
                or not math.isfinite(p) for p in peers):
            raise ValueError("peers must be finite timestamps")
        out = headroom(data["facts"], data.get("current_workers", 0),
                       peers=peers, now=data.get("now"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"capacity_headroom: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=1, sort_keys=True) if args.json
          else render_headroom(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
