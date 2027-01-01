"""Offline energy/power budget: fit worker watt estimates under a rig cap.

A rig running free local workers still draws real power.  This module is a
pure planner: given per-worker watt estimates and a rig power cap it works
out a deterministic derate-then-shed order that fits the cap, so an operator
(or a future autoscaler hook) can see exactly what would give way first.

Rules, in order:

* Unknown draw (``watts`` missing/``None``) is counted at a worst-case
  figure (``unknown_watts``, default :data:`DEFAULT_UNKNOWN_WATTS`) and
  flagged in ``unknown_workers`` -- never silently counted as zero.
* Derating comes before shedding: workers that declare a ``min_watts``
  floor are turned down toward it before anyone is shed outright.
* Within each phase the order is: non-leased before live-leased (a worker
  holding a live lease is shed/derated **last**, so in-flight work is the
  final thing sacrificed), then lowest ``priority`` first, then highest
  draw first, then name -- fully deterministic regardless of input order.
* ``base_watts`` (the rig's own idle/base draw) counts against the cap; if
  it alone exceeds the cap the plan reports ``fits=False`` even after
  shedding everything, rather than pretending otherwise.
* A zero cap is valid and sheds every drawing worker (leased last).

Executes nothing: no subprocess, network, file writes or worker control.
It only returns/prints the plan.  Linux, £0, safety gates untouched.

CLI::

    python3 -m megacook.energy_budget_flow --cap-watts 800 \
        --worker gpu-a:350:5 --worker cpu-b:unknown:1:leased --json

Worker spec is ``name:watts[:priority[:leased]]`` where watts may be
``unknown``.  Exit 0 on a computed plan (even an unfittable one), 2 on
invalid input.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

DEFAULT_UNKNOWN_WATTS = 350
MAX_WORKER_WATTS = 100_000
MAX_CAP_WATTS = 1_000_000
MAX_WORKERS = 10_000
_MAX_NAME_CHARS = 128
_MAX_PRIORITY = 1_000_000


def _watts(name, value, *, maximum, minimum=0):
    """A watt figure failing closed: bool/str/NaN/inf/out-of-range raise.

    NaN is the hostile case that matters: every ``>`` comparison against it
    is False, so a NaN draw would otherwise look like it fits any cap.
    Integral floats normalise to int so JSON stays clean.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number of watts, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number of watts, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum} watts, got {value!r}"
        )
    value = round(float(value), 3)
    return int(value) if value.is_integer() else value


def _priority(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"priority must be a finite number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"priority must be a finite number, got {value!r}")
    if abs(value) > _MAX_PRIORITY:
        raise ValueError(f"priority out of range: {value!r}")
    return value


def _normalise_workers(workers, unknown_watts):
    if isinstance(workers, (str, bytes)) or not hasattr(workers, "__iter__"):
        raise ValueError("workers must be an iterable of worker dicts")
    rows = []
    seen = set()
    for worker in workers:
        if len(rows) >= MAX_WORKERS:
            raise ValueError(f"too many workers (max {MAX_WORKERS})")
        if not isinstance(worker, dict):
            raise ValueError(f"worker must be a dict, got {worker!r}")
        name = worker.get("name")
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > _MAX_NAME_CHARS
            or any(ord(ch) < 32 for ch in name)
        ):
            raise ValueError(f"worker name must be a short non-empty string, got {name!r}")
        if name in seen:
            raise ValueError(f"duplicate worker name: {name!r}")
        seen.add(name)
        raw_watts = worker.get("watts")
        unknown = raw_watts is None
        assumed = (
            unknown_watts
            if unknown
            else _watts(f"watts for {name!r}", raw_watts, maximum=MAX_WORKER_WATTS)
        )
        raw_min = worker.get("min_watts")
        floor = (
            assumed
            if raw_min is None
            else _watts(f"min_watts for {name!r}", raw_min, maximum=MAX_WORKER_WATTS)
        )
        if floor > assumed:
            raise ValueError(
                f"min_watts for {name!r} ({floor}) exceeds its draw ({assumed})"
            )
        live_lease = worker.get("live_lease", False)
        if not isinstance(live_lease, bool):
            raise ValueError(f"live_lease for {name!r} must be a bool, got {live_lease!r}")
        rows.append(
            {
                "name": name,
                "assumed_watts": assumed,
                "min_watts": floor,
                "priority": _priority(worker.get("priority", 0)),
                "live_lease": live_lease,
                "unknown_draw": unknown,
            }
        )
    return rows


def _sacrifice_order(rows):
    """First-to-give-way first; live leases always last."""
    return sorted(
        rows,
        key=lambda r: (
            r["live_lease"],
            r["priority"],
            -r["assumed_watts"],
            r["name"],
        ),
    )


def plan_energy_budget(workers, cap_watts, *, unknown_watts=DEFAULT_UNKNOWN_WATTS,
                       base_watts=0):
    """Return the derate/shed plan fitting ``workers`` under ``cap_watts``.

    Pure and deterministic; the input is not mutated and nothing executes.
    Raises ``ValueError`` on any untrustworthy figure (NaN/inf/negative/
    bool/string watts, duplicate names, floor above draw, ...).
    """
    cap = _watts("cap_watts", cap_watts, maximum=MAX_CAP_WATTS)
    unknown = _watts("unknown_watts", unknown_watts,
                     maximum=MAX_WORKER_WATTS, minimum=1)
    base = _watts("base_watts", base_watts, maximum=MAX_CAP_WATTS)
    rows = _normalise_workers(workers, unknown)

    planned = {r["name"]: r["assumed_watts"] for r in rows}
    total_estimated = base + sum(planned.values())
    order = _sacrifice_order(rows)

    # Phase 1: derate toward each floor, sacrifice order, only as far as needed.
    excess = total_estimated - cap
    derate_order = []
    if excess > 0:
        for row in order:
            if excess <= 0:
                break
            reducible = planned[row["name"]] - row["min_watts"]
            if reducible <= 0:
                continue
            cut = min(reducible, excess)
            planned[row["name"]] = round(planned[row["name"]] - cut, 3)
            excess = round(excess - cut, 3)
            derate_order.append(row["name"])

    # Phase 2: shed outright, same order, until the cap fits (or only the
    # base load remains, which no shedding can fix).
    shed = []
    total_planned = base + sum(planned.values())
    if total_planned > cap:
        for row in order:
            if total_planned <= cap:
                break
            if planned[row["name"]] <= 0:
                continue
            total_planned = round(total_planned - planned[row["name"]], 3)
            planned[row["name"]] = 0
            shed.append(row["name"])

    shed_set = set(shed)
    by_name = {r["name"]: r for r in rows}
    derated = [
        {
            "worker": name,
            "from_watts": by_name[name]["assumed_watts"],
            "to_watts": planned[name],
        }
        for name in derate_order
        if name not in shed_set and planned[name] < by_name[name]["assumed_watts"]
    ]
    actions = []
    for row in sorted(rows, key=lambda r: r["name"]):
        name = row["name"]
        if name in shed_set:
            action = "shed"
        elif planned[name] < row["assumed_watts"]:
            action = "derate"
        else:
            action = "keep"
        actions.append(
            {
                "worker": name,
                "action": action,
                "assumed_watts": row["assumed_watts"],
                "planned_watts": planned[name],
                "unknown_draw": row["unknown_draw"],
                "live_lease": row["live_lease"],
                "priority": row["priority"],
            }
        )

    def _clean(value):
        value = round(float(value), 3)
        return int(value) if value.is_integer() else value

    return {
        "cap_watts": cap,
        "base_watts": base,
        "unknown_watts": unknown,
        "total_estimated_watts": _clean(total_estimated),
        "total_planned_watts": _clean(total_planned),
        "headroom_watts": _clean(max(0, cap - total_planned)),
        "over_by_watts": _clean(max(0, total_planned - cap)),
        "fits": total_planned <= cap,
        "kept": sorted(r["name"] for r in rows if r["name"] not in shed_set),
        "derated": derated,
        "shed": shed,
        "unknown_workers": sorted(r["name"] for r in rows if r["unknown_draw"]),
        "actions": actions,
        "dry_run": True,
        "executes_nothing": True,
    }


def _parse_worker_spec(spec):
    parts = spec.split(":")
    if len(parts) < 2 or len(parts) > 4 or not parts[0].strip():
        raise ValueError(
            f"worker spec must be name:watts[:priority[:leased]], got {spec!r}"
        )
    worker = {"name": parts[0]}
    if parts[1].strip().lower() not in ("unknown", "?", ""):
        try:
            worker["watts"] = float(parts[1])
        except ValueError:
            raise ValueError(f"worker watts not a number in spec {spec!r}") from None
    if len(parts) >= 3 and parts[2].strip():
        try:
            priority = float(parts[2])
        except ValueError:
            raise ValueError(f"worker priority not a number in spec {spec!r}") from None
        worker["priority"] = int(priority) if priority.is_integer() else priority
    if len(parts) == 4 and parts[3].strip():
        token = parts[3].strip().lower()
        if token in ("leased", "live", "lease", "true", "1"):
            worker["live_lease"] = True
        elif token in ("free", "false", "0"):
            worker["live_lease"] = False
        else:
            raise ValueError(f"worker lease flag not recognised in spec {spec!r}")
    return worker


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.energy_budget_flow",
        description="Offline power-budget plan: derate/shed order to fit a rig cap. "
                    "Executes nothing.",
    )
    parser.add_argument("--cap-watts", type=float, required=True,
                        help="rig power cap in watts (0 sheds everything)")
    parser.add_argument("--worker", action="append", default=[],
                        metavar="NAME:WATTS[:PRIORITY[:leased]]",
                        help="per-worker estimate; watts may be 'unknown' (repeatable)")
    parser.add_argument("--unknown-watts", type=float,
                        default=DEFAULT_UNKNOWN_WATTS,
                        help="worst-case watts assumed for unknown draw")
    parser.add_argument("--base-watts", type=float, default=0,
                        help="rig base/idle draw counted against the cap")
    parser.add_argument("--json", action="store_true", help="emit the plan as JSON")
    args = parser.parse_args(argv)
    try:
        plan = plan_energy_budget(
            [_parse_worker_spec(spec) for spec in args.worker],
            cap_watts=args.cap_watts,
            unknown_watts=args.unknown_watts,
            base_watts=args.base_watts,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"cap {plan['cap_watts']}W  estimated {plan['total_estimated_watts']}W  "
            f"planned {plan['total_planned_watts']}W  "
            f"{'fits' if plan['fits'] else 'DOES NOT FIT'} "
            f"(headroom {plan['headroom_watts']}W, over by {plan['over_by_watts']}W)"
        )
        for action in plan["actions"]:
            flags = "".join(
                [" unknown-draw" if action["unknown_draw"] else "",
                 " live-lease" if action["live_lease"] else ""]
            )
            print(
                f"  {action['action']:6} {action['worker']}: "
                f"{action['assumed_watts']}W -> {action['planned_watts']}W{flags}"
            )
        print("dry run: nothing executed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
