"""Offline local-model stack planner.

Wires the local_models lane validation (loopback endpoints, cloud ids
refused) to the resources hardware sizing: given the configured
[local_models] section and detected GPU/RAM figures, say which listed
models actually fit, how many local workers the rig can carry, and what
blocks the stack. Starts, downloads and probes nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

from .local_models import normalise_section
from .resources import local_model_plan

_PARAMS = re.compile(r"(?<![0-9.])(\d+(?:\.\d+)?)\s*b(?![a-z])", re.IGNORECASE)


def model_params_b(model_id):
    """Parameter count in billions parsed from a model id, or None."""
    if not isinstance(model_id, str):
        return None
    match = _PARAMS.search(model_id)
    if not match:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) and value > 0 else None


def _figure(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return int(value)


def plan_local_stack(section, gpu=None, ram_mb=0) -> dict:
    normalised = normalise_section(section)
    gpu = dict(gpu or {})
    if gpu.get("vram_mb") is not None:
        gpu["vram_mb"] = _figure("vram_mb", gpu["vram_mb"])
    ram_mb = _figure("ram_mb", ram_mb)
    sizing = local_model_plan(gpu, ram_mb)
    max_params = sizing["max_params_b"]

    models, blockers = [], []
    for endpoint in normalised["endpoints"]:
        for model_id in endpoint["models"]:
            params = model_params_b(model_id)
            if max_params is None:
                fits, why = False, "no local model tier on this hardware"
            elif params is None:
                fits, why = False, "parameter count unknown from model id"
            elif params <= max_params:
                fits, why = True, f"{params:g}B within {max_params:g}B tier"
            else:
                fits, why = False, f"{params:g}B exceeds {max_params:g}B tier"
            models.append({"id": model_id, "endpoint": endpoint["url"],
                           "provider": endpoint["provider"],
                           "params_b": params, "fits": fits, "why": why})
    fitting = [m for m in models if m["fits"]]
    if not normalised["enabled"]:
        blockers.append("local_models lane is disabled")
    if not normalised["endpoints"]:
        blockers.append("no local endpoints configured")
    if max_params is None:
        blockers.append(sizing["note"])
    if models and not fitting:
        blockers.append("no configured local model fits this hardware")
    workers = min(normalised["max_concurrency"], len(fitting)) \
        if normalised["enabled"] else 0
    verdict = "ready" if workers else "blocked"
    if workers and len(fitting) < len(models):
        verdict = "degraded"
    return {
        "verdict": verdict, "workers": workers,
        "max_concurrency": normalised["max_concurrency"],
        "policy": normalised["policy"], "sizing": sizing,
        "models": models, "blockers": blockers,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.local_stack",
        description="Plan the local model stack offline; starts nothing.")
    ap.add_argument("--vram-mb", type=int, default=None)
    ap.add_argument("--ram-mb", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    from .config import load
    try:
        cfg = load()
        gpu = {"vram_mb": args.vram_mb} if args.vram_mb is not None else {}
        result = plan_local_stack(cfg.get("local_models"), gpu, args.ram_mb)
    except (ValueError, OSError) as exc:
        print(f"local_stack: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        print(f"{result['verdict']}: {result['workers']} local worker(s), "
              f"{sum(m['fits'] for m in result['models'])}/"
              f"{len(result['models'])} models fit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
