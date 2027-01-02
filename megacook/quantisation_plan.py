"""Offline local-model quantisation planner.

Given RAM/VRAM budgets and candidate local models (parameter count, an
FP16 size, or exact per-quant sizes), list the quantisation levels that
fit each budget after reserving headroom (KV cache / runtime growth) and
a fixed overhead, best quality first.  The recommendation is the highest
quality level that fits VRAM (fast lane), falling back to the highest
that fits RAM; both are reported so the quality/speed trade-off is
explicit rather than hidden.

Composition, not reinvention:

- Model ids go through :mod:`megacook.local_models` validation; cloud
  backed ids are excluded, and when a config is supplied only ids on the
  ``[local_models]`` allowlist (validated by ``normalise_section``, or by
  :func:`megacook.config.validate` for a full config) are planned.
- :func:`plan_from_facts` takes :func:`megacook.resources.detect` facts
  and derives usable VRAM via ``resources.local_model_plan`` (including
  the Apple unified-memory rule), so sizing agrees with the installer.

Pure arithmetic: this module downloads, installs, probes and writes
nothing.  Sizes from a parameter count are estimates using typical
GGUF bits-per-weight (including scales); exact ``sizes_mb`` entries win
where supplied.  A model with no known size is excluded, never guessed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

from . import config as config_mod
from . import resources
from .local_models import (
    is_cloud_model_id,
    local_providers,
    normalise_section,
    validate_model_id,
)

# Best quality first; bits/weight are typical GGUF figures incl. scales.
QUANT_LEVELS = (
    {"name": "F16", "bits_per_weight": 16.0},
    {"name": "Q8_0", "bits_per_weight": 8.5},
    {"name": "Q6_K", "bits_per_weight": 6.59},
    {"name": "Q5_K_M", "bits_per_weight": 5.69},
    {"name": "Q4_K_M", "bits_per_weight": 4.85},
    {"name": "Q3_K_M", "bits_per_weight": 3.91},
    {"name": "Q2_K", "bits_per_weight": 3.35},
)
_QUANTS = {q["name"]: (rank, q["bits_per_weight"])
           for rank, q in enumerate(QUANT_LEVELS)}

MAX_MODELS = 256
MAX_BUDGET_MB = 16 * 1024 * 1024  # 16 TiB: beyond this a figure is lying
MAX_PARAMS_B = 10_000.0           # 10 trillion parameters
_MODEL_KEYS = {"id", "params_b", "sizes_mb", "fp16_size_mb"}


def _number(value):
    """Finite float for an int/float (never bool/str/huge), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, int) and abs(value) > MAX_BUDGET_MB * 1024:
        return None  # reject before float() can overflow on a huge int
    value = float(value)
    return value if math.isfinite(value) else None


def _budget_mb(name, value, *, allow_none=False):
    if value is None and allow_none:
        return None
    num = _number(value)
    if num is None or not 0 <= num <= MAX_BUDGET_MB:
        raise ValueError(
            f"{name} must be a finite figure between 0 and "
            f"{MAX_BUDGET_MB} MiB, got {value!r}")
    return int(num)  # fractional MiB floors: conservative


def _valid_params(value):
    num = _number(value)
    return num if num is not None and 0 < num <= MAX_PARAMS_B else None


def estimate_size_mb(params_b, quant) -> int:
    """Estimated MiB for ``params_b`` billion parameters at ``quant``."""
    params = _valid_params(params_b)
    if params is None:
        raise ValueError(f"params_b must be finite, > 0 and <= {MAX_PARAMS_B:g}")
    entry = _QUANTS.get(quant.upper()) if isinstance(quant, str) else None
    if entry is None:
        raise ValueError(f"unknown quantisation level {quant!r}; "
                         f"known: {', '.join(_QUANTS)}")
    return math.ceil(params * 1e9 * entry[1] / 8 / (1024 * 1024))


def _config_allowlist(cfg):
    """(allowlist set or None, local provider names, enabled or None)."""
    if cfg is None:
        return None, [], None
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a config dict or None")
    if {"server", "providers", "autoscaler"} <= set(cfg):
        validated = config_mod.validate(cfg)  # full config: full gates
        section = validated["local_models"]
        providers = sorted(local_providers(validated))
    elif "local_models" in cfg:
        section = normalise_section(cfg.get("local_models"))
        providers = sorted(local_providers({"local_models": section}))
    elif set(cfg) <= {"enabled", "policy", "endpoints", "models",
                      "max_concurrency", "queue_timeout_seconds",
                      "recheck_seconds", "timeout_seconds",
                      "probe_timeout_seconds"}:
        section = normalise_section(cfg)  # a bare [local_models] section
        providers = sorted(local_providers({"local_models": section}))
    else:
        raise ValueError("cfg must carry a [local_models] section")
    allow = set(section["models"])
    for ep in section["endpoints"]:
        allow.update(ep["models"])
    return (allow or None), providers, section["enabled"]


def _model_sizes(model):
    """({quant: (size_mb, source)}, exclusion reason or None)."""
    exact = {}
    raw_sizes = model.get("sizes_mb")
    if raw_sizes is not None:
        if not isinstance(raw_sizes, dict):
            return None, "invalid_size"
        for name, value in raw_sizes.items():
            quant = name.upper() if isinstance(name, str) else None
            if quant not in _QUANTS:
                continue  # unknown quant names are never invented into options
            num = _number(value)
            if num is None or not 0 < num <= MAX_BUDGET_MB or quant in exact:
                return None, "invalid_size"
            exact[quant] = (math.ceil(num), "exact")
    params = fp16 = None
    if "params_b" in model:
        params = _valid_params(model["params_b"])
        if params is None:
            return None, "invalid_size"
    if "fp16_size_mb" in model:
        num = _number(model["fp16_size_mb"])
        if num is None or not 0 < num <= MAX_BUDGET_MB:
            return None, "invalid_size"
        fp16 = num
    if not exact and params is None and fp16 is None:
        return None, "unknown_size"
    sizes = {}
    for quant, (_rank, bpw) in _QUANTS.items():
        if quant in exact:
            sizes[quant] = exact[quant]
        elif params is not None:
            sizes[quant] = (estimate_size_mb(params, quant), "estimated")
        elif fp16 is not None:
            sizes[quant] = (math.ceil(fp16 * bpw / 16.0), "estimated")
    return sizes, None


def plan_quantisation(models, ram_mb, vram_mb=None, *,
                      headroom_fraction=0.15, overhead_mb=512,
                      cfg=None, gpu=None) -> dict:
    """Plan quantisation choices.  See module docstring for the rules.

    ``models``: list of ``{id, params_b | fp16_size_mb | sizes_mb}``.
    Bad budgets raise ValueError; bad/unknown/cloud/not-allowlisted
    models land in ``excluded`` with a reason, never a guessed size.
    """
    ram = _budget_mb("ram_mb", ram_mb)
    vram = _budget_mb("vram_mb", vram_mb, allow_none=True)
    if gpu is not None:
        if not isinstance(gpu, dict):
            raise ValueError("gpu must be a resources gpu dict or None")
        if vram is None:
            derived = resources.local_model_plan(gpu, ram)["vram_mb"]
            vram = _budget_mb("vram_mb", derived, allow_none=True)
    headroom = _number(headroom_fraction)
    if headroom is None or not 0 <= headroom < 1:
        raise ValueError("headroom_fraction must be finite and in [0, 1)")
    overhead_num = _number(overhead_mb)
    if overhead_num is None or not 0 <= overhead_num <= MAX_BUDGET_MB:
        raise ValueError("overhead_mb must be a finite, non-negative figure")
    overhead = math.ceil(overhead_num)  # reserve rounds up, never down
    if not isinstance(models, (list, tuple)) or len(models) > MAX_MODELS:
        raise ValueError(f"models must be a list of at most {MAX_MODELS} entries")
    allowlist, providers, config_enabled = _config_allowlist(cfg)

    def usable(budget):
        if not budget:
            return None
        return max(0, math.floor(budget * (1 - headroom)) - overhead)

    usable_ram, usable_vram = usable(ram), usable(vram)
    planned, excluded, seen = [], [], set()
    for model in models:
        mid = model.get("id") if isinstance(model, dict) else None
        if not isinstance(model, dict) or set(model) - _MODEL_KEYS:
            excluded.append({"id": mid if isinstance(mid, str) else None,
                             "reason": "invalid_model"})
            continue
        if is_cloud_model_id(mid):
            excluded.append({"id": mid, "reason": "cloud_model"})
            continue
        try:
            mid = validate_model_id(mid)
        except ValueError:
            excluded.append({"id": mid if isinstance(mid, str) else None,
                             "reason": "invalid_id"})
            continue
        if len(mid) > 256:
            excluded.append({"id": mid, "reason": "invalid_id"})
            continue
        if mid in seen:
            raise ValueError(f"duplicate model id {mid!r}")
        seen.add(mid)
        if allowlist is not None and mid not in allowlist:
            excluded.append({"id": mid,
                             "reason": "not_in_local_models_allowlist"})
            continue
        sizes, reason = _model_sizes(model)
        if reason:
            excluded.append({"id": mid, "reason": reason})
            continue
        considered, options = [], []
        best = {"vram": None, "ram": None}
        for quant, (size, source) in sizes.items():  # quality order
            rank, bpw = _QUANTS[quant]
            fits = {"vram": usable_vram is not None and size <= usable_vram,
                    "ram": usable_ram is not None and size <= usable_ram}
            placement = "vram" if fits["vram"] else "ram" if fits["ram"] else None
            row = {"quant": quant, "quality_rank": rank,
                   "bits_per_weight": bpw, "size_mb": size,
                   "size_source": source, "placement": placement,
                   "fits_vram": fits["vram"], "fits_ram": fits["ram"]}
            considered.append(row)
            if placement:
                spare = (usable_vram if placement == "vram" else usable_ram) - size
                options.append({**row, "headroom_remaining_mb": spare})
            for lane, budget_usable in (("vram", usable_vram), ("ram", usable_ram)):
                if fits[lane] and best[lane] is None:
                    best[lane] = {**row, "placement": lane,
                                  "headroom_remaining_mb": budget_usable - size}
        planned.append({
            "id": mid, "options": options, "considered": considered,
            "best_vram": best["vram"], "best_ram": best["ram"],
            "recommended": best["vram"] or best["ram"],
        })
    return {
        "ram_mb": ram, "vram_mb": vram or None,
        "usable_ram_mb": usable_ram, "usable_vram_mb": usable_vram,
        "headroom_fraction": headroom, "overhead_mb": overhead,
        "config_enabled": config_enabled,
        "config_local_providers": providers,
        "models": planned, "excluded": excluded,
        "downloads": False, "installs": False,
        "note": "offline estimate; downloads/installs nothing; reserve "
                "headroom/overhead for KV cache and runtime",
    }


def plan_from_facts(models, facts, **kwargs) -> dict:
    """Plan from :func:`megacook.resources.detect` facts (RAM + GPU)."""
    if not isinstance(facts, dict) or not isinstance(facts.get("memory"), dict):
        raise ValueError("facts must be a resources.detect() dict")
    mem = facts["memory"]
    ram = mem.get("effective_total_mb") or mem.get("total_mb") or 0
    ram = _budget_mb("ram_mb", ram)
    gpu = facts.get("gpu") or {}
    if not isinstance(gpu, dict):
        raise ValueError("facts gpu must be a dict")
    local = resources.local_model_plan(gpu, ram)
    kwargs.pop("gpu", None)
    kwargs.setdefault("vram_mb", local["vram_mb"])
    plan = plan_quantisation(models, ram, gpu=gpu, **kwargs)
    plan["resources_local_model"] = local
    return plan


def render_plan(plan) -> str:
    """Short human summary; states plainly that nothing is fetched."""
    vram = (f"{plan['vram_mb']} MiB (usable {plan['usable_vram_mb']})"
            if plan["vram_mb"] else "none")
    lines = [
        "quantisation plan (offline estimate; downloads/installs nothing)",
        f"RAM {plan['ram_mb']} MiB (usable {plan['usable_ram_mb']}), "
        f"VRAM {vram}; headroom {plan['headroom_fraction']:.0%} + "
        f"{plan['overhead_mb']} MiB overhead reserved",
    ]
    for model in plan["models"]:
        rec = model["recommended"]
        if rec is None:
            lines.append(f"{model['id']}: no quantisation fits")
            continue
        lines.append(
            f"{model['id']}: recommend {rec['quant']} "
            f"({rec['size_mb']} MiB, {rec['size_source']}) on {rec['placement']}")
        for opt in model["options"]:
            lines.append(
                f"  {opt['quant']}: {opt['size_mb']} MiB {opt['placement']}, "
                f"{opt['headroom_remaining_mb']} MiB spare beyond reserve")
    for row in plan["excluded"]:
        lines.append(f"excluded {row['id']}: {row['reason']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.quantisation_plan",
        description="Offline quantisation planner (downloads/installs nothing)")
    parser.add_argument("--ram-mb", type=float, required=True)
    parser.add_argument("--vram-mb", type=float)
    parser.add_argument("--headroom-fraction", type=float, default=0.15)
    parser.add_argument("--overhead-mb", type=float, default=512)
    parser.add_argument("--model", action="append", default=[],
                        metavar="ID[=PARAMS_B]",
                        help="candidate model; omit =PARAMS_B if size unknown")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    models = []
    for spec in args.model:
        mid, sep, params = spec.rpartition("=")
        if not sep:
            models.append({"id": spec})
            continue
        try:
            models.append({"id": mid, "params_b": float(params)})
        except ValueError:
            print(f"invalid --model {spec!r}: params must be a number",
                  file=sys.stderr)
            return 2
    try:
        plan = plan_quantisation(
            models, args.ram_mb, args.vram_mb,
            headroom_fraction=args.headroom_fraction,
            overhead_mb=args.overhead_mb)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True) if args.json
          else render_plan(plan), end="" if not args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
