"""Offline local-model swap plan: ordered unload/load sequencing.

``megacook.local_models`` owns which local models may be routed and
``megacook.resources`` sizes what a machine could host, but neither answers
the operator's swap question: *these* models are resident, *those* are
wanted, RAM is *this* -- in what order do I unload and load so I never OOM,
and how do I get back if a load fails halfway?

This module answers it as a pure plan. It loads nothing, unloads nothing,
probes nothing and executes nothing (``executes`` is always False); an
operator or a future executor applies the steps. Fail closed throughout:

- Model ids go through :func:`megacook.local_models.validate_model_id`, so
  cloud-backed ids are refused here exactly as in the routing lane.
- An id whose size is unknown (not inline, not in ``catalog``), or whose
  size is untrustworthy (bool, non-finite, non-positive, absurd), blocks
  the whole plan with no steps: an unprovable peak is treated as an OOM.
- A desired set that cannot fit the budget (RAM minus reserve) blocks
  with the shortfall, never a partial sequence.

Sequencing: when the incoming models fit alongside the resident ones the
plan loads first, so there is no serving gap; otherwise it unloads first.
Within a phase the largest model moves first (frees the most, fails
earliest), ties broken by id, so plans are deterministic. Every step
carries ``resident_mb_after`` so the peak is auditable step by step.
Rollback is always unload-first -- drop what was loaded, then reload what
was unloaded -- so it never peaks above ``max(current, desired)``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from .local_models import validate_model_id

# Sanity bound matching resources' 1 TiB VRAM cap: beyond it a figure is
# lying, and sizing against it (or overflowing float sums) is refused.
MAX_MB = 1 << 20
MAX_MODELS = 256
MAX_ID_CHARS = 256


def _figure(name, value):
    """A caller RAM/reserve figure, failing closed like resources._figure."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or (isinstance(value, float) and not math.isfinite(value)) \
            or value < 0 or value > MAX_MB:
        raise ValueError(
            f"{name} must be a finite figure between 0 and {MAX_MB} MiB, "
            f"got {value!r}")
    return value


def _resolve(models, catalog, side, reasons):
    """``{id: size_mb}`` for one side, appending a reason per problem.

    ``models`` is a mapping of id -> size_mb, or an iterable of ids whose
    sizes come from ``catalog``. Returns None if anything was unprovable.
    """
    if isinstance(models, (str, bytes)) or models is None:
        raise ValueError(
            f"{side} must be a mapping of model id to size_mb or an "
            "iterable of model ids, not a bare string")
    if isinstance(models, Mapping):
        entries = list(models.items())
    else:
        try:
            ids = list(models)
        except TypeError:
            raise ValueError(
                f"{side} must be a mapping of model id to size_mb or an "
                "iterable of model ids") from None
        entries = []
        for mid in ids:
            if isinstance(mid, str) and mid in catalog:
                entries.append((mid, catalog[mid]))
            else:
                entries.append((mid, None))  # unknown, reported below
    if len(entries) > MAX_MODELS:
        reasons.append(f"{side} lists {len(entries)} models; "
                       f"more than {MAX_MODELS} is refused")
        return None
    out = {}
    ok = True
    for mid, size in entries:
        if not isinstance(mid, str) or len(mid) > MAX_ID_CHARS:
            reasons.append(f"{side} model id {mid!r} is invalid")
            ok = False
            continue
        if mid in out:
            reasons.append(f"{side} model {mid!r} is listed twice")
            ok = False
            continue
        try:
            validate_model_id(mid)
        except ValueError as exc:
            reasons.append(str(exc))
            ok = False
            continue
        if size is None:
            reasons.append(f"{side} model {mid!r} is unknown: no size_mb "
                           "given and not in the catalog")
            ok = False
            continue
        if isinstance(size, bool) or not isinstance(size, (int, float)) \
                or (isinstance(size, float) and not math.isfinite(size)) \
                or size <= 0 or size > MAX_MB:
            reasons.append(f"{side} model {mid!r} has an untrustworthy "
                           f"size_mb {size!r}")
            ok = False
            continue
        out[mid] = size
    return out if ok else None


def _steps(phases, resident):
    """Flatten [(action, {id: size}), ...] into auditable step dicts."""
    steps = []
    for action, models in phases:
        for mid in sorted(models, key=lambda m: (-models[m], m)):
            resident += models[mid] if action == "load" else -models[mid]
            steps.append({"action": action, "model": mid,
                          "size_mb": models[mid],
                          "resident_mb_after": resident})
    return steps


def plan_model_swap(current, desired, *, ram_mb, reserve_mb=0,
                    catalog=None) -> dict:
    """Plan swapping resident local models ``current`` for ``desired``.

    Each side is a mapping of model id -> resident size in MiB, or an
    iterable of ids resolved through ``catalog`` (id -> size_mb).
    ``ram_mb`` is the memory the local lane may use; ``reserve_mb`` is
    held back from it (e.g. the autoscaler reserve from
    ``megacook.resources.plan``). Returns a JSON-shaped dict; see the
    module docstring for the verdict, sequencing and rollback rules.
    Malformed RAM/reserve figures raise ValueError; anything about the
    models themselves that cannot be proven returns ``verdict: blocked``
    with reasons and no steps.
    """
    ram_mb = _figure("ram_mb", ram_mb)
    if ram_mb == 0:
        raise ValueError("ram_mb must be positive")
    reserve_mb = _figure("reserve_mb", reserve_mb)
    if catalog is None:
        catalog = {}
    if not isinstance(catalog, Mapping):
        raise ValueError("catalog must be a mapping of model id to size_mb")
    budget = ram_mb - reserve_mb

    reasons = []
    cur = _resolve(current, catalog, "current", reasons)
    des = _resolve(desired, catalog, "desired", reasons)
    plan = {
        "verdict": "blocked", "strategy": None, "executes": False,
        "steps": [], "rollback": [], "keep": [],
        "current_mb": sum(cur.values()) if cur is not None else None,
        "desired_mb": sum(des.values()) if des is not None else None,
        "budget_mb": budget, "peak_mb": None,
        "headroom_mb": None, "shortfall_mb": None, "reasons": reasons,
    }
    if cur is None or des is None:
        return plan

    keep = sorted(mid for mid in cur.keys() & des.keys()
                  if cur[mid] == des[mid])
    unload = {mid: cur[mid] for mid in cur if mid not in keep}
    load = {mid: des[mid] for mid in des if mid not in keep}
    plan["keep"] = keep
    plan["headroom_mb"] = max(0, budget - plan["desired_mb"])
    plan["shortfall_mb"] = max(0, plan["desired_mb"] - max(budget, 0))
    # Unloading everything is always safe, even if reserve ate the budget.
    if plan["desired_mb"] > max(budget, 0):
        reasons.append(
            f"desired models need {plan['desired_mb']} MiB, which exceeds "
            f"the {budget} MiB budget (RAM {ram_mb} minus reserve "
            f"{reserve_mb}) by {plan['shortfall_mb']} MiB")
        return plan
    if plan["current_mb"] > budget:
        reasons.append(
            f"current models already exceed the {budget} MiB budget "
            f"({plan['current_mb']} MiB resident); unloading first")

    if not unload and not load:
        strategy, phases = "noop", []
    elif not load:
        strategy, phases = "unload_only", [("unload", unload)]
    elif not unload:
        strategy, phases = "load_only", [("load", load)]
    elif plan["current_mb"] + sum(load.values()) <= budget:
        strategy = "load_first"  # overlap fits: no serving gap
        phases = [("load", load), ("unload", unload)]
    else:
        strategy = "unload_first"
        phases = [("unload", unload), ("load", load)]
    steps = _steps(phases, plan["current_mb"])
    plan.update(
        verdict="fits", strategy=strategy, steps=steps,
        # Rollback drops the new models before reloading the old ones, so
        # it peaks at max(current, desired) even for a load-first plan.
        rollback=_steps([("unload", load), ("load", unload)],
                        plan["desired_mb"]),
        peak_mb=max([plan["current_mb"]]
                    + [s["resident_mb_after"] for s in steps]),
    )
    return plan
