"""Offline GPU memory fragmentation planner (advisory only).

Composes the shapes megacook already has -- ``resources.probe_gpu`` /
``local_model_plan`` report VRAM as ``vram_mb`` (MiB, ``None`` when unknown)
and ``local_models`` identifies models by plain string ids -- into a
what-if answer for one question: *can this wanted model load now, and if
not, what would have to be evicted, in what order?*

Inputs are plain dicts, e.g.::

    plan_fragmentation(
        total_mb=24576, free_mb=6000,
        loaded=[
            {"name": "llama-8b", "size_mb": 5200, "last_used": 1718000000,
             "pinned": False, "in_use": False},
            {"name": "embed", "size_mb": None, "pinned": True},
        ],
        wanted_mb=8000, wanted_name="qwen-14b")

or from the CLI::

    python3 -m megacook.gpu_fragmentation_flow --total-mb 24576 \
        --free-mb 6000 --wanted-mb 8000 \
        --loaded-json '[{"name": "llama-8b", "size_mb": 5200}]' --json

Advisory only: nothing is loaded, unloaded, probed or contacted.  The
planner never evicts pinned or in-use models, evicts least-recently-used
unpinned models first, and excludes models whose size is unknown from
every sum (flagging them instead of guessing).  Without an allocation
map the largest contiguous block cannot be known exactly, so it is
reported as a conservative estimate with explicit min/max bounds; pass
``free_blocks_mb`` when the caller does know the free-block sizes and
the estimate becomes the real largest block.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

MAX_LOADED = 10_000
_MAX_MB = 1 << 20  # 1 TiB of VRAM, same sanity cap as resources._MAX_VRAM_MB
_MAX_NAME_CHARS = 256

_SIZE_KEYS = ("size_mb", "vram_mb", "size")
_NAME_KEYS = ("name", "id", "model")


def _figure(name, value, *, allow_zero=True):
    """A trustworthy MiB figure, failing closed like resources._figure."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero) or value > _MAX_MB:
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound} and <= {_MAX_MB}, got {value!r}")
    return float(value)


def _known_size(entry):
    """Known size in MiB, or None when missing/untrustworthy (never guessed)."""
    for key in _SIZE_KEYS:
        if key in entry:
            value = entry[key]
            break
    else:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value < 0 or value > _MAX_MB:
        return None
    return float(value)


def _recency(entry):
    """Sort key where smaller = colder, or None when recency is unknown.

    ``last_used`` / ``last_used_at`` are epoch-style timestamps (smaller is
    colder); ``last_used_seconds_ago`` is negated so the same ordering
    holds.  Mixing the two styles in one list is flagged by the caller.
    """
    for key in ("last_used_seconds_ago", "seconds_since_use"):
        if key in entry:
            value = entry[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or (isinstance(value, float) and not math.isfinite(value)) \
                    or value < 0:
                return None
            return -float(value)
    for key in ("last_used", "last_used_at"):
        if key in entry:
            value = entry[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or (isinstance(value, float) and not math.isfinite(value)) \
                    or value < 0:
                return None
            return float(value)
    return None


def _protected(entry):
    """(is_protected, reasons, flags).  Ambiguous flags fail closed: a
    non-boolean pinned/in_use value protects the model rather than risking
    evicting something that might be in use."""
    reasons, flags = [], []
    for key, label in (("pinned", "pinned"), ("in_use", "in_use"),
                       ("inuse", "in_use"), ("active", "in_use")):
        if key not in entry:
            continue
        value = entry[key]
        if value is True:
            if label not in reasons:
                reasons.append(label)
        elif value is not False:
            flags.append(f"invalid_{key}_flag")
            if label not in reasons:
                reasons.append(label)
    return bool(reasons), reasons, flags


def normalise_loaded(loaded) -> list:
    """Validate loaded-model dicts into planner entries (input order kept)."""
    if loaded is None:
        loaded = []
    if not isinstance(loaded, (list, tuple)):
        raise ValueError("loaded must be a list of model dicts")
    if len(loaded) > MAX_LOADED:
        raise ValueError(f"loaded has {len(loaded)} entries, cap is {MAX_LOADED}")
    entries, seen_names = [], set()
    for index, raw in enumerate(loaded):
        if not isinstance(raw, dict):
            raise ValueError(f"loaded[{index}] must be a dict, got {raw!r}")
        name = next((raw[k] for k in _NAME_KEYS if k in raw), None)
        flags = []
        if not isinstance(name, str) or not name.strip():
            name = f"model-{index}"
            flags.append("missing_name")
        elif len(name) > _MAX_NAME_CHARS:
            name = name[:_MAX_NAME_CHARS]
            flags.append("name_truncated")
        if name in seen_names:
            flags.append("duplicate_name")
        seen_names.add(name)
        size = _known_size(raw)
        if size is None:
            flags.append("unknown_size")
        recency = _recency(raw)
        if recency is None:
            flags.append("unknown_last_used")
        protected, reasons, flag_flags = _protected(raw)
        flags.extend(flag_flags)
        entries.append({
            "index": index, "name": name, "size_mb": size,
            "recency": recency, "protected": protected,
            "protected_reasons": reasons, "flags": flags,
        })
    return entries


def _largest_contiguous(free_mb, known_loaded_count, free_blocks_mb):
    """(estimate, minimum, maximum, method) for the largest free block."""
    if free_blocks_mb is not None:
        if not isinstance(free_blocks_mb, (list, tuple)):
            raise ValueError("free_blocks_mb must be a list of MiB figures")
        blocks = [_figure("free_blocks_mb entry", b) for b in free_blocks_mb]
        largest = max(blocks) if blocks else 0.0
        # Caller-supplied blocks cannot exceed the reported free total.
        largest = min(largest, free_mb)
        return largest, largest, largest, "caller_supplied_free_blocks"
    if free_mb == 0:
        return 0.0, 0.0, 0.0, "no_free_memory"
    if known_loaded_count == 0:
        return free_mb, free_mb, free_mb, "nothing_loaded"
    # With n allocations there are at most n+1 free gaps, so the largest
    # gap is at least free/(n+1); it can be as large as all of free.  The
    # conservative lower bound is the estimate -- never over-promising a
    # contiguous block the allocator may not actually have.
    minimum = free_mb / (known_loaded_count + 1)
    return minimum, minimum, free_mb, "conservative_gap_lower_bound"


def plan_fragmentation(total_mb, free_mb, loaded, wanted_mb,
                       wanted_name=None, reserve_mb=0, free_blocks_mb=None):
    """Plan whether ``wanted_mb`` fits, and what eviction would take.

    Returns a JSON-serialisable dict.  Raises ValueError on untrustworthy
    top-level figures (NaN/inf/bool/negative/free > total); per-model
    problems (unknown size, unknown recency, odd flags) are flagged in
    the result and excluded from the maths instead of raising.
    """
    total = _figure("total_mb", total_mb, allow_zero=False)
    free = _figure("free_mb", free_mb)
    wanted = _figure("wanted_mb", wanted_mb, allow_zero=False)
    reserve = _figure("reserve_mb", reserve_mb)
    if free > total:
        raise ValueError(f"free_mb {free} exceeds total_mb {total}")
    if reserve >= total:
        raise ValueError("reserve_mb must be smaller than total_mb")

    entries = normalise_loaded(loaded)
    known = [e for e in entries if e["size_mb"] is not None]
    unknown_size = [e for e in entries if e["size_mb"] is None]
    used_known = sum(e["size_mb"] for e in known)
    unaccounted = (total - free) - used_known

    warnings = []
    if unknown_size:
        warnings.append(
            f"{len(unknown_size)} loaded model(s) have unknown size and are "
            "excluded from all sums: " + ", ".join(e["name"] for e in unknown_size))
    if unaccounted < 0:
        warnings.append(
            "known loaded sizes exceed total-free; figures are inconsistent "
            "(over-accounted), sums use the reported free_mb as authoritative")
    elif unaccounted > 0 and entries:
        warnings.append(
            f"{unaccounted:g} MiB is used by something other than the listed "
            "loaded models (overhead or other processes)")

    estimate, contig_min, contig_max, method = _largest_contiguous(
        free, len(known), free_blocks_mb)
    frag_ratio = 0.0 if free == 0 else 1.0 - estimate / free
    if free == 0:
        frag_verdict = "none_free"
    elif frag_ratio < 0.1:
        frag_verdict = "low"
    elif frag_ratio < 0.5:
        frag_verdict = "moderate"
    else:
        frag_verdict = "high"

    # Evictable: known size, not protected.  LRU first; unknown recency
    # sorts after known-cold models (never assume an unreported model is
    # the coldest), ties broken by input order for determinism.
    evictable = sorted(
        (e for e in known if not e["protected"]),
        key=lambda e: (e["recency"] is None,
                       e["recency"] if e["recency"] is not None else 0.0,
                       e["index"]))
    protected = [e for e in entries if e["protected"]]
    evictable_total = sum(e["size_mb"] for e in evictable)
    need = wanted + reserve

    fits_now = need <= estimate
    fits_total_free = need <= free
    # Minimal LRU prefix whose eviction makes total free cover the want.
    eviction, freed = [], 0.0
    if not fits_total_free:
        for entry in evictable:
            eviction.append(entry)
            freed += entry["size_mb"]
            if free + freed >= need:
                break
    fits_after = fits_total_free or free + freed >= need
    unknown_evictable = [e for e in unknown_size if not e["protected"]]

    if wanted > total - reserve:
        verdict = "oversized_never_fits"
    elif fits_now:
        verdict = "fits_now"
    elif fits_total_free:
        # Enough free in total, but the conservative contiguous estimate
        # cannot promise one block; evicting/compacting may be needed.
        verdict = "fits_total_free_fragmentation_uncertain"
    elif fits_after:
        verdict = "fits_after_eviction"
    elif unknown_evictable:
        verdict = "cannot_fit_on_known_sizes_unknown_may_help"
    else:
        verdict = "cannot_fit"

    planned_freed = freed if verdict == "fits_after_eviction" else 0.0
    if verdict not in ("fits_after_eviction",):
        eviction_out = []
    else:
        eviction_out = eviction
    headroom_after = free + planned_freed - need
    shortfall = max(0.0, need - (free + evictable_total)) \
        if not fits_total_free else 0.0

    # Reload order: most-recently-used evicted model first (reverse of
    # eviction), each checked against the headroom left after the wanted
    # model loads, so the operator sees what can come back immediately.
    reload_plan, remaining = [], max(headroom_after, 0.0)
    for entry in reversed(eviction_out):
        fits_back = entry["size_mb"] <= remaining
        if fits_back:
            remaining -= entry["size_mb"]
        reload_plan.append({"name": entry["name"], "size_mb": entry["size_mb"],
                            "fits_in_headroom": fits_back})

    def public(entry):
        return {"name": entry["name"], "size_mb": entry["size_mb"],
                "protected": entry["protected"],
                "protected_reasons": entry["protected_reasons"],
                "flags": entry["flags"]}

    return {
        "advisory_only": True,
        "wanted": {"name": wanted_name, "size_mb": wanted},
        "total_mb": total, "free_mb": free, "reserve_mb": reserve,
        "used_known_mb": used_known, "unaccounted_mb": unaccounted,
        "verdict": verdict,
        "fits_now": fits_now,
        "fits_total_free": fits_total_free,
        "fits_after_eviction": bool(fits_after and wanted <= total - reserve),
        "fragmentation": {
            "verdict": frag_verdict,
            "ratio": round(frag_ratio, 6),
            "largest_contiguous_estimate_mb": estimate,
            "largest_contiguous_min_mb": contig_min,
            "largest_contiguous_max_mb": contig_max,
            "estimate_method": method,
        },
        "eviction_order": [public(e) for e in eviction_out],
        "evictable_order": [public(e) for e in evictable],
        "reload_order": reload_plan,
        "protected": [public(e) for e in protected],
        "unknown_size": [public(e) for e in unknown_size],
        "freed_by_eviction_mb": planned_freed,
        "headroom_after_mb": headroom_after,
        "shortfall_mb": shortfall,
        "warnings": warnings,
        "loaded": [public(e) for e in entries],
    }


def plan_from_resources(gpu, free_mb, loaded, wanted_mb, **kwargs):
    """Plan from a ``resources.probe_gpu``-shaped dict (``vram_mb`` key).

    Unknown VRAM (``vram_mb`` None, as resources reports for unified or
    undetected GPUs) fails closed rather than planning against a guess.
    """
    if not isinstance(gpu, dict) or gpu.get("vram_mb") is None:
        raise ValueError("gpu vram_mb is unknown; cannot plan fragmentation")
    return plan_fragmentation(gpu["vram_mb"], free_mb, loaded, wanted_mb, **kwargs)


def _format(plan) -> str:
    frag = plan["fragmentation"]
    lines = [
        f"verdict: {plan['verdict']} (advisory only; nothing loaded/unloaded)",
        f"wanted: {plan['wanted']['name'] or 'model'} "
        f"{plan['wanted']['size_mb']:g} MiB, free {plan['free_mb']:g}/"
        f"{plan['total_mb']:g} MiB",
        f"fragmentation: {frag['verdict']} (ratio {frag['ratio']:.2f}), "
        f"largest contiguous estimate "
        f"{frag['largest_contiguous_estimate_mb']:g} MiB "
        f"[{frag['largest_contiguous_min_mb']:g}.."
        f"{frag['largest_contiguous_max_mb']:g}, {frag['estimate_method']}]",
        f"headroom after: {plan['headroom_after_mb']:g} MiB",
    ]
    if plan["eviction_order"]:
        lines.append("evict (LRU first): " + ", ".join(
            f"{e['name']} ({e['size_mb']:g} MiB)" for e in plan["eviction_order"]))
    if plan["reload_order"]:
        lines.append("reload order: " + ", ".join(
            e["name"] + ("" if e["fits_in_headroom"] else " (waits)")
            for e in plan["reload_order"]))
    if plan["shortfall_mb"]:
        lines.append(f"shortfall: {plan['shortfall_mb']:g} MiB even after "
                     "evicting everything evictable")
    lines.extend(f"warning: {w}" for w in plan["warnings"])
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.gpu_fragmentation_flow",
        description="Offline GPU fragmentation / eviction planner (advisory).")
    parser.add_argument("--total-mb", type=float, required=True)
    parser.add_argument("--free-mb", type=float, required=True)
    parser.add_argument("--wanted-mb", type=float, required=True)
    parser.add_argument("--wanted-name")
    parser.add_argument("--reserve-mb", type=float, default=0)
    parser.add_argument("--loaded-json", default="[]",
                        help="JSON list of {name,size_mb,last_used,pinned,in_use}")
    parser.add_argument("--free-blocks-mb",
                        help="comma-separated known free-block sizes in MiB")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        loaded = json.loads(args.loaded_json)
        blocks = None
        if args.free_blocks_mb:
            blocks = [float(b) for b in args.free_blocks_mb.split(",") if b.strip()]
        plan = plan_fragmentation(
            args.total_mb, args.free_mb, loaded, args.wanted_mb,
            wanted_name=args.wanted_name, reserve_mb=args.reserve_mb,
            free_blocks_mb=blocks)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2) if args.json else _format(plan))
    return 0 if plan["fits_after_eviction"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
