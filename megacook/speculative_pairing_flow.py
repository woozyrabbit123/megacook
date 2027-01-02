"""Offline speculative-decoding pairing planner for local models.

Advisory only: given an inventory of local models (the shapes the rest of
megacook already speaks -- plain dicts, as in ``local_models`` discovery
results, ``resources.probe_gpu`` VRAM figures and ``quality`` scores),
work out which small *draft* model could speculatively decode for which
large *target* model, what speedup to expect, and whether the pair fits
in VRAM.  Nothing here loads a model, opens a socket, edits config or
routes a request; it prints a plan an operator can act on (or ignore).

A pair is valid only when it is safe to speculate:

- same model family AND same vocabulary/tokenizer id, both *known*.
  Unknown vocab is never paired -- not even with another unknown --
  because draft tokens are meaningless to a target with a different
  tokenizer, and guessing would silently corrupt output.
- the draft is much smaller (<= 35% of target params by default) and
  much faster (>= 1.8x target tok/s by default); otherwise the draft
  overhead eats the gain.
- every figure is a finite positive number.  NaN/inf/bool/negative
  speeds or sizes make the model invalid, never "fast".
- cloud-backed model ids (``local_models.is_cloud_model_id``) are
  refused: this lane is local-only, £0.

Speedup model (stated, not hidden): with ``gamma`` draft tokens per
round and per-token acceptance probability ``alpha`` (default 0.7),
expected tokens per round is ``(1 - alpha**(gamma+1)) / (1 - alpha)``
(the +1 is the target's bonus token).  A round costs
``gamma / draft_tok_s + 1 / target_tok_s`` seconds -- one target
verification pass priced as one target token, which ignores how verify
cost grows with gamma, so treat the estimate as optimistic.  Real
acceptance depends on draft/target agreement on *your* workload;
measure it before trusting the number.  Speculative decoding is
lossless when implemented correctly (the target verifies every token),
so target quality is reported for context and tie-breaking only -- the
pairing does not change what the target would have said.

VRAM: a model's footprint is its stated ``vram_mb`` when given, else
estimated from params x quant bytes-per-param (weights only; KV cache
and runtime overhead are on top, so leave headroom).  Unknown quant
means unknown footprint, reported as such rather than guessed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

from megacook.local_models import is_cloud_model_id

DEFAULT_ACCEPTANCE_RATE = 0.7
DEFAULT_DRAFT_TOKENS = 4
DEFAULT_MAX_DRAFT_RATIO = 0.35
DEFAULT_MIN_SPEED_RATIO = 1.8
DEFAULT_MIN_SPEEDUP = 1.05

# Approximate weight bytes per parameter by quant label (weights only).
_QUANT_BYTES = {
    "q2": 0.3125, "q3": 0.4375, "q4": 0.5625, "q5": 0.6875,
    "q6": 0.8125, "q8": 1.0625, "int4": 0.5, "int8": 1.0,
    "fp16": 2.0, "bf16": 2.0, "f16": 2.0, "fp32": 4.0, "f32": 4.0,
}


def _finite_positive(value):
    """Float value when it is a finite positive real number, else None.

    Bools are rejected (``True`` is not 1 tok/s) and NaN/inf never pass:
    a NaN speed must not sort as fastest or slip through comparisons.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def _text(value):
    """Normalised non-empty string, else None (unknown)."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _first(row, keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _quant_bytes(quant):
    if not isinstance(quant, str):
        return None
    label = quant.strip().lower()
    if label in _QUANT_BYTES:
        return _QUANT_BYTES[label]
    # llama.cpp style labels: q4_k_m, q5_k_s, iq4_xs, q8_0, ...
    for prefix in ("iq2", "iq3", "iq4"):
        if label.startswith(prefix):
            return _QUANT_BYTES["q" + prefix[2]]
    for prefix in ("q2", "q3", "q4", "q5", "q6", "q8"):
        if label.startswith(prefix + "_") or label.startswith(prefix + "-"):
            return _QUANT_BYTES[prefix]
    return None


def _normalise_model(row, seen_ids):
    """Return (model_dict, None) or (None, invalid_entry)."""
    if not isinstance(row, dict):
        return None, {"model": None, "reasons": ["inventory entry is not an object"]}
    mid = _text(_first(row, ("id", "model", "name")))
    if mid is None:
        return None, {"model": None, "reasons": ["model id is missing or not text"]}
    reasons = []
    if mid in seen_ids:
        reasons.append("duplicate model id in inventory")
    if is_cloud_model_id(mid):
        reasons.append("cloud-backed model id refused (local-only lane)")
    params = _finite_positive(
        _first(row, ("params_b", "params", "parameters_b", "size_b")))
    if params is None:
        reasons.append("params_b is missing or not a finite positive number")
    tok_s = _finite_positive(
        _first(row, ("tok_s", "tokens_per_second", "tps", "tok_per_s")))
    if tok_s is None:
        reasons.append("tok_s is missing or not a finite positive number")
    if reasons:
        return None, {"model": mid, "reasons": reasons}
    seen_ids.add(mid)

    footprint = _finite_positive(
        _first(row, ("vram_mb", "footprint_mb", "size_mb", "memory_mb")))
    source = "stated" if footprint is not None else None
    if footprint is None:
        per_param = _quant_bytes(_first(row, ("quant", "quantization")))
        if per_param is not None:
            footprint = params * 1000.0 * per_param  # GB-ish -> MB
            source = "estimated"
    return {
        "id": mid,
        "family": _text(row.get("family")),
        "vocab_id": _text(_first(row, ("vocab_id", "vocab", "tokenizer_id"))),
        "params_b": params,
        "quant": _text(_first(row, ("quant", "quantization"))),
        "tok_s": tok_s,
        "vram_mb": footprint,
        "vram_source": source,
    }, None


def estimate_speedup(*, draft_tok_s, target_tok_s,
                     acceptance_rate=DEFAULT_ACCEPTANCE_RATE,
                     draft_tokens=DEFAULT_DRAFT_TOKENS) -> dict:
    """Expected speculative-decoding speedup under stated assumptions."""
    draft = _finite_positive(draft_tok_s)
    target = _finite_positive(target_tok_s)
    if draft is None or target is None:
        raise ValueError("draft_tok_s and target_tok_s must be finite positive numbers")
    if isinstance(acceptance_rate, bool) \
            or not isinstance(acceptance_rate, (int, float)) \
            or not math.isfinite(float(acceptance_rate)) \
            or not 0.0 <= float(acceptance_rate) <= 1.0:
        raise ValueError("acceptance_rate must be a number between 0 and 1")
    if isinstance(draft_tokens, bool) or not isinstance(draft_tokens, int) \
            or not 1 <= draft_tokens <= 64:
        raise ValueError("draft_tokens must be an integer between 1 and 64")
    alpha = float(acceptance_rate)
    gamma = draft_tokens
    if alpha >= 1.0:
        expected = float(gamma + 1)
    else:
        expected = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
    round_seconds = gamma / draft + 1.0 / target
    effective = expected / round_seconds
    return {
        "acceptance_rate": alpha,
        "draft_tokens": gamma,
        "expected_tokens_per_round": round(expected, 4),
        "effective_tok_s": round(effective, 2),
        "speedup": round(effective / target, 4),
    }


def _budget_mb(vram_mb, resources):
    """VRAM budget from an explicit figure or a resources-shaped dict."""
    budget = _finite_positive(vram_mb)
    if budget is not None:
        return budget
    if isinstance(resources, dict):
        budget = _finite_positive(resources.get("vram_mb"))
        if budget is not None:
            return budget
        gpu = resources.get("gpu")
        if isinstance(gpu, dict):
            return _finite_positive(gpu.get("vram_mb"))
    return None


def _quality_score(quality, mid):
    if not isinstance(quality, dict) or mid not in quality:
        return None
    value = quality[mid]
    if isinstance(value, dict):  # quality.summary()-shaped
        value = value.get("quality")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return round(value, 4)


def plan_pairings(models, *, vram_mb=None, resources=None, quality=None,
                  acceptance_rate=DEFAULT_ACCEPTANCE_RATE,
                  draft_tokens=DEFAULT_DRAFT_TOKENS,
                  max_draft_ratio=DEFAULT_MAX_DRAFT_RATIO,
                  min_speed_ratio=DEFAULT_MIN_SPEED_RATIO,
                  min_speedup=DEFAULT_MIN_SPEEDUP) -> dict:
    """Plan draft->target speculative pairs for a local-model inventory.

    ``models`` is a list of plain dicts: ``id``, ``family``, ``vocab_id``,
    ``params_b``, ``quant``, ``tok_s`` and optionally ``vram_mb``
    (footprint).  ``resources`` may be a ``resources.probe_gpu``-shaped
    dict (or ``{"gpu": ...}``) supplying the VRAM budget; ``quality``
    maps model id -> score in [0, 1] (or a summary dict with ``quality``).
    Advisory only: nothing is loaded, routed or written.
    """
    # Validate the assumption knobs up front via the estimator's rules.
    estimate_speedup(draft_tok_s=2, target_tok_s=1,
                     acceptance_rate=acceptance_rate, draft_tokens=draft_tokens)
    for name, value, lo, hi in (
            ("max_draft_ratio", max_draft_ratio, 0.0, 1.0),
            ("min_speed_ratio", min_speed_ratio, 1.0, 1000.0),
            ("min_speedup", min_speedup, 0.0, 1000.0)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or not lo < float(value) <= hi:
            raise ValueError(f"{name} must be a number in ({lo}, {hi}]")

    budget = _budget_mb(vram_mb, resources)
    valid, invalid, seen_ids = [], [], set()
    if isinstance(models, list):
        for row in models:
            model, bad = _normalise_model(row, seen_ids)
            (valid if model is not None else invalid).append(
                model if model is not None else bad)

    pairs = []
    for target in valid:
        for draft in valid:
            if draft["id"] == target["id"]:
                continue
            # Same family AND same vocab, both known. Unknown never pairs.
            if target["family"] is None or draft["family"] is None \
                    or target["vocab_id"] is None or draft["vocab_id"] is None:
                continue
            if target["family"].lower() != draft["family"].lower() \
                    or target["vocab_id"] != draft["vocab_id"]:
                continue
            if draft["params_b"] > max_draft_ratio * target["params_b"]:
                continue
            if draft["tok_s"] < min_speed_ratio * target["tok_s"]:
                continue
            est = estimate_speedup(
                draft_tok_s=draft["tok_s"], target_tok_s=target["tok_s"],
                acceptance_rate=acceptance_rate, draft_tokens=draft_tokens)
            combined = None
            if draft["vram_mb"] is not None and target["vram_mb"] is not None:
                combined = round(draft["vram_mb"] + target["vram_mb"], 1)
            if budget is None or combined is None:
                fit = "unknown"
            elif combined <= budget:
                fit = "fits"
            else:
                fit = "exceeds"
            pairs.append({
                "draft": draft["id"],
                "target": target["id"],
                "family": target["family"],
                "vocab_id": target["vocab_id"],
                "draft_params_b": draft["params_b"],
                "target_params_b": target["params_b"],
                "draft_tok_s": draft["tok_s"],
                "target_tok_s": target["tok_s"],
                "speed_ratio": round(draft["tok_s"] / target["tok_s"], 3),
                "expected_tokens_per_round": est["expected_tokens_per_round"],
                "effective_tok_s": est["effective_tok_s"],
                "speedup": est["speedup"],
                "draft_vram_mb": (round(draft["vram_mb"], 1)
                                  if draft["vram_mb"] is not None else None),
                "draft_vram_source": draft["vram_source"],
                "target_vram_mb": (round(target["vram_mb"], 1)
                                   if target["vram_mb"] is not None else None),
                "target_vram_source": target["vram_source"],
                "combined_vram_mb": combined,
                "vram_budget_mb": budget,
                "vram_fit": fit,
                "headroom_mb": (round(budget - combined, 1)
                                if budget is not None and combined is not None
                                else None),
                "draft_quality": _quality_score(quality, draft["id"]),
                "target_quality": _quality_score(quality, target["id"]),
                "recommended": bool(est["speedup"] >= min_speedup
                                    and fit != "exceeds"),
            })
    # Best first: speedup, then draft quality (tie-break), then ids so the
    # plan is deterministic for identical inventories.
    pairs.sort(key=lambda p: (-p["speedup"],
                              -(p["draft_quality"] or 0.0),
                              p["target"], p["draft"]))

    best = {}
    for pair in pairs:
        if pair["recommended"] and pair["target"] not in best:
            best[pair["target"]] = pair

    unpaired = []
    for target in valid:
        if target["id"] in best:
            continue
        reasons = []
        if target["vocab_id"] is None:
            reasons.append("unknown vocab_id: never paired (tokenizer "
                           "compatibility cannot be proven)")
        if target["family"] is None:
            reasons.append("unknown family: never paired")
        own = [p for p in pairs if p["target"] == target["id"]]
        if own and all(p["vram_fit"] == "exceeds" for p in own):
            reasons.append(
                f"every valid draft pair exceeds the VRAM budget "
                f"({budget:g} MB); smallest combined footprint is "
                f"{min(p['combined_vram_mb'] for p in own):g} MB")
        elif own:
            reasons.append(
                f"no pair reaches the minimum worthwhile speedup "
                f"{min_speedup:g}x at acceptance_rate={acceptance_rate:g} "
                f"(best {max(p['speedup'] for p in own):g}x)")
        elif not reasons:
            reasons.append(
                "no same family/vocab draft that is much smaller "
                f"(<= {max_draft_ratio:g}x params) and much faster "
                f"(>= {min_speed_ratio:g}x tok/s) in the inventory")
        unpaired.append({"model": target["id"], "reasons": reasons})

    return {
        "advisory_only": True,
        "assumptions": {
            "acceptance_rate": float(acceptance_rate),
            "draft_tokens": draft_tokens,
            "max_draft_ratio": float(max_draft_ratio),
            "min_speed_ratio": float(min_speed_ratio),
            "min_speedup": float(min_speedup),
            "vram_budget_mb": budget,
            "notes": [
                f"acceptance_rate={float(acceptance_rate):g} is an assumption, "
                "not a measurement: real acceptance depends on draft/target "
                "agreement on your workload",
                "one target verification pass is priced as one target token; "
                "verify cost growth with draft_tokens is ignored, so "
                "speedups are optimistic",
                "estimated footprints are weights only (params x quant "
                "bytes); KV cache and runtime overhead need headroom",
                "speculative decoding is lossless when the target verifies "
                "every token, so quality scores are context/tie-break only",
                "advisory only: no model is loaded, no config is changed, "
                "nothing is routed",
            ],
        },
        "models_considered": len(valid),
        "pairs": pairs,
        "best_per_target": best,
        "unpaired": unpaired,
        "invalid": invalid,
    }


def render_text(plan) -> str:
    lines = ["Speculative-decoding pairing plan (advisory only)"]
    a = plan["assumptions"]
    lines.append(
        f"Assumptions: acceptance_rate={a['acceptance_rate']:g}, "
        f"draft_tokens={a['draft_tokens']}, "
        f"vram_budget_mb={a['vram_budget_mb'] if a['vram_budget_mb'] is not None else 'unknown'}")
    if plan["best_per_target"]:
        lines.append("Best pair per target:")
        for target in sorted(plan["best_per_target"]):
            p = plan["best_per_target"][target]
            lines.append(
                f"  {p['draft']} -> {target}: ~{p['speedup']:g}x "
                f"({p['target_tok_s']:g} -> {p['effective_tok_s']:g} tok/s), "
                f"VRAM {p['combined_vram_mb']} MB ({p['vram_fit']})")
    else:
        lines.append("No recommended pairs.")
    for entry in plan["unpaired"]:
        lines.append(f"Unpaired {entry['model']}: " + "; ".join(entry["reasons"]))
    for entry in plan["invalid"]:
        lines.append(f"Invalid {entry['model']}: " + "; ".join(entry["reasons"]))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="speculative_pairing_flow",
        description="Offline, advisory speculative-decoding draft/target "
                    "pairing planner for local models. Loads nothing.")
    parser.add_argument("inventory",
                        help="JSON file: a list of models, or an object with "
                             "models/vram_mb/resources/quality; '-' for stdin")
    parser.add_argument("--vram-mb", type=float, default=None)
    parser.add_argument("--acceptance-rate", type=float,
                        default=DEFAULT_ACCEPTANCE_RATE)
    parser.add_argument("--draft-tokens", type=int, default=DEFAULT_DRAFT_TOKENS)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        if args.inventory == "-":
            raw = sys.stdin.read()
        else:
            with open(args.inventory, encoding="utf-8") as fh:
                raw = fh.read()
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read inventory: {exc}", file=sys.stderr)
        return 2
    if isinstance(data, list):
        data = {"models": data}
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        print("error: inventory must be a list of models or an object "
              "with a 'models' list", file=sys.stderr)
        return 2
    try:
        plan = plan_pairings(
            data["models"],
            vram_mb=args.vram_mb if args.vram_mb is not None
            else data.get("vram_mb"),
            resources=data.get("resources"),
            quality=data.get("quality"),
            acceptance_rate=args.acceptance_rate,
            draft_tokens=args.draft_tokens)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(plan, indent=2, allow_nan=False))
    else:
        print(render_text(plan), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
