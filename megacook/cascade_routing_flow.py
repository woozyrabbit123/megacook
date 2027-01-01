"""Offline cascade-routing planner: cheap/small first, escalate on low confidence.

Composes routing candidates with measured quality scores and quota costs
into a *plan* (nothing is called, sent or spent): try the cheapest/smallest
proven-free candidate first, escalate to a stronger proven-free candidate
only when the previous stage's confidence falls below a threshold, and
compare the expected quality / latency / quota against going straight to
the strongest candidate.  A threshold sweep shows what each confidence
cut-off costs before anyone wires it into the router.

Safety gates are fail-closed and cannot be relaxed by the input:

* only ``cost_class == "proven_free"`` candidates are eligible -- paid and
  unknown (including missing or misspelled) cost classes are excluded;
* ``private: true`` keeps *every* stage, including the direct-strong
  baseline, on ``local`` candidates; with no local candidate the plan is
  ``blocked`` rather than silently going remote;
* unknown keys are rejected, so a typo such as ``privat`` or ``locl``
  cannot silently drop a privacy/local constraint;
* thin quality/confidence data is flagged and shrunk toward neutral
  (0.5), so one lucky sample cannot claim perfection or certain
  acceptance.

Input (JSON object)::

    {
      "private": false,                    // bool, default false
      "confidence_threshold": 0.7,         // 0..1, default 0.7
      "min_quality_samples": 20,           // thin-data gate / shrinkage
      "max_stages": 4,                     // 1..8
      "max_quality_loss": 0.02,            // vs direct-strong, for advice
      "sweep_thresholds": [0.0, 0.5, ...], // <=21 values in 0..1
      "candidates": [{
        "id": "small", "provider": "p", "model": "m",
        "cost_class": "proven_free",       // paid/unknown => excluded
        "local": false,
        "quality": 0.75,                   // measured score 0..1
        "quality_samples": 100,
        "confidence_samples": [0.9, ...],  // observed confidences, or
        "confidence_mean": 0.8, "confidence_sd": 0.15,
        "latency_ms": 100, "quota_units": 1,
        "quota_remaining": 500,            // optional
        "size_b": 3                        // optional, small-first tiebreak
      }]
    }

With neither confidence form, acceptance is estimated from quality
(mean = quality, sd = 0.2) and flagged ``confidence_estimated``.

Model: stage i is reached with probability prod_{j<i} (1 - accept_j),
where accept_j = P(confidence_j >= threshold), shrunk toward 0.5 by the
amount of confidence evidence.  The last stage is terminal.  Expected
quality weights each stage's (shrunk) quality by reach x accept; this
approximates accepted answers at the stage's average quality.

CLI: ``python -m megacook.cascade_routing_flow --json < plan.json``
(exit 2, message on stderr, no traceback, on any malformed input).
"""
from __future__ import annotations

import json
import math
import sys

MAX_STDIN_BYTES = 1_000_000
MAX_CANDIDATES = 64
MAX_CONFIDENCE_SAMPLES = 1000
MAX_SWEEP = 21
MAX_STRING = 128
MAX_SAMPLES = 10 ** 9
MAX_LATENCY_MS = 3_600_000.0
MAX_QUOTA = 1e9

_TOP_KEYS = {"private", "confidence_threshold", "min_quality_samples",
             "max_stages", "max_quality_loss", "sweep_thresholds", "candidates"}
_CAND_KEYS = {"id", "provider", "model", "cost_class", "local", "quality",
              "quality_samples", "samples", "confidence_samples",
              "confidence_mean", "confidence_sd", "latency_ms",
              "quota_units", "quota_remaining", "size_b"}
_DEFAULT_SWEEP = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]


class CascadeError(ValueError):
    """Malformed planner input; callers must fail closed."""


def _num(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CascadeError(f"{name} must be a number")
    try:
        out = float(value)
    except OverflowError:
        raise CascadeError(f"{name} must be finite and within [{lo}, {hi}]") from None
    if not math.isfinite(out) or not lo <= out <= hi:
        raise CascadeError(f"{name} must be finite and within [{lo}, {hi}]")
    return out


def _int(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int):
        raise CascadeError(f"{name} must be an integer")
    if not lo <= value <= hi:
        raise CascadeError(f"{name} must be within [{lo}, {hi}]")
    return value


def _str(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_STRING:
        raise CascadeError(f"{name} must be a non-empty string <= {MAX_STRING} chars")
    return value.strip()


def _parse_candidate(raw, index, private, min_samples):
    where = f"candidates[{index}]"
    if not isinstance(raw, dict):
        raise CascadeError(f"{where} must be an object")
    unknown = set(raw) - _CAND_KEYS
    if unknown:
        raise CascadeError(f"{where} has unknown keys: {sorted(unknown)}")
    if "id" not in raw:
        raise CascadeError(f"{where}.id is required")
    cand = {"id": _str(raw["id"], f"{where}.id"),
            "provider": _str(raw["provider"], f"{where}.provider") if "provider" in raw else "",
            "model": _str(raw["model"], f"{where}.model") if "model" in raw else ""}
    local = raw.get("local", False)
    if not isinstance(local, bool):
        raise CascadeError(f"{where}.local must be a boolean")
    cand["local"] = local

    reasons = []
    cost = raw.get("cost_class")
    if cost is not None and not isinstance(cost, str):
        raise CascadeError(f"{where}.cost_class must be a string")
    cost = cost.strip().lower() if isinstance(cost, str) else "unknown"
    cand["cost_class"] = cost
    if cost == "paid":
        reasons.append("paid")
    elif cost != "proven_free":
        reasons.append("unknown_cost")
    if private and not local:
        reasons.append("private_requires_local")

    if "quality" in raw:
        cand["quality"] = _num(raw["quality"], f"{where}.quality", 0.0, 1.0)
    else:
        cand["quality"] = None
        reasons.append("missing_quality")
    if "quality_samples" in raw and "samples" in raw:
        raise CascadeError(f"{where} has both quality_samples and samples")
    samples = raw.get("quality_samples", raw.get("samples", 0))
    cand["quality_samples"] = _int(samples, f"{where}.quality_samples", 0, MAX_SAMPLES)

    if "latency_ms" in raw:
        cand["latency_ms"] = _num(raw["latency_ms"], f"{where}.latency_ms", 0.0, MAX_LATENCY_MS)
    else:
        cand["latency_ms"] = None
        reasons.append("missing_latency")
    if "quota_units" in raw:
        cand["quota_units"] = _num(raw["quota_units"], f"{where}.quota_units", 0.0, MAX_QUOTA)
    else:
        cand["quota_units"] = None
        reasons.append("missing_quota")
    cand["quota_remaining"] = (
        _num(raw["quota_remaining"], f"{where}.quota_remaining", 0.0, MAX_QUOTA)
        if "quota_remaining" in raw else None)
    if (cand["quota_units"] is not None and cand["quota_remaining"] is not None
            and cand["quota_units"] > cand["quota_remaining"]):
        reasons.append("quota_exhausted")
    cand["size_b"] = (_num(raw["size_b"], f"{where}.size_b", 1e-9, 10000.0)
                      if "size_b" in raw else None)

    # Confidence evidence: empirical samples, a mean/sd summary, or neither.
    has_samples = "confidence_samples" in raw
    has_mean = "confidence_mean" in raw or "confidence_sd" in raw
    if has_samples and has_mean:
        raise CascadeError(f"{where} has both confidence_samples and confidence_mean/sd")
    cand["confidence_estimated"] = False
    if has_samples:
        samples_c = raw["confidence_samples"]
        if not isinstance(samples_c, list) or not 1 <= len(samples_c) <= MAX_CONFIDENCE_SAMPLES:
            raise CascadeError(
                f"{where}.confidence_samples must be a list of 1..{MAX_CONFIDENCE_SAMPLES}")
        cand["confidence_samples"] = [
            _num(v, f"{where}.confidence_samples[]", 0.0, 1.0) for v in samples_c]
        cand["confidence_mean"] = cand["confidence_sd"] = None
        cand["confidence_evidence"] = len(samples_c)
    elif has_mean:
        if "confidence_mean" not in raw:
            raise CascadeError(f"{where}.confidence_sd without confidence_mean")
        cand["confidence_samples"] = None
        cand["confidence_mean"] = _num(raw["confidence_mean"], f"{where}.confidence_mean", 0.0, 1.0)
        cand["confidence_sd"] = _num(raw.get("confidence_sd", 0.15),
                                     f"{where}.confidence_sd", 0.0, 0.5)
        cand["confidence_evidence"] = cand["quality_samples"]
    else:
        cand["confidence_samples"] = None
        cand["confidence_mean"] = cand["quality"] if cand["quality"] is not None else 0.5
        cand["confidence_sd"] = 0.2
        cand["confidence_estimated"] = True
        cand["confidence_evidence"] = cand["quality_samples"]

    n = cand["quality_samples"]
    cand["thin_quality_data"] = n < min_samples
    cand["thin_confidence_data"] = cand["confidence_evidence"] < min_samples
    if cand["quality"] is not None:
        # Shrink toward neutral 0.5 with min_samples pseudo-observations.
        cand["effective_quality"] = (cand["quality"] * n + 0.5 * min_samples) / (n + min_samples) \
            if (n + min_samples) else cand["quality"]
    else:
        cand["effective_quality"] = None
    cand["reasons"] = reasons
    return cand


def _accept_probability(cand, threshold, min_samples):
    """P(confidence >= threshold), shrunk toward 0.5 on thin evidence."""
    if cand["confidence_samples"] is not None:
        hits = sum(1 for v in cand["confidence_samples"] if v >= threshold)
        raw = hits / len(cand["confidence_samples"])
    elif cand["confidence_sd"] == 0:
        raw = 1.0 if cand["confidence_mean"] >= threshold else 0.0
    else:
        z = (threshold - cand["confidence_mean"]) / cand["confidence_sd"]
        raw = 0.5 * math.erfc(z / math.sqrt(2.0))
    n = cand["confidence_evidence"]
    if n + min_samples == 0:
        return raw
    return (raw * n + 0.5 * min_samples) / (n + min_samples)


def _expected(stages, threshold, min_samples):
    reach = 1.0
    quality = latency = quota = 0.0
    rows = []
    for i, cand in enumerate(stages):
        last = i == len(stages) - 1
        accept = 1.0 if last else _accept_probability(cand, threshold, min_samples)
        quality += reach * accept * cand["effective_quality"]
        latency += reach * cand["latency_ms"]
        quota += reach * cand["quota_units"]
        rows.append((reach, accept))
        reach *= 1.0 - accept
    return {"quality": quality, "latency_ms": latency, "quota_units": quota,
            "escalation_probability": 1.0 - rows[0][1] if len(stages) > 1 else 0.0,
            "reach": rows}


def _r(value):
    return None if value is None else round(float(value), 6)


def plan_cascade(payload):
    """Return a cascade plan dict for *payload*; raise CascadeError if malformed."""
    if not isinstance(payload, dict):
        raise CascadeError("payload must be an object")
    unknown = set(payload) - _TOP_KEYS
    if unknown:
        raise CascadeError(f"unknown keys: {sorted(unknown)}")
    private = payload.get("private", False)
    if not isinstance(private, bool):
        raise CascadeError("private must be a boolean")
    threshold = _num(payload.get("confidence_threshold", 0.7),
                     "confidence_threshold", 0.0, 1.0)
    min_samples = _int(payload.get("min_quality_samples", 20),
                       "min_quality_samples", 0, 100000)
    max_stages = _int(payload.get("max_stages", 4), "max_stages", 1, 8)
    max_loss = _num(payload.get("max_quality_loss", 0.02), "max_quality_loss", 0.0, 1.0)
    sweep = payload.get("sweep_thresholds", _DEFAULT_SWEEP)
    if not isinstance(sweep, list) or len(sweep) > MAX_SWEEP:
        raise CascadeError(f"sweep_thresholds must be a list of <= {MAX_SWEEP}")
    sweep = sorted({_num(v, "sweep_thresholds[]", 0.0, 1.0) for v in sweep})
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list) or len(raw_candidates) > MAX_CANDIDATES:
        raise CascadeError(f"candidates must be a list of <= {MAX_CANDIDATES}")

    candidates = [_parse_candidate(c, i, private, min_samples)
                  for i, c in enumerate(raw_candidates)]
    ids = [c["id"] for c in candidates]
    if len(set(ids)) != len(ids):
        raise CascadeError("candidate ids must be unique")

    eligible = [c for c in candidates if not c["reasons"]]
    excluded = [{"id": c["id"], "reasons": c["reasons"]}
                for c in candidates if c["reasons"]]
    base = {"private": private, "confidence_threshold": threshold,
            "min_quality_samples": min_samples, "excluded": excluded}
    if not eligible:
        return {**base, "status": "blocked", "stages": [], "direct_strong": None,
                "expected": None, "comparison": None, "sweep": [],
                "not_selected": [], "recommendation": "none",
                "warnings": ["no eligible proven-free candidate"
                             + (" (private: local only)" if private else "")]}

    # Cheap/small first; keep only stages that actually get stronger, so the
    # chain ends at the strongest eligible candidate (the direct baseline).
    ordered = sorted(eligible, key=lambda c: (
        c["quota_units"], c["latency_ms"],
        c["size_b"] if c["size_b"] is not None else math.inf,
        -c["effective_quality"], c["id"]))
    chain, best_q = [], -1.0
    for cand in ordered:
        if cand["effective_quality"] > best_q + 1e-9:
            chain.append(cand)
            best_q = cand["effective_quality"]
    direct = max(eligible, key=lambda c: (c["effective_quality"],
                                          -c["quota_units"], -c["latency_ms"]))
    # Direct-strong must be the terminal stage; with equal top quality the
    # cheapest such candidate is already in the chain, so only append when
    # the strongest was somehow skipped (defensive; keeps invariant obvious).
    if direct not in chain:
        chain.append(direct)
    if max_stages == 1:
        chain = [direct]
    while len(chain) > max_stages:
        # Drop the intermediate stage with the smallest quality gain.
        gains = [(chain[i]["effective_quality"] - chain[i - 1]["effective_quality"], i)
                 for i in range(1, len(chain) - 1)]
        del chain[min(gains)[1]]
    not_selected = [{"id": c["id"], "reasons": ["dominated_or_stage_cap"]}
                    for c in eligible if c not in chain]

    exp = _expected(chain, threshold, min_samples)
    stages = []
    warnings = []
    for cand, (reach, accept) in zip(chain, exp["reach"]):
        stages.append({
            "id": cand["id"], "provider": cand["provider"], "model": cand["model"],
            "local": cand["local"], "cost_class": cand["cost_class"],
            "quality": _r(cand["quality"]),
            "effective_quality": _r(cand["effective_quality"]),
            "quality_samples": cand["quality_samples"],
            "thin_quality_data": cand["thin_quality_data"],
            "thin_confidence_data": cand["thin_confidence_data"],
            "confidence_estimated": cand["confidence_estimated"],
            "latency_ms": _r(cand["latency_ms"]),
            "quota_units": _r(cand["quota_units"]),
            "quota_remaining": _r(cand["quota_remaining"]),
            "size_b": _r(cand["size_b"]),
            "reach_probability": _r(reach),
            "accept_probability": _r(accept),
        })
        if cand["thin_quality_data"] or cand["thin_confidence_data"]:
            warnings.append(f"thin quality/confidence data for {cand['id']}: "
                            "estimates shrunk toward neutral")
        if cand["confidence_estimated"]:
            warnings.append(f"confidence estimated from quality for {cand['id']}")
        if (cand["quota_remaining"] is not None
                and reach * cand["quota_units"] > cand["quota_remaining"]):
            warnings.append(f"expected quota use may exhaust {cand['id']}")

    comparison = {
        "quality_delta": _r(exp["quality"] - direct["effective_quality"]),
        "latency_saved_ms": _r(direct["latency_ms"] - exp["latency_ms"]),
        "quota_saved": _r(direct["quota_units"] - exp["quota_units"]),
        "quota_ratio": _r(exp["quota_units"] / direct["quota_units"])
                       if direct["quota_units"] > 0 else None,
        "latency_ratio": _r(exp["latency_ms"] / direct["latency_ms"])
                         if direct["latency_ms"] > 0 else None,
    }
    if len(chain) == 1:
        recommendation = "single_stage"
    elif (direct["effective_quality"] - exp["quality"] <= max_loss
          and (comparison["quota_saved"] > 0 or comparison["latency_saved_ms"] > 0)):
        recommendation = "use_cascade"
    else:
        recommendation = "direct_strong"

    sweep_rows = []
    for t in sweep:
        e = _expected(chain, t, min_samples)
        sweep_rows.append({
            "threshold": _r(t), "quality": _r(e["quality"]),
            "latency_ms": _r(e["latency_ms"]), "quota_units": _r(e["quota_units"]),
            "escalation_probability": _r(e["escalation_probability"]),
            "quota_saved_vs_direct": _r(direct["quota_units"] - e["quota_units"]),
            "quality_delta_vs_direct": _r(e["quality"] - direct["effective_quality"]),
        })

    return {**base, "status": "ok", "stages": stages,
            "direct_strong": {"id": direct["id"], "local": direct["local"],
                              "effective_quality": _r(direct["effective_quality"]),
                              "latency_ms": _r(direct["latency_ms"]),
                              "quota_units": _r(direct["quota_units"])},
            "expected": {"quality": _r(exp["quality"]),
                         "latency_ms": _r(exp["latency_ms"]),
                         "quota_units": _r(exp["quota_units"]),
                         "escalation_probability": _r(exp["escalation_probability"])},
            "comparison": comparison, "sweep": sweep_rows,
            "not_selected": not_selected, "recommendation": recommendation,
            "warnings": warnings}


def _reject_constant(value):
    raise CascadeError(f"non-finite constant {value} is not allowed")


def _parse_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise CascadeError("non-finite number is not allowed")
    return value


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise CascadeError(f"duplicate key {key!r}")
        out[key] = value
    return out


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ["--json"]):
        print("usage: python -m megacook.cascade_routing_flow [--json] < input.json",
              file=sys.stderr)
        return 2
    try:
        raw = sys.stdin.buffer.read(MAX_STDIN_BYTES + 1)
        if len(raw) > MAX_STDIN_BYTES:
            raise CascadeError(f"input exceeds {MAX_STDIN_BYTES} bytes")
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                             parse_constant=_reject_constant,
                             parse_float=_parse_float)
        plan = plan_cascade(payload)
    except (CascadeError, ValueError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args == ["--json"]:
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(f"status: {plan['status']}  recommendation: {plan['recommendation']}")
        for i, stage in enumerate(plan["stages"], 1):
            print(f"  stage {i}: {stage['id']} quality={stage['effective_quality']} "
                  f"reach={stage['reach_probability']} accept={stage['accept_probability']} "
                  f"latency_ms={stage['latency_ms']} quota={stage['quota_units']}"
                  + (" [thin data]" if stage["thin_quality_data"] else ""))
        if plan["expected"]:
            e, c = plan["expected"], plan["comparison"]
            print(f"  expected quality={e['quality']} latency_ms={e['latency_ms']} "
                  f"quota={e['quota_units']} (direct {plan['direct_strong']['id']}: "
                  f"quota_saved={c['quota_saved']} latency_saved_ms={c['latency_saved_ms']} "
                  f"quality_delta={c['quality_delta']})")
        for warning in plan["warnings"]:
            print(f"  warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
