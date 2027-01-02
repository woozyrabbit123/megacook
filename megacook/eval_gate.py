"""Offline model-promotion gate: promote / hold / blocked, sends nothing.

Composes three existing pieces into the decision none of them makes alone:

- ``evalset.grade_results`` grades candidate and baseline result rows
  against the same fixed set (strict: duplicate/unknown rows are invalid
  evidence, not silently tolerated);
- ``config.check_free`` is the £0 wall: a paid, unmarked or unknown
  candidate (or baseline) is *blocked*, however well it scored;
- ``quality.QualityStore`` (optional) adds measured history: thin,
  low or catastrophic evidence *holds* promotion.

Distinct from the queued eval-score flow, which ranks/scores models:
this module makes one promotion decision for one candidate vs one
baseline under explicit thresholds. It calls no model, opens no socket
and writes nothing; a quality store is only read.

Output never carries prompts, oracles, outputs or grader reasons:
regressions/improvements are case ids only, reasons are codes plus
numbers. Decisions: ``blocked`` = hard policy/evidence failure,
``hold`` = remediable shortfall, ``promote`` = every gate passed.

CLI (exit 0 promote, 10 hold, 20 blocked)::

    python3 -m megacook.eval_gate --set eval/sets/nightly-v1.jsonl \
        --candidate-results cand.jsonl --baseline-results base.jsonl \
        --candidate-provider openrouter \
        --candidate-model-id example/model:free --candidate-free \
        --baseline-provider openrouter \
        --baseline-model-id example/old:free --baseline-free \
        [--quality-store ~/.local/state/megacook/quality.json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

from .config import ConfigError, check_free
from .evalset import EvalSetError, grade_results, load_results, load_set
from .quality import CATASTROPHIC_MIN, QualityStore, normalize_category

_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./:-]{0,199}$")


class EvalGateError(ValueError):
    """Raised for invalid gate configuration (thresholds, options)."""


def _label(provider, model):
    """``provider/id`` for display, or None if either is not identifier-shaped.

    A malformed id (whitespace, control chars, unbounded) is never echoed
    back into a report that may be pasted into a PR or log.
    """
    mid = model.get("id") if isinstance(model, dict) else None
    if (isinstance(provider, str) and _PROVIDER_RE.match(provider)
            and isinstance(mid, str) and _MODEL_ID_RE.match(mid)):
        return f"{provider}/{mid}"
    return None


def _is_free(provider, model, extra) -> bool:
    if not isinstance(provider, str) or not isinstance(model, dict):
        return False
    try:
        check_free(provider, model, extra)
    except (ConfigError, TypeError, AttributeError):
        return False
    return True


def _threshold(name, value, lo, hi):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not lo <= value <= hi):
        raise EvalGateError(f"{name} must be a finite number in [{lo}, {hi}]")
    return float(value)


def _summary(graded):
    return {"total": graded["total"], "passed": graded["passed"],
            "pass_rate": graded["pass_rate"]}


def evaluate_promotion(tasks, candidate_rows, baseline_rows, *,
                       candidate_provider, candidate_model,
                       baseline_provider, baseline_model,
                       quality_store=None, quality_category=None,
                       extra_providers=(), min_pass_rate=0.8,
                       min_delta=0.0, max_regressions=0, min_quality=0.5):
    """Decide whether ``candidate`` may replace ``baseline``.

    ``*_model`` are config-style dicts (``{"id": ..., "free": True}``);
    anything ``check_free`` refuses is blocked. Thresholds: candidate
    pass rate >= ``min_pass_rate``, candidate-minus-baseline pass rate
    >= ``min_delta`` (negative allows a bounded drop), at most
    ``max_regressions`` cases the baseline passed and candidate failed,
    and — when ``quality_store`` is given — sufficient, non-catastrophic
    history at >= ``min_quality`` for each eval category present (or
    the single ``quality_category`` override).
    """
    min_pass_rate = _threshold("min_pass_rate", min_pass_rate, 0.0, 1.0)
    min_delta = _threshold("min_delta", min_delta, -1.0, 1.0)
    min_quality = _threshold("min_quality", min_quality, 0.0, 1.0)
    if (isinstance(max_regressions, bool)
            or not isinstance(max_regressions, int) or max_regressions < 0):
        raise EvalGateError("max_regressions must be a non-negative integer")
    if isinstance(extra_providers, (str, bytes)):
        raise EvalGateError("extra_providers must be an iterable of strings")
    try:
        extra = tuple(extra_providers)
    except TypeError:
        raise EvalGateError(
            "extra_providers must be an iterable of strings") from None
    if not all(isinstance(p, str) for p in extra):
        raise EvalGateError("extra_providers must be an iterable of strings")
    if quality_category is not None:
        quality_category = normalize_category(quality_category)
        if not quality_category:
            raise EvalGateError("quality_category is not a valid category")
    if quality_store is not None and not callable(
            getattr(quality_store, "summary", None)):
        raise EvalGateError("quality_store must provide summary()")

    cand_label = _label(candidate_provider, candidate_model)
    base_label = _label(baseline_provider, baseline_model)
    out = {
        "decision": "blocked",
        "candidate_model": cand_label,
        "baseline_model": base_label,
        "candidate": None, "baseline": None, "delta_pass_rate": None,
        "by_category": {}, "regressions": [], "improvements": [],
        "quality": [], "reasons": [],
        "thresholds": {"min_pass_rate": min_pass_rate,
                       "min_delta": min_delta,
                       "max_regressions": max_regressions,
                       "min_quality": min_quality},
    }
    blocked, hold = [], []

    if not _is_free(candidate_provider, candidate_model, extra):
        blocked.append({"code": "candidate_not_free"})
    if not _is_free(baseline_provider, baseline_model, extra):
        blocked.append({"code": "baseline_not_free"})

    graded = {}
    for side, rows in (("candidate", candidate_rows),
                       ("baseline", baseline_rows)):
        try:
            graded[side] = grade_results(tasks, rows)
        except Exception:  # fail closed; detail may echo candidate text
            graded[side] = None
    if graded["candidate"] is None and graded["baseline"] is None:
        # Both sides failing usually means the set itself is invalid;
        # either way there is no usable evidence.
        try:
            grade_results(tasks, [])
        except Exception:
            blocked.append({"code": "invalid_eval_set"})
        else:  # pragma: no cover - both row sets invalid, set fine
            blocked.append({"code": "invalid_candidate_results"})
            blocked.append({"code": "invalid_baseline_results"})
    elif graded["candidate"] is None:
        blocked.append({"code": "invalid_candidate_results"})
    elif graded["baseline"] is None:
        blocked.append({"code": "invalid_baseline_results"})

    if graded["candidate"] is not None and graded["baseline"] is not None:
        cand, base = graded["candidate"], graded["baseline"]
        out["candidate"], out["baseline"] = _summary(cand), _summary(base)
        delta = round(cand["pass_rate"] - base["pass_rate"], 6)
        out["delta_pass_rate"] = delta
        cand_failed = {f["id"] for f in cand["failures"]}
        base_failed = {f["id"] for f in base["failures"]}
        out["regressions"] = sorted(cand_failed - base_failed)
        out["improvements"] = sorted(base_failed - cand_failed)
        for cat in sorted(cand["by_category"]):
            c, b = cand["by_category"][cat], base["by_category"][cat]
            out["by_category"][cat] = {
                "candidate_pass_rate": c["pass_rate"],
                "baseline_pass_rate": b["pass_rate"],
                "delta_pass_rate": round(c["pass_rate"] - b["pass_rate"], 6),
            }
        if cand_label is not None and cand_label == base_label:
            hold.append({"code": "same_model"})
        if cand["pass_rate"] < min_pass_rate:
            hold.append({"code": "pass_rate_below_min",
                         "candidate_pass_rate": cand["pass_rate"],
                         "min_pass_rate": min_pass_rate})
        if delta < min_delta:
            hold.append({"code": "delta_below_min", "delta_pass_rate": delta,
                         "min_delta": min_delta})
        if len(out["regressions"]) > max_regressions:
            hold.append({"code": "regressions_exceeded",
                         "regressions": len(out["regressions"]),
                         "max_regressions": max_regressions})

    if quality_store is not None and cand_label is not None:
        cats = ([quality_category] if quality_category else
                sorted(out["by_category"]))
        for cat in cats:
            try:
                info = quality_store.summary(cand_label, cat)
                row = {
                    "category": cat,
                    "quality": round(float(info["quality"]), 6),
                    "samples": int(info["samples"]),
                    "effective_samples": round(
                        float(info["effective_samples"]), 4),
                    "sufficient": bool(info["sufficient"]),
                    "catastrophic": int(info["catastrophic"]),
                }
                if not math.isfinite(row["quality"]):
                    raise ValueError("non-finite quality")
            except Exception:  # store text/paths must not leak; hold closed
                hold.append({"code": "quality_unavailable", "category": cat})
                continue
            out["quality"].append(row)
            if not row["sufficient"]:
                hold.append({"code": "quality_insufficient", "category": cat,
                             "effective_samples": row["effective_samples"]})
            elif row["quality"] < min_quality:
                hold.append({"code": "quality_below_min", "category": cat,
                             "quality": row["quality"],
                             "min_quality": min_quality})
            if row["catastrophic"] >= CATASTROPHIC_MIN:
                hold.append({"code": "quality_catastrophic", "category": cat,
                             "catastrophic": row["catastrophic"]})

    if blocked:
        out["decision"], out["reasons"] = "blocked", blocked + hold
    elif hold:
        out["decision"], out["reasons"] = "hold", hold
    else:
        out["decision"] = "promote"
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="eval_gate",
                                description=__doc__.splitlines()[0])
    p.add_argument("--set", required=True, dest="eval_set")
    p.add_argument("--candidate-results", required=True)
    p.add_argument("--baseline-results", required=True)
    p.add_argument("--candidate-provider", required=True)
    p.add_argument("--candidate-model-id", required=True)
    p.add_argument("--candidate-free", action="store_true",
                   help="assert candidate is explicitly free = true")
    p.add_argument("--baseline-provider", required=True)
    p.add_argument("--baseline-model-id", required=True)
    p.add_argument("--baseline-free", action="store_true",
                   help="assert baseline is explicitly free = true")
    p.add_argument("--extra-provider", action="append", default=[])
    p.add_argument("--quality-store")
    p.add_argument("--quality-category")
    p.add_argument("--min-pass-rate", type=float, default=0.8)
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--max-regressions", type=int, default=0)
    p.add_argument("--min-quality", type=float, default=0.5)
    args = p.parse_args(argv)
    try:
        tasks = load_set(args.eval_set)
        cand_rows = load_results(args.candidate_results)
        base_rows = load_results(args.baseline_results)
    except EvalSetError:
        print(json.dumps({"decision": "blocked",
                          "reasons": [{"code": "invalid_input"}]},
                         indent=2, sort_keys=True))
        return 20
    try:
        out = evaluate_promotion(
            tasks, cand_rows, base_rows,
            candidate_provider=args.candidate_provider,
            candidate_model={"id": args.candidate_model_id,
                             "free": True if args.candidate_free else False},
            baseline_provider=args.baseline_provider,
            baseline_model={"id": args.baseline_model_id,
                            "free": True if args.baseline_free else False},
            quality_store=(QualityStore(args.quality_store)
                           if args.quality_store else None),
            quality_category=args.quality_category,
            extra_providers=tuple(args.extra_provider),
            min_pass_rate=args.min_pass_rate, min_delta=args.min_delta,
            max_regressions=args.max_regressions,
            min_quality=args.min_quality)
    except EvalGateError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 20
    print(json.dumps(out, indent=2, sort_keys=True))
    return {"promote": 0, "hold": 10, "blocked": 20}[out["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
