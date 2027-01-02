"""Offline sample-size planner for quality / eval-set results.

``quality`` records per-model, per-category scores and ``evalset`` grades
fixed cases, but neither answers the planning question: *how many more
eval samples does this bucket need before its success rate is measured
tightly enough to trust, and which bucket is cheapest to finish first?*
A 9/10 bucket and a 900/1000 bucket both read "90%" yet only one of them
is evidence.  This module turns plain count dicts into that plan.

Input is counts only -- ``{"model", "category", "successes", "trials"}``
rows (``passed`` / ``samples`` / ``total`` accepted as aliases, quality
summary metadata tolerated and dropped), or the nested
``{model: {category: {"successes": ..., "trials": ...}}}`` shape.
Prompt/response text fields are refused outright, so nothing textual can
leak into a plan.  Categories are normalised through
``quality.normalize_category`` so aliases (``coding`` -> ``code``) and
eval-set categories (``file_edit``, ``refusal``, ...) line up with the
buckets quality routing already uses.  Duplicate buckets aggregate.

For each bucket the plan reports the Wilson score interval at the chosen
confidence, its width, a trustworthy / not-trustworthy verdict (width at
or under the target *and* at least one trial), and the exact number of
extra samples needed to reach the target width.  "Exact" means the
smallest integer total whose Wilson width meets the target, assuming
future samples succeed at the observed rate (the standard plug-in
sample-size assumption, stated in the output); one sample fewer misses
the target.  Buckets with no trials have no observed rate, so they are
planned at the worst-case rate 0.5.  ``extra_samples_conservative`` is
the larger, sufficient-but-not-necessary count that would meet the
target at *any* success rate.  ``eval_order`` lists untrustworthy
buckets cheapest-first (fewest extra samples, then fewest conservative
samples, then name) so a free-tier eval budget is spent where it
finishes a measurement soonest.  Model/category combinations with zero
coverage -- missing from the input, or named via ``expected_models`` /
``expected_categories`` -- are synthesised as 0/0 buckets and flagged.

Everything is offline arithmetic: no model calls, no network, no spend.
Nothing here admits or reorders a model; it only plans measurements.

Usage:
    python3 -m megacook.quality_sample_plan \
        --row provider/model:free:code:9:10 --target-width 0.2
    python3 -m megacook.quality_sample_plan --input counts.json --json
    python3 -m megacook.quality_sample_plan --input - \
        --expected-category code --expected-category reasoning
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from statistics import NormalDist

from .quality import normalize_category

MAX_TRIALS = 10 ** 15          # counts beyond this are not eval data
MAX_BUCKETS = 10_000
MAX_INPUT_ROWS = 100_000
MAX_INPUT_BYTES = 1024 * 1024   # counts JSON is tiny; cap hostile files
MIN_TARGET_WIDTH = 1e-6         # narrower needs >10^13 samples: refuse
MAX_CONFIDENCE = 0.999999

_ROW_KEYS = {
    "model", "category", "successes", "passed", "trials", "samples",
    "total",
    # quality.summary() metadata: accepted so its dicts can be annotated
    # with counts and passed through, but never echoed into the plan.
    "quality", "effective_samples", "catastrophic", "last_at",
    "sufficient", "source",
}
_COUNT_RE = re.compile(r"^-?\d+$")


class SamplePlanError(ValueError):
    """Raised when counts, target width or confidence are invalid."""


def _check_confidence(confidence):
    if isinstance(confidence, bool) or not isinstance(
            confidence, (int, float)) or not math.isfinite(confidence) \
            or not 0 < confidence <= MAX_CONFIDENCE:
        raise SamplePlanError(
            f"confidence must be a number in (0, {MAX_CONFIDENCE}], "
            f"got {confidence!r}")
    return float(confidence)


def _check_target(target_width):
    if isinstance(target_width, bool) or not isinstance(
            target_width, (int, float)) or not math.isfinite(target_width) \
            or not MIN_TARGET_WIDTH <= target_width <= 1.0:
        raise SamplePlanError(
            f"target_width must be a number in [{MIN_TARGET_WIDTH}, 1], "
            f"got {target_width!r}")
    return float(target_width)


def _check_count(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise SamplePlanError(f"{name} must be an integer count, "
                              f"got {value!r}")
    if value < 0:
        raise SamplePlanError(f"{name} must be >= 0, got {value}")
    if value > MAX_TRIALS:
        raise SamplePlanError(f"{name} must be <= {MAX_TRIALS}, got {value}")
    return value


def _check_pair(successes, trials):
    successes = _check_count(successes, "successes")
    trials = _check_count(trials, "trials")
    if successes > trials:
        raise SamplePlanError(
            f"successes ({successes}) cannot exceed trials ({trials})")
    return successes, trials


def _z(confidence):
    return NormalDist().inv_cdf((1.0 + confidence) / 2.0)


def _width_at_rate(rate, total, z):
    """Wilson width for a success *rate* over ``total`` samples.

    ``rate * total`` need not be an integer: this is the planning curve
    future samples are assumed to follow, so widths are evaluated on it
    directly rather than rounding hypothetical successes.
    """
    if total == 0:
        return 1.0
    denom = 1.0 + z * z / total
    centre = (rate + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(rate * (1.0 - rate) / total
                         + z * z / (4.0 * total * total)) / denom
    return min(1.0, centre + half) - max(0.0, centre - half)


def wilson_interval(successes, trials, confidence=0.95):
    """Wilson score interval ``(low, high)`` for successes/trials.

    Zero trials is no evidence: the full ``(0.0, 1.0)`` interval.
    """
    successes, trials = _check_pair(successes, trials)
    confidence = _check_confidence(confidence)
    if trials == 0:
        return (0.0, 1.0)
    z = _z(confidence)
    rate = successes / trials
    denom = 1.0 + z * z / trials
    centre = (rate + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt(rate * (1.0 - rate) / trials
                         + z * z / (4.0 * trials * trials)) / denom
    low, high = centre - half, centre + half
    # Snap float dust at the bounds: all-fail low is exactly 0, all-
    # success high exactly 1, not 2.8e-17 / 0.9999999999999999.
    if low < 1e-15:
        low = 0.0
    if high > 1.0 - 1e-15:
        high = 1.0
    return (max(0.0, low), min(1.0, high))


def wilson_width(successes, trials, confidence=0.95):
    low, high = wilson_interval(successes, trials, confidence)
    return high - low


def _total_needed(rate, current, target_width, z):
    """Smallest total >= current whose Wilson width at ``rate`` fits.

    Width at a fixed rate decreases monotonically in the total, so
    doubling + binary search lands on the exact minimum: the returned
    total meets the target and (when above ``current``) one fewer
    sample would not.
    """
    if _width_at_rate(rate, current, z) <= target_width:
        return current
    lo = current                     # width(lo) > target
    hi = max(current + 1, 1)
    while _width_at_rate(rate, hi, z) > target_width:
        lo = hi
        hi *= 2
        if hi > MAX_TRIALS:
            raise SamplePlanError(
                "target width is unreachable within "
                f"{MAX_TRIALS} samples")
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _width_at_rate(rate, mid, z) <= target_width:
            hi = mid
        else:
            lo = mid
    return hi


def extra_samples_needed(successes, trials, target_width=0.2,
                         confidence=0.95):
    """Exact extra samples to reach ``target_width`` at the observed rate.

    Zero trials plans at the worst-case rate 0.5.  A target width of 1
    is already met by any bucket, including an empty one, so this
    returns 0 there; ``plan`` still flags such buckets as zero coverage
    and never calls them trustworthy.
    """
    successes, trials = _check_pair(successes, trials)
    target_width = _check_target(target_width)
    confidence = _check_confidence(confidence)
    rate = successes / trials if trials else 0.5
    return _total_needed(rate, trials, target_width, _z(confidence)) - trials


def _check_model(value):
    if not isinstance(value, str) or not value.strip() \
            or len(value.strip()) > 256 \
            or any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in value):
        raise SamplePlanError(f"model must be a non-empty string, "
                              f"got {value!r}")
    return value.strip()


def _check_category(value):
    category = normalize_category(value)
    if not category:
        raise SamplePlanError(f"invalid category {value!r}")
    return category


def _count_field(row, names, where):
    present = [row[name] for name in names if name in row]
    if not present:
        raise SamplePlanError(f"{where}: missing {'/'.join(names)} count")
    if any(value != present[0] for value in present[1:]):
        raise SamplePlanError(
            f"{where}: conflicting {'/'.join(names)} counts {present!r}")
    return present[0]


def _parse_row(row, where):
    if not isinstance(row, dict):
        raise SamplePlanError(f"{where}: each row must be an object of counts")
    extra = set(row) - _ROW_KEYS
    if extra:
        # Prompt/output/unknown fields are refused, not dropped: a plan
        # must never become a carrier for eval text.
        raise SamplePlanError(
            f"{where}: unknown field(s) {sorted(map(str, extra))} "
            "(counts only; no prompt or response text)")
    model = _check_model(row.get("model"))
    category = _check_category(row.get("category"))
    successes = _count_field(row, ("successes", "passed"), where)
    trials = _count_field(row, ("trials", "samples", "total"), where)
    successes, trials = _check_pair(successes, trials)
    return model, category, successes, trials


def _parse_rows(rows):
    """Normalise list / nested / {"rows": [...]} input to count tuples."""
    if isinstance(rows, dict) and set(rows) == {"rows"}:
        rows = rows["rows"]
    parsed = []
    if isinstance(rows, dict):
        for model, by_category in rows.items():
            if not isinstance(by_category, dict):
                raise SamplePlanError(
                    "nested input must be {model: {category: counts}}")
            for category, counts in by_category.items():
                if not isinstance(counts, dict):
                    raise SamplePlanError(
                        f"{model}/{category}: counts must be an object")
                row = dict(counts)
                row.setdefault("model", model)
                row.setdefault("category", category)
                parsed.append(_parse_row(row, f"{model}/{category}"))
    elif isinstance(rows, (list, tuple)):
        if len(rows) > MAX_INPUT_ROWS:
            raise SamplePlanError(f"too many rows (>{MAX_INPUT_ROWS})")
        parsed = [_parse_row(row, f"row {i}")
                  for i, row in enumerate(rows)]
    else:
        raise SamplePlanError(
            "rows must be a list of count objects or a nested "
            "{model: {category: counts}} object")
    return parsed


def _expected(values, check, name):
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        raise SamplePlanError(f"{name} must be a list of strings")
    out = []
    for value in values:
        checked = check(value)
        if checked not in out:
            out.append(checked)
    return out


def plan(rows, *, target_width=0.2, confidence=0.95,
         expected_categories=None, expected_models=None):
    """Build the sample plan for per-model/category success counts.

    Returns a JSON-serialisable dict: ``rows`` (cheapest first),
    ``eval_order`` (untrustworthy buckets only, fewest extra samples
    first), ``zero_coverage`` combinations, ``totals`` and the stated
    ``assumptions``.  Missing model/category combinations across the
    models and categories seen (plus any ``expected_*`` names) are
    synthesised as zero-coverage 0/0 buckets.
    """
    target_width = _check_target(target_width)
    confidence = _check_confidence(confidence)
    z = _z(confidence)
    buckets = {}
    for model, category, successes, trials in _parse_rows(rows):
        old_s, old_t = buckets.get((model, category), (0, 0))
        buckets[(model, category)] = _check_pair(old_s + successes,
                                                  old_t + trials)
    models = _expected(expected_models, _check_model, "expected_models")
    categories = _expected(expected_categories, _check_category,
                           "expected_categories")
    for model, category in buckets:
        if model not in models:
            models.append(model)
        if category not in categories:
            categories.append(category)
    if len(models) * len(categories) > MAX_BUCKETS:
        raise SamplePlanError(
            f"too many model/category buckets (>{MAX_BUCKETS})")
    for model in models:
        for category in categories:
            buckets.setdefault((model, category), (0, 0))

    # Total that meets the target even at the widest (50%) rate; the
    # conservative extra for a bucket is whatever of that it lacks.
    conservative_total = _total_needed(0.5, 0, target_width, z)

    out_rows = []
    for (model, category), (successes, trials) in buckets.items():
        low, high = wilson_interval(successes, trials, confidence)
        width = high - low
        rate = successes / trials if trials else None
        assumed = rate if rate is not None else 0.5
        extra = _total_needed(assumed, trials, target_width, z) - trials
        trustworthy = trials > 0 and width <= target_width
        reasons = []
        if trials == 0:
            reasons.append("zero_coverage")
        if width > target_width:
            reasons.append("width_above_target")
        if trustworthy:
            reasons.append("width_within_target")
        out_rows.append({
            "model": model,
            "category": category,
            "successes": successes,
            "trials": trials,
            "rate": rate,
            "wilson_low": low,
            "wilson_high": high,
            "width": width,
            "trustworthy": trustworthy,
            "verdict": "trustworthy" if trustworthy else "not_trustworthy",
            "reasons": reasons,
            "zero_coverage": trials == 0,
            "assumed_rate": assumed,
            "extra_samples": extra,
            "extra_samples_conservative":
                max(0, conservative_total - trials),
            "total_samples_needed": trials + extra,
        })
    out_rows.sort(key=lambda r: (r["extra_samples"],
                                 r["extra_samples_conservative"],
                                 r["model"], r["category"]))
    eval_order = [r for r in out_rows if not r["trustworthy"]]
    zero_coverage = [{"model": r["model"], "category": r["category"]}
                     for r in out_rows if r["zero_coverage"]]
    # Expected names with no counterpart to pair against still flag.
    if not models:
        zero_coverage += [{"model": None, "category": c}
                          for c in categories]
    if not categories:
        zero_coverage += [{"model": m, "category": None} for m in models]
    zero_coverage.sort(key=lambda zc: (zc["model"] or "",
                                       zc["category"] or ""))
    return {
        "target_width": target_width,
        "confidence": confidence,
        "z": z,
        "rows": out_rows,
        "eval_order": eval_order,
        "zero_coverage": zero_coverage,
        "totals": {
            "buckets": len(out_rows),
            "trustworthy": sum(r["trustworthy"] for r in out_rows),
            "not_trustworthy": len(eval_order),
            "zero_coverage": len(zero_coverage),
            "extra_samples": sum(r["extra_samples"] for r in eval_order),
            "extra_samples_conservative": sum(
                r["extra_samples_conservative"] for r in eval_order),
        },
        "assumptions": [
            "extra_samples assumes future samples succeed at the "
            "observed rate (0.5 when there are no trials yet) and is "
            "the exact smallest count whose Wilson width meets the "
            "target under that assumption",
            "extra_samples_conservative is sufficient to meet the "
            "target at any success rate, not necessarily minimal",
            "a bucket is trustworthy only with at least one trial and "
            "a Wilson width at or under the target",
        ],
    }


def _load_input(path):
    if path == "-":
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1) \
            if hasattr(sys.stdin, "buffer") else \
            sys.stdin.read(MAX_INPUT_BYTES + 1).encode()
    else:
        with Path(path).open("rb") as fh:
            raw = fh.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise SamplePlanError(f"input exceeds {MAX_INPUT_BYTES} bytes")

    def reject_constant(name):
        raise SamplePlanError(f"invalid JSON constant {name}")

    try:
        return json.loads(raw.decode("utf-8"),
                          parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SamplePlanError(f"invalid JSON input: {exc}") from exc


def _parse_cli_row(text):
    # model may contain ':' (provider/model:free); counts/category may not.
    parts = text.rsplit(":", 3)
    if len(parts) != 4 or not _COUNT_RE.match(parts[2]) \
            or not _COUNT_RE.match(parts[3]):
        raise SamplePlanError(
            f"--row must be model:category:successes:trials, got {text!r}")
    return {"model": parts[0], "category": parts[1],
            "successes": int(parts[2]), "trials": int(parts[3])}


def _split_names(values):
    names = []
    for value in values or []:
        names.extend(part.strip() for part in value.split(",")
                     if part.strip())
    return names


def _render(result):
    lines = [f"target width {result['target_width']} "
             f"at confidence {result['confidence']}"]
    for r in result["rows"]:
        rate = "n/a" if r["rate"] is None else f"{r['rate']:.3f}"
        lines.append(
            f"{r['model']} [{r['category']}] "
            f"{r['successes']}/{r['trials']} rate={rate} "
            f"wilson=[{r['wilson_low']:.3f}, {r['wilson_high']:.3f}] "
            f"width={r['width']:.3f} {r['verdict']} "
            f"extra={r['extra_samples']} "
            f"(conservative {r['extra_samples_conservative']})"
            + (" ZERO-COVERAGE" if r["zero_coverage"] else ""))
    lines.append("eval order (cheapest first):")
    if result["eval_order"]:
        for i, r in enumerate(result["eval_order"], 1):
            lines.append(f"  {i}. {r['model']} [{r['category']}] "
                         f"+{r['extra_samples']} samples")
    else:
        lines.append("  (nothing to measure: every bucket is trustworthy)")
    if result["zero_coverage"]:
        lines.append("zero coverage: " + ", ".join(
            f"{zc['model'] or '?'} [{zc['category'] or '?'}]"
            for zc in result["zero_coverage"]))
    totals = result["totals"]
    lines.append(f"totals: {totals['trustworthy']}/{totals['buckets']} "
                 f"trustworthy, {totals['extra_samples']} extra samples "
                 f"needed ({totals['extra_samples_conservative']} "
                 "conservative)")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.quality_sample_plan",
        description="Offline Wilson sample-size planner for per-model, "
                    "per-category eval counts (counts only, no prompts).")
    parser.add_argument("--row", action="append", default=[],
                        metavar="MODEL:CATEGORY:SUCCESSES:TRIALS",
                        help="one count bucket; repeatable")
    parser.add_argument("--input", metavar="PATH",
                        help="JSON counts file (list, {rows: [...]} or "
                             "nested), or - for stdin")
    parser.add_argument("--target-width", type=float, default=0.2)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--expected-category", action="append", default=[],
                        metavar="CATEGORY",
                        help="category that must have coverage; repeatable "
                             "or comma-separated")
    parser.add_argument("--expected-model", action="append", default=[],
                        metavar="MODEL",
                        help="model that must have coverage; repeatable "
                             "or comma-separated")
    parser.add_argument("--json", action="store_true",
                        help="emit the plan as JSON")
    args = parser.parse_args(argv)
    try:
        rows = [_parse_cli_row(text) for text in args.row]
        if args.input:
            loaded = _load_input(args.input)
            if rows:
                # Merge CLI rows with file rows via the nested/list
                # normaliser by planning both shapes as one list when
                # possible; nested input plus --row is refused rather
                # than silently dropping either side.
                if not isinstance(loaded, list):
                    raise SamplePlanError(
                        "--row can only be combined with a JSON list input")
                rows = loaded + rows
            else:
                rows = loaded
        result = plan(
            rows, target_width=args.target_width,
            confidence=args.confidence,
            expected_categories=_split_names(args.expected_category),
            expected_models=_split_names(args.expected_model))
        if not result["rows"]:
            raise SamplePlanError(
                "nothing to plan: pass --row, --input, or expected "
                "models and categories")
    except SamplePlanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(_render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
