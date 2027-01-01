"""Input distribution drift detection over counts only (offline, pure).

Why: quality scores (``quality``) and the golden eval set (``evalset``) are
only meaningful for the input mix they were measured on.  If live traffic
shifts -- longer prompts, a new language, more private-trust requests, a
different topic mix -- yesterday's ranking silently stops describing today's
work.  Nothing in megacook compared the reference mix against the current
one.

This module is a *planner only*: it takes per-feature histograms / categorical
counts (length buckets, language, topic/task class, trust class from
``privacy.classify_trust``, ...) for a reference window and a current window,
and returns a JSON-serialisable drift report with recommended actions.  It
never sees raw prompt/response text (unknown keys such as ``prompt``/``text``
are refused), never calls a provider, touches the network or disk, routes
anything, or spends anything: ``auto_actions`` is always empty and every
recommendation (re-eval, golden-set refresh, route conservative) is for a
human/existing gate to enact.  Executing a re-eval still goes through the
existing quality runner, kill switch and £0 spend wall.

Metrics per feature, over the *same* bin set in both windows:

* PSI (population stability index), sum ``(cur-ref) * ln(cur/ref)`` over bin
  shares.  Conventional bands: < 0.1 stable, < 0.25 watch, else drift.
  Shares are floored at ``SHARE_FLOOR`` for the logarithm only, so an
  explicit zero bin stays finite and severe instead of crashing.
* Jensen-Shannon divergence (base 2, in [0, 1]) and its square root, the JS
  distance.  No flooring needed: ``0 * log 0`` terms contribute 0.
* Total variation distance and the largest single-bin share move.

Fail-closed rules:

* Feature sets and bin sets must match *exactly* between windows.  A missing
  or unknown bin/feature raises :class:`InputDriftError` -- it is never
  silently zero-filled, because "bin absent from the export" and "bin truly
  zero" are different facts.  A genuinely empty bin must be sent as an
  explicit ``0``.
* Thin samples are ``inconclusive``, never ``stable``: a feature needs
  ``max(min_sample, 5 * bins)`` observations in *both* windows (so sparse
  histograms cannot look conclusive), and the overall verdict is
  ``inconclusive`` unless a conclusive feature already proves drift/watch.
* Strict validation: unknown keys, duplicate features, non-integer or
  boolean counts, NaN/Infinity, declared totals that disagree with the
  counts, and kind mismatches between windows all raise.  Nothing is coerced
  from strings.  Inputs are never mutated; output ordering is deterministic
  (features by name, bins by descending share move then name).
"""
from __future__ import annotations

import math
import re

MAX_FEATURES = 64
MAX_BINS = 256
MAX_COUNT = 10 ** 12
MAX_SAMPLES = 100000
MAX_WEIGHT = 1e6
MAX_MIN_SAMPLE = 10 ** 9
SHARE_FLOOR = 1e-6
SPARSE_BIN_FACTOR = 5

FEATURE_KINDS = ("categorical", "histogram")
VERDICTS = ("stable", "watch", "drift", "inconclusive")
# Recommendation vocabulary, in the order actions are reported.  None of
# these is ever executed by this module (auto_actions stays empty, £0).
ACTION_ORDER = ("re_eval", "golden_set_refresh", "route_conservative",
                "collect_more_samples", "continue_monitoring")

_FEATURE_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_BIN_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
_WINDOW_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")

_FEATURE_KEYS = frozenset({"name", "counts", "kind", "weight", "total"})
_WINDOW_KEYS = frozenset({"features", "window"})


class InputDriftError(ValueError):
    """Input the planner refuses; drift checks fail closed, never guess."""


def _fail(message):
    raise InputDriftError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _name(value, field):
    if not isinstance(value, str) or not _FEATURE_RE.match(value):
        _fail(f"{field} must match {_FEATURE_RE.pattern}")
    return value


def _bin_label(value, field):
    if not isinstance(value, str) or not _BIN_RE.match(value):
        _fail(f"{field} must match {_BIN_RE.pattern}")
    return value


def _count(value, field):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= MAX_COUNT:
        _fail(f"{field} must be an integer in [0, {MAX_COUNT}]")
    return value


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    value = float(value)
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min
                           else value < minimum):
        _fail(f"{field} is out of range")
    return value


def _parse_feature(row, what):
    _check_keys(row, _FEATURE_KEYS, what)
    name = _name(row.get("name"), f"{what} name")
    kind = row.get("kind", "categorical")
    if kind not in FEATURE_KINDS:
        _fail(f"feature {name}: unknown kind {kind!r}")
    counts = row.get("counts")
    if not isinstance(counts, dict) or not 2 <= len(counts) <= MAX_BINS:
        # One bin can never drift; it hides the missing bins, so refuse it.
        _fail(f"feature {name}: counts must be a dict of 2..{MAX_BINS} bins")
    parsed = {}
    for label, value in counts.items():
        parsed[_bin_label(label, f"feature {name} bin")] = _count(
            value, f"feature {name} bin {label!r} count")
    total = sum(parsed.values())
    if total == 0:
        _fail(f"feature {name}: counts sum to zero (no observations)")
    if "total" in row:
        declared = _count(row["total"], f"feature {name} total")
        if declared != total:
            _fail(f"feature {name}: declared total {declared} != "
                  f"sum of counts {total} (truncated export?)")
    return {
        "name": name,
        "kind": kind,
        "counts": parsed,
        "total": total,
        "weight": _number(row.get("weight", 1.0), f"feature {name} weight",
                          minimum=0.0, maximum=MAX_WEIGHT,
                          exclusive_min=True),
    }


def _parse_window(value, what):
    """Accept a feature list or ``{"window": label, "features": [...]}``."""
    label = None
    if isinstance(value, dict):
        _check_keys(value, _WINDOW_KEYS, what)
        if "window" in value:
            label = value["window"]
            if not isinstance(label, str) or not _WINDOW_RE.match(label):
                _fail(f"{what} window must match {_WINDOW_RE.pattern}")
        rows = value.get("features")
    else:
        rows = value
    if not isinstance(rows, (list, tuple)) \
            or not 1 <= len(rows) <= MAX_FEATURES:
        _fail(f"{what} must list 1..{MAX_FEATURES} features")
    features = {}
    for row in rows:
        feature = _parse_feature(row, f"{what} feature")
        if feature["name"] in features:
            _fail(f"{what}: duplicate feature {feature['name']!r}")
        features[feature["name"]] = feature
    return label, features


def _feature_report(ref, cur, *, min_sample, psi_watch, psi_drift,
                    js_watch, js_drift):
    name = ref["name"]
    bins = []
    psi = js = tvd = 0.0
    for label in sorted(ref["counts"]):
        ref_share = ref["counts"][label] / ref["total"]
        cur_share = cur["counts"][label] / cur["total"]
        # Floor only inside the PSI logarithm; reported shares stay exact.
        psi_term = (cur_share - ref_share) * math.log(
            max(cur_share, SHARE_FLOOR) / max(ref_share, SHARE_FLOOR))
        mid = 0.5 * (ref_share + cur_share)
        js_term = 0.0
        for share in (ref_share, cur_share):
            if share > 0.0:
                js_term += 0.5 * share * math.log2(share / mid)
        psi += psi_term
        js += js_term
        tvd += 0.5 * abs(cur_share - ref_share)
        bins.append({
            "bin": label,
            "reference_count": ref["counts"][label],
            "current_count": cur["counts"][label],
            "reference_share": ref_share,
            "current_share": cur_share,
            "delta_share": cur_share - ref_share,
            "psi_contribution": psi_term,
            "js_contribution": js_term,
        })
    # PSI/JS are non-negative in exact arithmetic; clamp float dust.
    psi, js = max(psi, 0.0), min(max(js, 0.0), 1.0)
    bins.sort(key=lambda b: (-abs(b["delta_share"]), b["bin"]))

    required = max(min_sample, SPARSE_BIN_FACTOR * len(bins))
    smallest = min(ref["total"], cur["total"])
    if smallest < required:
        verdict, confidence = "inconclusive", "low"
    else:
        if psi >= psi_drift or js >= js_drift:
            verdict = "drift"
        elif psi >= psi_watch or js >= js_watch:
            verdict = "watch"
        else:
            verdict = "stable"
        if smallest >= max(1000, 20 * len(bins)):
            confidence = "high"
        elif smallest >= 100:
            confidence = "medium"
        else:  # conclusive only because caller lowered min_sample
            confidence = "low"

    actions = {
        "stable": ["continue_monitoring"],
        "watch": ["re_eval", "collect_more_samples"],
        "drift": ["re_eval", "golden_set_refresh", "route_conservative"],
        "inconclusive": ["collect_more_samples"],
    }[verdict]
    return {
        "name": name,
        "kind": ref["kind"],
        "weight": ref["weight"],
        "reference_total": ref["total"],
        "current_total": cur["total"],
        "required_min_sample": required,
        "confidence": confidence,
        "verdict": verdict,
        "psi": psi,
        "js_divergence": js,
        "js_distance": math.sqrt(js),
        "total_variation": tvd,
        "max_abs_delta_share": max(abs(b["delta_share"]) for b in bins),
        "bins": bins,
        "actions": actions,
    }


def plan_input_drift(reference, current, *, min_sample=100,
                     psi_watch=0.1, psi_drift=0.25,
                     js_watch=0.05, js_drift=0.1):
    """Compare reference vs current input mix.  Pure; inputs not mutated.

    ``reference``/``current`` are feature lists (or ``{"window", "features"}``
    dicts) of ``{"name", "counts": {bin: int}, "kind"?, "weight"?,
    "total"?}`` rows -- counts only, never raw text.  Returns the report
    described in the module docstring.  Recommendations are advisory:
    ``auto_actions`` is empty and ``estimated_cost_gbp`` is 0.0.
    """
    if isinstance(min_sample, bool) or not isinstance(min_sample, int) \
            or not 1 <= min_sample <= MAX_MIN_SAMPLE:
        _fail(f"min_sample must be an integer in [1, {MAX_MIN_SAMPLE}]")
    psi_watch = _number(psi_watch, "psi_watch", minimum=0.0,
                        maximum=1e6, exclusive_min=True)
    psi_drift = _number(psi_drift, "psi_drift", minimum=0.0, maximum=1e6)
    js_watch = _number(js_watch, "js_watch", minimum=0.0,
                       maximum=1.0, exclusive_min=True)
    js_drift = _number(js_drift, "js_drift", minimum=0.0, maximum=1.0)
    if not psi_watch < psi_drift:
        _fail("psi_watch must be < psi_drift")
    if not js_watch < js_drift:
        _fail("js_watch must be < js_drift")

    ref_label, ref_features = _parse_window(reference, "reference")
    cur_label, cur_features = _parse_window(current, "current")
    if set(ref_features) != set(cur_features):
        _fail("feature sets differ: missing in current "
              f"{sorted(set(ref_features) - set(cur_features))}, "
              "unknown in current "
              f"{sorted(set(cur_features) - set(ref_features))} "
              "(fail closed; align the exports, do not zero-fill)")

    reports = []
    for name in sorted(ref_features):
        ref, cur = ref_features[name], cur_features[name]
        if ref["kind"] != cur["kind"]:
            _fail(f"feature {name}: kind mismatch "
                  f"{ref['kind']!r} vs {cur['kind']!r}")
        if ref["weight"] != cur["weight"]:
            _fail(f"feature {name}: weight mismatch between windows")
        if set(ref["counts"]) != set(cur["counts"]):
            _fail(f"feature {name}: bin sets differ: missing in current "
                  f"{sorted(set(ref['counts']) - set(cur['counts']))}, "
                  "unknown in current "
                  f"{sorted(set(cur['counts']) - set(ref['counts']))} "
                  "(fail closed; send explicit zeros, do not omit bins)")
        reports.append(_feature_report(
            ref, cur, min_sample=min_sample, psi_watch=psi_watch,
            psi_drift=psi_drift, js_watch=js_watch, js_drift=js_drift))

    conclusive = [r for r in reports if r["verdict"] != "inconclusive"]
    inconclusive = [r["name"] for r in reports
                    if r["verdict"] == "inconclusive"]
    if any(r["verdict"] == "drift" for r in conclusive):
        verdict = "drift"
    elif any(r["verdict"] == "watch" for r in conclusive):
        verdict = "watch"
    elif inconclusive:
        # No conclusive problem, but stability is unproven: say so.
        verdict = "inconclusive"
    else:
        verdict = "stable"

    wanted = set()
    for report in reports:
        wanted.update(report["actions"])
    if verdict == "stable":
        wanted = {"continue_monitoring"}
    else:
        wanted.discard("continue_monitoring")
    actions = [a for a in ACTION_ORDER if a in wanted]

    # Weighted headline metrics cover conclusive features only; averaging
    # in an inconclusive feature would dress up a guess as a measurement.
    weight_sum = sum(r["weight"] for r in conclusive)
    return {
        "verdict": verdict,
        "reference_window": ref_label,
        "current_window": cur_label,
        "features": reports,
        "inconclusive_features": inconclusive,
        "weighted_psi": (sum(r["weight"] * r["psi"] for r in conclusive)
                         / weight_sum) if conclusive else None,
        "weighted_js_divergence": (sum(
            r["weight"] * r["js_divergence"] for r in conclusive)
            / weight_sum) if conclusive else None,
        "actions": actions,
        # Advisory only: this planner never routes, re-evals or spends.
        "auto_actions": [],
        "auto_spend": False,
        "estimated_cost_gbp": 0.0,
    }


def categorical_counts(values, allowed_bins, *, name):
    """Count categorical labels (language/topic/trust) into a feature row.

    ``values`` are labels only, never raw text.  A label outside
    ``allowed_bins`` raises instead of being silently bucketed as "other":
    a new language/topic is exactly the drift signal, so the caller must
    name it explicitly.  Allowed-but-unseen bins get an explicit ``0``.
    """
    _name(name, "feature name")
    if not isinstance(allowed_bins, (list, tuple)) \
            or not 2 <= len(allowed_bins) <= MAX_BINS:
        _fail(f"allowed_bins must list 2..{MAX_BINS} bins")
    counts = {}
    for label in allowed_bins:
        label = _bin_label(label, "allowed bin")
        if label in counts:
            _fail(f"duplicate allowed bin {label!r}")
        counts[label] = 0
    if not isinstance(values, (list, tuple)) \
            or not 1 <= len(values) <= MAX_SAMPLES:
        _fail(f"values must list 1..{MAX_SAMPLES} labels")
    for value in values:
        label = _bin_label(value, f"feature {name} value")
        if label not in counts:
            _fail(f"feature {name}: unknown label {label!r} "
                  "(name it in allowed_bins; never bucket silently)")
        counts[label] += 1
    return {"name": name, "kind": "categorical", "counts": counts}


def histogram_lengths(lengths, edges, *, name="length"):
    """Bucket input lengths (e.g. prompt chars) into a histogram row.

    Only lengths are read, never the text itself.  ``edges`` are strictly
    increasing positive cut points; bins are ``lt_<e0>``, ``<e0>_<e1-1>``,
    ..., ``gte_<en>`` with explicit zeros for empty buckets.
    """
    _name(name, "feature name")
    if not isinstance(edges, (list, tuple)) \
            or not 1 <= len(edges) < MAX_BINS:
        _fail(f"edges must list 1..{MAX_BINS - 1} cut points")
    cuts = []
    for edge in edges:
        if isinstance(edge, bool) or not isinstance(edge, int) \
                or not 1 <= edge <= MAX_COUNT:
            _fail("edges must be positive integers")
        if cuts and edge <= cuts[-1]:
            _fail("edges must be strictly increasing")
        cuts.append(edge)
    labels = [f"lt_{cuts[0]}"] + [
        f"{lo}_{hi - 1}" for lo, hi in zip(cuts, cuts[1:])] \
        + [f"gte_{cuts[-1]}"]
    counts = {label: 0 for label in labels}
    if not isinstance(lengths, (list, tuple)) \
            or not 1 <= len(lengths) <= MAX_SAMPLES:
        _fail(f"lengths must list 1..{MAX_SAMPLES} values")
    for value in lengths:
        _count(value, "length")
        for label, cut in zip(labels, cuts):
            if value < cut:
                counts[label] += 1
                break
        else:
            counts[labels[-1]] += 1
    return {"name": name, "kind": "histogram", "counts": counts}
