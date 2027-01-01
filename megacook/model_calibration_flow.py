"""Confidence-calibration planning from labelled outcomes (offline, pure).

Why: megacook routes by measured quality (``quality``) and grades answers
with deterministic oracles (``evalset``), but nothing checks whether a
model's stated *confidence* means anything.  A model that says "95% sure"
and is right half the time will be auto-accepted by any confidence
threshold, while a well-calibrated model could safely skip escalation.
This module turns labelled outcomes -- predicted confidence plus
correct/incorrect, per ``provider/model`` in the shapes ``quality`` and
``routing`` already use -- into reliability bins, ECE/MCE, Brier score, a
monotonic Platt/temperature recalibration mapping, and per-model
accept/escalate thresholds with the evidence behind them.

Planner only: it reads plain dicts and returns a JSON-serialisable plan.
It never calls a provider, touches network or disk, stores prompt or
response text (such keys are rejected outright), or spends anything.
Advice here can only *withhold* trust; admitting a model still goes
through the existing free allowlist, privacy, kill-switch and spend-wall
gates, which this module does not touch.

Safety rules, all fail-closed:

* Routing advice is given only for *proven-free* providers
  (``free is True`` and ``paid is False``).  Paid or unknown-cost
  providers get descriptive statistics but no threshold and no advice
  (the £0 wall).
* Thin-sample or single-class models are ``inconclusive`` and never
  trusted, however perfect they look: no accept threshold is issued.
* An accept threshold is approved only when the outcomes above it are
  numerous enough and their Wilson lower bound still meets the target
  accuracy -- a point estimate is not evidence.
* Outcomes marked private make the model private-data-bearing; such a
  model is advised only if it is ``local``.  Labelled outcomes may be
  derived from private data, so keep them on this machine (see ``notes``
  in the plan); only ids, model, category and numbers are accepted here.
* Malformed input raises :class:`CalibrationError`: unknown keys,
  duplicate ids, conflicting aliases/flags, booleans where numbers
  belong, NaN/Infinity, and confidence outside [0, 1].  Nothing is
  coerced from strings.
"""
from __future__ import annotations

import math

MAX_OUTCOMES = 50000
MAX_MODELS = 1000
MAX_TEXT = 256
MAX_BINS = 20
MAX_MIN_SAMPLES = 10000

# routing.TASK_CLASSES plus quality's distinct tool_calling class.
CATEGORIES = (
    "code", "long_context", "reasoning", "chat", "drafting",
    "summarising", "extraction", "second_opinion", "review", "routing",
    "approval", "review_gate", "security", "feedback", "rating",
    "tool_calling",
)
TRUSTS = ("public", "private")
_CATEGORY_ALIASES = {  # quality.CATEGORY_ALIASES
    "coding": "code", "structured_extraction": "extraction",
    "summarisation": "summarising", "summarization": "summarising",
    "tool-calling": "tool_calling", "tools": "tool_calling",
}

_EPS = 1e-6          # logit clipping for confidence 0/1
_LOG_EPS = 1e-15     # log-loss clipping
_PLATT_REG = 1.0     # L2 prior toward identity mapping (a=1, b=0)
_MAX_SLOPE = 20.0
_WILSON_Z = 1.959964  # 95%

_OUTCOME_KEYS = frozenset({
    "id", "model", "provider", "category", "confidence",
    "predicted_confidence", "correct", "passed",
    "free", "paid", "local", "private", "trust",
})
_MODEL_KEYS = frozenset({"id", "model", "provider", "free", "paid", "local"})
_FLAG_KEYS = ("free", "paid", "local")


class CalibrationError(ValueError):
    """Input the planner refuses; calibration fails closed, never guesses."""


def _fail(message):
    raise CalibrationError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip():
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _number(value, field, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    value = float(value)
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if not minimum <= value <= maximum:
        _fail(f"{field} is out of range [{minimum}, {maximum}]")
    return value


def _count(value, field, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        _fail(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _round(value):
    rounded = round(float(value), 6)
    return rounded if rounded else 0.0  # never emit -0.0


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _logit(p):
    p = min(1.0 - _EPS, max(_EPS, p))
    return math.log(p / (1.0 - p))


def calibrate_confidence(platt_a, platt_b, confidence):
    """Apply a fitted recalibration mapping to one confidence in [0, 1].

    ``sigmoid(a * logit(p) + b)`` with ``a >= 0``, hence monotonic
    non-decreasing: recalibration can shrink or stretch confidence but
    never reorders it.  ``a == 1, b == 0`` is the identity;
    ``temperature = 1 / a`` in temperature-scaling terms.
    """
    a = _number(platt_a, "platt_a", minimum=0.0, maximum=_MAX_SLOPE)
    b = _number(platt_b, "platt_b", minimum=-_MAX_SLOPE, maximum=_MAX_SLOPE)
    p = _number(confidence, "confidence", minimum=0.0, maximum=1.0)
    return _sigmoid(a * _logit(p) + b)


def _split_model(row, what, *, id_is_model=False):
    """(key, provider, model_id) from provider/model shapes, strictly.

    ``id`` aliases the model only in registry rows; in outcome rows it is
    the outcome id and must not be read as a model name.
    """
    raw = row.get("model", row.get("id") if id_is_model else None)
    model = _text(raw, f"{what} model")
    if id_is_model and "model" in row and "id" in row \
            and row["model"] != row["id"]:
        _fail(f"{what}: conflicting id/model")
    provider = row.get("provider")
    if provider is not None:
        provider = _text(provider, f"{what} provider")
    if "/" in model:
        prefix, _, bare = model.partition("/")
        if not prefix or not bare:
            _fail(f"{what}: malformed model {model!r}")
        if provider is not None and provider != prefix:
            _fail(f"{what}: provider {provider!r} conflicts with "
                  f"model {model!r}")
        return model, prefix, bare
    if provider is None:
        _fail(f"{what}: provider is required when model has no "
              f"'provider/' prefix")
    return f"{provider}/{model}", provider, model


def _flags(row, what):
    flags = {}
    for flag in _FLAG_KEYS:
        if flag in row:
            if not isinstance(row[flag], bool):
                _fail(f"{what}: {flag} must be a boolean")
            flags[flag] = row[flag]
    return flags


def _parse_registry(rows):
    registry = {}
    if rows is None:
        return registry
    for row in _rows(rows, "models", MAX_MODELS):
        _check_keys(row, _MODEL_KEYS, "model")
        key, provider, bare = _split_model(row, "model", id_is_model=True)
        if key in registry:
            _fail(f"duplicate model {key!r}")
        registry[key] = {"key": key, "provider": provider, "id": bare,
                         "flags": _flags(row, f"model {key}"),
                         "private_data": False, "outcomes": []}
    return registry


def _aliased(row, names, what):
    present = [n for n in names if n in row]
    if not present:
        _fail(f"{what}: {'/'.join(names)} is required")
    # Pairwise compare (values may be unhashable); type check too, so a
    # bool/float pair (True vs 1.0) cannot hide behind equality.
    first = row[present[0]]
    if any(row[n] != first or type(row[n]) is not type(first)
           for n in present[1:]):
        _fail(f"{what}: conflicting {'/'.join(names)}")
    return row[present[0]]


def _parse_outcomes(rows, registry, registry_given):
    seen = set()
    for row in _rows(rows, "outcomes", MAX_OUTCOMES):
        _check_keys(row, _OUTCOME_KEYS, "outcome")
        oid = _text(row.get("id"), "outcome id")
        if oid in seen:
            _fail(f"duplicate outcome {oid!r}")
        seen.add(oid)
        key, provider, bare = _split_model(row, f"outcome {oid}")
        confidence = _number(
            _aliased(row, ("confidence", "predicted_confidence"),
                     f"outcome {oid}"),
            f"outcome {oid} confidence", minimum=0.0, maximum=1.0)
        correct = _aliased(row, ("correct", "passed"), f"outcome {oid}")
        if not isinstance(correct, bool):
            _fail(f"outcome {oid}: correct must be a boolean")
        category = row.get("category")
        if category is not None:
            if isinstance(category, str):
                category = _CATEGORY_ALIASES.get(category, category)
            if category not in CATEGORIES:
                _fail(f"outcome {oid}: unknown category {category!r}")
        trust = row.get("trust", "public")
        if trust not in TRUSTS:
            _fail(f"outcome {oid}: unknown trust {trust!r}")
        private = row.get("private", False)
        if not isinstance(private, bool):
            _fail(f"outcome {oid}: private must be a boolean")
        if private and trust == "public" and "trust" in row:
            _fail(f"outcome {oid}: conflicting private/trust")

        entry = registry.get(key)
        if entry is None:
            if registry_given:
                _fail(f"outcome {oid}: unknown model {key!r} "
                      f"(not in the model registry)")
            if len(registry) >= MAX_MODELS:
                _fail(f"more than {MAX_MODELS} distinct models")
            entry = registry[key] = {
                "key": key, "provider": provider, "id": bare, "flags": {},
                "private_data": False, "outcomes": []}
        # Free/paid/local must agree everywhere they are stated: a model
        # cannot be proven-free in one row and paid in another.
        for flag, value in _flags(row, f"outcome {oid}").items():
            if flag in entry["flags"] and entry["flags"][flag] != value:
                _fail(f"model {key}: conflicting {flag} flags")
            entry["flags"][flag] = value
        if private or trust == "private":
            entry["private_data"] = True
        entry["outcomes"].append({
            "id": oid, "confidence": confidence, "correct": correct,
            "category": category})
    return registry


def _fit_platt(outcomes):
    """Regularised Platt fit on logit(confidence); slope clamped >= 0.

    Newton iterations with backtracking on
    NLL + 0.5 * reg * ((a-1)^2 + b^2): the identity prior keeps perfect
    separation finite, and projecting ``a`` to [0, 20] keeps the mapping
    monotonic even for anti-correlated models.
    """
    grouped = {}
    for outcome in outcomes:
        bucket = grouped.setdefault(outcome["confidence"], [0, 0])
        bucket[0 if outcome["correct"] else 1] += 1
    # (logit, n_correct, n_wrong), sorted: identical fit, bounded work
    # however many outcomes share a confidence value.
    points = [(_logit(conf), good, bad)
              for conf, (good, bad) in sorted(grouped.items())]

    def objective(a, b):
        total = 0.5 * _PLATT_REG * ((a - 1.0) ** 2 + b ** 2)
        for x, good, bad in points:
            z = a * x + b
            # (good+bad)*log(1+exp(z)) - good*z, stably.
            total += (good + bad) * (max(z, 0.0)
                                     + math.log1p(math.exp(-abs(z)))) \
                - good * z
        return total

    a, b = 1.0, 0.0
    current = objective(a, b)
    for _ in range(100):
        ga = _PLATT_REG * (a - 1.0)
        gb = _PLATT_REG * b
        haa = hbb = _PLATT_REG
        hab = 0.0
        for x, good, bad in points:
            p = _sigmoid(a * x + b)
            diff = (good + bad) * p - good
            ga += diff * x
            gb += diff
            w = (good + bad) * p * (1.0 - p)
            haa += w * x * x
            hab += w * x
            hbb += w
        det = haa * hbb - hab * hab
        if det <= 0 or not math.isfinite(det):
            break
        step_a = (hbb * ga - hab * gb) / det
        step_b = (haa * gb - hab * ga) / det
        scale = 1.0
        improved = False
        for _ in range(60):
            cand_a = min(_MAX_SLOPE, max(0.0, a - scale * step_a))
            cand_b = min(_MAX_SLOPE, max(-_MAX_SLOPE, b - scale * step_b))
            cand = objective(cand_a, cand_b)
            if cand <= current:
                improved = cand < current - 1e-12
                a, b, current = cand_a, cand_b, cand
                break
            scale *= 0.5
        if not improved:
            break
    return a, b


def _wilson_lower(correct, n):
    if n == 0:
        return 0.0
    p = correct / n
    z2 = _WILSON_Z ** 2
    centre = p + z2 / (2 * n)
    margin = _WILSON_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - margin) / (1 + z2 / n))


def _metrics(outcomes, confidences, bin_count):
    """Reliability bins, ECE/MCE and Brier for one confidence series."""
    n = len(outcomes)
    bins = [{"lower": _round(i / bin_count),
             "upper": _round((i + 1) / bin_count),
             "count": 0, "_conf": 0.0, "_correct": 0}
            for i in range(bin_count)]
    brier = 0.0
    for outcome, conf in zip(outcomes, confidences):
        index = min(bin_count - 1, int(conf * bin_count + 1e-9))
        bucket = bins[index]
        bucket["count"] += 1
        bucket["_conf"] += conf
        bucket["_correct"] += 1 if outcome["correct"] else 0
        brier += (conf - (1.0 if outcome["correct"] else 0.0)) ** 2
    ece = mce = 0.0
    for bucket in bins:
        if bucket["count"]:
            mean_conf = bucket["_conf"] / bucket["count"]
            observed = bucket["_correct"] / bucket["count"]
            gap = abs(observed - mean_conf)
            ece += bucket["count"] / n * gap
            mce = max(mce, gap)
            bucket["mean_confidence"] = _round(mean_conf)
            bucket["observed_accuracy"] = _round(observed)
            bucket["gap"] = _round(gap)
        else:
            bucket["mean_confidence"] = None
            bucket["observed_accuracy"] = None
            bucket["gap"] = None
        del bucket["_conf"], bucket["_correct"]
    return bins, ece, mce, brier / n


def _model_report(entry, *, bin_count, min_samples, min_class_samples,
                  target_accuracy):
    # Sorted by id so float sums -- hence the whole plan -- are identical
    # for any input ordering.
    outcomes = sorted(entry["outcomes"], key=lambda o: o["id"])
    n = len(outcomes)
    correct = sum(1 for o in outcomes if o["correct"])
    flags = entry["flags"]
    proven_free = flags.get("free") is True and flags.get("paid") is False
    local = flags.get("local") is True
    categories = {}
    for outcome in outcomes:
        if outcome["category"] is not None:
            categories[outcome["category"]] = \
                categories.get(outcome["category"], 0) + 1

    reasons = []
    if n < min_samples:
        reasons.append("thin_sample")
    if n and min(correct, n - correct) < min_class_samples:
        reasons.append("single_class" if correct in (0, n)
                       else "thin_class")
    if flags.get("paid") is True:
        reasons.append("paid_provider")
    elif not proven_free:
        reasons.append("not_proven_free")
    if entry["private_data"] and not local:
        reasons.append("private_requires_local")
    conclusive = n >= min_samples \
        and min(correct, n - correct) >= min_class_samples

    report = {
        "model": entry["key"], "provider": entry["provider"],
        "id": entry["id"], "samples": n, "correct": correct,
        "categories": dict(sorted(categories.items())),
        "proven_free": proven_free, "local": local,
        "private_data": entry["private_data"],
        "status": "conclusive" if conclusive else "inconclusive",
        "trusted": False, "reasons": reasons,
        "accuracy": None, "mean_confidence": None,
        "overconfidence": None, "ece": None, "mce": None,
        "brier": None, "log_loss": None, "bins": [],
        "recalibration": None, "accept_threshold": None,
        "escalate_below": None, "threshold_evidence": None,
        "advice": None,
    }
    if not n:
        report["advice"] = "inconclusive_escalate" if proven_free \
            else "excluded_from_routing"
        return report

    confidences = [o["confidence"] for o in outcomes]
    bins, ece, mce, brier = _metrics(outcomes, confidences, bin_count)
    accuracy = correct / n
    mean_conf = sum(confidences) / n
    log_loss = -sum(
        math.log(min(1 - _LOG_EPS, max(_LOG_EPS,
                                       c if o["correct"] else 1 - c)))
        for o, c in zip(outcomes, confidences)) / n

    a, b = _fit_platt(outcomes)
    calibrated = [_sigmoid(a * _logit(c) + b) for c in confidences]
    _, cal_ece, _, cal_brier = _metrics(outcomes, calibrated, bin_count)
    mapping = [{"confidence": _round(i / 20),
                "calibrated": _round(calibrate_confidence(a, b, i / 20))}
               for i in range(21)]

    report.update({
        "accuracy": _round(accuracy),
        "mean_confidence": _round(mean_conf),
        "overconfidence": _round(mean_conf - accuracy),
        "ece": _round(ece), "mce": _round(mce),
        "brier": _round(brier), "log_loss": _round(log_loss),
        "bins": bins,
        "recalibration": {
            "platt_a": _round(a), "platt_b": _round(b),
            "temperature": _round(1.0 / a) if a > 1e-12 else None,
            "mapping": mapping,
            # Fitted and scored on the same outcomes: optimistic, a
            # sanity check on the mapping, not held-out proof.
            "calibrated_ece": _round(cal_ece),
            "calibrated_brier": _round(cal_brier),
            "in_sample": True,
        },
    })

    if not proven_free or (entry["private_data"] and not local):
        report["advice"] = "excluded_from_routing"
        return report
    if not conclusive:
        report["advice"] = "inconclusive_escalate"
        return report

    # Candidate raw threshold: where calibrated confidence reaches the
    # target.  Approved only on Wilson evidence above it (see docstring).
    if a <= 1e-12:
        candidate = 0.0 if _sigmoid(b) >= target_accuracy else None
    else:
        candidate = _sigmoid((_logit(target_accuracy) - b) / a)
    evidence = None
    above_correct = above_count = 0
    if candidate is not None:
        above = [o for o, cal in zip(outcomes, calibrated)
                 if cal >= target_accuracy]
        above_count = len(above)
        above_correct = sum(1 for o in above if o["correct"])
        # Round the threshold up, never down: applying the reported
        # value must not admit a row whose calibrated confidence is
        # below target.
        candidate = math.ceil(candidate * 1e6) / 1e6
        evidence = {
            "candidate_threshold": _round(candidate),
            "samples_above": above_count,
            "accuracy_above": _round(above_correct / above_count)
            if above_count else None,
            "wilson_lower": _round(_wilson_lower(above_correct,
                                                 above_count)),
            "coverage": _round(above_count / n),
        }
    report["threshold_evidence"] = evidence
    if evidence and above_count >= min_class_samples \
            and _wilson_lower(above_correct,
                              above_count) >= target_accuracy:
        report["trusted"] = True
        report["accept_threshold"] = _round(candidate)
        report["escalate_below"] = _round(candidate)
        report["advice"] = "auto_accept_above_threshold"
    else:
        reasons.append("threshold_not_proven")
        report["advice"] = "escalate_all"
    return report


def plan_model_calibration(outcomes, models=None, *, bins=10,
                           min_samples=30, min_class_samples=5,
                           target_accuracy=0.9):
    """Plan calibration advice from labelled outcomes.  Pure.

    ``outcomes`` rows: ``id``, ``model`` (``provider/model``, or bare
    model plus ``provider``), ``confidence`` (alias
    ``predicted_confidence``) in [0, 1], ``correct`` (alias ``passed``)
    boolean; optional ``category``, ``free``/``paid``/``local`` flags,
    ``private``/``trust``.  ``models`` is an optional registry of
    ``model`` + flags rows; when given it is authoritative (outcomes for
    unregistered models are refused, registered models with no outcomes
    are reported inconclusive).  Returns the plan dict described in the
    module docstring; inputs are never mutated.
    """
    bin_count = _count(bins, "bins", 2, MAX_BINS)
    min_samples = _count(min_samples, "min_samples", 1, MAX_MIN_SAMPLES)
    min_class_samples = _count(min_class_samples, "min_class_samples",
                               1, MAX_MIN_SAMPLES)
    target_accuracy = _number(target_accuracy, "target_accuracy",
                              minimum=0.5, maximum=1.0)
    if target_accuracy >= 1.0:
        _fail("target_accuracy must be < 1 (certainty is not provable)")

    registry = _parse_registry(models)
    registry = _parse_outcomes(outcomes, registry, models is not None)

    reports = {}
    for key in sorted(registry):
        reports[key] = _model_report(
            registry[key], bin_count=bin_count, min_samples=min_samples,
            min_class_samples=min_class_samples,
            target_accuracy=target_accuracy)

    # Trusted models first (best Brier first), then the rest by name:
    # advice ordering never promotes an untrusted model.
    def advice_key(report):
        tier = 0 if report["trusted"] else \
            1 if report["advice"] == "escalate_all" else 2
        return (tier,
                report["brier"] if report["brier"] is not None else 1.0,
                report["model"])

    routing_advice = [{
        "model": r["model"], "provider": r["provider"],
        "action": r["advice"], "trusted": r["trusted"],
        "accept_threshold": r["accept_threshold"],
        "escalate_below": r["escalate_below"],
        "ece": r["ece"], "brier": r["brier"], "reasons": list(r["reasons"]),
    } for r in sorted(reports.values(), key=advice_key)]

    return {
        "models": reports,
        "routing_advice": routing_advice,
        "summary": {
            "models": len(reports),
            "outcomes": sum(r["samples"] for r in reports.values()),
            "conclusive": sum(1 for r in reports.values()
                              if r["status"] == "conclusive"),
            "trusted": sum(1 for r in reports.values() if r["trusted"]),
            "excluded_from_routing": sum(
                1 for r in reports.values()
                if r["advice"] == "excluded_from_routing"),
        },
        "parameters": {
            "bins": bin_count, "min_samples": min_samples,
            "min_class_samples": min_class_samples,
            "target_accuracy": target_accuracy,
        },
        "notes": [
            "Private data stays local: labelled outcomes may derive from "
            "private prompts or answers, so keep outcome files on this "
            "machine; this plan carries only ids, model, category and "
            "numbers, never prompt or response text.",
            "Advice only withholds trust: it never admits a model past "
            "the free allowlist, privacy, kill-switch or spend-wall "
            "gates, and paid/unknown-cost providers are excluded (£0).",
            "Recalibration is fitted in-sample; re-check ECE/Brier on "
            "fresh labelled outcomes before relying on a threshold.",
        ],
    }
