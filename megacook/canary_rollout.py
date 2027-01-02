"""Offline canary rollout planning for a candidate free model.

Composes three existing, already-gated evidence sources into one staged
traffic plan with a promote / hold / rollback verdict:

- ``config.check_free`` -- the candidate must be a configured, explicitly
  free, allowlisted model (the £0 wall). Anything else can never promote.
- ``quality.QualityStore.summary`` -- decayed per-category quality with
  effective sample counts and catastrophic-failure counts.
- ``evalset.grade_results`` report shape -- a pre-graded eval report dict
  (``total``/``passed``/``pass_rate``/``by_category``/``failures``). Reports
  are validated for internal consistency; inconsistent evidence is treated
  as unknown, never as a pass.
- ``routing.provider_allows`` / ``TASK_CLASSES`` -- categories the
  candidate's provider may serve at all.

This module executes nothing: no network, no subprocess, no file writes,
no routing changes. It returns a plain JSON-serialisable plan dict that a
human (or a future, separately-gated applier) can act on. Promotion moves
exactly one stage at a time however good the evidence looks; thin,
missing, future-dated or inconsistent evidence holds; proven-bad evidence
(low quality/eval, regression vs the incumbent, repeated catastrophic
failures) rolls back to 0%.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

from .config import ConfigError, check_free
from .quality import CATASTROPHIC_MIN, normalize_category
from .routing import TASK_CLASSES, provider_allows

DEFAULT_STEPS = (1, 5, 10, 25, 50, 100)
_KNOWN_CATEGORIES = frozenset(TASK_CLASSES) | {"tool_calling"}
_FUTURE_SKEW_SECONDS = 300.0


class CanaryError(ValueError):
    """Structural problem with the rollout request (not an evidence verdict)."""


@dataclass(frozen=True)
class CanaryThresholds:
    min_effective_samples: float = 10.0   # decayed quality samples / category
    min_eval_total: int = 20              # graded eval tasks overall
    min_eval_per_category: int = 3        # graded eval tasks / category
    quality_floor: float = 0.60           # below: rollback
    eval_floor: float = 0.70              # below: rollback
    promote_margin: float = 0.05          # floor..floor+margin: hold (grey)
    max_quality_regression: float = 0.05  # vs incumbent, beyond: rollback
    max_eval_regression: float = 0.05     # vs incumbent, beyond: rollback
    catastrophic_rollback: int = CATASTROPHIC_MIN

    def __post_init__(self):
        for name in ("quality_floor", "eval_floor", "promote_margin",
                     "max_quality_regression", "max_eval_regression"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise CanaryError(f"{name} must be a number in [0, 1]")
        if self.quality_floor + self.promote_margin > 1.0 \
                or self.eval_floor + self.promote_margin > 1.0:
            raise CanaryError("floor + promote_margin must not exceed 1")
        for name in ("min_eval_total", "min_eval_per_category",
                     "catastrophic_rollback"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise CanaryError(f"{name} must be a positive integer")
        value = self.min_effective_samples
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value <= 0:
            raise CanaryError("min_effective_samples must be a positive number")


def _model_ref(value, where):
    if isinstance(value, (tuple, list)) and len(value) == 2 \
            and all(isinstance(v, str) and v.strip() for v in value):
        provider, mid = value[0].strip(), value[1].strip()
    elif isinstance(value, str) and "/" in value.strip():
        provider, mid = value.strip().split("/", 1)
        provider, mid = provider.strip(), mid.strip()
    else:
        raise CanaryError(f"{where} must be 'provider/model-id' or (provider, id)")
    if not provider or not mid or any(c.isspace() for c in provider + mid):
        raise CanaryError(f"{where} must be 'provider/model-id' or (provider, id)")
    return provider, mid, f"{provider}/{mid}"


def _proven_free(cfg, provider, mid):
    """(ok, detail): configured + enabled + check_free passes. Fail closed."""
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    entry = providers.get(provider) if isinstance(providers, dict) else None
    if not isinstance(entry, dict):
        return False, f"provider {provider!r} is not configured"
    if entry.get("enabled") is False:
        return False, f"provider {provider!r} is disabled"
    models = entry.get("models")
    matches = [m for m in models if isinstance(m, dict) and m.get("id") == mid] \
        if isinstance(models, list) else []
    if len(matches) != 1:
        return False, f"{provider}/{mid} is not configured exactly once"
    extra = cfg.get("extra_providers")
    try:
        check_free(provider, matches[0],
                   extra=tuple(extra) if isinstance(extra, dict) else ())
    except ConfigError as exc:
        return False, str(exc)
    return True, "configured free model, allowlist check passed"


def _categories(raw, eval_report):
    if raw is None:
        by = eval_report.get("by_category") if isinstance(eval_report, dict) else None
        derived = sorted({normalize_category(c) for c in by} & _KNOWN_CATEGORIES) \
            if isinstance(by, dict) else []
        raw = derived or ("code", "chat", "reasoning")
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)) or not raw:
        raise CanaryError("categories must be a non-empty list of task classes")
    out = []
    for value in raw:
        name = normalize_category(value)
        if name not in _KNOWN_CATEGORIES:
            raise CanaryError(f"unknown category {value!r}")
        if name not in out:
            out.append(name)
    return out


def _steps(raw, current):
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or not raw:
        raise CanaryError("steps must be a non-empty list of percents ending at 100")
    steps = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int) \
                or not 1 <= value <= 100:
            raise CanaryError("each step must be an integer percent in [1, 100]")
        steps.append(value)
    if steps != sorted(set(steps)) or steps[-1] != 100:
        raise CanaryError("steps must strictly increase and end at 100")
    if isinstance(current, bool) or not isinstance(current, int) \
            or (current != 0 and current not in steps):
        raise CanaryError("current_percent must be 0 or one of the steps")
    return steps


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_eval(report):
    """Validate a grade_results-shaped report. Returns (parsed, problem).

    ``parsed`` is None when the report is missing or internally
    inconsistent; inconsistent evidence is unknown evidence, not a pass
    and not proof of failure.
    """
    if report is None:
        return None, "missing"
    if not isinstance(report, dict):
        return None, "inconsistent"
    total, passed = report.get("total"), report.get("passed")
    if not _is_int(total) or not _is_int(passed) \
            or total < 0 or not 0 <= passed <= total:
        return None, "inconsistent"
    rate = report.get("pass_rate")
    if rate is not None:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) \
                or not math.isfinite(rate) \
                or (total and abs(rate - passed / total) > 1e-6) \
                or (not total and rate != 0):
            return None, "inconsistent"
    by_category = {}
    raw_by = report.get("by_category")
    if raw_by is not None:
        if not isinstance(raw_by, dict):
            return None, "inconsistent"
        for name, bucket in raw_by.items():
            if not isinstance(bucket, dict):
                return None, "inconsistent"
            bt, bp = bucket.get("total"), bucket.get("passed")
            if not _is_int(bt) or not _is_int(bp) or bt < 0 or not 0 <= bp <= bt:
                return None, "inconsistent"
            brate = bucket.get("pass_rate")
            if brate is not None and (isinstance(brate, bool)
                                      or not isinstance(brate, (int, float))
                                      or not math.isfinite(brate)
                                      or (bt and abs(brate - bp / bt) > 1e-6)):
                return None, "inconsistent"
            by_category[normalize_category(name) or str(name)] = {
                "total": bt, "passed": bp,
                "pass_rate": round(bp / bt, 6) if bt else 0.0}
        if sum(b["total"] for b in by_category.values()) != total \
                or sum(b["passed"] for b in by_category.values()) != passed:
            return None, "inconsistent"
    failures = report.get("failures")
    if failures is not None and (not isinstance(failures, list)
                                 or len(failures) != total - passed):
        return None, "inconsistent"
    return {"total": total, "passed": passed,
            "pass_rate": round(passed / total, 6) if total else 0.0,
            "by_category": by_category}, None


def _quality_evidence(store, model, categories, thresholds, now):
    """Per-category summaries; malformed/raising/future evidence = unknown."""
    evidence = {}
    for category in categories:
        row = {"category": category, "status": "unknown", "quality": None,
               "effective_samples": None, "samples": None, "catastrophic": None,
               "last_at": None}
        if store is not None:
            try:
                info = store.summary(
                    model, category, now=now,
                    min_samples=thresholds.min_effective_samples)
                quality = info["quality"]
                effective = info["effective_samples"]
                samples = info["samples"]
                catastrophic = info["catastrophic"]
                last_at = info["last_at"]
                if isinstance(quality, bool) \
                        or not isinstance(quality, (int, float)) \
                        or not math.isfinite(quality) or not 0.0 <= quality <= 1.0 \
                        or isinstance(effective, bool) \
                        or not isinstance(effective, (int, float)) \
                        or not math.isfinite(effective) or effective < 0 \
                        or not _is_int(samples) or samples < 0 \
                        or not _is_int(catastrophic) or catastrophic < 0 \
                        or (last_at is not None and (
                            isinstance(last_at, bool)
                            or not isinstance(last_at, (int, float))
                            or not math.isfinite(last_at)
                            or last_at > now + _FUTURE_SKEW_SECONDS)) \
                        or (samples > 0 and last_at is None):
                    raise ValueError("malformed quality summary")
                row.update(
                    quality=round(float(quality), 6),
                    effective_samples=round(float(effective), 4),
                    samples=samples, catastrophic=catastrophic,
                    last_at=None if last_at is None else float(last_at),
                    status="sufficient"
                    if effective >= thresholds.min_effective_samples else "thin")
            except Exception:
                row["status"] = "unknown"
        evidence[category] = row
    return evidence


def plan_canary_rollout(cfg, candidate, *, incumbent=None, categories=None,
                        quality_store=None, eval_report=None,
                        incumbent_eval_report=None, current_percent=0,
                        steps=DEFAULT_STEPS, thresholds=None, now=None):
    """Plan one canary decision. Executes nothing; see module docstring."""
    if not isinstance(cfg, dict):
        raise CanaryError("cfg must be a config dict")
    if thresholds is None:
        thresholds = CanaryThresholds()
    elif isinstance(thresholds, dict):
        try:
            thresholds = CanaryThresholds(**thresholds)
        except TypeError as exc:
            raise CanaryError(f"bad thresholds: {exc}") from exc
    elif not isinstance(thresholds, CanaryThresholds):
        raise CanaryError("thresholds must be CanaryThresholds or a dict")
    steps = _steps(steps, current_percent)
    now = time.time() if now is None else now
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now):
        raise CanaryError("now must be a finite timestamp")
    now = float(now)

    cand_provider, cand_mid, cand_key = _model_ref(candidate, "candidate")
    inc = _model_ref(incumbent, "incumbent") if incumbent is not None else None
    if inc and inc[2] == cand_key:
        raise CanaryError("incumbent and candidate must differ")
    wanted = _categories(categories, eval_report)

    reasons = []

    def reason(code, detail, severity):
        reasons.append({"code": code, "detail": detail, "severity": severity})

    proven, free_detail = _proven_free(cfg, cand_provider, cand_mid)
    eligible, excluded = [], []
    for category in wanted:
        # tool_calling is a quality category, not a routing task class.
        if category == "tool_calling" or (
                isinstance(cfg.get("providers"), dict)
                and provider_allows(cfg, cand_provider, category)):
            eligible.append(category)
        else:
            excluded.append(category)

    cand_quality = _quality_evidence(quality_store, cand_key, eligible,
                                     thresholds, now)
    inc_quality = _quality_evidence(quality_store, inc[2], eligible,
                                    thresholds, now) if inc else {}
    cand_eval, cand_eval_problem = _parse_eval(eval_report)
    inc_eval, inc_eval_problem = _parse_eval(incumbent_eval_report)

    if not proven:
        reason("not_proven_free",
               f"{cand_key}: {free_detail}; refusing any canary traffic",
               "rollback")
    elif not eligible:
        reason("no_eligible_category",
               f"{cand_provider} may not serve any of {wanted}", "hold")
    else:
        if inc:
            inc_proven, inc_detail = _proven_free(cfg, inc[0], inc[1])
            if not inc_proven:
                reason("incumbent_not_proven_free",
                       f"{inc[2]}: {inc_detail}; baseline untrusted", "hold")
        for category in eligible:
            row, base = cand_quality[category], inc_quality.get(category)
            if row["catastrophic"] is not None \
                    and row["catastrophic"] >= thresholds.catastrophic_rollback:
                reason("catastrophic_failures",
                       f"{category}: {row['catastrophic']} catastrophic "
                       "failures recorded", "rollback")
            elif row["catastrophic"]:
                reason("catastrophic_single",
                       f"{category}: 1 catastrophic failure; watch before "
                       "promoting", "hold")
            if row["status"] == "unknown":
                reason("quality_unknown",
                       f"{category}: no trustworthy quality evidence", "hold")
            elif row["status"] == "thin":
                reason("quality_thin",
                       f"{category}: {row['effective_samples']} effective "
                       f"samples < {thresholds.min_effective_samples}", "hold")
            else:
                if row["quality"] < thresholds.quality_floor:
                    reason("quality_below_floor",
                           f"{category}: quality {row['quality']} < "
                           f"{thresholds.quality_floor}", "rollback")
                elif row["quality"] < thresholds.quality_floor \
                        + thresholds.promote_margin:
                    reason("quality_grey_zone",
                           f"{category}: quality {row['quality']} is within "
                           "the promote margin above the floor", "hold")
                if base is not None:
                    if base["status"] != "sufficient":
                        reason(f"incumbent_quality_{base['status']}",
                               f"{category}: incumbent baseline is "
                               f"{base['status']}", "hold")
                    elif base["quality"] - row["quality"] \
                            > thresholds.max_quality_regression:
                        reason("quality_regression",
                               f"{category}: quality {row['quality']} regresses "
                               f"{round(base['quality'] - row['quality'], 6)} vs "
                               f"incumbent {base['quality']}", "rollback")
                    elif base["quality"] - row["quality"] \
                            > thresholds.max_quality_regression / 2:
                        reason("quality_regression_grey_zone",
                               f"{category}: quality regression vs incumbent "
                               "is within half the allowed maximum", "hold")
        if cand_eval is None:
            code = "eval_unknown" if cand_eval_problem == "missing" \
                else "eval_inconsistent"
            reason(code, "no trustworthy candidate eval report", "hold")
        elif cand_eval["total"] < thresholds.min_eval_total:
            reason("eval_thin",
                   f"{cand_eval['total']} eval tasks < "
                   f"{thresholds.min_eval_total}", "hold")
        else:
            if cand_eval["pass_rate"] < thresholds.eval_floor:
                reason("eval_below_floor",
                       f"eval pass_rate {cand_eval['pass_rate']} < "
                       f"{thresholds.eval_floor}", "rollback")
            elif cand_eval["pass_rate"] < thresholds.eval_floor \
                    + thresholds.promote_margin:
                reason("eval_grey_zone",
                       f"eval pass_rate {cand_eval['pass_rate']} is within "
                       "the promote margin above the floor", "hold")
            for category in eligible:
                bucket = cand_eval["by_category"].get(category)
                if bucket is None or bucket["total"] \
                        < thresholds.min_eval_per_category:
                    reason("eval_category_thin",
                           f"{category}: eval coverage missing or below "
                           f"{thresholds.min_eval_per_category} tasks", "hold")
                elif bucket["total"] >= 10 \
                        and bucket["pass_rate"] < thresholds.eval_floor:
                    reason("eval_category_below_floor",
                           f"{category}: eval pass_rate "
                           f"{bucket['pass_rate']} over {bucket['total']} "
                           "tasks", "rollback")
            if inc:
                if inc_eval is None:
                    code = "incumbent_eval_unknown" \
                        if inc_eval_problem == "missing" \
                        else "incumbent_eval_inconsistent"
                    reason(code, "no trustworthy incumbent eval baseline", "hold")
                elif inc_eval["total"] < thresholds.min_eval_total:
                    reason("incumbent_eval_thin",
                           f"incumbent eval {inc_eval['total']} tasks < "
                           f"{thresholds.min_eval_total}", "hold")
                elif inc_eval["pass_rate"] - cand_eval["pass_rate"] \
                        > thresholds.max_eval_regression:
                    reason("eval_regression",
                           f"eval pass_rate {cand_eval['pass_rate']} regresses "
                           f"vs incumbent {inc_eval['pass_rate']}", "rollback")
                elif inc_eval["pass_rate"] - cand_eval["pass_rate"] \
                        > thresholds.max_eval_regression / 2:
                    reason("eval_regression_grey_zone",
                           "eval regression vs incumbent is within half the "
                           "allowed maximum", "hold")

    severities = {r["severity"] for r in reasons}
    if "rollback" in severities:
        verdict, next_percent = "rollback", 0
    elif "hold" in severities:
        verdict, next_percent = "hold", current_percent
    elif current_percent == 100:
        verdict, next_percent = "hold", 100
        reason("full_rollout_sustained",
               "candidate already at 100% and evidence still passes", "info")
    else:
        verdict = "promote"
        next_percent = next(s for s in steps if s > current_percent)
        reason("evidence_passes",
               "quality and eval evidence clear every gate; advance one "
               "stage only", "info")

    stages = []
    for percent in steps:
        if verdict == "rollback":
            status = "blocked"
        elif percent < current_percent or (current_percent == 100
                                           and percent < 100):
            status = "done"
        elif percent == current_percent:
            status = "current"
        elif verdict == "promote" and percent == next_percent:
            status = "next"
        else:
            status = "pending"
        stages.append({
            "percent": percent, "status": status,
            "gate": "advance only with sufficient quality + eval evidence "
                    "and no regression vs incumbent"})

    return {
        "candidate": cand_key,
        "incumbent": inc[2] if inc else None,
        "proven_free": proven,
        "proven_free_detail": free_detail,
        "categories": eligible,
        "excluded_categories": excluded,
        "current_percent": current_percent,
        "next_percent": next_percent,
        "verdict": verdict,
        "traffic": {"candidate_percent": next_percent,
                    "incumbent_percent": 100 - next_percent},
        "stages": stages,
        "reasons": reasons,
        "evidence": {
            "quality": cand_quality,
            "incumbent_quality": inc_quality,
            "eval": cand_eval,
            "incumbent_eval": inc_eval,
        },
        "thresholds": asdict(thresholds),
        "executes": False,
        "cost_gbp": 0,
    }


def format_canary_plan(plan):
    """One-screen human summary of a plan dict (executes nothing)."""
    lines = [
        f"canary {plan['candidate']}"
        + (f" vs {plan['incumbent']}" if plan.get("incumbent") else ""),
        f"verdict: {plan['verdict']}  "
        f"{plan['current_percent']}% -> {plan['next_percent']}% candidate traffic",
        "stages: " + " ".join(
            f"{s['percent']}%[{s['status']}]" for s in plan["stages"]),
        f"categories: {', '.join(plan['categories']) or 'none'}"
        + (f" (excluded: {', '.join(plan['excluded_categories'])})"
           if plan["excluded_categories"] else ""),
        f"proven free: {plan['proven_free']} ({plan['proven_free_detail']})",
    ]
    lines += [f"- [{r['severity']}] {r['code']}: {r['detail']}"
              for r in plan["reasons"]]
    lines.append("plan only: executes nothing, spends £0")
    return "\n".join(lines)
