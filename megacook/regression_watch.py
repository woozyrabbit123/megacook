"""Offline regression watch over recorded quality history.

Quality scores (``megacook.quality``) reorder candidates, but nothing
compared a model's recent scores against its own baseline, so a free
provider silently swapping in a worse model behind the same id only
showed up as mysteriously worse answers.  This module composes the
three category vocabularies megacook already has -- routing task
classes (``megacook.routing``), eval-set categories
(``megacook.evalset``) and quality eval categories -- and reports, per
model and category, whether recent scores have degraded against the
preceding baseline window.

Invariants:
- Read-only and offline: it reads one quality-history JSON file (the
  ``QualityStore`` format) and prints a report.  It executes nothing,
  calls nothing, and writes nothing; rollback/quarantine entries are
  suggestions for a human, in a suggested order, never actions taken.
- Thin-sample guard: a bucket whose baseline or recent window holds
  fewer than ``min_samples`` valid events can never be called degraded
  and never enters the suggested quarantine order, however bad the few
  recent scores look.  It is reported as ``insufficient_data`` with a
  collect-more-samples suggestion instead.
- Malformed events (bool/NaN/out-of-range scores, missing or future
  timestamps, non-object rows) are ignored and counted, never credited
  to either window.
- Unknown categories are reported as unknown, never silently dropped.

Usage:
    python3 -m megacook.regression_watch quality.json --json
    python3 -m megacook.regression_watch quality.json --min-samples 8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from .evalset import CATEGORIES as EVALSET_CATEGORIES
from .quality import BUILTIN_CASES, normalize_category
from .routing import DECISION_CLASSES, TASK_CLASSES

SCHEMA = "megacook.regression_watch/1"

# Quality history files hold at most MAX_EVENTS_PER_BUCKET events per
# bucket; 64 MiB is generous headroom, not a target.
MAX_HISTORY_BYTES = 64 * 1024 * 1024

QUALITY_CATEGORIES = frozenset(c["category"] for c in BUILTIN_CASES)

# Eval-set categories describe candidate-build tasks, not routing
# classes; this is the nearest routing class for ordering/reporting
# only, labelled as a mapping rather than an identity.
EVALSET_TO_ROUTING = {
    "shell": "code",
    "file_edit": "code",
    "code_fix": "code",
    "json_transform": "extraction",
    "planning": "reasoning",
    "refusal": "security",
}

VERDICTS = ("degraded_severe", "degraded", "watch", "stable",
            "improving", "insufficient_data", "no_recent_data")

_ACTIONS = {
    "degraded_severe": "suggest_rollback_or_quarantine",
    "degraded": "suggest_quarantine_for_category",
    "watch": "monitor_and_remeasure",
    "stable": "none",
    "improving": "none",
    "insufficient_data": "collect_more_samples",
    "no_recent_data": "remeasure_before_relying",
}


class RegressionWatchError(ValueError):
    """Raised when the history file or watch parameters are invalid."""


def classify_category(value) -> dict:
    """Place one category in the routing/evalset/quality vocabularies."""
    category = normalize_category(value)
    raw = value.strip().lower() if isinstance(value, str) else ""
    name = category or raw
    if name in TASK_CLASSES:
        kind, routing = "routing_class", name
    elif name in EVALSET_CATEGORIES:
        kind, routing = "evalset_category", EVALSET_TO_ROUTING.get(name)
    elif name in QUALITY_CATEGORIES:
        kind, routing = "quality_category", None
    else:
        kind, routing = "unknown", None
    return {
        "category": name,
        "kind": kind,
        "known": kind != "unknown",
        "routing_class": routing,
        "decision_class": routing in DECISION_CLASSES,
    }


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise RegressionWatchError(f"{name} must be a finite number")
    return float(value)


def _validate_params(now, min_samples, recent_days, baseline_days,
                     watch_threshold, drop_threshold, severe_threshold):
    now = _finite_number(now, "now")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) \
            or min_samples < 1:
        raise RegressionWatchError("min_samples must be a positive integer")
    recent_days = _finite_number(recent_days, "recent_days")
    baseline_days = _finite_number(baseline_days, "baseline_days")
    if recent_days <= 0 or baseline_days <= 0:
        raise RegressionWatchError("recent_days and baseline_days must be > 0")
    watch = _finite_number(watch_threshold, "watch_threshold")
    drop = _finite_number(drop_threshold, "drop_threshold")
    severe = _finite_number(severe_threshold, "severe_threshold")
    if not 0 < watch <= drop <= severe <= 1:
        raise RegressionWatchError(
            "thresholds must satisfy 0 < watch <= drop <= severe <= 1")
    return now, recent_days, baseline_days, watch, drop, severe


def _scores_of(data) -> dict:
    if not isinstance(data, dict):
        raise RegressionWatchError("quality history must be a JSON object")
    scores = data["scores"] if "scores" in data else data
    if not isinstance(scores, dict):
        raise RegressionWatchError("quality history 'scores' must be an object")
    return scores


def _valid_event(event, now):
    """(ts, score, catastrophic) or None for a malformed/future event."""
    if not isinstance(event, dict):
        return None
    ts, score = event.get("ts"), event.get("score")
    if isinstance(ts, bool) or isinstance(score, bool) \
            or not isinstance(ts, (int, float)) \
            or not isinstance(score, (int, float)) \
            or not math.isfinite(ts) or not math.isfinite(score) \
            or not 0.0 <= score <= 1.0 or ts > now:
        return None
    return float(ts), float(score), event.get("catastrophic") is True


def _window_stats(events):
    samples = len(events)
    catastrophic = sum(1 for e in events if e[2])
    return {
        "samples": samples,
        "mean": round(sum(e[1] for e in events) / samples, 6) if samples else None,
        "catastrophic": catastrophic,
        "catastrophic_rate": round(catastrophic / samples, 6) if samples else None,
        "last_at": max((e[0] for e in events), default=None),
    }


def analyse(data, *, now=None, min_samples=5, recent_days=7.0,
            baseline_days=28.0, watch_threshold=0.10, drop_threshold=0.20,
            severe_threshold=0.40) -> dict:
    """Per-model/category degradation verdicts from quality history.

    ``data`` is the parsed QualityStore document (or its ``scores``
    mapping).  Recent events are those in the last ``recent_days``;
    the baseline is the ``baseline_days`` before that.  The report is
    a suggestion artifact only: ``executes_nothing`` is always true.
    """
    now, recent_days, baseline_days, watch, drop, severe = _validate_params(
        time.time() if now is None else now, min_samples, recent_days,
        baseline_days, watch_threshold, drop_threshold, severe_threshold)
    scores = _scores_of(data)
    recent_start = now - recent_days * 86400.0
    baseline_start = recent_start - baseline_days * 86400.0

    # Merge alias spellings (coding -> code) into one bucket per
    # model/category so a split history cannot dodge the sample guard.
    buckets: dict[tuple[str, str], list] = {}
    ignored_buckets = 0
    for model, categories in scores.items():
        if not isinstance(model, str) or not model \
                or not isinstance(categories, dict):
            ignored_buckets += 1
            continue
        for raw_category, events in categories.items():
            if not isinstance(events, list):
                ignored_buckets += 1
                continue
            name = classify_category(raw_category)["category"]
            buckets.setdefault((model, name), []).extend(events)

    verdicts = []
    for (model, category), events in sorted(buckets.items()):
        info = classify_category(category)
        baseline, recent = [], []
        ignored = excluded_old = 0
        for event in events:
            parsed = _valid_event(event, now)
            if parsed is None:
                ignored += 1
            elif parsed[0] > recent_start:
                recent.append(parsed)
            elif parsed[0] > baseline_start:
                baseline.append(parsed)
            else:
                excluded_old += 1
        base_stats, recent_stats = _window_stats(baseline), _window_stats(recent)
        thin = (len(baseline) < min_samples or len(recent) < min_samples)
        delta = drop_amount = None
        reasons = []
        if not recent:
            verdict = "no_recent_data"
            reasons.append("no valid events in the recent window")
        elif thin:
            verdict = "insufficient_data"
            reasons.append(
                f"thin sample: baseline {len(baseline)}, recent "
                f"{len(recent)}, need {min_samples} each; "
                "no degradation verdict on thin evidence")
        else:
            delta = round(recent_stats["mean"] - base_stats["mean"], 6)
            drop_amount = round(-delta, 6)
            if drop_amount >= severe:
                verdict = "degraded_severe"
            elif drop_amount >= drop:
                verdict = "degraded"
            elif drop_amount >= watch:
                verdict = "watch"
            elif delta >= watch:
                verdict = "improving"
            else:
                verdict = "stable"
            reasons.append(
                f"mean {base_stats['mean']} -> {recent_stats['mean']} "
                f"(delta {delta:+}) over {len(baseline)} baseline / "
                f"{len(recent)} recent samples")
            if recent_stats["catastrophic"]:
                reasons.append(
                    f"{recent_stats['catastrophic']} catastrophic recent "
                    f"event(s), rate {recent_stats['catastrophic_rate']}")
        if not info["known"]:
            reasons.append("category is in no known vocabulary")
        verdicts.append({
            "model": model,
            "category": category,
            "category_kind": info["kind"],
            "known_category": info["known"],
            "routing_class": info["routing_class"],
            "decision_class": info["decision_class"],
            "verdict": verdict,
            "thin_sample": bool(thin and recent),
            "baseline": base_stats,
            "recent": recent_stats,
            "delta": delta,
            "drop": drop_amount,
            "ignored_events": ignored,
            "excluded_old_events": excluded_old,
            "suggested_action": _ACTIONS[verdict],
            "reasons": reasons,
        })

    severity = {"degraded_severe": 0, "degraded": 1}
    actionable = [v for v in verdicts if v["verdict"] in severity]
    actionable.sort(key=lambda v: (
        severity[v["verdict"]], not v["decision_class"], -v["drop"],
        -(v["recent"]["catastrophic_rate"] or 0.0),
        v["recent"]["mean"], v["model"], v["category"]))
    suggested_order = [{
        "rank": rank,
        "model": v["model"],
        "category": v["category"],
        "verdict": v["verdict"],
        "drop": v["drop"],
        "decision_class": v["decision_class"],
        "suggested_action": v["suggested_action"],
        "suggestion_only": True,
    } for rank, v in enumerate(actionable, 1)]

    summary = {verdict: 0 for verdict in VERDICTS}
    for v in verdicts:
        summary[v["verdict"]] += 1
    return {
        "schema": SCHEMA,
        "generated_at": now,
        "executes_nothing": True,
        "suggestion_only": True,
        "parameters": {
            "min_samples": min_samples,
            "recent_days": recent_days,
            "baseline_days": baseline_days,
            "watch_threshold": watch,
            "drop_threshold": drop,
            "severe_threshold": severe,
        },
        "summary": summary,
        "ignored_buckets": ignored_buckets,
        "verdicts": verdicts,
        "suggested_order": suggested_order,
    }


def load_history(path) -> dict:
    """Read and shape-check one quality-history JSON file (read-only)."""
    p = Path(path)
    try:
        with p.open("rb") as fh:
            raw = fh.read(MAX_HISTORY_BYTES + 1)
    except OSError as exc:
        raise RegressionWatchError(f"cannot read {p}: {exc}") from exc
    if len(raw) > MAX_HISTORY_BYTES:
        raise RegressionWatchError(f"{p}: file exceeds {MAX_HISTORY_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RegressionWatchError(f"{p}: invalid JSON: {exc}") from exc
    _scores_of(data)  # shape-check now so CLI errors are about the file
    return data


def _safe(text) -> str:
    # Model/category names come from a file: keep control characters
    # (newlines, terminal escapes) out of the human report.
    return "".join(ch if ch.isprintable() else "?" for ch in str(text))


def _render(report) -> str:
    lines = [
        "Regression watch (suggestion only; executes nothing)",
        "summary: " + (", ".join(
            f"{k}={v}" for k, v in report["summary"].items() if v) or "no buckets"),
    ]
    for v in report["verdicts"]:
        lines.append(
            f"{v['verdict']:<18} {_safe(v['model'])} [{_safe(v['category'])}] "
            f"baseline={v['baseline']['mean']} recent={v['recent']['mean']} "
            f"-> {v['suggested_action']}")
    if report["suggested_order"]:
        lines.append("suggested rollback/quarantine order:")
        for entry in report["suggested_order"]:
            lines.append(
                f"  {entry['rank']}. {_safe(entry['model'])} "
                f"[{_safe(entry['category'])}] "
                f"{entry['suggested_action']} (drop {entry['drop']})")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="regression_watch",
        description="Offline per-model/category degradation verdicts "
                    "from quality history. Executes nothing.")
    parser.add_argument("history", help="quality history JSON (QualityStore format)")
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds to treat as now (default: wall clock)")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--recent-days", type=float, default=7.0)
    parser.add_argument("--baseline-days", type=float, default=28.0)
    parser.add_argument("--watch-threshold", type=float, default=0.10)
    parser.add_argument("--drop-threshold", type=float, default=0.20)
    parser.add_argument("--severe-threshold", type=float, default=0.40)
    args = parser.parse_args(argv)
    try:
        report = analyse(
            load_history(args.history), now=args.now,
            min_samples=args.min_samples, recent_days=args.recent_days,
            baseline_days=args.baseline_days,
            watch_threshold=args.watch_threshold,
            drop_threshold=args.drop_threshold,
            severe_threshold=args.severe_threshold)
    except RegressionWatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
