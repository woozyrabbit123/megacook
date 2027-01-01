"""Offline A/B test analysis over recorded quality/evalset results.

megacook already records graded outcomes -- ``quality`` score events and
``evalset``/``run_eval`` result rows -- but nothing answers the operator
question those records exist for: "arm A looks better than arm B, is that
real, and may I switch?"  Eyeballing two pass rates crowns noise.  This
module is that missing read-only step: recorded results in, per-arm
success/latency plus a guarded winner/hold verdict out.

Invariants:
- Executes nothing.  No model calls, no subprocess, no network, no file
  writes; the CLI only reads the file (or stdin) it is handed.  Every
  safety gate (kill switch, £0 wall, sendguard, leases, yes-gate) is
  untouched because nothing here can route, admit, or spend.
- £0 fail-closed: an arm with any paid signal (``paid: true``,
  ``free: false``, a positive ``cost*``/``price*`` field, a paid
  tier/plan) is excluded from the verdict, and so is an arm whose cost
  cannot be verified (NaN/inf/negative/string/bool cost).  Excluded arms
  are listed with the reason, never silently dropped.
- Thin samples are inconclusive: both compared arms need at least
  ``min_samples`` trials, the success-rate gap must clear ``min_effect``,
  and a two-sided two-proportion z-test must pass at ``alpha``
  (Bonferroni-divided when more than two arms compete, since picking the
  best of many inflates false winners).  Anything else is ``hold``.
- Latency is reported per arm but never crowns a winner on its own: a
  faster arm with tied success is a tie, not a promotion.
- Deterministic: arms are sorted, percentiles are nearest-rank, and the
  report does not depend on input record order.  Each record is one
  trial; de-duplicating repeated trials is the caller's job.

Accepted input shapes (all plain recorded data):
- a list of records, or ``{"results": [...]}`` / ``{"records": [...]}``;
- a quality-store dict ``{"scores": {model: {category: [events]}}}``;
- each record names its arm via ``arm``/``model``/``variant``/``label``
  and its outcome via ``passed``/``success``/``ok`` (bool), ``status``
  (passed/failed/error/skipped...), or ``score`` in [0, 1] (fractional
  scores count fractionally).  Latency comes from ``latency_seconds``
  (or ``latency_s``/``duration_seconds``/``elapsed_seconds``, or
  ``latency_ms``).  ``skipped*`` records are counted, not trialled.

Usage:
    python3 -m megacook.ab_test_flow results.jsonl --json
    python3 -m megacook.ab_test_flow - --min-samples 50 < results.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

DEFAULT_MIN_SAMPLES = 30
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_EFFECT = 0.05
MAX_RECORDS = 1_000_000
MAX_ARM_CHARS = 200
MAX_LATENCY_SECONDS = 86_400.0

_ARM_KEYS = ("arm", "model", "variant", "label")
_BOOL_KEYS = ("passed", "success", "ok")
_LATENCY_SECONDS_KEYS = ("latency_seconds", "latency_s",
                         "duration_seconds", "elapsed_seconds")
_COST_KEYS = ("cost", "cost_gbp", "cost_usd", "cost_eur",
              "price", "price_gbp", "price_usd", "price_eur")
_PAID_WORDS = {"paid", "premium", "pro", "commercial", "metered"}
_PASS_STATUSES = {"passed", "pass", "success", "succeeded", "ok"}
_FAIL_STATUSES = {"failed", "fail", "failure", "error", "errored", "timeout"}


class ABTestError(ValueError):
    """Raised when the payload or analysis parameters are invalid."""


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _arm_name(record) -> str | None:
    for key in _ARM_KEYS:
        value = record.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        name = value.strip()
        if not name or len(name) > MAX_ARM_CHARS or any(
                ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
            return None
        return name
    return None


def _paid_signal(record) -> str | None:
    """'paid', 'unverifiable_cost', or None (provably not paid)."""
    if record.get("paid") is True or record.get("free") is False:
        return "paid"
    for key in ("tier", "plan", "billing"):
        value = record.get(key)
        if isinstance(value, str) and value.strip().lower() in _PAID_WORDS:
            return "paid"
    for key in _COST_KEYS:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if not _is_number(value) or value < 0:
            # A cost we cannot read is a cost we cannot prove is £0.
            return "unverifiable_cost"
        if value > 0:
            return "paid"
    return None


def _outcome(record):
    """(kind, value): kind in trial/skipped/invalid; value = success 0..1."""
    for key in _BOOL_KEYS:
        if key in record and record[key] is not None:
            if isinstance(record[key], bool):
                return "trial", 1.0 if record[key] else 0.0
            return "invalid", None
    status = record.get("status")
    if status is not None:
        if not isinstance(status, str):
            return "invalid", None
        word = status.strip().lower()
        if word in _PASS_STATUSES:
            return "trial", 1.0
        if word in _FAIL_STATUSES:
            return "trial", 0.0
        if word.startswith("skipped") or word == "skip":
            return "skipped", None
        return "invalid", None
    if "score" in record and record["score"] is not None:
        score = record["score"]
        if _is_number(score) and 0.0 <= score <= 1.0:
            return "trial", float(score)
        return "invalid", None
    return "invalid", None


def _latency(record):
    """(seconds|None, invalid: bool).  A bad latency drops the value,
    never the trial, and never poisons the arm's averages."""
    for key in _LATENCY_SECONDS_KEYS:
        if key in record and record[key] is not None:
            value = record[key]
            if _is_number(value) and 0.0 <= value <= MAX_LATENCY_SECONDS:
                return float(value), False
            return None, True
    if "latency_ms" in record and record["latency_ms"] is not None:
        value = record["latency_ms"]
        if _is_number(value) and 0.0 <= value <= MAX_LATENCY_SECONDS * 1000:
            return float(value) / 1000.0, False
        return None, True
    return None, False


def _flatten(payload) -> list:
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("results"), list):
            records = payload["results"]
        elif isinstance(payload.get("records"), list):
            records = payload["records"]
        elif isinstance(payload.get("scores"), dict):
            records = []
            for model in sorted(payload["scores"]):
                by_category = payload["scores"][model]
                if not isinstance(by_category, dict):
                    raise ABTestError(f"scores[{model!r}] must be an object")
                for category in sorted(by_category):
                    events = by_category[category]
                    if not isinstance(events, list):
                        raise ABTestError(
                            f"scores[{model!r}][{category!r}] must be a list")
                    for event in events:
                        if not isinstance(event, dict):
                            raise ABTestError("quality events must be objects")
                        # Store keys win: an event must not spoof its arm.
                        records.append({**event, "arm": model,
                                        "category": category})
        else:
            raise ABTestError(
                "payload must be a list of records, {'results': [...]}, "
                "{'records': [...]}, or a quality store {'scores': {...}}")
    else:
        raise ABTestError("payload must be a list or object of recorded results")
    if len(records) > MAX_RECORDS:
        raise ABTestError(f"too many records: {len(records)} > {MAX_RECORDS}")
    return records


def _percentile(sorted_values, pct):
    # Nearest-rank: deterministic, no interpolation surprises.
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_values)))
    return sorted_values[rank - 1]


def _wilson(successes, samples, alpha):
    if samples == 0:
        return None
    z = statistics.NormalDist().inv_cdf(1.0 - alpha / 2.0)
    rate = successes / samples
    denom = 1.0 + z * z / samples
    centre = (rate + z * z / (2 * samples)) / denom
    half = z * math.sqrt(rate * (1 - rate) / samples
                         + z * z / (4 * samples * samples)) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _arm_report(name, bucket, alpha):
    samples = bucket["samples"]
    successes = bucket["successes"]
    latencies = sorted(bucket["latencies"])
    latency = None
    if latencies:
        latency = {
            "count": len(latencies),
            "mean": round(sum(latencies) / len(latencies), 6),
            "p50": round(_percentile(latencies, 50), 6),
            "p95": round(_percentile(latencies, 95), 6),
            "min": round(latencies[0], 6),
            "max": round(latencies[-1], 6),
        }
    return {
        "arm": name,
        "samples": samples,
        "successes": round(successes, 6),
        "failures": round(samples - successes, 6),
        "success_rate": round(successes / samples, 6) if samples else None,
        "success_rate_ci": _wilson(successes, samples, alpha),
        "latency_seconds": latency,
        "invalid_latencies": bucket["invalid_latencies"],
        "skipped": bucket["skipped"],
        "by_category": dict(sorted(bucket["by_category"].items())),
    }


def _compare(leader, runner_up, *, min_samples, alpha, min_effect, arms):
    """Verdict for the top two arms; returns (verdict, reason, comparison)."""
    n1, n2 = leader["samples"], runner_up["samples"]
    comparison = {
        "leader": leader["arm"],
        "runner_up": runner_up["arm"],
        "difference": None,
        "relative_lift": None,
        "z": None,
        "p_value": None,
        "effective_alpha": round(alpha / max(1, arms - 1), 10),
    }
    effective_alpha = alpha / max(1, arms - 1)  # decide unrounded
    if n1 < min_samples or n2 < min_samples:
        return "hold", "insufficient_samples", comparison
    p1 = leader["successes"] / n1
    p2 = runner_up["successes"] / n2
    difference = p1 - p2
    comparison["difference"] = round(difference, 6)
    comparison["relative_lift"] = (
        round(difference / p2, 6) if p2 > 0 else None)
    if difference == 0.0:
        comparison["z"] = 0.0
        comparison["p_value"] = 1.0
        return "hold", "tie", comparison
    pooled = (leader["successes"] + runner_up["successes"]) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0.0:  # both arms all-pass or all-fail: already a tie above
        comparison["z"] = 0.0
        comparison["p_value"] = 1.0
        return "hold", "tie", comparison
    z = difference / se
    p_value = math.erfc(abs(z) / math.sqrt(2.0))  # two-sided
    comparison["z"] = round(z, 6)
    comparison["p_value"] = round(p_value, 10)
    if p_value >= effective_alpha:
        return "hold", "not_significant", comparison
    if difference < min_effect:
        return "hold", "effect_too_small", comparison
    return "winner", "significant", comparison


def analyse(payload, *, min_samples=DEFAULT_MIN_SAMPLES,
            alpha=DEFAULT_ALPHA, min_effect=DEFAULT_MIN_EFFECT):
    """Analyse recorded A/B results; returns a strict-JSON-able report."""
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) \
            or min_samples < 1:
        raise ABTestError("min_samples must be a positive integer")
    if not _is_number(alpha) or not 0.0 < alpha < 1.0:
        raise ABTestError("alpha must be a number in (0, 1)")
    if not _is_number(min_effect) or not 0.0 <= min_effect <= 1.0:
        raise ABTestError("min_effect must be a number in [0, 1]")

    records = _flatten(payload)
    # Pass 1: exclusion.  One paid/unverifiable record poisons the whole
    # arm (its other trials may have been bought too).  Deciding this
    # before counting anything keeps the report input-order independent.
    excluded: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        name = _arm_name(record)
        if name is None:
            continue
        entry = excluded.setdefault(name, {"arm": name, "reason": None,
                                           "records": 0})
        entry["records"] += 1
        signal = _paid_signal(record)
        if signal == "paid" or (signal and entry["reason"] is None):
            entry["reason"] = signal
    excluded = {n: e for n, e in excluded.items() if e["reason"] is not None}

    buckets: dict[str, dict] = {}
    rejected = 0
    for record in records:
        if not isinstance(record, dict):
            rejected += 1
            continue
        name = _arm_name(record)
        if name is None:
            rejected += 1
            continue
        if name in excluded:
            continue
        bucket = buckets.setdefault(name, {
            "samples": 0, "successes": 0.0, "latencies": [],
            "invalid_latencies": 0, "skipped": 0, "by_category": {}})
        kind, value = _outcome(record)
        if kind == "invalid":
            rejected += 1
            continue
        if kind == "skipped":
            bucket["skipped"] += 1
            continue
        bucket["samples"] += 1
        bucket["successes"] += value
        category = record.get("category")
        if isinstance(category, str) and category.strip():
            cat = category.strip()[:MAX_ARM_CHARS]
            bucket["by_category"][cat] = bucket["by_category"].get(cat, 0) + 1
        seconds, invalid = _latency(record)
        if invalid:
            bucket["invalid_latencies"] += 1
        elif seconds is not None:
            bucket["latencies"].append(seconds)

    arms = [_arm_report(name, buckets[name], alpha) for name in sorted(buckets)]
    report = {
        "verdict": "hold",
        "winner": None,
        "conclusive": False,
        "reason": "no_eligible_arms",
        "arms": arms,
        "excluded_arms": [excluded[name] for name in sorted(excluded)],
        "comparison": None,
        "rejected_records": rejected,
        "parameters": {"min_samples": min_samples, "alpha": alpha,
                       "min_effect": min_effect},
    }
    if len(arms) == 1:
        report["reason"] = "single_arm"
        return report
    if len(arms) < 2:
        return report
    # Rank on exact (unrounded) rates from the buckets.
    exact = [{"arm": name, "samples": b["samples"],
              "successes": b["successes"]} for name, b in buckets.items()]
    ranked = sorted(
        exact,
        key=lambda r: (-(r["successes"] / r["samples"] if r["samples"]
                         else -1.0), -r["samples"], r["arm"]))
    leader, runner_up = ranked[0], ranked[1]
    verdict, reason, comparison = _compare(
        leader, runner_up, min_samples=min_samples, alpha=alpha,
        min_effect=min_effect, arms=len(arms))
    report["comparison"] = comparison
    report["reason"] = reason
    if verdict == "winner":
        report["verdict"] = "winner"
        report["winner"] = leader["arm"]
        report["conclusive"] = True
    return report


def _reject_constant(value):
    raise ABTestError(f"non-finite JSON constant {value!r} is not allowed")


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ABTestError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _strict_loads(text):
    return json.loads(text, parse_constant=_reject_constant,
                      object_pairs_hook=_no_duplicate_keys)


def load_records(text):
    """Parse JSON or JSONL recorded results, strictly.

    NaN/Infinity constants and duplicate keys are refused rather than
    silently reinterpreted: a recorded result that cannot be read
    exactly cannot be trusted to prove an arm is free or better.
    """
    if not isinstance(text, str):
        raise ABTestError("input must be text")
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return _strict_loads(stripped)
    except ABTestError:
        raise
    except json.JSONDecodeError:
        pass
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(_strict_loads(line))
        except ABTestError:
            raise
        except json.JSONDecodeError as exc:
            raise ABTestError(f"line {lineno}: invalid JSON: {exc}") from exc
    if not rows:
        raise ABTestError("input is neither JSON nor JSONL recorded results")
    return rows


def _format_text(report):
    lines = []
    for arm in report["arms"]:
        rate = ("n/a" if arm["success_rate"] is None
                else f"{arm['success_rate']:.1%}")
        latency = arm["latency_seconds"]
        p50 = f"{latency['p50']:.3f}s" if latency else "n/a"
        lines.append(f"{arm['arm']}: n={arm['samples']} success={rate} "
                     f"p50_latency={p50} skipped={arm['skipped']}")
    for entry in report["excluded_arms"]:
        lines.append(f"{entry['arm']}: EXCLUDED ({entry['reason']}, "
                     f"{entry['records']} records)")
    if report["verdict"] == "winner":
        lines.append(f"winner: {report['winner']} ({report['reason']})")
    else:
        lines.append(f"hold: inconclusive ({report['reason']})")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ab_test_flow",
        description="Offline A/B analysis of recorded quality/evalset results")
    parser.add_argument("path", help="JSON/JSONL results file, or - for stdin")
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--min-effect", type=float, default=DEFAULT_MIN_EFFECT)
    args = parser.parse_args(argv)
    try:
        text = (sys.stdin.read() if args.path == "-"
                else Path(args.path).read_text(encoding="utf-8"))
        report = analyse(load_records(text), min_samples=args.min_samples,
                         alpha=args.alpha, min_effect=args.min_effect)
    except (ABTestError, OSError, UnicodeDecodeError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(_format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
