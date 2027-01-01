"""Offline anomaly detection over the store's usage/latency/error series.

Reads the megacook SQLite store strictly read-only and buckets each model's
events/usage into fixed time windows, producing three series per model:
mean latency, error rate and total tokens. Each series is scored with a
robust modified z-score (median / MAD), which a single huge outlier cannot
inflate the way it inflates a mean/stddev score. Series with too few
buckets are reported as inconclusive rather than guessed at.

Anomalies carry a severity and a likely scope inferred from how widely the
same metric spiked in the same bucket: one model -> "model", most models of
one provider -> "provider", most providers -> "rig". Any row carrying a
positive cost/paid marker (if such a column exists) is flagged critical:
this rig is £0, so a paid row is an anomaly by definition.

Executes nothing, sends nothing, spends nothing: pure local analysis.
Linux only, no new dependencies.

    python -m megacook.anomaly_detection_flow --db PATH [--json]
        [--bucket-seconds 3600] [--min-samples 8] [--threshold 3.5]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
import sys
import urllib.request

MAX_ROWS = 200_000          # most-recent rows read per table
MAX_ANOMALIES = 500
Z_CAP = 999.0
# A bucket's error rate from 1-2 events is noise (0% or 100%); require a
# minimum denominator before the bucket enters the error-rate series.
MIN_ERROR_BUCKET_EVENTS = 3
MAX_LATENCY_SECONDS = 7 * 86400.0
MAX_TOKENS_PER_ROW = 10 ** 12
MAX_MODEL_LEN = 200
PAID_COLUMNS = ("cost_usd", "cost_gbp", "cost", "price_usd", "price", "paid")
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2}


def _finite_number(value):
    """float(value) if a real finite number (not bool/str), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def robust_zscores(values):
    """Modified z-scores: 0.6745 * (x - median) / MAD.

    MAD is zero for a constant series (or one where over half the points
    equal the median, e.g. error rates pinned at 0). Falling back to the
    mean absolute deviation keeps a lone outlier in an otherwise constant
    series detectable without flagging the constant points themselves.
    All-equal series score 0. Scores are capped so output stays finite.
    Raises ValueError on non-numeric / non-finite / bool input.
    """
    vals = []
    for v in values:
        number = _finite_number(v)
        if number is None:
            raise ValueError(f"non-finite or non-numeric value {v!r}")
        vals.append(number)
    if not vals:
        return []
    median = statistics.median(vals)
    deviations = [abs(v - median) for v in vals]
    scale = statistics.median(deviations)
    if scale == 0:
        scale = statistics.fmean(deviations)
    if scale == 0:
        return [0.0] * len(vals)
    return [max(-Z_CAP, min(Z_CAP, 0.6745 * (v - median) / scale))
            for v in vals]


def _severity(abs_z):
    if abs_z >= 10:
        return "critical"
    if abs_z >= 6:
        return "high"
    return "medium"


def _validate(bucket_seconds, min_samples, threshold):
    if _finite_number(bucket_seconds) is None or bucket_seconds <= 0:
        raise ValueError("bucket_seconds must be a positive finite number")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) \
            or min_samples < 3:
        raise ValueError("min_samples must be an integer >= 3")
    if _finite_number(threshold) is None or threshold <= 0:
        raise ValueError("threshold must be a positive finite number")


def _table_columns(db, table):
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def _read_rows(db, table, wanted):
    """Rows (newest MAX_ROWS, chronological) for columns that exist."""
    columns = _table_columns(db, table)
    if not columns:
        return [], columns
    present = [c for c in wanted if c in columns]
    if "model" not in present or "ts" not in present:
        return [], columns
    rows = db.execute(
        f"SELECT {', '.join(present)} FROM {table} ORDER BY ts DESC LIMIT ?",
        (MAX_ROWS,)).fetchall()
    rows.reverse()
    return [dict(zip(present, row)) for row in rows], columns


def _provider_of(model):
    return model.split("/", 1)[0] if "/" in model else model


def analyze_store(db_path, bucket_seconds=3600, min_samples=8, threshold=3.5):
    """Analyse the store at db_path (read-only). Returns a JSON-safe dict."""
    _validate(bucket_seconds, min_samples, threshold)
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"no store database at {db_path!r}")
    db = sqlite3.connect(
            "file:" + urllib.request.pathname2url(os.path.abspath(db_path))
            + "?mode=ro", uri=True)
    try:
        events, _ = _read_rows(
            db, "events", ("model", "ts", "success", "latency", *PAID_COLUMNS))
        usage, _ = _read_rows(
            db, "usage", ("model", "ts", "success", "total_tokens", *PAID_COLUMNS))
    except sqlite3.Error as exc:
        raise ValueError(f"cannot read store database: {exc}") from exc
    finally:
        db.close()

    invalid = 0
    paid = []          # paid-row anomalies, filled during the row scan
    # buckets[model][bucket_start] = aggregate dict
    buckets = {}

    def bucket_for(model, ts):
        start = math.floor(ts / bucket_seconds) * bucket_seconds
        per_model = buckets.setdefault(model, {})
        return start, per_model.setdefault(
            start, {"latency_sum": 0.0, "events": 0, "errors": 0, "tokens": None})

    def scan_paid(row, table):
        for column in PAID_COLUMNS:
            if column not in row:
                continue
            value = _finite_number(row[column])
            if value is not None and value > 0:
                model = row.get("model") if isinstance(row.get("model"), str) else ""
                ts = _finite_number(row.get("ts"))
                paid.append({
                    "kind": "paid_row", "metric": column, "model": model,
                    "provider": _provider_of(model) if model else "",
                    "bucket_start": ts, "value": value, "median": 0.0,
                    "z_score": Z_CAP, "direction": "up",
                    "severity": "critical", "likely_scope": "model",
                    "table": table,
                })
                return

    for row in events:
        scan_paid(row, "events")
        model, ts = row.get("model"), _finite_number(row.get("ts"))
        latency = _finite_number(row.get("latency"))
        success = row.get("success")
        if not isinstance(model, str) or not model \
                or len(model) > MAX_MODEL_LEN or ts is None \
                or latency is None or latency < 0 or latency > MAX_LATENCY_SECONDS \
                or isinstance(success, bool) or success not in (0, 1):
            invalid += 1
            continue
        _, agg = bucket_for(model, ts)
        agg["latency_sum"] += latency
        agg["events"] += 1
        agg["errors"] += 0 if success else 1

    for row in usage:
        scan_paid(row, "usage")
        model, ts = row.get("model"), _finite_number(row.get("ts"))
        tokens = _finite_number(row.get("total_tokens"))
        if not isinstance(model, str) or not model \
                or len(model) > MAX_MODEL_LEN or ts is None \
                or tokens is None or tokens < 0 or tokens > MAX_TOKENS_PER_ROW:
            invalid += 1
            continue
        _, agg = bucket_for(model, ts)
        agg["tokens"] = (agg["tokens"] or 0.0) + tokens

    # Build per-model series and score them.
    anomalies = []
    inconclusive = []
    series_examined = 0
    models_by_provider = {}
    for model in buckets:
        models_by_provider.setdefault(_provider_of(model), set()).add(model)

    for model in sorted(buckets):
        per_bucket = sorted(buckets[model].items())
        series = {
            "latency_seconds": [(start, agg["latency_sum"] / agg["events"])
                                for start, agg in per_bucket if agg["events"]],
            "error_rate": [(start, agg["errors"] / agg["events"])
                           for start, agg in per_bucket
                           if agg["events"] >= MIN_ERROR_BUCKET_EVENTS],
            "total_tokens": [(start, agg["tokens"])
                             for start, agg in per_bucket
                             if agg["tokens"] is not None],
        }
        for metric, points in series.items():
            if not points:
                continue
            series_examined += 1
            if len(points) < min_samples:
                inconclusive.append({
                    "model": model, "provider": _provider_of(model),
                    "metric": metric, "samples": len(points),
                    "min_samples": min_samples, "reason": "thin_series",
                })
                continue
            values = [value for _, value in points]
            median = statistics.median(values)
            for (start, value), z in zip(points, robust_zscores(values)):
                if abs(z) >= threshold:
                    anomalies.append({
                        "kind": "series_anomaly", "metric": metric,
                        "model": model, "provider": _provider_of(model),
                        "bucket_start": start, "value": round(value, 6),
                        "median": round(median, 6), "z_score": round(z, 3),
                        "direction": "up" if z > 0 else "down",
                        "severity": _severity(abs(z)),
                        "likely_scope": "model",  # refined below
                        "samples": len(points),
                    })

    # Likely scope: how widely did the same metric spike in the same bucket?
    groups = {}
    for anomaly in anomalies:
        key = (anomaly["metric"], anomaly["bucket_start"], anomaly["direction"])
        groups.setdefault(key, []).append(anomaly)
    total_providers = len(models_by_provider)
    for group in groups.values():
        providers_hit = {a["provider"] for a in group}
        if len(providers_hit) >= 2 and len(providers_hit) * 2 >= total_providers:
            scope = "rig"
            for anomaly in group:
                anomaly["likely_scope"] = scope
            continue
        for anomaly in group:
            siblings = models_by_provider.get(anomaly["provider"], set())
            hit = {a["model"] for a in group
                   if a["provider"] == anomaly["provider"]}
            if len(hit) >= 2 and len(hit) * 2 >= len(siblings):
                anomaly["likely_scope"] = "provider"

    anomalies = paid + anomalies
    anomalies.sort(key=lambda a: (_SEVERITY_RANK[a["severity"]],
                                  -abs(a["z_score"]), a["model"], a["metric"]))
    truncated = len(anomalies) > MAX_ANOMALIES
    return {
        "db": str(db_path),
        "bucket_seconds": bucket_seconds,
        "min_samples": min_samples,
        "threshold": threshold,
        "executes_nothing": True,
        "spend_gbp": 0,
        "series_examined": series_examined,
        "models": sorted(buckets),
        "invalid_rows": invalid,
        "rows_truncated": len(events) >= MAX_ROWS or len(usage) >= MAX_ROWS,
        "paid_rows": len(paid),
        "inconclusive": inconclusive,
        "anomalies": anomalies[:MAX_ANOMALIES],
        "anomalies_truncated": truncated,
        "summary": {
            "anomalies": len(anomalies),
            "critical": sum(1 for a in anomalies if a["severity"] == "critical"),
            "high": sum(1 for a in anomalies if a["severity"] == "high"),
            "medium": sum(1 for a in anomalies if a["severity"] == "medium"),
            "inconclusive_series": len(inconclusive),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="anomaly_detection_flow",
        description="Offline anomaly detection over store usage/latency/error "
                    "series (read-only, executes nothing, £0).")
    parser.add_argument("--db", required=True, help="path to the store SQLite db")
    parser.add_argument("--bucket-seconds", type=float, default=3600)
    parser.add_argument("--min-samples", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=3.5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = analyze_store(args.db, bucket_seconds=args.bucket_seconds,
                               min_samples=args.min_samples,
                               threshold=args.threshold)
    except (FileNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        s = report["summary"]
        print(f"{s['anomalies']} anomalies ({s['critical']} critical, "
              f"{s['high']} high, {s['medium']} medium), "
              f"{s['inconclusive_series']} inconclusive series, "
              f"{report['invalid_rows']} invalid rows, "
              f"{report['paid_rows']} paid rows")
        for a in report["anomalies"]:
            print(f"[{a['severity']}] {a['model']} {a['metric']}={a['value']} "
                  f"(median {a['median']}, z={a['z_score']}, {a['direction']}, "
                  f"scope={a['likely_scope']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
