#!/usr/bin/env python3
"""Decision gate for vibe-coding eval results (eval/results.jsonl).

The directive's rule:

    Run before and after every megacook change.
    Keep it only if pass rate rises, or holds while time or tokens drop;
    otherwise revert.

Two modes:

  change mode   compare.py --before LABEL --after LABEL [--results PATH]
                exit 0 = KEEP, 1 = REVERT, 2 = INVALID (not comparable)

  variant mode  compare.py --a LABEL --b LABEL [--results PATH]
                (benchmarking two routing/provider variants against the same suite)
                exit 0 = PREFER_A or TIE, 1 = PREFER_B, 2 = INVALID

Notes on honesty:
  * A label that has no token measurement in any row leaves `tokens_comparable`
    false; the decision then rests on pass rate and time only and the reason
    string says so.
  * Time and token drops must exceed --tol (default 2% relative) to count as a
    drop, so wall-clock noise does not flip a verdict.
  * Labels must have been produced by the same suite (suite_sha256) over the
    same task set; otherwise INVALID.
  * Malformed input fails closed: non-finite/out-of-range metrics, a missing
    or empty suite_sha256, unequal reps, or a --tol outside [0, 1) are
    INVALID (exit 2), never KEEP and never a traceback. Metric validation
    covers the two compared blocks; other labels' rows only need to be
    structurally sound (JSON object with a string run_id) so legacy rows do
    not poison the gate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent

MAX_LINE_CHARS = 8 * 1024 * 1024
MAX_ROWS = 2_000_000
MAX_PROBLEMS = 20
MAX_METRIC = 1e12  # time_s / tokens.total ceiling; keeps means finite
MAX_COUNT = 10**9  # checks/tests passed/total ceiling


class InvalidInput(Exception):
    """Malformed results input; the gate verdict is INVALID (exit 2)."""


def load_rows(path: Path):
    rows = []
    try:
        with path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                if len(line) > MAX_LINE_CHARS:
                    raise InvalidInput(f"{path}:{i}: row exceeds {MAX_LINE_CHARS} chars")
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception as e:
                    raise InvalidInput(f"{path}:{i}: invalid JSON: {e}")
                if not isinstance(row, dict):
                    raise InvalidInput(f"{path}:{i}: row is not a JSON object")
                if not isinstance(row.get("run_id"), str) or not row["run_id"]:
                    raise InvalidInput(f"{path}:{i}: row has no string run_id")
                rows.append(row)
                if len(rows) > MAX_ROWS:
                    raise InvalidInput(f"{path}: more than {MAX_ROWS} rows")
    except (OSError, UnicodeDecodeError) as e:
        raise InvalidInput(f"{path}: cannot read results: {e}")
    return rows


def _is_number(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # int too large to convert to float
        return False


def _is_count(v):
    return _is_number(v) and float(v).is_integer() and 0 <= v <= MAX_COUNT


def validate_block(rows, label):
    """Problems with one compared block; empty list means well-formed."""
    problems = []

    def bad(msg):
        if len(problems) < MAX_PROBLEMS:
            problems.append(f"{label}: {msg}")

    suites = set()
    reps = {}
    for n, r in enumerate(rows, 1):
        where = f"row {n}"
        tid = r.get("task_id")
        if not isinstance(tid, str) or not tid:
            bad(f"{where}: task_id is not a non-empty string")
        else:
            reps[tid] = reps.get(tid, 0) + 1
            where = f"task {tid}"
        sha = r.get("suite_sha256")
        if not isinstance(sha, str) or not sha:
            bad(f"{where}: suite_sha256 missing or not a non-empty string")
        else:
            suites.add(sha)
        if not isinstance(r.get("pass"), bool):
            bad(f"{where}: pass is not a bool")
        pr = r.get("pass_rate")
        if not _is_number(pr) or not 0.0 <= pr <= 1.0:
            bad(f"{where}: pass_rate {pr!r} is not finite in [0, 1]")
        t = r.get("time_s")
        if t is not None and (not _is_number(t) or not 0 <= t <= MAX_METRIC):
            bad(f"{where}: time_s {t!r} is not finite in [0, {MAX_METRIC:g}]")
        tok = r.get("tokens")
        if tok is not None:
            if (
                not isinstance(tok, dict)
                or not _is_number(tok.get("total"))
                or not 0 <= tok["total"] <= MAX_METRIC
            ):
                bad(f"{where}: tokens.total is not finite in [0, {MAX_METRIC:g}]")
        rep = r.get("rep")
        if rep is not None and not (_is_count(rep) and rep >= 1):
            bad(f"{where}: rep {rep!r} is not a positive integer")
        for field in ("checks", "tests"):
            v = r.get(field)
            if v is None:
                continue
            if (
                not isinstance(v, dict)
                or not _is_count(v.get("passed"))
                or not _is_count(v.get("total"))
                or v["passed"] > v["total"]
            ):
                bad(f"{where}: {field} is not {{passed, total}} counts with passed <= total")
        for field in ("failing_checks", "errors"):
            v = r.get(field)
            if v is not None and (
                not isinstance(v, list) or not all(isinstance(x, str) for x in v)
            ):
                bad(f"{where}: {field} is not a list of strings")
    if len(suites) > 1:
        bad(f"rows span {len(suites)} different suite_sha256 values")
    if len(set(reps.values())) > 1:
        bad(f"unequal reps per task: {dict(sorted(reps.items()))}")
    return problems


def valid_tol(tol):
    return _is_number(tol) and 0.0 <= tol < 1.0


def latest_block(rows, label):
    """Rows belonging to the most recent contiguous block with this run_id."""
    idx = [i for i, r in enumerate(rows) if r.get("run_id") == label]
    if not idx:
        return []
    blocks = []
    cur = [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            blocks.append(cur)
            cur = [i]
    blocks.append(cur)
    return [rows[i] for i in blocks[-1]]


def aggregate(rows):
    tasks = {}
    for r in rows:
        tasks.setdefault(r["task_id"], []).append(r)

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    per_task = []
    for tid in sorted(tasks):
        rs = tasks[tid]
        per_task.append(
            {
                "task_id": tid,
                "kind": rs[0].get("kind"),
                "reps": len(rs),
                "pass": all(bool(r.get("pass")) for r in rs),
                "pass_rate": mean([r.get("pass_rate") for r in rs]),
                "time_s": mean([r.get("time_s") for r in rs]),
                "tokens": mean([(r.get("tokens") or {}).get("total") if r.get("tokens") else None for r in rs]),
                "checks": mean([(r.get("checks") or {}).get("passed", 0) / max(1, (r.get("checks") or {}).get("total", 0)) for r in rs]),
                "tests": mean([(r.get("tests") or {}).get("passed", 0) / max(1, (r.get("tests") or {}).get("total", 0)) for r in rs]),
                "failing": sorted({fc for r in rs for fc in (r.get("failing_checks") or [])}),
                "errors": sorted({e for r in rs for e in (r.get("errors") or [])}),
            }
        )
    n = len(rows)
    reps = max({pt["reps"] for pt in per_task}, default=1)
    tokens_missing = sum(1 for r in rows if not (r.get("tokens") and (r.get("tokens") or {}).get("total") is not None))
    return {
        "run_id": rows[0]["run_id"] if rows else None,
        "rows": n,
        "reps": reps,
        "suite_sha256": rows[0].get("suite_sha256") if rows else None,
        "builder": rows[0].get("builder") if rows else None,
        "subject_ref": rows[0].get("subject_ref") if rows else None,
        "ts_first": rows[0].get("ts") if rows else None,
        "ts_last": rows[-1].get("ts") if rows else None,
        "tasks": [pt["task_id"] for pt in per_task],
        "reps_by_task": {pt["task_id"]: pt["reps"] for pt in per_task},
        "per_task": per_task,
        "tasks_passed": sum(1 for pt in per_task if pt["pass"]),
        "tasks_total": len(per_task),
        "pass_rate": mean([pt["pass_rate"] for pt in per_task]),
        "checks_rate": mean([pt["checks"] for pt in per_task]),
        "tests_rate": mean([pt["tests"] for pt in per_task]),
        "time_s": mean([pt["time_s"] for pt in per_task]),
        "tokens_per_run": round(sum(pt["tokens"] or 0 for pt in per_task), 3),
        "tokens_missing_rows": tokens_missing,
        "tokens_comparable": tokens_missing == 0 and sum(1 for r in rows if (r.get("tokens") or {}).get("total")) > 0,
        "rows_with_errors": sum(1 for r in rows if r.get("errors")),
    }


def rel_delta(after, before):
    if after is None or before is None:
        return None
    if before == 0:
        return None if after == 0 else float("inf")
    return (after - before) / before


def compare_common(a, b):
    """Return list of comparability problems for two aggregates."""
    problems = []
    if not a["rows"] or not b["rows"]:
        problems.append("a label has no rows")
        return problems
    if not a["suite_sha256"] or not b["suite_sha256"]:
        problems.append("suite_sha256 missing on one or both sides")
    elif a["suite_sha256"] != b["suite_sha256"]:
        problems.append(f"suite_sha256 differs: {a['suite_sha256']} vs {b['suite_sha256']}")
    if set(a["tasks"]) != set(b["tasks"]):
        only_a = sorted(set(a["tasks"]) - set(b["tasks"]))
        only_b = sorted(set(b["tasks"]) - set(a["tasks"]))
        problems.append(f"task sets differ (only in first: {only_a}; only in second: {only_b})")
    elif a["reps_by_task"] != b["reps_by_task"]:
        problems.append(
            f"reps per task differ: {a['reps_by_task']} vs {b['reps_by_task']}"
        )
    return problems


def decide_change(before, after, tol):
    eps = 1e-9
    reasons = []
    d = {
        "pass_rate": round((after["pass_rate"] or 0) - (before["pass_rate"] or 0), 6),
        "tasks_passed": after["tasks_passed"] - before["tasks_passed"],
        "time_rel": rel_delta(after["time_s"], before["time_s"]),
        "tokens_rel": rel_delta(after["tokens_per_run"], before["tokens_per_run"]) if (after["tokens_comparable"] and before["tokens_comparable"]) else None,
        "tokens_comparable": bool(after["tokens_comparable"] and before["tokens_comparable"]),
    }
    if d["pass_rate"] > eps:
        reasons.append(f"pass rate rose {before['pass_rate']:.4f} -> {after['pass_rate']:.4f}")
        return "KEEP", reasons, d
    if d["pass_rate"] < -eps:
        reasons.append(f"pass rate fell {before['pass_rate']:.4f} -> {after['pass_rate']:.4f}")
        return "REVERT", reasons, d
    reasons.append(f"pass rate held at {after['pass_rate']:.4f}")
    t_drop = d["time_rel"] is not None and d["time_rel"] < -tol
    k_drop = d["tokens_rel"] is not None and d["tokens_rel"] < -tol
    t_rose = d["time_rel"] is not None and d["time_rel"] > tol
    k_rose = d["tokens_rel"] is not None and d["tokens_rel"] > tol
    if t_drop:
        reasons.append(f"time dropped {abs(d['time_rel']) * 100:.1f}%")
    elif t_rose:
        reasons.append(f"time rose {d['time_rel'] * 100:.1f}%")
    else:
        reasons.append("time did not drop beyond tolerance")
    if d["tokens_comparable"]:
        if k_drop:
            reasons.append(f"tokens dropped {abs(d['tokens_rel']) * 100:.1f}%")
        elif k_rose:
            reasons.append(f"tokens rose {d['tokens_rel'] * 100:.1f}%")
        else:
            reasons.append("tokens did not drop beyond tolerance")
    else:
        reasons.append("tokens not measured on one or both sides; tokens comparison unavailable")
    if t_drop or k_drop:
        if t_drop and k_rose:
            reasons.append("note: time dropped while tokens rose; directive wording keeps this, review cost")
        if k_drop and t_rose:
            reasons.append("note: tokens dropped while time rose; directive wording keeps this, review latency")
        return "KEEP", reasons, d
    return "REVERT", reasons, d


def decide_variant(a, b, tol):
    eps = 1e-9
    d = {
        "pass_rate": round((b["pass_rate"] or 0) - (a["pass_rate"] or 0), 6),
        "tasks_passed": b["tasks_passed"] - a["tasks_passed"],
        "time_rel_b_vs_a": rel_delta(b["time_s"], a["time_s"]),
        "tokens_rel_b_vs_a": rel_delta(b["tokens_per_run"], a["tokens_per_run"]) if (a["tokens_comparable"] and b["tokens_comparable"]) else None,
        "tokens_comparable": bool(a["tokens_comparable"] and b["tokens_comparable"]),
    }
    reasons = []
    if d["pass_rate"] > eps:
        reasons.append(f"B pass rate higher: {a['pass_rate']:.4f} -> {b['pass_rate']:.4f}")
        return "PREFER_B", reasons, d
    if d["pass_rate"] < -eps:
        reasons.append(f"A pass rate higher: {b['pass_rate']:.4f} vs {a['pass_rate']:.4f}")
        return "PREFER_A", reasons, d
    reasons.append(f"pass rate equal at {a['pass_rate']:.4f}")
    a_time_better = d["time_rel_b_vs_a"] is not None and d["time_rel_b_vs_a"] > tol
    b_time_better = d["time_rel_b_vs_a"] is not None and d["time_rel_b_vs_a"] < -tol
    if d["tokens_comparable"]:
        a_tok_better = d["tokens_rel_b_vs_a"] is not None and d["tokens_rel_b_vs_a"] > tol
        b_tok_better = d["tokens_rel_b_vs_a"] is not None and d["tokens_rel_b_vs_a"] < -tol
    else:
        a_tok_better = b_tok_better = False
        reasons.append("tokens not measured on both sides; cost comparison unavailable")
    a_points = int(a_time_better) + int(a_tok_better)
    b_points = int(b_time_better) + int(b_tok_better)
    if a_points > b_points:
        reasons.append(f"A cheaper (time better: {a_time_better}, tokens better: {a_tok_better})")
        return "PREFER_A", reasons, d
    if b_points > a_points:
        reasons.append(f"B cheaper (time better: {b_time_better}, tokens better: {b_tok_better})")
        return "PREFER_B", reasons, d
    reasons.append("no measurable cost difference beyond tolerance")
    return "TIE", reasons, d


def fmt_agg(label, a):
    tok = f"{a['tokens_per_run']:.0f}/run" if a["tokens_comparable"] else f"unmeasured ({a['tokens_missing_rows']} rows missing)"
    return (
        f"{label}: pass_rate={a['pass_rate']} ({a['tasks_passed']}/{a['tasks_total']} tasks) "
        f"checks={a['checks_rate']} tests={a['tests_rate']} time={a['time_s']}s/run tokens={tok} "
        f"rows={a['rows']} reps={a['reps']} builder={a['builder']} ref={a['subject_ref']}"
    )


def list_labels(rows):
    """Every run label in a results file, newest block last-seen order kept.

    compare.py's decision modes need exact --before/--after/--a/--b labels,
    but nothing could list what labels a results file contains. Read-only;
    aggregates each label's latest contiguous block (the block a comparison
    would actually use) and flags labels with multiple blocks.
    """
    rows = list(rows or [])
    order, blocks = [], {}
    previous = None
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("run_id"), str) \
                or not r["run_id"]:
            # A non-label row breaks contiguity, exactly as latest_block()
            # sees it; otherwise blocks=1 while the latest block is partial.
            previous = None
            continue
        label = r["run_id"]
        if label not in blocks:
            blocks[label] = 0
            order.append(label)
        if label != previous:
            blocks[label] += 1
        previous = label
    out = []
    for label in order:
        agg = aggregate([r for r in latest_block(rows, label) if r.get("task_id")])
        out.append({
            "label": label, "blocks": blocks[label],
            "rows_in_latest_block": agg["rows"], "tasks": agg["tasks_total"],
            "tasks_passed": agg["tasks_passed"], "pass_rate": agg["pass_rate"],
            "time_s": agg["time_s"], "tokens_comparable": agg["tokens_comparable"],
            "suite_sha256": agg["suite_sha256"], "builder": agg["builder"],
            "subject_ref": agg["subject_ref"],
            "ts_first": agg["ts_first"], "ts_last": agg["ts_last"],
            "rows_with_errors": agg["rows_with_errors"],
        })
    return {"labels": out, "label_count": len(out), "writes_nothing": True}


def main():
    ap = argparse.ArgumentParser(description="Decision gate over eval/results.jsonl")
    ap.add_argument("--results", default=str(EVAL_DIR / "results.jsonl"))
    ap.add_argument("--before", help="baseline label (change mode)")
    ap.add_argument("--after", help="post-change label (change mode)")
    ap.add_argument("--a", help="variant A label (variant mode)")
    ap.add_argument("--b", help="variant B label (variant mode)")
    ap.add_argument("--tol", type=float, default=0.02, help="relative tolerance for a time/token drop (default 0.02)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list-labels", action="store_true",
                    help="list run labels in the results file (read-only)")
    args = ap.parse_args()

    if args.list_labels and (args.before or args.after or args.a or args.b):
        # Fail closed: --list-labels must never silently neuter the
        # decision gate by returning 0 for a comparison invocation.
        print("--list-labels cannot be combined with --before/--after/--a/--b",
              file=sys.stderr)
        return 2
    if args.list_labels:
        path = Path(args.results)
        if not path.is_file():
            print(f"results file not found: {path}", file=sys.stderr)
            return 2
        out = list_labels(load_rows(path))
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            for row in out["labels"]:
                print(f"{row['label']}: {row['tasks_passed']}/{row['tasks']} tasks "
                      f"pass_rate={row['pass_rate']} blocks={row['blocks']} "
                      f"ts={row['ts_first']}..{row['ts_last']}")
            if not out["labels"]:
                print("no labels in results file")
        return 0
    change_mode = bool(args.before or args.after)
    variant_mode = bool(args.a or args.b)
    if change_mode == variant_mode:
        ap.error("use either --before/--after (change mode) or --a/--b (variant mode)")
    if change_mode and not (args.before and args.after):
        ap.error("change mode needs both --before and --after")
    if variant_mode and not (args.a and args.b):
        ap.error("variant mode needs both --a and --b")

    mode = "change" if change_mode else "variant"

    def invalid(problems, extra=None):
        out = {"mode": mode, "decision": "INVALID", "problems": problems}
        if extra:
            out.update(extra)
        print(json.dumps(out, indent=2) if args.json else f"INVALID: {'; '.join(problems)}")
        return 2

    if not valid_tol(args.tol):
        return invalid([f"--tol {args.tol!r} is not finite in [0, 1)"])
    path = Path(args.results)
    if not path.is_file():
        print(f"results file not found: {path}", file=sys.stderr)
        return 2
    try:
        rows = load_rows(path)
    except InvalidInput as e:
        return invalid([str(e)])

    if change_mode:
        before_rows = latest_block(rows, args.before)
        after_rows = latest_block(rows, args.after)
        problems = validate_block(before_rows, args.before) + validate_block(
            after_rows, args.after
        )
        if problems:
            return invalid(problems)
        before = aggregate(before_rows)
        after = aggregate(after_rows)
        problems = compare_common(before, after)
        if problems:
            return invalid(problems, {"before": before, "after": after})
        decision, reasons, deltas = decide_change(before, after, args.tol)
        out = {"mode": "change", "decision": decision, "reasons": reasons, "deltas": deltas, "before": before, "after": after}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(fmt_agg("before", before))
            print(fmt_agg("after ", after))
            print(f"decision: {decision}")
            for r in reasons:
                print(f"  - {r}")
        return 0 if decision == "KEEP" else 1

    rows_a = latest_block(rows, args.a)
    rows_b = latest_block(rows, args.b)
    problems = validate_block(rows_a, args.a) + validate_block(rows_b, args.b)
    if problems:
        return invalid(problems)
    a = aggregate(rows_a)
    b = aggregate(rows_b)
    problems = compare_common(a, b)
    if problems:
        return invalid(problems, {"a": a, "b": b})
    decision, reasons, deltas = decide_variant(a, b, args.tol)
    out = {"mode": "variant", "decision": decision, "reasons": reasons, "deltas": deltas, "a": a, "b": b}
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(fmt_agg("A", a))
        print(fmt_agg("B", b))
        print(f"decision: {decision}")
        for r in reasons:
            print(f"  - {r}")
    return 0 if decision in ("PREFER_A", "TIE") else 1


if __name__ == "__main__":
    raise SystemExit(main())
