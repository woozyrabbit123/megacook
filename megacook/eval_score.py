"""Offline multi-model eval scoring flow.

Wires evalset loading/grading into one tolerant comparison: score one or
many models' result rows against a set, rank them, and flag regressions
against a baseline. Missing/extra/duplicate/malformed rows are reported,
never crash the run, and prompts/oracles are never echoed. Sends nothing.
"""
from __future__ import annotations

import argparse
import json
import sys

from .evalset import EvalSetError, grade_row, load_results, load_set, validate_set


def score_results(tasks, rows) -> dict:
    validate_set(tasks)
    if not isinstance(rows, list):
        raise EvalSetError("results must be a list of result objects")
    set_ids = {t["id"] for t in tasks}
    by_id, duplicates, extra, malformed = {}, [], [], 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) \
                or not row["id"]:
            malformed += 1
            continue
        rid = row["id"]
        if rid not in set_ids:
            if rid not in extra:
                extra.append(rid)
            continue
        if rid in by_id:
            if rid not in duplicates:
                duplicates.append(rid)
            continue
        by_id[rid] = row
    passed = 0
    by_category, by_difficulty, failures, passed_ids = {}, {}, [], []
    for task in tasks:
        ok, _reason = grade_row(task, by_id.get(task["id"]))
        for table, key in ((by_category, task["category"]),
                           (by_difficulty, task["difficulty"])):
            bucket = table.setdefault(key, {"total": 0, "passed": 0})
            bucket["total"] += 1
            bucket["passed"] += int(ok)
        if ok:
            passed += 1
            passed_ids.append(task["id"])
        else:
            failures.append({
                "id": task["id"], "category": task["category"],
                "difficulty": task["difficulty"],
                "reason": "missing result" if task["id"] not in by_id
                          else "oracle failed",
            })
    for table in (by_category, by_difficulty):
        for bucket in table.values():
            bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 6)
    total = len(tasks)
    return {
        "total": total, "passed": passed,
        "pass_rate": round(passed / total, 6) if total else 0.0,
        "by_category": dict(sorted(by_category.items())),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "failures": failures, "passed_ids": passed_ids,
        "missing": sorted(set_ids - set(by_id)),
        "extra": sorted(extra), "duplicates": sorted(duplicates),
        "malformed_rows": malformed,
    }


def compare_models(tasks, results_by_model, baseline=None) -> dict:
    if not isinstance(results_by_model, dict) or not results_by_model:
        raise EvalSetError("results_by_model must be a non-empty object")
    models = {name: score_results(tasks, rows)
              for name, rows in sorted(results_by_model.items())}
    if baseline is not None:
        if baseline not in models:
            raise EvalSetError(f"unknown baseline model {baseline!r}")
        base_passed = set(models[baseline]["passed_ids"])
        for name, score in models.items():
            score["regressions_vs_baseline"] = sorted(
                base_passed - set(score["passed_ids"]))
            score["gains_vs_baseline"] = sorted(
                set(score["passed_ids"]) - base_passed)
    ranking = sorted(models, key=lambda n: (-models[n]["pass_rate"], n))
    return {"ranking": ranking, "baseline": baseline, "models": models}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.eval_score",
        description="Score eval results offline; sends nothing.")
    sub = ap.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score one results file")
    score.add_argument("set_path")
    score.add_argument("results_path")
    score.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        result = score_results(load_set(args.set_path),
                               load_results(args.results_path))
    except (EvalSetError, OSError, ValueError) as exc:
        print(f"eval_score: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        print(f"{result['passed']}/{result['total']} passed "
              f"({result['pass_rate']:.1%}) missing={result['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
