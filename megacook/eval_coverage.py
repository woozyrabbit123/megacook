"""Offline eval coverage accounting: what the eval sets do *not* cover.

``evalset.grade_results`` reports pass rates for the categories present in
a set, and ``quality`` scores models per task class -- but nothing answers
"which categories / difficulties / routing task classes have no (or too
few) eval cases, and what should we add next?".  This module composes the
existing vocabularies -- ``evalset.CATEGORIES`` / ``DIFFICULTIES`` /
``ORACLE_TYPES``, ``quality.normalize_category`` (whose categories are
routing task classes plus ``tool_calling``) and ``routing.TASK_CLASSES``
-- into one deterministic, offline report:

- counts and shares by category, difficulty, task class and oracle type,
  including zero-count (uncovered) entries for every expected value;
- the category x difficulty cell matrix, its uncovered and thin cells;
- weakest areas (thinnest coverage first) and, when pass/fail outcomes
  are supplied, weakest scored areas by pass rate;
- suggested next cases, by suggested id / category / difficulty / task
  class / oracle type only.

Prompts, oracle bodies and notes are never read, let alone echoed: only
``id``, ``category``, ``difficulty``, ``oracle.type`` and an optional
explicit ``task_class`` are looked at, and every echoed string is either
a validated slug or a member of a fixed vocabulary.  Corrupt rows raise
:class:`EvalCoverageError` with messages that name the field, never the
offending value.  An empty set is a valid input (everything uncovered),
unlike ``evalset.validate_set`` which refuses one.

Eval-set categories map to routing task classes for accounting only
(``EVAL_CATEGORY_TASK_CLASS``); a case whose category already is a task
class (quality-style) maps to itself, and an explicit ``task_class``
field overrides both.  Nothing here calls a model, the network, or a
command oracle, and nothing is written anywhere.

Usage:
    python3 -m megacook.eval_coverage eval/sets/nightly-v1.jsonl
    python3 -m megacook.eval_coverage --source quality --format text
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .evalset import (
    CATEGORIES,
    DIFFICULTIES,
    ID_RE,
    ORACLE_TYPES,
    EvalSetError,
    load_set,
)
from .quality import QualityError, load_cases, normalize_category
from .routing import TASK_CLASSES

# Quality eval categories are task classes plus this one (see quality.py).
EXTRA_TASK_CLASSES = ("tool_calling",)
ALL_TASK_CLASSES = TASK_CLASSES + EXTRA_TASK_CLASSES
ALL_ORACLE_TYPES = ORACLE_TYPES + ("tool_call",)
UNSPECIFIED = "unspecified"

# Accounting-only mapping from eval-set categories to the routing task
# class whose traffic they best represent.  Not used for routing.
EVAL_CATEGORY_TASK_CLASS = {
    "shell": "code",
    "file_edit": "code",
    "code_fix": "code",
    "json_transform": "extraction",
    "planning": "reasoning",
    "refusal": "security",
}


class EvalCoverageError(ValueError):
    """Raised when coverage inputs are corrupt; never echoes row content."""


def _check_int(value: Any, name: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise EvalCoverageError(f"{name} must be an integer >= {minimum}")
    return value


def _parse_row(row: Any, index: int) -> dict:
    """Extract only the accounting fields; prompts/oracles/notes unread."""
    where = f"case #{index}"
    if not isinstance(row, dict):
        raise EvalCoverageError(f"{where}: must be an object")
    cid = row.get("id")
    if not isinstance(cid, str) or not ID_RE.match(cid):
        raise EvalCoverageError(f"{where}: id must be a slug")
    category = normalize_category(row.get("category"))
    # Known vocabulary only: an arbitrary slug-shaped category could be
    # smuggled prompt text, so unknown categories are corrupt here even
    # though quality.validate_case tolerates custom ones.
    if category not in CATEGORIES and category not in ALL_TASK_CLASSES:
        raise EvalCoverageError(f"case {cid}: invalid category")
    difficulty = row.get("difficulty", UNSPECIFIED)
    if difficulty != UNSPECIFIED and difficulty not in DIFFICULTIES:
        raise EvalCoverageError(f"case {cid}: invalid difficulty")
    oracle = row.get("oracle")
    if oracle is None:
        oracle_type = UNSPECIFIED
    elif isinstance(oracle, dict) and oracle.get("type") in ALL_ORACLE_TYPES:
        oracle_type = oracle["type"]
    else:
        raise EvalCoverageError(f"case {cid}: invalid oracle type")
    task_class = row.get("task_class")
    if task_class is not None and task_class not in ALL_TASK_CLASSES:
        raise EvalCoverageError(f"case {cid}: invalid task_class")
    if task_class is None:
        if category in ALL_TASK_CLASSES:
            task_class = category
        else:
            task_class = EVAL_CATEGORY_TASK_CLASS.get(category, UNSPECIFIED)
    return {"id": cid, "category": category, "difficulty": difficulty,
            "oracle_type": oracle_type, "task_class": task_class}


def _bucket(counts: dict[str, int], order: tuple[str, ...], total: int,
            scored: dict[str, tuple[int, int]] | None) -> dict:
    names = list(order) + sorted(n for n in counts if n not in order)
    out = {}
    for name in names:
        count = counts.get(name, 0)
        entry: dict[str, Any] = {
            "count": count,
            "share": round(count / total, 6) if total else 0.0,
        }
        if scored is not None:
            passed, n = scored.get(name, (0, 0))
            entry["scored"] = n
            entry["pass_rate"] = round(passed / n, 6) if n else None
        out[name] = entry
    return out


def coverage_report(cases: Any, *, outcomes: Any = None,
                    min_per_cell: int = 2, limit: int = 10) -> dict:
    """Coverage-gap report for eval ``cases`` (evalset- or quality-shaped).

    ``outcomes`` optionally maps case id -> bool pass/fail (e.g. distilled
    from ``evalset.grade_results`` failures); unknown ids and non-bool
    values are corrupt input.  ``min_per_cell`` is the thin-cell threshold
    for the category x difficulty matrix; ``limit`` caps suggestions.
    """
    min_per_cell = _check_int(min_per_cell, "min_per_cell", 1)
    limit = _check_int(limit, "limit", 0)
    if not isinstance(cases, (list, tuple)):
        raise EvalCoverageError("cases must be a list of case objects")
    parsed = [_parse_row(row, i) for i, row in enumerate(cases, 1)]
    ids = [p["id"] for p in parsed]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[0]
        raise EvalCoverageError(f"duplicate case id {dup!r}")
    total = len(parsed)

    outcome_map: dict[str, bool] | None = None
    if outcomes is not None:
        if not isinstance(outcomes, dict):
            raise EvalCoverageError("outcomes must map case id -> bool")
        outcome_map = {}
        for key, value in outcomes.items():
            if key not in set(ids):
                raise EvalCoverageError("outcomes contain an unknown case id")
            if not isinstance(value, bool):
                raise EvalCoverageError(
                    f"outcome for case {key} must be a bool")
            outcome_map[key] = value

    def counts(field: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in parsed:
            out[p[field]] = out.get(p[field], 0) + 1
        return out

    def scored(field: str) -> dict[str, tuple[int, int]] | None:
        if outcome_map is None:
            return None
        out: dict[str, list[int]] = {}
        for p in parsed:
            if p["id"] in outcome_map:
                slot = out.setdefault(p[field], [0, 0])
                slot[1] += 1
                slot[0] += 1 if outcome_map[p["id"]] else 0
        return {k: (v[0], v[1]) for k, v in out.items()}

    by_category = _bucket(counts("category"), CATEGORIES, total,
                          scored("category"))
    by_difficulty = _bucket(counts("difficulty"),
                            DIFFICULTIES + (UNSPECIFIED,), total,
                            scored("difficulty"))
    by_task_class = _bucket(counts("task_class"),
                            ALL_TASK_CLASSES + (UNSPECIFIED,), total,
                            scored("task_class"))
    by_oracle = _bucket(counts("oracle_type"),
                        ALL_ORACLE_TYPES + (UNSPECIFIED,), total,
                        scored("oracle_type"))

    cells = {cat: {diff: 0 for diff in DIFFICULTIES} for cat in CATEGORIES}
    for p in parsed:
        if p["category"] in cells and p["difficulty"] in DIFFICULTIES:
            cells[p["category"]][p["difficulty"]] += 1
    uncovered_cells = [{"category": cat, "difficulty": diff}
                       for cat in CATEGORIES for diff in DIFFICULTIES
                       if cells[cat][diff] == 0]
    thin_cells = [{"category": cat, "difficulty": diff,
                   "count": cells[cat][diff]}
                  for cat in CATEGORIES for diff in DIFFICULTIES
                  if 0 < cells[cat][diff] < min_per_cell]

    def uncovered(bucket: dict, order: tuple[str, ...]) -> list[str]:
        return [name for name in order if bucket[name]["count"] == 0]

    uncovered_map = {
        "categories": uncovered(by_category, CATEGORIES),
        "difficulties": uncovered(by_difficulty, DIFFICULTIES),
        "task_classes": uncovered(by_task_class, ALL_TASK_CLASSES),
        "oracle_types": uncovered(by_oracle, ALL_ORACLE_TYPES),
        "cells": uncovered_cells,
    }

    weakest = sorted(
        ({"dimension": dim, "name": name, "count": entry["count"],
          "share": entry["share"]}
         for dim, bucket in (("category", by_category),
                             ("difficulty", by_difficulty),
                             ("task_class", by_task_class),
                             ("oracle_type", by_oracle))
         for name, entry in bucket.items()
         if name != UNSPECIFIED),
        key=lambda w: (w["count"], w["dimension"], w["name"]))

    weakest_scored: list[dict] = []
    scored_summary = None
    if outcome_map is not None:
        passed = sum(outcome_map.values())
        scored_summary = {
            "scored": len(outcome_map),
            "unscored": total - len(outcome_map),
            "passed": passed,
            "pass_rate": (round(passed / len(outcome_map), 6)
                          if outcome_map else None),
        }
        weakest_scored = sorted(
            ({"dimension": dim, "name": name, "scored": entry["scored"],
              "pass_rate": entry["pass_rate"]}
             for dim, bucket in (("category", by_category),
                                 ("task_class", by_task_class))
             for name, entry in bucket.items()
             if entry["scored"] and name != UNSPECIFIED),
            key=lambda w: (w["pass_rate"], -w["scored"],
                           w["dimension"], w["name"]))

    suggested = _suggest(parsed, cells, uncovered_map, thin_cells,
                         by_oracle, limit)

    return {
        "total": total,
        "by_category": by_category,
        "by_difficulty": by_difficulty,
        "by_task_class": by_task_class,
        "by_oracle_type": by_oracle,
        "cells": cells,
        "uncovered": uncovered_map,
        "thin": {"min_per_cell": min_per_cell, "cells": thin_cells},
        "weakest_areas": weakest,
        "scored": scored_summary,
        "weakest_scored": weakest_scored,
        "suggested_next": suggested,
    }


def _suggest(parsed: list[dict], cells: dict, uncovered_map: dict,
             thin_cells: list[dict], by_oracle: dict, limit: int) -> list[dict]:
    taken = {p["id"] for p in parsed}
    # Least-used real oracle type first, vocabulary order breaking ties.
    # tool_call only fits tool_calling cases; never suggest it for a
    # plain eval-set cell just because it is the least used.
    oracle_order = sorted(ORACLE_TYPES,
                          key=lambda t: (by_oracle[t]["count"],
                                         ORACLE_TYPES.index(t)))
    out: list[dict] = []

    def add(category: str, difficulty: str, task_class: str,
            oracle_type: str, reason: str) -> None:
        if len(out) >= limit:
            return
        stem = f"cov-{category.replace('_', '-')}-{difficulty}"
        n = 1
        while f"{stem}-{n}" in taken:
            n += 1
        sid = f"{stem}-{n}"
        taken.add(sid)
        out.append({"suggested_id": sid, "category": category,
                    "difficulty": difficulty, "task_class": task_class,
                    "oracle_type": oracle_type, "reason": reason})

    for cell in uncovered_map["cells"]:
        add(cell["category"], cell["difficulty"],
            EVAL_CATEGORY_TASK_CLASS[cell["category"]],
            oracle_order[0], "uncovered_cell")
    for cell in thin_cells:
        add(cell["category"], cell["difficulty"],
            EVAL_CATEGORY_TASK_CLASS[cell["category"]],
            oracle_order[0], "thin_cell")
    for task_class in uncovered_map["task_classes"]:
        add(task_class, "medium", task_class,
            "tool_call" if task_class == "tool_calling" else oracle_order[0],
            "uncovered_task_class")
    for oracle_type in uncovered_map["oracle_types"]:
        add(CATEGORIES[0], "medium", EVAL_CATEGORY_TASK_CLASS[CATEGORIES[0]],
            oracle_type, "uncovered_oracle_type")
    return out


def format_report(report: dict) -> str:
    """Deterministic plain-text rendering; ids/categories/counts only."""
    unc = report["uncovered"]
    lines = [f"total: {report['total']}"]
    for label, key in (("categories", "categories"),
                       ("difficulties", "difficulties"),
                       ("task classes", "task_classes"),
                       ("oracle types", "oracle_types")):
        names = ", ".join(unc[key]) if unc[key] else "none"
        lines.append(f"uncovered {label}: {names}")
    lines.append(f"uncovered cells: {len(unc['cells'])}")
    lines.append(f"thin cells (<{report['thin']['min_per_cell']}): "
                 f"{len(report['thin']['cells'])}")
    if report["weakest_areas"]:
        w = report["weakest_areas"][0]
        lines.append(f"weakest area: {w['dimension']} {w['name']} "
                     f"(count {w['count']})")
    if report["scored"] is not None:
        s = report["scored"]
        lines.append(f"scored: {s['passed']}/{s['scored']} passed, "
                     f"{s['unscored']} unscored")
    lines.append("suggested next:")
    for s in report["suggested_next"]:
        lines.append(f"  {s['suggested_id']} category={s['category']} "
                     f"difficulty={s['difficulty']} "
                     f"task_class={s['task_class']} "
                     f"oracle={s['oracle_type']} reason={s['reason']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval_coverage", description=__doc__.splitlines()[0])
    parser.add_argument("set", nargs="?",
                        help="eval-set JSONL (evalset schema)")
    parser.add_argument("--source", choices=("evalset", "quality"),
                        default="evalset",
                        help="quality: built-in quality cases, no file")
    parser.add_argument("--min-per-cell", type=int, default=2)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--format", choices=("json", "text"), default="json")
    args = parser.parse_args(argv)
    try:
        if args.source == "quality":
            cases = load_cases()
        elif args.set:
            cases = load_set(args.set)
        else:
            parser.error("an eval-set path is required unless "
                         "--source quality")
        report = coverage_report(cases, min_per_cell=args.min_per_cell,
                                 limit=args.limit)
    except (EvalCoverageError, EvalSetError, QualityError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    if args.format == "text":
        print(format_report(report), end="")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
