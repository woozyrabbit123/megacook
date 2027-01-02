"""Offline prompt-version regression comparison over recorded results.

Before shipping a new system/task prompt, compare how the old and new
prompt versions actually did on the same fixed cases -- using results that
were already recorded, so nothing here calls a model, the network, or a
paid API (£0, Linux, deterministic).

Composition, not reinvention:

- Cases and grading come from :mod:`megacook.quality`
  (``validate_case`` / ``grade_response`` / ``set_fingerprint``), which in
  turn grades through the :mod:`megacook.evalset` oracles.  A second mode
  grades a fixed eval set directly with ``evalset.validate_set`` /
  ``evalset.grade_row``.
- When a case declares ``tools`` and/or a ``response_format``, the recorded
  completion is also checked with
  :func:`megacook.structured.validate_completion`; a structured-output
  failure fails the case even if the oracle text matches.

Report guarantees:

- Per-category and overall pass-rate / mean-score deltas (new minus old),
  regressed and improved case ids, missing-result ids, catastrophic
  (invalid tool-call) counts and structured-validity rates.
- Thin-sample guard: a category with fewer than ``min_samples`` cases is
  ``insufficient_data`` -- its deltas are shown but never claimed as a
  regression or improvement, and the overall verdict is not conclusive
  while any category is thin.
- Prompt text is never echoed: each version is identified by label plus
  SHA-256 hash and byte/char size only.  Case prompts, recorded outputs
  and grader reasons (which can quote oracle text) are likewise omitted.
- ``command`` oracles are refused in both modes: grading must stay pure
  and offline, never executing candidate or oracle code.

Input shapes::

    cases = [{"id": ..., "category": ..., "prompt": ..., "oracle": {...},
              "tools": [...]?, "response_format": {...}?}, ...]
    run   = {"version": "v2", "prompt": "<prompt text>",
             "results": [{"id": ..., "output": "..."} |
                         {"id": ..., "response": {<chat completion>}},
                         ...]}          # optional per-result "score" 0..1

A result with no explicit ``score`` scores 1.0 on pass, 0.0 on fail.  A
missing result counts as a failure (as in ``evalset.grade_results``) and
is listed under ``missing``.  Unknown or duplicate result ids are errors.

CLI (exit 0 = no regression, 1 = regression, 2 = insufficient data,
3 = invalid input)::

    python3 -m megacook.prompt_regression cases.jsonl old.json new.json
    python3 -m megacook.prompt_regression --evalset set.jsonl old.json new.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from .evalset import EvalSetError, grade_row, load_set, validate_set
from .quality import (
    QualityError,
    grade_response,
    normalize_category,
    set_fingerprint,
    validate_case,
)
from .structured import required_capabilities, validate_completion

SCHEMA_VERSION = 1
DEFAULT_MIN_SAMPLES = 5
DEFAULT_REGRESSION_THRESHOLD = 0.05

MAX_CASES = 10_000
MAX_PROMPT_BYTES = 1024 * 1024
MAX_INPUT_BYTES = 64 * 1024 * 1024

_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RUN_KEYS = {"version", "prompt", "results"}
_RESULT_KEYS = {"id", "output", "response", "score"}
_FIELD_RE = re.compile(r"^[a-z_][a-z0-9_]{0,31}$")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")


def _field_names(extra) -> str:
    """Field names for an error, without echoing arbitrary strings."""
    safe = sorted(f for f in extra if isinstance(f, str) and _FIELD_RE.match(f))
    hidden = len(extra) - len(safe)
    parts = safe + ([f"<{hidden} other>"] if hidden else [])
    return ", ".join(parts)


class PromptRegressionError(ValueError):
    """Raised when a comparison input is invalid. Never echoes prompt text."""


def prompt_identity(prompt) -> dict:
    """Hash/size identity of a prompt; the text itself is never returned."""
    if not isinstance(prompt, str):
        raise PromptRegressionError("prompt must be a string")
    try:
        raw = prompt.encode("utf-8")
    except UnicodeEncodeError:
        raise PromptRegressionError(
            "prompt is not encodable as UTF-8") from None
    if len(raw) > MAX_PROMPT_BYTES:
        raise PromptRegressionError(
            f"prompt exceeds {MAX_PROMPT_BYTES} bytes")
    return {
        "prompt_sha256": hashlib.sha256(raw).hexdigest(),
        "prompt_bytes": len(raw),
        "prompt_chars": len(prompt),
    }


def _check_guards(min_samples, regression_threshold) -> None:
    if (not isinstance(min_samples, int) or isinstance(min_samples, bool)
            or min_samples < 1):
        raise PromptRegressionError("min_samples must be a positive integer")
    if (not isinstance(regression_threshold, (int, float))
            or isinstance(regression_threshold, bool)
            or not math.isfinite(regression_threshold)
            or not 0 < regression_threshold <= 1):
        raise PromptRegressionError(
            "regression_threshold must be a number in (0, 1]")


def _validate_run(run, where: str) -> dict:
    if not isinstance(run, dict):
        raise PromptRegressionError(f"{where} run must be an object")
    extra = set(run) - _RUN_KEYS
    if extra:
        raise PromptRegressionError(
            f"{where} run: unknown field(s) {_field_names(extra)}")
    version = run.get("version")
    if not isinstance(version, str) or not _VERSION_RE.match(version):
        raise PromptRegressionError(
            f"{where} run: version must match {_VERSION_RE.pattern}")
    if "prompt" not in run:
        raise PromptRegressionError(f"{where} run: prompt is required")
    identity = prompt_identity(run["prompt"])
    results = run.get("results")
    if not isinstance(results, list):
        raise PromptRegressionError(f"{where} run: results must be a list")
    return {"version": version, "identity": identity, "results": results}


def _score(value, where: str) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise PromptRegressionError(f"{where}: score must be a number in [0, 1]")
    return float(value)


def _index_results(results, case_ids: set, where: str) -> dict:
    by_id = {}
    for i, row in enumerate(results, 1):
        if not isinstance(row, dict):
            raise PromptRegressionError(f"{where} result #{i} must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            raise PromptRegressionError(
                f"{where} result #{i}: id must be a non-empty string")
        if not _ID_RE.match(rid):
            raise PromptRegressionError(
                f"{where} result #{i}: id must match {_ID_RE.pattern}")
        if rid in by_id:
            raise PromptRegressionError(f"{where}: duplicate result id {rid!r}")
        if rid not in case_ids:
            raise PromptRegressionError(f"{where}: unknown result id {rid!r}")
        by_id[rid] = row
    return by_id


def _grade_quality_cases(cases, run, where: str) -> dict:
    """case id -> grade record for one recorded run."""
    by_id = _index_results(run["results"], {c["id"] for c in cases}, where)
    grades = {}
    for case in cases:
        cid = case["id"]
        body = {}
        if case.get("tools"):
            body["tools"] = case["tools"]
        if case.get("response_format"):
            body["response_format"] = case["response_format"]
        checked = bool(required_capabilities(body))
        row = by_id.get(cid)
        if row is None:
            grades[cid] = {"passed": False, "score": 0.0, "missing": True,
                           "catastrophic": False,
                           "structured_checked": checked,
                           "structured_valid": False}
            continue
        extra = set(row) - _RESULT_KEYS
        if extra:
            raise PromptRegressionError(
                f"{where} result {cid}: unknown field(s) {_field_names(extra)}")
        has_output, has_response = "output" in row, "response" in row
        if has_output == has_response:
            raise PromptRegressionError(
                f"{where} result {cid}: exactly one of output/response "
                "is required")
        if has_output:
            if not isinstance(row["output"], str):
                raise PromptRegressionError(
                    f"{where} result {cid}: output must be a string")
            response = {"choices": [{"message": {"content": row["output"]}}]}
        else:
            if not isinstance(row["response"], dict):
                raise PromptRegressionError(
                    f"{where} result {cid}: response must be an object")
            response = row["response"]
        explicit = _score(row["score"], f"{where} result {cid}") \
            if "score" in row else None

        try:
            passed, _reason, catastrophic = grade_response(case, response)
        except RecursionError:
            # Deeply nested recorded tool arguments: fail, never crash.
            passed, catastrophic = False, True
        # _reason can quote oracle text; it is deliberately not reported.
        valid = True
        if checked:
            try:
                errors, _normalised = validate_completion(response, body)
            except RecursionError:
                errors = ["nesting too deep"]
            # Structured errors can quote model values; count only.
            valid = not errors
            if not valid:
                passed = False
        score = explicit if explicit is not None else (1.0 if passed else 0.0)
        if checked and not valid:
            score = 0.0  # an explicit score cannot mask broken structure
        grades[cid] = {"passed": bool(passed), "score": score,
                       "missing": False, "catastrophic": bool(catastrophic),
                       "structured_checked": checked,
                       "structured_valid": valid}
    return grades


def _prepare_quality_cases(cases) -> list:
    if not isinstance(cases, list) or not cases:
        raise PromptRegressionError("cases must be a non-empty list")
    if len(cases) > MAX_CASES:
        raise PromptRegressionError(f"cases exceeds {MAX_CASES} entries")
    prepared, seen = [], set()
    for i, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            raise PromptRegressionError(f"case #{i} must be an object")
        fmt = case.get("response_format")
        if fmt is not None:
            if (not isinstance(fmt, dict)
                    or fmt.get("type") not in ("json_object", "json_schema")):
                raise PromptRegressionError(
                    f"case #{i}: response_format type must be "
                    "json_object or json_schema")
            if fmt["type"] == "json_schema":
                spec = fmt.get("json_schema")
                if spec is not None and not isinstance(spec, dict):
                    raise PromptRegressionError(
                        f"case #{i}: response_format.json_schema must be "
                        "an object")
                if isinstance(spec, dict) and "schema" in spec \
                        and not isinstance(spec["schema"], dict):
                    raise PromptRegressionError(
                        f"case #{i}: response_format schema must be an object")
        # quality.load_cases() tags built-ins with _builtin; accept its
        # output directly instead of forcing callers to strip the tag.
        stripped = {k: v for k, v in case.items()
                    if k not in ("response_format", "_builtin")}
        try:
            checked = validate_case(stripped, where=f"case #{i}")
        except QualityError as exc:
            prompt = case.get("prompt")
            if isinstance(prompt, str) and prompt and prompt in str(exc):
                raise PromptRegressionError(
                    f"case #{i}: invalid case") from exc
            raise PromptRegressionError(str(exc)) from exc
        if checked["oracle"].get("type") == "command":
            raise PromptRegressionError(
                f"case {checked['id']}: command oracles are refused "
                "(offline comparison never executes code)")
        if checked["id"] in seen:
            raise PromptRegressionError(
                f"duplicate case id {checked['id']!r}")
        seen.add(checked["id"])
        if fmt is not None:
            checked["response_format"] = fmt
        prepared.append(checked)
    return prepared


def _bucket(case_ids, old_grades, new_grades, min_samples, threshold) -> dict:
    n = len(case_ids)
    old_passed = sum(old_grades[c]["passed"] for c in case_ids)
    new_passed = sum(new_grades[c]["passed"] for c in case_ids)
    old_score = sum(old_grades[c]["score"] for c in case_ids) / n
    new_score = sum(new_grades[c]["score"] for c in case_ids) / n
    old_cat = sum(old_grades[c]["catastrophic"] for c in case_ids)
    new_cat = sum(new_grades[c]["catastrophic"] for c in case_ids)
    checked_ids = [c for c in case_ids
                   if old_grades[c]["structured_checked"]
                   or new_grades[c]["structured_checked"]]
    old_valid = sum(old_grades[c]["structured_valid"]
                    and old_grades[c]["structured_checked"]
                    for c in checked_ids)
    new_valid = sum(new_grades[c]["structured_valid"]
                    and new_grades[c]["structured_checked"]
                    for c in checked_ids)
    # A missing result was never structured-checked; it is not valid either.
    valid_delta = None
    if checked_ids:
        valid_delta = round(
            new_valid / len(checked_ids) - old_valid / len(checked_ids), 6)
    pass_delta = round(new_passed / n - old_passed / n, 6)
    score_delta = round(new_score - old_score, 6)
    thin = n < min_samples
    if thin:
        status = "insufficient_data"
    elif (pass_delta <= -threshold or score_delta <= -threshold
          or new_cat > old_cat
          or (valid_delta is not None and valid_delta <= -threshold)):
        status = "regression"
    elif pass_delta >= threshold or score_delta >= threshold:
        status = "improvement"
    else:
        status = "stable"
    return {
        "n": n,
        "thin_sample": thin,
        "status": status,
        "old_passed": old_passed,
        "new_passed": new_passed,
        "old_pass_rate": round(old_passed / n, 6),
        "new_pass_rate": round(new_passed / n, 6),
        "pass_rate_delta": pass_delta,
        "old_mean_score": round(old_score, 6),
        "new_mean_score": round(new_score, 6),
        "score_delta": score_delta,
        "old_catastrophic": old_cat,
        "new_catastrophic": new_cat,
        "structured": {
            "checked": len(checked_ids),
            "old_valid": old_valid,
            "new_valid": new_valid,
            "valid_rate_delta": valid_delta,
        },
        "regressed_case_ids": [
            c for c in case_ids
            if old_grades[c]["passed"] and not new_grades[c]["passed"]],
        "improved_case_ids": [
            c for c in case_ids
            if new_grades[c]["passed"] and not old_grades[c]["passed"]],
    }


def _compare(mode, meta, categories, old_run, new_run,
             old_grades, new_grades, min_samples, threshold) -> dict:
    by_category = {}
    for category in sorted(categories):
        by_category[category] = _bucket(
            categories[category], old_grades, new_grades,
            min_samples, threshold)
    all_ids = [cid for category in sorted(categories)
               for cid in categories[category]]
    # Overall uses case order within sorted categories; counts are exact.
    overall = _bucket(all_ids, old_grades, new_grades,
                      min_samples, threshold)
    thin_categories = [c for c, b in by_category.items() if b["thin_sample"]]
    if thin_categories:
        # The aggregate includes thin categories, so it cannot claim a
        # regression/improvement either; deltas are still shown.
        overall["thin_sample"] = True
        if overall["status"] in ("regression", "improvement"):
            overall["status"] = "insufficient_data"
    regressions = [
        {"category": c, "pass_rate_delta": b["pass_rate_delta"],
         "score_delta": b["score_delta"],
         "regressed_case_ids": b["regressed_case_ids"]}
        for c, b in by_category.items() if b["status"] == "regression"]
    improvements = [
        {"category": c, "pass_rate_delta": b["pass_rate_delta"],
         "score_delta": b["score_delta"],
         "improved_case_ids": b["improved_case_ids"]}
        for c, b in by_category.items() if b["status"] == "improvement"]
    if regressions:
        verdict = "regression"
    elif len(thin_categories) == len(by_category):
        verdict = "insufficient_data"
    else:
        verdict = "no_regression"
    warnings = []
    same_prompt = (old_run["identity"]["prompt_sha256"]
                   == new_run["identity"]["prompt_sha256"])
    if same_prompt:
        warnings.append("identical_prompt")
    if old_run["version"] == new_run["version"]:
        warnings.append("identical_version_label")
    ordered_ids = meta.pop("_ordered_ids")
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "verdict": verdict,
        "conclusive": not thin_categories,
        "prompt_changed": not same_prompt,
        "warnings": warnings,
        "thresholds": {"min_samples": min_samples,
                       "regression_threshold": threshold},
        "cases": meta,
        "old": {"version": old_run["version"], **old_run["identity"]},
        "new": {"version": new_run["version"], **new_run["identity"]},
        "overall": overall,
        "by_category": by_category,
        "regressions": regressions,
        "improvements": improvements,
        "thin_categories": thin_categories,
        "case_changes": {
            "regressed": [c for c in ordered_ids
                          if old_grades[c]["passed"]
                          and not new_grades[c]["passed"]],
            "improved": [c for c in ordered_ids
                         if new_grades[c]["passed"]
                         and not old_grades[c]["passed"]],
        },
        "missing": {
            "old": [c for c in ordered_ids if old_grades[c]["missing"]],
            "new": [c for c in ordered_ids if new_grades[c]["missing"]],
        },
    }


def compare_prompt_versions(cases, old, new, *,
                            min_samples=DEFAULT_MIN_SAMPLES,
                            regression_threshold=DEFAULT_REGRESSION_THRESHOLD
                            ) -> dict:
    """Compare two recorded prompt-version runs over quality cases."""
    _check_guards(min_samples, regression_threshold)
    prepared = _prepare_quality_cases(cases)
    old_run = _validate_run(old, "old")
    new_run = _validate_run(new, "new")
    old_grades = _grade_quality_cases(prepared, old_run, "old")
    new_grades = _grade_quality_cases(prepared, new_run, "new")
    categories: dict[str, list] = {}
    for case in prepared:
        categories.setdefault(
            normalize_category(case["category"]), []).append(case["id"])
    try:
        fingerprint = set_fingerprint(prepared)
        if any(c.get("response_format") for c in prepared):
            extra = json.dumps(
                [c.get("response_format") for c in prepared],
                sort_keys=True, ensure_ascii=False)
            fingerprint = hashlib.sha256(
                (fingerprint + extra).encode()).hexdigest()[:16]
    except (UnicodeEncodeError, RecursionError):
        raise PromptRegressionError(
            "cases are not encodable as UTF-8 JSON") from None
    meta = {
        "count": len(prepared),
        "fingerprint": fingerprint,
        "categories": sorted(categories),
        "_ordered_ids": [c["id"] for c in prepared],
    }
    return _compare("quality", meta, categories, old_run, new_run,
                    old_grades, new_grades, min_samples,
                    float(regression_threshold))


def _grade_evalset_tasks(tasks, run, where: str) -> dict:
    by_id = _index_results(run["results"], {t["id"] for t in tasks}, where)
    grades = {}
    for task in tasks:
        row = by_id.get(task["id"])
        if row is None:
            grades[task["id"]] = {
                "passed": False, "score": 0.0, "missing": True,
                "catastrophic": False, "structured_checked": False,
                "structured_valid": False}
            continue
        # grade_row validates the row shape and fails (never crashes) a
        # malformed row; its reason can quote oracle text, so omit it.
        passed, _reason = grade_row(task, row)
        grades[task["id"]] = {
            "passed": bool(passed), "score": 1.0 if passed else 0.0,
            "missing": False, "catastrophic": False,
            "structured_checked": False, "structured_valid": False}
    return grades


def compare_evalset_prompt_versions(tasks, old, new, *,
                                    min_samples=DEFAULT_MIN_SAMPLES,
                                    regression_threshold=(
                                        DEFAULT_REGRESSION_THRESHOLD)
                                    ) -> dict:
    """Compare two recorded prompt-version runs over a fixed eval set.

    Results use the evalset row shape (``{"id", "output", "files"}``).
    ``command`` oracles are refused: this comparison never executes code.
    """
    _check_guards(min_samples, regression_threshold)
    if not isinstance(tasks, list) or len(tasks) > MAX_CASES:
        raise PromptRegressionError(
            f"tasks must be a list of at most {MAX_CASES} entries")
    try:
        checked = validate_set(tasks)
    except EvalSetError as exc:
        raise PromptRegressionError(str(exc)) from exc
    for task in checked:
        if task["oracle"].get("type") == "command":
            raise PromptRegressionError(
                f"task {task['id']}: command oracles are refused "
                "(offline comparison never executes code)")
    old_run = _validate_run(old, "old")
    new_run = _validate_run(new, "new")
    old_grades = _grade_evalset_tasks(checked, old_run, "old")
    new_grades = _grade_evalset_tasks(checked, new_run, "new")
    categories: dict[str, list] = {}
    for task in checked:
        categories.setdefault(task["category"], []).append(task["id"])
    try:
        fingerprint = hashlib.sha256(json.dumps(
            [{k: t.get(k) for k in ("id", "prompt", "category", "oracle")}
             for t in checked],
            sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    except (UnicodeEncodeError, RecursionError):
        raise PromptRegressionError(
            "tasks are not encodable as UTF-8 JSON") from None
    meta = {
        "count": len(checked),
        "fingerprint": fingerprint,
        "categories": sorted(categories),
        "_ordered_ids": [t["id"] for t in checked],
    }
    return _compare("evalset", meta, categories, old_run, new_run,
                    old_grades, new_grades, min_samples,
                    float(regression_threshold))


def _strict_json(text: str, where: str):
    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise PromptRegressionError(f"{where}: duplicate object key")
            obj[key] = value
        return obj

    def no_constant(name):
        raise PromptRegressionError(f"{where}: non-JSON constant {name}")

    try:
        return json.loads(text, object_pairs_hook=no_dupes,
                          parse_constant=no_constant)
    except json.JSONDecodeError as exc:
        raise PromptRegressionError(f"{where}: invalid JSON: {exc}") from exc
    except RecursionError:
        raise PromptRegressionError(f"{where}: JSON nesting too deep") from None


def _read_input(path: str):
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise PromptRegressionError(f"{path}: cannot read: {exc}") from exc
    if len(raw) > MAX_INPUT_BYTES:
        raise PromptRegressionError(f"{path}: file exceeds {MAX_INPUT_BYTES} bytes")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PromptRegressionError(f"{path}: cannot read as UTF-8") from exc


def _load_cases_file(path: str) -> list:
    text = _read_input(path)
    stripped = text.strip()
    if stripped.startswith("["):
        cases = _strict_json(stripped, path)
        if not isinstance(cases, list):
            raise PromptRegressionError(f"{path}: cases must be a JSON list")
        return cases
    cases = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.strip():
            cases.append(_strict_json(line, f"{path}:{lineno}"))
    return cases


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 2 means "insufficient data" here
        self.print_usage(sys.stderr)
        self.exit(3, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="prompt_regression",
        description="Offline prompt-version regression comparison "
                    "(recorded results only; no model is called).")
    parser.add_argument("--evalset", action="store_true",
                        help="cases file is a fixed eval set (JSONL)")
    parser.add_argument("--min-samples", type=int,
                        default=DEFAULT_MIN_SAMPLES,
                        help="thin-sample guard per category")
    parser.add_argument("--threshold", type=float,
                        default=DEFAULT_REGRESSION_THRESHOLD,
                        help="pass/score drop that flags a regression")
    parser.add_argument("cases", help="quality cases JSON/JSONL, or eval set")
    parser.add_argument("old", help="old run JSON {version,prompt,results}")
    parser.add_argument("new", help="new run JSON {version,prompt,results}")
    args = parser.parse_args(argv)
    try:
        old = _strict_json(_read_input(args.old), args.old)
        new = _strict_json(_read_input(args.new), args.new)
        if args.evalset:
            try:
                tasks = load_set(args.cases)
            except EvalSetError as exc:
                raise PromptRegressionError(str(exc)) from exc
            report = compare_evalset_prompt_versions(
                tasks, old, new, min_samples=args.min_samples,
                regression_threshold=args.threshold)
        else:
            report = compare_prompt_versions(
                _load_cases_file(args.cases), old, new,
                min_samples=args.min_samples,
                regression_threshold=args.threshold)
    except PromptRegressionError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(report, indent=2, sort_keys=True))
    return {"regression": 1, "insufficient_data": 2}.get(report["verdict"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
