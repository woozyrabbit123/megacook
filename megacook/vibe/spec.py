"""SPEC stage: request + intake -> testable spec.md in Spec Kit order.

Spec Kit order: Specify, Plan, Tasks, Implement, Converge.  Every acceptance
check carries one or more concrete test ids, and ``check_spec_md`` re-parses
the rendered markdown so the proof is on the artifact itself -- a spec whose
acceptance check has no mapped test does not pass.
"""
from __future__ import annotations

import json
import re

from .client import VibeError, ask_json, clean_path, is_test_ref, nonempty_str, valid_file_pattern

AC_ID_RE = re.compile(r"^AC-\d+$", re.I)
KNOWN_SECTIONS = ("Specify", "Plan", "Tasks", "Implement", "Converge")

SPEC_SYSTEM = """You are the SPEC stage of a vibe-coding pipeline. Write a testable specification in Spec Kit order: Specify, Plan, Tasks, Implement, Converge. You never write application code.

Rules:
- Every acceptance check must be objectively testable (a test can pass or fail it) and must map to at least one concrete test id.
- Test ids are single tokens with no spaces: pytest style (tests/test_app.py::test_add) or file/node style (e2e/app.spec.ts::checkout).
- Acceptance ids are AC-1, AC-2, ... in order, unique. Use 3-8 checks covering the request's core behaviours.
- Keep the spec small and buildable: concrete stack, concrete file layout, concrete test ids. Requirements restate what the user must get; plan_steps are the order of work.
- Split the code into small separate files (e.g. index.html, styles.css, src/storage.js, src/streaks.js, src/ui.js) rather than one monolithic file, so the DAG can run independent tasks in parallel. Each file appears in implementation.files with a purpose.
- "converge" is the definition of done (how the whole build is proven).
- The orchestrator fills the Tasks section from a separate DAG stage; still provide the Plan and the file list the tasks will use.
- Never include secrets, credentials, keys or personal identifiers.
- Return ONLY one JSON object, compact: no indentation, no prose, no markdown fences."""

SPEC_SCHEMA = """{
  "title": "<short app name>",
  "summary": "<1-2 sentence description>",
  "goals": ["<goal>"],
  "non_goals": ["<out of scope>"],
  "requirements": ["<observable requirement>"],
  "stack": "<one line: languages/framework/storage>",
  "approach": "<short paragraph: architecture and main decisions>",
  "plan_steps": ["<ordered step>"],
  "implementation": {
    "conventions": ["<convention workers must follow>"],
    "files": [{"path": "index.html", "purpose": "<what this file holds>"}]
  },
  "converge": ["<definition of done item>"],
  "acceptance": [
    {"id": "AC-1", "statement": "<objectively testable check>", "tests": ["tests/test_app.py::test_something"]}
  ]
}
Lists such as non_goals may be [] but goals, requirements, plan_steps, implementation.files, converge and acceptance must be non-empty.
Every acceptance check must list at least one test id, and every test id must be a single token with no spaces."""


def build_spec_messages(request: str, intake: dict, repair: str | None = None) -> list:
    brief = {
        "summary": intake.get("summary"),
        "assumptions": [{k: a.get(k) for k in ("id", "text", "default")}
                        for a in intake.get("assumptions") or []],
    }
    user = (
        "REQUEST:\n" + request.strip()
        + "\n\nINTAKE (JSON; its assumptions are binding defaults):\n"
        + json.dumps(brief, indent=2)
        + "\n\nWrite the specification. Return JSON with exactly this shape:\n" + SPEC_SCHEMA
    )
    if repair:
        user += "\n\n" + repair
    return [{"role": "system", "content": SPEC_SYSTEM},
            {"role": "user", "content": user}]


def validate_spec(obj) -> list[str]:
    """Return validation errors for a raw spec reply (empty list == valid)."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["top-level JSON must be an object"]
    for key in ("title", "summary", "stack", "approach"):
        if not nonempty_str(obj.get(key)):
            errs.append(f"{key} must be a non-empty string")
    for key in ("goals", "requirements", "plan_steps", "converge"):
        value = obj.get(key)
        if not isinstance(value, list) or not value or not all(nonempty_str(x) for x in value):
            errs.append(f"{key} must be a non-empty list of strings")
    non_goals = obj.get("non_goals")
    if not isinstance(non_goals, list) or not all(nonempty_str(x) for x in non_goals):
        errs.append("non_goals must be a list of strings (use [] when none)")

    impl = obj.get("implementation")
    if not isinstance(impl, dict):
        errs.append("implementation must be an object with conventions and files")
    else:
        conv = impl.get("conventions")
        if not isinstance(conv, list) or not all(nonempty_str(x) for x in conv):
            errs.append("implementation.conventions must be a list of strings (use [] when none)")
        files = impl.get("files")
        if not isinstance(files, list) or not files:
            errs.append("implementation.files must be a non-empty list of {path, purpose}")
        else:
            for i, f in enumerate(files):
                if not isinstance(f, dict):
                    errs.append(f"implementation.files[{i}] must be an object with path and purpose")
                    continue
                raw_path = f.get("path")
                path = clean_path(raw_path) if isinstance(raw_path, str) else raw_path
                if not valid_file_pattern(path):
                    errs.append(f"implementation.files[{i}].path must be a repo-relative path")
                if not nonempty_str(f.get("purpose")):
                    errs.append(f"implementation.files[{i}].purpose must be a non-empty string")

    acc = obj.get("acceptance")
    if not isinstance(acc, list) or not acc:
        errs.append("acceptance must be a non-empty list of acceptance checks")
    else:
        seen: set[str] = set()
        for i, check in enumerate(acc):
            where = f"acceptance[{i}]"
            if not isinstance(check, dict):
                errs.append(f"{where} must be an object")
                continue
            cid = check.get("id")
            if not isinstance(cid, str) or not AC_ID_RE.match(cid.strip()):
                errs.append(f"{where}.id must look like AC-1")
            else:
                cid = cid.strip().upper()
                if cid in seen:
                    errs.append(f"duplicate acceptance id {cid}")
                seen.add(cid)
                where = f"acceptance check {cid}"
            if not nonempty_str(check.get("statement")):
                errs.append(f"{where}: statement must be a non-empty string")
            tests = check.get("tests")
            if not isinstance(tests, list) or not tests:
                errs.append(f"{where}: tests must list at least one test id -- every check maps to a test")
            else:
                for t in tests:
                    if not is_test_ref(t):
                        errs.append(f"{where}: {t!r} is not a concrete test id "
                                    "(single token, e.g. tests/test_app.py::test_x)")
    return list(dict.fromkeys(errs))


def normalise_spec(obj: dict) -> dict:
    """Normalised spec (call only after ``validate_spec`` passed)."""
    impl = obj["implementation"]
    files = []
    for f in impl["files"]:
        files.append({"path": clean_path(f["path"]), "purpose": f["purpose"].strip()})
    acceptance = []
    for check in obj["acceptance"]:
        tests = []
        for t in check["tests"]:
            t = t.strip()
            if t not in tests:
                tests.append(t)
        acceptance.append({
            "id": check["id"].strip().upper(),
            "statement": check["statement"].strip(),
            "tests": tests,
        })
    return {
        "title": obj["title"].strip(),
        "summary": obj["summary"].strip(),
        "goals": [x.strip() for x in obj["goals"]],
        "non_goals": [x.strip() for x in obj["non_goals"]],
        "requirements": [x.strip() for x in obj["requirements"]],
        "stack": obj["stack"].strip(),
        "approach": obj["approach"].strip(),
        "plan_steps": [x.strip() for x in obj["plan_steps"]],
        "implementation": {
            "conventions": [x.strip() for x in impl["conventions"]],
            "files": files,
        },
        "converge": [x.strip() for x in obj["converge"]],
        "acceptance": acceptance,
    }


def run_spec(request: str, intake: dict, client, cfg: dict, *, calls: list, task_id: str,
             max_rounds: int = 3) -> dict:
    """Run the SPEC stage.  Returns the normalised spec (with model)."""
    raw, used = ask_json(
        "spec", client, cfg,
        lambda repair: build_spec_messages(request, intake, repair),
        validate_spec, calls=calls, task_id=task_id, max_rounds=max_rounds,
    )
    spec = normalise_spec(raw)
    spec["model"] = used
    return spec


# ---------------------------------------------------------------------------
# spec.md rendering, parsing and the acceptance-check proof
# ---------------------------------------------------------------------------

# Every character Python's str.splitlines() treats as a line boundary.  A cell
# must stay on one physical markdown line, so these are normalised to a space
# (not just "\n", which let \r, \r\n, U+2028 and U+2029 split an AC row).
_LINE_BREAK_RE = re.compile(r"[\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029]+")


def _cell(text) -> str:
    return _LINE_BREAK_RE.sub(" ", str(text).replace("|", "\\|")).strip()


def render_spec_md(spec: dict, tasks: list[dict] | None = None,
                   waves: list[list[str]] | None = None, intake: dict | None = None) -> str:
    """Render the Spec Kit ordered spec.md, including the acceptance-check table."""
    lines = [f"# {spec['title']}", ""]

    # 1. Specify
    lines += ["## Specify", "", spec["summary"], "", "### Goals", ""]
    lines += [f"- {g}" for g in spec["goals"]] or ["- (none)"]
    lines += ["", "### Non-goals", ""]
    lines += [f"- {g}" for g in spec["non_goals"]] or ["- None stated."]
    assumptions = (intake or {}).get("assumptions") or []
    if assumptions:
        lines += ["", "### Assumptions (defaults recorded at intake)", ""]
        for a in assumptions:
            why = f" — {a['why']}" if a.get("why") else ""
            lines.append(f"- **{a.get('id', 'A')}** {a['text']} — default: **{a['default']}**{why}")
    lines += ["", "### Requirements", ""]
    lines += [f"- {r}" for r in spec["requirements"]]

    # 2. Plan
    lines += ["", "## Plan", ""]
    lines += [f"- **Stack:** {spec['stack']}", f"- **Approach:** {spec['approach']}", "", "### Steps", ""]
    lines += [f"{i}. {s}" for i, s in enumerate(spec["plan_steps"], 1)]

    # 3. Tasks
    lines += ["", "## Tasks", ""]
    if tasks:
        if waves:
            for i, wave in enumerate(waves, 1):
                lines.append(f"- **Wave {i} (parallel):** " + ", ".join(wave))
            lines.append("")
        lines += ["| Task | Title | Files it may touch | Depends on | Test | Acceptance | Hard |",
                  "|---|---|---|---|---|---|---|"]
        for t in tasks:
            files = ", ".join(f"`{f}`" for f in t["files"])
            deps = ", ".join(t["depends_on"]) or "—"
            acc = ", ".join(t["acceptance"])
            lines.append(f"| {t['id']} | {_cell(t['title'])} | {files} | {deps} | "
                         f"`{t['test']}` | {acc} | {'yes' if t.get('hard') else 'no'} |")
    else:
        lines.append("_Filled by the DAG stage._")

    # 4. Implement
    lines += ["", "## Implement", "", "### Conventions", ""]
    lines += [f"- {c}" for c in spec["implementation"]["conventions"]] or ["- None stated."]
    lines += ["", "### Files", "", "| File | Purpose |", "|---|---|"]
    for f in spec["implementation"]["files"]:
        lines.append(f"| `{f['path']}` | {_cell(f['purpose'])} |")

    # 5. Converge
    lines += ["", "## Converge", "", "### Definition of done", ""]
    lines += [f"- {c}" for c in spec["converge"]]
    lines += ["", "### Acceptance checks", "",
              "| ID | Acceptance check | Tests |", "|---|---|---|"]
    for ac in spec["acceptance"]:
        tests = ", ".join(f"`{t}`" for t in ac["tests"])
        lines.append(f"| {ac['id']} | {_cell(ac['statement'])} | {tests} |")
    return "\n".join(lines) + "\n"


def parse_spec_md(text: str) -> dict:
    """Parse a spec.md: section headings in order plus the acceptance-check rows."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    sections = [m.group(1).strip() for m in re.finditer(r"^##\s+(.+?)\s*$", text, re.M)]
    acceptance = []
    in_acc = False
    # Split only on real newlines: str.splitlines() also breaks on U+2028/U+2029
    # and would cut an acceptance row written with those characters in half.
    for line in text.split("\n"):
        if re.match(r"^#{2,4}\s+Acceptance checks\s*$", line.strip(), re.I):
            in_acc = True
            continue
        if in_acc:
            if re.match(r"^#{1,6}\s+", line.strip()):
                break
            m = re.match(r"^\|\s*([^|]+?)\s*\|\s*(.*?)\s*(?<!\\)\|\s*(.*?)\s*\|\s*$", line)
            if not m:
                continue
            cid = m.group(1).strip()
            if not AC_ID_RE.match(cid):
                continue  # header / separator rows
            stmt = _LINE_BREAK_RE.sub(" ", m.group(2).replace("\\|", "|")).strip()
            tests_raw = m.group(3).strip()
            tests = re.findall(r"`([^`]+)`", tests_raw)
            if not tests and tests_raw:
                tests = [t.strip().strip("`") for t in tests_raw.split(",") if t.strip()]
            acceptance.append({"id": cid.upper(), "statement": stmt, "tests": tests})
    return {"sections": sections, "acceptance": acceptance}


def check_spec_md(text: str) -> list[str]:
    """Verify spec.md carries the five Spec Kit sections in order and mapped checks."""
    errs: list[str] = []
    parsed = parse_spec_md(text)
    sections = parsed["sections"]
    missing = [s for s in KNOWN_SECTIONS if s not in sections]
    if missing:
        errs.append("spec.md missing Spec Kit sections: " + ", ".join(missing))
    positions = [sections.index(s) for s in KNOWN_SECTIONS if s in sections]
    if positions != sorted(positions):
        errs.append("spec.md sections are not in Spec Kit order: "
                    + ", ".join(KNOWN_SECTIONS))
    rows = parsed["acceptance"]
    if not rows:
        errs.append("spec.md has no acceptance-check table (### Acceptance checks with ID | Check | Tests)")
    seen: set[str] = set()
    for row in rows:
        if row["id"] in seen:
            errs.append(f"duplicate acceptance check {row['id']} in spec.md")
        seen.add(row["id"])
        if not row["statement"]:
            errs.append(f"{row['id']}: empty acceptance-check statement in spec.md")
        if not row["tests"]:
            errs.append(f"{row['id']}: no test mapped in spec.md")
        for t in row["tests"]:
            if not is_test_ref(t):
                errs.append(f"{row['id']}: spec.md test {t!r} is not a concrete test id")
    return list(dict.fromkeys(errs))


# ---------------------------------------------------------------------------
# Offline spec summary / coverage report (no payload dump)
# ---------------------------------------------------------------------------

# A summary is a pure, read-only projection: counts, ids and coverage only.
# Free text from the spec/tasks (title, summary, statements, purposes, goals,
# task titles...) is never copied in, and any identifier that does not match
# its strict format (AC-n, task id, repo-relative path, concrete test id) is
# counted as a gap instead of being echoed -- so a poisoned spec cannot leak
# secrets/prompts through the report.  Collections are capped so a huge or
# corrupt artifact is refused rather than scanned without bound.
MAX_SUMMARY_ITEMS = 1000
# DAG task ids are T-1, T-2, ...; anything else is a gap, never echoed, so a
# secret-shaped string parked in an id field cannot ride out in the report.
_TASK_ID_RE = re.compile(r"^T-\d+$")


def _bounded(value, what: str) -> list:
    if not isinstance(value, list):
        return []
    if len(value) > MAX_SUMMARY_ITEMS:
        raise VibeError(f"spec summary input too large: {what} has more than "
                        f"{MAX_SUMMARY_ITEMS} entries")
    return value


def spec_summary(spec: dict, tasks: list[dict] | None = None) -> dict:
    """Offline coverage report for a spec and, optionally, its DAG tasks.

    Returns counts, per-check test/task coverage, uncovered files and coded
    gaps.  No free-text payload is included.  ``complete`` is only True when
    tasks were supplied and every acceptance check, mapped test and spec file
    is covered with no gaps; without tasks coverage is unknown (``None``),
    never assumed.  Malformed nested state becomes gaps (fail closed);
    wrong top-level types and oversized collections raise ``VibeError``.
    """
    if not isinstance(spec, dict):
        raise VibeError("spec summary needs a spec object")
    if tasks is not None and not isinstance(tasks, list):
        raise VibeError("spec summary tasks must be a list or None")
    gaps: list[dict] = []

    def gap(kind: str, ident=None, ref=None) -> None:
        gaps.append({"kind": kind, "id": ident, "ref": ref})

    def section_count(name: str, value) -> int:
        if not isinstance(value, list):
            gap("invalid_section", name)
            return 0
        return len(_bounded(value, name))

    counts = {name: section_count(name, spec.get(name))
              for name in ("goals", "non_goals", "requirements",
                           "plan_steps", "converge")}

    impl = spec.get("implementation")
    if not isinstance(impl, dict):
        gap("invalid_section", "implementation")
        impl = {}
    counts["conventions"] = section_count("conventions", impl.get("conventions"))

    files: list[str] = []
    seen_files: set[str] = set()
    raw_files = impl.get("files")
    if not isinstance(raw_files, list):
        gap("invalid_section", "files")
        raw_files = []
    for entry in _bounded(raw_files, "implementation.files"):
        raw = entry.get("path") if isinstance(entry, dict) else None
        path = clean_path(raw) if isinstance(raw, str) else None
        if not valid_file_pattern(path):
            gap("invalid_file_path")
        elif path in seen_files:
            gap("duplicate_file", path)
        else:
            seen_files.add(path)
            files.append(path)
    if not files:
        gap("no_files")

    acceptance: list[dict] = []
    by_id: dict[str, dict] = {}
    raw_acc = spec.get("acceptance")
    if not isinstance(raw_acc, list):
        gap("invalid_section", "acceptance")
        raw_acc = []
    for entry in _bounded(raw_acc, "acceptance"):
        if not isinstance(entry, dict):
            gap("invalid_acceptance_id")
            continue
        cid = entry.get("id")
        cid = cid.strip().upper() if isinstance(cid, str) else ""
        if not AC_ID_RE.match(cid):
            gap("invalid_acceptance_id")
            continue
        if cid in by_id:
            gap("duplicate_acceptance", cid)
            continue
        tests: list[str] = []
        raw_tests = entry.get("tests")
        if not isinstance(raw_tests, list):
            gap("acceptance_without_tests", cid)
            raw_tests = []
        for t in _bounded(raw_tests, f"{cid} tests"):
            if not is_test_ref(t):
                gap("invalid_test_id", cid)
            elif t not in tests:
                tests.append(t)
        if not tests and isinstance(entry.get("tests"), list):
            gap("acceptance_without_tests", cid)
        row = {"id": cid, "tests": tests, "covered_by": [],
               "uncovered_tests": list(tests)}
        by_id[cid] = row
        acceptance.append(row)
    if not acceptance:
        gap("no_acceptance_checks")

    mapped = {t for row in acceptance for t in row["tests"]}
    counts.update({
        "files": len(files),
        "acceptance_checks": len(acceptance),
        "mapped_tests": len(mapped),
        "test_mappings": sum(len(r["tests"]) for r in acceptance),
        "tasks": 0, "hard_tasks": 0,
    })

    tasks_provided = tasks is not None
    touched: set[str] = set()
    if tasks_provided:
        task_ids: set[str] = set()
        parsed: list[dict] = []
        for entry in _bounded(tasks, "tasks"):
            if not isinstance(entry, dict):
                gap("invalid_task")
                continue
            tid = entry.get("id")
            if not isinstance(tid, str) or not _TASK_ID_RE.match(tid):
                gap("invalid_task")
                continue
            if tid in task_ids:
                gap("duplicate_task", tid)
                continue
            task_ids.add(tid)
            parsed.append(entry)
        counts["tasks"] = len(parsed)
        counts["hard_tasks"] = sum(1 for t in parsed if t.get("hard") is True)

        for task in parsed:
            tid = task["id"]

            def str_list(name: str) -> list:
                value = task.get(name)
                if not isinstance(value, list):
                    gap("invalid_task_field", tid, name)
                    return []
                return _bounded(value, f"task {name}")

            for raw in str_list("files"):
                path = clean_path(raw) if isinstance(raw, str) else None
                if not valid_file_pattern(path):
                    gap("invalid_task_field", tid, "files")
                elif path not in seen_files:
                    gap("task_file_not_in_spec", tid, path)
                else:
                    touched.add(path)
            for dep in str_list("depends_on"):
                if not isinstance(dep, str) or not _TASK_ID_RE.match(dep):
                    gap("invalid_task_field", tid, "depends_on")
                elif dep == tid:
                    gap("task_self_dependency", tid, dep)
                elif dep not in task_ids:
                    gap("task_unknown_dependency", tid, dep)
            test = task.get("test")
            test_ok = is_test_ref(test)
            if not test_ok:
                gap("invalid_task_field", tid, "test")
            claims = str_list("acceptance")
            if not claims:
                gap("task_without_acceptance", tid)
            for raw in claims:
                cid = raw.strip().upper() if isinstance(raw, str) else ""
                if not AC_ID_RE.match(cid):
                    gap("invalid_task_field", tid, "acceptance")
                    continue
                row = by_id.get(cid)
                if row is None:
                    gap("task_unknown_acceptance", tid, cid)
                    continue
                if tid not in row["covered_by"]:
                    row["covered_by"].append(tid)
                if test_ok:
                    if test in row["tests"]:
                        if test in row["uncovered_tests"]:
                            row["uncovered_tests"].remove(test)
                    else:
                        gap("task_test_not_mapped", tid, cid)
        for row in acceptance:
            if not row["covered_by"]:
                gap("acceptance_not_covered", row["id"])
            for t in row["uncovered_tests"]:
                gap("test_not_covered", row["id"], t)

    uncovered_files = [f for f in files if f not in touched] if tasks_provided else []
    for f in uncovered_files:
        gap("file_not_touched", f)

    def pct(done: int, total: int):
        if not tasks_provided or not total:
            return None
        return round(100.0 * done / total, 1)

    acc_pct = pct(sum(1 for r in acceptance if r["covered_by"]), len(acceptance))
    test_pct = pct(sum(len(r["tests"]) - len(r["uncovered_tests"]) for r in acceptance),
                   counts["test_mappings"])
    coverage_complete = None
    if tasks_provided:
        coverage_complete = bool(acceptance) and acc_pct == 100.0 \
            and test_pct == 100.0 and not uncovered_files
    gaps.sort(key=lambda g: (g["kind"], g["id"] or "", g["ref"] or ""))
    return {
        "counts": counts,
        "files": files,
        "uncovered_files": uncovered_files,
        "acceptance": acceptance,
        "tasks_provided": tasks_provided,
        "coverage_complete": coverage_complete,
        "acceptance_covered_pct": acc_pct,
        "tests_covered_pct": test_pct,
        "gaps": gaps,
        "complete": bool(tasks_provided and coverage_complete and not gaps),
    }


def render_spec_summary(summary: dict) -> str:
    """Compact markdown for a ``spec_summary`` dict (ids/counts only).

    Defensive on hand-built input: only strictly formatted ids, paths and
    test refs are rendered; anything else is shown as ``(invalid)`` and the
    listing is capped, so this cannot become a payload dump either.
    """
    if not isinstance(summary, dict):
        raise VibeError("spec summary render needs a summary object")

    def safe(value, kind: str) -> str:
        if kind == "ac" and isinstance(value, str) and AC_ID_RE.match(value):
            return value.upper()
        if kind == "task" and isinstance(value, str) and _TASK_ID_RE.match(value):
            return value
        if kind == "path" and valid_file_pattern(value):
            return value
        if kind == "test" and is_test_ref(value):
            return value
        if kind == "word" and isinstance(value, str) \
                and re.fullmatch(r"[a-z_]{1,64}", value):
            return value
        return "(invalid)"

    def num(value) -> str:
        return str(value) if isinstance(value, int) and not isinstance(value, bool) \
            and 0 <= value <= 10 ** 9 else "?"

    def pct(value) -> str:
        if isinstance(value, (int, float)) and not isinstance(value, bool) \
                and 0 <= value <= 100:
            return f"{value:.1f}%"
        return "unknown"

    counts = summary.get("counts") if isinstance(summary.get("counts"), dict) else {}
    lines = [
        "# Spec summary",
        "",
        f"- Acceptance checks: {num(counts.get('acceptance_checks'))} "
        f"(covered {pct(summary.get('acceptance_covered_pct'))})",
        f"- Mapped tests: {num(counts.get('mapped_tests'))} "
        f"(covered {pct(summary.get('tests_covered_pct'))})",
        f"- Files: {num(counts.get('files'))}  Tasks: {num(counts.get('tasks'))} "
        f"(hard {num(counts.get('hard_tasks'))})",
        f"- Complete: {'yes' if summary.get('complete') is True and not summary.get('gaps') else 'no'}",
        "",
        "| Check | Tests | Covered by | Uncovered tests |",
        "|---|---|---|---|",
    ]
    rows = summary.get("acceptance")
    rows = rows[:MAX_SUMMARY_ITEMS] if isinstance(rows, list) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        tests = row.get("tests") if isinstance(row.get("tests"), list) else []
        covered = row.get("covered_by") if isinstance(row.get("covered_by"), list) else []
        uncovered = row.get("uncovered_tests") \
            if isinstance(row.get("uncovered_tests"), list) else []
        lines.append(
            f"| {safe(row.get('id'), 'ac')} "
            f"| {', '.join(safe(t, 'test') for t in tests[:MAX_SUMMARY_ITEMS]) or '—'} "
            f"| {', '.join(safe(t, 'task') for t in covered[:MAX_SUMMARY_ITEMS]) or '—'} "
            f"| {', '.join(safe(t, 'test') for t in uncovered[:MAX_SUMMARY_ITEMS]) or '—'} |")
    gaps = summary.get("gaps")
    gaps = gaps[:MAX_SUMMARY_ITEMS] if isinstance(gaps, list) else []
    lines += ["", f"## Gaps ({len(gaps)})", ""]
    if gaps:
        for g in gaps:
            if not isinstance(g, dict):
                continue
            ident = g.get("id")
            shown = next((safe(ident, k) for k in ("ac", "task", "path", "word")
                          if safe(ident, k) != "(invalid)"), "—")
            ref = g.get("ref")
            shown_ref = next((safe(ref, k) for k in ("ac", "task", "path", "test", "word")
                              if safe(ref, k) != "(invalid)"), None)
            suffix = f" ({shown_ref})" if shown_ref else ""
            lines.append(f"- {safe(g.get('kind'), 'word')}: {shown}{suffix}")
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"
