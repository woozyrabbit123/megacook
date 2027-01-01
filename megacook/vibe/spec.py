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
