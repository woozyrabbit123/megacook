"""Deterministic property/fuzz tests for the vibe spec.md and task-DAG parsers.

Every case is generated from a pinned seed with a bounded iteration count, and
every failing assertion prints the seed, case index and repr of the input so the
exact failure is reproducible.  The oracles are the documented contracts:

* markdown/spec parsing never raises: malformed text yields a clean, typed result
  and ``check_spec_md`` returns error strings (fail closed, no IndexError/TypeError);
* a statement with pipes, backslashes, backticks or line breaks survives the
  render -> parse round trip with pipes preserved and line breaks flattened;
* ``validate_spec`` / ``validate_tasks`` return only a list of error strings;
* ``parallel_waves`` is deterministic, dependency-safe, conflict-free and
  ``validate_waves`` agrees with it on every generated DAG.

Hypothesis is not required; only the standard library ``random`` is used.
"""
from __future__ import annotations

import copy
import itertools
import random
import re

import pytest

from megacook.vibe import (
    VibeError,
    check_spec_md,
    mapping_errors,
    parallel_waves,
    parse_spec_md,
    paths_conflict,
    render_dag_md,
    render_spec_md,
    tasks_conflict,
    validate_dag,
    validate_spec,
    validate_tasks,
    validate_waves,
)
from megacook.vibe.client import clean_path
from megacook.vibe.dag import normalise_tasks
from megacook.vibe.spec import KNOWN_SECTIONS, normalise_spec

SEED = 20261230
ITERATIONS = 300

_LINE_BREAK_RE = re.compile(r"[\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029]+")

SPEC_OK = {
    "title": "Fuzz tracker",
    "summary": "A small page that ticks a habit in the browser.",
    "goals": ["Add a habit", "Tick a habit for today"],
    "non_goals": ["Sync across devices"],
    "requirements": ["A habit can be added and listed", "A tick survives reload"],
    "stack": "plain HTML/CSS/JS with localStorage",
    "approach": "One static page; one pure function counts streaks.",
    "plan_steps": ["Write the store module", "Build the page shell"],
    "implementation": {
        "conventions": ["No external libraries"],
        "files": [
            {"path": "index.html", "purpose": "page shell"},
            {"path": "src/store.js", "purpose": "localStorage load/save"},
        ],
    },
    "converge": ["All acceptance checks pass"],
    "acceptance": [
        {"id": "AC-1", "statement": "Adding a habit stores it and shows it in the list.",
         "tests": ["tests/test_app.py::test_add_habit"]},
    ],
}

DAG_OK = {
    "tasks": [
        {"id": "T-1", "title": "Storage module", "files": ["src/store.js"], "depends_on": [],
         "test": "tests/test_app.py::test_add_habit", "acceptance": ["AC-1"], "hard": False},
    ]
}

_MD_ALPHABET = (
    "abcABC0123 |\\`#-*_.,:;()[]{}!?\t\r\n\x00\x1c\x85"
    "\u2028\u2029"
)


def _case(i, value):
    return f"fuzz seed={SEED} case={i} input={value!r}"


def _expected_statement(text: str) -> str:
    """Documented normalisation: line breaks flatten to a space, outer space stripped."""
    return _LINE_BREAK_RE.sub(" ", text).strip()


def _rand_json(rng, depth=0):
    atoms = [None, True, False, 0, 1, -1, 7, 1.5, float("nan"), float("inf"), "", "x",
             "|", "\\|", "a|b", "\u2028", "\x00", " tests/test_a.py::test_x ", "AC-1",
             [], {}, ["x"], {"x": 1}, [None], {"id": "AC-1"}]
    if depth >= 2 or rng.random() < 0.5:
        return rng.choice(atoms)
    keys = ["tasks", "id", "title", "files", "depends_on", "test", "acceptance", "hard",
            "statement", "tests", "implementation", "conventions", "goals", "requirements",
            "plan_steps", "converge", "non_goals", "additionalProperties", "path", "purpose"]
    if rng.random() < 0.45:
        return [_rand_json(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(keys): _rand_json(rng, depth + 1) for _ in range(rng.randint(0, 4))}


def _collect_leaf_paths(obj, prefix=()):
    paths = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            paths.append((prefix, k, v))
            paths.extend(_collect_leaf_paths(v, prefix + (k,)))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            paths.extend(_collect_leaf_paths(v, prefix + (idx,)))
    return paths


def _set_path(obj, prefix, key, value):
    cur = obj
    for part in prefix:
        cur = cur[part]
    cur[key] = value


def _mutate(rng, base, atoms):
    mutated = copy.deepcopy(base)
    for _ in range(rng.randint(1, 3)):
        # Re-collect paths each round so a prior mutation that deleted/replaced a
        # container cannot make the next mutation walk into a non-container.
        paths = _collect_leaf_paths(mutated)
        prefix, key, _old = rng.choice(paths)
        # Deep-copy atoms so a mutable placeholder can never be re-used as a
        # descendant of itself (which would create a cyclic tree).
        _set_path(mutated, prefix, key, copy.deepcopy(rng.choice(atoms)))
    return mutated


# ---------------------------------------------------------------------------
# spec.md parser: fuzz total shape + fail-closed error reporting
# ---------------------------------------------------------------------------

def test_parse_and_check_spec_md_fuzz_never_raise_and_return_typed_results():
    rng = random.Random(SEED)
    prefixes = [
        "",
        "## Specify\n### Acceptance checks\n",
        "## Specify\n## Plan\n### Acceptance checks\n| ID | Acceptance check | Tests |\n|---|---|---|\n",
    ]
    for i in range(ITERATIONS):
        body = "".join(rng.choice(_MD_ALPHABET) for _ in range(rng.randint(0, 120)))
        text = rng.choice(prefixes) + body
        try:
            parsed = parse_spec_md(text)
        except Exception as e:  # noqa: BLE001 - the oracle is "never raises"
            pytest.fail(f"{_case(i, text)}: parse_spec_md raised {type(e).__name__}: {e}")
        assert isinstance(parsed, dict) and set(parsed) == {"sections", "acceptance"}, _case(i, text)
        assert isinstance(parsed["sections"], list) and all(
            isinstance(s, str) for s in parsed["sections"]), _case(i, text)
        assert isinstance(parsed["acceptance"], list), _case(i, text)
        for row in parsed["acceptance"]:
            assert isinstance(row, dict) and set(row) == {"id", "statement", "tests"}, _case(i, text)
            assert isinstance(row["id"], str) and re.fullmatch(r"AC-\d+", row["id"]), _case(i, text)
            assert isinstance(row["statement"], str), _case(i, text)
            assert isinstance(row["tests"], list) and all(
                isinstance(t, str) for t in row["tests"]), _case(i, text)
        try:
            errs = check_spec_md(text)
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, text)}: check_spec_md raised {type(e).__name__}: {e}")
        assert isinstance(errs, list) and all(isinstance(e, str) for e in errs), _case(i, text)


def test_parse_spec_md_positive_and_negative_controls():
    # Positive control: a valid rendered spec parses and checks clean.
    text = render_spec_md(SPEC_OK)
    parsed = parse_spec_md(text)
    assert parsed["sections"] == list(KNOWN_SECTIONS)
    assert [r["id"] for r in parsed["acceptance"]] == ["AC-1"]
    assert parsed["acceptance"][0]["tests"] == SPEC_OK["acceptance"][0]["tests"]
    assert check_spec_md(text) == []

    # Negative controls: malformed documents fail closed with clean error strings.
    assert check_spec_md("")  # missing sections + no acceptance table
    no_table = text.replace("### Acceptance checks", "### Notes")
    assert any("no acceptance-check table" in e for e in check_spec_md(no_table))
    out_of_order = "# T\n## Plan\n## Specify\n## Tasks\n## Implement\n## Converge\n"
    assert any("order" in e for e in check_spec_md(out_of_order))
    broken_row = "## Specify\n## Plan\n## Tasks\n## Implement\n## Converge\n### Acceptance checks\n" \
                 "| ID | Acceptance check | Tests |\n|---|---|---|\n" \
                 "| AC-1 | missing test |  |\n| AC-2 |  | `tests/test_a.py::test_x` |\n| AC-3 | ok | `not a test id` |\n"
    errs = check_spec_md(broken_row)
    assert any("AC-1: no test mapped" in e for e in errs), errs
    assert any("AC-2: empty acceptance-check statement" in e for e in errs), errs
    assert any("AC-3: spec.md test" in e for e in errs), errs
    # A truncated/malformed table row is skipped, never a crash or bogus row.
    malformed = "### Acceptance checks\n| AC-1 | only two cells |\n| not-an-id | x | `tests/t.py::test_x` |\n"
    assert parse_spec_md(malformed)["acceptance"] == []


# ---------------------------------------------------------------------------
# The "pipe bug" class: statement round trip through render_spec_md
# ---------------------------------------------------------------------------

def test_pipe_backslash_and_line_break_statements_round_trip():
    rng = random.Random(SEED + 1)
    pieces = ["a", "b", "|", "\\", "`", "\n", "\r", "\r\n", "\u2028", "\u2029", " ", "  ",
              "\\|", "||", "\\\\", "x | y"]
    samples = ["".join(p) for p in itertools.product(pieces, repeat=2)]
    samples += ["".join(rng.choice(pieces) for _ in range(rng.randint(1, 12)))
                for _ in range(ITERATIONS)]
    checked = 0
    for i, statement in enumerate(samples):
        spec = copy.deepcopy(SPEC_OK)
        spec["acceptance"][0]["statement"] = statement
        if validate_spec(spec):
            continue  # whitespace-only statements are legitimately invalid
        checked += 1
        text = render_spec_md(spec)
        try:
            parsed = parse_spec_md(text)
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, statement)}: parse_spec_md raised {type(e).__name__}: {e}")
        rows = parsed["acceptance"]
        expected = _expected_statement(statement)
        assert len(rows) == 1, f"{_case(i, statement)}: rows={rows!r}"
        assert rows[0]["statement"] == expected, _case(i, statement)
        assert rows[0]["tests"] == SPEC_OK["acceptance"][0]["tests"], _case(i, statement)
        assert check_spec_md(text) == [], _case(i, statement)
    assert checked > ITERATIONS  # the property actually ran

    # Negative control: malformed rows with raw pipes do not crash the parser.
    assert isinstance(parse_spec_md("### Acceptance checks\n| AC-1 | a | b |\n")["acceptance"], list)
    # Positive control: escaped pipes in a hand-written row parse back to a pipe.
    parsed = parse_spec_md(
        "### Acceptance checks\n| AC-1 | ok \\| fail | `tests/test_a.py::test_x` |\n")
    assert parsed["acceptance"] == [
        {"id": "AC-1", "statement": "ok | fail", "tests": ["tests/test_a.py::test_x"]}
    ]


# ---------------------------------------------------------------------------
# validate_spec / validate_tasks: fail closed on arbitrary JSON-shaped input
# ---------------------------------------------------------------------------

def test_validate_spec_and_tasks_fuzz_never_raise_and_fail_closed():
    rng = random.Random(SEED + 2)
    for i in range(ITERATIONS):
        obj = _rand_json(rng)
        for name, fn in (("validate_spec", validate_spec), ("validate_tasks", validate_tasks)):
            try:
                errs = fn(obj)
            except Exception as e:  # noqa: BLE001
                pytest.fail(f"{name} {_case(i, obj)}: raised {type(e).__name__}: {e}")
            assert isinstance(errs, list) and all(isinstance(e, str) for e in errs), \
                f"{name} {_case(i, obj)}: {errs!r}"

    # Negative controls: non-object / non-list shapes get clean error strings.
    for bad in (None, [], "", 0, True, ["tasks"]):
        assert validate_spec(bad), repr(bad)
        assert validate_tasks(bad), repr(bad)

    # Positive controls: valid spec/DAG pass and normalise to a re-validatable shape.
    assert validate_spec(SPEC_OK) == []
    assert validate_tasks(DAG_OK) == []
    spec = normalise_spec(SPEC_OK)
    tasks = normalise_tasks(DAG_OK)
    assert validate_spec(dict(spec, acceptance=[
        {"id": a["id"], "statement": a["statement"], "tests": a["tests"]}
        for a in spec["acceptance"]]) ) == []
    assert validate_tasks({"tasks": tasks}) == []
    assert mapping_errors(spec, tasks) == []
    bad_tasks = copy.deepcopy(tasks)
    bad_tasks[0]["acceptance"] = ["AC-99"]
    assert any("unknown acceptance" in e for e in mapping_errors(spec, bad_tasks))


def test_mutated_spec_and_dag_never_raise_unexpected_errors():
    rng = random.Random(SEED + 3)
    atoms = [None, True, False, 0, -1, 3.5, "", "x", "AC-1", "|", "\\", "\u2028",
             [], ["x"], {}, {"x": 1}, "tests/test_a.py::test_x", "src/a.js"]
    for i in range(ITERATIONS):
        spec = _mutate(rng, SPEC_OK, atoms)
        try:
            errs = validate_spec(spec)
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"validate_spec {_case(i, spec)}: raised {type(e).__name__}: {e}")
        assert isinstance(errs, list) and all(isinstance(e, str) for e in errs), _case(i, spec)
        if not errs:
            normalised = normalise_spec(spec)
            assert isinstance(normalised, dict) and "acceptance" in normalised, _case(i, spec)

        dag = _mutate(rng, DAG_OK, atoms)
        try:
            errs = validate_tasks(dag)
            if not errs:
                assert validate_dag(dag, SPEC_OK) == [] or isinstance(validate_dag(dag, SPEC_OK), list)
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"validate_tasks {_case(i, dag)}: raised {type(e).__name__}: {e}")
        assert isinstance(errs, list) and all(isinstance(e, str) for e in errs), _case(i, dag)


# ---------------------------------------------------------------------------
# DAG scheduling and file-conflict model
# ---------------------------------------------------------------------------

_FILES = ["index.html", "styles.css", "src/a.js", "src/b.js", "src/*.js",
          "docs/readme.md", "docs/*", "assets/logo.png"]


def _gen_tasks(rng, n):
    tasks = []
    for idx in range(n):
        tid = f"T-{idx + 1}"
        deps = []
        if idx and rng.random() < 0.5:
            deps = sorted({f"T-{rng.randint(1, idx)}" for _ in range(rng.randint(1, min(idx, 2)))})
        files = sorted({rng.choice(_FILES) for _ in range(rng.randint(1, 2))})
        tasks.append({
            "id": tid, "title": f"Task {tid}", "files": files, "depends_on": deps,
            "test": "tests/test_a.py::test_x", "acceptance": ["AC-1"],
            "hard": rng.random() < 0.3,
        })
    return tasks


def test_parallel_waves_fuzz_is_consistent_conflict_free_and_order_independent():
    rng = random.Random(SEED + 4)
    for i in range(ITERATIONS):
        tasks = _gen_tasks(rng, rng.randint(1, 7))
        waves = parallel_waves(tasks)
        flat = [tid for wave in waves for tid in wave]
        ids = [t["id"] for t in tasks]
        assert sorted(flat) == sorted(ids) and len(flat) == len(set(flat)), _case(i, tasks)
        assert waves == parallel_waves(list(reversed(tasks))), \
            f"{_case(i, tasks)}: wave partition depends on task order"
        errs = validate_waves(tasks, waves)
        assert errs == [], f"{_case(i, tasks)}: validate_waves rejected own schedule: {errs}"
        where = {tid: w for w, wave in enumerate(waves) for tid in wave}
        by_id = {t["id"]: t for t in tasks}
        for wave in waves:
            for a, b in itertools.combinations(wave, 2):
                assert not tasks_conflict(by_id[a], by_id[b]), _case(i, tasks)
        for t in tasks:
            for dep in t["depends_on"]:
                assert where[dep] < where[t["id"]], _case(i, tasks)

    # Positive control: a conflict-free schedule validates.
    simple = _gen_tasks(random.Random(7), 4)
    assert validate_waves(simple, parallel_waves(simple)) == []
    # Negative controls: a cycle raises the documented VibeError, and tampered waves
    # are reported as error strings (not TypeError).
    cyclic = [{"id": "T-1", "files": ["a.js"], "depends_on": ["T-2"]},
              {"id": "T-2", "files": ["b.js"], "depends_on": ["T-1"]}]
    with pytest.raises(VibeError):
        parallel_waves(cyclic)
    shared = [{"id": "T-1", "files": ["index.html"], "depends_on": []},
              {"id": "T-2", "files": ["index.html"], "depends_on": []}]
    errs = validate_waves(shared, [["T-1", "T-2"]])
    assert any("share a file" in e for e in errs), errs
    backwards = [{"id": "T-1", "files": ["a.js"], "depends_on": ["T-2"]},
                 {"id": "T-2", "files": ["b.js"], "depends_on": []}]
    errs = validate_waves(backwards, [["T-1"], ["T-2"]])
    assert any("not earlier" in e for e in errs), errs
    assert all(isinstance(e, str) for e in validate_waves(simple, [[{"id": "T-1"}]]))


def test_paths_conflict_fuzz_is_symmetric_total_and_conservative():
    rng = random.Random(SEED + 5)
    alphabet = "ab/*?[]\\| ._-\t\u2028"
    paths = ["", "index.html", "src", "src/a.js", "src/*", "src/*.js", "docs/*",
             "docs/readme.md", "src/a.js"]
    paths += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
              for _ in range(ITERATIONS)]
    for i, a in enumerate(paths):
        for b in rng.sample(paths, min(len(paths), 12)):
            try:
                ab = paths_conflict(a, b)
                ba = paths_conflict(b, a)
            except Exception as e:  # noqa: BLE001
                pytest.fail(f"{_case(i, (a, b))}: raised {type(e).__name__}: {e}")
            assert isinstance(ab, bool) and ab == ba, _case(i, (a, b))
            if clean_path(a).rstrip("/"):
                assert paths_conflict(a, a), _case(i, a)

    # Positive controls: prefix, directory and glob overlaps conflict.
    assert paths_conflict("src/a.js", "src/a.js")
    assert paths_conflict("src", "src/a.js")
    assert paths_conflict("src/*.js", "src/a.js")
    assert paths_conflict("src/*", "src/a.js")
    # Negative control: genuinely disjoint files do not.
    assert not paths_conflict("src/a.js", "src/b.js")
    assert not paths_conflict("index.html", "docs/readme.md")
    for empty in ("", "src", "src/a.js"):
        assert paths_conflict("", empty) is False


def test_render_dag_md_escapes_pipes_and_flattens_line_breaks_in_titles():
    rng = random.Random(SEED + 6)
    pieces = ["Title", "|", "\\", "`", "\n", "\r\n", "\u2028", " ", "  ", "\\|", "a | b"]
    samples = ["".join(p) for p in itertools.product(pieces, repeat=2)]
    samples += ["".join(rng.choice(pieces) for _ in range(rng.randint(1, 8)))
                for _ in range(ITERATIONS)]
    for i, title in enumerate(samples):
        tasks = [{"id": "T-1", "title": title, "files": ["index.html"], "depends_on": [],
                  "test": "tests/test_a.py::test_x", "acceptance": ["AC-1"], "hard": False}]
        try:
            text = render_dag_md(tasks, parallel_waves(tasks))
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, title)}: render_dag_md raised {type(e).__name__}: {e}")
        rows = [line for line in text.split("\n") if line.startswith("| T-1 |")]
        assert len(rows) == 1, _case(i, title)
        cells = re.split(r"(?<!\\)\|", rows[0])[1:-1]
        assert len(cells) == 7, f"{_case(i, title)}: cells={cells!r}"
        assert cells[1].strip().replace("\\|", "|") == _expected_statement(title), _case(i, title)
