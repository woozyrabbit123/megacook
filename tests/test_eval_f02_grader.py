"""f02-tags-filter grader discrimination (mutant controls).

The grader's normalisation input cleans to ["health", "morning"], where
first-seen order and sorted order coincide, so a candidate that sorts tags
passed; and every habit in the filter tests had tags set, so a candidate
crashing on a never-tagged habit (bare ``h.tags.includes``) passed too.
These tests run the real node grader against the golden solution and
against mutants carrying exactly those defects: golden must pass every f02
test, each mutant must fail the named test(s). Mutants are declared in
task.json's selftest block so eval/selftest.py re-checks them too; the
transforms are duplicated here so this test fails on a grader/task.json
that lacks the discrimination, not just on one that declares it wrong.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TASK = REPO / "eval" / "tasks" / "f02-tags-filter"
GRADE = TASK / "grade" / "grade.test.mjs"
GOLDEN = TASK / "golden" / "src" / "habits.js"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not available"
)

ORDER_TEST = "f02: setTags preserves first-seen order, not sorted order"
UNTAGGED_TEST = "f02: filterByTag skips habits that were never tagged"
EMPTY_TEST = "f02: filterByTag returns [] for an empty or whitespace-only tag"

# (mutant id, [(old, new), ...], [test names that must fail])
MUTANTS = [
    (
        "tags-sorted-not-first-seen",
        [
            (
                "  habit.tags = cleaned;",
                "  habit.tags = [...cleaned].sort();",
            )
        ],
        [ORDER_TEST],
    ),
    (
        "filter-crashes-on-untagged",
        [
            (
                "    .filter((h) => (h.tags ?? []).includes(want))",
                "    .filter((h) => h.tags.includes(want))",
            )
        ],
        [UNTAGGED_TEST, EMPTY_TEST],
    ),
]


def _run_grader(tmp_path, source):
    workdir = tmp_path / "candidate"
    (workdir / "src").mkdir(parents=True)
    (workdir / "src" / "habits.js").write_text(source, encoding="utf-8")
    env = dict(os.environ, EVAL_WORKDIR=str(workdir))
    proc = subprocess.run(
        ["node", "--test", "--test-reporter=tap", str(GRADE)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    results = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"(not )?ok \d+ - (.+)", line.strip())
        if m:
            results[m.group(2).strip()] = m.group(1) is None
    return proc, results


def test_f02_grader_passes_golden(tmp_path):
    proc, results = _run_grader(tmp_path, GOLDEN.read_text(encoding="utf-8"))
    assert results, proc.stdout + proc.stderr
    assert all(results.values()), results
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    "mutant_id,replacements,must_fail", MUTANTS, ids=[m[0] for m in MUTANTS]
)
def test_f02_grader_rejects_mutant(tmp_path, mutant_id, replacements, must_fail):
    source = GOLDEN.read_text(encoding="utf-8")
    for old, new in replacements:
        assert source.count(old) == 1, f"{mutant_id}: patch target not unique"
        source = source.replace(old, new)
    proc, results = _run_grader(tmp_path, source)
    for name in must_fail:
        assert results.get(name) is False, (
            f"{mutant_id} must fail {name!r}; grader results: {results}"
        )
    assert proc.returncode != 0


def test_f02_task_json_registers_checks_and_mutants():
    task = json.loads((TASK / "task.json").read_text(encoding="utf-8"))
    checks = {c["id"]: c["tests"] for c in task["checks"]}
    assert checks.get("f02-tag-first-seen-order") == [ORDER_TEST]
    assert checks.get("f02-filter-untagged-habits") == [UNTAGGED_TEST]
    assert checks.get("f02-filter-empty-tag") == [EMPTY_TEST]
    grade_text = GRADE.read_text(encoding="utf-8")
    for tests in checks.values():
        for name in tests:
            assert f'test("{name}"' in grade_text, f"check test missing: {name}"
    mutants = {m["id"]: m for m in task["selftest"]["mutants"]}
    for mutant_id, _replacements, _must_fail in MUTANTS:
        assert mutant_id in mutants, f"selftest mutant not declared: {mutant_id}"
        assert mutants[mutant_id]["expect_fail"]
