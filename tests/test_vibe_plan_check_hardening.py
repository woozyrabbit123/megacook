"""check_run_dir must fail closed on hostile artifacts, never hang or escape.

The run directory is the proof gate for a vibe plan, so its three artifacts
(spec.md, 02-spec.json, dag.json) are read as bounded regular files without
following symlinks, parsed as strict JSON (no duplicate keys, no non-finite
constants, deep nesting reported rather than raised), and duplicate
acceptance ids are reported explicitly instead of being collapsed by the
md<->json comparison.
"""
import copy
import json
import os
import signal

import pytest

from megacook.vibe import check_run_dir
from megacook.vibe.spec import render_spec_md

SPEC = {
    "title": "Tiny",
    "summary": "A tiny app.",
    "goals": ["Do the thing"],
    "non_goals": [],
    "requirements": ["The thing works"],
    "stack": "plain HTML",
    "approach": "One page.",
    "plan_steps": ["Write the page"],
    "implementation": {
        "conventions": [],
        "files": [{"path": "index.html", "purpose": "the page"}],
    },
    "converge": ["All acceptance checks pass"],
    "acceptance": [
        {"id": "AC-1", "statement": "The thing works.",
         "tests": ["tests/test_thing.py::test_works"]},
    ],
}
TASKS = [
    {"id": "T-1", "title": "Page", "files": ["index.html"], "depends_on": [],
     "test": "tests/test_thing.py::test_works", "acceptance": ["AC-1"],
     "hard": False},
]
WAVES = [["T-1"]]
ARTIFACTS = ("spec.md", "02-spec.json", "dag.json")


def _run_dir(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "02-spec.json").write_text(json.dumps(SPEC, indent=2))
    (run / "dag.json").write_text(json.dumps({"tasks": TASKS, "waves": WAVES}, indent=2))
    (run / "spec.md").write_text(render_spec_md(copy.deepcopy(SPEC), TASKS, WAVES))
    assert check_run_dir(run) == []
    return run


def _check_promptly(run, seconds=5):
    """check_run_dir with a hard alarm so a FIFO hang fails instead of stalling."""
    def _boom(signum, frame):
        raise TimeoutError("check_run_dir did not return promptly")
    old = signal.signal(signal.SIGALRM, _boom)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return check_run_dir(run)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def test_genuine_run_dir_still_verifies(tmp_path):
    assert check_run_dir(_run_dir(tmp_path)) == []


@pytest.mark.parametrize("name", ARTIFACTS)
def test_symlinked_artifact_is_a_problem_and_target_not_read(tmp_path, name):
    run = _run_dir(tmp_path)
    outside = tmp_path / "outside"
    outside.write_text((run / name).read_text())  # identical, would verify if read
    (run / name).unlink()
    (run / name).symlink_to(outside)
    errs = _check_promptly(run)
    assert any(name in e and ("symlink" in e or "regular file" in e) for e in errs), errs


@pytest.mark.parametrize("name", ARTIFACTS)
def test_fifo_artifact_is_a_problem_not_a_hang(tmp_path, name):
    run = _run_dir(tmp_path)
    (run / name).unlink()
    os.mkfifo(run / name)
    errs = _check_promptly(run)
    assert any(name in e and "regular file" in e for e in errs), errs


@pytest.mark.parametrize("name", ARTIFACTS)
def test_oversized_artifact_is_a_problem(tmp_path, name):
    run = _run_dir(tmp_path)
    pad = "x" if name.endswith(".md") else " "
    with (run / name).open("a") as fh:
        fh.write("\n" + pad * (1024 * 1024))
    errs = _check_promptly(run)
    assert any(name in e and ("too large" in e or "exceeds" in e) for e in errs), errs


def test_directory_artifact_is_a_problem(tmp_path):
    run = _run_dir(tmp_path)
    (run / "dag.json").unlink()
    (run / "dag.json").mkdir()
    errs = _check_promptly(run)
    assert any("dag.json" in e and "regular file" in e for e in errs), errs


def test_invalid_utf8_spec_md_is_a_problem_not_raised(tmp_path):
    run = _run_dir(tmp_path)
    (run / "spec.md").write_bytes(b"# Tiny\n\xff\xfe not utf-8\n")
    errs = _check_promptly(run)
    assert any("spec.md" in e for e in errs), errs


@pytest.mark.parametrize("name,dupe", [
    ("02-spec.json", '{"title": "Forged", '),
    ("dag.json", '{"tasks": [], '),
])
def test_duplicate_json_keys_refused(tmp_path, name, dupe):
    run = _run_dir(tmp_path)
    text = (run / name).read_text()
    (run / name).write_text(dupe + text[1:])
    errs = _check_promptly(run)
    assert any(name in e and "duplicate key" in e for e in errs), errs


@pytest.mark.parametrize("name,constant", [
    ("02-spec.json", "NaN"),
    ("02-spec.json", "Infinity"),
    ("dag.json", "-Infinity"),
    ("dag.json", "1e999"),
])
def test_non_finite_json_constants_refused(tmp_path, name, constant):
    run = _run_dir(tmp_path)
    text = (run / name).read_text()
    (run / name).write_text('{"extra": %s, ' % constant + text[1:])
    errs = _check_promptly(run)
    assert any(name in e and "unreadable JSON" in e for e in errs), errs


@pytest.mark.parametrize("name", ["02-spec.json", "dag.json"])
def test_deeply_nested_json_is_a_problem_not_raised(tmp_path, name):
    run = _run_dir(tmp_path)
    (run / name).write_text("[" * 10000 + "]" * 10000)
    errs = _check_promptly(run)
    assert any(name in e and "unreadable JSON" in e for e in errs), errs


def test_duplicate_acceptance_id_in_json_reported_before_comparison(tmp_path):
    run = _run_dir(tmp_path)
    spec = json.loads((run / "02-spec.json").read_text())
    # Second AC-1 with a different statement: collapsing by id would make the
    # md<->json comparison report a statement drift (last row wins) instead of
    # naming the real problem.
    spec["acceptance"].append(
        {"id": "AC-1", "statement": "Something else entirely.",
         "tests": ["tests/test_thing.py::test_works"]})
    (run / "02-spec.json").write_text(json.dumps(spec))
    errs = _check_promptly(run)
    assert any("02-spec.json" in e and "duplicate acceptance-check id AC-1" in e
               for e in errs), errs
    assert not any("statement for AC-1 differ" in e for e in errs), errs


def test_duplicate_acceptance_id_in_md_reported_before_comparison(tmp_path):
    run = _run_dir(tmp_path)
    with (run / "spec.md").open("a") as fh:
        fh.write("| AC-1 | Something else entirely. | "
                 "`tests/test_thing.py::test_works` |\n")
    errs = _check_promptly(run)
    assert any("spec.md" in e and "duplicate acceptance-check id AC-1" in e
               for e in errs), errs
    assert not any("statement for AC-1 differ" in e for e in errs), errs
