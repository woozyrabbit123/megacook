"""goal9_scoreboard evidence integrity: duplicates/malformed/injection.

The scoreboard is a trusted record: a duplicate (task, engine) row must not
silently overwrite earlier evidence, a malformed row must be a clean
file:line error (not a traceback, not a silently flipped winner), and
row/task text must not inject markdown into the record.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

CREW = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew"
sys.path.insert(0, str(CREW))

import goal9_scoreboard  # noqa: E402


def _row(task_id="a01-demo", engine="opencode", passed=True, time_s=12.0, **over):
    row = {
        "ts": "2026-12-30T05:51:58Z",
        "run_id": f"{engine}-deepseek-v4.1-flash",
        "task_id": task_id,
        "kind": "app",
        "builder": f"/usr/bin/python3 crew_worker.py --engine {engine} --model m",
        "pass": passed,
        "pass_rate": 1.0 if passed else 0.5,
        "checks": {"passed": 3 if passed else 1, "total": 3},
        "tests": {"passed": 7 if passed else 2, "total": 7},
        "time_s": time_s,
        "tokens": None,
        "failing_checks": [] if passed else ["c2"],
        "errors": [],
        "builder_meta": {"engine": engine},
    }
    row.update(over)
    return row


def _setup(tmp_path, rows_by_file, task=None):
    tasks = tmp_path / "tasks" / "a01-demo"
    tasks.mkdir(parents=True)
    (tasks / "task.json").write_text(json.dumps(task or {
        "id": "a01-demo", "title": "Demo app", "kind": "app",
        "checks": [{}, {}, {}], "prompt": "Build a demo app"}))
    paths = []
    for name, lines in rows_by_file.items():
        p = tmp_path / name
        p.write_text("".join(
            (line if isinstance(line, str) else json.dumps(line)) + "\n"
            for line in lines))
        paths.append(str(p))
    return paths


def _run(tmp_path, result_paths):
    md = tmp_path / "score.md"
    out = tmp_path / "score.jsonl"
    md.write_text("SENTINEL-MD")
    out.write_text("SENTINEL-JSONL")
    proc = subprocess.run(
        [sys.executable, str(CREW / "goal9_scoreboard.py"),
         "--tasks-dir", str(tmp_path / "tasks"),
         "--results", *result_paths,
         "--out-md", str(md), "--out-jsonl", str(out)],
        capture_output=True, text=True, timeout=60)
    return proc, md, out


def _assert_clean_failure(proc, md, out, *needles):
    assert proc.returncode != 0, proc.stdout
    assert "Traceback" not in proc.stderr
    for needle in needles:
        assert needle in proc.stderr, proc.stderr
    # Fail closed: a refused scoreboard must not clobber/replace evidence.
    assert md.read_text() == "SENTINEL-MD"
    assert out.read_text() == "SENTINEL-JSONL"


# --- duplicates must not silently overwrite --------------------------------

@pytest.mark.parametrize("first_pass", [True, False])
def test_duplicate_task_engine_rows_fail_closed(tmp_path, first_pass):
    paths = _setup(tmp_path, {
        "rows-a.jsonl": [_row(passed=first_pass)],
        "rows-b.jsonl": [_row(passed=not first_pass, time_s=99.0)],
    })
    proc, md, out = _run(tmp_path, paths)
    _assert_clean_failure(proc, md, out, "duplicate", "a01-demo", "opencode",
                          "rows-a.jsonl", "rows-b.jsonl")


def test_duplicate_within_one_file_fails_closed(tmp_path):
    paths = _setup(tmp_path, {"rows.jsonl": [_row(), _row()]})
    proc, md, out = _run(tmp_path, paths)
    _assert_clean_failure(proc, md, out, "duplicate", "rows.jsonl:1", "rows.jsonl:2")


def test_same_task_different_engines_still_ok(tmp_path):
    paths = _setup(tmp_path, {"rows.jsonl": [
        _row(engine="opencode"), _row(engine="goose", passed=False)]})
    proc, md, _out = _run(tmp_path, paths)
    assert proc.returncode == 0, proc.stderr
    assert "**Winner:** opencode (12.0s)" in md.read_text()


# --- malformed rows: clean file:line error, no traceback -------------------

@pytest.mark.parametrize("bad", [
    "[1, 2, 3]",                                   # non-object JSON
    '"just a string"',
    "not json at all",
    json.dumps({k: v for k, v in _row().items() if k != "task_id"}),
    json.dumps(_row(task_id=123)),
    json.dumps(_row(task_id="")),
    json.dumps(_row(builder=123)),
    json.dumps(_row(run_id=123)),
    json.dumps(_row(**{"pass": "yes"})),
    json.dumps(_row(pass_rate="high")),
    json.dumps(_row(pass_rate=float("nan"))),
    json.dumps(_row(checks={"passed": 9, "total": 3})),
    json.dumps(_row(checks={"passed": True, "total": 3})),
    json.dumps(_row(tests=None)),
    json.dumps(_row(time_s=-1)),
    json.dumps(_row(time_s=float("inf"))),
    json.dumps(_row(failing_checks="c2")),
    json.dumps(_row(failing_checks=[42])),
    json.dumps(_row(errors="boom")),
    json.dumps(_row(tokens={"total": "many"})),
])
def test_malformed_row_fails_cleanly_with_location(tmp_path, bad):
    paths = _setup(tmp_path, {"rows.jsonl": [_row(engine="goose"), bad]})
    proc, md, out = _run(tmp_path, paths)
    _assert_clean_failure(proc, md, out, "rows.jsonl:2")


def test_unknown_engine_row_fails_closed(tmp_path):
    paths = _setup(tmp_path, {"rows.jsonl": [
        _row(engine="mystery", run_id="mystery-1",
             builder="/usr/bin/python3 crew_worker.py --engine mystery")]})
    proc, md, out = _run(tmp_path, paths)
    _assert_clean_failure(proc, md, out, "rows.jsonl:1")


def test_no_rows_and_unmatched_pattern_fail_closed(tmp_path):
    paths = _setup(tmp_path, {"rows.jsonl": []})
    proc, md, out = _run(tmp_path, paths)
    _assert_clean_failure(proc, md, out)
    proc, md, out = _run(tmp_path, [str(tmp_path / "nope-*.jsonl")])
    _assert_clean_failure(proc, md, out, "nope-*.jsonl")


def test_duplicate_task_meta_id_fails_closed(tmp_path):
    paths = _setup(tmp_path, {"rows.jsonl": [_row()]})
    other = tmp_path / "tasks" / "a01-copy"
    other.mkdir()
    (other / "task.json").write_text(json.dumps(
        {"id": "a01-demo", "title": "Copy", "kind": "app", "checks": [],
         "prompt": "copy"}))
    proc, md, out = _run(tmp_path, paths)
    _assert_clean_failure(proc, md, out, "duplicate", "a01-demo")


def test_engine_key_tolerates_non_string_fields():
    assert goal9_scoreboard.engine_key({"run_id": 123, "builder": None}) == ""
    assert goal9_scoreboard.engine_key({"run_id": None, "builder": 42}) == ""
    assert goal9_scoreboard.engine_key("") == ""
    assert goal9_scoreboard.engine_key(
        {"run_id": "goose-x", "builder": 42}) == "goose"


# --- markdown injection renders as inert text ------------------------------

def test_markdown_injection_is_escaped(tmp_path):
    paths = _setup(
        tmp_path,
        {"rows.jsonl": [_row(
            passed=False,
            failing_checks=["x | injected\n## Fake heading",
                            "[click](https://example.invalid)"])]},
        task={"id": "a01-demo", "title": "Demo\n## Fake title [x](https://e.invalid)",
              "kind": "app|kind", "checks": [{}],
              "prompt": "build `code`\n## Fake prompt"})
    proc, md, _out = _run(tmp_path, paths)
    assert proc.returncode == 0, proc.stderr
    text = md.read_text()
    assert "\n## Fake" not in text
    assert "[click](https://example.invalid)" not in text
    assert "[x](https://e.invalid)" not in text
    assert "x \\| injected" in text
    # The arm row is still one table row (7 cells => 8 unescaped pipes).
    arm = [ln for ln in text.splitlines() if ln.startswith("| opencode run")]
    assert len(arm) == 1
    assert arm[0].count("|") - arm[0].count("\\|") == 8
