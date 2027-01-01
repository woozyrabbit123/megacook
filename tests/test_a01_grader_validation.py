"""a01 grader must catch stored XSS, streak loss on reload, and must
not false-fail spec-legal count labels.

The a01 spec only requires the done-count / habit-streak element text
to *contain* the number. The grader used to take the first integer in
the text, so a correct "2 habits, 1 done" / "7-day goal — streak 1"
false-failed while wrong counts could false-pass. It also never added
a habit name with HTML metacharacters (a candidate rendering names via
innerHTML — stored XSS, since names persist in localStorage — scored
full marks) and never asserted streaks after reload (persisting only
a done-flag passed).

These tests pin the new grader case, the anchored count parsers, and
the two selftest mutants that prove discrimination. The browser-backed
grader itself needs Chromium (not in CI), so the pure parsers are
exercised here by extracting them from grade/run.mjs and running them
under node when available; the wiring checks are pure Python.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TASK_DIR = REPO / "eval" / "tasks" / "a01-habit-tracker"
XSS_CASE_ID = "a01-habit-tracker-habit-name-escaped"
XSS_CASE_SUFFIX = "habit-name-escaped"
RELOAD_CASE_ID = "a01-habit-tracker-survives-reload"

# Must match PAYLOAD in grade/run.mjs.
PAYLOAD = '<img src=x onerror="window.__a01xss=1"> <b>bold</b>'

DONE_CASES = [
    # (label, expected) — golden first, then spec-legal variants.
    ("0", 0),
    ("1", 1),
    ("2 habits, 1 done", 1),  # old first-integer parse read 2
    ("1 of 2 done", 1),
    ("1/2", 1),
    ("1 habit done", 1),
    ("1 completed", 1),
    ("Done today: 1", 1),
    ("done: 0", 0),
    ("2 habits, done: 1", 1),
    ("Done today 1 of 2", 1),
    # Ambiguous / absent numbers fail closed, never guessed.
    ("2 habits, 1 today", None),
    ("no numbers", None),
    ("", None),
    ("1.5 done", None),
    ("done: -1", -1),  # sign must not be swallowed as a separator
]

STREAK_CASES = [
    ("0 day streak", 0),  # golden
    ("1 day streak", 1),  # golden
    ("7-day goal — streak 1", 1),  # old first-integer parse read 7
    ("streak: 1", 1),
    ("Streak 1 day", 1),
    ("1-day streak", 1),
    ("streak is 0", 0),
    ("1 day", 1),
    ("3", 3),
    # A goal with no streak number must not be read as the streak.
    ("7-day goal", None),
    ("streak -1", -1),
    ("no numbers", None),
    ("", None),
]


def _grader() -> str:
    return (TASK_DIR / "grade" / "run.mjs").read_text(encoding="utf-8")


def _task() -> dict:
    return json.loads((TASK_DIR / "task.json").read_text(encoding="utf-8"))


def _golden() -> str:
    return (TASK_DIR / "golden" / "index.html").read_text(encoding="utf-8")


def _mutants() -> dict:
    return {m["id"]: m for m in _task()["selftest"]["mutants"]}


def _apply_mutant(mutant: dict) -> str:
    src = _golden()
    for old, new in mutant["replace"]:
        assert src.count(old) == 1, f"mutant {mutant['id']} target not unique: {old!r}"
        src = src.replace(old, new)
    return src


def test_grader_has_escaped_name_case_checked_after_reload():
    grader = _grader()
    assert XSS_CASE_SUFFIX in grader, "grader has no habit-name escaping case"
    # Inert payload: live-element probe plus side-effect flag.
    assert PAYLOAD in grader
    for marker in ("img[onerror]", "__a01xss", "payloadBolds", "literal"):
        assert marker in grader, f"grader does not check {marker}"
    # Checked on add and again after reload (stored XSS fires per load).
    case = grader[grader.index(XSS_CASE_SUFFIX):]
    assert 'assertPayloadRow("after adding")' in case
    assert "await app.reload();" in case
    assert 'assertPayloadRow("after reload")' in case
    # Golden renders the name as text, so the case is satisfiable.
    assert "name.textContent = habit.name;" in _golden()


def test_grader_asserts_streaks_after_reload():
    grader = _grader()
    reload_case = grader[grader.index("survives-reload"):grader.index(XSS_CASE_SUFFIX)]
    assert 'streakOf(await text(app, "habit-streak", 0)) === 0' in reload_case
    assert 'streakOf(await text(app, "habit-streak", 1)) === 1' in reload_case
    assert 'doneOf(await text(app, "done-count")) === 1' in reload_case


def test_grader_uses_anchored_parsers_not_first_integer():
    grader = _grader()
    assert "function intOf" not in grader, "first-integer parser still present"
    assert "function doneOf" in grader and "function streakOf" in grader
    # Every count/streak read goes through the anchored parsers.
    assert "intOf(await" not in grader
    assert grader.count("doneOf(") >= 6  # definition + every case
    assert grader.count("streakOf(") >= 7


def test_mutants_registered_with_expected_fail():
    mutants = _mutants()
    # Existing mutant is untouched.
    assert mutants["persist-broken"]["expect_fail"] == [RELOAD_CASE_ID]
    assert mutants["name-innerhtml"]["expect_fail"] == [XSS_CASE_ID]
    assert mutants["streak-resets-on-reload"]["expect_fail"] == [RELOAD_CASE_ID]
    for mutant_id in ("name-innerhtml", "streak-resets-on-reload"):
        assert mutants[mutant_id]["file"] == "index.html"
        _apply_mutant(mutants[mutant_id])  # every patch target matches exactly once


def test_mutant_patches_remove_the_behaviour():
    golden = _golden()
    assert "name.textContent = habit.name;" in golden
    assert "__restored" not in golden

    xss = _apply_mutant(_mutants()["name-innerhtml"])
    assert "name.innerHTML = habit.name;" in xss
    assert "name.textContent = habit.name;" not in xss

    # Done-flag-only persistence: streak history is lost on restore but
    # saving and done-counting stay intact, so only the new reload
    # streak assertion can catch it.
    streak = _apply_mutant(_mutants()["streak-resets-on-reload"])
    assert "if (__restored) return 0;" in streak
    assert "localStorage.setItem(KEY, JSON.stringify(habits))" in streak
    assert "indexOf(today)" in streak


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_count_parsers_accept_legal_labels_and_fail_closed(tmp_path):
    grader = _grader()
    start = grader.index("// --- count parsing")
    end = grader.index("// --- end count parsing ---")
    script = grader[start:end] + (
        "\nconsole.log(JSON.stringify({"
        f"done: {json.dumps([label for label, _ in DONE_CASES])}.map(doneOf), "
        f"streak: {json.dumps([label for label, _ in STREAK_CASES])}.map(streakOf)"
        "}));\n"
    )
    path = tmp_path / "parsers.mjs"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(path)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["done"] == [expected for _, expected in DONE_CASES]
    assert got["streak"] == [expected for _, expected in STREAK_CASES]

    # The draft's false-fail examples really did break first-integer
    # parsing, and the anchored parsers read them correctly.
    def first_int(label):
        m = re.search(r"-?\d+", label)
        return int(m.group()) if m else None

    assert first_int("2 habits, 1 done") == 2
    assert first_int("7-day goal — streak 1") == 7
