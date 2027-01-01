"""a04 grader must walk the quiz state machine past the happy path.

The grader used to run one quiz forwards on a 2-card deck with
substring content checks, so a candidate whose score kept inflating
when quiz-right was clicked after the final card, that could not
restart a quiz (stale score/index), or that crashed on quiz-start
with an empty deck scored full marks -- and an answer of "14"
satisfied the check for "4". These tests pin the new empty-deck /
grade-after-finish / restart cases, the exact field matching, and
the selftest mutants that prove discrimination.

The browser-backed grader needs Chromium (not in CI), so behaviour is
proved here by running the golden (and each mutant) script under node
against a minimal DOM stub, replaying the grader's click sequence.
Grading before reveal is deliberately NOT asserted: the spec does not
state it, even though the golden blocks it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TASK_DIR = REPO / "eval" / "tasks" / "a04-flashcards"
EMPTY_CASE = "a04-flashcards-quiz-start-empty-deck"
AFTER_FINISH_CASE = "a04-flashcards-grading-after-finish-is-ignored"
RESTART_CASE = "a04-flashcards-quiz-restart-resets-score"

NEW_MUTANTS = {
    "grade-after-finish": [AFTER_FINISH_CASE],
    "restart-no-reset": [RESTART_CASE],
    "empty-deck-crash": [EMPTY_CASE],
    "wrong-answer-prefix": ["a04-flashcards-quiz-hides-answer-until-reveal"],
}

# (text, value, expected) for the exact-match helpers.
FIELD_CASES = [
    ("4", "4", True),            # golden
    (" 4 ", "4", True),
    ("Answer: 4", "4", True),    # spec-legal label inside the field
    ("Q: 2+2", "2+2", True),
    ("14", "4", False),          # substring trap: old includes() passed
    ("40", "4", False),
    ("Answer: 14", "4", False),
    ("12+2", "2+2", False),
    ("2+20", "2+2", False),
    ("9", "4", False),
    ("", "4", False),
]
TOKEN_CASES = [
    ("2+2 → 4", "2+2", True),    # golden card-item
    ("2+2 → 4", "4", True),
    ("Front: 2+2 Back: 4", "4", True),
    ("2+2 → 14", "4", False),    # substring trap in the card list
    ("12+2 → 4", "2+2", False),
    ("3*3 → 9", "4", False),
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


def test_grader_walks_empty_after_finish_and_restart_in_order():
    grader = _grader()
    order = [
        "quiz-start-empty-deck",
        "add-cards-shows-list",
        "quiz-hides-answer-until-reveal",
        "grading-advances-and-scores",
        "grading-after-finish-is-ignored",
        "quiz-restart-resets-score",
        "survives-reload",
    ]
    positions = [grader.index(marker) for marker in order]
    assert positions == sorted(positions), "new cases are out of sequence order"
    # Empty deck: no console error, blank question, empty or 0 / 0 score.
    empty = grader[grader.index(order[0]):grader.index(order[1])]
    assert 'click(app, "quiz-start")' in empty
    assert "consoleErrors" in empty
    assert r'0\s*\/\s*0' in empty
    # After finish: both grade buttons are clicked again, score pinned.
    after = grader[grader.index(order[4]):grader.index(order[5])]
    assert 'click(app, "quiz-right")' in after
    assert 'click(app, "quiz-wrong")' in after
    assert after.count(r"1\s*\/\s*2") >= 2
    # Restart: first question again, both graded wrong, 0 / 2.
    restart = grader[grader.index(order[5]):grader.index(order[6])]
    assert 'click(app, "quiz-start")' in restart
    assert restart.count('click(app, "quiz-wrong")') == 2
    assert restart.count('click(app, "quiz-reveal")') == 2
    assert r"0\s*\/\s*2" in restart


def test_grader_uses_exact_matching_not_substrings():
    grader = _grader()
    for trap in ('includes("4")', 'includes("9")', 'includes("2+2")', 'includes("3*3")'):
        assert trap not in grader, f"substring content check remains: {trap}"
    assert "function fieldEquals" in grader
    assert "function hasToken" in grader
    # Per-card-item pairing (a swapped/duplicated card cannot satisfy
    # both asserts via one concatenated string any more).
    assert 'const first = await text(app, "card-item", 0);' in grader
    assert 'const second = await text(app, "card-item", 1);' in grader
    assert 'hasToken(first, "2+2") && hasToken(first, "4")' in grader
    assert 'hasToken(second, "3*3") && hasToken(second, "9")' in grader
    assert grader.count("fieldEquals(") >= 7  # definition + quiz fields


def test_mutants_registered_with_expected_fail():
    mutants = _mutants()
    # Existing mutant is untouched.
    assert mutants["always-right"]["expect_fail"] == [
        "a04-flashcards-grading-advances-and-scores"
    ]
    for mutant_id, expect_fail in NEW_MUTANTS.items():
        assert mutants[mutant_id]["expect_fail"] == expect_fail
        assert mutants[mutant_id]["file"] == "index.html"
        _apply_mutant(mutants[mutant_id])  # every patch target matches once


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_exact_match_helpers_reject_substring_traps(tmp_path):
    grader = _grader()
    start = grader.index("// --- exact field matching")
    end = grader.index("// --- end exact field matching ---")
    script = grader[start:end] + (
        "\nconsole.log(JSON.stringify({"
        f"field: {json.dumps([[t, v] for t, v, _ in FIELD_CASES])}"
        ".map(([t, v]) => fieldEquals(t, v)), "
        f"token: {json.dumps([[t, v] for t, v, _ in TOKEN_CASES])}"
        ".map(([t, v]) => hasToken(t, v))"
        "}));\n"
    )
    path = tmp_path / "helpers.mjs"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(path)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["field"] == [expected for _, _, expected in FIELD_CASES]
    assert got["token"] == [expected for _, _, expected in TOKEN_CASES]
    # The old substring checks really did pass the traps.
    assert "4" in "14" and "2+2" in "12+2"


HARNESS = r"""
import fs from "node:fs";
const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.split("<script>")[1].split("</script>")[0];
const errors = [];
function el(id) {
  return {
    id, value: "", textContent: "", children: [], listeners: {},
    setAttribute() {},
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    appendChild(c) { this.children.push(c); },
    set innerHTML(v) { if (v === "") this.children = []; },
    get innerHTML() { return ""; },
  };
}
const els = {};
for (const id of ["card-front","card-back","card-add","card-list",
  "quiz-question","quiz-start","quiz-reveal","quiz-answer",
  "quiz-right","quiz-wrong","quiz-score"]) els[id] = el(id);
const store = new Map();
globalThis.document = {
  getElementById: (id) => els[id],
  querySelector: (sel) => els[sel.match(/data-testid="([^"]+)"/)[1]],
  createElement: () => el("li"),
};
globalThis.localStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, v),
};
eval(script);
function click(id) {
  try { els[id].listeners.click(); }
  catch (e) { errors.push(String(e)); }
}
function add(front, back) {
  els["card-front"].value = front;
  els["card-back"].value = back;
  click("card-add");
}
const snap = () => ({
  q: els["quiz-question"].textContent,
  a: els["quiz-answer"].textContent,
  score: els["quiz-score"].textContent,
  errors: errors.length,
});
const out = {};
click("quiz-start");               // empty deck
out.empty = snap();
add("2+2", "4"); add("3*3", "9");
out.items = els["card-list"].children.map((c) => c.textContent);
click("quiz-start"); out.start = snap();
click("quiz-reveal"); out.reveal1 = snap();
click("quiz-right"); out.second = snap();
click("quiz-reveal"); out.reveal2 = snap();
click("quiz-wrong"); out.finished = snap();
click("quiz-right"); out.afterRight = snap();
click("quiz-wrong"); out.afterWrong = snap();
click("quiz-start"); out.restart = snap();
click("quiz-reveal"); out.restartReveal1 = snap();
click("quiz-wrong"); out.restartSecond = snap();
click("quiz-reveal"); out.restartReveal2 = snap();
click("quiz-wrong"); out.restartFinished = snap();
out.errors = errors;
console.log(JSON.stringify(out));
"""


def _replay(tmp_path, name: str, html: str) -> dict:
    page = tmp_path / f"{name}.html"
    page.write_text(html, encoding="utf-8")
    harness = tmp_path / "harness.mjs"
    harness.write_text(HARNESS, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(harness), str(page)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_golden_passes_and_mutants_fail_the_new_cases(tmp_path):
    mutants = _mutants()
    for mutant_id in NEW_MUTANTS:  # fail on main: mutants not registered
        assert mutant_id in mutants

    golden = _replay(tmp_path, "golden", _golden())
    assert golden["errors"] == []
    assert golden["empty"] == {"q": "", "a": "", "score": "", "errors": 0}
    assert golden["items"] == ["2+2 → 4", "3*3 → 9"]
    assert (golden["start"]["q"], golden["start"]["a"]) == ("2+2", "")
    assert golden["reveal1"]["a"] == "4"
    assert (golden["second"]["q"], golden["second"]["a"]) == ("3*3", "")
    assert golden["reveal2"]["a"] == "9"
    assert golden["finished"]["score"] == "1 / 2"
    assert golden["afterRight"]["score"] == "1 / 2"
    assert golden["afterWrong"]["score"] == "1 / 2"
    assert (golden["restart"]["q"], golden["restart"]["a"]) == ("2+2", "")
    assert golden["restartReveal1"]["a"] == "4"
    assert golden["restartSecond"]["q"] == "3*3"
    assert golden["restartReveal2"]["a"] == "9"
    assert golden["restartFinished"]["score"] == "0 / 2"

    # Each mutant still satisfies the OLD grader's assertions (single
    # forward quiz, substring answers, 1 / 2) but breaks exactly the
    # new case it is registered against.
    after = _replay(tmp_path, "after", _apply_mutant(mutants["grade-after-finish"]))
    assert after["finished"]["score"] == "1 / 2"      # old grader: pass
    assert after["afterRight"]["score"] == "2 / 2"    # new case: fail
    assert after["empty"]["errors"] == 0
    assert after["restartFinished"]["score"] == "0 / 2"

    restart = _replay(tmp_path, "restart", _apply_mutant(mutants["restart-no-reset"]))
    assert restart["finished"]["score"] == "1 / 2"    # old grader: pass
    assert restart["afterRight"]["score"] == "1 / 2"
    assert restart["restart"]["q"] == "3*3"           # stale index: fail
    assert restart["restartFinished"]["score"] != "0 / 2"  # stale score

    empty = _replay(tmp_path, "empty", _apply_mutant(mutants["empty-deck-crash"]))
    assert empty["empty"]["errors"] == 1              # crash: new case fails
    assert empty["finished"]["score"] == "1 / 2"      # old grader: pass

    prefix = _replay(tmp_path, "prefix", _apply_mutant(mutants["wrong-answer-prefix"]))
    assert prefix["reveal1"]["a"] == "14"
    assert "4" in prefix["reveal1"]["a"]              # old substring: pass
    assert prefix["reveal1"]["a"] != "4"              # exact match: fail

    always = _replay(tmp_path, "always", _apply_mutant(mutants["always-right"]))
    assert always["finished"]["score"] == "2 / 2"     # regression mutant
