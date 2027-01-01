"""a03 grader must discriminate HTML-escaping / <p> / <ul> behaviour.

The a03 spec requires the preview to support only `# heading` -> <h1>,
`**bold**` -> <strong>, consecutive `- item` lines as <ul><li>, other
non-blank lines as <p>, "with HTML escaped". The grader used to check
h1/strong/li only, so a candidate injecting the raw body via innerHTML
(stored XSS in the notes app) scored full marks, as did one emitting
bare <li> without <ul> and plain text without <p>.

These tests pin the new grader case and the two selftest mutants that
prove it discriminates. The browser-backed grader itself needs Chromium
(not in CI), so the mutant/golden render behaviour is exercised here by
running the golden's own esc/inline/renderMarkdown functions under node
when available; the wiring checks are pure Python and always run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TASK_DIR = REPO / "eval" / "tasks" / "a03-markdown-notes"
CASE_ID = "a03-markdown-notes-preview-escapes-html-and-wraps-p-ul"
CASE_SUFFIX = "preview-escapes-html-and-wraps-p-ul"

# Must match BODY_HOSTILE in grade/run.mjs.
HOSTILE_BODY = "\n".join(
    [
        "Plain <b>raw</b> & simple",
        '<img src=x onerror="window.__a03Pwned=1">',
        "<script>window.__a03Pwned=2</script>",
        "- alpha",
        "- beta",
    ]
)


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


def test_grader_has_escaping_p_ul_case():
    grader = _grader()
    assert CASE_SUFFIX in grader, "grader has no HTML-escaping/<p>/<ul> case"
    # Hostile payload: raw tags plus an inert side-effect marker.
    for marker in (
        "Plain <b>raw</b>",
        "<img src=x onerror=",
        "__a03Pwned",
        "<script>",
        "- alpha",
        "- beta",
    ):
        assert marker in grader, f"hostile body missing {marker!r}"
    # Escaped text must be present (not stripped), live elements absent.
    for marker in ("&lt;img", "&lt;b&gt;raw&lt;/b&gt;", "&lt;script&gt;", "&amp;"):
        assert marker in grader, f"grader does not assert escaped {marker!r}"
    for marker in ('querySelectorAll("img")', 'querySelectorAll("script")',
                   'querySelectorAll("b")', 'querySelectorAll("p")',
                   'querySelectorAll("ul > li")'):
        assert marker in grader, f"grader does not check {marker}"
    # Injected onerror handler must not have executed.
    assert "window.__a03Pwned || 0" in grader
    # Editor state the later save/select cases depend on is restored even
    # when the new case fails, so a mutant fails only this case.
    case_at = grader.index(CASE_SUFFIX)
    tail = grader[case_at:]
    assert "finally" in tail
    assert 'fill(app, "note-body", BODY_ONE)' in tail


def test_mutants_registered_with_expected_fail():
    mutants = _mutants()
    # Existing mutant is untouched.
    assert mutants["search-title-only"]["expect_fail"] == [
        "a03-markdown-notes-search-filters-notes"
    ]
    for mutant_id in ("no-html-escaping", "bare-li-no-p"):
        assert mutant_id in mutants, f"selftest mutant {mutant_id} not registered"
        assert mutants[mutant_id]["expect_fail"] == [CASE_ID]
        assert mutants[mutant_id]["file"] == "index.html"
        _apply_mutant(mutants[mutant_id])  # every patch target matches exactly once


def test_mutant_patches_remove_the_behaviour():
    golden = _golden()
    # Control: golden really does escape and emit <ul>/<p>.
    assert "esc(src)" in golden
    assert '"<ul>"' in golden and '"</ul>"' in golden and '"<p>"' in golden

    unescaped = _apply_mutant(_mutants()["no-html-escaping"])
    assert "esc(src)" not in unescaped

    bare = _apply_mutant(_mutants()["bare-li-no-p"])
    assert '"<ul>"' not in bare and '"</ul>"' not in bare and '"<p>"' not in bare
    assert '"<li>"' in bare  # still emits list items, just unwrapped


def _render(source: str, tmp_path: Path) -> str:
    """Run the page's esc/inline/renderMarkdown under node on HOSTILE_BODY."""
    start = source.index("function esc")
    end = source.index("function parseTags")
    script = source[start:end] + "\nconsole.log(renderMarkdown(%s));\n" % json.dumps(HOSTILE_BODY)
    path = tmp_path / "render.cjs"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [shutil.which("node"), str(path)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_golden_passes_and_mutants_fail_the_new_case_assertions(tmp_path):
    golden_html = _render(_golden(), tmp_path)
    # Golden satisfies every assertion the new grader case makes.
    assert "&lt;img" in golden_html
    assert "&lt;b&gt;raw&lt;/b&gt;" in golden_html
    assert "&lt;script&gt;" in golden_html
    assert "&amp;" in golden_html
    assert "<img" not in golden_html and "<script" not in golden_html
    assert "<b>raw</b>" not in golden_html
    assert "<p>Plain" in golden_html
    assert "<ul><li>alpha</li><li>beta</li></ul>" in golden_html

    # Unescaped mutant: live img/script/b reach the preview (stored XSS).
    unescaped_html = _render(_apply_mutant(_mutants()["no-html-escaping"]), tmp_path)
    assert '<img src=x onerror="window.__a03Pwned=1">' in unescaped_html
    assert "<b>raw</b>" in unescaped_html
    assert "&lt;img" not in unescaped_html

    # Bare mutant: list items and plain text render, but no <ul> / <p>.
    bare_html = _render(_apply_mutant(_mutants()["bare-li-no-p"]), tmp_path)
    assert "<li>alpha</li>" in bare_html and "<li>beta</li>" in bare_html
    assert "<ul>" not in bare_html
    assert "<p>" not in bare_html
    assert "&lt;img" in bare_html  # escaping itself is intact in this mutant
