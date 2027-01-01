"""Tests for the SEE stage (megacook.vibe.see) and its visual reviewer.

Browser tests need the optional SEE extra::

    uv pip install playwright && python -m playwright install chromium

and skip cleanly when it is absent.  No test talks to an external network: the
reviewer tests stub the model call and the conftest guard blocks non-loopback
sockets.
"""
import json
from pathlib import Path

import pytest

from megacook.vibe import see, visual_review
from megacook.vibe.see import SeeError, capture, deterministic_issues, validate_flow
from megacook.vibe.visual_review import (
    ReviewError,
    build_messages,
    default_vision_targets,
    evidence_text,
    extract_json,
    review,
    summary_markdown,
    validate_review,
)

FIXTURES = Path(__file__).parent / "fixtures" / "see"
FLOW = json.loads((FIXTURES / "flow.json").read_text(encoding="utf-8"))
SPEC = (FIXTURES / "spec.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# flow validation
# ---------------------------------------------------------------------------

def test_validate_flow_accepts_the_fixture_flow():
    steps = validate_flow(FLOW)
    assert len(steps) == len(FLOW)
    assert steps[0]["op"] == "expect_text"


@pytest.mark.parametrize("bad", [
    [{"op": "jump", "selector": "#x"}],
    [{"op": "click"}],
    [{"op": "click", "selector": "  "}],
    [{"op": "fill", "selector": "#x"}],
    [{"op": "fill", "selector": "#x", "value": ""}],
    [{"op": "press", "selector": "#x", "key": ""}],
    [{"op": "wait", "ms": 999999}],
    [{"op": "wait", "ms": True}],
    [{"op": "expect_text", "text": ""}],
    [{"op": "screenshot", "name": 3}],
    ["click"],
    "not-a-list",
])
def test_validate_flow_rejects_malformed_steps(bad):
    with pytest.raises(SeeError):
        validate_flow(bad)


def test_capture_validates_the_flow_before_touching_the_browser(tmp_path):
    with pytest.raises(SeeError, match="unknown op"):
        capture("http://127.0.0.1:9/", tmp_path, [{"op": "teleport"}])


# ---------------------------------------------------------------------------
# direct Gemini target: opt-in only, kill switch / private routing enforced
# ---------------------------------------------------------------------------

def test_default_vision_targets_never_include_direct_gemini_without_opt_in(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    targets = default_vision_targets(env_file=tmp_path / "missing-env",
                                     kill_switch_path=tmp_path / "missing-switch")
    assert targets, "router targets should still be listed"
    assert all(t["via"] == "router" for t in targets)
    assert not any("generativelanguage.googleapis.com" in t["url"] for t in targets)


def test_default_vision_targets_direct_gemini_opt_in_refused_by_kill_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    switch = tmp_path / "kill-switch"
    switch.write_text("stop\n", encoding="utf-8")
    targets = default_vision_targets(env_file=tmp_path / "missing-env",
                                     allow_direct_gemini=True, kill_switch_path=switch)
    assert all(t["via"] != "direct-gemini" for t in targets)

    # Env kill-switch is enforced too, even with no switch file.
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    targets2 = default_vision_targets(env_file=tmp_path / "missing-env",
                                      allow_direct_gemini=True,
                                      kill_switch_path=tmp_path / "missing-switch")
    assert all(t["via"] != "direct-gemini" for t in targets2)

    # With the switch off and explicit opt-in it is offered (sanity check).
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    targets3 = default_vision_targets(env_file=tmp_path / "missing-env",
                                      allow_direct_gemini=True,
                                      kill_switch_path=tmp_path / "missing-switch")
    assert any(t["via"] == "direct-gemini" for t in targets3)


DIRECT_VISION_TARGET = {
    "name": "direct-gemini:gemini-3.5-flash-lite", "via": "direct-gemini",
    "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    "model": "gemini-3.5-flash-lite", "headers": {"Authorization": "Bearer test"},
}


def test_review_refuses_direct_gemini_when_kill_switch_is_on(tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    report = _tiny_report(tmp_path)
    structure_reply = {
        "verdict": "UNVERIFIED",
        "checks": [{"id": "A1", "check": "heading shown", "verdict": "unknown",
                    "where": "n/a", "evidence": "requires vision"}],
        "issues": [],
    }
    seen = _stub_calls(monkeypatch, {"stub-text": [json.dumps(structure_reply)]})
    result = review(report, SPEC, vision_targets=[DIRECT_VISION_TARGET],
                    text_targets=[TEXT_TARGET], allow_direct_gemini=True,
                    kill_switch_path=tmp_path / "missing-switch")
    assert result["mode"] == "structure" and result["vision"] is False
    assert [s["target"] for s in seen] == ["stub-text"]
    assert "kill switch is active" in result["vision_error"]


def test_review_refuses_direct_gemini_for_private_content(tmp_path, monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    report = _tiny_report(tmp_path)
    structure_reply = {
        "verdict": "UNVERIFIED",
        "checks": [{"id": "A1", "check": "heading shown", "verdict": "unknown",
                    "where": "n/a", "evidence": "requires vision"}],
        "issues": [],
    }
    seen = _stub_calls(monkeypatch, {"stub-text": [json.dumps(structure_reply)]})
    result = review(report, "A1 works for owner@example.com", vision_targets=[DIRECT_VISION_TARGET],
                    text_targets=[TEXT_TARGET], allow_direct_gemini=True,
                    kill_switch_path=tmp_path / "missing-switch")
    assert result["mode"] == "structure" and result["vision"] is False
    assert [s["target"] for s in seen] == ["stub-text"]
    assert "private" in result["vision_error"]


def test_visual_review_main_reports_error_without_nameerror(tmp_path, capsys):
    rc = visual_review.main(["--report", str(tmp_path / "missing.json"),
                             "--spec", str(FIXTURES / "spec.md")])
    assert rc == 2
    assert "REVIEW ERROR:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# screenshot step names stay inside --out
# ---------------------------------------------------------------------------

def test_safe_step_name_strips_traversal_and_returns_one_component():
    assert see._safe_step_name("../../x", 0) == "x"
    assert see._safe_step_name("a/b\\c", 0) == "c"
    assert see._safe_step_name("..", 3) == "step-3"
    assert see._safe_step_name("", 4) == "step-4"
    assert "/" not in see._safe_step_name("../evil/name", 1)


# ---------------------------------------------------------------------------
# deterministic issue rules
# ---------------------------------------------------------------------------

def _clean_structure():
    return {
        "viewport": {"width": 390, "height": 844},
        "document": {"scrollWidth": 390, "horizontal_overflow": False},
        "clipped": [], "covered": [], "offscreen": [], "low_contrast": [],
    }


def test_deterministic_issues_is_clean_for_a_clean_run():
    issues = deterministic_issues({"mobile": _clean_structure()}, {"mobile": [{"ok": True}]},
                                  [], [], [])
    assert issues == []


def test_deterministic_issues_maps_each_evidence_kind():
    st = _clean_structure()
    st["document"]["horizontal_overflow"] = True
    st["document"]["scrollWidth"] = 480
    st["clipped"] = [{"path": "span#total", "text": "$30.00", "scrollWidth": 50, "clientWidth": 37}]
    st["covered"] = [{"tag": "button", "text": "Add expense", "path": "button#add", "by": "div.banner",
                      "by_text": "banner"}]
    st["offscreen"] = [{"kind": "control", "path": "a.help", "text": "Help"}]
    st["low_contrast"] = [{"path": "span#ben", "text": "Ben owes", "ratio": 1.2, "min_ratio": 4.5,
                           "color": "rgb(1,1,1)", "background": "rgb(255,255,255)"}]
    issues = deterministic_issues(
        {"mobile": st},
        {"mobile": [{"index": 3, "op": "expect_text", "text": "Dinner", "ok": False,
                     "error": "AssertionError: text not found"}]},
        [{"viewport": "mobile", "at": "load", "text": "boom"}],
        [{"viewport": "mobile", "at": "flow", "text": "TypeError: x"}],
        [{"viewport": "mobile", "url": "http://x/app.js", "status": 404}],
    )
    by_kind = {i["kind"]: i for i in issues}
    assert by_kind["flow_step_failed"]["severity"] == "blocker"
    assert by_kind["console_error"]["severity"] == "blocker"
    assert by_kind["page_error"]["severity"] == "blocker"
    assert by_kind["control_covered"]["severity"] == "blocker"
    assert by_kind["horizontal_overflow"]["severity"] == "major"
    assert by_kind["text_clipped"]["severity"] == "major"
    assert by_kind["offscreen_control"]["severity"] == "major"
    assert by_kind["request_failed"]["severity"] == "major"
    assert by_kind["low_contrast"]["severity"] == "minor"


# ---------------------------------------------------------------------------
# reviewer reply parsing and validation
# ---------------------------------------------------------------------------

def _pass_obj():
    return {"verdict": "PASS",
            "checks": [{"id": "A1", "check": "heading shown", "verdict": "pass",
                        "where": "both", "evidence": "screenshot shows it"}],
            "issues": []}


def _fail_obj():
    return {"verdict": "FAIL",
            "checks": [{"id": "A3", "check": "nothing clipped", "verdict": "fail",
                        "where": "mobile", "evidence": "the total is cut off"}],
            "issues": [{"severity": "major", "where": "mobile",
                        "what": "total is clipped", "evidence": "clipped digits"}]}


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"verdict": "PASS"}\n```') == {"verdict": "PASS"}
    assert extract_json('Here you go: {"verdict": "PASS"} — done') == {"verdict": "PASS"}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_validate_review_accepts_well_formed_verdicts():
    assert validate_review(_pass_obj()) == []
    assert validate_review(_fail_obj()) == []
    unverified = {"verdict": "UNVERIFIED",
                  "checks": [{"id": "A1", "check": "h", "verdict": "unknown",
                              "where": "desktop", "evidence": "requires vision"}],
                  "issues": []}
    assert validate_review(unverified, mode="structure") == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda o: o.update(verdict="MAYBE"), "verdict must be one of"),
    (lambda o: o.update(checks=[]), "checks must be a non-empty list"),
    (lambda o: o["checks"][0].pop("evidence"), "evidence must be a string"),
    (lambda o: o["checks"][0].update(verdict="pass", evidence=""), "needs non-empty evidence"),
    (lambda o: o["checks"][0].update(where="everywhere"), "where must be one of"),
    (lambda o: o["issues"].append({"severity": "huge", "where": "mobile", "what": "x"}),
     "severity must be blocker, major or minor"),
    (lambda o: o["issues"].append({"severity": "major", "where": "mobile", "what": ""}),
     "what must be a non-empty string"),
    (lambda o: o["checks"][0].update(verdict="fail"), "contradicts a failed check"),
    (lambda o: o["checks"][0].update(verdict="unknown"), "contradicts an unknown check"),
    (lambda o: o.update(verdict="FAIL"), "FAIL needs at least one failed check"),
])
def test_validate_review_rejects_inconsistent_or_malformed_replies(mutate, needle):
    obj = _pass_obj()
    mutate(obj)
    errors = validate_review(obj)
    assert errors, "expected validation errors"
    assert any(needle in e for e in errors), errors


def test_validate_review_rejects_unverified_with_a_failure():
    obj = {"verdict": "UNVERIFIED",
           "checks": [{"id": "A1", "check": "h", "verdict": "fail", "where": "desktop",
                       "evidence": "broken"}], "issues": []}
    assert any("UNVERIFIED requires no failed check" in e for e in validate_review(obj))


# ---------------------------------------------------------------------------
# prompt building
# ---------------------------------------------------------------------------

def _tiny_report(tmp_path, deterministic="PASS", issues=()):
    shots = {}
    for name in ("desktop", "mobile", "desktop_after", "mobile_after"):
        p = tmp_path / f"shot-{name}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        shots[name] = str(p)
    return {
        "url": "http://127.0.0.1:8000/",
        "viewports": {"desktop": {"width": 1280, "height": 800},
                      "mobile": {"width": 390, "height": 844}},
        "screenshots": shots,
        "flow": {"desktop": [{"index": 0, "op": "expect_text", "text": "Split the bill", "ok": True}],
                 "mobile": [{"index": 0, "op": "expect_text", "text": "Split the bill", "ok": True}]},
        "console_errors": [], "page_errors": [], "failed_requests": [],
        "structure": {"desktop": {"headings": [{"tag": "h1", "text": "Split the bill"}],
                                  "controls": [{"tag": "button", "text": "Add expense"}],
                                  "document": {"horizontal_overflow": False, "scrollWidth": 1280},
                                  "viewport": {"width": 1280}, "text": "Split the bill",
                                  "clipped": [], "covered": [], "offscreen": [], "low_contrast": []}},
        "issues": list(issues),
        "deterministic_verdict": deterministic,
        "ok": deterministic == "PASS" and not issues,
    }


def test_build_messages_attaches_screenshots_and_spec(tmp_path):
    report = _tiny_report(tmp_path)
    images = [("desktop (shot-desktop.png)", "AAAA"), ("mobile (shot-mobile.png)", "BBBB")]
    messages = build_messages(report, SPEC, images)
    assert messages[0]["role"] == "system"
    content = messages[1]["content"]
    assert isinstance(content, list)
    text = content[0]["text"]
    assert "Split the bill" in text and "A6" in text
    assert "Image 1: desktop" in text and "Image 2: mobile" in text
    image_parts = [c for c in content if c["type"] == "image_url"]
    assert len(image_parts) == 2
    assert image_parts[0]["image_url"]["url"] == "data:image/png;base64,AAAA"
    assert "NO SCREENSHOTS ARE ATTACHED" not in text


def test_build_messages_structure_mode_forbids_visual_pass(tmp_path):
    messages = build_messages(_tiny_report(tmp_path), SPEC, None)
    text = messages[1]["content"]
    assert isinstance(text, str)
    assert "NO SCREENSHOTS ARE ATTACHED" in text
    assert 'answered "unknown"' in text
    assert "image_url" not in text


def test_build_messages_includes_repair_errors(tmp_path):
    messages = build_messages(_tiny_report(tmp_path), SPEC,
                              [("desktop (a.png)", "AAAA")],
                              repair=["verdict PASS contradicts a failed check"])
    text = messages[1]["content"][0]["text"]
    assert "previous reply was REJECTED" in text
    assert "verdict PASS contradicts a failed check" in text


def test_evidence_text_lists_errors_and_issues(tmp_path):
    report = _tiny_report(tmp_path, deterministic="FAIL",
                          issues=[{"severity": "major", "where": "mobile",
                                   "kind": "text_clipped", "detail": "text '$30' clipped"}])
    report["console_errors"] = [{"viewport": "desktop", "at": "load", "text": "boom"}]
    report["flow"]["desktop"][0]["ok"] = False
    report["flow"]["desktop"][0]["error"] = "AssertionError: text not found"
    text = evidence_text(report)
    assert "FAILED step 0 expect_text" in text
    assert "boom" in text
    assert "[major] mobile: text_clipped" in text
    assert "horizontal_overflow: False" in text


# ---------------------------------------------------------------------------
# review orchestration (stubbed model calls, no network)
# ---------------------------------------------------------------------------

VISION_TARGET = {"name": "stub-vision", "via": "stub", "url": "http://127.0.0.1:9/v1/chat/completions",
                 "model": "stub-vision-model"}
TEXT_TARGET = {"name": "stub-text", "via": "stub", "url": "http://127.0.0.1:9/v1/chat/completions",
               "model": "stub-text-model"}


def _stub_calls(monkeypatch, replies):
    """replies: target name -> list of (content | Exception) consumed in order."""
    queues = {k: list(v) for k, v in replies.items()}
    seen = []

    def fake_post(target, messages, timeout, max_tokens):
        seen.append({"target": target["name"], "messages": messages})
        queue = queues[target["name"]]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item, target["model"]

    monkeypatch.setattr(visual_review, "_post_chat", fake_post)
    return seen


def test_review_vision_pass(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path)
    seen = _stub_calls(monkeypatch, {"stub-vision": [json.dumps(_pass_obj())]})
    result = review(report, SPEC, vision_targets=[VISION_TARGET], text_targets=[TEXT_TARGET])
    assert result["verdict"] == "PASS" and result["mode"] == "vision" and result["vision"] is True
    assert result["model"] == "stub-vision-model"
    assert [a["ok"] for a in result["attempts"]] == [True]
    content = seen[0]["messages"][1]["content"]
    assert any(part.get("type") == "image_url" for part in content)


def test_review_repairs_one_invalid_reply(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path)
    bad = _pass_obj()
    bad["checks"][0]["verdict"] = "fail"  # PASS with a failed check: rejected
    seen = _stub_calls(monkeypatch, {"stub-vision": [json.dumps(bad), json.dumps(_fail_obj())]})
    result = review(report, SPEC, vision_targets=[VISION_TARGET], text_targets=[TEXT_TARGET])
    assert result["verdict"] == "FAIL"
    assert len(seen) == 2
    repair_text = seen[1]["messages"][1]["content"][0]["text"]
    assert "previous reply was REJECTED" in repair_text
    assert result["attempts"][0]["ok"] is False and result["attempts"][1]["ok"] is True


def test_review_falls_back_to_structure_and_says_so(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path)
    structure_reply = {
        "verdict": "UNVERIFIED",
        "checks": [{"id": "A1", "check": "heading shown", "verdict": "unknown",
                    "where": "n/a", "evidence": "requires vision"}],
        "issues": [],
    }
    seen = _stub_calls(monkeypatch, {
        "stub-vision": [ReviewError("stub-vision: HTTP 503")],
        "stub-text": [json.dumps(structure_reply)],
    })
    result = review(report, SPEC, vision_targets=[VISION_TARGET], text_targets=[TEXT_TARGET])
    assert result["mode"] == "structure" and result["vision"] is False
    assert result["verdict"] == "UNVERIFIED"
    assert result["model"] == "stub-text-model"
    assert result["attempts"][0]["ok"] is False
    assert isinstance(seen[1]["messages"][1]["content"], str)  # no images in structure mode


def test_review_deterministic_failure_overrides_a_model_pass(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path, deterministic="FAIL",
                          issues=[{"severity": "major", "where": "mobile",
                                   "kind": "text_clipped", "detail": "clipped"}])
    _stub_calls(monkeypatch, {"stub-vision": [json.dumps(_pass_obj())]})
    result = review(report, SPEC, vision_targets=[VISION_TARGET], text_targets=[TEXT_TARGET])
    assert result["verdict"] == "FAIL"
    assert result["model_verdict"] == "PASS"
    assert result["overridden_by_deterministic"] is True


def test_review_raises_when_no_target_produces_a_valid_verdict(tmp_path, monkeypatch):
    report = _tiny_report(tmp_path)
    _stub_calls(monkeypatch, {
        "stub-vision": [ReviewError("HTTP 503")],
        "stub-text": [ReviewError("HTTP 503")],
    })
    with pytest.raises(ReviewError, match="structure review failed too"):
        review(report, SPEC, vision_targets=[VISION_TARGET], text_targets=[TEXT_TARGET])


def test_review_requires_a_spec_and_a_report():
    with pytest.raises(ReviewError):
        review({}, SPEC, vision_targets=[], text_targets=[])
    with pytest.raises(ReviewError):
        review({"issues": []}, "   ", vision_targets=[], text_targets=[])


def test_summary_markdown_lists_verdict_checks_and_shots(tmp_path):
    report = _tiny_report(tmp_path)
    result = {"verdict": "FAIL", "mode": "vision", "model": "m", "target": "t",
              "checks": [{"id": "A3", "check": "nothing clipped", "verdict": "fail",
                          "where": "mobile", "evidence": "cut off"}],
              "issues": [{"severity": "major", "where": "mobile", "what": "total clipped",
                          "evidence": "digits cut"}]}
    md = summary_markdown(report, result)
    assert "### SEE result: FAIL (vision)" in md
    assert "[fail] A3 nothing clipped" in md
    assert "**major** (mobile): total clipped" in md
    assert "| desktop |" in md and "shot-desktop_after.png" in md


# ---------------------------------------------------------------------------
# real headless browser runs against the fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def chromium_available():
    pytest.importorskip("playwright")
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            try:
                b = p.chromium.launch(headless=True)
            except Exception as e:  # browser binary missing
                pytest.skip(f"headless chromium unavailable: {type(e).__name__}")
            b.close()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"playwright unavailable: {type(e).__name__}")
    return True


def _page(name):
    return (FIXTURES / name).as_uri()


def test_capture_clean_app_passes(tmp_path, chromium_available):
    report = capture(_page("good.html"), tmp_path / "out", FLOW)
    assert report["deterministic_verdict"] == "PASS"
    assert report["issues"] == []
    assert report["console_errors"] == [] and report["page_errors"] == []
    for vp in ("desktop", "mobile"):
        assert all(s["ok"] for s in report["flow"][vp])
        assert len(report["flow"][vp]) == len(FLOW)
        shot = Path(report["screenshots"][vp])
        assert shot.is_file() and shot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert Path(report["screenshots"][vp + "_after"]).is_file()
    headings = [h["text"] for h in report["structure"]["desktop"]["headings"]]
    assert "Split the bill" in headings
    assert report["structure"]["desktop"]["document"]["horizontal_overflow"] is False
    saved = json.loads((tmp_path / "out" / "see-report.json").read_text(encoding="utf-8"))
    assert saved["deterministic_verdict"] == "PASS"


def test_capture_catches_planted_visual_bug_without_any_console_noise(tmp_path, chromium_available):
    report = capture(_page("buggy_visual.html"), tmp_path / "out", FLOW)
    assert report["deterministic_verdict"] == "FAIL"
    assert report["console_errors"] == [] and report["page_errors"] == []
    assert all(s["ok"] for vp in report["flow"].values() for s in vp)  # the flow itself works
    kinds = {i["kind"] for i in report["issues"]}
    assert {"text_clipped", "low_contrast"} <= kinds
    clipped = [i for i in report["issues"] if i["kind"] == "text_clipped"]
    assert any("span#ana-amount" in i["detail"] for i in clipped)
    after = [i for i in clipped if i["where"].endswith("_after")]
    assert after, "post-flow structure should show the clipped balances"
    assert any("$30.00" in i["detail"] for i in after)


def test_capture_collects_console_errors_and_failed_flow_steps(tmp_path, chromium_available):
    report = capture(_page("buggy_console.html"), tmp_path / "out", FLOW)
    assert report["deterministic_verdict"] == "FAIL"
    assert any("addExpense: cannot read balance" in e["text"] for e in report["console_errors"])
    assert report["page_errors"], "uncaught TypeError should be recorded"
    failed = [s for vp in report["flow"].values() for s in vp if not s["ok"]]
    assert failed, "the totals assertions must fail when the render throws"
    kinds = {i["kind"] for i in report["issues"]}
    assert {"flow_step_failed", "console_error", "page_error"} <= kinds


def test_capture_reports_a_missing_text_assertion(tmp_path, chromium_available):
    flow = [{"op": "expect_text", "text": "Definitely not on this page"}]
    report = capture(_page("good.html"), tmp_path / "out", flow)
    assert report["deterministic_verdict"] == "FAIL"
    assert report["issues"][0]["kind"] == "flow_step_failed"
    assert "text not found on page" in report["issues"][0]["detail"]


def test_capture_screenshot_step_name_cannot_escape_out(tmp_path, chromium_available):
    out = tmp_path / "out"
    flow = [{"op": "screenshot", "name": "../../escaped"}]
    report = capture(_page("good.html"), out, flow)
    assert all(s["ok"] for s in report["flow"]["desktop"])
    assert (out / "shot-desktop-escaped.png").is_file()
    assert all(p.resolve().is_relative_to(out.resolve()) for p in out.rglob("*") if p.is_file())
    assert not (tmp_path / "escaped.png").exists()


def test_vision_reviewer_catches_planted_bug_and_passes_the_clean_app(tmp_path, chromium_available):
    """Live vision check: the reviewer is the real default target chain.

    Opt in with MEGACOOK_LIVE_VISION=1 (free-tier quota is limited).  The
    review itself runs as a subprocess (the visual_review CLI) because the
    test session's socket guard forbids non-loopback connections.
    """
    import os
    import subprocess
    import sys

    if not os.environ.get("MEGACOOK_LIVE_VISION"):
        pytest.skip("set MEGACOOK_LIVE_VISION=1 to run the live vision review")

    repo_root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    def live_review(report_dir):
        proc = subprocess.run(
            [sys.executable, "-m", "megacook.vibe.visual_review",
             "--report", str(Path(report_dir) / "see-report.json"),
             "--spec", str(FIXTURES / "spec.md"), "--json"],
            cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=300,
        )
        assert proc.stdout.strip(), proc.stderr[-500:]
        return json.loads(proc.stdout)

    good = capture(_page("good.html"), tmp_path / "good", FLOW)
    buggy = capture(_page("buggy_visual.html"), tmp_path / "buggy", FLOW)

    good_review = live_review(tmp_path / "good")
    assert good_review["vision"] is True, good_review.get("vision_error")
    assert good_review["verdict"] == "PASS", good_review

    bad_review = live_review(tmp_path / "buggy")
    assert bad_review["vision"] is True, bad_review.get("vision_error")
    assert bad_review["verdict"] == "FAIL"
    evidence = " ".join([str(c.get("evidence")) for c in bad_review["checks"]]
                        + [str(i.get("what")) for i in bad_review["issues"]]).lower()
    assert "clip" in evidence or "cut" in evidence or "truncat" in evidence
