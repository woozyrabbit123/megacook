"""Coverage tests for megacook.vibe.see: flow runner, dedupe, capture, CLI (fake browser)."""
import json
from types import SimpleNamespace

import pytest

from megacook.vibe import see, visual_review
from megacook.vibe.see import SeeError


def _page(structure=None, body="Hello world"):
    p = SimpleNamespace(
        structure=structure or {"document": {}, "clipped": [], "covered": [], "offscreen": [],
                                "low_contrast": [], "viewport": {}},
        body=body, calls=[], handlers={}, missing=set(), hidden=set(), goto_error=None)
    p.set_default_timeout = lambda t: p.calls.append(("timeout", t))
    p.on = lambda ev, cb: p.handlers.__setitem__(ev, cb)
    p.wait_for_timeout = lambda ms: p.calls.append(("wait", ms))
    p.screenshot = lambda path=None, full_page=True: p.calls.append(("shot", path, full_page))
    p.click = lambda sel, timeout=None: p.calls.append(("click", sel))
    p.fill = lambda sel, value, timeout=None: p.calls.append(("fill", sel, value))
    p.select_option = lambda sel, value=None, timeout=None: p.calls.append(("select", sel, value))
    p.press = lambda sel, key, timeout=None: p.calls.append(("press", sel, key))
    p.evaluate = lambda js: p.structure if "querySelectorAll" in js else p.body

    def goto(url, wait_until=None, timeout=None):
        p.calls.append(("goto", url))
        if p.goto_error:
            raise p.goto_error

    def locator(sel):
        n = SimpleNamespace(first=None, count=lambda: 0 if sel in p.missing else 1,
                            is_visible=lambda: sel not in p.hidden)
        n.first = n
        return n

    p.goto, p.locator = goto, locator
    return p


class _CM:
    def __init__(self, page):
        self.exited, self.launched = False, []
        self.context = SimpleNamespace(kwargs=None, new_page=lambda: page, close=lambda: None)
        self.pw = SimpleNamespace(chromium=SimpleNamespace(launch=self._launch))

    def _launch(self, headless=True):
        self.launched.append(headless)
        browser = SimpleNamespace(closed=False, contexts=[])
        browser.new_context = lambda **kw: (setattr(self.context, "kwargs", kw), self.context)[1]
        browser.close = lambda: setattr(browser, "closed", True)
        return browser

    def __enter__(self): return self.pw
    def __exit__(self, *a): self.exited = True


def _fake_pw(monkeypatch, page):
    cm = _CM(page)
    monkeypatch.setattr(see, "_playwright", lambda: (lambda: cm))
    return cm


def test_step_name_and_flow_file(tmp_path):
    assert see._safe_step_name("../../etc/passwd", 0) == "passwd"
    assert see._safe_step_name("a/b/c.png", 1) == "c.png"
    assert see._safe_step_name("..", 2) == "step-2"
    assert see._safe_step_name("my shot!!.png", 4) == "my-shot-.png"
    assert see._safe_step_name("a..b", 5) == "a.b"
    for raw in ("..", "../", "x/y", "a\\b", "."):
        out = see._safe_step_name(raw, 9)
        assert out and not any(ch in out for ch in "/\\") and ".." not in out
    good = tmp_path / "flow.json"
    good.write_text(json.dumps([{"op": "click", "selector": "#go"}]), encoding="utf-8")
    assert see._flow_from_file(str(good)) == [{"op": "click", "selector": "#go"}]
    with pytest.raises(SeeError, match="could not read flow file"):
        see._flow_from_file(str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SeeError):
        see._flow_from_file(str(bad))


def test_run_flow_executes_every_op_and_records_failures(tmp_path):
    page = _page()
    page.missing.add("#missing")

    def click(sel, timeout=None):
        page.calls.append(("click", sel))
        if sel == "#bad":
            raise RuntimeError("not clickable")

    page.click = click
    flow = [{"op": "click", "selector": "#go"}, {"op": "fill", "selector": "#n", "value": "Zen"},
            {"op": "select", "selector": "#p", "value": "a"},
            {"op": "press", "selector": "#n", "key": "Enter"},
            {"op": "click", "selector": "#bad"}, {"op": "wait", "ms": 5},
            {"op": "expect_text", "text": "world"}, {"op": "expect_text", "text": "absent"},
            {"op": "expect_visible", "selector": "#ok"},
            {"op": "expect_visible", "selector": "#missing"},
            {"op": "screenshot", "name": "../shot"}]
    errs = []
    results = see.run_flow(page, flow, "shot", "desktop", tmp_path, 7, 1000, errs)
    assert [r["ok"] for r in results] == [True, True, True, True, False, True, True,
                                          False, True, False, True]
    assert "not clickable" in results[4]["error"]
    assert "text not found" in results[7]["error"]
    assert "selector not found" in results[9]["error"]
    assert results[0]["selector"] == "#go" and results[6]["text"] == "world"
    shots = [c[1] for c in page.calls if c[0] == "shot"]
    assert shots[0].endswith("shot-desktop-shot.png") and ".." not in shots[0]
    assert ("wait", 5) in page.calls and ("wait", 7) in page.calls and errs == []


def test_dedupe_structure_drops_duplicates_and_caps_rows():
    structure = {"clipped": [{"path": "p", "text": "t"}, {"path": "p", "text": "t"},
                             {"path": "p", "text": "t", "by": "x"}],
                 "offscreen": [{"path": f"p{i}", "text": "t"} for i in range(45)],
                 "covered": [], "low_contrast": []}
    out = see._dedupe_structure(structure)
    assert len(out["clipped"]) == 2 and len(out["offscreen"]) == 40
    assert len(structure["offscreen"]) == 45  # input not mutated
    assert see._dedupe_structure({})["clipped"] == []


def test_capture_with_fake_browser_reports_issues_and_writes_report(monkeypatch, tmp_path):
    structure = {
        "document": {"horizontal_overflow": True, "scrollWidth": 1400},
        "viewport": {"width": 1280}, "headings": [], "controls": [],
        "clipped": [{"path": "p", "text": "clip", "scrollWidth": 10, "clientWidth": 5}],
        "covered": [{"path": "p", "text": "btn", "tag": "button", "by": "div", "by_text": "x"}],
        "offscreen": [{"path": "p", "text": "off", "kind": "text"}],
        "low_contrast": [{"path": "p", "text": "dim", "ratio": 2.0, "min_ratio": 4.5,
                          "color": "rgb(1,1,1)", "background": "rgb(2,2,2)"}],
    }
    page = _page(structure=structure)
    page.missing.add("#missing")

    def goto(url, wait_until=None, timeout=None):
        page.calls.append(("goto", url))
        M = lambda **kw: SimpleNamespace(**kw)
        page.handlers["console"](M(type="error", text="boom"))
        page.handlers["console"](M(type="warning", text="meh"))
        page.handlers["pageerror"](RuntimeError("uncaught"))
        page.handlers["requestfailed"](M(url="http://x/a.js", failure="net"))
        page.handlers["response"](M(url="http://x/b.js", status=500))

    page.goto = goto
    cm = _fake_pw(monkeypatch, page)
    out = tmp_path / "shots"
    flow = [{"op": "click", "selector": "#go"}, {"op": "expect_visible", "selector": "#missing"}]
    report = see.capture("http://127.0.0.1:9/", out, flow, viewports=["desktop"], wait_ms=0)
    assert cm.exited is True and cm.launched == [True]
    assert report["flow_steps"] == 2
    assert len(report["flow"]["desktop"]) == 2 and not report["flow"]["desktop"][1]["ok"]
    assert set(report["screenshots"]) == {"desktop", "desktop_after"}
    kinds = {i["kind"] for i in report["issues"]}
    assert {"flow_step_failed", "page_error", "console_error", "request_failed",
            "horizontal_overflow", "text_clipped", "control_covered",
            "offscreen_text", "low_contrast"} <= kinds
    assert report["deterministic_verdict"] == "FAIL" and report["ok"] is False
    assert report["console_warnings"][0]["text"] == "meh"
    saved = json.loads((out / "see-report.json").read_text(encoding="utf-8"))
    assert saved["url"] == "http://127.0.0.1:9/"
    assert report["report_path"] == str(out / "see-report.json")


def test_capture_clean_page_passes_and_errors_are_see_errors(monkeypatch, tmp_path):
    _fake_pw(monkeypatch, _page())
    report = see.capture("http://127.0.0.1:9/", tmp_path / "ok", viewports=["mobile"], wait_ms=0)
    assert report["deterministic_verdict"] == "PASS" and report["ok"] is True
    assert report["flow_steps"] == 0 and "mobile_after" not in report["screenshots"]
    assert report["viewports"] == {"mobile": {"width": 390, "height": 844}}
    with pytest.raises(SeeError, match="non-empty"):
        see.capture("", tmp_path / "x")
    with pytest.raises(SeeError, match="unknown viewport"):
        see.capture("http://127.0.0.1:9/", tmp_path / "x", viewports=["tv"])
    bad = _page()
    bad.goto_error = RuntimeError("connection refused")
    _fake_pw(monkeypatch, bad)
    with pytest.raises(SeeError, match="could not load"):
        see.capture("http://127.0.0.1:9/", tmp_path / "y", viewports=["desktop"], wait_ms=0)


def _report(verdict="PASS"):
    return {"stage": "see", "url": "http://127.0.0.1:9/", "deterministic_verdict": verdict,
            "screenshots": {"desktop": "x.png"}, "flow": {"desktop": [{"ok": True}]},
            "console_errors": [], "page_errors": [], "issues": [], "ok": verdict == "PASS"}


def test_main_exit_codes_json_and_error_paths(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(see, "capture", lambda url, out, flow=None: _report("PASS"))
    assert see.main(["--url", "http://127.0.0.1:9/", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "SEE PASS" in out and "flow steps: 1 run, 0 failed" in out
    monkeypatch.setattr(see, "capture", lambda url, out, flow=None: _report("FAIL"))
    assert see.main(["--url", "http://127.0.0.1:9/", "--out", str(tmp_path), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["report"]["deterministic_verdict"] == "FAIL"

    def boom(url, out, flow=None):
        raise SeeError("no browser")

    monkeypatch.setattr(see, "capture", boom)
    assert see.main(["--url", "http://127.0.0.1:9/", "--out", str(tmp_path)]) == 2
    assert "SEE ERROR: no browser" in capsys.readouterr().err
    monkeypatch.setattr(see, "capture", lambda url, out, flow=None: _report("PASS"))
    spec = tmp_path / "spec.md"
    spec.write_text("spec", encoding="utf-8")
    monkeypatch.setattr(visual_review, "review", lambda report, spec_text, **kw: {
        "verdict": "FAIL", "mode": "structure", "model": None,
        "issues": [{"severity": "major", "where": "desktop", "what": "clipped"}]})
    assert see.main(["--url", "http://127.0.0.1:9/", "--out", str(tmp_path),
                     "--spec", str(spec)]) == 1
    out = capsys.readouterr().out
    assert "REVIEW FAIL" in out and "clipped" in out
    assert json.loads((tmp_path / "see-review.json").read_text())["verdict"] == "FAIL"

    def review_boom(report, spec_text, **kw):
        raise visual_review.ReviewError("review down")

    monkeypatch.setattr(visual_review, "review", review_boom)
    # A requested review that errors is UNVERIFIED/error (2) per
    # docs/vibe-see.md, never a PASS (0) on the deterministic verdict alone.
    assert see.main(["--url", "http://127.0.0.1:9/", "--out", str(tmp_path),
                     "--spec", str(spec)]) == 2
    assert "REVIEW ERROR: review down" in capsys.readouterr().err
