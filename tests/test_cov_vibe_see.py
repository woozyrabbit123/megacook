"""Behavioural coverage for megacook.vibe.see: playwright loader, flow steps, capture paths."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from megacook.vibe import see
from megacook.vibe.see import SeeError


class _Page:
    def __init__(self, structure=None, body="Hello world"):
        self.structure = structure or {
            "document": {}, "clipped": [], "covered": [], "offscreen": [],
            "low_contrast": [], "viewport": {},
        }
        self.body = body
        self.calls = []
        self.handlers = {}
        self.missing = set()
        self.hidden = set()

    def set_default_timeout(self, t):
        self.calls.append(("timeout", t))

    def on(self, ev, cb):
        self.handlers[ev] = cb

    def wait_for_timeout(self, ms):
        self.calls.append(("wait", ms))

    def screenshot(self, path=None, full_page=True):
        self.calls.append(("shot", path, full_page))

    def click(self, sel, timeout=None):
        self.calls.append(("click", sel))

    def fill(self, sel, value, timeout=None):
        self.calls.append(("fill", sel, value))

    def select_option(self, sel, value=None, timeout=None):
        self.calls.append(("select", sel, value))

    def press(self, sel, key, timeout=None):
        self.calls.append(("press", sel, key))

    def evaluate(self, js):
        return self.structure if "querySelectorAll" in js else self.body

    def goto(self, url, wait_until=None, timeout=None):
        self.calls.append(("goto", url))

    def locator(self, sel):
        node = SimpleNamespace(
            first=None,
            count=lambda: 0 if sel in self.missing else 1,
            is_visible=lambda: sel not in self.hidden,
        )
        node.first = node
        return node


class _FakeCM:
    def __init__(self, page, *, launch_error=None, close_error=None, exit_error=None):
        self.page = page
        self.launched = []
        self.closed = False
        self.exited = False
        self.context_closed = 0
        self.context_kwargs = None
        self.launch_error = launch_error
        self.close_error = close_error
        self.exit_error = exit_error
        self.browser = SimpleNamespace(new_context=self._new_context,
                                       close=self._close_browser)
        self.pw = SimpleNamespace(chromium=SimpleNamespace(launch=self._launch))

    def _launch(self, headless=True):
        self.launched.append(headless)
        if self.launch_error:
            raise self.launch_error
        return self.browser

    def _new_context(self, **kw):
        self.context_kwargs = kw
        return SimpleNamespace(new_page=lambda: self.page,
                               close=self._close_context)

    def _close_context(self):
        self.context_closed += 1

    def _close_browser(self):
        self.closed = True
        if self.close_error:
            raise self.close_error

    def __enter__(self):
        return self.pw

    def __exit__(self, *exc):
        self.exited = True
        if self.exit_error:
            raise self.exit_error
        return False


def _fake_pw(monkeypatch, cm):
    monkeypatch.setattr(see, "_playwright", lambda: (lambda: cm))
    return cm


def test_playwright_missing_extra_raises_see_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    with pytest.raises(SeeError, match="needs Playwright"):
        see._playwright()


def test_playwright_returns_sync_playwright(monkeypatch):
    sentinel = object()
    pkg = ModuleType("playwright")
    sub = ModuleType("playwright.sync_api")
    sub.sync_playwright = sentinel
    pkg.sync_api = sub
    monkeypatch.setitem(sys.modules, "playwright", pkg)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sub)
    assert see._playwright() is sentinel


def test_run_flow_expect_visible_hidden_reports_error(tmp_path):
    page = _Page()
    page.hidden.add("#hidden")
    flow = [{"op": "expect_visible", "selector": "#hidden"},
            {"op": "expect_visible", "selector": "#shown"}]
    results = see.run_flow(page, flow, "shot", "desktop", tmp_path, 0, 1000, [])
    assert [r["ok"] for r in results] == [False, True]
    assert "selector is not visible" in results[0]["error"]
    assert "#hidden" in results[0]["error"]


def test_capture_wait_ms_waits_before_and_after_flow(monkeypatch, tmp_path):
    page = _Page()
    cm = _fake_pw(monkeypatch, _FakeCM(page))
    report = see.capture("http://127.0.0.1:9/", tmp_path / "shots",
                         [{"op": "click", "selector": "#go"}],
                         viewports=["desktop"], wait_ms=5)
    assert cm.launched == [True] and cm.closed and cm.exited and cm.context_closed == 1
    assert cm.context_kwargs["viewport"] == {"width": 1280, "height": 800}
    assert [c[1] for c in page.calls if c[0] == "wait"] == [5, 5, 5]
    assert report["flow_steps"] == 1
    assert report["flow"]["desktop"][0]["ok"] is True
    assert set(report["screenshots"]) == {"desktop", "desktop_after"}
    assert report["deterministic_verdict"] == "PASS" and report["ok"] is True


def test_capture_launch_failure_is_see_error(monkeypatch, tmp_path):
    cm = _fake_pw(monkeypatch, _FakeCM(_Page(), launch_error=RuntimeError("no chromium")))
    with pytest.raises(SeeError, match="could not launch headless Chromium") as exc:
        see.capture("http://127.0.0.1:9/", tmp_path / "x",
                    viewports=["desktop"], wait_ms=0)
    assert "RuntimeError" in str(exc.value)
    assert cm.exited is True


def test_capture_swallows_browser_close_and_playwright_exit_errors(monkeypatch, tmp_path):
    close_cm = _fake_pw(monkeypatch, _FakeCM(_Page(), close_error=RuntimeError("close boom")))
    report = see.capture("http://127.0.0.1:9/", tmp_path / "close",
                         viewports=["desktop"], wait_ms=0)
    assert report["deterministic_verdict"] == "PASS"
    assert close_cm.closed is True and close_cm.exited is True

    exit_cm = _fake_pw(monkeypatch, _FakeCM(_Page(), exit_error=RuntimeError("exit boom")))
    report2 = see.capture("http://127.0.0.1:9/", tmp_path / "exit",
                          viewports=["desktop"], wait_ms=0)
    assert report2["ok"] is True and exit_cm.exited is True
