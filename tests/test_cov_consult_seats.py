"""Behavioural coverage tests for megacook.consult.seats.

No browser or network: CDP and Tab are replaced with in-process fakes, and
reader/screens side effects are stubbed where the orchestration is under test.
"""
from __future__ import annotations

import json
import stat

import pytest

from megacook.consult import reader, screens, seats
from megacook.consult.errors import PolicyRefusal, TransportError, UsageError
from megacook.consult.ratelimit import RateLimiter
from megacook.consult.seats import CDPDriver, Seat, _RunLock, _safe_name


class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


# ---------------------------------------------------------------------------
# seat parsing helpers
# ---------------------------------------------------------------------------

def test_parse_seats_skips_blank_segments_and_accepts_none_or_auto():
    assert seats.parse_seats(None) == []
    assert seats.parse_seats("   ") == []
    assert seats.parse_seats("auto") == []
    got = seats.parse_seats("propose:perplexity,,attack:grok,")
    assert [(s.role, s.surface) for s in got] == [("propose", "perplexity"),
                                                  ("attack", "grok")]


def test_seats_from_names_resolves_aliases_and_checks_lengths():
    got = seats.seats_from_names(["aistudio", "grok"], roles=["attack", "alternatives"])
    assert [(s.role, s.surface) for s in got] == [("attack", "gemini"),
                                                  ("alternatives", "grok")]
    with pytest.raises(UsageError, match="roles and surfaces differ in length"):
        seats.seats_from_names(["grok"], roles=["propose", "attack"])


# ---------------------------------------------------------------------------
# CDPDriver with fake CDP / Tab
# ---------------------------------------------------------------------------

class FakeCDP:
    def __init__(self, version_info=None, targets=None, new=None):
        self.base = "http://127.0.0.1:9222"
        self.version_info = {"Browser": "FakeChrome/1"} if version_info is None else version_info
        self._targets = list(targets or [])
        self._new = new
        self.new_target_calls = []
        self.closed_targets = []

    def version(self):
        return self.version_info

    def targets(self):
        return list(self._targets)

    def new_target(self, url="about:blank"):
        self.new_target_calls.append(url)
        return self._new or {}

    def close_target(self, target_id):
        self.closed_targets.append(target_id)


def _driver_with(monkeypatch, fake_cdp, ready_timeout=1.0):
    monkeypatch.setattr(seats, "CDP", lambda base_url=None: fake_cdp)
    return CDPDriver("http://127.0.0.1:9222", ready_timeout=ready_timeout)


def test_cdp_driver_health_returns_info_or_refuses_non_browser(monkeypatch):
    drv = _driver_with(monkeypatch, FakeCDP())
    assert drv.ready_timeout == 1.0
    assert drv.health() == {"Browser": "FakeChrome/1"}
    drv2 = _driver_with(monkeypatch, FakeCDP(version_info={"webSocketDebuggerUrl": "ws://x"}))
    assert drv2.health() == {"webSocketDebuggerUrl": "ws://x"}
    drv3 = _driver_with(monkeypatch, FakeCDP(version_info={}))
    with pytest.raises(TransportError, match="did not report a browser"):
        drv3.health()


def test_probe_reports_known_surfaces_and_closes_tabs(monkeypatch):
    closed = []
    behaviours = {
        "ws://127.0.0.1:9222/a": {"result": {"composer": True, "challenge": False}},
        "ws://127.0.0.1:9222/c": {"error": RuntimeError("ws failed")},
    }

    class ProbeTab:
        def __init__(self, ws_url, timeout=30):
            self.ws_url = ws_url
            self.timeout = timeout
            self.behaviour = behaviours[ws_url]

        def eval(self, expression, timeout=None, await_promise=True):
            if "error" in self.behaviour:
                raise self.behaviour["error"]
            return self.behaviour["result"]

        def close(self):
            closed.append((self.ws_url, self.timeout))

    monkeypatch.setattr(seats, "Tab", ProbeTab)
    fake_cdp = FakeCDP(targets=[
        {"url": "https://chatgpt.com/c/old", "title": "ChatGPT",
         "webSocketDebuggerUrl": "ws://127.0.0.1:9222/a"},
        {"url": "https://chatgpt.com/c/dup", "title": "duplicate",
         "webSocketDebuggerUrl": "ws://127.0.0.1:9222/b"},
        {"url": "https://grok.com/", "title": "Grok"},
        {"url": "https://claude.ai/", "title": "Claude",
         "webSocketDebuggerUrl": "ws://127.0.0.1:9222/c"},
        {"url": "about:blank", "title": "blank"},
    ])
    drv = _driver_with(monkeypatch, fake_cdp)
    probe = drv.probe()
    assert set(probe) == {"chatgpt", "grok", "claude"}
    assert probe["chatgpt"]["composer"] is True
    assert probe["chatgpt"]["url"] == "https://chatgpt.com/c/old"
    assert probe["grok"]["composer"] is False
    assert probe["claude"]["composer"] is False
    assert "ws failed" in probe["claude"]["error"]
    assert sorted(ws for ws, _t in closed) == ["ws://127.0.0.1:9222/a",
                                                "ws://127.0.0.1:9222/c"]
    assert all(t == 10 for _ws, t in closed)


def test_ready_surfaces_filters_challenge_and_follows_auto_priority(monkeypatch):
    drv = _driver_with(monkeypatch, FakeCDP())
    monkeypatch.setattr(CDPDriver, "probe", lambda self: {
        "perplexity": {"composer": True, "challenge": False},
        "gemini": {"composer": True, "challenge": True},
        "chatgpt": {"composer": True, "challenge": False},
        "grok": {"composer": False, "challenge": False},
    })
    assert drv.ready_surfaces() == ["chatgpt", "perplexity"]


class NavTab:
    instances = []

    def __init__(self, ws_url, timeout=30):
        self.ws_url = ws_url
        self.timeout = timeout
        self.target_id = ""
        self.navigated = []
        self.closed = False
        NavTab.instances.append(self)

    def navigate(self, url, timeout=None):
        self.navigated.append(url)

    def close(self):
        self.closed = True


def test_ensure_tab_opens_fresh_target_and_leaves_existing_tabs_alone(monkeypatch):
    # Existing tabs (conversation or base URL) may hold user state/drafts and
    # are never reused or navigated; a fresh target is opened instead.
    NavTab.instances = []
    monkeypatch.setattr(seats, "Tab", NavTab)
    seen_wait = {}

    def fake_wait_ready(tab, timeout=reader.READY_TIMEOUT):
        seen_wait.update(tab=tab, timeout=timeout)
        return {"ready": True, "composer": True}

    monkeypatch.setattr(seats.reader, "wait_ready", fake_wait_ready)
    fake_cdp = FakeCDP(
        targets=[
            {"id": "old", "url": "https://chatgpt.com/c/old",
             "webSocketDebuggerUrl": "ws://127.0.0.1:9222/old"},
            {"id": "base", "url": "https://chatgpt.com/",
             "webSocketDebuggerUrl": "ws://127.0.0.1:9222/base"},
        ],
        new={"id": "fresh", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/fresh"})
    drv = _driver_with(monkeypatch, fake_cdp, ready_timeout=5.0)
    tab = drv.ensure_tab("chatgpt")
    assert fake_cdp.new_target_calls == ["https://chatgpt.com/"]
    assert tab.ws_url == "ws://127.0.0.1:9222/fresh"
    assert tab.target_id == "fresh"
    assert tab.navigated == ["https://chatgpt.com/"]
    assert [t.ws_url for t in NavTab.instances] == ["ws://127.0.0.1:9222/fresh"]
    assert seen_wait["tab"] is tab and seen_wait["timeout"] == 5.0
    drv.release_tab(tab)
    assert tab.closed is True
    assert fake_cdp.closed_targets == ["fresh"]
    drv.close()  # no-op, returns None


def test_ensure_tab_new_target_per_surface(monkeypatch):
    NavTab.instances = []
    monkeypatch.setattr(seats, "Tab", NavTab)
    monkeypatch.setattr(seats.reader, "wait_ready", lambda tab, timeout=0: {"ready": True})

    fake_cdp = FakeCDP(targets=[], new={"id": "new1",
                                        "webSocketDebuggerUrl": "ws://127.0.0.1:9222/new1"})
    drv = _driver_with(monkeypatch, fake_cdp)
    tab = drv.ensure_tab("grok")
    assert fake_cdp.new_target_calls == ["https://grok.com/"]
    assert tab.ws_url == "ws://127.0.0.1:9222/new1" and tab.target_id == "new1"
    assert tab.navigated == ["https://grok.com/"]


def test_ensure_tab_error_paths_close_tab_and_target(monkeypatch):
    NavTab.instances = []
    monkeypatch.setattr(seats, "Tab", NavTab)

    fake_cdp = FakeCDP(new={"id": "x"})
    drv = _driver_with(monkeypatch, fake_cdp)
    with pytest.raises(TransportError, match="no webSocketDebuggerUrl"):
        drv.ensure_tab("chatgpt")
    assert fake_cdp.closed_targets == ["x"]

    fake_cdp2 = FakeCDP(new={"id": "y",
                             "webSocketDebuggerUrl": "ws://127.0.0.1:9222/y"})
    drv2 = _driver_with(monkeypatch, fake_cdp2)
    monkeypatch.setattr(seats.reader, "wait_ready",
                        lambda tab, timeout=0: {"ready": False, "reason": "login-wall"})
    with pytest.raises(TransportError, match="chatgpt: login-wall"):
        drv2.ensure_tab("chatgpt")
    assert NavTab.instances[-1].closed is True
    assert fake_cdp2.closed_targets == ["y"]

    monkeypatch.setattr(seats.reader, "wait_ready",
                        lambda tab, timeout=0: {"ready": False})
    with pytest.raises(TransportError, match="chatgpt: not-ready"):
        drv2.ensure_tab("chatgpt")
    assert NavTab.instances[-1].closed is True
    assert fake_cdp2.closed_targets == ["y", "y"]


# ---------------------------------------------------------------------------
# run lock and filename helper
# ---------------------------------------------------------------------------

def test_run_lock_refuses_concurrent_holder_and_releases(tmp_path):
    with _RunLock(tmp_path) as first:
        assert first.fh is not None
        assert (tmp_path / ".run.lock").exists()
        with pytest.raises(TransportError, match="run lock held"):
            with _RunLock(tmp_path):
                pass
        assert stat.S_ISREG((tmp_path / ".run.lock").stat().st_mode)
    # released: a later acquisition succeeds
    with _RunLock(tmp_path) as second:
        assert second.fh is not None


def test_safe_name_replaces_unsafe_characters():
    assert _safe_name("propose:perplexity/a b") == "propose_perplexity_a_b"
    assert _safe_name("a.b-c_d") == "a.b-c_d"


# ---------------------------------------------------------------------------
# run_consult orchestration branches
# ---------------------------------------------------------------------------

class MiniTab:
    def __init__(self, name, screenshot=pytest.fail):
        self.name = name
        self._screenshot = screenshot
        self.navigated = []

    def navigate(self, url, timeout=None):
        self.navigated.append(url)

    def screenshot_png(self):
        if self._screenshot is pytest.fail:
            return b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
        if isinstance(self._screenshot, Exception):
            raise self._screenshot
        return self._screenshot

    def close(self):
        pass


class MiniDriver:
    def __init__(self, tabs=None, ready=None):
        self.tabs = tabs or {}
        self.ready = list(ready or [])
        self.ensured = []

    def health(self):
        return {"Browser": "FakeChrome/1"}

    def ready_surfaces(self):
        return list(self.ready)

    def ensure_tab(self, surface):
        self.ensured.append(surface)
        if surface not in self.tabs:
            raise TransportError(f"{surface}: no tab")
        return self.tabs[surface]


def test_run_consult_accepts_explicit_seat_objects_without_driver(tmp_path):
    out = seats.run_consult(
        question="q", seats=[Seat("propose", "perplexity"), Seat("attack", "grok")],
        home=tmp_path, dry_run=True)
    assert out["dry_run"] is True
    assert out["seats"] == [{"name": "perplexity", "role": "propose"},
                            {"name": "grok", "role": "attack"}]
    assert len(out["plan"]) == 2


def test_run_consult_auto_seats_uses_ready_surfaces_or_refuses(tmp_path):
    drv = MiniDriver(ready=["perplexity", "grok", "claude"])
    out = seats.run_consult(question="q", seats="auto", home=tmp_path,
                            driver=drv, dry_run=True)
    assert [(s["name"], s["role"]) for s in out["seats"]] == [
        ("perplexity", "propose"), ("grok", "attack"), ("claude", "alternatives")]

    one = MiniDriver(ready=["perplexity"])
    with pytest.raises(UsageError, match=r"fewer than 2 ready browser surfaces \(perplexity\)"):
        seats.run_consult(question="q", seats=None, home=tmp_path, driver=one, dry_run=True)

    none = MiniDriver(ready=[])
    with pytest.raises(UsageError, match=r"fewer than 2 ready browser surfaces \(none\)"):
        seats.run_consult(question="q", seats="auto", home=tmp_path, driver=none, dry_run=True)


def test_run_consult_refuses_too_many_seats_and_bad_consult_id(tmp_path):
    four = [Seat("propose", "perplexity"), Seat("attack", "grok"),
            Seat("alternatives", "qwen"), Seat("propose", "claude")]
    with pytest.raises(UsageError, match="seats at most 3 surfaces"):
        seats.run_consult(question="q", seats=four, home=tmp_path, dry_run=True)

    with pytest.raises(UsageError, match="consult id must be 4-40"):
        seats.run_consult(question="q", seats="propose:perplexity,attack:grok",
                          consult_id="ab", home=tmp_path, dry_run=True)


def test_run_consult_refuses_marker_collision_with_context(tmp_path):
    ctx = tmp_path / "ctx.txt"
    ctx.write_text("prefix JARVIS-CONSULT-MARKER:coltest:propose suffix\n",
                   encoding="utf-8")
    with pytest.raises(UsageError, match="marker collides"):
        seats.run_consult(question="q", context_files=[str(ctx)],
                          seats="propose:perplexity,attack:grok",
                          consult_id="coltest", home=tmp_path, dry_run=True)


def test_run_consult_propagates_policy_refusal_from_worker(tmp_path, monkeypatch):
    tabs = {"perplexity": MiniTab("perplexity"), "grok": MiniTab("grok")}

    def fake_deliver(tab, prompt, marker, end_marker=None, **kw):
        raise PolicyRefusal("refused by privacy guard, nothing was sent")

    monkeypatch.setattr(seats.reader, "deliver_and_read", fake_deliver)
    drv = MiniDriver(tabs=tabs)
    with pytest.raises(PolicyRefusal, match="refused by privacy guard"):
        seats.run_consult(
            question="q", seats="propose:perplexity,attack:grok",
            consult_id="test-policy", home=tmp_path, driver=drv,
            limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
            ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    # the run lock must be released even when a worker refuses
    assert not (tmp_path / "ledger.jsonl").exists()
    with _RunLock(tmp_path) as lock:
        assert lock.fh is not None


def test_run_consult_records_screenshot_success_and_failures(tmp_path, monkeypatch):
    tabs = {"perplexity": MiniTab("perplexity"), "grok": MiniTab("grok"),
            "qwen": MiniTab("qwen")}

    def fake_deliver(tab, prompt, marker, end_marker=None, **kw):
        if tab.name == "perplexity":
            return {"status": "answered", "text": "ANSWER TEXT", "delivered": True}
        raise RuntimeError(f"{tab.name} crashed")

    real_save = screens.save_png

    def flaky_save(tab, path):
        if tab.name in ("perplexity", "qwen"):
            raise ValueError("bad png")
        return real_save(tab, path)

    monkeypatch.setattr(seats.reader, "deliver_and_read", fake_deliver)
    monkeypatch.setattr(seats.screens, "save_png", flaky_save)

    drv = MiniDriver(tabs=tabs)
    out = seats.run_consult(
        question="q", seats="propose:perplexity,attack:grok,alternatives:qwen",
        consult_id="test-shots", home=tmp_path, driver=drv,
        limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
        ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)

    by_surface = {r["surface"]: r for r in out["results"]}
    assert by_surface["perplexity"]["status"] == "answered"
    assert by_surface["perplexity"]["screenshot_error"] == "bad png"
    assert "screenshot" not in by_surface["perplexity"]
    assert (tmp_path / "runs" / "test-shots" / "answer-perplexity.md").read_text(
        encoding="utf-8") == "ANSWER TEXT\n"
    assert by_surface["grok"]["status"] == "error"
    assert "RuntimeError: grok crashed" in by_surface["grok"]["detail"]
    assert (tmp_path / "runs" / "test-shots" / "screen-grok.png").is_file()
    assert by_surface["qwen"]["status"] == "error"
    assert "RuntimeError: qwen crashed" in by_surface["qwen"]["detail"]
    assert "screenshot" not in by_surface["qwen"]
    assert out["sent"] is True and out["ledger_row"]["result"] == "unresolved"
    saved = json.loads((tmp_path / "runs" / "test-shots" / "run.json").read_text(
        encoding="utf-8"))
    assert saved["id"] == "test-shots" and len(saved["results"]) == 3
