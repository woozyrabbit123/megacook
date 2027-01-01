"""Regression: consult seats must not hijack/leak tabs or bypass validation.

No browser or network: CDP, Tab, driver, limiter and reader sends are fakes.
"""
from __future__ import annotations

import pytest

from megacook.consult import seats
from megacook.consult.errors import PolicyRefusal, TransportError, UsageError
from megacook.consult.ratelimit import RateLimiter
from megacook.consult.seats import CDPDriver, Seat


class FakeClock:
    def __init__(self, start=1_000_000.0):
        self.t = start

    def __call__(self):
        return self.t


# ---------------------------------------------------------------------------
# ensure_tab: existing user tabs are never navigated or reused
# ---------------------------------------------------------------------------

class FakeCDP:
    def __init__(self, targets=None, new=None):
        self.base = "http://127.0.0.1:9222"
        self._targets = list(targets or [])
        self._new = new
        self.new_target_calls = []
        self.closed_targets = []

    def version(self):
        return {"Browser": "FakeChrome/1"}

    def targets(self):
        return list(self._targets)

    def new_target(self, url="about:blank"):
        self.new_target_calls.append(url)
        return self._new or {"id": "fresh1",
                              "webSocketDebuggerUrl": "ws://127.0.0.1:9222/fresh1"}

    def close_target(self, target_id):
        self.closed_targets.append(target_id)


class NavTab:
    instances = []
    navigate_error = None

    def __init__(self, ws_url, timeout=30):
        self.ws_url = ws_url
        self.timeout = timeout
        self.target_id = ""
        self.navigated = []
        self.close_count = 0
        NavTab.instances.append(self)

    def navigate(self, url, timeout=None):
        self.navigated.append(url)
        if NavTab.navigate_error is not None:
            raise NavTab.navigate_error

    def close(self):
        self.close_count += 1


def _driver(monkeypatch, fake_cdp):
    NavTab.instances = []
    NavTab.navigate_error = None
    monkeypatch.setattr(seats, "CDP", lambda base_url=None: fake_cdp)
    monkeypatch.setattr(seats, "Tab", NavTab)
    monkeypatch.setattr(seats.reader, "wait_ready",
                        lambda tab, timeout=0: {"ready": True})
    return CDPDriver("http://127.0.0.1:9222", ready_timeout=1.0)


def test_ensure_tab_never_navigates_existing_conversation_tab(monkeypatch):
    fake_cdp = FakeCDP(targets=[
        {"id": "user-draft", "url": "https://chatgpt.com/c/user-draft",
         "webSocketDebuggerUrl": "ws://127.0.0.1:9222/user-draft"},
    ])
    drv = _driver(monkeypatch, fake_cdp)
    tab = drv.ensure_tab("chatgpt")
    # a fresh target was opened; the user's tab was never even connected to
    assert fake_cdp.new_target_calls == ["https://chatgpt.com/"]
    assert tab.ws_url == "ws://127.0.0.1:9222/fresh1"
    assert [t.ws_url for t in NavTab.instances] == ["ws://127.0.0.1:9222/fresh1"]
    assert tab.navigated == ["https://chatgpt.com/"]


def test_ensure_tab_does_not_reuse_existing_base_url_tab(monkeypatch):
    # A base-URL tab may hold an unsent draft in the composer; sending into it
    # (or reloading it) would destroy that state, so it is left alone too.
    fake_cdp = FakeCDP(targets=[
        {"id": "user-base", "url": "https://chatgpt.com/",
         "webSocketDebuggerUrl": "ws://127.0.0.1:9222/user-base"},
    ])
    drv = _driver(monkeypatch, fake_cdp)
    tab = drv.ensure_tab("chatgpt")
    assert fake_cdp.new_target_calls == ["https://chatgpt.com/"]
    assert tab.target_id == "fresh1"
    assert [t.ws_url for t in NavTab.instances] == ["ws://127.0.0.1:9222/fresh1"]


def test_ensure_tab_navigate_exception_closes_tab_and_target(monkeypatch):
    fake_cdp = FakeCDP()
    drv = _driver(monkeypatch, fake_cdp)
    NavTab.navigate_error = TransportError("navigate exploded")
    with pytest.raises(TransportError, match="navigate exploded"):
        drv.ensure_tab("chatgpt")
    assert NavTab.instances[-1].close_count == 1
    assert fake_cdp.closed_targets == ["fresh1"]


def test_ensure_tab_wait_ready_exception_closes_tab_and_target(monkeypatch):
    fake_cdp = FakeCDP()
    drv = _driver(monkeypatch, fake_cdp)

    def boom(tab, timeout=0):
        raise TransportError("wait exploded")

    monkeypatch.setattr(seats.reader, "wait_ready", boom)
    with pytest.raises(TransportError, match="wait exploded"):
        drv.ensure_tab("chatgpt")
    assert NavTab.instances[-1].close_count == 1
    assert fake_cdp.closed_targets == ["fresh1"]


def test_ensure_tab_not_ready_closes_tab_and_target(monkeypatch):
    fake_cdp = FakeCDP()
    drv = _driver(monkeypatch, fake_cdp)
    monkeypatch.setattr(seats.reader, "wait_ready",
                        lambda tab, timeout=0: {"ready": False, "reason": "login-wall"})
    with pytest.raises(TransportError, match="chatgpt: login-wall"):
        drv.ensure_tab("chatgpt")
    assert NavTab.instances[-1].close_count == 1
    assert fake_cdp.closed_targets == ["fresh1"]


def test_ensure_tab_missing_ws_closes_opened_target(monkeypatch):
    fake_cdp = FakeCDP(new={"id": "fresh-no-ws"})
    drv = _driver(monkeypatch, fake_cdp)
    with pytest.raises(TransportError, match="no webSocketDebuggerUrl"):
        drv.ensure_tab("chatgpt")
    assert fake_cdp.closed_targets == ["fresh-no-ws"]
    assert NavTab.instances == []


# ---------------------------------------------------------------------------
# seat validation at every entry point
# ---------------------------------------------------------------------------

def test_seats_from_names_rejects_duplicates_and_unknown_roles():
    with pytest.raises(UsageError, match="assigned twice"):
        seats.seats_from_names(["claude", "claude"], ["propose", "attack"])
    with pytest.raises(UsageError, match="assigned twice"):
        # aliases resolve before the duplicate check: aistudio == gemini
        seats.seats_from_names(["aistudio", "gemini"], ["propose", "attack"])
    with pytest.raises(UsageError, match="assigned twice"):
        seats.seats_from_names(["claude", "grok"], ["propose", "propose"])
    with pytest.raises(UsageError, match="unknown role"):
        seats.seats_from_names(["claude", "grok"], ["bogus", "bogus2"])
    with pytest.raises(UsageError, match="unknown surface"):
        seats.seats_from_names(["claude", "nosuch"], ["propose", "attack"])


def test_seats_from_names_normalises_role_case():
    got = seats.seats_from_names(["claude", "grok"], ["Propose", "ATTACK"])
    assert [(s.role, s.surface) for s in got] == [("propose", "claude"),
                                                  ("attack", "grok")]


class ExplodingDriver:
    def health(self):
        raise AssertionError("driver touched before seat validation")

    def ready_surfaces(self):
        raise AssertionError("driver touched before seat validation")

    def ensure_tab(self, surface):
        raise AssertionError("driver touched before seat validation")


class ExplodingLimiter:
    def check(self, surface):
        raise AssertionError("rate limiter touched before seat validation")

    def reserve_many(self, surfaces, min_allowed=2):
        raise AssertionError("rate limiter touched before seat validation")


@pytest.mark.parametrize("bad_seats,match", [
    ([Seat("propose", "claude"), Seat("attack", "claude")], "assigned twice"),
    ([Seat("propose", "aistudio"), Seat("attack", "gemini")], "assigned twice"),
    ([Seat("propose", "claude"), Seat("propose", "grok")], "assigned twice"),
    # seat-level message, distinct from prompts' later "unknown seat role"
    ([Seat("bogus", "claude"), Seat("attack", "grok")], "unknown role 'bogus'"),
    ([Seat("propose", "nosuch"), Seat("attack", "grok")], "unknown surface"),
])
def test_run_consult_rejects_invalid_seat_objects_before_any_touch(tmp_path, bad_seats, match):
    with pytest.raises(UsageError, match=match):
        seats.run_consult(question="q", seats=bad_seats, home=tmp_path,
                          driver=ExplodingDriver(), limiter=ExplodingLimiter())


# ---------------------------------------------------------------------------
# run_consult closes every opened tab on every path
# ---------------------------------------------------------------------------

class CountTab:
    def __init__(self, name):
        self.name = name
        self.close_count = 0

    def navigate(self, url, timeout=None):
        pass

    def screenshot_png(self):
        return b"\x89PNG\r\n\x1a\n" + b"\x00" * 8

    def close(self):
        self.close_count += 1


class FakeDriver:
    def __init__(self, tabs=None, fail=()):
        self.tabs = tabs or {}
        self.fail = set(fail)
        self.ensured = []

    def health(self):
        return {"Browser": "FakeChrome/1"}

    def ready_surfaces(self):
        return list(self.tabs)

    def ensure_tab(self, surface):
        self.ensured.append(surface)
        if surface in self.fail:
            raise TransportError(f"{surface}: no tab")
        return self.tabs[surface]


def _answered(monkeypatch):
    monkeypatch.setattr(
        seats.reader, "deliver_and_read",
        lambda tab, prompt, marker, end_marker=None, **kw: {
            "status": "answered", "text": "ANSWER", "delivered": True})
    monkeypatch.setattr(seats.screens, "save_png", lambda tab, path: str(path))


def test_run_consult_closes_tabs_on_success(tmp_path, monkeypatch):
    _answered(monkeypatch)
    tabs = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    out = seats.run_consult(
        question="q", seats="propose:perplexity,attack:grok",
        consult_id="close-success", home=tmp_path, driver=FakeDriver(tabs),
        limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
        ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    assert out["sent"] is True
    assert [t.close_count for t in tabs.values()] == [1, 1]


def test_run_consult_closes_opened_tabs_when_fewer_than_two_ready(tmp_path, monkeypatch):
    _answered(monkeypatch)
    tabs = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    with pytest.raises(TransportError, match="fewer than 2 seats ready"):
        seats.run_consult(
            question="q", seats="propose:perplexity,attack:grok",
            consult_id="close-notready", home=tmp_path,
            driver=FakeDriver(tabs, fail={"grok"}),
            limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
            ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    assert tabs["perplexity"].close_count == 1
    assert tabs["grok"].close_count == 0  # never opened


class ReserveRefusingLimiter:
    def check(self, surface):
        return True, "ok", 0.0

    def reserve_many(self, surfaces, min_allowed=2):
        return {s: (False, "hourly cap", 60.0, None) for s in surfaces}


def test_run_consult_closes_tabs_on_reserve_refusal(tmp_path, monkeypatch):
    _answered(monkeypatch)
    tabs = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    with pytest.raises(PolicyRefusal, match="refused by per-chatbot rate limits"):
        seats.run_consult(
            question="q", seats="propose:perplexity,attack:grok",
            consult_id="close-reserve", home=tmp_path, driver=FakeDriver(tabs),
            limiter=ReserveRefusingLimiter(),
            ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    assert [t.close_count for t in tabs.values()] == [1, 1]


def test_run_consult_closes_tabs_when_worker_raises(tmp_path, monkeypatch):
    def refuse(tab, prompt, marker, end_marker=None, **kw):
        raise PolicyRefusal("refused by privacy guard, nothing was sent")

    monkeypatch.setattr(seats.reader, "deliver_and_read", refuse)
    tabs = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    with pytest.raises(PolicyRefusal, match="refused by privacy guard"):
        seats.run_consult(
            question="q", seats="propose:perplexity,attack:grok",
            consult_id="close-worker", home=tmp_path, driver=FakeDriver(tabs),
            limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
            ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    assert [t.close_count for t in tabs.values()] == [1, 1]


# ---------------------------------------------------------------------------
# run_dir reuse refuses and preserves evidence byte-identically
# ---------------------------------------------------------------------------

def test_second_run_with_same_id_refuses_and_preserves_files(tmp_path, monkeypatch):
    _answered(monkeypatch)
    tabs = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    seats.run_consult(
        question="first question", seats="propose:perplexity,attack:grok",
        consult_id="reuse-id", home=tmp_path, driver=FakeDriver(tabs),
        limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
        ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    run_dir = tmp_path / "runs" / "reuse-id"
    before = {p.name: p.read_bytes() for p in sorted(run_dir.iterdir())}
    assert "run.json" in before and "answer-perplexity.md" in before

    tabs2 = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    drv2 = FakeDriver(tabs2)
    with pytest.raises(UsageError, match="already exists|already contains"):
        seats.run_consult(
            question="second question overwrites?", seats="propose:perplexity,attack:grok",
            consult_id="reuse-id", home=tmp_path, driver=drv2,
            limiter=RateLimiter(home=tmp_path, clock=FakeClock(2_000_000.0)),
            ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    after = {p.name: p.read_bytes() for p in sorted(run_dir.iterdir())}
    assert after == before
    assert drv2.ensured == []  # refused before opening any tab


def test_run_with_id_whose_dir_has_stale_evidence_refuses(tmp_path, monkeypatch):
    _answered(monkeypatch)
    run_dir = tmp_path / "runs" / "stale-id"
    run_dir.mkdir(parents=True)
    (run_dir / "answer-grok.md").write_text("stale evidence\n", encoding="utf-8")
    tabs = {"perplexity": CountTab("perplexity"), "grok": CountTab("grok")}
    drv = FakeDriver(tabs)
    with pytest.raises(UsageError, match="already exists|already contains"):
        seats.run_consult(
            question="q", seats="propose:perplexity,attack:grok",
            consult_id="stale-id", home=tmp_path, driver=drv,
            limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
            ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    assert (run_dir / "answer-grok.md").read_text(encoding="utf-8") == "stale evidence\n"
    assert sorted(p.name for p in run_dir.iterdir()) == ["answer-grok.md"]
    assert drv.ensured == []
