"""Regression: run_consult takes the run lock before creating/writing run files."""
from __future__ import annotations

import pytest

from megacook.consult import seats
from megacook.consult.errors import TransportError
from megacook.consult.ratelimit import RateLimiter
from megacook.consult.seats import _RunLock


class FakeClock:
    def __call__(self) -> float:
        return 1_000_000.0


class MiniTab:
    def __init__(self):
        self.navigated = []

    def navigate(self, url, timeout=None):
        self.navigated.append(url)

    def screenshot_png(self):
        return b"\x89PNG\r\n\x1a\n" + b"\x00" * 8

    def close(self):
        pass


class MiniDriver:
    def __init__(self, tabs=None):
        self.tabs = tabs or {}

    def health(self):
        return {"Browser": "FakeChrome/1"}

    def ensure_tab(self, surface):
        if surface not in self.tabs:
            raise TransportError(f"{surface}: no tab")
        return self.tabs[surface]


def test_refusal_while_locked_creates_no_run_files(tmp_path):
    drv = MiniDriver()
    with _RunLock(tmp_path):
        with pytest.raises(TransportError, match="run lock held"):
            seats.run_consult(
                question="q", seats="propose:perplexity,attack:grok",
                consult_id="race1", home=tmp_path, driver=drv,
                limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
                ledger_path=tmp_path / "ledger.jsonl",
                answer_timeout=1, poll=0.1)
    run_dir = tmp_path / "runs" / "race1"
    assert not (run_dir / "question.md").exists()
    assert not (run_dir / "prompt-perplexity.md").exists()
    assert not run_dir.exists()


def test_unlocked_run_still_writes_files_and_releases_lock(tmp_path, monkeypatch):
    tabs = {"perplexity": MiniTab(), "grok": MiniTab()}

    def fake_deliver(tab, prompt, marker, end_marker=None, **kw):
        return {"status": "answered", "text": "ANSWER", "delivered": True}

    monkeypatch.setattr(seats.reader, "deliver_and_read", fake_deliver)
    out = seats.run_consult(
        question="q", seats="propose:perplexity,attack:grok",
        consult_id="free1", home=tmp_path, driver=MiniDriver(tabs),
        limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
        ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    assert out["sent"] is True
    run_dir = tmp_path / "runs" / "free1"
    assert (run_dir / "question.md").is_file()
    assert (run_dir / "prompt-perplexity.md").is_file()
    assert (run_dir / "run.json").is_file()
    with _RunLock(tmp_path) as lock:
        assert lock.fh is not None
