"""Regression: per-day token total falls back to prompt+completion usage."""
from __future__ import annotations

from megacook.store import Store


def test_day_total_tokens_falls_back_to_prompt_plus_completion(cfg, clock):
    store = Store(cfg, clock)
    store.record("openrouter", "m", True, 0.2,
                 usage={"prompt_tokens": 10, "completion_tokens": 5})
    ledger = store.provider_ledger()["openrouter"]
    assert ledger["prompt_tokens"] == 10
    assert ledger["completion_tokens"] == 5
    assert ledger["today"]["total_tokens"] == 15


def test_day_total_tokens_prefers_total_tokens_when_present(cfg, clock):
    store = Store(cfg, clock)
    store.record("openrouter", "m", True, 0.2,
                 usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 20})
    ledger = store.provider_ledger()["openrouter"]
    assert ledger["total_tokens"] == 20
    assert ledger["today"]["total_tokens"] == 20
