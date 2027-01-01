"""Fail-closed numeric validation for persisted quota buckets and usage.

Regression tests for issue #375: a negative persisted ``daily_used`` widened
the daily quota past its cap, TEXT/NaN/inf bucket values crashed
``status``/``consume_result`` with raw ``TypeError``/``IntegrityError``
instead of failing closed, a negative/NaN ``neurons`` cost refunded or
crashed quota accounting, and ``record()`` persisted raw usage/latency
poison (or silently dropped every counter update on a huge token count).
"""
from __future__ import annotations

import math
import threading

import pytest

from megacook.store import QuotaStateError, Store

MAX_USAGE_TOKENS = 10 ** 12
MAX_COUNTER = 4_000_000_000_000_000_000
MAX_LATENCY = 7 * 86400.0


def _small_caps(cfg, provider="openrouter", rpm=100, daily=5):
    p = cfg["providers"][provider]
    p["rpm"] = rpm
    p["daily"] = daily
    for m in p["models"]:
        m["rpm"] = rpm
        m["daily"] = daily
    return p["models"][0]["id"]


def _poison(store, column, value, key="provider:openrouter"):
    with store.tx() as db:
        db.execute(f"UPDATE buckets SET {column}=? WHERE key=?", (value, key))


def _bucket_rows(store):
    with store.tx() as db:
        return [dict(r) for r in db.execute("SELECT * FROM buckets ORDER BY key")]


# --- persisted bucket state -------------------------------------------------

@pytest.mark.parametrize("column,value", [
    ("daily_used", -1000.0),   # widens daily_remaining past the cap
    ("daily_used", "nan"),     # TEXT in a REAL column (sqlite affinity)
    ("daily_used", float("inf")),
    ("tokens", -5.0),
    ("tokens", "inf"),
    ("tokens", float("inf")),
    ("updated", "x"),
    ("updated", -1.0),
    ("updated", float("inf")),
    ("day_start", "x"),
    ("day_start", -1.0),       # would look like an ancient window: reset used
    ("day_start", float("inf")),
])
def test_corrupt_persisted_bucket_fails_closed(cfg, clock, column, value):
    mid = _small_caps(cfg)
    store = Store(cfg, clock)
    assert store.consume("openrouter", mid)
    _poison(store, column, value)
    before = _bucket_rows(store)

    with pytest.raises(QuotaStateError):
        store.status("openrouter", mid)
    with pytest.raises(QuotaStateError):
        store.status_priority("openrouter", mid)
    with pytest.raises(QuotaStateError):
        store.consume_result("openrouter", mid)
    with pytest.raises(QuotaStateError):
        store.quota_snapshot()
    # Refused, not repaired: the corrupt counters are left exactly as found
    # and no minute event was recorded for the refused consume.
    assert _bucket_rows(store) == before
    with store.tx() as db:
        assert db.execute("SELECT COUNT(*) FROM minute_events").fetchone()[0] == 2


def test_negative_daily_used_admits_nothing_past_daily_cap(cfg, clock):
    mid = _small_caps(cfg, daily=5)
    store = Store(cfg, clock)
    assert store.consume("openrouter", mid)
    _poison(store, "daily_used", -1000.0)
    for _ in range(10):
        with pytest.raises(QuotaStateError):
            store.consume("openrouter", mid)


@pytest.mark.parametrize("field,value", [
    ("rpm", -1), ("rpm", float("nan")), ("rpm", True), ("rpm", "x"),
    ("daily", -1), ("daily", float("inf")), ("daily", "x"), ("daily", None),
])
def test_invalid_bucket_limits_fail_closed(cfg, clock, field, value):
    mid = _small_caps(cfg)
    store = Store(cfg, clock)
    cfg["providers"]["openrouter"][field] = value
    with pytest.raises(QuotaStateError):
        store.status("openrouter", mid)
    with pytest.raises(QuotaStateError):
        store.consume_result("openrouter", mid)


# --- neurons cost ------------------------------------------------------------

@pytest.mark.parametrize("neurons", [
    -5, -0.5, float("nan"), float("inf"), float("-inf"), "x", "5", True, None,
    10 ** 400,
])
def test_invalid_neurons_cost_fails_closed_without_debit(cfg, clock, neurons):
    mid = _small_caps(cfg, provider="cloudflare", daily=100)
    cfg["providers"]["cloudflare"]["neurons_daily"] = 100
    store = Store(cfg, clock)

    assert store.status("cloudflare", mid, neurons=neurons)["available"] is False
    assert store.status_priority(
        "cloudflare", mid, neurons=neurons)["available"] is False
    assert store.consume_result(
        "cloudflare", mid, neurons=neurons) == (False, "unavailable", None)
    assert store.consume("cloudflare", mid, neurons=neurons) is False
    # Nothing was debited or refunded: no bucket row was even created.
    assert _bucket_rows(store) == []


def test_valid_neurons_cost_still_admits_exactly_to_cap(cfg, clock):
    mid = _small_caps(cfg, provider="cloudflare", daily=100)
    cfg["providers"]["cloudflare"]["neurons_daily"] = 100
    store = Store(cfg, clock)
    assert store.consume("cloudflare", mid, neurons=60)
    assert store.consume("cloudflare", mid, neurons=40)
    assert not store.consume("cloudflare", mid, neurons=1)
    snap = store.quota_snapshot()["cloudflare"]["buckets"]["neurons:cloudflare"]
    assert snap["daily_used"] == 100
    assert snap["daily_remaining"] == 0


# --- record() usage / latency sanitisation -----------------------------------

def test_record_sanitises_poisoned_usage_and_latency(cfg, clock):
    store = Store(cfg, clock)
    store.record(
        "openrouter", "m", True, float("inf"),
        usage={"prompt_tokens": -100, "completion_tokens": "x",
               "total_tokens": 10 ** 30, "reasoning_tokens": float("nan"),
               "cached_tokens": True},
        priority="normal")

    summary = store.usage_summary()
    assert summary["requests"] == 1
    assert summary["successful"] == 1
    assert summary["prompt_tokens"] == 0
    assert summary["completion_tokens"] == 0
    assert summary["total_tokens"] == MAX_USAGE_TOKENS
    assert summary["reasoning_tokens"] == 0
    assert summary["cached_tokens"] == 0
    assert summary["tokens_per_success"] == float(MAX_USAGE_TOKENS)
    by_priority = summary["by_priority"]["normal"]
    assert by_priority["requests"] == 1
    assert by_priority["total_tokens"] == MAX_USAGE_TOKENS

    ledger = store.provider_ledger()["openrouter"]
    assert ledger["requests"] == 1
    assert ledger["total_tokens"] == MAX_USAGE_TOKENS
    assert ledger["mean_latency_seconds"] == 0.0
    with store.tx() as db:
        assert db.execute("SELECT latency FROM events").fetchone()[0] == 0.0


@pytest.mark.parametrize("latency,expected", [
    (float("nan"), 0.0), (float("inf"), 0.0), (float("-inf"), 0.0),
    (-5.0, 0.0), ("x", 0.0), (True, 0.0), (None, 0.0),
    (1e308, MAX_LATENCY), (2.5, 2.5),
])
def test_record_latency_is_sanitised(cfg, clock, latency, expected):
    store = Store(cfg, clock)
    store.record("openrouter", "m", True, latency)
    with store.tx() as db:
        stored = db.execute("SELECT latency FROM events").fetchone()[0]
    assert stored == expected
    score = store.ranking([("openrouter", "m")])[0]["score"]
    assert math.isfinite(score)


@pytest.mark.parametrize("usage", [[1, 2], "usage", 42])
def test_record_non_dict_usage_counts_as_no_usage(cfg, clock, usage):
    store = Store(cfg, clock)
    store.record("openrouter", "m", True, 0.1, usage=usage, priority="normal")
    summary = store.usage_summary()
    assert summary["requests"] == 0
    assert summary["by_priority"]["normal"]["requests"] == 1
    assert summary["by_priority"]["normal"]["no_usage"] == 1
    assert store.provider_ledger()["openrouter"]["requests"] == 1


def test_record_huge_counters_cannot_overflow_drop_updates(cfg, clock):
    store = Store(cfg, clock)
    int64_max = 2 ** 63 - 1
    with store.tx() as db:
        db.execute(
            "INSERT INTO priority_usage(priority, requests, prompt_tokens) "
            "VALUES('normal', 7, ?)", (int64_max,))
        db.execute(
            "INSERT INTO provider_ledger(provider, requests, total_tokens) "
            "VALUES('openrouter', 7, ?)", (int64_max,))
    store.record("openrouter", "m", True, 0.1,
                 usage={"prompt_tokens": 5, "completion_tokens": 5,
                        "total_tokens": 10},
                 priority="normal")
    by_priority = store.usage_summary()["by_priority"]["normal"]
    assert by_priority["requests"] == 8
    # Stored counter was clamped then incremented (update not dropped); the
    # summary display itself clamps at MAX_COUNTER.
    assert by_priority["prompt_tokens"] == MAX_COUNTER
    with store.tx() as db:
        stored = db.execute(
            "SELECT prompt_tokens FROM priority_usage WHERE priority='normal'"
        ).fetchone()[0]
    assert stored == MAX_COUNTER + 5
    ledger = store.provider_ledger()["openrouter"]
    assert ledger["requests"] == 8
    assert ledger["total_tokens"] == MAX_COUNTER + 10


def test_usage_summary_clamps_legacy_poisoned_rows(cfg, clock):
    store = Store(cfg, clock)
    with store.tx() as db:
        db.execute(
            "INSERT INTO usage(model, ts, success, prompt_tokens, "
            "completion_tokens, total_tokens) VALUES('m/x', ?, 1, -50, 'x', ?)",
            (clock.now, float("inf")))
        db.execute(
            "INSERT INTO priority_usage(priority, requests, total_tokens) "
            "VALUES('normal', 'x', -5)")
    summary = store.usage_summary()
    assert summary["prompt_tokens"] == 0
    assert summary["total_tokens"] == MAX_COUNTER
    assert math.isfinite(summary["tokens_per_success"])
    assert summary["by_priority"]["normal"]["requests"] == 0
    assert summary["by_priority"]["normal"]["total_tokens"] == 0


# --- regressions -------------------------------------------------------------

def test_normal_consume_record_and_reopen(cfg, clock):
    mid = _small_caps(cfg)
    store = Store(cfg, clock)
    assert store.consume("openrouter", mid)
    store.record("openrouter", mid, True, 0.25,
                 usage={"prompt_tokens": 10, "completion_tokens": 5,
                        "total_tokens": 15},
                 priority="normal")
    reopened = Store(cfg, clock)
    snap = reopened.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]
    assert snap["daily_used"] == 1
    assert reopened.usage_summary()["total_tokens"] == 15
    assert reopened.provider_ledger()["openrouter"]["total_tokens"] == 15


def test_day_rollover_resets_daily_used(cfg, clock):
    mid = _small_caps(cfg, daily=1)
    store = Store(cfg, clock)
    assert store.consume("openrouter", mid)
    assert not store.consume("openrouter", mid)
    clock.advance(86400)
    assert store.consume("openrouter", mid)
    snap = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]
    assert snap["daily_used"] == 1


def test_clock_rollback_preserves_daily_used(cfg, clock):
    mid = _small_caps(cfg)
    store = Store(cfg, clock)
    clock.advance(7200)
    assert store.consume("openrouter", mid)
    clock.now -= 3600
    snap = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]
    assert snap["daily_used"] == 1
    assert snap["daily_remaining"] == 4


def test_concurrent_consume_admits_exactly_the_cap(cfg, clock):
    mid = _small_caps(cfg, daily=5)
    Store(cfg, clock)  # initialise once before the race
    results = []

    def attempt():
        results.append(Store(cfg, clock).consume("openrouter", mid))

    threads = [threading.Thread(target=attempt) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert sum(results) == 5
