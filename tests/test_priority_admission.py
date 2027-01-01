"""Issue #246: priority admission, reserve quota, header feedback, queue.

Offline fake upstreams only (conftest FakeUpstream / injected clocks).
"""
import copy
import json
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from megacook import cli
from megacook.config import DEFAULT_TEMPLATE, ConfigError, validate
from megacook.router import (
    RequestError, Router, _PriorityGate, parse_rate_limit_headers,
)
from megacook.routing import adaptive_order
from megacook.store import Store, day_window

OR = "recursive/flint-v1.1:free"
GROQ = "openai/gpt-oss-20b"
GROQ2 = "openai/gpt-oss-120b"
GEMINI = "gemini-3.5-flash-lite"


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def set_daily(cfg, provider, daily, rpm=100000):
    p = cfg["providers"][provider]
    p["daily"] = daily
    p["rpm"] = rpm
    for m in p["models"]:
        m["daily"] = daily
        m["rpm"] = rpm


def fresh_store(cfg, tmp_path, clock, name="state2"):
    cfg["server"]["state_dir"] = str(tmp_path / name)
    return Store(cfg, clock)


# ---------------------------------------------------------------- reserve core

def test_background_cannot_consume_interactive_reserve_concurrently(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.2
    set_daily(cfg, "groq", 100)
    cfg["server"]["state_dir"] = str(tmp_path / "race")
    stores = [Store(cfg, clock) for _ in range(2)]
    barrier = threading.Barrier(32)
    admitted, refused = [], []
    lock = threading.Lock()

    def hammer(store):
        barrier.wait()
        while True:
            ok, reason, retry_after = store.consume_result(
                "groq", GROQ, priority="background")
            with lock:
                (admitted if ok else refused).append((reason, retry_after))
            if not ok:
                return

    threads = [threading.Thread(target=hammer, args=(stores[i % 2],))
               for i in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert len(admitted) == 80
    assert len(refused) == 32
    assert all(r == "reserve" and ra > 0 for r, ra in refused)
    # The reserve is intact for interactive, and only for interactive.
    assert sum(stores[0].consume_result("groq", GROQ, priority="interactive")[0]
               for _ in range(21)) == 20
    ok, reason, _ = stores[0].consume_result("groq", GROQ, priority="interactive")
    assert (ok, reason) == (False, "unavailable")
    bucket = stores[0].quota_snapshot()["groq"]["buckets"]["provider:groq"]
    assert bucket["daily_used"] == 100


def test_mixed_priority_race_never_over_admits(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.2
    set_daily(cfg, "groq", 100)
    cfg["server"]["state_dir"] = str(tmp_path / "mixed")
    stores = [Store(cfg, clock) for _ in range(2)]
    barrier = threading.Barrier(32)
    counts = {"background": 0, "interactive": 0}
    lock = threading.Lock()

    def hammer(store, priority):
        barrier.wait()
        while store.consume_result("groq", GROQ, priority=priority)[0]:
            with lock:
                counts[priority] += 1

    threads = [threading.Thread(
        target=hammer,
        args=(stores[i % 2], "background" if i % 2 == 0 else "interactive"))
        for i in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert counts["background"] <= 80
    assert counts["background"] + counts["interactive"] <= 100


def test_reserve_boundaries(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.2
    cfg["priority"]["normal_reserve_fraction"] = 0.1
    set_daily(cfg, "groq", 50)
    store = fresh_store(cfg, tmp_path, clock)
    # background: 50 - 10 (interactive) - 5 (normal) = 35, exact boundary ok
    assert sum(store.consume_result("groq", GROQ, priority="background")[0]
               for _ in range(36)) == 35
    ok, reason, retry = store.consume_result("groq", GROQ, priority="background")
    assert (ok, reason) == (False, "reserve") and retry > 0
    # normal may use its own reserve but not interactive's: 5 more
    assert sum(store.consume_result("groq", GROQ, priority="normal")[0]
               for _ in range(6)) == 5
    assert store.consume_result("groq", GROQ, priority="normal")[1] == "reserve"
    # interactive may use everything: last 10
    assert sum(store.consume_result("groq", GROQ, priority="interactive")[0]
               for _ in range(11)) == 10
    bucket = store.quota_snapshot()["groq"]["buckets"]["provider:groq"]
    assert bucket["reserve_interactive"] == 10
    assert bucket["reserve_normal"] == 5
    assert bucket["remaining_background"] == 0


def test_neurons_cost_cannot_jump_reserve(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.2
    set_daily(cfg, "cloudflare", 100000)
    cfg["providers"]["cloudflare"]["neurons_daily"] = 1000
    store = fresh_store(cfg, tmp_path, clock)
    mid = cfg["providers"]["cloudflare"]["models"][0]["id"]
    ok, reason, _ = store.consume_result("cloudflare", mid, neurons=801,
                                         priority="background")
    assert (ok, reason) == (False, "reserve")
    assert store.consume_result("cloudflare", mid, neurons=800,
                                priority="background")[0]
    assert store.consume_result("cloudflare", mid, neurons=1,
                                priority="background")[1] == "reserve"
    assert store.consume_result("cloudflare", mid, neurons=200,
                                priority="interactive")[0]


def test_monthly_bucket_reserve(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.2
    set_daily(cfg, "cohere", 100000)
    cfg["providers"]["cohere"]["monthly"] = 100
    store = fresh_store(cfg, tmp_path, clock)
    mid = cfg["providers"]["cohere"]["models"][0]["id"]
    assert sum(store.consume_result("cohere", mid, priority="background")[0]
               for _ in range(81)) == 80
    assert sum(store.consume_result("cohere", mid, priority="interactive")[0]
               for _ in range(21)) == 20


def test_minute_bucket_unaffected_by_reserve(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 100, rpm=2)
    store = fresh_store(cfg, tmp_path, clock)
    assert store.consume_result("groq", GROQ, priority="background")[0]
    assert store.consume_result("groq", GROQ, priority="background")[0]
    ok, reason, _ = store.consume_result("groq", GROQ, priority="background")
    assert (ok, reason) == (False, "unavailable")  # minute, not reserve
    clock.advance(61)
    assert store.consume_result("groq", GROQ, priority="background")[0]


@pytest.mark.parametrize("daily,fi,fn,bg_admits", [
    (2, 0.2, 0.0, 1),    # tiny quota: positive fraction reserves 1
    (5, 0.1, 0.0, 4),
    (3, 0.9, 0.09, 1),   # cap daily-1: rounding never locks background out
    (2, 0.9, 0.09, 1),
    (1, 0.5, 0.0, 1),    # daily < 2: no reserve possible
])
def test_tiny_quota_rounding(cfg, tmp_path, clock, daily, fi, fn, bg_admits):
    cfg["priority"]["interactive_reserve_fraction"] = fi
    cfg["priority"]["normal_reserve_fraction"] = fn
    set_daily(cfg, "groq", daily)
    store = fresh_store(cfg, tmp_path, clock)
    assert sum(store.consume_result("groq", GROQ, priority="background")[0]
               for _ in range(daily + 1)) == bg_admits


def test_unknown_priority_fails_closed_to_normal(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    store = fresh_store(cfg, tmp_path, clock)
    assert sum(store.consume_result("groq", GROQ, priority="background")[0]
               for _ in range(6)) == 5
    # A forgetful/garbage caller cannot eat the interactive reserve.
    assert store.consume_result("groq", GROQ, priority="urgent!!")[1] == "reserve"
    assert not store.consume("groq", GROQ)  # wrapper defaults to normal


# ---------------------------------------------------------------- config

@pytest.mark.parametrize("section", [
    {"interactive_reserve_fraction": 0.6, "normal_reserve_fraction": 0.4},
    {"interactive_reserve_fraction": 1.0},
    {"interactive_reserve_fraction": -0.1},
    {"normal_reserve_fraction": -1},
    {"low_quota_fraction": 1.5},
    {"low_quota_fraction": -0.1},
    {"queue_ageing_seconds": 0},
    {"queue_ageing_seconds": 301},
    {"interactive_reserve_fraction": float("nan")},
    {"interactive_reserve_fraction": float("inf")},
    {"normal_reserve_fraction": float("nan")},
    {"low_quota_fraction": float("inf")},
    {"low_quota_fraction": float("nan")},
    {"queue_ageing_seconds": float("nan")},
    {"queue_ageing_seconds": float("inf")},
    {"interactive_reserve_fraction": True},
    {"queue_ageing_seconds": "30"},
])
def test_priority_config_rejected(cfg, section):
    bad = copy.deepcopy(cfg)
    bad["priority"] = section
    with pytest.raises(ConfigError):
        validate(bad)


def test_priority_config_not_a_table_and_bad_role_priority(cfg):
    bad = copy.deepcopy(cfg)
    bad["priority"] = "high"
    with pytest.raises(ConfigError):
        validate(bad)
    bad = copy.deepcopy(cfg)
    bad["roles"] = {"research": {"priority": "urgent"}}
    with pytest.raises(ConfigError):
        validate(bad)
    good = copy.deepcopy(cfg)
    good["roles"] = {"research": {"priority": "background"}}
    assert validate(good)["roles"]["research"]["priority"] == "background"


def test_no_priority_section_defaults(cfg, tmp_path, clock):
    raw = copy.deepcopy(cfg)
    del raw["priority"]
    validated = validate(raw)
    assert validated["priority"] == {
        "interactive_reserve_fraction": 0.0,
        "normal_reserve_fraction": 0.0,
        "queue_ageing_seconds": 30.0,
        "low_quota_fraction": 0.10,
    }
    # Admission identical to today: background can use the full daily quota.
    validated["server"]["state_dir"] = str(tmp_path / "defaults")
    set_daily(validated, "groq", 10)
    store = Store(validated, clock)
    assert sum(store.consume_result("groq", GROQ, priority="background")[0]
               for _ in range(11)) == 10


# ---------------------------------------------------------------- header / role

def test_priority_header_values_and_400s(cfg, router, upstream):
    only(cfg, "openrouter")
    for value in ("interactive", " Normal ", "BACKGROUND"):
        upstream.responses["openrouter"] = [{"status": 200}]
        router.complete(request("openrouter/" + OR),
                        headers={"X-Megacook-Priority": value})
        assert router.last_flags["priority"] == value.strip().lower()
    calls = len(upstream.calls)
    for headers in ({"X-Megacook-Priority": "urgent"},
                    {"X-Megacook-Priority": ""},
                    {"X-Megacook-Priority": "   "},
                    {"X-Megacook-Priority": "interactive",
                     "x-megacook-priority": "background"}):
        with pytest.raises(RequestError) as e:
            router.complete(request("openrouter/" + OR), headers=headers)
        assert e.value.status == 400
    assert len(upstream.calls) == calls  # zero upstream calls on a 400
    # Identical duplicates are fine.
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR),
                    headers={"X-Megacook-Priority": "background",
                             "x-megacook-priority": "Background"})
    assert router.last_flags["priority"] == "background"


def test_role_default_priority_and_header_override(cfg, router, upstream):
    only(cfg, "openrouter")
    cfg["roles"] = {"research": {"priority": "background"}}
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR), role="research")
    assert router.last_flags["priority"] == "background"
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR), role="research",
                    headers={"X-Megacook-Priority": "interactive"})
    assert router.last_flags["priority"] == "interactive"
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR))
    assert router.last_flags["priority"] == "normal"


# ---------------------------------------------------------------- lane behaviour

def exhaust_to_reserve(store, provider, mid, n):
    for _ in range(n):
        assert store.consume_result(provider, mid, priority="background")[0]


def test_auto_background_tries_next_lane(cfg, router, store, upstream):
    only(cfg, "groq", "openrouter")
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    cfg.setdefault("routing", {})["prefer"] = {
        "chat": [f"groq/{GROQ}", f"openrouter/{OR}"]}
    exhaust_to_reserve(store, "groq", GROQ, 5)
    upstream.responses["openrouter"] = [{"status": 200}]
    selected, _ = router.complete(
        request("auto"), headers={"X-Megacook-Priority": "background"})
    assert selected == "openrouter/" + OR
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]


def test_all_lanes_reserve_only_503_retry_after(cfg, router, store, upstream):
    only(cfg, "groq")
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    exhaust_to_reserve(store, "groq", GROQ, 5)
    with pytest.raises(RequestError) as e:
        router.complete(request("auto"),
                        headers={"X-Megacook-Priority": "background"})
    assert e.value.status == 503
    assert e.value.code == "priority_reserve"
    assert e.value.retry_after == 86400  # clock starts at UTC midnight
    assert upstream.calls == []


def test_pinned_reserve_only_no_drift(cfg, router, store, upstream):
    only(cfg, "groq", "openrouter")
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    exhaust_to_reserve(store, "groq", GROQ, 5)
    upstream.responses["openrouter"] = [{"status": 200}]
    with pytest.raises(RequestError) as e:
        router.complete(request("groq/" + GROQ),
                        headers={"X-Megacook-Priority": "background"})
    assert e.value.code == "priority_reserve"
    assert upstream.calls == []


def test_interactive_served_from_reserve_normal_blocked(cfg, router, store, upstream):
    only(cfg, "groq")
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    exhaust_to_reserve(store, "groq", GROQ, 5)
    with pytest.raises(RequestError) as e:
        router.complete(request("auto"))  # normal
    assert e.value.code == "priority_reserve"
    upstream.responses["groq"] = [{"status": 200}]
    selected, _ = router.complete(
        request("auto"), headers={"X-Megacook-Priority": "interactive"})
    assert selected.startswith("groq/")


def test_reserve_reset_timezones(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "gemini", 10)
    set_daily(cfg, "groq", 10)
    store = fresh_store(cfg, tmp_path, clock)
    # 2026-12-29 07:30 UTC = 2026-12-28 23:30 in Los Angeles.
    clock.now = datetime(2026, 12, 29, 7, 30, tzinfo=timezone.utc).timestamp()
    exhaust_to_reserve(store, "gemini", GEMINI, 5)
    ok, reason, retry = store.consume_result("gemini", GEMINI, priority="background")
    assert (ok, reason) == (False, "reserve")
    assert retry == pytest.approx(1800)  # midnight Los Angeles
    exhaust_to_reserve(store, "groq", GROQ, 5)
    _, _, retry_utc = store.consume_result("groq", GROQ, priority="background")
    assert retry_utc == pytest.approx(16.5 * 3600)  # midnight UTC
    clock.advance(1800)  # Los Angeles resets; reserve replenishes
    assert store.consume_result("gemini", GEMINI, priority="background")[0]


def test_reserve_reset_dst(cfg, tmp_path, clock):
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "gemini", 10)
    store = fresh_store(cfg, tmp_path, clock)
    # Spring-forward day in Los Angeles: 2026-03-08 09:30 UTC = 01:30 PST.
    clock.now = datetime(2026, 3, 8, 9, 30, tzinfo=timezone.utc).timestamp()
    exhaust_to_reserve(store, "gemini", GEMINI, 5)
    _, _, retry = store.consume_result("gemini", GEMINI, priority="background")
    # Next midnight is 2026-03-09 00:00 PDT = 07:00 UTC.
    assert retry == pytest.approx(21.5 * 3600)


# ---------------------------------------------------------------- header feedback

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc).timestamp()


@pytest.mark.parametrize("headers,expected", [
    ({"x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": "7",
      "x-ratelimit-limit-tokens": "10000", "x-ratelimit-remaining-tokens": "500",
      "x-ratelimit-reset-requests": "2m59.56s"},
     {"limit_requests": 100, "remaining_requests": 7, "limit_tokens": 10000,
      "remaining_tokens": 500, "reset_at": NOW + 179.56}),
    ({"x-ratelimit-limit": "50", "x-ratelimit-remaining": "3",
      "x-ratelimit-reset": str(int((NOW + 3600) * 1000))},
     {"limit_requests": 50, "remaining_requests": 3, "reset_at": NOW + 3600}),
    ({"ratelimit-limit": "10", "ratelimit-remaining": "9", "ratelimit-reset": "60"},
     {"limit_requests": 10, "remaining_requests": 9, "reset_at": NOW + 60}),
    ({"X-RateLimit-Remaining": "4"}, {"remaining_requests": 4}),
    ({"x-ratelimit-reset-tokens": "7.66s"}, {"reset_at": NOW + 7.66}),
    ({"x-ratelimit-remaining-requests": "1000000000000000000000000000000"},
     {"remaining_requests": 10 ** 12}),  # clamped, bounded
])
def test_parse_rate_limit_headers(headers, expected):
    parsed = parse_rate_limit_headers("groq", headers, NOW)
    assert parsed is not None
    for key, value in expected.items():
        assert parsed[key] == pytest.approx(value)


@pytest.mark.parametrize("headers", [
    {},
    {"content-type": "application/json"},          # Gemini-style absence
    {"x-ratelimit-remaining-requests": "abc"},
    {"x-ratelimit-remaining-requests": "-1"},
    {"x-ratelimit-remaining-requests": "nan"},
    {"x-ratelimit-remaining-requests": "inf"},
    {"x-ratelimit-remaining-requests": "1e999"},
    {"x-ratelimit-remaining-requests": ""},
    {"x-ratelimit-reset": "yesterday"},
    None,
])
def test_parse_rate_limit_headers_malformed_ignored(headers):
    assert parse_rate_limit_headers("gemini", headers, NOW) is None


def test_parse_reset_out_of_window_ignored_counts_kept():
    parsed = parse_rate_limit_headers(
        "openrouter",
        {"x-ratelimit-remaining": "5",
         "x-ratelimit-reset": str(int((NOW + 30 * 86400) * 1000))}, NOW)
    assert parsed == {"remaining_requests": 5}
    parsed = parse_rate_limit_headers(
        "openrouter",
        {"x-ratelimit-remaining": "5",
         "x-ratelimit-reset": str(int((NOW - 86400) * 1000))}, NOW)
    assert parsed == {"remaining_requests": 5}


def test_parse_reset_overlong_value_ignored_counts_kept():
    # A reset value longer than any legitimate format is ignored before the
    # duration regex runs: unitless digit strings otherwise backtrack
    # quadratically in that regex ('9' * 10000 took seconds), and a hostile
    # or broken upstream controls this header. The zero-padded and repeated
    # forms below would parse to an in-window reset without the bound, so
    # they pin it deterministically, without relying on timing alone.
    for value in ("0" * 100 + str(int(NOW + 60)), "0" * 100 + "60s",
                  "1s" * 100):
        assert parse_rate_limit_headers(
            "groq", {"x-ratelimit-reset": value}, NOW) is None
    start = time.perf_counter()
    parsed = parse_rate_limit_headers(
        "groq", {"x-ratelimit-remaining": "5",
                 "x-ratelimit-reset": "9" * 10000}, NOW)
    elapsed = time.perf_counter() - start
    assert parsed == {"remaining_requests": 5}
    assert elapsed < 2.0, f"overlong reset took {elapsed:.2f}s"


def test_parse_reset_legitimate_formats_still_parse():
    cases = [
        ("2m59.56s", NOW + 179.56),        # Groq composite duration
        ("1h30m", NOW + 5400),
        ("500ms", NOW + 0.5),
        ("2m 59.56s", NOW + 179.56),       # space between duration parts
        ("60", NOW + 60),                  # plain delta seconds
        ("60.5", NOW + 60.5),
        ("+60", NOW + 60),
        ("1e2", NOW + 100),
        (str(int(NOW + 3600)), NOW + 3600),            # epoch seconds
        (str(int((NOW + 3600) * 1000)), NOW + 3600),  # epoch milliseconds
        ("0" * 62 + "60", NOW + 60),       # exactly at the length bound
        (" " * 100 + "60" + " " * 100, NOW + 60),  # padding is stripped first
    ]
    for value, expected in cases:
        parsed = parse_rate_limit_headers(
            "groq", {"x-ratelimit-reset": value}, NOW)
        assert parsed is not None, value
        assert parsed["reset_at"] == pytest.approx(expected), value
    # One character past the bound is ignored, even if it would parse.
    assert parse_rate_limit_headers(
        "groq", {"x-ratelimit-reset": "0" * 63 + "60"}, NOW) is None


def test_header_persistence_whole_row_replace_and_shared_pool(cfg, store, clock):
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 1, "limit_requests": 100,
                       "remaining_tokens": 5})
    store.record_rate_limit_headers("groq", GROQ, {"remaining_requests": 50})
    row = store.rate_limit_header_summary()[f"groq/{GROQ}"]
    assert row["remaining_requests"] == 50
    assert row["limit_requests"] is None  # partial update cannot resurrect stale
    assert row["remaining_tokens"] is None
    # OpenRouter pool is shared: one model's headers describe its sibling.
    store.record_rate_limit_headers(
        "openrouter", OR, {"remaining_requests": 1, "limit_requests": 50})
    assert f"openrouter/example/other:free" in store.low_quota_models(
        [("openrouter", "example/other:free")])
    # Non-shared provider: sibling unaffected.
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 1, "limit_requests": 100})
    assert f"groq/{GROQ2}" not in store.low_quota_models([("groq", GROQ2)])


def test_low_quota_ordering_stale_and_disabled(cfg, store, clock):
    pair = [("groq", GROQ), ("groq", GROQ2)]
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 1, "limit_requests": 100})
    assert adaptive_order(cfg, store, pair) == [("groq", GROQ2), ("groq", GROQ)]
    # Still serves when it is the only lane (demote-only, never removed).
    assert adaptive_order(cfg, store, [("groq", GROQ)]) == [("groq", GROQ)]
    clock.advance(3601)  # no reset_at: view older than an hour is stale
    assert adaptive_order(cfg, store, pair) == pair
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 1, "limit_requests": 100,
                       "reset_at": clock.now + 10})
    clock.advance(11)  # window reset: stale
    assert adaptive_order(cfg, store, pair) == pair
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 1, "limit_requests": 100})
    cfg["priority"]["low_quota_fraction"] = 0
    assert adaptive_order(cfg, store, pair) == pair


def test_spread_cannot_rotate_low_quota_to_head(cfg, router, store):
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 0, "limit_requests": 100})
    candidates = [("groq", GROQ2), ("groq", GROQ)]
    for _ in range(4):
        assert router._spread(list(candidates), "chat")[0] == ("groq", GROQ2)


def test_header_capture_success_and_429(cfg, router, store, upstream):
    only(cfg, "groq")
    upstream.responses["groq"] = [{
        "status": 200,
        "headers": {"x-ratelimit-limit-requests": "100",
                    "x-ratelimit-remaining-requests": "1",
                    "x-ratelimit-reset-requests": "60s"}}]
    router.complete(request("groq/" + GROQ))
    row = store.rate_limit_header_summary()[f"groq/{GROQ}"]
    assert row["remaining_requests"] == 1 and row["limit_requests"] == 100
    assert f"groq/{GROQ}" in store.low_quota_models([("groq", GROQ)])
    # 429 headers are captured too (pinned model fails over to sibling).
    upstream.responses["groq"] = [
        {"status": 429, "headers": {"x-ratelimit-limit-requests": "100",
                                    "x-ratelimit-remaining-requests": "0",
                                    "Retry-After": "30"}},
        {"status": 200}]
    selected, _ = router.complete(request("groq/" + GROQ))
    assert selected == "groq/" + GROQ2
    assert store.rate_limit_header_summary()[f"groq/{GROQ}"]["remaining_requests"] == 0


def test_pinned_model_order_unchanged_by_low_quota(cfg, router, store, upstream):
    only(cfg, "groq")
    store.record_rate_limit_headers(
        "groq", GROQ, {"remaining_requests": 0, "limit_requests": 100})
    upstream.responses["groq"] = [{"status": 200}]
    selected, _ = router.complete(request("groq/" + GROQ))
    assert selected == "groq/" + GROQ  # demoted for auto, never refused


# ---------------------------------------------------------------- queue gate

class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def gate_threads(gate, specs):
    """specs: list of (priority, lane_ready, client_gone). Returns order list."""
    order, errors = [], []

    def run(priority, lane_ready, client_gone):
        try:
            admitted, _ = gate.wait_turn(
                priority, 1000.0, lane_ready, client_gone,
                lambda s: time.sleep(0.001))
            if admitted:
                order.append(priority)
        except RequestError as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=s) for s in specs]
    for t in threads:
        t.start()
        time.sleep(0.02)  # deterministic enqueue order
    return threads, order, errors


def test_gate_interactive_jumps_background():
    clock = FakeClock()
    gate = _PriorityGate(30.0, clock=clock)
    ready = threading.Event()
    threads, order, errors = gate_threads(gate, [
        ("background", ready.is_set, None),
        ("interactive", ready.is_set, None),
    ])
    ready.set()
    for t in threads:
        t.join(timeout=5)
    assert order == ["interactive", "background"]
    assert errors == []


def test_gate_ageing_background_eventually_proceeds():
    clock = FakeClock()
    gate = _PriorityGate(10.0, clock=clock)
    ready = threading.Event()
    threads, order, errors = gate_threads(gate, [
        ("background", ready.is_set, None)])
    clock.now += 25  # aged two levels: effective interactive, FIFO first
    more, order2, _ = gate_threads(gate, [("normal", ready.is_set, None)])
    # share the same order list semantics: check via thread completion order
    ready.set()
    threads[0].join(timeout=5)
    assert order == ["background"]  # aged background admitted before fresh normal
    for t in more:
        t.join(timeout=5)
    assert order2 == ["normal"]


def test_gate_skip_not_ready_no_head_of_line_blocking():
    clock = FakeClock()
    gate = _PriorityGate(30.0, clock=clock)
    bg_ready = threading.Event()
    threads, order, errors = gate_threads(gate, [
        ("background", bg_ready.is_set, None),   # head, lane cooling
        ("normal", lambda: True, None),          # later, lane free
    ])
    threads[1].join(timeout=5)
    assert order == ["normal"]  # not blocked behind the unready head
    bg_ready.set()
    threads[0].join(timeout=5)
    assert order == ["normal", "background"]


def test_gate_bound_expiry_and_disconnect():
    clock = FakeClock()
    gate = _PriorityGate(30.0, clock=clock)
    admitted, waited = gate.wait_turn(
        "background", 0.3, lambda: False, None, lambda s: None)
    assert admitted is False and waited == pytest.approx(0.3)
    with pytest.raises(RequestError) as e:
        gate.wait_turn("background", 10.0, lambda: False, lambda: True,
                       lambda s: None)
    assert e.value.status == 499 and e.value.code == "client_disconnected"
    assert gate._waiters == []  # deregistered, reserves nothing
    admitted, _ = gate.wait_turn("normal", 1.0, lambda: True, None, lambda s: None)
    assert admitted is True


def test_queue_disconnect_reserves_no_quota(cfg, router, store, upstream):
    only(cfg, "openrouter")
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    store.cool("openrouter", retry_after=12)
    upstream.responses["openrouter"] = [{"status": 200}]
    with pytest.raises(RequestError) as e:
        router.complete(request("auto"), client_gone=lambda: True)
    assert e.value.code == "client_disconnected"
    assert upstream.calls == []
    bucket = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]
    assert bucket["daily_used"] == 0


def test_queue_waits_for_reserve_reset(cfg, router, store, upstream, clock):
    only(cfg, "groq")
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    cfg["retry"]["queue_when_exhausted"] = True
    cfg["retry"]["queue_max_wait_seconds"] = 30
    clock.now = datetime(2026, 12, 29, 23, 59, 50,
                         tzinfo=timezone.utc).timestamp()
    exhaust_to_reserve(store, "groq", GROQ, 5)
    upstream.responses["groq"] = [{"status": 200}]
    selected, _ = router.complete(
        request("auto"), headers={"X-Megacook-Priority": "background"})
    assert selected.startswith("groq/")
    assert router.last_flags["queued_seconds"] == pytest.approx(10, abs=0.2)


# ---------------------------------------------------------------- migration

def test_migration_preserves_counters(tmp_path, cfg, clock):
    state = tmp_path / "legacy"
    state.mkdir()
    db = sqlite3.connect(state / "megacook.sqlite3")
    start, _ = day_window(clock.now, "UTC", "00:00")
    db.execute("""CREATE TABLE buckets (key TEXT PRIMARY KEY, tokens REAL NOT NULL,
        updated REAL NOT NULL, day_start REAL NOT NULL, daily_used REAL NOT NULL)""")
    db.execute("INSERT INTO buckets VALUES('provider:groq', 10, ?, ?, 37)",
               (clock.now, start))
    db.execute("""CREATE TABLE usage (id INTEGER PRIMARY KEY AUTOINCREMENT,
        model TEXT NOT NULL, ts REAL NOT NULL, success INTEGER NOT NULL,
        prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
        reasoning_tokens INTEGER, cached_tokens INTEGER)""")
    db.execute("INSERT INTO usage(model,ts,success,total_tokens) VALUES(?,?,1,10)",
               (f"groq/{GROQ}", clock.now))
    db.execute("""CREATE TABLE cooldowns (provider TEXT PRIMARY KEY,
        until REAL NOT NULL, failures INTEGER NOT NULL)""")
    db.execute("INSERT INTO cooldowns VALUES('groq', ?, 1)", (clock.now + 100,))
    db.commit()
    db.close()
    cfg["server"]["state_dir"] = str(state)
    store = Store(cfg, clock)
    bucket = store.quota_snapshot()["groq"]["buckets"]["provider:groq"]
    assert bucket["daily_used"] == 37  # counters untouched
    summary = store.usage_summary()
    assert summary["requests"] == 1
    assert summary["by_priority"]["unknown"]["requests"] == 1
    assert summary["by_priority"]["unknown"]["total_tokens"] == 10
    with store.tx() as conn:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(usage)")}
    assert "priority" in columns
    assert store.consume("openrouter", OR)  # new consumes work
    store.record("openrouter", OR, True, 0.1, priority="background")
    assert store.usage_summary()["by_priority"]["background"]["requests"] == 1
    reopened = Store(cfg, clock)  # idempotent: unknown not double-seeded
    assert reopened.usage_summary()["by_priority"]["unknown"]["requests"] == 1


# ---------------------------------------------------------------- reporting

def test_reporting_stats_status_and_cli(cfg, router, store, upstream, monkeypatch, capsys):
    only(cfg, "groq")
    cfg["priority"]["interactive_reserve_fraction"] = 0.5
    set_daily(cfg, "groq", 10)
    upstream.responses["groq"] = [{"status": 200}, {"status": 200}]
    router.complete(request("auto"),
                    headers={"X-Megacook-Priority": "background"})
    router.complete(request("auto"),
                    headers={"X-Megacook-Priority": "interactive"})
    stats = router.stats()
    block = stats["priority"]
    assert block["interactive_reserve_fraction"] == 0.5
    assert block["usage_by_priority"]["background"]["requests"] == 1
    assert block["usage_by_priority"]["interactive"]["requests"] == 1
    bucket = block["reserve"]["groq"]["provider:groq"]
    assert bucket["reserve_interactive"] == 5
    assert bucket["remaining_background"] == 3
    status = router.status_report()
    assert status["priority"]["reserve"]["groq"]["provider:groq"][
        "remaining_interactive"] == 8
    # CLI usage --json carries the block; text shows the tables.
    monkeypatch.setattr(cli, "load", lambda path=None: cfg)
    monkeypatch.setattr(cli, "live_or_local", lambda c, r: stats)
    assert cli.main(["usage", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["priority"]["usage_by_priority"]["background"]["requests"] == 1
    assert cli.main(["usage"]) == 0
    out = capsys.readouterr().out
    assert "PRIORITY" in out and "background" in out
    assert "PRIORITY RESERVE REMAINING" in out
    # An older running router without the block must not crash the CLI.
    old = {k: v for k, v in stats.items() if k != "priority"}
    monkeypatch.setattr(cli, "live_or_local", lambda c, r: old)
    assert cli.main(["usage", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["priority"] == {}


def test_default_stats_priority_block_zero_reserve(cfg, router, upstream):
    only(cfg, "openrouter")
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR))
    block = router.stats()["priority"]
    assert block["interactive_reserve_fraction"] == 0.0
    assert block["usage_by_priority"]["normal"]["requests"] == 1
    assert all(b["reserve_interactive"] == 0
               for prov in block["reserve"].values() for b in prov.values())


# ---------------------------------------------------------------- safeguards

def test_kill_switch_still_refuses_interactive_and_cache_replay(
        cfg, router, upstream, tmp_path):
    only(cfg, "openrouter")
    cfg["cache"]["enabled"] = True
    headers = {"X-Megacook-Agent": "prio-agent",
               "X-Megacook-Priority": "interactive"}
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR), headers=headers)
    assert len(upstream.calls) == 1
    # Cached replay consumes no quota and is priority-independent...
    router.complete(request("openrouter/" + OR),
                    headers={**headers, "X-Megacook-Priority": "background"})
    assert router.last_flags["cache"] == "hit"
    assert len(upstream.calls) == 1
    # ...but the kill switch still gates replay, even for interactive.
    Path(cfg["security"]["kill_switch_path"]).write_text("on")
    with pytest.raises(RequestError) as e:
        router.complete(request("openrouter/" + OR), headers=headers)
    assert e.value.status == 503 and e.value.code == "kill_switch"
    assert len(upstream.calls) == 1


def test_private_replay_not_served_from_public_cache(cfg, router, upstream):
    only(cfg, "openrouter")
    cfg["cache"]["enabled"] = True
    cfg["security"]["private_providers"] = []
    headers = {"X-Megacook-Agent": "prio-agent"}
    upstream.responses["openrouter"] = [{"status": 200}]
    router.complete(request("openrouter/" + OR), headers=headers)
    with pytest.raises(RequestError) as e:
        router.complete(request("openrouter/" + OR),
                        headers={**headers, "X-Megacook-Trust": "private",
                                 "X-Megacook-Priority": "interactive"})
    assert e.value.status == 403
    assert len(upstream.calls) == 1


def test_priority_never_bypasses_quota_or_cooldown(cfg, router, store, upstream):
    only(cfg, "groq")
    set_daily(cfg, "groq", 1)
    upstream.responses["groq"] = [{"status": 200}]
    router.complete(request("auto"),
                    headers={"X-Megacook-Priority": "interactive"})
    with pytest.raises(RequestError) as e:  # daily quota exhausted for everyone
        router.complete(request("auto"),
                        headers={"X-Megacook-Priority": "interactive"})
    assert e.value.status == 503
    assert len(upstream.calls) == 1


def test_reload_config_updates_reserve_fractions(cfg, router, store, tmp_path):
    # reload_config swaps store.cfg too (verified seam): fractions follow.
    text = DEFAULT_TEMPLATE.read_text()
    text = text.replace('state_dir = "~/.local/state/megacook"',
                        f'state_dir = "{cfg["server"]["state_dir"]}"')
    assert "interactive_reserve_fraction = 0.0" in text
    text = text.replace("interactive_reserve_fraction = 0.0",
                        "interactive_reserve_fraction = 0.25", 1)
    path = tmp_path / "config.toml"
    path.write_text(text)
    path.chmod(0o444)
    tmp_path.chmod(0o555)
    try:
        assert router.reload_config(str(path)) is True, router.cfg_error
    finally:
        tmp_path.chmod(0o755)
        path.chmod(0o644)
    assert router.store.cfg is router.cfg
    assert router.store.cfg["priority"]["interactive_reserve_fraction"] == 0.25
    bucket = store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]
    assert bucket["reserve_interactive"] == math.floor(50 * 0.25)
