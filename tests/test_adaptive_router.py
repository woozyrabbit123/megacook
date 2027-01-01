"""Adaptive provider routing: per-provider ledger, demotion, auto ordering."""
import json
import tomllib

import pytest

from megacook.config import ConfigError, DEFAULT_TEMPLATE, validate
from megacook.router import RequestError, Router
from megacook.routing import adaptive_order

OR = "recursive/flint-v1.1:free"
SECOND = "example/second:free"
THIRD = "example/third:free"
GEMINI = "gemini-3.5-flash-lite"


def request(model="auto"):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def add_models(cfg, provider="openrouter", *extra):
    models = cfg["providers"][provider]["models"]
    for mid in extra:
        models.append({**models[0], "id": mid})


def rate_limited(store, provider, mid, times=1, retry_after=None):
    for _ in range(times):
        store.record(provider, mid, False, 0.1, "HTTP 429")
        store.record_rate_limit(provider, mid, retry_after)


# --- per-provider ledger ---------------------------------------------------------

def test_provider_ledger_counts_requests_tokens_latency_and_429s(store):
    store.record("openrouter", OR, True, 0.5,
                 usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})
    store.record("openrouter", SECOND, False, 1.5, "boom")
    store.record_rate_limit("openrouter", OR, "30")
    store.record("gemini", GEMINI, True, 2.0)
    ledger = store.provider_ledger()

    row = ledger["openrouter"]
    assert row["requests"] == 2 and row["successes"] == 1 and row["failures"] == 1
    assert row["rate_limits"] == 1 and row["rate_limit_rate"] == 0.5
    assert row["success_rate"] == 0.5
    assert row["prompt_tokens"] == 10 and row["completion_tokens"] == 4
    assert row["total_tokens"] == 14
    assert row["mean_latency_seconds"] == 1.0
    assert row["today"] == {"requests": 2, "successes": 1, "failures": 1,
                            "rate_limits": 1, "total_tokens": 14}
    assert row["recent"]["attempts"] == 2.0 and row["recent"]["rate_limits"] == 1.0
    assert row["last_rate_limit_at"] is not None

    grow = ledger["gemini"]
    assert grow["requests"] == 1 and grow["rate_limits"] == 0
    assert grow["rate_limit_rate"] == 0.0 and grow["mean_latency_seconds"] == 2.0
    # A provider with no traffic has no ledger row; nous is never routed at all.
    assert "groq" not in ledger and "nous" not in ledger


def test_provider_ledger_today_rolls_over_but_cumulative_counts_stay(store, clock):
    store.record("openrouter", OR, True, 0.2, usage={"total_tokens": 20})
    store.record_rate_limit("openrouter", OR, "1")
    assert store.provider_ledger()["openrouter"]["today"]["requests"] == 1
    assert store.provider_ledger()["openrouter"]["today"]["rate_limits"] == 1

    clock.advance(24 * 3600)  # next UTC day for openrouter (reset_timezone = UTC)
    row = store.provider_ledger()["openrouter"]
    assert row["today"] == {"requests": 0, "successes": 0, "failures": 0,
                            "rate_limits": 0, "total_tokens": 0}
    assert row["requests"] == 1 and row["rate_limits"] == 1 and row["total_tokens"] == 20


def test_provider_ledger_is_not_failed_by_a_usage_update(monkeypatch, store):
    # Ledger accounting must never fail a completion: even if the ledger write
    # raises, the request's own event row is still committed.
    def broken(*args, **kwargs):
        raise RuntimeError("ledger write failed")

    monkeypatch.setattr(store, "_ledger_touch", broken)
    store.record("openrouter", OR, True, 0.2)
    store.record_rate_limit("openrouter", OR, "5")
    assert store.ranking([("openrouter", OR)])[0]["requests"] == 1
    assert store.rate_limit_summary()["total"] == 1
    assert store.provider_ledger() == {}


# --- provider health / demotion --------------------------------------------------

def test_fresh_provider_is_healthy_and_one_isolated_429_does_not_demote(store):
    fresh = store.provider_health(["openrouter"])["openrouter"]
    assert fresh["demoted"] is False and fresh["reasons"] == []

    rate_limited(store, "openrouter", OR, 1)
    row = store.provider_health(["openrouter"])["openrouter"]
    assert row["rate_limit_streak"] == 1
    assert row["demoted"] is False  # the model-level cooldown handles a single 429


def test_consecutive_429s_demote_provider_for_two_half_lives(store, clock):
    rate_limited(store, "openrouter", OR, 2)
    row = store.provider_health(["openrouter"])["openrouter"]
    assert row["rate_limit_streak"] == 2
    assert row["demoted"] is True and row["reasons"] == ["rate_limits"]

    clock.advance(119)
    assert store.provider_health(["openrouter"])["openrouter"]["demoted"] is True
    clock.advance(2)  # 121s > 2 * adaptive.half_life_seconds (120s)
    assert store.provider_health(["openrouter"])["openrouter"]["demoted"] is False


def test_a_success_clears_the_429_streak_but_a_sustained_429_share_still_demotes(store):
    rate_limited(store, "openrouter", OR, 2)
    store.record("openrouter", OR, True, 0.2)
    row = store.provider_health(["openrouter"])["openrouter"]
    assert row["rate_limit_streak"] == 0
    assert row["rate_limit_rate"] == round(2 / 9, 4)  # 2 429s over (3 attempts + 6 prior)
    assert row["demoted"] is True  # streak is cleared, the 429 share is still above 0.20

    for _ in range(5):
        store.record("openrouter", OR, True, 0.2)
    row = store.provider_health(["openrouter"])["openrouter"]
    assert row["rate_limit_rate"] == round(2 / 14, 4) < 0.20
    assert row["demoted"] is False  # clean successes dilute the share back under the bar

    # One 429 in every two calls never builds a streak, yet the share stays high.
    for _ in range(4):
        rate_limited(store, "openrouter", SECOND, 1)
        store.record("openrouter", SECOND, True, 0.2)
    row = store.provider_health(["openrouter"])["openrouter"]
    assert row["rate_limit_streak"] == 0
    assert row["rate_limit_rate"] > 0.20
    assert row["demoted"] is True and row["reasons"] == ["rate_limits"]


def test_slow_provider_is_demoted_and_recovers_as_its_latency_decays(store, clock):
    for _ in range(3):
        store.record("gemini", GEMINI, True, 30.0)
    row = store.provider_health(["gemini"])["gemini"]
    assert row["mean_latency_seconds"] == 22.5  # 90s / (3 attempts + 1 prior)
    assert row["demoted"] is True and row["reasons"] == ["slow"]

    clock.advance(300)  # five half-lives
    row = store.provider_health(["gemini"])["gemini"]
    assert row["mean_latency_seconds"] == round(90 * 0.5 ** 5 / (1 + 3 * 0.5 ** 5), 4)
    assert row["demoted"] is False


def test_a_fast_provider_and_a_single_slow_call_are_not_demoted(store):
    for _ in range(3):
        store.record("groq", "openai/gpt-oss-20b", True, 0.2)
    assert store.provider_health(["groq"])["groq"]["demoted"] is False
    store.record("cloudflare", "@cf/openai/gpt-oss-20b", True, 12.0)
    row = store.provider_health(["cloudflare"])["cloudflare"]
    assert row["mean_latency_seconds"] == 6.0  # 12s / (1 attempt + 1 prior)
    assert row["demoted"] is False


# --- auto ordering ---------------------------------------------------------------

def test_adaptive_order_moves_demoted_provider_behind_healthy_ones(cfg, store, router):
    only(cfg, "openrouter", "gemini")
    add_models(cfg, "openrouter", SECOND)
    pairs = router.models()
    assert pairs == [("openrouter", OR), ("openrouter", SECOND), ("gemini", GEMINI)]
    assert adaptive_order(cfg, store, pairs) == pairs  # nobody demoted: order unchanged

    rate_limited(store, "openrouter", OR, 2)
    after = adaptive_order(cfg, store, pairs)
    assert after == [("gemini", GEMINI), ("openrouter", OR), ("openrouter", SECOND)]

    cfg["adaptive"]["enabled"] = False
    assert adaptive_order(cfg, store, pairs) == pairs  # flag off restores old ordering


def test_adaptive_order_is_stable_and_never_drops_a_provider(cfg, store, router):
    only(cfg, "openrouter", "groq", "gemini")
    pairs = router.models()
    for _ in range(3):
        store.record("gemini", GEMINI, True, 30.0)
    store.record("groq", "openai/gpt-oss-20b", True, 0.1)
    after = adaptive_order(cfg, store, pairs)
    assert sorted(after) == sorted(pairs)  # demotion reorders, never removes
    order = [p for p, _ in after]
    assert order.index("gemini") > max(i for i, p in enumerate(order) if p != "gemini")
    # healthy providers keep their relative order
    healthy = [(p, m) for p, m in after if p != "gemini"]
    assert healthy == [(p, m) for p, m in pairs if p != "gemini"]


STORM_MODELS = {OR, SECOND, THIRD}


def _storm_setup(cfg, router):
    only(cfg, "openrouter", "gemini")
    add_models(cfg, "openrouter", SECOND, THIRD)
    # Warm the openrouter models so the ranking prefers them over untested gemini.
    for _ in range(3):
        router.complete(request("openrouter/" + OR))
        router.complete(request("openrouter/" + SECOND))
        router.complete(request("openrouter/" + THIRD))


def test_auto_route_skips_remaining_models_of_a_provider_that_just_demoted(
        cfg, router, store, upstream, clock):
    _storm_setup(cfg, router)
    upstream.calls.clear()
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}] * 3

    selected, _ = router.complete(request())
    got = [c["body"]["model"] for c in upstream.calls]
    assert selected == "gemini/" + GEMINI
    assert got[-1] == GEMINI and len(got) == 3  # two models tried, the third was skipped
    assert got[0] != got[1] and set(got[:2]) <= STORM_MODELS
    assert store.provider_health(["openrouter"])["openrouter"]["demoted"] is True

    # The next auto request goes straight to the healthy provider.
    upstream.calls.clear()
    selected, _ = router.complete(request())
    assert selected == "gemini/" + GEMINI
    assert [c["provider"] for c in upstream.calls] == ["gemini"]


def test_auto_route_without_adaptive_still_probes_every_model_during_a_storm(
        cfg, router, store, upstream, clock):
    _storm_setup(cfg, router)
    cfg["adaptive"]["enabled"] = False
    upstream.calls.clear()
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "30"}}] * 3

    selected, _ = router.complete(request())
    got = [c["body"]["model"] for c in upstream.calls]
    assert selected == "gemini/" + GEMINI
    assert got[-1] == GEMINI and len(got) == 4  # every openrouter model is probed


def test_demoted_provider_still_serves_when_it_is_the_only_option(
        cfg, router, store, upstream, clock):
    only(cfg, "openrouter")
    # Retry off: this pins demotion/cooldown state, not the per-call retry path.
    cfg["retry"]["enabled"] = False
    upstream.responses["openrouter"] = [{"status": 429, "headers": {"Retry-After": "1"}}] * 2
    with pytest.raises(RequestError):
        router.complete(request())
    clock.advance(3)  # model cooldown lapses, then the provider 429s again
    with pytest.raises(RequestError):
        router.complete(request())
    assert store.provider_health(["openrouter"])["openrouter"]["demoted"] is True

    clock.advance(5)  # model cooldown lapses; the provider is still demoted
    upstream.responses["openrouter"] = [{"status": 200}]
    selected, _ = router.complete(request())
    assert selected == "openrouter/" + OR


def test_stats_and_status_report_expose_provider_ledger_and_health(
        cfg, router, store, upstream):
    only(cfg, "openrouter", "gemini")
    router.complete(request("openrouter/" + OR))
    stats = router.stats()
    assert stats["provider_usage"]["openrouter"]["requests"] == 1
    assert stats["provider_usage"]["openrouter"]["successes"] == 1
    assert stats["provider_health"]["openrouter"]["demoted"] is False
    providers = router.status_report()["providers"]
    assert providers["openrouter"]["usage"]["requests"] == 1
    assert providers["openrouter"]["health"]["demoted"] is False
    assert providers["gemini"]["usage"] is None


def test_cli_usage_prints_the_provider_section(monkeypatch, capsys, cfg, router, store):
    from megacook import cli
    import megacook.router as router_mod

    store.record("openrouter", OR, True, 0.4, usage={"total_tokens": 30})
    rate_limited(store, "openrouter", OR, 2)
    cfg["server"]["port"] = 1  # nothing listens there; forces the local report
    monkeypatch.setattr(cli, "load", lambda path: cfg)
    monkeypatch.setattr(router_mod, "Router", lambda c, s: router)
    assert cli.main(["--config", "/nonexistent", "usage"]) == 0
    out = capsys.readouterr().out
    assert "PROVIDER" in out
    rows = [row for row in out.splitlines() if row.split()[:1] == ["openrouter"]]
    assert len(rows) == 1
    assert "demoted:rate_limits" in rows[0] and "30" in rows[0]
    assert cli.main(["--config", "/nonexistent", "usage", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["providers"]["openrouter"]["requests"] == 3
    assert payload["provider_health"]["openrouter"]["demoted"] is True


# --- config ----------------------------------------------------------------------

def test_adaptive_config_defaults_and_validation():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        raw = tomllib.load(fh)
    cfg = validate(raw)
    assert cfg["adaptive"] == {"enabled": True, "half_life_seconds": 60.0,
                               "rate_limit_threshold": 0.20, "rate_limit_streak": 2,
                               "slow_seconds": 10.0}

    raw.pop("adaptive")  # absent section still gets the same defaults
    assert validate(raw)["adaptive"] == cfg["adaptive"]

    for section, bad in (("half_life_seconds", 0), ("rate_limit_threshold", 1.5),
                         ("rate_limit_streak", 0), ("slow_seconds", -1)):
        with DEFAULT_TEMPLATE.open("rb") as fh:
            broken = tomllib.load(fh)
        broken["adaptive"][section] = bad
        with pytest.raises(ConfigError):
            validate(broken)


def test_explicit_model_requests_are_untouched_by_adaptive_demotion(
        cfg, router, store, upstream):
    only(cfg, "openrouter", "gemini")
    rate_limited(store, "openrouter", OR, 2)
    upstream.responses["openrouter"] = [{"status": 200}]
    selected, _ = router.complete(request("openrouter/" + OR))
    assert selected == "openrouter/" + OR
    assert [c["provider"] for c in upstream.calls] == ["openrouter"]


def test_adaptive_context_is_not_needed_for_router_construction(cfg, store):
    # A config without an [adaptive] table (older config files) still routes.
    cfg.pop("adaptive", None)
    router = Router(cfg, store, transport=lambda *a, **k: None,
                    env={"OPENROUTER_API_KEY": "x", "MEGACOOK_OWNER_EMAIL": "owner@example.invalid"},
                    rand=lambda: 0.5)
    assert router.stats()["provider_usage"] == {}
