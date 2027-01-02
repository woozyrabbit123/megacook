"""Provider-diversity concentration report (Chocolate).

Composes store usage share + quota headroom + routing order into a
Herfindahl-style concentration verdict and a diversification order over
proven-free alternatives only. Paid/unproven lanes are never suggested.
"""
import math

import pytest

from megacook.provider_diversity import provider_diversity_report

OR = "recursive/flint-v1.1:free"
GROQ = "openai/gpt-oss-20b"
GEMINI = "gemini-3.5-flash-lite"
CF = "@cf/openai/gpt-oss-20b"


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def record(store, provider, mid, successes, tokens_each=10):
    for _ in range(successes):
        store.record(provider, mid, True, 0.1,
                     usage={"prompt_tokens": tokens_each, "completion_tokens": 0,
                            "total_tokens": tokens_each})


class FakeStore:
    """Minimal store double: ledger + usage + quota snapshot, nothing else."""

    def __init__(self, ledger=None, usage=None, quota=None):
        self._ledger = ledger
        self._usage = usage
        self._quota = quota

    def provider_ledger(self):
        if isinstance(self._ledger, Exception):
            raise self._ledger
        return self._ledger

    def usage_summary(self):
        if isinstance(self._usage, Exception):
            raise self._usage
        return self._usage

    def quota_snapshot(self):
        if isinstance(self._quota, Exception):
            raise self._quota
        return self._quota


def bucket(remaining, limit):
    return {"daily_remaining": remaining, "daily_limit": limit,
            "daily_used": limit - remaining, "minute_remaining": 5, "rpm": 5}


def quota_for(cfg, fractions=None):
    """Quota snapshot shaped like Store.quota_snapshot for enabled providers."""
    fractions = fractions or {}
    out = {}
    for name, p in cfg["providers"].items():
        if not p.get("enabled", True):
            continue
        frac = fractions.get(name, 1.0)
        buckets = {f"provider:{name}": bucket(p["daily"] * frac, p["daily"])}
        for m in p.get("models", []):
            buckets[f"model:{name}/{m['id']}"] = bucket(m["daily"] * frac, m["daily"])
        out[name] = {"buckets": buckets, "cooldowns": {}}
    return out


# --- concentration maths over the real store --------------------------------

def test_concentrated_usage_hhi_and_dependency_verdict(cfg, store, env):
    only(cfg, "openrouter", "groq", "gemini")
    record(store, "openrouter", OR, 9)
    record(store, "groq", GROQ, 1)
    report = provider_diversity_report(
        cfg, store, [("openrouter", OR), ("groq", GROQ), ("gemini", GEMINI)], env=env)

    assert report["basis"] == "successful_requests"
    assert report["total_successful"] == 10
    # shares 0.9 / 0.1 / 0 -> HHI 0.82, effective providers ~1.22
    assert report["hhi"] == pytest.approx(0.82)
    assert report["hhi_points"] == pytest.approx(8200)
    assert report["effective_providers"] == pytest.approx(1 / 0.82, rel=1e-3)
    assert report["top_provider"] == "openrouter"
    assert report["top_share"] == pytest.approx(0.9)
    assert report["concentration"] == "severe"
    assert report["single_provider_dependency"] is True
    assert report["verdict"] == "single_provider_dependency"
    rows = {r["provider"]: r for r in report["providers"]}
    assert rows["openrouter"]["share"] == pytest.approx(0.9)
    assert rows["gemini"]["share"] == 0.0
    assert rows["gemini"]["headroom_fraction"] == pytest.approx(1.0)
    # Diversification: free alternatives to the dominant provider, never itself.
    order = [e["model"] for e in report["diversification_order"]]
    assert order and all(not m.startswith("openrouter/") for m in order)
    assert set(order) == {f"groq/{GROQ}", f"gemini/{GEMINI}"}
    assert all(e["free"] is True for e in report["diversification_order"])


def test_even_spread_is_diversified(cfg, store, env):
    only(cfg, "openrouter", "groq", "gemini", "cloudflare")
    for provider, mid in (("openrouter", OR), ("groq", GROQ),
                          ("gemini", GEMINI), ("cloudflare", CF)):
        record(store, provider, mid, 5)
    report = provider_diversity_report(cfg, store, env=env)
    assert report["hhi"] == pytest.approx(0.25)
    assert report["effective_providers"] == pytest.approx(4.0)
    assert report["single_provider_dependency"] is False
    assert report["verdict"] in ("diversified", "moderate_concentration")


def test_zero_usage_is_unknown_not_diversified(cfg, store, env):
    only(cfg, "openrouter", "groq", "gemini")
    report = provider_diversity_report(cfg, store, env=env)
    assert report["total_successful"] == 0
    assert report["hhi"] is None
    assert report["effective_providers"] is None
    assert report["top_provider"] is None
    assert report["concentration"] == "unknown"
    assert report["verdict"] == "no_usage"
    assert report["single_provider_dependency"] is False
    # Still tells the operator where free headroom sits.
    assert report["diversification_order"]


def test_single_eligible_provider_is_dependency_even_without_usage(cfg, store, env):
    only(cfg, "openrouter")
    report = provider_diversity_report(cfg, store, env=env)
    assert report["eligible_providers"] == ["openrouter"]
    assert report["single_provider_dependency"] is True
    assert report["verdict"] == "single_provider_dependency"
    assert report["diversification_order"] == []
    assert any("only one" in r for r in report["reasons"])


def test_routing_order_derived_from_config_and_task_preference(cfg, store, env):
    only(cfg, "openrouter", "groq", "gemini")
    record(store, "groq", GROQ, 10)
    report = provider_diversity_report(cfg, store, task="reasoning", env=env)
    # routing.prefer.reasoning puts groq's 120b first, then its 20b.
    assert report["routing_order"][0] == "groq/openai/gpt-oss-120b"
    rows = {r["provider"]: r for r in report["providers"]}
    assert rows["groq"]["routing_index"] == 0
    assert report["top_provider"] == "groq"
    assert all(not e["model"].startswith("groq/")
               for e in report["diversification_order"])


def test_token_share_reported_alongside_request_share(cfg, store, env):
    only(cfg, "openrouter", "groq")
    record(store, "openrouter", OR, 1, tokens_each=900)
    record(store, "groq", GROQ, 1, tokens_each=100)
    report = provider_diversity_report(cfg, store, env=env)
    assert report["hhi"] == pytest.approx(0.5)          # 1 success each
    assert report["token_hhi"] == pytest.approx(0.82)   # 900/100 tokens
    rows = {r["provider"]: r for r in report["providers"]}
    assert rows["openrouter"]["token_share"] == pytest.approx(0.9)


# --- paid / unproven lanes are never suggested -------------------------------

def test_paid_and_unknown_providers_never_suggested(cfg, env):
    only(cfg, "openrouter", "groq", "gemini")
    # A paid model smuggled into a free provider, plus the hard-denied nous.
    cfg["providers"]["groq"]["models"].append(
        {"id": "openai/gpt-oss-20b-paid", "free": False, "paid": True,
         "rpm": 1, "daily": 10})
    ledger = {
        "nous": {"requests": 90, "successes": 90, "total_tokens": 9000,
                 "today": {"requests": 90, "successes": 90}},
        "openrouter": {"requests": 10, "successes": 10, "total_tokens": 100,
                       "today": {"requests": 10, "successes": 10}},
        "mystery": {"requests": 5, "successes": 5, "total_tokens": 50,
                    "today": {"requests": 5, "successes": 5}},
    }
    store = FakeStore(ledger=ledger, usage={"by_model": {}}, quota=quota_for(cfg))
    ordered = [("nous", "upstage/solar-mini-4-5:free"),
               ("groq", "openai/gpt-oss-20b-paid"),
               ("mystery", "x"),
               ("openrouter", OR), ("groq", GROQ), ("gemini", GEMINI)]
    report = provider_diversity_report(cfg, store, ordered, env=env)

    suggested = [e["model"] for e in report["diversification_order"]]
    # Every proven-free alternative to the paid top provider, nothing else.
    assert set(suggested) == {f"openrouter/{OR}", f"groq/{GROQ}", f"gemini/{GEMINI}"}
    assert not any("nous" in m or "paid" in m or "mystery" in m for m in suggested)
    # Unknown/paid usage still counts toward concentration risk...
    assert report["top_provider"] == "nous"
    assert report["single_provider_dependency"] is True
    rows = {r["provider"]: r for r in report["providers"]}
    assert rows["nous"]["known"] is False
    assert rows["mystery"]["known"] is False
    assert rows["nous"]["eligible_free_models"] == []
    # ...and the rejected routing entries are explained, not silently dropped.
    excluded = {(e["model"], e["reason"]) for e in report["excluded_alternatives"]}
    assert any(m.startswith("nous/") for m, _ in excluded)
    assert any("paid" in m for m, _ in excluded)


def test_unfree_model_id_on_free_provider_never_suggested(cfg, env):
    only(cfg, "openrouter", "groq")
    # openrouter id without :free is not proven free even if marked free=true.
    cfg["providers"]["openrouter"]["models"].append(
        {"id": "vendor/paid-model", "free": True, "rpm": 1, "daily": 10})
    store = FakeStore(ledger={"groq": {"requests": 4, "successes": 4,
                                       "total_tokens": 0, "today": {}}},
                      usage={"by_model": {}}, quota=quota_for(cfg))
    report = provider_diversity_report(
        cfg, store,
        [("groq", GROQ), ("openrouter", "vendor/paid-model"), ("openrouter", OR)],
        env=env)
    suggested = [e["model"] for e in report["diversification_order"]]
    assert suggested == [f"openrouter/{OR}"]


def test_training_and_cohere_rotation_excluded(cfg, env):
    only(cfg, "openrouter", "groq", "cohere")
    cfg["providers"]["openrouter"]["models"].append(
        {"id": "openrouter/free", "free": True, "training": True,
         "rpm": 1, "daily": 10})
    store = FakeStore(ledger={"groq": {"requests": 4, "successes": 4,
                                       "total_tokens": 0, "today": {}}},
                      usage={"by_model": {}}, quota=quota_for(cfg))
    report = provider_diversity_report(
        cfg, store,
        [("groq", GROQ), ("openrouter", "openrouter/free"),
         ("cohere", "command-a-03-2025"), ("openrouter", OR)],
        env=env)
    suggested = [e["model"] for e in report["diversification_order"]]
    assert suggested == [f"openrouter/{OR}"]
    reasons = {e["model"]: e["reason"] for e in report["excluded_alternatives"]}
    assert reasons["openrouter/openrouter/free"] == "training_model"
    assert reasons["cohere/command-a-03-2025"] == "rotation_excluded"


def test_missing_credential_excluded_when_env_given(cfg):
    only(cfg, "openrouter", "groq", "gemini")
    store = FakeStore(ledger={"openrouter": {"requests": 4, "successes": 4,
                                             "total_tokens": 0, "today": {}}},
                      usage={"by_model": {}}, quota=quota_for(cfg))
    report = provider_diversity_report(
        cfg, store, [("openrouter", OR), ("groq", GROQ), ("gemini", GEMINI)],
        env={"OPENROUTER_API_KEY": "k", "GEMINI_API_KEY": "k"})  # no GROQ key
    suggested = [e["model"] for e in report["diversification_order"]]
    assert suggested == [f"gemini/{GEMINI}"]
    assert report["credential_checked"] is True


# --- quota headroom drives the diversification order -------------------------

def test_headroom_orders_alternatives_and_exhausted_excluded(cfg, env):
    only(cfg, "openrouter", "groq", "gemini", "cloudflare")
    ledger = {"openrouter": {"requests": 10, "successes": 10, "total_tokens": 0,
                             "today": {}},
              "groq": {"requests": 0, "successes": 0, "total_tokens": 0, "today": {}},
              "gemini": {"requests": 0, "successes": 0, "total_tokens": 0, "today": {}},
              "cloudflare": {"requests": 0, "successes": 0, "total_tokens": 0,
                             "today": {}}}
    quota = quota_for(cfg, {"groq": 0.1, "gemini": 0.9, "cloudflare": 0.0})
    store = FakeStore(ledger=ledger, usage={"by_model": {}}, quota=quota)
    report = provider_diversity_report(
        cfg, store,
        [("openrouter", OR), ("groq", GROQ), ("cloudflare", CF), ("gemini", GEMINI)],
        env=env)
    suggested = [e["provider"] for e in report["diversification_order"]]
    # gemini has far more headroom than groq despite later routing position;
    # cloudflare is exhausted and must not be suggested.
    assert suggested == ["gemini", "groq"]
    rows = {r["provider"]: r for r in report["providers"]}
    assert rows["cloudflare"]["headroom_fraction"] == 0.0
    assert rows["gemini"]["headroom_fraction"] == pytest.approx(0.9)
    assert any(e["provider"] == "cloudflare" and e["reason"] == "no_headroom"
               for e in report["excluded_alternatives"])


def test_unknown_headroom_fails_closed(cfg, env):
    only(cfg, "openrouter", "groq")
    store = FakeStore(
        ledger={"openrouter": {"requests": 4, "successes": 4, "total_tokens": 0,
                               "today": {}}},
        usage={"by_model": {}}, quota=RuntimeError("db gone"))
    report = provider_diversity_report(
        cfg, store, [("openrouter", OR), ("groq", GROQ)], env=env)
    assert report["diversification_order"] == []
    assert any("quota" in w for w in report["warnings"])
    rows = {r["provider"]: r for r in report["providers"]}
    assert rows["groq"]["headroom_fraction"] is None


# --- hostile inputs -----------------------------------------------------------

def test_nan_inf_negative_and_huge_counts_sanitised(cfg, env):
    only(cfg, "openrouter", "groq", "gemini")
    ledger = {
        "openrouter": {"requests": float("nan"), "successes": float("inf"),
                       "total_tokens": float("nan"), "today": {"successes": -3}},
        "groq": {"requests": 10, "successes": 10, "total_tokens": 10 ** 400,
                 "today": {"successes": 10}},
        "gemini": {"requests": -5, "successes": True, "total_tokens": "lots",
                   "today": {}},
    }
    quota = quota_for(cfg, {"groq": float("nan"), "gemini": float("inf")})
    store = FakeStore(ledger=ledger, usage={"by_model": {"groq/x": {"total_tokens": float("nan")}}},
                      quota=quota)
    report = provider_diversity_report(
        cfg, store, [("openrouter", OR), ("groq", GROQ), ("gemini", GEMINI)], env=env)
    assert math.isfinite(report["hhi"])
    assert report["top_provider"] == "groq"
    assert report["top_share"] == pytest.approx(1.0)
    for row in report["providers"]:
        assert math.isfinite(row["share"])
        assert row["headroom_fraction"] is None or 0.0 <= row["headroom_fraction"] <= 1.0
    # NaN/inf headroom is unknown, never a suggestion: gemini (inf) is
    # excluded, groq is dominant, only openrouter's proven headroom remains.
    assert [e["provider"] for e in report["diversification_order"]] == ["openrouter"]
    assert any(e["provider"] == "gemini" and e["reason"] == "headroom_unknown"
               for e in report["excluded_alternatives"])


def test_malformed_store_and_routing_entries_do_not_crash(cfg, env):
    only(cfg, "openrouter", "groq")
    store = FakeStore(ledger=RuntimeError("no ledger"),
                      usage={"by_model": {"openrouter/" + OR: {"requests": 3,
                                                               "successful": 3,
                                                               "total_tokens": 30},
                                          42: {"successful": 9},
                                          "broken": "nope"}},
                      quota=quota_for(cfg))
    ordered = [None, 42, ("openrouter",), "groq/" + GROQ, ("groq", GROQ),
               ("openrouter", OR), ["openrouter", OR]]
    report = provider_diversity_report(cfg, store, ordered, env=env)
    # Falls back to usage_summary share when the ledger is unavailable.
    assert report["usage_source"] == "usage_summary"
    assert report["top_provider"] == "openrouter"
    assert [e["model"] for e in report["diversification_order"]] == [f"groq/{GROQ}"]
    assert report["warnings"]


def test_no_usage_source_at_all_is_unknown(cfg, env):
    only(cfg, "openrouter", "groq")
    store = FakeStore(ledger=RuntimeError("x"), usage=RuntimeError("y"),
                      quota=quota_for(cfg))
    report = provider_diversity_report(cfg, store, env=env)
    assert report["verdict"] == "unknown"
    assert report["hhi"] is None
    assert report["single_provider_dependency"] is False


def test_attempts_only_basis_when_no_successes(cfg, env):
    only(cfg, "openrouter", "groq")
    ledger = {"openrouter": {"requests": 8, "successes": 0, "total_tokens": 0,
                             "today": {}},
              "groq": {"requests": 2, "successes": 0, "total_tokens": 0, "today": {}}}
    store = FakeStore(ledger=ledger, usage={"by_model": {}}, quota=quota_for(cfg))
    report = provider_diversity_report(cfg, store, env=env)
    assert report["basis"] == "requests"
    assert report["hhi"] == pytest.approx(0.68)
    assert report["top_provider"] == "openrouter"


def test_control_character_names_never_echoed(cfg, env):
    only(cfg, "openrouter", "groq")
    ledger = {"evil\nprovider": {"requests": 99, "successes": 99,
                                 "total_tokens": 0, "today": {}},
              "openrouter": {"requests": 1, "successes": 1, "total_tokens": 0,
                             "today": {}}}
    store = FakeStore(ledger=ledger, usage={"by_model": {}}, quota=quota_for(cfg))
    report = provider_diversity_report(
        cfg, store, [("evil\nprovider", "x"), ("openrouter", OR), ("groq", GROQ)],
        env=env)
    assert report["top_provider"] == "openrouter"
    assert "\n" not in repr(report["reasons"])
    assert "\n" not in repr(report["excluded_alternatives"])
    assert "\n" not in repr(report["routing_order"])


def test_none_config_and_store_report_unknown():
    report = provider_diversity_report(None, None)
    assert report["verdict"] == "unknown"
    assert report["hhi"] is None
    assert report["diversification_order"] == []
    assert report["paid_suggested"] is False


def test_cooling_model_skipped_for_sibling_model(cfg, env):
    only(cfg, "openrouter", "groq")
    quota = quota_for(cfg)
    quota["groq"]["cooldowns"] = {f"groq/{GROQ}": {"until": 9999999999,
                                                   "failures": 1}}
    store = FakeStore(
        ledger={"openrouter": {"requests": 9, "successes": 9, "total_tokens": 0,
                               "today": {}}},
        usage={"by_model": {}}, quota=quota)
    report = provider_diversity_report(
        cfg, store,
        [("openrouter", OR), ("groq", GROQ), ("groq", "openai/gpt-oss-120b")],
        env=env)
    assert [e["model"] for e in report["diversification_order"]] == \
        ["groq/openai/gpt-oss-120b"]
    assert any(e["model"] == f"groq/{GROQ}" and e["reason"] == "cooling_down"
               for e in report["excluded_alternatives"])
