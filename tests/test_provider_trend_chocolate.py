"""Provider health-trend flow: baseline vs recent windows, free-only.

Distinct from provider_ledger/provider_health/ranking (cumulative or
decayed snapshots): this compares two adjacent history windows per
provider and returns an improving/degrading/stable verdict.
"""
import copy
import json
import math

import pytest

from megacook.provider_trend import (
    ProviderTrendError,
    format_provider_trend,
    provider_trend,
)

NOW = 1_700_000_000.0
WINDOW = 3600.0
OR_MODEL = "example/flint:free"
GROQ_MODEL = "llama-3.3-70b-versatile"


def cfg():
    return {
        "providers": {
            "openrouter": {"enabled": True, "models": [
                {"id": OR_MODEL, "free": True, "enabled": True}]},
            "groq": {"enabled": True, "models": [
                {"id": GROQ_MODEL, "free": True, "enabled": True}]},
        },
        "extra_providers": {},
    }


def rows(provider, model, successes, failures, latency, ts, **extra):
    out = []
    for i in range(successes + failures):
        out.append({"provider": provider, "model": model, "ts": ts + i,
                    "success": i < successes, "latency": latency, **extra})
    return out


def trend(history, config=None, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("window_seconds", WINDOW)
    return provider_trend(config or cfg(), history, **kw)


def by_provider(report):
    return {r["provider"]: r for r in report["providers"]}


def test_improving_success_trend():
    history = (rows("openrouter", OR_MODEL, 5, 5, 1.0, NOW - 5400)
               + rows("openrouter", OR_MODEL, 10, 0, 1.0, NOW - 600))
    report = trend(history)
    row = by_provider(report)["openrouter"]
    assert row["verdict"] == "improving"
    assert row["baseline"]["success_rate"] == 0.5
    assert row["recent"]["success_rate"] == 1.0
    assert row["delta"]["success_rate"] == 0.5
    assert "success_improving" in row["reasons"]
    assert report["free_only"] is True
    assert report["summary"]["improving"] == 1
    json.dumps(report)  # plain JSON-able accounting


def test_degrading_latency_trend_with_stable_success():
    history = (rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 5400)
               + rows("groq", GROQ_MODEL, 10, 0, 2.0, NOW - 600))
    row = by_provider(trend(history))["groq"]
    assert row["verdict"] == "degrading"
    assert row["delta"]["mean_latency_seconds"] == 1.0
    assert row["delta"]["latency_ratio"] == 1.0
    assert "latency_degrading" in row["reasons"]


def test_stable_and_conflicting_signals():
    stable = (rows("groq", GROQ_MODEL, 9, 1, 1.0, NOW - 5400)
              + rows("groq", GROQ_MODEL, 9, 1, 1.05, NOW - 600))
    assert by_provider(trend(stable))["groq"]["verdict"] == "stable"

    conflict = (rows("groq", GROQ_MODEL, 5, 5, 1.0, NOW - 5400)
                + rows("groq", GROQ_MODEL, 10, 0, 2.0, NOW - 600))
    row = by_provider(trend(conflict))["groq"]
    assert row["verdict"] == "stable"
    assert "success_improving" in row["reasons"]
    assert "latency_degrading" in row["reasons"]
    assert "conflicting_signals" in row["reasons"]


def test_sparse_history_is_insufficient_not_stable():
    history = rows("openrouter", OR_MODEL, 2, 0, 1.0, NOW - 600)
    report = trend(history)
    providers = by_provider(report)
    assert providers["openrouter"]["verdict"] == "insufficient_data"
    assert providers["openrouter"]["baseline"]["samples"] == 0
    # A configured provider with no history at all is reported, not hidden.
    assert providers["groq"]["verdict"] == "insufficient_data"
    assert providers["groq"]["recent"]["success_rate"] is None
    assert report["summary"]["insufficient_data"] == 2


def test_paid_and_unconfigured_evidence_blocked_never_echoed():
    secret = "SECRET-PROMPT-TEXT"
    history = (
        rows("openrouter", OR_MODEL, 5, 5, 1.0, NOW - 5400, prompt=secret)
        + rows("openrouter", OR_MODEL, 10, 0, 1.0, NOW - 600, prompt=secret)
        # Hard paid deny, a non-:free openrouter id, an unconfigured model,
        # and rows self-marked paid / priced: none may move the trend.
        + rows("nous", "upstage/solar:free", 0, 20, 99.0, NOW - 600,
               prompt=secret)
        + rows("openrouter", "openai/gpt-5", 0, 20, 99.0, NOW - 600)
        + rows("groq", "some-paid-model", 0, 20, 99.0, NOW - 600)
        + rows("groq", GROQ_MODEL, 0, 5, 99.0, NOW - 600, free=False)
        + rows("groq", GROQ_MODEL, 0, 5, 99.0, NOW - 600, cost_usd=0.01)
        + rows("groq", GROQ_MODEL, 0, 5, 99.0, NOW - 600, paid=True)
    )
    report = trend(history)
    providers = by_provider(report)
    assert providers["openrouter"]["verdict"] == "improving"
    assert providers["groq"]["recent"]["samples"] == 0
    assert "nous" not in providers
    assert report["evidence"]["blocked"] == 75
    blob = json.dumps(report) + format_provider_trend(report)
    assert secret not in blob
    assert "nous" not in blob and "gpt-5" not in blob


def test_nan_and_corrupt_latencies_do_not_poison_trend():
    history = (rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 5400)
               + rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 600))
    for i, bad in enumerate([math.nan, math.inf, -math.inf, -1.0, True,
                             "fast", None, 10 ** 9]):
        history.append({"provider": "groq", "model": GROQ_MODEL,
                        "ts": NOW - 500 + i, "success": True,
                        "latency": bad})
    row = by_provider(trend(history))["groq"]
    assert row["recent"]["samples"] == 18  # successes still count
    assert row["recent"]["success_rate"] == 1.0
    assert row["recent"]["latency_samples"] == 10
    assert row["recent"]["mean_latency_seconds"] == 1.0
    assert row["recent"]["invalid_latency"] == 8
    assert row["verdict"] == "stable"


def test_corrupt_future_and_old_rows_excluded():
    history = (rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 5400)
               + rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 600))
    history += [
        "not-a-row", None, 42, {},
        {"provider": "groq", "model": GROQ_MODEL, "ts": "soon",
         "success": True, "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": True,
         "success": True, "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": math.nan,
         "success": True, "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW - 60,
         "success": "yes", "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW + 60,
         "success": False, "latency": 99.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW - 3 * WINDOW,
         "success": False, "latency": 99.0},
    ]
    report = trend(history)
    row = by_provider(report)["groq"]
    assert row["verdict"] == "stable"
    assert row["recent"]["samples"] == 10
    assert report["evidence"]["corrupt"] == 8
    assert report["evidence"]["excluded_future"] == 1
    assert report["evidence"]["excluded_old"] == 1
    assert report["evidence"]["accepted"] == 20


def test_window_boundaries():
    # Baseline is [now-2w, now-w); recent is [now-w, now].
    history = [
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW - 2 * WINDOW,
         "success": True, "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW - WINDOW - 1,
         "success": True, "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW - WINDOW,
         "success": True, "latency": 1.0},
        {"provider": "groq", "model": GROQ_MODEL, "ts": NOW,
         "success": True, "latency": 1.0},
    ]
    row = by_provider(trend(history, min_samples=2))["groq"]
    assert row["baseline"]["samples"] == 2
    assert row["recent"]["samples"] == 2


def test_combined_model_key_and_extra_provider():
    config = cfg()
    config["extra_providers"] = {"myfree": "https://example.invalid/v1"}
    config["providers"]["myfree"] = {"enabled": True, "models": [
        {"id": "m1", "free": True, "enabled": True}]}
    history = [
        {"model": f"openrouter/{OR_MODEL}", "ts": NOW - 5400 + i,
         "success": 0, "latency_seconds": 1.0} for i in range(5)
    ] + [
        {"model": f"openrouter/{OR_MODEL}", "timestamp": NOW - 600 + i,
         "ok": 1, "latency_seconds": 1.0} for i in range(5)
    ] + rows("myfree", "m1", 5, 0, 1.0, NOW - 5400) \
        + rows("myfree", "m1", 5, 0, 1.0, NOW - 600)
    providers = by_provider(trend(history, config))
    assert providers["openrouter"]["verdict"] == "improving"
    assert providers["openrouter"]["models"] == [OR_MODEL]
    assert providers["myfree"]["verdict"] == "stable"


def test_disabled_provider_and_model_evidence_blocked():
    config = cfg()
    config["providers"]["groq"]["enabled"] = False
    config["providers"]["openrouter"]["models"][0]["enabled"] = False
    history = (rows("groq", GROQ_MODEL, 5, 0, 1.0, NOW - 600)
               + rows("openrouter", OR_MODEL, 5, 0, 1.0, NOW - 600))
    report = trend(history, config)
    assert report["providers"] == []
    assert report["evidence"]["blocked"] == 10
    assert report["evidence"]["accepted"] == 0


def test_store_health_composed_and_raising_store_tolerated():
    class Store:
        def provider_health(self, providers):
            return {p: {"score": 0.42, "demoted": True,
                        "reasons": ["slow"], "prompt": "SECRET"}
                    for p in providers}

    history = (rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 5400)
               + rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 600))
    report = trend(history, store=Store())
    health = by_provider(report)["groq"]["health"]
    assert health == {"score": 0.42, "demoted": True, "reasons": ["slow"]}
    assert "SECRET" not in json.dumps(report)

    class Broken:
        def provider_health(self, providers):
            raise RuntimeError("boom SECRET")

    report = trend(history, store=Broken())
    assert by_provider(report)["groq"]["health"] is None
    assert "SECRET" not in json.dumps(report)


def test_degrading_first_ordering_and_inputs_not_mutated():
    config = cfg()
    history = (rows("openrouter", OR_MODEL, 5, 5, 1.0, NOW - 5400)
               + rows("openrouter", OR_MODEL, 10, 0, 1.0, NOW - 600)
               + rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 5400)
               + rows("groq", GROQ_MODEL, 5, 5, 1.0, NOW - 600))
    config_before = copy.deepcopy(config)
    history_before = copy.deepcopy(history)
    report = trend(history, config)
    assert [r["provider"] for r in report["providers"]] == [
        "groq", "openrouter"]
    assert config == config_before and history == history_before


def test_invalid_arguments_fail_closed():
    with pytest.raises(ProviderTrendError):
        trend([], window_seconds=math.nan)
    with pytest.raises(ProviderTrendError):
        trend([], window_seconds=0)
    with pytest.raises(ProviderTrendError):
        trend([], window_seconds=10 ** 9)
    with pytest.raises(ProviderTrendError):
        trend([], min_samples=0)
    with pytest.raises(ProviderTrendError):
        trend([], min_samples=True)
    with pytest.raises(ProviderTrendError):
        trend([], now=math.inf)
    with pytest.raises(ProviderTrendError):
        trend({"not": "a list"})
    with pytest.raises(ProviderTrendError):
        trend("not-a-list")
    with pytest.raises(ProviderTrendError):
        provider_trend(None, [], now=NOW)
    with pytest.raises(ProviderTrendError):
        provider_trend({"providers": {}}, [], now=NOW)


def test_history_row_cap_fails_closed(monkeypatch):
    import megacook.provider_trend as pt
    monkeypatch.setattr(pt, "MAX_HISTORY_ROWS", 3)
    with pytest.raises(ProviderTrendError):
        trend(rows("groq", GROQ_MODEL, 4, 0, 1.0, NOW - 600))


def test_huge_ints_zero_baseline_and_generator_history():
    history = (rows("groq", GROQ_MODEL, 5, 0, 0.0, NOW - 5400)
               + rows("groq", GROQ_MODEL, 5, 0, 1.0, NOW - 600))
    history.append({"provider": "groq", "model": GROQ_MODEL,
                    "ts": 10 ** 400, "success": True, "latency": 1.0})
    history.append({"provider": "groq", "model": GROQ_MODEL,
                    "ts": NOW - 10, "success": True, "latency": 10 ** 400})
    # A provider/model identity mismatch is blocked, not reinterpreted.
    history.append({"provider": "groq", "model": f"openrouter/{OR_MODEL}",
                    "ts": NOW - 10, "success": True, "latency": 1.0})
    report = trend(iter(history))
    row = by_provider(report)["groq"]
    assert row["verdict"] == "degrading"  # 0s baseline -> 1s recent
    assert row["delta"]["latency_ratio"] is None
    assert report["evidence"]["corrupt"] == 1
    assert report["evidence"]["blocked"] == 1


def test_format_is_plain_and_prompt_free():
    history = (rows("groq", GROQ_MODEL, 10, 0, 1.0, NOW - 5400,
                    prompt="SECRET")
               + rows("groq", GROQ_MODEL, 5, 5, 2.0, NOW - 600,
                      prompt="SECRET"))
    text = format_provider_trend(trend(history))
    assert "groq" in text and "degrading" in text
    assert "SECRET" not in text
    with pytest.raises(ProviderTrendError):
        format_provider_trend({"providers": "nope"})
    with pytest.raises(ProviderTrendError):
        format_provider_trend(None)
