"""Model-deprecation migration plan: plan only, free replacements only."""
import copy
import json
import math
from datetime import datetime, timezone

import pytest

from megacook.model_deprecation import plan_migration, render_plan
from megacook.quality import QualityStore

NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)


def cfg(models=None, prefer=None):
    providers = {}
    for provider, rows in (models or {}).items():
        providers[provider] = {"enabled": True, "models": rows}
    out = {"providers": providers}
    if prefer is not None:
        out["routing"] = {"prefer": prefer}
    return out


def model(mid, ctx=None, **kw):
    row = {"id": mid, "free": True, "rpm": 5, "daily": 20}
    if ctx is not None:
        row["context_tokens"] = ctx
    row.update(kw)
    return row


def entry(plan, provider, mid):
    return next(e for e in plan["entries"]
                if e["provider"] == provider and e["id"] == mid)


def test_deprecated_and_unknown_in_use_with_free_replacements_ordered():
    config = cfg({
        "groq": [model("old-model", 32768), model("small-good", 8192),
                 model("big-ok", 131072), model("big-great", 131072)],
        "gemini": [model("gemini-3.5-flash-lite", 1048576)],
    }, prefer={"code": ["groq/old-model", "groq/ghost-model"]})
    catalogue = [
        {"provider": "groq", "id": "old-model", "free": True,
         "deprecated": True, "deprecation_date": "2027-02-01",
         "context_tokens": 32768, "replacement": "paid-shiny"},
        {"provider": "groq", "id": "paid-shiny", "free": False,
         "pricing": {"prompt": "1", "completion": "2"},
         "context_tokens": 999999},
        {"provider": "groq", "id": "small-good", "free": True,
         "context_tokens": 8192},
        {"provider": "groq", "id": "big-ok", "free": True,
         "context_tokens": 131072},
        {"provider": "groq", "id": "big-great", "free": True,
         "context_tokens": 131072},
        {"provider": "gemini", "id": "gemini-3.5-flash-lite", "free": True,
         "context_tokens": 1048576},
        # A catalogue-only free candidate, and a paid one that must never appear.
        {"provider": "groq", "id": "new-free", "pricing": {"prompt": 0, "completion": 0},
         "context_tokens": 65536},
        {"provider": "nous", "id": "upstage/solar-mini-4-5:free", "free": True,
         "context_tokens": 999999},
    ]
    quality = {"groq/small-good": 0.99, "groq/big-ok": 0.60,
               "groq/big-great": 0.90, "groq/new-free": 0.70,
               "groq/paid-shiny": 1.0, "gemini/gemini-3.5-flash-lite": 0.80}
    before = copy.deepcopy((config, catalogue, quality))
    plan = plan_migration(config, catalogue=catalogue, quality=quality,
                          category="code", now=NOW)
    assert (config, catalogue, quality) == before  # edits nothing
    assert plan["action"] == "plan_only" and plan["edits_nothing"] is True
    json.dumps(plan)  # JSON-serialisable

    old = entry(plan, "groq", "old-model")
    assert old["status"] in ("deprecated", "retiring")
    assert old["deprecation_date"] == "2027-02-01"
    assert old["days_until"] == 31
    assert "routing.prefer.code" in old["references"]
    ids = [r["id"] for r in old["replacements"]]
    # Context fit first (small-good is undersized despite top quality),
    # then quality within the fitting tier; paid/nous never suggested.
    assert ids == ["big-great", "gemini-3.5-flash-lite", "new-free", "big-ok",
                   "small-good"]
    assert "paid-shiny" not in ids
    assert old["replacements"][0]["context_fit"] == "fits"
    assert old["replacements"][-1]["context_fit"] == "undersized"

    ghost = entry(plan, "groq", "ghost-model")
    assert ghost["status"] == "unknown"
    assert ghost["configured"] is False
    # Healthy configured model is counted, not listed as needing migration.
    assert all(e["id"] != "big-great" for e in plan["entries"])
    assert plan["summary"]["ok"] >= 1
    text = render_plan(plan)
    assert "old-model" in text and "paid-shiny" not in text
    assert "plan only" in text.lower()


def test_freewatch_gone_is_deprecated_unavailable_is_unknown_not_gone():
    config = cfg({
        "openrouter": [model("a/gone:free", 1000), model("a/stays:free", 1000)],
        "nvidia": [model("nvidia/nemotron-3.5-lightning-30b-a3b", 1000)],
    })
    report = {"schema": "megacook.freewatch/1", "sources": {
        "openrouter": {"ok": True, "verification": "price_zero",
                       "gone": ["a/gone:free"], "new": ["a/fresh:free"],
                       "skipped": {"a/paid:free": "pricing is not zero"}},
        "nvidia": {"ok": False, "error": "nvidia: catalogue fetch failed"},
        "gemini": {"ok": True, "verification": "unverified",
                   "gone": [], "new": ["gemini-unverified"], "skipped": {}},
    }}
    plan = plan_migration(config, freewatch_report=report, now=NOW)
    gone = entry(plan, "openrouter", "a/gone:free")
    assert gone["status"] == "deprecated"
    assert "gone_from_catalogue" in gone["reasons"]
    repl = [(r["provider"], r["id"]) for r in gone["replacements"]]
    assert ("openrouter", "a/fresh:free") in repl
    assert ("openrouter", "a/paid:free") not in repl
    # Gemini freewatch ids are unverified: never suggested as free.
    assert all(r["id"] != "gemini-unverified" for r in gone["replacements"])

    nv = entry(plan, "nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b")
    assert nv["status"] == "unknown"
    assert "catalogue_unavailable" in nv["reasons"]
    assert all(e["id"] != "a/stays:free" for e in plan["entries"])


def test_unknown_dates_duplicates_and_nan_never_crash_or_suggest_paid():
    config = cfg({"groq": [model("dup", 1000), model("dup", 2000),
                           model("nanq", 1000)]})
    catalogue = [
        {"provider": "groq", "id": "dup", "free": True, "deprecated": True,
         "deprecation_date": "soon-ish", "context_tokens": float("nan")},
        # Duplicate conflicting entry: paid evidence and a real date win.
        {"provider": "groq", "id": "dup", "free": False,
         "deprecation_date": "2026-12-01", "context_tokens": 500},
        {"provider": "groq", "id": "nanq", "free": True,
         "context_tokens": float("inf")},
        {"provider": "groq", "id": "candidate", "free": True,
         "context_tokens": "lots"},
        {"provider": "groq", "id": "bad id with spaces", "free": True},
        {"provider": "groq", "id": "tbd-model", "free": True,
         "status": "deprecated", "sunset_date": "TBD"},
        "not-a-dict",
        {"provider": "groq"},
    ]
    quality = {"groq/candidate": float("nan"), "groq/nanq": float("inf")}
    plan = plan_migration(config, catalogue=catalogue, quality=quality, now=NOW)
    dups = [e for e in plan["entries"] if e["id"] == "dup"]
    assert len(dups) == 1  # config duplicates de-duplicated
    assert dups[0]["status"] == "deprecated"
    assert dups[0]["deprecation_date"] == "2026-12-01"
    assert dups[0]["days_until"] == -31
    # The duplicate paid evidence also bars 'dup' as anyone's replacement.
    for e in plan["entries"]:
        assert all(r["id"] != "dup" for r in e["replacements"])
        for r in e["replacements"]:
            assert math.isfinite(r["quality"])
    cand = [r for e in plan["entries"] for r in e["replacements"]
            if r["id"] == "candidate"]
    assert cand and cand[0]["quality_measured"] is False
    assert cand[0]["context_tokens"] is None
    json.dumps(plan, allow_nan=False)


def test_no_signal_is_unknown_and_successor_boost_only_if_free():
    config = cfg({"groq": [model("lonely", 1000), model("helper", 1000)]})
    plan = plan_migration(config, now=NOW)
    lonely = entry(plan, "groq", "lonely")
    assert lonely["status"] == "unknown"
    assert "no_catalogue_signal" in lonely["reasons"]
    assert lonely["action"] == "verify_first"
    assert [r["id"] for r in lonely["replacements"]] == ["helper"]

    catalogue = [
        {"provider": "groq", "id": "lonely", "deprecated": True,
         "replacement": {"provider": "groq", "id": "helper"}},
        {"provider": "groq", "id": "helper", "free": True, "context_tokens": 1000},
        {"provider": "groq", "id": "better", "free": True, "context_tokens": 1000},
    ]
    plan2 = plan_migration(
        config, catalogue=catalogue,
        quality={"groq/helper": 0.1, "groq/better": 0.99}, now=NOW)
    repl = entry(plan2, "groq", "lonely")["replacements"]
    assert repl[0]["id"] == "helper" and repl[0]["successor"] is True


def test_quality_store_composition_and_insufficient_is_neutral(tmp_path):
    store = QualityStore(tmp_path / "q.json", clock=lambda: NOW.timestamp())
    for _ in range(4):
        store.record("groq/measured", "code", 1.0)
    store.record("groq/thin", "code", 1.0)
    config = cfg({"groq": [model("old", 10), model("measured", 10),
                           model("thin", 10)]})
    catalogue = [{"provider": "groq", "id": "old", "deprecated": True,
                  "free": True, "context_tokens": 10},
                 {"provider": "groq", "id": "measured", "free": True,
                  "context_tokens": 10},
                 {"provider": "groq", "id": "thin", "free": True,
                  "context_tokens": 10}]
    plan = plan_migration(config, catalogue=catalogue, quality_store=store,
                          category="coding", now=NOW)
    repl = entry(plan, "groq", "old")["replacements"]
    assert [r["id"] for r in repl] == ["measured", "thin"]
    assert repl[0]["quality_measured"] is True
    assert repl[1]["quality_measured"] is False
    assert repl[1]["quality"] == 0.5


def test_missing_from_catalogue_and_not_allowlisted_are_unknown():
    config = cfg({
        "nvidia": [model("nvidia/not-allowlisted", 10)],
        "groq": [model("vanished", 10), model("present", 10)],
    })
    catalogue = {"groq": [{"id": "present", "free": True, "context_tokens": 10}]}
    plan = plan_migration(config, catalogue=catalogue, now=NOW)
    assert entry(plan, "groq", "vanished")["status"] == "unknown"
    assert "missing_from_catalogue" in entry(plan, "groq", "vanished")["reasons"]
    nv = entry(plan, "nvidia", "nvidia/not-allowlisted")
    assert nv["status"] == "unknown"
    assert all(r["id"] != "nvidia/not-allowlisted"
               for e in plan["entries"] for r in e["replacements"])


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        plan_migration({}, now=float("nan"))
    with pytest.raises(ValueError):
        plan_migration({}, now=NOW, horizon_days=-1)
    with pytest.raises(ValueError):
        plan_migration({}, now=NOW, limit=0)
    with pytest.raises(ValueError):
        plan_migration({}, now=NOW, category="!!!")
    with pytest.raises(ValueError):
        plan_migration("nope", now=NOW)


def test_empty_config_is_empty_plan():
    plan = plan_migration({}, now=NOW)
    assert plan["entries"] == []
    assert plan["summary"]["in_use"] == 0
    assert "no deprecated" in render_plan(plan).lower()


def test_zen_freewatch_and_paid_prefer_reference():
    config = cfg({}, prefer={"long_context": ["nous/upstage/solar-mini-4-5:free"]})
    config["opencode_workers"] = {"models": ["opencode/dead-free"]}
    report = {"sources": {"zen": {"ok": True, "verification": "price_zero",
                                  "gone": ["dead-free"],
                                  "new": ["fresh-free"], "skipped": {}}}}
    plan = plan_migration(config, freewatch_report=report, now=NOW)
    dead = entry(plan, "opencode", "dead-free")
    assert dead["status"] == "deprecated"
    assert [r["model"] for r in dead["replacements"]] == ["opencode/fresh-free"]
    nous = entry(plan, "nous", "upstage/solar-mini-4-5:free")
    assert nous["status"] == "unknown"
    assert "paid_provider_not_free" in nous["reasons"]
    assert all(not r["model"].startswith("nous/")
               for e in plan["entries"] for r in e["replacements"])
