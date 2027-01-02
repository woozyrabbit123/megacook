"""Offline model-catalogue merge (megacook.model_catalog).

Payloads are injected/saved shapes only; nothing here touches the network.
"""
import json
import math

import pytest

from megacook import freewatch, model_catalog
from megacook.model_catalog import CatalogError, current_from_config, merge_catalog
from megacook.quality import QualityStore


def or_entry(mid, prompt="0", completion="0", **extra):
    return {"id": mid, "pricing": {"prompt": prompt, "completion": completion},
            **extra}


def zen_entry(mid, inp=0, out=0, kind="chat"):
    return {"id": mid, "type": kind,
            "cost": {"text": {"input": {"price": inp},
                              "output": {"price": out}}}}


def payloads():
    return {
        "openrouter": {"data": [or_entry("a/one:free"), or_entry("a/two:free")]},
        "nvidia": {"data": [{"id": "nvidia/model-x"}]},
        "gemini": {"models": [
            {"name": "models/gemini-flash",
             "supportedGenerationMethods": ["generateContent"]}]},
        "zen": {"data": [zen_entry("zen-free")]},
    }


def models(result):
    return [e["model"] for e in result["models"]]


# ------------------------------------------------------------------- merging

def test_merges_all_sources_with_verification_labels():
    result = merge_catalog(payloads())
    assert models(result) == [
        "openrouter/a/one:free", "openrouter/a/two:free",
        "nvidia/nvidia/model-x", "gemini/gemini-flash", "zen/zen-free"]
    by_model = {e["model"]: e for e in result["models"]}
    assert by_model["openrouter/a/one:free"]["proven_zero"] is True
    assert by_model["zen/zen-free"]["verification"] == "price_zero"
    # No pricing in these catalogues: never presented as price-proven.
    assert by_model["nvidia/nvidia/model-x"]["verification"] == "provider_policy"
    assert by_model["gemini/gemini-flash"]["verification"] == "unverified"
    assert by_model["gemini/gemini-flash"]["proven_zero"] is False
    assert result["counts"]["sources_ok"] == 4
    json.dumps(result)  # plain JSON-serialisable dict


def test_dedupes_within_and_across_repeated_sources():
    dup = {"data": [or_entry("a/one:free"), or_entry("a/one:free"),
                    or_entry("a/two:free")]}
    result = merge_catalog([("openrouter", dup), ("openrouter", dup)])
    assert models(result) == ["openrouter/a/one:free", "openrouter/a/two:free"]
    assert result["models"][0]["sources"] == ["openrouter"]
    assert result["sources"]["openrouter"]["catalogue"] == 2


def test_no_fetching_even_if_freewatch_fetch_would_explode(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network fetch attempted")
    monkeypatch.setattr(freewatch, "fetch_source", boom)
    assert len(merge_catalog(payloads())["models"]) == 5


# ------------------------------------------------------------- £0 / paid wins

@pytest.mark.parametrize("price", [
    "0.001", "1", "-0.5", "nan", "inf", "", "free", True, None,
    float("nan"), float("inf"), 10 ** 400, [0], {"amount": 0},
])
def test_paid_or_malformed_price_strings_never_admitted(price):
    payload = {"data": [or_entry("a/paid:free", prompt=price),
                        or_entry("a/ok:free")]}
    result = merge_catalog({"openrouter": payload})
    assert models(result) == ["openrouter/a/ok:free"]


@pytest.mark.parametrize("price", ["0", "0.0", 0, 0.0, "-0"])
def test_zero_price_forms_admitted_for_openrouter(price):
    result = merge_catalog(
        {"openrouter": {"data": [or_entry("a/ok:free", prompt=price,
                                          completion=price)]}})
    assert models(result) == ["openrouter/a/ok:free"]


def test_zen_string_or_paid_price_dropped():
    payload = {"data": [zen_entry("paid", inp=0.2), zen_entry("str", inp="0"),
                        zen_entry("ok")]}
    assert models(merge_catalog({"zen": payload})) == ["zen/ok"]


def test_free_plus_paid_duplicate_dropped_in_any_order():
    free = or_entry("a/dup:free")
    paid = or_entry("a/dup:free", prompt="0.01")
    for entries in ([free, paid], [paid, free]):
        result = merge_catalog({"openrouter": {"data": entries + [
            or_entry("a/ok:free")]}})
        assert models(result) == ["openrouter/a/ok:free"]
        assert result["dropped_conflicts"] == ["openrouter/a/dup:free"]


def test_paid_duplicate_in_later_snapshot_drops_earlier_free():
    result = merge_catalog([
        ("zen", {"data": [zen_entry("dup"), zen_entry("ok")]}),
        ("zen", {"data": [zen_entry("dup", inp=1)]}),
    ])
    assert models(result) == ["zen/ok"]
    assert result["dropped_conflicts"] == ["zen/dup"]
    # The second snapshot alone yielded nothing, but the first stands.
    assert result["sources"]["zen"]["ok"] is True
    assert result["sources"]["zen"]["errors"]


def test_pricing_evidence_drops_even_where_extractor_ignores_it():
    # nvidia/gemini extractors carry no pricing; a priced duplicate is
    # still paid evidence and must win.
    result = merge_catalog({
        "nvidia": {"data": [{"id": "m1"},
                            {"id": "m1", "pricing": {"prompt": "0.5",
                                                     "completion": "0"}},
                            {"id": "m2", "cost": {"text": {
                                "input": {"price": "0"}}}}]},
        "gemini": {"models": [
            {"name": "models/g1", "supportedGenerationMethods": ["generateContent"],
             "pricing": {"prompt": 1, "completion": 0}},
            {"name": "models/g2", "supportedGenerationMethods": ["generateContent"]},
        ]},
    })
    assert models(result) == ["gemini/g2"]
    assert set(result["dropped_conflicts"]) == {"nvidia/m1", "nvidia/m2",
                                                "gemini/g1"}


def test_whitespace_and_control_ids_never_merged():
    result = merge_catalog({"nvidia": {"data": [
        {"id": "bad id"}, {"id": "bad\x00id"}, {"id": ""}, {"id": 7},
        {"id": "good"}]}})
    assert models(result) == ["nvidia/good"]


# ---------------------------------------------------------- malformed payloads

@pytest.mark.parametrize("bad", [
    None, [], "x", 42, {}, {"data": None}, {"data": "x"}, {"data": {}},
    {"data": [None, 7, "x", []]},
])
def test_malformed_payload_fails_only_that_source(bad):
    result = merge_catalog({"openrouter": bad, "zen": {"data": [zen_entry("ok")]}})
    assert models(result) == ["zen/ok"]
    assert result["sources"]["openrouter"]["ok"] is False


def test_gemini_non_list_methods_fails_closed():
    result = merge_catalog({"gemini": {"models": [
        {"name": "models/g1", "supportedGenerationMethods": "generateContent"}]}})
    assert result["models"] == []
    assert result["sources"]["gemini"]["ok"] is False


def test_unknown_source_refused_not_crashed():
    result = merge_catalog({"nous": {"data": [{"id": "x/y:free"}]},
                            "zen": {"data": [zen_entry("ok")]}})
    assert models(result) == ["zen/ok"]
    assert result["sources"]["nous"]["ok"] is False


def test_oversized_catalogue_refused(monkeypatch):
    monkeypatch.setattr(model_catalog, "MAX_ENTRIES_PER_SOURCE", 2)
    result = merge_catalog({"nvidia": {"data": [{"id": str(i)} for i in range(3)]}})
    assert result["models"] == []
    assert "exceeds" in result["sources"]["nvidia"]["error"]


def test_oversized_non_dict_catalogue_also_refused(monkeypatch):
    monkeypatch.setattr(model_catalog, "MAX_ENTRIES_PER_SOURCE", 2)
    result = merge_catalog({"nvidia": {"data": [None, None, None]}})
    assert result["sources"]["nvidia"]["ok"] is False


def test_bad_payload_pairs_raise_catalog_error():
    with pytest.raises(CatalogError):
        merge_catalog([("zen",)])
    assert merge_catalog(None)["models"] == []
    assert merge_catalog({})["counts"]["models"] == 0


# --------------------------------------------------------- added/removed diff

CFG = {"providers": {
    "openrouter": {"models": [{"id": "a/one:free", "free": True},
                              {"id": "a/gone:free", "free": True},
                              {"id": "a/off:free", "free": True,
                               "enabled": False}]},
    "nvidia": {"models": [{"id": "nvidia/model-x", "free": True}]},
    "gemini": {"models": [{"id": "gemini-old", "free": True}]},
}}


def test_added_removed_unchanged_vs_config():
    result = merge_catalog(payloads(), cfg=CFG)
    assert set(result["added"]) == {
        "openrouter/a/two:free", "gemini/gemini-flash", "zen/zen-free"}
    # a/off:free is configured (disabled still counts as current) and its
    # provider merged, so it is reported removed from the catalogue.
    assert result["removed"] == ["gemini/gemini-old", "openrouter/a/gone:free",
                                 "openrouter/a/off:free"]
    assert result["unchanged"] == ["nvidia/nvidia/model-x",
                                   "openrouter/a/one:free"]


def test_removed_suppressed_for_failed_empty_and_absent_sources():
    result = merge_catalog(
        {"openrouter": {"data": []},          # empty: refused
         "nvidia": {"data": "malformed"}},    # malformed
        cfg=CFG)                              # gemini/zen absent entirely
    assert result["removed"] == []
    assert result["added"] == []


def test_current_accepts_mapping_pairs_and_strings():
    for current in ({"zen": ["zen-free", "zen-gone"]},
                    [("zen", "zen-free"), ("zen", "zen-gone")],
                    ["zen/zen-free", "zen/zen-gone"],
                    {"zen": [{"id": "zen-free"}, {"id": "zen-gone"}]}):
        result = merge_catalog({"zen": {"data": [zen_entry("zen-free")]}},
                               current=current)
        assert result["unchanged"] == ["zen/zen-free"]
        assert result["removed"] == ["zen/zen-gone"]
        assert result["added"] == []


def test_current_from_config_ignores_malformed_fragments():
    assert current_from_config(None) == {}
    assert current_from_config({"providers": []}) == {}
    assert current_from_config({"providers": {
        "zen": {"models": [{"id": "ok"}, {"id": "bad id"}, "x", {}]},
        "bad provider": {"models": [{"id": "y"}]},
        "nvidia": "nope"}}) == {"zen": ["ok"]}


# ------------------------------------------------------------------- quality

def seeded_store(tmp_path):
    store = QualityStore(tmp_path / "quality.json", clock=lambda: 1_700_000_000.0)
    for _ in range(5):
        store.record("openrouter/a/two:free", "code", 1.0, source="eval")
        store.record("openrouter/a/one:free", "code", 0.0, source="eval")
    return store


def test_quality_ranking_promotes_measured_better_model(tmp_path):
    result = merge_catalog(payloads(), cfg=CFG,
                           quality_store=seeded_store(tmp_path),
                           category="coding", now=1_700_000_000.0)
    assert result["ranked_by_quality"] is True
    assert result["category"] == "code"  # alias normalised
    # Measured-best first; measured-worst below the neutral unmeasured.
    assert models(result)[0] == "openrouter/a/two:free"
    assert models(result)[-1] == "openrouter/a/one:free"
    top = result["models"][0]
    assert top["quality_sufficient"] is True and top["quality"] > 0.8
    # Unmeasured models keep neutral quality, still present, never admitted
    # or dropped by ranking.
    assert len(result["models"]) == 5
    assert result["added"][0] == "openrouter/a/two:free"


def test_thin_quality_evidence_keeps_merge_order(tmp_path):
    store = QualityStore(tmp_path / "q.json", clock=lambda: 1_700_000_000.0)
    store.record("openrouter/a/two:free", "code", 1.0, source="eval")
    result = merge_catalog(payloads(), quality_store=store, category="code",
                           now=1_700_000_000.0)
    assert models(result)[:2] == ["openrouter/a/one:free",
                                  "openrouter/a/two:free"]
    assert result["models"][1]["quality_sufficient"] is False


def test_broken_quality_store_degrades_to_unranked_with_warning():
    class Broken:
        def summary(self, *a, **k):
            raise RuntimeError("store corrupt")
    result = merge_catalog(payloads(), quality_store=Broken(), category="code")
    assert result["ranked_by_quality"] is False
    assert result["warnings"] and "quality ranking unavailable" in result["warnings"][0]
    assert len(result["models"]) == 5


def test_invalid_quality_category_is_caller_error(tmp_path):
    with pytest.raises(CatalogError):
        merge_catalog(payloads(), quality_store=seeded_store(tmp_path),
                      category="not a category!")
    # Without a store, category is irrelevant and not validated.
    assert merge_catalog(payloads(), category="whatever")["category"] is None


def test_ranking_never_admits_paid_model(tmp_path):
    store = seeded_store(tmp_path)
    for _ in range(5):
        store.record("openrouter/a/paid:free", "code", 1.0, source="eval")
    result = merge_catalog(
        {"openrouter": {"data": [or_entry("a/paid:free", prompt="9"),
                                 or_entry("a/one:free")]}},
        quality_store=store, category="code", now=1_700_000_000.0)
    assert models(result) == ["openrouter/a/one:free"]
    assert not math.isnan(result["models"][0]["quality"])
