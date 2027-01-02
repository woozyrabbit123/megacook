"""Chocolate: offline GPU fragmentation planner (advisory only)."""
import json
import math

import pytest

from megacook.gpu_fragmentation_flow import (
    main, normalise_loaded, plan_fragmentation, plan_from_resources)

LOADED = [
    {"name": "warm", "size_mb": 4000, "last_used": 300},
    {"name": "cold", "size_mb": 4000, "last_used": 100},
    {"name": "pinned", "size_mb": 4000, "last_used": 50, "pinned": True},
    {"name": "busy", "size_mb": 4000, "last_used": 10, "in_use": True},
]


def test_fits_now_empty_gpu():
    plan = plan_fragmentation(24000, 24000, [], 8000)
    assert plan["verdict"] == "fits_now" and plan["fits_now"]
    assert plan["fragmentation"]["largest_contiguous_estimate_mb"] == 24000
    assert plan["headroom_after_mb"] == 16000
    assert plan["eviction_order"] == [] and plan["advisory_only"]


def test_eviction_is_lru_unpinned_only_and_minimal():
    # free 8000, want 11000: evicting cold (4000) suffices; warm stays,
    # pinned/busy are never evicted despite being colder.
    plan = plan_fragmentation(24000, 8000, LOADED, 11000)
    assert plan["verdict"] == "fits_after_eviction"
    assert [e["name"] for e in plan["eviction_order"]] == ["cold"]
    assert [e["name"] for e in plan["evictable_order"]] == ["cold", "warm"]
    assert {e["name"] for e in plan["protected"]} == {"pinned", "busy"}
    assert plan["headroom_after_mb"] == 1000


def test_reload_order_reverse_of_eviction_with_headroom_check():
    plan = plan_fragmentation(24000, 4000, LOADED, 11000)
    assert [e["name"] for e in plan["eviction_order"]] == ["cold", "warm"]
    assert [e["name"] for e in plan["reload_order"]] == ["warm", "cold"]
    # headroom after = 4000+8000-11000 = 1000: neither 4000 model fits back.
    assert [e["fits_in_headroom"] for e in plan["reload_order"]] == [False, False]


def test_all_pinned_cannot_fit():
    loaded = [{"name": "a", "size_mb": 20000, "last_used": 1, "pinned": True}]
    plan = plan_fragmentation(24000, 4000, loaded, 8000)
    assert plan["verdict"] == "cannot_fit"
    assert plan["eviction_order"] == [] and plan["shortfall_mb"] == 4000


def test_oversized_want_never_fits():
    plan = plan_fragmentation(24000, 24000, [], 99999)
    assert plan["verdict"] == "oversized_never_fits"
    assert not plan["fits_after_eviction"]


def test_unknown_sizes_excluded_and_flagged():
    loaded = [
        {"name": "mystery", "size_mb": None, "last_used": 1},
        {"name": "nan-size", "size_mb": float("nan"), "last_used": 2},
        {"name": "known", "size_mb": 4000, "last_used": 3},
    ]
    plan = plan_fragmentation(24000, 4000, loaded, 12000)
    assert {e["name"] for e in plan["unknown_size"]} == {"mystery", "nan-size"}
    assert plan["used_known_mb"] == 4000
    assert plan["verdict"] == "cannot_fit_on_known_sizes_unknown_may_help"
    assert any("unknown size" in w for w in plan["warnings"])
    json.dumps(plan)  # result must stay JSON-serialisable (no NaN leaks)


def test_fragmentation_uncertain_when_total_free_suffices():
    # 4 known allocations, 8000 free: conservative contiguous bound 1600.
    plan = plan_fragmentation(24000, 8000, LOADED, 6000)
    assert plan["verdict"] == "fits_total_free_fragmentation_uncertain"
    assert plan["fits_total_free"] and not plan["fits_now"]
    frag = plan["fragmentation"]
    assert frag["largest_contiguous_min_mb"] == 1600
    assert frag["largest_contiguous_max_mb"] == 8000
    assert frag["verdict"] == "high"


def test_free_blocks_make_estimate_exact():
    plan = plan_fragmentation(24000, 8000, LOADED, 6000,
                              free_blocks_mb=[1000, 6500, 500])
    assert plan["fragmentation"]["largest_contiguous_estimate_mb"] == 6500
    assert plan["verdict"] == "fits_now"


def test_reserve_counts_against_fit():
    plan = plan_fragmentation(24000, 8000, [], 7500, reserve_mb=1000)
    assert not plan["fits_now"] and plan["verdict"] == "cannot_fit"


@pytest.mark.parametrize("kwargs", [
    dict(total_mb=float("nan"), free_mb=0, loaded=[], wanted_mb=1),
    dict(total_mb=24000, free_mb=float("inf"), loaded=[], wanted_mb=1),
    dict(total_mb=24000, free_mb=0, loaded=[], wanted_mb=float("nan")),
    dict(total_mb=True, free_mb=0, loaded=[], wanted_mb=1),
    dict(total_mb=24000, free_mb=99999, loaded=[], wanted_mb=1),
    dict(total_mb=24000, free_mb=-1, loaded=[], wanted_mb=1),
    dict(total_mb=0, free_mb=0, loaded=[], wanted_mb=1),
    dict(total_mb=24000, free_mb=0, loaded="nope", wanted_mb=1),
    dict(total_mb=24000, free_mb=0, loaded=[42], wanted_mb=1),
])
def test_hostile_top_level_figures_fail_closed(kwargs):
    with pytest.raises(ValueError):
        plan_fragmentation(**kwargs)


def test_ambiguous_protection_flag_fails_closed():
    loaded = [{"name": "maybe-busy", "size_mb": 20000, "last_used": 1,
               "in_use": "yes"}]
    plan = plan_fragmentation(24000, 4000, loaded, 8000)
    assert plan["verdict"] == "cannot_fit"
    assert "invalid_in_use_flag" in plan["protected"][0]["flags"]


def test_unknown_recency_evicts_after_known_cold():
    loaded = [
        {"name": "no-clock", "size_mb": 4000},
        {"name": "cold", "size_mb": 4000, "last_used": 5},
        {"name": "nan-clock", "size_mb": 4000, "last_used": math.nan},
    ]
    plan = plan_fragmentation(24000, 4000, loaded, 15000)
    assert [e["name"] for e in plan["evictable_order"]] == [
        "cold", "no-clock", "nan-clock"]


def test_seconds_ago_recency_and_alias_keys():
    loaded = [
        {"id": "recent", "vram_mb": 4000, "last_used_seconds_ago": 10},
        {"id": "stale", "vram_mb": 4000, "last_used_seconds_ago": 9999},
    ]
    plan = plan_fragmentation(24000, 4000, loaded, 7000)
    assert [e["name"] for e in plan["eviction_order"]] == ["stale"]


def test_inconsistent_figures_warn_not_crash():
    loaded = [{"name": "big", "size_mb": 30000, "last_used": 1}]
    plan = plan_fragmentation(24000, 20000, loaded, 1000)
    assert any("inconsistent" in w for w in plan["warnings"])


def test_plan_from_resources_shape():
    gpu = {"vendor": "nvidia", "name": "X", "count": 1,
           "vram_mb": 24000, "vram_source": "dedicated"}
    assert plan_from_resources(gpu, 24000, [], 1000)["verdict"] == "fits_now"
    with pytest.raises(ValueError):
        plan_from_resources({"vram_mb": None}, 0, [], 1000)


def test_normalise_caps_and_duplicates():
    entries = normalise_loaded([{"name": "a"}, {"name": "a"}])
    assert "duplicate_name" in entries[1]["flags"]
    with pytest.raises(ValueError):
        normalise_loaded([{"name": "x"}] * 10001)


def test_cli_json_and_exit_codes(capsys):
    rc = main(["--total-mb", "24000", "--free-mb", "8000",
               "--wanted-mb", "11000", "--wanted-name", "qwen",
               "--loaded-json", json.dumps(LOADED), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["verdict"] == "fits_after_eviction"
    rc = main(["--total-mb", "24000", "--free-mb", "1000",
               "--wanted-mb", "99999"])
    assert rc == 3 and "oversized_never_fits" in capsys.readouterr().out
    rc = main(["--total-mb", "24000", "--free-mb", "1000",
               "--wanted-mb", "10", "--loaded-json", "{bad"])
    assert rc == 2
