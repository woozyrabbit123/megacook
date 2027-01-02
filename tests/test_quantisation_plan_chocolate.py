"""Offline quantisation planner: fit/headroom/order, hostile figures."""
import copy
import json
import math

import pytest

from megacook.quantisation_plan import (
    QUANT_LEVELS,
    estimate_size_mb,
    main,
    plan_from_facts,
    plan_quantisation,
    render_plan,
)


def test_quality_order_and_estimates_monotonic():
    names = [q["name"] for q in QUANT_LEVELS]
    assert names == ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
    sizes = [estimate_size_mb(8, n) for n in names]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] == pytest.approx(8e9 * 2 / 1048576, rel=0.01)


def test_vram_first_recommendation_with_headroom():
    # 8B: Q8 ~8.1GB, Q6 ~6.3GiB. 8GiB VRAM, 15% headroom + 512 overhead
    # leaves 6451 MiB usable -> Q6 fits VRAM, Q8/F16 only RAM.
    plan = plan_quantisation(
        [{"id": "llama3.1:8b", "params_b": 8}],
        ram_mb=32768, vram_mb=8192)
    (m,) = plan["models"]
    assert plan["excluded"] == []
    assert plan["usable_vram_mb"] == 6451
    assert m["recommended"]["quant"] == "Q6_K"
    assert m["recommended"]["placement"] == "vram"
    assert m["best_ram"]["quant"] == "F16"
    opts = m["options"]
    assert [o["quality_rank"] for o in opts] == sorted(
        o["quality_rank"] for o in opts)
    for o in opts:
        budget = 8192 if o["placement"] == "vram" else 32768
        assert o["size_mb"] + o["headroom_remaining_mb"] <= budget
        assert o["headroom_remaining_mb"] >= 0
    json.dumps(plan)  # JSON-serialisable
    assert plan["downloads"] is False and plan["installs"] is False


def test_exact_sizes_preferred_and_boundary_fit():
    plan = plan_quantisation(
        [{"id": "m:7b", "sizes_mb": {"q4_k_m": 4000, "Q8_0": 9000}}],
        ram_mb=4000, vram_mb=None, headroom_fraction=0, overhead_mb=0)
    (m,) = plan["models"]
    assert [o["quant"] for o in m["options"]] == ["Q4_K_M"]
    assert m["options"][0]["size_source"] == "exact"
    assert m["options"][0]["headroom_remaining_mb"] == 0
    # Unknown quant names in sizes_mb are not invented into options.
    plan2 = plan_quantisation(
        [{"id": "m:7b", "sizes_mb": {"Q9_X": 10}}], ram_mb=99999)
    assert plan2["models"] == []
    assert plan2["excluded"][0]["reason"] == "unknown_size"


def test_fp16_baseline_scaling():
    plan = plan_quantisation(
        [{"id": "m:7b", "fp16_size_mb": 16000}],
        ram_mb=5000, headroom_fraction=0, overhead_mb=0)
    quants = [o["quant"] for o in plan["models"][0]["options"]]
    assert "F16" not in quants and "Q4_K_M" in quants


def test_unknown_cloud_and_invalid_excluded_not_guessed():
    plan = plan_quantisation([
        {"id": "mystery:7b"},
        {"id": "big:cloud", "params_b": 8},
        {"id": "bad id", "params_b": 8},
        {"id": "nan:7b", "params_b": float("nan")},
        {"id": "zero:7b", "params_b": 0},
        {"id": "huge:7b", "params_b": 10 ** 100},
        {"id": "str:7b", "params_b": "8"},
        {"id": "bool:7b", "params_b": True},
        {"id": "ok:3b", "params_b": 3},
    ], ram_mb=16384, vram_mb=8192)
    assert [m["id"] for m in plan["models"]] == ["ok:3b"]
    reasons = {e["id"]: e["reason"] for e in plan["excluded"]}
    assert reasons["mystery:7b"] == "unknown_size"
    assert reasons["big:cloud"] == "cloud_model"
    assert reasons["bad id"] == "invalid_id"
    for mid in ("nan:7b", "zero:7b", "huge:7b", "str:7b", "bool:7b"):
        assert reasons[mid] == "invalid_size"


def test_nothing_fits_is_reported_not_recommended():
    plan = plan_quantisation(
        [{"id": "huge:70b", "params_b": 70}], ram_mb=8192, vram_mb=4096)
    (m,) = plan["models"]
    assert m["options"] == [] and m["recommended"] is None
    assert "no quantisation fits" in render_plan(plan)


@pytest.mark.parametrize("kw", [
    {"ram_mb": float("nan")}, {"ram_mb": float("inf")}, {"ram_mb": -1},
    {"ram_mb": True}, {"ram_mb": "16"}, {"ram_mb": 10 ** 100},
    {"ram_mb": 16384, "vram_mb": float("nan")},
    {"ram_mb": 16384, "vram_mb": -5},
    {"ram_mb": 16384, "headroom_fraction": float("nan")},
    {"ram_mb": 16384, "headroom_fraction": 1.0},
    {"ram_mb": 16384, "headroom_fraction": -0.1},
    {"ram_mb": 16384, "overhead_mb": float("inf")},
    {"ram_mb": 16384, "overhead_mb": -1},
])
def test_hostile_budgets_raise(kw):
    with pytest.raises(ValueError):
        plan_quantisation([{"id": "m:3b", "params_b": 3}], **kw)


def test_zero_budgets_fit_nothing_without_crashing():
    plan = plan_quantisation(
        [{"id": "m:3b", "params_b": 3}], ram_mb=0, vram_mb=0)
    assert plan["models"][0]["options"] == []
    assert plan["usable_vram_mb"] is None


def test_config_allowlist_filters_and_reports_providers():
    cfg = {"local_models": {
        "enabled": True, "endpoints": ["http://127.0.0.1:11434/v1"],
        "models": ["llama3.1:8b"]}}
    plan = plan_quantisation([
        {"id": "llama3.1:8b", "params_b": 8},
        {"id": "other:8b", "params_b": 8},
    ], ram_mb=32768, cfg=cfg)
    assert [m["id"] for m in plan["models"]] == ["llama3.1:8b"]
    assert plan["excluded"][0]["reason"] == "not_in_local_models_allowlist"
    assert plan["config_local_providers"] == ["local"]
    with pytest.raises(ValueError):  # cloud id in config fails closed
        plan_quantisation([], ram_mb=1024, cfg={"local_models": {
            "enabled": True, "endpoints": ["http://127.0.0.1:11434/v1"],
            "models": ["x:cloud"]}})


def test_plan_from_facts_uses_resources_gpu_derivation():
    facts = {
        "memory": {"effective_total_mb": 16384, "total_mb": 16384},
        "gpu": {"vendor": "nvidia", "name": "x", "count": 1,
                "vram_mb": 8192, "vram_source": "dedicated"},
    }
    plan = plan_from_facts([{"id": "m:3b", "params_b": 3}], facts)
    assert plan["ram_mb"] == 16384 and plan["vram_mb"] == 8192
    assert plan["models"][0]["recommended"]["placement"] == "vram"
    # Unified memory: VRAM derived as 65% of RAM by resources.local_model_plan.
    facts["gpu"] = {"vendor": "apple", "name": "Apple", "count": 1,
                    "vram_mb": None, "vram_source": "unified"}
    plan = plan_from_facts([{"id": "m:3b", "params_b": 3}], facts)
    assert plan["vram_mb"] == 16384 * 65 // 100
    with pytest.raises(ValueError):
        plan_from_facts([], {"memory": {"total_mb": float("nan")}, "gpu": {}})
    with pytest.raises(ValueError):
        plan_from_facts([], None)


def test_inputs_not_mutated_and_duplicates_rejected():
    models = [{"id": "m:3b", "params_b": 3, "sizes_mb": {"Q4_K_M": 2000}}]
    before = copy.deepcopy(models)
    plan_quantisation(models, ram_mb=16384)
    assert models == before
    with pytest.raises(ValueError):
        plan_quantisation(models * 2, ram_mb=16384)
    with pytest.raises(ValueError):
        plan_quantisation([{"id": f"m{i}:3b", "params_b": 3}
                           for i in range(300)], ram_mb=16384)
    with pytest.raises(ValueError):
        estimate_size_mb(float("nan"), "Q4_K_M")
    with pytest.raises(ValueError):
        estimate_size_mb(3, "Q9_X")


def test_more_hostile_edges():
    # Exact sizes supplied worst-first still come back quality-first.
    plan = plan_quantisation(
        [{"id": "m:7b", "sizes_mb": {"Q2_K": 100, "F16": 200, "Q4_K_M": 150}}],
        ram_mb=1000, headroom_fraction=0, overhead_mb=0)
    assert [o["quant"] for o in plan["models"][0]["options"]] == [
        "F16", "Q4_K_M", "Q2_K"]
    # Overhead swallowing the whole budget fits nothing, no crash.
    plan = plan_quantisation([{"id": "m:3b", "params_b": 3}],
                             ram_mb=1024, overhead_mb=99999)
    assert plan["usable_ram_mb"] == 0
    assert plan["models"][0]["recommended"] is None
    # Lying GPU probe figures fail closed via resources derivation.
    with pytest.raises(ValueError):
        plan_quantisation([{"id": "m:3b", "params_b": 3}], ram_mb=16384,
                          gpu={"vram_mb": float("nan"),
                               "vram_source": "dedicated"})
    with pytest.raises(ValueError):
        plan_quantisation([{"id": "m:3b", "params_b": 3}], ram_mb=16384,
                          gpu={"vram_mb": 10 ** 100,
                               "vram_source": "dedicated"})
    # Corrupt exact size excludes the model rather than guessing around it.
    plan = plan_quantisation(
        [{"id": "m:7b", "sizes_mb": {"Q4_K_M": float("inf"), "Q2_K": 100}}],
        ram_mb=99999)
    assert plan["excluded"][0]["reason"] == "invalid_size"


def test_cli_offline(capsys):
    assert main(["--ram-mb", "16384", "--vram-mb", "8192",
                 "--model", "llama3.1:8b=8", "--model", "mystery:7b"]) == 0
    out = capsys.readouterr().out
    assert "llama3.1:8b" in out and "excluded mystery:7b" in out
    assert "downloads/installs nothing" in out
    assert main(["--ram-mb", "nan", "--model", "m:3b=3"]) == 2
    assert math.isfinite(estimate_size_mb(1, "Q2_K"))
