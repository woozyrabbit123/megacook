import pytest

from megacook.local_stack import model_params_b, plan_local_stack

SECTION = {"enabled": True, "max_concurrency": 4,
           "endpoints": [{"url": "http://127.0.0.1:11434/v1",
                          "models": ["llama3.1:8b", "qwen2.5:32b",
                                     "tiny:1b"]}]}


def test_params_parsed_from_model_ids():
    assert model_params_b("llama3.1:8b") == 8.0
    assert model_params_b("phi3:3.8b") == 3.8
    assert model_params_b("mystery-model") is None


def test_stack_plan_fits_models_to_vram():
    out = plan_local_stack(SECTION, gpu={"vram_mb": 8000}, ram_mb=16384)
    assert out["verdict"] == "degraded"  # 32b model does not fit
    fits = {m["id"]: m["fits"] for m in out["models"]}
    assert fits == {"llama3.1:8b": True, "qwen2.5:32b": False,
                    "tiny:1b": True}
    assert out["workers"] == 2  # bounded by fitting models, under cap 4


def test_no_gpu_blocks_and_cloud_refused():
    out = plan_local_stack(SECTION, gpu={}, ram_mb=16384)
    assert out["verdict"] == "blocked" and out["workers"] == 0
    bad = {"enabled": True, "endpoints": [
        {"url": "http://127.0.0.1:11434/v1", "models": ["big:cloud"]}]}
    with pytest.raises(ValueError):
        plan_local_stack(bad, gpu={"vram_mb": 24000}, ram_mb=32768)


def test_nan_vram_rejected():
    with pytest.raises(ValueError):
        plan_local_stack(SECTION, gpu={"vram_mb": float("nan")},
                         ram_mb=16384)
