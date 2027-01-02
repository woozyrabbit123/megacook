"""Offline model-fleet inventory: composition, RAM fit, quality, fail-closed."""
import math

import pytest

from megacook.config import validate
from megacook.model_fleet import fleet_inventory, format_inventory, parse_size_mb
from megacook.quality import QualityStore


def base_cfg():
    return {
        "ranking": {"quality_min_samples": 3, "quality_half_life_seconds": 604800.0},
        "extra_providers": {"local": "http://127.0.0.1:11434/v1",
                            "local-2": "http://127.0.0.1:8080/v1"},
        "local_models": {"enabled": True, "endpoints": [
            {"url": "http://127.0.0.1:11434/v1", "models": ["llama3.1:8b", "qwen:32b"],
             "provider": "local"},
            {"url": "http://127.0.0.1:8080/v1", "models": ["tiny:1b"], "provider": "local-2"},
        ]},
        "providers": {
            "groq": {"enabled": True, "base_url": "https://api.groq.com/openai/v1",
                     "api_key_env": "GROQ_API_KEY",
                     "models": [{"id": "openai/gpt-oss-20b", "free": True, "rpm": 10, "daily": 100}]},
            "local": {"enabled": True, "anonymous": True, "local_models": True,
                      "base_url": "http://127.0.0.1:11434/v1",
                      "models": [{"id": "llama3.1:8b", "free": True},
                                 {"id": "qwen:32b", "free": True}]},
            "local-2": {"enabled": True, "anonymous": True, "local_models": True,
                        "base_url": "http://127.0.0.1:8080/v1",
                        "models": [{"id": "tiny:1b", "free": True}]},
        },
    }


SIZES = {"llama3.1:8b": 5000, "local/qwen:32b": "20 GiB", "tiny:1b": 800}


def by_model(report):
    return {e["model"]: e for e in report["models"]}


def seeded_store(tmp_path, clock):
    store = QualityStore(tmp_path / "quality.json", clock=clock)
    for score in (0.9, 0.9, 1.0, 0.9):
        store.record("local/llama3.1:8b", "code", score)
    for score in (0.5, 0.6, 0.4, 0.5):
        store.record("groq/openai/gpt-oss-20b", "code", score)
    store.record("local-2/tiny:1b", "code", 1.0)  # measured but thin
    return store


def test_inventory_composes_local_remote_quality_and_ram(tmp_path, clock):
    report = fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb=SIZES,
                             quality_store=seeded_store(tmp_path, clock), category="coding",
                             env_names_present=["GROQ_API_KEY"])
    rows = by_model(report)
    assert report["category"] == "code"  # alias normalised via quality.py
    assert report["ram_budget_mb"] == 8192
    assert rows["local/llama3.1:8b"]["locality"] == "local"
    assert rows["local/llama3.1:8b"]["fits_ram"] is True
    assert rows["local/llama3.1:8b"]["quality_rank"] == 1
    assert rows["groq/openai/gpt-oss-20b"]["locality"] == "remote"
    assert rows["groq/openai/gpt-oss-20b"]["fits_ram"] is None  # no local RAM
    assert rows["groq/openai/gpt-oss-20b"]["env_vars"] == ["GROQ_API_KEY"]
    assert rows["groq/openai/gpt-oss-20b"]["key_present"] is True
    assert rows["local/llama3.1:8b"]["env_vars"] == []
    assert rows["local/llama3.1:8b"]["key_present"] is None  # anonymous
    # Oversized + thin-evidence flagging.
    assert rows["local/qwen:32b"]["oversized"] is True
    assert rows["local/qwen:32b"]["fits_ram"] is False
    assert "oversized" in rows["local/qwen:32b"]["flags"]
    assert "unmeasured" in rows["local/qwen:32b"]["flags"]
    assert rows["local/qwen:32b"]["quality"] is None
    assert rows["local/qwen:32b"]["quality_rank"] is None
    assert "thin_quality" in rows["local-2/tiny:1b"]["flags"]
    assert rows["local-2/tiny:1b"]["measured"] is True
    # Working set: measured-first greedy within budget, oversized excluded.
    ws = report["suggested_working_set"]
    assert ws["models"] == ["local/llama3.1:8b", "local-2/tiny:1b"]
    assert ws["total_mb"] == 5800 and ws["total_mb"] <= ws["budget_mb"]
    assert ws["headroom_mb"] == 8192 - 5800
    assert report["counts"]["local"] == 3 and report["counts"]["remote"] == 1
    assert report["counts"]["oversized"] == 1 and report["counts"]["unmeasured"] == 1


def test_no_quality_store_means_all_unmeasured_not_invented():
    report = fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb=SIZES)
    assert all(e["quality"] is None and e["quality_rank"] is None
               and "unmeasured" in e["flags"] for e in report["models"])
    # Still suggests a fitting set (smaller first when nothing is measured? no:
    # deterministic provider/id order), never exceeding budget.
    ws = report["suggested_working_set"]
    assert ws["total_mb"] <= 8192 and "local/qwen:32b" not in ws["models"]


def test_unknown_size_flagged_and_never_suggested():
    report = fleet_inventory(base_cfg(), ram_budget_mb=10 ** 6,
                             local_sizes_mb={"tiny:1b": 800})
    rows = by_model(report)
    assert rows["local/llama3.1:8b"]["size_mb"] is None
    assert rows["local/llama3.1:8b"]["fits_ram"] is None
    assert "unknown_size" in rows["local/llama3.1:8b"]["flags"]
    assert report["suggested_working_set"]["models"] == ["local-2/tiny:1b"]
    assert report["counts"]["unknown_size"] == 2


def test_paid_and_nonfree_and_cloud_excluded():
    cfg = base_cfg()
    cfg["providers"]["nous"] = {"enabled": True, "api_key_env": "NOUS_API_KEY",
                                "models": [{"id": "x/y:free", "free": True}]}
    cfg["providers"]["groq"]["models"].append({"id": "paid/model", "free": False})
    cfg["providers"]["groq"]["models"].append({"id": "not-allowlisted", "free": True})
    cfg["providers"]["local"]["models"].append({"id": "big:cloud", "free": True})
    report = fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=SIZES)
    models = {e["model"] for e in report["models"]}
    assert not any(m.startswith("nous/") for m in models)
    assert "groq/paid/model" not in models
    assert "local/big:cloud" not in models
    excluded = {e["model"] for e in report["excluded"]}
    assert {"nous/x/y:free", "groq/paid/model", "local/big:cloud"} <= excluded
    assert report["counts"]["excluded"] == len(report["excluded"]) >= 3


def test_disabled_excluded_from_working_set_and_rank(tmp_path, clock):
    cfg = base_cfg()
    cfg["providers"]["local"]["models"][0]["enabled"] = False
    report = fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=SIZES,
                             quality_store=seeded_store(tmp_path, clock))
    rows = by_model(report)
    assert rows["local/llama3.1:8b"]["enabled"] is False
    assert "disabled" in rows["local/llama3.1:8b"]["flags"]
    assert rows["local/llama3.1:8b"]["quality_rank"] is None
    assert "local/llama3.1:8b" not in report["suggested_working_set"]["models"]


def test_budget_derived_from_resources_facts():
    facts = {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux", "init": "systemd",
        "container": False, "wsl": False,
        "cpu": {"logical": 8, "physical": 4, "model": None},
        "memory": {"total_mb": 16384, "available_mb": 8192, "swap_total_mb": 0,
                   "cgroup_limit_mb": None, "effective_total_mb": 16384},
        "gpu": {"vendor": "nvidia", "name": "x", "count": 1, "vram_mb": 8192,
                "vram_source": "dedicated"},
        "keys": {"present": ["GROQ_API_KEY"], "ready_providers": ["groq"],
                 "waiting_providers": []},
    }
    report = fleet_inventory(base_cfg(), facts=facts, local_sizes_mb=SIZES)
    # resources.plan: reserve 2048 on 16 GiB -> budget 14336.
    assert report["ram_budget_mb"] == 16384 - 2048
    assert report["machine"]["reserve_mb"] == 2048
    assert report["machine"]["local_model"]["tier"] == "medium"
    assert by_model(report)["groq/openai/gpt-oss-20b"]["key_present"] is True


def test_missing_budget_and_facts_fails_closed():
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), local_sizes_mb=SIZES)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1, True, "8192", None.__class__])
def test_malformed_budget_fails_closed(bad):
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=bad, local_sizes_mb=SIZES)


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0, -5, True, "8", "8 XB", "nan GB",
                                 "inf GiB", "", None, [8], {"mb": 8}, "1e999 GiB"])
def test_malformed_sizes_fail_closed(bad):
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192,
                         local_sizes_mb={"llama3.1:8b": bad})


def test_size_for_unknown_or_remote_model_fails_closed():
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb={"nope:1b": 100})
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192,
                         local_sizes_mb={"groq/openai/gpt-oss-20b": 100})


@pytest.mark.parametrize("raw,expected", [(5000, 5000), (1.5, 1.5), ("5000 MiB", 5000),
                                          ("8 GiB", 8192), ("8 GB", 8000), ("512 MB", 512),
                                          ("1024 KiB", 1)])
def test_parse_size_mb(raw, expected):
    assert parse_size_mb(raw) == expected


def test_malformed_cfg_fails_closed():
    for bad in (None, [], {"providers": []}, {"providers": {"groq": []}},
                {"providers": {"groq": {"models": "x"}}},
                {"providers": {"groq": {"models": [[]]}}},
                {"providers": {"groq": {"models": [{"free": True}]}}}):
        with pytest.raises(ValueError):
            fleet_inventory(bad, ram_budget_mb=8192)
    cfg = base_cfg()
    cfg["providers"]["groq"]["models"].append(
        {"id": "openai/gpt-oss-20b", "free": True})  # duplicate
    with pytest.raises(ValueError):
        fleet_inventory(cfg, ram_budget_mb=8192)


def test_env_names_only_never_values():
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb=SIZES,
                        env_names_present={"GROQ_API_KEY": "secret-value"})
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb=SIZES,
                        env_names_present=["not a name!"])
    cfg = base_cfg()
    cfg["providers"]["groq"]["api_key_env"] = "bad-name"
    with pytest.raises(ValueError):
        fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=SIZES)


def test_malformed_quality_summary_fails_closed():
    class BadStore:
        def summary(self, model, category, **kw):
            return {"quality": math.nan, "samples": 5, "effective_samples": 5.0,
                    "sufficient": True, "catastrophic": 0, "last_at": None,
                    "category": category, "model": model}
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb=SIZES,
                        quality_store=BadStore())


def test_invalid_category_fails_closed():
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192, category="!!!bad")


def test_greedy_skips_oversized_for_smaller_fitting():
    cfg = base_cfg()
    # Budget fits llama+tiny but not qwen; also a budget fitting only tiny.
    report = fleet_inventory(cfg, ram_budget_mb=900, local_sizes_mb=SIZES)
    assert report["suggested_working_set"]["models"] == ["local-2/tiny:1b"]
    assert report["suggested_working_set"]["total_mb"] == 800


def test_format_inventory_is_text_and_secret_free(tmp_path, clock):
    report = fleet_inventory(base_cfg(), ram_budget_mb=8192, local_sizes_mb=SIZES,
                             quality_store=seeded_store(tmp_path, clock),
                             env_names_present=["GROQ_API_KEY"])
    text = format_inventory(report)
    assert "local/llama3.1:8b" in text and "GROQ_API_KEY" in text
    assert "oversized" in text and "working set" in text.lower()
    assert "secret" not in text


def test_composes_with_validated_template_config(cfg):
    cfg["local_models"] = {"enabled": True, "endpoints": ["http://127.0.0.1:11434/v1"],
                           "models": ["llama3.1:8b"]}
    vcfg = validate(cfg)
    report = fleet_inventory(vcfg, ram_budget_mb=8192,
                             local_sizes_mb={"llama3.1:8b": 5000})
    rows = by_model(report)
    assert rows["local/llama3.1:8b"]["locality"] == "local"
    assert rows["local/llama3.1:8b"]["fits_ram"] is True
    assert any(e["locality"] == "remote" for e in report["models"])
    assert not any(e["provider"] == "nous" for e in report["models"])
    assert report["suggested_working_set"]["models"] == ["local/llama3.1:8b"]


def test_deterministic_and_input_not_mutated():
    import copy
    cfg = base_cfg()
    snapshot = copy.deepcopy(cfg)
    a = fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=dict(SIZES))
    b = fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=dict(SIZES))
    assert a == b and cfg == snapshot


def test_local_flag_on_remote_provider_does_not_reclassify_it():
    cfg = base_cfg()
    cfg["providers"]["groq"]["local_models"] = True  # spoof attempt
    report = fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=SIZES)
    assert by_model(report)["groq/openai/gpt-oss-20b"]["locality"] == "remote"


def test_huge_int_figures_fail_closed_not_overflow():
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=10 ** 400, local_sizes_mb=SIZES)
    with pytest.raises(ValueError):
        fleet_inventory(base_cfg(), ram_budget_mb=8192,
                        local_sizes_mb={"llama3.1:8b": 10 ** 400})
    cfg = base_cfg()
    cfg["ranking"]["quality_min_samples"] = 10 ** 400
    with pytest.raises(ValueError):
        fleet_inventory(cfg, ram_budget_mb=8192, local_sizes_mb=SIZES)
