"""Cold-start plan: offline bring-the-rig-up sequence, executes nothing."""
import copy
import json
import tomllib

import pytest

from megacook.cold_start import cold_start_plan, cold_start_plan_from_file, format_plan
from megacook.config import DEFAULT_TEMPLATE, validate


def base_cfg():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return validate(tomllib.load(fh))


def steps(plan):
    return {s["id"]: s for s in plan["steps"]}


ENV = {"GROQ_API_KEY": "sekrit-groq-value", "OPENROUTER_API_KEY": "sekrit-or-value"}


def test_ordered_ready_plan_and_no_secrets():
    cfg = base_cfg()
    cfg["security"]["kill_switch_path"] = "/nonexistent-dir-xyz/kill-switch"
    before = copy.deepcopy(cfg)
    plan = cold_start_plan(cfg, env=ENV, ram_mb=16384)
    assert cfg == before  # input untouched
    ids = [s["id"] for s in plan["steps"]]
    assert ids[:4] == ["config", "kill-switch", "local-models", "providers"]
    assert ids[4].startswith("unit:")
    assert ids[-1] == "verify-health"
    # router before autoscaler (autoscaler unit is After=router)
    assert ids.index("unit:megacook-router.service") < ids.index(
        "unit:megacook-autoscaler.service")
    assert plan["ok"] is True
    assert plan["executes"] is False
    blob = json.dumps(plan) + format_plan(plan)
    assert "sekrit" not in blob
    prov = steps(plan)["providers"]
    ready = {p["name"]: p for p in prov["ready"]}
    assert ready["groq"]["env_vars_present"] == ["GROQ_API_KEY"]
    assert ready["groq"]["models"]
    # cloudflare needs token AND account id; neither present -> blocked, names only
    blocked = {p["name"]: p for p in prov["blocked"]}
    assert set(blocked["cloudflare"]["env_vars_missing"]) == {
        "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"}


def test_subscription_and_paid_routes_excluded_even_if_enabled_and_keyed():
    cfg = base_cfg()
    cfg["providers"]["opencode-go"]["enabled"] = True
    cfg = validate(cfg)
    plan = cold_start_plan(cfg, env={**ENV, "OPENCODE_GO_API_KEY": "sekrit-sub",
                                     "NOUS_API_KEY": "sekrit-nous"},
                           ram_mb=16384, kill_switch_on=False)
    prov = steps(plan)["providers"]
    assert "opencode-go" not in {p["name"] for p in prov["ready"]}
    excluded = {p["name"]: p["reason"] for p in prov["excluded"]}
    assert "subscription" in excluded["opencode-go"]
    assert "sekrit" not in json.dumps(plan)


def test_kill_switch_blocks_units_but_still_reports_providers():
    plan = cold_start_plan(base_cfg(), env=ENV, ram_mb=16384, kill_switch_on=True)
    s = steps(plan)
    assert plan["ok"] is False
    assert s["kill-switch"]["status"] == "blocked"
    assert "kill switch" in s["kill-switch"]["reason"]
    assert s["unit:megacook-router.service"]["status"] == "blocked"
    assert s["verify-health"]["status"] == "blocked"
    assert s["providers"]["status"] == "ready"  # informational, still assessed


def test_kill_switch_file_on_disk(tmp_path):
    cfg = base_cfg()
    switch = tmp_path / "kill-switch"
    switch.write_text("stop")
    cfg["security"]["kill_switch_path"] = str(switch)
    plan = cold_start_plan(cfg, env=ENV, ram_mb=16384)
    assert steps(plan)["kill-switch"]["status"] == "blocked"
    assert plan["ok"] is False


def test_env_kill_flag_blocks():
    cfg = base_cfg()
    cfg["security"]["kill_switch_path"] = "/nonexistent-dir-xyz/kill-switch"
    plan = cold_start_plan(cfg, env={**ENV, "MEGACOOK_KILL_SWITCH": "1"}, ram_mb=16384)
    assert steps(plan)["kill-switch"]["status"] == "blocked"


@pytest.mark.parametrize("bad", [None, "nope", 42, [], {"server": {}}, {"x": 1}])
def test_corrupt_or_missing_config_fails_closed(bad):
    plan = cold_start_plan(bad, env=ENV, ram_mb=16384)
    assert plan["ok"] is False
    s = steps(plan)
    assert s["config"]["status"] == "blocked"
    assert all(v["status"] == "blocked" for v in s.values())


def test_plan_from_file_missing_and_corrupt(tmp_path):
    missing = cold_start_plan_from_file(tmp_path / "absent.toml", env=ENV)
    assert missing["ok"] is False
    assert "missing" in steps(missing)["config"]["reason"]
    bad = tmp_path / "config.toml"
    bad.write_text("[providers.groq\napi_key = 'sekrit-in-file'\n")
    plan = cold_start_plan_from_file(bad, env=ENV)
    assert plan["ok"] is False
    assert steps(plan)["config"]["status"] == "blocked"
    assert "sekrit-in-file" not in json.dumps(plan) + format_plan(plan)


def test_plan_from_file_valid_template_copy(tmp_path):
    p = tmp_path / "config.toml"
    p.write_bytes(DEFAULT_TEMPLATE.read_bytes())
    plan = cold_start_plan_from_file(p, env=ENV, ram_mb=16384, kill_switch_on=False)
    assert steps(plan)["config"]["status"] == "ready"
    assert plan["ok"] is True


def _local_cfg(models):
    cfg = base_cfg()
    cfg["local_models"] = {"enabled": True, "policy": "fallback",
                           "endpoints": ["http://127.0.0.1:11434/v1"],
                           "models": models}
    return validate(cfg)


def test_local_models_fit_ram_and_oversize_blocked():
    cfg = _local_cfg(["llama3.1:8b", "llama3.1:70b", "mystery-model"])
    plan = cold_start_plan(cfg, env=ENV, ram_mb=16384, kill_switch_on=False)
    local = steps(plan)["local-models"]
    assert local["status"] == "ready"
    fits = {m["id"] for m in local["fits"]}
    assert fits == {"llama3.1:8b"}
    blocked = {m["id"]: m["reason"] for m in local["blocked_models"]}
    assert "RAM" in blocked["llama3.1:70b"]
    assert "mystery-model" in blocked  # size unverifiable -> fail closed


def test_local_enabled_but_ram_unknown_or_too_small_blocks():
    cfg = _local_cfg(["llama3.1:8b"])
    for ram in (None, 2048, -1, float("nan"), True, "lots"):
        plan = cold_start_plan(cfg, env={}, ram_mb=ram, kill_switch_on=False)
        assert steps(plan)["local-models"]["status"] == "blocked", ram
        assert plan["ok"] is False, ram  # no cloud provider either


def test_local_only_rig_ok_without_cloud_keys():
    cfg = _local_cfg(["qwen2.5:3b"])
    plan = cold_start_plan(cfg, env={}, ram_mb=8192, kill_switch_on=False)
    assert steps(plan)["local-models"]["status"] == "ready"
    assert steps(plan)["providers"]["required"] is False
    assert plan["ok"] is True


def test_no_route_at_all_blocks():
    plan = cold_start_plan(base_cfg(), env={}, ram_mb=16384, kill_switch_on=False)
    assert steps(plan)["providers"]["status"] == "blocked"
    assert plan["ok"] is False


def test_missing_installed_unit_blocks_that_unit():
    plan = cold_start_plan(base_cfg(), env=ENV, ram_mb=16384, kill_switch_on=False,
                           installed_units=["megacook-router.service"])
    s = steps(plan)
    assert s["unit:megacook-router.service"]["status"] == "ready"
    assert s["unit:megacook-autoscaler.service"]["status"] == "blocked"
    assert "not installed" in s["unit:megacook-autoscaler.service"]["reason"]
    assert plan["ok"] is False


def test_optional_units_skipped_with_reasons():
    plan = cold_start_plan(base_cfg(), env=ENV, ram_mb=16384, kill_switch_on=False)
    s = steps(plan)
    assert s["unit:megacook-heartbeat.service"]["status"] == "skipped"
    assert s["unit:megacook-backup.service"]["status"] == "skipped"  # timer triggers it
    assert s["unit:megacook-backup.timer"]["status"] == "ready"
    assert s["unit:megacook-alert@.service"]["status"] == "skipped"


def test_heartbeat_enabled_unit_ready():
    cfg = base_cfg()
    cfg["heartbeat"]["enabled"] = True
    cfg["heartbeat"]["secret_env"] = "MEGACOOK_HEARTBEAT_SECRET"
    plan = cold_start_plan(validate(cfg), env=ENV, ram_mb=16384, kill_switch_on=False)
    hb = steps(plan)["unit:megacook-heartbeat.service"]
    assert hb["status"] == "blocked" and "MEGACOOK_HEARTBEAT_SECRET" in hb["reason"]
    plan = cold_start_plan(validate(cfg),
                           env={**ENV, "MEGACOOK_HEARTBEAT_SECRET": "sekrit-hb"},
                           ram_mb=16384, kill_switch_on=False)
    assert steps(plan)["unit:megacook-heartbeat.service"]["status"] == "ready"
    assert "sekrit-hb" not in json.dumps(plan)


def test_moe_model_id_sizes_by_total_params():
    cfg = _local_cfg(["qwen3-30b-a3b"])
    plan = cold_start_plan(cfg, env=ENV, ram_mb=16384, kill_switch_on=False)
    local = steps(plan)["local-models"]
    assert local["status"] == "blocked"
    assert local["blocked_models"][0]["params_b"] == 30.0


def test_garbage_inputs_never_raise_or_echo():
    plan = cold_start_plan(base_cfg(), env="sekrit-not-a-mapping", ram_mb=object(),
                           gpu="sekrit", installed_units="megacook-router.service",
                           kill_switch_on=False)
    assert plan["ok"] is False
    assert "sekrit" not in json.dumps(plan)


def test_format_plan_lists_blocked_reasons():
    plan = cold_start_plan(None, env={})
    text = format_plan(plan)
    assert "blocked" in text and "config" in text
    assert "nothing" in text.lower()  # executes/starts nothing
