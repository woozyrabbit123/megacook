"""Offline config migration plan: missing/renamed/deprecated keys, safe
ordered steps, secrets never echoed, nothing written."""
import copy
import json
import tomllib

import pytest

from megacook.config import DEFAULT_TEMPLATE
from megacook.config_migration import build_plan, main, plan_for_file

SECRET = "sk-live-DO-NOT-ECHO-1234567890"


def template_cfg():
    return tomllib.loads(DEFAULT_TEMPLATE.read_text(encoding="utf-8"))


def old_cfg():
    cfg = template_cfg()
    del cfg["priority"]                       # whole new section missing
    del cfg["retry"]["queue_when_exhausted"]  # new key in existing section
    del cfg["security"]["send_tool_strict"]   # new security key: manual review
    cfg["server"]["timeout"] = 30             # probable old name of timeout_seconds
    del cfg["server"]["timeout_seconds"]
    cfg["bogus_section"] = {"thing": 1}       # unknown / deprecated
    cfg["providers"]["groq"]["api_key"] = SECRET  # secret in config, never echo
    return cfg


def paths(entries):
    return [e["path"] for e in entries]


def test_template_against_itself_is_clean():
    plan = build_plan(template_cfg())
    assert plan["validation"]["ok"] is True
    assert plan["missing"] == []
    assert plan["unknown"] == []
    assert plan["steps"] == []
    assert plan["would_validate_after_safe_steps"] is True
    assert plan["writes_nothing"] is True


def test_missing_new_keys_with_safe_defaults():
    plan = build_plan(old_cfg())
    missing = {e["path"]: e for e in plan["missing"]}
    assert missing["priority.low_quota_fraction"]["default"] == 0.10
    assert missing["priority.low_quota_fraction"]["section_missing"] is True
    assert missing["retry.queue_when_exhausted"]["default"] is False
    assert missing["retry.queue_when_exhausted"]["section_missing"] is False
    # Security posture is never a silent safe default.
    assert missing["security.send_tool_strict"]["safety"] == "manual_review"
    add = [s for s in plan["steps"] if s["action"] == "add_missing"]
    assert "priority.low_quota_fraction" in paths(add)
    assert "security.send_tool_strict" in paths(add)


def test_default_covered_keys_need_no_step():
    cfg = template_cfg()
    plan = build_plan(cfg)
    covered = paths(plan["default_covered"])
    assert "local_models.enabled" in covered
    assert "providers.groq.rpm" in covered
    assert not [s for s in plan["steps"] if s["path"] in covered]


def test_unknown_and_probable_rename():
    plan = build_plan(old_cfg())
    assert "bogus_section.thing" in paths(plan["unknown"])
    renames = {(r["from"], r["to"]) for r in plan["possible_renames"]}
    assert ("server.timeout", "server.timeout_seconds") in renames
    # The paired keys collapse into one rename step, not add+remove.
    step_paths = [(s["action"], s["path"]) for s in plan["steps"]]
    assert ("rename", "server.timeout") in step_paths
    assert ("add_missing", "server.timeout_seconds") not in step_paths
    assert ("remove_unknown", "server.timeout") not in step_paths
    assert ("remove_unknown", "bogus_section.thing") in step_paths


def test_explicit_rename_registry_and_conflict():
    cfg = template_cfg()
    cfg["server"]["old_port"] = 9999
    plan = build_plan(cfg, renames={"server.old_port": "server.port"})
    rename = [r for r in plan["renamed"] if r["from"] == "server.old_port"]
    assert rename and rename[0]["conflict"] is True  # server.port already set
    assert "server.old_port" not in paths(plan["unknown"])

    cfg2 = template_cfg()
    cfg2["server"]["old_port"] = cfg2["server"].pop("port")
    plan2 = build_plan(cfg2, renames={"server.old_port": "server.port"})
    assert plan2["renamed"][0]["conflict"] is False
    assert "server.port" not in paths(plan2["missing"])


def test_deprecated_paid_provider_and_registry():
    cfg = template_cfg()
    cfg["providers"]["nous"] = {"enabled": False, "base_url": "https://example.invalid"}
    cfg["server"]["legacy_flag"] = True
    plan = build_plan(cfg, deprecated={"server.legacy_flag": "removed in favour of ranking"})
    dep = {e["path"]: e for e in plan["deprecated"]}
    assert "providers.nous" in dep
    assert dep["server.legacy_flag"]["reason"] == "removed in favour of ranking"
    assert "server.legacy_flag" not in paths(plan["unknown"])
    assert ("remove_deprecated", "server.legacy_flag") in [
        (s["action"], s["path"]) for s in plan["steps"]]


def test_secret_never_echoed_anywhere():
    plan = build_plan(old_cfg())
    blob = json.dumps(plan)
    assert SECRET not in blob
    secrets = {e["path"]: e for e in plan["secrets"]}
    assert secrets["providers.groq.api_key"]["kind"] == "secret_in_config"
    first = plan["steps"][0]
    assert first["action"] == "remove_secret"  # secret hygiene ordered first
    assert first["path"] == "providers.groq.api_key"


def test_configured_secret_and_personal_data_not_echoed():
    cfg = template_cfg()
    cfg["nodes"]["join_token"] = SECRET
    cfg["sendguard"]["owner_email"] = "someone@example.invalid"
    cfg["security"]["redact_denylist"] = ["private-name-xyz"]
    plan = build_plan(cfg)
    blob = json.dumps(plan)
    assert SECRET not in blob
    assert "someone@example.invalid" not in blob
    assert "private-name-xyz" not in blob
    kinds = {e["path"]: e["kind"] for e in plan["secrets"]}
    assert kinds["nodes.join_token"] == "configured_secret"
    assert kinds["sendguard.owner_email"] == "personal_data"


def test_credential_in_url_flagged_without_echo():
    cfg = template_cfg()
    cfg["extra_providers"] = {"mine": f"https://user:{SECRET}@example.invalid/v1"}
    plan = build_plan(cfg)
    assert SECRET not in json.dumps(plan)
    assert any(e["kind"] == "credential_in_url" for e in plan["secrets"])


def test_steps_are_ordered_and_numbered():
    plan = build_plan(old_cfg())
    orders = [s["order"] for s in plan["steps"]]
    assert orders == list(range(1, len(orders) + 1))
    actions = [s["action"] for s in plan["steps"]]
    assert actions.index("remove_secret") < actions.index("rename")
    assert actions.index("rename") < actions.index("add_missing")
    assert actions.index("add_missing") < actions.index("remove_unknown")
    assert actions[-1] == "validate"


def test_preview_validates_after_safe_steps():
    cfg = template_cfg()
    del cfg["server"]["port"]  # invalid today; template default repairs it
    del cfg["priority"]
    plan = build_plan(cfg)
    assert plan["validation"]["ok"] is False
    assert plan["would_validate_after_safe_steps"] is True


def test_inputs_not_mutated():
    cfg, tmpl = old_cfg(), template_cfg()
    cfg_before, tmpl_before = copy.deepcopy(cfg), copy.deepcopy(tmpl)
    build_plan(cfg, tmpl)
    assert cfg == cfg_before
    assert tmpl == tmpl_before


def test_type_mismatch_is_manual_review():
    cfg = template_cfg()
    cfg["cache"] = True  # table replaced by a scalar
    plan = build_plan(cfg)
    assert any(e["path"] == "cache" for e in plan["type_mismatches"])
    assert any(s["action"] == "fix_type" and s["path"] == "cache"
               and s["safety"] == "manual_review" for s in plan["steps"])


def test_dynamic_maps_are_not_unknown_or_missing():
    cfg = template_cfg()
    cfg["roles"] = {"research": {"max_output_tokens": 100, "priority": "background"}}
    cfg["routing"]["prefer"]["my_task"] = ["groq/openai/gpt-oss-20b"]
    cfg["extra_providers"] = {"mine": "https://example.invalid/v1"}
    plan = build_plan(cfg)
    unknown = paths(plan["unknown"])
    assert not [p for p in unknown if p.startswith(("roles.", "extra_providers."))]
    assert "routing.prefer.my_task" not in unknown
    # A provider stanza the user dropped entirely is a choice, not a gap.
    del cfg["providers"]["zai"]
    plan2 = build_plan(cfg)
    assert not [p for p in paths(plan2["missing"]) if p.startswith("providers.zai")]


def test_existing_provider_missing_subkey_flagged_manual():
    cfg = template_cfg()
    del cfg["providers"]["groq"]["reset_time"]
    plan = build_plan(cfg)
    entry = [e for e in plan["missing"] if e["path"] == "providers.groq.reset_time"]
    assert entry and entry[0]["safety"] == "manual_review"


def test_bounds_fail_closed_without_echo():
    deep = cur = {}
    for _ in range(60):
        cur["a"] = {}
        cur = cur["a"]
    with pytest.raises(ValueError, match="nested"):
        build_plan(deep)
    with pytest.raises(ValueError, match="table"):
        build_plan(["not", "a", "table"])


def test_cli_json_writes_nothing_and_hides_secret(tmp_path, capsys):
    text = DEFAULT_TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("[priority]", "[priority_old]", 1)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(text.replace(
        'api_key_env = "GROQ_API_KEY"',
        f'api_key_env = "GROQ_API_KEY"\napi_key = "{SECRET}"', 1), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    rc = main(["--config", str(cfg_file), "--json"])
    out = capsys.readouterr().out
    assert SECRET not in out
    plan = json.loads(out)
    assert "priority.low_quota_fraction" in paths(plan["missing"])
    assert rc == 1  # secret in config needs attention
    after = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert before == after


def test_cli_human_and_clean_exit(tmp_path, capsys):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(DEFAULT_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["--config", str(cfg_file)]) == 0
    out = capsys.readouterr().out
    assert "migration plan" in out
    assert "nothing was written" in out


def test_cli_bad_inputs_exit_2_without_echo(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.toml"), "--json"]) == 2
    bad = tmp_path / "bad.toml"
    bad.write_text(f'[server\napi_key = "{SECRET}"\n', encoding="utf-8")
    assert main(["--config", str(bad), "--json"]) == 2
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert main(["--config", str(tmp_path), "--json"]) == 2


def test_validation_error_never_echoes_user_values():
    cfg = template_cfg()
    cfg["security"]["private_providers"] = [SECRET]
    plan = build_plan(cfg)
    assert plan["validation"]["ok"] is False
    assert SECRET not in json.dumps(plan)


def test_empty_config_and_broken_template_do_not_crash():
    plan = build_plan({})
    assert plan["validation"]["ok"] is False
    assert plan["summary"]["missing"] > 50
    assert plan["would_validate_after_safe_steps"] is False
    broken = build_plan(template_cfg(), {"heartbeat": "x", "server": {}})
    assert broken["template_validation"]["ok"] is False


def test_deeply_nested_list_fails_closed():
    cfg = template_cfg()
    deep, cur = [], None
    cur = deep
    for _ in range(100):
        nxt = []
        cur.append(nxt)
        cur = nxt
    cfg["server"]["x"] = deep
    with pytest.raises(ValueError, match="nested"):
        build_plan(cfg)


def test_plan_for_file_round_trip(tmp_path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(DEFAULT_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    plan = plan_for_file(cfg_file)
    assert plan["config_path"] == str(cfg_file)
    assert plan["steps"] == []
