"""Offline failure-drill plan: plan only, executes/triggers nothing."""
import copy
import json

import pytest

from megacook.failure_drill import (
    SCENARIOS,
    FailureDrillError,
    build_failure_drill_plan,
    evaluate_drill_checklist,
    format_failure_drill_plan,
)


def _scenario(plan, sid):
    return next(s for s in plan["scenarios"] if s["id"] == sid)


def test_plan_covers_four_scenarios_and_executes_nothing(cfg):
    plan = build_failure_drill_plan(cfg)
    assert plan["kind"] == "failure_drill_plan"
    assert plan["executes"] is False
    assert plan["triggers"] is False
    assert plan["free_only"] is True
    assert plan["spend_gbp"] == 0
    assert [s["id"] for s in plan["scenarios"]] == list(SCENARIOS)
    assert SCENARIOS == ("provider_down", "kill_switch", "disk_full", "peer_loss")
    for s in plan["scenarios"]:
        assert s["preconditions"] and s["steps"] and s["abort_criteria"]
        assert s["checklist"]
        for key in ("pause", "no_spend", "resume"):
            assert s["expected"][key], (s["id"], key)
        assert all(step["executes"] is False for step in s["steps"])
    ids = [c["id"] for c in plan["checklist"]]
    assert len(ids) == len(set(ids))
    assert ids == [c["id"] for s in plan["scenarios"] for c in s["checklist"]]
    json.dumps(plan)  # fully JSON-serialisable


def test_plan_never_probes_or_triggers(cfg, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("plan must not probe/trigger anything")

    monkeypatch.setattr("megacook.health.check_router", boom)
    monkeypatch.setattr("megacook.health.local_health", boom)
    monkeypatch.setattr("megacook.privacy.kill_switch_on", boom)
    monkeypatch.setattr("megacook.sendguard.kill_switch_active", boom)
    plan = build_failure_drill_plan(cfg)
    assert plan["executes"] is False
    # Nothing was created on disk: no kill switch, no state dir.
    from pathlib import Path
    assert not Path(cfg["security"]["kill_switch_path"]).exists()
    assert not Path(cfg["server"]["state_dir"]).exists()


def test_input_config_not_mutated(cfg):
    before = copy.deepcopy(cfg)
    build_failure_drill_plan(cfg)
    assert cfg == before


def test_provider_down_tailored_to_enabled_providers(cfg):
    plan = build_failure_drill_plan(cfg, scenarios=["provider_down"])
    s = _scenario(plan, "provider_down")
    assert s["ready"] is True
    assert len(plan["config_summary"]["enabled_providers"]) >= 2
    assert any("fail over" in a.lower() or "remaining" in a.lower()
               for a in s["expected"]["pause"] + s["expected"]["resume"])
    assert any("paid" in a.lower() for a in s["expected"]["no_spend"])
    # Single remaining provider: expect pause, not failover.
    for name, p in cfg["providers"].items():
        p["enabled"] = name == "groq"
    plan = build_failure_drill_plan(cfg, scenarios=["provider_down"])
    s = _scenario(plan, "provider_down")
    assert plan["config_summary"]["enabled_providers"] == ["groq"]
    assert any("pause" in a.lower() for a in s["expected"]["pause"])


def test_provider_down_blocked_with_no_enabled_provider(cfg):
    for p in cfg["providers"].values():
        p["enabled"] = False
    plan = build_failure_drill_plan(cfg, scenarios=["provider_down"])
    assert plan["ready"] is False
    assert _scenario(plan, "provider_down")["ready"] is False
    assert plan["blockers"]


def test_kill_switch_scenario_uses_configured_and_system_paths(cfg):
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    s = _scenario(plan, "kill_switch")
    text = json.dumps(s)
    assert cfg["security"]["kill_switch_path"] in text
    assert "/etc/megacook/kill-switch" in text
    assert any("503" in a or "kill_switch" in a for a in s["expected"]["pause"])
    assert any("remove" in a.lower() for a in s["expected"]["resume"])
    assert s["ready"] is True


def test_disk_full_scenario_is_isolated_never_production(cfg):
    plan = build_failure_drill_plan(cfg, scenarios=["disk_full"])
    s = _scenario(plan, "disk_full")
    text = json.dumps(s).lower()
    assert cfg["server"]["state_dir"].lower() in text
    assert "isolated" in text
    assert "never fill" in text
    assert any("quota" in a.lower() or "health" in a.lower()
               for a in s["expected"]["pause"])
    assert s["abort_criteria"]


def test_peer_loss_blocked_when_heartbeat_disabled(cfg):
    assert cfg["heartbeat"]["enabled"] is False
    plan = build_failure_drill_plan(cfg, scenarios=["peer_loss"])
    s = _scenario(plan, "peer_loss")
    assert s["ready"] is False
    assert plan["ready"] is False
    assert any("heartbeat" in b.lower() for b in s["blockers"])


def test_peer_loss_timeline_from_heartbeat_thresholds(cfg):
    cfg["heartbeat"]["enabled"] = True
    plan = build_failure_drill_plan(cfg, scenarios=["peer_loss"])
    s = _scenario(plan, "peer_loss")
    assert s["ready"] is True
    hb = plan["config_summary"]["heartbeat"]
    interval = cfg["heartbeat"]["interval_seconds"]
    assert hb["degraded_after_seconds"] == interval * cfg["heartbeat"]["miss_threshold"]
    assert hb["down_after_seconds"] == interval * cfg["heartbeat"]["down_threshold"]
    assert [t["status"] for t in hb["timeline"]] == ["healthy", "degraded", "down"]
    assert cfg["heartbeat"]["peer_id"] in json.dumps(s)


def test_peer_loss_blocked_by_primary_takeover_risk(cfg):
    cfg["heartbeat"]["enabled"] = True
    cfg["heartbeat"]["takeover_command"] = "systemctl start megacook"
    cfg["heartbeat"]["takeover_priority"] = "primary"
    plan = build_failure_drill_plan(cfg, scenarios=["peer_loss"])
    s = _scenario(plan, "peer_loss")
    assert s["ready"] is False
    assert any("takeover" in b.lower() for b in s["blockers"])


def test_live_autoscaler_is_a_blocker(cfg):
    cfg["autoscaler"]["dry_run"] = False
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    assert plan["ready"] is False
    assert any("dry_run" in b for b in plan["blockers"])


def test_health_threshold_beyond_health_caps_is_a_blocker(cfg):
    cfg["health"]["router_timeout_seconds"] = 3600
    plan = build_failure_drill_plan(cfg, scenarios=["provider_down"])
    assert plan["ready"] is False
    assert any("router_timeout" in b for b in plan["blockers"])


@pytest.mark.parametrize("bad", [None, [], "cfg", 42, {}])
def test_corrupt_config_fails_closed(bad):
    with pytest.raises(FailureDrillError):
        build_failure_drill_plan(bad)


@pytest.mark.parametrize("mutate", [
    lambda c: c["security"].update(kill_switch_path=""),
    lambda c: c["security"].update(kill_switch_path=123),
    lambda c: c["autoscaler"].update(dry_run="yes"),
    lambda c: c["health"].update(router_timeout_seconds="soon"),
    lambda c: c["heartbeat"].update(miss_threshold=99, down_threshold=3),
    lambda c: c["providers"].update(nous={"enabled": True, "models": []}),
    lambda c: c["server"].update(host="0.0.0.0"),
])
def test_invalid_config_values_fail_closed(cfg, mutate):
    mutate(cfg)
    with pytest.raises(FailureDrillError):
        build_failure_drill_plan(cfg)


def test_error_and_plan_never_echo_secrets(cfg):
    cfg["nodes"]["join_token"] = "PLANTED-SECRET-TOKEN"
    cfg["sendguard"]["owner_email"] = "owner-secret@example.invalid"
    plan = build_failure_drill_plan(cfg)
    text = json.dumps(plan) + format_failure_drill_plan(plan)
    assert "PLANTED-SECRET-TOKEN" not in text
    assert "owner-secret@example.invalid" not in text
    assert "OPENROUTER_API_KEY" not in text
    cfg["security"]["kill_switch_path"] = ""
    with pytest.raises(FailureDrillError) as exc:
        build_failure_drill_plan(cfg)
    assert "PLANTED-SECRET-TOKEN" not in str(exc.value)


@pytest.mark.parametrize("bad", [
    [], "kill_switch", ["nope"], ["kill_switch", "kill_switch"], [123], [None],
])
def test_bad_scenario_selection_fails_closed(cfg, bad):
    with pytest.raises(FailureDrillError):
        build_failure_drill_plan(cfg, scenarios=bad)


def test_scenario_subset_keeps_canonical_order(cfg):
    plan = build_failure_drill_plan(cfg, scenarios=["peer_loss", "provider_down"])
    assert [s["id"] for s in plan["scenarios"]] == ["provider_down", "peer_loss"]


def test_evaluate_checklist_pass_fail_incomplete(cfg):
    cfg["heartbeat"]["enabled"] = True
    plan = build_failure_drill_plan(cfg)
    all_true = {c["id"]: True for c in plan["checklist"]}
    verdict = evaluate_drill_checklist(plan, all_true)
    assert verdict["status"] == "pass"
    assert verdict["abort_recommended"] is False

    assert evaluate_drill_checklist(plan, {})["status"] == "incomplete"
    partial = dict(list(all_true.items())[:-1])
    v = evaluate_drill_checklist(plan, partial)
    assert v["status"] == "incomplete" and v["missing"]

    critical = next(c["id"] for c in plan["checklist"] if c["critical"])
    failed = dict(all_true, **{critical: False})
    v = evaluate_drill_checklist(plan, failed)
    assert v["status"] == "fail"
    assert v["failed"] == [critical]
    assert v["abort_recommended"] is True


@pytest.mark.parametrize("obs", [
    None, [], {"unknown-id": True}, {"provider_down.no_spend": 1},
    {"provider_down.no_spend": "yes"},
])
def test_evaluate_rejects_corrupt_observations(cfg, obs):
    plan = build_failure_drill_plan(cfg, scenarios=["provider_down"])
    with pytest.raises(FailureDrillError):
        evaluate_drill_checklist(plan, obs)


@pytest.mark.parametrize("bad_plan", [None, {}, {"kind": "x"}, {"kind": "failure_drill_plan"}])
def test_evaluate_rejects_corrupt_plan(bad_plan):
    with pytest.raises(FailureDrillError):
        evaluate_drill_checklist(bad_plan, {})


def test_format_is_readable_checklist(cfg):
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    text = format_failure_drill_plan(plan)
    assert "kill_switch" in text
    assert "executes nothing" in text.lower()
    for c in plan["checklist"]:
        assert c["id"] in text
    with pytest.raises(FailureDrillError):
        format_failure_drill_plan({"kind": "nope"})


def test_peer_loss_list_takeover_command_does_not_crash(cfg):
    cfg["heartbeat"]["enabled"] = True
    cfg["heartbeat"]["takeover_command"] = ["systemctl", "start", "megacook"]
    cfg["heartbeat"]["takeover_priority"] = "primary"
    plan = build_failure_drill_plan(cfg, scenarios=["peer_loss"])
    assert _scenario(plan, "peer_loss")["ready"] is False


def test_global_blocker_marks_scenarios_not_ready(cfg):
    cfg["autoscaler"]["dry_run"] = False
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    assert _scenario(plan, "kill_switch")["ready"] is False


def test_root_state_or_kill_path_is_blocked(cfg):
    cfg["server"]["state_dir"] = "/"
    plan = build_failure_drill_plan(cfg, scenarios=["disk_full"])
    assert _scenario(plan, "disk_full")["ready"] is False
    cfg["server"]["state_dir"] = "/tmp/state"
    cfg["security"]["kill_switch_path"] = "/"
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    assert _scenario(plan, "kill_switch")["ready"] is False


def test_format_rejects_corrupt_nested_plan(cfg):
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    plan["scenarios"][0]["steps"] = ["boom"]
    with pytest.raises(FailureDrillError):
        format_failure_drill_plan(plan)
    plan = build_failure_drill_plan(cfg, scenarios=["kill_switch"])
    plan["blockers"] = "boom"
    with pytest.raises(FailureDrillError):
        format_failure_drill_plan(plan)
