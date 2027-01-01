"""Doctor-to-fix planner: findings -> ordered £0 remediation, executes nothing."""
from __future__ import annotations

import json
import subprocess
from unittest import mock

import pytest

from megacook import doctor, doctor_fix, freekeys, provision
from megacook.config import DEFAULT_TEMPLATE

SECRET = "sk-live-SECRETVALUE-1234567890"


def _check(name, status, detail=""):
    return {"name": name, "status": status, "detail": detail}


def _provider(name="groq", **over):
    row = {"name": name, "status": "ok", "detail": "routable", "enabled": True,
           "allowed": True, "paid_blocked": False, "key_present": True,
           "models_total": 1, "models_enabled": 1, "models_usable": 1,
           "routable": True}
    row.update(over)
    return row


def _report(**over):
    report = {
        "object": "megacook.doctor", "ok": True,
        "checks": [_check("env.python", "ok"), _check("env.config", "ok"),
                   _check("providers.configured", "ok"),
                   _check("providers.routable", "ok"),
                   _check("providers.paid_deny", "ok"),
                   _check("zero_cost.mode", "ok")],
        "providers": [_provider()],
        "keys": [{"provider": "groq", "status": "ok", "vars": [
            {"name": "GROQ_API_KEY", "state": "present", "source": "environment"}]}],
        "services": [{"unit": "megacook-autoscaler.service", "installed": True,
                      "enabled": True, "active": True, "error": None}],
        "env": {"env_file": "/home/u/.config/megacook/env"},
        "zero_cost": {"paid_key_names_present": []},
    }
    report.update(over)
    return report


def _kinds(plan):
    return [(s["kind"], s["target"]) for s in plan["steps"]]


def test_ready_when_doctor_clean():
    plan = doctor_fix.plan_fixes(_report())
    assert plan["verdict"] == "ready" and plan["steps"] == []
    assert plan["cost"] == "£0" and plan["executes"] is False
    assert "READY" in doctor_fix.render_plan(plan)


def test_missing_free_key_maps_to_set_env_with_signup():
    report = _report(
        checks=[_check("providers.routable", "fail"),
                _check("zero_cost.mode", "warn")],
        providers=[_provider(status="warn", key_present=False, routable=False)],
        keys=[{"provider": "groq", "status": "warn", "vars": [
            {"name": "GROQ_API_KEY", "state": "absent", "source": "absent"}]}])
    plan = doctor_fix.plan_fixes(report)
    assert plan["verdict"] == "fixable"
    assert _kinds(plan) == [("set-env", "GROQ_API_KEY"), ("verify", "doctor")]
    step = plan["steps"][0]
    assert step["env_var"] == "GROQ_API_KEY" and step["cost"] == "£0"
    guide = next(g for g in freekeys.guide() if g.provider == "groq")
    assert guide.signup in step["action"]  # composed from freekeys
    assert SECRET not in json.dumps(plan)


def test_cloudflare_needs_both_vars_and_invalid_key_is_replace():
    report = _report(
        providers=[_provider("cloudflare", status="warn", key_present=False,
                             routable=False)],
        keys=[{"provider": "cloudflare", "status": "warn", "vars": [
            {"name": "CLOUDFLARE_API_TOKEN", "state": "invalid", "source": "env-file"},
            {"name": "CLOUDFLARE_ACCOUNT_ID", "state": "absent", "source": "absent"}]}])
    plan = doctor_fix.plan_fixes(report)
    assert ("replace-env", "CLOUDFLARE_API_TOKEN") in _kinds(plan)
    assert ("set-env", "CLOUDFLARE_ACCOUNT_ID") in _kinds(plan)


def test_paid_key_removal_ordered_before_key_setup():
    report = _report(
        checks=[_check("zero_cost.proof.paid_keys_absent", "fail",
                       f"names: OPENAI_API_KEY value {SECRET}"),
                _check("zero_cost.mode", "fail")],
        providers=[_provider(status="warn", key_present=False, routable=False)],
        keys=[{"provider": "groq", "status": "warn", "vars": [
            {"name": "GROQ_API_KEY", "state": "absent", "source": "absent"}]}],
        zero_cost={"paid_key_names_present": ["OPENAI_API_KEY"]})
    plan = doctor_fix.plan_fixes(report)
    assert _kinds(plan)[0] == ("remove-env", "OPENAI_API_KEY")
    assert _kinds(plan)[1] == ("set-env", "GROQ_API_KEY")
    assert SECRET not in json.dumps(plan)
    assert SECRET not in doctor_fix.render_plan(plan)


def test_paid_and_subscription_providers_never_get_key_steps():
    report = _report(
        checks=[_check("providers.paid_deny", "fail"),
                _check("zero_cost.mode", "fail")],
        providers=[
            _provider("nous", status="fail", paid_blocked=True, allowed=False,
                      key_present=False, routable=False),
            _provider("opencode-go", status="warn", key_present=False,
                      routable=False)],
        keys=[{"provider": "nous", "status": "info", "vars": [
                   {"name": "NOUS_API_KEY", "state": "absent", "source": "absent"}]},
              {"provider": "opencode-go", "status": "warn", "vars": [
                   {"name": "OPENCODE_GO_API_KEY", "state": "absent",
                    "source": "absent"}]}])
    plan = doctor_fix.plan_fixes(report)
    blob = json.dumps(plan)
    assert "NOUS_API_KEY" not in blob and "OPENCODE_GO_API_KEY" not in blob
    assert {e["provider"] for e in plan["excluded_paid"]} == {"nous", "opencode-go"}
    assert ("config-change", "providers.nous.enabled") in _kinds(plan)
    assert ("config-change", "providers.opencode-go.enabled") in _kinds(plan)
    assert all(s["cost"] == "£0" for s in plan["steps"])


def test_gateway_and_model_proof_failures_map_to_config_changes():
    report = _report(checks=[
        _check("zero_cost.proof.gateway_routes", "fail",
               f"groq: base_url is not pinned; OPENAI_BASE_URL is present {SECRET}"),
        _check("zero_cost.proof.models_allowlisted", "fail",
               f"groq/paid-model: model is marked paid {SECRET}"),
        _check("zero_cost.mode", "fail")])
    plan = doctor_fix.plan_fixes(report)
    kinds = _kinds(plan)
    assert ("remove-env", "OPENAI_BASE_URL") in kinds
    assert ("config-change", "providers.groq.base_url") in kinds
    assert ("config-change", "providers.groq.models-allowlist") in kinds
    base = next(s for s in plan["steps"] if s["target"] == "providers.groq.base_url")
    assert "https://api.groq.com/openai/v1" in base["action"]
    assert SECRET not in json.dumps(plan)


def test_config_keyfile_and_service_findings():
    report = _report(
        checks=[_check("env.config", "fail", f"broken {SECRET}"),
                _check("env.key_file", "warn"),
                _check("service.megacook-autoscaler.service", "warn")],
        services=[{"unit": "megacook-autoscaler.service", "installed": True,
                   "enabled": False, "active": False, "error": None}])
    plan = doctor_fix.plan_fixes(report)
    kinds = _kinds(plan)
    assert ("config-change", "config.toml") in kinds
    assert ("chmod", "/home/u/.config/megacook/env") in kinds
    unit_step = next(s for s in plan["steps"] if s["kind"] == "provision-unit")
    assert unit_step["unit"] in provision.UNITS
    assert "systemctl --user enable --now" in unit_step["action"]
    # config before keyfile before service before verify
    order = [k for k, _ in kinds]
    assert order == ["config-change", "chmod", "provision-unit", "verify"]
    assert SECRET not in json.dumps(plan)


def test_missing_key_file_provisioned_before_setting_key():
    report = _report(
        checks=[_check("env.key_file", "info")],
        providers=[_provider(status="warn", key_present=False, routable=False)],
        keys=[{"provider": "groq", "status": "warn", "vars": [
            {"name": "GROQ_API_KEY", "state": "absent", "source": "absent"}]}])
    plan = doctor_fix.plan_fixes(report)
    assert _kinds(plan)[0][0] == "provision-env-file"
    assert "GROQ_API_KEY" in plan["steps"][0]["action"]  # template slot named
    assert _kinds(plan)[1] == ("set-env", "GROQ_API_KEY")


def test_no_usable_model_and_no_providers_and_disabled_free_lane():
    plan = doctor_fix.plan_fixes(_report(providers=[
        _provider(status="warn", models_usable=0, routable=False)]))
    assert ("config-change", "providers.groq.models") in _kinds(plan)

    plan = doctor_fix.plan_fixes(_report(
        checks=[_check("providers.configured", "fail")], providers=[], keys=[]))
    assert ("config-change", "providers") in _kinds(plan)

    plan = doctor_fix.plan_fixes(_report(
        checks=[_check("zero_cost.mode", "warn")],
        providers=[_provider("gemini", status="info", enabled=False,
                             key_present=False, routable=False)], keys=[]))
    assert ("config-change", "providers.gemini.enabled") in _kinds(plan)
    assert ("set-env", "GEMINI_API_KEY") in _kinds(plan)


def test_blocked_verdicts_python_template_unknown_and_aggregate():
    for checks in (
            [_check("env.python", "fail")],
            [_check("zero_cost.default_template", "fail")],
            [_check("zero_cost.proof.paid_spend_reported", "fail")],
            [_check("mystery.check", "fail")],
            [_check("providers.routable", "fail")]):
        plan = doctor_fix.plan_fixes(_report(checks=checks))
        assert plan["verdict"] == "blocked", checks
        assert plan["blocked_reasons"]


def test_malformed_reports_block_without_leaking():
    for bad in (None, [], "x", {}, {"checks": "nope"},
                {"checks": [{"name": SECRET, "status": "fail", "detail": SECRET},
                            {"name": "env.config", "status": "bogus"}],
                 "providers": [{"name": SECRET}, 42],
                 "keys": [{"provider": "groq", "vars": [
                     {"name": SECRET, "state": "absent"}]}],
                 "services": [{"unit": SECRET, "installed": False}],
                 "zero_cost": {"paid_key_names_present": [SECRET, 7]}}):
        if bad is None:
            continue  # None means "collect a report", tested separately
        plan = doctor_fix.plan_fixes(bad)
        assert plan["verdict"] == "blocked", bad
        assert SECRET not in json.dumps(plan)
        assert SECRET not in doctor_fix.render_plan(plan)


def test_deterministic_and_deduped_regardless_of_input_order():
    checks = [_check("env.key_file", "warn"), _check("env.config", "fail"),
              _check("zero_cost.proof.paid_keys_absent", "fail")]
    providers = [_provider("gemini", status="warn", key_present=False,
                           routable=False),
                 _provider(status="warn", key_present=False, routable=False)]
    keys = [{"provider": "gemini", "status": "warn", "vars": [
                {"name": "GEMINI_API_KEY", "state": "absent", "source": "absent"}]},
            {"provider": "groq", "status": "warn", "vars": [
                {"name": "GROQ_API_KEY", "state": "absent", "source": "absent"},
                {"name": "GROQ_API_KEY", "state": "absent", "source": "absent"}]}]
    zero = {"paid_key_names_present": ["OPENAI_API_KEY", "OPENAI_API_KEY"]}
    a = doctor_fix.plan_fixes(_report(checks=checks, providers=providers,
                                      keys=keys, zero_cost=zero))
    b = doctor_fix.plan_fixes(_report(checks=checks[::-1],
                                      providers=providers[::-1],
                                      keys=keys[::-1], zero_cost=zero))
    assert a == b
    targets = [s["target"] for s in a["steps"]]
    assert len(targets) == len(set(targets))
    assert [s["order"] for s in a["steps"]] == list(range(1, len(targets) + 1))


def test_optional_findings_do_not_block_ready():
    report = _report(
        checks=[_check("gpu.nvidia", "info"),
                _check("service.megacook-selfbuild.service", "info"),
                _check("zero_cost.mode", "ok")],
        services=[{"unit": "megacook-selfbuild.service", "installed": False,
                   "enabled": False, "active": False, "error": None}])
    plan = doctor_fix.plan_fixes(report)
    assert plan["verdict"] == "ready" and plan["steps"] == []
    assert {s["target"] for s in plan["optional_steps"]} == {
        "gpu.nvidia", "megacook-selfbuild.service"}


def test_planning_executes_nothing():
    with mock.patch.object(subprocess, "run",
                           side_effect=AssertionError("executed")), \
            mock.patch.object(subprocess, "Popen",
                              side_effect=AssertionError("executed")):
        plan = doctor_fix.plan_fixes(_report(
            checks=[_check("env.config", "fail")]))
    assert plan["verdict"] == "fixable" and plan["executes"] is False


def test_collects_doctor_report_when_none_given(tmp_path):
    seen = {}

    def fake_runner(**kwargs):
        seen.update(kwargs)
        return _report()

    plan = doctor_fix.plan_fixes(doctor_runner=fake_runner,
                                 config_file="cfg.toml", env={})
    assert plan["verdict"] == "ready"
    assert seen["config_file"] == "cfg.toml"


def test_real_doctor_report_end_to_end(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={"GROQ_API_KEY": SECRET},
        env_file=str(tmp_path / "env-missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "reason": "none"})
    plan = doctor_fix.plan_fixes(report)
    # groq routable; other enabled free providers miss keys -> fixable, £0.
    assert plan["verdict"] in ("fixable", "ready")
    assert SECRET not in json.dumps(plan)
    assert SECRET not in doctor_fix.render_plan(plan)
    assert all(s["cost"] == "£0" for s in plan["steps"])
    assert not any(s.get("env_var") in ("NOUS_API_KEY", "OPENCODE_GO_API_KEY")
                   for s in plan["steps"])


def test_cli_exit_codes(monkeypatch, capsys):
    real = doctor_fix.plan_fixes
    monkeypatch.setattr(doctor_fix, "plan_fixes",
                        lambda config_file=None: real(_report()))
    assert doctor_fix.main([]) == 0
    assert "READY" in capsys.readouterr().out
    monkeypatch.setattr(
        doctor_fix, "plan_fixes",
        lambda config_file=None: real(
            _report(checks=[_check("env.python", "fail")])))
    assert doctor_fix.main(["--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "blocked"


def test_extra_provider_key_and_junk_paid_names():
    plan = doctor_fix.plan_fixes(_report(
        providers=[_provider("myfree", status="warn", key_present=False,
                             routable=False)],
        keys=[{"provider": "myfree", "status": "warn", "vars": [
            {"name": "MYFREE_API_KEY", "state": "absent", "source": "absent"}]}]))
    assert ("set-env", "MYFREE_API_KEY") in _kinds(plan)

    plan = doctor_fix.plan_fixes(_report(
        checks=[_check("zero_cost.proof.paid_keys_absent", "fail")],
        zero_cost={"paid_key_names_present": [SECRET]}))
    assert plan["verdict"] == "blocked"
    assert ("remove-env", "unaccounted-api-keys") in _kinds(plan)
    assert SECRET not in json.dumps(plan)


def test_duplicate_checks_merge_deterministically():
    checks = [_check("zero_cost.proof.gateway_routes", "fail",
                     "OPENAI_BASE_URL is present"),
              _check("zero_cost.proof.gateway_routes", "fail",
                     "groq: base_url is not pinned")]
    a = doctor_fix.plan_fixes(_report(checks=checks))
    b = doctor_fix.plan_fixes(_report(checks=checks[::-1]))
    assert a == b
    assert ("remove-env", "OPENAI_BASE_URL") in _kinds(a)
    assert ("config-change", "providers.groq.base_url") in _kinds(a)
