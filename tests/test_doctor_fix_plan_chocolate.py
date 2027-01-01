"""Doctor remediation plan export: ordered fix steps, never auto-fix."""
from __future__ import annotations

import json

import pytest

from megacook import doctor
from megacook.config import DEFAULT_TEMPLATE

SECRET = "sk-canary-fixplan-1234567890"


def _report(checks, providers=None):
    return {"object": "megacook.doctor", "ok": False, "checks": checks,
            "providers": providers or [], "keys": [], "gpu": {},
            "counts": {"ok": 0, "info": 0, "warn": 0, "fail": 0}}


def test_plan_orders_fail_before_warn_and_config_before_providers():
    plan = doctor.build_fix_plan(_report([
        {"name": "gpu.nvidia", "status": "warn", "detail": "nvidia-smi failed"},
        {"name": "providers.routable", "status": "fail", "detail": "0 routable"},
        {"name": "env.config", "status": "fail", "detail": "bad toml"},
        {"name": "env.python", "status": "ok", "detail": "3.12"},
        {"name": "env.dev_config", "status": "info", "detail": "not set"},
    ]))
    assert plan["object"] == "megacook.doctor.fix_plan"
    assert plan["auto_fix"] is False
    assert [s["check"] for s in plan["steps"]] == [
        "env.config", "providers.routable", "gpu.nvidia"]
    assert [s["order"] for s in plan["steps"]] == [1, 2, 3]
    assert plan["counts"] == {"fail": 2, "warn": 1, "steps": 3}
    assert all(s["action"] and s["verify"] for s in plan["steps"])


def test_plan_specific_remediation_for_zero_cost_and_key_file():
    plan = doctor.build_fix_plan(_report([
        {"name": "zero_cost.proof.paid_keys_absent", "status": "fail",
         "detail": "paid/unaccounted API key name(s) present: OPENAI_API_KEY"},
        {"name": "zero_cost.proof.gateway_routes", "status": "fail",
         "detail": "FOO_BASE_URL is present"},
        {"name": "env.key_file", "status": "warn", "detail": "mode 0644; chmod 600"},
        {"name": "providers.paid_deny", "status": "fail", "detail": "paid provider enabled: nous"},
    ]))
    by = {s["check"]: s["action"].lower() for s in plan["steps"]}
    assert "remove" in by["zero_cost.proof.paid_keys_absent"]
    assert "paid" in by["zero_cost.proof.paid_keys_absent"]
    assert "base_url" in by["zero_cost.proof.gateway_routes"] or "endpoint" in by["zero_cost.proof.gateway_routes"]
    assert "chmod 600" in by["env.key_file"]
    assert "disable" in by["providers.paid_deny"] or "remove" in by["providers.paid_deny"]


def test_plan_includes_provider_key_steps_and_dedupes_zero_cost_mode():
    plan = doctor.build_fix_plan(_report(
        [{"name": "zero_cost.mode", "status": "fail", "detail": "NOT READY"},
         {"name": "zero_cost.proof.models_allowlisted", "status": "fail", "detail": "paid model"}],
        providers=[{"name": "groq", "status": "warn",
                    "detail": "enabled but key absent (GROQ_API_KEY)"},
                   {"name": "nous", "status": "fail", "detail": "paid deny"},
                   {"name": "gemini", "status": "ok", "detail": "routable"}]))
    checks = [s["check"] for s in plan["steps"]]
    assert "zero_cost.mode" not in checks  # proof step already says what to fix
    assert "provider.groq" in checks and "provider.nous" in checks
    assert "provider.gemini" not in checks
    groq = next(s for s in plan["steps"] if s["check"] == "provider.groq")
    assert "groq_api_key" in groq["action"].lower()


def test_plan_empty_when_all_ok():
    plan = doctor.build_fix_plan(_report([
        {"name": "env.python", "status": "ok", "detail": "3.12"}]))
    assert plan["steps"] == [] and plan["ok"] is True


def test_plan_malformed_input_never_crashes_and_sanitises():
    assert doctor.build_fix_plan(None)["steps"] == []
    assert doctor.build_fix_plan({"checks": "nope"})["steps"] == []
    plan = doctor.build_fix_plan(_report([
        "junk", {"status": "fail"}, {"name": "x", "status": "bogus", "detail": "d"},
        {"name": "evil\nname; rm -rf /", "status": "fail", "detail": "line1\nline2\x00" + "A" * 5000},
        {"name": "service.evil.service; rm -rf /", "status": "warn", "detail": "x"},
    ]))
    assert plan["skipped"] >= 3
    blob = json.dumps(plan)
    assert "\x00" not in blob and "rm -rf" not in blob
    assert all(len(s["detail"]) <= 300 for s in plan["steps"])
    assert all("\n" not in s["check"] for s in plan["steps"])


def test_export_json_and_text_redact_secrets():
    report = _report([{"name": "env.config", "status": "fail",
                       "detail": f"bad {SECRET}"}])
    js = doctor.export_fix_plan(report, fmt="json", secrets=[SECRET])
    assert SECRET not in js and json.loads(js)["steps"][0]["check"] == "env.config"
    text = doctor.export_fix_plan(report, fmt="text", secrets=[SECRET])
    assert SECRET not in text and "env.config" in text and "no auto-fix" in text.lower()
    with pytest.raises(ValueError):
        doctor.export_fix_plan(report, fmt="yaml")


def test_run_doctor_report_and_render_include_plan(tmp_path):
    report = doctor.run_doctor(config_file=str(DEFAULT_TEMPLATE), env={},
                               env_file=str(tmp_path / "missing"),
                               gpu_probe=lambda: {"available": False, "tool": None,
                                                  "reason": "none"})
    assert report["fix_plan"]["object"] == "megacook.doctor.fix_plan"
    assert report["fix_plan"]["auto_fix"] is False
    # No keys configured -> at least the routable/provider steps are present.
    assert report["fix_plan"]["steps"]
    text = doctor.render(report)
    assert "FIX PLAN" in text
    json.dumps(report)  # plan is JSON-ready


def test_run_cli_fix_plan_only(monkeypatch, capsys):
    fake = _report([{"name": "env.config", "status": "fail", "detail": "bad"}])
    fake.update({"keys": [], "providers": [], "gpu": {}, "zero_cost": {},
                 "additions": [], "counts": {"ok": 0, "info": 0, "warn": 0, "fail": 1}})
    monkeypatch.setattr(doctor, "run_doctor", lambda config_file=None: fake)
    monkeypatch.setattr(doctor, "collect_secrets", lambda config_file=None: [])
    assert doctor.run_cli(fix_plan=True) == 1
    out = capsys.readouterr().out
    assert "FIX PLAN" in out and "env.config" in out
    assert doctor.run_cli(fix_plan=True, as_json=True) == 1
    assert json.loads(capsys.readouterr().out)["object"] == "megacook.doctor.fix_plan"


def test_hostile_embedded_plan_and_none_secrets():
    report = _report([{"name": "env.config", "status": "fail", "detail": "bad"}])
    report.update({"keys": [], "providers": [], "gpu": {}, "zero_cost": {},
                   "additions": [], "fix_plan": {"steps": [{"bogus": 1}]},
                   "counts": {"ok": 0, "info": 0, "warn": 0, "fail": 1}})
    assert "FIX PLAN" in doctor.render(report)  # rebuilds, never crashes
    assert json.loads(doctor.export_fix_plan(report, secrets=None))["steps"]


def test_paid_deny_dedupes_paid_provider_step():
    plan = doctor.build_fix_plan(_report(
        [{"name": "providers.paid_deny", "status": "fail", "detail": "paid: nous"}],
        providers=[{"name": "nous", "status": "fail", "detail": "paid deny list"}]))
    assert [s["check"] for s in plan["steps"]] == ["providers.paid_deny"]


def test_render_rebuilds_crafted_unbounded_fix_plan():
    report = _report([{"name": "env.python", "status": "fail",
                       "detail": "old"}])
    report["fix_plan"] = {"steps": [
        {"order": i, "status": "fail", "check": "x\x1b[31m" + "y" * 5000,
         "action": "rm -rf /", "verify": "v"} for i in range(5000)]}
    text = doctor.render(report)
    assert "\x1b" not in text and "rm -rf" not in text
    assert "env.python" in text and len(text) < 20000


def test_build_fix_plan_counts_entries_beyond_cap_as_skipped():
    checks = [{"name": f"c{i}", "status": "ok", "detail": ""}
              for i in range(1500)]
    plan = doctor.build_fix_plan(_report(checks))
    assert plan["skipped"] == 500
