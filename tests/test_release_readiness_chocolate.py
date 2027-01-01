"""Release readiness: one go/no-go checklist composing existing probes.

The checklist only *reports*: it releases nothing, writes nothing, and
never copies detail strings (which may carry paths or credential-shaped
values) from its inputs into the verdict.
"""
import copy
import json
import math
import tomllib

import pytest

from megacook.config import DEFAULT_TEMPLATE, validate
from megacook.release_readiness import (
    assess_release_readiness,
    collect_release_readiness,
    render,
)

SECRET = "sk-live-SECRETVALUE-do-not-echo"


def _health(**overrides):
    report = {
        "quota": {"ok": True, "status": "ok"},
        "router": {"ok": True, "status": "ok"},
        "autoscaler": {"ok": True, "status": "ok"},
        "ok": True,
    }
    report.update(overrides)
    return report


def _doctor(checks=None, ok=True):
    if checks is None:
        checks = [{"name": "env.config", "status": "ok", "detail": "fine"}]
    return {"object": "megacook.doctor", "ok": ok, "checks": checks}


def _good(**overrides):
    inputs = dict(
        config_valid=True,
        kill_switch="off",
        health=_health(),
        doctor=_doctor(),
        backups=[{"age_seconds": 3600.0}],
    )
    inputs.update(overrides)
    return assess_release_readiness(**inputs)


def _names(rows):
    return [r["name"] for r in rows]


# --- the happy path -------------------------------------------------------

def test_all_good_is_go_with_ordered_checks_and_no_fixes():
    report = _good()
    assert report["verdict"] == "go"
    assert report["ok"] is True
    assert report["blockers"] == []
    assert report["warnings"] == []
    assert report["fix_steps"] == []
    assert _names(report["checks"]) == [
        "config.validate", "kill_switch", "health.quota", "health.router",
        "health.autoscaler", "doctor", "backup.inventory",
    ]
    assert all(c["status"] == "pass" for c in report["checks"])
    json.dumps(report)  # verdict must be serialisable as-is


def test_warnings_alone_still_go_but_list_fix_steps():
    report = _good(
        doctor=_doctor(checks=[
            {"name": "env.key_file", "status": "warn", "detail": "mode"},
            {"name": "gpu.nvidia", "status": "info", "detail": "none"},
        ]),
        backups=[{"age_seconds": 30 * 86400.0}],
    )
    assert report["verdict"] == "go"
    assert report["ok"] is True
    assert _names(report["warnings"]) == ["doctor.env.key_file", "backup.inventory"]
    assert len(report["fix_steps"]) == 2


def test_backup_of_unknown_age_warns_not_blocks():
    report = _good(backups=["20270101T000000Z"])
    assert report["verdict"] == "go"
    assert _names(report["warnings"]) == ["backup.inventory"]


# --- every blocker source -------------------------------------------------

@pytest.mark.parametrize("overrides,blocker", [
    ({"config_valid": False}, "config.validate"),
    ({"config_valid": None}, "config.validate"),          # unknown = no-go
    ({"config_valid": "yes"}, "config.validate"),         # corrupt shape
    ({"kill_switch": "on"}, "kill_switch"),
    ({"kill_switch": "unknown"}, "kill_switch"),
    ({"kill_switch": "unavailable"}, "kill_switch"),
    ({"kill_switch": True}, "kill_switch"),
    ({"health": _health(router={"ok": False, "status": "down"}, ok=False)},
     "health.router"),
    ({"health": _health(quota={"ok": False, "status": "missing"}, ok=False)},
     "health.quota"),
    ({"health": None}, "health.report"),
    ({"health": "ok"}, "health.report"),
    ({"doctor": _doctor(checks=[
        {"name": "zero_cost.mode", "status": "fail", "detail": "paid"}], ok=False)},
     "doctor.zero_cost.mode"),
    ({"doctor": None}, "doctor"),
    ({"doctor": {"ok": True}}, "doctor"),                 # checks missing
    ({"backups": []}, "backup.inventory"),                # no rollback point
    ({"backups": None}, "backup.inventory"),
    ({"backups": [None]}, "backup.inventory"),            # corrupt entry
    ({"backups": [{"age_seconds": -5.0}]}, "backup.inventory"),
    ({"backups": [{"age_seconds": math.nan}]}, "backup.inventory"),
    ({"backups": [{"age_seconds": True}]}, "backup.inventory"),
    ({"backups": [""]}, "backup.inventory"),
])
def test_each_failure_is_no_go(overrides, blocker):
    report = _good(**overrides)
    assert report["verdict"] == "no_go"
    assert report["ok"] is False
    assert blocker in _names(report["blockers"])
    assert report["fix_steps"], "a no-go must say what to fix first"


def test_health_missing_part_and_inconsistent_overall_are_corrupt():
    health = _health()
    del health["autoscaler"]
    report = _good(health=health)
    assert report["verdict"] == "no_go"
    assert "health.autoscaler" in _names(report["blockers"])

    # Parts all ok but overall says not ok (or vice versa): corrupt report,
    # never trust the healthier half.
    report = _good(health=_health(ok=False))
    assert report["verdict"] == "no_go"
    assert "health.report" in _names(report["blockers"])
    report = _good(health=_health(
        router={"ok": False, "status": "down"}, ok=True))
    assert report["verdict"] == "no_go"
    assert "health.report" in _names(report["blockers"])


def test_doctor_inconsistent_or_unknown_status_is_corrupt():
    report = _good(doctor=_doctor(checks=[
        {"name": "env.config", "status": "fail", "detail": "x"}], ok=True))
    assert report["verdict"] == "no_go"
    assert "doctor" in _names(report["blockers"])

    report = _good(doctor=_doctor(checks=[
        {"name": "env.config", "status": "probably-fine", "detail": "x"}]))
    assert report["verdict"] == "no_go"
    assert "doctor.env.config" in _names(report["blockers"])

    report = _good(doctor=_doctor(checks="not-a-list"))
    assert report["verdict"] == "no_go"

    report = _good(doctor=_doctor(checks=[
        {"name": "env.x", "status": "ok"}] * 10000))
    assert report["verdict"] == "no_go", "unbounded doctor report is corrupt"

    report = _good(doctor=_doctor(checks=[]))
    assert report["verdict"] == "no_go", "doctor with no checks is no evidence"


def test_real_doctor_report_names_are_all_recognised(tmp_path):
    from megacook import doctor as doctor_mod
    real = doctor_mod.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={},
        env_file=str(tmp_path / "env-missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "devices": []})
    report = _good(doctor=real)
    assert "doctor.invalid" not in _names(report["blockers"]), report


def test_fix_steps_blockers_first_in_checklist_order_deduped():
    report = _good(
        config_valid=False,
        kill_switch="on",
        doctor=_doctor(checks=[
            {"name": "env.one", "status": "warn", "detail": ""},
            {"name": "env.two", "status": "warn", "detail": ""},
        ]),
        backups=[],
    )
    assert report["verdict"] == "no_go"
    steps = report["fix_steps"]
    assert len(steps) == len(set(steps))
    # config fix before kill-switch fix before backup fix; warnings last.
    joined = "\n".join(steps)
    assert joined.index("config") < joined.index("kill switch") \
        < joined.index("backup")


# --- no secret values, ever ------------------------------------------------

def test_secret_shaped_input_is_never_echoed():
    report = _good(
        health=_health(router={"ok": False, "status": SECRET}, ok=False),
        doctor=_doctor(checks=[
            {"name": SECRET, "status": "fail", "detail": SECRET},
            {"name": "sk-live.secretvalue", "status": "fail", "detail": ""},
            {"name": "env.config", "status": "warn", "detail": SECRET},
        ], ok=False),
        backups=[{"age_seconds": 1.0, "path": f"/home/x/{SECRET}"}],
    )
    assert SECRET not in json.dumps(report)
    assert "secretvalue" not in json.dumps(report)
    assert SECRET not in render(report)


def test_render_go_and_no_go_and_corrupt():
    assert "GO" in render(_good())
    text = render(_good(config_valid=False))
    assert "NO-GO" in text and "config.validate" in text
    for junk in (None, "go", 42, {}, {"verdict": "go"}, {"verdict": "maybe"}):
        assert "NO-GO" in render(junk)


# --- collect(): composing the real probes, read-only -----------------------

def _cfg(tmp_path):
    with DEFAULT_TEMPLATE.open("rb") as fh:
        cfg = validate(tomllib.load(fh))
    cfg["server"]["state_dir"] = str(tmp_path / "state")
    cfg["security"]["kill_switch_path"] = str(tmp_path / "kill-switch")
    cfg["backup"]["dir"] = str(tmp_path / "backups")
    return cfg


def _collect(cfg, **overrides):
    probes = dict(
        health_fn=lambda c, store=None, now=None: _health(),
        doctor_fn=lambda: _doctor(),
        backup_fn=lambda c: [],
        kill_switch_fn=lambda c: False,
        now=1_800_000_000.0,
    )
    probes.update(overrides)
    return collect_release_readiness(cfg, **probes)


def test_collect_all_good_is_go_and_mutates_nothing(tmp_path):
    cfg = _cfg(tmp_path)
    before = copy.deepcopy(cfg)
    snap = tmp_path / "20270101T000000Z"
    snap.mkdir()
    import os
    os.utime(snap, (1_800_000_000.0 - 60, 1_800_000_000.0 - 60))
    report = _collect(cfg, backup_fn=lambda c: [snap])
    assert report["verdict"] == "go", report
    assert cfg == before
    assert not (tmp_path / "kill-switch").exists()
    assert not (tmp_path / "backups").exists(), "collect must not create dirs"
    assert not (tmp_path / "state").exists(), "collect must not create state"


def test_collect_raising_probes_become_unknown_blockers(tmp_path):
    def boom(*a, **k):
        raise RuntimeError(SECRET)
    report = _collect(_cfg(tmp_path), health_fn=boom, doctor_fn=boom,
                      backup_fn=boom, kill_switch_fn=boom)
    assert report["verdict"] == "no_go"
    assert SECRET not in json.dumps(report)
    names = _names(report["blockers"])
    for expected in ("health.report", "doctor", "backup.inventory", "kill_switch"):
        assert expected in names


def test_collect_invalid_config_blocks_but_still_reports_rest(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["server"]["host"] = "0.0.0.0"  # validate() refuses non-loopback
    snap = tmp_path / "snap"
    snap.mkdir()
    report = _collect(cfg, backup_fn=lambda c: [snap])
    assert report["verdict"] == "no_go"
    assert "config.validate" in _names(report["blockers"])
    # Other probes still ran against the raw cfg and are reported.
    assert "health.router" in _names(report["checks"])


def test_collect_kill_switch_engaged_or_unengageable_blocks(tmp_path):
    cfg = _cfg(tmp_path)
    snap = tmp_path / "snap"
    snap.mkdir()
    report = _collect(cfg, backup_fn=lambda c: [snap],
                      kill_switch_fn=lambda c: True)
    assert "kill_switch" in _names(report["blockers"])

    cfg["security"]["kill_switch_path"] = str(tmp_path / "nope" / "kill-switch")
    report = _collect(cfg, backup_fn=lambda c: [snap])
    assert report["verdict"] == "no_go"
    assert "kill_switch" in _names(report["blockers"]), \
        "a switch that cannot be created cannot stop a release"


def test_collect_future_backup_mtime_is_corrupt(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    import os
    os.utime(snap, (1_800_000_000.0 + 3600, 1_800_000_000.0 + 3600))
    report = _collect(_cfg(tmp_path), backup_fn=lambda c: [snap])
    assert report["verdict"] == "no_go"
    assert "backup.inventory" in _names(report["blockers"])


def test_collect_non_dict_config_is_no_go_not_crash():
    for junk in (None, "cfg", 42, []):
        report = _collect(junk)
        assert report["verdict"] == "no_go"
