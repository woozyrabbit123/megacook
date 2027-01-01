"""Shareable health report: verdict, exit code and `python3 -m megacook.health report`.

The report is meant to be pasted into a bug report / checked from a shell
script, so it must carry an overall ok/degraded/down verdict, an exit code
that reflects it, bounded probe timeouts, and no secrets or paths -- and a
down router must read as "down", never as a traceback.
"""
from __future__ import annotations

import copy
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from megacook import health as health_mod
from megacook.config import ConfigError
from megacook.health import format_report, health_report, main, verdict_for
from megacook.store import Store

ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-live-do-not-share-12345"
# A fake absolute path that must never leak into the shareable report.
# Deliberately not under a home directory: test_home_paths forbids
# hard-coded absolute home paths anywhere outside docs/.
FAKE_PRIVATE_PATH = "/srv/someone"


def _router_ok(monkeypatch):
    monkeypatch.setattr(health_mod, "check_router",
                        lambda cfg, timeout=None: {"ok": True, "status": "ok"})


def _fresh_autoscaler(store, when):
    store.set_state("autoscaler", json.dumps({"timestamp": when}))


def _closed_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.mark.parametrize("router,autoscaler,quota,expected", [
    (True, True, True, "ok"),
    (True, False, True, "degraded"),
    (True, True, False, "degraded"),
    (True, False, False, "degraded"),
    (False, True, True, "down"),
    (False, False, False, "down"),
])
def test_verdict_for(router, autoscaler, quota, expected):
    components = {
        "router": {"ok": router, "status": "ok" if router else "down"},
        "autoscaler": {"ok": autoscaler, "status": "ok" if autoscaler else "stale"},
        "quota": {"ok": quota, "status": "ok" if quota else "missing"},
    }
    assert verdict_for(components) == expected


def test_verdict_for_missing_components_fails_closed():
    assert verdict_for({}) == "down"
    assert verdict_for({"router": {"ok": True, "status": "ok"}}) == "degraded"


def test_format_report_does_not_echo_untrusted_fields():
    text = format_report({
        "verdict": SECRET,
        "components": {"router": {"ok": False, "status": SECRET, "error": SECRET}},
        "generated_at": SECRET,
    })
    assert SECRET not in text
    assert text.splitlines()[0] == "megacook health: DOWN"


def test_report_all_ok(cfg, store, clock, monkeypatch):
    _router_ok(monkeypatch)
    _fresh_autoscaler(store, clock())
    report = health_report(cfg, store, now=clock())
    assert report["verdict"] == "ok"
    assert report["ok"] is True
    assert report["exit_code"] == 0
    assert report["components"]["router"] == {"ok": True, "status": "ok"}
    assert report["components"]["autoscaler"]["status"] == "ok"
    assert report["components"]["quota"] == {"ok": True, "status": "ok"}
    assert report["generated_at"].endswith("Z")
    json.dumps(report)  # shareable: plain JSON data only


def test_report_router_down_is_down_not_crash(cfg, store, clock):
    cfg["server"]["port"] = _closed_port()
    _fresh_autoscaler(store, clock())
    report = health_report(cfg, store, now=clock(), timeout=0.5)
    assert report["verdict"] == "down"
    assert report["ok"] is False
    assert report["exit_code"] == 2
    assert report["components"]["router"]["ok"] is False
    assert report["components"]["router"]["status"] == "down"


def test_report_stale_autoscaler_is_degraded(cfg, store, clock, monkeypatch):
    _router_ok(monkeypatch)
    _fresh_autoscaler(store, clock())
    clock.advance(10_000)
    report = health_report(cfg, store, now=clock())
    assert report["verdict"] == "degraded"
    assert report["exit_code"] == 1
    assert report["components"]["autoscaler"]["status"] == "stale"
    assert report["components"]["autoscaler"]["age_seconds"] == pytest.approx(10_000)


def test_report_missing_quota_is_degraded_when_router_up(cfg, store, clock, monkeypatch):
    _router_ok(monkeypatch)
    store.path.unlink()
    report = health_report(cfg, store, now=clock())
    assert report["verdict"] == "degraded"
    assert report["exit_code"] == 1
    assert report["components"]["quota"] == {"ok": False, "status": "missing"}
    assert report["components"]["autoscaler"]["status"] == "unavailable"


def test_report_without_store_does_not_create_quota_state(cfg, tmp_path, monkeypatch):
    clone = copy.deepcopy(cfg)
    clone["server"]["state_dir"] = str(tmp_path / "never-created")
    _router_ok(monkeypatch)
    report = health_report(clone, store=None, now=1000.0)
    assert report["components"]["quota"] == {"ok": False, "status": "missing"}
    assert report["components"]["autoscaler"]["status"] == "unavailable"
    assert report["verdict"] == "degraded"
    assert not (tmp_path / "never-created").exists()


def test_report_invalid_config_is_down_not_crash():
    report = health_report({"server": {"port": "nope"}}, store=None, now=1000.0)
    assert report["verdict"] == "down"
    assert report["exit_code"] == 2
    assert report["components"]["router"]["status"] == "down"


def test_report_timeout_is_bounded(cfg, store, clock):
    # An absurd timeout must be refused before any socket work, not honoured.
    report = health_report(cfg, store, now=clock(), timeout=10_000)
    assert report["components"]["router"] == {
        "ok": False, "status": "down", "error": "invalid timeout"}
    assert report["verdict"] == "down"


def test_report_contains_no_secrets(cfg, store, clock, monkeypatch):
    cfg["providers"] = {"example": {"api_key": SECRET}}
    cfg["server"]["state_dir"] = f"{FAKE_PRIVATE_PATH}/{SECRET}"
    monkeypatch.setattr(
        health_mod, "check_router",
        lambda cfg_arg, timeout=None: {
            "ok": False, "status": "down",
            "error": f"boom {SECRET}", "detail": SECRET, "url": SECRET})
    _fresh_autoscaler(store, clock())
    report = health_report(cfg, store, now=clock())
    blob = json.dumps(report) + format_report(report)
    assert SECRET not in blob
    assert FAKE_PRIVATE_PATH not in blob
    assert set(report["components"]["router"]) <= {"ok", "status", "error", "age_seconds"}


def test_format_report_is_shareable_text(cfg, store, clock, monkeypatch):
    _router_ok(monkeypatch)
    _fresh_autoscaler(store, clock())
    clock.advance(10_000)
    text = format_report(health_report(cfg, store, now=clock()))
    lines = text.splitlines()
    assert lines[0] == "megacook health: DEGRADED"
    assert "router: ok" in lines
    assert any(line.startswith("autoscaler: stale") for line in lines)
    assert "quota: ok" in lines


def test_main_report_json_ok(cfg, store, monkeypatch, capsys):
    _router_ok(monkeypatch)
    _fresh_autoscaler(store, time.time())
    monkeypatch.setattr(health_mod, "load", lambda path=None: cfg)
    assert main(["report", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "ok"
    assert report["exit_code"] == 0


def test_main_report_text_router_down(cfg, store, monkeypatch, capsys):
    cfg["server"]["port"] = _closed_port()
    _fresh_autoscaler(store, time.time())
    monkeypatch.setattr(health_mod, "load", lambda path=None: cfg)
    assert main(["report", "--timeout", "0.5"]) == 2
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "megacook health: DOWN"
    assert "router: down" in out


def test_main_report_broken_config_reports_down_without_leaking(monkeypatch, capsys):
    def broken(path=None):
        raise ConfigError(f"cannot read {FAKE_PRIVATE_PATH}/{SECRET}/config.toml")

    monkeypatch.setattr(health_mod, "load", broken)
    assert main(["report", "--json"]) == 2
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["verdict"] == "down"
    assert SECRET not in out
    assert FAKE_PRIVATE_PATH not in out


@pytest.mark.parametrize("timeout", ["0", "-1", "61", "nan", "inf", "abc"])
def test_main_report_rejects_unbounded_timeout(timeout):
    with pytest.raises(SystemExit) as excinfo:
        main(["report", "--timeout", timeout])
    assert excinfo.value.code == 2


def test_module_entrypoint_report_json(tmp_path):
    # A missing config must still produce a parseable down report (exit 2),
    # proving `python3 -m megacook.health report --json` end to end.
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.health", "report", "--json",
         "--config", str(tmp_path / "missing.toml")],
        cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 2, proc.stderr
    report = json.loads(proc.stdout)
    assert report["verdict"] == "down"
    assert report["exit_code"] == 2
    assert set(report["components"]) == {"router", "autoscaler", "quota"}


def test_module_entrypoint_help_lists_report():
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.health", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "report" in proc.stdout
