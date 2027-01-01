"""Behavioural coverage for megacook.alert storage, dedupe and hook errors."""

import logging
from pathlib import Path

import pytest

from megacook import alert as alert_mod
from megacook.alert import clear_alert, raise_alert, read_alerts


def test_read_alerts_missing_corrupt_and_non_dict(cfg):
    # Contract changed in #279: corrupt state used to read as {} ("no
    # incidents"), which re-fired the external hook for an already-open
    # incident. Present-but-untrustworthy state now raises AlertStateError;
    # only a genuinely absent file reads as {}.
    assert read_alerts(cfg) == {}

    path = Path(cfg["server"]["state_dir"]) / "alerts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)

    path.write_text('["not", "a", "dict"]')
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)

    # Records must carry the full schema raise_alert writes.
    path.write_text('{"k": {"open": true}}')
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)

    path.write_text('{"k": {"open": true, "at": 1.0, "message": "m"}}')
    assert read_alerts(cfg)["k"]["open"] is True


def test_write_failure_cleans_temp_file_and_releases_lock(cfg, monkeypatch):
    def boom(src, dst):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(alert_mod.os, "replace", boom)
        with pytest.raises(OSError, match="disk full"):
            raise_alert(cfg, "unit-failed:x.service", "failed")
    state_dir = Path(cfg["server"]["state_dir"])
    assert not list(state_dir.glob(".alerts.*.tmp"))
    assert not (state_dir / "alerts.json").exists()

    # The lock was released: the next raise succeeds and records the alert.
    assert raise_alert(cfg, "unit-failed:x.service", "failed") is True
    assert read_alerts(cfg)["unit-failed:x.service"]["open"] is True


def test_write_failure_survives_unlink_failure(cfg, monkeypatch):
    def boom_replace(src, dst):
        raise OSError("disk full")

    def boom_unlink(path):
        raise OSError("cannot unlink")

    with monkeypatch.context() as m:
        m.setattr(alert_mod.os, "replace", boom_replace)
        m.setattr(alert_mod.os, "unlink", boom_unlink)
        with pytest.raises(OSError, match="disk full"):
            raise_alert(cfg, "unit-failed:y.service", "failed")

    state_dir = Path(cfg["server"]["state_dir"])
    leftovers = list(state_dir.glob(".alerts.*.tmp"))
    assert len(leftovers) == 1
    for leftover in leftovers:
        leftover.unlink()


def test_alert_hook_failure_is_logged_and_alert_still_open(cfg, monkeypatch, caplog):
    calls = []

    def failing(command, timeout, env=None, extra=None, hide=None):
        calls.append({"command": command, "timeout": timeout, "env": env, "extra": extra, "hide": hide})
        raise RuntimeError("hook exploded")

    cfg["alert"] = {"hook": ["/bin/true"], "timeout_seconds": 7}
    monkeypatch.setattr(alert_mod, "run_command", failing)
    with caplog.at_level(logging.ERROR, logger="megacook"):
        assert raise_alert(cfg, "unit-failed:z.service", "boom", env={"A": "1"}) is True

    assert calls and calls[0]["command"] == ["/bin/true"]
    assert calls[0]["timeout"] == 7
    assert calls[0]["extra"]["MEGACOOK_ALERT_KEY"] == "unit-failed:z.service"
    assert calls[0]["extra"]["MEGACOOK_ALERT_MESSAGE"] == "boom"
    assert calls[0]["extra"]["MEGACOOK_IDEMPOTENCY_KEY"].startswith(
        "alert:unit-failed:z.service:")
    assert "OPENROUTER_API_KEY" in calls[0]["hide"]
    assert "alert hook failed (RuntimeError)" in caplog.text
    assert read_alerts(cfg)["unit-failed:z.service"]["open"] is True

    # A duplicate while open is suppressed before the hook is called again.
    assert raise_alert(cfg, "unit-failed:z.service", "boom again", env={"A": "1"}) is False
    assert len(calls) == 1
    clear_alert(cfg, "unit-failed:z.service")
    assert read_alerts(cfg)["unit-failed:z.service"]["open"] is False
