"""Fail-closed alert state (#279): corrupt alerts.json must never re-fire
the external hook, planted links at the lock/state paths are refused, and
bad clock/config shapes neither crash nor lose the incident record.

Contract under test (documented in megacook/alert.py):
- read_alerts raises AlertStateError on corrupt/malformed/oversized/linked
  state; {} only when the file is genuinely absent.
- raise_alert on corrupt state or a refused lock logs an error, returns
  False, does not run the hook and leaves the state file byte-identical
  (no silent reset, so no duplicate external send).
- clear_alert on corrupt state logs and no-ops instead of crashing.
- A bad clock falls back to wall time; invalid hook/timeout config records
  the incident and skips the hook. Neither writes invalid JSON.
"""

import json
import logging
import math
import os
import stat
from pathlib import Path

import pytest

from megacook import alert as alert_mod
from megacook.alert import clear_alert, raise_alert, read_alerts

KEY = "unit-failed:x.service"


def _state(cfg) -> Path:
    path = Path(cfg["server"]["state_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _hook(cfg, monkeypatch):
    calls = []
    cfg["alert"] = {"hook": ["/bin/true"], "timeout_seconds": 5}
    monkeypatch.setattr(
        alert_mod, "run_command",
        lambda command, timeout, env=None, extra=None, hide=None: calls.append(
            {"command": command, "timeout": timeout, "extra": extra}))
    return calls


def _open_incident(cfg, monkeypatch):
    calls = _hook(cfg, monkeypatch)
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is True
    assert len(calls) == 1
    return calls


CORRUPT = [
    "{not json",
    '{"k": {"open": true, "at": 1.0, "message": "m"}',          # truncated
    '["not", "a", "dict"]',
    '"just a string"',
    "123",
    "",                                                          # empty file
    '{"k": {"open": true, "at": 1.0, "message": "m"},'
    ' "k": {"open": false, "at": 2.0, "message": "n"}}',         # duplicate key
    '{"k": {"open": true, "at": NaN, "message": "m"}}',          # NaN constant
    '{"k": {"open": true, "at": Infinity, "message": "m"}}',
    '{"k": {"open": "false", "at": 1.0, "message": "m"}}',       # truthy string
    '{"k": {"open": 1, "at": 1.0, "message": "m"}}',
    '{"k": {"open": true, "at": "123", "message": "m"}}',
    '{"k": {"open": true, "at": true, "message": "m"}}',
    '{"k": {"open": true, "at": -5, "message": "m"}}',
    '{"k": {"open": true, "at": 1.0, "message": 42}}',
    '{"k": {"open": true}}',                                     # missing fields
    '{"k": true}',                                               # record not a dict
    '{"k": null}',
]


@pytest.mark.parametrize("payload", CORRUPT)
def test_corrupt_state_never_refires_hook(cfg, monkeypatch, caplog, payload):
    calls = _open_incident(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    path.write_text(payload)
    with caplog.at_level(logging.ERROR, logger="megacook"):
        assert raise_alert(cfg, KEY, "boom again", clock=lambda: 456.0) is False
    assert len(calls) == 1, "corrupt state re-fired the external hook"
    assert path.read_text() == payload, "corrupt state was silently reset"
    assert "alert" in caplog.text.lower()
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)
    # clear must not crash and must not touch the corrupt file either.
    clear_alert(cfg, KEY)
    assert path.read_text() == payload


def test_oversized_state_fails_closed(cfg, monkeypatch):
    calls = _open_incident(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    payload = json.dumps({KEY: {"open": True, "at": 1.0,
                                 "message": "x" * (1024 * 1024 + 64)}})
    path.write_text(payload)
    assert raise_alert(cfg, KEY, "again", clock=lambda: 456.0) is False
    assert len(calls) == 1
    assert path.read_text() == payload
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)


def test_symlinked_state_refused(cfg, monkeypatch, tmp_path):
    calls = _open_incident(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    target = tmp_path / "elsewhere.json"
    target.write_text(path.read_text())
    path.unlink()
    path.symlink_to(target)
    before = target.read_bytes()
    assert raise_alert(cfg, KEY, "again", clock=lambda: 456.0) is False
    assert len(calls) == 1
    assert target.read_bytes() == before
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)


def test_hardlinked_state_refused(cfg, monkeypatch):
    calls = _open_incident(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    os.link(path, _state(cfg) / "alerts-alias.json")
    assert raise_alert(cfg, KEY, "again", clock=lambda: 456.0) is False
    assert len(calls) == 1
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_planted_lock_refused(cfg, monkeypatch, tmp_path, kind):
    calls = _hook(cfg, monkeypatch)
    lock = _state(cfg) / "alerts.lock"
    target = tmp_path / "victim"
    target.write_text("victim")
    target.chmod(0o644)
    if kind == "symlink":
        lock.symlink_to(target)
    elif kind == "hardlink":
        os.link(target, lock)
    else:
        os.mkfifo(lock)
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is False
    assert calls == []
    assert not (_state(cfg) / "alerts.json").exists()
    assert target.read_text() == "victim"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644, "foreign file chmodded"
    clear_alert(cfg, KEY)  # must not crash


@pytest.mark.parametrize("bad_clock", [
    lambda: float("nan"), lambda: float("inf"), lambda: float("-inf"),
    lambda: True, lambda: "123", lambda: -1.0, lambda: None,
])
def test_bad_clock_falls_back_without_invalid_json(cfg, monkeypatch, bad_clock):
    calls = _hook(cfg, monkeypatch)
    assert raise_alert(cfg, KEY, "boom", clock=bad_clock) is True
    assert len(calls) == 1
    raw = (_state(cfg) / "alerts.json").read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    record = json.loads(raw)[KEY]
    assert record["open"] is True
    assert isinstance(record["at"], (int, float))
    assert math.isfinite(record["at"]) and record["at"] > 0
    # Dedupe still works after the fallback.
    assert raise_alert(cfg, KEY, "again", clock=bad_clock) is False
    assert len(calls) == 1


def test_raising_clock_falls_back(cfg, monkeypatch):
    calls = _hook(cfg, monkeypatch)

    def boom():
        raise RuntimeError("clock broken")

    assert raise_alert(cfg, KEY, "boom", clock=boom) is True
    assert len(calls) == 1
    assert read_alerts(cfg)[KEY]["open"] is True


@pytest.mark.parametrize("alert_cfg", [
    "not-a-dict", 42, ["/bin/true"],
    {"hook": 123, "timeout_seconds": 5},
    {"hook": ["/bin/true", 5], "timeout_seconds": 5},
    {"hook": {"cmd": "/bin/true"}, "timeout_seconds": 5},
    {"hook": ["/bin/true"], "timeout_seconds": float("nan")},
    {"hook": ["/bin/true"], "timeout_seconds": float("inf")},
    {"hook": ["/bin/true"], "timeout_seconds": 0},
    {"hook": ["/bin/true"], "timeout_seconds": -3},
    {"hook": ["/bin/true"], "timeout_seconds": "15"},
    {"hook": ["/bin/true"], "timeout_seconds": True},
])
def test_invalid_alert_config_records_incident_skips_hook(cfg, monkeypatch, alert_cfg):
    calls = []
    monkeypatch.setattr(
        alert_mod, "run_command",
        lambda *a, **k: calls.append(a))
    cfg["alert"] = alert_cfg
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is True
    assert calls == [], "hook ran despite invalid alert config"
    record = read_alerts(cfg)[KEY]
    assert record == {"open": True, "at": 123.0, "message": "boom"}


@pytest.mark.parametrize("key,message", [(None, "m"), (42, "m"), ("", "m"),
                                         ("k", None), ("k", 42)])
def test_non_string_key_or_message_refused(cfg, monkeypatch, key, message):
    calls = _hook(cfg, monkeypatch)
    assert raise_alert(cfg, key, message, clock=lambda: 123.0) is False
    assert calls == []
    assert not (_state(cfg) / "alerts.json").exists()


def test_well_formed_behaviour_unchanged(cfg, monkeypatch):
    calls = _open_incident(cfg, monkeypatch)
    assert calls[0]["extra"]["MEGACOOK_IDEMPOTENCY_KEY"] == f"alert:{KEY}:123.0"
    assert raise_alert(cfg, KEY, "dup", clock=lambda: 124.0) is False
    assert len(calls) == 1
    clear_alert(cfg, KEY)
    assert read_alerts(cfg)[KEY] == {"open": False, "at": 123.0, "message": "boom"}
    assert raise_alert(cfg, KEY, "new incident", clock=lambda: 200.0) is True
    assert len(calls) == 2
    assert calls[1]["extra"]["MEGACOOK_IDEMPOTENCY_KEY"] == f"alert:{KEY}:200.0"
    for name in ("alerts.json", "alerts.lock"):
        mode = stat.S_IMODE((_state(cfg) / name).stat().st_mode)
        assert mode == 0o600, (name, oct(mode))


def test_extra_record_fields_tolerated_and_preserved(cfg, monkeypatch):
    _hook(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    path.write_text(json.dumps(
        {KEY: {"open": True, "at": 1.0, "message": "m", "future": [1, 2]}}))
    assert raise_alert(cfg, KEY, "dup", clock=lambda: 2.0) is False
    clear_alert(cfg, KEY)
    assert read_alerts(cfg)[KEY]["future"] == [1, 2]
    assert read_alerts(cfg)[KEY]["open"] is False


def test_missing_state_is_empty_not_corrupt(cfg):
    assert read_alerts(cfg) == {}
    clear_alert(cfg, KEY)  # no-op, no crash
