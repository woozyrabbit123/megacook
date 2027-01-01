"""Alert fail-closed contract, numeric/recursion edges.

``math.isfinite`` raises ``OverflowError`` on ints too large to convert to
float, so a huge-int ``at`` in alerts.json, a huge-int clock reading, or a
huge-int ``timeout_seconds`` used to crash ``raise_alert``/``read_alerts``
with a raw exception instead of following the documented contract
(suppress + leave state untouched / fall back to wall time / record the
incident and skip the hook).  Deeply nested JSON likewise escaped as
``RecursionError`` instead of ``AlertStateError``.  A finite timeout above
the hook cap was only rejected by ``run_command`` *after* the sendguard
reservation was burned, so it must be refused as invalid config up front.
"""

import json
import math
from pathlib import Path

import pytest

from megacook import alert as alert_mod
from megacook.alert import clear_alert, raise_alert, read_alerts

KEY = "unit-failed:x.service"
HUGE = 10 ** 400


def _state(cfg) -> Path:
    path = Path(cfg["server"]["state_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _hook(cfg, monkeypatch, timeout=5):
    calls = []
    cfg["alert"] = {"hook": ["/bin/true"], "timeout_seconds": timeout}
    monkeypatch.setattr(
        alert_mod, "run_command",
        lambda command, timeout, env=None, extra=None, hide=None: calls.append(
            {"command": command, "timeout": timeout, "extra": extra}))
    return calls


@pytest.mark.parametrize("payload", [
    # at is an int too large to convert to float (still well under the
    # 1 MiB cap): math.isfinite(at) raises OverflowError on it.
    '{"k": {"open": true, "at": 1' + "0" * 400 + ', "message": "m"}}',
    '{"k": {"open": true, "at": -1' + "0" * 400 + ', "message": "m"}}',
    # Deeply nested extra field: json.loads raises RecursionError.
    '{"k": {"open": true, "at": 1.0, "message": "m", "future": '
    + "[" * 10000 + "]" * 10000 + "}}",
    "[" * 10000 + "]" * 10000,
])
def test_unreadable_state_fails_closed_not_raw_crash(cfg, monkeypatch, payload):
    calls = _hook(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    path.write_text(payload)
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is False
    assert calls == [], "hook ran despite untrustworthy dedupe state"
    assert path.read_text() == payload, "state was silently reset"
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)
    clear_alert(cfg, KEY)  # must not crash
    assert path.read_text() == payload


@pytest.mark.parametrize("bad_clock", [lambda: HUGE, lambda: -HUGE])
def test_huge_int_clock_falls_back_to_wall_time(cfg, monkeypatch, bad_clock):
    calls = _hook(cfg, monkeypatch)
    assert raise_alert(cfg, KEY, "boom", clock=bad_clock) is True
    assert len(calls) == 1
    record = read_alerts(cfg)[KEY]
    assert record["open"] is True
    assert math.isfinite(record["at"]) and record["at"] > 0
    # Dedupe still works after the fallback.
    assert raise_alert(cfg, KEY, "again", clock=bad_clock) is False
    assert len(calls) == 1


@pytest.mark.parametrize("timeout", [HUGE, -HUGE, 3601, 1e308])
def test_unusable_timeout_records_incident_skips_hook(cfg, monkeypatch, timeout):
    calls = _hook(cfg, monkeypatch, timeout=timeout)
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is True
    assert calls == [], "hook ran despite unusable timeout config"
    assert read_alerts(cfg)[KEY] == {"open": True, "at": 123.0, "message": "boom"}


def test_timeout_at_hook_cap_still_runs(cfg, monkeypatch):
    calls = _hook(cfg, monkeypatch, timeout=3600)
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is True
    assert len(calls) == 1
    assert calls[0]["timeout"] == 3600


def test_large_but_valid_timestamp_still_dedupes(cfg, monkeypatch):
    calls = _hook(cfg, monkeypatch)
    path = _state(cfg) / "alerts.json"
    path.write_text(json.dumps(
        {KEY: {"open": True, "at": 4102444800, "message": "m"}}))
    assert raise_alert(cfg, KEY, "dup", clock=lambda: 2.0) is False
    assert calls == []
    assert read_alerts(cfg)[KEY]["at"] == 4102444800


@pytest.mark.parametrize("extra", ["1e999", "-1e999", "[1e999]", '{"x": 1e999}'])
def test_overflow_float_extra_field_fails_closed(cfg, monkeypatch, extra):
    # 1e999 parses to inf without touching parse_constant; preserved in an
    # extra record field it used to crash the next rewrite (raise for a
    # different incident, or clear of the open record) with a raw
    # ValueError from json.dumps(allow_nan=False).
    calls = _hook(cfg, monkeypatch)
    payload = ('{"k": {"open": true, "at": 1.0, "message": "m", '
               f'"future": {extra}}}}}')
    path = _state(cfg) / "alerts.json"
    path.write_text(payload)
    with pytest.raises(alert_mod.AlertStateError):
        read_alerts(cfg)
    assert raise_alert(cfg, KEY, "boom", clock=lambda: 123.0) is False
    assert calls == [], "hook ran despite untrustworthy dedupe state"
    assert path.read_text() == payload, "state was not byte-identical"
    clear_alert(cfg, "k")  # open record carrying the extra: must not crash
    assert path.read_text() == payload
