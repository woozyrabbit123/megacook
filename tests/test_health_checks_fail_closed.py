"""Health checks must report not-ok, never raise, on untrustworthy inputs.

check_router already honours that contract; check_autoscaler/check_quota
(and therefore local_health and the autoscaler watchdog lambda in cli.py)
crashed on a corrupt store, a malformed config shape, or a bool/string
clock or staleness threshold -- exactly the states a health probe exists
to report.  A bool threshold also silently became 1 second.
"""
from __future__ import annotations

import json

import pytest

from megacook import health as health_mod
from megacook.health import check_autoscaler, check_quota, local_health
from megacook.store import QuotaStateError

FRESH = json.dumps({"timestamp": 1000})
INVALID = {"ok": False, "status": "invalid"}


class _Store:
    def __init__(self, raw=FRESH, exc=None):
        self.raw = raw
        self.exc = exc

    def get_state(self, key):
        if self.exc is not None:
            raise self.exc
        return self.raw


@pytest.mark.parametrize("bad_cfg", [None, "cfg", [], {"health": None},
                                     {"health": "x"}, {"health": []}])
def test_check_autoscaler_malformed_config_reports_invalid(bad_cfg):
    assert check_autoscaler(bad_cfg, _Store(), now=1000.0) == INVALID


@pytest.mark.parametrize("exc", [QuotaStateError("corrupt"), OSError("io")])
def test_check_autoscaler_unreadable_store_reports_invalid(exc):
    assert check_autoscaler({}, _Store(exc=exc), now=1000.0) == INVALID


def test_check_autoscaler_missing_store_reports_invalid():
    assert check_autoscaler({}, None, now=1000.0) == INVALID
    assert check_autoscaler({}, object(), now=1000.0) == INVALID


@pytest.mark.parametrize("stale", [True, False, "180", None, [180]])
def test_check_autoscaler_non_numeric_threshold_reports_invalid(stale):
    cfg = {"health": {"autoscaler_stale_seconds": stale}}
    assert check_autoscaler(cfg, _Store(), now=1000.0) == INVALID


@pytest.mark.parametrize("now", [True, "1000", None.__class__, [1000]])
def test_check_autoscaler_non_numeric_clock_reports_invalid(now):
    # now=None means "use time.time()" and stays valid; other shapes do not.
    assert check_autoscaler({}, _Store(), now=now) == INVALID


def test_check_autoscaler_still_reports_fresh_stale_missing():
    assert check_autoscaler({}, _Store(), now=1000.0) == {
        "ok": True, "status": "ok", "age_seconds": 0.0}
    assert check_autoscaler({}, _Store(), now=1181.0)["status"] == "stale"
    assert check_autoscaler({}, _Store(raw=None), now=1000.0) == {
        "ok": False, "status": "missing"}
    cfg = {"health": {"autoscaler_stale_seconds": 0}}
    assert check_autoscaler(cfg, _Store(), now=1000.0)["ok"] is True


@pytest.mark.parametrize("bad_cfg", [None, "cfg", [], {}])
def test_check_quota_malformed_config_reports_error(bad_cfg):
    result = check_quota(bad_cfg)
    assert result["ok"] is False
    assert result["status"] == "error"
    # Type name only: the config error text can carry local paths.
    assert set(result) == {"ok", "status", "error"}


def test_local_health_malformed_config_reports_not_ok(monkeypatch):
    monkeypatch.setattr(health_mod, "check_router",
                        lambda cfg: {"ok": False, "status": "down",
                                     "error": "invalid config"})
    report = local_health(None)
    assert report["ok"] is False
    assert report["quota"]["ok"] is False
    assert report["autoscaler"] == {"ok": False, "status": "unavailable"}
