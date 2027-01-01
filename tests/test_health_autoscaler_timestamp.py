"""Autoscaler health must fail closed on an untrustworthy state timestamp.

The autoscaler watchdog withholds its systemd WATCHDOG=1 ping while
check_autoscaler reports not-ok, so a hung autoscaler is restarted once its
state timestamp goes stale.  A non-finite (NaN/Infinity, which Python's json
module happily round-trips) or future timestamp made ``now - ts > stale``
False forever: health reported ok and the watchdog kept pinging.
"""
from __future__ import annotations

import json
import math

import pytest

from megacook.health import check_autoscaler


@pytest.mark.parametrize("raw", [
    '{"timestamp": NaN}',
    '{"timestamp": Infinity}',
    '{"timestamp": -Infinity}',
    json.dumps({"timestamp": True}),
    json.dumps({"timestamp": 1000.0 + 3600}),  # an hour in the future
])
def test_check_autoscaler_rejects_untrustworthy_timestamp(cfg, store, raw):
    store.set_state("autoscaler", raw)
    assert check_autoscaler(cfg, store, now=1000.0) == {
        "ok": False, "status": "invalid"}


@pytest.mark.parametrize("now,stale", [
    (math.nan, 180),
    (math.inf, 180),
    (1000.0, math.nan),
    (1000.0, math.inf),
    (1000.0, -1),
])
def test_check_autoscaler_rejects_untrustworthy_clock_or_threshold(
        cfg, store, now, stale):
    cfg["health"] = {"autoscaler_stale_seconds": stale}
    store.set_state("autoscaler", json.dumps({"timestamp": 1000.0}))
    assert check_autoscaler(cfg, store, now=now) == {
        "ok": False, "status": "invalid"}


def test_check_autoscaler_still_reports_fresh_and_stale(cfg, store):
    cfg["health"] = {"autoscaler_stale_seconds": 180}
    store.set_state("autoscaler", json.dumps({"timestamp": 1000.0}))
    assert check_autoscaler(cfg, store, now=1000.0) == {
        "ok": True, "status": "ok", "age_seconds": 0.0}
    assert check_autoscaler(cfg, store, now=1181.0) == {
        "ok": False, "status": "stale", "age_seconds": 181.0}
