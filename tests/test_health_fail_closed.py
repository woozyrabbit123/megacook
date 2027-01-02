"""Health verdicts must fail closed, never raise -- issue #360.

check_router already reports down on malformed config, but
check_autoscaler/check_quota/local_health raised on malformed cfg, a
raising store, and deep/duplicate-key/oversized autoscaler state, and
check_router raised RecursionError on a deeply nested (but in-cap)
payload while accepting duplicate keys last-wins.  The watchdog health
callable must withhold its ping on any of these, not die.
"""
from __future__ import annotations

import io
import json

import pytest

from megacook import health as health_mod
from megacook.health import (
    check_autoscaler, check_quota, check_router, local_health)


class _Store:
    def __init__(self, raw=None, exc=None):
        self._raw = raw
        self._exc = exc

    def get_state(self, key):
        if self._exc is not None:
            raise self._exc
        return self._raw


FRESH = json.dumps({"timestamp": 1000.0})


@pytest.mark.parametrize("bad_cfg", [
    None, [], "cfg", 42, {"health": "nope"}, {"health": []},
    {"health": None},
])
def test_autoscaler_malformed_cfg_is_invalid_not_raise(bad_cfg):
    assert check_autoscaler(bad_cfg, _Store(FRESH), now=1000.0) == {
        "ok": False, "status": "invalid"}


@pytest.mark.parametrize("store", [
    None, object(), _Store(exc=RuntimeError("boom")),
    _Store(exc=ValueError("corrupt")), _Store(raw=123),
    _Store(raw=["timestamp"]), _Store(raw=b"\xff\xfe{}"),
])
def test_autoscaler_bad_store_is_invalid_not_raise(store):
    result = check_autoscaler({}, store, now=1000.0)
    assert result["ok"] is False
    assert result["status"] in ("invalid", "missing")


@pytest.mark.parametrize("raw", [
    "[" * 20000 + "]" * 20000,                       # RecursionError
    '{"timestamp": 0, "timestamp": 1000}',            # duplicate, last-wins
    '{"timestamp": 1000, "pad": "' + "x" * 200000 + '"}',  # oversized
    '{"timestamp": NaN}',
    '{"timestamp": "1000"}',
    '{"other": 1000}',
    '[1000]',
    'null',
])
def test_autoscaler_bad_state_is_invalid(raw):
    assert check_autoscaler({}, _Store(raw), now=1000.0) == {
        "ok": False, "status": "invalid"}


@pytest.mark.parametrize("stale", [
    True, False, "180", None, [], {}, float("nan"), float("inf"), -1,
    10 ** 12, 10 ** 400,
])
def test_autoscaler_bad_stale_threshold_is_invalid(stale):
    cfg = {"health": {"autoscaler_stale_seconds": stale}}
    assert check_autoscaler(cfg, _Store(FRESH), now=1000.0) == {
        "ok": False, "status": "invalid"}


@pytest.mark.parametrize("now", [True, "1000", None.__class__, [], {}])
def test_autoscaler_bad_now_is_invalid(now):
    assert check_autoscaler({}, _Store(FRESH), now=now) == {
        "ok": False, "status": "invalid"}


def test_autoscaler_fresh_stale_missing_unchanged():
    assert check_autoscaler({}, _Store(FRESH), now=1000.0) == {
        "ok": True, "status": "ok", "age_seconds": 0.0}
    assert check_autoscaler({}, _Store(FRESH), now=2000.0) == {
        "ok": False, "status": "stale", "age_seconds": 1000.0}
    assert check_autoscaler({}, _Store(None), now=1000.0) == {
        "ok": False, "status": "missing"}
    assert check_autoscaler({}, _Store(""), now=1000.0) == {
        "ok": False, "status": "missing"}


@pytest.mark.parametrize("bad_cfg", [None, [], "cfg", 42, {}])
def test_quota_and_local_health_malformed_cfg_never_raise(bad_cfg):
    quota = check_quota(bad_cfg)
    assert quota["ok"] is False
    report = local_health(bad_cfg)
    assert report["ok"] is False
    assert report["quota"]["ok"] is False
    assert report["router"]["ok"] is False
    assert report["autoscaler"]["ok"] is False


def test_quota_bad_store_object_never_raises(cfg):
    assert check_quota(cfg, store=object())["ok"] is False

    class Exploding:
        @property
        def path(self):
            raise RuntimeError("boom")

    assert check_quota(cfg, store=Exploding())["ok"] is False


def _patch_payload(monkeypatch, payload):
    def fake_open(url, timeout=None):
        return io.BytesIO(payload)

    opener = type("Opener", (), {"open": staticmethod(fake_open)})()
    monkeypatch.setattr(health_mod.urllib.request, "build_opener",
                        lambda *a, **k: opener)


@pytest.mark.parametrize("payload", [
    b"[" * 30000 + b"]" * 30000,  # deep nesting inside the 64 KiB cap
    b'{"status":"down","status":"ok","free_only":false,"free_only":true}',
    b'{"status":"ok","free_only":true,"free_only":true}',
])
def test_router_deep_or_duplicate_payload_reports_down(
        monkeypatch, cfg, payload):
    _patch_payload(monkeypatch, payload)
    result = check_router(cfg, timeout=1)
    assert result["ok"] is False
    assert result["status"] == "down"


def test_router_huge_int_timeout_reports_down(monkeypatch, cfg):
    def boom(*a, **k):
        raise AssertionError("opener must not be built")

    monkeypatch.setattr(health_mod.urllib.request, "build_opener", boom)
    assert check_router(cfg, timeout=10 ** 400)["ok"] is False


def test_router_healthy_payload_unchanged(monkeypatch, cfg):
    _patch_payload(monkeypatch, b'{"status":"ok","free_only":true}')
    assert check_router(cfg, timeout=1) == {"ok": True, "status": "ok"}
