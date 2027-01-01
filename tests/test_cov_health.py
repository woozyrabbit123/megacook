"""Behavioural coverage tests for megacook.health edge paths.

Covers unexpected router payloads, invalid autoscaler state, missing/empty/
unmarked/error quota states and local_health with no store.
"""
from __future__ import annotations

import copy
import io
import json

import pytest

from megacook import health as health_mod
from megacook.health import check_autoscaler, check_quota, check_router, local_health
from megacook.store import MARKER, QuotaStateError, Store


def _patch_opener(monkeypatch, payload):
    def fake_open(url, timeout=None):
        if isinstance(payload, bytes):
            return io.BytesIO(payload)
        return io.BytesIO(json.dumps(payload).encode())

    opener = type("Opener", (), {"open": staticmethod(fake_open)})()
    monkeypatch.setattr(health_mod.urllib.request, "build_opener",
                        lambda *args, **kwargs: opener)


def _cfg_with_state_dir(cfg, tmp_path, name):
    clone = copy.deepcopy(cfg)
    clone["server"]["state_dir"] = str(tmp_path / name)
    return clone


def test_check_router_rejects_unexpected_payloads(monkeypatch, cfg):
    _patch_opener(monkeypatch, {"status": "ok", "free_only": False})
    assert check_router(cfg, timeout=1) == {
        "ok": False, "status": "down", "error": "unexpected health payload"}

    _patch_opener(monkeypatch, [1, 2])
    assert check_router(cfg, timeout=1)["error"] == "unexpected health payload"

    _patch_opener(monkeypatch, b"not-json")
    assert check_router(cfg, timeout=1) == {
        "ok": False, "status": "down", "error": "JSONDecodeError"}


def test_check_router_accepts_expected_payload(monkeypatch, cfg):
    _patch_opener(monkeypatch, {"status": "ok", "free_only": True})
    assert check_router(cfg, timeout=1) == {"ok": True, "status": "ok"}


@pytest.mark.parametrize("raw", [
    "not json",
    "[1, 2]",
    json.dumps({"other": 1}),
    json.dumps({"timestamp": "not-a-number"}),
])
def test_check_autoscaler_reports_invalid_state(cfg, store, raw):
    store.set_state("autoscaler", raw)
    assert check_autoscaler(cfg, store, now=1000.0) == {"ok": False, "status": "invalid"}


def test_check_quota_missing_and_empty_database(cfg, store):
    store.path.unlink()
    assert check_quota(cfg, store) == {"ok": False, "status": "missing"}

    store.path.touch()
    assert check_quota(cfg, store) == {"ok": False, "status": "missing"}


def test_check_quota_unmarked_database(cfg, tmp_path):
    state_cfg = _cfg_with_state_dir(cfg, tmp_path, "unmarked")
    store = Store(state_cfg)
    marker = store.path.parent / MARKER
    assert marker.exists()
    marker.unlink()
    assert check_quota(state_cfg, store) == {"ok": False, "status": "unmarked"}


@pytest.mark.parametrize("error", [QuotaStateError, OSError])
def test_check_quota_reports_state_read_errors(cfg, tmp_path, monkeypatch, error):
    state_cfg = _cfg_with_state_dir(cfg, tmp_path, error.__name__)
    store = Store(state_cfg)

    def boom(key):
        raise error("unreadable")

    monkeypatch.setattr(store, "get_state", boom)
    assert check_quota(state_cfg, store) == {
        "ok": False, "status": "error", "error": error.__name__}


def test_check_quota_reports_store_construction_error(cfg, tmp_path, monkeypatch):
    state_cfg = _cfg_with_state_dir(cfg, tmp_path, "store-error")

    def broken_store(cfg_arg):
        raise QuotaStateError("corrupt")

    monkeypatch.setattr(health_mod, "Store", broken_store)
    assert check_quota(state_cfg) == {
        "ok": False, "status": "error", "error": "QuotaStateError"}


def test_local_health_without_store_reports_unavailable_autoscaler(cfg, tmp_path, monkeypatch):
    state_cfg = _cfg_with_state_dir(cfg, tmp_path, "no-store")
    monkeypatch.setattr(health_mod, "check_router",
                        lambda cfg_arg: {"ok": True, "status": "ok"})
    report = local_health(state_cfg, store=None, now=1000.0)
    assert report["quota"] == {"ok": True, "status": "ok"}
    assert report["router"] == {"ok": True, "status": "ok"}
    assert report["autoscaler"] == {"ok": False, "status": "unavailable"}
    assert report["ok"] is False
