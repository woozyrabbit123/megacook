"""check_router must fail closed (report down, never raise or buffer
unbounded) on bad timeout/port/payload/redirect -- issue #276."""
from __future__ import annotations

import copy
import io
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook import health as health_mod
from megacook.health import check_router


def _forbid_opener(monkeypatch):
    calls = []

    def build(*args, **kwargs):
        calls.append(args)
        raise AssertionError("opener must not be built for invalid input")

    monkeypatch.setattr(health_mod.urllib.request, "build_opener", build)
    return calls


def _patch_payload(monkeypatch, payload):
    seen = {}

    class Resp(io.BytesIO):
        def read(self, n=-1):
            seen["read_size"] = n
            return super().read(n)

    def fake_open(url, timeout=None):
        seen["url"] = url
        seen["timeout"] = timeout
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        return Resp(data)

    opener = type("Opener", (), {"open": staticmethod(fake_open)})()
    monkeypatch.setattr(health_mod.urllib.request, "build_opener",
                        lambda *a, **k: opener)
    return seen


@pytest.mark.parametrize("timeout", [
    float("nan"), float("inf"), float("-inf"), -1, 0, True, False,
    "x", "2", None.__class__, [], {}, 10 ** 9, 61, 3600,
])
def test_invalid_timeout_reports_down_without_socket(monkeypatch, cfg, timeout):
    calls = _forbid_opener(monkeypatch)
    result = check_router(cfg, timeout=timeout)
    assert result["ok"] is False
    assert result["status"] == "down"
    assert calls == []


@pytest.mark.parametrize("timeout", [float("nan"), "x", -5, True])
def test_invalid_config_timeout_reports_down(monkeypatch, cfg, timeout):
    clone = copy.deepcopy(cfg)
    clone["health"] = {"router_timeout_seconds": timeout}
    _forbid_opener(monkeypatch)
    assert check_router(clone)["ok"] is False


@pytest.mark.parametrize("port", [
    None, "8788", 0, -1, 65536, 10 ** 9, True, False, 8788.0, float("nan"),
    "80@evil.example", "80/health", " 8788", [], {},
])
def test_invalid_port_reports_down_without_socket(monkeypatch, cfg, port):
    clone = copy.deepcopy(cfg)
    clone["server"]["port"] = port
    calls = _forbid_opener(monkeypatch)
    result = check_router(clone, timeout=1)
    assert result["ok"] is False
    assert result["status"] == "down"
    assert calls == []


@pytest.mark.parametrize("bad_cfg", [
    None, [], "cfg", {}, {"server": None}, {"server": {}},
    {"server": {"port": 8788}, "health": "nope"},
    {"server": {"port": 8788}, "health": []},
])
def test_malformed_cfg_reports_down(monkeypatch, bad_cfg):
    _forbid_opener(monkeypatch)
    result = check_router(bad_cfg, timeout=1)
    assert result["ok"] is False
    assert result["status"] == "down"


def test_healthy_payload_and_loopback_url(monkeypatch, cfg):
    clone = copy.deepcopy(cfg)
    clone["server"]["port"] = 8788
    seen = _patch_payload(monkeypatch, {"status": "ok", "free_only": True})
    assert check_router(clone, timeout=2) == {"ok": True, "status": "ok"}
    assert seen["url"] == "http://127.0.0.1:8788/health"
    assert seen["timeout"] == 2
    assert 0 < seen["read_size"] <= health_mod.MAX_HEALTH_BYTES + 1


@pytest.mark.parametrize("payload", [
    {"status": "ok"},
    {"status": "ok", "free_only": False},
    {"status": "ok", "free_only": 1},
    {"status": "OK", "free_only": True},
    b"",
    b"not-json",
    b"\xff\xfe{}",
    b'{"status":"ok","free_only":true} trailing',
])
def test_bad_payloads_report_down(monkeypatch, cfg, payload):
    _patch_payload(monkeypatch, payload)
    result = check_router(cfg, timeout=1)
    assert result["ok"] is False
    assert result["status"] == "down"


def test_oversized_payload_reports_down_and_read_is_capped(monkeypatch, cfg):
    body = json.dumps({"status": "ok", "free_only": True,
                       "pad": "x" * (health_mod.MAX_HEALTH_BYTES + 100)}).encode()
    assert len(body) > health_mod.MAX_HEALTH_BYTES
    seen = _patch_payload(monkeypatch, body)
    result = check_router(cfg, timeout=1)
    assert result["ok"] is False
    assert result["status"] == "down"
    assert seen["read_size"] == health_mod.MAX_HEALTH_BYTES + 1


def test_redirect_is_not_followed_off_loopback(cfg):
    hits = {"target": 0}

    class Target(BaseHTTPRequestHandler):
        def do_GET(self):
            hits["target"] += 1
            body = b'{"status":"ok","free_only":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), Target)
    target_port = target.server_address[1]

    class Redirector(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/health")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    redirector = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
    threads = [threading.Thread(target=s.serve_forever, daemon=True)
               for s in (target, redirector)]
    for t in threads:
        t.start()
    try:
        clone = copy.deepcopy(cfg)
        clone["server"]["port"] = redirector.server_address[1]
        result = check_router(clone, timeout=2)
    finally:
        for s in (redirector, target):
            s.shutdown()
            s.server_close()
    assert result["ok"] is False
    assert result["status"] == "down"
    assert hits["target"] == 0


def test_boundary_timeout_and_port_accepted(monkeypatch, cfg):
    clone = copy.deepcopy(cfg)
    clone["server"]["port"] = 65535
    _patch_payload(monkeypatch, {"status": "ok", "free_only": True})
    assert check_router(clone, timeout=health_mod.MAX_ROUTER_TIMEOUT_SECONDS)["ok"]
    clone["server"]["port"] = 1
    assert check_router(clone, timeout=0.001)["ok"]
    assert math.isfinite(health_mod.MAX_ROUTER_TIMEOUT_SECONDS)
