"""Read-only /v1/status dashboard endpoint."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from megacook import server as server_module
from megacook.router import RequestError
from megacook.server import make_server

OR = "recursive/flint-v1.1:free"


def req(model="auto"):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


@pytest.fixture
def local_server(router):
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join()


def call(base, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    reqq = urllib.request.Request(base + path, data=data, headers=h)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(reqq, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_v1_status_has_providers_models_workers_cooldowns_and_errors(cfg, router, store,
                                                                     upstream, local_server, clock):
    only(cfg, "openrouter")
    cfg["retry"]["enabled"] = False  # this pins cooldown/status reporting, not the retry path
    # a 500 -> provider cooldown + an error line
    upstream.responses["openrouter"] = [{"status": 500}]
    with pytest.raises(RequestError):
        router.complete(req())
    clock.advance(5)
    # a 429 -> model cooldown + rate_limits row
    upstream.responses["openrouter"] = [{"status": 429}]
    with pytest.raises(RequestError):
        router.complete(req())
    store.set_state("autoscaler", json.dumps({
        "timestamp": clock.now, "dry_run": True, "queue_depth": 7,
        "current_workers": 2, "target_workers": 3, "status": "ok"}))

    status, data = call(local_server, "/v1/status")
    assert status == 200
    d = json.loads(data)
    assert d["object"] == "megacook.status" and d["free_only"] is True
    assert d["time"] == clock.now

    p = d["providers"]["openrouter"]
    assert p["enabled"] is True and p["configured"] is True
    assert p["models"] == ["openrouter/" + OR]
    assert "provider:openrouter" in p["buckets"]
    assert p["rate_limits_today"] == 1
    assert p["last_rate_limited_at"] == clock.now
    assert d["providers"]["gemini"] == {"enabled": False}

    m = d["models"][0]
    assert m["model"] == "openrouter/" + OR
    assert m["configured"] is True
    assert m["available"] is False
    assert m["cooling_until"] == clock.now + 2.0
    assert m["last_error"]["error"]

    assert d["workers"] == {"current": 2, "target": 3, "queue_depth": 7, "dry_run": True,
                            "status": "ok", "last_tick": clock.now}
    assert d["queue_depth"] == 7
    assert d["cooldowns"] == {"openrouter/" + OR: clock.now + 2.0}
    assert d["rate_limits"]["total"] == 1
    assert d["last_errors"][0]["model"] == "openrouter/" + OR
    assert d["last_errors"][0]["error"]
    assert len(d["last_errors"]) >= 1
    assert d["paid"]["model"] is None
    assert d["paid"]["spent_today_usd"] == 0
    assert d["paid"]["spent_lifetime_usd"] == 0

    # No credentials anywhere in the payload.
    assert b"test-openrouter" not in data and b"test-gemini" not in data
    assert b"Authorization" not in data and b"Bearer" not in data


def test_v1_status_is_read_only(cfg, router, store, local_server, clock):
    before = store.quota_snapshot()
    s1, d1 = call(local_server, "/v1/status")
    s2, d2 = call(local_server, "/v1/status")
    assert s1 == s2 == 200
    assert json.loads(d1) == json.loads(d2)  # same clock, same data
    assert store.quota_snapshot() == before
    # A POST is not allowed.
    code, _ = call(local_server, "/v1/status", body={"x": 1})
    assert code == 404
    assert router.stats()["models"]  # still healthy after the reads


def test_v1_status_without_autoscaler_tick(cfg, router, local_server, clock):
    only(cfg, "gemini")
    status, data = call(local_server, "/v1/status")
    d = json.loads(data)
    assert status == 200
    assert d["workers"]["status"] == "autoscaler_not_ticked"
    assert d["queue_depth"] is None
    assert d["cooldowns"] == {}
    assert d["models"][0]["provider"] == "gemini"


def test_v1_status_tokens_free_vs_paid_split(cfg, router, store, local_server):
    only(cfg, "openrouter")
    store.record("openrouter", OR, True, 1.0,
                 usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                        "reasoning_tokens": 0, "cached_tokens": 400})
    # a failed attempt with a usage block: counted in requests/failed, never in the token sums
    store.record("openrouter", OR, False, 1.0, "HTTP 500",
                 usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
    # one model configured paid = true: its rows are reported as the paid half
    cfg["providers"]["openrouter"]["models"].append(
        {"id": "paid/brain", "rpm": 5, "daily": 10, "max_output_tokens": 256,
         "paid": True, "enabled": True})
    store.record("openrouter", "paid/brain", True, 1.0,
                 usage={"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340,
                        "reasoning_tokens": 30, "cached_tokens": 0})

    status, data = call(local_server, "/v1/status")
    assert status == 200
    t = json.loads(data)["tokens"]
    assert t["total"] == 460 and t["prompt"] == 400 and t["completion"] == 60
    assert t["reasoning"] == 30 and t["cached"] == 400
    assert t["requests"] == 3 and t["successful"] == 2 and t["failed"] == 1
    assert t["no_usage"] == 0
    assert t["free"] == {"tokens": 120, "requests": 2, "successful": 1}
    assert t["paid"] == {"tokens": 340, "requests": 1, "successful": 1,
                         "models": ["openrouter/paid/brain"]}
    assert t["total"] == t["free"]["tokens"] + t["paid"]["tokens"]
    assert t["requests"] == t["free"]["requests"] + t["paid"]["requests"]


def test_v1_status_tokens_free_only_router_has_zero_paid(cfg, router, store, local_server):
    only(cfg, "openrouter")
    store.record("openrouter", OR, True, 1.0,
                 usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    status, data = call(local_server, "/v1/status")
    d = json.loads(data)
    assert status == 200
    t = d["tokens"]
    assert t["total"] == 15 and t["free"]["tokens"] == 15
    assert t["paid"] == {"tokens": 0, "requests": 0, "successful": 0, "models": []}
    assert d["paid"]["model"] is None
    assert d["paid"]["spent_today_usd"] == 0
    assert d["paid"]["spent_lifetime_usd"] == 0


def test_dashboard_page_is_served_and_self_contained(cfg, router, local_server):
    only(cfg, "openrouter")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    reqq = urllib.request.Request(local_server + "/dashboard")
    with opener.open(reqq, timeout=5) as r:
        assert r.status == 200
        assert r.headers.get("Content-Type") == "text/html; charset=utf-8"
        assert r.headers.get("X-Content-Type-Options") == "nosniff"
        assert "script-src" in (r.headers.get("Content-Security-Policy") or "")
        html = r.read().decode("utf-8")
    assert "<title>megacook" in html
    # the page draws every number the status payload carries, from /v1/status only
    for needle in ('"/v1/status"', 'id="k-workers"', 'id="k-queue"', 'id="k-tokens"',
                   'id="k-free"', 'id="k-paid"', 'id="k-fail"', 'id="split-bar"',
                   'id="errors-list"', 'id="providers-body"', 'id="models-body"'):
        assert needle in html
    # self-contained: no external assets of any kind (a data: favicon link is fine)
    assert "<script src" not in html
    assert '<link rel="stylesheet"' not in html
    assert "http://" not in html and "https://" not in html


def test_dashboard_route_is_get_only_and_guarded(cfg, router, local_server):
    code, _ = call(local_server, "/dashboard", body={"x": 1})   # POST
    assert code == 404
    code, _ = call(local_server, "/dashboard",
                   headers={"Origin": "http://evil.example"})
    assert code == 403


def test_dashboard_missing_file_is_404(cfg, router, local_server, monkeypatch):
    monkeypatch.setattr(server_module, "DASHBOARD_FILE", "/nonexistent/dashboard.html")
    code, data = call(local_server, "/dashboard")
    assert code == 404
    assert json.loads(data)["error"]["code"] == "not_found"
