import copy
import json
import os
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.autoscaler import Autoscaler, GenericAdapter, AdapterNotConfigured, make_adapter, read_memory
from megacook.config import ConfigError, DEFAULT_TEMPLATE, validate
from megacook.router import RequestError, Router, remaining_capacity
from megacook.server import make_server
from megacook.store import Store, day_window, parse_retry_after

OR = "recursive/flint-v1.1:free"
GEMINI = "gemini-3.5-flash-lite"
GROQ = "openai/gpt-oss-20b"
GROQ2 = "openai/gpt-oss-120b"


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def rebuild(cfg, store, provider=None):
    return Store(validate(cfg), store.clock)


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def test_shared_openrouter_daily_bucket_and_restart(cfg, store, clock):
    models = cfg["providers"]["openrouter"]["models"]
    second = copy.deepcopy(models[0])
    second["id"] = "example/second:free"
    models.append(second)
    store = rebuild(cfg, store)

    for i in range(20):
        mid = OR if i % 2 == 0 else second["id"]
        assert store.consume("openrouter", mid)
    assert not store.consume("openrouter", OR)
    assert not store.consume("openrouter", second["id"])

    for i in range(30):
        if i % 20 == 0:
            clock.advance(60)
        mid = OR if i % 2 == 0 else second["id"]
        assert store.consume("openrouter", mid)
    clock.advance(61)
    restarted = Store(cfg, clock)
    assert not restarted.consume("openrouter", OR)
    assert not restarted.consume("openrouter", second["id"])
    snap = restarted.quota_snapshot()["openrouter"]["buckets"]
    assert snap["provider:openrouter"]["daily_used"] == 50

    clock.now = datetime(2026, 12, 30, tzinfo=timezone.utc).timestamp()
    assert restarted.consume("openrouter", second["id"])
    assert restarted.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"] == 1


def test_provider_and_model_rpm_buckets(cfg, store, clock):
    cfg["providers"]["openrouter"]["models"][0]["rpm"] = 2
    for _ in range(2):
        assert store.consume("openrouter", OR)
    assert not store.consume("openrouter", OR)

    cfg["providers"]["groq"]["rpm"] = 3
    cfg["providers"]["groq"]["models"][0]["daily"] = 2
    assert store.consume("groq", GROQ)
    assert store.consume("groq", GROQ)
    assert not store.consume("groq", GROQ)  # model daily limit
    assert store.consume("groq", GROQ2)
    assert not store.consume("groq", GROQ2)  # provider minute limit

    # No failed reservation partially consumed another bucket.
    snap = store.quota_snapshot()
    assert snap["groq"]["buckets"][f"model:groq/{GROQ2}"]["daily_used"] == 1
    clock.advance(60)
    assert store.consume("groq", GROQ2)
    assert not store.consume("groq", GROQ)


def test_groq_limits_are_per_model(store):
    for _ in range(10):
        assert store.consume("groq", GROQ)
    assert not store.consume("groq", GROQ)
    for _ in range(10):
        assert store.consume("groq", GROQ2)
    assert not store.consume("groq", GROQ2)


def test_concurrent_reservations_do_not_exceed_quota(cfg, store, clock):
    cfg["providers"]["gemini"]["daily"] = 7
    cfg["providers"]["gemini"]["rpm"] = 20
    cfg["providers"]["gemini"]["models"][0]["rpm"] = 20

    def take(_):
        return Store(cfg, clock).consume("gemini", GEMINI)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(take, range(20)))
    assert sum(results) == 7


def test_minute_window_never_exceeds_rpm(cfg, store, clock):
    for _ in range(20):
        assert store.consume("openrouter", OR)
    clock.advance(30)  # token bucket has partially refilled
    assert not store.consume("openrouter", OR)
    clock.advance(30)
    assert store.consume("openrouter", OR)


def test_provider_specific_daily_resets(cfg, store, clock):
    clock.now = datetime(2026, 12, 29, 7, 59, tzinfo=timezone.utc).timestamp()
    assert store.consume("gemini", "gemini-3.5-flash-lite")
    assert store.consume("groq", GROQ2)
    clock.advance(60)
    snap = store.quota_snapshot()
    assert snap["gemini"]["buckets"]["provider:gemini"]["daily_used"] == 0
    assert snap["groq"]["buckets"]["provider:groq"]["daily_used"] == 1

    start, end = day_window(clock.now, "UTC", "06:30")
    assert datetime.fromtimestamp(start, timezone.utc).hour == 6
    assert end - start == 86400

    # DST transition: Pacific day can be 23 or 25 hours.
    spring = datetime(2026, 3, 8, 12, tzinfo=timezone.utc).timestamp()
    a, b = day_window(spring, "America/Los_Angeles")
    assert b - a == 23 * 3600


def test_cloudflare_neuron_budget(cfg, router, store, upstream):
    cf = "@cf/openai/gpt-oss-20b"
    router.complete(request("cloudflare/" + cf))
    used = store.quota_snapshot()["cloudflare"]["buckets"]["neurons:cloudflare"]["daily_used"]
    assert used > 0
    assert "/test-account/ai/v1/chat/completions" in upstream.calls[-1]["path"]
    cfg["providers"]["cloudflare"]["neurons_daily"] = int(used)
    with pytest.raises(RequestError) as e:
        router.complete(request("cloudflare/" + cf))
    assert e.value.status == 503
    assert len(upstream.calls) == 1


@pytest.mark.parametrize("status", [500, 503])
def test_backoff_and_failover(cfg, router, store, upstream, clock, status):
    only(cfg, "openrouter", "gemini")
    # Retry off: this pins the cooldown ladder after two failures on one model.
    cfg["retry"]["enabled"] = False
    cfg["providers"]["openrouter"]["models"].append({
        **cfg["providers"]["openrouter"]["models"][0], "id": "example/second:free"})
    upstream.responses["openrouter"] = [
        {"status": status, "headers": {"Retry-After": "30"}},
        {"status": status},
    ]
    selected, body = router.complete(request())
    assert selected == "gemini/" + GEMINI
    assert [c["provider"] for c in upstream.calls] == ["openrouter", "gemini"]

    cool = Store(cfg, clock).quota_snapshot()["openrouter"]["buckets"]
    assert cool["provider:openrouter"]["daily_used"] == 1
    c = store.quota_snapshot()["openrouter"]["cooldowns"]["openrouter"]
    assert c["until"] - clock.now == 30

    # Cooling survives restart and blocks the entire provider.
    clock.advance(29)
    router.complete(request())
    assert [c["provider"] for c in upstream.calls] == ["openrouter", "gemini", "gemini"]
    clock.advance(1)

    # Second failure: exponential delay, then jitter is checked separately.
    cfg["providers"]["gemini"]["enabled"] = False
    with pytest.raises(RequestError):
        router.complete(request("openrouter/" + OR))
    c = store.quota_snapshot()["openrouter"]["cooldowns"]["openrouter"]
    assert c["failures"] == 2
    assert c["until"] - clock.now == 4

    clock.advance(4)
    selected, _ = router.complete(request("openrouter/" + OR))
    assert selected == "openrouter/" + OR
    assert not store.quota_snapshot()["openrouter"]["cooldowns"]
    row = next(r for r in router.stats()["models"] if r["provider"] == "openrouter" and r["id"] == OR)
    assert row["last_error"]["error"] == f"HTTP {status}"
    assert row["requests"] == 3


def test_exponential_jitter_and_retry_dates(store, clock):
    assert store.cool("groq", random_value=0) == pytest.approx(1.5)
    assert store.cool("groq", random_value=1) == pytest.approx(5)
    assert store.cool("groq", random_value=0.5) == pytest.approx(8)
    date = format_datetime(datetime.fromtimestamp(clock.now + 90, timezone.utc), usegmt=True)
    assert parse_retry_after(date, clock.now) == 90
    assert store.cool("groq", retry_after=date) == 90
    assert parse_retry_after("nonsense", clock.now) == 0


@pytest.mark.parametrize("bad", ["openai/gpt-4o", "recursive/flint-v1.1", "openrouter/auto",
                                "example/model:free:paid", "example/model:FREE"])
def test_paid_models_rejected_in_config(cfg, bad):
    cfg["providers"]["openrouter"]["models"][0]["id"] = bad
    with pytest.raises(ConfigError):
        validate(cfg)


def test_enabled_paid_provider_refused_in_config(cfg):
    """A paid provider (Nous) is refused outright, even with a :free model id."""
    cfg["providers"]["nous"] = {
        "enabled": True,
        "base_url": "https://inference-api.nousresearch.com/v1",
        "api_key_env": "NOUS_API_KEY",
        "rpm": 5,
        "daily": 30,
        "models": [{"id": "upstage/solar-mini-4-5:free", "free": True, "rpm": 5, "daily": 30}],
    }
    with pytest.raises(ConfigError, match="paid provider refused"):
        validate(cfg)


def test_disabled_paid_provider_stanza_is_tolerated_but_never_routed(cfg, env, upstream):
    from megacook.router import Router
    cfg["providers"]["nous"] = {
        "enabled": False,
        "base_url": "https://inference-api.nousresearch.com/v1",
        "api_key_env": "NOUS_API_KEY",
        "models": [{"id": "upstage/solar-mini-4-5:free", "free": True}],
    }
    from megacook.config import validate as v
    v(cfg)  # disabled stanza is fine
    store = Store(cfg)
    router = Router(cfg, store, env=env)
    assert "nous" not in {p for p, _ in router.models()}
    with pytest.raises(RequestError) as e:
        router.complete(request("nous/upstage/solar-mini-4-5:free"))
    assert e.value.status == 400 and e.value.code == "model_not_allowed"
    assert not upstream.calls


def test_paid_provider_route_refused_even_if_cfg_bypasses_validation(cfg, env):
    """Fail closed at runtime: a paid provider enabled in an unvalidated cfg is not routed."""
    from megacook.router import Router
    cfg["providers"]["nous"] = {
        "enabled": True,
        "base_url": "https://inference-api.nousresearch.com/v1",
        "api_key_env": "NOUS_API_KEY",
        "models": [{"id": "upstage/solar-mini-4-5:free", "free": True}],
    }
    router = Router(cfg, Store(cfg), env=env)
    assert "nous" not in {p for p, _ in router.models()}
    assert not any("nous" in m["id"] for m in router.list_models()["data"])
    with pytest.raises(RequestError) as e2:
        router.resolve("nous/upstage/solar-mini-4-5:free")
    assert e2.value.code == "model_not_allowed"
    with pytest.raises(RequestError) as e3:
        router.complete(request("nous/upstage/solar-mini-4-5:free"))
    assert e3.value.code == "model_not_allowed"


def test_check_free_refuses_paid_provider_directly():
    from megacook.config import check_free
    with pytest.raises(ConfigError, match="free allowlist"):
        check_free("nous", {"id": "upstage/solar-mini-4-5:free", "free": True})


def test_request_guard(cfg, router, upstream):
    for bad in ["openai/gpt-4o", "openrouter/openai/gpt-4o", "unknown/model:free", "", None, ["auto"]]:
        with pytest.raises(RequestError) as e:
            router.complete(request(bad))
        assert e.value.status == 400
    for extra in [
        {"models": ["openai/gpt-4o"]},
        {"route": "fallback"},
        {"provider": {"order": ["paid"]}},
        {"plugins": [{"id": "web"}]},
        {"tools": [{"type": "web_search"}]},
    ]:
        with pytest.raises(RequestError):
            router.complete(request(**extra))
    assert upstream.calls == []

    # Defense in depth if an in-memory configuration is changed after loading.
    cfg["providers"]["openrouter"]["models"][0]["id"] = "openai/gpt-4o"
    with pytest.raises(ConfigError):
        router.complete(request())
    assert upstream.calls == []


@pytest.mark.parametrize("change", ["endpoint", "unmarked", "host", "duplicate"])
def test_config_rejects_unsafe_settings(cfg, change):
    if change == "endpoint":
        cfg["providers"]["groq"]["base_url"] = "https://example.com/v1"
    elif change == "unmarked":
        cfg["providers"]["gemini"]["models"][0]["free"] = False
    elif change == "host":
        cfg["server"]["host"] = "0.0.0.0"
    else:
        cfg["providers"]["openrouter2"] = copy.deepcopy(cfg["providers"]["openrouter"])
    with pytest.raises(ConfigError):
        validate(cfg)


def extra_cfg(cfg):
    cfg["extra_providers"] = {"zextra": "https://api.z.ai/api/paas/v4"}
    cfg["providers"]["zextra"] = {
        "enabled": True,
        "base_url": "https://api.z.ai/api/paas/v4",
        "api_key_env": "ZAI_API_KEY",
        "models": [{"id": "glm-4.7-flash", "free": True, "rpm": 5, "daily": 20}],
    }
    return cfg


def test_extra_provider_accepted_with_matching_base_url(cfg):
    out = validate(extra_cfg(cfg))
    p = out["providers"]["zextra"]
    assert p["base_url"] == "https://api.z.ai/api/paas/v4"
    assert p["rpm"] == 5 and p["daily"] == 20
    assert p["models"][0]["max_output_tokens"] == 2048


def test_extra_provider_trailing_slash_normalised(cfg):
    extra_cfg(cfg)
    cfg["providers"]["zextra"]["base_url"] = "https://api.z.ai/api/paas/v4/"
    assert validate(cfg)["providers"]["zextra"]["base_url"] == "https://api.z.ai/api/paas/v4"
    cfg["extra_providers"]["zextra"] = "https://api.z.ai/api/paas/v4/"
    cfg["providers"]["zextra"]["base_url"] = "https://api.z.ai/api/paas/v4"
    assert validate(cfg)["providers"]["zextra"]["base_url"] == "https://api.z.ai/api/paas/v4"


@pytest.mark.parametrize("change", ["wrong_base", "http_base", "unknown", "shadow", "not_table",
                                    "bad_name", "bad_url", "empty_url", "userinfo", "fragment", "whitespace",
                                    "backslash", "non_string", "non_string_base", "unmarked"])
def test_extra_provider_rejects_unsafe_settings(cfg, change):
    if change == "not_table":
        cfg["extra_providers"] = "https://api.z.ai/api/paas/v4"
    elif change == "shadow":
        cfg["extra_providers"] = {"openrouter": "https://api.z.ai/api/paas/v4"}
    elif change == "bad_name":
        cfg["extra_providers"] = {"Z.ai": "https://api.z.ai/api/paas/v4"}
    elif change == "bad_url":
        cfg["extra_providers"] = {"zextra": "https://api.z.ai/api/paas/v4?key=x"}
    elif change == "empty_url":
        cfg["extra_providers"] = {"zextra": "https://"}
    elif change == "userinfo":
        cfg["extra_providers"] = {"zextra": "https://user:pass@api.z.ai/api/paas/v4"}
    elif change == "fragment":
        cfg["extra_providers"] = {"zextra": "https://api.z.ai/api/paas/v4#frag"}
    elif change == "whitespace":
        cfg["extra_providers"] = {"zextra": "https://api.z.ai/api/paas v4"}
    elif change == "backslash":
        cfg["extra_providers"] = {"zextra": "https://api.z.ai/api\\paas/v4"}
    elif change == "non_string":
        cfg["extra_providers"] = {"zextra": 5}
    else:
        extra_cfg(cfg)
        if change == "wrong_base":
            cfg["providers"]["zextra"]["base_url"] = "https://api.z.ai/api/paas/v3"
        elif change == "http_base":
            cfg["extra_providers"]["zextra"] = "http://api.z.ai/api/paas/v4"
            cfg["providers"]["zextra"]["base_url"] = "http://api.z.ai/api/paas/v4"
        elif change == "unknown":
            cfg["providers"]["cohere"] = copy.deepcopy(cfg["providers"]["zextra"])
            cfg["providers"]["cohere"]["base_url"] = "https://api.cohere.ai/compatibility/v1"
        elif change == "non_string_base":
            cfg["providers"]["zextra"]["base_url"] = ["https://api.z.ai/api/paas/v4"]
        elif change == "unmarked":
            cfg["providers"]["zextra"]["models"][0]["free"] = False
    with pytest.raises(ConfigError):
        validate(cfg)


def test_extra_provider_refuses_paid_provider_name(cfg, monkeypatch):
    # The hard paid deny follows [extra_providers] too: even when a paid provider is
    # not a built-in (as once the free allowlist drops Nous from OFFICIAL), declaring
    # it as an extra must not admit it.
    from megacook import config as config_mod

    monkeypatch.delitem(config_mod.OFFICIAL, "nous", raising=False)
    extra_cfg(cfg)
    cfg["extra_providers"]["nous"] = "https://inference-api.nousresearch.com/v1"
    cfg["providers"]["nous"] = {
        "enabled": True,
        "base_url": "https://inference-api.nousresearch.com/v1",
        "api_key_env": "NOUS_API_KEY",
        "models": [{"id": "upstage/solar-mini-4-5:free", "free": True, "rpm": 5, "daily": 30}],
    }
    with pytest.raises(ConfigError, match="paid provider"):
        validate(cfg)


def test_extra_provider_routes_through_router(cfg, store, upstream, env):
    extra_cfg(cfg)
    only(cfg, "zextra")
    store = rebuild(cfg, store)
    env = {**env, "ZAI_API_KEY": "test-zai"}
    urls = []

    def transport(provider, url, payload, headers, timeout):
        urls.append(url)
        return upstream.transport(provider, url, payload, headers, timeout)

    router = Router(validate(cfg), store, transport=transport, env=env, rand=lambda: 0.5)
    selected, _ = router.complete(request("zextra/glm-4.7-flash"))
    assert selected == "zextra/glm-4.7-flash"
    assert urls == ["https://api.z.ai/api/paas/v4/chat/completions"]
    assert upstream.calls[-1]["provider"] == "zextra"
    assert upstream.calls[-1]["authorization"] == "Bearer test-zai"


def test_ranking_changes_with_measured_outcomes(cfg, router, store, clock, upstream):
    only(cfg, "openrouter", "gemini")
    store.record("openrouter", OR, True, 1.0)
    store.record("gemini", GEMINI, True, 20.0)
    assert router.resolve("auto")[0] == ("openrouter", OR)

    for _ in range(4):
        store.record("openrouter", OR, False, 2.0, "HTTP 500")
    assert router.resolve("auto")[0] == ("gemini", GEMINI)
    selected, _ = router.complete(request())
    assert selected == "gemini/" + GEMINI

    rows = {r["provider"]: r for r in Store(cfg, clock).ranking(router.models())}
    assert rows["openrouter"]["success_rate"] == pytest.approx(0.2)
    assert rows["openrouter"]["p50_latency_seconds"] == 2.0
    assert rows["openrouter"]["p95_latency_seconds"] == 2.0

    # Exhausted Nous quota causes auto to use the next model.
    cfg["providers"]["gemini"]["daily"] = 0
    selected, _ = router.complete(request())
    assert selected == "openrouter/" + OR


def test_ranking_decays(store, clock):
    models = [("gemini", GEMINI)]
    for _ in range(5):
        store.record("gemini", GEMINI, False, 1, "HTTP 500")
    before = store.ranking(models)[0]["score"]
    clock.advance(6 * 3600 * 16)
    after = store.ranking(models)[0]["score"]
    assert before < after
    assert after == pytest.approx(0.8, abs=0.01)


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
    req = urllib.request.Request(base + path, data=data, headers=h)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_http_endpoints_and_streaming(cfg, local_server, upstream, router):
    status, data, _ = call(local_server, "/health")
    assert status == 200 and json.loads(data)["free_only"] is True
    status, data, _ = call(local_server, "/v1/models")
    assert status == 200 and json.loads(data)["data"][0]["id"] == "auto"

    status, data, headers = call(local_server, "/v1/chat/completions", request("groq/" + GROQ))
    assert status == 200
    assert json.loads(data)["choices"][0]["message"]["content"] == "hello"
    assert headers["X-Megacook-Model"] == "groq/" + GROQ
    assert upstream.calls[-1]["authorization"] == "Bearer test-groq"
    assert upstream.calls[-1]["body"]["model"] == GROQ

    only(cfg, "openrouter", "gemini")
    upstream.responses["openrouter"] = [{"events": [{"error": {"code": 429, "message": "limited"}}]}]
    status, data, headers = call(local_server, "/v1/chat/completions", request(stream=True))
    assert status == 200
    assert headers["X-Megacook-Model"] == "gemini/" + GEMINI
    assert b"hello" in data and b"[DONE]" in data

    status, data, _ = call(local_server, "/v1/chat/completions", request("paid-model"))
    assert status == 400

    status, data, _ = call(local_server, "/stats")
    stats = json.loads(data)
    assert status == 200 and len(stats["models"]) == 2
    assert b"test-groq" not in data and b"test-gemini" not in data

    assert call(local_server, "/health", headers={"Origin": "https://example.com"})[0] == 403
    assert call(local_server, "/health", headers={"Host": "example.com"})[0] == 403


def test_midstream_error_is_reported(cfg, local_server, upstream, router):
    only(cfg, "gemini")
    upstream.responses["gemini"] = [{"events": [
        {"choices": [{"delta": {"content": "partial"}, "finish_reason": None}]},
        {"error": {"code": 500}},
    ]}]
    status, data, _ = call(local_server, "/v1/chat/completions", request(stream=True))
    assert status == 200
    assert b"partial" in data and b"stream_error" in data
    assert router.stats()["models"][0]["last_error"]["error"] == "upstream embedded error 500"


def test_missing_credentials_and_oversized_requests(cfg, router, env, upstream):
    env.pop("CLOUDFLARE_ACCOUNT_ID")
    with pytest.raises(RequestError):
        router.complete(request("cloudflare/@cf/openai/gpt-oss-20b"))
    assert not upstream.calls

    only(cfg, "groq", "gemini")
    selected, _ = router.complete({"model": "auto", "messages": [{"role": "user", "content": "x" * 25000}]})
    assert selected == "gemini/" + GEMINI


class FakeAdapter:
    def __init__(self, depth=0, current=1):
        self.depth = depth
        self.current = current
        self.changes = []

    def queue_depth(self):
        return self.depth

    def current_workers(self):
        return self.current

    def set_workers(self, n):
        self.changes.append(n)
        self.current = n


def memory(available=8300, swap_free=1000):
    return {"available_mb": available, "swap_total_mb": 1000, "swap_free_mb": swap_free}


def settle(s):
    result = None
    for _ in range(3):
        result = s.tick()
    return result


def test_autoscaler_dry_run_and_hysteresis(cfg, store, env):
    assert cfg["autoscaler"]["dry_run"] is True
    a = FakeAdapter(depth=30, current=2)
    s = Autoscaler(cfg, store, a, lambda: memory(), env)
    first = s.tick()
    assert not first["apply"]
    d = s.tick()
    assert d["target_workers"] == 8 and d["apply"] and not d["applied"]
    assert a.changes == []

    cfg["autoscaler"]["dry_run"] = False
    a.depth = 2
    s.tick()
    assert a.changes == []
    a.depth = 30
    s.tick()
    assert a.changes == []
    a.depth = 2
    s.tick()
    assert a.changes == []
    a.depth = 30
    settle(s)
    assert a.changes == [8]

    a.depth = 0
    s.tick()
    s.tick()
    assert a.current == 8
    s.tick()
    assert a.current == 1


def test_autoscaler_ram_and_swap(cfg, store, env):
    cfg["autoscaler"]["dry_run"] = False
    a = FakeAdapter(depth=30, current=2)
    # 2048 reserve + 1024 usable => two additional workers.
    mem = [memory(3072)]
    s = Autoscaler(cfg, store, a, lambda: mem[0], env)
    d = s.tick()
    assert d["ram_cap"] == 4 and d["target_workers"] == 4

    mem[0] = memory(3072, swap_free=0)
    d = s.tick()
    assert d["swap_pressure"] and d["ram_cap"] == 2 and d["target_workers"] == 2

    # Memory pressure immediately reduces workers, even below the normal minimum.
    mem[0] = memory(1024, swap_free=0)
    d = s.tick()
    assert d["target_workers"] == 0 and d["applied"]
    assert a.changes == [0]


def test_autoscaler_quota_clamp(cfg, store, env):
    cfg["autoscaler"]["dry_run"] = False
    only(cfg, "openrouter")
    cfg["autoscaler"]["requests_per_task"] = 20
    a = FakeAdapter(depth=30, current=1)
    s = Autoscaler(cfg, store, a, lambda: memory(), env)
    d = settle(s)
    # 50 requests * 0.8 / 20 = 2 workers.
    assert d["remaining_daily_requests"] == 50
    assert d["quota_cap"] == 2 and a.current == 2

    cfg["providers"]["openrouter"]["daily"] = 0
    d = s.tick()
    assert d["quota_cap"] == 0 and d["target_workers"] == 0
    assert a.current == 0

    # Providers without credentials do not contribute capacity.
    assert remaining_capacity(cfg, store, {}) == []


def test_command_adapter(cfg, tmp_path):
    count = tmp_path / "count"
    count.write_text("2")
    depth = tmp_path / "depth"
    depth.write_text('{"queue":{"ready":5}}')
    ad = cfg["autoscaler"]["adapter"]
    with pytest.raises(AdapterNotConfigured):
        make_adapter(cfg)
    ad["queue_depth"].update(command=["cat", str(depth)], json_path="queue.ready")
    ad["current_workers"]["command"] = f"cat '{count}'"
    ad["set_workers"]["command"] = f'printf "%s" "$MEGACOOK_WORKERS" > "{count}"'
    a = make_adapter(cfg)
    assert a.queue_depth() == 5
    assert a.current_workers() == 2
    a.set_workers(4)
    assert a.current_workers() == 4
    with pytest.raises(ValueError):
        a.set_workers(9)


def test_http_adapter(cfg):
    state = {"workers": 2}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            data = json.dumps({"data": {"value": 6 if self.path == "/queue" else state["workers"]}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            state.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        ad = cfg["autoscaler"]["adapter"]
        ad["type"] = "http"
        for name, path in [("queue_depth", "/queue"), ("current_workers", "/workers"), ("set_workers", "/workers")]:
            ad[name].update(url=base + path, json_path="data.value")
        a = make_adapter(cfg)
        assert a.queue_depth() == 6 and a.current_workers() == 2
        a.set_workers(3)
        assert a.current_workers() == 3
    finally:
        server.shutdown()
        server.server_close()
        t.join()


def test_read_memory(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text(chr(10).join(["MemTotal: 14000000 kB", "MemAvailable: 2048 kB", "SwapTotal: 1024 kB", "SwapFree: 0 kB", ""]))
    assert read_memory(p) == {"available_mb": 2.0, "total_mb": 13671.875,
                              "swap_total_mb": 1.0, "swap_free_mb": 0.0}


def test_cli_rank(cfg, tmp_path, capsys, monkeypatch, env):
    from megacook.cli import main
    conf = tmp_path / "conf"
    conf.mkdir()
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(tmp_path / "no-env-file"))
    p = conf / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    p.write_text(text.replace("port = 8787", "port = 1"))
    p.chmod(0o444)
    conf.chmod(0o555)
    os.environ["MEGACOOK_DEV_CONFIG"] = "1"
    try:
        assert main(["rank", "--config", str(p), "--json"]) == 0
    finally:
        os.environ.pop("MEGACOOK_DEV_CONFIG", None)
    conf.chmod(0o755)
    assert len(json.loads(capsys.readouterr().out)) == 5
