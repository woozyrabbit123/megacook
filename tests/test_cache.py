import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from megacook.cache import ResponseCache, cache_key
from megacook.router import RequestError


def request(model="groq/openai/gpt-oss-20b", content="hi", **kw):
    return {"model": model, "messages": [{"role": "user", "content": content}], **kw}


def used(store, provider="groq"):
    return store.quota_snapshot()[provider]["buckets"][f"provider:{provider}"]["daily_used"]


@pytest.fixture
def cached(cfg, router):
    cfg["cache"]["enabled"] = True
    router.cfg = cfg
    return router


def test_cache_hit_does_not_consume_quota(cfg, cached, store, upstream):
    router = cached
    selected, body = router.complete(request(), headers={"X-Megacook-Agent": "cache-agent"})
    assert selected.endswith("gpt-oss-20b")
    assert used(store) == 1
    selected2, body2 = router.complete(request(), headers={"X-Megacook-Agent": "cache-agent"})
    assert selected2 == selected
    assert body2["choices"][0]["message"]["content"] == body["choices"][0]["message"]["content"]
    assert used(store) == 1
    assert len(upstream.calls) == 1
    assert router.last_flags["cache"] == "hit"


def test_cache_opt_out_and_errors_and_streams_are_not_cached(cfg, cached, store, upstream, clock):
    router = cached
    router.complete(request(cache=False))
    router.complete(request(cache=False))
    assert len(upstream.calls) == 2

    router.complete(request(), headers={"Cache-Control": "no-store"})
    router.complete(request(), headers={"X-Megacook-Cache": "bypass"})
    assert len(upstream.calls) == 4

    upstream.responses["groq"] = [{"status": 500}]
    with pytest.raises(RequestError):
        router.complete(request(content="fail-once"))
    clock.advance(400)
    # A later identical request must call upstream again; the error was not cached.
    router.complete(request(content="fail-once"))
    assert used(store) >= 2

    before = len(upstream.calls)
    router.complete(request(content="stream-me", stream=True))
    router.complete(request(content="stream-me", stream=True))
    assert len(upstream.calls) == before + 2


def test_cache_ttl_and_size_cap(clock):
    cache = ResponseCache(ttl_seconds=10, max_entries=2, max_bytes=10_000, clock=clock)
    cache.put("a", {"model": "m", "body": {"choices": [1]}})
    cache.put("b", {"model": "m", "body": {"choices": [2]}})
    cache.put("c", {"model": "m", "body": {"choices": [3]}})
    assert cache.get("a") is None
    assert cache.get("b")["body"]["choices"] == [2]
    clock.advance(11)
    assert cache.get("b") is None
    cache.put("err", {"model": "m", "body": {"error": {"message": "no"}}})
    assert cache.get("err") is None


def test_cache_key_includes_agent_and_trust():
    body = request()
    assert cache_key(body, "agent-a", "public") != cache_key(body, "agent-b", "public")
    assert cache_key(body, "agent-a", "public") != cache_key(body, "agent-a", "private")
    assert cache_key(body, "agent-a", "public") == cache_key(dict(body), "agent-a", "public")


def test_identical_inflight_requests_share_one_upstream_call(cfg, cached, store, upstream):
    router = cached
    started = threading.Event()
    release = threading.Event()
    original = router.transport

    def slow(provider, url, payload, headers, timeout):
        started.set()
        release.wait(5)
        return original(provider, url, payload, headers, timeout)

    router.transport = slow
    results = []

    def one():
        results.append(router.complete(request(content="coalesce-me"),
                                       headers={"X-Megacook-Agent": "worker-1"}))

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(one)
        assert started.wait(2)
        f2 = pool.submit(one)
        time.sleep(0.1)
        release.set()
        f1.result(timeout=5)
        f2.result(timeout=5)
    assert len(results) == 2
    assert len(upstream.calls) == 1
    assert used(store) == 1


def test_different_agents_or_trust_are_not_coalesced(cfg, cached, upstream):
    router = cached
    cfg["security"]["private_providers"] = ["groq"]
    router.complete(request(content="same"), headers={"X-Megacook-Agent": "a"})
    router.complete(request(content="same"), headers={"X-Megacook-Agent": "b"})
    assert len(upstream.calls) == 2
    router.complete(request(content="same"), headers={"X-Megacook-Agent": "a", "X-Megacook-Trust": "private"})
    assert len(upstream.calls) == 3
