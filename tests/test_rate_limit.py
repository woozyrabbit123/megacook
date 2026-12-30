"""429 handling: model-scoped jittered backoff, rotation within the provider, metrics."""
import pytest

from megacook.router import RequestError

OR = "recursive/flint-v1.1:free"
SECOND = "example/second:free"


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def add_second(cfg):
    models = cfg["providers"]["openrouter"]["models"]
    models.append({**models[0], "id": SECOND})


def test_429_cools_only_the_model_and_rotates_to_the_next_free_one(cfg, router, store, upstream, clock):
    only(cfg, "openrouter")
    add_second(cfg)
    upstream.responses["openrouter"] = [
        {"status": 429, "headers": {"Retry-After": "45"}},
        {"status": 200},
    ]
    selected, _ = router.complete(request())
    # Same provider, next free model — no failover to another provider needed.
    assert selected == "openrouter/" + SECOND
    assert [c["provider"] for c in upstream.calls] == ["openrouter", "openrouter"]
    assert [c["body"]["model"] for c in upstream.calls] == [OR, SECOND]

    st = store.status("openrouter", OR)
    assert st["cooling_until"] == clock.now + 45  # Retry-After honoured
    assert store.status("openrouter", SECOND)["available"] is True
    cools = store.quota_snapshot()["openrouter"]["cooldowns"]
    assert "openrouter" not in cools  # the provider itself is NOT cooled
    assert cools["openrouter/" + OR]["until"] == clock.now + 45

    # A following auto request skips the cooled model without touching it.
    router.complete(request())
    assert [c["body"]["model"] for c in upstream.calls] == [OR, SECOND, SECOND]


def test_429_uses_jittered_exponential_backoff_per_model(cfg, router, store, upstream, clock):
    only(cfg, "openrouter")
    add_second(cfg)
    # Per-call retry/failover off: this pins the raw per-model backoff ladder.
    # The retry path for an explicit model is covered in test_worker_call_retry.py.
    cfg["retry"]["enabled"] = False
    router.rand = lambda: 0.0      # 0.75x
    upstream.responses["openrouter"] = [{"status": 429}]
    with pytest.raises(RequestError):  # explicit model, no failover while retry is off
        router.complete(request("openrouter/" + OR))
    assert store.status("openrouter", OR)["cooling_until"] - clock.now == 1.5  # 2.0 base * 0.75

    clock.advance(2)
    router.rand = lambda: 1.0      # 1.25x
    upstream.responses["openrouter"] = [{"status": 429}]
    with pytest.raises(RequestError):
        router.complete(request("openrouter/" + OR))
    assert store.status("openrouter", OR)["cooling_until"] - clock.now == 5.0  # 2.0 * 2 * 1.25

    # Jitter differs per draw on the sibling model too.
    router.rand = lambda: 0.5
    upstream.responses["openrouter"] = [{"status": 429}]
    with pytest.raises(RequestError):
        router.complete(request("openrouter/" + SECOND))
    assert store.status("openrouter", SECOND)["cooling_until"] - clock.now == 2.0


def test_429_metrics_recorded(cfg, router, store, upstream, clock):
    only(cfg, "openrouter")
    add_second(cfg)
    cfg["retry"]["enabled"] = False  # pin the raw 429 accounting, not the retry path
    upstream.responses["openrouter"] = [
        {"status": 429, "headers": {"Retry-After": "30"}},
        {"status": 200},
        {"status": 429},
        {"status": 200},
    ]
    router.complete(request())
    rl = router.stats()["rate_limits"]
    assert rl["total"] == 1 and rl["today"] == 1
    assert rl["by_model"]["openrouter/" + OR]["count"] == 1
    assert rl["by_model"]["openrouter/" + OR]["last_at"] == clock.now

    clock.advance(31)
    upstream.responses["openrouter"] = [{"status": 429}]
    with pytest.raises(RequestError):
        router.complete(request("openrouter/" + SECOND))
    rl = router.stats()["rate_limits"]
    assert rl["total"] == 2 and rl["today"] == 2
    assert rl["by_model"]["openrouter/" + SECOND]["count"] == 1
    assert rl["by_model"]["openrouter/" + SECOND]["last_at"] == clock.now


def test_429_does_not_cool_sibling_and_cooled_model_is_not_called(cfg, router, store, upstream, clock):
    only(cfg, "openrouter")
    add_second(cfg)
    cfg["retry"]["enabled"] = False  # pin the strict pinned-model contract without failover
    upstream.responses["openrouter"] = [{"status": 429}, {"status": 200}]
    selected, _ = router.complete(request())
    assert selected == "openrouter/" + SECOND
    assert store.status("openrouter", SECOND)["available"] is True
    # Explicit same-model retry while cooled is refused without an upstream call.
    calls = len(upstream.calls)
    with pytest.raises(RequestError):
        router.complete(request("openrouter/" + OR))
    assert len(upstream.calls) == calls
