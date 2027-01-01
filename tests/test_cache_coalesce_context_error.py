"""#247 residual: a coalescing leader refused by the context policy must
release its Inflight slot.

The pending 413 is raised after the cache lookup (so a hit can still
replay), but on a miss the leader slot was created first and never
finished: followers blocked until the server timeout, and every later
identical request became a follower of the leaked slot forever instead
of leading (or replaying) itself.
"""
import pytest

from megacook.router import RequestError

AGENT = {"X-Megacook-Agent": "stream-agent"}


def _too_big_router(cfg, router):
    cfg["cache"]["enabled"] = True
    cfg["server"]["timeout_seconds"] = 2
    for provider in cfg["providers"].values():
        for model in provider.get("models", []):
            model["context_tokens"] = 1
    router.cfg = cfg
    return router


def _request():
    return {"model": "auto",
            "messages": [{"role": "user", "content": "hi"}]}


def test_context_refusal_releases_coalescing_slot(cfg, router, upstream):
    router = _too_big_router(cfg, router)
    with pytest.raises(RequestError) as exc:
        router.complete(_request(), headers=AGENT)
    assert exc.value.status == 413
    assert router.inflight._pending == {}
    assert upstream.calls == []


def test_identical_request_can_lead_after_context_refusal(cfg, router, upstream):
    router = _too_big_router(cfg, router)
    with pytest.raises(RequestError):
        router.complete(_request(), headers=AGENT)
    # A model that now fits: the identical request must lead upstream
    # itself, not wait on the leaked slot and fail with a timeout 503.
    for provider in cfg["providers"].values():
        for model in provider.get("models", []):
            model.pop("context_tokens", None)
    _, body = router.complete(_request(), headers=AGENT)
    assert body["choices"][0]["message"]["content"] == "hello"
    assert len(upstream.calls) == 1
    assert router.inflight._pending == {}
