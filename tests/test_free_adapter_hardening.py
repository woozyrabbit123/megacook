"""Groq and Gemini free-tier adapter hardening, checked end to end on the router.

These lock in the behaviours the 29 Dec 2026 crew runs exposed:
- a keyless provider is neither listed nor routed (no upstream call);
- a 429 cools only that model: a Groq rate-limit body with no Retry-After header
  rotates to the sibling free model, and a Gemini RESOURCE_EXHAUSTED body cools
  just that model (Retry-After is read from the response header only);
- Gemini's 503 UNAVAILABLE and Groq's request-size/400 rejections do not take the
  whole provider down for other models;
- a spent daily quota refuses before any upstream call.
Each refusal has a happy-path control on the same config: the keyed provider is
listed and routed, a small request to Groq is sent and succeeds, and a call with
quota left completes upstream before the daily quota is exhausted.
"""
import pytest

from megacook.router import RequestError, Router

GROQ20 = "openai/gpt-oss-20b"
GROQ120 = "openai/gpt-oss-120b"
GEMINI = "gemini-3.5-flash-lite"


def request(model="auto", content="hi"):
    return {"model": model, "messages": [{"role": "user", "content": content}]}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def test_groq_without_key_is_not_listed_and_an_explicit_call_is_refused(cfg, store, upstream, env):
    only(cfg, "groq")
    env = {**env, "GROQ_API_KEY": ""}
    router = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    assert [p for p, _ in router.models()] == []
    with pytest.raises(RequestError) as exc:
        router.complete(request("groq/" + GROQ20))
    assert exc.value.code == "model_not_allowed"
    assert upstream.calls == []

    # Control: the same config WITH a key lists groq and routes the request upstream.
    keyed = Router(cfg, store, transport=upstream.transport,
                   env={**env, "GROQ_API_KEY": "test-groq"}, rand=lambda: 0.5)
    assert ("groq", GROQ20) in keyed.models()
    selected, _ = keyed.complete(request("groq/" + GROQ20))
    assert selected == "groq/" + GROQ20
    assert [(c["provider"], c["body"]["model"]) for c in upstream.calls] == [("groq", GROQ20)]


def test_groq_429_rate_limit_body_without_retry_after_rotates_to_the_sibling(cfg, router, store, upstream, clock):
    only(cfg, "groq")
    upstream.responses["groq"] = [
        {"status": 429, "body": {"error": {
            "message": "Rate limit reached for model `openai/gpt-oss-20b` in organization "
                       "org_x on requests per minute (RPM): Limit 10, Used 10, Requested 1. "
                       "Please try again in 6s.",
            "type": "rate_limit_exceeded", "code": "rate_limit_exceeded"}}},
        {"status": 200},
    ]
    selected, _ = router.complete(request())
    assert selected == "groq/" + GROQ120  # sibling free model on the same provider
    assert [c["body"]["model"] for c in upstream.calls] == [GROQ20, GROQ120]
    cools = store.quota_snapshot()["groq"]["cooldowns"]
    assert "groq" not in cools  # provider itself stays up
    assert cools["groq/" + GROQ20]["until"] > clock.now
    assert store.status("groq", GROQ120)["available"] is True


def test_gemini_resource_exhausted_429_cools_only_the_model(cfg, router, store, upstream, clock):
    only(cfg, "gemini")
    cfg["retry"]["enabled"] = False  # retry/failover is test_worker_call_retry.py; lock the cooldown target here
    upstream.responses["gemini"] = [
        {"status": 429, "body": {"error": {
            "code": 429, "message": "You exceeded your current quota, please check your plan "
                                    "and billing details.",
            "status": "RESOURCE_EXHAUSTED"}}},
    ]
    with pytest.raises(RequestError) as exc:
        router.complete(request("gemini/" + GEMINI))
    assert "429" in str(exc.value)
    cools = store.quota_snapshot()["gemini"]["cooldowns"]
    assert "gemini" not in cools
    assert cools["gemini/" + GEMINI]["until"] > clock.now
    assert store.status("gemini", GEMINI)["cooling_until"] == cools["gemini/" + GEMINI]["until"]


def test_gemini_503_unavailable_cools_the_whole_provider(cfg, router, store, upstream, clock):
    only(cfg, "gemini")
    cfg["retry"]["enabled"] = False  # same: the retry loop would wait out the cooldown and retry
    upstream.responses["gemini"] = [
        {"status": 503, "body": {"error": {
            "code": 503, "message": "The model is overloaded. Please try again later.",
            "status": "UNAVAILABLE"}}},
    ]
    with pytest.raises(RequestError):
        router.complete(request("gemini/" + GEMINI))
    cools = store.quota_snapshot()["gemini"]["cooldowns"]
    assert "gemini" in cools
    assert cools["gemini"]["until"] > clock.now


def test_gemini_daily_quota_is_refused_before_any_upstream_call(cfg, router, store, upstream, clock):
    only(cfg, "gemini")
    # Control: with quota left the very same complete() is sent upstream and succeeds.
    selected, _ = router.complete(request())
    assert selected == "gemini/" + GEMINI
    assert [c["body"]["model"] for c in upstream.calls] == [GEMINI]
    calls_before_exhaustion = len(upstream.calls)
    for _ in range(19):  # the control spent 1 of the 20/day quota
        assert store.consume("gemini", GEMINI), "rpm is 5 — advance the clock between consumes"
        clock.advance(60)  # stay under the 5 RPM bucket while spending the 20/day quota
    with pytest.raises(RequestError):
        router.complete(request())
    assert len(upstream.calls) == calls_before_exhaustion
    assert store.quota_snapshot()["gemini"]["buckets"]["provider:gemini"]["daily_remaining"] == 0


def test_groq_request_over_max_request_bytes_is_not_sent(cfg, router, upstream):
    only(cfg, "groq")
    spec = router.model_spec("groq", GROQ20)
    assert spec["max_request_bytes"] == 24000
    # Control: a small request to the same model is sent and succeeds.
    selected, _ = router.complete(request("groq/" + GROQ20))
    assert selected == "groq/" + GROQ20
    assert [(c["provider"], c["body"]["model"]) for c in upstream.calls] == [("groq", GROQ20)]
    upstream.calls.clear()
    with pytest.raises(RequestError):
        router.complete(request("groq/" + GROQ20, "x" * 40000))
    assert upstream.calls == []


def test_groq_400_rejection_does_not_cool_the_other_model(cfg, router, store, upstream, clock):
    only(cfg, "groq")
    upstream.responses["groq"] = [
        {"status": 400, "body": {"error": {"message": "max_tokens is too large",
                                           "type": "invalid_request_error",
                                           "code": "invalid_request_error"}}},
    ]
    with pytest.raises(RequestError):
        router.complete(request("groq/" + GROQ20))
    cools = store.quota_snapshot()["groq"]["cooldowns"]
    assert "groq" not in cools
    assert store.status("groq", GROQ120)["available"] is True
    # Sibling complete() proves the other model is still routable, not just flagged available.
    selected, _ = router.complete(request("groq/" + GROQ120))
    assert selected == "groq/" + GROQ120
    assert [(c["provider"], c["body"]["model"]) for c in upstream.calls] == [
        ("groq", GROQ20), ("groq", GROQ120)]
