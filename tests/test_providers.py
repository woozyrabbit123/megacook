import pytest

from megacook.config import ConfigError, validate
from megacook.router import RequestError, Router
from megacook.store import Store, month_window


COHERE = "cohere/command-a-03-2025"
ZAI = "zai/glm-4.7-flash"


def request(model="auto", content="hi", **kw):
    return {"model": model, "messages": [{"role": "user", "content": content}], **kw}


def enable(cfg, *names):
    for name in names:
        cfg["providers"][name]["enabled"] = True


def test_new_adapters_are_disabled_by_default(cfg, router):
    assert cfg["providers"]["cohere"]["enabled"] is False
    assert cfg["providers"]["zai"]["enabled"] is False
    ids = [m for p, m in router.models()]
    assert "command-a-03-2025" not in ids
    assert "north-mini-code-1.0" not in ids
    assert "glm-4.7-flash" not in ids
    assert "sambanova" not in cfg["providers"]


def test_paid_or_unlisted_free_ids_are_refused(cfg):
    cfg["providers"]["zai"]["models"][0]["id"] = "glm-5.3-flash"
    with pytest.raises(ConfigError, match="allowlisted free model"):
        validate(cfg)
    cfg["providers"]["zai"]["models"][0]["id"] = "glm-4.7-flash"
    cfg["providers"]["cohere"]["models"][0]["id"] = "command-r-08-2024"
    with pytest.raises(ConfigError, match="allowlisted free model"):
        validate(cfg)


def test_cohere_private_allowlist_is_rejected(cfg):
    cfg["security"]["private_providers"] = ["cohere"]
    with pytest.raises(ConfigError, match="cannot receive private"):
        validate(cfg)
    cfg["security"]["private_providers"] = ["zai"]
    with pytest.raises(ConfigError, match="cannot receive private"):
        validate(cfg)


def test_cohere_hard_caps_cannot_be_raised(cfg):
    cfg["providers"]["cohere"]["monthly"] = 501
    with pytest.raises(ConfigError, match="500"):
        validate(cfg)


def test_cohere_monthly_cap_across_two_agents(cfg, store, clock, upstream, env):
    enable(cfg, "cohere")
    cfg["providers"]["cohere"]["monthly"] = 3
    cfg["providers"]["cohere"]["daily"] = 500
    cfg["providers"]["cohere"]["rpm"] = 10
    for model in cfg["providers"]["cohere"]["models"]:
        model["rpm"] = 10
        model["daily"] = 500
    cfg = validate(cfg)
    store = Store(cfg, clock)
    a = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    b = Router(cfg, Store(cfg, clock), transport=upstream.transport, env=env, rand=lambda: 0.5)
    headers_a = {"X-Megacook-Agent": "agent-a", "X-Megacook-Task": "second_opinion",
                 "X-Megacook-Content-Source": "technical"}
    headers_b = {"X-Megacook-Agent": "agent-b", "X-Megacook-Task": "review",
                 "X-Megacook-Content-Source": "code"}
    a.complete(request(COHERE, content="one"), headers=headers_a)
    b.complete(request(COHERE, content="two"), headers=headers_b)
    a.complete(request(COHERE, content="three"), headers=headers_a)
    with pytest.raises(RequestError) as e:
        b.complete(request(COHERE, content="four"), headers=headers_b)
    assert e.value.status == 503
    assert [c["provider"] for c in upstream.calls] == ["cohere", "cohere", "cohere"]
    snap = store.quota_snapshot()["cohere"]["buckets"]["monthly:cohere"]
    assert snap["daily_used"] == 3


def test_cohere_rpm_enforced(cfg, store, clock, upstream, env):
    enable(cfg, "cohere")
    cfg = validate(cfg)
    store = Store(cfg, clock)
    router = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    headers = {"X-Megacook-Task": "second_opinion", "X-Megacook-Content-Source": "technical"}
    for i in range(10):
        router.complete(request(COHERE, content=f"rpm-{i}"), headers=headers)
    with pytest.raises(RequestError):
        router.complete(request(COHERE, content="rpm-overflow"), headers=headers)
    assert len(upstream.calls) == 10
    clock.advance(60)
    router.complete(request(COHERE, content="rpm-after"), headers=headers)
    assert len(upstream.calls) == 11


def test_private_tagged_request_never_reaches_cohere(cfg, router, upstream):
    enable(cfg, "cohere", "groq")
    cfg["security"]["private_providers"] = ["groq"]
    selected, _ = router.complete(
        request(content="secret work"),
        headers={"X-Megacook-Trust": "private", "X-Megacook-Task": "second_opinion"},
    )
    assert selected.startswith("groq/")
    assert all(c["provider"] != "cohere" for c in upstream.calls)

    with pytest.raises(RequestError) as e:
        router.complete(
            request(COHERE, content="secret work"),
            headers={"X-Megacook-Trust": "private", "X-Megacook-Task": "second_opinion"},
        )
    assert e.value.status == 403
    assert all(c["provider"] != "cohere" for c in upstream.calls)


def test_cohere_refuses_decision_classes(cfg, router, upstream):
    enable(cfg, "cohere")
    with pytest.raises(RequestError) as e:
        router.complete(request(COHERE), headers={
            "X-Megacook-Task": "approval", "X-Megacook-Content-Source": "technical"})
    assert e.value.code == "task_class_refused"
    assert upstream.calls == []


def test_zai_class_allowlist_and_paid_runtime_guard(cfg, router, upstream):
    enable(cfg, "zai")
    selected, _ = router.complete(request(ZAI, content="draft a note"),
                                  headers={"X-Megacook-Task": "drafting",
                                           "X-Megacook-Content-Source": "public_doc"})
    assert selected == ZAI
    with pytest.raises(RequestError) as e:
        router.complete(request(ZAI), headers={
            "X-Megacook-Task": "security", "X-Megacook-Content-Source": "public_doc"})
    assert e.value.code == "task_class_refused"


def test_zai_1302_backs_off_and_1113_hard_disables(cfg, router, store, upstream, clock):
    enable(cfg, "zai")
    upstream.responses["zai"] = [{"status": 429, "code": "1302", "headers": {"Retry-After": "12"}}]
    # A pinned model that gets 429/503 fails over to the next free model in the
    # normal order while the rate-limited one cools.
    selected, _ = router.complete(request(ZAI), headers={
        "X-Megacook-Task": "drafting", "X-Megacook-Content-Source": "public_doc"})
    assert selected != ZAI
    cool = store.quota_snapshot()["zai"]["cooldowns"][ZAI]
    assert cool["until"] - clock.now == 12

    clock.advance(12)
    upstream.responses["zai"] = [{"status": 400, "code": "1113"}]
    with pytest.raises(RequestError):
        router.complete(request(ZAI, content="again"), headers={
            "X-Megacook-Task": "drafting", "X-Megacook-Content-Source": "public_doc"})
    assert store.get_state("hard_disabled:zai")
    clock.advance(400)
    with pytest.raises(RequestError) as e:
        router.complete(request(ZAI, content="still"), headers={
            "X-Megacook-Task": "drafting", "X-Megacook-Content-Source": "public_doc"})
    assert "hard-disabled" in str(e.value)
    store.set_state("hard_disabled:zai", "")
    selected, _ = router.complete(request(ZAI, content="owner-ok"),
                                  headers={"X-Megacook-Task": "drafting",
                                           "X-Megacook-Content-Source": "public_doc"})
    assert selected == ZAI


def test_month_window_utc():
    from datetime import datetime, timezone
    now = datetime(2026, 12, 29, tzinfo=timezone.utc).timestamp()
    start, end = month_window(now)
    assert datetime.fromtimestamp(start, timezone.utc).day == 1
    assert datetime.fromtimestamp(end, timezone.utc).month == 1


def test_cohere_falls_back_on_model_not_found(cfg, router, store, upstream):
    enable(cfg, "cohere")
    headers = {"X-Megacook-Task": "second_opinion", "X-Megacook-Content-Source": "code"}
    upstream.responses["cohere"] = [
        {"status": 404, "body": {"error": {"message": "model not found", "code": "not_found"}}},
    ]
    selected, _ = router.complete(request(COHERE, content="fallback-404"), headers=headers)
    assert selected == "cohere/command-r7b-12-2024"
    assert [c["body"]["model"] for c in upstream.calls] == [
        "command-a-03-2025", "command-r7b-12-2024"]
    assert store.quota_snapshot()["cohere"]["buckets"]["monthly:cohere"]["daily_used"] == 2
    assert store.get_state("unavailable_model:cohere/command-a-03-2025")

    upstream.calls.clear()
    selected, _ = router.complete(request(COHERE, content="fallback-skip"), headers=headers)
    assert selected == "cohere/command-r7b-12-2024"
    assert [c["body"]["model"] for c in upstream.calls] == ["command-r7b-12-2024"]


def test_cohere_fallback_counts_against_monthly_cap(cfg, store, clock, upstream, env):
    enable(cfg, "cohere")
    cfg["providers"]["cohere"]["monthly"] = 1
    cfg = validate(cfg)
    store = Store(cfg, clock)
    router = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5)
    upstream.responses["cohere"] = [
        {"status": 400, "body": {"error": {"message": "invalid model id"}}},
    ]
    with pytest.raises(RequestError):
        router.complete(request(COHERE, content="cap-fallback"),
                        headers={"X-Megacook-Task": "review",
                                 "X-Megacook-Content-Source": "technical"})
    assert [c["body"]["model"] for c in upstream.calls] == ["command-a-03-2025"]
    assert store.quota_snapshot()["cohere"]["buckets"]["monthly:cohere"]["daily_used"] == 1


def test_cohere_unrelated_400_does_not_fallback(cfg, router, upstream):
    enable(cfg, "cohere")
    upstream.responses["cohere"] = [
        {"status": 400, "body": {"error": {"message": "temperature out of range"}}},
    ]
    with pytest.raises(RequestError):
        router.complete(request(COHERE, content="no-fallback"),
                        headers={"X-Megacook-Task": "second_opinion",
                                 "X-Megacook-Content-Source": "code"})
    assert [c["body"]["model"] for c in upstream.calls] == ["command-a-03-2025"]


def test_default_cohere_order_excludes_north(cfg):
    ids = [m["id"] for m in cfg["providers"]["cohere"]["models"]]
    assert ids == ["command-a-03-2025", "command-r7b-12-2024"]
    assert "north-mini-code-1.0" not in ids


def test_no_personal_context_gate(cfg, router, upstream):
    enable(cfg, "cohere")
    base = {"X-Megacook-Task": "code"}
    with pytest.raises(RequestError) as e:
        router.complete(request(COHERE, content="print(1)"), headers=base)
    assert e.value.code == "personal_context_refused"
    assert upstream.calls == []

    with pytest.raises(RequestError) as e:
        router.complete(request(COHERE, content="print(1)"), headers={
            **base, "X-Megacook-Content-Source": "technical",
            "X-Megacook-Source-Markers": "email"})
    assert e.value.code == "personal_context_refused"

    with pytest.raises(RequestError) as e:
        router.complete(request(COHERE, content="print(1)"), headers={
            **base, "X-Megacook-Content-Source": "code",
            "X-Megacook-Source-Markers": "memory"})
    assert e.value.code == "personal_context_refused"

    selected, _ = router.complete(request(COHERE, content="print(1)"), headers={
        **base, "X-Megacook-Content-Source": "code"})
    assert selected == COHERE
    assert upstream.calls

    upstream.calls.clear()
    with pytest.raises(RequestError) as e:
        router.complete(request(COHERE, content="call 07700900000"), headers={
            **base, "X-Megacook-Content-Source": "code"})
    assert e.value.code in ("personal_context_refused", "private_provider_required")
    assert upstream.calls == []


def test_zai_refuses_feedback_and_rating(cfg, router, upstream):
    enable(cfg, "zai")
    for task in ("feedback", "rating"):
        with pytest.raises(RequestError) as e:
            router.complete(request(ZAI, content="score this"), headers={
                "X-Megacook-Task": task, "X-Megacook-Content-Source": "public_doc"})
        assert e.value.status == 403
    assert upstream.calls == []


def test_smart_routing_prefers_class_model(cfg, router, upstream):
    enable(cfg, "groq")
    selected, _ = router.complete(request(content="```python\nprint(1)\n```"))
    assert selected.startswith("groq/")
