import pytest

from megacook.config import ConfigError, DEFAULT_TEMPLATE, load, validate

OR = "recursive/flint-v1.1:free"


def request(model="openrouter/" + OR, **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def sent(upstream):
    return upstream.calls[-1]["body"]


def model_spec(router, provider="openrouter", mid=OR):
    return next(m for m in router.cfg["providers"][provider]["models"] if m["id"] == mid)


def test_role_cap_limits_output(router, upstream):
    cap = model_spec(router)["max_output_tokens"]
    assert cap > 300
    router.cfg["roles"]["research"] = {"max_output_tokens": 300}
    router.complete(request(), role="research")
    assert sent(upstream)["max_tokens"] == 300
    router.complete(request())
    assert sent(upstream)["max_tokens"] == cap


def test_role_cap_never_raises_caller_limit(router, upstream):
    router.cfg["roles"]["research"] = {"max_output_tokens": 300}
    router.complete(request(max_tokens=120), role="research")
    assert sent(upstream)["max_tokens"] == 120


def test_role_cap_beyond_model_cap_is_clamped(router, upstream):
    cap = model_spec(router)["max_output_tokens"]
    router.cfg["roles"]["big"] = {"max_output_tokens": cap * 10}
    router.complete(request(), role="big")
    assert sent(upstream)["max_tokens"] == cap


def test_role_reasoning_effort_default(router, upstream):
    router.cfg["roles"]["router"] = {"reasoning_effort": "low"}
    router.complete(request(), role="router")
    assert sent(upstream)["reasoning_effort"] == "low"
    router.complete(request(reasoning_effort="high"), role="router")
    assert sent(upstream)["reasoning_effort"] == "high"


def test_unknown_role_uses_model_cap(router, upstream):
    cap = model_spec(router)["max_output_tokens"]
    router.complete(request(), role="nobody")
    assert sent(upstream)["max_tokens"] == cap
    assert "reasoning_effort" not in sent(upstream)


def test_roles_config_validation():
    cfg = load(DEFAULT_TEMPLATE)
    assert cfg["roles"] == {}
    cfg["roles"] = {"research": {"max_output_tokens": 300, "reasoning_effort": "low"}}
    assert validate(cfg)["roles"]["research"]["max_output_tokens"] == 300
    bad = load(DEFAULT_TEMPLATE)
    bad["roles"] = {"x": {"reasoning_effort": "ludicrous"}}
    with pytest.raises(ConfigError):
        validate(bad)
    bad = load(DEFAULT_TEMPLATE)
    bad["roles"] = {"eligible": {"max_output_tokens": 0}}
    with pytest.raises(ConfigError):
        validate(bad)
