import pytest

OR = "recursive/flint-v1.1:free"
CHEAP = "groq/openai/gpt-oss-20b"


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def test_role_model_is_tried_first(router, upstream):
    router.cfg["roles"]["extraction"] = {"model": CHEAP}
    router.complete(request("auto"), role="extraction")
    assert upstream.calls[-1]["provider"] == "groq"
    assert upstream.calls[-1]["body"]["model"] == "openai/gpt-oss-20b"
    assert len(upstream.calls) == 1


def test_explicit_model_beats_role_model(router, upstream):
    router.cfg["roles"]["extraction"] = {"model": CHEAP}
    router.complete(request("openrouter/" + OR), role="extraction")
    assert upstream.calls[-1]["provider"] == "openrouter"
    assert len(upstream.calls) == 1


def test_role_model_failure_falls_back_to_ranking(router, upstream):
    router.cfg["roles"]["extraction"] = {"model": CHEAP}
    upstream.responses["groq"] = [{"status": 500}]
    router.complete(request("auto"), role="extraction")
    assert len(upstream.calls) == 2
    assert upstream.calls[0]["provider"] == "groq"
    assert upstream.calls[-1]["provider"] != "groq"


def test_unknown_role_model_falls_back_silently(router, upstream):
    router.cfg["roles"]["extraction"] = {"model": "nobody/none"}
    router.complete(request("auto"), role="extraction")
    assert len(upstream.calls) == 1
    assert upstream.calls[-1]["provider"] != "groq"


def test_role_without_model_uses_ranking(router, upstream):
    router.cfg["roles"]["chat"] = {"max_output_tokens": 128}
    router.complete(request("auto"), role="chat")
    assert upstream.calls[-1]["provider"] != "groq"


def test_role_model_validation():
    from megacook.config import ConfigError, DEFAULT_TEMPLATE, load, validate

    cfg = load(DEFAULT_TEMPLATE)
    cfg["roles"] = {"extraction": {"model": CHEAP}}
    assert validate(cfg)["roles"]["extraction"]["model"] == CHEAP
    bad = load(DEFAULT_TEMPLATE)
    bad["roles"] = {"extraction": {"model": "  "}}
    with pytest.raises(ConfigError):
        validate(bad)
    bad = load(DEFAULT_TEMPLATE)
    bad["roles"] = {"extraction": {"model": 42}}
    with pytest.raises(ConfigError):
        validate(bad)
