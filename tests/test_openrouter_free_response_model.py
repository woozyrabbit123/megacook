"""openrouter/free: prove the routed model is free from the response `model` field.

OpenRouter's auto free router picks a free model per call. The router therefore
reads the upstream response's top-level ``model`` field and accepts the answer
only when it names a concrete free id (``vendor/model:free``). A paid model, a
missing field or a look-alike fails closed: the answer is never returned and the
candidate chain moves on (an explicitly requested model is reported instead).
"""
import pytest

from megacook.router import RequestError, RoutedModelError, routed_model_is_free

FREE = "openrouter/free"
PINNED = "openrouter/" + FREE
OTHER = "example/second:free"
LABEL = {"X-Megacook-Content-Source": "code"}


def request(model=PINNED, content="print(1)", **kw):
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    body.update(kw)
    return body


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def add_orfree(cfg):
    """Add openrouter/free as a training model on a no-personal-context provider."""
    p = cfg["providers"]["openrouter"]
    p["no_personal_context"] = True
    p["models"].append({
        "id": FREE, "free": True, "rpm": 20, "daily": 1000,
        "training": True, "max_output_tokens": 2048,
    })


def add_model(cfg, mid=OTHER, provider="openrouter"):
    models = cfg["providers"][provider]["models"]
    models.append({**models[0], "id": mid})


def reply(model):
    body = {"id": "fake", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}]}
    if model is not None:
        body["model"] = model
    return {"body": body}


def stream_reply(model):
    events = [
        {"id": "fake", "choices": [{"index": 0, "delta": {"content": "hello"},
                                    "finish_reason": None}]},
        {"id": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        "[DONE]",
    ]
    if model is not None:
        for e in events:
            if isinstance(e, dict):
                e["model"] = model
    return {"events": events}


# ------------------------------------------------------------ helper unit tests

def test_helper_skips_every_model_but_openrouter_free():
    assert routed_model_is_free("openrouter", "recursive/flint-v1.1:free", None) is True
    assert routed_model_is_free("groq", FREE, None) is True
    assert routed_model_is_free("openrouter", FREE, "google/gemma-4-26b-a4b-it:free") is True


@pytest.mark.parametrize("routed", [
    None, "", 5, "openai/gpt-5", "google/gemma-4-26b-a4b-it",
    "google/gemma-4-26b-a4b-it:free ", " google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-26b-a4b-it:FREE", "openrouter/free", "openrouter/free:free",
    "google/gemma-4-26b-a4b-it:free\n", "google/gemma-4-26b-a4b-it:free2",
])
def test_helper_refuses_anything_not_a_concrete_free_id(routed):
    assert routed_model_is_free("openrouter", FREE, routed) is False


def _orfree_only(cfg):
    """openrouter/free as the only openrouter model (so it leads the chain)."""
    p = cfg["providers"]["openrouter"]
    p["no_personal_context"] = True
    p["models"] = [{
        "id": FREE, "free": True, "rpm": 20, "daily": 1000,
        "training": True, "max_output_tokens": 2048,
    }]


# --------------------------------------------------------------- non-streaming

def test_free_routed_model_is_accepted(cfg, router, upstream):
    only(cfg, "openrouter")
    add_orfree(cfg)
    upstream.responses["openrouter"] = [reply("google/gemma-4-26b-a4b-it:free")]
    selected, obj = router.complete(request(), headers=LABEL)
    assert selected == PINNED
    assert obj["model"] == "google/gemma-4-26b-a4b-it:free"
    assert [c["body"]["model"] for c in upstream.calls] == [FREE]


def test_paid_routed_model_on_an_explicit_request_is_reported_not_drifted(
        cfg, router, upstream, store, clock):
    only(cfg, "openrouter")
    add_orfree(cfg)
    add_model(cfg)
    upstream.responses["openrouter"] = [reply("openai/gpt-5"), reply(OTHER)]
    with pytest.raises(RequestError) as err:
        router.complete(request(), headers=LABEL)
    assert err.value.status == 503
    assert "not a free model" in str(err.value)
    assert [c["body"]["model"] for c in upstream.calls] == [FREE]
    # the openrouter/free model is cooled on its own; the provider is not
    assert store.status("openrouter", FREE)["cooling_until"] - clock.now > 0


@pytest.mark.parametrize("routed", [None, "openrouter/free", "openai/gpt-5"])
def test_missing_or_unprovable_routed_model_fails_closed(cfg, router, upstream, routed):
    only(cfg, "openrouter")
    add_orfree(cfg)
    upstream.responses["openrouter"] = [reply(routed)]
    with pytest.raises(RequestError):
        router.complete(request(), headers=LABEL)
    assert len(upstream.calls) == 1


def test_auto_request_fails_over_from_a_paid_routed_answer(cfg, router, upstream):
    only(cfg, "openrouter", "gemini")
    _orfree_only(cfg)
    upstream.responses["openrouter"] = [reply("openai/gpt-5")]
    selected, obj = router.complete(request("auto"), headers=LABEL)
    assert selected == "gemini/gemini-3.5-flash-lite"
    assert obj["model"] != "openai/gpt-5"
    assert [c["provider"] for c in upstream.calls] == ["openrouter", "gemini"]


def test_other_openrouter_models_are_not_checked(cfg, router, upstream):
    only(cfg, "openrouter")
    upstream.responses["openrouter"] = [reply("openai/gpt-5")]
    selected, obj = router.complete(request("openrouter/recursive/flint-v1.1:free"),
                                    headers=LABEL)
    assert selected == "openrouter/recursive/flint-v1.1:free"
    assert obj["model"] == "openai/gpt-5"


def test_router_error_is_a_routed_model_error_not_a_404(cfg, router, upstream, store):
    only(cfg, "openrouter")
    add_orfree(cfg)
    upstream.responses["openrouter"] = [reply("openai/gpt-5")]
    with pytest.raises(RequestError):
        router.complete(request(), headers=LABEL)
    # not treated as model-not-found: the model is not marked unavailable for an hour
    assert not store.get_state("unavailable_model:openrouter/" + FREE)


# ------------------------------------------------------------------- streaming

def test_streaming_free_routed_model_is_accepted(cfg, router, upstream):
    only(cfg, "openrouter")
    add_orfree(cfg)
    upstream.responses["openrouter"] = [stream_reply("google/gemma-4-26b-a4b-it:free")]
    selected, stream = router.complete(request(stream=True), headers=LABEL)
    assert selected == PINNED
    assert list(stream)


def test_streaming_paid_routed_model_is_refused(cfg, router, upstream):
    only(cfg, "openrouter")
    add_orfree(cfg)
    add_model(cfg)
    upstream.responses["openrouter"] = [stream_reply("openai/gpt-5"), stream_reply(OTHER)]
    with pytest.raises(RequestError) as err:
        router.complete(request(stream=True), headers=LABEL)
    assert "not a free model" in str(err.value)
    assert [c["body"]["model"] for c in upstream.calls] == [FREE]


def test_streaming_auto_request_fails_over_from_a_paid_routed_answer(
        cfg, router, upstream):
    only(cfg, "openrouter", "gemini")
    _orfree_only(cfg)
    upstream.responses["openrouter"] = [stream_reply("openai/gpt-5")]
    selected, stream = router.complete(request("auto", stream=True), headers=LABEL)
    assert selected == "gemini/gemini-3.5-flash-lite"
    assert list(stream)
    assert [c["provider"] for c in upstream.calls] == ["openrouter", "gemini"]


def test_streaming_missing_routed_model_fails_closed(cfg, router, upstream):
    only(cfg, "openrouter")
    add_orfree(cfg)
    upstream.responses["openrouter"] = [stream_reply(None)]
    with pytest.raises(RequestError):
        router.complete(request(stream=True), headers=LABEL)
    assert len(upstream.calls) == 1


def test_exception_type_is_exported():
    assert issubclass(RoutedModelError, Exception)
