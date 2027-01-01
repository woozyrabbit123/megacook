"""Training-model gates relocated from the removed OpenCode Go contributor tests.

OpenCode Go no longer carries training-enabled models, but the invariants they
covered still apply to any provider listed in TRAINING_MODELS (here kilo):
a training model must be declared training = true, and every request shape -
including dict content, dict tool-call arguments and response_format schemas -
is scanned before it reaches the upstream.
"""
import copy

import pytest

from megacook.config import ConfigError, TRAINING_MODELS, validate
from megacook.router import RequestError, Router
from megacook.store import Store

KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"
KILO = "kilo/kilo-auto/free"
LABEL = {"x-megacook-content-source": "technical"}
SK = "sk" + "-" + "proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"


def with_kilo(cfg, *, training=True):
    c = copy.deepcopy(cfg)
    for p in c["providers"].values():
        p["enabled"] = False
    c["extra_providers"] = {"kilo": KILO_BASE}
    model = {"id": "kilo-auto/free", "free": True, "rpm": 5, "daily": 20}
    if training:
        model["training"] = True
    c["providers"]["kilo"] = {
        "enabled": True, "anonymous": True, "no_personal_context": True,
        "base_url": KILO_BASE, "models": [model],
    }
    return c


@pytest.fixture
def kilo(cfg, store, upstream):
    v = validate(with_kilo(cfg))
    st = Store(v, store.clock)
    r = Router(v, st, transport=upstream.transport, env={}, rand=lambda: 0.5)
    return v, st, r


def test_kilo_auto_free_is_a_listed_training_model():
    assert "kilo-auto/free" in TRAINING_MODELS["kilo"]


def test_listed_training_model_must_declare_training(cfg):
    with pytest.raises(ConfigError, match="must be declared training = true"):
        validate(with_kilo(cfg, training=False))


def test_training_model_refuses_dict_shapes_before_upstream(kilo, upstream):
    c, st, r = kilo
    probes = [
        {"model": KILO, "messages": [{"role": "user", "content": {"text": "key " + SK}}]},
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}, {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "note", "arguments": {"text": SK}}}]}]},
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}],
         "response_format": {"type": "json_schema", "json_schema": {
             "name": "out", "schema": {"type": "object",
                                       "description": "api_key=" + "A1b2C3d4E5f6"}}}},
    ]
    for body in probes:
        with pytest.raises(RequestError) as err:
            r.complete(body, headers=LABEL)
        assert err.value.status == 403
        assert err.value.code == "training_data_refused"
    assert upstream.calls == []


def test_training_model_refuses_personal_and_health_in_dict_shapes(kilo, upstream):
    """Nested dict shapes must also catch personal-ID and health content."""
    c, st, r = kilo
    nhs = "943 476 5919"
    health = "patient record attached"
    probes = [
        {"model": KILO, "messages": [{"role": "user", "content": {"text": "NHS " + nhs}}]},
        {"model": KILO, "messages": [{"role": "user", "content": {"text": health}}]},
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}, {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "note", "arguments": {"nhs": nhs}}}]}]},
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}, {
            "role": "assistant",
            "tool_calls": [{"id": "c2", "type": "function", "function": {
                "name": "note", "arguments": {"text": health}}}]}]},
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}],
         "response_format": {"type": "json_schema", "json_schema": {
             "name": "out", "schema": {"type": "object",
                                       "description": "nhs=" + nhs}}}},
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}],
         "response_format": {"type": "json_schema", "json_schema": {
             "name": "out", "schema": {"type": "object",
                                       "description": health}}}},
    ]
    for body in probes:
        with pytest.raises(RequestError) as err:
            r.complete(body, headers=LABEL)
        assert err.value.status == 403
        assert err.value.code in ("personal_context_refused", "private_provider_required")
    assert upstream.calls == []


def test_training_model_serves_clean_labelled_request(kilo, upstream):
    c, st, r = kilo
    upstream.responses["kilo"] = [{"status": 200}]
    selected, _ = r.complete(
        {"model": KILO, "messages": [{"role": "user", "content": "hi"}]}, headers=LABEL)
    assert selected == KILO
    assert len(upstream.calls) == 1
