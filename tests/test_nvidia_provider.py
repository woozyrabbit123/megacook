"""NVIDIA build.nvidia.com free provider: allowlist, disabled template, key gating.

Facts checked 2026-12-30 from build.nvidia.com (llms.txt, help-center-faq.yaml,
copy.yaml) and live probes against https://integrate.api.nvidia.com/v1:
- free trial tier, rate-limited only (no per-token billing), documented up to
  40 RPM and 10,000 requests/day for most models, limits vary per model;
- the old openai/gpt-oss-120b and openai/gpt-oss-20b ids return HTTP 410
  (end of life), so they are refused and NOT allowlisted;
- three ids answered 200 with real content: nvidia/nemotron-3-ultra-550b-a55b,
  nvidia/nemotron-3.5-lightning-30b-a3b, qwen/qwen4-35b-a3b. All are reasoning
  models that returned null content at 32 tokens -> min_output_tokens = 512.
"""
import copy
import tomllib

import pytest

from megacook import secgate
from megacook.config import DEFAULT_TEMPLATE, FREE_IDS, OFFICIAL, ConfigError, validate
from megacook.router import RequestError, Router
from megacook.store import Store

NV = "nvidia"
BASE = "https://integrate.api.nvidia.com/v1"
NV_MODELS = (
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "qwen/qwen4-35b-a3b",
)
EOL = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


def nv_models():
    return [
        {"id": mid, "free": True, "rpm": 40, "daily": 10000,
         "min_output_tokens": 512, "max_output_tokens": 2048}
        for mid in NV_MODELS
    ]


def nv_provider(**over):
    p = {
        "enabled": True, "base_url": BASE, "api_key_env": "NVIDIA_API_KEY",
        "rpm": 40, "daily": 10000, "reset_timezone": "UTC", "reset_time": "00:00",
        "models": nv_models(),
    }
    p.update(over)
    return p


def with_nv(cfg, only_nv=True, **over):
    c = copy.deepcopy(cfg)
    if only_nv:
        for name, p in c["providers"].items():
            p["enabled"] = False
    c["providers"][NV] = nv_provider(**over)
    return validate(c)


@pytest.fixture
def nv(cfg, clock, upstream):
    c = with_nv(cfg)
    st = Store(c, clock)
    r = Router(c, st, transport=upstream.transport,
               env={"NVIDIA_API_KEY": "test-nvidia"}, rand=lambda: 0.5)
    return c, st, r


def req(model, content="def add(a, b):\n    return a + b\n"):
    return {"model": model, "messages": [{"role": "user", "content": content}]}


# ---------------------------------------------------------------- allowlist


def test_nvidia_is_a_builtin_provider():
    assert OFFICIAL[NV] == BASE
    assert set(FREE_IDS[NV]) == set(NV_MODELS)


def test_template_ships_nvidia_disabled_and_valid():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        c = validate(tomllib.load(fh))
    p = c["providers"][NV]
    assert p["enabled"] is False
    assert p["base_url"] == BASE
    assert p["api_key_env"] == "NVIDIA_API_KEY"
    assert [m["id"] for m in p["models"]] == list(NV_MODELS)
    assert all(m["free"] is True for m in p["models"])
    assert all(m["min_output_tokens"] == 512 for m in p["models"])


def test_nvidia_config_validates_when_enabled(cfg):
    c = with_nv(cfg)
    p = c["providers"][NV]
    assert p["base_url"] == BASE
    assert [m["id"] for m in p["models"]] == list(NV_MODELS)


def test_end_of_life_gpt_oss_ids_are_refused(cfg):
    for dead in EOL:
        c = copy.deepcopy(cfg)
        models = nv_models() + [{"id": dead, "free": True, "rpm": 1, "daily": 1}]
        c["providers"][NV] = nv_provider(models=models)
        with pytest.raises(ConfigError, match="not an allowlisted free model id"):
            validate(c)


def test_nvidia_refuses_unlisted_model_id(cfg):
    c = copy.deepcopy(cfg)
    models = nv_models() + [{"id": "minimaxai/minimax-m3.1-flash", "free": True, "rpm": 1, "daily": 1}]
    c["providers"][NV] = nv_provider(models=models)
    with pytest.raises(ConfigError, match="not an allowlisted free model id"):
        validate(c)


def test_nvidia_refuses_wrong_base_url(cfg):
    c = copy.deepcopy(cfg)
    c["providers"][NV] = nv_provider(base_url="https://api.nvidia.com/v1")
    with pytest.raises(ConfigError, match="verified endpoint"):
        validate(c)


def test_nvidia_model_must_be_marked_free(cfg):
    c = copy.deepcopy(cfg)
    models = nv_models()
    models[0].pop("free")
    c["providers"][NV] = nv_provider(models=models)
    with pytest.raises(ConfigError, match="free = true"):
        validate(c)


def test_nvidia_min_output_tokens_must_not_exceed_cap(cfg):
    c = copy.deepcopy(cfg)
    models = nv_models()
    models[0]["max_output_tokens"] = 256  # floor stays 512
    c["providers"][NV] = nv_provider(models=models)
    with pytest.raises(ConfigError, match="min_output_tokens"):
        validate(c)


def test_secgate_nvidia_routes_are_all_allowlisted():
    routes = secgate.attempts({"NVIDIA_API_KEY": "n"})
    nv = [mid for prov, mid in routes if prov == NV]
    assert nv
    assert set(nv) <= set(FREE_IDS[NV])


# ---------------------------------------------------------------- key gating


def test_nvidia_without_key_is_skipped_not_called(cfg, clock, upstream):
    c = with_nv(cfg)
    r = Router(c, Store(c, clock), transport=upstream.transport, env={}, rand=lambda: 0.5)
    assert r.models() == []
    assert r.credentials(NV)[0] == ""
    with pytest.raises(RequestError) as e:
        r.complete(req(f"{NV}/{NV_MODELS[0]}"))
    assert e.value.status == 400
    assert upstream.calls == []


def test_nvidia_min_output_tokens_reaches_upstream_request(nv, upstream):
    """A small client max_tokens is raised to the model's floor on the wire."""
    c, st, r = nv
    upstream.responses[NV] = [{"status": 200}]
    body = req(NV_MODELS[0], "hi")
    body["max_tokens"] = 32
    r.complete(body)
    assert len(upstream.calls) == 1
    assert upstream.calls[0]["body"]["max_tokens"] == 512


def test_nvidia_routes_with_key_and_bearer(nv, upstream):
    c, st, r = nv
    assert r.models() == [(NV, mid) for mid in NV_MODELS]
    ids = [m["id"] for m in r.list_models()["data"]]
    for mid in NV_MODELS:
        assert f"{NV}/{mid}" in ids
    selected, _ = r.complete(req("auto"))
    assert selected == f"{NV}/{NV_MODELS[0]}"
    assert upstream.calls[-1]["provider"] == NV
    assert upstream.calls[-1]["authorization"] == "Bearer test-nvidia"
    assert st.status(NV, NV_MODELS[0])["available"] is True
