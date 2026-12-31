"""Anonymous (keyless) extra provider lanes: config, listing, routing, headers."""
import copy

import pytest

from megacook.config import ConfigError, validate
from megacook.router import ANONYMOUS_KEY, RequestError, Router
from megacook.store import Store

OVH_BASE = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
OVH_MODEL = "Mistral-Small-3.2-24B-Instruct-2506"
OVH = f"ovh/{OVH_MODEL}"
POLL_BASE = "https://text.pollinations.ai"
KILO_BASE = "https://ai-gateway.kilo.ai/api/v1"
KILO = "kilo/kilo-auto/free"


def request(model="auto"):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def add_ovh(cfg):
    cfg["extra_providers"] = {"ovh": OVH_BASE}
    cfg["providers"]["ovh"] = {
        "enabled": True,
        "anonymous": True,
        "base_url": OVH_BASE,
        "models": [{"id": OVH_MODEL, "free": True, "rpm": 2, "daily": 20}],
    }
    return cfg


def test_anonymous_provider_is_listed_and_routed_without_key(cfg, store, upstream):
    cfg = add_ovh(cfg)
    only(cfg, "ovh")
    vcfg = validate(cfg)
    store = Store(vcfg, store.clock)
    router = Router(vcfg, store, transport=upstream.transport, env={}, rand=lambda: 0.5)

    assert router.credentials("ovh") == (ANONYMOUS_KEY, OVH_BASE)
    assert router.models() == [("ovh", OVH_MODEL)]
    ids = [m["id"] for m in router.list_models()["data"]]
    assert ids == ["auto", OVH]

    upstream.responses["ovh"] = [{"status": 200}]
    selected, _ = router.complete(request(OVH))
    assert selected == OVH
    assert upstream.calls[-1]["provider"] == "ovh"
    assert upstream.calls[-1]["authorization"] is None
    assert "authorization" not in upstream.calls[-1]["headers"]
    assert upstream.calls[-1]["path"].endswith("/chat/completions")


def test_anonymous_provider_can_serve_auto_without_key(cfg, store, upstream):
    cfg = add_ovh(cfg)
    only(cfg, "ovh")
    vcfg = validate(cfg)
    store = Store(vcfg, store.clock)
    router = Router(vcfg, store, transport=upstream.transport, env={}, rand=lambda: 0.5)

    upstream.responses["ovh"] = [{"status": 200}]
    selected, _ = router.complete(request("auto"))
    assert selected == OVH
    assert upstream.calls[-1]["authorization"] is None


def test_keyed_provider_still_needs_a_key(cfg, store, upstream):
    cfg["extra_providers"] = {"zextra": "https://api.z.ai/api/paas/v4"}
    cfg["providers"]["zextra"] = {
        "enabled": True,
        "base_url": "https://api.z.ai/api/paas/v4",
        "api_key_env": "ZEXTRA_API_KEY",
        "models": [{"id": "glm-4.7-flash", "free": True, "rpm": 5, "daily": 20}],
    }
    only(cfg, "zextra")
    vcfg = validate(cfg)
    store = Store(vcfg, store.clock)
    router = Router(vcfg, store, transport=upstream.transport, env={}, rand=lambda: 0.5)

    assert router.credentials("zextra") == ("", "https://api.z.ai/api/paas/v4")
    assert router.models() == []
    assert [m["id"] for m in router.list_models()["data"]] == ["auto"]
    with pytest.raises(RequestError) as e:
        router.complete(request("zextra/glm-4.7-flash"))
    assert e.value.status == 400
    assert upstream.calls == []

    router.env["ZEXTRA_API_KEY"] = "test-zextra"
    upstream.responses["zextra"] = [{"status": 200}]
    selected, _ = router.complete(request("zextra/glm-4.7-flash"))
    assert selected == "zextra/glm-4.7-flash"
    assert upstream.calls[-1]["authorization"] == "Bearer test-zextra"


@pytest.mark.parametrize("change", ["api_key_env", "non_bool", "bad_model", "unmarked", "paid"])
def test_anonymous_config_validation_and_free_allowlist(cfg, change):
    cfg = add_ovh(cfg)
    if change == "api_key_env":
        cfg["providers"]["ovh"]["api_key_env"] = "OVH_API_KEY"
    elif change == "non_bool":
        cfg["providers"]["ovh"]["anonymous"] = "yes"
    elif change == "bad_model":
        # Free ids are pinned for the verified anonymous lanes.
        cfg["providers"]["ovh"]["models"][0]["id"] = "some-paid-model"
    elif change == "unmarked":
        cfg["providers"]["ovh"]["models"][0]["free"] = False
    elif change == "paid":
        # The hard paid deny still applies to anonymous extra providers.
        cfg["extra_providers"]["nous"] = "https://inference-api.nousresearch.com/v1"
        cfg["providers"]["nous"] = {
            "enabled": True,
            "anonymous": True,
            "base_url": "https://inference-api.nousresearch.com/v1",
            "models": [{"id": "upstage/solar-mini-4-5:free", "free": True, "rpm": 5, "daily": 30}],
        }
    with pytest.raises(ConfigError):
        validate(cfg)


def test_anonymous_provider_can_override_chat_path(cfg, store, upstream):
    cfg["extra_providers"] = {"pollinations": POLL_BASE}
    cfg["providers"]["pollinations"] = {
        "enabled": True,
        "anonymous": True,
        "base_url": POLL_BASE,
        "chat_path": "/openai",
        "models": [{"id": "openai", "free": True, "rpm": 1, "daily": 30}],
    }
    only(cfg, "pollinations")
    vcfg = validate(cfg)
    assert vcfg["providers"]["pollinations"]["chat_path"] == "/openai"
    store = Store(vcfg, store.clock)
    router = Router(vcfg, store, transport=upstream.transport, env={}, rand=lambda: 0.5)

    upstream.responses["pollinations"] = [{"status": 200}]
    selected, _ = router.complete(request("pollinations/openai"))
    assert selected == "pollinations/openai"
    assert upstream.calls[-1]["path"].endswith("/pollinations/openai")
    assert upstream.calls[-1]["authorization"] is None


@pytest.mark.parametrize("bad", ["openai", "https://evil.example/openai", "/../secret", "/a//b", 5])
def test_chat_path_must_be_a_relative_path(cfg, bad):
    cfg = add_ovh(cfg)
    cfg["providers"]["ovh"]["chat_path"] = bad
    with pytest.raises(ConfigError):
        validate(cfg)


def test_training_anonymous_lane_keeps_content_source_discipline(cfg, store, upstream):
    cfg["extra_providers"] = {"kilo": KILO_BASE}
    cfg["providers"]["kilo"] = {
        "enabled": True,
        "anonymous": True,
        "no_personal_context": True,
        "base_url": KILO_BASE,
        "models": [{"id": "kilo-auto/free", "free": True, "rpm": 5, "daily": 20,
                    "training": True}],
    }
    only(cfg, "kilo")
    vcfg = validate(cfg)
    store = Store(vcfg, store.clock)
    router = Router(vcfg, store, transport=upstream.transport, env={}, rand=lambda: 0.5)

    assert router.models() == [("kilo", "kilo-auto/free")]
    with pytest.raises(RequestError) as e:
        router.complete(request(KILO))
    assert e.value.code in {"personal_context_refused", "training_data_refused"}
    assert upstream.calls == []

    upstream.responses["kilo"] = [{"status": 200}]
    selected, _ = router.complete(request(KILO), headers={"x-megacook-content-source": "technical"})
    assert selected == KILO
    assert upstream.calls[-1]["authorization"] is None


def test_anonymous_provider_survives_doctor_without_key(cfg):
    from megacook import doctor

    cfg = add_ovh(copy.deepcopy(cfg))
    rows, key_rows = doctor._inspect_providers(cfg, {}, {})
    row = next(r for r in rows if r["name"] == "ovh")
    assert row["status"] == "ok"
    assert row["key_present"] is True
    assert row["routable"] is True
    assert row["detail"].startswith("routable (anonymous")
    assert all(k["provider"] != "ovh" for k in key_rows)
