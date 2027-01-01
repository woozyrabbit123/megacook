"""Built-in local model lane (#245): config, routing policies, discover."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.config import ConfigError, validate
from megacook.local_models import discover, is_cloud_model_id, proposed_snippet
from megacook.router import RequestError, Router
from megacook.store import Store

LOCAL_URL = "http://127.0.0.1:11434/v1"


def request(model="auto", content="hi", **extra):
    return {"model": model, "messages": [{"role": "user", "content": content}], **extra}


def enable_local(cfg, policy="fallback", models=("llama3.1:8b",), url=LOCAL_URL, **kw):
    cfg["local_models"] = {
        "enabled": True, "policy": policy, "endpoints": [url],
        "models": list(models), **kw,
    }
    return cfg


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


def make_router(cfg, store, upstream, env=None):
    vcfg = validate(cfg)
    clock = store.clock
    store = Store(vcfg, clock)
    return vcfg, Router(vcfg, store, transport=upstream.transport,
                        env=env or {}, rand=lambda: 0.5,
                        sleep=lambda seconds: clock.advance(seconds))


def test_local_lane_listed_and_keyless_json_and_stream(cfg, store, upstream):
    enable_local(cfg)
    only(cfg)  # no cloud provider enabled: keyless machine still answers
    vcfg, router = make_router(cfg, store, upstream)
    assert vcfg["providers"]["local"]["anonymous"] is True
    assert router.models() == [("local", "llama3.1:8b")]
    assert [m["id"] for m in router.list_models()["data"]] == ["auto", "local/llama3.1:8b"]

    upstream.responses["local"] = [{"status": 200}]
    selected, _ = router.complete(request())
    assert selected == "local/llama3.1:8b"
    assert upstream.calls[-1]["authorization"] is None

    upstream.responses["local"] = [{"status": 200}]
    selected, stream = router.complete(request(stream=True))
    assert selected == "local/llama3.1:8b"
    assert b"hello" in b"".join(stream)


def test_validate_is_idempotent_with_local_lane(cfg):
    enable_local(cfg)
    vcfg = validate(cfg)
    again = validate(vcfg)
    assert again["providers"]["local"]["base_url"] == LOCAL_URL
    assert [m["id"] for m in again["providers"]["local"]["models"]] == ["llama3.1:8b"]


@pytest.mark.parametrize("url", [
    "http://localhost:11434/v1",          # hostname, even localhost
    "http://192.168.1.10:11434/v1",       # LAN, not loopback
    "http://8.8.8.8:11434/v1",
    "https://127.0.0.1:11434/v1",         # plain http loopback only
    "http://user@127.0.0.1:11434/v1",     # credentials
    "http://127.0.0.1:11434/v1?x=1",
    "http://127.0.0.1/v1",                # explicit port required
    "http://127.0.0.1:11434/../v1",
    "http://[::ffff:127.0.0.1]:11434/v1",  # v4-mapped is not literal loopback here
])
def test_local_endpoint_must_be_literal_loopback(cfg, url):
    enable_local(cfg, url=url)
    with pytest.raises(ConfigError):
        validate(cfg)


def test_local_ipv6_loopback_accepted(cfg):
    enable_local(cfg, url="http://[::1]:8080/v1")
    vcfg = validate(cfg)
    assert vcfg["providers"]["local"]["base_url"] == "http://[::1]:8080/v1"


@pytest.mark.parametrize("model", ["gpt-oss:120b-cloud", "qwen3-coder:480b-cloud",
                                   "some:cloud", "cloud-model", "has space", ""])
def test_cloud_and_invalid_model_ids_rejected(cfg, model):
    enable_local(cfg, models=(model,))
    with pytest.raises(ConfigError):
        validate(cfg)


def test_is_cloud_model_id():
    assert is_cloud_model_id("gpt-oss:120b-cloud")
    assert is_cloud_model_id("x:cloud")
    assert not is_cloud_model_id("llama3.1:8b")
    assert not is_cloud_model_id("cloudy-7b")


@pytest.mark.parametrize("section", [
    {"enabled": True, "endpoints": [], "models": ["m"]},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": []},
    {"enabled": True, "policy": "sometimes", "endpoints": [LOCAL_URL], "models": ["m"]},
    {"enabled": "yes", "endpoints": [LOCAL_URL], "models": ["m"]},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": ["m", "m"]},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": ["m"], "max_concurrency": 0},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": ["m"], "max_concurrency": True},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": ["m"], "queue_timeout_seconds": -1},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": ["m"], "recheck_seconds": 0},
    {"enabled": True, "endpoints": [LOCAL_URL], "models": ["m"], "surprise": 1},
])
def test_local_config_validation(cfg, section):
    cfg["local_models"] = section
    with pytest.raises(ConfigError):
        validate(cfg)


def test_local_disabled_by_default(cfg, store, upstream):
    vcfg, router = make_router(cfg, store, upstream)
    assert vcfg["local_models"]["enabled"] is False
    assert "local" not in vcfg["providers"]
    assert all(p != "local" for p, _ in router.models())


def test_multiple_endpoints_get_own_providers_and_models(cfg, store, upstream):
    cfg["local_models"] = {
        "enabled": True,
        "endpoints": [
            {"url": LOCAL_URL, "models": ["llama3.1:8b"]},
            {"url": "http://127.0.0.1:8080/v1", "models": ["qwen2.5-coder:7b"]},
        ],
        "models": [],
    }
    only(cfg)
    vcfg, router = make_router(cfg, store, upstream)
    assert router.models() == [("local", "llama3.1:8b"), ("local-2", "qwen2.5-coder:7b")]


def cloud_and_local(cfg, store, upstream, policy):
    enable_local(cfg, policy=policy)
    only(cfg, "groq")
    env = {"GROQ_API_KEY": "test-groq"}
    return make_router(cfg, store, upstream, env=env)


def test_fallback_policy_uses_cloud_first_then_local(cfg, store, upstream):
    _, router = cloud_and_local(cfg, store, upstream, "fallback")
    upstream.responses["groq"] = [{"status": 200}]
    selected, _ = router.complete(request())
    assert selected.startswith("groq/")
    assert all(c["provider"] != "local" for c in upstream.calls)


def test_fallback_policy_falls_back_to_local_when_cloud_fails(cfg, store, upstream):
    _, router = cloud_and_local(cfg, store, upstream, "fallback")
    # Every groq model 429s; local must be tried after the cloud lanes.
    upstream.responses["groq"] = [{"status": 429}] * 10
    upstream.responses["local"] = [{"status": 200}]
    selected, _ = router.complete(request())
    assert selected == "local/llama3.1:8b"
    providers = [c["provider"] for c in upstream.calls]
    assert providers.index("local") > providers.index("groq")


def test_prefer_policy_uses_local_first(cfg, store, upstream):
    _, router = cloud_and_local(cfg, store, upstream, "prefer")
    upstream.responses["local"] = [{"status": 200}]
    selected, _ = router.complete(request())
    assert selected == "local/llama3.1:8b"
    assert all(c["provider"] != "groq" for c in upstream.calls)


def test_local_only_never_contacts_cloud(cfg, store, upstream):
    _, router = cloud_and_local(cfg, store, upstream, "fallback")
    upstream.responses["local"] = [{"status": 200}]
    selected, _ = router.complete(request(), headers={"x-megacook-local-only": "1"})
    assert selected == "local/llama3.1:8b"
    assert all(c["provider"] == "local" for c in upstream.calls)


def test_local_only_model_alias_and_failure_without_cloud(cfg, store, upstream):
    _, router = cloud_and_local(cfg, store, upstream, "fallback")
    upstream.responses["local"] = [{"status": 503}] * 10
    upstream.responses["groq"] = [{"status": 200}]
    with pytest.raises(RequestError):
        router.complete(request("local"))
    assert all(c["provider"] == "local" for c in upstream.calls)


def test_local_only_with_no_local_lane_fails_closed(cfg, store, upstream, env):
    only(cfg, "groq")
    _, router = make_router(cfg, store, upstream, env=env)
    with pytest.raises(RequestError) as e:
        router.complete(request(), headers={"x-megacook-local-only": "true"})
    assert e.value.status == 503
    assert upstream.calls == []


def test_local_only_bad_header_value_rejected(cfg, store, upstream):
    _, router = cloud_and_local(cfg, store, upstream, "fallback")
    with pytest.raises(RequestError) as e:
        router.complete(request(), headers={"x-megacook-local-only": "maybe"})
    assert e.value.status == 400
    assert upstream.calls == []


def test_private_request_needs_private_providers_listing(cfg, store, upstream):
    enable_local(cfg, policy="prefer")
    only(cfg, "groq")
    env = {"GROQ_API_KEY": "test-groq"}
    # Not listed: private request must not go to local (nor groq).
    _, router = make_router(cfg, store, upstream, env=env)
    with pytest.raises(RequestError):
        router.complete(request(content="my NHS number is 123 456 7881, summarise my diagnosis"))
    assert upstream.calls == []

    cfg2 = enable_local(cfg, policy="prefer")
    cfg2["security"]["private_providers"] = ["local"]
    _, router2 = make_router(cfg2, store, upstream, env=env)
    upstream.responses["local"] = [{"status": 200}]
    selected, _ = router2.complete(
        request(content="my NHS number is 123 456 7881, summarise my diagnosis"))
    assert selected == "local/llama3.1:8b"


def test_kill_switch_blocks_local_lane(cfg, store, upstream, tmp_path):
    enable_local(cfg, policy="prefer")
    only(cfg)
    vcfg, router = make_router(cfg, store, upstream)
    switch = tmp_path / "kill-switch"
    vcfg["security"]["kill_switch_path"] = str(switch)
    switch.write_text("on")
    with pytest.raises(RequestError) as e:
        router.complete(request())
    assert e.value.code == "kill_switch"
    assert upstream.calls == []


def test_unreachable_local_is_cooled_for_recheck_window(cfg, store, upstream, clock):
    enable_local(cfg, policy="prefer", recheck_seconds=60)
    only(cfg, "groq")
    env = {"GROQ_API_KEY": "test-groq"}
    vcfg = validate(cfg)
    store = Store(vcfg, clock)
    calls = []

    def transport(provider, url, payload, headers, timeout):
        calls.append(provider)
        if provider == "local":
            raise ConnectionRefusedError("down")
        return upstream.transport(provider, url, payload, headers, timeout)

    router = Router(vcfg, store, transport=transport, env=env, rand=lambda: 0.5,
                    sleep=lambda s: clock.advance(s))
    upstream.responses["groq"] = [{"status": 200}, {"status": 200}]
    selected, _ = router.complete(request())
    assert selected.startswith("groq/")
    assert calls.count("local") == 1
    # Within the recheck window the down server is not retried (no added delay).
    selected, _ = router.complete(request())
    assert selected.startswith("groq/")
    assert calls.count("local") == 1
    # After the window it is passively rechecked.
    clock.advance(61)
    upstream.responses["local"] = [{"status": 200}]
    router.transport = upstream.transport
    selected, _ = router.complete(request())
    assert selected == "local/llama3.1:8b"


def test_local_concurrency_bound_queues_briefly(cfg, store, upstream):
    enable_local(cfg, max_concurrency=1, queue_timeout_seconds=5)
    only(cfg)
    _, router = make_router(cfg, store, upstream)
    slot = router._slots["local"]
    assert slot.acquire(blocking=False)
    upstream.responses["local"] = [{"status": 200}]
    result = {}

    def run():
        try:
            result["selected"] = router.complete(request())[0]
        except Exception as e:  # noqa: BLE001
            result["error"] = e

    t = threading.Thread(target=run)
    t.start()
    threading.Event().wait(0.3)
    assert upstream.calls == []  # queued, not admitted past the bound
    slot.release()
    t.join(timeout=10)
    assert result.get("selected") == "local/llama3.1:8b"


class FakeLocalServer:
    def __init__(self, models, redirect=False):
        fake = self
        fake.models = models
        fake.redirect = redirect
        fake.hits = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                fake.hits.append(self.path)
                if fake.redirect:
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:9/v1/models")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = json.dumps({"object": "list", "data": [
                    {"id": m, "object": "model"} for m in fake.models]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def test_discover_probes_loopback_and_filters_cloud_models():
    server = FakeLocalServer(["llama3.1:8b", "gpt-oss:120b-cloud"])
    try:
        results = discover([server.url], timeout=2)
    finally:
        server.close()
    assert results == [{"url": server.url, "models": ["llama3.1:8b"],
                        "rejected_cloud_models": ["gpt-oss:120b-cloud"]}]
    snippet = proposed_snippet(results)
    assert "[local_models]" in snippet
    assert "llama3.1:8b" in snippet
    assert "120b-cloud" not in snippet


def test_discover_refuses_redirect_and_non_loopback():
    server = FakeLocalServer(["m"], redirect=True)
    try:
        assert discover([server.url], timeout=2) == []
    finally:
        server.close()
    with pytest.raises(ValueError):
        discover(["http://192.168.1.10:11434/v1"], timeout=0.1)
    with pytest.raises(ValueError):
        discover(["http://localhost:11434/v1"], timeout=0.1)


def test_discover_unreachable_is_empty_not_error():
    assert discover(["http://127.0.0.1:9/v1"], timeout=0.5) == []


def test_cli_local_discover_prints_snippet_without_writing_config(tmp_path, monkeypatch, capsys):
    from megacook import cli

    server = FakeLocalServer(["llama3.1:8b"])
    cfg_path = tmp_path / "config.toml"
    try:
        monkeypatch.setattr(cli, "load", lambda path=None: validate({
            **_minimal_cfg(),
            "local_models": {"enabled": False, "endpoints": [server.url],
                             "models": ["llama3.1:8b"]},
        }))
        rc = cli.main(["--config", str(cfg_path), "local", "discover"])
    finally:
        server.close()
    out = capsys.readouterr().out
    assert rc == 0
    assert "llama3.1:8b" in out
    assert "[local_models]" in out
    assert not cfg_path.exists()  # discover never rewrites/creates config


def _minimal_cfg():
    import tomllib
    from megacook.config import DEFAULT_TEMPLATE
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return tomllib.load(fh)
