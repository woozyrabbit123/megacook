"""£0-mode guard: the shipped default must work end to end on free lanes only.

These tests fail if any core path starts to require a paid provider: the shipped
template enables nothing paid, a zero-key router starts and refuses work without
making a single upstream call, a router with free keys only ever lists free
models, and `megacook doctor` never calls a paid-free setup a failure.
"""
import copy
import os
import tomllib
from unittest.mock import patch

import pytest

from megacook import doctor
from megacook.config import (DEFAULT_TEMPLATE, OFFICIAL, PAID_PROVIDERS,
                             ConfigError, validate)
from megacook.router import RequestError, Router
from megacook.store import Store
from tests.conftest import Clock, FakeUpstream

ZERO_ENV = {"MEGACOOK_ENV_FILE": "/nonexistent/path/env"}


def _default_raw():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return tomllib.load(fh)


def _free_env(cfg):
    """A key for every provider the shipped template enables — nothing else."""
    env = {}
    for name, p in cfg["providers"].items():
        if not p.get("enabled", True):
            continue
        for field in ("api_key_env", "account_id_env"):
            var = p.get(field)
            if var:
                env[var] = "test-" + name
    return env


def test_shipped_template_enables_only_free_providers():
    raw = _default_raw()
    cfg = validate(copy.deepcopy(raw))
    enabled = [n for n, p in cfg["providers"].items() if p.get("enabled", True)]
    assert enabled, "the shipped template must enable the free providers"
    for name in cfg["providers"]:
        assert name not in PAID_PROVIDERS, f"{name} is a paid provider"
    for name in enabled:
        assert name in OFFICIAL, f"{name} is not on the free allowlist"
        for model in cfg["providers"][name].get("models", []):
            assert model.get("free") is True, f"{name}/{model.get('id')} is not declared free"
            if name == "openrouter" and model["id"] != "openrouter/free":
                assert model["id"].endswith(":free"), model["id"]


def test_enabling_a_paid_provider_is_refused():
    raw = _default_raw()
    raw["providers"]["nous"] = {"enabled": True, "models": [{"id": "x:free"}]}
    with pytest.raises(ConfigError):
        validate(raw)


def test_zero_keys_builds_a_router_and_refuses_with_no_upstream_calls(cfg):
    with patch.dict(os.environ, ZERO_ENV, clear=False):
        upstream = FakeUpstream()
        try:
            router = Router(cfg, Store(cfg, Clock()),
                            transport=upstream.transport, env={}, rand=lambda: 0.5,
                            sleep=lambda s: None)
            with pytest.raises(RequestError) as err:
                router.complete({"model": "auto",
                                 "messages": [{"role": "user", "content": "hello"}]},
                                headers={})
            assert err.value.status == 403
            assert err.value.code == "task_class_refused"
            assert upstream.calls == []
        finally:
            upstream.close()


def test_free_keys_only_route_to_free_models(cfg):
    upstream = FakeUpstream()
    try:
        router = Router(cfg, Store(cfg, Clock()),
                        transport=upstream.transport, env=_free_env(cfg), rand=lambda: 0.5,
                        sleep=lambda s: None)
        candidates = router.resolve("auto")
        assert candidates, "free keys must produce candidates"
        for provider, mid in candidates:
            assert provider not in PAID_PROVIDERS, provider
            assert provider in OFFICIAL, provider
            models = {m["id"]: m for m in cfg["providers"][provider].get("models", [])}
            assert models[mid].get("free") is True, f"{provider}/{mid}"
    finally:
        upstream.close()


def test_doctor_never_fails_a_keyless_machine(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "reason": "no GPU"})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: WARN"
    assert z["ok"] is True and z["requires_paid"] is False
    assert z["default_template_zero_cost"]["ok"] is True


def test_doctor_and_readme_never_advertise_a_paid_booster_lane(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": False, "tool": None, "reason": "no GPU"})
    text = doctor.render(report)
    assert "optional booster lane" not in text
    assert "hard-denied" in text
    readme = (DEFAULT_TEMPLATE.parent.parent / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Run megacook for £0", 1)[1].split("\n## ", 1)[0]
    assert "optional booster" not in section
    assert "hard-denied" in section


def test_doctor_never_calls_a_gpu_only_keyless_machine_ready(tmp_path):
    report = doctor.run_doctor(
        config_file=str(DEFAULT_TEMPLATE), env={},
        env_file=str(tmp_path / "missing"),
        gpu_probe=lambda: {"available": True, "tool": "nvidia-smi",
                           "devices": [{"name": "Big GPU", "memory": "24576",
                                        "driver": "999.1"}]})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: WARN"
    assert z["ready"] is False
    assert z["free_providers_routable"] == []
    assert "enable [local_models] to wire it into the router" in z["reason"]
