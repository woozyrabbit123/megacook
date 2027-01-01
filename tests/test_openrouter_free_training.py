"""openrouter/free is training-enabled: training = true + no_personal_context = true.

OpenRouter's auto free router ("openrouter/free") picks a free model per call and
some free models train on prompts, so the config must declare it training = true
and keep the openrouter provider off the private-provider allowlist. The router
then refuses it unless privacy.training_data_ok passes.
"""
import copy
import tomllib

import pytest

from megacook.config import DEFAULT_TEMPLATE, ConfigError, validate


def _raw_config():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return tomllib.load(fh)


def _with_orfree(raw=None, *, training=True, no_personal_context=True):
    cfg = copy.deepcopy(raw if raw is not None else _raw_config())
    p = cfg["providers"]["openrouter"]
    if no_personal_context:
        p["no_personal_context"] = True
    model = {"id": "openrouter/free", "free": True, "rpm": 20, "daily": 1000}
    if training:
        model["training"] = True
    p.setdefault("models", []).append(model)
    return cfg


def test_orfree_declared_training_with_no_personal_context_is_valid():
    cfg = validate(_with_orfree())
    spec = next(m for m in cfg["providers"]["openrouter"]["models"]
                if m["id"] == "openrouter/free")
    assert spec["training"] is True
    assert cfg["providers"]["openrouter"]["no_personal_context"] is True


def test_orfree_without_training_flag_is_refused():
    with pytest.raises(ConfigError, match="openrouter/free.*trains on request data.*training = true"):
        validate(_with_orfree(training=False))


def test_orfree_training_without_no_personal_context_is_refused():
    with pytest.raises(ConfigError, match="openrouter.*must set no_personal_context = true"):
        validate(_with_orfree(no_personal_context=False))


def test_ordinary_openrouter_free_model_still_cannot_claim_training():
    raw = _raw_config()
    raw["providers"]["openrouter"]["no_personal_context"] = True
    model = next(m for m in raw["providers"]["openrouter"]["models"]
                 if m["id"].endswith(":free"))
    model["training"] = True
    with pytest.raises(ConfigError, match="training = true is not verified for this model"):
        validate(raw)


def test_shipped_default_template_stays_valid():
    # The template ships openrouter/free absent, so nothing changes for a fresh install.
    cfg = validate(_raw_config())
    ids = [m["id"] for m in cfg["providers"]["openrouter"]["models"]]
    assert "openrouter/free" not in ids
    assert not cfg["providers"]["openrouter"].get("no_personal_context")
