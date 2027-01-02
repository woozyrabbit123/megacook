"""detect_keys must fail closed on a malformed config template.

The template is the one input detect_keys used to trust completely: bad TOML
or a non-table providers/provider crashed the installer with a raw
traceback, enabled = "false" (a truthy string) counted as ready to route,
and whatever string sat in api_key_env was echoed in present/report/JSON --
so a key *value* pasted into that field was printed verbatim, breaking the
module's "only provider key names are reported, never values" promise.
"""
from __future__ import annotations

import json

import pytest

from megacook import config as config_mod
from megacook import resources

EMPTY = {"present": [], "ready_providers": [], "waiting_providers": []}
FAKE = "sk-FAKEVALUE123"


def detect(tmp_path, monkeypatch, template_text, env=None):
    template = tmp_path / "template.toml"
    template.write_text(template_text, encoding="utf-8")
    monkeypatch.setattr(config_mod, "DEFAULT_TEMPLATE", template)
    return resources.detect_keys(env=env or {}, env_file=str(tmp_path / "missing"))


# -- malformed template shape: clean fail-closed empty, no traceback ---------

@pytest.mark.parametrize("template_text", [
    "[providers.p\n",                       # bad TOML
    'providers = "x"\n',                    # providers is not a table
    "providers = [1, 2]\n",                 # providers is a list
    '[providers]\np = "x"\n',               # provider entry is not a table
    "[providers]\np = 7\n",
])
def test_malformed_template_fails_closed_empty(tmp_path, monkeypatch, template_text):
    keys = detect(tmp_path, monkeypatch, template_text, env={"MY_KEY": "dummy"})
    assert keys == EMPTY


def test_malformed_provider_does_not_poison_valid_provider(tmp_path, monkeypatch):
    keys = detect(
        tmp_path, monkeypatch,
        '[providers]\nbroken = "x"\n\n'
        '[providers.good]\nenabled = true\napi_key_env = "MY_KEY"\n',
        env={"MY_KEY": "dummy"},
    )
    assert keys == {"present": ["MY_KEY"], "ready_providers": ["good"],
                    "waiting_providers": []}


# -- enabled counts only when exactly boolean True ----------------------------

@pytest.mark.parametrize("enabled", ['"false"', '"true"', "1", '"yes"'])
def test_non_boolean_enabled_is_never_ready(tmp_path, monkeypatch, enabled):
    keys = detect(
        tmp_path, monkeypatch,
        f'[providers.p]\nenabled = {enabled}\napi_key_env = "MY_KEY"\n',
        env={"MY_KEY": "dummy"},
    )
    assert keys["ready_providers"] == []
    assert keys["waiting_providers"] == []
    # The (valid) key name is still reported present; only routing is refused.
    assert keys["present"] == ["MY_KEY"]


def test_enabled_true_missing_key_waits(tmp_path, monkeypatch):
    keys = detect(tmp_path, monkeypatch,
                  '[providers.p]\nenabled = true\napi_key_env = "MY_KEY"\n')
    assert keys == {"present": [], "ready_providers": [],
                    "waiting_providers": ["p"]}


# -- key names are validated and never echoed when invalid --------------------

@pytest.mark.parametrize("field_value", [
    f'"{FAKE}"',          # a pasted key value, not a name
    '"my_key"',           # lowercase: config.py refuses this name too
    '"9KEY"',             # digit start
    '"MY KEY"',           # space
    '"MY-KEY"',           # dash
    '""',                 # empty
    '["MY_KEY"]',         # non-string (used to raise TypeError: unhashable)
    "7",                  # non-string
    "true",               # non-string
    '"' + "A" * 200 + '"',  # absurd length
])
def test_invalid_api_key_env_never_echoed_or_ready(tmp_path, monkeypatch, field_value):
    keys = detect(
        tmp_path, monkeypatch,
        f"[providers.p]\nenabled = true\napi_key_env = {field_value}\n",
        env={"MY_KEY": "dummy", FAKE: "dummy"},
    )
    assert keys["present"] == []
    assert keys["ready_providers"] == []
    assert keys["waiting_providers"] == ["p"]
    assert FAKE not in repr(keys)


def test_secret_in_api_key_env_absent_from_report_and_json(tmp_path, monkeypatch):
    keys = detect(
        tmp_path, monkeypatch,
        f'[providers.p]\nenabled = true\napi_key_env = "{FAKE}"\n',
        env={FAKE: "dummy"},
    )
    facts = {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux",
        "init": "none", "container": False, "wsl": False,
        "cpu": {"logical": 4, "physical": 2, "model": None},
        "memory": {"total_mb": 8192, "available_mb": 4096, "swap_total_mb": 0,
                   "swap_free_mb": 0, "cgroup_limit_mb": None,
                   "effective_total_mb": 8192},
        "gpu": {"vendor": None, "name": None, "count": 0, "vram_mb": None,
                "vram_source": None},
        "keys": keys,
    }
    pl = resources.plan(facts)
    assert FAKE not in resources.report(facts, pl)
    assert FAKE not in json.dumps({"facts": facts, "plan": pl})


def test_invalid_account_id_env_blocks_ready_without_echo(tmp_path, monkeypatch):
    keys = detect(
        tmp_path, monkeypatch,
        '[providers.p]\nenabled = true\napi_key_env = "MY_KEY"\n'
        f'account_id_env = "{FAKE}"\n',
        env={"MY_KEY": "dummy", FAKE: "dummy"},
    )
    assert keys == {"present": ["MY_KEY"], "ready_providers": [],
                    "waiting_providers": ["p"]}
    assert FAKE not in repr(keys)


def test_malformed_provider_name_never_echoed(tmp_path, monkeypatch):
    keys = detect(
        tmp_path, monkeypatch,
        f'[providers."{FAKE}"]\nenabled = true\napi_key_env = "MY_KEY"\n',
        env={"MY_KEY": "dummy"},
    )
    assert keys == EMPTY
    assert FAKE not in repr(keys)


# -- env values: only a non-empty string counts as present --------------------

@pytest.mark.parametrize("value", [None, 7, True, ["dummy"], "   "])
def test_non_string_or_blank_env_value_not_present(tmp_path, monkeypatch, value):
    keys = detect(
        tmp_path, monkeypatch,
        '[providers.p]\nenabled = true\napi_key_env = "MY_KEY"\n',
        env={"MY_KEY": value},
    )
    assert keys == {"present": [], "ready_providers": [],
                    "waiting_providers": ["p"]}


# -- valid templates keep their exact return shape ----------------------------

def test_valid_template_ready_and_waiting(tmp_path, monkeypatch):
    keys = detect(
        tmp_path, monkeypatch,
        '[providers.ready]\nenabled = true\napi_key_env = "MY_KEY"\n'
        'account_id_env = "MY_ACCOUNT"\n\n'
        '[providers.waiting]\nenabled = true\napi_key_env = "OTHER_KEY"\n\n'
        '[providers.off]\nenabled = false\napi_key_env = "MY_KEY"\n\n'
        "[providers.nokey]\nenabled = true\n",
        env={"MY_KEY": "dummy", "MY_ACCOUNT": "dummy"},
    )
    assert keys == {"present": ["MY_ACCOUNT", "MY_KEY"],
                    "ready_providers": ["ready"],
                    "waiting_providers": ["waiting"]}
