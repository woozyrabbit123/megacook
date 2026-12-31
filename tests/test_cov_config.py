"""Behavioural coverage for config validation, permissions and env loading."""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path

import pytest

from megacook import config
from megacook.config import ConfigError, DEFAULT_TEMPLATE, validate

BASE = tomllib.loads(DEFAULT_TEMPLATE.read_text(encoding="utf-8"))


def _base() -> dict:
    return copy.deepcopy(BASE)


def _set(section, key, value):
    def mutate(cfg):
        if section not in cfg:
            cfg[section] = {}
        cfg[section][key] = value
    return mutate


def _provider(name, key, value):
    def mutate(cfg):
        cfg["providers"][name][key] = value
    return mutate


def _cohere_model_rpm(cfg):
    cfg["providers"]["cohere"]["models"][0]["rpm"] = 11


def _duplicate_model(cfg):
    models = cfg["providers"]["opencode-go"]["models"]
    models.append(copy.deepcopy(models[0]))


def _set_provider_model(name, key, value):
    def mutate(cfg):
        cfg["providers"][name]["models"][0][key] = value
    return mutate


# -- permissions and loopback -------------------------------------------------

def test_kill_switch_directory_must_be_root_owned(tmp_path, monkeypatch):
    """A root-owned config/dir still refuses a non-root kill-switch directory."""
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "0")
    p = tmp_path / "config.toml"
    p.write_text("x = 1\n")
    p.chmod(0o444)
    switch_dir = tmp_path / "kill"
    switch_dir.mkdir()
    switch_dir.chmod(0o555)
    tmp_path.chmod(0o555)
    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self in (p, tmp_path):
            # Pretend the config file and its directory are owned by root.
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                   0, st.st_gid, st.st_size, st.st_atime,
                                   st.st_mtime, st.st_ctime))
        return st

    monkeypatch.setattr(Path, "stat", fake_stat)
    try:
        with pytest.raises(ConfigError, match="kill-switch directory .* must be owned by root"):
            config.check_config_permissions(p, kill_switch_path=str(switch_dir / "switch"))
    finally:
        tmp_path.chmod(0o755)
        switch_dir.chmod(0o755)
        p.chmod(0o644)


def test_loopback_localhost_requires_every_resolved_address_to_be_loopback(monkeypatch):
    monkeypatch.setattr(config.socket, "getaddrinfo", lambda *a, **k: [])
    assert config._loopback_http_host("localhost") is False
    with pytest.raises(ConfigError, match="plain HTTP is only allowed for loopback"):
        validate(_base_with_extra_provider())

    monkeypatch.setattr(
        config.socket, "getaddrinfo",
        lambda *a, **k: [(config.socket.AF_INET, config.socket.SOCK_STREAM, 6, "", ("not-an-ip", 0))],
    )
    assert config._loopback_http_host("localhost") is False
    with pytest.raises(ConfigError, match="plain HTTP is only allowed for loopback"):
        validate(_base_with_extra_provider())

    monkeypatch.setattr(
        config.socket, "getaddrinfo",
        lambda *a, **k: [(config.socket.AF_INET, config.socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
    )
    assert config._loopback_http_host("localhost") is True


def _base_with_extra_provider():
    cfg = _base()
    cfg["extra_providers"] = {"local": "http://localhost:8000/v1"}
    return cfg


# -- validate(): every refusal path ------------------------------------------

# Each case names its exact refusal reason, so a test cannot pass by failing
# on an earlier, unrelated validation rule.
REFUSALS = [
    ("ranking-penalty", lambda c: c["ranking"].__setitem__("latency_penalty", 1.0),
     "latency_penalty must be < 1"),
    ("limits-not-table", lambda c: c.__setitem__("limits", []),
     "limits must be a table"),
    ("keep-fields-invalid", _set("tool_results", "keep_fields", ["ok", ""]),
     "keep_fields must be a list of field names"),
    ("prefix-guard-not-table", lambda c: c.__setitem__("prefix_guard", "on"),
     "prefix_guard must be a table"),
    ("roles-not-table", lambda c: c.__setitem__("roles", []),
     "roles must be a table"),
    ("role-name-invalid", lambda c: c.__setitem__("roles", {"bad name": {}}),
     "invalid role name"),
    ("role-entry-not-table", lambda c: c.__setitem__("roles", {"ok": []}),
     "roles.ok must be a table"),
    ("nous-not-table", lambda c: c["providers"].__setitem__("nous", "enabled"),
     "providers.nous must be a table"),
    ("duplicate-model", _duplicate_model, "duplicate model"),
    ("model-enabled-not-bool", _set_provider_model("opencode-go", "enabled", "yes"),
     "model.enabled must be boolean"),
    ("zai-concurrency", _provider("zai", "max_concurrency", 2),
     "zai: max_concurrency must be 1"),
    ("cohere-model-rpm", _cohere_model_rpm, "cohere: model rpm cannot exceed 10"),
    ("neurons-daily-not-cloudflare", _provider("groq", "neurons_daily", 5),
     "neurons_daily is only supported for Cloudflare"),
    ("ram-brake-not-number", _set("autoscaler", "ram_brake_fraction", True),
     "ram_brake_fraction must be a finite number"),
    ("ram-brake-over-one", _set("autoscaler", "ram_brake_fraction", 1.5),
     "ram_brake_fraction must be <= 1"),
    ("max-load-zero", _set("autoscaler", "max_load", 0),
     "invalid value for max_load"),
    ("rate-limit-brake-zero", _set("autoscaler", "rate_limit_brake", 0),
     "rate_limit_brake must be an integer >= 1"),
    ("heartbeat-same-ids", lambda c: c.__setitem__(
        "heartbeat", {"node_id": "same", "peer_id": "same"}),
     "heartbeat.node_id and peer_id must differ"),
    ("heartbeat-peer-url-not-str", _set("heartbeat", "peer_url", 123),
     "heartbeat.peer_url must be a string"),
    ("heartbeat-down-below-miss", lambda c: c.__setitem__(
        "heartbeat", {"miss_threshold": 6, "down_threshold": 3}),
     "heartbeat.down_threshold must be >= miss_threshold"),
    ("heartbeat-priority", _set("heartbeat", "takeover_priority", "tertiary"),
     "heartbeat.takeover_priority must be primary or secondary"),
    ("backup-dir-empty", _set("backup", "dir", ""),
     "backup.dir must be a directory path"),
    ("security-not-table", lambda c: c.__setitem__("security", []),
     "security must be a table"),
    ("kill-switch-empty", _set("security", "kill_switch_path", "   "),
     "security.kill_switch_path must be a non-empty path"),
    ("send-policy-invalid", _set("security", "send_tool_policy", "warn"),
     "security.send_tool_policy must be off, flag, block or enforce"),
    ("recipient-path-empty-key", _set("security", "send_recipient_paths", {"": ["to"]}),
     "security.send_recipient_paths keys must be tool patterns"),
    ("private-provider-unknown", _set("security", "private_providers", ["ghost"]),
     "security.private_providers: unknown provider ghost"),
    ("redact-denylist-invalid", _set("security", "redact_denylist", ["ok", 5]),
     "security.redact_denylist must be an array of strings"),
    ("private-markers-not-list", _set("security", "private_markers", "x"),
     "security.private_markers must be an array of strings"),
    ("routing-not-table", lambda c: c.__setitem__("routing", "on"),
     "routing must be a table"),
    ("routing-enabled-not-bool", _set("routing", "enabled", "yes"),
     "routing.enabled must be boolean"),
    ("cache-not-table", lambda c: c.__setitem__("cache", []),
     "cache must be a table"),
    ("cache-enabled-not-bool", _set("cache", "enabled", 1),
     "cache.enabled must be boolean"),
    ("workers-not-table", lambda c: c.__setitem__("opencode_workers", []),
     "opencode_workers must be a table"),
    ("workers-bin-blank", _set("opencode_workers", "bin", "  "),
     "opencode_workers.bin must be a command name or path"),
    ("workers-models-not-str", _set("opencode_workers", "models", [123]),
     "opencode_workers.models must be an array"),
    ("workers-queue-file-not-str", _set("opencode_workers", "queue_file", 5),
     "opencode_workers.queue_file must be a path string"),
    ("workers-checkpoint-dir-not-str", _set("opencode_workers", "checkpoint_dir", 5),
     "opencode_workers.checkpoint_dir must be a path string"),
    ("sendguard-owner-email-not-str", _set("sendguard", "owner_email", 123),
     "sendguard.owner_email must be a string"),
    ("sendguard-env-not-name", _set("sendguard", "owner_email_env", "lowercase"),
     "sendguard.owner_email_env must name one environment variable"),
]


@pytest.mark.parametrize("case,mutate,match", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_validate_refuses_invalid_settings_with_a_clear_reason(case, mutate, match):
    cfg = _base()
    mutate(cfg)
    with pytest.raises(ConfigError, match=match):
        validate(cfg)
    # The refusal must not corrupt the previously valid template.
    assert validate(_base())["server"]["host"] == "127.0.0.1"


def test_validate_accepts_extra_loopback_provider_and_rejects_paid_extra(monkeypatch):
    monkeypatch.setattr(
        config.socket, "getaddrinfo",
        lambda *a, **k: [(config.socket.AF_INET, config.socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
    )
    cfg = _base_with_extra_provider()
    out = validate(cfg)
    assert out["extra_providers"] == {"local": "http://localhost:8000/v1"}
    assert config.provider_allowed("local", extra=out["extra_providers"])

    cfg = _base()
    cfg["extra_providers"] = {"nous": "https://example.invalid/v1"}
    with pytest.raises(ConfigError, match="paid provider"):
        validate(cfg)
