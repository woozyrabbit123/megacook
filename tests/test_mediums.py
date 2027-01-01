"""Regression coverage for the PR #3 medium findings."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from megacook.cache import cache_key
from megacook.config import ConfigError, DEFAULT_TEMPLATE, load, validate
from megacook.privacy import classify_trust
from megacook.router import RequestError
from megacook.sendguard import SendGuard, SendGuardError
from megacook.sendtools import check_send_call

OWNER = "owner@example.invalid"
GROQ = "groq/openai/gpt-oss-20b"


def test_permission_check_uses_mode_bits_not_access(tmp_path, monkeypatch):
    directory = tmp_path / "conf"
    switch = tmp_path / "switch"
    directory.mkdir()
    switch.mkdir()
    text = DEFAULT_TEMPLATE.read_text().replace(
        'kill_switch_path = "/etc/megacook/kill-switch"',
        f'kill_switch_path = "{switch / "kill-switch"}"',
    )
    path = directory / "config.toml"
    path.write_text(text)
    os.chmod(path, 0o464)
    os.chmod(directory, 0o555)
    os.chmod(switch, 0o555)
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "1")
    try:
        assert path.stat().st_mode & stat.S_IWGRP
        with pytest.raises(ConfigError, match="writable"):
            load(path)
    finally:
        os.chmod(directory, 0o755)
        os.chmod(path, 0o644)
        os.chmod(switch, 0o755)


def test_missing_kill_switch_directory_can_be_overridden_for_dev(tmp_path, monkeypatch):
    directory = tmp_path / "conf"
    directory.mkdir()
    text = DEFAULT_TEMPLATE.read_text().replace(
        'kill_switch_path = "/etc/megacook/kill-switch"',
        f'kill_switch_path = "{tmp_path / "absent" / "kill-switch"}"',
    )
    path = directory / "config.toml"
    path.write_text(text)
    os.chmod(path, 0o444)
    os.chmod(directory, 0o555)
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "1")
    try:
        load(path)
        monkeypatch.delenv("MEGACOOK_DEV_CONFIG")
        with pytest.raises(ConfigError, match="kill-switch directory"):
            load(path)
    finally:
        os.chmod(directory, 0o755)
        os.chmod(path, 0o644)


def test_generic_phone_pattern_redacted_before_classification(cfg, router, upstream):
    cfg["providers"]["groq"]["enabled"] = True
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "groq"
    cfg["security"]["private_patterns"] = []
    cfg["security"]["redact_denylist"] = []
    selected, _ = router.complete({"model": GROQ, "messages": [{"role": "user", "content": "ring 07700900000"}]})
    assert selected.startswith("groq/")
    sent = upstream.calls[-1]["body"]["messages"][0]["content"]
    assert "07700900000" not in sent
    assert sent == "ring [REDACTED]"


def test_unknown_trust_tag_is_private(cfg):
    body = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
    assert classify_trust(body, {"X-Megacook-Trust": "internal"}, cfg) == "private"


def test_missing_denylist_file_refuses_load(tmp_path, monkeypatch):
    directory = tmp_path / "conf"
    switch = tmp_path / "switch"
    directory.mkdir()
    switch.mkdir()
    missing = tmp_path / "no-denylist.txt"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'kill_switch_path = "/etc/megacook/kill-switch"',
        f'kill_switch_path = "{switch / "kill-switch"}"',
    ).replace(
        'redact_denylist_file = ""',
        f'redact_denylist_file = "{missing}"',
    )
    path = directory / "config.toml"
    path.write_text(text)
    os.chmod(path, 0o444)
    os.chmod(directory, 0o555)
    os.chmod(switch, 0o555)
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "1")
    try:
        with pytest.raises(ConfigError, match="denylist"):
            load(path)
    finally:
        os.chmod(directory, 0o755)
        os.chmod(path, 0o644)
        os.chmod(switch, 0o755)


def test_sendguard_rejects_c1_and_honours_default_kill_path(tmp_path, monkeypatch):
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3")
    with pytest.raises(SendGuardError):
        guard.vet({"to": OWNER, "subject": "hello\u009bBcc: x", "body": "b"}, "c1")
    kill = tmp_path / "kill-switch"
    kill.write_text("1")
    # Default path is /etc; env is the portable trigger used by privacy.kill_switch_on.
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    with pytest.raises(SendGuardError, match="kill switch"):
        SendGuard(OWNER, tmp_path / "keys2.sqlite3").vet(
            {"to": OWNER, "subject": "s", "body": "b"}, "kill-default")


def test_cache_key_includes_gate_outcome():
    body = {"model": "auto", "messages": [{"role": "user", "content": "x"}]}
    assert cache_key(body, "a", "public", "public|code|code||1") != cache_key(
        body, "a", "public", "public|code|||0")


def test_recipient_field_match_is_case_insensitive(cfg):
    reason = check_send_call(
        "send_email",
        '{"TO":"evil@x.com"}',
        cfg,
        {"MEGACOOK_OWNER_EMAIL": OWNER},
    )
    assert reason is not None


def test_cohere_monthly_limit_is_required(cfg):
    cfg["providers"]["cohere"].pop("monthly")
    with pytest.raises(ConfigError, match="monthly"):
        validate(cfg)
