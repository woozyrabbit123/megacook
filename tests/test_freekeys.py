"""Tests for the offline guided free-key helper."""
from __future__ import annotations

import tomllib
from pathlib import Path

from megacook import freekeys
from megacook.config import OFFICIAL


class _TTY:
    def isatty(self):
        return True


class _Pipe:
    def isatty(self):
        return False


def test_guide_matches_official_allowlist():
    names = [item.provider for item in freekeys.guide()]
    assert len(names) == len(set(names))
    assert set(names) == set(OFFICIAL)
    freekeys.validate_guide()


def test_env_var_names_match_shipped_config_template():
    config = tomllib.loads((Path(freekeys.__file__).parent / "config.toml").read_text(encoding="utf-8"))
    providers = config["providers"]
    for item in freekeys.guide():
        section = providers[item.provider]
        assert item.env == section["api_key_env"]
        assert item.account_env == section.get("account_id_env", "")


def test_guide_holds_only_names_and_constants():
    text = freekeys.render_guide()
    assert freekeys.KEYLESS_LINE in text
    assert "starts and queues until a key exists" in text
    assert "=" not in text
    for item in freekeys.guide():
        assert freekeys.ENV_NAME_RE.fullmatch(item.env)
        if item.account_env:
            assert freekeys.ENV_NAME_RE.fullmatch(item.account_env)
        assert item.signup.startswith("https://")
        assert len(item.label) < 80


def test_helper_is_offline(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr("socket.socket", boom)
    assert "OPENROUTER_API_KEY" in freekeys.render_guide()
    source = Path(freekeys.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ("urllib", "requests", "http.client", "socket."):
        assert forbidden not in source


def test_install_hint_never_prompts_or_blocks_and_respects_flags():
    assert freekeys.render_install_hint(_TTY(), dry_run=False, no_start=False)
    assert freekeys.render_install_hint(_Pipe(), dry_run=False, no_start=False) == ()
    assert freekeys.render_install_hint(_TTY(), dry_run=True, no_start=False) == ()
    assert freekeys.render_install_hint(_TTY(), dry_run=False, no_start=True) == ()
    assert freekeys.should_show_guide(object(), dry_run=False, no_start=False) is False


def test_module_main_prints_guide_without_reading_input(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", object())  # no read should happen
    assert freekeys.main() == 0
    out = capsys.readouterr().out
    assert "OPENROUTER_API_KEY" in out
    assert freekeys.KEYLESS_LINE in out
    source = Path(freekeys.__file__).read_text(encoding="utf-8")
    assert "input(" not in source
