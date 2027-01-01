"""The offline guided free-key helper (megacook.freekeys).

The guide is the £0-mode signpost: it names every official free provider, the
environment variable its key belongs in, and a constant signup link — names
only, never a value, never a network call.
"""
import io
import socket
import sys
import tomllib
import urllib.request
from pathlib import Path

import pytest

from megacook import cli, config, freekeys, provision

REPO = Path(__file__).resolve().parents[1]


def template():
    return tomllib.loads((REPO / "megacook/config.toml").read_text(encoding="utf-8"))


class FakeTTY:
    def isatty(self):
        return True


def _installer(tmp_path, out, **kw):
    home = tmp_path / "home"
    env = {"HOME": str(home), "USER": "tester", "PATH": "/usr/bin:/bin"}
    defaults = dict(src=REPO, home=home, env=env, facts={}, no_start=True, out=out.append)
    defaults.update(kw)
    return provision.Installer(**defaults)


# -- parity with the allowlist and the shipped template --------------------

def test_guide_covers_every_official_provider_exactly_once():
    names = [item.provider for item in freekeys.guide()]
    assert len(names) == len(set(names))
    assert set(names) == set(config.OFFICIAL)
    assert not (set(names) & set(config.PAID_PROVIDERS))  # nous is never listed
    freekeys.validate_guide()  # does not raise


def test_guide_env_names_match_the_shipped_config_template():
    providers = template()["providers"]
    for item in freekeys.guide():
        stanza = providers[item.provider]
        assert stanza["api_key_env"] == item.env, item.provider
        assert stanza.get("account_id_env", "") == item.account_env, item.provider


def test_guide_holds_names_and_links_only():
    for item in freekeys.guide():
        assert freekeys.ENV_NAME_RE.fullmatch(item.env)
        if item.account_env:
            assert freekeys.ENV_NAME_RE.fullmatch(item.account_env)
        assert item.signup.startswith("https://")
        assert " " not in item.signup
        assert item.label


def test_validate_guide_rejects_a_provider_set_that_drifts(monkeypatch):
    tampered = tuple(i for i in freekeys.FREE_KEY_GUIDE if i.provider != "groq")
    monkeypatch.setattr(freekeys, "FREE_KEY_GUIDE", tampered)
    with pytest.raises(ValueError):
        freekeys.validate_guide()


# -- offline, never a key value --------------------------------------------

def test_render_guide_makes_no_network_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("freekeys must not touch the network")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    text = freekeys.render_guide()
    assert "groq" in text


def test_render_guide_lists_every_provider_env_name_and_the_keyless_line(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-should-never-appear")
    text = freekeys.render_guide()
    for item in freekeys.guide():
        assert item.provider in text
        assert item.env in text
        assert item.signup in text
    assert freekeys.KEYLESS_LINE in text
    assert "sk-should-never-appear" not in text
    assert "refused until a free key" in freekeys.KEYLESS_LINE


# -- interactive-only installer step ---------------------------------------

def test_should_show_guide_only_on_an_interactive_real_install():
    assert freekeys.should_show_guide(FakeTTY()) is True
    assert freekeys.should_show_guide(io.StringIO()) is False
    assert freekeys.should_show_guide(FakeTTY(), dry_run=True) is False
    assert freekeys.should_show_guide(FakeTTY(), no_start=True) is False


def test_render_install_hint_is_empty_unless_interactive():
    assert freekeys.render_install_hint(io.StringIO()) == ()
    lines = freekeys.render_install_hint(FakeTTY())
    assert any("OPENROUTER_API_KEY" in line for line in lines)


def test_installer_step_prints_nothing_when_stdin_is_not_a_tty(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    out = []
    installer = _installer(tmp_path, out, no_start=True)
    assert installer.step_free_keys() == ()
    assert out == []


def test_installer_step_prints_the_guide_on_a_tty_but_not_for_no_start_or_dry_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", FakeTTY())
    out = []
    installer = _installer(tmp_path, out, no_start=False)
    lines = installer.step_free_keys()
    assert any("OPENROUTER_API_KEY" in line for line in lines)
    assert out == list(lines)

    for kw in ({"no_start": True}, {"dry_run": True}):
        out = []
        installer = _installer(tmp_path, out, **kw)
        assert installer.step_free_keys() == ()
        assert out == []


# -- CLI -------------------------------------------------------------------

def test_cli_freekeys_prints_the_guide_without_a_config(capsys, monkeypatch):
    monkeypatch.setenv("MEGACOOK_CONFIG", "/nonexistent/definitely-missing.toml")
    assert cli.main(["freekeys"]) == 0
    out = capsys.readouterr().out
    for item in freekeys.guide():
        assert item.provider in out
        assert item.env in out
    assert freekeys.KEYLESS_LINE in out
    assert "«redacted:sk-…»" not in out
    assert "refused until a free key" in freekeys.KEYLESS_LINE


# -- Sentinel 04:27Z blockers: closed streams, validation, ASCII/env wording --

def test_closed_or_broken_stream_never_raises():
    closed = io.StringIO()
    closed.close()
    assert freekeys.should_show_guide(closed) is False
    assert freekeys.render_install_hint(closed) == ()
    assert freekeys.should_show_guide(None) is False
    assert freekeys.render_install_hint(None) == ()

    class BrokenTTY:
        def isatty(self):
            raise ValueError("I/O operation on closed file")

    assert freekeys.should_show_guide(BrokenTTY()) is False
    assert freekeys.render_install_hint(BrokenTTY()) == ()


def test_installer_step_survives_closed_stdin(tmp_path, monkeypatch):
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stdin", closed)
    out = []
    installer = _installer(tmp_path, out, no_start=False, dry_run=False)
    assert installer.step_free_keys() == ()
    assert out == []


@pytest.mark.parametrize("change", [
    {"env": ""},
    {"env": "lowercase_key"},
    {"account_env": "123_BAD"},
    {"label": ""},
    {"signup": "not-a-url"},
    {"signup": "http://example.com/keys"},
    {"signup": "https://"},
    {"signup": "https://bad host/keys"},
])
def test_validate_guide_rejects_malformed_entries(monkeypatch, change):
    item = freekeys.FREE_KEY_GUIDE[0]
    tampered = (freekeys.FreeKeyGuide(**{**item.__dict__, **change}),) + freekeys.FREE_KEY_GUIDE[1:]
    monkeypatch.setattr(freekeys, "FREE_KEY_GUIDE", tampered)
    with pytest.raises(ValueError):
        freekeys.validate_guide()
    with pytest.raises(ValueError):
        freekeys.render_guide()


def test_render_guide_is_ascii_safe_and_names_env_override():
    text = freekeys.render_guide()
    text.encode("ascii")
    assert "MEGACOOK_ENV_FILE" in freekeys.KEYLESS_LINE
    assert "local model exists" not in freekeys.KEYLESS_LINE
